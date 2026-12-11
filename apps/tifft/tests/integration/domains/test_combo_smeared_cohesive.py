"""Smeared mixed-mode cohesive family on the composite pair boxels of a ComBo lattice.

Registration, stress/tangent, drive/contact/nucleation, the load-step
transaction and the Lipschitz bound, each against the host
``ticonstit.CompositeCohesive`` route or a closed form.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels below.

import math
import warnings

import combo_builders
import numpy as np
import pytest
import taichi as ti
from smeared_cohesive_deck import (
    COMBO_AT1,
    COMBO_CAMPAIGN,
    COMBO_SMEARED,
    COMBO_WU,
    FIXTURE,
    PURE_PF,
    as_numpy,
    build_bridge,
    fill_like,
    host_boxel,
    mixed_mode_strain,
    set_uniform_strain,
    split_domains,
)

from ticonstit.CompositeCohesive import (
    cohesive_boxel_response,
    interface_secant_stiffness,
    interface_traction_split,
)
from ticonstit.PFF.normalize_pf_params import normalize_pf_params
from tifft.domains import PHYS_PFF
from tifft.domains.composite_boxel_fields import (
    unravel_flat_indices,
)
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    assemble_composite_boxel_bundle,
)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
class TestRegistration:
    def test_pair_domains_carry_the_cohesive_record_multiphase_do_not(self):
        bridge, bundle = build_bridge(COMBO_SMEARED)
        pure, pairs, multi = split_domains(bridge)
        assert pairs and multi and pure, "fixture must contain all three populations"
        for domain in pairs:
            coh = domain.composite_cohesive
            assert coh is not None
            n = domain.n_voxels
            assert coh.eta_Gamma.shape == (n,)
            eta = coh.eta_Gamma.to_numpy()
            assert np.all(eta > 0.0)
            assert np.all(coh.K_n.to_numpy() > 0.0) and np.all(coh.K_s.to_numpy() > 0.0)
            # un-initiated history, tension, mode-I seeded coefficients
            assert not np.any(coh.B_hist.to_numpy())
            assert not np.any(coh.H_env.to_numpy())
            assert not np.any(coh.contact_state.to_numpy())
            assert np.all(coh.a1.to_numpy() > 0.0) and np.all(coh.gc_scale.to_numpy() > 0.0)
            # the snap-back margin is recorded per domain (the test
            # lattice's soft constituents sit below the fence, which is why the
            # attach WARNS here instead of failing)
            assert coh.params["snapback_margin_min"] > 0.0
            # eta_Gamma is the per-axis-spacing plane-box cut, per boxel
            for k in range(min(3, n)):
                _ops, eta_ref, K_n, K_s, _ijk = host_boxel(bridge, bundle, domain, k)
                assert eta[k] == pytest.approx(eta_ref, rel=1e-12)
                assert coh.K_n.to_numpy()[k] == pytest.approx(K_n, rel=1e-12)
                assert coh.K_s.to_numpy()[k] == pytest.approx(K_s, rel=1e-12)
        for domain in multi:
            assert domain.composite_cohesive is None
        for domain in pure:
            assert getattr(domain, "composite_cohesive", None) is None

    def test_admissible_card_attaches_under_the_default_reject_policy(self):
        inside = {**COMBO_SMEARED, "Gc": 10.0}
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            bridge, _bundle = build_bridge(inside, snapback_fence="reject")
        _pure, pairs, _multi = split_domains(bridge)
        assert pairs
        assert all(d.composite_cohesive.params["snapback_margin_min"] > 1.0 for d in pairs)

    def test_campaign_card_is_rejected_with_pair_boxel_counts(self):
        params = combo_builders.params_for_fixture(FIXTURE)
        bundle = assemble_composite_boxel_bundle(params)
        first_pair_id = min(
            int(v) for v in np.unique(bundle.runtime_material_id) if 4 <= int(v) <= 9
        )
        pair_count = int(np.count_nonzero(bundle.runtime_material_id == first_pair_id))
        with pytest.raises(
            ValueError,
            match=rf"[1-9][0-9]* of {pair_count} boxels.*Changing beta does not change",
        ):
            build_bridge(COMBO_CAMPAIGN, snapback_fence="reject")

    def test_campaign_card_override_attaches_with_a_warning(self):
        with pytest.warns(RuntimeWarning, match="laminate-series snap-back fence"):
            bridge, _bundle = build_bridge(COMBO_CAMPAIGN, snapback_fence="warn")
        _pure, pairs, _multi = split_domains(bridge)
        assert pairs

    def test_both_channels_carry_the_wu_shaped_reference_stamp(self):
        bridge, _bundle = build_bridge(COMBO_SMEARED)
        dm = bridge._dm
        carrier = bridge._composite_pf_model
        assert carrier.family == "smeared_cohesive"
        ref = normalize_pf_params(
            {"model": "wu_pfczm", "Gc": 1.0e-2, "ell": 2.5, "ft": 5.0, "kappa": 1.0e-4},
            elastic_E=5.0e3,
        )
        _pure, pairs, multi = split_domains(bridge)
        for domain in pairs + multi:
            assert float(dm.xi_by_mat[domain.mat_id]) == 2.0
            assert float(dm.c_alpha_by_mat[domain.mat_id]) == math.pi
            assert float(dm.a1_by_mat[domain.mat_id]) == float(carrier.PF_Spall.Params.a1)
            assert float(dm.a1_by_mat[domain.mat_id]) == ref["a1"]
        block = carrier.cohesive
        assert block["sigma_s"] == block["sigma_n"] == 5.0
        assert block["G_IIc"] == block["G_Ic"] == 1.0e-2
        assert block["beta"] == 100.0 and block["bk_eta"] == 1.0
        assert block["kappa_Gamma"] == 1.0e-4 / 100.0
        # a1_ref mismatch is caught, not tolerated
        dm.a1_by_mat[pairs[0].mat_id] = 1.0
        with pytest.raises(RuntimeError, match="a1_ref mismatch"):
            bridge._assert_composite_pf_registered(dm)

    def test_reduced_phase_mass_policy_reaches_every_pair_record(self):
        bridge, _bundle = build_bridge(COMBO_SMEARED, cohesive_phase_mass="reduced")
        _pure, pairs, _multi = split_domains(bridge)
        assert pairs
        assert bridge._cohesive_phase_mass == "reduced"
        assert all(domain.composite_cohesive.phase_mass_reduced for domain in pairs)

    def test_invalid_phase_mass_policy_fails_closed(self):
        with pytest.raises(ValueError, match="cohesive_phase_mass"):
            build_bridge(COMBO_SMEARED, cohesive_phase_mass="lagged")

    @pytest.mark.parametrize("block", [COMBO_WU, COMBO_AT1])
    def test_other_families_never_get_a_cohesive_record(self, block):
        bridge, _bundle = build_bridge(block)
        for domain in bridge._dm.domains:
            assert bridge._sim_data._composite_cohesive_for(domain) is None
        assert bridge._composite_pf_model.cohesive is None


# ---------------------------------------------------------------------------
# Mechanics
# ---------------------------------------------------------------------------
class TestMechanics:
    def _random_strain(self, seed=3):
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(3, 3)) * 1e-3
        return 0.5 * (a + a.T)

    def test_stress_matches_the_host_regular_strain_route(self):
        bridge, bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        eps = self._random_strain()
        set_uniform_strain(sd, sd.dims, eps)
        bridge.snapshot_stress_all_domains()
        stress = sd.stress.to_numpy()
        _pure, pairs, _multi = split_domains(bridge)
        checked = 0
        for domain in pairs:
            coh = domain.composite_cohesive
            for k in range(domain.n_voxels):
                ops, eta, K_n, K_s, ijk = host_boxel(bridge, bundle, domain, k)
                K = interface_secant_stiffness(ops.normal, K_n, K_s, 1.0, False)  # phi = 0, tension
                sigma, _delta, _t = cohesive_boxel_response(
                    ops, eta_Gamma=eta, K_Gamma=K, strain=eps
                )
                np.testing.assert_allclose(
                    stress[ijk], sigma, rtol=1e-9, atol=1e-12 * np.abs(sigma).max()
                )
                assert int(coh.contact_state.to_numpy()[k]) == 0
                checked += 1
        assert checked >= 2
        # the residual kernel writes the same stress
        sd.Calc_Stress(sd.res1, sd.res2)
        res = as_numpy(sd.res1)
        for domain in pairs:
            idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, tuple(sd.dims))
            np.testing.assert_allclose(res[i, j, k], stress[i, j, k], rtol=1e-12, atol=1e-14)

    def test_tangent_equals_stress_and_operator_is_symmetric_positive(self):
        bridge, _bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        dims = tuple(sd.dims)
        rng = np.random.default_rng(11)
        # composite-voxel mask
        mask = np.zeros(dims, dtype=bool)
        _pure, pairs, _multi = split_domains(bridge)
        for domain in pairs:
            idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, dims)
            mask[i, j, k] = True
        assert mask.any()

        def sym_field():
            a = rng.normal(size=(*dims, 3, 3)) * 1e-3
            return 0.5 * (a + np.swapaxes(a, -1, -2))

        x = sym_field()
        y = sym_field()
        sd.strain.from_numpy(x)
        if sd.staggered:
            sd.strain_nr.from_numpy(x)
        sd.Calc_Stress(sd.res1, sd.res2)
        stress = as_numpy(sd.res1)
        sd.Apply_C_deps(fill_like(sd, x), sd.res1, sd.res2)
        Ax = as_numpy(sd.res1)
        np.testing.assert_allclose(Ax[mask], stress[mask], rtol=1e-12, atol=1e-14)
        sd.Apply_C_deps(fill_like(sd, y), sd.res1, sd.res2)
        Ay = as_numpy(sd.res1)
        lhs = float(np.sum(y[mask] * Ax[mask]))
        rhs = float(np.sum(x[mask] * Ay[mask]))
        assert lhs == pytest.approx(rhs, rel=1e-10)
        assert float(np.sum(x[mask] * Ax[mask])) > 0.0
        # stress is symmetric
        np.testing.assert_allclose(Ax[mask], np.swapaxes(Ax[mask], -1, -2), rtol=1e-12, atol=1e-14)

    def test_undamaged_and_floor_surrogates_are_the_intact_and_clamped_interface(self):
        bridge, _bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        dims = tuple(sd.dims)
        eps = self._random_strain(5)
        field = np.zeros((*dims, 3, 3))
        field[...] = eps
        sd.damage.fill(0.6)
        sd.Apply_C_deps(fill_like(sd, field), sd.res1, sd.res2)
        exact = as_numpy(sd.res1)
        sd.damage.fill(0.0)
        sd.Apply_C_deps(fill_like(sd, field), sd.res1, sd.res2)
        intact = as_numpy(sd.res1)
        sd.damage.fill(0.6)
        sd.composite_jacobian_policy = "undamaged"
        sd.Apply_mechanical_operator(fill_like(sd, field), sd.res1, sd.res2)
        undamaged = as_numpy(sd.res1)
        sd.composite_jacobian_policy = "floor"
        sd.composite_jacobian_floor = 1.0
        sd.Apply_mechanical_operator(fill_like(sd, field), sd.res1, sd.res2)
        floored_one = as_numpy(sd.res1)
        # a floor strictly between w(0.6) and 1 must land strictly between exact and intact
        sd.composite_jacobian_floor = 0.5
        sd.Apply_mechanical_operator(fill_like(sd, field), sd.res1, sd.res2)
        floored_half = as_numpy(sd.res1)
        _pure, pairs, _multi = split_domains(bridge)
        for domain in pairs:
            idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, dims)
            np.testing.assert_allclose(undamaged[i, j, k], intact[i, j, k], rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(
                floored_one[i, j, k], intact[i, j, k], rtol=1e-12, atol=1e-14
            )
            assert not np.allclose(exact[i, j, k], intact[i, j, k], rtol=1e-3)
            # w(phi=0.6; a1) is far below 0.5 for these a1, so floor=0.5 is active:
            # neither the exact nor the intact answer, but between them (per voxel norm)
            e_norm = np.linalg.norm(exact[i, j, k] - intact[i, j, k], axis=(-1, -2))
            f_norm = np.linalg.norm(floored_half[i, j, k] - intact[i, j, k], axis=(-1, -2))
            assert np.all(f_norm < e_norm) and np.all(f_norm > 1e-6 * e_norm)


# ---------------------------------------------------------------------------
# Drive, contact, mode mix
# ---------------------------------------------------------------------------
class TestDriveAndState:
    def test_normal_tension_drives_and_compression_makes_contact(self):
        bridge, bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        _pure, pairs, _multi = split_domains(bridge)
        domain = pairs[0]
        coh = domain.composite_cohesive
        ops, eta, K_n, K_s, ijk = host_boxel(bridge, bundle, domain, 0)
        n = ops.normal
        dof = int(sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()[ijk])
        assert dof >= 0
        H_by_sign = {}
        for sign in (+1.0, -1.0):
            eps = sign * 2.0e-3 * np.outer(n, n)
            set_uniform_strain(sd, sd.dims, eps)
            sd.History.fill(0.0)  # 'history' mode maxes; look at each state alone
            bridge.update_history_for_domain()
            H = float(sd.History.to_numpy()[dof])
            H_by_sign[sign] = H
            contact = int(coh.contact_state.to_numpy()[0])
            # host reference: open trial decides the state, then the split is
            # re-evaluated in the decided state
            K_open = interface_secant_stiffness(n, K_n, K_s, 1.0, False)
            _s, delta_open, _t = cohesive_boxel_response(
                ops, eta_Gamma=eta, K_Gamma=K_open, strain=eps
            )
            if sign > 0:
                assert contact == 0
                assert float(delta_open @ n) > 0.0
                t_n_pos, t_s, psi0 = interface_traction_split(delta_open, n, K_n, K_s, 1.0, False)
                assert pytest.approx(eta * psi0, rel=1e-9) == H
                assert H > 0.0
                assert t_n_pos > 0.0
                # isotropic layers make the laminate transversely isotropic
                # about n: a normal strain is pure mode I (shear at roundoff)
                assert t_s <= 1e-9 * t_n_pos
                assert float(coh.B_hist_new.to_numpy()[0]) == pytest.approx(0.0, abs=1e-12)
            else:
                assert contact == 1
                assert float(delta_open @ n) < 0.0
                K_c = interface_secant_stiffness(n, K_n, K_s, 1.0, True)
                _s, delta_c, _t = cohesive_boxel_response(
                    ops, eta_Gamma=eta, K_Gamma=K_c, strain=eps
                )
                t_n_pos, t_s, psi0 = interface_traction_split(delta_c, n, K_n, K_s, 1.0, True)
                # Macaulay: the normal part stores NO drive, and a normal strain
                # has no shear jump, so the drive is zero up to roundoff
                assert t_n_pos == 0.0
                assert t_s <= 1e-9 * K_n * abs(float(delta_c @ n))
                assert pytest.approx(eta * psi0, rel=1e-9, abs=1e-20) == H
                assert 1e-18 * H_by_sign[+1.0] >= H
        assert H_by_sign[-1.0] < 1e-12 * H_by_sign[+1.0]

    def test_contact_keeps_normal_stiffness_undegraded_in_the_next_solve(self):
        bridge, bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        _pure, pairs, _multi = split_domains(bridge)
        domain = pairs[0]
        ops, eta, K_n, K_s, ijk = host_boxel(bridge, bundle, domain, 0)
        n = ops.normal
        eps = -2.0e-3 * np.outer(n, n)
        set_uniform_strain(sd, sd.dims, eps)
        bridge.update_history_for_domain()  # contact_state -> 1 on boxel 0
        sd.damage.fill(0.999)
        bridge.snapshot_stress_all_domains()
        sig_contact = sd.stress.to_numpy()[ijk]
        w = float(bridge._composite_pf_model.PF_Spall.Params.kappa)  # not used: reference below
        a1 = float(domain.composite_cohesive.a1.to_numpy()[0])
        from ticonstit.PFF.UniPF_Frac import omega_host

        p = bridge._composite_pf_model.PF_Spall.Params
        w = p.kappa / 100.0 + (1.0 - p.kappa / 100.0) * float(
            omega_host(0.999, p.m, a1, p.a2, p.a3)
        )
        K_c = interface_secant_stiffness(n, K_n, K_s, w, True)
        sigma_ref, _d, _t = cohesive_boxel_response(ops, eta_Gamma=eta, K_Gamma=K_c, strain=eps)
        np.testing.assert_allclose(sig_contact, sigma_ref, rtol=1e-9)
        # and it is (almost) the intact response along n: contact ignores w
        K_i = interface_secant_stiffness(n, K_n, K_s, 1.0, True)
        sigma_intact, _d, _t = cohesive_boxel_response(ops, eta_Gamma=eta, K_Gamma=K_i, strain=eps)
        assert float(n @ sig_contact @ n) == pytest.approx(float(n @ sigma_intact @ n), rel=1e-9)

    def test_nucleation_is_exactly_at_the_interface_strength(self):
        """|t_Gamma| = f_t(B): the PF residual changes sign there, boxel by boxel."""
        bridge, bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        _pure, pairs, _multi = split_domains(bridge)
        sigma_n = COMBO_SMEARED["sigma_n"]
        eps_unit = np.eye(3) * 1e-3
        # host: the traction magnitude per pair boxel at the unit strain
        tractions = []
        for domain in pairs:
            for k in range(domain.n_voxels):
                ops, eta, K_n, K_s, _ijk = host_boxel(bridge, bundle, domain, k)
                K = interface_secant_stiffness(ops.normal, K_n, K_s, 1.0, False)
                _s, _d, t = cohesive_boxel_response(ops, eta_Gamma=eta, K_Gamma=K, strain=eps_unit)
                tractions.append(float(np.linalg.norm(t)))
        t_max = max(tractions)
        pair_mask = np.zeros(tuple(sd.dims), dtype=bool)
        for domain in pairs:
            idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, tuple(sd.dims))
            pair_mask[i, j, k] = True
        for factor, expect_growth in ((0.97, False), (1.03, True)):
            scale = factor * sigma_n / t_max
            set_uniform_strain(sd, sd.dims, scale * eps_unit)
            bridge.update_history_for_domain()
            b = bridge.pff_rhs_builder(None, None, bridge._damage_full).to_numpy()
            if expect_growth:
                assert np.any(b[pair_mask] > 0.0)
            else:
                assert np.all(b[pair_mask] <= 0.0)
            # the linearity of the drive makes the rest of the lattice unaffected
        # at 1.03 only the boxels whose |t_Gamma| crossed f_t have initiated
        # (H_env_new locked); the rest still track
        initiated = np.concatenate([d.composite_cohesive.H_env_new.to_numpy() for d in pairs])
        assert np.any(initiated > 0.0) and not np.all(initiated > 0.0)


# ---------------------------------------------------------------------------
# Kernel == host reference on random states
# ---------------------------------------------------------------------------
class TestKernelMatchesHostOnRandomStates:
    def test_history_kernel_composes_the_ticonstit_helpers_exactly(self):
        """Random per-voxel strain, phi, accepted history and coefficients; every
        pair boxel's (contact, B_hist_new, H_env_new, a1, gc_scale, H) must
        equal the host composition of the same ticonstit helpers."""
        from ticonstit.CompositeCohesive import (
            cohesive_a1,
            decide_contact_and_jump,
            effective_penalty_stiffness,
            gc_scale,
            mixed_mode_fracture_energy,
            mixed_mode_strength,
            mode_mix_from_split,
            nucleation_drive,
            update_mode_mix_history,
        )
        from ticonstit.PFF.UniPF_Frac import omega_host

        bridge, bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        dims = tuple(sd.dims)
        rng = np.random.default_rng(2026)
        # random strain field (per voxel), random damage, random accepted history
        raw = rng.normal(size=(*dims, 3, 3)) * 2e-2
        eps_field = 0.5 * (raw + np.swapaxes(raw, -1, -2))
        sd.strain.from_numpy(eps_field)
        if sd.staggered:
            sd.strain_nr.from_numpy(eps_field)
        n_dof = sd.damage.shape[0]
        sd.damage.from_numpy(rng.uniform(0.0, 0.9, n_dof))
        sd.History.fill(0.0)  # 'history' mode maxes against 0 -> H == psi
        _pure, pairs, _multi = split_domains(bridge)
        before = {}
        for domain in pairs:
            coh = domain.composite_cohesive
            n = domain.n_voxels
            B_prev = rng.uniform(0.0, 1.0, n)
            H_prev = np.where(rng.uniform(size=n) < 0.5, 0.0, rng.uniform(1e-6, 1e-2, n))
            a1_prev = coh.a1.to_numpy() * rng.uniform(0.5, 2.0, n)
            # The kernel reads the accepted pair; the trial fields must be ignored.
            coh.B_hist.from_numpy(B_prev)
            coh.H_env.from_numpy(H_prev)
            coh.B_hist_new.fill(0.123)
            coh.H_env_new.fill(7.0)
            coh.a1.from_numpy(a1_prev)
            before[domain.mat_id] = (B_prev, H_prev, a1_prev)
        bridge.update_history_for_domain()
        p = bridge._composite_pf_model.PF_Spall.Params
        dof_map = sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()
        H_field = sd.History.to_numpy()
        checked = 0
        for domain in pairs:
            coh = domain.composite_cohesive
            prm = coh.params
            B_prev, H_prev, a1_prev = before[domain.mat_id]
            got = {
                name: coh_field.to_numpy()
                for name, coh_field in (
                    ("contact", coh.contact_state),
                    ("B", coh.B_hist_new),
                    ("H_env", coh.H_env_new),
                    ("a1", coh.a1),
                    ("rho", coh.gc_scale),
                )
            }
            idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, dims)
            damage = sd.damage.to_numpy()
            for b in range(domain.n_voxels):
                ops, eta, K_n, K_s, ijk = host_boxel(bridge, bundle, domain, b)
                eps = eps_field[i[b], j[b], k[b]]
                d = float(damage[dof_map[ijk]])
                w = prm["kappa_Gamma"] + (1.0 - prm["kappa_Gamma"]) * float(
                    omega_host(d, p.m, a1_prev[b], p.a2, p.a3)
                )
                t_L = np.einsum("ikl,kl->i", ops.H, eps)
                contact, delta = decide_contact_and_jump(
                    ops.normal, ops.acoustic_eff, eta, K_n, K_s, w, t_L
                )
                t_n_pos, t_s, psi0 = interface_traction_split(
                    delta, ops.normal, K_n, K_s, w, bool(contact)
                )
                H_live = eta * psi0
                B_live = mode_mix_from_split(t_n_pos, t_s)
                f_t = mixed_mode_strength(B_live, prm["sigma_n"], prm["sigma_s"])
                K_eff = effective_penalty_stiffness(B_live, K_n, K_s)
                H_th = nucleation_drive(eta, K_eff, f_t)
                B_new, H_new = update_mode_mix_history(B_prev[b], H_prev[b], B_live, H_live, H_th)
                G_c2 = mixed_mode_fracture_energy(B_new, prm["G_Ic"], prm["G_IIc"], prm["bk_eta"])
                f_t2 = mixed_mode_strength(B_new, prm["sigma_n"], prm["sigma_s"])
                a1_new = cohesive_a1(effective_penalty_stiffness(B_new, K_n, K_s), G_c2, f_t2)
                rho_new = gc_scale(eta, prm["ell"], prm["c_alpha"], G_c2, prm["G_Ic"])
                assert int(got["contact"][b]) == contact
                assert got["B"][b] == pytest.approx(B_new, rel=1e-9, abs=1e-14)
                assert got["H_env"][b] == pytest.approx(H_new, rel=1e-9, abs=1e-20)
                assert got["a1"][b] == pytest.approx(a1_new, rel=1e-9)
                assert got["rho"][b] == pytest.approx(rho_new, rel=1e-9)
                assert H_field[dof_map[ijk]] == pytest.approx(H_live, rel=1e-9, abs=1e-20)
                checked += 1
        assert checked >= 3


# ---------------------------------------------------------------------------
# Transaction and irreversibility
# ---------------------------------------------------------------------------
class TestHistoryTransaction:
    @staticmethod
    def _snapshot(pairs):
        return {
            d.mat_id: {
                name: f.to_numpy().copy() for name, f in d.composite_cohesive.transaction_fields
            }
            for d in pairs
        }

    def test_rejected_load_step_does_not_advance_the_history(self):
        bridge, bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        _pure, pairs, _multi = split_domains(bridge)
        before = self._snapshot(pairs)
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        set_uniform_strain(sd, sd.dims, mixed_mode_strain(bridge, bundle, pairs, True, 5e-2))
        bridge.update_history_for_domain()
        after = self._snapshot(pairs)
        # the stagger DID write trial state and coefficients ...
        assert any(np.any(after[m]["H_env_new"] > 0.0) for m in after)
        assert any(
            not np.array_equal(after[m]["B_hist_new"], before[m]["B_hist_new"]) for m in after
        )
        # ... but never the committed pair inside the step
        for m in after:
            np.testing.assert_array_equal(after[m]["B_hist"], before[m]["B_hist"])
            np.testing.assert_array_equal(after[m]["H_env"], before[m]["H_env"])
        bridge.rollback_load_step_transaction()
        restored = self._snapshot(pairs)
        for m in restored:
            for name in restored[m]:
                np.testing.assert_array_equal(restored[m][name], before[m][name])

    def test_commit_promotes_trial_and_mixity_is_monotone_across_accepted_steps(self):
        bridge, bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        _pure, pairs, _multi = split_domains(bridge)
        coh = pairs[0].composite_cohesive

        def accepted_step(eps):
            bridge.begin_load_step_transaction()
            bridge.snapshot_damage_prev_for_load_step()
            set_uniform_strain(sd, sd.dims, eps)
            bridge.update_history_for_domain()
            bridge.commit_load_step_transaction()
            np.testing.assert_array_equal(coh.B_hist.to_numpy(), coh.B_hist_new.to_numpy())
            np.testing.assert_array_equal(coh.H_env.to_numpy(), coh.H_env_new.to_numpy())
            return float(coh.B_hist.to_numpy()[0]), float(coh.H_env.to_numpy()[0])

        # step 1: mode-I dominated, past initiation -> locks a small B
        B1, H1 = accepted_step(mixed_mode_strain(bridge, bundle, pairs, False, 5e-2))
        assert H1 > 0.0 and B1 < 0.05
        # step 2: same level, rotated to a shear-heavy mix but NOT higher drive
        # along the envelope -> frozen (below/at the envelope)
        B2, H2 = accepted_step(mixed_mode_strain(bridge, bundle, pairs, True, 5e-3))
        assert (B2, H2) == (B1, H1)
        # step 3: shear-heavy AND higher drive -> ratchets up
        B3, H3 = accepted_step(mixed_mode_strain(bridge, bundle, pairs, True, 8e-2))
        assert H3 > H1 and B3 > B1
        # step 4: back to pure mode I at an even higher drive -> B must not decrease
        B4, H4 = accepted_step(mixed_mode_strain(bridge, bundle, pairs, False, 1.2e-1))
        assert H4 > H3 and B4 == B3
        # step 5: unload -> everything frozen
        B5, H5 = accepted_step(mixed_mode_strain(bridge, bundle, pairs, True, 1e-3))
        assert (B5, H5) == (B4, H4)

    def test_primary_residual_scale_reduces_composite_gc_scale_on_device(self):
        bridge, _bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        expected = 0.0
        saw_composite = False
        for domain in sd.domain_manager.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            cm = sd._pf_carrier_for(domain)
            local = 0.0
            for flag, name in (("has_spall", "PF_Spall"), ("has_asb", "PF_ASB")):
                if getattr(cm, flag, False):
                    params = getattr(cm, name).Params
                    local = max(
                        local,
                        float(params.Gc) / (float(params.c_alpha) * float(params.ell)),
                    )
            coh = sd._pf_cohesive_for(domain)
            if coh is not None:
                saw_composite = True
                local *= float(np.max(coh.gc_scale.to_numpy()))
            expected = max(expected, local)

        assert saw_composite
        assert sd.compute_pf_residual_scale() == pytest.approx(expected, rel=1e-13)


# ---------------------------------------------------------------------------
# Lipschitz
# ---------------------------------------------------------------------------
class TestLipschitz:
    def test_reduced_mass_is_assembled_and_bound_dominates_power_iteration(self):
        bridge, _bundle = build_bridge(COMBO_SMEARED, cohesive_phase_mass="reduced")
        sd = bridge._sim_data
        dims = tuple(int(v) for v in sd.dims)
        sd.damage.fill(0.18)
        bridge._damage_full.fill(0.18)
        set_uniform_strain(sd, dims, 2.5e-2 * np.eye(3))
        bridge.update_history_for_domain()

        _pure, pairs, _multi = split_domains(bridge)
        derivatives = np.concatenate(
            [domain.composite_cohesive.drive_derivative.to_numpy() for domain in pairs]
        )
        anchors = np.concatenate(
            [domain.composite_cohesive.phase_mass_anchor.to_numpy() for domain in pairs]
        )
        assert np.all(np.isfinite(derivatives))
        assert np.any(np.abs(derivatives) > 1.0e-12)
        np.testing.assert_allclose(anchors, 0.18, rtol=0.0, atol=1.0e-14)

        x = ti.field(ti.f64, shape=dims)
        y = ti.field(ti.f64, shape=dims)
        rng = np.random.default_rng(20260915)
        vector = rng.normal(size=dims)
        vector /= np.linalg.norm(vector)
        eigenvalue = 0.0
        for _ in range(40):
            x.from_numpy(vector)
            sd.PF_LHS_Het(x)
            bridge._copy_scalar_field(y, sd.Ap_pf)
            applied = y.to_numpy()
            eigenvalue = float(np.linalg.norm(applied))
            vector = applied / eigenvalue

        bound = bridge.pff_lipschitz_provider(None, None, bridge._damage_full)
        assert eigenvalue / bound <= 1.0 + 1.0e-10
        assert sd._last_pf_lipschitz_components["mass_max"] > 0.0

    def test_k0_max_is_the_per_voxel_maximum(self):
        bridge, _bundle = build_bridge(COMBO_SMEARED)
        sd = bridge._sim_data
        bridge.pff_lipschitz_provider(None, None, None)
        parts = sd._last_pf_lipschitz_components
        _pure, pairs, _multi = split_domains(bridge)
        rho_max = max(float(np.max(d.composite_cohesive.gc_scale.to_numpy())) for d in pairs)
        k0_pair = 2.0 * COMBO_SMEARED["Gc"] * COMBO_SMEARED["ell"] / math.pi * rho_max
        k0_pure = 2.0 * PURE_PF["Gc"] * PURE_PF["ell"] / (8.0 / 3.0)
        k0_multi = 2.0 * COMBO_SMEARED["Gc"] * COMBO_SMEARED["ell"] / math.pi
        expected = max(k0_pair, k0_pure, k0_multi)
        assert parts["k0_max"] == pytest.approx(expected, rel=1e-13)
        assert k0_pair == expected, "fixture must let a pair boxel own k0_max"

    def test_bound_moves_by_exactly_the_composite_family_difference(self):
        results = {}
        for label, block in (("smeared", COMBO_SMEARED), ("wu", COMBO_WU)):
            bridge, _bundle = build_bridge(block)
            sd = bridge._sim_data
            # zero strain: H = 0 everywhere, so K_mass clamps to its floor on
            # every voxel and only k0 separates the two families.
            results[label] = (
                bridge.pff_lipschitz_provider(None, None, None),
                dict(sd._last_pf_lipschitz_components),
                bridge,
            )
        b_s, p_s, br_s = results["smeared"]
        b_w, p_w, _br_w = results["wu"]
        assert p_s["rho_D"] == p_w["rho_D"]
        assert p_s["mass_max"] == p_w["mass_max"]
        _pure, pairs, _multi = split_domains(br_s)
        rho_max = max(float(np.max(d.composite_cohesive.gc_scale.to_numpy())) for d in pairs)
        k0_s = 2.0 * COMBO_SMEARED["Gc"] * COMBO_SMEARED["ell"] / math.pi * rho_max
        k0_w = 2.0 * COMBO_WU["Gc"] * COMBO_WU["ell"] / math.pi
        assert p_s["k0_max"] == pytest.approx(k0_s, rel=1e-13)
        assert p_w["k0_max"] == pytest.approx(k0_w, rel=1e-13)
        assert (b_s - b_w) == pytest.approx(p_s["safety"] * (k0_s - k0_w) * p_s["rho_D"], rel=1e-11)


# ---------------------------------------------------------------------------
# Fail-closed
# ---------------------------------------------------------------------------
class TestFailClosed:
    def test_homogeneous_pf_assembly_is_rejected(self):
        # same (Gc, ell) on the pure phases -> MDM tags the PFF set 'hom'
        same = {
            "Gc": COMBO_SMEARED["Gc"],
            "ell": COMBO_SMEARED["ell"],
            "xi": 1.0,
            "a1": 1.0,
            "a2": 0.0,
            "kappa": 1.0e-8,
        }
        with pytest.raises(ValueError, match="heterogeneous PF assembly"):
            build_bridge(COMBO_SMEARED, pure_pf=same)
