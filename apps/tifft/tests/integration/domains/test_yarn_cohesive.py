"""Yarn transverse cohesive plane on the live lattice.

Pure anisotropic WARP (fibers x, crack normal y) and WEFT (fibers y, crack
normal x) yarns next to an isotropic matrix, no composite boxels. The yarn
kernels rebuild the plane's operators on the device from the material's
``apply_C`` and a per-voxel normal provider; these tests pin them against the
host route (``pure_voxel_operators`` + ``cohesive_boxel_response``), the
composite family's invariants (``Apply_C_deps ≡ Calc_Stress``, symmetry,
positivity, surrogates), the drive / contact / nucleation semantics, the
load-step transaction, the Lipschitz bound and the phase-field assembly.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.
# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

import math

import numpy as np
import pytest
import taichi as ti
from yarn_cohesive_deck import (
    DIMS,
    I3,
    MATRIX_PF,
    SIGMA_N,
    SPACING,
    YARN,
    YARN_PF,
    as_numpy,
    build_bridge,
    fill_like,
    first_ijk,
    host_ref,
    matrix_domain,
    matrix_material,
    set_uniform_strain,
    transversely_isotropic_C4,
    voxel_mask,
    yarn_configs,
    yarn_domains,
    yarn_material,
)

from ticonstit.CompositeCohesive import (
    cohesive_a1,
    cohesive_boxel_response,
    decide_contact_and_jump,
    effective_penalty_stiffness,
    interface_secant_stiffness,
    interface_traction_split,
    mixed_mode_fracture_energy,
    mixed_mode_strength,
)
from ticonstit.CompositeCohesive import (
    gc_scale as gc_scale_of,
)
from ticonstit.PFF.UniPF_Frac import degradation_host
from ticonstit.utils.elastic_tensor import tensor4_to_voigt_pattern1
from tifft.domains import PHYS_PFF
from tifft.domains.composite_boxel_fields import unravel_flat_indices
from tifft.domains.yarn_cohesive_fields import voxel_extent_along
from tifft.Sim_managers.config.schema import MaterialConfig


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
class TestRegistration:
    def test_yarn_domains_carry_the_record_and_the_matrix_does_not(self):
        bridge = build_bridge()
        yarns = yarn_domains(bridge)
        assert sorted(d.mat_id for d in yarns) == [1, 2]
        assert matrix_domain(bridge).yarn_cohesive is None
        assert all(d.composite_cohesive is None for d in bridge._dm.domains)
        for d in yarns:
            coh = d.yarn_cohesive
            assert d.phys_flags & PHYS_PFF and d.pf_assembly == "het"
            n_expected = np.array([0.0, 1.0, 0.0]) if d.mat_id == 1 else np.array([1.0, 0.0, 0.0])
            np.testing.assert_array_equal(coh.normal_unit, n_expected)
            # default: one plane per voxel across the extent along n
            assert coh.eta_Gamma == 1.0 / voxel_extent_along(n_expected, SPACING)
            ops, eta, K_n, K_s = host_ref(bridge, d)
            assert coh.K_n_ref == K_n and coh.K_s_ref == K_s
            np.testing.assert_array_equal(coh.acoustic_ref, ops.acoustic_eff)
            p = coh.params
            assert p["kappa_Gamma"] == YARN_PF["kappa"] / 100.0 and p["beta"] == 100.0
            assert p["sigma_s"] == p["sigma_n"] == SIGMA_N
            assert p["G_IIc"] == p["G_Ic"] == YARN_PF["Gc"] and p["bk_eta"] == 1.0
            assert p["c_alpha"] == math.pi and p["ell"] == YARN_PF["ell"]
            rho0 = gc_scale_of(eta, p["ell"], p["c_alpha"], p["G_Ic"], p["G_Ic"])
            a1_0 = cohesive_a1(K_n, p["G_Ic"], SIGMA_N)
            np.testing.assert_array_equal(coh.gc_scale.to_numpy(), np.full(d.n_voxels, rho0))
            np.testing.assert_array_equal(coh.a1.to_numpy(), np.full(d.n_voxels, a1_0))
            assert not np.any(coh.contact_state.to_numpy())
            assert not np.any(coh.H_env.to_numpy()) and not np.any(coh.B_hist_new.to_numpy())
        # the two yarns see different voxel extents along their normals
        etas = {d.mat_id: d.yarn_cohesive.eta_Gamma for d in yarns}
        assert etas[1] == 1.0 / SPACING[1] and etas[2] == 1.0 / SPACING[0]

    def test_crack_spacing_knob_overrides_the_voxel_extent(self):
        bridge = build_bridge(yarn_configs({"crack_spacing": 0.25, "beta": 50.0, "sigma_s": 9.0}))
        for d in yarn_domains(bridge):
            coh = d.yarn_cohesive
            assert coh.eta_Gamma == 4.0 and coh.beta == 50.0
            assert (
                coh.params["sigma_s"] == 9.0
                and coh.params["kappa_Gamma"] == YARN_PF["kappa"] / 50.0
            )

    def test_decks_without_the_block_get_no_record(self):
        plain = {
            "Gc": YARN_PF["Gc"],
            "ell": YARN_PF["ell"],
            "xi": 1.0,
            "a1": 1.0,
            "a2": 0.0,
            "kappa": 1.0e-8,
        }
        configs = [matrix_material(MATRIX_PF)]
        for mid, a in ((1, (1.0, 0.0, 0.0)), (2, (0.0, 1.0, 0.0))):
            C4 = transversely_isotropic_C4(np.asarray(a), **YARN)
            configs.append(
                MaterialConfig.model_validate(
                    {
                        "id": mid,
                        "type": "Elastic",
                        "Elastic": {
                            "model": "anisotropic",
                            "C_voigt": tensor4_to_voigt_pattern1(C4).tolist(),
                            "rho": 1.0,
                        },
                        "PF_model": {"pf_type": "spall", "params": plain},
                    }
                )
            )
        bridge = build_bridge(configs)
        sd = bridge._sim_data
        assert yarn_domains(bridge) == []
        assert all(sd._pf_cohesive_for(d) is None for d in bridge._dm.domains)


# ---------------------------------------------------------------------------
# Mechanics
# ---------------------------------------------------------------------------
class TestMechanics:
    @staticmethod
    def _random_strain(seed: int = 3) -> np.ndarray:
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(3, 3)) * 1e-3
        return 0.5 * (a + a.T)

    def test_stress_matches_the_host_pure_voxel_condensation(self):
        bridge = build_bridge()
        sd = bridge._sim_data
        eps = self._random_strain()
        set_uniform_strain(sd, eps)
        bridge.snapshot_stress_all_domains()
        stress = sd.stress.to_numpy()
        checked = 0
        for d in yarn_domains(bridge):
            ops, eta, K_n, K_s = host_ref(bridge, d)
            K = interface_secant_stiffness(ops.normal, K_n, K_s, 1.0, False)  # phi = 0, tension
            sigma, _delta, _t = cohesive_boxel_response(ops, eta_Gamma=eta, K_Gamma=K, strain=eps)
            idx = np.asarray(d.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, tuple(sd.dims))
            for ijk in zip(i, j, k, strict=True):
                np.testing.assert_allclose(
                    stress[ijk], sigma, rtol=1e-9, atol=1e-12 * np.abs(sigma).max()
                )
                checked += 1
            # the plane relieves the stress relative to the exact yarn: the
            # transverse normal component drops, the yarn is NOT the pure C:eps
            sig_exact = np.einsum("ijkl,kl->ij", ops.C_eff_tensor, eps)
            assert not np.allclose(sigma, sig_exact, rtol=1e-6)
        assert checked >= 8
        sd.Calc_Stress(sd.res1, sd.res2)
        res = as_numpy(sd.res1)
        mask = voxel_mask(sd, yarn_domains(bridge))
        np.testing.assert_allclose(res[mask], stress[mask], rtol=1e-12, atol=1e-14)
        # the matrix keeps its scalar path: g(0) C:eps exactly
        mm = voxel_mask(sd, [matrix_domain(bridge)])
        E, nu = 5.0e3, 0.3
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        sig_m = lam * np.trace(eps) * I3 + 2.0 * mu * eps
        np.testing.assert_allclose(
            res[mm], np.broadcast_to(sig_m, res[mm].shape), rtol=1e-12, atol=1e-14
        )

    def test_tangent_equals_stress_and_operator_is_symmetric_positive(self):
        bridge = build_bridge()
        sd = bridge._sim_data
        dims = tuple(sd.dims)
        rng = np.random.default_rng(11)
        mask = voxel_mask(sd, yarn_domains(bridge))
        assert mask.any()

        def sym_field():
            a = rng.normal(size=(*dims, 3, 3)) * 1e-3
            return 0.5 * (a + np.swapaxes(a, -1, -2))

        x = sym_field()
        y = sym_field()
        sd.damage.fill(0.3)  # a partially degraded plane, frozen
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
        np.testing.assert_allclose(Ax[mask], np.swapaxes(Ax[mask], -1, -2), rtol=1e-12, atol=1e-14)

    def test_open_plane_relieves_only_its_normal_and_keeps_the_fiber_modulus(self):
        bridge = build_bridge()
        sd = bridge._sim_data
        dims = tuple(sd.dims)
        warp = next(d for d in yarn_domains(bridge) if d.mat_id == 1)
        ops, _eta, _K_n, _K_s = host_ref(bridge, warp)
        mask = voxel_mask(sd, [warp])
        sd.damage.fill(1.0)  # fully open plane (w = kappa_Gamma)
        for direction, relieved in (((0.0, 1.0, 0.0), True), ((1.0, 0.0, 0.0), False)):
            a = np.asarray(direction)
            field = np.zeros((*dims, 3, 3))
            field[...] = 1e-3 * np.outer(a, a)
            sd.Apply_C_deps(fill_like(sd, field), sd.res1, sd.res2)
            res = as_numpy(sd.res1)[mask]
            exact = np.einsum("ijkl,kl->ij", ops.C_eff_tensor, 1e-3 * np.outer(a, a))
            ratio = float(np.mean(np.einsum("vij,i,j->v", res, a, a))) / float(a @ exact @ a)
            if relieved:
                assert ratio < 5e-3  # crack-normal traction collapses (residual only)
            else:
                # fiber direction: the plane cannot relieve an in-plane strain
                # beyond the Poisson coupling to the freed normal
                assert ratio > 0.9 * (1.0 - YARN["nu_LT"] ** 2 * YARN["E_T"] / YARN["E_L"])

    def test_undamaged_and_floor_surrogates_act_on_the_plane_only(self):
        bridge = build_bridge()
        sd = bridge._sim_data
        dims = tuple(sd.dims)
        eps = self._random_strain(5)
        field = np.zeros((*dims, 3, 3))
        field[...] = eps
        mask = voxel_mask(sd, yarn_domains(bridge))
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
        np.testing.assert_allclose(undamaged[mask], intact[mask], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(floored_one[mask], intact[mask], rtol=1e-12, atol=1e-14)
        assert not np.allclose(exact[mask], intact[mask], rtol=1e-3)


# ---------------------------------------------------------------------------
# Drive, contact, mode mix
# ---------------------------------------------------------------------------
class TestDriveAndState:
    def test_normal_tension_drives_and_compression_makes_contact(self):
        bridge = build_bridge()
        sd = bridge._sim_data
        for d in yarn_domains(bridge):
            coh = d.yarn_cohesive
            ops, eta, K_n, K_s = host_ref(bridge, d)
            n = ops.normal
            ijk = first_ijk(sd, d)
            dof = int(sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()[ijk])
            assert dof >= 0
            H_by_sign = {}
            for sign in (+1.0, -1.0):
                eps = sign * 2.0e-3 * np.outer(n, n)
                set_uniform_strain(sd, eps)
                sd.History.fill(0.0)
                bridge.update_history_for_domain()
                H = float(sd.History.to_numpy()[dof])
                H_by_sign[sign] = H
                contact = int(coh.contact_state.to_numpy()[0])
                K_open = interface_secant_stiffness(n, K_n, K_s, 1.0, False)
                _s, delta_open, _t = cohesive_boxel_response(
                    ops, eta_Gamma=eta, K_Gamma=K_open, strain=eps
                )
                if sign > 0:
                    assert contact == 0 and float(delta_open @ n) > 0.0
                    t_n_pos, t_s, psi0 = interface_traction_split(
                        delta_open, n, K_n, K_s, 1.0, False
                    )
                    assert pytest.approx(eta * psi0, rel=1e-9) == H and H > 0.0
                    # the yarn frames are axis-aligned: a normal strain on the
                    # transverse plane is pure mode I (shear at roundoff)
                    assert t_s <= 1e-9 * t_n_pos
                    assert float(coh.B_hist_new.to_numpy()[0]) == pytest.approx(0.0, abs=1e-12)
                else:
                    assert contact == 1 and float(delta_open @ n) < 0.0
                    K_c = interface_secant_stiffness(n, K_n, K_s, 1.0, True)
                    _s, delta_c, _t = cohesive_boxel_response(
                        ops, eta_Gamma=eta, K_Gamma=K_c, strain=eps
                    )
                    t_n_pos, t_s, psi0 = interface_traction_split(delta_c, n, K_n, K_s, 1.0, True)
                    assert t_n_pos == 0.0
                    assert pytest.approx(eta * psi0, rel=1e-9, abs=1e-20) == H
            assert H_by_sign[-1.0] < 1e-12 * H_by_sign[+1.0]

    def test_fiber_direction_loading_drives_the_weft_plane_much_harder_than_the_warp(self):
        """eps = e a⊗a along x. WARP (n = y) sees only the C_xxyy Poisson
        coupling; WEFT (n = x) sees the full transverse modulus."""
        bridge = build_bridge()
        sd = bridge._sim_data
        eps = 1.0e-3 * np.outer(I3[0], I3[0])
        set_uniform_strain(sd, eps)
        sd.History.fill(0.0)
        bridge.update_history_for_domain()
        H_field = sd.History.to_numpy()
        dofs = sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()
        H = {}
        for d in yarn_domains(bridge):
            ops, eta, K_n, K_s = host_ref(bridge, d)
            K = interface_secant_stiffness(ops.normal, K_n, K_s, 1.0, False)
            _s, delta, _t = cohesive_boxel_response(ops, eta_Gamma=eta, K_Gamma=K, strain=eps)
            _tn, _ts, psi0 = interface_traction_split(delta, ops.normal, K_n, K_s, 1.0, False)
            got = float(H_field[dofs[first_ijk(sd, d)]])
            assert got == pytest.approx(eta * psi0, rel=1e-9)
            H[d.mat_id] = got
        # WEFT sees C_TT eps on its plane, WARP only the C_xxyy Poisson coupling;
        # the penalty series and the different eta (voxel extent along n)
        # temper the raw modulus ratio, but an order of magnitude survives.
        assert H[2] > 5.0 * H[1] > 0.0

    def test_nucleation_is_exactly_at_the_plane_strength(self):
        """|t| = f_t(B): the PF residual changes sign there, yarn by yarn."""
        bridge = build_bridge()
        sd = bridge._sim_data
        # a strain that is NOT symmetric under the WARP<->WEFT frame swap, so
        # the two planes carry different tractions
        eps_unit = np.diag([1.0, 0.3, 0.1]) * 1e-3
        tractions = {}
        for d in yarn_domains(bridge):
            ops, eta, K_n, K_s = host_ref(bridge, d)
            K = interface_secant_stiffness(ops.normal, K_n, K_s, 1.0, False)
            _s, _d, t = cohesive_boxel_response(ops, eta_Gamma=eta, K_Gamma=K, strain=eps_unit)
            tractions[d.mat_id] = float(np.linalg.norm(t))
        t_max = max(tractions.values())
        t_min = min(tractions.values())
        assert t_min < 0.9 * t_max, "fixture must separate the two yarns' tractions"
        mask = voxel_mask(sd, yarn_domains(bridge))
        for factor, expect_growth in ((0.97, False), (1.03, True)):
            set_uniform_strain(sd, factor * SIGMA_N / t_max * eps_unit)
            bridge.update_history_for_domain()
            b = bridge.pff_rhs_builder(None, None, bridge._damage_full).to_numpy()
            if expect_growth:
                assert np.any(b[mask] > 0.0)
            else:
                assert np.all(b[mask] <= 0.0)
        # only the yarn whose |t| crossed f_t has initiated
        initiated = {
            d.mat_id: np.any(d.yarn_cohesive.H_env_new.to_numpy() > 0.0)
            for d in yarn_domains(bridge)
        }
        assert initiated[max(tractions, key=tractions.get)]
        assert not initiated[min(tractions, key=tractions.get)]


# ---------------------------------------------------------------------------
# Kernel == host reference beyond phi = 0 / tension
# ---------------------------------------------------------------------------
class TestKernelMatchesHost:
    def test_damaged_contact_stress_and_post_nucleation_coefficients_match_host(self):
        """A non-neutral plane (BK active), loaded past initiation in mixed mode,
        then compressed with shear at phi = 0.6: the per-voxel (a1, gc_scale)
        after nucleation, the contact decision at w < 1, and the stress in the
        decided state all match the ticonstit host route."""
        bridge = build_bridge(yarn_configs({"G_IIc": 0.05, "sigma_s": 8.0}))
        sd = bridge._sim_data
        warp = next(d for d in yarn_domains(bridge) if d.mat_id == 1)
        coh = warp.yarn_cohesive
        P = bridge._materials[1].PF_Spall.Params
        ops, eta, K_n, K_s = host_ref(bridge, warp)
        n = ops.normal
        t = np.array([1.0, 0.0, 0.0])
        p = coh.params
        ijk = first_ijk(sd, warp)
        # (1) mixed-mode tension past initiation
        eps_t = 8e-2 * (np.outer(n, n) + 0.75 * (np.outer(n, t) + np.outer(t, n)))
        set_uniform_strain(sd, eps_t)
        sd.History.fill(0.0)
        bridge.update_history_for_domain()
        B = float(coh.B_hist_new.to_numpy()[0])
        assert 0.0 < B < 1.0 and float(coh.H_env_new.to_numpy()[0]) > 0.0
        f_t = mixed_mode_strength(B, p["sigma_n"], p["sigma_s"])
        G_c = mixed_mode_fracture_energy(B, p["G_Ic"], p["G_IIc"], p["bk_eta"])
        K_eff = effective_penalty_stiffness(B, K_n, K_s)
        assert G_c != p["G_Ic"] and f_t != p["sigma_n"]
        assert float(coh.a1.to_numpy()[0]) == pytest.approx(cohesive_a1(K_eff, G_c, f_t), rel=1e-12)
        assert float(coh.gc_scale.to_numpy()[0]) == pytest.approx(
            gc_scale_of(eta, p["ell"], p["c_alpha"], G_c, p["G_Ic"]), rel=1e-12
        )
        # (2) compression + shear at phi = 0.6: contact decided at the damaged w
        eps_c = -3e-3 * np.outer(n, n) + 1e-3 * (np.outer(n, t) + np.outer(t, n))
        sd.damage.fill(0.6)
        set_uniform_strain(sd, eps_c)
        bridge.update_history_for_domain()
        assert int(coh.contact_state.to_numpy()[0]) == 1
        a1 = float(coh.a1.to_numpy()[0])
        w = float(degradation_host(0.6, p["kappa_Gamma"], P.m, a1, P.a2, P.a3))
        assert 0.0 < w < 1.0
        t_L = ops.H.reshape(3, 9) @ eps_c.reshape(9)
        contact, _delta = decide_contact_and_jump(n, ops.acoustic_eff, eta, K_n, K_s, w, t_L)
        assert contact == 1
        K = interface_secant_stiffness(n, K_n, K_s, w, True)
        sigma, _d, _t = cohesive_boxel_response(ops, eta_Gamma=eta, K_Gamma=K, strain=eps_c)
        bridge.snapshot_stress_all_domains()
        np.testing.assert_allclose(
            sd.stress.to_numpy()[ijk], sigma, rtol=1e-9, atol=1e-12 * np.abs(sigma).max()
        )
        sd.Calc_Stress(sd.res1, sd.res2)
        np.testing.assert_allclose(
            as_numpy(sd.res1)[ijk], sigma, rtol=1e-9, atol=1e-12 * np.abs(sigma).max()
        )
        # the normal block is undegraded in contact: the open secant would differ
        K_open = interface_secant_stiffness(n, K_n, K_s, w, False)
        sigma_open, _d, _t = cohesive_boxel_response(
            ops, eta_Gamma=eta, K_Gamma=K_open, strain=eps_c
        )
        assert not np.allclose(sigma_open, sigma, rtol=1e-6)


# ---------------------------------------------------------------------------
# Load-step transaction
# ---------------------------------------------------------------------------
class TestHistoryTransaction:
    @staticmethod
    def _snapshot(yarns):
        return {
            d.mat_id: {name: f.to_numpy().copy() for name, f in d.yarn_cohesive.transaction_fields}
            for d in yarns
        }

    @staticmethod
    def _load(bridge, mix: bool, level: float) -> np.ndarray:
        d = next(x for x in yarn_domains(bridge) if x.mat_id == 1)
        n = d.yarn_cohesive.normal_unit
        t = np.array([1.0, 0.0, 0.0])  # fiber-parallel shear on the WARP plane
        eps = np.outer(n, n)
        if mix:
            eps = eps + 1.5 * 0.5 * (np.outer(n, t) + np.outer(t, n))
        return level * eps

    def test_rejected_load_step_does_not_advance_the_history(self):
        # non-neutral plane so gc_scale actually moves with the mixity
        bridge = build_bridge(yarn_configs({"G_IIc": 0.05}))
        sd = bridge._sim_data
        yarns = yarn_domains(bridge)
        before = self._snapshot(yarns)
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        set_uniform_strain(sd, self._load(bridge, True, 5e-2))
        bridge.update_history_for_domain()
        after = self._snapshot(yarns)
        assert any(np.any(after[m]["H_env_new"] > 0.0) for m in after)
        assert any(not np.array_equal(after[m]["gc_scale"], before[m]["gc_scale"]) for m in after)
        for m in after:
            np.testing.assert_array_equal(after[m]["B_hist"], before[m]["B_hist"])
            np.testing.assert_array_equal(after[m]["H_env"], before[m]["H_env"])
        # a compressive stagger inside the same step flips the contact switch
        set_uniform_strain(sd, -self._load(bridge, False, 5e-2))
        bridge.update_history_for_domain()
        after2 = self._snapshot(yarns)
        assert np.any(after2[1]["contact_state"] == 1)
        bridge.rollback_load_step_transaction()
        restored = self._snapshot(yarns)
        for m in restored:
            for name in restored[m]:
                np.testing.assert_array_equal(restored[m][name], before[m][name])

    def test_primary_residual_scale_tracks_mode_mix_and_candidate_restore(self):
        bridge = build_bridge(yarn_configs({"G_IIc": 0.05}))
        sd = bridge._sim_data
        baseline = bridge.pff_residual_scale_provider(None, None, None)
        baseline_generation = bridge._pf_a0_generation
        assert bridge._pf_a0_cache_generation == baseline_generation
        assert bridge.pff_residual_scale_provider(None, None, None) == baseline
        assert bridge._pf_a0_cache_generation == baseline_generation

        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        bridge.begin_candidate_checkpoint()
        set_uniform_strain(sd, self._load(bridge, True, 5e-2))
        bridge.update_history_for_domain()
        assert bridge._pf_a0_generation == baseline_generation + 1
        mixed = bridge.pff_residual_scale_provider(None, None, None)
        assert mixed == pytest.approx(sd.compute_pf_residual_scale(), rel=1e-13)
        assert mixed > baseline

        bridge.restore_candidate_checkpoint()
        restored = bridge.pff_residual_scale_provider(None, None, None)
        assert restored == pytest.approx(sd.compute_pf_residual_scale(), rel=1e-13)
        assert restored == pytest.approx(baseline, rel=1e-13)
        bridge.rollback_load_step_transaction()

    @pytest.mark.parametrize(("ti_type", "rel"), [(ti.f64, 1e-13), (ti.f32, 2e-6)])
    def test_primary_residual_scale_includes_yarn_gc_scale(self, ti_type, rel):
        bridge = build_bridge(yarn_configs({"G_IIc": 0.05}), ti_type=ti_type)
        sd = bridge._sim_data
        expected = 0.0
        saw_yarn = False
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
                saw_yarn = True
                local *= float(np.max(coh.gc_scale.to_numpy()))
            expected = max(expected, local)

        assert saw_yarn
        assert sd.compute_pf_residual_scale() == pytest.approx(expected, rel=rel)

    def test_primary_residual_scale_device_reduction_rejects_nan(self):
        bridge = build_bridge(yarn_configs({"G_IIc": 0.05}))
        sd = bridge._sim_data
        coh = next(d for d in yarn_domains(bridge) if d.mat_id == 1).yarn_cohesive
        gc_scale = coh.gc_scale.to_numpy()
        gc_scale[0] = np.nan
        coh.gc_scale.from_numpy(gc_scale)

        with pytest.raises(RuntimeError, match="found non-finite gc_scale"):
            sd.compute_pf_residual_scale()

    def test_commit_promotes_trial_and_mixity_is_monotone_across_accepted_steps(self):
        bridge = build_bridge()
        sd = bridge._sim_data
        coh = next(d for d in yarn_domains(bridge) if d.mat_id == 1).yarn_cohesive

        def accepted_step(eps):
            bridge.begin_load_step_transaction()
            bridge.snapshot_damage_prev_for_load_step()
            set_uniform_strain(sd, eps)
            bridge.update_history_for_domain()
            bridge.commit_load_step_transaction()
            np.testing.assert_array_equal(coh.B_hist.to_numpy(), coh.B_hist_new.to_numpy())
            np.testing.assert_array_equal(coh.H_env.to_numpy(), coh.H_env_new.to_numpy())
            return float(coh.B_hist.to_numpy()[0]), float(coh.H_env.to_numpy()[0])

        B1, H1 = accepted_step(self._load(bridge, False, 5e-2))
        assert H1 > 0.0 and B1 < 0.05
        B2, H2 = accepted_step(self._load(bridge, True, 5e-3))
        assert (B2, H2) == (B1, H1)
        B3, H3 = accepted_step(self._load(bridge, True, 8e-2))
        assert H3 > H1 and B3 > B1
        # step 4: back to pure mode I at a drive ABOVE the mixed envelope
        # (H ~ level^2; the shear leg of step 3 carried K_s |delta_t|^2) ->
        # H ratchets, B must not decrease
        B4, H4 = accepted_step(self._load(bridge, False, 2.0e-1))
        assert H4 > H3 and B4 == B3
        B5, H5 = accepted_step(self._load(bridge, True, 1e-3))
        assert (B5, H5) == (B4, H4)


# ---------------------------------------------------------------------------
# Lipschitz
# ---------------------------------------------------------------------------
class TestLipschitz:
    def test_k0_max_is_the_per_voxel_maximum_over_yarn_and_matrix(self):
        bridge = build_bridge()
        sd = bridge._sim_data
        bridge.pff_lipschitz_provider(None, None, None)
        parts = sd._last_pf_lipschitz_components
        rho_max = max(
            float(np.max(d.yarn_cohesive.gc_scale.to_numpy())) for d in yarn_domains(bridge)
        )
        k0_yarn = 2.0 * YARN_PF["Gc"] * YARN_PF["ell"] / math.pi * rho_max
        k0_matrix = 2.0 * MATRIX_PF["Gc"] * MATRIX_PF["ell"] / (8.0 / 3.0)
        assert parts["k0_max"] == pytest.approx(max(k0_yarn, k0_matrix), rel=1e-13)
        assert k0_yarn > k0_matrix, "fixture must let a yarn own k0_max"


# ---------------------------------------------------------------------------
# Oblique normal, isotropic carrier, crack spacing on the lattice
# ---------------------------------------------------------------------------
class TestObliqueNormalAndIsotropicCarrier:
    NORMAL = (0.6, 0.8, 0.0)
    SPACING_C = 0.3

    def _configs(self):
        iso_yarn = MaterialConfig.model_validate(
            {
                "id": 1,
                "type": "Elastic",
                "Elastic": {"E": 2.0e4, "nu": 0.3, "rho": 1.0},
                "PF_model": {
                    "pf_type": "spall",
                    "params": {
                        **YARN_PF,
                        "yarn_cohesive": {
                            "normal": list(self.NORMAL),
                            "sigma_n": SIGMA_N,
                            "crack_spacing": self.SPACING_C,
                        },
                    },
                },
            }
        )
        weft = yarn_material(2, (0.0, 1.0, 0.0), self.NORMAL, YARN_PF, {"crack_spacing": 0.3})
        return [matrix_material(MATRIX_PF), iso_yarn, weft]

    def test_registration_stress_and_tangent_match_the_host_route(self):
        bridge = build_bridge(self._configs())
        sd = bridge._sim_data
        eps = TestMechanics._random_strain(7)
        set_uniform_strain(sd, eps)
        bridge.snapshot_stress_all_domains()
        stress = sd.stress.to_numpy()
        for d in yarn_domains(bridge):
            coh = d.yarn_cohesive
            np.testing.assert_allclose(coh.normal_unit, np.asarray(self.NORMAL), rtol=1e-15)
            assert coh.eta_Gamma == 1.0 / self.SPACING_C
            ops, eta, K_n, K_s = host_ref(bridge, d)
            assert coh.K_n_ref == K_n
            # device seed through the providers == host reference seed
            np.testing.assert_allclose(
                coh.a1.to_numpy(), cohesive_a1(K_n, coh.params["G_Ic"], SIGMA_N), rtol=1e-12
            )
            K = interface_secant_stiffness(ops.normal, K_n, K_s, 1.0, False)
            sigma, _d, _t = cohesive_boxel_response(ops, eta_Gamma=eta, K_Gamma=K, strain=eps)
            idx = np.asarray(d.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, tuple(sd.dims))
            np.testing.assert_allclose(
                stress[i, j, k],
                np.broadcast_to(sigma, (idx.size, 3, 3)),
                rtol=1e-9,
                atol=1e-12 * np.abs(sigma).max(),
            )
        # Apply_C_deps ≡ Calc_Stress with the oblique plane partially open
        dims = tuple(sd.dims)
        field = np.zeros((*dims, 3, 3))
        field[...] = eps
        sd.damage.fill(0.4)
        sd.Calc_Stress(sd.res1, sd.res2)
        cs = as_numpy(sd.res1)
        sd.Apply_C_deps(fill_like(sd, field), sd.res1, sd.res2)
        mask = voxel_mask(sd, yarn_domains(bridge))
        np.testing.assert_allclose(as_numpy(sd.res1)[mask], cs[mask], rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# Fixed-normal constants vs per-voxel rebuild (the ti.static switch)
# ---------------------------------------------------------------------------
class TestProviderPaths:
    @staticmethod
    def _switch_to_varying(bridge):
        """Same fields, same providers, ``normal_varies=True``: the kernels are
        re-instantiated for the new record objects and take the per-voxel
        branch of ``plane_at`` (the acoustic tensor rebuilt from ``apply_C``)."""
        from dataclasses import replace

        from tifft.domains import YarnCohesiveDomainData

        new_domains = []
        for d in bridge._dm.domains:
            coh = d.yarn_cohesive
            if coh is None:
                new_domains.append(d)
                continue
            varying = YarnCohesiveDomainData(
                normal_unit=coh.normal_unit,
                eta_Gamma=coh.eta_Gamma,
                beta=coh.beta,
                K_n_ref=coh.K_n_ref,
                K_s_ref=coh.K_s_ref,
                acoustic_ref=coh.acoustic_ref,
                params=coh.params,
                normal_varies=True,
                **dict(coh.transaction_fields),
            )
            new_domains.append(replace(d, yarn_cohesive=varying))
        bridge._dm.domains = new_domains

    @pytest.mark.bit_identity
    def test_cached_and_per_voxel_branches_are_bit_identical(self):
        bridge = build_bridge(yarn_configs({"G_IIc": 0.05, "sigma_s": 8.0}))
        sd = bridge._sim_data
        dims = tuple(sd.dims)
        yarns = yarn_domains(bridge)
        assert all(d.yarn_cohesive.normal_varies is False for d in yarns)
        # the baked constants are the device evaluation of the host reference
        for d in yarns:
            coh = d.yarn_cohesive
            np.testing.assert_allclose(coh._A_const.to_numpy(), coh.acoustic_ref, rtol=1e-13)
            assert coh._K_n_const == pytest.approx(coh.K_n_ref, rel=1e-13)
        rng = np.random.default_rng(21)
        a = rng.normal(size=(*dims, 3, 3)) * 2e-3
        x = 0.5 * (a + np.swapaxes(a, -1, -2))
        mask = voxel_mask(sd, yarns)

        def run(tag):
            sd.damage.fill(0.35)
            sd.strain.from_numpy(x)
            if sd.staggered:
                sd.strain_nr.from_numpy(x)
            sd.History.fill(0.0)
            for d in yarn_domains(bridge):
                for _name, f in d.yarn_cohesive.transaction_fields:
                    f.fill(0)
            bridge.update_history_for_domain()  # contact + trial history + a1/gc_scale
            H = sd.History.to_numpy().copy()
            state = {
                d.mat_id: {n: f.to_numpy().copy() for n, f in d.yarn_cohesive.transaction_fields}
                for d in yarn_domains(bridge)
            }
            sd.Calc_Stress(sd.res1, sd.res2)
            stress = as_numpy(sd.res1)
            sd.Apply_C_deps(fill_like(sd, x), sd.res1, sd.res2)
            tangent = as_numpy(sd.res1)
            return H, state, stress[mask], tangent[mask]

        H_c, state_c, s_c, t_c = run("cached")
        self._switch_to_varying(bridge)
        assert all(d.yarn_cohesive.normal_varies is True for d in yarn_domains(bridge))
        H_v, state_v, s_v, t_v = run("varying")
        np.testing.assert_array_equal(s_v, s_c)
        np.testing.assert_array_equal(t_v, t_c)
        np.testing.assert_array_equal(H_v, H_c)
        for m in state_c:
            for name in state_c[m]:
                np.testing.assert_array_equal(state_v[m][name], state_c[m][name])
        # and the state is not trivial: contact and mixity both moved somewhere
        assert any(np.any(state_c[m]["contact_state"] == 1) for m in state_c)
        assert any(np.any(state_c[m]["B_hist_new"] > 0.0) for m in state_c)


# ---------------------------------------------------------------------------
# Miehe matrix next to cohesive tows
# ---------------------------------------------------------------------------
class TestMieheMatrixNeighbour:
    def test_matrix_runs_the_spectral_pair_while_the_tows_keep_the_plane(self):
        """A spectral (Miehe) matrix cracks under pure shear while the tows keep their planes."""
        matrix = MaterialConfig.model_validate(
            {
                "id": 0,
                "type": "Elastic",
                "Elastic": {"E": 5.0e3, "nu": 0.3, "rho": 1.0},
                "PF_model": {
                    "pf_type": "spectral",
                    "mechanical_degradation": "spectral",
                    "params": dict(MATRIX_PF),
                },
            }
        )
        configs = [matrix, *yarn_configs()[1:]]
        bridge = build_bridge(configs)
        sd = bridge._sim_data
        cm0 = bridge._materials[0]
        assert callable(getattr(cm0, "eval_spectral_pf", None))
        assert sorted(d.mat_id for d in yarn_domains(bridge)) == [1, 2]
        assert matrix_domain(bridge).yarn_cohesive is None
        # pure shear: the Miehe matrix stores a positive drive, the tows'
        # planes see their own (shear-dominated) traction
        gamma = 4.0e-3
        eps = 0.5 * gamma * (np.outer(I3[0], I3[1]) + np.outer(I3[1], I3[0]))
        set_uniform_strain(sd, eps)
        sd.History.fill(0.0)
        bridge.update_history_for_domain()
        H = sd.History.to_numpy()
        dofs = sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()
        H_matrix = float(H[dofs[first_ijk(sd, matrix_domain(bridge))]])
        E, nu = 5.0e3, 0.3
        mu = E / (2.0 * (1.0 + nu))
        # Miehe psi+ under pure shear: the one positive principal strain gamma/2
        assert H_matrix == pytest.approx(mu * (0.5 * gamma) ** 2, rel=1e-9)
        for d in yarn_domains(bridge):
            assert float(H[dofs[first_ijk(sd, d)]]) > 0.0
        # the mechanics of both populations run: stress is finite and the
        # matrix voxels follow the spectral snapshot, the tows the plane route
        bridge.snapshot_stress_all_domains()
        stress = sd.stress.to_numpy()
        assert np.all(np.isfinite(stress))
        sig_shear = 2.0 * mu * eps
        np.testing.assert_allclose(
            stress[first_ijk(sd, matrix_domain(bridge))], sig_shear, rtol=1e-9, atol=1e-12 * mu
        )


# crack_density mode
# ---------------------------------------------------------------------------
class TestCrackDensityMode:
    @pytest.mark.bit_identity
    def test_default_is_the_voxel_band_bit_for_bit(self):
        """'voxel_band' (default) == the original family: the same record numbers
        and the same stress as an explicit crack_spacing equal to the voxel extent."""
        default = build_bridge()
        sd_d = default._sim_data
        eps = TestMechanics._random_strain(13)
        set_uniform_strain(sd_d, eps)
        sd_d.Calc_Stress(sd_d.res1, sd_d.res2)
        stress_d = as_numpy(sd_d.res1)
        recs_d = {
            d.mat_id: (d.yarn_cohesive.eta_Gamma, d.yarn_cohesive.K_n_ref, d.yarn_cohesive.K_s_ref)
            for d in yarn_domains(default)
        }
        assert all(
            d.yarn_cohesive.params["crack_density"] == "voxel_band" for d in yarn_domains(default)
        )
        # explicit spacing = voxel extent along each normal (WARP n=y -> h_y, WEFT n=x -> h_x)
        explicit = build_bridge(
            [
                matrix_material(MATRIX_PF),
                yarn_material(
                    1, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), YARN_PF, {"crack_spacing": SPACING[1]}
                ),
                yarn_material(
                    2, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), YARN_PF, {"crack_spacing": SPACING[0]}
                ),
            ]
        )
        sd_e = explicit._sim_data
        set_uniform_strain(sd_e, eps)
        sd_e.Calc_Stress(sd_e.res1, sd_e.res2)
        stress_e = as_numpy(sd_e.res1)
        for d in yarn_domains(explicit):
            assert d.yarn_cohesive.params["crack_density"] == "crack_spacing"
            assert (
                d.yarn_cohesive.eta_Gamma,
                d.yarn_cohesive.K_n_ref,
                d.yarn_cohesive.K_s_ref,
            ) == recs_d[d.mat_id]
        np.testing.assert_array_equal(stress_e, stress_d)

    def test_single_surface_makes_gc_pf_equal_gc_by_construction(self):
        bridge = build_bridge(yarn_configs({"crack_density": "single_surface"}))
        sd = bridge._sim_data
        for d in yarn_domains(bridge):
            coh = d.yarn_cohesive
            assert coh.params["crack_density"] == "single_surface"
            assert coh.eta_Gamma == pytest.approx(1.0 / (math.pi * YARN_PF["ell"]), rel=1e-15)
            assert coh.params["crack_spacing"] == pytest.approx(math.pi * YARN_PF["ell"], rel=1e-15)
            # rho = c_alpha ell eta G_c/G_Ic == 1 exactly at B = 0
            np.testing.assert_allclose(coh.gc_scale.to_numpy(), 1.0, rtol=1e-14)
            # and the device seed still matches the host reference at this eta
            _ops, _eta, K_n, _K_s = host_ref(bridge, d)
            np.testing.assert_allclose(
                coh.a1.to_numpy(), cohesive_a1(K_n, coh.params["G_Ic"], SIGMA_N), rtol=1e-12
            )
        # the mode is independent of the grid: both yarns share one eta although
        # their voxel extents along n differ (SPACING is anisotropic)
        etas = {d.mat_id: d.yarn_cohesive.eta_Gamma for d in yarn_domains(bridge)}
        assert etas[1] == etas[2]
        # mechanics still runs through the same kernels
        eps = TestMechanics._random_strain(17)
        set_uniform_strain(sd, eps)
        bridge.snapshot_stress_all_domains()
        assert np.all(np.isfinite(sd.stress.to_numpy()))

    def test_single_surface_and_crack_spacing_are_exclusive(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            yarn_material(
                1,
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                YARN_PF,
                {"crack_density": "single_surface", "crack_spacing": 0.3},
            )


# ---------------------------------------------------------------------------
# The assembly where every phase-field material has one (Gc, ell)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("matrix", ["equal", "elastic"])
def test_yarns_that_share_gc_and_ell_scale_their_own_gradient_term(matrix):
    """A relative change of 1e-12 in one toughness selects the heterogeneous assembly in any case,
    so the operator of equal toughnesses must be the limit of that one."""

    def image(factor):
        same = {
            "Gc": YARN_PF["Gc"],
            "ell": YARN_PF["ell"],
            "xi": 1.0,
            "a1": 1.0,
            "a2": 0.0,
            "kappa": 1.0e-8,
        }
        configs = yarn_configs(matrix_pf=same)
        if matrix == "elastic":
            configs[0] = configs[0].model_copy(update={"PF_model": None})
        raw = configs[2].model_dump(exclude_unset=True)
        raw["PF_model"]["params"]["Gc"] *= factor
        configs[2] = MaterialConfig.model_validate(raw)
        bridge = build_bridge(configs)
        assert bridge.pf_assembly_tag() == "het"
        rng = np.random.default_rng(4)
        for domain in yarn_domains(bridge):
            scale = domain.yarn_cohesive.gc_scale
            scale.from_numpy(rng.uniform(0.5, 2.0, scale.shape[0]))
        inside = bridge._dm.pff_dof_map.voxel_to_dof.to_numpy() >= 0
        x, y = ti.field(ti.f64, shape=DIMS), ti.field(ti.f64, shape=DIMS)
        x.from_numpy(np.where(inside, rng.uniform(0.0, 0.5, DIMS), 0.0))
        bridge.pff_operator_builder(None, None, bridge.pff_state_provider(0)["phi"])(y, x)
        return y.to_numpy()

    equal, near = image(1.0), image(1.0 + 1e-12)
    assert np.abs(equal).max() > 0.0
    assert np.abs(equal - near).max() <= 1e-10 * np.abs(near).max()
