"""Fiber-rupture plane on the pure WARP / WEFT yarn domains.

The device mechanics equal the ticonstit two-plane host; axial rupture
initiates at the exact predictor while transverse loading and longitudinal
shear leave the fiber plane intact; the bounded fiber solve moves ``phi_F``
only where the plane initiated. The penalty-free Wu--Nguyen axial formulation
is checked against its energy split.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

import fiber_channel_deck as chan
import numpy as np
import pytest
import yarn_cohesive_deck as yarn
from pydantic import ValidationError

from ticonstit.AxialFiberPhaseField import axial_response, axial_tensile_energy
from ticonstit.CompositeCohesive import decide_contact_and_jump
from ticonstit.CompositeCohesiveTwoPlane import (
    PlaneLaw,
    fiber_nucleation_strain,
    two_plane_operators,
    two_plane_response,
)
from ticonstit.PFF.UniPF_Frac import degradation_host
from ticonstit.utils.elastic_tensor import tensor4_to_mandel
from tifft.domains.yarn_cohesive_fields import stiffness_tensor_of
from tifft.Sim_managers.config.schema import FiberRupturePlaneParams


def _warp(bridge):
    """(domain, yarn record, fiber record, host ops, laws at w = 1) of the WARP yarn (mat 1)."""
    d = next(x for x in yarn.yarn_domains(bridge) if x.mat_id == 1)
    coh = d.yarn_cohesive
    fib = coh.fiber
    cm = bridge._materials[d.mat_id]
    C4 = stiffness_tensor_of(cm.StressModel.elastic)
    ops = two_plane_operators(C4, coh.normal_unit, fib.axis_unit)
    law_T = PlaneLaw(coh.K_n_ref, coh.K_s_ref, 1.0)
    law_F = PlaneLaw(fib.K_n_ref, fib.K_s_ref, 1.0)
    return d, coh, fib, ops, law_T, law_F


def _stagger(bridge, eps):
    sd = bridge._sim_data
    yarn.set_uniform_strain(sd, eps)
    sd.History.fill(0.0)
    bridge.update_history_for_domain()


def _accepted(bridge, eps):
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()
    _stagger(bridge, eps)
    bridge.commit_load_step_transaction()


def _degr(pf, d, a1, kappa):
    from ticonstit.PFF.UniPF_Frac import omega_host

    P = pf.Params
    return kappa + (1.0 - kappa) * float(omega_host(d, P.m, a1, P.a2, P.a3))


class TestMechanicsTwin:
    def test_calc_stress_equals_the_two_plane_host_at_frozen_state(self):
        """Random damage on both channels, both contact states: device C_box:eps == host."""
        bridge = chan.build_fiber_bridge()
        sd = bridge._sim_data
        d, coh, fib, ops, _lT, _lF = _warp(bridge)
        cm = bridge._materials[d.mat_id]
        rng = np.random.default_rng(3)
        ijk = yarn.first_ijk(sd, d)
        dof = int(sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()[ijk])
        for trial in range(4):
            eps = 1e-3 * (rng.normal(size=(3, 3)))
            eps = 0.5 * (eps + eps.T) - (0.0 if trial % 2 == 0 else 2e-3) * np.eye(3)
            # frozen damages
            dT, dF = rng.uniform(0.0, 0.8), rng.uniform(0.0, 0.8)
            dmg = sd.damage.to_numpy()
            dmg[dof] = dT
            sd.damage.from_numpy(dmg)
            fdm = fib.damage.to_numpy()
            fdm[0] = dF
            fib.damage.from_numpy(fdm)
            # History decides both contact states from this strain
            _stagger(bridge, eps)
            c_T = int(coh.contact_state.to_numpy()[0])
            c_F = int(fib.contact_state.to_numpy()[0])
            sd.Calc_Stress(sd.res1, sd.res2)
            sig_dev = yarn.as_numpy(sd.res1)[ijk]
            a1_T = float(coh.a1.to_numpy()[0])
            a1_F = float(fib.a1.to_numpy()[0])
            w_T = _degr(cm.PF_Spall, dT, a1_T, coh.params["kappa_Gamma"])
            w_F = _degr(fib.pf, dF, a1_F, fib.kappa_Gamma)
            law_T = PlaneLaw(coh.K_n_ref, coh.K_s_ref, w_T, bool(c_T))
            law_F = PlaneLaw(fib.K_n_ref, fib.K_s_ref, w_F, bool(c_F))
            sig_host, *_ = two_plane_response(
                ops, eta_T=coh.eta_Gamma, eta_F=fib.eta_F, law_T=law_T, law_F=law_F, strain=eps
            )
            np.testing.assert_allclose(
                sig_dev, sig_host, rtol=1e-9, atol=1e-9 * np.abs(sig_host).max()
            )

    def test_intact_axial_compliance_is_the_beta_penalty(self):
        bridge = chan.build_fiber_bridge()
        _d, coh, fib, ops, law_T, law_F = _warp(bridge)
        a = fib.axis_unit
        eps = 1e-3 * np.outer(a, a)
        sig, *_ = two_plane_response(
            ops, eta_T=coh.eta_Gamma, eta_F=fib.eta_F, law_T=law_T, law_F=law_F, strain=eps
        )
        C_aaaa = float(np.einsum("i,j,ijkl,k,l->", a, a, ops.C_tensor, a, a))
        ratio = float(a @ sig @ a) / (C_aaaa * 1e-3)
        # series with the penalty spring K_n,F = beta eta_F E_eff: ~ beta/(1+beta) plus the
        # transverse plane's own compliance and Poisson relief
        assert 1.0 - 3.0 / fib.beta < ratio < 1.0
        assert ratio == pytest.approx(1.0, abs=2.0 / fib.beta)


class TestInitiation:
    def test_homogeneous_axial_rupture_initiates_at_the_exact_predictor(self):
        bridge = chan.build_fiber_bridge()
        _d, coh, fib, ops, law_T, law_F = _warp(bridge)
        a = fib.axis_unit
        eps_crit, _q_F = fiber_nucleation_strain(
            ops, eta_T=coh.eta_Gamma, eta_F=fib.eta_F, law_T=law_T, law_F=law_F, X_t=fib.X_t
        )
        C_aaaa = float(np.einsum("i,j,ijkl,k,l->", a, a, ops.C_tensor, a, a))
        assert eps_crit > fib.X_t / C_aaaa  # the perfect-bond estimate is LOW
        for factor, expect in ((0.98, False), (1.02, True)):
            _stagger(bridge, factor * eps_crit * np.outer(a, a))
            initiated = bool(np.all(fib.H_env_new.to_numpy() > 0.0))
            assert initiated is expect, factor
            assert bool(np.all(fib.a1_locked.to_numpy() == 1)) is expect

    def test_transverse_loading_leaves_the_fiber_plane_un_initiated(self):
        bridge = chan.build_fiber_bridge()
        _d, coh, fib, *_ = _warp(bridge)
        n = coh.normal_unit
        E_n = float(n @ coh.acoustic_ref @ n)
        # 50 % past the transverse plane's own initiation strain sigma_n / E_n: the fiber
        # plane sees only the Poisson traction C_aann eps (~3 sigma_n here) << X_t
        _stagger(bridge, 1.5 * coh.params["sigma_n"] / E_n * np.outer(n, n))
        assert np.all(coh.H_env_new.to_numpy() > 0.0)
        assert np.all(fib.H_env_new.to_numpy() == 0.0)
        assert np.all(fib.a1_locked.to_numpy() == 0)
        # the fiber drive is non-zero only through the Poisson coupling and stays below threshold
        assert np.all(fib.history.to_numpy() > 0.0)
        assert np.all(fib.contact_state.to_numpy() == 0)

    def test_pure_longitudinal_shear_never_initiates_the_fiber_plane(self):
        bridge = chan.build_fiber_bridge()
        _d, coh, fib, *_ = _warp(bridge)
        a, n = fib.axis_unit, coh.normal_unit
        t = np.cross(a, n)
        for level in (1e-3, 1e-1, 1.0):
            for direction in (n, t):
                eps = level * 0.5 * (np.outer(a, direction) + np.outer(direction, a))
                _stagger(bridge, eps)
                assert np.all(fib.H_env_new.to_numpy() == 0.0), (level, direction)
                assert np.all(fib.a1_locked.to_numpy() == 0)
                # B_F = 1 (no normal traction) -> the gate strength is "infinite"
                B = fib.B_hist_new.to_numpy()
                np.testing.assert_allclose(B, 1.0, atol=1e-12)
        # axial COMPRESSION plus shear: contact -> <t_n>_+ = 0 -> never initiates either
        _stagger(bridge, -2e-2 * np.outer(a, a) + 0.5 * (np.outer(a, n) + np.outer(n, a)))
        assert np.all(fib.contact_state.to_numpy() == 1)
        assert np.all(fib.H_env_new.to_numpy() == 0.0)

    def test_axial_then_shear_grows_the_fiber_drive_and_holds_a1(self):
        bridge = chan.build_fiber_bridge()
        _d, coh, fib, ops, law_T, law_F = _warp(bridge)
        a, n = fib.axis_unit, coh.normal_unit
        eps_crit, _q = fiber_nucleation_strain(
            ops, eta_T=coh.eta_Gamma, eta_F=fib.eta_F, law_T=law_T, law_F=law_F, X_t=fib.X_t
        )
        axial = 1.5 * eps_crit * np.outer(a, a)
        _accepted(bridge, axial)
        H_axial = fib.history.to_numpy().copy()
        a1_lock = fib.a1.to_numpy().copy()
        assert np.all(fib.H_env.to_numpy() > 0.0) and np.all(fib.a1_locked.to_numpy() == 1)
        # same axial strain plus longitudinal shear: the initiated plane degrades under the
        # FULL drive (shear included) -> larger drive, higher mixity, a1 held by the latch
        _accepted(bridge, axial + 0.3 * eps_crit * (np.outer(a, n) + np.outer(n, a)))
        H_mixed = fib.history.to_numpy()
        assert np.all(H_mixed > H_axial)
        assert np.all(fib.B_hist.to_numpy() > 0.0)
        np.testing.assert_array_equal(fib.a1.to_numpy(), a1_lock)

    def test_histories_of_the_two_planes_are_independent(self):
        bridge = chan.build_fiber_bridge()
        _d, coh, fib, ops, law_T, law_F = _warp(bridge)
        a, n = fib.axis_unit, coh.normal_unit
        eps_crit, _q = fiber_nucleation_strain(
            ops, eta_T=coh.eta_Gamma, eta_F=fib.eta_F, law_T=law_T, law_F=law_F, X_t=fib.X_t
        )
        _accepted(bridge, 1.5 * eps_crit * np.outer(a, a))
        assert np.all(fib.H_env.to_numpy() > 0.0)
        H_F_axial = fib.H_env.to_numpy().copy()
        B_F_axial = fib.B_hist.to_numpy().copy()
        # a transverse step that loads the transverse plane past ITS threshold while the
        # fiber plane stays below its envelope: T ratchets, F is frozen (independent records)
        E_n = float(n @ coh.acoustic_ref @ n)
        _accepted(bridge, 2.0 * coh.params["sigma_n"] / E_n * np.outer(n, n))
        assert np.all(coh.H_env.to_numpy() > 0.0)
        np.testing.assert_array_equal(fib.H_env.to_numpy(), H_F_axial)
        np.testing.assert_array_equal(fib.B_hist.to_numpy(), B_F_axial)


class TestChannelSolveAndObjectivity:
    def test_fiber_solve_moves_phi_only_where_initiated(self):
        bridge = chan.build_fiber_bridge()
        _d, coh, fib, ops, law_T, law_F = _warp(bridge)
        other = next(x for x in yarn.yarn_domains(bridge) if x.mat_id == 2).yarn_cohesive.fiber
        a = fib.axis_unit
        eps_crit, _q = fiber_nucleation_strain(
            ops, eta_T=coh.eta_Gamma, eta_F=fib.eta_F, law_T=law_T, law_F=law_F, X_t=fib.X_t
        )
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        _stagger(bridge, 2.0 * eps_crit * np.outer(a, a))
        out = bridge.solve_secondary_damage_channels(0)
        assert out["converged"]
        phi_warp = fib.damage.to_numpy()
        phi_weft = other.damage.to_numpy()
        assert phi_warp.min() > 1e-3 and phi_warp.max() <= 1.0
        # the WEFT yarn (fibers along y) sees only Poisson traction on its fiber plane: no
        # initiation, phi_F stays at the lower bound
        assert np.all(other.H_env_new.to_numpy() == 0.0)
        np.testing.assert_array_equal(phi_weft, np.zeros_like(phi_weft))
        # the quiescent channel's stagger increment is exactly 0 (not ||floor||/||0||):
        # the strategy folds max(primary, secondary) into its phase criterion
        weft = out["channels"]["fiber_m2"]
        assert weft["max_abs"] == 0.0 and weft["relative_l2"] == 0.0
        warp = out["channels"]["fiber_m1"]
        assert 0.0 < warp["relative_l2"] <= 1.0 and np.isfinite(out["relative_l2"])
        assert out["relative_l2"] <= 1.0
        bridge.rollback_load_step_transaction()

    def test_ell_F_is_mesh_objective_under_single_surface(self):
        b1 = chan.build_fiber_bridge()
        _d, _coh, fib1, *_ = _warp(b1)
        ell1 = fib1.ell
        b2 = chan.build_fiber_bridge(chan.fiber_configs({"ell": 2.0 * ell1}, {"ell": 2.0 * ell1}))
        _d, _coh, fib2, *_ = _warp(b2)
        assert fib2.ell == pytest.approx(2.0 * ell1)
        # eta_F = 1/(c_alpha ell): halves; Gc_pf = gc_scale * G_Ic = G_Ic per unit rupture surface
        assert fib2.eta_F == pytest.approx(0.5 * fib1.eta_F, rel=1e-12)
        np.testing.assert_allclose(fib2.gc_scale.to_numpy(), 1.0, rtol=1e-12)
        np.testing.assert_allclose(fib1.gc_scale.to_numpy(), 1.0, rtol=1e-12)
        # the penalty tracks eta (K_n = beta eta E_eff) and the mode-I a1 tracks K_n
        assert fib2.K_n_ref == pytest.approx(0.5 * fib1.K_n_ref, rel=1e-12)
        assert fib2.a1.to_numpy()[0] == pytest.approx(0.5 * fib1.a1.to_numpy()[0], rel=1e-12)
        # voxel_band instead: eta = 1/h_a, independent of ell, gc_scale = c_alpha ell / h_a
        b3 = chan.build_fiber_bridge(
            chan.fiber_configs({"crack_density": "voxel_band"}, {"crack_density": "voxel_band"})
        )
        _d, _coh, fib3, *_ = _warp(b3)
        assert fib3.eta_F == pytest.approx(1.0 / yarn.SPACING[0], rel=1e-12)
        np.testing.assert_allclose(
            fib3.gc_scale.to_numpy(), fib3.c_alpha * fib3.ell / yarn.SPACING[0], rtol=1e-12
        )


class TestFences:
    def test_fiber_axis_must_be_orthogonal_to_the_transverse_normal(self):
        with pytest.raises(ValueError, match="orthogonal"):
            yarn.yarn_material(
                1,
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                yarn.YARN_PF,
                {"fiber_rupture": {**chan.FIBER_1, "fiber_axis": (1.0, 0.3, 0.0)}},
            )

    def test_single_surface_and_crack_spacing_are_exclusive(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            yarn.yarn_material(
                1,
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                yarn.YARN_PF,
                {"fiber_rupture": {**chan.FIBER_1, "crack_spacing": 0.5}},
            )


class TestResidualScale:
    """``atol_state_units='a0'``: the owners' PF residual scale ``gc_scale * Gc / (c_alpha ell)``."""

    def test_bridge_and_family_scales_match_their_parameters(self):
        cfg = chan.damage_cfg(
            phi_solver={
                "type": "fista",
                "lipschitz_mode": "analytic",
                "maxiter": 400,
                "rtol": 1e-10,
                "atol_state": 1e-5,
                "atol_state_units": "a0",
                "stop_units": "gradient",
            }
        )
        from tifft.domains.material_domain_manager import PHYS_PFF

        bridge = chan.build_fiber_bridge(cfg=cfg)
        sd = bridge._sim_data
        # channel 0: max over PFF domains of gc_scale_max * Gc/(c_alpha ell)
        expected = 0.0
        for domain in sd.domain_manager.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            params = sd._pf_carrier_for(domain).PF_Spall.Params
            local = float(params.Gc) / (float(params.c_alpha) * float(params.ell))
            coh = sd._pf_cohesive_for(domain)
            if coh is not None:
                local *= float(np.max(coh.gc_scale.to_numpy()))
            expected = max(expected, local)
        assert expected > 0.0
        assert bridge.pff_residual_scale_provider(None, None, None) == pytest.approx(expected)
        # every fiber family: its own G_Ic / (c_alpha ell_F) times its gc_scale maximum
        for channel in bridge._fiber_channels:
            rec = channel.record
            own = (
                float(rec.G_Ic)
                / (float(rec.c_alpha) * float(rec.ell))
                * float(np.max(rec.gc_scale.to_numpy()))
            )
            assert channel._residual_scale_provider(None, None, None) == pytest.approx(own)
            assert channel.subsolver._residual_scale_provider is not None


class TestDriveEnvelope:
    """``fiber_rupture.drive_envelope``: live drive vs within-step envelope."""

    @staticmethod
    def _axial(bridge):
        _d, coh, fib, ops, law_T, law_F = _warp(bridge)
        a = fib.axis_unit
        eps_crit, _q_F = fiber_nucleation_strain(
            ops, eta_T=coh.eta_Gamma, eta_F=fib.eta_F, law_T=law_T, law_F=law_F, X_t=fib.X_t
        )
        return fib, 1.5 * eps_crit * np.outer(a, a)

    def test_live_drive_follows_the_strain_within_a_step(self):
        bridge = chan.build_fiber_bridge()
        fib, eps = self._axial(bridge)
        assert fib.drive_envelope == "live" and fib.params["drive_envelope"] == "live"
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        _stagger(bridge, eps)
        H_high = fib.history.to_numpy().copy()
        _stagger(bridge, 0.5 * eps)
        H_low = fib.history.to_numpy()
        assert np.all(H_high > 0.0)
        assert np.all(H_low < H_high)  # the drive falls with the strain: live
        assert np.all(fib.H_step_env.to_numpy() == 0.0)  # never written under 'live'

    def test_step_diagnostic_tracks_each_endpoint_and_restarts_with_the_step(self):
        step = {"drive_envelope": "step"}
        bridge = chan.build_fiber_bridge(chan.fiber_configs(step, step))
        fib, eps = self._axial(bridge)
        assert fib.drive_envelope == "step" and fib.params["drive_envelope"] == "step"
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        _stagger(bridge, eps)
        H_high = fib.history.to_numpy().copy()
        assert np.all(H_high > 0.0)
        _stagger(bridge, 0.5 * eps)
        # An unaccepted high trial is not retained by the later endpoint.
        np.testing.assert_allclose(fib.history.to_numpy(), 0.25 * H_high, rtol=1e-12)
        np.testing.assert_allclose(fib.H_step_env.to_numpy(), 0.25 * H_high, rtol=1e-12)
        bridge.commit_load_step_transaction()
        # the next load step restarts the envelope from its own live drive
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        assert np.all(fib.H_step_env.to_numpy() == 0.0)
        _stagger(bridge, 0.5 * eps)
        # the envelope restarted from the new step's own live drive (a quarter of the
        # peak at half the strain). Whether ``history`` falls with it is the bridge's
        # irreversibility MODE: this deck resolves to retained history, which maxes
        # against the accepted snapshot; bounds mode compiles that branch out.
        np.testing.assert_allclose(fib.H_step_env.to_numpy(), 0.25 * H_high, rtol=1e-12)

    def test_schema_rejects_an_unknown_policy(self):
        base = {"fiber_axis": (1.0, 0.0, 0.0), "X_t": 2000.0, "G_Ic": 0.2}
        assert FiberRupturePlaneParams(**base).drive_envelope == "live"
        assert FiberRupturePlaneParams(**base, drive_envelope="step").drive_envelope == "step"
        with pytest.raises(ValidationError):
            FiberRupturePlaneParams(**base, drive_envelope="history")


# ---------------------------------------------------------------------------
# Wu--Nguyen axial formulation
# ---------------------------------------------------------------------------
def _axial_configs(**extra):
    knobs = {"formulation": "wu_nguyen_axial", "ell": 0.065, **extra}
    return chan.fiber_configs(knobs, knobs)


def _axial_warp(bridge):
    domain = next(d for d in yarn.yarn_domains(bridge) if d.mat_id == 1)
    return domain, domain.yarn_cohesive, domain.yarn_cohesive.fiber


def _fiber_degradation(fib, damage):
    p = fib.pf.Params
    return fib.kappa_Gamma + (1.0 - fib.kappa_Gamma) * degradation_host(
        damage, 0.0, p.m, fib.state.a1_seed, p.a2, p.a3
    )


def test_schema_keeps_existing_default_and_rejects_penalty_knobs_on_axial_route() -> None:
    base = {"fiber_axis": (1.0, 0.0, 0.0), "X_t": 300.0, "G_Ic": 0.3}
    assert FiberRupturePlaneParams(**base).formulation == "cohesive_plane"
    axial = FiberRupturePlaneParams(**base, formulation="wu_nguyen_axial")
    assert axial.softening == "linear" and axial.crack_density == "single_surface"
    with pytest.raises(ValidationError, match="penalty-free"):
        FiberRupturePlaneParams(**base, formulation="wu_nguyen_axial", beta=50.0)
    with pytest.raises(ValidationError, match="one diffuse rupture surface"):
        FiberRupturePlaneParams(**base, formulation="wu_nguyen_axial", crack_density="voxel_band")


def test_requested_high_strength_card_fails_closed_before_allocation() -> None:
    bad = {"formulation": "wu_nguyen_axial", "ell": 0.065, "X_t": 2_000.0, "G_Ic": 0.2}
    with pytest.raises(ValueError, match=r"a1 >= 1.5.*0.065.*exceeds"):
        yarn.build_bridge(_axial_configs(**bad))


def test_pure_yarn_axial_history_stress_and_tangent_match_energy_split() -> None:
    bridge = chan.build_fiber_bridge(_axial_configs())
    sd = bridge._sim_data
    domain, coh, fib = _axial_warp(bridge)
    assert fib.formulation == "wu_nguyen_axial"
    assert fib.K_n_ref == 0.0 and fib.K_s_ref == 0.0
    assert fib.params["beta"] is None
    assert fib.params["ell_max"] > fib.ell and fib.params["snapback_margin"] >= 1.0

    phi_f = 0.61
    fib.damage.fill(phi_f)
    a, n = fib.axis_unit, coh.normal_unit
    eps = 0.007 * np.outer(a, a) + 0.0004 * np.outer(n, n)
    _stagger(bridge, eps)
    assert np.all(fib.axial_active.to_numpy() == 1)
    assert np.all(fib.B_hist_new.to_numpy() == 0.0)

    cm = bridge._materials[domain.mat_id]
    C4 = stiffness_tensor_of(cm.StressModel.elastic)
    w_f = float(_fiber_degradation(fib, phi_f))
    w_floor = float(_fiber_degradation(fib, 1.0))
    C_floor = axial_response(C4, a, eps, w_floor, active=True)[1]
    assert np.linalg.eigvalsh(tensor4_to_mandel(C_floor)).min() > 0.0
    w_t = float(
        degradation_host(
            0.0,
            coh.params["kappa_Gamma"],
            cm.PF_Spall.Params.m,
            float(coh.a1.to_numpy()[0]),
            cm.PF_Spall.Params.a2,
            cm.PF_Spall.Params.a3,
        )
    )
    sig_ax, C_ax, *_ = axial_response(C4, a, eps, w_f, active=True)
    A_ax = np.einsum("i,ijkl,l->jk", n, C_ax, n)
    contact, delta = decide_contact_and_jump(
        n, A_ax, coh.eta_Gamma, coh.K_n_ref, coh.K_s_ref, w_t, sig_ax @ n
    )
    eps_reg = eps - 0.5 * coh.eta_Gamma * (np.outer(delta, n) + np.outer(n, delta))
    expected = axial_response(C4, a, eps_reg, w_f, active=True)[0]
    H_expected = axial_tensile_energy(C4, a, eps_reg)
    assert np.all(fib.contact_state.to_numpy() == 0)
    assert np.all(coh.contact_state.to_numpy() == contact)
    # The stored drive is the UNDEGRADED axial tensile energy; ``g'`` is applied
    # once, in the phase coefficients. see lesson L311
    np.testing.assert_allclose(fib.history.to_numpy(), H_expected, rtol=2e-10)

    sd.Calc_Stress(sd.res1, sd.res2)
    ijk = yarn.first_ijk(sd, domain)
    np.testing.assert_allclose(yarn.as_numpy(sd.res1)[ijk], expected, rtol=2e-10, atol=2e-12)

    dims = tuple(sd.dims)
    rng = np.random.default_rng(37)
    x = rng.normal(size=(*dims, 3, 3)) * 1e-4
    y = rng.normal(size=(*dims, 3, 3)) * 1e-4
    x = 0.5 * (x + np.swapaxes(x, -1, -2))
    y = 0.5 * (y + np.swapaxes(y, -1, -2))
    mask = yarn.voxel_mask(sd, [domain])
    sd.Apply_C_deps(yarn.fill_like(sd, x), sd.res1, sd.res2)
    Ax = yarn.as_numpy(sd.res1)
    sd.Apply_C_deps(yarn.fill_like(sd, y), sd.res1, sd.res2)
    Ay = yarn.as_numpy(sd.res1)
    assert float(np.sum(y[mask] * Ax[mask])) == pytest.approx(
        float(np.sum(x[mask] * Ay[mask])), rel=3e-10, abs=1e-15
    )
    assert float(np.sum(x[mask] * Ax[mask])) > 0.0

    # Unloading through zero into compression switches off only the axial
    # tensile projector.  Damage and its accepted lower-bound anchor remain.
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()
    before = fib.damage_prev.to_numpy().copy()
    _stagger(bridge, -0.004 * np.outer(a, a))
    assert np.all(fib.axial_active.to_numpy() == 0)
    np.testing.assert_array_equal(fib.damage_prev.to_numpy(), before)
    bridge.rollback_load_step_transaction()

    bridge.mark_coupled_state()
    branch = fib.axial_active.to_numpy()
    branch[0] = 1 - branch[0]
    fib.axial_active.from_numpy(branch)
    changes = bridge.coupled_state_changes()
    assert changes["interface_contact_flips"] == 0
    assert changes["axial_branch_flips"] == 1
    assert changes["contact_flips"] == 1 and not changes["consistent"]
    assert bridge.coupled_state_changes()["consistent"]
