"""The bridge's phase-field History update: drive definitions, irreversibility modes, snapshots.

With bounded damage solvers irreversibility lives on the box ``[phi_n, 1]``,
so ``H`` follows the current drive; the legacy mode max-accumulates it. Pure
and composite boxels drive on the same tensile-volumetric energy.
"""

# NOTE: no ``from __future__ import annotations`` -- this module hands
# ``@ti.func`` handles into templated kernels.

import itertools

import combo_builders
import numpy as np
import pytest
import taichi as ti
import torch
from simdata_bridge_builders import build_bridge

from ticonstit.utils.elastic_tensor import (
    bulk_modulus_from_tensor4,
    bulk_modulus_from_voigt_pattern2,
    isotropic_C4_from_Ev,
)
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    MaterialConfig,
    MechanicalSolverConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories import MaterialFactory
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import (
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.factories.solver_factory import (
    BOX_CONSTRAINED_DAMAGE_SOLVERS,
    SolverFactory,
    imposes_damage_bounds,
)
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    assemble_composite_boxel_bundle,
)
from tisolvers.utils.layout import Layout

RTOL = 1e-12
FIXTURE = "multiphase_junction"


def uniform_strain(sd, eps):
    field = np.zeros((*tuple(int(d) for d in sd.dims), 3, 3), dtype=np.float64)
    field[...] = np.asarray(eps, dtype=np.float64)
    sd.strain.from_numpy(field)
    if sd.staggered:
        sd.strain_nr.from_numpy(field)


def uniform_history(bridge, eps, damage: float) -> float:
    """One History update from ``H = 0`` at uniform strain and damage; the uniform value."""
    sd = bridge.sim_data
    uniform_strain(sd, eps)
    sd.damage.fill(damage)
    sd.History.fill(0.0)
    bridge.update_history_for_domain()
    ti.sync()
    history = sd.History.to_numpy()
    assert np.allclose(history, history[0], rtol=0.0, atol=0.0)
    return float(history[0])


def _analytic_hooke(eps: np.ndarray, K: float, mu: float) -> np.ndarray:
    lame = K - 2.0 / 3.0 * mu
    return lame * np.trace(eps) * np.eye(3) + mu * (eps + eps.T)


def _deviatoric_energy_from_stress(mu: float, sigma: np.ndarray) -> float:
    """``psi_dev = s:s / (4 mu)`` with ``s`` the stress deviator."""
    s = sigma - np.trace(sigma) / 3.0 * np.eye(3)
    return float(np.sum(s * s)) / (4.0 * mu)


def _tensile_volumetric_energy(K: float, eps: np.ndarray) -> float:
    return 0.5 * K * max(float(np.trace(eps)), 0.0) ** 2


# ---------------------------------------------------------------------------
# which damage solvers carry irreversibility on their bounds
# ---------------------------------------------------------------------------
class TestSolverBoundsPredicate:
    @pytest.mark.parametrize("name", ["fista", "pdas_cg", "pdas_vi", "hybrid", "lbfgs_b"])
    def test_box_constrained_damage_solvers_impose_bounds(self, name):
        assert name in BOX_CONSTRAINED_DAMAGE_SOLVERS
        assert imposes_damage_bounds(name) is True

    @pytest.mark.parametrize("name", ["cg", "not_a_solver"])
    def test_unconstrained_and_unknown_solvers_do_not(self, name):
        assert imposes_damage_bounds(name) is False


# ---------------------------------------------------------------------------
# drive definitions against closed forms
# ---------------------------------------------------------------------------
UNLOAD_PATH = (0.002, 0.004, 0.006, 0.003, 0.001)
SHEAR_STRAIN = np.array(
    [
        [5.0e-3, 5.0e-2, 0.0],
        [5.0e-2, 5.0e-3, 0.0],
        [0.0, 0.0, 5.0e-3],
    ]
)
HYDROSTATIC_STRAIN = 5.0e-3 * np.eye(3)


class TestDriveClosedForms:
    def test_asb_drive_is_the_deviatoric_energy_of_the_snapshot_stress(
        self, make_single_pff_bridge
    ):
        K, G = 13.0, 4.0
        eps = np.array([[0.01, 0.005, 0.003], [0.005, -0.002, -0.004], [0.003, -0.004, 0.006]])
        bridge = make_single_pff_bridge(K=K, G=G, pf_type="asb")
        H = uniform_history(bridge, eps, 0.0)
        assert (
            pytest.approx(_deviatoric_energy_from_stress(G, _analytic_hooke(eps, K, G)), rel=1e-12)
            == H
        )

    def test_coupled_drive_is_the_max_of_spall_and_asb(self, make_single_pff_bridge):
        K, G = 13.0, 4.0
        bridge = make_single_pff_bridge(K=K, G=G, pf_type="coupled")
        psi_spall = _tensile_volumetric_energy(K, SHEAR_STRAIN)
        psi_asb = _deviatoric_energy_from_stress(G, _analytic_hooke(SHEAR_STRAIN, K, G))
        assert psi_asb > psi_spall
        assert uniform_history(bridge, SHEAR_STRAIN, 0.0) == pytest.approx(psi_asb, rel=1e-12)

    def test_snapshot_stress_includes_the_kappa_residual_stiffness(self, make_single_pff_bridge):
        """The snapshot is the residual's ``g(d) C:eps`` (with the kappa floor), not ``(1-d)^2 C:eps``."""
        K, G, kappa, phi = 10.0, 4.0, 1e-2, 0.5
        eps = np.array([[1.0e-3, 2.0e-4, 0.0], [2.0e-4, -5.0e-4, 1.0e-4], [0.0, 1.0e-4, 3.0e-4]])
        bridge = make_single_pff_bridge(
            K=K,
            G=G,
            pf_type="spall",
            pf_params=PFParams(Gc=1.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0, kappa=kappa),
        )
        sd = bridge.sim_data
        uniform_strain(sd, eps)
        sd.damage.from_numpy(np.full(sd.damage.shape, phi, dtype=np.float64))
        bridge.snapshot_stress_all_domains()
        stress = sd.stress.to_numpy()

        # The FFT residual stress (Calc_Stress) uses the same degradation selector.
        res1 = torch.zeros((*sd.dims, 3, 3), dtype=torch.float64)
        res2 = torch.zeros_like(res1)
        sd.Calc_Stress(res1, res2)
        ti.sync()
        np.testing.assert_allclose(stress, res1.numpy(), rtol=RTOL, atol=1e-14)

        hooke = _analytic_hooke(eps, K, G)
        g = float(np.vdot(stress[0, 0, 0], hooke) / np.vdot(hooke, hooke))
        assert g >= kappa
        assert g != pytest.approx((1.0 - phi) ** 2, rel=1e-3)
        for idx in np.ndindex(tuple(int(d) for d in sd.dims)):
            np.testing.assert_allclose(stress[idx], g * hooke, rtol=RTOL, atol=1e-14)

    def test_asb_drive_is_not_suppressed_by_the_degraded_stress(self, make_single_pff_bridge):
        """The ASB drive reads the effective stress, so it does not pick up ``g(d)**2``."""
        params = PFParams(Gc=1.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0, kappa=1e-2)
        bridge = make_single_pff_bridge(K=13.0, G=4.0, pf_type="asb", pf_params=params)
        virgin = uniform_history(bridge, SHEAR_STRAIN, 0.0)
        assert virgin > 0.0
        assert uniform_history(bridge, SHEAR_STRAIN, 0.55) == pytest.approx(
            virgin, rel=RTOL, abs=1.0e-14
        )

    def test_coupled_keeps_the_current_max_of_spall_and_effective_asb(self, make_single_pff_bridge):
        params = PFParams(Gc=1.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0, kappa=1e-2)
        coupled = make_single_pff_bridge(
            pf_type="coupled", asb_params=params, spall_params=params, K=13.0, G=4.0
        )
        shear_damaged = uniform_history(coupled, SHEAR_STRAIN, 0.55)
        shear_virgin = uniform_history(coupled, SHEAR_STRAIN, 0.0)
        spall_damaged = uniform_history(coupled, HYDROSTATIC_STRAIN, 0.55)
        spall_virgin = uniform_history(coupled, HYDROSTATIC_STRAIN, 0.0)
        assert spall_damaged == pytest.approx(spall_virgin, rel=RTOL, abs=1.0e-14)
        assert shear_damaged > spall_damaged
        assert shear_damaged == pytest.approx(shear_virgin, rel=RTOL, abs=1.0e-14)

    def test_asb_spectral_mismatch_reads_the_staggered_strain(self, make_single_pff_bridge):
        """Spectral mechanics + ASB drive evaluates the factory stress at ``strain_nr``."""
        bridge = make_single_pff_bridge(
            K=13.0,
            G=4.0,
            pf_type="asb",
            mechanical_degradation="spectral",
            pf_params=PFParams(Gc=1.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0, kappa=1e-2),
            damage_enabled=True,
            sim_name="asb_drive_spectral",
        )
        expected = uniform_history(bridge, SHEAR_STRAIN, 0.55)
        assert expected > 0.0
        sd = bridge.sim_data
        sd.strain.from_numpy(np.zeros((*sd.dims, 3, 3), dtype=np.float64))
        sd.strain_nr.from_numpy(np.broadcast_to(SHEAR_STRAIN, (*sd.dims, 3, 3)).copy())
        sd.damage.fill(0.55)
        sd.History.fill(0.0)
        bridge.update_history_for_domain()
        ti.sync()
        np.testing.assert_allclose(sd.History.to_numpy(), expected, rtol=RTOL, atol=1.0e-14)


# ---------------------------------------------------------------------------
# irreversibility modes on a pure phase
# ---------------------------------------------------------------------------
def _drive_uniform_history(bridge, eps_xx_path):
    sd = bridge.sim_data
    sd.History.fill(0.0)
    out = []
    for eps_xx in eps_xx_path:
        uniform_strain(sd, np.diag([eps_xx, eps_xx, eps_xx]))
        bridge.update_history_for_domain()
        out.append(sd.History.to_numpy().copy())
    return out


def _uniform_tension(bridge, psi: float, K: float = 10.0) -> None:
    """Hydrostatic strain whose SPALL drive is exactly ``psi``."""
    eps = np.sqrt(2.0 * psi / K) / 3.0
    uniform_strain(bridge.sim_data, np.diag([eps, eps, eps]))


class TestIrreversibilityModes:
    def test_bounds_mode_assigns_the_closed_form_psi_along_an_unloading_path(
        self, make_single_pff_bridge
    ):
        K = 10.0
        bridge = make_single_pff_bridge(
            K=K, G=4.0, pf_type="spall", irreversibility_via_bounds=True
        )
        seen = _drive_uniform_history(bridge, UNLOAD_PATH)
        for eps_xx, H in zip(UNLOAD_PATH, seen, strict=True):
            np.testing.assert_allclose(H, 0.5 * K * (3.0 * eps_xx) ** 2, rtol=RTOL, atol=0.0)

    def test_default_mode_max_accumulates(self, make_single_pff_bridge):
        bridge = make_single_pff_bridge(K=10.0, G=4.0, pf_type="spall")
        seen = _drive_uniform_history(bridge, UNLOAD_PATH)
        for before, after in itertools.pairwise(seen):
            assert np.all(after >= before)
        np.testing.assert_array_equal(seen[-1], seen[2])

    def test_assign_is_idempotent_within_one_step(self, make_single_pff_bridge):
        bridge = make_single_pff_bridge(
            K=10.0, G=4.0, pf_type="spall", irreversibility_via_bounds=True
        )
        sd = bridge.sim_data
        sd.History.fill(0.0)
        uniform_strain(sd, np.diag([3.0e-3] * 3))
        bridge.update_history_for_domain()
        once = sd.History.to_numpy().copy()
        bridge.update_history_for_domain()
        np.testing.assert_array_equal(sd.History.to_numpy(), once)

    def test_compression_resets_the_assigned_drive_to_zero(self, make_single_pff_bridge):
        bridge = make_single_pff_bridge(
            K=10.0, G=4.0, pf_type="spall", irreversibility_via_bounds=True
        )
        sd = bridge.sim_data
        sd.History.fill(0.0)
        uniform_strain(sd, np.diag([2.0e-3] * 3))
        bridge.update_history_for_domain()
        assert np.all(sd.History.to_numpy() > 0.0)
        uniform_strain(sd, np.diag([-2.0e-3] * 3))
        bridge.update_history_for_domain()
        np.testing.assert_array_equal(sd.History.to_numpy(), 0.0)

    def test_coupled_history_is_the_max_of_the_two_current_drives(self, make_single_pff_bridge):
        bridge = make_single_pff_bridge(
            K=10.0, G=4.0, pf_type="coupled", irreversibility_via_bounds=True
        )
        sd = bridge.sim_data
        sd.History.fill(0.0)
        uniform_strain(sd, np.diag([4.0e-3, 1.0e-3, 1.0e-3]))
        bridge.update_history_for_domain()
        loaded = sd.History.to_numpy().copy()
        assert np.all(loaded > 0.0)
        uniform_strain(sd, np.diag([1.0e-3, 2.5e-4, 2.5e-4]))
        bridge.update_history_for_domain()
        unloaded = sd.History.to_numpy()
        assert np.all(unloaded < loaded)
        assert np.all(unloaded > 0.0), "the deviatoric half of the coupled drive was erased"

    def test_explicit_mode_and_boolean_compatibility(self, make_single_pff_bridge):
        explicit = make_single_pff_bridge(irreversibility_mode="bounds")
        assert explicit.irreversibility_mode == "bounds"
        assert explicit.irreversibility_via_bounds is True
        legacy_bounds = make_single_pff_bridge(irreversibility_via_bounds=True)
        assert legacy_bounds.irreversibility_mode == "bounds"
        legacy_history = make_single_pff_bridge(irreversibility_via_bounds=False)
        assert legacy_history.irreversibility_mode == "history"
        assert legacy_history.irreversibility_via_bounds is False
        with pytest.raises(ValueError, match="conflicting irreversibility"):
            make_single_pff_bridge(irreversibility_mode="history", irreversibility_via_bounds=True)

    def test_bounds_uses_the_current_drive_and_keeps_the_pinned_damage(
        self, make_single_pff_bridge
    ):
        bridge = make_single_pff_bridge(irreversibility_mode="bounds")
        sd = bridge.sim_data
        sd.History.fill(10.0)
        sd.damage.fill(0.4)
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        _uniform_tension(bridge, psi=5.0)
        bridge.update_history_for_domain()
        np.testing.assert_allclose(sd.History.to_numpy(), 5.0, rtol=1e-12)
        np.testing.assert_allclose(bridge.damage_prev.to_numpy(), 0.4, rtol=0.0)
        bridge.rollback_load_step_transaction()

    def test_history_mode_uses_the_accepted_Hn_and_rolls_back(self, make_single_pff_bridge):
        bridge = make_single_pff_bridge(irreversibility_mode="history")
        sd = bridge.sim_data
        sd.History.fill(10.0)
        sd.damage.fill(0.25)
        damage_full_before = bridge.damage_full.to_numpy().copy()
        damage_prev_before = bridge.damage_prev.to_numpy().copy()

        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        _uniform_tension(bridge, psi=20.0)
        bridge.update_history_for_domain()
        np.testing.assert_allclose(sd.History.to_numpy(), 20.0, rtol=1e-12)

        # A later stagger unloads: the reference is the accepted H_n = 10, not 20.
        sd.damage.fill(0.75)
        _uniform_tension(bridge, psi=5.0)
        bridge.update_history_for_domain()
        np.testing.assert_allclose(sd.History.to_numpy(), 10.0, rtol=1e-12)
        np.testing.assert_allclose(bridge.damage_prev.to_numpy(), 0.25, rtol=0.0)

        # A failed trial overshoots both bounds; whole-step rollback wins.
        bridge.damage_full.fill(1.2)
        sd.damage.fill(0.9)
        bridge.rollback_load_step_transaction()
        np.testing.assert_allclose(sd.History.to_numpy(), 10.0, rtol=0.0)
        np.testing.assert_allclose(sd.damage.to_numpy(), 0.25, rtol=0.0)
        np.testing.assert_array_equal(bridge.damage_full.to_numpy(), damage_full_before)
        np.testing.assert_array_equal(bridge.damage_prev.to_numpy(), damage_prev_before)

    def test_hybrid_history_threshold_uses_the_accepted_phi_n(self, make_single_pff_bridge):
        threshold = 0.95
        bridge = make_single_pff_bridge(
            irreversibility_mode="hybrid_history", history_threshold=threshold
        )
        sd = bridge.sim_data
        n = sd.damage.shape[0]
        phi_n = np.full(n, threshold - 0.01, dtype=np.float64)
        phi_n[n // 2 :] = threshold + 0.01
        sd.damage.from_numpy(phi_n)
        sd.History.fill(10.0)

        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        _uniform_tension(bridge, psi=5.0)
        bridge.update_history_for_domain()
        seen = sd.History.to_numpy()
        np.testing.assert_allclose(seen[: n // 2], 5.0, rtol=1e-12)
        np.testing.assert_allclose(seen[n // 2 :], 10.0, rtol=1e-12)

        # Crossing the threshold in the unaccepted iterate does not reclassify.
        sd.damage.from_numpy(1.0 - phi_n)
        bridge.update_history_for_domain()
        np.testing.assert_allclose(sd.History.to_numpy(), seen, rtol=0.0)
        np.testing.assert_array_equal(bridge.damage_prev.to_numpy(), phi_n)
        bridge.rollback_load_step_transaction()

    def test_phi_does_not_decrease_when_the_drive_falls(
        self, make_single_pff_bridge, build_pff_subsolver
    ):
        """Load then unload with FISTA: ``H`` falls, ``phi`` stays monotone (the box)."""
        bridge = make_single_pff_bridge(
            K=10.0,
            G=4.0,
            Gc=1.0e-3,
            ell=0.5,
            pf_type="spall",
            irreversibility_via_bounds=True,
        )
        pff = build_pff_subsolver(bridge, fista_rtol=1e-8, fista_maxiter=500)
        sd = bridge.sim_data
        phi_seen, H_seen = [], []
        for eps_xx in (0.004, 0.008, 0.012, 0.006, 0.002):
            uniform_strain(sd, np.diag([eps_xx, eps_xx, eps_xx]))
            bridge.update_history_for_domain()
            H_seen.append(float(sd.History.to_numpy().max()))
            bridge.snapshot_damage_prev_for_load_step()
            state = bridge.pff_state_provider(0)
            bridge.enforce_phi_floor_for_fista_call()
            pff.solve(
                stress=state["stress"],
                strain=state["strain"],
                phi=state["phi"],
                phi_prev=state["phi_prev"],
            )
            bridge.gather_damage_from_full()
            phi_seen.append(sd.damage.to_numpy().copy())

        assert H_seen[3] < H_seen[2] and H_seen[4] < H_seen[3]
        assert phi_seen[2].max() > 0.0, "no damage nucleated; monotonicity would be vacuous"
        for step, (before, after) in enumerate(itertools.pairwise(phi_seen)):
            assert np.all(after >= before - 1e-14), (
                f"phi decreased between step {step} and {step + 1}: "
                f"max drop {float(np.max(before - after)):e}"
            )


# ---------------------------------------------------------------------------
# the split modal-Amor drive
# ---------------------------------------------------------------------------
MODAL_K, MODAL_MU, MODAL_KAPPA = 13.0, 4.0, 1.0e-6
# Mixed strain: a tensile trace (traceful mode) and shear (traceless modes).
MIXED = np.array([[0.01, 0.004, 0.0], [0.004, 0.002, 0.003], [0.0, 0.003, -0.001]])


def _modal_material(beta):
    params = PFParams(Gc=1.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0, kappa=MODAL_KAPPA)
    if beta is not None:
        params = PFParams(
            Gc=1.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0, kappa=MODAL_KAPPA, dev_degradation_beta=beta
        )
    return MaterialConfig(
        id=0,
        type="Elastic",
        Elastic=BulkShearElasticParams(K=MODAL_K, G=MODAL_MU),
        PF_model=PFModelParams(
            pf_type="modal_amor", mechanical_degradation="modal_amor", params=params
        ),
    )


def _omega(d):
    """AT1 defaults: ``omega(d) = (1-d)^2 / ((1-d)^2 + d)``."""
    num = max(0.0, 1.0 - d) ** 2
    return num / max(num + d, 1e-16)


def _amor_parts(eps):
    """``(psi_traceful_open, psi_traceless)`` of the isotropic Amor limit."""
    trace = float(np.trace(eps))
    dev = eps - trace / 3.0 * np.eye(3)
    return 0.5 * MODAL_K * max(trace, 0.0) ** 2, MODAL_MU * float(np.sum(dev * dev))


def _modal_history(beta, name, phi, phi_accepted):
    """``H`` after one update at live damage ``phi`` with ``phi_n = phi_accepted`` pinned."""
    dims = (4, 4, 4)
    bridge = build_bridge(
        material_configs=[_modal_material(beta)],
        phases=np.zeros(dims, dtype=np.int32),
        dims=dims,
        sim_name=name,
        spacing=(1.0, 1.0, 1.0),
    )
    uniform_strain(bridge.sim_data, MIXED)
    bridge.sim_data.History.fill(0.0)
    bridge.sim_data.damage.fill(phi_accepted)
    bridge.snapshot_damage_prev_for_load_step()
    assert bridge._irreversibility_snapshot_active is True
    bridge.sim_data.damage.fill(phi)
    bridge.update_history_for_domain()
    ti.sync()
    return bridge._materials[0], bridge.sim_data.History.to_numpy()


class TestModalAmorSplitDrive:
    """``g_dev = kappa + (1-kappa) omega**beta`` on the traceless modes.

    The bridge writes ``psi_traceful_open + beta omega(phi)**(beta-1) psi_traceless``.
    """

    @pytest.mark.parametrize("beta", [1.3, 0.7])
    def test_bridge_writes_the_effective_split_drive_into_history(self, beta):
        phi = 0.3
        model, H = _modal_history(beta, f"modal_dev_{beta}", phi, phi_accepted=0.05)
        assert model.has_dev_degradation is True
        traceful_open, traceless = _amor_parts(MIXED)
        assert traceful_open > 0.0 and traceless > 0.0
        expected = traceful_open + beta * _omega(phi) ** (beta - 1.0) * traceless
        assert H.shape[0] > 0
        assert float(np.max(np.abs(H - expected))) < 1e-12
        assert abs(expected - (traceful_open + traceless)) > 1e-9 * expected

    def test_without_beta_the_single_function_drive_is_unchanged(self):
        traceful_open, traceless = _amor_parts(MIXED)
        model_default, H_default = _modal_history(None, "modal_default", 0.3, phi_accepted=0.05)
        model_unit, H_unit = _modal_history(1.0, "modal_unit", 0.3, phi_accepted=0.05)
        assert model_default.has_dev_degradation is False
        assert model_unit.has_dev_degradation is False
        assert float(np.max(np.abs(H_default - (traceful_open + traceless)))) < 1e-12
        assert np.array_equal(H_default, H_unit)

    def test_drive_ratio_reads_the_live_phi_not_the_accepted_one(self):
        beta, phi_accepted, phi_live = 1.3, 0.05, 0.75
        traceful_open, traceless = _amor_parts(MIXED)
        ratio_live = beta * _omega(phi_live) ** (beta - 1.0)
        ratio_accepted = beta * _omega(phi_accepted) ** (beta - 1.0)
        assert abs(ratio_live / ratio_accepted - 1.0) > 0.5

        _, H = _modal_history(beta, "modal_lag", phi_live, phi_accepted=phi_accepted)
        expected_live = traceful_open + ratio_live * traceless
        expected_accepted = traceful_open + ratio_accepted * traceless
        assert float(np.max(np.abs(H - expected_live))) < 1e-12
        assert float(np.max(np.abs(H - expected_accepted))) > 1e-9 * expected_live

        _, H_other = _modal_history(beta, "modal_lag_alt", phi_live, phi_accepted=0.4)
        assert float(np.max(np.abs(H - H_other))) < 1e-12


# ---------------------------------------------------------------------------
# pure phase versus composite boxel at identical effective C
# ---------------------------------------------------------------------------
IDENTICAL_E = 120.0
IDENTICAL_NU = 0.27
IDENTICAL_K = IDENTICAL_E / (3.0 * (1.0 - 2.0 * IDENTICAL_NU))
PARITY_EPS = np.diag([1.5e-3, 4.0e-4, 4.0e-4])
PARITY_EPS_SHEAR = np.array(
    [
        [1.5e-3, 3.0e-3, -2.0e-3],
        [3.0e-3, 4.0e-4, 2.5e-3],
        [-2.0e-3, 2.5e-3, 4.0e-4],
    ]
)


def build_parity_bridge():
    """A composite-boxel bridge whose four phases are one isotropic SPALL material.

    The laminate condensation of identical phases is that phase, so every boxel's
    ``C_eff`` equals the pure ``C`` and any History difference is a drive-definition one.
    """
    params = combo_builders.params_for_fixture(FIXTURE)
    bundle = assemble_composite_boxel_bundle(params)
    pf = PFModelParams(pf_type="spall", params=PFParams(Gc=1.0, ell=1.0, xi=1.0, a1=1.0, a2=0.0))
    physical = [
        MaterialConfig(
            id=i,
            type="Elastic",
            Elastic={"E": IDENTICAL_E, "nu": IDENTICAL_NU, "rho": 1.0},
            PF_model=pf,
        )
        for i in range(4)
    ]
    models = MaterialFactory.create(
        physical,
        ti_type=ti.f64,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    gops = GOps(dims, max(models.keys()) + 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag", linear_solver="cg", preconditioner="none", rtol=1e-10, maxiter=50
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    bridge = SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=physical,
        microstructure_phases=bundle.runtime_material_id,
        gops=gops,
        mech_solver_bundle=SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64),
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=True,
        sim_name="pf_drive_parity",
        output_folder="/tmp/tifft_pf_drive_parity",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        composite_bundle=bundle,
        output_field_names=["stress", "strain", "damage_full"],
        composite_pf={"Gc": 1.0, "ell": 1.0, "xi": 1.0, "a1": 1.0, "a2": 0.0},
        irreversibility_via_bounds=True,
    )
    return bridge, dims


def split_history_by_population(bridge, dims):
    """``(pure_H, composite_H)`` over the PFF dofs."""
    history = bridge.sim_data.History.to_numpy()
    dm = bridge.domain_manager
    voxel_to_dof = dm.pff_dof_map.voxel_to_dof.to_numpy()
    pure, composite = [], []
    for domain in dm.domains:
        is_comp = domain.constitutive_kind in ("composite_pair", "composite_multiphase")
        for flat_idx in np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int64):
            dof = int(voxel_to_dof[np.unravel_index(flat_idx, dims)])
            if dof >= 0:
                (composite if is_comp else pure).append(float(history[dof]))
    return np.asarray(pure), np.asarray(composite)


def _composite_history(bridge, dims, eps):
    sd = bridge.sim_data
    sd.History.fill(0.0)
    uniform_strain(sd, eps)
    bridge.update_history_for_domain()
    return split_history_by_population(bridge, dims)


class TestPureVersusCompositeDrive:
    @pytest.mark.parametrize("eps", [PARITY_EPS, PARITY_EPS_SHEAR], ids=["tensile", "shear"])
    def test_identical_effective_C_gives_identical_drive(self, eps):
        bridge, dims = build_parity_bridge()
        pure, composite = _composite_history(bridge, dims, eps)
        assert pure.size > 0 and composite.size > 0
        want = _tensile_volumetric_energy(IDENTICAL_K, eps)
        assert want > 0.0
        np.testing.assert_allclose(pure, want, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(composite, want, rtol=1e-10, atol=0.0)

    def test_stored_C_eff_is_the_pure_phase_C(self):
        """The premise of the parity test, checked against the 4-tensor trace."""
        bridge, _dims = build_parity_bridge()
        C4 = isotropic_C4_from_Ev(IDENTICAL_E, IDENTICAL_NU)
        assert bulk_modulus_from_tensor4(C4) == pytest.approx(IDENTICAL_K, rel=RTOL)
        checked = 0
        for domain in bridge.domain_manager.domains:
            if domain.constitutive_kind not in ("composite_pair", "composite_multiphase"):
                continue
            C6 = np.asarray(domain.composite_data.C_eff_p2.to_numpy())
            for k in range(C6.shape[0]):
                assert bulk_modulus_from_voigt_pattern2(C6[k]) == pytest.approx(
                    IDENTICAL_K, rel=1e-10
                )
                checked += 1
        assert checked > 0

    def test_composite_history_falls_on_unloading_under_bounds(self):
        bridge, _dims = build_parity_bridge()
        sd = bridge.sim_data
        sd.History.fill(0.0)
        seen = []
        for scale in (0.5, 1.0, 0.4):
            uniform_strain(sd, scale * PARITY_EPS)
            bridge.update_history_for_domain()
            seen.append(sd.History.to_numpy().copy())
        assert np.all(seen[1] > seen[0])
        np.testing.assert_allclose(seen[2], seen[1] * 0.4**2, rtol=1e-10, atol=0.0)

    def test_pure_deviatoric_strain_drives_nothing(self):
        bridge, dims = build_parity_bridge()
        for eps in (
            np.diag([1.0e-3, -1.0e-3, 0.0]),
            np.diag([2.0e-3, -1.0e-3, -1.0e-3]),
            np.array([[0.0, 3.0e-3, 0.0], [3.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        ):
            pure, composite = _composite_history(bridge, dims, eps)
            np.testing.assert_array_equal(composite, 0.0)
            np.testing.assert_array_equal(pure, 0.0)

    def test_volumetric_extension_is_half_keff_trace_squared(self):
        bridge, dims = build_parity_bridge()
        for e in (1.0e-4, 5.0e-4, 2.0e-3):
            _pure, composite = _composite_history(bridge, dims, np.diag([e, e, e]))
            np.testing.assert_allclose(
                composite, 0.5 * IDENTICAL_K * (3.0 * e) ** 2, rtol=1e-10, atol=0.0
            )

    def test_compression_drives_nothing(self):
        bridge, dims = build_parity_bridge()
        for eps in (
            np.diag([-1.0e-3, -1.0e-3, -1.0e-3]),
            np.array([[2.0e-3, 4.0e-3, 0.0], [4.0e-3, -3.0e-3, 0.0], [0.0, 0.0, -2.0e-3]]),
        ):
            _pure, composite = _composite_history(bridge, dims, eps)
            np.testing.assert_array_equal(composite, 0.0)
