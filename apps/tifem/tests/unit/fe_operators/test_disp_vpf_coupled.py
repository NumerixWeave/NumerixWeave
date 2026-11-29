"""MechanicalVPFIntegrator damage-pair selection.

Single mode uses ``(d_s, d_t) = (Phi, Phi)``, reproduces the stored single-HEX8
Force/Stress/Strain snapshot and never reads ``Phi_shear``; coupled mode routes
``Phi_shear`` into ``d_s`` and ``Phi`` into ``d_t``.
"""

from __future__ import annotations

import gc
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import taichi as ti


def _load_golden_sim_builder():
    """Load ``build_mock_sim`` from the generator script (no package layout)."""
    gen_path = (
        Path(__file__).resolve().parents[2] / "fixtures" / "_gen_disp_vpf_coupled_pair_golden.py"
    )
    spec = importlib.util.spec_from_file_location("_gen_disp_vpf_coupled_pair_golden", gen_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_mock_sim


_build_golden_sim = _load_golden_sim_builder()

_GOLDEN_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "disp_vpf_coupled_pair_golden.npz"


def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _build_coupled_sim(phi_value: float, phi_shear_value: float):
    sim = _build_golden_sim()
    sim.Phi.fill(phi_value)
    sim.Phi_shear = ti.field(ti.f64, shape=(sim.Nnodes,))
    sim.Phi_shear.fill(phi_shear_value)
    sim.Force.fill(0.0)
    return sim


def _build_no_phi_shear_sim():
    sim = _build_golden_sim()
    sim.Force.fill(0.0)
    assert not hasattr(sim, "Phi_shear"), (
        "Golden Sim must not allocate Phi_shear — single-mode contract."
    )
    return sim


class TestDispVPFCoupledPair:
    def test_single_mode_matches_golden_snapshot(self, taichi_initialized):
        if taichi_initialized is None:
            pytest.skip("Taichi not available")
        assert _GOLDEN_PATH.is_file(), (
            f"Golden snapshot missing at {_GOLDEN_PATH}. "
            f"Run apps/tifem/tests/fixtures/_gen_disp_vpf_coupled_pair_golden.py "
            f"to regenerate."
        )
        _fresh_taichi()

        from tifem.FE_integrators.FE_integrator_Disp_VPF import (
            MechanicalVPFIntegrator,
        )

        sim = _build_golden_sim()
        integrator = MechanicalVPFIntegrator(sim)
        assert integrator._coupled_pf is False
        assert integrator._formulation == "small_strain"

        sim.Force.fill(0.0)
        integrator.Calc_Inner_Force()
        force = sim.Force.to_numpy()
        stress = sim.Stress.to_numpy()
        strain = sim.Strain.to_numpy()

        golden = np.load(_GOLDEN_PATH)
        np.testing.assert_allclose(
            force,
            golden["force"],
            rtol=1e-10,
            atol=1e-12,
            err_msg="Force diverged from golden snapshot",
        )
        np.testing.assert_allclose(
            stress,
            golden["stress"],
            rtol=1e-10,
            atol=1e-12,
            err_msg="Stress diverged from golden snapshot",
        )
        np.testing.assert_allclose(
            strain,
            golden["strain"],
            rtol=1e-10,
            atol=1e-12,
            err_msg="Strain diverged from golden snapshot",
        )

    def test_single_mode_real_compile_under_no_phi_shear(self, taichi_initialized):
        if taichi_initialized is None:
            pytest.skip("Taichi not available")
        _fresh_taichi()

        from tifem.FE_integrators.FE_integrator_Disp_VPF import (
            MechanicalVPFIntegrator,
        )

        sim = _build_no_phi_shear_sim()
        assert not hasattr(sim, "Phi_shear")

        integrator = MechanicalVPFIntegrator(sim)
        assert integrator._coupled_pf is False
        # JIT must succeed; force must be non-trivial.
        sim.Force.fill(0.0)
        integrator.Calc_Inner_Force()
        force = sim.Force.to_numpy()
        assert np.isfinite(force).all(), "Force contains NaN/Inf"
        assert np.abs(force).max() > 0.0, (
            f"Force is trivially zero under single-mode no-Phi_shear: {force}"
        )

    def test_coupled_mode_distinct_phi_and_phi_shear_diverge_per_dual_degradation(
        self, taichi_initialized
    ):
        if taichi_initialized is None:
            pytest.skip("Taichi not available")
        _fresh_taichi()

        from tifem.FE_integrators.FE_integrator_Disp_VPF import (
            MechanicalVPFIntegrator,
        )

        # Degenerate coupled: Phi == Phi_shear == 0.1.
        sim_deg = _build_coupled_sim(phi_value=0.1, phi_shear_value=0.1)
        integrator_deg = MechanicalVPFIntegrator(sim_deg)
        integrator_deg._coupled_pf = True
        assert sim_deg.Constit.has_asb is True
        assert sim_deg.Constit.has_spall is True
        sim_deg.Force.fill(0.0)
        integrator_deg.Calc_Inner_Force()
        force_deg = sim_deg.Force.to_numpy().copy()
        stress_deg = sim_deg.Stress.to_numpy().copy()

        # Distinct coupled: Phi=0.1, Phi_shear=0.4 — ws should differ from wt.
        # ws = PF_ASB.degradation(0.4) ≠ wt = PF_Spall.degradation(0.1)
        _fresh_taichi()
        sim_dist = _build_coupled_sim(phi_value=0.1, phi_shear_value=0.4)
        integrator_dist = MechanicalVPFIntegrator(sim_dist)
        integrator_dist._coupled_pf = True
        sim_dist.Force.fill(0.0)
        integrator_dist.Calc_Inner_Force()
        force_dist = sim_dist.Force.to_numpy().copy()
        stress_dist = sim_dist.Stress.to_numpy().copy()

        # Both runs must produce finite, non-trivial force.
        for name, arr in (("deg", force_deg), ("dist", force_dist)):
            assert np.isfinite(arr).all(), f"{name} Force has NaN/Inf"
            assert np.abs(arr).max() > 0.0, f"{name} Force is trivially zero"

        # The distinct-phi case must diverge from the degenerate one — proves
        # ``d_s`` actually reads Phi_shear (otherwise both branches collapse
        # to the same single-phi value and the force matches the degenerate
        # case exactly).
        rel_force = np.abs(force_dist - force_deg).max() / np.abs(force_deg).max()
        assert rel_force > 1e-3, (
            f"Distinct-Phi/Phi_shear force did not diverge from degenerate "
            f"coupled case (rel diff = {rel_force:.3e}). "
            f"_select_damage_pair is not routing Phi_shear into d_s."
        )
        # Same check on the stress — physical proof that ASB-vs-SPALL
        # degradation factors land on different components.
        rel_stress = np.abs(stress_dist - stress_deg).max() / np.abs(stress_deg).max()
        assert rel_stress > 1e-3, (
            f"Distinct-Phi/Phi_shear stress did not diverge from degenerate "
            f"coupled case (rel diff = {rel_stress:.3e})."
        )
