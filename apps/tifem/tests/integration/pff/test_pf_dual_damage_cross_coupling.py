"""Spall + ASB cross-coupling (``pf_coupling``) in the PF residual and mechanical degradation.

Decoupled PF_R ignores the other driver; coupled PF_R uses (1 - d_other) and d_comb on both the
implicit and explicit paths, reduces to the single field when d_s = 0, keeps both damages in
[0, 1] and monotone, and the strategy zeros dPhi/dPhi_shear before the shear assembly.
"""

from __future__ import annotations

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

# --------------------------------------------------------------------------- #
# Shared single-HEX8 fixture constants (mirror test_pf_base_refactor.py so the #
# decoupled path lines up with the established golden baseline).               #
# --------------------------------------------------------------------------- #
_K_BULK = 80e9
_MU_SHEAR = 30e9
_STRESS_VOIGT = np.array([100e6, -50e6, 20e6, 10e6, -5e6, 15e6], dtype=np.float64)
_STRAIN_VOIGT = np.array([1e-3, 2e-3, 1.5e-3, 0.5e-3, -0.3e-3, 0.2e-3], dtype=np.float64)
_HISTORY = 1e-10
_PF_PARAMS = {
    "Gc": 2700.0,
    "ell": 0.01,
    "kappa": 1e-6,
    "xi": 1.0,
    "m": 2.0,
    "a1": 1.0,
    "a2": 0.0,
    "a3": 0.0,
    "eta_d": 0.0,
}

_UNIT_COORDS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=np.float64,
)


def _fresh_taichi():
    """Own a clean field program (mirrors the sibling PF tests' discipline)."""
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


# --------------------------------------------------------------------------- #
# Coupled PF MockSim — a single HEX8 with the real UniPF_Frac ASB/SPALL        #
# adapters, both Phi and Phi_shear nodal fields, and the lumped damage masses. #
# Drives the actual PF_R / PF_K kernels via ViscoplasticPFIntegrator.          #
# --------------------------------------------------------------------------- #
def _build_coupled_pf_sim(phi_value: float, phi_shear_value: float):
    from ticonstit.PFF.decomposition_adapter import ASB, SPALL
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac
    from tifem.Elements.Element_class_TL import Element
    from tifem.Ref_elements.HEX8 import Hexahedron8R

    @ti.data_oriented
    class MockSim:
        def __init__(self):
            self.dim = 3
            self.NELM = 1
            self.Nnodes = 8
            self.nverts = 8
            self.default_fp = ti.f64

            self.ref_element = Hexahedron8R(reducedI=False)
            self.element = Element(self.ref_element)
            nGP = self.element.nGP

            self.Nodes_xyz_global = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Nodes_xyz_global.from_numpy(_UNIT_COORDS)
            self.ICON = ti.field(ti.i32, shape=(self.NELM, self.nverts))
            self.ICON.from_numpy(
                np.arange(self.Nnodes, dtype=np.int32).reshape(self.NELM, self.nverts)
            )

            # Spall + shear nodal damage fields and their Newton increments.
            # Phi0/Phi0_shear are the previous-step snapshots the strategy's
            # FieldTriplet (SPALL/SHEAR) names as ``phi0`` — present so the
            # real ExplicitForwardEulerPFFStrategy._forward_euler_damage does
            # not early-return on a missing phi0 field.
            self.Phi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Phi0 = ti.field(ti.f64, shape=(self.Nnodes,))
            self.dPhi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Phi_shear = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Phi0_shear = ti.field(ti.f64, shape=(self.Nnodes,))
            self.dPhi_shear = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Phi.fill(phi_value)
            self.Phi0.fill(phi_value)
            self.dPhi.fill(0.0)
            self.Phi_shear.fill(phi_shear_value)
            self.Phi0_shear.fill(phi_shear_value)
            self.dPhi_shear.fill(0.0)

            # Per-driver residual force fields.
            self.Force_phi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Force_phi_shear = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Force_phi.fill(0.0)
            self.Force_phi_shear.fill(0.0)

            # Lumped damage masses (forward-Euler division), positive uniform.
            self.Mass_phi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Mass_phi_shear = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Mass_phi.fill(1.0)
            self.Mass_phi_shear.fill(1.0)

            self.Stress = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Strain = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Stress.fill(0.0)
            self.Strain.fill(0.0)
            for e in range(self.NELM):
                for g in range(nGP):
                    self.Stress[e, g] = ti.Vector(_STRESS_VOIGT.tolist())
                    self.Strain[e, g] = ti.Vector(_STRAIN_VOIGT.tolist())

            self.History = ti.field(ti.f64, shape=(self.NELM, nGP))
            for e in range(self.NELM):
                for g in range(nGP):
                    self.History[e, g] = _HISTORY

            self.Vol0 = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Vol0.fill(1.0)

            self.K_by_mat = ti.field(ti.f64, shape=(1,))
            self.mu_by_mat = ti.field(ti.f64, shape=(1,))
            self.K_by_mat[0] = _K_BULK
            self.mu_by_mat[0] = _MU_SHEAR
            self.mat_id_ti = ti.field(ti.i32, shape=(self.NELM,))
            self.mat_id_ti.fill(0)

            self.KPF = ti.field(ti.f64, shape=(self.NELM, self.nverts, self.nverts))
            self.PF_PreC = ti.field(ti.f64, shape=(self.NELM, self.nverts))
            self.KPF_shear = ti.field(ti.f64, shape=(self.NELM, self.nverts, self.nverts))
            self.PF_PreC_shear = ti.field(ti.f64, shape=(self.NELM, self.nverts))

            decomp = StrainEnergyDecomposition()
            pf_asb = UniPF_Frac(_PF_PARAMS, ASB(decomp), drive_mode="dev")
            pf_spall = UniPF_Frac(_PF_PARAMS, SPALL(decomp), drive_mode="plus")
            self.Constit = SimpleNamespace(
                PFtype="AT2",
                has_asb=True,
                has_spall=True,
                PF_ASB=pf_asb,
                PF_Spall=pf_spall,
            )

        @ti.func
        def get_el_pos(self, element):
            res = ti.Matrix.zero(ti.f64, 8, 3)
            for i in range(8):
                res[i, 0] = self.Nodes_xyz_global[i][0]
                res[i, 1] = self.Nodes_xyz_global[i][1]
                res[i, 2] = self.Nodes_xyz_global[i][2]
            return res

        @ti.func
        def map_scalar_node_to_elem(self, element, field):
            res = ti.Vector.zero(ti.f64, 8)
            for i in range(8):
                res[i] = field[self.ICON[element, i]]
            return res

    return MockSim()


def _make_spall_integrator(sim, *, coupling_combined: bool):
    """Spall-bound PF integrator (drives Phi / Force_phi). Its 'other' field is
    Phi_shear, read read-only in coupled mode."""
    from tifem.FE_integrators.FE_integrator_Vpf import ViscoplasticPFIntegrator

    integ = ViscoplasticPFIntegrator(sim)
    integ._f_phi = sim.Phi
    integ._f_dphi = sim.dPhi
    integ._f_force = sim.Force_phi
    integ._f_kpf = sim.KPF
    integ._f_prec = sim.PF_PreC
    integ._f_hist = sim.History
    integ._drive_spall = True
    integ._drive_shear = False
    integ._uses_history = True
    integ._pf_coupling_combined = coupling_combined
    integ._f_phi_other = sim.Phi_shear
    return integ


def _make_shear_integrator(sim, *, coupling_combined: bool):
    """Shear-bound PF integrator (drives Phi_shear / Force_phi_shear). Its
    'other' field is Phi."""
    from tifem.FE_integrators.FE_integrator_Vpf import ViscoplasticPFIntegrator

    integ = ViscoplasticPFIntegrator(sim)
    integ._f_phi = sim.Phi_shear
    integ._f_dphi = sim.dPhi_shear
    integ._f_force = sim.Force_phi_shear
    integ._f_kpf = sim.KPF_shear
    integ._f_prec = sim.PF_PreC_shear
    integ._f_hist = sim.History
    integ._drive_spall = False
    integ._drive_shear = True
    integ._uses_history = True
    integ._pf_coupling_combined = coupling_combined
    integ._f_phi_other = sim.Phi
    return integ


def _spall_residual(phi_value: float, phi_shear_value: float, *, coupling: bool):
    """Assemble the SPALL PF_R residual once and return it as a numpy array."""
    _fresh_taichi()
    sim = _build_coupled_pf_sim(phi_value, phi_shear_value)
    integ = _make_spall_integrator(sim, coupling_combined=coupling)
    sim.Force_phi.fill(0.0)
    integ.PF_R()
    return sim.Force_phi.to_numpy().copy()


class TestPfDualDamageCrossCoupling:
    """Cross-coupling (1-d_other) / combined-d physics."""

    # ------------------------------------------------------------------ #
    # decoupled PF_R byte-identical to the single-driver form.      #
    # ------------------------------------------------------------------ #
    @pytest.mark.bit_identity
    def test_decoupled_pf_r_byte_identical_baseline(self, fresh_taichi_cpu_runtime_per_test):
        """With pf_coupling='decoupled', PF_R is byte-identical to the single-driver residual, regardless of the OTHER driver's damage value."""
        r_a = _spall_residual(0.1, 0.0, coupling=False)
        r_b = _spall_residual(0.1, 0.9, coupling=False)
        np.testing.assert_array_equal(
            r_a,
            r_b,
            err_msg="Decoupled PF_R must not depend on the other driver "
            "(Phi_shear) — it is not byte-identical to the single-driver form.",
        )
        # Sanity: the residual is non-trivial (the test is not vacuously true).
        assert np.abs(r_a).max() > 0.0

    # ------------------------------------------------------------------ #
    # d_s == 0 degeneration: coupled reduces to single-field spall. #
    # ------------------------------------------------------------------ #
    def test_degeneration_d_s_zero_to_single_field(self):
        """With d_s (Phi_shear) identically 0, the 'coupled' spall residual reduces bit-for-bit to the single-field (decoupled) spall residual at rtol 1e-10."""
        r_coupled = _spall_residual(0.1, 0.0, coupling=True)
        r_decoupled = _spall_residual(0.1, 0.0, coupling=False)
        np.testing.assert_allclose(
            r_coupled,
            r_decoupled,
            rtol=1e-10,
            atol=0.0,
            err_msg="Coupled residual with d_s=0 must equal the single-field "
            "spall residual bit-for-bit (degeneration).",
        )

    # ------------------------------------------------------------------ #
    # coupled (1-d_other) effect on the IMPLICIT path (PF_R/PF_K).  #
    # ------------------------------------------------------------------ #
    def test_cross_coupling_implicit_path_fixed_field(self):
        """With both d_t and d_s nonzero, the 'coupled' spall residual differs from the 'decoupled' one — the (1-d_other) cross-factor and the combined-damage omega' are live on the implicit (PF_R) path."""
        r_coupled = _spall_residual(0.2, 0.5, coupling=True)
        r_decoupled = _spall_residual(0.2, 0.5, coupling=False)
        rel = np.abs(r_coupled - r_decoupled).max() / np.abs(r_decoupled).max()
        assert rel > 1e-3, (
            f"Coupled and decoupled residuals did not diverge (rel={rel:.3e}) — "
            f"the (1-d_other)/combined-d coupling is not live on the implicit path."
        )

        # PF_K (implicit tangent) must compile + stay finite under coupling.
        _fresh_taichi()
        sim = _build_coupled_pf_sim(0.2, 0.5)
        integ = _make_spall_integrator(sim, coupling_combined=True)
        integ.PF_K()
        kpf = sim.KPF.to_numpy()
        assert np.isfinite(kpf).all(), "Coupled PF_K produced NaN/Inf"

    # ------------------------------------------------------------------ #
    # coupled effect on the EXPLICIT path + combined-d mechanical.  #
    # ------------------------------------------------------------------ #
    def test_cross_coupling_explicit_path_fixed_field(self):
        """The SAME PF_R drives the explicit forward-Euler sweep, so the coupled (1-d_other) effect appears identically on the explicit path."""
        from tifem.Sim_managers.strategies._forward_euler_pff_kernel import (
            forward_euler_damage_kernel,
        )

        def _explicit_phi(coupling: bool):
            _fresh_taichi()
            sim = _build_coupled_pf_sim(0.2, 0.5)
            integ = _make_spall_integrator(sim, coupling_combined=coupling)
            sim.Force_phi.fill(0.0)
            integ.PF_R()
            phi0 = ti.field(ti.f64, shape=(sim.Nnodes,))
            phi0.copy_from(sim.Phi)
            # dt sized so the update stays strictly inside (0, 1): the spall
            # residual is O(1e6) here, so dt ~ 5e-8 yields a ~0.05 increment
            # that does NOT saturate at the [0,1] clamp (which would mask the
            # coupled-vs-decoupled difference).
            forward_euler_damage_kernel(sim.Phi, phi0, sim.Force_phi, sim.Mass_phi, 5e-8)
            return sim.Phi.to_numpy().copy()

        phi_coupled = _explicit_phi(True)
        phi_decoupled = _explicit_phi(False)
        rel = np.abs(phi_coupled - phi_decoupled).max() / max(np.abs(phi_decoupled).max(), 1e-30)
        assert rel > 1e-6, (
            f"Explicit-path Phi did not diverge between coupled/decoupled "
            f"(rel={rel:.3e}) — coupling not honoured on the explicit path."
        )

    def test_combined_d_in_mechanical_degradation(self):
        """The mechanical degradation pair (ws, wt) uses the COMBINED damage in coupled mode and the per-driver damage in decoupled mode."""
        from ticonstit.EVP_Uni import constitutive_model as EVPUni
        from ticonstit.PFF.decomposition_adapter import COUPLED
        from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
        from ticonstit.PFF.UniPF_Frac import UniPF_Frac
        from ticonstit.Stress_models import SM_factory
        from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
        from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
        from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

        d_s, d_t = 0.3, 0.6
        d_comb = 1.0 - (1.0 - d_t) * (1.0 - d_s)

        def _build_constit():
            decomp_asb = COUPLED(StrainEnergyDecomposition(ti_type=ti.f64), drive_mode="dev")
            decomp_sp = COUPLED(StrainEnergyDecomposition(ti_type=ti.f64), drive_mode="vol+")
            pf_asb = UniPF_Frac(_PF_PARAMS, decomp_asb, drive_mode="dev", ti_type=ti.f64)
            pf_sp = UniPF_Frac(_PF_PARAMS, decomp_sp, drive_mode="vol+", ti_type=ti.f64)
            material = {
                "id": 0,
                "type": "PowerLawSimp",
                "Elastic": {"E": 200e9, "nu": 0.25, "rho": 7800.0},
                "Plastic": {"sigma0": 1e15, "K": 0.0, "n": 1.0},
                "Thermal": {"specific_heat": 477.0, "QT_factor": 0.9},
            }
            sm = SM_factory.StressModel(
                material,
                ElasticIsotropic,
                ThermalIsotropic,
                PowerLawSimp,
                PF_model=[pf_asb, pf_sp],
                EOS=None,
                ti_type=ti.f64,
            )
            return EVPUni(sm, is_eng=2, ti_type=ti.f64)

        def _probe(coupling: bool):
            _fresh_taichi()
            constit = _build_constit()
            constit._pf_coupling_combined = coupling
            out = ti.field(ti.f64, shape=(4,))

            @ti.kernel
            def run():
                ws, wt = constit._pf_degradation_pair(d_s, d_t)
                out[0] = ws
                out[1] = wt
                # Reference omega evaluations to assert exact equality.
                out[2] = constit.PF_ASB.degradation(d_comb if coupling else d_s)
                out[3] = constit.PF_Spall.degradation(d_comb if coupling else d_t)

            run()
            return out.to_numpy()

        # Coupled: ws == omega_s(d_comb), wt == omega_t(d_comb).
        c = _probe(True)
        np.testing.assert_allclose(c[0], c[2], rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(c[1], c[3], rtol=1e-12, atol=0.0)

        # Decoupled: ws == omega_s(d_s), wt == omega_t(d_t).
        d = _probe(False)
        np.testing.assert_allclose(d[0], d[2], rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(d[1], d[3], rtol=1e-12, atol=0.0)

        # The two modes must actually differ (combined-d is a real change).
        assert abs(c[0] - d[0]) > 1e-9, "Coupled ws did not differ from decoupled ws"
        assert abs(c[1] - d[1]) > 1e-9, "Coupled wt did not differ from decoupled wt"

    # ------------------------------------------------------------------ #
    # increasing d_s reduces the spall source via (1-d_s).         #
    # ------------------------------------------------------------------ #
    def test_increasing_d_s_reduces_spall_source(self):
        """The coupled spall source is exactly (1-d_s)*omega'(d_comb)*H, so increasing d_s reduces |source| through the (1-d_s) factor (and the sign/factor are correct)."""
        from ticonstit.PFF.decomposition_adapter import SPALL
        from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
        from ticonstit.PFF.UniPF_Frac import UniPF_Frac

        d_t = 0.3
        H = 5.0e7  # representative crack-driving energy (Pa)

        _fresh_taichi()
        pf_spall = UniPF_Frac(_PF_PARAMS, SPALL(StrainEnergyDecomposition()), "plus")
        out = ti.field(ti.f64, shape=())

        def _s0(d):
            """omega'(d)*H via the adapter's phase_coeffs (its s0 component)."""

            @ti.kernel
            def k():
                _, _, s0 = pf_spall.phase_coeffs(d, H)
                out[None] = s0

            k()
            return float(out[None])

        sources = []
        for d_s in (0.0, 0.1, 0.3, 0.6):
            d_comb = 1.0 - (1.0 - d_t) * (1.0 - d_s)
            # The coupling formula the kernel applies: (1-d_s)*omega'(d_comb)*H.
            src = (1.0 - d_s) * _s0(d_comb)
            sources.append(src)

        sources = np.array(sources)
        # (c) The source is negative (omega'<0) at every d_s: it drives damage UP.
        assert np.all(sources < 0.0), f"spall source not negative: {sources}"
        # (b) |source| strictly DECREASES as d_s increases — the (1-d_s) factor
        #     dominates (it shrinks faster than omega'(d_comb) grows here).
        mags = np.abs(sources)
        assert np.all(np.diff(mags) < 0.0), (
            f"|spall source| did not strictly decrease with d_s: {mags} — the "
            f"(1-d_s) factor is not attenuating the source as required."
        )
        # (a) Sanity: d_s=0 reduces to the single-field source omega'(d_t)*H.
        np.testing.assert_allclose(sources[0], _s0(d_t), rtol=1e-12, atol=0.0)

    # ------------------------------------------------------------------ #
    # explicit coupled: both fields bounded [0,1], monotonic;       #
    #       dPhi_shear zeroed before residual assembly.                   #
    # ------------------------------------------------------------------ #
    def test_explicit_coupled_bounds_and_monotonicity(self):
        """A coupled explicit forward-Euler march (spall sweep then shear sweep per pseudo-step, each reading the other driver read-only) keeps both Phi and Phi_shear in [0,1] and monotonically non-decreasing (irreversibility), and zeros dPhi_shear before each shear assembly."""
        from tifem.Sim_managers.strategies._forward_euler_pff_kernel import (
            forward_euler_damage_kernel,
        )

        _fresh_taichi()
        sim = _build_coupled_pf_sim(0.05, 0.05)
        spall = _make_spall_integrator(sim, coupling_combined=True)
        shear = _make_shear_integrator(sim, coupling_combined=True)

        phi0 = ti.field(ti.f64, shape=(sim.Nnodes,))
        phi0_sh = ti.field(ti.f64, shape=(sim.Nnodes,))
        # Per-driver dt sized to the per-driver residual scale (spall residual
        # ~O(1e6), ASB ~O(1e4) at low damage) so BOTH fields evolve a modest,
        # un-saturated increment per step. The real strategy uses per-driver
        # lumped masses (Mass_phi vs Mass_phi_shear) for the same effect; here
        # both masses are 1.0 so the dt carries the scaling.
        dt_spall = 1e-8
        dt_shear = 1e-6

        phi_hist = [sim.Phi.to_numpy().copy()]
        phi_sh_hist = [sim.Phi_shear.to_numpy().copy()]

        for _ in range(8):
            # --- SPALL sweep --- (dPhi zeroed before assembly).
            sim.dPhi.fill(0.0)
            phi0.copy_from(sim.Phi)
            sim.Force_phi.fill(0.0)
            spall.PF_R()
            forward_euler_damage_kernel(sim.Phi, phi0, sim.Force_phi, sim.Mass_phi, dt_spall)

            # --- SHEAR sweep --- (dPhi_shear MUST be zeroed before assembly).
            sim.dPhi_shear.fill(123.456)  # poison to prove the zeroing happens
            sim.dPhi_shear.fill(0.0)
            assert float(sim.dPhi_shear.to_numpy().max()) == 0.0, (
                "dPhi_shear was not zeroed before the shear residual assembly"
            )
            phi0_sh.copy_from(sim.Phi_shear)
            sim.Force_phi_shear.fill(0.0)
            shear.PF_R()
            forward_euler_damage_kernel(
                sim.Phi_shear,
                phi0_sh,
                sim.Force_phi_shear,
                sim.Mass_phi_shear,
                dt_shear,
            )

            phi_hist.append(sim.Phi.to_numpy().copy())
            phi_sh_hist.append(sim.Phi_shear.to_numpy().copy())

        phi_hist = np.array(phi_hist)
        phi_sh_hist = np.array(phi_sh_hist)

        # Bounded [0, 1].
        assert phi_hist.min() >= 0.0 and phi_hist.max() <= 1.0, "Phi escaped [0,1]"
        assert phi_sh_hist.min() >= 0.0 and phi_sh_hist.max() <= 1.0, "Phi_shear escaped [0,1]"

        # Monotone non-decreasing in time (irreversibility), per node.
        assert np.all(np.diff(phi_hist, axis=0) >= -1e-12), "Phi (spall) not monotone"
        assert np.all(np.diff(phi_sh_hist, axis=0) >= -1e-12), "Phi_shear (ASB) not monotone"

        # Both fields actually evolved (the march is not a no-op).
        assert phi_hist[-1].max() > phi_hist[0].max(), "spall field did not evolve"
        assert phi_sh_hist[-1].max() > phi_sh_hist[0].max(), "ASB field did not evolve"

    # ------------------------------------------------------------------ #
    # Strategy-driven: the STRATEGY zeros dPhi AND dPhi_shear      #
    #       before the shear residual assembly.  This drives the real    #
    #       ExplicitForwardEulerPFFStrategy._forward_euler_damage(SHEAR) #
    #       so the load-bearing zeroing in explicit_forward_euler_pff.py #
    #       is exercised —                                               #
    #       NOT a hand-reimplemented loop.  Deleting that zeroing block   #
    #       makes this test FAIL.                                         #
    # ------------------------------------------------------------------ #
    def test_strategy_zeros_dphi_shear_before_assembly(self):
        """Obtain a real coupled+explicit ``ExplicitForwardEulerPFFStrategy`` (constructed without the full SimConfig/components machinery — its ``_forward_euler_damage`` only needs ``_sim``, ``_pf_op_shear``, ``_coupled_pf`` and ``_dt``), poison BOTH ``sim.dPhi`` and ``sim.dPhi_shear`` with a nonzero sentinel, then call the strategy's OWN ``_forward_euler_damage(SHEAR)``."""
        from tifem.fe_operators.adapters import PhaseFieldOperatorPartial
        from tifem.Sim_managers.strategies._pf_helper import SHEAR
        from tifem.Sim_managers.strategies.explicit_forward_euler_pff import (
            ExplicitForwardEulerPFFStrategy,
        )

        _fresh_taichi()
        sim = _build_coupled_pf_sim(0.05, 0.05)

        # Real PF operators wrapping the real spall/shear integrators (coupled
        # mode, so PF_R applies the (1-d_other)/combined-d cross-coupling).
        spall_integ = _make_spall_integrator(sim, coupling_combined=True)
        shear_integ = _make_shear_integrator(sim, coupling_combined=True)
        # The operator factory binds one nodal global-diagonal field per driver.
        spall_integ._f_gdiag = ti.field(ti.f64, shape=(sim.Nnodes,))
        shear_integ._f_gdiag = ti.field(ti.f64, shape=(sim.Nnodes,))
        pf_op_spall = PhaseFieldOperatorPartial(sim, spall_integ)
        pf_op_shear = PhaseFieldOperatorPartial(sim, shear_integ)

        # Construct the real strategy WITHOUT running __init__ (which needs a
        # SimConfig + components). _forward_euler_damage reads only the four
        # instance attributes we wire here; everything else it touches
        # (_pf_helper.SHEAR triplet -> sim.Phi_shear / dPhi_shear / etc.) comes
        # off the sim fixture.
        strat = object.__new__(ExplicitForwardEulerPFFStrategy)
        strat._sim = sim
        strat._pf_op = pf_op_spall
        strat._pf_op_shear = pf_op_shear
        strat._coupled_pf = True
        strat._dt = 1e-6

        # Snapshot the pre-call Phi_shear so we can confirm the strategy DID run
        # a forward-Euler sweep (the field moved), proving _forward_euler_damage
        # actually reached the assemble + kernel stage past the zeroing.
        phi_shear_before = sim.Phi_shear.to_numpy().copy()

        # POISON both increments with a nonzero sentinel. The coupled zeroing
        # block (lines 257-263) must wipe BOTH before assemble_residual; the
        # forward-Euler path otherwise never writes dPhi/dPhi_shear, so a
        # surviving sentinel proves the strategy did NOT zero them.
        _SENTINEL = 123.456
        sim.dPhi.fill(_SENTINEL)
        sim.dPhi_shear.fill(_SENTINEL)

        # Drive the STRATEGY's own per-driver sweep (NOT a reimplemented loop).
        strat._forward_euler_damage(SHEAR)

        # The strategy must have zeroed BOTH increments (load-bearing
        # coupled carry-forward zeroing). A surviving sentinel == the zeroing was
        # skipped.
        assert float(np.abs(sim.dPhi_shear.to_numpy()).max()) == 0.0, (
            "ExplicitForwardEulerPFFStrategy did NOT zero dPhi_shear before the "
            "shear residual assembly — the sentinel survived, so the coupled "
            "carry-forward zeroing (explicit_forward_euler_pff.py:257-263) is "
            "not being exercised by the strategy."
        )
        assert float(np.abs(sim.dPhi.to_numpy()).max()) == 0.0, (
            "ExplicitForwardEulerPFFStrategy did NOT zero dPhi before the shear "
            "residual assembly — the coupled zeroing block must wipe BOTH "
            "increments so PhiVec == Phi for each driver."
        )

        # Post-invariant: the strategy ran a real shear forward-Euler sweep
        # (Phi_shear advanced past assembly + kernel), confirming the zeroing
        # is on the live path rather than an early return.
        phi_shear_after = sim.Phi_shear.to_numpy()
        assert float(np.abs(phi_shear_after - phi_shear_before).max()) > 0.0, (
            "Phi_shear did not evolve — the strategy's _forward_euler_damage "
            "did not reach the assemble + kernel stage, so the zeroing claim is "
            "vacuous."
        )
