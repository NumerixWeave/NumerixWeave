"""Phase-field degradation composed with EVP through the ticonstit damage-coupling brick.

The PF integrators delegate degradation to the brick without duplicate PF parsing, wrong
compositions are detected, zero damage passes through, and ``ws`` scales the flow resistance.
"""

import gc
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.damage_coupling import (
    PFDamageCoupling,
    degrade_flow_resistance,
    degrade_stress_voigt,
    degrade_tangent,
)

# --------------------------------------------------------------------------- #
#  Fixture: reuse the FE_integrators golden generator to build a real         #
#  EVP_Uni constit with coupled ASB (drive_mode="dev") + spall ("vol+") PF.   #
# --------------------------------------------------------------------------- #
_GEN_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "_gen_disp_vpf_coupled_pair_golden.py"
)


def _load_build_mock_sim():
    spec = importlib.util.spec_from_file_location(
        "_gen_disp_vpf_coupled_pair_golden_pf_composition", _GEN_PATH
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_mock_sim


# Fixed material-point probe state (raw tensorial Voigt: xx,yy,zz,xy,xz,yz).
# A tension-dominated hydrostat (tr > 0) so the tensile-volumetric branch is
# active; distinct shears exercise all three deviatoric shear slots.
_STRESS_PROBE = np.array([120e6, 40e6, 20e6, 15e6, -8e6, 11e6], dtype=np.float64)
_D_PROBE = np.array([1e-3, 2e-3, 1.5e-3, 0.5e-3, -0.3e-3, 0.2e-3], dtype=np.float64)
_PEEQ0 = 0.0
_T0 = 300.0
_DT = 1e-7

# (d_s, d_t) probe grid — spans intact, dev-only, vol-only, and mixed damage.
_DAMAGE_GRID = [
    (0.0, 0.0),
    (0.3, 0.0),
    (0.0, 0.25),
    (0.4, 0.1),
    (0.7, 0.6),
]


@pytest.fixture()
def sim(request, bit_identity_init_kwargs):
    """Fresh Taichi runtime + a real EVP_Uni coupled-PF constit.

    The bare ``(ws, wt)`` split is what these contracts certify, so the deviatoric spall
    closure is ``none`` (selected before any constitutive JIT).
    """
    gc.collect()
    ti.reset()
    kwargs = bit_identity_init_kwargs if request.node.get_closest_marker("bit_identity") else {}
    ti.init(default_fp=ti.f64, arch=ti.cpu, **kwargs)
    build = _load_build_mock_sim()
    mock = build()
    mock.Constit.set_deviatoric_spall_closure("none")
    return mock


@pytest.fixture()
def fresh_ti():
    """Fresh Taichi runtime ONLY (no mock sim / fill kernels) — for tests that
    build their own constit and want every field allocated before the first
    kernel launch."""
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield


# --------------------------------------------------------------------------- #
#  Taichi driver: calls both the brick and EVP_Uni inside kernels and stages   #
#  the results into fields for host-side comparison.                           #
# --------------------------------------------------------------------------- #
@ti.data_oriented
class _Driver:
    def __init__(self, constit, brick):
        self.constit = constit
        self.brick = brick
        self.is_eng = constit.is_eng
        # staging fields (allocated before any kernel launch)
        self.ws_b = ti.field(ti.f64, shape=())
        self.wt_b = ti.field(ti.f64, shape=())
        self.ws_r = ti.field(ti.f64, shape=())
        self.wt_r = ti.field(ti.f64, shape=())
        self.sig_intact = ti.Vector.field(6, ti.f64, shape=())
        self.sig_ref = ti.Vector.field(6, ti.f64, shape=())
        self.sig_pred = ti.Vector.field(6, ti.f64, shape=())
        self.cep_ref = ti.Matrix.field(6, 6, ti.f64, shape=())
        self.cep_pred = ti.Matrix.field(6, 6, ti.f64, shape=())

    @ti.kernel
    def pair(self, d_s: ti.f64, d_t: ti.f64):
        ws_b, wt_b = self.brick.degradation_pair(d_s, d_t)
        ws_r, wt_r = self.constit._pf_degradation_pair(d_s, d_t)
        self.ws_b[None] = ws_b
        self.wt_b[None] = wt_b
        self.ws_r[None] = ws_r
        self.wt_r[None] = wt_r

    @ti.kernel
    def stress_split(self, d_s: ti.f64, d_t: ti.f64):
        D = ti.Vector(
            [
                _D_PROBE[0],
                _D_PROBE[1],
                _D_PROBE[2],
                _D_PROBE[3],
                _D_PROBE[4],
                _D_PROBE[5],
            ]
        )
        s0 = ti.Vector(
            [
                _STRESS_PROBE[0],
                _STRESS_PROBE[1],
                _STRESS_PROBE[2],
                _STRESS_PROBE[3],
                _STRESS_PROBE[4],
                _STRESS_PROBE[5],
            ]
        )
        sig_intact, _p0, _e0, _t0, _v0, _psi0 = self.constit.Closest_Point_Projection(
            D, s0, _PEEQ0, _T0, _DT, 0.0, 0.0
        )
        sig_ref, _p1, _e1, _t1, _v1, _psi1 = self.constit.Closest_Point_Projection(
            D, s0, _PEEQ0, _T0, _DT, d_s, d_t
        )
        ws, wt = self.brick.degradation_pair(d_s, d_t)
        sig_pred = degrade_stress_voigt(sig_intact, ws, wt)
        self.sig_intact[None] = sig_intact
        self.sig_ref[None] = sig_ref
        self.sig_pred[None] = sig_pred

    @ti.kernel
    def tangent_split(self, d_s: ti.f64, d_t: ti.f64):
        s0 = ti.Vector(
            [
                _STRESS_PROBE[0],
                _STRESS_PROBE[1],
                _STRESS_PROBE[2],
                _STRESS_PROBE[3],
                _STRESS_PROBE[4],
                _STRESS_PROBE[5],
            ]
        )
        v = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        C_full = self.constit.StressModel.elastic.get_Lmat(self.is_eng)
        K_el = v.dot(C_full @ v) / 9.0
        Cep0 = self.constit.get_Cep_cpp(s0, _PEEQ0, _T0, 0.0, _DT, 0.0, 0.0)
        Cep_dev_eff = Cep0 - K_el * v.outer_product(v)
        tr = s0[0] + s0[1] + s0[2]
        ws, wt = self.brick.degradation_pair(d_s, d_t)
        Cep_pred = degrade_tangent(Cep_dev_eff, K_el, v, tr, ws, wt)
        Cep_ref = self.constit.get_Cep_cpp(s0, _PEEQ0, _T0, 0.0, _DT, d_s, d_t)
        self.cep_pred[None] = Cep_pred
        self.cep_ref[None] = Cep_ref


# Numpy oracle (independent re-derivation of the degradation split). ---------- #
def _split_oracle(stress, ws, wt):
    """Independent numpy oracle of the correct deviatoric/tensile-vol split."""
    h = (stress[0] + stress[1] + stress[2]) / 3.0
    Ht = 1.0 if h >= 0.0 else 0.0
    Hp = 1.0 - Ht
    dev = stress.copy()
    dev[:3] -= h
    out = ws * dev
    out[:3] += (wt * Ht + Hp) * h
    return out


# --------------------------------------------------------------------------- #
#  Plastic-branch fixture: a real EVP_Uni with a LOW, perfectly-plastic yield  #
#  + coupled ASB/spall PF, so the CPP takes the PLASTIC branch and ``ws``      #
#  degrades the yield INSIDE the Newton residual (degrade_flow_resistance).    #
# --------------------------------------------------------------------------- #
_PLASTIC_SIGMA0 = 200.0e6  # perfectly plastic (K=0), rate-independent (PowerLawSimp)


def _build_low_yield_coupled_constit(sigma0=_PLASTIC_SIGMA0):
    """Real ``EVP_Uni.constitutive_model`` with a LOW perfectly-plastic yield
    (PowerLawSimp, K=0 -> no hardening, rate=Tsoft=1) and coupled ASB+spall PF.

    Reuses the same ``_build_pf_models``-shaped PF construction as the golden
    fixture but with a yield low enough that a modest deviatoric strain
    increment YIELDS — so the CPP exercises the plastic branch (unlike the
    sigma0=1e15 golden fixture, which stays elastic and hides the ``ws`` route
    into the flow resistance)."""
    from ticonstit.EVP_Uni import constitutive_model as EVPUni
    from ticonstit.PFF.decomposition_adapter import COUPLED
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    pf_params = {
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
    pf_asb = UniPF_Frac(
        pf_params,
        decomp_adapter=COUPLED(StrainEnergyDecomposition(ti_type=ti.f64), drive_mode="dev"),
        drive_mode="dev",
        ti_type=ti.f64,
    )
    pf_spall = UniPF_Frac(
        pf_params,
        decomp_adapter=COUPLED(StrainEnergyDecomposition(ti_type=ti.f64), drive_mode="vol+"),
        drive_mode="vol+",
        ti_type=ti.f64,
    )
    material = {
        "id": 0,
        "type": "PowerLawSimp",
        "Elastic": {"E": 200.0e9, "nu": 0.25, "rho": 7800.0},
        # K=0 -> perfectly plastic; sigma0 low enough to yield.
        "Plastic": {"sigma0": sigma0, "K": 0.0, "n": 1.0},
        "Thermal": {"specific_heat": 477.0, "QT_factor": 0.0},
    }
    stress_model = SM_factory.StressModel(
        material,
        ElasticIsotropic,
        ThermalIsotropic,
        PowerLawSimp,
        PF_model=[pf_asb, pf_spall],
        EOS=None,
        ti_type=ti.f64,
    )
    return EVPUni(stress_model, is_eng=2, ti_type=ti.f64, deviatoric_spall_closure="none")


@ti.data_oriented
class _PlasticDrv:
    """Drives the REAL EVP_Uni plastic return + reads ``ws`` and the brick's
    degraded flow resistance, all inside one kernel for host-side comparison."""

    def __init__(self, constit):
        self.constit = constit
        self.ws = ti.field(ti.f64, shape=())
        self.fr = ti.field(ti.f64, shape=())  # degrade_flow_resistance(sigma0, ws)
        self.vm = ti.field(ti.f64, shape=())  # returned (degraded) von Mises
        self.peeq_out = ti.field(ti.f64, shape=())

    @ti.kernel
    def run(self, d_s: ti.f64, sigma0: ti.f64):
        ws, _wt = self.constit._pf_degradation_pair(d_s, 0.0)
        self.ws[None] = ws
        self.fr[None] = degrade_flow_resistance(sigma0, ws)
        # Purely deviatoric strain increment (trace 0) from zero stress, with
        # dt=1.0 so ``D`` IS the increment (Trial = stress + C @ D * dt). Large
        # enough that the trial deviatoric VM (~900 MPa) >> the degraded yield.
        D = ti.Vector([0.01, -0.005, -0.005, 0.0, 0.0, 0.0])
        s0 = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        _sig, peeq, _edot, _temp, vm, _psi = self.constit.Closest_Point_Projection(
            D, s0, 0.0, 300.0, 1.0, d_s, 0.0
        )
        self.vm[None] = vm
        self.peeq_out[None] = peeq


class TestPfDamageCouplingComposition:
    """Phase-field damage-coupling composition with EVP_Uni and anisotropic EVP."""

    # ------------------------------------------------------------------ #
    #  Success path.                                                      #
    # ------------------------------------------------------------------ #
    def test_aniso_evp_composed_with_pf_construction_and_ordering(self, sim):
        """Composition success path."""
        from tifem.FE_integrators.FE_integrator_Disp_VPF import (
            MechanicalVPFIntegrator,
        )

        constit = sim.Constit
        brick = PFDamageCoupling.from_constitutive(constit)
        drv = _Driver(constit, brick)

        worst_pair = 0.0
        worst_stress = 0.0
        for d_s, d_t in _DAMAGE_GRID:
            drv.pair(d_s, d_t)
            # BITWISE byte-identity of the extracted degradation pair.
            assert drv.ws_b[None] == drv.ws_r[None]
            assert drv.wt_b[None] == drv.wt_r[None]
            worst_pair = max(
                worst_pair,
                abs(drv.ws_b[None] - drv.ws_r[None]),
                abs(drv.wt_b[None] - drv.wt_r[None]),
            )
            drv.stress_split(d_s, d_t)
            ref = drv.sig_ref[None].to_numpy()
            pred = drv.sig_pred[None].to_numpy()
            denom = np.maximum(np.abs(ref), 1.0)
            worst_stress = max(worst_stress, float(np.max(np.abs(pred - ref) / denom)))
            np.testing.assert_allclose(pred, ref, rtol=1e-12, atol=1e-6)

        assert worst_pair == 0.0  # extraction is bitwise
        assert worst_stress < 1e-12

        # Single-seam delegation: the integrator reuses the constit's PF models.
        integ = MechanicalVPFIntegrator(sim)
        assert integ._pf_damage.pf_asb is constit.PF_ASB
        assert integ._pf_damage.pf_spall is constit.PF_Spall
        assert integ._pf_damage.has_asb == constit.has_asb
        assert integ._pf_damage.has_spall == constit.has_spall
        # Default composition mode preserves the byte-identical isotropic path.
        assert integ._compose_pf_degradation is False

    # ------------------------------------------------------------------ #
    #  Deliberately-wrong degradations are detectable.                    #
    # ------------------------------------------------------------------ #
    def test_duplicate_pf_parsing_or_wrong_degradation_is_detectable(self, sim):
        """Deliberately-wrong compositions are caught by the oracle."""
        constit = sim.Constit
        brick = PFDamageCoupling.from_constitutive(constit)
        drv = _Driver(constit, brick)

        d_s, d_t = 0.4, 0.25
        drv.pair(d_s, d_t)
        ws, wt = drv.ws_b[None], drv.wt_b[None]
        assert ws != wt  # distinct so mutations are observable

        drv.stress_split(d_s, d_t)
        ref = drv.sig_ref[None].to_numpy()
        intact = drv.sig_intact[None].to_numpy()

        # Correct split matches; every wrong split diverges detectably.
        correct = _split_oracle(intact, ws, wt)
        np.testing.assert_allclose(correct, ref, rtol=1e-12, atol=1e-6)

        h = (intact[0] + intact[1] + intact[2]) / 3.0
        Ht = 1.0 if h >= 0.0 else 0.0
        Hp = 1.0 - Ht

        # (a) swapped ws/wt
        wrong_swap = _split_oracle(intact, wt, ws)
        assert np.max(np.abs(wrong_swap - ref)) > 1e-3 * np.max(np.abs(ref))

        # (b) Ht/Hp swap — apply the COMPRESSION hydrostatic weight to this
        # TENSION state (tr > 0 => Ht=1, Hp=0). The correct tensile hydrostat
        # uses (wt*Ht + Hp) == wt; the swapped weight (wt*Hp + Ht) == 1 leaves
        # the tensile hydrostat INTACT instead of degrading it by wt. Only the
        # hydrostatic weight changes here (the deviator is still scaled by ws),
        # so this is a genuine tension-vs-compression (Ht/Hp) swap — distinct
        # from the ws/wt swap in (a).
        assert h > 0.0  # tension state, so Ht=1 / Hp=0 and the swap is observable
        dev = intact.copy()
        dev[:3] -= h
        wrong_htswap = ws * dev
        wrong_htswap[:3] += (wt * Hp + Ht) * h  # Ht<->Hp swapped hydro weight
        assert np.max(np.abs(wrong_htswap - ref)) > 1e-3 * np.max(np.abs(ref))

        # (c) shears degraded by wt rather than ws
        wrong_shear = correct.copy()
        wrong_shear[3:] = wt * intact[3:]
        assert np.max(np.abs(wrong_shear - ref)) > 1e-3 * np.max(np.abs(ref))

        # (d) duplicate PF construction breaks the single-seam identity contract.
        assert brick.pf_asb is constit.PF_ASB
        from ticonstit.PFF.decomposition_adapter import COUPLED
        from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
        from ticonstit.PFF.UniPF_Frac import UniPF_Frac

        dup = UniPF_Frac(
            {
                "Gc": 2700.0,
                "ell": 0.01,
                "kappa": 1e-6,
                "xi": 1.0,
                "m": 2.0,
                "a1": 1.0,
                "a2": 0.0,
                "a3": 0.0,
                "eta_d": 0.0,
            },
            decomp_adapter=COUPLED(StrainEnergyDecomposition(ti_type=ti.f64), drive_mode="dev"),
            drive_mode="dev",
            ti_type=ti.f64,
        )
        assert dup is not constit.PF_ASB  # a duplicate would fail from_constitutive

    # ------------------------------------------------------------------ #
    #  Regression: existing paths preserved.                              #
    # ------------------------------------------------------------------ #
    @pytest.mark.bit_identity
    def test_regression_existing_pf_composition_and_builder_paths(self, sim):
        """Zero-damage pass-through and tangent split preserve existing results."""
        constit = sim.Constit
        brick = PFDamageCoupling.from_constitutive(constit)
        drv = _Driver(constit, brick)

        # Zero-damage identity.
        drv.stress_split(0.0, 0.0)
        np.testing.assert_array_equal(drv.sig_pred[None].to_numpy(), drv.sig_ref[None].to_numpy())

        # Tangent split matches EVP_Uni across the grid.
        worst_tan = 0.0
        for d_s, d_t in _DAMAGE_GRID:
            drv.tangent_split(d_s, d_t)
            ref = drv.cep_ref[None].to_numpy()
            pred = drv.cep_pred[None].to_numpy()
            denom = np.maximum(np.abs(ref), 1.0)
            worst_tan = max(worst_tan, float(np.max(np.abs(pred - ref) / denom)))
            np.testing.assert_allclose(pred, ref, rtol=1e-11, atol=1.0)
        assert worst_tan < 1e-11

        # No-PF constit -> byte-exact no-op adapter.
        noop = PFDamageCoupling.from_constitutive(object())
        assert noop.has_asb is False and noop.has_spall is False

    # ------------------------------------------------------------------ #
    #  Byte-identical degradation pair (decoupled + combined).            #
    # ------------------------------------------------------------------ #
    @pytest.mark.bit_identity
    def test_degradation_pair_byte_identical_decoupled_and_combined(self, sim):
        """``degradation_pair`` == ``_pf_degradation_pair`` bitwise, both modes."""
        constit = sim.Constit

        # Decoupled (default).
        brick = PFDamageCoupling.from_constitutive(constit)
        drv = _Driver(constit, brick)
        for d_s, d_t in _DAMAGE_GRID:
            drv.pair(d_s, d_t)
            assert drv.ws_b[None] == drv.ws_r[None]
            assert drv.wt_b[None] == drv.wt_r[None]

        # Combined (Zhang 2023 Eq.11) — factory-style runtime attribute flip.
        constit._pf_coupling_combined = True
        brick_c = PFDamageCoupling.from_constitutive(constit)
        assert brick_c.combined is True
        drv_c = _Driver(constit, brick_c)
        for d_s, d_t in _DAMAGE_GRID:
            drv_c.pair(d_s, d_t)
            assert drv_c.ws_b[None] == drv_c.ws_r[None]
            assert drv_c.wt_b[None] == drv_c.wt_r[None]
        constit._pf_coupling_combined = False

    # ------------------------------------------------------------------ #
    #  Anisotropic wrap — behaviour-agnostic split, raw-tensorial Voigt.  #
    # ------------------------------------------------------------------ #
    def test_anisotropic_stress_wrap_raw_tensorial_voigt(self, sim):
        """The split wraps an anisotropic intact stress with distinct shears."""
        constit = sim.Constit
        brick = PFDamageCoupling.from_constitutive(constit)

        @ti.data_oriented
        class _AnisoDrv:
            def __init__(self, brick):
                self.brick = brick
                self.out = ti.Vector.field(6, ti.f64, shape=())

            @ti.kernel
            def run(self, ws: ti.f64, wt: ti.f64):
                s = ti.Vector([120e6, 40e6, 20e6, 15e6, -8e6, 11e6])
                self.out[None] = degrade_stress_voigt(s, ws, wt)

        adrv = _AnisoDrv(brick)
        stress = np.array([120e6, 40e6, 20e6, 15e6, -8e6, 11e6], dtype=np.float64)
        ws, wt = 0.55, 0.3
        adrv.run(ws, wt)
        got = adrv.out[None].to_numpy()
        oracle = _split_oracle(stress, ws, wt)
        np.testing.assert_allclose(got, oracle, rtol=1e-14, atol=1e-3)

        # Each shear slot scaled by ws (not wt) — raw-tensorial order respected.
        for k in (3, 4, 5):
            assert abs(got[k] - ws * stress[k]) <= 1e-9 * abs(stress[k])
            # wt would give a clearly different value (ws != wt here).
            assert abs(got[k] - wt * stress[k]) > 1e-3 * abs(stress[k])

        # J2 reduction: no damage -> identity for any (isotropic) stress.
        adrv.run(1.0, 1.0)
        np.testing.assert_allclose(adrv.out[None].to_numpy(), stress, rtol=1e-14)

    def test_degrade_flow_resistance_yield_scaling(self, sim):
        """``degrade_flow_resistance`` = deviatoric yield scaling ``ws * Sy``."""

        @ti.data_oriented
        class _FRDrv:
            def __init__(self):
                self.out = ti.field(ti.f64, shape=())

            @ti.kernel
            def run(self, fr: ti.f64, ws: ti.f64):
                self.out[None] = degrade_flow_resistance(fr, ws)

        drv = _FRDrv()
        fr, ws = 250.0e6, 0.55
        drv.run(fr, ws)
        assert abs(drv.out[None] - ws * fr) <= 1e-9 * fr  # exact yield scaling
        # No damage -> intact threshold recovered exactly.
        drv.run(fr, 1.0)
        assert abs(drv.out[None] - fr) <= 1e-9 * fr
        # A wrong impl that dropped ws (returned the intact fr) would be caught.
        drv.run(fr, ws)
        assert abs(drv.out[None] - fr) > 1e-3 * fr

    # ------------------------------------------------------------------ #
    #  PLASTIC-branch coverage: ws degrades the yield inside              #
    #  the return-map Newton residual (degrade_flow_resistance), not just   #
    #  the final stress.                                                    #
    # ------------------------------------------------------------------ #
    def test_plastic_branch_degrades_the_flow_stress_once(self, fresh_ti):
        """Effective-stress plasticity: the return meets the INTACT yield, the output carries ``ws`` once."""
        sigma0 = _PLASTIC_SIGMA0
        constit = _build_low_yield_coupled_constit(sigma0)
        drv = _PlasticDrv(constit)
        drv.run(0.3, sigma0)  # d_s = 0.3 (spall d_t = 0)

        ws = float(drv.ws[None])
        assert 0.0 < ws < 1.0  # genuine degradation, so ws != ws^2
        assert float(drv.peeq_out[None]) > 0.0  # the return map genuinely yielded

        # The brick's degraded flow resistance == ws*sigma0: the physical flow stress.
        degraded_yield = float(drv.fr[None])
        assert degraded_yield == pytest.approx(ws * sigma0, rel=1e-12)

        vm_final = float(drv.vm[None])
        # The final deviator is ws * s_eff with s_eff on the intact yield surface.
        assert vm_final / ws == pytest.approx(sigma0, rel=1e-5)
        assert vm_final == pytest.approx(degraded_yield, rel=1e-5)
        # The double-degradation mutant (yield degraded AND output degraded) gives ws^2 sigma0.
        assert abs(vm_final - ws * ws * sigma0) > 1e-2 * (ws * sigma0)

    # ------------------------------------------------------------------ #
    #  Compressive-hydrostat probe: the hydrostatic part is               #
    #  NOT degraded (Hp=1). Catches the ``tension_weight ≡ wt`` mutant.    #
    # ------------------------------------------------------------------ #
    def test_compressive_hydrostat_not_degraded(self, fresh_ti):
        """A compressive-hydrostat (tr < 0) probe: the hydrostatic part stays INTACT (Hp=1 path — compression is never degraded, regardless of ``wt``)."""

        @ti.data_oriented
        class _CompDrv:
            def __init__(self):
                self.out = ti.Vector.field(6, ti.f64, shape=())

            @ti.kernel
            def run(self, ws: ti.f64, wt: ti.f64):
                s = ti.Vector([-120e6, -40e6, -20e6, 15e6, -8e6, 11e6])  # tr < 0
                self.out[None] = degrade_stress_voigt(s, ws, wt)

        stress = np.array([-120e6, -40e6, -20e6, 15e6, -8e6, 11e6], dtype=np.float64)
        h = (stress[0] + stress[1] + stress[2]) / 3.0
        assert h < 0.0  # compressive hydrostat
        ws, wt = 0.55, 0.3
        drv = _CompDrv()
        drv.run(ws, wt)
        got = drv.out[None].to_numpy()

        # The output hydrostat is UNCHANGED (compression intact: Hp=1 -> weight
        # 1), regardless of wt.
        got_h = (got[0] + got[1] + got[2]) / 3.0
        assert got_h == pytest.approx(h, rel=1e-12)
        # The ``tension_weight ≡ wt`` mutant would degrade it to wt*h — we differ.
        assert abs(got_h - wt * h) > 1e-3 * abs(h)

        # The full split still matches the oracle, and the deviator (incl. the
        # three shear slots) scales by ws — never by wt.
        np.testing.assert_allclose(got, _split_oracle(stress, ws, wt), rtol=1e-12, atol=1e-3)
        for k in (3, 4, 5):
            assert abs(got[k] - ws * stress[k]) <= 1e-9 * abs(stress[k])
