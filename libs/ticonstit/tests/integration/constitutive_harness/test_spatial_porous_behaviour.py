"""The registered spatial porous (generalized GTN) brick through the material-point driver:
oracle histories, tangents, failure/apex handling, initial detector peaks and Nixon roots."""

import gc
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.oracles import nixon_reference as nref
from constitutive_harness.harness import MaterialPointDriver
from constitutive_harness.spatial_porous_behaviour_adapter import SpatialPorousBehaviourAdapter

from ticonstit import registry
from ticonstit.bricks.damage_coupling import PFDamageCoupling
from ticonstit.bricks.generalized_gtn_behaviour import GeneralizedAnisotropicGTNBehaviour
from ticonstit.criteria import Hill48Criterion, J2Criterion
from ticonstit.criteria.nixon_j2j3 import NixonCriterion, NixonParams
from ticonstit.GTN.generalized_palette import GeneralizedPowerLawHardening
from ticonstit.GTN.generalized_stress_return import STATUS_NUMERICAL_FAILURE, STATUS_PLASTIC
from ticonstit.Mat_Obj_builder import _build_pf_models
from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_PATH = Path(__file__).parents[2] / "unit/gtn/test_generalized_stress_return.py"
_SPEC = importlib.util.spec_from_file_location("_porous_behaviour_support", _PATH)
support = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = support
_SPEC.loader.exec_module(support)
orc = support.orc
OBJ = {}
PF_PARAMS = {
    "Gc": 1.0,
    "ell": 0.01,
    "sigma_c": 1.0,
    "kappa": 1e-4,
    "xi": 1.0,
    "m": 2.0,
    "a1": 1.0,
    "a2": 0.0,
    "a3": 0.0,
    "eta_d": 0.0,
}
DS, TEMP = 0.3, 350.0


def pf_weight(d):
    return 1e-4 + (1 - 1e-4) * (1 - d) ** 2 / ((1 - d) ** 2 + d)


@pytest.fixture(scope="module", autouse=True)
def runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        cfg_optimization=False,
        advanced_optimization=False,
    )
    hp = {
        "sigma0": 300.0,
        "Q_inf": 0.0,
        "b": 6.0,
        "edot0": 1e-3,
        "m": 0.0,
        "alpha": 0.0,
        "T_ref": 293.0,
    }
    car = GeneralizedPowerLawHardening(VoceHardeningModel(hp), rate_floor=1e-7)
    coupling = PFDamageCoupling()
    for name, crit in (("j2", J2Criterion()), ("hill", Hill48Criterion(support.HILL_COEFFS))):
        mat = orc.base_material(
            C=support.C_ISO,
            crit=orc.CRIT_VM if name == "j2" else support.CRIT_HILL48,
            h=0.0,
            m=0.0,
            ws=1.0,
            fNe=0.0,
            fNs=0.0,
            kw=0.0,
        )
        cls = registry.get("brick", "GeneralizedAnisotropicGTN").cls
        assert cls is GeneralizedAnisotropicGTNBehaviour
        brick = cls(
            criterion=crit,
            hardening=car,
            elastic=support.C_ISO,
            params=support.card(mat),
            coupling=coupling,
            criterion_params=0.0,
            core_options={"max_iter": 60, "rel_tol": 1e-13},
        )
        OBJ[name] = (mat, SpatialPorousBehaviourAdapter(brick))
    mat = OBJ["j2"][0]
    explicit = GeneralizedAnisotropicGTNBehaviour(
        criterion=J2Criterion(),
        hardening=car,
        elastic=support.C_ISO,
        params=support.card(mat),
        coupling=coupling,
        criterion_params=0.0,
        mode="explicit",
        core_options={"max_iter": 60, "rel_tol": 1e-13},
    )
    OBJ["explicit"] = (mat, SpatialPorousBehaviourAdapter(explicit))
    bad = GeneralizedAnisotropicGTNBehaviour(
        criterion=J2Criterion(),
        hardening=car,
        elastic=support.C_ISO,
        params=support.card(mat),
        coupling=coupling,
        criterion_params=0.0,
        core_options={"max_iter": 0},
    )
    OBJ["bad"] = (mat, SpatialPorousBehaviourAdapter(bad))
    failure_mat = orc.base_material(**orc.FAIL_MAT_OVER)
    failure_crit = support.KnottedHillSDCriterion()
    failure_crit.configure(failure_mat["crit"])
    failure_car = support.LinearRateCarrier()
    failure_car.configure(failure_mat)
    failure = GeneralizedAnisotropicGTNBehaviour(
        criterion=failure_crit,
        hardening=failure_car,
        elastic=orc.C_RAW,
        params=support.card(failure_mat),
        coupling=coupling,
        criterion_params=0.0,
        core_options={"max_iter": 60},
    )
    OBJ["failure"] = (
        failure_mat,
        SpatialPorousBehaviourAdapter(failure, yield_scale=failure_mat["ws"]),
    )
    apex_mat = orc.base_material(C=support.C_ISO, crit=orc.CRIT_VM)
    apex_crit = support.KnottedHillSDCriterion()
    apex_crit.configure(apex_mat["crit"], apex_nan=1e-6)
    apex_car = support.LinearRateCarrier()
    apex_car.configure(apex_mat)
    apex = GeneralizedAnisotropicGTNBehaviour(
        criterion=apex_crit,
        hardening=apex_car,
        elastic=support.C_ISO,
        params=support.card(apex_mat),
        coupling=coupling,
        criterion_params=0.0,
        core_options={"max_iter": 60},
    )
    OBJ["apex"] = (apex_mat, SpatialPorousBehaviourAdapter(apex, yield_scale=apex_mat["ws"]))
    models = _build_pf_models(
        {"pf_type": "asb", "params": PF_PARAMS},
        use_eos=False,
        elastic_E=200000.0,
        elastic_K=200000.0 / 1.2,
        eos_Kvol=None,
        ti_type=ti.f64,
    )
    coupling = PFDamageCoupling(pf_asb=models[0], has_asb=True)
    elastic = ElasticIsotropic({"E": 200000.0, "nu": 0.3, "rho": 7800.0}, ti_type=ti.f64)
    for name, m, Q_inf in (("rate", 0.02, 200.0), ("nucleation", 0.0, 0.0)):
        hardening = {
            "sigma0": 300.0,
            "Q_inf": Q_inf,
            "b": 6.0,
            "edot0": 1e-3,
            "m": m,
            "alpha": 0.001,
            "T_ref": 293.0,
        }
        car = GeneralizedPowerLawHardening(VoceHardeningModel(hardening), rate_floor=1e-7)
        mat = orc.base_material(
            C=support.C_ISO,
            crit=orc.CRIT_VM,
            h=0.0,
            m=m,
            ws=pf_weight(DS),
            fNe=0.0,
            fNs=0.02,
            sNs=100.0,
            sigN=180.0,
            kw=0.0,
        )
        brick = GeneralizedAnisotropicGTNBehaviour(
            criterion=J2Criterion(),
            hardening=car,
            elastic=elastic,
            params=support.card(mat),
            coupling=coupling,
            criterion_params=0.0,
            core_options={"max_iter": 60, "rel_tol": 1e-13},
        )
        OBJ[f"peak_{name}"] = (hardening, mat, SpatialPorousBehaviourAdapter(brick, d_s_old=DS))
    card = nref.MATERIAL
    values = card["coefficient_values"]
    pars = NixonParams(
        tuple(card["peeq_knots"]), *[tuple(row) for row in values], *map(float, card["a1_a5_a6"])
    )
    criterion = NixonCriterion(pars, ti.f64)
    car = GeneralizedPowerLawHardening(
        VoceHardeningModel(
            {
                "sigma0": 300.0,
                "Q_inf": 0.0,
                "b": 6.0,
                "edot0": 1e-3,
                "m": 0.0,
                "alpha": 0.0,
                "T_ref": 293.0,
            }
        ),
        rate_floor=1e-7,
    )
    mat = orc.base_material(h=0.0, m=0.0, ws=1.0, fNe=0.0, fNs=0.0, kw=0.0, fc=0.1, ff=0.3)
    cls = registry.get("brick", "GeneralizedAnisotropicGTN").cls
    elastic = ElasticIsotropic({"E": 200000.0, "nu": 0.3, "rho": 7800.0}, ti_type=ti.f64)
    brick = cls(
        criterion=criterion,
        hardening=car,
        elastic=elastic,
        params=support.card(mat),
        coupling=PFDamageCoupling(),
        criterion_params=0.0,
        core_options={"max_iter": 60, "rel_tol": 1e-13},
    )
    OBJ["nixon"] = SpatialPorousBehaviourAdapter(brick)
    yield
    OBJ.clear()


def hist_from(state):
    return dict(sig=state["sigma_pre"], **{key: state[key] for key in support.STATE_FIELDS})


@pytest.mark.parametrize("name", ["j2", "hill"])
def test_registry_dispatched_harness_multistep_independent_history(name):
    mat, adapter = OBJ[name]
    initial = adapter.initial_state(alpha=0.25, f=0.04)
    before = adapter.field_ids
    path = np.stack([orc.DEPS_REF, 0.3 * orc.DEPS_REF])
    out = MaterialPointDriver(adapter, dt=1.0).run(path, state0=initial, tangent=True)
    hist = hist_from(initial)
    for i, deps in enumerate(path):
        hist, ref = orc.integrate_step(mat, hist, deps, 1.0)
        assert ref["status"] == "plastic"
        np.testing.assert_allclose(out.sigma_history[i], hist["sig"], rtol=1e-10, atol=1e-10)
        for key in support.STATE_FIELDS:
            np.testing.assert_allclose(out.iv_history[key][i], hist[key], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            out.iv_history["sigma_pre"][i], hist["sig"], rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(out.tangent_history[i], ref["Cep"], rtol=1e-10, atol=1e-8)
    assert adapter.field_ids == before
    assert set(out.iv_history) == set(adapter.internal_variables)
    assert adapter.last_diagnostics["status"] == STATUS_PLASTIC


def test_registered_implicit_tangent_six_column_fixed_history_fd():
    _, adapter = OBJ["hill"]
    state = adapter.initial_state(alpha=0.25, f=0.04)
    _, _, cep = adapter.integrate(state, orc.DEPS_REF, 1.0, tangent=True)
    fd = np.zeros((6, 6))
    for j in range(6):
        d = np.eye(6)[j] * 1e-7
        plus = adapter.integrate(state, orc.DEPS_REF + d, 1.0)[0]
        minus = adapter.integrate(state, orc.DEPS_REF - d, 1.0)[0]
        fd[:, j] = (plus - minus) / 2e-7
    error = np.max(np.abs(cep - fd)) / np.max(np.abs(fd))
    assert error < 1e-6
    wrong = cep.copy()
    wrong[:, 3:] *= 0.5
    assert np.max(np.abs(wrong - fd)) / np.max(np.abs(fd)) > 1e-2


def test_explicit_registered_result_matches_implicit_and_has_no_tangent():
    _, explicit = OBJ["explicit"]
    _, implicit = OBJ["j2"]
    state = explicit.initial_state(alpha=0.25, f=0.04)
    a, sa, ca = explicit.integrate(state, orc.DEPS_REF, 1.0, tangent=True)
    b, sb, cb = implicit.integrate(state, orc.DEPS_REF, 1.0, tangent=True)
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    for key in support.STATE_FIELDS:
        assert sa[key] == pytest.approx(sb[key], rel=1e-10, abs=1e-12)
    assert not np.any(ca) and np.any(cb)


def test_harness_refuses_failed_return_without_mutating_committed_state():
    _, adapter = OBJ["bad"]
    state = adapter.initial_state(alpha=0.25, f=0.04)
    state["W"] = 7.0
    with pytest.raises(RuntimeError, match="return rejected"):
        adapter.integrate(state, orc.DEPS_REF, 1.0)
    assert adapter.last_diagnostics["status"] == STATUS_NUMERICAL_FAILURE
    np.testing.assert_array_equal(state["sigma_pre"], np.zeros(6))
    assert state["W"] == 7.0 and state["alpha"] == 0.25 and state["f"] == 0.04


def test_porous_constructor_rejects_wrong_mode_before_kernel():
    with pytest.raises(ValueError, match="mode"):
        GeneralizedAnisotropicGTNBehaviour(
            criterion=None, hardening=None, elastic=None, params=None, coupling=None, mode="radial"
        )


def test_registered_failure_boundary_freezes_complete_history_and_zero_tangent():
    mat, adapter = OBJ["failure"]
    state = adapter.initial_state(alpha=0.25, f=0.19)
    state.update(chi_max=500.0, alphadot=2e-3, W=7.0)
    hist = hist_from(state)
    sigma, new_state, cep = adapter.integrate(state, orc.FAIL_DEPS, 1.0, tangent=True)
    ref_state, ref = orc.step_with_failure(mat, hist, orc.FAIL_DEPS, 1.0, probe_max_iter=60)
    assert new_state["material_failed"] == 1 and 0 < adapter.last_diagnostics["beta"] < 1
    assert adapter.last_diagnostics["beta"] == ref["beta"]
    np.testing.assert_allclose(sigma, ref_state["sig"], rtol=1e-9, atol=1e-10)
    for key in support.STATE_FIELDS:
        assert new_state[key] == pytest.approx(ref_state[key], rel=1e-9, abs=1e-12)
    assert not np.any(cep)
    frozen_stress, frozen, frozen_cep = adapter.integrate(
        new_state, orc.FAIL_DEPS, 1.0, tangent=True
    )
    np.testing.assert_array_equal(frozen_stress, sigma)
    np.testing.assert_array_equal(frozen["sigma_pre"], new_state["sigma_pre"])
    for key in support.STATE_FIELDS:
        assert frozen[key] == new_state[key]
    assert not np.any(frozen_cep)


def test_exact_tangent_request_refuses_actual_apex_fallback():
    _, adapter = OBJ["apex"]
    state = adapter.initial_state(alpha=0.25, f=0.05)
    deps = np.r_[np.full(3, 1.5e-3), np.zeros(3)]
    sigma, accepted = adapter.integrate(state, deps, 1.0)
    assert np.all(np.isfinite(sigma)) and accepted["alpha"] > state["alpha"]
    assert adapter.last_diagnostics["tangent_ok"] == 0
    with pytest.raises(RuntimeError, match="exact porous tangent unavailable"):
        adapter.integrate(state, deps, 1.0, tangent=True)


def test_initial_peak_actual_old_pf_temperature_zero_rate_and_pressure():
    hp, _, adapter = OBJ["peak_rate"]
    alpha = 0.25
    sigma = np.array([-25.0, -25.0, -25.0, 8.0, -3.0, 4.0])
    state = adapter.initial_state(alpha=alpha, f=0.02, T=TEMP, sigma_pre=sigma)
    # Independent Voce, power-law H(0), thermal Q and real UniPF expression.
    R = hp["sigma0"] + hp["Q_inf"] * (1 - math.exp(-hp["b"] * alpha))
    H0 = (1e-7 / hp["edot0"]) ** hp["m"]
    Q = math.exp(-hp["alpha"] * (TEMP - hp["T_ref"]))
    expected = pf_weight(DS) * R * H0 * Q - 25.0
    assert state["chi_max"] == pytest.approx(expected, rel=1e-13, abs=1e-13)
    assert state["isnuc"] == 0 and state["alphadot"] == state["W"] == 0
    assert abs((R * H0 * Q - 25) - expected) > 1.0  # ignored old PF witness
    assert abs((pf_weight(DS) * R * Q - 25) - expected) > 1.0  # reference-rate witness
    fields = adapter.field_ids
    explicit = adapter.initial_state(alpha=alpha, f=0.02, T=TEMP, sigma_pre=sigma, chi_max=1234.0)
    assert explicit["chi_max"] == 1234.0 and adapter.field_ids == fields
    np.testing.assert_array_equal(explicit["sigma_pre"], sigma)


def test_zero_initial_peak_activates_false_early_peak_and_next_step_nucleation():
    hp, mat, adapter = OBJ["peak_nucleation"]
    sigma = -80.0 * orc.DELTA
    initial = adapter.initial_state(f=0.02, T=TEMP, sigma_pre=sigma)
    Q = math.exp(-hp["alpha"] * (TEMP - hp["T_ref"]))
    strength = pf_weight(DS) * hp["sigma0"] * Q
    assert initial["chi_max"] == pytest.approx(strength - 80, rel=1e-13)
    assert initial["chi_max"] > 30
    wrong = dict(initial, chi_max=0.0)
    unloading = np.r_[np.full(3, -30.0 / (3.0 * (200000.0 / 1.2))), np.zeros(3)]
    _, correct1 = adapter.integrate(initial, unloading, 1.0)
    _, wrong1 = adapter.integrate(wrong, unloading, 1.0)
    assert correct1["isnuc"] == 0 and wrong1["isnuc"] == 1
    assert correct1["chi_max"] == initial["chi_max"]
    assert wrong1["chi_max"] < initial["chi_max"]
    assert correct1["f"] == wrong1["f"] == initial["f"]  # gate is one-step lagged
    loading = orc.DEPS_REF
    stress2, correct2 = adapter.integrate(correct1, loading, 1.0)
    wrong_stress2, wrong2 = adapter.integrate(wrong1, loading, 1.0)
    # The independent oracle folds the fixed thermal Q into its linear R.
    oracle_mat = dict(mat, S0=hp["sigma0"] * Q, h=0.0, m=0.0)
    hist1 = dict(sig=correct1["sigma_pre"], **{k: correct1[k] for k in support.STATE_FIELDS})
    expected, ref = orc.integrate_step(oracle_mat, hist1, loading, 1.0)
    assert ref["aux"]["terms"]["stress"] == 0.0
    np.testing.assert_allclose(correct2["sigma_pre"], expected["sig"], rtol=1e-10, atol=1e-10)
    for key in support.STATE_FIELDS:
        assert correct2[key] == pytest.approx(expected[key], rel=1e-10, abs=1e-12)
    assert wrong2["f"] - correct2["f"] > 1e-5  # false early peak shifts porosity
    assert np.max(np.abs(wrong_stress2 - stress2)) / np.max(np.abs(stress2)) > 1e-6


def relative(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


def test_registered_nixon_signed_smooth_roots_independent_full_residual_audit():
    adapter = OBJ["nixon"]
    roots = []
    for sign in (1, -1):
        state = adapter.initial_state(alpha=0.07, f=0.02)
        deps = sign * orc.DEPS_REF
        sigma, new, cep = adapter.integrate(state, deps, 1.0, tangent=True)
        diag = adapter.last_diagnostics
        assert diag["status"] == STATUS_PLASTIC and diag["knot_landings"] == 0
        q = nref.equivalent_stress(sigma, new["alpha"])
        p = np.mean(sigma[:3])
        S, f, q1, q2 = 300.0, new["f"], 1.5, 1.0
        a = 1.5 * q2 * p / S
        phi = (q / S) ** 2 + 2 * q1 * f * np.cosh(a) - 1 - q1 * q1 * f * f
        normal = np.linalg.solve(orc.G, nref.coordinate_gradient(sigma, new["alpha"]))
        phi_p = 3 * q1 * q2 * f * np.sinh(a) / S
        flow = (2 * q / S**2) * normal + phi_p * orc.M_VEC
        lam, da = diag["lam"], new["alpha"] - state["alpha"]
        r_sigma = sigma - support.C_ISO @ deps + support.C_ISO @ (lam * flow)
        r_work = (1 - f) * S * da - lam * (sigma @ orc.G @ flow)
        r_f = f - state["f"] - (1 - f) * lam * np.sum(flow[:3])
        error = max(
            np.max(np.abs(r_sigma)) / np.max(np.abs(sigma)),
            abs(phi),
            abs(r_work) / (S * da),
            abs(r_f),
        )
        assert error < 1e-10
        # Signed source criterion cannot be replaced by averaging q(+s),q(-s).
        q_reverse = nref.equivalent_stress(-sigma, new["alpha"])
        assert abs(q_reverse - q) / q > 1e-3
        assert np.any(cep)
        roots.append((sigma, new))
    assert relative(roots[0][0], -roots[1][0]) > 1e-3
    assert roots[0][1]["f"] > 0.02 > roots[1][1]["f"]


def test_registered_nixon_coefficient_knot_full_history_fd_and_last_local_witness():
    adapter = OBJ["nixon"]
    state = adapter.initial_state(alpha=0.019, f=0.02)
    deps = orc.DEPS_REF
    _, new, cep = adapter.integrate(state, deps, 1.0, tangent=True)
    assert adapter.last_diagnostics["knot_landings"] == 1
    assert adapter.last_diagnostics["knot_skips"] == 0
    assert new["alpha"] > 0.02
    last_j = adapter._result[None].mechanical.last.J.to_numpy().copy()
    last_local = np.linalg.solve(last_j, np.vstack((support.C_ISO, np.zeros((3, 6)))))[:6]
    fd = np.zeros((6, 6))
    for j in range(6):
        d = np.eye(6)[j] * 1e-7
        plus = adapter.integrate(state, deps + d, 1.0)[0]
        assert adapter.last_diagnostics["knot_landings"] == 1
        minus = adapter.integrate(state, deps - d, 1.0)[0]
        assert adapter.last_diagnostics["knot_landings"] == 1
        fd[:, j] = (plus - minus) / 2e-7
    assert relative(cep, fd) < 1e-6
    assert relative(last_local, fd) > 1e-4  # the last local Jacobian is not the tangent
