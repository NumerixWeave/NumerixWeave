"""`GeneralizedGTNPhaseField` composition against independent tensor/NumPy checks.

The generalized GTN core (implicit and explicit) is composed with builder-made
UniPF_Frac models through `PFDamageCoupling` in every PF mode. Rotated split
stress, tangent and committed history are checked against independent NumPy
split/oracle expressions and full-reintegration finite differences.
"""

import gc
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.damage_coupling import PFDamageCoupling
from ticonstit.GTN.generalized_anisotropic import GeneralizedAnisotropicGTNPotential
from ticonstit.GTN.generalized_explicit import GeneralizedGTNExplicit
from ticonstit.GTN.generalized_phase_field import GeneralizedGTNPhaseField
from ticonstit.GTN.generalized_stress_return import (
    STATE_FIELDS,
    STATUS_ALREADY_FAILED,
    STATUS_ELASTIC,
    STATUS_NUMERICAL_FAILURE,
    STATUS_PHYSICAL_FAILURE,
    STATUS_PLASTIC,
)
from ticonstit.GTN.generalized_tangent import GeneralizedGTNTangentReturn
from ticonstit.Mat_Obj_builder import _build_pf_models

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

pytestmark = pytest.mark.slow

_PATH = Path(__file__).parents[2] / "unit/gtn/test_generalized_stress_return.py"
_SPEC = importlib.util.spec_from_file_location("_gtn_phase_field_support", _PATH)
support = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = support
_SPEC.loader.exec_module(support)
orc = support.orc
OBJ = {}
ERRORS = {}
ROTATION = orc.rotation_matrix([0.3, -0.7, 0.5], 0.61)
PF_PARAMS = {
    "Gc": 2700.0,
    "ell": 0.01,
    "kappa": 1e-4,
    "xi": 1.0,
    "m": 2.0,
    "a1": 1.0,
    "a2": 0.0,
    "a3": 0.0,
    "eta_d": 0.0,
}


def pf_g(d, a1=1.0):
    """Independent host expression for the supplied real UniPF_Frac models."""
    return PF_PARAMS["kappa"] + (1 - PF_PARAMS["kappa"]) * (1 - d) ** 2 / ((1 - d) ** 2 + a1 * d)


def weights(mode, ds, dt):
    if mode == "coupled":
        ds = dt = 1 - (1 - ds) * (1 - dt)
    ws = pf_g(ds) if mode in ("asb", "dual", "coupled") else 1.0
    wt = pf_g(dt, a1=2.0) if mode in ("spall", "dual", "coupled") else 1.0
    return ws, wt


def split_numpy(sigma, ws, wt):
    tensor = orc.to_tensor(sigma)
    p = np.trace(tensor) / 3
    return orc.to_raw(ws * (tensor - p * np.eye(3)) + (wt if p >= 0 else 1) * p * np.eye(3))


def left_split(sigma, ws, wt):
    p = np.mean(sigma[:3])
    return ws * np.eye(6) + ((wt if p >= 0 else 1) - ws) * np.outer(orc.DELTA, orc.DELTA) / 3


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
    mat = orc.base_material()
    criterion = support.KnottedHillSDCriterion()
    criterion.configure(mat["crit"])
    carrier = support.LinearRateCarrier()
    carrier.configure(mat)
    potential = GeneralizedAnisotropicGTNPotential(criterion, support.card(mat), ti.f64)
    core = GeneralizedGTNTangentReturn(potential, carrier, orc.C_RAW, max_iter=60)
    explicit = GeneralizedGTNExplicit(potential, carrier, orc.C_RAW, max_iter=60)
    # PF construction remains in the existing sole builder seam.
    models = _build_pf_models(
        {"pf_type": "coupled", "params": {"asb": PF_PARAMS, "spall": {**PF_PARAMS, "a1": 2.0}}},
        use_eos=False,
        elastic_E=200e3,
        elastic_K=200e3 / 1.2,
        eos_Kvol=None,
        ti_type=ti.f64,
    )
    consumers = {}
    # The oracle certifies the bare (ws, wt) split; "spall_amor" adds the deviatoric closure.
    for mode in ("none", "asb", "spall", "dual", "coupled", "spall_amor"):
        coupling = PFDamageCoupling(
            pf_asb=models[0],
            pf_spall=models[1],
            has_asb=mode in ("asb", "dual", "coupled"),
            has_spall=mode in ("spall", "dual", "coupled", "spall_amor"),
            combined=mode == "coupled",
            deviatoric_spall_closure="mean_stress_unilateral" if mode == "spall_amor" else "none",
        )
        consumers[mode] = GeneralizedGTNPhaseField(core, coupling)
    consumers["explicit"] = GeneralizedGTNPhaseField(explicit, consumers["coupled"].coupling)
    OBJ.update(
        crit=criterion,
        car=carrier,
        core=core,
        explicit=explicit,
        consumers=consumers,
        models=models,
    )
    yield
    print("\ngeneralized GTN/PF measured relative errors:", ERRORS)
    OBJ.clear()


@ti.kernel
def consume(
    consumer: ti.template(),
    sigma: ti.types.ndarray(dtype=ti.f64, ndim=1),
    deps: ti.types.ndarray(dtype=ti.f64, ndim=1),
    hist_f: ti.types.ndarray(dtype=ti.f64, ndim=1),
    hist_i: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ctrl: ti.types.ndarray(dtype=ti.f64, ndim=1),
    row_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    rotation: ti.types.ndarray(dtype=ti.f64, ndim=2),
    out_f: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out_i: ti.types.ndarray(dtype=ti.i32, ndim=1),
    out_c: ti.types.ndarray(dtype=ti.f64, ndim=3),
    max_iter: ti.i32,
):
    sig = ti.Vector([sigma[k] for k in range(6)])
    strain = ti.Vector([deps[k] for k in range(6)])
    row = ti.Vector([row_in[k] for k in range(14)])
    rot = ti.Matrix([[rotation[i, j] for j in range(3)] for i in range(3)])
    state = consumer.core.state_type(
        alpha=hist_f[0],
        f=hist_f[1],
        alphadot=hist_f[2],
        T=hist_f[3],
        W=hist_f[4],
        chi_max=hist_f[5],
        isnuc=hist_i[0],
        material_failed=hist_i[1],
    )
    result = consumer.integrate_step_p(
        sig, strain, state, ctrl[0], ctrl[1], ctrl[2], ctrl[3], 0.0, row, max_iter, ctrl[4], rot
    )
    for k in ti.static(range(6)):
        out_f[k] = result.sigma[k]
        out_f[6 + k] = result.sigma_pre[k]
        out_f[12 + k] = result.mechanical.sigma[k]
    for k, name in ti.static(enumerate(("alpha", "f", "alphadot", "T", "W", "chi_max"))):
        out_f[18 + k] = getattr(result.mechanical, name)
    out_f[24], out_f[25] = result.ws, result.wt
    out_i[0], out_i[1] = result.mechanical.converged, result.tangent_ok
    out_i[2], out_i[3] = result.mechanical.status, result.mechanical.material_failed
    out_i[4], out_i[5] = result.mechanical.isnuc, result.mechanical.newton_evaluations
    for i, j in ti.static(ti.ndrange(6, 6)):
        out_c[0, i, j] = result.Cep[i, j]
        out_c[1, i, j] = result.material_tangent[i, j]


def run(
    mode,
    mat,
    hist,
    deps=orc.DEPS_REF,
    ds=0.10,
    dt_damage=0.18,
    rotation=ROTATION,
    sigma_spatial=None,
    dt=1.0,
    max_iter=-1,
    knots=None,
    gate_factor=1.0,
):
    if knots is None:
        OBJ["crit"].configure(mat["crit"])
    else:
        OBJ["crit"].configure(mat["crit"], knots=knots[0], slopes=knots[1])
    OBJ["car"].configure(mat, gate_factor=gate_factor)
    if sigma_spatial is None:
        sigma_spatial = orc.to_raw(rotation @ orc.to_tensor(hist["sig"]) @ rotation.T)
    hist_f = np.array([hist[name] for name in ("alpha", "f", "alphadot", "T", "W", "chi_max")])
    hist_i = np.array([hist["isnuc"], hist["material_failed"]], dtype=np.int32)
    out_f, out_i, out_c = np.zeros(26), np.zeros(6, dtype=np.int32), np.zeros((2, 6, 6))
    consume(
        OBJ["consumers"][mode],
        np.ascontiguousarray(sigma_spatial),
        np.ascontiguousarray(deps),
        hist_f,
        hist_i,
        np.array([dt, ds, dt_damage, mat["ws"], 1e-13]),
        np.array(support.card(mat).row()),
        np.ascontiguousarray(rotation),
        out_f,
        out_i,
        out_c,
        max_iter,
    )
    return dict(
        sigma=out_f[:6],
        sigma_pre=out_f[6:12],
        sigma_material=out_f[12:18],
        **dict(zip(("alpha", "f", "alphadot", "T", "W", "chi_max"), out_f[18:24], strict=True)),
        ws=out_f[24],
        wt=out_f[25],
        converged=int(out_i[0]),
        tangent_ok=int(out_i[1]),
        status=int(out_i[2]),
        material_failed=int(out_i[3]),
        isnuc=int(out_i[4]),
        evaluations=int(out_i[5]),
        Cep=out_c[0],
        material_tangent=out_c[1],
    )


def error(a, b):
    return np.max(np.abs(a - b)) / max(1.0, np.max(np.abs(b)))


@pytest.mark.parametrize("mode", ["none", "asb", "spall", "dual", "coupled"])
def test_real_pf_models_actual_gtn_modes_match_independent_oracle(mode):
    mat, hist, _, _ = orc.reference("coupled")
    ds, dt_damage = 0.10, 0.18
    ws, wt = weights(mode, ds, dt_damage)
    transform = orc.raw_rotation(ROTATION)
    result = run(mode, mat, hist, transform @ orc.DEPS_REF, ds, dt_damage)
    scaled = {**mat, "ws": mat["ws"] * ws}
    expected, mechanical = orc.integrate_step(scaled, hist, orc.DEPS_REF, 1.0)
    assert result["status"] == STATUS_PLASTIC and result["tangent_ok"] == 1
    assert result["ws"] == pytest.approx(ws, rel=1e-14)
    assert result["wt"] == pytest.approx(wt, rel=1e-14)
    pre = transform @ expected["sig"]
    stress = split_numpy(pre, ws, wt)
    tangent = left_split(pre, ws, wt) @ transform @ mechanical["Cep"] @ np.linalg.inv(transform)
    ERRORS[mode + " oracle stress"] = error(result["sigma"], stress)
    ERRORS[mode + " oracle tangent"] = error(result["Cep"], tangent)
    np.testing.assert_allclose(result["sigma_pre"], pre, rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(result["sigma"], stress, rtol=1e-9, atol=1e-8)
    assert error(result["Cep"], tangent) < 1e-9
    for key in ("alpha", "f", "alphadot", "W", "chi_max"):
        assert result[key] == pytest.approx(expected[key], rel=1e-9, abs=1e-12)
    np.testing.assert_array_equal(result["material_tangent"], result["Cep"])
    # Double output split and double yield scaling remain visible mutations.
    if mode != "none":
        if ws != 1:
            wrong, _ = orc.integrate_step(
                {**scaled, "ws": scaled["ws"] * ws}, hist, orc.DEPS_REF, 1.0
            )
            assert error(transform @ wrong["sig"], pre) > 1e-3
        assert error(split_numpy(stress, ws, wt), stress) > 1e-3


@pytest.mark.parametrize("flip", [False, True])
def test_amor_spall_closure_follows_the_mean_stress_branch(flip):
    """Yield scaled at the start-of-step mean stress, split at the committed one."""
    mat, hist, _, _ = orc.reference("coupled")
    if flip:
        hist = {**hist, "sig": -np.asarray(hist["sig"])}
    ds, dt_damage = 0.10, 0.18
    ws, wt = weights("spall", ds, dt_damage)
    transform = orc.raw_rotation(ROTATION)
    sigma_n = orc.to_raw(ROTATION @ orc.to_tensor(hist["sig"]) @ ROTATION.T)
    ws_yield = ws * (wt if sigma_n[:3].sum() >= 0 else 1.0)
    result = run("spall_amor", mat, hist, transform @ orc.DEPS_REF, ds, dt_damage)
    expected, _ = orc.integrate_step({**mat, "ws": mat["ws"] * ws_yield}, hist, orc.DEPS_REF, 1.0)
    pre = transform @ expected["sig"]
    ws_split = ws * (wt if pre[:3].sum() >= 0 else 1.0)
    np.testing.assert_allclose(result["sigma_pre"], pre, rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(
        result["sigma"], split_numpy(pre, ws_split, wt), rtol=1e-9, atol=1e-8
    )
    assert result["ws"] == pytest.approx(ws_split, rel=1e-14)


def test_coupled_tangent_against_full_reintegrated_spatial_fd_and_bulk_mutation():
    mat, hist, _, _ = orc.reference("coupled")
    deps = orc.raw_rotation(ROTATION) @ orc.DEPS_REF
    result = run("coupled", mat, hist, deps)
    h = 1e-7
    fd = np.column_stack(
        [
            (
                run("coupled", mat, hist, deps + h * np.eye(6)[j])["sigma"]
                - run("coupled", mat, hist, deps - h * np.eye(6)[j])["sigma"]
            )
            / (2 * h)
            for j in range(6)
        ]
    )
    ERRORS["coupled full reintegration FD"] = error(result["Cep"], fd)
    assert error(result["Cep"], fd) < 1e-6
    # The prior elastic K shortcut loses porous volumetric response.
    ws, wt = result["ws"], result["wt"]
    scaled = {**mat, "ws": mat["ws"] * ws}
    _, mechanical = orc.integrate_step(scaled, hist, orc.DEPS_REF, 1.0)
    transform = orc.raw_rotation(ROTATION)
    spatial = transform @ mechanical["Cep"] @ np.linalg.inv(transform)
    bulk = orc.DELTA @ orc.C_RAW @ orc.DELTA / 9
    wrong = ws * spatial + (wt - ws) * bulk * np.outer(orc.DELTA, orc.DELTA)
    assert error(wrong, fd) > 1e-3


def test_two_step_commit_uses_spatial_presplit_stress_and_old_damage():
    mat, hist, _, _ = orc.reference("coupled")
    transform = orc.raw_rotation(ROTATION)
    first = run("dual", mat, hist, transform @ orc.DEPS_REF)
    hist_next = {
        **hist,
        **{key: first[key] for key in STATE_FIELDS},
        "sig": first["sigma_material"],
    }
    second_deps = 0.3 * transform @ orc.DEPS_REF
    second = run(
        "dual",
        mat,
        hist_next,
        second_deps,
        ds=0.18,
        dt_damage=0.24,
        sigma_spatial=first["sigma_pre"],
    )
    ws, wt = weights("dual", 0.18, 0.24)
    expected, _ = orc.integrate_step(
        {**mat, "ws": mat["ws"] * ws}, hist_next, 0.3 * orc.DEPS_REF, 1.0
    )
    np.testing.assert_allclose(
        second["sigma_pre"], transform @ expected["sig"], rtol=1e-9, atol=1e-8
    )
    np.testing.assert_allclose(
        second["sigma"], split_numpy(second["sigma_pre"], ws, wt), rtol=1e-12
    )
    wrong = run(
        "dual", mat, hist_next, second_deps, ds=0.18, dt_damage=0.24, sigma_spatial=first["sigma"]
    )
    assert error(wrong["sigma_pre"], second["sigma_pre"]) > 1e-2
    # Supplied damage scalars are snapshots; no same-step/history update is performed.
    assert first["ws"] != second["ws"] and first["wt"] != second["wt"]


def test_explicit_composition_matches_mechanics_and_returns_no_tangent():
    mat, hist, _, _ = orc.reference("coupled")
    deps = orc.raw_rotation(ROTATION) @ orc.DEPS_REF
    implicit = run("coupled", mat, hist, deps)
    explicit = run("explicit", mat, hist, deps)
    assert explicit["converged"] == 1 and explicit["tangent_ok"] == 0
    for key in ("sigma", "sigma_pre", "alpha", "f", "W", "alphadot", "chi_max"):
        np.testing.assert_allclose(explicit[key], implicit[key], rtol=1e-10, atol=1e-10)
    assert not np.any(explicit["Cep"]) and not np.any(explicit["material_tangent"])


def test_numerical_failure_and_failed_history_preserve_exact_spatial_commit():
    mat = orc.base_material()
    hist = orc.make_hist(sig=np.array([20.0, -7.0, 3.0, 1.2, -2.0, 0.8]))
    spatial = orc.raw_rotation(ROTATION) @ hist["sig"]
    failed = run("coupled", mat, hist, max_iter=0, sigma_spatial=spatial)
    assert failed["status"] == STATUS_NUMERICAL_FAILURE and failed["converged"] == 0
    np.testing.assert_array_equal(failed["sigma_pre"], spatial)
    for key in STATE_FIELDS:
        assert failed[key] == hist[key]
    assert not np.any(failed["Cep"]) and not np.any(failed["material_tangent"])
    hist["material_failed"] = 1
    already = run("coupled", mat, hist, sigma_spatial=spatial)
    assert already["status"] == STATUS_ALREADY_FAILED and already["converged"] == 1
    np.testing.assert_array_equal(already["sigma_pre"], spatial)
    assert not np.any(already["Cep"]) and not np.any(already["material_tangent"])


def test_physical_failure_retains_boundary_presplit_stress_and_zero_tangents():
    mat = orc.base_material(**orc.FAIL_MAT_OVER)
    hist = orc.make_hist(f=0.19, isnuc=0, chi_max=500.0, alphadot=2e-3)
    result = run("none", mat, hist, orc.raw_rotation(ROTATION) @ orc.FAIL_DEPS)
    assert result["status"] == STATUS_PHYSICAL_FAILURE and result["material_failed"] == 1
    assert result["converged"] == 1 and np.max(np.abs(result["sigma_pre"])) > 1
    assert not np.any(result["Cep"]) and not np.any(result["material_tangent"])
    assert result["chi_max"] == hist["chi_max"] and result["isnuc"] == hist["isnuc"]


def test_elastic_compression_spall_does_not_reduce_volumetric_stress():
    mat = orc.base_material()
    hist = orc.make_hist()
    deps = -1e-5 * np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    result = run("spall", mat, hist, deps)
    assert result["status"] == STATUS_ELASTIC and result["tangent_ok"] == 1
    assert np.mean(result["sigma_pre"][:3]) < 0
    np.testing.assert_allclose(result["sigma"], result["sigma_pre"], rtol=1e-13, atol=1e-12)
    transform = orc.raw_rotation(ROTATION)
    np.testing.assert_allclose(
        result["Cep"], transform @ orc.C_RAW @ np.linalg.inv(transform), rtol=1e-12, atol=1e-9
    )


def test_consumer_shares_built_models_and_has_no_rotation_storage():
    consumer = OBJ["consumers"]["coupled"]
    assert consumer.coupling.pf_asb is OBJ["models"][0]
    assert consumer.coupling.pf_spall is OBJ["models"][1]
    assert not hasattr(consumer, "rotation") and not hasattr(consumer.core, "rotation")
    with pytest.raises(TypeError, match="already-constructed"):
        GeneralizedGTNPhaseField(OBJ["core"], {})


def test_converged_skipped_knot_keeps_stress_and_names_elastic_fallback():
    mat = orc.base_material(m=0.0)
    hist = orc.make_hist(alpha=0.258, isnuc=1)
    deps = orc.raw_rotation(ROTATION) @ orc.DEPS_REF
    result = run(
        "none", mat, hist, deps, knots=((0.25802, 1e30), (0.5, -0.8, 0.0)), gate_factor=1.05
    )
    assert result["status"] == STATUS_PLASTIC and result["converged"] == 1
    assert result["tangent_ok"] == 0 and not np.any(result["Cep"])
    assert np.max(np.abs(result["sigma_pre"])) > 1
    rotation = orc.raw_rotation(ROTATION)
    np.testing.assert_allclose(
        result["material_tangent"],
        rotation @ orc.C_RAW @ np.linalg.inv(rotation),
        rtol=1e-12,
        atol=1e-9,
    )


def test_zero_pressure_root_uses_tensile_one_sided_split_tangent():
    mat = orc.base_material()
    hist = orc.make_hist(sig=np.zeros(6))
    rotation = orc.raw_rotation(ROTATION)
    spatial_elastic = rotation @ orc.C_RAW @ np.linalg.inv(rotation)
    result = run("dual", mat, hist, deps=np.zeros(6))
    assert result["status"] == STATUS_ELASTIC and result["tangent_ok"] == 1
    np.testing.assert_array_equal(result["sigma_pre"], np.zeros(6))
    expected = left_split(np.zeros(6), result["ws"], result["wt"]) @ spatial_elastic
    np.testing.assert_allclose(result["Cep"], expected, rtol=1e-12, atol=1e-9)
    # Positive hydrostatic increment selects p>=0; the negative side is intact.
    direction = np.linalg.solve(spatial_elastic, orc.DELTA)
    h = 1e-5
    plus = run("dual", mat, hist, deps=h * direction)
    minus = run("dual", mat, hist, deps=-h * direction)
    forward = (plus["sigma"] - result["sigma"]) / h
    backward = (result["sigma"] - minus["sigma"]) / h
    np.testing.assert_allclose(result["Cep"] @ direction, forward, rtol=1e-10, atol=1e-12)
    assert error(backward, forward) > 1e-2


def test_ordinary_duck_typed_core_is_refused_before_kernel_compilation():
    class WrongCore:
        def integrate_step_p(self, *args):
            return None

    with pytest.raises(TypeError, match="GeneralizedGTNReturn"):
        GeneralizedGTNPhaseField(WrongCore(), OBJ["consumers"]["none"].coupling)
