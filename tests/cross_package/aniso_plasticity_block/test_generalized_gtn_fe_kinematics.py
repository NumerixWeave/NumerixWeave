"""Typed porous/PF coupons and fixed-F FE stress-measure integration.

This file exercises the typed library-consumer/real FE kinematics boundary.
The separate completion-correction builder, harness and FEM suites exercise
registered construction and application consumption; this file qualifies
fixed-F stress derivatives only. Evolving F and geometric stiffness are not
qualified by these coupons.
Expected roots come from the independent NumPy/SymPy oracle.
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
from ticonstit.constitutive_palette import ConstitutiveParamPalette
from ticonstit.GTN.generalized_anisotropic import GeneralizedAnisotropicGTNPotential
from ticonstit.GTN.generalized_palette import (
    GeneralizedGTNPalette,
    GeneralizedHill48PaletteCriterion,
    GeneralizedPowerLawHardening,
)
from ticonstit.GTN.generalized_phase_field import GeneralizedGTNPhaseField
from ticonstit.GTN.generalized_tangent import GeneralizedGTNTangentReturn
from ticonstit.Mat_Obj_builder import _build_pf_models
from ticonstit.orientation import OrientationPalette
from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel
from tifem.Elements.Kinematics import TLCorotated

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_ROOT = Path(__file__).resolve().parents[3]
_PATH = _ROOT / "libs/ticonstit/tests/integration/palettes/test_generalized_gtn_palette.py"
_SPEC = importlib.util.spec_from_file_location("_gtn_fe_kinematics_palette_reference", _PATH)
support = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = support
_SPEC.loader.exec_module(support)
orc = support.orc
OBJ = {}
ERRORS = {}
F = np.array([[1.17, 0.23, 0.07], [0.04, 0.88, 0.12], [0.02, -0.06, 1.06]])
PF = {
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


def rotate(raw, R):
    return orc.to_raw(R @ orc.to_tensor(raw) @ R.T)


def transform(R):
    return np.column_stack([rotate(e, R) for e in np.eye(6)])


def weights(ds, dt):
    def g(d, a):
        return PF["kappa"] + (1 - PF["kappa"]) * (1 - d) ** 2 / ((1 - d) ** 2 + a * d)

    return g(ds, 1.0), g(dt, 2.0)


def split(sigma, ws, wt):
    tensor = orc.to_tensor(sigma)
    p = np.trace(tensor) / 3
    return orc.to_raw(ws * (tensor - p * np.eye(3)) + (wt if p >= 0 else 1) * p * np.eye(3))


def error(actual, expected):
    return float(np.max(abs(actual - expected)) / max(1.0, np.max(abs(expected))))


def check_history(name, actual, expected):
    for k, field in enumerate(support.support.STATE_FIELDS):
        if field in ("isnuc", "material_failed"):
            assert actual[k] == expected[field]
        else:
            measure(name + " " + field, actual[k], expected[field])


def measure(name, actual, expected, bound=1e-8):
    value = error(actual, expected)
    ERRORS[name] = max(ERRORS.get(name, 0.0), value)
    assert value < bound, (name, value, bound)


@pytest.fixture(autouse=True)
def runtime(_fresh_taichi):
    # Existing cross-package reset must precede every field allocation (L444).
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        cfg_optimization=False,
        advanced_optimization=False,
    )
    criterion = GeneralizedHill48PaletteCriterion()
    carrier = GeneralizedPowerLawHardening(
        VoceHardeningModel(support.HP[0]), rate_floor=support.FLOORS[0]
    )
    potential = GeneralizedAnisotropicGTNPotential(
        criterion, support.support.card(support.MATS[0]), ti.f64
    )
    core = GeneralizedGTNTangentReturn(
        potential, carrier, orc.C_RAW, max_iter=60, parameter_payload=True
    )
    palette = GeneralizedGTNPalette(
        core,
        [support.support.card(m) for m in support.MATS],
        ConstitutiveParamPalette(support.signature(), support.HILL),
        support.HP,
        OrientationPalette(support.ROTATIONS),
        rate_floors=support.FLOORS,
    )
    models = _build_pf_models(
        {"pf_type": "coupled", "params": {"asb": PF, "spall": {**PF, "a1": 2.0}}},
        use_eos=False,
        elastic_E=200e3,
        elastic_K=200e3 / 1.2,
        eos_Kvol=None,
        ti_type=ti.f64,
    )
    coupling = PFDamageCoupling(
        pf_asb=models[0], pf_spall=models[1], has_asb=True, has_spall=True, combined=False
    )
    OBJ.update(
        palette=palette,
        consumer=GeneralizedGTNPhaseField(core, coupling),
        kin=TLCorotated(float_ti=ti.f64),
    )
    yield
    print("\ngeneralized GTN FE-kinematics measured relative errors:", ERRORS)
    OBJ.clear()


@ti.kernel
def consume(
    palette: ti.template(),
    consumer: ti.template(),
    ids: ti.types.ndarray(dtype=ti.i32, ndim=2),
    sig: ti.types.ndarray(dtype=ti.f64, ndim=2),
    deps: ti.types.ndarray(dtype=ti.f64, ndim=2),
    states: ti.types.ndarray(dtype=ti.f64, ndim=2),
    damage: ti.types.ndarray(dtype=ti.f64, ndim=2),
    out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    flags: ti.types.ndarray(dtype=ti.i32, ndim=2),
    cep: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for point in range(ids.shape[0]):
        row, payload = palette.gather(ids[point, 0], ids[point, 1], ids[point, 2])
        rotation = palette.rotation(ids[point, 3])
        state = palette.core.state_type(
            alpha=states[point, 0],
            f=states[point, 1],
            alphadot=states[point, 2],
            T=states[point, 3],
            W=states[point, 4],
            chi_max=states[point, 5],
            isnuc=ti.cast(states[point, 6], ti.i32),
            material_failed=ti.cast(states[point, 7], ti.i32),
        )
        result = consumer.integrate_step_p(
            ti.Vector([sig[point, k] for k in range(6)]),
            ti.Vector([deps[point, k] for k in range(6)]),
            state,
            1.0,
            damage[point, 0],
            damage[point, 1],
            0.9,
            payload,
            row,
            -1,
            1e-13,
            rotation,
        )
        for k in ti.static(range(6)):
            out[point, k], out[point, 6 + k] = result.sigma[k], result.sigma_pre[k]
        for k, name in ti.static(
            enumerate(("alpha", "f", "alphadot", "T", "W", "chi_max", "isnuc", "material_failed"))
        ):
            out[point, 12 + k] = getattr(result.mechanical, name)
        flags[point, 0], flags[point, 1] = result.mechanical.converged, result.tangent_ok
        for i, j in ti.static(ti.ndrange(6, 6)):
            cep[point, i, j] = result.Cep[i, j]


def batch(ids, hists=None, deps=None, damage=(0.10, 0.18)):
    ids = OBJ["palette"].validate_ids(*np.asarray(ids).T)
    n = len(ids)
    if hists is None:
        hists = [dict(orc.make_hist(alphadot=0.0), T=350.0) for _ in range(n)]
    increments = np.tile(orc.DEPS_REF, (n, 1)) if deps is None else np.asarray(deps, dtype=float)
    out, flags, cep = np.zeros((n, 20)), np.zeros((n, 2), np.int32), np.zeros((n, 6, 6))
    consume(
        OBJ["palette"],
        OBJ["consumer"],
        ids,
        np.array([h["sig"] for h in hists]),
        increments,
        np.array([[h[k] for k in support.support.STATE_FIELDS] for h in hists]),
        np.tile(damage, (n, 1)),
        out,
        flags,
        cep,
    )
    assert np.all(flags == 1), flags
    return out, cep, hists


def reference(ids, hist, deps, damage=(0.10, 0.18), pulls=1):
    R = support.ROTATIONS[ids[3]]
    ws, wt = weights(*damage)
    mat = support.oracle_mat(ids, hist)
    mat["ws"] = 0.9 * ws
    local_sig, local_deps = hist["sig"], deps
    for _ in range(pulls):
        local_sig, local_deps = rotate(local_sig, R.T), rotate(local_deps, R.T)
    new, res = orc.integrate_step(mat, dict(hist, sig=local_sig), local_deps, 1.0)
    assert res["status"] == "plastic"
    pre = rotate(new["sig"], R)
    L = (
        ws * np.eye(6)
        + ((wt if np.mean(pre[:3]) >= 0 else 1) - ws) * np.outer(orc.DELTA, orc.DELTA) / 3
    )
    T = transform(R)
    return dict(new, sig=pre), split(pre, ws, wt), L @ T @ res["Cep"] @ np.linalg.inv(T)


def test_four_independent_palette_ids_rotated_porous_pf_coupons():
    ids = support.ALL_IDS
    out, cep, hists = batch(ids)
    for k, identifier in enumerate(ids):
        new, expected, tangent = reference(identifier, hists[k], orc.DEPS_REF)
        measure("coupon stress", out[k, :6], expected)
        measure("coupon pre-split stress", out[k, 6:12], new["sig"])
        check_history("coupon scalar history", out[k, 12:20], new)
        measure("coupon tangent", cep[k], tangent)
    for dim in range(4):
        other = [0, 0, 0, 0]
        other[dim] = 1
        j = list(map(tuple, ids)).index(tuple(other))
        assert error(out[j, :6], out[0, :6]) > 1e-3
    k = 15
    for pulls in (0, 2):
        _new, wrong, _tangent = reference(ids[k], hists[k], orc.DEPS_REF, pulls=pulls)
        assert error(wrong, out[k, :6]) > 1e-2
    order = np.array([15, 0, 9, 2, 15, 4, 3])
    again = batch(ids[order])
    np.testing.assert_allclose(again[0], out[order], rtol=1e-12, atol=1e-10)


def test_two_step_pf_porosity_commits_presplit_history_and_old_damage():
    ids = np.array([[1, 1, 1, 1]], np.int32)
    out, _cep, hists = batch(ids)
    first, expected, _tangent = reference(ids[0], hists[0], orc.DEPS_REF)
    second_damage = (0.14, 0.21)
    increment = 0.7 * orc.DEPS_REF
    committed = dict(
        zip(support.support.STATE_FIELDS, out[0, 12:20], strict=True), sig=out[0, 6:12].copy()
    )
    second, _cep, _hists = batch(ids, [committed], [increment], second_damage)
    new, expected, _tangent = reference(ids[0], first, increment, second_damage)
    measure("two-step stress", second[0, :6], expected)
    check_history("two-step scalar history", second[0, 12:20], new)
    assert new["f"] != pytest.approx(first["f"], abs=1e-7)
    bad_hist = dict(first, sig=out[0, :6].copy())
    _new, wrong, _tangent = reference(ids[0], bad_hist, increment, second_damage)
    assert error(wrong, expected) > 1e-2
    _new, wrong_damage, _tangent = reference(ids[0], first, increment, (0.0, 0.0))
    assert error(wrong_damage, expected) > 1e-2
    stale_porosity = dict(first, f=hists[0]["f"])
    _new, wrong_porosity, _tangent = reference(ids[0], stale_porosity, increment, second_damage)
    assert error(wrong_porosity, expected) > 1e-4


@ti.kernel
def pullback(
    kin: ti.template(),
    sigma: ti.types.ndarray(dtype=ti.f64, ndim=1),
    deformation: ti.types.ndarray(dtype=ti.f64, ndim=2),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    stress = kin.from_voigt_tensorial_2nd(ti.Vector([sigma[k] for k in range(6)]))
    f = ti.Matrix([[deformation[i, j] for j in range(3)] for i in range(3)])
    result = kin.to_voigt_tensorial_2nd(kin.spatial_to_PK2(stress, f))
    for k in ti.static(range(6)):
        out[k] = result[k]


def pk2(sigma):
    out = np.zeros(6)
    pullback(OBJ["kin"], np.ascontiguousarray(sigma), F, out)
    return out


def test_fixed_F_real_FE_pullback_unsymmetric_chain_and_order_witnesses():
    ids = np.array([[1, 1, 1, 1]], np.int32)
    out, cep, hists = batch(ids)
    inv = np.linalg.inv(F)
    push, strain = transform(inv), transform(inv.T)
    j = np.linalg.det(F)
    measure("real PK2 pullback", pk2(out[0, :6]), j * rotate(out[0, :6], inv), 1e-12)
    exact = j * push @ cep[0] @ strain
    h = 1e-7
    fd = np.column_stack(
        [
            (
                pk2(batch(ids, hists, [orc.DEPS_REF + h * strain[:, k]])[0][0, :6])
                - pk2(batch(ids, hists, [orc.DEPS_REF - h * strain[:, k]])[0][0, :6])
            )
            / (2 * h)
            for k in range(6)
        ]
    )
    measure("fixed-F complete reintegration FD", exact, fd, 1e-6)
    ws, wt = weights(0.10, 0.18)
    assert error(split(pk2(out[0, 6:12]), ws, wt), pk2(out[0, :6])) > 1e-2
    metric = orc.G @ exact
    symmetrized = np.linalg.solve(orc.G, (metric + metric.T) / 2)
    assert error(symmetrized, fd) > 1e-4
