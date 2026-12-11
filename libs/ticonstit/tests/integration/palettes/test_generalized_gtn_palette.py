"""Generalized GTN palette: four independent per-point IDs against the independent oracle.

`GeneralizedGTNPalette` drives one compiled GTN/PF consumer with four independent
per-point IDs (GTN card, Hill criterion row, hardening row and rate floor,
orientation). Results are checked against the independent oracle for implicit,
explicit, knotted, failure, q2=0 and f32 cores, together with host-side
validation and the supported hardening-carrier adapters.
"""

import gc
import importlib.util
import itertools
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.damage_coupling import PFDamageCoupling
from ticonstit.bricks.generalized_gtn_behaviour import GeneralizedAnisotropicGTNBehaviour
from ticonstit.constitutive_palette import (
    ConstitutiveParamPalette,
    ConstitutiveSignature,
    CriterionParamSchema,
)
from ticonstit.criteria import Hill48Criterion
from ticonstit.GTN.generalized_anisotropic import GeneralizedAnisotropicGTNPotential
from ticonstit.GTN.generalized_explicit import GeneralizedGTNExplicit
from ticonstit.GTN.generalized_palette import (
    GeneralizedCarrierHardening,
    GeneralizedGTNCard,
    GeneralizedGTNPalette,
    GeneralizedHill48PaletteCriterion,
    GeneralizedPowerLawHardening,
)
from ticonstit.GTN.generalized_phase_field import GeneralizedGTNPhaseField
from ticonstit.GTN.generalized_stress_return import (
    STATUS_ELASTIC,
    STATUS_PHYSICAL_FAILURE,
    STATUS_PLASTIC,
)
from ticonstit.GTN.generalized_tangent import GeneralizedGTNTangentReturn
from ticonstit.orientation import OrientationPalette
from ticonstit.Stress_models.PlasticityModels import (
    JohnsonCook,
    PowerLawModel,
    PowerLawSimp,
    VoceHardeningModel,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

pytestmark = pytest.mark.slow

_PATH = Path(__file__).parents[2] / "unit/gtn/test_generalized_stress_return.py"
_SPEC = importlib.util.spec_from_file_location("_generalized_palette_support", _PATH)
support = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = support
_SPEC.loader.exec_module(support)
orc = support.orc
# Loaded by path: cross-package tests import this module by file path, where the ticonstit
# test helpers are not importable as ``_helpers``.
_LAWS_PATH = Path(__file__).parents[2] / "_helpers/hardening_laws.py"
_LAWS_SPEC = importlib.util.spec_from_file_location("_generalized_palette_laws", _LAWS_PATH)
laws = importlib.util.module_from_spec(_LAWS_SPEC)
_LAWS_SPEC.loader.exec_module(laws)
OBJ = {}
ERRORS = {}
HILL = [
    dict(zip(("F", "G", "H", "L", "M", "N"), c))
    for c in ((0.4, 0.55, 0.5, 1.4, 1.6, 1.5), (0.7, 0.42, 0.61, 1.8, 1.1, 1.9))
]
HP = [
    {
        "sigma0": 300.0,
        "Q_inf": 200.0,
        "b": 6.0,
        "edot0": 1e-3,
        "m": 0.02,
        "alpha": 0.0002,
        "T_ref": 293.0,
    },
    {
        "sigma0": 360.0,
        "Q_inf": 120.0,
        "b": 4.0,
        "edot0": 2e-3,
        "m": 0.035,
        "alpha": 0.0004,
        "T_ref": 300.0,
    },
]
FLOORS = [1e-7, 4e-8]
MATS = [orc.base_material(), orc.base_material(q1=1.3, q2=0.85, kw=0.5, fNs=0.002)]
# Per-card elastic matrices and Johnson-Cook rows (zero rate floor).
ELASTIC = [orc.C_RAW, 1.15 * orc.C_RAW]
JC = [
    {
        "A": 300.0,
        "B": 240.0,
        "n": 0.35,
        "C": 0.025,
        "edot0": 1e-3,
        "m": 1.05,
        "T_ref": 293.0,
        "T_melt": 1750.0,
    },
    {
        "A": 340.0,
        "B": 180.0,
        "n": 0.3,
        "C": 0.04,
        "edot0": 5e-4,
        "m": 0.9,
        "T_ref": 300.0,
        "T_melt": 1600.0,
    },
]
# Isothermal-safe cards for the heating behaviour (stress nucleation is refused with heat).
HEAT_MATS = [orc.base_material(fNs=0.0), orc.base_material(q1=1.3, q2=0.85, kw=0.5, fNs=0.0)]
HEAT = [0.25, 0.1]
ROTATIONS = [np.eye(3), orc.rotation_matrix([0.3, -0.7, 0.5], 0.61)]
ALL_IDS = np.array(list(itertools.product(range(2), repeat=4)), dtype=np.int32)


def signature(dtype=ti.f64, criterion="hill48"):
    return ConstitutiveSignature(
        strain_formulation="small_strain",
        criterion_class=criterion,
        hardening_class="VoceHardeningModel",
        elastic_class="raw_voigt",
        phase_field_mode="none",
        eos_mode="none",
        integration_algorithm="generalized_gtn",
        dtype=dtype,
    )


def voce_components(p, alpha, rate, T, ws, floor):
    R = ws * (p["sigma0"] + p["Q_inf"] * (1 - math.exp(-p["b"] * alpha)))
    Ra = ws * p["Q_inf"] * p["b"] * math.exp(-p["b"] * alpha)
    base = 1.0 + max(rate, floor) / p["edot0"]
    H = 1.0 if p["m"] == 0 else base ** p["m"]
    Hr = p["m"] * H / (base * p["edot0"]) if p["m"] != 0 and rate >= floor else 0.0
    Q = math.exp(-p["alpha"] * (T - p["T_ref"]))
    return np.array([R, H, Q, Ra, Hr, -p["alpha"] * Q])


def oracle_resistance(alpha, mat):
    # Independent Voce/thermal formula replaces only the oracle's originally
    # linear resistance. Temperature is fixed, so folding Q into R preserves
    # its stress/history partials. No production expected values are consumed.
    if "voce" not in mat:
        return mat["ws"] * (mat["S0"] + mat["h"] * alpha), mat["ws"] * mat["h"]
    p, T = mat["voce"], mat["temperature"]
    Q = math.exp(-p["alpha"] * (T - p["T_ref"]))
    return (
        mat["ws"] * (p["sigma0"] + p["Q_inf"] * (1 - math.exp(-p["b"] * alpha))) * Q,
        mat["ws"] * p["Q_inf"] * p["b"] * math.exp(-p["b"] * alpha) * Q,
    )


orc.carrier_r = oracle_resistance


def oracle_mat(ids, hist):
    g, c, h, _o = map(int, ids)
    mat = dict(
        MATS[g],
        voce=HP[h],
        temperature=hist["T"],
        m=HP[h]["m"],
        edot0=HP[h]["edot0"],
        floor=FLOORS[h],
    )
    p = orc.hill_matrix(*[HILL[c][name] for name in ("F", "G", "H", "L", "M", "N")])
    mat["crit"] = {"P0": p, "P1": np.zeros((6, 6)), "b": np.zeros(6), "ksd": 0.0}
    return mat


@ti.data_oriented
class KnottedDataCriterion(support.KnottedHillSDCriterion):
    def encode_palette_row(self, row):
        return 0.0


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
    orient = OrientationPalette(ROTATIONS)
    criterion_palette = ConstitutiveParamPalette(signature(), HILL)
    crit = GeneralizedHill48PaletteCriterion()
    car = GeneralizedPowerLawHardening(VoceHardeningModel(HP[0]), rate_floor=FLOORS[0])
    card = support.card(MATS[0])
    pot = GeneralizedAnisotropicGTNPotential(crit, card, ti.f64)
    for key, cls in (
        ("implicit", GeneralizedGTNTangentReturn),
        ("explicit", GeneralizedGTNExplicit),
    ):
        core = cls(pot, car, orc.C_RAW, max_iter=60, parameter_payload=True)
        palette = GeneralizedGTNPalette(
            core, [support.card(m) for m in MATS], criterion_palette, HP, orient, rate_floors=FLOORS
        )
        OBJ[key] = palette
        OBJ[key + "_consumer"] = GeneralizedGTNPhaseField(core, PFDamageCoupling())
    # A different compile-time criterion class, with real knots. Parameter row
    # selections still drive all old/trial/residual/fractional strength seams.
    knotted = KnottedDataCriterion()
    knotted.configure(orc.CRIT_HILL, knots=(0.2565, 0.2575), slopes=(0.5, -0.8, 0.6))
    kp = GeneralizedAnisotropicGTNPotential(knotted, card, ti.f64)
    kcp = ConstitutiveParamPalette(
        signature(criterion=knotted.name), [{}], schema=CriterionParamSchema(knotted.name, (), ())
    )
    kc = GeneralizedGTNTangentReturn(kp, car, orc.C_RAW, max_iter=60, parameter_payload=True)
    OBJ["knotted"] = GeneralizedGTNPalette(
        kc, [support.card(m) for m in MATS], kcp, HP, orient, rate_floors=FLOORS
    )
    OBJ["knotted_consumer"] = GeneralizedGTNPhaseField(kc, PFDamageCoupling())
    # Failure cards share all production algorithms; only row DATA differs.
    fail_cards = [support.card(orc.base_material(**orc.FAIL_MAT_OVER))] * 2
    fc = GeneralizedGTNTangentReturn(pot, car, orc.C_RAW, max_iter=60, parameter_payload=True)
    OBJ["failure"] = GeneralizedGTNPalette(
        fc, fail_cards, criterion_palette, HP, orient, rate_floors=FLOORS
    )
    OBJ["failure_consumer"] = GeneralizedGTNPhaseField(fc, PFDamageCoupling())
    dc = GeneralizedGTNTangentReturn(pot, car, orc.C_RAW, max_iter=60, parameter_payload=True)
    OBJ["degenerate"] = GeneralizedGTNPalette(
        dc,
        [support.card(orc.base_material(q2=0.0))],
        criterion_palette,
        HP,
        orient,
        rate_floors=FLOORS,
    )
    OBJ["degenerate_consumer"] = GeneralizedGTNPhaseField(dc, PFDamageCoupling())
    # f32 overflow tests fail BEFORE placing SNodes.
    cp32 = ConstitutiveParamPalette(signature(ti.f32), HILL)
    cr32 = GeneralizedHill48PaletteCriterion(ti.f32)
    ca32 = GeneralizedPowerLawHardening(VoceHardeningModel(HP[0], ti.f32), rate_floor=FLOORS[0])
    po32 = GeneralizedAnisotropicGTNPotential(cr32, card, ti.f32)
    co32 = GeneralizedGTNTangentReturn(
        po32, ca32, orc.C_RAW, ti_type=ti.f32, max_iter=60, parameter_payload=True
    )
    OBJ.update(core32=co32, cp32=cp32, orient=orient, car=car)
    OBJ["f32"] = GeneralizedGTNPalette(
        co32, [support.card(m) for m in MATS], cp32, HP, orient, rate_floors=FLOORS
    )
    OBJ["f32_consumer"] = GeneralizedGTNPhaseField(co32, PFDamageCoupling())
    power = {
        "sigma0": 300.0,
        "eps0": 0.02,
        "n": 0.2,
        "edot0": 0.002,
        "m": 0.04,
        "k": 1.5,
        "T_melt": 1200.0,
    }
    simp = {"sigma0": 320.0, "K": 200.0, "n": 0.5, "p0": 0.01}
    for key, carrier, params, floor in (
        ("power", PowerLawModel, power, 2e-7),
        ("simp", PowerLawSimp, simp, 0.0),
    ):
        adapter = GeneralizedPowerLawHardening(carrier(params), rate_floor=floor)
        OBJ[key] = (adapter, adapter.make_params(params).as_vector(ti.f64), params, floor)
    zero = dict(HP[0], m=0.0)
    adapter = GeneralizedPowerLawHardening(VoceHardeningModel(zero), rate_floor=0.0)
    OBJ["zero"] = (adapter, adapter.make_params(zero).as_vector(ti.f64), zero, 0.0)
    # Johnson-Cook rows, per-card elastic matrices and the shipping Hill48 criterion row,
    # through the host card builder.
    jc = GeneralizedCarrierHardening(JohnsonCook(JC[0]))
    hill = Hill48Criterion(tuple(HILL[0].values()))
    jpot = GeneralizedAnisotropicGTNPotential(hill, card, ti.f64)
    jcore = GeneralizedGTNTangentReturn(jpot, jc, orc.C_RAW, max_iter=60, parameter_payload=True)
    OBJ["jc"] = GeneralizedGTNPalette.from_cards(
        jcore,
        [
            GeneralizedGTNCard(
                gtn=support.card(MATS[k]),
                criterion_row=tuple(HILL[k].values()),
                hardening_row=JC[k],
                rate_floor=None,
                elastic=ELASTIC[k],
            )
            for k in range(2)
        ],
        orient,
    )
    OBJ["jc_consumer"] = GeneralizedGTNPhaseField(jcore, PFDamageCoupling())
    # A heating behaviour and a palette over two cards with their own heat factor and C.
    heating = GeneralizedAnisotropicGTNBehaviour(
        criterion=Hill48Criterion(tuple(HILL[0].values())),
        hardening=GeneralizedPowerLawHardening(VoceHardeningModel(HP[0]), rate_floor=FLOORS[0]),
        elastic=orc.C_RAW,
        params=support.card(HEAT_MATS[0]),
        coupling=PFDamageCoupling(),
        mode="explicit",
        core_options={"max_iter": 60},
        heat_factor=HEAT[0],
    )
    OBJ["heating"] = heating
    OBJ["heating_palette"] = heating.make_palette(
        [
            GeneralizedGTNCard(
                gtn=support.card(HEAT_MATS[k]),
                criterion_row=tuple(HILL[k].values()),
                hardening_row=HP[k],
                rate_floor=FLOORS[k],
                elastic=ELASTIC[k],
                heat_factor=HEAT[k],
            )
            for k in range(2)
        ]
    )
    yield
    print("\ngeneralized palette measured relative errors:", ERRORS)
    OBJ.clear()


@ti.kernel
def consume(
    palette: ti.template(),
    consumer: ti.template(),
    ids: ti.types.ndarray(dtype=ti.i32, ndim=2),
    sig: ti.types.ndarray(dtype=ti.f64, ndim=2),
    deps: ti.types.ndarray(dtype=ti.f64, ndim=2),
    states: ti.types.ndarray(dtype=ti.f64, ndim=2),
    times: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ints: ti.types.ndarray(dtype=ti.i32, ndim=2),
    cep: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for point in range(ids.shape[0]):
        row, payload = palette.gather(ids[point, 0], ids[point, 1], ids[point, 2])
        rot = palette.rotation(ids[point, 3])
        sigma = ti.Vector([sig[point, k] for k in range(6)])
        increment = ti.Vector([deps[point, k] for k in range(6)])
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
            sigma, increment, state, times[point], 0.0, 0.0, 0.9, payload, row, -1, 1e-13, rot
        )
        mech = result.mechanical
        for k in ti.static(range(6)):
            out[point, k] = result.sigma_pre[k]
        out[point, 6] = mech.alpha
        out[point, 7] = mech.f
        out[point, 8] = mech.W
        out[point, 9] = mech.chi
        out[point, 10] = mech.S_trial
        out[point, 11] = mech.last.S
        out[point, 12] = mech.alphadot
        ints[point, 0] = mech.status
        ints[point, 1] = mech.converged
        ints[point, 2] = mech.tangent_ok
        ints[point, 3] = mech.knot_landings
        ints[point, 4] = mech.localization_probes
        ints[point, 5] = mech.material_failed
        for i, j in ti.static(ti.ndrange(6, 6)):
            cep[point, i, j] = result.Cep[i, j]


def batch(ids=ALL_IDS, hist=None, deps=None, key="implicit", dt=1.0):
    ids = OBJ[key].validate_ids(*np.asarray(ids).T)
    n = len(ids)
    if hist is None:
        hist = dict(orc.make_hist(alphadot=0.0), T=350.0)
    hists = [dict(hist) for _ in range(n)]
    sig = np.array([h["sig"] for h in hists], dtype=np.float64)
    strain = np.tile(orc.DEPS_REF if deps is None else deps, (n, 1))
    sf = np.array([[h[k] for k in support.STATE_FIELDS] for h in hists], dtype=np.float64)
    out, ints, cep = np.zeros((n, 13)), np.zeros((n, 6), np.int32), np.zeros((n, 6, 6))
    consume(OBJ[key], OBJ[key + "_consumer"], ids, sig, strain, sf, np.full(n, dt), out, ints, cep)
    return out, ints, cep, hists


def rotate_numpy(raw, R):
    return orc.to_raw(R @ orc.to_tensor(raw) @ R.T)


def transform_numpy(R):
    return np.column_stack([rotate_numpy(e, R) for e in np.eye(6)])


@pytest.mark.parametrize("key", ["implicit", "explicit"])
def test_all_four_independent_ids_drive_one_compiled_consumer_against_oracle(key):
    out, ints, cep, hists = batch(key=key)
    assert np.all(ints[:, 0] == STATUS_PLASTIC) and np.all(ints[:, 1] == 1)
    for i, ids in enumerate(ALL_IDS):
        hist = hists[i]
        mat = oracle_mat(ids, hist)
        R = ROTATIONS[ids[3]]
        local = dict(hist, sig=rotate_numpy(hist["sig"], R.T))
        deps = rotate_numpy(orc.DEPS_REF, R.T)
        new, ref = orc.integrate_step(mat, local, deps, 1.0)
        assert ref["status"] == "plastic"
        sig_ref = rotate_numpy(new["sig"], R)
        e = np.max(np.abs(out[i, :6] - sig_ref)) / np.max(np.abs(sig_ref))
        ERRORS[key + " stress"] = max(ERRORS.get(key + " stress", 0.0), float(e))
        assert e < 1e-9
        np.testing.assert_allclose(out[i, 6:9], [new["alpha"], new["f"], new["W"]], rtol=1e-9)
        assert out[i, 10] == pytest.approx(orc.static_yield(hist["alpha"], mat), rel=1e-12)
        if key == "implicit":
            T = transform_numpy(R)
            Cref = T @ ref["Cep"] @ np.linalg.inv(T)
            e = np.max(np.abs(cep[i] - Cref)) / np.max(np.abs(Cref))
            ERRORS["mixed tangent"] = max(ERRORS.get("mixed tangent", 0.0), float(e))
            assert e < 1e-9 and ints[i, 2] == 1
        else:
            assert ints[i, 2] == 0 and not np.any(cep[i])
    # Repeat arbitrary mixed ordering without rebuilding or selecting mutable
    # current-row state. Equality follows points, not neighbor/previous IDs.
    order = np.array([15, 0, 9, 2, 15, 4, 3, 7, 1], dtype=int)
    repeated = batch(ALL_IDS[order], key=key)
    np.testing.assert_allclose(repeated[0], out[order], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(repeated[2], cep[order], rtol=1e-13, atol=1e-13)
    # All four ID dimensions produce observable physics changes.
    for dimension in range(4):
        other = [0, 0, 0, 0]
        other[dimension] = 1
        j = list(map(tuple, ALL_IDS)).index(tuple(other))
        assert np.max(np.abs(out[0, :6] - out[j, :6])) > 1e-2


def test_typed_core_scalar_host_wrapper_is_fail_loud():
    core = OBJ["implicit"].core
    with pytest.raises(ValueError, match="device palette gather"):
        core.integrate_step_host(np.zeros(6), orc.DEPS_REF, support.state_of(orc.make_hist()), 1.0)
    assert core._host_kernel is None


@pytest.mark.parametrize(
    "which",
    [
        "indices",
        "floor",
        "hardening_overflow",
        "dtype",
        "class",
        "schema",
        "gtn_narrow",
        "ff_narrow",
        "failure_narrow",
    ],
)
def test_host_validation_rejects_bad_data_before_device_upload(which):
    palette = OBJ["implicit"]
    if which == "indices":
        for bad in (-1, 0.5, 2**32, float("nan"), True):
            with pytest.raises(ValueError):
                palette.validate_ids(bad, 0, 0, 0)
    elif which == "floor":
        # A zero floor is valid (the rate factor is 1 at zero rate); a negative one is not.
        with pytest.raises(ValueError, match="finite and nonnegative"):
            GeneralizedGTNPalette(
                palette.core,
                [support.card(MATS[0])],
                ConstitutiveParamPalette(signature(), HILL),
                HP,
                OBJ["orient"],
                rate_floors=[-1.0, FLOORS[1]],
            )
    elif which == "hardening_overflow":
        bad = [dict(HP[0], sigma0=1e40)]
        with pytest.raises(ValueError, match="overflows"):
            GeneralizedGTNPalette(
                OBJ["core32"], [support.card(MATS[0])], OBJ["cp32"], bad, OBJ["orient"]
            )
    elif which == "dtype":
        with pytest.raises(ValueError, match="dtype"):
            GeneralizedGTNPalette(
                palette.core, [support.card(MATS[0])], OBJ["cp32"], HP, OBJ["orient"]
            )

    elif which == "class":
        from dataclasses import replace

        cp = ConstitutiveParamPalette(replace(signature(), hardening_class="PowerLawModel"), HILL)
        with pytest.raises(ValueError, match=r"signature\.hardening_class"):
            GeneralizedGTNPalette(palette.core, [support.card(MATS[0])], cp, HP, OBJ["orient"])
    elif which == "schema":
        cp = ConstitutiveParamPalette(
            signature(),
            [dict(zip(("A", "B", "C", "D", "E", "F"), [1.0] * 6))],
            schema=CriterionParamSchema(
                "hill48", ("A", "B", "C", "D", "E", "F"), ("A", "B", "C", "D", "E", "F")
            ),
        )
        with pytest.raises(ValueError, match="canonical"):
            GeneralizedGTNPalette(palette.core, [support.card(MATS[0])], cp, HP, OBJ["orient"])
    else:
        if which == "ff_narrow":
            narrow = support.card(orc.base_material(ff=1.0 - 1e-10))
        elif which == "failure_narrow":
            narrow = support.card(orc.base_material(fstar_fail=orc.base_material()["fc"] + 1e-10))
        else:
            narrow = support.card(orc.base_material(fc=0.1, ff=0.1000000001))
        with pytest.raises(ValueError, match="admissibility"):
            GeneralizedGTNPalette(OBJ["core32"], [narrow], OBJ["cp32"], HP, OBJ["orient"])


@ti.kernel
def primitives(
    palette: ti.template(),
    inputs: ti.types.ndarray(dtype=ti.f64, ndim=2),
    out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    nout: ti.types.ndarray(dtype=ti.f64, ndim=2),
    hout: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for k in range(inputs.shape[0]):
        h = ti.cast(inputs[k, 0], ti.i32)
        row, payload = palette.gather(0, h, h)
        alpha, rate, temperature = inputs[k, 1], inputs[k, 2], inputs[k, 3]
        R, H, Q, Ra, Hr, Qt = palette.core._hardening_components_p(
            alpha, rate, temperature, 0.9, payload
        )
        v = ti.Vector([R, H, Q, Ra, Hr, Qt])
        for j in ti.static(range(6)):
            out[k, j] = v[j]
        strength, slope = palette.core._static_strength_p(alpha, temperature, 0.9, payload)
        out[k, 6], out[k, 7] = strength, slope
        out[k, 8] = palette.core._old_strength_p(alpha, rate, temperature, 0.9, payload)
        chi = palette.core._old_strength_p(alpha, rate, temperature, 0.9, payload)
        pc = palette.core._piece_solve(
            ti.Vector.zero(ti.f64, 6),
            alpha,
            0.02,
            chi,
            1,
            ti.Vector.zero(ti.f64, 6),
            1.0,
            1.0,
            0,
            temperature,
            0.9,
            payload,
            row,
            60,
            1e-13,
            1e-10,
            0,
            0,
            ti.Vector.zero(ti.f64, 6),
            1.0,
        )
        out[k, 9], out[k, 10], out[k, 11] = pc.S_alpha, pc.elastic, pc.S
        sig = ti.Vector([inputs[k, j + 4] for j in range(6)])
        q, n, hess, _qa, _na = palette.core.criterion.value_grad_hess(sig, alpha, payload.criterion)
        out[k, 12] = q
        for i in ti.static(range(6)):
            nout[k, i] = n[i]
            for j in ti.static(range(6)):
                hout[k, i, j] = hess[i, j]


def test_selected_floor_gate_old_strength_elastic_slope_and_hill_metric():
    samples = []
    for h in range(2):
        for rate in (0.0, 0.5 * FLOORS[h], FLOORS[h], 3 * FLOORS[h], 0.003):
            for sig in ([31.0, 31.0, 31.0, 0.0, 0.0, 0.0], [110.0, -70.0, 20.0, 60.0, -45.0, 35.0]):
                samples.append([h, 0.2555, rate, 350.0, *sig])
    ins = np.array(samples)
    out, n, hess = np.zeros((len(ins), 13)), np.zeros((len(ins), 6)), np.zeros((len(ins), 6, 6))
    primitives(OBJ["implicit"], ins, out, n, hess)
    for k, row in enumerate(ins):
        h, alpha, rate, T = int(row[0]), *row[1:4]
        expected = voce_components(HP[h], alpha, rate, T, 0.9, FLOORS[h])
        np.testing.assert_allclose(out[k, :6], expected, rtol=3e-14, atol=1e-14)
        gate = voce_components(HP[h], alpha, 0.0, T, 0.9, FLOORS[h])
        S, Sa = (gate[0] * gate[1]) * gate[2], (gate[3] * gate[1]) * gate[2]
        assert out[k, 6] == pytest.approx(S, rel=3e-14) and out[k, 7] == pytest.approx(
            Sa, rel=3e-14
        )
        assert out[k, 9] == pytest.approx(Sa, rel=3e-14) and out[k, 10] == 1
        old = (expected[0] * expected[1]) * expected[2] if rate > FLOORS[h] else S
        assert out[k, 8] == pytest.approx(old, rel=3e-14)
        mat = oracle_mat([0, h, h, 0], {"T": T})
        P = mat["crit"]["P0"]
        dev = row[4:].copy()
        dev[:3] -= np.mean(dev[:3])
        q = math.sqrt(float(dev @ P @ dev))
        if q == 0:
            nn, hh = np.zeros(6), np.zeros((6, 6))
        else:
            ps = P @ dev
            nn = (ps / q) / orc.G_DIAG
            hh = (P / q - np.outer(ps, ps) / q**3) / orc.G_DIAG[:, None]
        np.testing.assert_allclose(out[k, 12], q, rtol=2e-14, atol=1e-13)
        np.testing.assert_allclose(n[k], nn, rtol=2e-13, atol=1e-14)
        np.testing.assert_allclose(hess[k], hh, rtol=2e-12, atol=1e-14)
        if q != 0:
            # A Euclidean gradient as a tensor normal doubles raw shear.
            bad = nn * np.array([1, 1, 1, 2, 2, 2])
            assert np.max(abs(bad - n[k])) > 0.1
    # Gate uses row-specific floor; the two rows must disagree observably.
    assert abs(out[0, 6] - out[10, 6]) > 1.0


@pytest.mark.parametrize("key", ["implicit", "explicit"])
def test_above_floor_committed_history_and_elastic_selected_rows(key):
    hist = dict(orc.make_hist(alphadot=0.003), T=350.0)
    ids = np.array([[0, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int32)
    out, ints, _cep, hists = batch(ids, hist=hist, key=key)
    for k, identifier in enumerate(ids):
        mat = oracle_mat(identifier, hists[k])
        new, ref = orc.integrate_step(mat, hists[k], orc.DEPS_REF, 1.0)
        assert ref["status"] == "plastic" and ints[k, 0] == STATUS_PLASTIC
        np.testing.assert_allclose(out[k, :6], new["sig"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(out[k, 6:9], [new["alpha"], new["f"], new["W"]], rtol=1e-10)
    elastic = batch(ids, hist=hist, deps=1e-8 * orc.DEPS_REF, key=key)
    assert np.all(elastic[1][:, 0] == STATUS_ELASTIC)
    for k, identifier in enumerate(ids):
        gate = orc.static_yield(hist["alpha"], oracle_mat(identifier, hist))
        assert elastic[0][k, 10] == pytest.approx(gate, rel=1e-13)


@pytest.mark.parametrize("h", [0, 1])
def test_real_fractional_failure_probes_keep_selected_hardening_payload(h):
    hist = dict(orc.make_hist(**support.FAIL_HIST), T=350.0)
    identifier = np.array([[0, 1, h, 0]], np.int32)
    out, ints, cep, _hists = batch(identifier, hist=hist, deps=orc.FAIL_DEPS, key="failure")
    mat = oracle_mat(identifier[0], hist)
    mat.update(orc.FAIL_MAT_OVER)
    new, ref = orc.step_with_failure(mat, hist, orc.FAIL_DEPS, 1.0, probe_max_iter=60)
    assert ref["status"] == "physical_failure"
    assert ints[0, 0] == STATUS_PHYSICAL_FAILURE and ints[0, 1] == 1 and ints[0, 4] > 0
    assert ints[0, 5] == 1 and ints[0, 2] == 0 and not np.any(cep)
    np.testing.assert_allclose(out[0, :6], new["sig"], rtol=2e-8, atol=1e-7)
    np.testing.assert_allclose(out[0, 6:9], [new["alpha"], new["f"], new["W"]], rtol=2e-8)


@pytest.mark.parametrize("h", [0, 1])
def test_real_two_landing_chain_uses_selected_strength_and_floor(h):
    hist = dict(orc.make_hist(alpha=0.2555, isnuc=1, alphadot=0.0), T=350.0)
    identifier = np.array([[0, 0, h, 0]], np.int32)
    mat = oracle_mat(identifier[0], hist)
    out, ints, _cep, _hists = batch(identifier, hist=hist, key="knotted")
    sig, alpha, f, da, landings = support.numpy_knot_chain(
        mat, hist, orc.DEPS_REF, 1.0, (0.2565, 0.2575), (0.5, -0.8, 0.6)
    )
    assert len(landings) == 2 and ints[0, 3] == 2 and ints[0, 0] == STATUS_PLASTIC
    np.testing.assert_allclose(out[0, :6], sig, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(out[0, 6:8], [alpha, f], rtol=1e-9)
    assert out[0, 12] == pytest.approx(da, rel=1e-9)


def test_valid_q2_zero_degenerate_subset_matches_independent_root():
    ids = np.array([[0, 0, 0, 0]], np.int32)
    out, ints, _cep, hists = batch(ids, key="degenerate")
    mat = oracle_mat(ids[0], hists[0])
    mat["q2"] = 0.0
    new, ref = orc.integrate_step(mat, hists[0], orc.DEPS_REF, 1.0)
    assert ref["status"] == "plastic" and ints[0, 0] == STATUS_PLASTIC
    np.testing.assert_allclose(out[0, :6], new["sig"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(out[0, 6:9], [new["alpha"], new["f"], new["W"]], rtol=1e-10)


@ti.kernel
def carrier_components(
    adapter: ti.template(),
    params: ti.template(),
    floor: ti.f64,
    rates: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    for k in range(rates.shape[0]):
        R, H, Q, Ra, Hr, Qt = adapter.eval_components_params(
            0.25, rates[k], 350.0, 0.9, params, floor
        )
        v = ti.Vector([R, H, Q, Ra, Hr, Qt])
        for j in ti.static(range(6)):
            out[k, j] = v[j]
        out[k, 6], out[k, 7] = adapter.static_yield_params(0.25, 350.0, 0.9, params, floor)


@pytest.mark.parametrize("key", ["power", "simp", "zero"])
def test_supported_hardening_carriers_device_components_against_independent_formula(key):
    adapter, vector, p, floor = OBJ[key]
    rates = np.array([0.0, 0.5 * floor, floor, 3 * floor, 0.003])
    out = np.zeros((len(rates), 8))
    carrier_components(adapter, vector, floor, rates, out)
    for k, rate in enumerate(rates):
        if key == "power":
            R = 0.9 * p["sigma0"] * (1 + 0.25 / p["eps0"]) ** p["n"]
            Ra = 0.9 * p["sigma0"] * p["n"] * (1 + 0.25 / p["eps0"]) ** (p["n"] - 1) / p["eps0"]
            base = 1.0 + max(rate, floor) / p["edot0"]
            H = base ** p["m"]
            Hr = p["m"] * H / (base * p["edot0"]) if rate >= floor else 0.0
            Q = 1 - (350.0 / p["T_melt"]) ** p["k"]
            Qt = -p["k"] * (350.0 / p["T_melt"]) ** (p["k"] - 1) / p["T_melt"]
            H0 = (1.0 + floor / p["edot0"]) ** p["m"]
        elif key == "simp":
            R = 0.9 * (p["sigma0"] + p["K"] * ((0.25 + p["p0"]) ** p["n"] - p["p0"] ** p["n"]))
            Ra = 0.9 * p["K"] * p["n"] * (0.25 + p["p0"]) ** (p["n"] - 1)
            H, Q, Hr, Qt, H0 = 1.0, 1.0, 0.0, 0.0, 1.0
        else:
            expected = voce_components(p, 0.25, rate, 350.0, 0.9, floor)
            R, H, Q, Ra, Hr, Qt = expected
            H0 = 1.0
        np.testing.assert_allclose(out[k, :6], [R, H, Q, Ra, Hr, Qt], rtol=4e-14, atol=1e-14)
        np.testing.assert_allclose(out[k, 6:], [(R * H0) * Q, (Ra * H0) * Q], rtol=4e-14)


def test_power_law_adapter_rejects_boolean_floor_and_log_rate_carrier():
    # Johnson-Cook's logarithmic rate factor goes through GeneralizedCarrierHardening; the
    # power-law adapter would replace it with (1 + rate/edot0)^m, so it refuses the carrier.
    with pytest.raises(ValueError, match="finite and nonnegative"):
        GeneralizedPowerLawHardening(VoceHardeningModel(HP[0]), rate_floor=True)
    jc = JohnsonCook(
        {
            "A": 300.0,
            "B": 100.0,
            "n": 0.4,
            "C": 0.02,
            "edot0": 0.001,
            "m": 1.0,
            "T_ref": 293.0,
            "T_melt": 1200.0,
        }
    )
    with pytest.raises(TypeError, match="GeneralizedCarrierHardening"):
        GeneralizedPowerLawHardening(jc)


@ti.kernel
def consume32(
    palette: ti.template(),
    consumer: ti.template(),
    ids: ti.types.ndarray(dtype=ti.i32, ndim=2),
    sig: ti.types.ndarray(dtype=ti.f32, ndim=2),
    deps: ti.types.ndarray(dtype=ti.f32, ndim=2),
    states: ti.types.ndarray(dtype=ti.f32, ndim=2),
    times: ti.types.ndarray(dtype=ti.f32, ndim=1),
    out: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ints: ti.types.ndarray(dtype=ti.i32, ndim=2),
    cep: ti.types.ndarray(dtype=ti.f32, ndim=3),
):
    for point in range(ids.shape[0]):
        row, payload = palette.gather(ids[point, 0], ids[point, 1], ids[point, 2])
        rot = palette.rotation(ids[point, 3])
        sigma = ti.Vector([sig[point, k] for k in range(6)])
        increment = ti.Vector([deps[point, k] for k in range(6)])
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
            sigma, increment, state, times[point], 0.0, 0.0, 0.9, payload, row, -1, 1e-13, rot
        )
        mech = result.mechanical
        for k in ti.static(range(6)):
            out[point, k] = result.sigma_pre[k]
        out[point, 6] = mech.alpha
        out[point, 7] = mech.f
        out[point, 8] = mech.W
        out[point, 9] = mech.chi
        out[point, 10] = mech.S_trial
        out[point, 11] = mech.last.S
        out[point, 12] = mech.alphadot
        ints[point, 0] = mech.status
        ints[point, 1] = mech.converged
        ints[point, 2] = mech.tangent_ok
        ints[point, 3] = mech.knot_landings
        ints[point, 4] = mech.localization_probes
        ints[point, 5] = mech.material_failed
        for i, j in ti.static(ti.ndrange(6, 6)):
            cep[point, i, j] = result.Cep[i, j]


def test_f32_typed_palette_device_roots_against_independent_oracle():
    identifiers = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], np.int32)
    hist = dict(orc.make_hist(alphadot=0.0), T=350.0)
    sig = np.tile(hist["sig"], (2, 1)).astype(np.float32)
    deps = np.tile(orc.DEPS_REF, (2, 1)).astype(np.float32)
    states = np.tile([hist[k] for k in support.STATE_FIELDS], (2, 1)).astype(np.float32)
    out, ints, cep = (
        np.zeros((2, 13), np.float32),
        np.zeros((2, 6), np.int32),
        np.zeros((2, 6, 6), np.float32),
    )
    consume32(
        OBJ["f32"],
        OBJ["f32_consumer"],
        identifiers,
        sig,
        deps,
        states,
        np.ones(2, np.float32),
        out,
        ints,
        cep,
    )
    for k, ids in enumerate(identifiers):
        mat = oracle_mat(ids, hist)
        R = ROTATIONS[ids[3]]
        new, ref = orc.integrate_step(
            mat,
            dict(hist, sig=rotate_numpy(hist["sig"], R.T)),
            rotate_numpy(orc.DEPS_REF, R.T),
            1.0,
        )
        assert ref["status"] == "plastic" and ints[k, 0] == STATUS_PLASTIC and ints[k, 1] == 1
        expected = rotate_numpy(new["sig"], R)
        e = np.max(abs(out[k, :6] - expected)) / np.max(abs(expected))
        ERRORS["f32 stress"] = max(ERRORS.get("f32 stress", 0.0), float(e))
        assert e < 5e-5
        np.testing.assert_allclose(out[k, 6:9], [new["alpha"], new["f"], new["W"]], rtol=5e-5)
        assert np.all(np.isfinite(cep[k]))


def jc_oracle_mat(ids, hist):
    """Oracle card of a Johnson-Cook palette point: the row's own C, Hill row, JC law and floor."""
    g, c, h, _o = map(int, ids)
    mat = dict(
        MATS[g],
        C=ELASTIC[g],
        hardening=laws.from_card("JohnsonCook", JC[h]),
        floor=0.0,
        T=hist["T"],
    )
    p = orc.hill_matrix(*[HILL[c][name] for name in ("F", "G", "H", "L", "M", "N")])
    mat["crit"] = {"P0": p, "P1": np.zeros((6, 6)), "b": np.zeros(6), "ksd": 0.0}
    return mat


def test_johnson_cook_rows_and_per_card_elastic_matrices_against_oracle():
    # Every combination of GTN/elastic, criterion and Johnson-Cook rows in one kernel.
    ids = np.array([[g, c, h, 0] for g, c, h in itertools.product(range(2), repeat=3)], np.int32)
    out, ints, cep, hists = batch(ids, key="jc")
    for i, identifier in enumerate(ids):
        mat = jc_oracle_mat(identifier, hists[i])
        new, ref = orc.integrate_step(mat, hists[i], orc.DEPS_REF, 1.0)
        assert ref["status"] == "plastic" and ints[i, 0] == STATUS_PLASTIC and ints[i, 1] == 1
        e = np.max(np.abs(out[i, :6] - new["sig"])) / np.max(np.abs(new["sig"]))
        ERRORS["jc stress"] = max(ERRORS.get("jc stress", 0.0), float(e))
        assert e < 1e-9
        np.testing.assert_allclose(out[i, 6:9], [new["alpha"], new["f"], new["W"]], rtol=1e-9)
        Cref = ref["Cep"]
        e = np.max(np.abs(cep[i] - Cref)) / np.max(np.abs(Cref))
        ERRORS["jc tangent"] = max(ERRORS.get("jc tangent", 0.0), float(e))
        assert e < 1e-9 and ints[i, 2] == 1
    # The elastic/GTN row and the Johnson-Cook row each change the physics observably.
    assert np.max(np.abs(out[0, :6] - out[4, :6])) > 1e-2
    assert np.max(np.abs(out[0, :6] - out[1, :6])) > 1e-2


@ti.kernel
def consume_behaviour(
    behaviour: ti.template(),
    palette: ti.template(),
    ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
    sig: ti.types.ndarray(dtype=ti.f64, ndim=2),
    deps: ti.types.ndarray(dtype=ti.f64, ndim=2),
    states: ti.types.ndarray(dtype=ti.f64, ndim=2),
    out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ints: ti.types.ndarray(dtype=ti.i32, ndim=2),
):
    for point in range(ids.shape[0]):
        k = ids[point]
        row, payload = palette.gather(k, k, k)
        state = behaviour.state_type(
            alpha=states[point, 0],
            f=states[point, 1],
            alphadot=states[point, 2],
            T=states[point, 3],
            W=states[point, 4],
            chi_max=states[point, 5],
            isnuc=ti.cast(states[point, 6], ti.i32),
            material_failed=ti.cast(states[point, 7], ti.i32),
        )
        result = behaviour.update(
            ti.Vector([sig[point, j] for j in range(6)]),
            ti.Vector([deps[point, j] for j in range(6)]),
            state,
            1.0,
            0.0,
            0.0,
            0.9,
            payload,
            row,
            ti.Matrix.identity(ti.f64, 3),
        )
        mech = result.mechanical
        for j in ti.static(range(6)):
            out[point, j] = result.sigma_pre[j]
        out[point, 6] = mech.alpha
        out[point, 7] = mech.f
        out[point, 8] = mech.W
        out[point, 9] = mech.T
        ints[point, 0] = mech.status
        ints[point, 1] = mech.converged


def test_heating_factor_and_elastic_matrix_per_card_through_the_behaviour():
    hist = dict(orc.make_hist(alphadot=0.0), T=350.0)
    ids = np.array([0, 1], np.int32)
    sig = np.tile(hist["sig"], (2, 1))
    deps = np.tile(orc.DEPS_REF, (2, 1))
    states = np.tile([hist[k] for k in support.STATE_FIELDS], (2, 1)).astype(np.float64)
    out, ints = np.zeros((2, 10)), np.zeros((2, 2), np.int32)
    consume_behaviour(OBJ["heating"], OBJ["heating_palette"], ids, sig, deps, states, out, ints)
    for k in range(2):
        mat = dict(
            HEAT_MATS[k],
            C=ELASTIC[k],
            voce=HP[k],
            temperature=hist["T"],
            m=HP[k]["m"],
            edot0=HP[k]["edot0"],
            floor=FLOORS[k],
            heat=HEAT[k],
        )
        p = orc.hill_matrix(*[HILL[k][name] for name in ("F", "G", "H", "L", "M", "N")])
        mat["crit"] = {"P0": p, "P1": np.zeros((6, 6)), "b": np.zeros(6), "ksd": 0.0}
        new, ref = orc.integrate_step(mat, hist, orc.DEPS_REF, 1.0)
        assert ref["status"] == "plastic" and ints[k, 0] == STATUS_PLASTIC and ints[k, 1] == 1
        np.testing.assert_allclose(out[k, :6], new["sig"], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(out[k, 6:9], [new["alpha"], new["f"], new["W"]], rtol=1e-9)
        # T_(n+1) = T_n + heat (W - W_n)/(1 - f_(n+1)), the oracle's single-piece rise.
        assert new["T"] > hist["T"] + 0.05
        assert out[k, 9] == pytest.approx(new["T"], rel=1e-9)


def test_card_checks_refuse_heating_with_stress_nucleation_and_on_an_isothermal_behaviour():
    behaviour = OBJ["heating"]
    card = behaviour.card()
    assert card.heat_factor == HEAT[0]
    nucleating = GeneralizedGTNCard(**{**card.__dict__, "gtn": support.card(MATS[0])})
    with pytest.raises(ValueError, match="stress nucleation cannot be combined"):
        GeneralizedGTNPalette.from_cards(behaviour.core, [nucleating])
    isothermal = GeneralizedAnisotropicGTNBehaviour(
        criterion=Hill48Criterion(tuple(HILL[0].values())),
        hardening=behaviour.hardening,
        elastic=orc.C_RAW,
        params=support.card(HEAT_MATS[0]),
        coupling=PFDamageCoupling(),
        mode="explicit",
        core_options={"max_iter": 60},
    )
    assert isothermal.card().heat_factor == 0.0
    with pytest.raises(ValueError, match="built isothermal"):
        isothermal.make_palette([card])


def test_card_checks_refuse_a_card_outside_the_compiled_structure():
    # A core built from a card without shear and stress nucleation compiles both out and
    # keeps the zeros of its elastic matrix; a card that needs them is refused.
    plain = support.card(orc.base_material(fNs=0.0, kw=0.0))
    lam, mu = 1.15e5, 7.7e4  # isotropic raw Voigt matrix: shear entries 2 mu
    isotropic = np.diag([2 * mu] * 6)
    isotropic[:3, :3] += lam
    behaviour = GeneralizedAnisotropicGTNBehaviour(
        criterion=Hill48Criterion(tuple(HILL[0].values())),
        hardening=OBJ["heating"].hardening,
        elastic=isotropic,
        params=plain,
        coupling=PFDamageCoupling(),
        mode="explicit",
        core_options={"max_iter": 60},
    )
    core = behaviour.core
    assert core.strain_nucleation and not core.stress_nucleation and not core.shear_damage
    card = behaviour.card()
    behaviour.make_palette([GeneralizedGTNCard(**{**card.__dict__, "elastic": 1.1 * isotropic})])
    shear = GeneralizedGTNCard(**{**card.__dict__, "gtn": support.card(HEAT_MATS[1])})
    with pytest.raises(ValueError, match="shear damage"):
        behaviour.make_palette([card, shear])
    dense = isotropic.copy()
    dense[0, 3] = dense[3, 0] = 1.0e3
    with pytest.raises(ValueError, match="nonzero entries"):
        behaviour.make_palette([GeneralizedGTNCard(**{**card.__dict__, "elastic": dense})])
