"""Criterion and composed constitutive parameter palettes: per-point row gather, validation,
signature isolation and checked f32 narrowing."""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.constitutive_palette import (
    ConstitutiveParamPalette,
    ConstitutiveSignature,
    FullConstitutiveParamPalette,
    FullConstitutiveRow,
    ParamBlockSchema,
    criterion_param_schema,
    yld_source_row,
)
from ticonstit.orientation import OrientationPalette, R_from_axis_angle
from ticonstit.Stress_models.PlasticityModels import JohnsonCook, PowerLawSimp


# ---------------------------------------------------------------------------
# One compile-time signature. hardening_class is a REGISTERED plasticity key
# ("JohnsonCook"), so the carrier<->signature consistency guard is exercised.
# Parameter values and orientations are NOT among the signature fields.
# ---------------------------------------------------------------------------
def _signature(dtype=ti.f64) -> ConstitutiveSignature:
    return ConstitutiveSignature(
        strain_formulation="small_strain",
        criterion_class="yld2004_18p",
        hardening_class="JohnsonCook",
        elastic_class="isotropic",
        phase_field_mode="none",
        eos_mode="none",
        integration_algorithm="closest_point",
        dtype=dtype,
    )


ELASTIC_SCHEMA = ParamBlockSchema("elastic", ("E", "nu", "rho"), ("E", "nu"))
THERMAL_SCHEMA = ParamBlockSchema(
    "thermal", ("specific_heat", "thermal_expansion", "QT_factor"), ("specific_heat",)
)


# Two DISTINCT Yld2004-18p physical source rows (shear source components
# c44/c55/c66 deliberately distinct so the raw-tensorial mapping c55->xz,
# c66->yz is falsifiable). group order: (c12,c13,c21,c23,c31,c32,c44,c55,c66)
_COEFFS_A = [
    1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 0.44, 0.55, 0.66,
    2.01, 2.02, 2.03, 2.04, 2.05, 2.06, 1.44, 1.55, 1.66,
]  # fmt: skip
_COEFFS_B = [
    3.11, 3.12, 3.13, 3.14, 3.15, 3.16, 0.41, 0.52, 0.63,
    4.11, 4.12, 4.13, 4.14, 4.15, 4.16, 1.41, 1.52, 1.63,
]  # fmt: skip

# Two DISTINCT Johnson-Cook hardening rows (differ in every numerically-active
# field so the row-specific response is unambiguous).
_JC_A = {
    "A": 90e6, "B": 292e6, "n": 0.31, "C": 0.025,
    "edot0": 1.0, "m": 1.09, "T_ref": 298.0, "T_melt": 1356.0,
}  # fmt: skip
_JC_B = {
    "A": 150e6, "B": 100e6, "n": 0.2, "C": 0.05,
    "edot0": 2.0, "m": 1.0, "T_ref": 300.0, "T_melt": 1400.0,
}  # fmt: skip

# Distinct elastic + thermal blocks per row (four full blocks compose).
_EL_A = {"E": 210.0e9, "nu": 0.30, "rho": 7800.0}
_EL_B = {"E": 70.0e9, "nu": 0.33, "rho": 2700.0}
_TH_A = {"specific_heat": 460.0, "thermal_expansion": 1.2e-5, "QT_factor": 0.9}
_TH_B = {"specific_heat": 900.0, "thermal_expansion": 2.3e-5, "QT_factor": 0.5}


def _row_a() -> dict:
    return {
        "elastic": dict(_EL_A),
        "hardening": dict(_JC_A),
        "criterion": yld_source_row(8.0, _COEFFS_A),
        "thermal": dict(_TH_A),
    }


def _row_b() -> dict:
    return {
        "elastic": dict(_EL_B),
        "hardening": dict(_JC_B),
        "criterion": yld_source_row(6.0, _COEFFS_B),
        "thermal": dict(_TH_B),
    }


def _crit_signature(criterion_class: str = "yld2004_18p", dtype=ti.f64) -> ConstitutiveSignature:
    return ConstitutiveSignature(
        strain_formulation="small_strain",
        criterion_class=criterion_class,
        hardening_class="swift_voce",
        elastic_class="isotropic",
        phase_field_mode="none",
        eos_mode="none",
        integration_algorithm="closest_point",
        dtype=dtype,
    )


def _crit_row_a() -> dict:
    return _row_a()["criterion"]


def _crit_row_b() -> dict:
    return _row_b()["criterion"]


# Interior hardening probe: never certify only from peeq=0.
_PROBE = (0.2, 10.0, 500.0, 1.0)  # (peeq, edot, T, yield_scale)


def _jc_components(p, peeq, edot, T, ys):
    """Independent numpy oracle of JohnsonCook.eval_components_params (6-tuple)."""
    peeq_safe = max(peeq, 1e-12)
    R = ys * (p["A"] + p["B"] * peeq_safe ** p["n"])
    dR = ys * (p["B"] * p["n"] * peeq_safe ** p["n"] / peeq_safe)
    edot_ratio = max(edot / p["edot0"], 1e-12)
    rate = 1.0 + p["C"] * np.log(edot_ratio)
    edot_floor = 1e-12 * p["edot0"]
    drate = p["C"] / max(edot, edot_floor) if edot > edot_floor else 0.0
    denom = p["T_melt"] - p["T_ref"] + 1e-30
    theta = (T - p["T_ref"]) / denom
    theta_c = max(0.0, min(theta, 1.0))
    thermal = 1.0 - theta_c ** p["m"]
    if 0.0 < theta < 1.0:
        theta_safe = max(theta, 1e-30)
        dthermal = -p["m"] * (1.0 / theta_safe) * theta_safe ** p["m"] / denom
    else:
        dthermal = 0.0
    return np.array([R, rate, thermal, dR, drate, dthermal], dtype=float)


def _crit_expected(row, schema):
    return np.array([row["criterion"][n] for n in schema.param_names], dtype=float)


def _elastic_expected(row):
    return np.array([row["elastic"][n] for n in ELASTIC_SCHEMA.param_names], dtype=float)


def _thermal_expected(row):
    return np.array([row["thermal"][n] for n in THERMAL_SCHEMA.param_names], dtype=float)


def _make_full_gather(up, model, npts, n_crit, out):
    """Compile-once branchless full-row gather over ``npts`` points.

    ONE fixed hardening-carrier instance (compile time) + pure criterion /
    elastic / thermal DATA fields. constit_param_id selects the whole row;
    orient_id independently selects the rotation. No runtime criterion or
    behaviour branch.
    """
    hardening_field = up.hardening_field
    criterion_field = up.criterion_field
    elastic_field = up.elastic_field
    thermal_field = up.thermal_field
    cpids_field = up.constit_param_ids_field
    R_field = up.R_field
    orient_ids_field = up.orient_ids_field
    peeq, edot, T, ys = _PROBE

    @ti.kernel
    def run():
        for p in range(npts):
            cp = cpids_field[p]
            orr = orient_ids_field[p]
            for k in range(n_crit):
                out["crit"][p, k] = criterion_field[cp, k]
            for k in range(3):
                out["el"][p, k] = elastic_field[cp, k]
            for k in range(3):
                out["th"][p, k] = thermal_field[cp, k]
            hp = hardening_field[cp]
            Rv, rate, th, dR, drate, dth = model.eval_components_params(peeq, edot, T, ys, hp)
            out["hard"][p, 0] = Rv
            out["hard"][p, 1] = rate
            out["hard"][p, 2] = th
            out["hard"][p, 3] = dR
            out["hard"][p, 4] = drate
            out["hard"][p, 5] = dth
            out["R"][p] = R_field[orr]

    return run


@pytest.fixture(scope="module")
def env():
    """Upload every palette and run the gather kernels once; tests get numpy snapshots.

    All fields are placed before the first kernel launch.
    """
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    sig = _signature(ti.f64)
    schema = criterion_param_schema("yld2004_18p")
    n_crit = schema.n_params

    row_a = _row_a()
    row_b = _row_b()

    # 4 points sweeping ALL three combinations of (constit_param_id,
    # orient_id): (0,0) base, (0,1) same row / diff orient, (1,0) diff row /
    # same orient, (1,1) diff row / diff orient.
    cpids = np.array([0, 0, 1, 1], dtype=np.int32)
    orids = np.array([0, 1, 0, 1], dtype=np.int32)

    R0 = R_from_axis_angle([0.0, 0.0, 1.0], 0.0)
    R1 = R_from_axis_angle([0.0, 0.0, 1.0], 0.7)
    orient4 = OrientationPalette([R0, R1], orient_ids=orids)

    pal4 = FullConstitutiveParamPalette(
        sig,
        [row_a, row_b],
        hardening_carrier=JohnsonCook,
        elastic_schema=ELASTIC_SCHEMA,
        thermal_schema=THERMAL_SCHEMA,
        constit_param_ids=cpids,
        orientation=orient4,
    )
    up4 = pal4.upload(ti.f64)

    # 8-row palette (rows 0,1 == A,B; 6 fillers == A) over 2 points -> proves the
    # gather IR (criterion AND hardening) is independent of the row count.
    fillers = [_row_a() for _ in range(6)]
    orient8 = OrientationPalette([R0, R1], orient_ids=np.array([0, 1], dtype=np.int32))
    pal8 = FullConstitutiveParamPalette(
        sig,
        [row_a, row_b, *fillers],
        hardening_carrier=JohnsonCook,
        elastic_schema=ELASTIC_SCHEMA,
        thermal_schema=THERMAL_SCHEMA,
        constit_param_ids=np.array([0, 1], dtype=np.int32),
        orientation=orient8,
    )
    up8 = pal8.upload(ti.f64)

    # Single-row degenerate palette (== row A) -> directly-wired scalar path.
    orient1 = OrientationPalette([R0], orient_ids=np.array([0], dtype=np.int32))
    pal1 = FullConstitutiveParamPalette(
        sig,
        [_row_a()],
        hardening_carrier=JohnsonCook,
        elastic_schema=ELASTIC_SCHEMA,
        thermal_schema=THERMAL_SCHEMA,
        constit_param_ids=np.array([0], dtype=np.int32),
        orientation=orient1,
    )
    up1 = pal1.upload(ti.f64)

    # Criterion-only palette over two points (rows A, B).
    crit_pal = ConstitutiveParamPalette(
        _crit_signature(), [_crit_row_a(), _crit_row_b()], constit_param_ids=[0, 1]
    )
    crit_up = crit_pal.upload(ti.f64)
    crit_out = ti.field(ti.f64, shape=(2, n_crit))

    @ti.kernel
    def crit_gather():
        for p in range(2):
            for k in range(n_crit):
                crit_out[p, k] = crit_up.param_field[crit_up.constit_param_ids_field[p], k]

    # ONE fixed carrier instance drives every row (row DATA differs, class fixed).
    model = JohnsonCook(_JC_A)

    def _outbuf(npts):
        return {
            "crit": ti.field(ti.f64, shape=(npts, n_crit)),
            "el": ti.field(ti.f64, shape=(npts, 3)),
            "th": ti.field(ti.f64, shape=(npts, 3)),
            "hard": ti.field(ti.f64, shape=(npts, 6)),
            "R": ti.Matrix.field(3, 3, ti.f64, shape=(npts,)),
        }

    out4 = _outbuf(4)
    out8 = _outbuf(2)
    out1 = _outbuf(1)

    k4 = _make_full_gather(up4, model, 4, n_crit, out4)
    k8 = _make_full_gather(up8, model, 2, n_crit, out8)
    k1 = _make_full_gather(up1, model, 1, n_crit, out1)
    k4()
    k8()
    k1()
    crit_gather()

    # --- f32 upload certification ---------------------------------------------
    # A distinct compile-time group (dtype IS a signature field): an
    # f32-signature palette uploaded at f32. We certify the DATA round-trip of
    # every block (criterion / hardening / elastic / thermal / R) at f32
    # tolerance; the byte-identical round-trip only holds at f64.
    sig32 = _signature(ti.f32)
    orient32 = OrientationPalette([R0, R1], orient_ids=orids)
    pal32 = FullConstitutiveParamPalette(
        sig32,
        [_row_a(), _row_b()],
        hardening_carrier=JohnsonCook,
        elastic_schema=ELASTIC_SCHEMA,
        thermal_schema=THERMAL_SCHEMA,
        constit_param_ids=cpids,
        orientation=orient32,
    )
    up32 = pal32.upload(ti.f32)
    f32_readback = {
        "hard": up32.hardening_field.to_numpy(),
        "crit": up32.criterion_field.to_numpy(),
        "el": up32.elastic_field.to_numpy(),
        "th": up32.thermal_field.to_numpy(),
        "R": up32.R_field.to_numpy(),
    }
    # f64 readback for the same blocks (must be byte-exact vs host rows).
    f64_readback = {
        "hard": up4.hardening_field.to_numpy(),
        "crit": up4.criterion_field.to_numpy(),
        "el": up4.elastic_field.to_numpy(),
        "th": up4.thermal_field.to_numpy(),
        "R": up4.R_field.to_numpy(),
    }

    e = {
        "sig": sig,
        "schema": schema,
        "n_crit": n_crit,
        "row_a": row_a,
        "row_b": row_b,
        "cpids": cpids,
        "orids": orids,
        "R0": R0,
        "R1": R1,
        "pal4": pal4,
        "pal8": pal8,
        "pal1": pal1,
        "orient4": orient4,
        "out4": {kk: vv.to_numpy() for kk, vv in out4.items()},
        "out8": {kk: vv.to_numpy() for kk, vv in out8.items()},
        "out1": {kk: vv.to_numpy() for kk, vv in out1.items()},
        "f32_readback": f32_readback,
        "f64_readback": f64_readback,
        "crit_pal": crit_pal,
        "crit_out": crit_out.to_numpy(),
        "model": model,
    }
    yield e
    gc.collect()
    ti.reset()


class TestConstitutiveParameterPalette:
    def test_composed_palette_multiple_rows_independent_indices(self, env):
        e = env
        schema = e["schema"]
        pal = e["pal4"]
        out = e["out4"]
        cpids, orids = e["cpids"], e["orids"]

        pal.validate()
        assert pal.criterion_class == "yld2004_18p"
        assert pal.hardening_class == "JohnsonCook"
        assert pal.n_rows == 2

        exp_crit = {
            0: _crit_expected(e["row_a"], schema),
            1: _crit_expected(e["row_b"], schema),
        }
        exp_el = {0: _elastic_expected(e["row_a"]), 1: _elastic_expected(e["row_b"])}
        exp_th = {0: _thermal_expected(e["row_a"]), 1: _thermal_expected(e["row_b"])}
        exp_hard = {
            0: _jc_components(_JC_A, *_PROBE),
            1: _jc_components(_JC_B, *_PROBE),
        }
        exp_R = {0: e["R0"], 1: e["R1"]}

        worst = 0.0
        for p in range(4):
            cp, orr = int(cpids[p]), int(orids[p])
            # criterion / elastic / thermal gather depends ONLY on constit_param_id
            for got, ex in (
                (out["crit"][p], exp_crit[cp]),
                (out["el"][p], exp_el[cp]),
                (out["th"][p], exp_th[cp]),
                (out["hard"][p], exp_hard[cp]),
            ):
                assert np.allclose(got, ex, rtol=1e-10, atol=0.0)
                denom = np.maximum(np.abs(ex), 1e-30)
                worst = max(worst, float(np.max(np.abs(got - ex) / denom)))
            # rotation depends ONLY on orient_id
            assert np.allclose(out["R"][p], exp_R[orr], rtol=1e-10, atol=0.0)

        # host resolve() returns the immutable composed row
        rowA = pal.resolve(0)
        assert isinstance(rowA, FullConstitutiveRow)
        assert np.allclose(rowA.hardening, [_JC_A[n] for n in JohnsonCook.PARAM_NAMES])
        assert np.allclose(pal.resolve_hardening(1), [_JC_B[n] for n in JohnsonCook.PARAM_NAMES])
        assert np.allclose(pal.resolve_criterion(0), exp_crit[0], rtol=1e-10)

        # Raw-tensorial mapping preserved through composition: CP55->xz, CP66->yz.
        named = pal.criterion_palette.resolve_named(0)
        assert named["p_c_xz"] == pytest.approx(0.55)
        assert named["p_c_yz"] == pytest.approx(0.66)

        # (a) same row / diff orient (pts 0,1): identical row data, different R.
        for blk in ("crit", "el", "th", "hard"):
            assert np.allclose(out[blk][0], out[blk][1], rtol=1e-10, atol=0.0)
        assert not np.allclose(out["R"][0], out["R"][1])
        # (b) diff row / same orient (pts 0,2): different row data, identical R.
        for blk in ("crit", "el", "th", "hard"):
            assert not np.allclose(out[blk][0], out[blk][2])
        assert np.allclose(out["R"][0], out["R"][2], rtol=1e-10, atol=0.0)
        # (c) diff row AND orient (pts 0,3).
        assert not np.allclose(out["hard"][0], out["hard"][3])
        assert not np.allclose(out["R"][0], out["R"][3])

        # Row 2 is genuinely row-specific hardening (JC yield differs).
        assert out["hard"][0, 0] != out["hard"][2, 0]

        # f64 composition round-trip is EXACT.
        assert worst < 1e-12, f"f64 composed gather not exact: worst rel {worst:.3e}"

    def test_signature_excludes_values_and_wrong_composition_is_rejected(self, env):
        e = env
        sig = e["sig"]

        base = {
            "strain_formulation": "small_strain",
            "criterion_class": "yld2004_18p",
            "hardening_class": "JohnsonCook",
            "elastic_class": "isotropic",
            "phase_field_mode": "none",
            "eos_mode": "none",
            "integration_algorithm": "closest_point",
            "dtype": ti.f64,
        }

        # (1) Parameter values / orientation are NOT part of the signature.
        pal_a = FullConstitutiveParamPalette(
            sig,
            [_row_a()],
            hardening_carrier=JohnsonCook,
            elastic_schema=ELASTIC_SCHEMA,
            thermal_schema=THERMAL_SCHEMA,
            constit_param_ids=[0],
        )
        pal_b = FullConstitutiveParamPalette(
            sig,
            [_row_b()],
            hardening_carrier=JohnsonCook,
            elastic_schema=ELASTIC_SCHEMA,
            thermal_schema=THERMAL_SCHEMA,
            constit_param_ids=[0],
        )
        assert pal_a.signature == pal_b.signature
        assert hash(pal_a.signature) == hash(pal_b.signature)
        # A signature that smuggles a parameter value / orientation is rejected.
        for leaked in (
            "coefficients",
            "exponent",
            "orientation",
            "orient_id",
            "hardening",
        ):
            with pytest.raises(ValueError):
                ConstitutiveSignature.from_mapping({**base, leaked: 1.0})
        assert ConstitutiveSignature.from_mapping(base) == sig

        # (2) wrong-composition rejections.
        # (2a) carrier contradicts signature.hardening_class ("JohnsonCook").
        with pytest.raises(ValueError):
            FullConstitutiveParamPalette(
                sig,
                [_row_a()],
                hardening_carrier=PowerLawSimp,
                elastic_schema=ELASTIC_SCHEMA,
                thermal_schema=THERMAL_SCHEMA,
                constit_param_ids=[0],
            ).validate()
        # (2b) criterion arity inconsistent with the signature's criterion class
        #      (hill48-shaped criterion row under a yld2004_18p signature).
        bad_crit = _row_a()
        bad_crit["criterion"] = {
            "F": 1.0,
            "G": 1.0,
            "H": 1.0,
            "L": 3.0,
            "M": 3.0,
            "N": 3.0,
        }
        with pytest.raises(ValueError):
            FullConstitutiveParamPalette(
                sig,
                [bad_crit],
                hardening_carrier=JohnsonCook,
                elastic_schema=ELASTIC_SCHEMA,
                thermal_schema=THERMAL_SCHEMA,
                constit_param_ids=[0],
            ).validate()
        # (2c) hardening arity inconsistent (missing a REQUIRED_PARAMS entry).
        bad_hard = _row_a()
        bad_hard["hardening"] = {k: v for k, v in _JC_A.items() if k != "A"}
        with pytest.raises(ValueError):
            FullConstitutiveParamPalette(
                sig,
                [bad_hard],
                hardening_carrier=JohnsonCook,
                elastic_schema=ELASTIC_SCHEMA,
                thermal_schema=THERMAL_SCHEMA,
                constit_param_ids=[0],
            ).validate()
        # (2d) hardening arity inconsistent (an unknown/stray hardening key).
        stray = _row_a()
        stray["hardening"] = {**_JC_A, "not_a_param": 1.0}
        with pytest.raises(ValueError):
            FullConstitutiveParamPalette(
                sig,
                [stray],
                hardening_carrier=JohnsonCook,
                elastic_schema=ELASTIC_SCHEMA,
                thermal_schema=THERMAL_SCHEMA,
                constit_param_ids=[0],
            ).validate()
        # (2e) out-of-range / non-integer constit_param_id.
        with pytest.raises(ValueError):
            FullConstitutiveParamPalette(
                sig,
                [_row_a()],
                hardening_carrier=JohnsonCook,
                elastic_schema=ELASTIC_SCHEMA,
                thermal_schema=THERMAL_SCHEMA,
                constit_param_ids=[1],
            ).validate()
        with pytest.raises(ValueError):
            FullConstitutiveParamPalette(
                sig,
                [_row_a()],
                hardening_carrier=JohnsonCook,
                elastic_schema=ELASTIC_SCHEMA,
                thermal_schema=THERMAL_SCHEMA,
                constit_param_ids=[0.5],
            ).validate()
        # (2f) empty palette.
        with pytest.raises(ValueError):
            FullConstitutiveParamPalette(
                sig,
                [],
                hardening_carrier=JohnsonCook,
                elastic_schema=ELASTIC_SCHEMA,
                thermal_schema=THERMAL_SCHEMA,
            ).validate()
        # (2g) a bare mapping as the signature (leakage-bypass) is rejected.
        with pytest.raises(TypeError):
            FullConstitutiveParamPalette(
                dict(base),
                [_row_a()],
                hardening_carrier=JohnsonCook,
                elastic_schema=ELASTIC_SCHEMA,
                thermal_schema=THERMAL_SCHEMA,
                constit_param_ids=[0],
            )
        # (2h) a block present without its schema (elastic block, no schema).
        with pytest.raises(ValueError):
            FullConstitutiveParamPalette(
                sig,
                [_row_a()],
                hardening_carrier=JohnsonCook,
                thermal_schema=THERMAL_SCHEMA,
                constit_param_ids=[0],
            ).validate()
        # (2i) orient_ids / constit_param_ids length mismatch is a wiring error.
        mism = OrientationPalette([e["R0"], e["R1"]], orient_ids=[0, 1, 0])
        with pytest.raises(ValueError):
            FullConstitutiveParamPalette(
                sig,
                [_row_a(), _row_b()],
                hardening_carrier=JohnsonCook,
                elastic_schema=ELASTIC_SCHEMA,
                thermal_schema=THERMAL_SCHEMA,
                constit_param_ids=[0, 1],
                orientation=mism,
            ).validate()

        # (3) branchless gather independent of row count: 2-row and 8-row palettes
        #     gather rows 0/1 to byte-identical criterion AND hardening (the IR
        #     does not depend on n_rows; no per-parameter runtime criterion branch).
        assert np.array_equal(e["out4"]["crit"][0], e["out8"]["crit"][0])  # row 0
        assert np.array_equal(e["out4"]["crit"][2], e["out8"]["crit"][1])  # row 1
        assert np.array_equal(e["out4"]["hard"][0], e["out8"]["hard"][0])
        assert np.array_equal(e["out4"]["hard"][2], e["out8"]["hard"][1])

    def test_single_row_palette_matches_directly_wired_scalar_path(self, env):
        e = env
        R0 = e["R0"]
        schema = e["schema"]
        exp_crit = _crit_expected(e["row_a"], schema)
        exp_el = _elastic_expected(e["row_a"])
        exp_th = _thermal_expected(e["row_a"])
        exp_hard = _jc_components(_JC_A, *_PROBE)  # scalar-instance oracle
        assert np.array_equal(e["out1"]["crit"][0], exp_crit)
        assert np.array_equal(e["out1"]["el"][0], exp_el)
        assert np.array_equal(e["out1"]["th"][0], exp_th)
        assert np.allclose(e["out1"]["hard"][0], exp_hard, rtol=1e-10, atol=0.0)
        assert np.allclose(e["out1"]["R"][0], R0, rtol=1e-10, atol=0.0)

    def test_f32_and_f64_upload_certification(self, env):
        e = env
        schema = e["schema"]

        host = {
            "crit": np.stack(
                [_crit_expected(e["row_a"], schema), _crit_expected(e["row_b"], schema)]
            ),
            "hard": np.stack(
                [
                    [_JC_A[n] for n in JohnsonCook.PARAM_NAMES],
                    [_JC_B[n] for n in JohnsonCook.PARAM_NAMES],
                ]
            ).astype(float),
            "el": np.stack([_elastic_expected(e["row_a"]), _elastic_expected(e["row_b"])]),
            "th": np.stack([_thermal_expected(e["row_a"]), _thermal_expected(e["row_b"])]),
            "R": np.stack([e["R0"], e["R1"]]),
        }

        # f64: byte-exact round-trip of every block.
        f64 = e["f64_readback"]
        worst_f64 = 0.0
        for blk in ("crit", "hard", "el", "th", "R"):
            got = np.asarray(f64[blk], dtype=float)
            np.testing.assert_array_equal(got, host[blk])
            denom = np.maximum(np.abs(host[blk]), 1e-30)
            worst_f64 = max(worst_f64, float(np.max(np.abs(got - host[blk]) / denom)))
        assert worst_f64 == 0.0

        # f32: single-precision truncation, certified at an f32 tolerance.
        f32 = e["f32_readback"]
        worst_f32 = 0.0
        for blk in ("crit", "hard", "el", "th", "R"):
            got = np.asarray(f32[blk], dtype=np.float32)
            assert got.dtype == np.float32
            ref32 = host[blk].astype(np.float32)
            # The uploaded f32 field equals the host row cast to float32 (the
            # only loss is the deterministic float64->float32 rounding).
            np.testing.assert_array_equal(got, ref32)
            denom = np.maximum(np.abs(host[blk]), 1e-30)
            rel = np.abs(got.astype(float) - host[blk]) / denom
            worst_f32 = max(worst_f32, float(np.max(rel)))
        # float32 has ~7 decimal digits: the worst relative truncation is < 1e-6.
        assert worst_f32 < 1e-6, f"f32 truncation exceeded band: {worst_f32:.3e}"
        # And f32 genuinely differs from f64 somewhere (truncation is real, not a
        # silent f64 upload mislabelled f32).
        assert worst_f32 > 0.0

    def test_resolve_hardening_and_row_accessors_bounds_checked(self, env):
        pal = env["pal4"]
        pal.validate()
        n = pal.n_rows
        assert n == 2

        # resolve_hardening: negative wrap and past-the-end both raise IndexError.
        with pytest.raises(IndexError):
            pal.resolve_hardening(-1)
        with pytest.raises(IndexError):
            pal.resolve_hardening(n)
        # In-range still returns the row-specific hardening vector.
        assert np.allclose(pal.resolve_hardening(1), [_JC_B[k] for k in JohnsonCook.PARAM_NAMES])

        # resolve and resolve_criterion share the same guard.
        for cpid in (-1, n):
            with pytest.raises(IndexError):
                pal.resolve(cpid)
            with pytest.raises(IndexError):
                pal.resolve_criterion(cpid)

    def test_f32_upload_rejects_overflow_and_underflow(self, env):
        sig32 = _signature(ti.f32)

        def _pal(row):
            return FullConstitutiveParamPalette(
                sig32,
                [row],
                hardening_carrier=JohnsonCook,
                elastic_schema=ELASTIC_SCHEMA,
                thermal_schema=THERMAL_SCHEMA,
                constit_param_ids=[0],
            )

        # Overflow: an elastic modulus that becomes +inf in float32 (not caught by
        # the criterion admissibility guard — this is a non-criterion block).
        over = _row_a()
        over["elastic"] = {**_EL_A, "E": 1e100}
        pal_over = _pal(over)
        pal_over.validate()  # host validation passes (1e100 is finite in float64)
        with pytest.raises(ValueError):
            pal_over.upload(ti.f32)

        # Underflow: a nonzero modulus that vanishes to 0.0 in float32.
        under_el = _row_a()
        under_el["elastic"] = {**_EL_A, "E": 1e-50}
        pal_under_el = _pal(under_el)
        pal_under_el.validate()
        with pytest.raises(ValueError):
            pal_under_el.upload(ti.f32)

        # Underflow in a hardening component (nonzero -> 0.0 in float32) rejected.
        under_hard = _row_a()
        under_hard["hardening"] = {**_JC_A, "C": 1e-50}
        pal_under_hard = _pal(under_hard)
        pal_under_hard.validate()
        with pytest.raises(ValueError):
            pal_under_hard.upload(ti.f32)

        # Nominal f32 upload still fine: the fixture-allocated f32 readback equals
        # the host rows narrowed to float32 (adapts the existing f32 assertion).
        f32 = env["f32_readback"]
        host_el = np.stack(
            [_elastic_expected(env["row_a"]), _elastic_expected(env["row_b"])]
        ).astype(np.float32)
        np.testing.assert_array_equal(np.asarray(f32["el"], dtype=np.float32), host_el)


class TestCriterionParameterPalette:
    def test_rows_round_trip_on_host_and_device_and_are_immutable(self, env):
        palette = env["crit_pal"]
        schema = env["schema"]
        palette.validate()
        assert palette.criterion_class == "yld2004_18p"
        assert palette.n_rows == 2

        exp_a = np.array([_crit_row_a()[n] for n in schema.param_names])
        exp_b = np.array([_crit_row_b()[n] for n in schema.param_names])
        assert not np.allclose(exp_a, exp_b)
        np.testing.assert_allclose(palette[0], exp_a, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(palette[1], exp_b, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(env["crit_out"][0], exp_a, rtol=1e-10, atol=0.0)
        np.testing.assert_allclose(env["crit_out"][1], exp_b, rtol=1e-10, atol=0.0)

        # Mutating the caller's source dict or a returned array never reaches the palette.
        src = _crit_row_a()
        p = ConstitutiveParamPalette(_crit_signature(), [src], constit_param_ids=[0])
        before = p.resolve(0).copy()
        src["p_c_xz"] = -999.0
        src["exponent"] = -1.0
        assert np.array_equal(p.resolve(0), before)
        got = p.resolve(0)
        got[:] = 0.0
        assert np.array_equal(p.resolve(0), before)

    def test_validate_rejects_malformed_palettes(self):
        sig = _crit_signature()
        bad_row = _crit_row_a()
        del bad_row["p_c_xz"]
        hill_row = {"F": 1.0, "G": 1.0, "H": 1.0, "L": 3.0, "M": 3.0, "N": 3.0}
        for rows, ids in (
            ([bad_row], [0]),  # missing a required parameter
            ([_crit_row_a()], [1]),  # out-of-range constit_param_id
            ([_crit_row_a()], [0.5]),  # non-integer constit_param_id
            ([], None),  # empty palette
            ([hill_row], [0]),  # row shape of another criterion class
        ):
            with pytest.raises(ValueError):
                ConstitutiveParamPalette(sig, rows, constit_param_ids=ids).validate()
        with pytest.raises(TypeError):
            ConstitutiveParamPalette(
                {
                    "strain_formulation": "small_strain",
                    "criterion_class": "yld2004_18p",
                    "hardening_class": "swift_voce",
                    "elastic_class": "isotropic",
                    "phase_field_mode": "none",
                    "eos_mode": "none",
                    "integration_algorithm": "closest_point",
                    "dtype": ti.f64,
                },
                [_crit_row_a()],
                constit_param_ids=[0],
            )

    def test_criterion_admissibility_enforced_at_validation(self):
        hill_sig = _crit_signature("hill48")
        for bad in (
            {"F": 1.0, "G": 1.0, "H": 1.0, "L": 1.0, "M": 1.0, "N": -2.0},
            {"F": 0.0, "G": 1.0, "H": 1.0, "L": 1.0, "M": 1.0, "N": 1.0},
        ):
            with pytest.raises(ValueError):
                ConstitutiveParamPalette(hill_sig, [bad], constit_param_ids=[0]).validate()
        good_hill = {"F": 0.6, "G": 0.7, "H": 0.8, "L": 1.5, "M": 1.4, "N": 1.3}
        ConstitutiveParamPalette(hill_sig, [good_hill], constit_param_ids=[0]).validate()

        sig = _crit_signature()
        for bad_exponent in (1.0, 0.5):
            bad_yld = _crit_row_a()
            bad_yld["exponent"] = bad_exponent
            with pytest.raises(ValueError):
                ConstitutiveParamPalette(sig, [bad_yld], constit_param_ids=[0]).validate()
        ConstitutiveParamPalette(sig, [_crit_row_a()], constit_param_ids=[0]).validate()

    def test_f32_criterion_upload_rejects_underflow_and_overflow(self):
        sig32 = _crit_signature(dtype=ti.f32)
        under = _crit_row_a()
        under["pp_c_yz"] = 1e-50  # finite and nonzero in f64, 0.0 in f32
        pal_u = ConstitutiveParamPalette(sig32, [under], constit_param_ids=[0])
        pal_u.validate()
        with pytest.raises(ValueError):
            pal_u.upload(ti.f32)

        over = _crit_row_a()
        over["p_c12"] = 1e100
        with pytest.raises(ValueError):
            ConstitutiveParamPalette(sig32, [over], constit_param_ids=[0]).upload(ti.f32)

    def test_yld_exponent_above_one_is_checked_in_the_selected_dtype(self):
        just_above_one = 1.00000001
        assert np.float32(just_above_one) == 1.0
        with pytest.raises(ValueError):
            ConstitutiveParamPalette(
                _crit_signature(dtype=ti.f32),
                [yld_source_row(just_above_one, _COEFFS_A)],
                constit_param_ids=[0],
            ).validate()
        ConstitutiveParamPalette(
            _crit_signature(dtype=ti.f64),
            [yld_source_row(just_above_one, _COEFFS_A)],
            constit_param_ids=[0],
        ).validate()
        for dtype in (ti.f64, ti.f32):
            with pytest.raises(ValueError):
                ConstitutiveParamPalette(
                    _crit_signature(dtype=dtype),
                    [yld_source_row(1.0, _COEFFS_A)],
                    constit_param_ids=[0],
                ).validate()
