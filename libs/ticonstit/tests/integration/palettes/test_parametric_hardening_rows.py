"""Hand-authored hardening carriers evaluated from immutable, validated parameter rows."""

import gc

import numpy as np
import pytest
import taichi as ti


@pytest.fixture(scope="module")
def carriers():
    """Initialize Taichi and expose the four migrated hand-authored carriers."""
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.Stress_models.PlasticityModels import (
        ImmutableParamRow,
        JohnsonCook,
        PowerLawModel,
        PowerLawSimp,
        VoceHardeningModel,
    )

    yield {
        "JohnsonCook": JohnsonCook,
        "PowerLawModel": PowerLawModel,
        "PowerLawSimp": PowerLawSimp,
        "VoceHardeningModel": VoceHardeningModel,
        "ImmutableParamRow": ImmutableParamRow,
    }
    gc.collect()
    ti.reset()


# --- canonical + perturbed parameter mappings per carrier --------------------
# Each entry: (default_mapping, perturbed_mapping). The perturbed mapping differs
# in EVERY numerically-active field so the row-specific response is unambiguous.
_CARRIER_PARAMS = {
    "JohnsonCook": (
        {
            "A": 90e6,
            "B": 292e6,
            "n": 0.31,
            "C": 0.025,
            "edot0": 1.0,
            "m": 1.09,
            "T_ref": 298.0,
            "T_melt": 1356.0,
        },
        {
            "A": 150e6,
            "B": 100e6,
            "n": 0.2,
            "C": 0.05,
            "edot0": 2.0,
            "m": 1.0,
            "T_ref": 300.0,
            "T_melt": 1400.0,
        },
    ),
    "PowerLawModel": (
        {
            "sigma0": 100e6,
            "eps0": 0.01,
            "n": 0.2,
            "edot0": 1.0,
            "m": 0.1,
            "k": 1.0,
            "T_melt": 1500.0,
        },
        {
            "sigma0": 250e6,
            "eps0": 0.02,
            "n": 0.15,
            "edot0": 5.0,
            "m": 0.05,
            "k": 2.0,
            "T_melt": 1200.0,
        },
    ),
    "PowerLawSimp": (
        {"sigma0": 200e6, "K": 500e6, "n": 0.3},
        {"sigma0": 350e6, "K": 250e6, "n": 0.25, "p0": 5e-4},
    ),
    "VoceHardeningModel": (
        {
            "sigma0": 150e6,
            "Q_inf": 100e6,
            "b": 10.0,
            "edot0": 1.0,
            "m": 0.05,
            "alpha": 0.001,
            "T_ref": 298.0,
        },
        {
            "sigma0": 220e6,
            "Q_inf": 60e6,
            "b": 25.0,
            "edot0": 3.0,
            "m": 0.02,
            "alpha": 0.002,
            "T_ref": 300.0,
        },
    ),
}

_CARRIER_NAMES = list(_CARRIER_PARAMS.keys())

# A physical probe sweep (peeq, edot, T, yield_scale). Covers a virgin point,
# interior hardening states, an off-reference rate, elevated temperature, and a
# non-unit yield_scale (applied once, per the return-map convention).
_PROBES = [
    (0.0, 1.0, 298.0, 1.0),
    (0.05, 1.0, 298.0, 1.0),
    (0.2, 10.0, 500.0, 1.0),
    (0.5, 0.1, 350.0, 0.8),
    (1.0, 100.0, 800.0, 1.25),
]


# --- in-kernel drivers (ti.template() param rows) ----------------------------
@ti.kernel
def _two_row_eval(
    model: ti.template(),
    p1: ti.template(),
    p2: ti.template(),
    peeq: ti.f64,
    edot: ti.f64,
    T: ti.f64,
    ys: ti.f64,
    out: ti.template(),
):
    R1, r1, t1, dR1, dr1, dt1 = model.eval_components_params(peeq, edot, T, ys, p1)
    R2, r2, t2, dR2, dr2, dt2 = model.eval_components_params(peeq, edot, T, ys, p2)
    out[0] = R1
    out[1] = r1
    out[2] = t1
    out[3] = dR1
    out[4] = dr1
    out[5] = dt1
    out[6] = R2
    out[7] = r2
    out[8] = t2
    out[9] = dR2
    out[10] = dr2
    out[11] = dt2


@ti.kernel
def _default_vs_params(
    model: ti.template(),
    peeq: ti.f64,
    edot: ti.f64,
    T: ti.f64,
    ys: ti.f64,
    out: ti.template(),
):
    a0, b0, c0, d0, e0, f0 = model.eval_components(peeq, edot, T, ys)
    a1, b1, c1, d1, e1, f1 = model.eval_components_params(peeq, edot, T, ys, model.default_params)
    out[0] = a0
    out[1] = b0
    out[2] = c0
    out[3] = d0
    out[4] = e0
    out[5] = f0
    out[6] = a1
    out[7] = b1
    out[8] = c1
    out[9] = d1
    out[10] = e1
    out[11] = f1


@ti.kernel
def _fd_dR_params(
    model: ti.template(),
    params: ti.template(),
    peeq: ti.f64,
    edot: ti.f64,
    T: ti.f64,
    ys: ti.f64,
    h: ti.f64,
    out: ti.template(),
):
    # analytic dR from the parametric surface
    _R, _r, _t, dR, _dr, _dt = model.eval_components_params(peeq, edot, T, ys, params)
    # central difference of R about peeq (edot, T, ys fixed)
    Rp, _rp, _tp, _dRp, _drp, _dtp = model.eval_components_params(peeq + h, edot, T, ys, params)
    Rm, _rm, _tm, _dRm, _drm, _dtm = model.eval_components_params(peeq - h, edot, T, ys, params)
    out[0] = dR
    out[1] = (Rp - Rm) / (2.0 * h)


# --- host-side numpy oracle for the instance-scalar contract -------------------
def _numpy_components(name, p, peeq, edot, T, ys):
    """Independent numpy reproduction of the carrier's (R, rate, thermal, dR)."""
    if name == "JohnsonCook":
        peeq_safe = max(peeq, 0.0) + 1e-12  # shifted base B (p + P0)^n, P0 = 1e-12
        R = ys * (p["A"] + p["B"] * peeq_safe ** p["n"])
        dR = ys * (p["B"] * p["n"] * peeq_safe ** p["n"] / peeq_safe)
        rate = 1.0 + p["C"] * np.log1p(max(edot, 0.0) / p["edot0"])
        denom = p["T_melt"] - p["T_ref"] + 1e-30
        theta = (T - p["T_ref"]) / denom
        theta_c = max(0.0, min(theta, 1.0))
        thermal = 1.0 - theta_c ** p["m"]
        return R, rate, thermal, dR
    if name == "PowerLawModel":
        base = 1.0 + peeq / p["eps0"]
        R = ys * (p["sigma0"] * base ** p["n"])
        dR = ys * (p["sigma0"] * p["n"] * base ** (p["n"] - 1.0) / p["eps0"])
        rate = (1.0 + max(edot, 0.0) / p["edot0"]) ** p["m"]
        if p["k"] == 0.0:
            thermal = 1.0
        else:
            tr_c = max(0.0, min(T / (p["T_melt"] + 1e-30), 1.0))
            thermal = 1.0 - tr_c ** p["k"]
        return R, rate, thermal, dR
    if name == "PowerLawSimp":
        p0 = p.get("p0", 1e-4)
        R = ys * (p["sigma0"] + p["K"] * ((peeq + p0) ** p["n"] - p0 ** p["n"]))
        dR = ys * (p["K"] * p["n"] * (peeq + p0) ** (p["n"] - 1.0))
        return R, 1.0, 1.0, dR
    if name == "VoceHardeningModel":
        R = ys * (p["sigma0"] + p["Q_inf"] * (1.0 - np.exp(-p["b"] * peeq)))
        dR = ys * (p["Q_inf"] * p["b"] * np.exp(-p["b"] * peeq))
        rate = (1.0 + max(edot, 0.0) / p["edot0"]) ** p["m"]
        thermal = np.exp(-p["alpha"] * (T - p["T_ref"]))
        return R, rate, thermal, dR
    raise KeyError(name)


class TestParametricHardeningRows:
    @pytest.mark.parametrize("name", _CARRIER_NAMES)
    def test_eval_components_params_row_and_delegation(self, carriers, name):
        ctor = carriers[name]
        default_map, pert_map = _CARRIER_PARAMS[name]
        row1 = ctor.make_params(default_map)
        row2 = ctor.make_params(pert_map)
        model = ctor(default_map)

        p1 = row1.as_vector()
        p2 = row2.as_vector()
        r1_before = list(row1.values)
        r2_before = list(row2.values)

        peeq, edot, T, ys = 0.2, 10.0, 500.0, 1.0
        out = ti.field(ti.f64, shape=12)
        _two_row_eval(model, p1, p2, peeq, edot, T, ys, out)
        v = out.to_numpy()

        # Each row reproduces its OWN numpy oracle (R, rate, thermal, dR).
        R1o, rate1o, th1o, dR1o = _numpy_components(name, default_map, peeq, edot, T, ys)
        R2o, rate2o, th2o, dR2o = _numpy_components(name, pert_map, peeq, edot, T, ys)
        np.testing.assert_allclose(v[0], R1o, rtol=1e-10)
        np.testing.assert_allclose(v[1], rate1o, rtol=1e-10)
        np.testing.assert_allclose(v[2], th1o, rtol=1e-10)
        np.testing.assert_allclose(v[3], dR1o, rtol=1e-10)
        np.testing.assert_allclose(v[6], R2o, rtol=1e-10)
        np.testing.assert_allclose(v[7], rate2o, rtol=1e-10)
        np.testing.assert_allclose(v[8], th2o, rtol=1e-10)
        np.testing.assert_allclose(v[9], dR2o, rtol=1e-10)

        # Row 2 is genuinely row-specific (not row 1's response): R differs.
        assert v[0] != v[6], f"{name}: two distinct rows collapsed to one R"

        # Rows unchanged by evaluation (immutable, pass-by-value into the kernel).
        assert list(row1.values) == r1_before
        assert list(row2.values) == r2_before

    @pytest.mark.parametrize("name", _CARRIER_NAMES)
    def test_default_params_delegation_matches_instance_scalar(self, carriers, name):
        ctor = carriers[name]
        default_map, _ = _CARRIER_PARAMS[name]
        model = ctor(default_map)
        out = ti.field(ti.f64, shape=12)

        for peeq, edot, T, ys in _PROBES:
            _default_vs_params(model, peeq, edot, T, ys, out)
            w = out.to_numpy()
            legacy = w[:6]
            parametric = w[6:]
            # Delegation is exact (same call under the hood) — assert byte-equal.
            np.testing.assert_array_equal(
                legacy,
                parametric,
                err_msg=f"{name}: delegation drifted at {(peeq, edot, T, ys)}",
            )
            # And both match the independent numpy oracle (R, rate, thermal, dR).
            Ro, rateo, tho, dRo = _numpy_components(name, default_map, peeq, edot, T, ys)
            np.testing.assert_allclose(legacy[0], Ro, rtol=1e-10)
            np.testing.assert_allclose(legacy[1], rateo, rtol=1e-10)
            np.testing.assert_allclose(legacy[2], tho, rtol=1e-10)
            np.testing.assert_allclose(legacy[3], dRo, rtol=1e-10)

    @pytest.mark.parametrize("name", _CARRIER_NAMES)
    def test_validated_derivative_and_incompatible_rows_rejected(self, carriers, name):
        ctor = carriers[name]
        ImmutableParamRow = carriers["ImmutableParamRow"]
        default_map, _ = _CARRIER_PARAMS[name]
        model = ctor(default_map)
        params = model.default_params

        # (a) FD-consistency of dR about peeq, at an interior state (not the p=0
        # cusp of the power-law carriers).
        out = ti.field(ti.f64, shape=2)
        peeq, edot, T, ys, h = 0.15, 1.0, 298.0, 1.0, 1e-7
        _fd_dR_params(model, params, peeq, edot, T, ys, h, out)
        analytic, fd = out.to_numpy()
        assert np.isfinite(analytic) and np.isfinite(fd)
        rel = abs(analytic - fd) / max(abs(analytic), 1e-6)
        assert rel < 1e-5, (
            f"{name}: dR not FD-consistent (analytic={analytic:.6e}, fd={fd:.6e}, rel={rel:.3e})"
        )

        # Wrong-derivative detector: a sign-flipped analytic dR fails the SAME
        # tolerance the real dR passes (proves the check is discriminating).
        sign_flipped = -analytic
        rel_bad = abs(sign_flipped - fd) / max(abs(sign_flipped), 1e-6)
        assert rel_bad > 1e-5, (
            f"{name}: FD check cannot distinguish a sign-flipped dR (rel_bad={rel_bad:.3e})"
        )

        # (b1) wrong arity — an unknown key is rejected.
        bad = dict(default_map)
        bad["definitely_not_a_param"] = 1.0
        with pytest.raises(ValueError):
            ctor.make_params(bad)

        # (b2) missing a REQUIRED_PARAMS entry is rejected.
        required = list(ctor.REQUIRED_PARAMS)
        dropped = dict(default_map)
        dropped.pop(required[0], None)
        with pytest.raises(ValueError):
            ctor.make_params(dropped)

        # (b3) a constructed row rejects mutation (immutable).
        row = ctor.make_params(default_map)
        with pytest.raises(TypeError):
            row["sigma0" if "sigma0" in ctor.PARAM_NAMES else ctor.PARAM_NAMES[0]] = 0.0
        with pytest.raises(TypeError):
            row.some_new_attr = 5.0

        # Parameter indices follow PARAM_NAMES.
        for i, pname in enumerate(ctor.PARAM_NAMES):
            assert row.index(pname) == i
        assert isinstance(row, ImmutableParamRow)

    def test_johnsoncook_rejects_nonfinite_bool_and_domain(self, carriers):
        JC = carriers["JohnsonCook"]
        base, _ = _CARRIER_PARAMS["JohnsonCook"]

        # A = NaN -> NaN yield stress + tangent at device eval. Rejected.
        with pytest.raises((ValueError, TypeError)):
            JC.make_params({**base, "A": float("nan")})

        # A = +inf is likewise non-finite. Rejected.
        with pytest.raises((ValueError, TypeError)):
            JC.make_params({**base, "A": float("inf")})

        # edot0 = 0 -> the rate normalization divides by edot0. Rejected.
        with pytest.raises(ValueError):
            JC.make_params({**base, "edot0": 0.0})

        # edot0 < 0 is likewise out of domain.
        with pytest.raises(ValueError):
            JC.make_params({**base, "edot0": -1.0})

        # Degenerate temperature interval T_melt <= T_ref -> thermal denom ~0.
        with pytest.raises(ValueError):
            JC.make_params({**base, "T_melt": base["T_ref"]})
        with pytest.raises(ValueError):
            JC.make_params({**base, "T_melt": base["T_ref"] - 100.0})

        # A Python bool must not be silently coerced to 1.0/0.0.
        with pytest.raises((TypeError, ValueError)):
            JC.make_params({**base, "C": True})

    def test_other_carriers_reject_domain_violations(self, carriers):
        PLM = carriers["PowerLawModel"]
        PLS = carriers["PowerLawSimp"]
        Voce = carriers["VoceHardeningModel"]
        plm_base, _ = _CARRIER_PARAMS["PowerLawModel"]
        pls_base, _ = _CARRIER_PARAMS["PowerLawSimp"]
        voce_base, _ = _CARRIER_PARAMS["VoceHardeningModel"]

        # PowerLawModel: each divisor must be strictly positive.
        with pytest.raises(ValueError):
            PLM.make_params({**plm_base, "eps0": 0.0})
        with pytest.raises(ValueError):
            PLM.make_params({**plm_base, "edot0": 0.0})
        with pytest.raises(ValueError):
            PLM.make_params({**plm_base, "T_melt": 0.0})
        with pytest.raises((ValueError, TypeError)):
            PLM.make_params({**plm_base, "sigma0": float("nan")})

        # PowerLawSimp: the shift p0 must be strictly positive (base > 0).
        with pytest.raises(ValueError):
            PLS.make_params({**pls_base, "p0": 0.0})
        with pytest.raises(ValueError):
            PLS.make_params({**pls_base, "p0": -1e-4})
        with pytest.raises((TypeError, ValueError)):
            PLS.make_params({**pls_base, "K": True})

        # VoceHardeningModel: reference strain rate must be strictly positive.
        with pytest.raises(ValueError):
            Voce.make_params({**voce_base, "edot0": 0.0})
        with pytest.raises((ValueError, TypeError)):
            Voce.make_params({**voce_base, "b": float("inf")})

        # And each still accepts its fully-valid default mapping.
        assert PLM.make_params(plm_base).values
        assert PLS.make_params(pls_base).values
        assert Voce.make_params(voce_base).values

    def test_powerlaw_thermally_disabled_row_accepted(self, carriers):
        PLM = carriers["PowerLawModel"]
        plm_base, _ = _CARRIER_PARAMS["PowerLawModel"]

        # (a) k=0, T_melt=0: thermal branch disabled -> row accepted + constructs.
        disabled = {**plm_base, "k": 0.0, "T_melt": 0.0}
        row = PLM.make_params(disabled)  # must NOT raise
        assert row["k"] == 0.0 and row["T_melt"] == 0.0
        model = PLM(disabled)  # full instance construction must succeed
        assert model.k == 0.0

        # A k=0 row also tolerates a negative T_melt (never used when k==0).
        PLM.make_params({**plm_base, "k": 0.0, "T_melt": -5.0})

        # (b) k!=0 keeps T_melt strictly positive (it normalizes the thermal ratio).
        with pytest.raises(ValueError):
            PLM.make_params({**plm_base, "k": 1.0, "T_melt": 0.0})
        with pytest.raises(ValueError):
            PLM.make_params({**plm_base, "k": 2.0, "T_melt": -100.0})

        # (c) the shipping default row is unaffected.
        assert PLM.make_params(plm_base).values

    def test_carriers_reject_negative_exponents_and_coefficients(self, carriers):
        PLM = carriers["PowerLawModel"]
        JC = carriers["JohnsonCook"]
        PLS = carriers["PowerLawSimp"]
        Voce = carriers["VoceHardeningModel"]
        plm_base, _ = _CARRIER_PARAMS["PowerLawModel"]
        jc_base, _ = _CARRIER_PARAMS["JohnsonCook"]
        pls_base, _ = _CARRIER_PARAMS["PowerLawSimp"]
        voce_base, _ = _CARRIER_PARAMS["VoceHardeningModel"]

        # PowerLawModel: the critical pow(0, -1) inf driver plus the other exponents.
        with pytest.raises(ValueError):
            PLM.make_params({**plm_base, "k": -1.0})
        with pytest.raises(ValueError):
            PLM.make_params({**plm_base, "n": -1.0})
        with pytest.raises(ValueError):
            PLM.make_params({**plm_base, "m": -0.5})

        # JohnsonCook: B, n, C, m must all be nonnegative (tifem Field(ge=0)).
        with pytest.raises(ValueError):
            JC.make_params({**jc_base, "B": -1.0})
        with pytest.raises(ValueError):
            JC.make_params({**jc_base, "n": -1.0})
        with pytest.raises(ValueError):
            JC.make_params({**jc_base, "C": -0.01})
        with pytest.raises(ValueError):
            JC.make_params({**jc_base, "m": -1.0})

        # PowerLawSimp: the hardening exponent n must be nonnegative.
        with pytest.raises(ValueError):
            PLS.make_params({**pls_base, "n": -0.3})

        # VoceHardeningModel: b, m, alpha must all be nonnegative.
        with pytest.raises(ValueError):
            Voce.make_params({**voce_base, "b": -1.0})
        with pytest.raises(ValueError):
            Voce.make_params({**voce_base, "m": -0.05})
        with pytest.raises(ValueError):
            Voce.make_params({**voce_base, "alpha": -0.001})

        # Every shipping default row still constructs (ge-semantics; zero allowed).
        assert PLM.make_params(plm_base).values
        assert JC.make_params(jc_base).values
        assert PLS.make_params(pls_base).values
        assert Voce.make_params(voce_base).values
        # Zero-valued nonnegative coefficients are permitted (ge, not gt).
        assert JC.make_params({**jc_base, "B": 0.0, "C": 0.0}).values
        assert Voce.make_params({**voce_base, "alpha": 0.0, "m": 0.0}).values

    def test_standalone_get_R_and_get_dR_match_oracle(self, carriers):
        @ti.kernel
        def _getR(model: ti.template(), peeq: ti.f64, ys: ti.f64) -> ti.f64:
            return model.get_R(peeq, ys)

        @ti.kernel
        def _getdR(model: ti.template(), peeq: ti.f64, ys: ti.f64) -> ti.f64:
            return model.get_dR(peeq, ys)

        for name in _CARRIER_NAMES:
            default_map, _ = _CARRIER_PARAMS[name]
            model = carriers[name](default_map)
            for peeq, edot, T, ys in _PROBES:
                Ro, _rate, _th, dRo = _numpy_components(name, default_map, peeq, edot, T, ys)
                assert _getR(model, peeq, ys) == pytest.approx(Ro, rel=1e-12)
                assert _getdR(model, peeq, ys) == pytest.approx(dRo, rel=1e-12)


@pytest.mark.parametrize("m", [0.0, -1.0])
def test_johnson_cook_row_refuses_non_positive_thermal_exponent(m):
    """The thermal factor 1 - T*^m is zero for m = 0, so the row is refused."""
    from ticonstit.Stress_models import JohnsonCook

    good = {
        "A": 3.5e8,
        "B": 5.0e8,
        "n": 0.4,
        "C": 0.01,
        "edot0": 1.0,
        "m": 1.0,
        "T_ref": 300.0,
        "T_melt": 1800.0,
    }
    assert JohnsonCook.make_params(good)["m"] == 1.0
    with pytest.raises(ValueError, match="m > 0"):
        JohnsonCook.make_params({**good, "m": m})
