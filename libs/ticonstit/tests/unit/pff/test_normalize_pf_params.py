"""``normalize_pf_params``: every phase-field parameterisation maps to the canonical
unified coefficient set, and invalid inputs fail loudly."""

import math

import numpy as np
import pytest

from ticonstit.PFF.normalize_pf_params import (
    SMEARED_COHESIVE_DEFAULT_BETA,
    SMEARED_COHESIVE_DEFAULT_BK_ETA,
    normalize_pf_params,
)
from ticonstit.PFF.UniPF_Frac import compute_c_alpha

CANONICAL_KEYS = frozenset(
    {"Gc", "ell", "kappa", "xi", "m", "a1", "a2", "a3", "eta_d", "c_alpha", "dev_degradation_beta"}
)


# ---------------------------------------------------------------------------
# canonical
# ---------------------------------------------------------------------------


def test_canonical_is_a_pass_through():
    raw = {
        "model": "canonical",
        "Gc": 2700.0,
        "ell": 0.01,
        "kappa": 1e-6,
        "xi": 1.0,
        "m": 2.0,
        "a1": 1.0,
        "a2": 0.0,
        "a3": 0.0,
        "eta_d": 0.0,
        "c_alpha": 0.0,
    }
    result = normalize_pf_params(raw)
    for key in raw.keys() - {"model"}:
        assert result[key] == raw[key], key


def test_missing_model_key_is_canonical_with_default_coefficients():
    result = normalize_pf_params({"Gc": 100, "ell": 0.5})
    assert result == {
        "Gc": 100.0,
        "ell": 0.5,
        "kappa": 1e-6,
        "xi": 1.0,
        "m": 2.0,
        "a1": 1.0,
        "a2": 0.0,
        "a3": 0.0,
        "eta_d": 0.0,
        "c_alpha": 0.0,
        "dev_degradation_beta": 1.0,
    }
    assert all(isinstance(v, float) for v in result.values())


@pytest.mark.parametrize(("raw", "missing"), [({"ell": 0.01}, "Gc"), ({"Gc": 100.0}, "ell")])
def test_canonical_requires_gc_and_ell(raw, missing):
    with pytest.raises(ValueError, match=f"requires '{missing}'"):
        normalize_pf_params(raw)


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown PF parameter model"):
        normalize_pf_params({"model": "miehe_at1_plus_plus"})


def test_at2_miehe_normalizes_to_exact_unified_coefficients():
    params = normalize_pf_params(
        {"model": "at2_miehe", "Gc": 2.7, "ell": 0.4, "kappa": 1e-7, "eta_d": 0.03}
    )
    assert params == {
        "Gc": 2.7,
        "ell": 0.4,
        "kappa": 1e-7,
        "xi": 0.0,
        "m": 2.0,
        "a1": 2.0,
        "a2": -0.5,
        "a3": 0.0,
        "eta_d": 0.03,
        "c_alpha": 2.0,
        "dev_degradation_beta": 1.0,
    }


@pytest.mark.parametrize(
    ("raw", "kwargs"),
    [
        ({"Gc": 100.0, "ell": 0.01}, {}),
        ({"model": "zhang_spall_pfczm", "Gf": 2.7e3, "ft": 1e9, "b": 5e-4}, {"elastic_K": 100e9}),
        ({"model": "wu_pfczm", "Gc": 100.0, "ell": 0.01, "ft": 3.0e6}, {"elastic_E": 30.0e9}),
    ],
    ids=["canonical", "zhang_spall", "wu_pfczm"],
)
def test_every_normalizer_emits_exactly_the_canonical_keys(raw, kwargs):
    assert set(normalize_pf_params(raw, **kwargs)) == CANONICAL_KEYS


@pytest.mark.parametrize("xi, expected", [(1.0, 8.0 / 3.0), (2.0, math.pi)])
def test_c_alpha_host_quadrature(xi, expected):
    assert compute_c_alpha(xi) == pytest.approx(expected, rel=1e-5)


# ---------------------------------------------------------------------------
# wu_pfczm
# ---------------------------------------------------------------------------

WU_E = 30.0e9
WU = {"model": "wu_pfczm", "Gc": 100.0, "ell": 0.01, "ft": 3.0e6}


def test_wu_strength_calibration_a1():
    result = normalize_pf_params(dict(WU), elastic_E=WU_E)
    assert result["a1"] == pytest.approx(4.0 * WU_E * 100.0 / (math.pi * 0.01 * 3.0e6**2))
    assert result["xi"] == 2.0
    assert result["c_alpha"] == pytest.approx(math.pi)


@pytest.mark.parametrize(
    ("softening", "m", "a2", "a3"),
    [
        ("linear", 2.0, -0.5, 0.0),
        ("exponential", 2.5, 2.0 ** (5.0 / 3.0) - 3.0, 0.0),
        ("cornelissen", 2.0, 1.3868, 0.6567),
    ],
)
def test_wu_softening_coefficients(softening, m, a2, a3):
    result = normalize_pf_params({**WU, "softening": softening}, elastic_E=WU_E)
    assert (result["m"], result["a2"], result["a3"]) == pytest.approx((m, a2, a3))


@pytest.mark.parametrize(
    ("overrides", "kwargs", "match"),
    [
        ({"Gc": None}, {"elastic_E": WU_E}, "Gc"),
        ({"ft": None}, {"elastic_E": WU_E}, "ft"),
        ({}, {}, "elastic_E"),
        ({"xi": 1.0}, {"elastic_E": WU_E}, "xi=2"),
        ({"softening": "bilinear"}, {"elastic_E": WU_E}, "softening must be one of"),
    ],
    ids=["missing_Gc", "missing_ft", "missing_E", "xi_not_two", "unknown_softening"],
)
def test_wu_rejects_invalid_input(overrides, kwargs, match):
    raw = {**WU, **overrides}
    raw = {k: v for k, v in raw.items() if v is not None}
    with pytest.raises(ValueError, match=match):
        normalize_pf_params(raw, **kwargs)


# ---------------------------------------------------------------------------
# zhang_spall_pfczm
# ---------------------------------------------------------------------------

ZH_GF = 2.7e3
ZH_FT = 1.0e9
ZH_B = 5.0e-4
ZH_K = 124.0e9 / (3.0 * (1.0 - 2.0 * 0.34))
ZHANG = {"model": "zhang_spall_pfczm", "Gf": ZH_GF, "ft": ZH_FT, "b": ZH_B}


def _a_t(K):
    """``a_t = 4 l_ch / (pi b)`` with ``l_ch = K Gf / ft^2`` (Zhang 2023 Eq. 17, Wu 2017 Eq. 3.19a)."""
    return 4.0 * (K * ZH_GF / ZH_FT**2) / (math.pi * ZH_B)


def test_zhang_maps_to_the_canonical_coefficients():
    result = normalize_pf_params(dict(ZHANG), elastic_K=ZH_K)
    assert np.isclose(result["a1"], _a_t(ZH_K), rtol=1e-10)
    assert (result["m"], result["a2"], result["a3"], result["xi"]) == (2.5, 0.1748, 0.0, 2.0)
    assert np.isclose(result["c_alpha"], math.pi, rtol=1e-12)
    assert result["Gc"] == ZH_GF
    assert result["ell"] == ZH_B


@pytest.mark.parametrize(("key", "value"), [("kappa", 1e-4), ("eta_d", 1e-3)])
def test_zhang_honours_kappa_and_eta_overrides(key, value):
    assert normalize_pf_params({**ZHANG, key: value}, elastic_K=ZH_K)[key] == value


def test_zhang_prefers_the_eos_tangent_when_both_are_available():
    result = normalize_pf_params(dict(ZHANG), elastic_K=ZH_K, eos_Kvol=200.0e9)
    assert np.isclose(result["a1"], _a_t(200.0e9), rtol=1e-10)


def test_zhang_elastic_bulk_choice_overrides_an_available_eos(caplog):
    with caplog.at_level("WARNING"):
        result = normalize_pf_params(
            {**ZHANG, "volumetric_tangent": "elastic_bulk"}, elastic_K=ZH_K, eos_Kvol=200.0e9
        )
    assert np.isclose(result["a1"], _a_t(ZH_K), rtol=1e-10)
    assert "EOS volumetric tangent is available" in caplog.text
    assert "using the elastic bulk modulus" in caplog.text


def test_zhang_eos_choice_falls_back_to_elastic_with_a_warning(caplog):
    with caplog.at_level("WARNING"):
        result = normalize_pf_params({**ZHANG, "volumetric_tangent": "eos"}, elastic_K=ZH_K)
    assert np.isclose(result["a1"], _a_t(ZH_K), rtol=1e-10)
    assert "volumetric_tangent='eos' was requested" in caplog.text
    assert "falling back to elastic bulk modulus" in caplog.text


@pytest.mark.parametrize(
    ("overrides", "kwargs", "match"),
    [
        ({"volumetric_tangent": "eos"}, {}, "requested volumetric_tangent='eos'"),
        (
            {"volumetric_tangent": "elastic_bulk"},
            {"eos_Kvol": 200.0e9},
            "requested volumetric_tangent='elastic_bulk'",
        ),
        (
            {"volumetric_tangent": "secant"},
            {"elastic_K": ZH_K},
            "volumetric_tangent must be one of",
        ),
        ({}, {}, "volumetric tangent source"),
        ({"Gf": None}, {"elastic_K": 100e9}, "Gf"),
        ({"ft": None}, {"elastic_K": 100e9}, "ft"),
        ({"b": None}, {"elastic_K": 100e9}, "b"),
    ],
    ids=[
        "eos_without_any_source",
        "elastic_without_elastic_K",
        "unknown_tangent",
        "no_tangent_source",
        "missing_Gf",
        "missing_ft",
        "missing_b",
    ],
)
def test_zhang_rejects_invalid_input(overrides, kwargs, match):
    raw = {k: v for k, v in {**ZHANG, **overrides}.items() if v is not None}
    with pytest.raises(ValueError, match=match):
        normalize_pf_params(raw, **kwargs)


# ---------------------------------------------------------------------------
# smeared_cohesive
# ---------------------------------------------------------------------------

SC = {"model": "smeared_cohesive", "Gc": 0.019, "ell": 0.065, "sigma_n": 299.81, "kappa": 1e-4}
SC_E = 410000.0


def test_smeared_cohesive_neutral_defaults_mirror_mode_i():
    block = normalize_pf_params(dict(SC), elastic_E=SC_E)["smeared_cohesive"]
    assert block["sigma_s"] == block["sigma_n"] == 299.81
    assert block["G_IIc"] == block["G_Ic"] == 0.019
    assert block["bk_eta"] == SMEARED_COHESIVE_DEFAULT_BK_ETA == 1.0
    assert block["beta"] == SMEARED_COHESIVE_DEFAULT_BETA == 100.0
    assert block["kappa_Gamma"] == 1e-4 / 100.0
    assert block["E_ref"] == SC_E


def test_smeared_cohesive_stamp_is_exactly_wu_at_ft_equals_sigma_n():
    out = normalize_pf_params(dict(SC), elastic_E=SC_E)
    assert out["xi"] == 2.0
    assert out["c_alpha"] == math.pi
    assert (out["m"], out["a2"], out["a3"]) == (2.0, -0.5, 0.0)
    expected = 4.0 * SC_E * 0.019 / (math.pi * 0.065 * 299.81**2)
    assert out["a1"] == pytest.approx(expected, rel=1e-14)
    wu = normalize_pf_params(
        {"model": "wu_pfczm", "Gc": 0.019, "ell": 0.065, "ft": 299.81, "kappa": 1e-4},
        elastic_E=SC_E,
    )
    for key in ("Gc", "ell", "kappa", "xi", "m", "a1", "a2", "a3", "eta_d", "c_alpha"):
        assert out[key] == wu[key]


def test_smeared_cohesive_knobs_are_threaded():
    out = normalize_pf_params(
        {**SC, "sigma_s": 450.0, "G_IIc": 0.076, "bk_eta": 1.45, "beta": 200.0}, elastic_E=SC_E
    )
    block = out["smeared_cohesive"]
    assert (block["sigma_s"], block["G_IIc"], block["bk_eta"], block["beta"]) == (
        450.0,
        0.076,
        1.45,
        200.0,
    )
    assert block["kappa_Gamma"] == 1e-4 / 200.0
    # beta is a per-boxel penalty knob, not part of the reference stamp.
    assert out["a1"] == normalize_pf_params(dict(SC), elastic_E=SC_E)["a1"]


def test_smeared_cohesive_output_is_the_canonical_set_plus_the_interface_block():
    out = normalize_pf_params(dict(SC), elastic_E=SC_E)
    assert set(out) == CANONICAL_KEYS | {"smeared_cohesive"}
    assert all(isinstance(out[key], float) for key in CANONICAL_KEYS)
    assert set(out["smeared_cohesive"]) == {
        "sigma_n",
        "sigma_s",
        "G_Ic",
        "G_IIc",
        "bk_eta",
        "beta",
        "kappa_Gamma",
        "E_ref",
    }
    assert all(isinstance(v, float) for v in out["smeared_cohesive"].values())


@pytest.mark.parametrize("missing", ["Gc", "ell", "sigma_n"])
def test_smeared_cohesive_required_keys(missing):
    raw = {k: v for k, v in SC.items() if k != missing}
    with pytest.raises(ValueError, match=missing):
        normalize_pf_params(raw, elastic_E=SC_E)


def test_smeared_cohesive_requires_reference_modulus():
    with pytest.raises(ValueError, match="elastic_E"):
        normalize_pf_params(dict(SC))


@pytest.mark.parametrize("key", ["sigma_n", "sigma_s", "G_IIc", "bk_eta", "beta"])
@pytest.mark.parametrize("bad", [0.0, float("nan")])
def test_smeared_cohesive_rejects_non_positive_knobs(key, bad):
    with pytest.raises(ValueError, match=key):
        normalize_pf_params({**SC, key: bad}, elastic_E=SC_E)


def test_smeared_cohesive_is_the_bilinear_envelope_only():
    with pytest.raises(ValueError, match=r"xi=2\.0"):
        normalize_pf_params({**SC, "xi": 1.0}, elastic_E=SC_E)
    with pytest.raises(ValueError, match="softening='linear'"):
        normalize_pf_params({**SC, "softening": "cornelissen"}, elastic_E=SC_E)
    with pytest.raises(ValueError, match="kappa"):
        normalize_pf_params({**SC, "kappa": 1.0}, elastic_E=SC_E)
