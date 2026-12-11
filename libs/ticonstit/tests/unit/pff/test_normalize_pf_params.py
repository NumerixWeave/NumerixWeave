"""``normalize_pf_params``: every phase-field parameterisation maps to the canonical
unified coefficient set, and invalid inputs fail loudly."""

import math

import numpy as np
import pytest

from ticonstit.PFF.normalize_pf_params import (
    CANONICAL_REQUIRED_COEFFICIENTS,
    PF_PRESET_LAWS,
    QUADRATIC_DEGRADATION,
    SMEARED_COHESIVE_DEFAULT_BETA,
    SMEARED_COHESIVE_DEFAULT_BK_ETA,
    homogeneous_path_jump,
    normalize_pf_params,
    onset_convexity_a1_min,
    pf_onset_convexity,
    pfczm_law_coefficients,
    pfczm_length_scale,
    pfczm_onset_convexity_a1_min,
    pfczm_resolution_message,
)
from ticonstit.PFF.UniPF_Frac import (
    compute_c_alpha,
    dalpha_host,
    domega_host,
    local_energy_density_host,
)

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


def test_missing_model_key_is_canonical_and_fills_only_the_optional_keys():
    result = normalize_pf_params({"Gc": 100, "ell": 0.5, "xi": 1, "a1": 1, "a2": 0})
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


@pytest.mark.parametrize(
    "missing",
    [("xi",), ("a1",), ("a2",), ("a1", "a2"), ("xi", "a1", "a2")],
    ids=lambda keys: "-".join(keys),
)
@pytest.mark.parametrize("model", [{"model": "canonical"}, {}], ids=["canonical", "no_model"])
def test_canonical_without_its_coefficients_names_the_rule_and_the_presets(missing, model):
    raw = {**model, "Gc": 1.0, "ell": 1.0, "xi": 1.0, "a1": 2.0, "a2": -0.5}
    for key in missing:
        raw.pop(key)
    with pytest.raises(ValueError) as excinfo:
        normalize_pf_params(raw)
    message = str(excinfo.value)
    assert f"does not state {', '.join(missing)}." in message
    assert "coefficient pass-through and does not select a law" in message
    assert "m = 2, a1 = 2, a2 = -0.5, a3 = 0" in message
    for preset in PF_PRESET_LAWS:
        assert f"model: {preset} is" in message
    # None is unset, as a YAML ``a1: null`` or a dumped optional field
    with pytest.raises(ValueError, match="does not state a1"):
        normalize_pf_params({"Gc": 1.0, "ell": 1.0, "xi": 1.0, "a1": None, "a2": 0.0})


def test_canonical_required_coefficients_are_xi_a1_a2():
    assert CANONICAL_REQUIRED_COEFFICIENTS == ("xi", "a1", "a2")


def test_canonical_with_explicit_coefficients_matches_the_former_defaults_bitwise():
    """A card stating the former defaults normalises to exactly the former argpack."""
    former = {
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
    result = normalize_pf_params({"Gc": 100.0, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0})
    assert list(result) == list(former)
    assert all(result[k].hex() == former[k].hex() for k in former)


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
        ({"Gc": 100.0, "ell": 0.01, "xi": 1.0, "a1": 2.0, "a2": -0.5}, {}),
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


# ---------------------------------------------------------------------------
# PF-CZM length-scale rules
# ---------------------------------------------------------------------------

PFCZM_LAWS = [
    ("wu_pfczm", "linear", 2.0),
    ("wu_pfczm", "exponential", 3.1748),
    ("wu_pfczm", "cornelissen", 3.8868),
    ("zhang_spall_pfczm", None, 3.1748),
]


@pytest.mark.parametrize(("model", "softening", "floor"), PFCZM_LAWS)
def test_pfczm_floor_matches_the_implemented_energy(model, softening, floor):
    """At H = H_c the implemented local energy turns from concave to convex at d = 0+ at the floor."""
    m, a2, a3 = pfczm_law_coefficients(model, softening)
    a1_min = pfczm_onset_convexity_a1_min(m, a2)
    assert a1_min == pytest.approx(floor, abs=1e-4)
    Gc, ell, h = 1.0, 1.0, 1.0e-4
    curvature = {}
    for a1 in (0.98 * a1_min, 1.02 * a1_min):
        H_c = 2.0 * Gc / (math.pi * ell * a1)
        f = [
            float(local_energy_density_host(d, H_c, 1.0, a1, 0.0, Gc, ell, math.pi, 2.0, m, a2, a3))
            for d in (0.0, h, 2.0 * h)
        ]
        curvature[a1 > a1_min] = (f[2] - 2.0 * f[1] + f[0]) / h**2
    assert curvature[False] < 0.0 < curvature[True]


# l_ch = K Gf/ft^2 = 4.725e-4 with the EOS tangent K = 1.75e11; floor b_max = 1.895e-4,
# advisory l_ch/4 = 1.181e-4
ZHANG_RAW = {"model": "zhang_spall_pfczm", "Gf": 2.7e3, "ft": 1.0e9, "volumetric_tangent": "eos"}


@pytest.mark.parametrize(
    ("b", "floor_ok", "advisory_ok"),
    [(3.6e-4, False, False), (1.5e-4, True, False), (1.0e-4, True, True)],
)
def test_pfczm_length_scale_classifies_b(b, floor_ok, advisory_ok):
    scale = pfczm_length_scale({**ZHANG_RAW, "b": b}, eos_Kvol=1.75e11)
    assert scale.l_ch == pytest.approx(4.725e-4, rel=1e-14)
    assert (scale.floor_satisfied, scale.advisory_satisfied) == (floor_ok, advisory_ok)
    # a1 = 4 l_ch/(pi b) at the largest admissible b is exactly the floor
    assert 4.0 * scale.l_ch / (math.pi * scale.b_max) == pytest.approx(scale.a1_min, rel=1e-14)


def test_pfczm_messages_name_the_inputs_and_the_limits():
    floor = pfczm_length_scale({**ZHANG_RAW, "b": 5.0e-4}, eos_Kvol=1.75e11).floor_message(
        "material id=3 PF_model.params"
    )
    assert floor.startswith("material id=3 PF_model.params (model=zhang_spall_pfczm): a1 = ")
    assert "l_ch = K_vol Gf/ft^2 = 0.0004725 and b = 0.0005" in floor
    assert "m + a2 + 1/2 = 3.175" in floor and "b <= 0.0001895" in floor
    advisory = pfczm_length_scale(
        {"model": "wu_pfczm", "softening": "linear", "Gc": 1.0, "ft": 1.0, "ell": 0.3},
        elastic_E=1.0,
    ).advisory_message("s")
    assert advisory.startswith("s (model=wu_pfczm, softening=linear): a1 = 4 l_ch/(pi ell) = 4.244")
    assert "ell is above l_ch/4 = 0.25" in advisory and "0.1 and 0.38 of l_ch" in advisory
    assert pfczm_length_scale({"model": "at2_miehe", "Gc": 1.0, "ell": 1.0}) is None
    assert pfczm_length_scale({**ZHANG_RAW, "b": 1.0e-4}) is None  # no modulus given


def test_pfczm_resolution_message_fires_above_b_over_5():
    assert (
        pfczm_resolution_message("s", b_key="ell", b=1.0, h=0.2, h_text="the voxel spacing") is None
    )
    message = pfczm_resolution_message("s", b_key="ell", b=1.0, h=0.25, h_text="the voxel spacing")
    assert message.startswith("s: h = 0.25, the voxel spacing, is above ell/5 = 0.2 (ell = 1).")


# ---------------------------------------------------------------------------
# Onset-convexity floor of the unified family, per crack function
# ---------------------------------------------------------------------------


def _onset_curvature(xi, m, a1, a2, a3, H, h=1.0e-4):
    """One-sided second difference of the implemented local energy at d = 0+ (Gc = ell = 1,
    c_alpha = 1, so c = 1)."""
    f = [
        float(local_energy_density_host(d, H, 1.0, a1, 0.0, 1.0, 1.0, 1.0, xi, m, a2, a3))
        for d in (0.0, h, 2.0 * h)
    ]
    return (f[2] - 2.0 * f[1] + f[0]) / h**2


@pytest.mark.parametrize("xi", [1.0, 2.0, 0.5, 1.5])
@pytest.mark.parametrize(
    ("m", "a2", "a3"),
    [
        (2.0, 0.0, 0.0),
        (2.0, -0.5, 0.0),
        (2.5, 2.0 ** (5.0 / 3.0) - 3.0, 0.0),
        (2.0, 1.3868, 0.6567),
    ],
)
def test_onset_floor_matches_the_implemented_energy(xi, m, a2, a3):
    """At H_c = xi c/a1 the local energy turns from concave to convex at d = 0+ at the floor
    m + a2 + 1 - 1/xi (m + a2 for AT1, m + a2 + 1/2 for PF-CZM)."""
    a1_min = onset_convexity_a1_min(xi, m, a2)
    assert a1_min == pytest.approx(m + a2 + 1.0 - 1.0 / xi, rel=1e-15)
    curvature = {}
    for a1 in (0.98 * a1_min, 1.02 * a1_min):
        H_c = xi / a1
        # H_c is the drive at which the slope at d = 0 vanishes (second-order one-sided difference)
        h = 1.0e-4
        f = [
            float(local_energy_density_host(d, H_c, 1.0, a1, 0.0, 1.0, 1.0, 1.0, xi, m, a2, a3))
            for d in (0.0, h, 2.0 * h)
        ]
        assert (-3.0 * f[0] + 4.0 * f[1] - f[2]) / (2.0 * h) == pytest.approx(0.0, abs=1e-6)
        curvature[a1 > a1_min] = _onset_curvature(xi, m, a1, a2, a3, H_c)
    assert curvature[False] < 0.0 < curvature[True]


def test_xi0_has_no_onset_floor():
    """AT2: damage starts at H = 0+ and the energy is convex there for any a1 > 0; convexity at
    d = 0 is lost only at H* = c/(a1 (m + a2 - a1)) when a1 < m + a2."""
    assert onset_convexity_a1_min(0.0, 2.0, 0.0) is None
    m, a2, a3 = 2.0, 0.0, 0.0
    for a1 in (0.2, 1.0, 5.0):
        assert _onset_curvature(0.0, m, a1, a2, a3, H=1.0e-6) > 0.0
    a1 = 1.0
    H_star = 1.0 / (a1 * (m + a2 - a1))
    assert _onset_curvature(0.0, m, a1, a2, a3, 0.98 * H_star, h=1e-5) > 0.0
    assert _onset_curvature(0.0, m, a1, a2, a3, 1.02 * H_star, h=1e-5) < 0.0


def _path_drive(xi, m, a1, a2, a3, d):
    """H(d)/c = -alpha'(d)/omega'(d) from the implemented host derivatives."""
    return -dalpha_host(d, xi) / domega_host(d, m, a1, a2, a3)


@pytest.mark.parametrize(
    ("coefficients", "jumps"),
    [((2.0, 1.0, 0.0, 0.0), False), ((2.0, 0.8, -0.5, 0.0), False), ((2.0, 0.2, 0.0, 0.0), True)],
)
def test_xi0_path_jump_matches_the_implemented_energy(coefficients, jumps):
    m, a1, a2, a3 = coefficients
    found = homogeneous_path_jump(0.0, m, a1, a2, a3)
    d = np.linspace(1e-3, 0.99, 2000)
    drive = _path_drive(0.0, m, a1, a2, a3, d)
    assert (found is not None) == jumps == bool(np.any(np.diff(drive) < 0.0))
    if jumps:
        d_jump, H_jump = found
        assert H_jump == pytest.approx(float(np.max(drive[d < d_jump + 0.01])), rel=1e-3)
        # beyond the peak the energy is concave in d at the path drive
        d_after = d_jump + 0.05
        H_after = float(_path_drive(0.0, m, a1, a2, a3, d_after))
        h = 1e-4
        f = [
            float(
                local_energy_density_host(x, H_after, 1.0, a1, 0.0, 1.0, 1.0, 1.0, 0.0, m, a2, a3)
            )
            for x in (d_after - h, d_after, d_after + h)
        ]
        assert f[0] - 2.0 * f[1] + f[2] < 0.0


@pytest.mark.parametrize("xi", [0.0, 1.0, 2.0])
def test_quadratic_degradation_is_admissible_for_every_crack_function(xi):
    m, a1, a2, a3 = QUADRATIC_DEGRADATION
    raw = {
        "model": "canonical",
        "Gc": 1.0,
        "ell": 1.0,
        "xi": xi,
        "m": m,
        "a1": a1,
        "a2": a2,
        "a3": a3,
    }
    check = pf_onset_convexity(raw)
    assert check.floor_satisfied and check.path_jump is None and check.advisory_message("s") is None
    if xi > 0.0:
        # f''(0; H_c) = 2c (1 - xi + xi (a1 - m - a2)): c for AT1 and 0 for PF-CZM
        assert _onset_curvature(xi, m, a1, a2, a3, xi / a1) >= -1e-3
    assert pf_onset_convexity({"model": "at2_miehe", "Gc": 1.0, "ell": 1.0}).floor_satisfied


def test_canonical_onset_messages_state_the_law_and_the_remedy():
    check = pf_onset_convexity(
        {
            "model": "canonical",
            "Gc": 1.0,
            "ell": 1.0,
            "xi": 1.0,
            "a1": 1.0,
            "a2": 0.0,
            "c_alpha": 1.0,
        }
    )
    assert (check.xi, check.m, check.a1, check.a2, check.a3) == (1.0, 2.0, 1.0, 0.0, 0.0)
    assert check.defaulted == ("m", "a3")
    assert check.onset_drive == pytest.approx(1.0)
    assert not check.floor_satisfied and check.a1_min == 2.0
    message = check.floor_message("material id=1 PF_model.params")
    assert message.startswith("material id=1 PF_model.params (model=canonical, xi=1: alpha = d, ")
    assert "a1 = 1 is below m + a2 = 2" in message and "H_c = xi Gc/(c_alpha ell a1) = 1" in message
    assert "m, a3 not set on the card: canonical defaults" in message
    assert "m = 2, a1 = 2, a2 = -0.5, a3 = 0" in message
    assert "PF-CZM" not in message and "smaller" not in message
    xi2 = pf_onset_convexity(
        {"model": "canonical", "Gc": 1.0, "ell": 1.0, "xi": 2.0, "m": 2.0, "a1": 1.5, "a2": -0.5}
    )
    assert "a1 = 1.5 is below m + a2 + 1/2 = 2" in xi2.floor_message("s")
    jump = pf_onset_convexity(
        {"model": "canonical", "Gc": 1.0, "ell": 1.0, "xi": 0.0, "a1": 0.2, "a2": 0.0}
    )
    assert jump.floor_satisfied
    assert "xi = 0 has no onset floor" in jump.advisory_message("s")


def test_pfczm_presets_keep_their_length_scale_floor_and_messages():
    raw = {**ZHANG_RAW, "b": 5.0e-4}
    check = pf_onset_convexity(raw, eos_Kvol=1.75e11)
    scale = pfczm_length_scale(raw, eos_Kvol=1.75e11)
    assert (check.xi, check.m, check.a2, check.a1) == (2.0, 2.5, 0.1748, scale.a1)
    assert not check.floor_satisfied
    assert check.floor_message("s") == scale.floor_message("s")
    advisory = pf_onset_convexity({**ZHANG_RAW, "b": 1.5e-4}, eos_Kvol=1.75e11)
    assert advisory.floor_satisfied
    assert advisory.advisory_message("s") == advisory.length_scale.advisory_message("s")
    assert pf_onset_convexity({**ZHANG_RAW, "b": 1.0e-4}) is None  # no modulus given
    assert pf_onset_convexity({"model": "canonical", "ell": 1.0}) is None  # no Gc
    # no a1, a2: the schemas report the missing coefficients before this check runs
    assert pf_onset_convexity({"model": "canonical", "Gc": 1.0, "ell": 1.0, "xi": 1.0}) is None
    smeared = {"model": "smeared_cohesive", "Gc": 1.0, "ell": 1.0, "sigma_n": 1.0}
    assert pf_onset_convexity(smeared, elastic_E=1.0) is None
