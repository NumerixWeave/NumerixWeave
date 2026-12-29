"""Host side of ``UserLaw_v1``: state layout, capabilities, resolution, registry bucket.

None of these tests needs a Taichi runtime.
"""

import math

import pytest

import ticonstit  # noqa: F401 (registers the law bucket)
from ticonstit import registry
from ticonstit.user_law import (
    Capabilities,
    ChabocheSpec,
    StateLayout,
    StateVar,
    UserLawError,
    UserLawSpec,
)

ELASTIC = {"E": 200.0e9, "nu": 0.3}
PHYSICAL = {"rho": 7850.0}
PARAMS = {
    "sigma0": 200.0e6,
    "Q": 100.0e6,
    "b": 10.0,
    "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
}


@pytest.fixture(autouse=True)
def _isolate_registry():
    saved = registry.snapshot_registry_for_tests()
    yield
    registry.restore_registry_for_tests(saved)


def _resolve(params=PARAMS, elastic=ELASTIC, physical=PHYSICAL, dtype="f64"):
    return ChabocheSpec().resolve(elastic, physical, params, dtype)


# State variables and layout


def test_state_var_accepts_the_allowed_combinations():
    StateVar("p", (), "scalar", "invariant", "none", (0.0,), "1")
    StateVar("X", (6,), "sym_tensor", "spatial", "corotate", (0.0,) * 6, "Pa")
    StateVar("A", (6,), "sym_tensor", "material", "none", (0.0,) * 6, "1")
    StateVar("B", (6,), "sym_tensor", "material", "law_owned", (1.0,) * 6, "1")


@pytest.mark.parametrize(
    "kind,frame,transport",
    [
        ("scalar", "spatial", "corotate"),
        ("scalar", "invariant", "law_owned"),
        ("sym_tensor", "spatial", "none"),
        ("sym_tensor", "invariant", "none"),
        ("sym_tensor", "material", "corotate"),
        ("tensor", "spatial", "corotate"),
    ],
)
def test_state_var_refuses_other_frame_and_transport_combinations(kind, frame, transport):
    shape = (6,) if kind != "scalar" else ()
    with pytest.raises(UserLawError, match="not allowed"):
        StateVar("v", shape, kind, frame, transport, (0.0,) * (6 if shape else 1), "1")


@pytest.mark.parametrize(
    "shape,initial,match",
    [
        ((6,), (0.0,) * 5, "needs 6"),
        ((6,), (0.0,) * 6 + (1.0,), "needs 6"),
        ((6,), (0.0,) * 5 + (math.nan,), "not finite"),
        ((6,), (0.0,) * 5 + (math.inf,), "not finite"),
        ((6,), (0.0,) * 5 + (True,), "not a real"),
        ((3,), (0.0,) * 3, "does not match kind"),
    ],
)
def test_state_var_checks_initial_values_and_shape(shape, initial, match):
    with pytest.raises(UserLawError, match=match):
        StateVar("X", shape, "sym_tensor", "spatial", "corotate", initial, "Pa")


def test_state_var_reports_all_problems_at_once():
    with pytest.raises(UserLawError) as info:
        StateVar("1bad", (3,), "sym_tensor", "spatial", "none", (math.nan,), 5)
    # name, shape, frame/transport, count, finiteness, units
    assert len(info.value.errors) == 6


def test_layout_offsets_size_and_duplicates():
    layout = StateLayout(
        (
            StateVar("p", (), "scalar", "invariant", "none", (0.5,), "1"),
            StateVar("X1", (6,), "sym_tensor", "spatial", "corotate", (1.0,) * 6, "Pa"),
        )
    )
    assert layout.size == 7
    assert layout.offsets == (0, 1)
    assert layout.offset("X1") == 1
    assert layout.initial() == (0.5,) + (1.0,) * 6
    p = StateVar("p", (), "scalar", "invariant", "none", (0.0,), "1")
    with pytest.raises(UserLawError, match="duplicate"):
        StateLayout((p, p))


def test_capabilities_validation():
    Capabilities(("small",), ("f64",), "none", "general", False)
    with pytest.raises(UserLawError) as info:
        Capabilities(("finite",), ("f32",), "numeric", "skew", "no")
    assert len(info.value.errors) == 5


# Chaboche resolution


@pytest.mark.parametrize("n_back", [0, 1, 2, 3, 4])
def test_chaboche_resolves_zero_to_four_backstresses(n_back):
    params = dict(
        PARAMS, backstress=[{"C": 1.0e9 * (i + 1), "gamma": 10.0 * i} for i in range(n_back)]
    )
    resolved = _resolve(params)
    assert resolved.state_size == 1 + 6 * n_back
    assert [v.name for v in resolved.layout.variables] == ["p"] + [
        f"X{i + 1}" for i in range(n_back)
    ]
    assert resolved.structure == ("Chaboche", "1", "f64", "n_back", n_back)
    assert len(resolved.law_row) == 3 + 2 * n_back
    assert resolved.initial_state() == (0.0,) * (1 + 6 * n_back)
    assert resolved.capabilities.tangent == "consistent"
    assert resolved.capabilities.tangent_symmetry == "general"
    assert resolved.capabilities.precisions == ("f64",)


def test_chaboche_rows_and_wave_speed():
    resolved = _resolve()
    K, G = resolved.elastic_row
    assert pytest.approx(200.0e9 / (3.0 * 0.4), rel=1e-15) == K
    assert pytest.approx(200.0e9 / 2.6, rel=1e-15) == G
    assert resolved.law_row == (200.0e6, 100.0e6, 10.0, 60.0e9, 600.0, 2.0e9, 10.0)
    assert resolved.law_row_names == ("sigma0", "Q", "b", "C1", "gamma1", "C2", "gamma2")
    assert resolved.wave_speed_bound == pytest.approx(math.sqrt((K + 4.0 * G / 3.0) / 7850.0))


def test_values_do_not_change_the_structure():
    a = _resolve()
    b = _resolve(dict(PARAMS, sigma0=250.0e6, backstress=[{"C": 1.0, "gamma": 0.0}] * 2))
    assert a.structure == b.structure
    assert a.law_row != b.law_row


def test_numeric_text_from_yaml_is_accepted():
    params = dict(PARAMS, sigma0="200.0e6", backstress=[{"C": "60.0e9", "gamma": 600}])
    resolved = _resolve(params, elastic={"E": "200.0e9", "nu": 0.3})
    assert resolved.law_row[0] == 200.0e6
    assert resolved.law_row[3] == 60.0e9


def test_prager_and_zero_hardening_are_allowed():
    params = {"sigma0": 1.0e8, "Q": 0.0, "b": 0.0, "backstress": [{"C": 0.0, "gamma": 0.0}]}
    assert _resolve(params).law_row == (1.0e8, 0.0, 0.0, 0.0, 0.0)


def test_all_parameter_errors_are_reported_together():
    params = {
        "sigma0": -1.0,
        "Q": "lots",
        "b": -2.0,
        "extra": 1.0,
        "backstress": [{"C": -1.0, "gamma": math.nan}, {"C": True}, "x"],
    }
    with pytest.raises(UserLawError) as info:
        ChabocheSpec().resolve(
            {"E": -1.0, "nu": 0.7}, {"rho": 0.0, "taylor_quinney": 0.9}, params, "f32"
        )
    errors = info.value.errors
    text = "\n".join(errors)
    for needle in (
        "precision 'f32'",
        "Elastic.E must be > 0",
        "Elastic.nu must lie",
        "Physical.taylor_quinney is refused",
        "Physical.rho must be > 0",
        "unknown key(s) ['extra']",
        "sigma0 must be > 0",
        "Law.params.Q must be a number",
        "Law.params.b must be >= 0",
        "backstress[1].C must be >= 0",
        "backstress[1].gamma must be finite",
        "backstress[2].C must be a number",
        "backstress[2].gamma is missing",
        "backstress[3] must be a mapping",
    ):
        assert needle in text, needle
    assert len(errors) == 14
    assert str(info.value).startswith("Law 'Chaboche': 14 problem(s)")


@pytest.mark.parametrize(
    "params,match",
    [
        (dict(PARAMS, backstress=[{"C": 1.0, "gamma": 1.0}] * 5), "has 5 entries"),
        ({k: v for k, v in PARAMS.items() if k != "backstress"}, "backstress is missing"),
        (dict(PARAMS, backstress={"C": 1.0, "gamma": 1.0}), "must be a list"),
        (dict(PARAMS, backstress=[{"C": 1.0, "gamma": 1.0, "k": 2}]), r"unknown key\(s\) \['k'\]"),
        ("not a mapping", "must be a mapping"),
    ],
)
def test_backstress_list_problems(params, match):
    with pytest.raises(UserLawError, match=match):
        _resolve(params)


@pytest.mark.parametrize(
    "physical,match",
    [
        ({}, "Physical.rho is missing"),
        ({"rho": 7850.0, "taylor_quinney": 0.0}, "isothermal"),
        ({"rho": 7850.0, "T0": 300.0}, r"unknown key\(s\) \['T0'\]"),
    ],
)
def test_physical_block(physical, match):
    with pytest.raises(UserLawError, match=match):
        _resolve(physical=physical)


def test_physical_accepts_cp_and_null_heating():
    _resolve(physical={"rho": 7850.0, "cp": 460.0, "taylor_quinney": None})


def test_f32_is_refused():
    with pytest.raises(UserLawError, match="f32"):
        _resolve(dtype="f32")


# Registry bucket


def test_chaboche_is_in_its_own_bucket_and_the_plasticity_entry_is_untouched():
    from ticonstit.generated.plasticity.chaboche import Chaboche

    assert isinstance(registry.get_law("Chaboche"), ChabocheSpec)
    assert registry.get("plasticity", "Chaboche").cls is Chaboche
    assert "Chaboche" in registry.list_law_names()
    assert "law" not in registry.list_kinds()


def test_register_law_refuses_duplicates_and_bad_descriptions():
    with pytest.raises(ValueError, match="Duplicate law 'Chaboche'"):
        registry.register_law(ChabocheSpec())

    class NoContract:
        name = "X"
        version = "1"
        contract = "Other"

    with pytest.raises(ValueError, match="contract"):
        registry.register_law(NoContract())

    class NoVersion(UserLawSpec):
        name = "Y"

    with pytest.raises(ValueError, match="version"):
        registry.register_law(NoVersion())
    with pytest.raises(KeyError, match="available"):
        registry.get_law("Missing")


def test_clear_and_restore_cover_the_law_bucket():
    saved = registry.snapshot_registry_for_tests()
    registry.clear_registry_for_tests()
    assert registry.list_law_names() == []
    registry.restore_registry_for_tests(saved)
    assert "Chaboche" in registry.list_law_names()


def test_contract_module_does_not_need_taichi_runtime():
    # Resolution happens before ti.init in the card checks; it must not touch Taichi.
    import subprocess
    import sys

    code = (
        "import sys; from ticonstit.user_law import ChabocheSpec;"
        "from ticonstit.registry import get_law;"
        f"r = get_law('Chaboche').resolve({ELASTIC!r}, {PHYSICAL!r}, {PARAMS!r});"
        "import taichi.lang.impl as impl;"
        "assert impl.get_runtime().prog is None, 'ti.init was called';"
        "assert 'ticonstit.user_law.device' not in sys.modules, 'device module imported';"
        "assert 'ticonstit.user_law.ops' not in sys.modules, 'ops module imported';"
        "print(r.state_size)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("13")


# Review findings


@pytest.mark.parametrize("shape", [[6], (6.0,), (True,), (-6,), "6"])
def test_state_var_shape_must_be_a_tuple_of_ints(shape):
    with pytest.raises(UserLawError, match="shape"):
        StateVar("X", shape, "sym_tensor", "spatial", "corotate", (0.0,) * 6, "Pa")


def test_state_var_with_a_list_shape_reports_the_count_as_well():
    with pytest.raises(UserLawError) as info:
        StateVar("X", [6], "sym_tensor", "spatial", "corotate", (0.0,), "Pa")
    text = "\n".join(info.value.errors)
    assert "shape" in text and "needs 6" in text


def test_cp_is_checked_even_when_rho_fails():
    with pytest.raises(UserLawError) as info:
        _resolve(physical={"rho": -1.0, "cp": "warm"})
    text = "\n".join(info.value.errors)
    assert "Physical.rho must be > 0" in text
    assert "Physical.cp must be a number" in text


@pytest.mark.parametrize("cp", [0.0, -460.0])
def test_cp_must_be_positive(cp):
    with pytest.raises(UserLawError, match=r"Physical.cp must be > 0"):
        _resolve(physical={"rho": 7850.0, "cp": cp})


def test_register_law_refuses_an_object_without_resolve_and_build():
    class MetadataOnly:
        contract = "UserLaw_v1"
        name = "MetadataOnly"
        version = "1"

    with pytest.raises(ValueError, match="resolve"):
        registry.register_law(MetadataOnly())


@pytest.mark.parametrize(
    ("elastic", "physical", "match"),
    [
        ({"E": 1.0e308, "nu": 0.499}, PHYSICAL, "bulk modulus K .* inf"),
        ({"E": 1.0e308, "nu": -0.99999999}, PHYSICAL, "shear modulus G .* inf"),
        ({"E": 1.0e-200, "nu": 0.3}, {"rho": 1.0e200}, "wave speed .* 0.0"),
    ],
)
def test_derived_moduli_and_wave_speed_must_be_finite_and_positive(elastic, physical, match):
    with pytest.raises(UserLawError, match=match):
        _resolve(elastic=elastic, physical=physical)
