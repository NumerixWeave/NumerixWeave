"""``ticonstit.registry``: law registration, lookup errors, listing, the frozen
``LawSpec``, and ``MODEL_TABLE`` as a live view over the plasticity bucket."""

from __future__ import annotations

import pytest

import ticonstit  # noqa: F401 (registers the legacy plasticity laws at import)
from ticonstit import registry
from ticonstit.registry import (
    LawSpec,
    clear_registry_for_tests,
    get,
    list_kinds,
    list_laws,
    register,
    register_plasticity,
    restore_registry_for_tests,
    snapshot_registry_for_tests,
)
from ticonstit.Stress_models.PlasticityModels import (
    JohnsonCook,
    PowerLawModel,
    PowerLawSimp,
    PureElastic,
    VoceHardeningModel,
)

_KINDS = {"plasticity", "finite_strain", "hyperelastic", "damage", "eos", "brick"}

_LEGACY_LAWS = [
    ("JohnsonCook", JohnsonCook),
    ("VoceHardening", VoceHardeningModel),  # key != class name
    ("PowerLawModel", PowerLawModel),
    ("PowerLawSimp", PowerLawSimp),
    ("Elastic", PureElastic),  # key != class name
]


@pytest.fixture(autouse=True)
def _isolate_registry():
    """Tests needing an empty registry call ``clear_registry_for_tests()``; the
    import-time state is restored afterwards."""
    saved = snapshot_registry_for_tests()
    yield
    restore_registry_for_tests(saved)


class _A:
    pass


class _B:
    pass


@pytest.mark.parametrize("key,expected_cls", _LEGACY_LAWS)
def test_legacy_law_resolves_by_name(key, expected_cls):
    spec = registry.get("plasticity", key)
    assert spec.cls is expected_cls
    assert spec.kind == "plasticity"
    assert spec.name == key


def test_model_table_is_a_live_view_over_the_registry():
    from ticonstit.Mat_Obj_builder import MODEL_TABLE

    for key, cls in _LEGACY_LAWS:
        assert MODEL_TABLE[key] is cls
    # registered after Mat_Obj_builder import: a load-time snapshot would miss it
    register_plasticity("LiveViewProbe", _A)
    assert MODEL_TABLE["LiveViewProbe"] is _A


def test_register_lawspec_roundtrip():
    clear_registry_for_tests()
    spec = LawSpec(
        name="Dummy",
        kind="plasticity",
        cls=_A,
        required=("A", "B"),
        optional=("C",),
        generated=False,
        source_hash=None,
        contract=None,
    )
    register(spec)
    assert get("plasticity", "Dummy") is spec


def test_register_plasticity_roundtrips_all_fields():
    clear_registry_for_tests()
    register_plasticity(
        "MyLaw",
        _A,
        required=("E", "nu"),
        optional=("rho",),
        generated=True,
        source_hash="deadbeef",
        contract="J2_isothermal_v1",
    )
    spec = get("plasticity", "MyLaw")
    assert spec.cls is _A
    assert spec.name == "MyLaw"
    assert spec.kind == "plasticity"
    assert spec.required == ("E", "nu")
    assert spec.optional == ("rho",)
    assert spec.generated is True
    assert spec.source_hash == "deadbeef"
    assert spec.contract == "J2_isothermal_v1"


def test_lawspec_is_frozen():
    spec = LawSpec(name="Immutable", kind="plasticity", cls=_A)
    with pytest.raises((AttributeError, TypeError)):
        spec.name = "Changed"  # type: ignore[misc]


def test_duplicate_name_raises_valueerror_listing_existing_names():
    clear_registry_for_tests()
    register_plasticity("Alpha", _A)
    with pytest.raises(ValueError) as exc_info:
        register_plasticity("Alpha", _B)
    msg = str(exc_info.value)
    assert "Alpha" in msg
    assert "available" in msg.lower()


def test_register_unknown_kind_raises_valueerror_listing_valid_kinds():
    with pytest.raises(ValueError) as exc_info:
        register(LawSpec(name="X", kind="unknown_kind", cls=_A))
    msg = str(exc_info.value)
    assert "available" in msg.lower()
    for kind in _KINDS:
        assert kind in msg


def test_get_unknown_name_raises_keyerror_listing_registered_names():
    clear_registry_for_tests()
    register_plasticity("RegisteredLaw", _A)
    with pytest.raises(KeyError) as exc_info:
        get("plasticity", "__missing__")
    msg = str(exc_info.value)
    assert "RegisteredLaw" in msg
    assert "available" in msg.lower()


@pytest.mark.parametrize(
    "fn",
    [
        lambda: get("not_a_kind", "x"),
        lambda: list_laws("not_a_kind"),
        lambda: registry.table("not_a_kind"),
    ],
    ids=["get", "list_laws", "table"],
)
def test_unknown_kind_lookup_raises_keyerror(fn):
    with pytest.raises(KeyError, match=r"(?i)available"):
        fn()


def test_clear_empties_every_bucket():
    assert get("plasticity", "JohnsonCook").cls is JohnsonCook
    clear_registry_for_tests()
    for kind in list_kinds():
        assert list_laws(kind) == [], kind
    with pytest.raises(KeyError):
        get("plasticity", "JohnsonCook")


def test_list_kinds_returns_the_six_buckets():
    kinds = list_kinds()
    assert len(kinds) == 6
    assert set(kinds) == _KINDS


def test_list_laws_returns_sorted_names_per_kind():
    clear_registry_for_tests()
    register_plasticity("Zeta", _A)
    register_plasticity("Alpha", _B)
    register_plasticity("Mu", _A)
    register(LawSpec(name="DamageLaw", kind="damage", cls=_A))
    assert list_laws("plasticity") == ["Alpha", "Mu", "Zeta"]
    assert list_laws("damage") == ["DamageLaw"]
    assert list_laws("eos") == []


def test_table_returns_name_to_class_mapping():
    clear_registry_for_tests()
    register_plasticity("Alpha", _A)
    register_plasticity("Beta", _B)
    assert registry.table("plasticity") == {"Alpha": _A, "Beta": _B}
