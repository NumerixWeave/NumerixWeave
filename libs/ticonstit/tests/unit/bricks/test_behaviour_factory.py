"""Registry-backed behaviour construction: name inference, validation and forwarding."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
import taichi as ti

from ticonstit import registry
from ticonstit.bricks.behaviour_contracts import (
    EVP_BEHAVIOUR_CONTRACT,
    FINITE_STRAIN_BEHAVIOUR_CONTRACT,
    BehaviourCompatibility,
)
from ticonstit.bricks.behaviour_factory import (
    build_evp_behaviour,
    build_finite_strain_behaviour,
    infer_evp_behaviour_name,
)
from ticonstit.bricks.substepping import SubstepPolicy
from ticonstit.registry import LawSpec


@pytest.fixture(autouse=True)
def _isolated_registry():
    snapshot = registry.snapshot_registry_for_tests()
    registry.clear_registry_for_tests()
    yield
    registry.restore_registry_for_tests(snapshot)


class _J2Behaviour:
    compatibility = BehaviourCompatibility(criteria=frozenset({"j2"}))

    def __init__(self, *, stress_model, criterion, context, ti_type, **options):
        self.arguments = (stress_model, criterion, context, ti_type)
        self.options = options


class _AnisotropicBehaviour:
    compatibility = BehaviourCompatibility(
        criteria=frozenset({"hill48", "yld2004_18p", "yld2011_27p", "nixon_j2j3"})
    )

    def __init__(self, *, stress_model, criterion, context, ti_type, **options):
        self.arguments = (stress_model, criterion, context, ti_type)
        self.options = options


class _FiniteStrainBehaviour:
    compatibility = BehaviourCompatibility(
        criteria=frozenset({"j2", "yld2011_27p"}),
        requires_stress_model=False,
        requires_hardening=True,
    )

    def __init__(self, *, model_config, criterion, hardening, context):
        self.arguments = (model_config, criterion, hardening, context)


class _Context:
    ti_type = ti.f32


def _register(name: str, cls: type, contract: str) -> None:
    registry.register(LawSpec(name=name, kind="brick", cls=cls, contract=contract))


def test_compatibility_metadata_is_normalized_and_immutable():
    compatibility = BehaviourCompatibility(criteria=frozenset({"J2", "Hill48"}))
    assert compatibility.criteria == frozenset({"j2", "hill48"})
    with pytest.raises(FrozenInstanceError):
        compatibility.requires_hardening = True


def test_infer_evp_behaviour_precedence_and_legacy_default():
    assert (
        infer_evp_behaviour_name(
            {
                "Behaviour": {"model": "ExplicitBrick"},
                "Criterion": {"model": "yld2011_27p"},
            }
        )
        == "ExplicitBrick"
    )
    assert infer_evp_behaviour_name({}) == "J2RadialReturn"
    assert (
        infer_evp_behaviour_name({"Criterion": {"model": "HILL48"}})
        == "AssociativeAnisotropicPlasticity"
    )


def test_infer_evp_behaviour_rejects_unknown_criterion():
    with pytest.raises(ValueError, match=r"No default EVP behaviour.*unknown"):
        infer_evp_behaviour_name({"Criterion": {"model": "unknown"}})


@pytest.mark.parametrize(
    "material",
    [None, {"Criterion": "j2"}],
)
def test_infer_evp_behaviour_rejects_non_normalized_material(material):
    with pytest.raises(TypeError, match="normalized mapping"):
        infer_evp_behaviour_name(material)


@pytest.mark.parametrize("block_name", ["Behaviour", "Criterion"])
@pytest.mark.parametrize("malformed_block", [[], ""])
def test_falsey_non_mapping_config_blocks_are_not_treated_as_absent(block_name, malformed_block):
    with pytest.raises(TypeError, match=rf"{block_name} must be a normalized mapping"):
        infer_evp_behaviour_name({block_name: malformed_block})


def test_build_evp_resolves_registry_and_forwards_normalized_components():
    _register("J2RadialReturn", _J2Behaviour, EVP_BEHAVIOUR_CONTRACT)
    stress_model = object()
    criterion = {"model": "j2"}
    context = _Context()

    result = build_evp_behaviour(
        {}, stress_model=stress_model, criterion=criterion, context=context
    )

    assert isinstance(result, _J2Behaviour)
    assert result.arguments == (stress_model, criterion, context, ti.f32)


def test_build_evp_validates_actual_criterion_component_not_material_claim():
    _register("J2RadialReturn", _J2Behaviour, EVP_BEHAVIOUR_CONTRACT)

    with pytest.raises(ValueError, match=r"J2RadialReturn.*not compatible.*hill48"):
        build_evp_behaviour(
            {
                "Behaviour": {"model": "J2RadialReturn"},
                "Criterion": {"model": "j2"},
            },
            stress_model=object(),
            criterion={"model": "hill48"},
            context=_Context(),
        )


def test_build_evp_normalizes_and_forwards_supported_solver_options():
    _register("J2RadialReturn", _J2Behaviour, EVP_BEHAVIOUR_CONTRACT)
    result = build_evp_behaviour(
        {
            "Behaviour": {
                "model": "J2RadialReturn",
                "options": {"max_iter": 7, "tol": 2.5e-7},
            }
        },
        stress_model=object(),
        criterion={"model": "j2"},
        context=_Context(),
    )
    assert result.options == {"max_iter": 7, "tol": 2.5e-7}


def test_build_evp_normalizes_anisotropic_substepping_options():
    _register(
        "AssociativeAnisotropicPlasticity",
        _AnisotropicBehaviour,
        EVP_BEHAVIOUR_CONTRACT,
    )
    result = build_evp_behaviour(
        {
            "Behaviour": {
                "model": "AssociativeAnisotropicPlasticity",
                "options": {
                    "max_iter": 11,
                    "rel_tol": 1.0e-9,
                    "substepping": {"max_substeps": 8, "cut_factor": 2},
                },
            }
        },
        stress_model=object(),
        criterion={"model": "hill48"},
        context=_Context(),
    )
    policy = result.options.pop("substep_policy")
    assert result.options == {"max_iter": 11, "rel_tol": 1.0e-9}
    assert policy == SubstepPolicy(max_substeps=8, cut_factor=2)


@pytest.mark.parametrize(
    "behaviour",
    [
        {"model": "J2RadialReturn", "unsupported": 1},
        {"model": "J2RadialReturn", "options": []},
        {"model": "J2RadialReturn", "options": {"rel_tol": 1.0e-8}},
    ],
)
def test_build_evp_rejects_non_normalized_or_unsupported_behaviour_options(
    behaviour,
):
    _register("J2RadialReturn", _J2Behaviour, EVP_BEHAVIOUR_CONTRACT)
    with pytest.raises((TypeError, ValueError), match=r"Behaviour|Unsupported"):
        build_evp_behaviour(
            {"Behaviour": behaviour},
            stress_model=object(),
            criterion={"model": "j2"},
            context=_Context(),
        )


def test_build_evp_requires_context_selected_ti_type():
    _register("J2RadialReturn", _J2Behaviour, EVP_BEHAVIOUR_CONTRACT)
    with pytest.raises(ValueError, match=r"context must expose.*ti_type"):
        build_evp_behaviour(
            {},
            stress_model=object(),
            criterion={"model": "j2"},
            context=object(),
        )


def test_build_finite_strain_resolves_registry_and_forwards_components():
    _register(
        "HenckyAssociativePlasticity",
        _FiniteStrainBehaviour,
        FINITE_STRAIN_BEHAVIOUR_CONTRACT,
    )
    config = {"model": "HenckyAssociativePlasticity"}
    criterion = {"model": "YLD2011_27P"}
    hardening = object()
    context = {"dtype": "f64"}

    result = build_finite_strain_behaviour(
        config, criterion=criterion, hardening=hardening, context=context
    )

    assert isinstance(result, _FiniteStrainBehaviour)
    assert result.arguments == (config, criterion, hardening, context)


@pytest.mark.parametrize(
    ("builder", "name", "registered_contract", "expected_contract", "kwargs"),
    [
        (
            build_evp_behaviour,
            "J2RadialReturn",
            "FiniteStrainBehaviour_v1",
            "EVPBehaviour_v1",
            {"stress_model": object(), "criterion": object(), "context": {}},
        ),
        (
            build_finite_strain_behaviour,
            "HenckyAssociativePlasticity",
            "EVPBehaviour_v1",
            "FiniteStrainBehaviour_v1",
            {"criterion": {"model": "j2"}, "hardening": object(), "context": {}},
        ),
    ],
)
def test_builders_reject_wrong_registry_contract(
    builder, name, registered_contract, expected_contract, kwargs
):
    cls = _J2Behaviour if builder is build_evp_behaviour else _FiniteStrainBehaviour
    _register(name, cls, registered_contract)
    config = {"Behaviour": {"model": name}} if builder is build_evp_behaviour else {"model": name}

    with pytest.raises(
        ValueError,
        match=rf"{name!r} has contract {registered_contract!r}; expected {expected_contract!r}",
    ):
        builder(config, **kwargs)


@pytest.mark.parametrize(
    "bad_compatibility",
    [None, {"criteria": {"j2"}}, BehaviourCompatibility(criteria=frozenset())],
)
def test_wrong_or_empty_compatibility_metadata_is_detected(bad_compatibility):
    class WrongMetadataBehaviour:
        compatibility = bad_compatibility

        def __init__(self, *, stress_model, criterion, context):
            raise AssertionError("construction must not be reached")

    _register("J2RadialReturn", WrongMetadataBehaviour, EVP_BEHAVIOUR_CONTRACT)

    with pytest.raises(ValueError, match="valid non-empty BehaviourCompatibility"):
        build_evp_behaviour(
            {},
            stress_model=object(),
            criterion={"model": "j2"},
            context=_Context(),
        )


def test_missing_required_components_fail_before_construction():
    _register("J2RadialReturn", _J2Behaviour, EVP_BEHAVIOUR_CONTRACT)
    _register(
        "HenckyAssociativePlasticity",
        _FiniteStrainBehaviour,
        FINITE_STRAIN_BEHAVIOUR_CONTRACT,
    )

    with pytest.raises(ValueError, match="requires a stress_model"):
        build_evp_behaviour({}, stress_model=None, criterion={"model": "j2"}, context=_Context())
    with pytest.raises(ValueError, match="requires a criterion component"):
        build_evp_behaviour({}, stress_model=object(), criterion=None, context=_Context())
    with pytest.raises(ValueError, match="requires a hardening component"):
        build_finite_strain_behaviour(
            {"model": "HenckyAssociativePlasticity"},
            criterion={"model": "j2"},
            hardening=None,
            context={},
        )


@pytest.mark.parametrize("model_config", [None, [], {}])
def test_finite_strain_requires_normalized_model_configuration(model_config):
    expected = "normalized mapping" if model_config != {} else "requires model"
    with pytest.raises((TypeError, ValueError), match=expected):
        build_finite_strain_behaviour(
            model_config,
            criterion={"model": "j2"},
            hardening=object(),
            context={},
        )


def test_finite_strain_requires_named_criterion_component():
    _register(
        "HenckyAssociativePlasticity",
        _FiniteStrainBehaviour,
        FINITE_STRAIN_BEHAVIOUR_CONTRACT,
    )
    with pytest.raises(ValueError, match="criterion component must expose"):
        build_finite_strain_behaviour(
            {"model": "HenckyAssociativePlasticity"},
            criterion=object(),
            hardening=object(),
            context={},
        )


def test_constructor_contract_is_checked_before_invocation():
    class WrongConstructor:
        compatibility = BehaviourCompatibility(criteria=frozenset({"j2"}))

        def __init__(self, *, wrong_argument):
            raise AssertionError("construction must not be reached")

    _register("J2RadialReturn", WrongConstructor, EVP_BEHAVIOUR_CONTRACT)

    with pytest.raises(TypeError, match="does not satisfy EVPBehaviour_v1 constructor"):
        build_evp_behaviour(
            {},
            stress_model=object(),
            criterion={"model": "j2"},
            context=_Context(),
        )


def test_anisotropic_default_selects_only_compatible_registered_brick():
    _register(
        "AssociativeAnisotropicPlasticity",
        _AnisotropicBehaviour,
        EVP_BEHAVIOUR_CONTRACT,
    )
    result = build_evp_behaviour(
        {"Criterion": {"model": "nixon_j2j3"}},
        stress_model=object(),
        criterion={"model": "nixon_j2j3"},
        context=_Context(),
    )
    assert isinstance(result, _AnisotropicBehaviour)
