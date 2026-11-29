"""Criterion protocol, device contract, criterion table and binding validation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest
import taichi as ti

from ticonstit.criteria import (
    CRITERION_DEVICE_CONTRACT,
    CRITERION_TABLE,
    RAW_TENSORIAL_VOIGT_ORDER,
    CriterionSpec,
    CriterionTraits,
    bind_criterion,
    validate_criterion_type,
    validate_parameter_mapping,
)


class _ValidCriterion:
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def validate_params(self, params: dict) -> None:
        validate_parameter_mapping(params, required=("a",), optional=("b",))

    def make_param_type(self, ti_type):
        return (ti_type, "params")

    @ti.func
    def value(self, sigma, peeq, params):
        raise NotImplementedError

    @ti.func
    def value_grad(self, sigma, peeq, params):
        raise NotImplementedError

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        raise NotImplementedError


def test_criterion_table_names_traits_and_immutability():
    assert tuple(CRITERION_TABLE) == (
        "j2",
        "hill48",
        "yld2004_18p",
        "yld2011_27p",
        "nixon_j2j3",
    )
    for name, spec in CRITERION_TABLE.items():
        assert isinstance(spec, CriterionSpec)
        assert spec.name == name
        assert spec.implementation is None
    for name in ("j2", "hill48", "yld2004_18p", "yld2011_27p"):
        assert CRITERION_TABLE[name].traits == CriterionTraits()
    assert CRITERION_TABLE["nixon_j2j3"].traits == CriterionTraits(evolving=True, asymmetric=True)
    with pytest.raises(TypeError):
        CRITERION_TABLE["runtime_id"] = 7
    assert CRITERION_DEVICE_CONTRACT.raw_voigt_order == RAW_TENSORIAL_VOIGT_ORDER
    assert RAW_TENSORIAL_VOIGT_ORDER == ("xx", "yy", "zz", "xy", "xz", "yz")
    with pytest.raises(FrozenInstanceError):
        CRITERION_DEVICE_CONTRACT.dispatch = "runtime_id"


def test_valid_criterion_binds_into_a_new_table_without_global_mutation():
    assert validate_criterion_type(_ValidCriterion, expected=CRITERION_TABLE["j2"]) is None
    assert CRITERION_TABLE["j2"].bind(_ValidCriterion).implementation is _ValidCriterion
    bound_table = bind_criterion(CRITERION_TABLE, "j2", _ValidCriterion)
    assert bound_table is not CRITERION_TABLE
    assert bound_table["j2"].implementation is _ValidCriterion
    assert CRITERION_TABLE["j2"].implementation is None
    for name in set(CRITERION_TABLE) - {"j2"}:
        assert bound_table[name] is CRITERION_TABLE[name]
    with pytest.raises(TypeError):
        bound_table["hill48"] = _ValidCriterion
    with pytest.raises(KeyError, match="Unknown criterion"):
        bind_criterion(CRITERION_TABLE, "unknown", _ValidCriterion)


def test_direct_spec_construction_cannot_bypass_binding_validation():
    class InvalidDirectBinding(_ValidCriterion):
        runtime_id = 2

    with pytest.raises(ValueError, match="runtime dispatch"):
        CriterionSpec("j2", CriterionTraits(), InvalidDirectBinding)


@pytest.mark.parametrize(
    ("attribute", "wrong_value"),
    [
        ("pressure_insensitive", 1),
        ("homogeneous_degree", True),
        ("homogeneous_degree", 0),
        ("associative", "yes"),
        ("evolving", 0),
        ("asymmetric", None),
        ("sigma_ref", 0.0),
        ("sigma_ref", float("inf")),
    ],
)
def test_invalid_compile_time_traits_are_rejected(attribute, wrong_value):
    class WrongTrait(_ValidCriterion):
        pass

    setattr(WrongTrait, attribute, wrong_value)
    with pytest.raises((TypeError, ValueError), match=attribute):
        validate_criterion_type(WrongTrait)


def test_expected_table_traits_are_enforced_during_binding():
    class WrongForNixon(_ValidCriterion):
        evolving = False
        asymmetric = False

    with pytest.raises(ValueError, match=r"traits.*nixon_j2j3"):
        CRITERION_TABLE["nixon_j2j3"].bind(WrongForNixon)


@pytest.mark.parametrize(
    "missing_method",
    [
        "validate_params",
        "make_param_type",
        "value",
        "value_grad",
        "value_grad_hess",
    ],
)
def test_missing_host_or_device_method_is_rejected(missing_method):
    namespace = {
        name: value
        for name, value in vars(_ValidCriterion).items()
        if name not in {missing_method, "__dict__", "__weakref__"}
    }
    wrong_type = type("MissingMethodCriterion", (), namespace)
    with pytest.raises(TypeError, match=missing_method):
        validate_criterion_type(wrong_type)


@pytest.mark.parametrize(
    ("method_name", "replacement"),
    [
        ("validate_params", lambda self: None),
        ("make_param_type", lambda self, ti_type, extra: None),
        ("value", ti.func(lambda self, sigma, params: None)),
        ("value_grad", ti.func(lambda self, sigma, peeq, params, extra: None)),
        ("value_grad_hess", ti.func(lambda self, sigma, peeq: None)),
    ],
)
def test_wrong_host_or_device_method_signature_is_rejected(method_name, replacement):
    class WrongSignature(_ValidCriterion):
        pass

    setattr(WrongSignature, method_name, replacement)
    with pytest.raises(TypeError, match=rf"{method_name}.*signature"):
        validate_criterion_type(WrongSignature)


@pytest.mark.parametrize("descriptor_kind", ["plain", "staticmethod", "classmethod"])
def test_non_taichi_or_non_instance_device_descriptors_reject_before_binding(descriptor_kind):
    method_name = "value_grad"

    class WrongDeviceDescriptor(_ValidCriterion):
        pass

    if descriptor_kind == "plain":

        def replacement(self, sigma, peeq, params):
            raise NotImplementedError

    else:
        taichi_method = _ValidCriterion.__dict__[method_name]
        wrapper = staticmethod if descriptor_kind == "staticmethod" else classmethod
        replacement = wrapper(taichi_method)
    setattr(WrongDeviceDescriptor, method_name, replacement)

    with pytest.raises(TypeError, match=rf"{method_name}.*ordinary.*Taichi"):
        CRITERION_TABLE["j2"].bind(WrongDeviceDescriptor)


@pytest.mark.parametrize(
    ("field", "wrong_shape"),
    [
        ("value_returns", ("q", "n")),
        ("value_grad_returns", ("q", "q_p", "n")),
        ("value_grad_hess_returns", ("q", "n", "q_p", "H_ss", "n_p")),
        ("raw_voigt_order", ("xx", "yy", "zz", "xy", "yz", "xz")),
        ("gradient_representation", "raw_coordinate_gradient"),
        ("hessian_stress_coordinates", "tensor_coordinates"),
        ("dispatch", "runtime_id"),
    ],
)
def test_wrong_device_return_or_coordinate_contract_is_rejected(field, wrong_shape):
    class WrongDeviceContract(_ValidCriterion):
        device_contract = replace(CRITERION_DEVICE_CONTRACT, **{field: wrong_shape})

    with pytest.raises(ValueError, match="device contract"):
        validate_criterion_type(WrongDeviceContract)


def test_runtime_dispatch_markers_are_rejected():
    forbidden_name = "runtime_id"

    class RuntimeDispatchCriterion(_ValidCriterion):
        pass

    setattr(RuntimeDispatchCriterion, forbidden_name, 1)
    with pytest.raises(ValueError, match=rf"runtime dispatch.*{forbidden_name}"):
        validate_criterion_type(RuntimeDispatchCriterion)


def test_criterion_owned_orientation_state_is_rejected():
    orientation_name = "orientation_matrix"

    class OrientedCriterion(_ValidCriterion):
        pass

    setattr(OrientedCriterion, orientation_name, object())
    with pytest.raises(ValueError, match=rf"orientation.*{orientation_name}"):
        validate_criterion_type(OrientedCriterion)


def test_parameter_mapping_accepts_exact_required_and_optional_keys():
    assert (
        validate_parameter_mapping({"a": 1.0, "b": [2.0]}, required=("a",), optional=("b",)) is None
    )
    assert validate_parameter_mapping({"a": 1.0}, required=("a",), optional=("b",)) is None


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (None, "mapping"),
        ([], "mapping"),
        ({1: 2.0}, "string"),
        ({}, "missing.*a"),
        ({"a": 1.0, "extra": 2.0}, "unknown.*extra"),
    ],
)
def test_invalid_parameter_mappings_are_rejected(params, match):
    with pytest.raises((TypeError, ValueError), match=match):
        validate_parameter_mapping(params, required=("a",), optional=("b",))


def test_invalid_parameter_schema_is_rejected():
    with pytest.raises(ValueError, match="both required and optional"):
        validate_parameter_mapping({"a": 1.0}, required=("a",), optional=("a",))
    with pytest.raises(TypeError, match="schema names must be strings"):
        validate_parameter_mapping({}, required=(1,), optional=())
    with pytest.raises(ValueError, match="duplicate required"):
        validate_parameter_mapping({"a": 1.0}, required=("a", "a"), optional=())
