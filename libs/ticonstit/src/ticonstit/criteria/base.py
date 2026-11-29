"""Host protocol and device contract for material-frame yield criteria.

Entry points: :class:`CriterionProtocol`, :data:`CRITERION_DEVICE_CONTRACT`,
:func:`validate_criterion_type`, :func:`bind_criterion`. Stress is raw tensorial
Voigt ``[xx, yy, zz, xy, xz, yz]``; ``n`` is the tensor gradient, ``H_ss[i, j] =
∂n_i/∂sigma_raw[j]``, and ``q_p``/``n_p`` are ``∂/∂peeq`` at fixed stress.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from inspect import getattr_static, isfunction, signature
from math import isfinite
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

RAW_TENSORIAL_VOIGT_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")


@runtime_checkable
class CriterionProtocol(Protocol):
    """Host-only construction/configuration protocol for criterion objects."""

    pressure_insensitive: bool
    homogeneous_degree: int
    associative: bool
    evolving: bool
    asymmetric: bool
    sigma_ref: float

    def validate_params(self, params: dict) -> None:
        """Reject malformed host parameter mappings before field allocation."""

    def make_param_type(self, ti_type):
        """Return the Taichi parameter carrier type for ``ti_type``."""


@dataclass(frozen=True)
class CriterionDeviceContract:
    """Exact declared return/coordinate contract for criterion device methods."""

    value_returns: tuple[str, ...] = ("q",)
    value_grad_returns: tuple[str, ...] = ("q", "n", "q_p")
    value_grad_hess_returns: tuple[str, ...] = (
        "q",
        "n",
        "H_ss",
        "q_p",
        "n_p",
    )
    raw_voigt_order: tuple[str, ...] = RAW_TENSORIAL_VOIGT_ORDER
    gradient_representation: str = "tensor_gradient"
    hessian_stress_coordinates: str = "raw_stress_coordinates"
    q_p_definition: str = "explicit_dq_dpeeq_at_fixed_stress"
    n_p_definition: str = "explicit_dn_dpeeq_at_fixed_stress"
    orientation_owner: str = "outside_material_frame_criterion"
    dispatch: str = "compile_time_template"


CRITERION_DEVICE_CONTRACT = CriterionDeviceContract()


@dataclass(frozen=True)
class CriterionTraits:
    """Validated compile-time traits shared by host and Taichi criterion code."""

    pressure_insensitive: bool = True
    homogeneous_degree: int = 1
    associative: bool = True
    evolving: bool = False
    asymmetric: bool = False
    sigma_ref: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "pressure_insensitive",
            "associative",
            "evolving",
            "asymmetric",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool.")
        if type(self.homogeneous_degree) is not int:
            raise TypeError("homogeneous_degree must be int.")
        if self.homogeneous_degree <= 0:
            raise ValueError("homogeneous_degree must be positive.")
        if isinstance(self.sigma_ref, bool) or not isinstance(self.sigma_ref, (int, float)):
            raise TypeError("sigma_ref must be a finite positive real number.")
        if not isfinite(float(self.sigma_ref)) or self.sigma_ref <= 0.0:
            raise ValueError("sigma_ref must be a finite positive real number.")


@dataclass(frozen=True)
class CriterionSpec:
    """Immutable criterion table entry; ``implementation=None`` means not yet bound."""

    name: str
    traits: CriterionTraits
    implementation: type | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.name != self.name.lower():
            raise ValueError("CriterionSpec.name must be a non-empty lowercase string.")
        if self.implementation is not None:
            validate_criterion_type(self.implementation, expected=self)

    def bind(self, implementation: type) -> CriterionSpec:
        """Return a new spec bound to a validated concrete criterion class."""

        validate_criterion_type(implementation, expected=self)
        return replace(self, implementation=implementation)


_HOST_METHODS = ("validate_params", "make_param_type")
_DEVICE_METHODS = ("value", "value_grad", "value_grad_hess")
_RUNTIME_DISPATCH_MARKERS = ("criterion_id", "runtime_id", "model_id", "dispatch_id")
_FORBIDDEN_ORIENTATION_STATE = ("orientation", "orientation_matrix", "rotation_matrix")
_METHOD_PARAMETERS = {
    "validate_params": ("self", "params"),
    "make_param_type": ("self", "ti_type"),
    "value": ("self", "sigma", "peeq", "params"),
    "value_grad": ("self", "sigma", "peeq", "params"),
    "value_grad_hess": ("self", "sigma", "peeq", "params"),
}


def _traits_from_type(criterion_type: type) -> CriterionTraits:
    values: dict[str, Any] = {}
    for name in CriterionTraits.__dataclass_fields__:
        if not hasattr(criterion_type, name):
            raise TypeError(f"Criterion type is missing compile-time trait {name!r}.")
        values[name] = getattr(criterion_type, name)
    return CriterionTraits(**values)


def validate_criterion_type(criterion_type: type, *, expected: CriterionSpec | None = None) -> None:
    """Check a criterion class's methods, signatures, contract and traits without instantiating it."""

    if not isinstance(criterion_type, type):
        raise TypeError("criterion_type must be a class.")
    for marker in _RUNTIME_DISPATCH_MARKERS:
        if hasattr(criterion_type, marker):
            raise ValueError(
                f"Criterion runtime dispatch marker {marker!r} is forbidden; "
                "use a compile-time template object."
            )
    for state_name in _FORBIDDEN_ORIENTATION_STATE:
        if hasattr(criterion_type, state_name):
            raise ValueError(
                f"Criterion orientation state {state_name!r} is forbidden; "
                "orientation is owned outside the material-frame criterion."
            )
    for method_name in _HOST_METHODS:
        descriptor = getattr_static(criterion_type, method_name, None)
        if not isfunction(descriptor) or getattr(descriptor, "_is_taichi_function", False):
            raise TypeError(
                f"Criterion host method {method_name!r} must be an ordinary instance host function."
            )
        actual_parameters = tuple(signature(descriptor).parameters)
        expected_parameters = _METHOD_PARAMETERS[method_name]
        if actual_parameters != expected_parameters:
            raise TypeError(
                f"Criterion method {method_name!r} has signature parameters "
                f"{actual_parameters}; expected {expected_parameters}."
            )

    for method_name in _DEVICE_METHODS:
        descriptor = getattr_static(criterion_type, method_name, None)
        if (
            not isfunction(descriptor)
            or getattr(descriptor, "_is_taichi_function", None) is not True
        ):
            raise TypeError(
                f"Criterion device method {method_name!r} must be an ordinary "
                "instance Taichi function."
            )
        actual_parameters = tuple(signature(descriptor).parameters)
        expected_parameters = _METHOD_PARAMETERS[method_name]
        if actual_parameters != expected_parameters:
            raise TypeError(
                f"Criterion method {method_name!r} has signature parameters "
                f"{actual_parameters}; expected {expected_parameters}."
            )

    declared_contract = getattr(criterion_type, "device_contract", None)
    if declared_contract != CRITERION_DEVICE_CONTRACT:
        raise ValueError("Criterion type declares the wrong device contract.")

    actual_traits = _traits_from_type(criterion_type)
    if expected is not None and actual_traits != expected.traits:
        raise ValueError(
            f"Criterion traits do not match table entry {expected.name!r}: "
            f"actual={actual_traits!r}, expected={expected.traits!r}."
        )


def validate_parameter_mapping(
    params: Mapping[str, Any],
    *,
    required: Sequence[str] = (),
    optional: Sequence[str] = (),
) -> None:
    """Reject a parameter mapping with missing, unknown or non-string keys."""

    if not isinstance(params, Mapping):
        raise TypeError(f"Criterion params must be a mapping, got {type(params).__name__}.")
    required_names = tuple(required)
    optional_names = tuple(optional)
    if not all(isinstance(name, str) for name in (*required_names, *optional_names)):
        raise TypeError("Parameter schema names must be strings.")
    overlap = sorted(set(required_names) & set(optional_names))
    if overlap:
        raise ValueError(f"Parameter names cannot be both required and optional: {overlap}.")
    for label, names in (("required", required_names), ("optional", optional_names)):
        if len(names) != len(set(names)):
            raise ValueError(f"Parameter schema contains duplicate {label} names.")
    if not all(isinstance(name, str) for name in params):
        raise TypeError("Criterion parameter keys must be strings.")

    missing = sorted(set(required_names) - set(params))
    if missing:
        raise ValueError(f"Criterion params missing required keys: {missing}.")
    allowed = set(required_names) | set(optional_names)
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"Criterion params contain unknown keys: {unknown}.")


def criterion_param_values(criterion) -> tuple[float, ...] | None:
    """Return the host parameter row of ``criterion``, or ``None`` for a scalar carrier.

    A criterion with runtime parameters (Hill48, Yld2004, Yld2011) exposes ``param_row``
    in the order of its ``make_param_type`` vector, which is the
    ``CRITERION_PARAM_SCHEMAS`` layout. J2 and Nixon take a scalar placeholder.
    """

    row = getattr(criterion, "param_row", None)
    if row is None:
        return None
    return tuple(float(value) for value in row)


def make_criterion_param_field(criterion, ti_type):
    """Allocate the one-row (0-D) parameter field a criterion holder passes as ``params``.

    The field has the criterion's ``make_param_type(ti_type)`` and holds its host row,
    narrowed to ``ti_type``. A scalar-carrier criterion gets a 0-D scalar field holding
    zero. Values read from this field are not part of Taichi's kernel cache key, so a
    new row reuses the compiled kernel. The field dies with ``ti.reset()``.
    """

    import taichi as ti

    parameter_type = criterion.make_param_type(ti_type)
    row = criterion_param_values(criterion)
    if row is None and hasattr(parameter_type, "field"):
        raise TypeError(
            f"{type(criterion).__name__} declares a vector parameter type but no param_row."
        )
    if row is None:
        field = ti.field(ti_type, shape=())
        field[None] = 0.0
        return field
    field = parameter_type.field(shape=())
    field[None] = list(row)
    return field


def is_scalar_placeholder(params) -> bool:
    """Return whether a Taichi-scope ``params`` value is a scalar, at trace time.

    Holders use it to replace the conventional ``0.0`` placeholder with their own row.
    Call it inside ``ti.static``; it inspects the traced value, not its contents.
    """

    from taichi.lang.expr import Expr
    from taichi.lang.matrix import Matrix

    if isinstance(params, Matrix):
        return False
    if isinstance(params, Expr):
        return not params.ptr.is_tensor()
    return True


def bind_criterion(
    table: Mapping[str, CriterionSpec], name: str, implementation: type
) -> Mapping[str, CriterionSpec]:
    """Return a new immutable table with ``name`` bound to ``implementation``; the input is unchanged."""

    if name not in table:
        raise KeyError(f"Unknown criterion {name!r}. available={sorted(table)}")
    updated = dict(table)
    updated[name] = table[name].bind(implementation)
    return MappingProxyType(updated)


__all__ = [
    "CRITERION_DEVICE_CONTRACT",
    "RAW_TENSORIAL_VOIGT_ORDER",
    "CriterionDeviceContract",
    "CriterionProtocol",
    "CriterionSpec",
    "CriterionTraits",
    "bind_criterion",
    "criterion_param_values",
    "is_scalar_placeholder",
    "make_criterion_param_field",
    "validate_criterion_type",
    "validate_parameter_mapping",
]
