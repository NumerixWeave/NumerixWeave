"""Pure-Python registry of constitutive laws and integration bricks.

Entry points: ``register``, ``register_plasticity``, ``get``, ``list_laws``,
``table``, ``check_plasticity_parameters``. Taichi-free by design (INV-DG-1); a module-level singleton that only
``register`` and the ``*_for_tests`` helpers mutate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real

__all__ = [
    "LawSpec",
    "check_plasticity_parameters",
    "clear_registry_for_tests",
    "get",
    "list_kinds",
    "list_laws",
    "register",
    "register_plasticity",
    "restore_registry_for_tests",
    "snapshot_registry_for_tests",
    "table",
]

_VALID_KINDS: tuple[str, ...] = (
    "plasticity",
    "finite_strain",
    "hyperelastic",
    "damage",
    "eos",
    "brick",
)


@dataclass(frozen=True)
class LawSpec:
    """Metadata for one registered law or brick.

    ``required`` is the positional material-parameter contract. ``generated``
    marks laws built against the ``mechdsl-lawgen`` contract; those carry the
    generator-input ``source_hash`` and a ``contract`` id (e.g.
    ``"J2_isothermal_v1"``), both ``None`` for hand-written laws.
    """

    name: str
    kind: str
    cls: type
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    generated: bool = False
    source_hash: str | None = None
    contract: str | None = None


_REGISTRY: dict[str, dict[str, LawSpec]] = {k: {} for k in _VALID_KINDS}


def list_kinds() -> list[str]:
    """Return the valid kind bucket names in canonical order."""
    return list(_VALID_KINDS)


def register(spec: LawSpec) -> None:
    """Register ``spec``.

    Raises:
        ValueError: unknown ``spec.kind``, or ``spec.name`` already registered
            in that kind (existing entries are never overwritten).
    """
    if spec.kind not in _REGISTRY:
        available = list_kinds()
        raise ValueError(f"Unknown law kind {spec.kind!r}. available={available}")
    if spec.name in _REGISTRY[spec.kind]:
        available = list_laws(spec.kind)
        raise ValueError(
            f"Duplicate {spec.kind} law {spec.name!r} already registered. Available: {available}"
        )
    _REGISTRY[spec.kind][spec.name] = spec


def register_plasticity(
    name: str,
    cls: type,
    required: Sequence[str] = (),
    optional: Sequence[str] = (),
    generated: bool = False,
    source_hash: str | None = None,
    contract: str | None = None,
) -> None:
    """Build a ``kind="plasticity"`` :class:`LawSpec` and register it (not a decorator)."""
    spec = LawSpec(
        name=name,
        kind="plasticity",
        cls=cls,
        required=tuple(required),
        optional=tuple(optional),
        generated=generated,
        source_hash=source_hash,
        contract=contract,
    )
    register(spec)


def get(kind: str, name: str) -> LawSpec:
    """Return the :class:`LawSpec` registered under (*kind*, *name*).

    Raises:
        KeyError: unknown kind or name; the message lists what is available.
    """
    if kind not in _REGISTRY:
        available = list_kinds()
        raise KeyError(f"Unknown law kind {kind!r}. available={available}")
    bucket = _REGISTRY[kind]
    if name not in bucket:
        available = list_laws(kind)
        raise KeyError(f"Unknown {kind} law {name!r}. available={available}")
    return bucket[name]


def list_laws(kind: str) -> list[str]:
    """Return the sorted law names registered under *kind* (KeyError if unknown)."""
    if kind not in _REGISTRY:
        available = list_kinds()
        raise KeyError(f"Unknown law kind {kind!r}. available={available}")
    return sorted(_REGISTRY[kind])


def table(kind: str) -> dict[str, type]:
    """Return a snapshot ``{name: cls}`` of the laws of *kind* (KeyError if unknown)."""
    if kind not in _REGISTRY:
        available = list_kinds()
        raise KeyError(f"Unknown law kind {kind!r}. available={available}")
    return {name: spec.cls for name, spec in _REGISTRY[kind].items()}


def check_plasticity_parameters(name: str, params: Mapping[str, object]) -> dict[str, float]:
    """Check a flat parameter mapping against the names a plasticity law declares.

    Returns the mapping as ``{name: float}``. Only laws that declare their parameter names
    (``required``/``optional`` in the registry, which the generated laws take from their
    manifest) can be checked. Every value must be a finite real scalar, so a law whose
    declared parameter is a table or a string cannot be filled through this check. Value
    ranges are not checked: the registry carries no bounds.

    Raises:
        ValueError: unknown law (the message lists the registered ones), a law that declares
            no parameter names, unknown or missing names, or a non-finite value.
        TypeError: a non-mapping, or a value that is a bool or not a real number.
    """
    try:
        spec = get("plasticity", name)
    except KeyError:
        raise ValueError(
            f"Unknown plasticity law {name!r}. Available: {list_laws('plasticity')}"
        ) from None
    declared = spec.required + spec.optional
    if not declared:
        raise ValueError(
            f"Plasticity law {name!r} declares no parameter names, so a parameter mapping "
            "cannot be checked against it."
        )
    if not isinstance(params, Mapping):
        raise TypeError(
            f"Parameters of plasticity law {name!r} must be a mapping; got {type(params).__name__}."
        )
    unknown = sorted(str(key) for key in params if key not in declared)
    if unknown:
        raise ValueError(
            f"Unknown parameter(s) {unknown} for plasticity law {name!r}; "
            f"required={list(spec.required)}, optional={list(spec.optional)}."
        )
    missing = [key for key in spec.required if key not in params]
    if missing:
        raise ValueError(
            f"Missing required parameter(s) {missing} for plasticity law {name!r}; "
            f"required={list(spec.required)}, optional={list(spec.optional)}."
        )
    checked: dict[str, float] = {}
    for key in declared:
        if key not in params:
            continue
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                f"Parameter {key!r} of plasticity law {name!r} must be a real scalar; got "
                f"{type(value).__name__} ({value!r})."
            )
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(
                f"Parameter {key!r} of plasticity law {name!r} must be finite; got {number!r}."
            )
        checked[key] = number
    return checked


def clear_registry_for_tests() -> None:
    """Empty all registry buckets. Test isolation only."""
    for bucket in _REGISTRY.values():
        bucket.clear()


def snapshot_registry_for_tests() -> dict[str, dict[str, LawSpec]]:
    """Return a per-bucket copy for :func:`restore_registry_for_tests`. Test isolation only."""
    return {kind: dict(bucket) for kind, bucket in _REGISTRY.items()}


def restore_registry_for_tests(snapshot: dict[str, dict[str, LawSpec]]) -> None:
    """Restore a :func:`snapshot_registry_for_tests` result in place. Test isolation only."""
    for kind, bucket in _REGISTRY.items():
        bucket.clear()
        bucket.update(snapshot.get(kind, {}))
