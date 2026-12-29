"""Pure-Python registry of constitutive laws and integration bricks.

Entry points: ``register``, ``register_plasticity``, ``get``, ``list_laws``,
``table``, ``check_plasticity_parameters``. Laws with their own state (``UserLaw_v1``
descriptions) live in a separate bucket: ``register_law``, ``get_law``, ``list_law_names``;
the last two also cover laws of installed packages. Taichi-free by design (INV-DG-1); a
module-level singleton that only ``register`` and the ``*_for_tests`` helpers mutate.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real

__all__ = [
    "LawSpec",
    "check_plasticity_parameters",
    "clear_registry_for_tests",
    "get",
    "get_law",
    "list_kinds",
    "list_law_names",
    "list_laws",
    "register",
    "register_law",
    "register_plasticity",
    "registered_law_names",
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

# Law descriptions (``UserLaw_v1``), by name. Separate from the kinds above: a name here
# may also exist in the ``plasticity`` bucket (``Chaboche`` does).
_LAWS: dict[str, object] = {}
_LAW_BUCKET = "law"
_LAW_CONTRACTS = ("UserLaw_v1",)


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


def register_law(spec: object) -> None:
    """Register a law description: ``contract``, ``name``, ``version``, ``resolve``, ``build``.

    Raises:
        ValueError: unknown contract, empty name or version, ``resolve`` or ``build``
            missing, or a name already registered.

    Warns when the name hides a law of an installed package.
    """
    contract = getattr(spec, "contract", None)
    if contract not in _LAW_CONTRACTS:
        raise ValueError(f"Law contract {contract!r} is not one of {list(_LAW_CONTRACTS)}.")
    name = getattr(spec, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"A law needs a non-empty name; got {name!r}.")
    version = getattr(spec, "version", None)
    if not isinstance(version, str) or not version:
        raise ValueError(f"Law {name!r} needs a non-empty version string; got {version!r}.")
    missing = [m for m in ("resolve", "build") if not callable(getattr(spec, m, None))]
    if missing:
        raise ValueError(f"Law {name!r} has no callable {' or '.join(missing)}.")
    if name in _LAWS:
        raise ValueError(
            f"Duplicate law {name!r} already registered. Available: {list_law_names()}"
        )
    _LAWS[name] = spec

    from .user_law import packages

    hidden = packages.offered_by(name)
    if hidden:
        warnings.warn(
            f"The registered law {name!r} hides the law of the same name installed by {hidden}.",
            stacklevel=2,
        )


def get_law(name: str) -> object:
    """Return the law description called *name*: a registered one, else an installed one.

    A registered law is returned without looking at installed packages. An installed law
    is checked statically before its first use in a process (``ticonstit.user_law.packages``).

    Raises:
        KeyError: no such law; the message lists the available ones.
        UserLawError: an installed package offers the law but it cannot be used; the message
            names the distribution and every problem.
    """
    if name in _LAWS:
        return _LAWS[name]
    from .user_law.packages import installed_law

    spec = installed_law(name)
    if spec is None:
        raise KeyError(f"Unknown law {name!r}. available={list_law_names()}")
    return spec


def registered_law_names() -> list[str]:
    """Return the sorted names given to ``register_law``, without installed packages."""
    return sorted(_LAWS)


def list_law_names() -> list[str]:
    """Return the sorted names of all laws that ``get_law`` returns, installed ones included.

    An installed law that is refused is left out; ``get_law`` with its name, or
    ``python -m ticonstit.user_law.check --list``, says why.
    """
    from .user_law.packages import installed_law_names

    return sorted({*_LAWS, *installed_law_names()})


def clear_registry_for_tests() -> None:
    """Empty all registry buckets. Test isolation only."""
    for bucket in _REGISTRY.values():
        bucket.clear()
    _LAWS.clear()


def snapshot_registry_for_tests() -> dict[str, dict[str, object]]:
    """Return a per-bucket copy for :func:`restore_registry_for_tests`. Test isolation only."""
    snapshot: dict[str, dict[str, object]] = {kind: dict(b) for kind, b in _REGISTRY.items()}
    snapshot[_LAW_BUCKET] = dict(_LAWS)
    return snapshot


def restore_registry_for_tests(snapshot: dict[str, dict[str, object]]) -> None:
    """Restore a :func:`snapshot_registry_for_tests` result in place. Test isolation only."""
    for kind, bucket in _REGISTRY.items():
        bucket.clear()
        bucket.update(snapshot.get(kind, {}))  # type: ignore[arg-type]
    _LAWS.clear()
    _LAWS.update(snapshot.get(_LAW_BUCKET, {}))
