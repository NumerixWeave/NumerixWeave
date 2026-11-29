"""Model registry: ``physics.model`` name -> model type and declared capabilities.

:func:`preregister` records capabilities and lazy-import coordinates without importing,
so SimConfig validation stays Taichi-free; :func:`register_model` registers a class
eagerly; :func:`resolve` imports and caches the class on first use and is the only
model-construction path used by ``UnifiedSimManager``.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class BoundaryFieldSpec:
    """Taichi-free metadata for a model field that may receive boundaries.

    ``components`` is a literal count or the name of a :class:`ModelCapabilities` arity
    attribute, so config validation resolves field arity without importing the model.
    """

    name: str
    components: int | Literal["n_phases", "n_species"]
    simplex: bool = False
    unit_interval: bool = False


@dataclass(frozen=True)
class ModelCapabilities:
    """Declared capabilities of a registered phase-field model.

    ``n_phases`` / ``n_species``: ``None`` accepts any arity from ``materials``, an int pins it.
    ``supports_anisotropy`` gates ``physics.anisotropy.kind != "isotropic"``.
    ``initial_conditions`` lists the selectable ``physics.initial_condition`` names.
    ``isothermal`` means the model seeds a temperature field from ``physics.temperature``
    (athermal models reject that key).
    """

    n_phases: int | None = None
    n_species: int | None = None
    supports_anisotropy: bool = True
    boundary_fields: tuple[BoundaryFieldSpec, ...] = ()
    initial_conditions: tuple[str, ...] = ()
    default_initial_condition: str | None = None
    isothermal: bool = False


@dataclass(frozen=True)
class _LazySpec:
    """Deferred-import coordinates of a model class."""

    module: str
    attr: str


_TYPES: dict[str, type] = {}
_CAPABILITIES: dict[str, ModelCapabilities] = {}
_LAZY: dict[str, _LazySpec] = {}


def register_model(name: str, *, capabilities: ModelCapabilities | None = None):
    """Class decorator registering a model class under ``name``.

    Re-registering the same class is a no-op.

    Raises:
        ValueError: ``name`` is already registered to a different class.
    """

    def _decorator(cls: type) -> type:
        existing = _TYPES.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Model name {name!r} is already registered to "
                f"{existing.__module__}.{existing.__qualname__}; cannot "
                f"re-register it to {cls.__module__}.{cls.__qualname__}. "
                "Model names must be unique."
            )
        _TYPES[name] = cls
        _CAPABILITIES[name] = capabilities if capabilities is not None else ModelCapabilities()
        return cls

    return _decorator


def preregister(
    name: str,
    *,
    module: str,
    attr: str,
    capabilities: ModelCapabilities | None = None,
) -> None:
    """Record ``name``'s capabilities and lazy-import coordinates without importing."""
    _LAZY[name] = _LazySpec(module=module, attr=attr)
    _CAPABILITIES[name] = capabilities if capabilities is not None else ModelCapabilities()


def resolve(name: str) -> type:
    """Return the model type for ``name``, importing a pre-registered module on first use.

    Raises:
        ValueError: unknown name; the message lists the registered names.
    """
    cls = _TYPES.get(name)
    if cls is not None:
        return cls

    spec = _LAZY.get(name)
    if spec is not None:
        module = importlib.import_module(spec.module)
        cls = getattr(module, spec.attr)
        _TYPES[name] = cls
        return cls

    raise _unknown_model_error(name)


def capabilities_of(name: str) -> ModelCapabilities:
    """Return the declared capabilities for ``name`` without importing its module.

    Raises:
        ValueError: unknown name.
    """
    caps = _CAPABILITIES.get(name)
    if caps is not None:
        return caps
    raise _unknown_model_error(name)


def registered_names() -> list[str]:
    """Return every registered model name (eager and pre-registered), sorted."""
    return sorted(set(_TYPES) | set(_LAZY))


def isothermal_names() -> list[str]:
    """Return the registered names whose capabilities declare ``isothermal``, sorted."""
    return [name for name in registered_names() if _CAPABILITIES[name].isothermal]


def _unknown_model_error(name: str) -> ValueError:
    names = registered_names()
    available = ", ".join(names) if names else "<none registered>"
    return ValueError(
        f"Unknown phase-field model {name!r}. Registered models: {available}. "
        "Register a new model with @tipf.Models.registry.register_model(name, "
        "capabilities=...) applied to the model class, or "
        "tipf.Models.registry.preregister(name, module=..., attr=..., "
        "capabilities=...) for a lazily-imported model."
    )


__all__ = [
    "BoundaryFieldSpec",
    "ModelCapabilities",
    "capabilities_of",
    "isothermal_names",
    "preregister",
    "register_model",
    "registered_names",
    "resolve",
]
