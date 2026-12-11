"""Host-side construction contracts (``*_v1`` protocols) for registered complete behaviours.

The contract string is the runtime discriminator; ``BehaviourCompatibility`` is checked
before any Taichi kernel materializes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Protocol

EVP_BEHAVIOUR_CONTRACT = "EVPBehaviour_v1"
FINITE_STRAIN_BEHAVIOUR_CONTRACT = "FiniteStrainBehaviour_v1"
SPATIAL_POROUS_BEHAVIOUR_CONTRACT = "SpatialPorousBehaviour_v1"


@dataclass(frozen=True)
class BehaviourCompatibility:
    """Declarative compatibility metadata for a complete behaviour brick."""

    criteria: frozenset[str]
    requires_stress_model: bool = True
    requires_hardening: bool = False

    def __post_init__(self) -> None:
        normalized = frozenset(str(name).lower() for name in self.criteria)
        object.__setattr__(self, "criteria", normalized)


class EVPBehaviour_v1(Protocol):
    """Construction contract for a small-strain EVP behaviour brick."""

    compatibility: ClassVar[BehaviourCompatibility]

    def __init__(self, *, stress_model: object, criterion: object, context: object) -> None:
        """Construct from already-normalized constitutive components."""


class FiniteStrainBehaviour_v1(Protocol):
    """Construction contract for a finite-strain behaviour brick."""

    compatibility: ClassVar[BehaviourCompatibility]

    def __init__(
        self,
        *,
        model_config: object,
        criterion: object,
        hardening: object,
        context: object,
    ) -> None:
        """Construct from already-normalized constitutive components."""


class SpatialPorousBehaviour_v1(Protocol):
    """Spatial-Cauchy porous (generalized GTN) behaviour; orientation and PF damage come from outside."""

    compatibility: ClassVar[BehaviourCompatibility]

    def __init__(
        self,
        *,
        criterion: object,
        hardening: object,
        elastic: object,
        params: object,
        coupling: object,
        context: object,
    ) -> None:
        """Compose already-constructed components, without material parsing."""


__all__ = [
    "EVP_BEHAVIOUR_CONTRACT",
    "FINITE_STRAIN_BEHAVIOUR_CONTRACT",
    "SPATIAL_POROUS_BEHAVIOUR_CONTRACT",
    "BehaviourCompatibility",
    "EVPBehaviour_v1",
    "FiniteStrainBehaviour_v1",
    "SpatialPorousBehaviour_v1",
]


def component_name(component: object, *, role: str) -> str:
    """Lower-case model name of a normalized behaviour component (``str``, mapping or object).

    Reads ``model`` then ``name``; raises ``ValueError`` naming ``role`` when neither exists.
    """
    if isinstance(component, str):
        return component.lower()
    if isinstance(component, Mapping):
        value = component.get("model", component.get("name"))
        if value is not None:
            return str(value).lower()
    for attribute in ("model", "name"):
        value = getattr(component, attribute, None)
        if value is not None:
            return str(value).lower()
    raise ValueError(f"Normalized {role} component must expose a model or name.")
