"""Field-keyed boundary-condition schema (config version 2): :class:`BCConfig`.

Each model state field gets a :class:`FieldBCConfig` of per-face :class:`FaceBCConfig`;
Dirichlet faces carry a constant component vector. Model- and dimension-aware checks run
in ``SimConfig``. ``FieldBCConfig.uniform(kind, ndim)`` is the programmatic shorthand.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

FaceName = Literal["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]
BCKind = Literal["periodic", "neumann", "dirichlet"]

_AXIS_FACES: tuple[tuple[FaceName, FaceName], ...] = (
    ("x_min", "x_max"),
    ("y_min", "y_max"),
    ("z_min", "z_max"),
)


class FaceBCConfig(BaseModel):
    """Boundary policy and optional constant vector for one domain face."""

    model_config = ConfigDict(extra="forbid")

    kind: BCKind
    value: list[float] | None = None

    @model_validator(mode="after")
    def _validate_value(self) -> FaceBCConfig:
        """Require finite vectors only for Dirichlet faces."""
        if self.kind == "dirichlet":
            if self.value is None or not self.value:
                raise ValueError("Dirichlet faces require a non-empty vector 'value'.")
            if not all(math.isfinite(component) for component in self.value):
                raise ValueError("Dirichlet face 'value' components must all be finite.")
        elif self.value is not None:
            raise ValueError(f"{self.kind.capitalize()} faces must not define 'value'.")
        return self


class FieldBCConfig(BaseModel):
    """Per-face boundary policy for one model state field.

    Faces are optional at this layer because the active set depends on the
    resolved grid dimensionality. :class:`SimConfig` validates completeness and
    rejects z faces in 2-D after that context is available.
    """

    model_config = ConfigDict(extra="forbid")

    x_min: FaceBCConfig | None = None
    x_max: FaceBCConfig | None = None
    y_min: FaceBCConfig | None = None
    y_max: FaceBCConfig | None = None
    z_min: FaceBCConfig | None = None
    z_max: FaceBCConfig | None = None

    @model_validator(mode="after")
    def _validate_periodic_pairs(self) -> FieldBCConfig:
        """Require periodic faces to occur in complete axis pairs."""
        for lower_name, upper_name in _AXIS_FACES:
            lower = getattr(self, lower_name)
            upper = getattr(self, upper_name)
            lower_periodic = lower is not None and lower.kind == "periodic"
            upper_periodic = upper is not None and upper.kind == "periodic"
            if lower_periodic != upper_periodic:
                raise ValueError(
                    "Periodic faces must come in matched axis pairs: "
                    f"{lower_name} and {upper_name}."
                )
        return self

    @classmethod
    def uniform(
        cls,
        kind: BCKind,
        ndim: Literal[2, 3],
        *,
        value: Sequence[float] | None = None,
    ) -> FieldBCConfig:
        """Build one policy on every face active in ``ndim`` dimensions."""
        face = {"kind": kind, "value": list(value) if value is not None else None}
        names = ("x_min", "x_max", "y_min", "y_max")
        if ndim == 3:
            names += ("z_min", "z_max")
        return cls.model_validate({name: dict(face) for name in names})

    @property
    def periodic_axes(self) -> tuple[int, ...]:
        """Return axes whose two configured faces are periodic."""
        result: list[int] = []
        for axis, (lower_name, upper_name) in enumerate(_AXIS_FACES):
            lower = getattr(self, lower_name)
            upper = getattr(self, upper_name)
            if (
                lower is not None
                and upper is not None
                and lower.kind == "periodic"
                and upper.kind == "periodic"
            ):
                result.append(axis)
        return tuple(result)

    def has_dirichlet(self) -> bool:
        """Return whether any configured face has a Dirichlet policy."""
        return any(
            face is not None and face.kind == "dirichlet"
            for face in (getattr(self, name) for pair in _AXIS_FACES for name in pair)
        )


class BCConfig(BaseModel):
    """Boundary policies keyed by model state-field name."""

    model_config = ConfigDict(extra="forbid")

    fields: dict[str, FieldBCConfig] = Field(default_factory=dict)

    def has_dirichlet(self) -> bool:
        """Return whether any state field contains a Dirichlet face."""
        return any(field.has_dirichlet() for field in self.fields.values())

    def _legacy_empty_face(self, face_name: FaceName) -> BCKind:
        """Flat ``bc.<face>`` view, valid only for the empty all-periodic ``BCConfig()``.

        These are properties, not Pydantic fields, so flat schema-v1 input is still rejected.
        """
        if self.fields:
            raise AttributeError(
                f"Flat runtime face access {face_name!r} is available only for "
                "the empty all-periodic BCConfig compatibility path."
            )
        return "periodic"

    @property
    def x_min(self) -> BCKind:
        return self._legacy_empty_face("x_min")

    @property
    def x_max(self) -> BCKind:
        return self._legacy_empty_face("x_max")

    @property
    def y_min(self) -> BCKind:
        return self._legacy_empty_face("y_min")

    @property
    def y_max(self) -> BCKind:
        return self._legacy_empty_face("y_max")

    @property
    def z_min(self) -> BCKind:
        return self._legacy_empty_face("z_min")

    @property
    def z_max(self) -> BCKind:
        return self._legacy_empty_face("z_max")


__all__ = [
    "BCConfig",
    "BCKind",
    "FaceBCConfig",
    "FaceName",
    "FieldBCConfig",
]
