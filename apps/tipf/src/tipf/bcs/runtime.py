"""Compiled and field-bound boundary-condition runtime.

``BoundaryPlan`` owns only policy/topology state and can therefore be compiled
before a model exists. ``bind`` validates a complete model field mapping before
allocating any lifting state, then returns a separate ``BoundBoundaryPlan``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any

import taichi as ti

from tipf.bcs.apply import DirichletApplicator
from tipf.bcs.neighbor_builder import build_field_neighbor_maps
from tipf.bcs.schema import BCConfig, FieldBCConfig

_FACE_NAMES_2D = ("x_min", "x_max", "y_min", "y_max")
_FACE_NAMES_3D = (*_FACE_NAMES_2D, "z_min", "z_max")


@dataclass(frozen=True)
class _CompiledField:
    """Immutable policy, arity, and topology for one named model field."""

    name: str
    components: int
    face_codes: tuple[str, ...]
    face_values: tuple[tuple[float, ...] | None, ...]
    neighbor_map: Any


@dataclass(frozen=True)
class BoundaryPlan:
    """Immutable boundary policy compiled independently of model state."""

    grid: Any
    dtype: ti.DataType
    compiled_fields: tuple[_CompiledField, ...]

    @classmethod
    def compile(
        cls,
        bc: BCConfig,
        specs: Sequence[Any],
        grid: Any,
        dtype: ti.DataType,
    ) -> BoundaryPlan:
        """Compile validated policies and fill topology maps before allocation."""
        if not isinstance(bc, BCConfig):
            raise TypeError(f"bc must be BCConfig, got {type(bc).__name__}.")
        if dtype not in (ti.f32, ti.f64):
            raise TypeError(f"BoundaryPlan dtype must be f32 or f64, got {dtype}.")

        ndim = len(grid.d_size)
        if ndim not in (2, 3):
            raise ValueError(f"BoundaryPlan requires a 2-D or 3-D grid, got {ndim}-D.")
        face_names = _FACE_NAMES_2D if ndim == 2 else _FACE_NAMES_3D

        resolved_specs = tuple(specs)
        names = tuple(spec.name for spec in resolved_specs)
        if not names or any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("Boundary field specs must have unique non-empty names.")
        if "phis" not in names:
            raise ValueError("Boundary field specs must include the primary field 'phis'.")

        expected_names = set(names)
        configured_names = set(bc.fields)
        if configured_names and configured_names != expected_names:
            raise ValueError(
                "Boundary policy field names do not match specs: "
                f"expected {sorted(expected_names)!r}, got {sorted(configured_names)!r}."
            )
        policies = {
            name: (bc.fields[name] if configured_names else FieldBCConfig.uniform("periodic", ndim))
            for name in names
        }
        for spec in resolved_specs:
            if not isinstance(spec.components, int) or isinstance(spec.components, bool):
                raise TypeError(
                    f"Boundary spec {spec.name!r} components must be resolved to an integer."
                )
            if spec.components < 1:
                raise ValueError(f"Boundary spec {spec.name!r} components must be positive.")
            policy = policies[spec.name]
            missing = [name for name in face_names if getattr(policy, name) is None]
            if missing:
                raise ValueError(
                    f"Boundary policy for {spec.name!r} is missing active faces: {missing!r}."
                )
            for face_name in face_names:
                face = getattr(policy, face_name)
                if face.kind == "dirichlet" and len(face.value) != spec.components:
                    raise ValueError(
                        f"Boundary policy for {spec.name!r} face {face_name!r} has "
                        f"{len(face.value)} values; expected {spec.components}."
                    )
        maps = build_field_neighbor_maps(grid, policies, primary_field="phis")

        compiled: list[_CompiledField] = []
        for spec in resolved_specs:
            policy = policies[spec.name]
            faces = tuple(getattr(policy, name) for name in face_names)
            compiled.append(
                _CompiledField(
                    name=spec.name,
                    components=spec.components,
                    face_codes=tuple(face.kind for face in faces),
                    face_values=tuple(
                        None if face.value is None else tuple(face.value) for face in faces
                    ),
                    neighbor_map=maps[spec.name],
                )
            )
        return cls(grid=grid, dtype=dtype, compiled_fields=tuple(compiled))

    def neighbor_map(self, field_name: str):
        """Return the prefilled map compiled for ``field_name``."""
        return self._field(field_name).neighbor_map

    def face_codes(self, field_name: str) -> tuple[str, ...]:
        """Return the per-face policy codes for ``field_name``, ordered ``x_min, x_max, y_min, y_max[, z_min, z_max]``.

        Raises:
            KeyError: unknown field.
        """
        return self._field(field_name).face_codes

    def policy(self, field_name: str) -> FieldBCConfig:
        """Return the resolved ``FieldBCConfig`` (kinds and Dirichlet values) for ``field_name``.

        Raises:
            KeyError: unknown field.
        """
        return self._policy(self._field(field_name))

    def bind(self, fields: Mapping[str, ti.Field]) -> BoundBoundaryPlan:
        """Validate all model fields, then allocate field-dependent state."""
        supplied = set(fields)
        expected = {item.name for item in self.compiled_fields}
        if supplied != expected:
            raise ValueError(
                "Bound field names do not match compiled field names: "
                f"expected {sorted(expected)!r}, got {sorted(supplied)!r}."
            )

        # Complete the validation pass before constructing an applicator: its
        # constructor allocates and initializes device-side lifting state.
        for item in self.compiled_fields:
            field = fields[item.name]
            shape = tuple(field.shape)
            if shape != tuple(self.grid.d_size):
                raise ValueError(
                    f"Bound field {item.name!r} shape {shape} does not match "
                    f"grid shape {tuple(self.grid.d_size)}."
                )
            rows = int(getattr(field, "n", 1))
            columns = int(getattr(field, "m", 1))
            if columns != 1 or rows != item.components:
                raise ValueError(
                    f"Bound field {item.name!r} components are {rows}x{columns}; "
                    f"expected {item.components}."
                )
            if field.dtype != self.dtype:
                raise TypeError(
                    f"Bound field {item.name!r} dtype {field.dtype} does not match "
                    f"compiled dtype {self.dtype}."
                )

        bound_fields = MappingProxyType(dict(fields))
        states: list[_BoundField] = []
        for item in self.compiled_fields:
            field = bound_fields[item.name]
            applicator = None
            scratch = None
            if "dirichlet" in item.face_codes:
                applicator = DirichletApplicator(self._policy(item), self.grid, {item.name: field})
                if item.components == 1:
                    scratch = ti.field(dtype=self.dtype, shape=self.grid.d_size)
                else:
                    scratch = ti.Vector.field(
                        item.components, dtype=self.dtype, shape=self.grid.d_size
                    )
            states.append(_BoundField(item, applicator, scratch))
        return BoundBoundaryPlan(self, bound_fields, tuple(states))

    def _field(self, field_name: str) -> _CompiledField:
        for item in self.compiled_fields:
            if item.name == field_name:
                return item
        raise KeyError(f"Unknown boundary field {field_name!r}.")

    def _policy(self, item: _CompiledField) -> FieldBCConfig:
        """Rebuild a validated policy from the immutable face snapshot."""
        names = _FACE_NAMES_2D if len(self.grid.d_size) == 2 else _FACE_NAMES_3D
        return FieldBCConfig.model_validate(
            {
                name: {"kind": kind, "value": None if value is None else list(value)}
                for name, kind, value in zip(names, item.face_codes, item.face_values, strict=True)
            }
        )


@dataclass(frozen=True)
class _BoundField:
    """Field-dependent state kept outside the immutable compiled plan."""

    compiled: _CompiledField
    applicator: DirichletApplicator | None
    lift_scratch: Any | None


@dataclass(frozen=True)
class BoundBoundaryPlan:
    """Validated model fields plus optional device-side lifting state."""

    plan: BoundaryPlan
    fields: Mapping[str, ti.Field]
    _states: tuple[_BoundField, ...]

    def neighbor_map(self, field_name: str):
        """Return the map selected during compilation."""
        return self.plan.neighbor_map(field_name)

    def prescribed_field(self, field_name: str):
        """Return prescribed values ``g``, or ``None`` on the fast path."""
        applicator = self._state(field_name).applicator
        return None if applicator is None else applicator.g

    def free_mask(self, field_name: str):
        """Return the integer free mask, or ``None`` on the fast path."""
        applicator = self._state(field_name).applicator
        return None if applicator is None else applicator.free_mask

    def lift_scratch(self, field_name: str):
        """Return preallocated floating lift scratch, when required."""
        return self._state(field_name).lift_scratch

    def project_free(self, source, destination, *, field_name: str = "phis") -> None:
        """Apply the field's free projector without host synchronization."""
        applicator = self._state(field_name).applicator
        if applicator is None:
            destination.copy_from(source)
        else:
            applicator.project_free(source, destination)

    def recover(self, correction, destination, *, field_name: str = "phis") -> None:
        """Recover physical state as ``P(correction) + g``."""
        applicator = self._state(field_name).applicator
        if applicator is None:
            destination.copy_from(correction)
        else:
            applicator.recover(correction, destination)

    def writeback(self, target=None, *, field_name: str = "phis") -> None:
        """Write exact Dirichlet slabs to bound or strategy-owned state."""
        state = self._state(field_name)
        if state.applicator is None:
            return
        if target is None or target is self.fields[field_name]:
            state.applicator.apply()
        else:
            state.applicator.apply_to(target)

    def initial_writeback(self) -> None:
        """Apply exact slabs after model initialization."""
        self.final_writeback()

    def final_writeback(self, fields: Mapping[str, ti.Field] | None = None) -> None:
        """Apply all configured slabs to bound or strategy-owned fields."""
        targets = self.fields if fields is None else fields
        if set(targets) != set(self.fields):
            raise ValueError("Writeback field names must match the bound field names exactly.")
        for state in self._states:
            self.writeback(targets[state.compiled.name], field_name=state.compiled.name)

    def lifted_operator(
        self,
        base_operator: Any,
        *,
        field_name: str = "phis",
        factory: Callable[[Any, Callable[..., None], Callable[..., None], Any], Any] | None = None,
    ) -> Any:
        """Build a solver-specific lifted operator, preserving fast-path identity."""
        state = self._state(field_name)
        if state.applicator is None:
            return base_operator
        if factory is None:
            raise TypeError("A lifted-operator factory is required for a Dirichlet field.")
        project_free = partial(self.project_free, field_name=field_name)
        recover = partial(self.recover, field_name=field_name)
        return factory(base_operator, project_free, recover, state.lift_scratch)

    @property
    def scheduled_writeback_launches(self) -> int:
        """Number of kernels scheduled by one all-field writeback hook."""
        return sum(
            state.applicator.writeback_launches_per_field
            for state in self._states
            if state.applicator is not None
        )

    def floating_fields(self) -> dict[str, ti.Field]:
        """Return every plan-owned floating field for precision validation."""
        result: dict[str, ti.Field] = {}
        prefix = "tipf.bcs.runtime.BoundBoundaryPlan"
        for state in self._states:
            name = state.compiled.name
            if state.applicator is not None:
                result[f"{prefix}.{name}.g"] = state.applicator.g
                result[f"{prefix}.{name}.lift_scratch"] = state.lift_scratch
        return result

    def _state(self, field_name: str) -> _BoundField:
        for state in self._states:
            if state.compiled.name == field_name:
                return state
        raise KeyError(f"Unknown boundary field {field_name!r}.")


__all__ = ["BoundBoundaryPlan", "BoundaryPlan"]
