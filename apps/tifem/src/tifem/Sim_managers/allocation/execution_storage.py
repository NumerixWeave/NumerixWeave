"""Simulation-owned scratch for operator execution."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import Any

import numpy as np
import taichi as ti


@dataclass(frozen=True)
class CompactGPView:
    """A GP block mapped between its native rows and original element IDs."""

    field_names: tuple[str, ...]
    original_ids: np.ndarray
    original_rows: np.ndarray
    storage_rows: np.ndarray
    original_to_storage: Any

    @classmethod
    def from_permuted_map(
        cls,
        field_names: tuple[str, ...],
        permuted_to_storage: np.ndarray,
        permuted_to_original: np.ndarray,
    ) -> CompactGPView:
        """Bind compact GP storage to the original elements that own its rows."""
        original_to_storage = np.empty_like(permuted_to_storage)
        original_to_storage[permuted_to_original] = permuted_to_storage
        original_ids = np.flatnonzero(original_to_storage >= 0)
        original_rows = original_to_storage[original_ids]
        storage_rows = np.empty_like(original_rows)
        storage_rows[original_rows] = np.arange(len(original_rows))
        for array in (original_ids, original_rows, storage_rows):
            array.setflags(write=False)
        device_map = ti.field(ti.i32, shape=original_to_storage.shape)
        device_map.from_numpy(original_to_storage)
        return cls(field_names, original_ids, original_rows, storage_rows, device_map)

    def to_original(self, data: np.ndarray) -> np.ndarray:
        """Order active GP rows by original element ID."""
        return data[self.original_rows]

    def from_original(self, data: np.ndarray) -> np.ndarray:
        """Restore active GP rows to their native storage order."""
        return data[self.storage_rows]


@dataclass(frozen=True)
class TLAssemblyScratch:
    """Original-order material tangent and PK2 stress at every bulk Gauss point.

    Grouped operators share these fields during serialized assembly. Each group
    must read and write only its own element rows.
    """

    shape: tuple[int, int]
    dtype: Any
    cmat: Any
    spk2: Any

    @classmethod
    def allocate(cls, shape: tuple[int, int], dtype: Any) -> TLAssemblyScratch:
        """Allocate the two scratch fields before assembly kernels materialize."""
        return cls(
            shape=shape,
            dtype=dtype,
            cmat=ti.Matrix.field(6, 6, dtype, shape=shape),
            spk2=ti.Matrix.field(3, 3, dtype, shape=shape),
        )

    def require_layout(self, shape: tuple[int, int], dtype: Any) -> None:
        """Check that the view uses the same GP layout and precision as its consumer."""
        if self.shape != shape or self.dtype != dtype:
            raise ValueError("TL assembly scratch does not match the simulation GP layout or dtype")

    @property
    def payload_bytes(self) -> int:
        """Logical field payload, excluding Taichi allocator overhead."""
        scalar_bytes = {ti.f32: 4, ti.f64: 8}[self.dtype]
        nelm, ngp = self.shape
        return nelm * ngp * (6 * 6 + 3 * 3) * scalar_bytes


@dataclass(frozen=True)
class ThermalTrialScratch:
    """Nodal increment and device status for one full-support Fourier trial."""

    ndof: int
    dtype: Any
    increment: Any
    source_status: Any

    @classmethod
    def allocate(cls, ndof: int, dtype: Any) -> ThermalTrialScratch:
        """Allocate fields for a positive nodal count and a real scalar precision."""
        ndof = index(ndof)
        if ndof <= 0 or dtype not in (ti.f32, ti.f64):
            raise ValueError("Thermal trial scratch requires positive DOFs and f32 or f64")
        return cls(ndof, dtype, ti.field(dtype, shape=ndof), ti.field(ti.i32, shape=()))

    def require_layout(self, ndof: int, dtype: Any) -> None:
        """Require the bound nodal layout and precision."""
        if self.ndof != index(ndof) or self.dtype != dtype:
            raise ValueError("Thermal trial scratch does not match the nodal layout or dtype")

    @property
    def payload_bytes(self) -> int:
        """Logical field payload, excluding allocator overhead."""
        return self.ndof * {ti.f32: 4, ti.f64: 8}[self.dtype] + 4


class ExecutionStorageRegistry:
    """Own the execution scratch reused by operators on one simulation."""

    def __init__(self) -> None:
        self._tl_scratch: TLAssemblyScratch | None = None
        self._tl_pk1_tangent: Any = None
        self._thermal_trial: ThermalTrialScratch | None = None
        self._load_force_ref: Any = None
        self._load_scratch: Any = None

    @classmethod
    def for_simulation(cls, sim: Any) -> ExecutionStorageRegistry:
        """Return the registry attached to this simulation."""
        storage = getattr(sim, "_execution_storage", None)
        if storage is None:
            storage = cls()
            sim._execution_storage = storage
        return storage

    def tl_scratch(self, shape: tuple[int, int], dtype: Any) -> TLAssemblyScratch:
        """Allocate on first request and reuse the same fields for the simulation."""
        if self._tl_scratch is None:
            self._tl_scratch = TLAssemblyScratch.allocate(shape, dtype)
        self._tl_scratch.require_layout(shape, dtype)
        return self._tl_scratch

    def tl_pk1_tangent(self, shape: tuple[int, int], dtype: Any) -> Any:
        """Per-Gauss-point dP/dF (81 components, original element order), allocated on first request.

        Only the consistent TL tangent asks for it. Grouped integrators share the field and
        write disjoint element rows, so its size does not depend on the number of groups.
        """
        if self._tl_pk1_tangent is None:
            self._tl_pk1_tangent = ti.Vector.field(81, dtype, shape=shape)
        field = self._tl_pk1_tangent
        if tuple(field.shape) != tuple(shape) or field.dtype != dtype:
            raise ValueError("TL PK1 tangent scratch does not match the GP layout or dtype")
        return field

    def thermal_trial_scratch(self, ndof: int, dtype: Any) -> ThermalTrialScratch:
        """Allocate once and reuse the same checked thermal trial for the simulation."""
        if self._thermal_trial is None:
            self._thermal_trial = ThermalTrialScratch.allocate(ndof, dtype)
        self._thermal_trial.require_layout(ndof, dtype)
        return self._thermal_trial

    def external_load_scratch(self, force: Any) -> Any | None:
        """Reuse one nodal external-force buffer, shaped like ``force``, during assembly."""
        if not isinstance(force, ti.Field):
            return None
        if self._load_scratch is None:
            from tifem.fe_operators.adapters import _make_field_like_force

            self._load_scratch = _make_field_like_force(force)
            self._load_force_ref = force
        if self._load_force_ref is not force:
            raise ValueError("External load scratch is bound to a different simulation force field")
        return self._load_scratch
