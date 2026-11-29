"""Storage rows of one physics scope on the elements that own it.

A scope (rate-form plastic state, GTN damage state) stores a row per owning element only.
Rows are ordered by the ID of the owner card, then by original element ID, so the elements
of one card occupy one contiguous block: a kernel that walks a card's elements in ascending
order reads ``row = base + k`` and needs no lookup. The order depends on neither the
execution permutation nor the order of the cards in the config. Consumers that do not walk
a card's elements use the device map ``original_to_storage``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import taichi as ti

#: Physics bit (``DomainManager.PHYS_*``) that marks the owners of each scope.
SCOPE_PHYSICS_FLAGS: dict[str, int] = {"plasticity": 0x02, "gtn_damage": 0x40}

#: Output and checkpoint name of each scope's element ownership mask.
SCOPE_MASK_NAMES: dict[str, str] = {
    "plasticity": "plastic_state_owner",
    "gtn_damage": "gtn_state_owner",
}


def scope_owner_mask(domain_mgr: Any, scope: str) -> np.ndarray | None:
    """Original-order boolean mask of the elements that own ``scope``.

    None when the manager carries no validated per-element physics IDs.
    """
    physics = getattr(domain_mgr, "phys_id_orig", None)
    if not isinstance(physics, np.ndarray) or not getattr(domain_mgr, "_validated", False):
        return None
    return (physics & SCOPE_PHYSICS_FLAGS[scope]) != 0


@dataclass(frozen=True)
class ScopeSupport:
    """Rows of one scope, mapped to the original elements that own them.

    ``row_original_ids[r]`` is the element stored in row ``r``. ``original_ids`` lists the
    owners in ascending order, which is the row order of checkpoints; ``original_rows`` and
    ``storage_rows`` convert between that order and the storage rows. ``material_rows`` maps a
    material ID to the ``(base, count)`` block of its elements. ``original_to_row``
    gives the row of every element (-1 outside the scope); ``original_to_storage`` is the
    same map on the device.
    """

    scope: str
    field_names: tuple[str, ...]
    nelm: int
    row_original_ids: np.ndarray
    original_ids: np.ndarray
    original_rows: np.ndarray
    storage_rows: np.ndarray
    material_rows: dict[int, tuple[int, int]]
    original_to_row: np.ndarray
    original_to_storage: Any

    @classmethod
    def from_owners(
        cls,
        scope: str,
        field_names: tuple[str, ...],
        owners: np.ndarray,
        material_ids: np.ndarray,
    ) -> ScopeSupport:
        """Lay out one row per owner, grouped by material and ascending within a material.

        ``owners`` is the original-order ownership mask and ``material_ids`` the ID of the
        card that owns each element. At least one element must own the scope.
        """
        owners = np.asarray(owners, dtype=bool)
        material_ids = np.asarray(material_ids)
        if owners.shape != material_ids.shape or owners.ndim != 1 or not owners.any():
            raise ValueError(f"Scope {scope!r} needs a nonempty element ownership mask")
        original_ids = np.flatnonzero(owners).astype(np.int32)
        owner_material = material_ids[original_ids]
        order = np.argsort(owner_material, kind="stable")
        row_ids = original_ids[order]
        materials, first, count = np.unique(
            owner_material[order], return_index=True, return_counts=True
        )
        blocks = {
            int(material): (int(base), int(size))
            for material, base, size in zip(materials, first, count, strict=True)
        }
        to_storage = np.full(owners.shape[0], -1, dtype=np.int32)
        to_storage[row_ids] = np.arange(row_ids.shape[0], dtype=np.int32)
        original_rows = to_storage[original_ids]
        storage_rows = np.empty_like(original_rows)
        storage_rows[original_rows] = np.arange(original_rows.shape[0], dtype=np.int32)
        for array in (row_ids, original_ids, original_rows, storage_rows, to_storage):
            array.setflags(write=False)
        device_map = ti.field(ti.i32, shape=to_storage.shape)
        device_map.from_numpy(to_storage)
        return cls(
            scope,
            tuple(field_names),
            int(owners.shape[0]),
            row_ids,
            original_ids,
            original_rows,
            storage_rows,
            blocks,
            to_storage,
            device_map,
        )

    @property
    def n_rows(self) -> int:
        """Number of stored rows (owning elements)."""
        return int(self.row_original_ids.shape[0])

    @property
    def partial(self) -> bool:
        """Whether some element does not own the scope."""
        return self.n_rows < self.nelm

    def owner_mask(self) -> np.ndarray:
        """Original-order ``int8`` mask: 1 on owning elements."""
        mask = np.zeros(self.nelm, dtype=np.int8)
        mask[self.original_ids] = 1
        return mask

    def group_base(self, element_ids: np.ndarray) -> int | None:
        """First row of a block that stores ``element_ids`` in the given order, else None.

        ``element_ids[k]`` must sit in row ``base + k`` for every ``k``.
        """
        ids = np.asarray(element_ids).reshape(-1)
        if not ids.size or ids.min() < 0 or ids.max() >= self.nelm:
            return None
        base = int(self.original_to_row[ids[0]])
        stop = base + ids.size
        if base < 0 or stop > self.n_rows:
            return None
        if not np.array_equal(self.row_original_ids[base:stop], ids):
            return None
        return base

    def to_original(self, data: np.ndarray) -> np.ndarray:
        """Order the stored rows by original element ID (owners only)."""
        return data[self.original_rows]

    def from_original(self, data: np.ndarray) -> np.ndarray:
        """Restore rows ordered by original element ID to storage order."""
        return data[self.storage_rows]

    def expand(self, data: np.ndarray) -> np.ndarray:
        """Spread the stored rows over all elements, with 0 on elements outside the scope."""
        full = np.zeros((self.nelm, *data.shape[1:]), dtype=data.dtype)
        full[self.row_original_ids] = data
        return full
