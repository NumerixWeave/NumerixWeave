"""Compact numbering for the phase field on active spall elements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

if TYPE_CHECKING:
    from tifem.Mesh.DomainManager import DofMap, DomainManager


@dataclass(frozen=True)
class PhaseFieldSupport:
    """Active node numbering and element storage for one shared phase channel."""

    dofs: DofMap
    storage_original_element_ids: np.ndarray
    original_to_storage: Any
    connectivity: Any
    node_mask: np.ndarray
    gp_mask: np.ndarray
    storage_to_checkpoint: np.ndarray
    checkpoint_to_storage: np.ndarray

    @classmethod
    def from_domains(cls, domains: DomainManager, ngp: int) -> PhaseFieldSupport:
        """Store active element rows in the current execution permutation."""
        active = (domains.phys_id_orig & domains.PHYS_SPALL) != 0
        if not active.any() or active.all():
            raise ValueError("Compact spall support requires active and inactive elements")
        permuted = domains.perm2orig
        owned = np.asarray(permuted[active[permuted]], dtype=np.int32)
        dofs = domains.build_dof_map(
            "phase_field", lambda domain: domain.has_physics(domains.PHYS_SPALL)
        )
        (connectivity,) = domains.conn_per_type.values()
        compact_conn = np.ascontiguousarray(dofs.node2dof[connectivity[owned]], dtype=np.int32)
        if (compact_conn < 0).any():
            raise ValueError("An active spall element has a node outside its phase field")

        original_to_storage = np.full(domains.NELM, -1, dtype=np.int32)
        original_to_storage[owned] = np.arange(len(owned), dtype=np.int32)
        row_map = ti.field(ti.i32, shape=original_to_storage.shape)
        conn = ti.field(ti.i32, shape=compact_conn.shape)
        row_map.from_numpy(original_to_storage)
        conn.from_numpy(compact_conn)

        node_mask = (dofs.node2dof >= 0).astype(np.int32)
        gp_mask = np.repeat(active[:, None], ngp, axis=1).astype(np.int32)
        to_checkpoint = np.argsort(owned)
        to_storage = np.argsort(to_checkpoint)
        for array in (owned, node_mask, gp_mask, to_checkpoint, to_storage):
            array.flags.writeable = False
        return cls(dofs, owned, row_map, conn, node_mask, gp_mask, to_checkpoint, to_storage)

    def to_original(self, array: np.ndarray, *, nodal: bool) -> np.ndarray:
        """Expand an active field in mesh order with zero at inactive entries."""
        ids = self.dofs.dof2node if nodal else self.storage_original_element_ids
        count = len(self.node_mask) if nodal else len(self.gp_mask)
        original = np.zeros((count, *array.shape[1:]), dtype=array.dtype)
        original[ids] = array
        return original
