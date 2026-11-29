"""Compact thermal numbering on the support of the active bulk domains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

from tifem.Sim_managers.config.material_traits import (
    RetainedTemperature,
    resolve_material_traits,
    supports_standalone_fourier,
)

if TYPE_CHECKING:
    from tifem.Mesh.DomainManager import DofMap, DomainManager
    from tifem.Sim_managers.config.schema import SimConfig


@dataclass(frozen=True)
class ThermalSupport:
    """Active nodes in mesh order and active element rows in execution order."""

    dofs: DofMap
    original_element_ids: np.ndarray
    storage_original_element_ids: np.ndarray
    original_to_storage: np.ndarray
    permuted_to_storage: np.ndarray
    storage_to_checkpoint: np.ndarray
    checkpoint_to_storage: np.ndarray
    elements: Any
    connectivity: Any
    retained: RetainedTemperature
    trial_increment: Any
    owner_temperatures: tuple[tuple[int, float], ...]
    source_status: Any = None

    @classmethod
    def for_sim(cls, sim: Any) -> ThermalSupport | None:
        """Resolve the support carried by the simulation field owner."""
        support = getattr(getattr(sim, "fields", None), "thermal_support", None)
        return support if isinstance(support, cls) else None

    @classmethod
    def from_domains(
        cls, config: SimConfig, domain_mgr: DomainManager, ti_type: Any
    ) -> ThermalSupport | None:
        """Bind compact native and checkpoint rows. See lesson L20261111-rran."""
        active = (domain_mgr.phys_id_orig & domain_mgr.PHYS_THERMAL) != 0
        if not active.any() or active.all():
            return None
        inactive_owners = np.unique(domain_mgr.mat_id_orig[~active])
        retained = RetainedTemperature(config.physics.thermal.initial_temperature, False)
        owner_temperatures = []
        for row in inactive_owners:
            card = config.materials[row]
            policy = resolve_material_traits(card, config.physics).retained_temperature
            if policy is None or policy.adiabatic_heating:
                raise ValueError("Compact thermal support requires a retained initial temperature")
            if policy.initial_kelvin != retained.initial_kelvin:
                owner_temperatures.append((card.id, policy.initial_kelvin))
        original = np.flatnonzero(active).astype(np.int32)
        permuted = domain_mgr.perm2orig
        active_permuted = active[permuted]
        owned = permuted[active_permuted]
        permuted_to_storage = np.full(domain_mgr.NELM, -1, dtype=np.int32)
        permuted_to_storage[active_permuted] = np.arange(len(owned), dtype=np.int32)
        original_to_storage = permuted_to_storage[domain_mgr.orig2perm]
        storage_to_checkpoint = original_to_storage[original]
        checkpoint_to_storage = np.argsort(storage_to_checkpoint).astype(np.int32)
        for array in (
            original,
            owned,
            original_to_storage,
            permuted_to_storage,
            storage_to_checkpoint,
            checkpoint_to_storage,
        ):
            array.flags.writeable = False
        dofs = domain_mgr.build_dof_map(
            "thermal", lambda domain: domain.has_physics(domain_mgr.PHYS_THERMAL)
        )
        (connectivity,) = domain_mgr.conn_per_type.values()
        active_conn = dofs.node2dof[connectivity[owned]]
        if (active_conn < 0).any():
            raise ValueError("Active thermal element has a node outside its DOF map")
        elements = ti.field(ti.i32, shape=owned.shape)
        nodes = ti.field(ti.i32, shape=active_conn.shape)
        trial_increment = ti.field(ti_type, shape=dofs.ndof)
        source_status = None
        if supports_standalone_fourier(config, prescribed_temperature=True):
            source_status = ti.field(ti.i32, shape=())
        elements.from_numpy(owned)
        nodes.from_numpy(active_conn)
        return cls(
            dofs=dofs,
            original_element_ids=original,
            storage_original_element_ids=owned,
            original_to_storage=original_to_storage,
            permuted_to_storage=permuted_to_storage,
            storage_to_checkpoint=storage_to_checkpoint,
            checkpoint_to_storage=checkpoint_to_storage,
            elements=elements,
            connectivity=nodes,
            retained=retained,
            trial_increment=trial_increment,
            owner_temperatures=tuple(sorted(owner_temperatures)),
            source_status=source_status,
        )

    def checkpoint_rows(self, array: np.ndarray, *, from_original: bool) -> np.ndarray:
        """Convert between native rows and original-order active checkpoint rows."""
        indices = self.checkpoint_to_storage if from_original else self.storage_to_checkpoint
        return array[indices]
