"""Host-side material bindings for validated domains.

Domain ranges are in permuted order; each binding stores its elements in
original mesh order (the order of the legacy element fields) and as indices
local to its element type.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.Sim_managers.config.material_traits import resolve_material_traits

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import MaterialConfig
    from tifem.Sim_managers.factories.material_factory import ConstitutiveGroup


def _readonly_ids(values: Any) -> np.ndarray:
    ids = np.array(values, dtype=np.int32, copy=True)
    ids.setflags(write=False)
    return ids


@dataclass(frozen=True)
class ElementStorageView:
    """Aligned original-order and per-element-type indices for an owned element set."""

    original: np.ndarray
    per_type: np.ndarray


@dataclass(frozen=True)
class DomainExecutionBinding:
    """One domain bound to its material object and element type."""

    material_id: int
    constitutive: Any
    element_type: int
    elements: ElementStorageView


def build_domain_bindings(
    *, sim: Any, config: Any, materials: dict[int, Any]
) -> tuple[DomainExecutionBinding, ...]:
    """Bind validated domains to their material objects in original element order."""
    dm = sim.domain_manager
    dm.validate_all()
    if getattr(sim, "elements_by_type", None) is None and len({d.etype for d in dm.domains}) > 1:
        raise NotImplementedError("Mixed domains require per-type element implementations")
    result = []
    for domain in dm.domains:
        if not 0 <= domain.mat < len(config.materials):
            raise ValueError(f"Domain {domain.did} has invalid material list index {domain.mat}")
        card = config.materials[domain.mat]
        if card.id not in materials:
            raise ValueError(f"Domain {domain.did} has no material object for ID {card.id}")
        if resolve_material_traits(card, config.physics).is_cohesive:
            raise ValueError(
                f"Domain {domain.did} assigns cohesive material {card.id} to bulk elements"
            )
        original = _readonly_ids(dm.perm2orig[domain.start : domain.end])
        result.append(
            DomainExecutionBinding(
                material_id=card.id,
                constitutive=materials[card.id],
                element_type=domain.etype,
                elements=ElementStorageView(original, _readonly_ids(dm._global_to_local[original])),
            )
        )
    return tuple(result)


def bind_group_execution(
    groups: Sequence[ConstitutiveGroup],
    group_ids: Sequence[np.ndarray],
    bindings: tuple[DomainExecutionBinding, ...],
    materials: Sequence[MaterialConfig],
    nelm: int,
) -> tuple[tuple[Any, np.ndarray], ...]:
    """Return ``(constitutive, ids)`` per group after checking ownership.

    Every original element must belong to exactly one group, and each group's elements must be
    owned by bindings whose material card matches the group's parameter row.
    """
    from tifem.Sim_managers.factories.material_factory import (
        _material_config_to_dict,
        _param_row_key,
    )

    row_keys = {
        material.id: _param_row_key(_material_config_to_dict(material)) for material in materials
    }
    key_ids = {key: index for index, key in enumerate(dict.fromkeys(row_keys.values()))}
    original_to_binding = np.full(nelm, -1, dtype=np.int32)
    binding_keys = np.empty(len(bindings), dtype=np.int32)
    constitutive_by_id = {}
    for index, binding in enumerate(bindings):
        original = binding.elements.original
        if np.any(original_to_binding[original] != -1):
            raise ValueError("Execution bindings overlap in original element space")
        original_to_binding[original] = index
        binding_keys[index] = key_ids[row_keys[binding.material_id]]
        previous = constitutive_by_id.setdefault(binding.material_id, binding.constitutive)
        if previous is not binding.constitutive:
            raise ValueError(
                f"Inconsistent constitutive objects for material ID {binding.material_id}"
            )
    if np.any(original_to_binding < 0):
        raise ValueError("Execution bindings do not cover the original mesh")
    visits = np.bincount(np.concatenate(group_ids), minlength=nelm)
    if len(visits) != nelm or np.any(visits > 1):
        raise ValueError("Grouped execution needs each original element in at most one group")

    resolved = []
    covered = np.zeros(nelm, dtype=bool)
    for group, ids in zip(groups, group_ids, strict=True):
        (row,) = group.param_rows
        material_id = row["id"]
        constitutive = constitutive_by_id.get(material_id)
        if constitutive is None or constitutive is not group.constitutive:
            raise ValueError(
                f"Group constitutive object differs from the binding for material ID {material_id}"
            )
        row_key = row_keys[material_id]
        if _param_row_key(row) != row_key:
            raise ValueError(
                f"Group parameter row differs from the card for material ID {material_id}"
            )
        owners = original_to_binding[ids]
        if np.any(binding_keys[owners] != key_ids[row_key]):
            owner_ids = sorted({bindings[index].material_id for index in owners})
            raise ValueError(
                f"Group for material ID {material_id} does not match original element owners {owner_ids}"
            )
        covered[ids] = True
        resolved.append((constitutive, ids))
    if not np.all(covered):
        raise ValueError("Grouped execution does not cover every original element")
    return tuple(resolved)
