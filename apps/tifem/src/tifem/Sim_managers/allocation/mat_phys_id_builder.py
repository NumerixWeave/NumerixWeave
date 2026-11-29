"""``build(config, mesh)``: global ``mat_id`` / ``phys_id`` arrays for ``mesh.build_domain_manager``.

``mat_id`` indexes ``config.materials``; ``phys_id`` is a PHYS_* bitmask. A material's
``regions`` are looked up in ``mesh.El_dict[et]["cell_sets"]`` (local indices, offset by
``global_offset``). A single material with no regions covers every element.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from tifem.Mesh.DomainManager import DomainManager
from tifem.Sim_managers.config.material_traits import resolve_material_traits


class ConfigError(ValueError):
    """Raised when config.materials and mesh regions are inconsistent."""


def _compute_phys_bitmask(mat, *, thermal_enabled: bool = False, physics=None) -> int:
    """Project resolved material traits onto the domain's existing bitmask.

    See lesson L20261111-zg8g for auxiliary PF blocks on GTN cards.
    """
    declared_only = physics is None
    if declared_only:
        physics = SimpleNamespace(thermal=SimpleNamespace(enabled=thermal_enabled))
    traits = resolve_material_traits(mat, physics)
    if traits.is_cohesive:
        return 0

    bitmask = DomainManager.PHYS_ELASTIC
    gtn = traits.gtn if declared_only else traits.active_gtn
    # Finite-strain history has its own fields and does not use the rate-form compact scope.
    if traits.rate_form_plasticity or gtn:
        bitmask |= DomainManager.PHYS_PLASTIC
    if gtn:
        bitmask |= DomainManager.PHYS_GTN
    if traits.eos:
        bitmask |= DomainManager.PHYS_EOS
    channels = traits.declared_pf_channels if declared_only else traits.active_pf_channels
    if channels or (declared_only and getattr(mat, "PF_model", None) is not None):
        bitmask |= DomainManager.PHYS_PFF
    if "spall" in channels:
        bitmask |= DomainManager.PHYS_SPALL
    if "shear" in channels:
        bitmask |= DomainManager.PHYS_ASB
    if traits.thermal_pde:
        bitmask |= DomainManager.PHYS_THERMAL
    return bitmask


def build(config, mesh) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mat_id, phys_id)`` int32 arrays of shape ``(NELM,)``.

    Raises ``ConfigError`` for empty regions in a multi-material config, overlapping
    region claims, or elements left unassigned. With ``composite_boxel`` the pair-element
    regions are assigned from the geometry file (``composite_boxel_geometry``).
    """
    nelm: int = mesh.NELM
    materials = config.materials
    n_mats = len(materials)
    physics = getattr(config, "physics", None)

    if n_mats == 0:
        raise ConfigError(
            "config.materials is empty — at least one material must be "
            "defined before build() can produce mat_id / phys_id arrays."
        )

    if getattr(config, "composite_boxel", None) is not None and len(mesh.el_type_names) != 1:
        # Checked before the region claims: a second block shifts the element numbering
        # that both the claims and the geometry file rely on.
        raise ConfigError("composite boxels need a single HEX8 element block")

    mat_id = np.full(nelm, -1, dtype=np.int32)
    phys_id = np.zeros(nelm, dtype=np.int32)
    # -1 = unassigned
    assigned = np.full(nelm, -1, dtype=np.int32)

    if n_mats == 1:
        mat = materials[0]
        mat_idx = 0
        bitmask = _compute_phys_bitmask(mat, physics=physics)
        regions = getattr(mat, "regions", None)

        if not regions:
            mat_id[:] = mat_idx
            phys_id[:] = bitmask
            return mat_id, phys_id

    for mat_idx, mat in enumerate(materials):
        regions = getattr(mat, "regions", None)

        if not regions:
            raise ConfigError(
                f"Material at index {mat_idx} (id={getattr(mat, 'id', mat_idx)}) "
                f"has regions=None or regions=[] but there are {n_mats} materials. "
                "An empty regions list is only allowed for single-material configs "
                "(where it means 'all elements'). Provide explicit region IDs."
            )

        bitmask = _compute_phys_bitmask(mat, physics=physics)

        for region_id in regions:
            found_in_any_type = False
            for et in mesh.el_type_names:
                et_entry = mesh.El_dict[et]
                cell_sets = et_entry.get("cell_sets", {})
                if region_id not in cell_sets:
                    continue
                found_in_any_type = True
                local_indices = np.asarray(cell_sets[region_id], dtype=np.int32)
                offset = int(et_entry["global_offset"])
                global_indices = local_indices + offset

                already_assigned = assigned[global_indices]
                conflict_mask = already_assigned >= 0
                if np.any(conflict_mask):
                    conflict_elem = int(global_indices[conflict_mask][0])
                    other_mat_idx = int(assigned[conflict_elem])
                    other_mat_id = getattr(materials[other_mat_idx], "id", other_mat_idx)
                    this_mat_id = getattr(mat, "id", mat_idx)
                    raise ConfigError(
                        f"Region conflict detected: element {conflict_elem} "
                        f"is claimed by both material {other_mat_id} (index {other_mat_idx}) "
                        f"and material {this_mat_id} (index {mat_idx}) "
                        f"via region_id={region_id}. "
                        "Each element must belong to exactly one material."
                    )

                assigned[global_indices] = mat_idx
                mat_id[global_indices] = mat_idx
                phys_id[global_indices] = bitmask

            if not found_in_any_type:
                # unknown region: elements left unassigned are reported below.
                pass

    if getattr(config, "composite_boxel", None) is not None:
        from tifem.Sim_managers.allocation.composite_boxel_geometry import (
            CompositeGeometryError,
            assign_pair_regions,
        )

        # Pair regions belong to the composite route; see composite_boxel_geometry.
        try:
            pair = assign_pair_regions(
                config,
                mesh,
                mat_id,
                phys_id,
                lambda card: _compute_phys_bitmask(card, physics=physics),
            )
        except CompositeGeometryError as exc:
            raise ConfigError(str(exc)) from exc
        assigned[pair] = mat_id[pair]

    unassigned_mask = assigned < 0
    if np.any(unassigned_mask):
        unassigned_indices = np.where(unassigned_mask)[0]
        sample = unassigned_indices[:10].tolist()
        raise ConfigError(
            f"{int(unassigned_mask.sum())} element(s) have no material assignment. "
            f"First unassigned element indices: {sample}. "
            "Verify that config.materials[*].regions covers all mesh elements."
        )

    return mat_id, phys_id
