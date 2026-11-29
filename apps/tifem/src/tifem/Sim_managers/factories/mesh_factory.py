"""``MeshFactory.create``: load the configured mesh file (meshio) into ``MeshClass_base``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import MeshConfig, SimConfig

logger = logging.getLogger(__name__)


class MeshFactory:
    """Build a ``MeshClass_base`` from ``config.mesh``."""

    @staticmethod
    def create(config: SimConfig) -> Any:
        """Load the configured mesh; raises ``FileNotFoundError`` or ``RuntimeError`` (no elements/nodes)."""
        mesh_cfg: MeshConfig = config.mesh
        mesh_path = Path(mesh_cfg.file)

        if not mesh_path.exists():
            raise FileNotFoundError(
                f"Mesh file not found: {mesh_path}. Check 'mesh.file' in the configuration."
            )

        from tifem.Mesh.Mesh_base import MeshClass_base

        factor = getattr(mesh_cfg, "scale_factor", 1e-3)
        dim = getattr(mesh_cfg, "dim", 3)

        logger.info("Loading mesh from %s (factor=%s, dim=%d)", mesh_path, factor, dim)
        mesh_selected = getattr(mesh_cfg, "element_type", None) == "mesh"
        mesh = MeshClass_base(str(mesh_path), factor=factor, dim=dim, mesh_selected=mesh_selected)

        if mesh_selected:
            from tifem.Sim_managers.mixed_element import (
                resolve_mesh_selected_loads,
                validate_mesh_selected_route,
            )

            mesh.mixed_displacement_nodes = validate_mesh_selected_route(config, mesh)
            mesh.mixed_load_nodes = resolve_mesh_selected_loads(config, mesh)

        # read_mesh routes cohesive face groups to mesh.surfaces; move them into El_dict here.
        cohesive_block = getattr(mesh_cfg, "cohesive_block", None)
        if cohesive_block:
            mesh.populate_cohesive_block(cohesive_block)

        if mesh.NELM <= 0:
            raise RuntimeError(f"Mesh loaded from {mesh_path} has no elements (NELM={mesh.NELM})")
        if mesh.Nnodes <= 0:
            raise RuntimeError(f"Mesh loaded from {mesh_path} has no nodes (Nnodes={mesh.Nnodes})")

        logger.info(
            "Mesh loaded: %d elements, %d nodes, types=%s",
            mesh.NELM,
            mesh.Nnodes,
            getattr(mesh, "el_type_names", "unknown"),
        )

        return mesh
