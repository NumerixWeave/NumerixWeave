"""``MeshFactory.create``: load the configured mesh file (meshio) into ``MeshClass_base``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import MeshConfig, SimConfig

logger = logging.getLogger(__name__)


def _table_of_its_own_cell(mesh_cfg: MeshConfig) -> Any:
    """The table of ``mesh.table_element`` when its cell is one the built-in elements do not
    have (``element_type: wedge6``), else None: the reader then puts the cells in the table's
    node order and checks their shape."""
    from tifem.Sim_managers.config.table_elements import TABLE_ONLY_TYPES, resolve_table_element

    name = getattr(mesh_cfg, "table_element", None)
    if getattr(mesh_cfg, "element_type", None) not in TABLE_ONLY_TYPES or not isinstance(name, str):
        return None
    return resolve_table_element(name)


class MeshFactory:
    """Build a ``MeshClass_base`` from ``config.mesh``."""

    @staticmethod
    def create(config: SimConfig, *, piece: Any = None) -> Any:
        """Load the configured mesh; raises ``FileNotFoundError`` or ``RuntimeError`` (no elements/nodes).

        ``piece`` is a rank's ``tifem.parallel.local_mesh.LocalMesh``: the mesh is built from
        its arrays, by the same steps, and ``mesh.file`` is not opened.
        """
        mesh_cfg: MeshConfig = config.mesh
        mesh_path = Path(mesh_cfg.file)

        if piece is None and not mesh_path.exists():
            raise FileNotFoundError(
                f"Mesh file not found: {mesh_path}. Check 'mesh.file' in the configuration."
            )

        from tifem.Mesh.Mesh_base import MeshClass_base

        factor = getattr(mesh_cfg, "scale_factor", 1e-3)
        dim = getattr(mesh_cfg, "dim", 3)

        logger.info("Loading mesh from %s (factor=%s, dim=%d)", mesh_path, factor, dim)
        mesh_selected = getattr(mesh_cfg, "element_type", None) == "mesh"
        mesh = MeshClass_base(
            str(mesh_path),
            factor=factor,
            dim=dim,
            mesh_selected=mesh_selected,
            table=_table_of_its_own_cell(mesh_cfg),
            mesh=None if piece is None else piece.to_meshio(),
        )
        mesh.is_piece = piece is not None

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
        # The pre-cracked faces are a second cohesive block, authored the same way. They may
        # be the whole interface, with no intact block beside them.
        precrack_block = getattr(mesh_cfg, "precrack_block", None)
        if precrack_block and isinstance(precrack_block, str):
            mesh.populate_cohesive_block(precrack_block)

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
