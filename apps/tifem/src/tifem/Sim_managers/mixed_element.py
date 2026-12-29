"""Validation and field views for disconnected mixed-element mechanics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

from tifem.Sim_managers.Sim_manager_base import SimManagerBase

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

# Load kinds the builder applies as a constant vector per listed node.
_NODAL_LOAD_TYPES = frozenset({"traction", "body_force"})


def validate_mesh_selected_route(config: SimConfig, mesh: Any) -> dict[str, list[int]]:
    """Validate the route and resolve each prescribed region in original node order."""
    mesh_config = config.mesh
    types = set(mesh.el_type_names)
    linear = {"hexahedron", "tetrahedron"}
    quadratic = {"hexahedron20", "tetrahedron10"}
    if (
        mesh_config.dim != 3
        or mesh_config.integration != "full"
        or mesh_config.volumetric != "standard"
        or mesh_config.hourglass_control != "none"
        or mesh_config.cohesive_block is not None
        or isinstance(getattr(mesh_config, "precrack_block", None), str)
        or (types != linear and types != quadratic)
    ):
        raise NotImplementedError(
            "mesh.element_type='mesh' requires 3D full HEX8 with standard TET4 or "
            "full HEX20 with standard TET10, with standard kinematics and no cohesive block or hourglass control"
        )

    mechanics = config.physics.mechanics
    solver = config.solver.mechanical
    if (
        not mechanics.enabled
        or mechanics.formulation != "small_strain"
        or mechanics.analysis_type != "quasi_static"
        or getattr(config.physics.thermal, "enabled", False)
        or getattr(config.physics.damage, "enabled", False)
        or config.optimization.ti_type != "f64"
        or config.optimization.field_allocation != "global"
        or solver.preconditioner not in ("none", "diagonal")
    ):
        # Each element block owns its own tangent rows, so no assembled block diagonal or
        # global tangent exists for block-Jacobi or multigrid preconditioning.
        raise NotImplementedError(
            "Mesh-selected elements require global f64 small-strain quasi-static mechanics "
            "with Newton–Krylov and identity or diagonal preconditioning"
        )

    cards = config.materials
    plastic = all(card.type == "PowerLawModel" for card in cards)
    if (
        not 1 <= len(cards) <= 2
        or any(
            getattr(card.Elastic, "model", None) != "isotropic"
            or any(
                getattr(card, name) is not None
                for name in (
                    "HyperElastic",
                    "Behaviour",
                    "Criterion",
                    "orientation",
                    "PF_model",
                    "GTN",
                    "EOS",
                    "Cohesive",
                )
            )
            for card in cards
        )
        or (
            not plastic
            and any(
                card.type != "Elastic" or card.Plastic is not None or card.Thermal is not None
                for card in cards
            )
        )
    ):
        raise NotImplementedError(
            "Mesh-selected elements require one or two isotropic Elastic material cards "
            "or the bounded full HEX8/TET4 PowerLawModel route"
        )

    if plastic:
        from tifem.Sim_managers.config.schema import PowerLawRateParams

        elastic = cards[0].Elastic
        if types != linear or any(
            not isinstance(card.Plastic, PowerLawRateParams)
            or (card.Elastic.E, card.Elastic.nu) != (elastic.E, elastic.nu)
            or card.yield_scatter_std != 0.0
            or card.yield_scatter_halfwidth != 0.0
            or (
                card.Thermal is not None
                and (
                    card.Thermal.initial_temperature is not None
                    or card.Thermal.thermal_expansion != 0.0
                    or card.Thermal.conductivity is not None
                    or card.Thermal.tau_relaxation is not None
                )
            )
            for card in cards
        ):
            raise NotImplementedError(
                "Mesh-selected PowerLawModel requires full HEX8 and standard TET4, "
                "common isotropic elastic moduli and no material overrides"
            )

    boundary = config.boundary_conditions
    if (
        boundary.initial_velocity
        or not boundary.dirichlet
        or any(bc.field != "displacement" or bc.after_ramp != "hold" for bc in boundary.dirichlet)
    ):
        raise NotImplementedError("Mesh-selected elements require held displacement conditions")
    for load in boundary.loads:
        if load.type not in _NODAL_LOAD_TYPES:
            # Pressure integrates over HEX8 boundary faces as an explicit follower load, and
            # heat loads need the thermal route; this route is quasi-static mechanics only.
            raise NotImplementedError(
                f"Mesh-selected elements accept only nodal traction and body_force loads; "
                f"{load.type} on {load.region!r} is not supported"
            )
    output_fields = {"displacement", "stress", "strain"}
    if plastic:
        output_fields.add("peeq")
    if (
        config.output.format != "npz"
        or set(config.output.fields) - output_fields
        or getattr(config.output.element_dump, "enabled", False)
    ):
        raise NotImplementedError(
            "Mesh-selected elements support NPZ output of displacement and per-type stress and strain, "
            "with PEEQ available for PowerLawModel"
        )
    if (
        config.debug.check_nan_inf
        or config.debug.step_diagnostics_csv is not None
        or config.debug.solver_iteration_csv is not None
        or config.debug.print_solver_diagnostics
    ):
        raise NotImplementedError("Mesh-selected elements do not support Gauss-point diagnostics")

    hex_nodes, tet_nodes = (
        np.unique(mesh.El_dict[name]["connectivity"]) for name in mesh.el_type_names
    )
    if np.intersect1d(hex_nodes, tet_nodes, assume_unique=True).size:
        raise NotImplementedError(
            "Mesh-selected hexahedral and tetrahedral blocks must have disjoint node IDs"
        )
    if hex_nodes.size + tet_nodes.size != mesh.Nnodes:
        raise NotImplementedError(
            "Mesh-selected elements require every node to belong to a bulk cell"
        )

    from tifem.Sim_managers.factories.bc_factory import _resolve_nodes

    # Empty point sets can silently drop a prescribed displacement. See lesson L20261112-nx8d.
    resolved = {}
    for region in sorted({bc.region for bc in boundary.dirichlet}):
        nodes = _resolve_nodes(mesh, mesh.Nnodes, region)
        if nodes is None or len(nodes) == 0:
            raise ValueError(f"Displacement region {region!r} must resolve to nonempty mesh nodes")
        resolved[region] = np.unique(nodes).tolist()
    return resolved


def resolve_mesh_selected_loads(
    config: SimConfig, mesh: Any
) -> tuple[tuple[str, str, list[int]], ...]:
    """Return ``(type, region, sorted original node IDs)`` for each nodal load, in config order.

    Traction and body_force are applied as the authored vector at every listed node, without
    element integration, so they do not depend on the element type that owns the node. Regions
    resolve through the load builder's own check (``resolve_load_nodes``: a nonempty named node
    set, no whole-body alias). Repeated node IDs are kept, since the builder applies the load
    once per listed entry.
    """
    from tifem.Sim_managers.factories.bc_factory import resolve_load_nodes

    resolved = []
    for load in config.boundary_conditions.loads:
        nodes = resolve_load_nodes(mesh, load.type, load.region)
        resolved.append((load.type, load.region, np.sort(nodes).tolist()))
    return tuple(resolved)


def validate_quadratic_reference_geometry(mesh: Any, name: str, element: Any) -> None:
    """Reject invalid Jacobians at reference quadrature points. See lesson L20261112-69r1."""
    block = mesh.El_dict[name]
    connectivity = block["connectivity"]
    derivatives = element.dN_qp.to_numpy()
    # Bound startup scratch independently of the size of the element block.
    batch_size = 4096
    for start in range(0, len(connectivity), batch_size):
        points = mesh.XYZnp[connectivity[start : start + batch_size]]
        with np.errstate(invalid="ignore", over="ignore"):
            jacobians = np.einsum("eni,qnj->eqij", points, derivatives)
            determinant = np.linalg.det(jacobians)
        # LAPACK does not define the determinant of a non-finite matrix: some builds (OpenBLAS
        # on arm64) return 0 for a NaN row. Report such a Jacobian as NaN on every platform.
        determinant[~np.isfinite(jacobians).all(axis=(-2, -1))] = np.nan
        invalid = np.flatnonzero(~np.isfinite(determinant) | (determinant <= 0.0))
        if invalid.size:
            row, gp = divmod(int(invalid[0]), element.nGP)
            original_id = block["global_offset"] + start + row
            raise ValueError(
                f"Mixed {name} original element ID {original_id} has invalid reference "
                f"Jacobian determinant {determinant[row, gp]:.8g} at Gauss point {gp}; "
                "expected a finite positive value"
            )


@ti.data_oriented
class ElementBlock(SimManagerBase):
    """Type-local geometry and state with shared nodal assembly fields."""

    def __init__(
        self,
        sim: Any,
        name: str,
        element: Any,
        fields: dict[str, Any],
        original_ids: np.ndarray,
        state_names: tuple[str, ...],
    ) -> None:
        self.name = name
        self.element = element
        self.fields = fields
        self.original_ids = original_ids
        self.NELM = len(original_ids)
        self.state_fields = {f"{name}.{key}": fields[key] for key in state_names if key in fields}
        self.nverts = element.nverts
        self.Nnodes = sim.Nnodes
        self.dim = sim.dim
        self.default_fp = sim.default_fp
        self.debug = sim.debug
        self.position = sim.position
        self.Displacement = sim.Displacement
        self.Force = sim.Force
        self.GlobalDiag = sim.GlobalDiag

    def __getattr__(self, name: str) -> Any:
        try:
            return self.fields[name]
        except KeyError:
            raise AttributeError(name) from None
