"""``BCContextFactory``: build the ``BCContext`` and time-dependent Dirichlet updaters from ``SimConfig``."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import taichi as ti

from tifem.Sim_managers.config.load_regions import WHOLE_BODY_REGIONS, whole_body_load_message
from tiprpo.pre.loading import TIME_VARYING_KINDS, evaluate_time_varying

if TYPE_CHECKING:
    from tifem.bc_loads import BCContext
    from tifem.Sim_managers.allocation.thermal_support import ThermalSupport
    from tifem.Sim_managers.config.schema import (
        DirichletBC,
        LoadBC,
        SimConfig,
        TimeVaryingValue,
    )


logger = logging.getLogger(__name__)

_COMP_MAP = {"x": 0, "y": 1, "z": 2}
# Whole-body aliases: accepted by Dirichlet conditions and initial velocities, refused on loads.
_SPECIAL_REGIONS = WHOLE_BODY_REGIONS
_OriginalFace = tuple[int, tuple[int, ...]]
_ThermalFaceBindings = tuple[tuple[str, tuple[_OriginalFace, ...]], ...]


class TimeBCUpdater(Protocol):
    """Callable object that updates a time-dependent BC value in-place."""

    def __call__(self, t: float) -> float: ...


class TimeDependentBC:
    """Scalar BC value ``bc(t)``.

    Types: ``constant``; ``ramp`` (linear) and ``cosine_ramp`` (half-cosine) from *start*
    to *end* over ``[t_start, t_end]``; ``sine`` = ``amplitude * sin(2 pi frequency t)``;
    ``tabular`` = piecewise-linear over ``[[t0, v0], [t1, v1], ...]``.
    """

    def __init__(
        self,
        bc_type: str = "constant",
        value: float = 0.0,
        start: float = 0.0,
        end: float = 0.0,
        t_start: float = 0.0,
        t_end: float = 0.0,
        frequency: float = 0.0,
        amplitude: float = 0.0,
        table: list[list[float]] | None = None,
    ) -> None:
        self.bc_type = bc_type
        self.value = value
        self.start = start
        self.end = end
        self.t_start = t_start
        self.t_end = t_end
        self.frequency = frequency
        self.amplitude = amplitude
        self.table = table or []

    def __call__(self, t: float) -> float:
        """Evaluate the BC value at time *t* (shared evaluator: tiprpo.pre.loading)."""
        if self.bc_type == "constant":
            return self.value
        kind = "cyclic" if self.bc_type == "sine" else self.bc_type
        if kind not in TIME_VARYING_KINDS:
            raise ValueError(f"Unknown BC type '{self.bc_type}'")
        return evaluate_time_varying(
            kind,
            t,
            start=self.start,
            end=self.end,
            t_start=self.t_start,
            t_end=self.t_end,
            frequency=self.frequency,
            amplitude=self.amplitude,
            table=self.table,
        )

    @classmethod
    def from_config(cls, value: float | TimeVaryingValue) -> TimeDependentBC:
        """Create from a schema value (float or TimeVaryingValue)."""
        if isinstance(value, (int, float)):
            return cls(bc_type="constant", value=float(value))

        if value.type == "ramp":
            return cls(
                bc_type="ramp",
                start=value.start,
                end=value.end,
                t_start=value.t_start,
                t_end=value.t_end,
            )
        if value.type == "cosine_ramp":
            return cls(
                bc_type="cosine_ramp",
                start=value.start,
                end=value.end,
                t_start=value.t_start,
                t_end=value.t_end,
            )
        if value.type == "cyclic":
            return cls(
                bc_type="sine",
                frequency=value.frequency or 1.0,
                amplitude=value.amplitude or 0.0,
            )
        if value.type == "tabular":
            return cls(bc_type="tabular", table=value.table or [])

        raise ValueError(f"Unknown TimeVaryingValue type '{value.type}'")


def _resolve_nodes(mesh: Any, nnodes: int, region: str) -> np.ndarray | None:
    """Resolve a config region name to node ids, including full-domain aliases."""
    if region in _SPECIAL_REGIONS:
        return np.arange(nnodes, dtype=np.int32)
    return mesh.get_nodes_by_region(region)


def resolve_load_nodes(mesh: Any, load_type: str, region: str) -> np.ndarray:
    """Node ids of the named node set a load acts on, in the mesh's listed order.

    The one region check of every load builder (nodal, face and thermal loads, and the
    mesh-selected element route): a whole-body alias (``all``, ``all_nodes``, ``*``) and an
    empty or missing node set raise ``ValueError``, since either would leave the load with no
    node to act on and the run would go on without it.
    """
    if region in WHOLE_BODY_REGIONS:
        raise ValueError(whole_body_load_message(load_type, region))
    nodes = mesh.get_nodes_by_region(region)
    if nodes is None or len(nodes) == 0:
        raise ValueError(
            f"{load_type} load region {region!r} must resolve to a nonempty named node set"
        )
    return np.asarray(nodes)


# Kernels live in _bc_kernels: Taichi cannot parse PEP 563 string annotations.
from tifem.Sim_managers.factories._bc_kernels import (  # noqa: E402 (deliberate late import)
    write_dirichlet_pairs as _write_dirichlet_pairs,  # noqa: F401
)
from tifem.Sim_managers.factories._bc_kernels import (  # noqa: E402 (deliberate late import)
    write_scalar_dirichlet_pairs as _write_scalar_dirichlet_pairs,
)
from tifem.Sim_managers.factories._bc_kernels import (  # noqa: E402 (deliberate late import)
    write_uniform_dirichlet_pairs as _write_uniform_dirichlet_pairs,
)


class DirichletBCUpdater:
    """Write a ``TimeDependentBC`` value into ``constraint.xD`` at its (node, comp) pairs, on device."""

    def __init__(
        self,
        tbc: TimeDependentBC,
        constraint: Any,
        nodes: np.ndarray,
        comps: list[int],
        release_at: float | None = None,
        contact: Any = None,
    ) -> None:
        self.tbc = tbc
        self.constraint = constraint
        self.nodes = np.asarray(nodes, dtype=np.int64)
        self.comps = list(comps)
        # after_ramp release/contact: drop the pairs once t passes release_at, then arm contact.
        self.release_at = release_at
        self.contact = contact
        self.released = False

        nodes_i32 = self.nodes.astype(np.int32, copy=False)
        comps_i32 = np.asarray(self.comps, dtype=np.int32)
        n_nodes = int(nodes_i32.shape[0])
        n_comps = int(comps_i32.shape[0])
        npairs = n_nodes * n_comps

        node_pairs = np.repeat(nodes_i32, n_comps).astype(np.int32, copy=False)
        comp_pairs = np.tile(comps_i32, n_nodes).astype(np.int32, copy=False)

        self._npairs = npairs
        if npairs > 0:
            self._node_idx_field = ti.field(ti.i32, shape=(npairs,))
            self._comp_idx_field = ti.field(ti.i32, shape=(npairs,))
            self._vals_field = ti.field(ti.f64, shape=(npairs,))
            self._node_idx_field.from_numpy(node_pairs)
            self._comp_idx_field.from_numpy(comp_pairs)
        else:
            self._node_idx_field = None
            self._comp_idx_field = None
            self._vals_field = None

    def snapshot_state(self) -> bool:
        """Host state a step rollback restores, together with the constraint mask."""
        return self.released

    def restore_state(self, released: bool) -> None:
        self.released = released

    def __call__(self, t: float) -> float:
        val = float(self.tbc(t))
        if self._npairs == 0:
            return val
        if self.released:
            return val
        # Relative tolerance: a step that lands on release_at still enforces the end value.
        if self.release_at is not None and t > self.release_at * (1.0 + 1e-9):
            mask = self.constraint.mask.to_numpy()
            mask[np.ix_(self.nodes, self.comps)] = 0
            self.constraint.mask.from_numpy(mask)
            self.released = True
            if self.contact is not None:
                self.contact.arm()
            return val
        _write_uniform_dirichlet_pairs(
            self.constraint.xD,
            self._node_idx_field,
            self._comp_idx_field,
            self._vals_field,
            self._npairs,
            val,
        )
        return val


class ScalarDirichletBCUpdater:
    """Write a ``TimeDependentBC`` value into a scalar Dirichlet field (temperature, phase field)."""

    def __init__(
        self,
        tbc: TimeDependentBC,
        constraint: Any,
        nodes: np.ndarray,
        release_at: float | None = None,
    ) -> None:
        self.tbc = tbc
        self.constraint = constraint
        self.nodes = np.asarray(nodes, dtype=np.int64)
        # after_ramp release: free the nodes once t passes release_at.
        self.release_at = release_at
        self.released = False

        n_nodes = int(self.nodes.shape[0])
        self._nnodes = n_nodes
        if n_nodes > 0:
            node_idx = self.nodes.astype(np.int32, copy=False)
            value_dtype = getattr(self.constraint.xD, "dtype", ti.cfg.default_fp)
            self._value_np_dtype = np.float32 if value_dtype == ti.f32 else np.float64
            self._node_idx_field = ti.field(ti.i32, shape=(n_nodes,))
            self._vals_field = ti.field(value_dtype, shape=(n_nodes,))
            self._node_idx_field.from_numpy(node_idx)
        else:
            self._value_np_dtype = np.float64
            self._node_idx_field = None
            self._vals_field = None

    def snapshot_state(self) -> bool:
        """Host state a step rollback restores, together with the constraint mask."""
        return self.released

    def restore_state(self, released: bool) -> None:
        self.released = released

    def __call__(self, t: float) -> float:
        val = float(self.tbc(t))
        if self._nnodes == 0 or self.released:
            return val
        # Relative tolerance: a step that lands on release_at still enforces the end value.
        if self.release_at is not None and t > self.release_at * (1.0 + 1e-9):
            mask = self.constraint.mask.to_numpy()
            mask[self.nodes] = 0
            self.constraint.mask.from_numpy(mask)
            self.released = True
            return val
        self._vals_field.from_numpy(np.full(self._nnodes, val, dtype=self._value_np_dtype))
        _write_scalar_dirichlet_pairs(
            self.constraint.xD,
            self._node_idx_field,
            self._vals_field,
            self._nnodes,
        )
        return val


def _records_bindings(config: SimConfig) -> bool:
    """Whether the context keeps the nodes of each condition: only a checkpoint reads them,
    and on a large mesh they are not small."""
    restart = getattr(config, "restart", None)
    return restart is not None and (
        restart.checkpoint_frequency > 0 or restart.restart_from is not None
    )


class BCContextFactory:
    """Translate ``config.boundary_conditions`` into a ``BCContext`` (Dirichlet constraints + nodal loads)."""

    @staticmethod
    def create(
        config: SimConfig,
        mesh: Any,
        nnodes: int,
        dim: int = 3,
        ti_type: Any = ti.f64,
    ) -> tuple[Any, list[TimeBCUpdater]]:
        """Return the ``BCContext`` and the time-dependent BC updaters to call each step."""
        from tifem.bc_loads import BCContext

        constraints = None
        loads_list: list[Any] = []
        time_bcs: list[TimeBCUpdater] = []

        bc_config = config.boundary_conditions

        _validate_bc_regions(bc_config, mesh)

        bindings: list[dict[str, Any]] | None = [] if _records_bindings(config) else None
        if bc_config.dirichlet:
            constraints, field_constraints, dirichlet_time_bcs = _build_dirichlet(
                bc_config.dirichlet, mesh, nnodes, dim, ti_type, bindings=bindings
            )
            time_bcs.extend(dirichlet_time_bcs)
        else:
            field_constraints = None

        explicit_loads: list[Any] = []
        nodal_rows: list[tuple[np.ndarray, np.ndarray]] = []
        for index, load_bc in enumerate(bc_config.loads):
            binding = {"condition": f"loads[{index}]", "type": load_bc.type}
            binding["region"] = load_bc.region
            if load_bc.type == "pressure" and table_face_mesh(mesh):
                pressure = _build_table_pressure_load(load_bc, mesh)
                # The implicit operators assemble f_ext and its tangent from ``loads``.
                implicit = config.physics.mechanics.analysis_type != "explicit_dynamic"
                (loads_list if implicit else explicit_loads).append(pressure)
                time_bcs.append(pressure)
                if bindings is not None:
                    bindings.append(dict(binding, load=pressure))
                continue
            if load_bc.type == "pressure":
                pressure = _build_pressure_load(load_bc, mesh, erosion=_erosion_enabled(config))
                explicit_loads.append(pressure)
                time_bcs.append(pressure)
                if bindings is not None:
                    bindings.append(dict(binding, load=pressure))
                continue
            nodal_rows.append(_nodal_load_rows(load_bc, mesh, dim))
            if bindings is not None:
                bindings.append(dict(binding, node_ids=nodal_rows[-1][0]))
        if nodal_rows:
            loads_list.append(_build_nodal_load(nodal_rows, dim, ti_type))

        return (
            BCContext(
                constraints=constraints,
                loads=loads_list or None,
                field_constraints=field_constraints or None,
                explicit_loads=explicit_loads or None,
                bindings=None if bindings is None else tuple(bindings),
            ),
            time_bcs,
        )

    @staticmethod
    def driven_displacement_pairs(
        config: SimConfig, mesh: Any, nnodes: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Displacement components that path following drives with lambda.

        A displacement entry whose value is a ``ramp``, or a ``tabular`` with exactly two
        rows, is driven: ``u_D(lambda) = v0 + lambda (v1 - v0)`` with ``v0``, ``v1`` its start
        and end values; its time fields are not used. Constant entries stay fixed. Other
        time-varying kinds, longer tables and ``after_ramp`` other than ``hold`` raise.

        Returns ``(pairs, v0, v1, nodes_by_region)``: ``(n, 2)`` (node, component) rows, their
        start and end values, and the driven nodes of each region (for error messages). A
        pair named twice keeps its last entry, as the constraint itself does.
        """
        rows: dict[tuple[int, int], tuple[float, float]] = {}
        regions: dict[str, np.ndarray] = {}
        for index, dbc in enumerate(config.boundary_conditions.dirichlet):
            if dbc.field != "displacement" or isinstance(dbc.value, (int, float)):
                continue
            value = dbc.value
            label = f"boundary_conditions.dirichlet[{index}] (region {dbc.region!r})"
            if dbc.after_ramp != "hold":
                raise ValueError(
                    f"{label}: after_ramp {dbc.after_ramp!r} is refused under solver.path "
                    "'arc_length'"
                )
            if value.type == "ramp":
                v0, v1 = float(value.start), float(value.end)
            elif value.type == "tabular" and value.table is not None and len(value.table) == 2:
                v0, v1 = float(value.table[0][1]), float(value.table[1][1])
            else:
                raise ValueError(
                    f"{label}: under solver.path 'arc_length' a driven displacement is a "
                    f"'ramp' or a two-row 'tabular'; got {value.type!r}"
                )
            nodes = _resolve_nodes(mesh, nnodes, dbc.region)
            if nodes is None or len(nodes) == 0:
                continue
            nodes = np.asarray(nodes, dtype=np.int64)
            comps = [_COMP_MAP[c] for c in (dbc.components or ["x", "y", "z"])]
            for node in nodes:
                for comp in comps:
                    rows[(int(node), comp)] = (v0, v1)
            regions[dbc.region] = np.unique(nodes)
        if not rows:
            empty = np.zeros(0, dtype=np.float64)
            return np.zeros((0, 2), dtype=np.int32), empty, empty, regions
        keys = sorted(rows)
        pairs = np.asarray(keys, dtype=np.int32)
        v0 = np.asarray([rows[k][0] for k in keys], dtype=np.float64)
        v1 = np.asarray([rows[k][1] for k in keys], dtype=np.float64)
        return pairs, v0, v1, regions

    @staticmethod
    def resolve_held_displacement(
        config: SimConfig, mesh: Any, nnodes: int
    ) -> tuple[int, tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]]:
        """Count free components and identify each held condition in original node order."""
        covered = np.zeros((nnodes, 3), dtype=bool)
        bindings = []
        for dbc in config.boundary_conditions.dirichlet:
            if dbc.field != "displacement" or dbc.after_ramp != "hold":
                continue
            nodes = _resolve_nodes(mesh, nnodes, dbc.region)
            node_ids = () if nodes is None else tuple(map(int, np.unique(nodes)))
            components = tuple(sorted({_COMP_MAP[c] for c in (dbc.components or ["x", "y", "z"])}))
            if node_ids:
                covered[np.ix_(node_ids, components)] = True
            bindings.append((dbc.region, components, node_ids))
        return covered.size - int(np.count_nonzero(covered)), tuple(bindings)

    @staticmethod
    def create_prescribed_temperature(
        config: SimConfig, mesh: Any, support: ThermalSupport | None, ti_type: Any
    ) -> tuple[BCContext, tuple[tuple[int, float], ...]]:
        """Bind constant temperatures on original mesh nodes to the active DOFs."""
        from tifem.bc_loads import BCContext, DirichletNodesScalar

        nnodes = mesh.Nnodes
        values = {}
        for bc in config.boundary_conditions.dirichlet:
            nodes = _resolve_nodes(mesh, nnodes, bc.region)
            if nodes is None or len(nodes) == 0:
                raise ValueError(f"Prescribed temperature region '{bc.region}' has no nodes")
            nodes = np.asarray(nodes, dtype=np.intp)
            if np.any((nodes < 0) | (nodes >= nnodes)):
                raise ValueError(f"Prescribed temperature region '{bc.region}' has invalid nodes")
            value = float(bc.value)
            for node in nodes:
                previous = values.setdefault(int(node), value)
                if previous != value:
                    raise ValueError(f"Conflicting prescribed temperatures on node {node}")
        original = tuple(sorted(values.items()))
        nodes = np.array([node for node, _ in original], dtype=np.intp)
        indices = nodes if support is None else support.dofs.node2dof[nodes]
        if np.any(indices < 0):
            raise ValueError("Prescribed temperature includes an inactive thermal node")

        ndof = nnodes if support is None else support.dofs.ndof
        mask = np.zeros(ndof, dtype=np.int32)
        temperature = np.zeros(ndof, dtype=np.float64)
        mask[indices] = 1
        temperature[indices] = [value for _, value in original]
        fixed = DirichletNodesScalar(
            ti.field(ti.i32, shape=ndof),
            ti.field(ti_type, shape=ndof),
            name="dirichlet_temperature",
        )
        fixed.mask.from_numpy(mask)
        fixed.xD.from_numpy(temperature)
        return BCContext(field_constraints={"temperature": fixed}), original

    @staticmethod
    def create_radiation(
        config: SimConfig, mesh: Any, ti_type: Any
    ) -> tuple[BCContext, _ThermalFaceBindings]:
        """Bind mean-face radiation to planar exterior quads."""
        from tifem.bc_loads import BCContext, RadiationBC

        faces = []
        areas = []
        properties = []
        face_bindings = []
        used_faces = set()
        for load in config.boundary_conditions.loads:
            label = f"radiation on '{load.region}'"
            quads, _, owners = _exterior_thermal_faces(load.type, load.region, mesh, None, label)
            original = _original_face_rows(owners, quads)
            if any(face in used_faces for face in original):
                raise ValueError(f"{label} overlaps another radiation load")
            used_faces.update(original)
            faces.extend(quads)
            areas.extend(_planar_quad_areas(mesh.XYZnp[quads], label))
            properties.extend([load.value] * len(quads))
            face_bindings.append((load.region, original))

        radiation = RadiationBC(n_faces=len(faces), dtype=ti_type)
        radiation.set_bc_faces(
            np.asarray(faces, dtype=np.int32),
            emissivity=np.array([value.emissivity for value in properties]),
            T_ambient=np.array([value.ambient_temperature for value in properties]),
            view_factor=np.array([value.view_factor for value in properties]),
            face_areas=np.asarray(areas, dtype=np.float64),
        )
        return BCContext(loads=[radiation]), tuple(face_bindings)

    @staticmethod
    def create_heat_flux(
        config: SimConfig, mesh: Any, support: ThermalSupport | None, ti_type: Any
    ) -> tuple[BCContext, _ThermalFaceBindings]:
        """Build a scalar context from exterior-face fluxes. See lesson L20261111-wndy."""
        from tifem.bc_loads import BCContext, NodalLoadScalar

        bc = config.boundary_conditions
        if (
            bc.dirichlet
            or bc.initial_velocity
            or any(load.type != "heat_flux" for load in bc.loads)
        ):
            raise ValueError("The standalone heat_flux context requires only scalar heat loads")
        _validate_bc_regions(bc, mesh)
        ndof = mesh.Nnodes if support is None else support.dofs.ndof
        values = np.zeros(ndof, dtype=np.float64)
        face_bindings = []
        for load in bc.loads:
            dofs, face_load, faces = _heat_flux_face_load(load, mesh, support)
            np.add.at(values, dofs.ravel(), face_load.ravel())
            face_bindings.append((load.region, faces))
        if not np.isfinite(values).all():
            raise ValueError("Integrated heat_flux must remain finite at every active node")
        ids = np.flatnonzero(values).astype(np.int32)
        if not ids.size:
            return BCContext(), tuple(face_bindings)
        indices = ti.field(ti.i32, shape=len(ids))
        indices.from_numpy(ids)
        nodal = ti.field(ti_type, shape=len(ids))
        nodal.from_numpy(values[ids])
        context = BCContext(loads=[NodalLoadScalar(indices, nodal, name="heat_flux")])
        return context, tuple(face_bindings)


def _validate_bc_regions(bc_config: Any, mesh: Any) -> None:
    """Raise if a BC names a region missing from the mesh; warn if the region has no nodes.

    Every reference is checked by its own type: only a pressure load on a table element mesh
    may name a face set; an initial velocity, a Dirichlet condition and every other load need
    a node set, also when a pressure names the same face set.
    """
    # region -> whether a face set satisfies every reference to it
    referenced: dict[str, bool] = {}

    def refer(region: str, face_set_allowed: bool) -> None:
        if region not in _SPECIAL_REGIONS:
            referenced[region] = referenced.get(region, True) and face_set_allowed

    for ivc in getattr(bc_config, "initial_velocity", []):
        refer(ivc.region, False)
    for dbc in bc_config.dirichlet:
        refer(dbc.region, False)
    face_loads = table_face_mesh(mesh)
    for load_bc in bc_config.loads:
        refer(load_bc.region, face_loads and load_bc.type == "pressure")

    if not referenced:
        return

    missing: list[str] = []
    for region_name in sorted(referenced):
        if not hasattr(mesh, "get_nodes_by_region"):
            break
        nodes = mesh.get_nodes_by_region(region_name)
        if nodes is None and not (referenced[region_name] and face_set(mesh, region_name)):
            missing.append(region_name)
        elif nodes is not None and len(nodes) == 0:
            logger.warning(
                "boundary_conditions: the node set %r has no nodes, so every entry on it does "
                "nothing.",
                region_name,
            )

    if missing:
        available = _get_available_regions(mesh)
        raise ValueError(
            f"BC region(s) not found in mesh: {missing}. Available regions: {available}"
        )


def _get_available_regions(mesh: Any) -> list[str]:
    """Extract available region names from mesh for error messages."""
    if hasattr(mesh, "get_region_names"):
        return sorted(mesh.get_region_names())
    if hasattr(mesh, "surfaces"):
        return sorted(mesh.surfaces.keys())
    if hasattr(mesh, "point_sets"):
        return sorted(mesh.point_sets.keys())
    return ["<unknown: mesh has no region listing method>"]


def _after_ramp_policy(
    dbc: DirichletBC,
    tbc: TimeDependentBC,
    nodes: np.ndarray,
    comps: list[int],
    mesh: Any = None,
) -> tuple[float | None, Any]:
    """Return ``(release_at, contact)`` for ``dbc.after_ramp`` (``(None, None)`` for hold).

    On a HEX20 mesh the wall also gets its quad8 faces, for the face-consistent hold test.
    """
    after_ramp = getattr(dbc, "after_ramp", "hold")
    if after_ramp == "hold":
        return None, None
    if tbc.bc_type == "tabular":
        release_at, start = float(tbc.table[-1][0]), float(tbc.table[0][1])
    else:
        release_at, start = float(tbc.t_end), float(tbc.start)
    if after_ramp == "release":
        return release_at, None

    from tifem.bc_loads import RigidWallContact
    from tifem.bc_loads.contact import hex20_contact_faces

    quad8_faces, xyz = None, None
    hex20 = getattr(mesh, "El_dict", {}).get("hexahedron20")
    if hex20 is not None:
        xyz = np.asarray(mesh.XYZnp, dtype=np.float64)
        quad8_faces = hex20_contact_faces(hex20["connectivity"], xyz, np.asarray(nodes))
    # The body moved along sign(start) into the wall, so the wall normal is -sign(start).
    contact = RigidWallContact(
        np.asarray(nodes),
        comps[0],
        -math.copysign(1.0, start),
        name=f"wall_{dbc.region}",
        quad8_faces=quad8_faces,
        xyz=xyz,
    )
    return release_at, contact


def _refuse_velocity_displacement_overlap(
    dirichlet_bcs: list[DirichletBC], mesh: Any, nnodes: int, dim: int
) -> None:
    """Raise when a velocity and a displacement condition prescribe the same node component.

    Both would claim the DOF: explicit dynamics overwrites the velocity with the rate of the
    displacement values, implicit dynamics would hold one of the two. Neither order is a
    defined result, so the overlap is refused once the regions resolve to nodes. Different
    components of the same node, and the same component on disjoint node sets, are fine.
    Every entry is active from t = 0 until its release, so even a displacement released
    before a velocity would take over overlaps it at the start; such a hand-over cannot be
    expressed yet.
    """
    claims: dict[str, list[tuple[int, Any, np.ndarray]]] = {"displacement": [], "velocity": []}
    for index, dbc in enumerate(dirichlet_bcs):
        if dbc.field not in claims:
            continue
        nodes = _resolve_nodes(mesh, nnodes, dbc.region)
        if nodes is None or len(nodes) == 0:
            continue
        held = np.zeros((nnodes, dim), dtype=bool)
        comps = [_COMP_MAP[c] for c in (dbc.components or ["x", "y", "z"])]
        held[np.ix_(np.asarray(nodes, dtype=np.int64), comps)] = True
        claims[dbc.field].append((index, dbc, held))
    for v_index, velocity, v_held in claims["velocity"]:
        for d_index, displacement, d_held in claims["displacement"]:
            both = np.argwhere(v_held & d_held)
            if both.size == 0:
                continue
            node, comp = (int(x) for x in both[0])
            raise ValueError(
                f"boundary_conditions.dirichlet[{v_index}] (velocity, region "
                f"'{velocity.region}') and dirichlet[{d_index}] (displacement, region "
                f"'{displacement.region}') both prescribe {len(both)} node component(s), e.g. "
                f"node {node} component '{'xyz'[comp]}'. A DOF takes one prescribed field: "
                "restrict the components or the node sets so they do not overlap. Every "
                "Dirichlet entry is active from t = 0, so a hand-over between a velocity and a "
                "displacement condition on one DOF (one released before the other starts) "
                "cannot be expressed yet."
            )


def _build_dirichlet(
    dirichlet_bcs: list[DirichletBC],
    mesh: Any,
    nnodes: int,
    dim: int,
    ti_type: Any,
    *,
    bindings: list[dict[str, Any]] | None = None,
) -> tuple[Any, dict[str, Any], list[TimeBCUpdater]]:
    """Build vector and scalar Dirichlet constraint policies from config.

    With ``bindings`` every entry appends, in configuration order, the nodes and components it
    was resolved to (``condition``, ``field``, ``region``, ``components``, ``node_ids``).
    """
    from tifem.bc_loads import DirichletNodesScalar, DirichletNodesVector

    resolved: dict[int, dict[str, Any]] = {}

    _refuse_velocity_displacement_overlap(dirichlet_bcs, mesh, nnodes, dim)

    vector_groups: dict[str, list[DirichletBC]] = {}
    scalar_bcs: list[DirichletBC] = []
    for dbc in dirichlet_bcs:
        if dbc.field in {"displacement", "velocity"}:
            vector_groups.setdefault(dbc.field, []).append(dbc)
        else:
            scalar_bcs.append(dbc)

    constraint = None
    field_constraints: dict[str, Any] = {}
    time_bcs: list[TimeBCUpdater] = []

    for field_name, field_bcs in vector_groups.items():
        # 0/1 flags: i8 (3 B/node in 3-D instead of 12)
        mask_vec = ti.Vector.field(dim, ti.i8, shape=(nnodes,))
        xD_vec = ti.Vector.field(dim, ti_type, shape=(nnodes,))
        vector_constraint = DirichletNodesVector(
            mask_vec,
            xD_vec,
            name=f"dirichlet_{field_name}",
        )

        for dbc in field_bcs:
            nodes = _resolve_nodes(mesh, nnodes, dbc.region)
            comps = [_COMP_MAP[c] for c in (dbc.components or ["x", "y", "z"])]
            resolved[id(dbc)] = {"components": comps, "node_ids": nodes}
            if nodes is None or len(nodes) == 0:
                continue

            tbc = TimeDependentBC.from_config(dbc.value)
            initial_val = tbc(0.0)

            idx_np = np.array([[n] for n in nodes], dtype=np.int32)
            vals_vec_np = np.full((len(nodes), len(comps)), initial_val, dtype=np.float64)

            vector_constraint.set_dirichlet(idx_np, comps, vals_vec_np)

            if tbc.bc_type != "constant":
                release_at, contact = _after_ramp_policy(dbc, tbc, nodes, comps, mesh)
                time_bcs.append(
                    DirichletBCUpdater(
                        tbc,
                        vector_constraint,
                        np.asarray(nodes),
                        comps,
                        release_at=release_at,
                        contact=contact,
                    )
                )

        if field_name == "displacement":
            constraint = vector_constraint
        else:
            field_constraints[field_name] = vector_constraint

    scalar_groups: dict[str, list[DirichletBC]] = {}
    for dbc in scalar_bcs:
        scalar_groups.setdefault(dbc.field, []).append(dbc)

    for field_name, field_bcs in scalar_groups.items():
        mask = ti.field(ti.i32, shape=(nnodes,))
        xD = ti.field(ti_type, shape=(nnodes,))
        scalar_constraint = DirichletNodesScalar(
            mask,
            xD,
            name=f"dirichlet_{field_name}",
        )

        for dbc in field_bcs:
            nodes = _resolve_nodes(mesh, nnodes, dbc.region)
            resolved[id(dbc)] = {"components": [], "node_ids": nodes}
            if nodes is None or len(nodes) == 0:
                continue

            tbc = TimeDependentBC.from_config(dbc.value)
            initial_val = tbc(0.0)

            idx_np = np.array([[n] for n in nodes], dtype=np.int32)
            vals_scalar_np = np.full(len(nodes), initial_val, dtype=np.float64)
            scalar_constraint.set_dirichlet(idx_np, vals_scalar_np)

            if tbc.bc_type != "constant":
                release_at, _ = _after_ramp_policy(dbc, tbc, nodes, [], mesh)
                time_bcs.append(
                    ScalarDirichletBCUpdater(
                        tbc, scalar_constraint, np.asarray(nodes), release_at=release_at
                    )
                )

        field_constraints[field_name] = scalar_constraint

    if bindings is not None:
        for index, dbc in enumerate(dirichlet_bcs):
            nodes = resolved[id(dbc)]["node_ids"]
            bindings.append(
                {
                    "condition": f"dirichlet[{index}]",
                    "field": dbc.field,
                    "region": dbc.region,
                    "components": resolved[id(dbc)]["components"],
                    "node_ids": np.asarray(() if nodes is None else nodes, dtype=np.int64),
                }
            )
    return constraint, field_constraints, time_bcs


def _erosion_enabled(config: Any) -> bool:
    damage = getattr(getattr(config, "physics", None), "damage", None)
    return getattr(getattr(damage, "erosion", None), "enabled", False) is True


def _build_pressure_load(load_bc: LoadBC, mesh: Any, *, erosion: bool = False) -> Any:
    """``PressureLoad`` on the boundary HEX8 faces of the node set ``load_bc.region``.

    The amplitude is ``TimeDependentBC.from_config(load_bc.value)``; the strategy calls the
    load with the step's end time (it is also a ``TimeBCUpdater``). With ``erosion`` the load
    also holds the element of each face, which :func:`end_pressure_with_eroded_elements` needs.
    """
    from tifem.bc_loads import PressureLoad, hex8_boundary_faces
    from tifem.bc_loads.pressure import hex8_face_owners

    nodes = resolve_load_nodes(mesh, load_bc.type, load_bc.region)
    el_dict = getattr(mesh, "El_dict", {})
    if set(el_dict) != {"hexahedron"}:
        raise NotImplementedError(
            f"pressure loads need an all-HEX8 mesh; got element types {sorted(el_dict)}"
        )
    quads = getattr(mesh, "pressure_quads", None)
    if not isinstance(quads, dict):
        faces = hex8_boundary_faces(el_dict["hexahedron"]["connectivity"], mesh.XYZnp, nodes)
    else:
        faces = quads[load_bc.region]
    return PressureLoad(
        faces,
        TimeDependentBC.from_config(load_bc.value),
        # Rows of the connectivity, which are the element ids of the erosion latch.
        owners=hex8_face_owners(el_dict["hexahedron"]["connectivity"], faces) if erosion else None,
        name=f"pressure_{load_bc.region}",
    )


def table_face_mesh(mesh: Any) -> bool:
    """Whether ``mesh`` was read for a table element whose cell has no built-in element (the
    6-node wedge), whose face loads take the table's faces."""
    return getattr(mesh, "_table", None) is not None


def face_set(mesh: Any, name: str) -> dict[str, np.ndarray] | None:
    """The faces of the face set ``name`` by meshio face type, or None when there is none."""
    mixed = getattr(mesh, "mixed_surfaces", None) or {}
    if name in mixed:
        return dict(mixed[name])
    faces = (getattr(mesh, "surfaces", None) or {}).get(name)
    if faces is None:
        return None
    by_count = {3: "triangle", 4: "quad", 6: "triangle6", 8: "quad8"}
    return {by_count.get(faces.shape[1], f"{faces.shape[1]}-node face"): faces}


def table_pressure_faces(load_bc: Any, mesh: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The faces a pressure ``load_bc`` acts on in a table element mesh, ``{type: (nodes,
    owner)}``, each in its owner's outward node order; ``ValueError`` names what is wrong.

    The region is a face set (triangles, quadrilaterals or both) or a node set
    (``tifem.bc_loads.face_pressure``); a name that is both is refused, since either reading
    could be the one meant. Needs no Taichi.
    """
    from tifem.bc_loads.face_pressure import MESHIO_FACE, node_set_faces, owned_faces

    region = load_bc.region
    where = f"pressure load on {region!r}"
    table = mesh._table
    conn = mesh.El_dict[mesh.el_type_names[0]]["connectivity"]
    faces = face_set(mesh, region)
    problem = mesh.unread_face_set_problem(region, where)
    if problem:
        raise ValueError(problem)
    nodes = mesh.get_nodes_by_region(region)
    if faces is not None and nodes is not None:
        raise ValueError(
            f"{where}: the mesh has a face set and a node set of this name; rename one"
        )
    if faces is not None:
        other = sorted(set(faces) - set(MESHIO_FACE))
        if other:
            raise ValueError(
                f"{where}: the face set holds {other} faces; a pressure on {table.cell} "
                f"elements takes {sorted(MESHIO_FACE)} faces"
            )
        owned = owned_faces(conn, table, {MESHIO_FACE[k]: v for k, v in faces.items()}, where=where)
    else:
        nodes = resolve_load_nodes(mesh, load_bc.type, region)
        owned = node_set_faces(conn, table, mesh.XYZnp, nodes, where=where)
    return owned


def _build_table_pressure_load(load_bc: LoadBC, mesh: Any) -> Any:
    """``TableFacePressureLoad`` on the faces of :func:`table_pressure_faces`."""
    from tifem.bc_loads.face_pressure import TableFacePressureLoad

    owned = table_pressure_faces(load_bc, mesh)
    return TableFacePressureLoad(
        {kind: nodes for kind, (nodes, _owner) in owned.items()},
        TimeDependentBC.from_config(load_bc.value),
        name=f"pressure_{load_bc.region}",
    )


def bind_face_pressure_loads(bc_context: Any, sim: Any) -> None:
    """Give the table face pressure loads the sim whose positions they read when a caller
    passes no state (the Krylov products of the implicit route)."""
    from tifem.bc_loads.face_pressure import TableFacePressureLoad

    for load in [*(bc_context.loads or ()), *(bc_context.explicit_loads or ())]:
        if isinstance(load, TableFacePressureLoad):
            load.bind(sim)


def end_pressure_with_eroded_elements(bc_context: Any, mechanical_op: Any) -> None:
    """Bind the pressure loads to the erosion latch of ``mechanical_op``; nothing without erosion.

    A decomposed run needs no exchange: the rank that holds a face holds its element and that
    element's latch, and the nodal forces are summed over the ranks as without erosion.
    """
    erosion = getattr(mechanical_op, "erosion", None)
    if erosion is None:
        erosion = getattr(mechanical_op, "integrator", None)
    if getattr(erosion, "_erosion", False) is not True:
        return
    for load in bc_context.explicit_loads or ():
        load.end_with_element(erosion.eroded, 2 if erosion._ero_pressure_only else 1)


def _exterior_thermal_faces(load_type, region, mesh, support, label):
    """Resolve complete exterior HEX8 quads and map their nodes to thermal DOFs."""
    from tifem.bc_loads.pressure import hex8_region_faces

    nodes = resolve_load_nodes(mesh, load_type, region)
    conn = mesh.El_dict["hexahedron"]["connectivity"]
    faces, owners, exterior = hex8_region_faces(conn, mesh.Nnodes, nodes)
    if not len(faces):
        raise ValueError(f"{label} needs at least one complete exterior HEX8 face")
    if not exterior.all():
        raise ValueError(f"{label} selects a non-exterior HEX8 face")
    dofs = faces
    if support is not None:
        if not np.isin(owners, support.original_element_ids).all():
            raise ValueError(f"{label} selects a face on an inactive thermal domain")
        if (support.dofs.node2dof[nodes] < 0).any():
            raise ValueError(f"{label} includes an inactive thermal node")
        dofs = support.dofs.node2dof[faces]
    if not np.isin(nodes, faces).all():
        raise ValueError(f"{label} includes nodes outside complete exterior HEX8 faces")
    return faces, dofs, owners


def _original_face_rows(owners, faces) -> tuple[_OriginalFace, ...]:
    return tuple(
        sorted(
            (int(owner), tuple(sorted(map(int, face))))
            for owner, face in zip(owners, faces, strict=True)
        )
    )


def _planar_quad_areas(xyz: np.ndarray, label: str) -> np.ndarray:
    """Use the diagonal cross-product area on convex planar quads. See lesson L20261112-shxt."""
    edges = xyz - xyz[:, :1, :]
    size = np.max(np.linalg.norm(edges, axis=2), axis=1)
    if not np.all((size > 0.0) & np.isfinite(size)):
        raise ValueError(f"{label} needs finite positive convex planar face geometry")
    normalized = edges / size[:, None, None]
    normal = np.cross(normalized[:, 1], normalized[:, 2])
    normal_length = np.linalg.norm(normal, axis=1)
    distance = np.abs(np.einsum("ij,ij->i", normal, normalized[:, 3]))
    sides = np.roll(normalized, -1, axis=1) - normalized
    corners = np.cross(sides, np.roll(sides, -1, axis=1))
    oriented = np.einsum("nki,ni->nk", corners, normal)
    tolerance = 64.0 * np.finfo(np.float64).eps * normal_length
    area = 0.5 * np.linalg.norm(np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 1]), axis=1)
    if not np.all(
        (normal_length > 0.0)
        & (distance <= tolerance)
        & np.all(oriented > 0.0, axis=1)
        & (area > 0.0)
        & np.isfinite(area)
    ):
        raise ValueError(f"{label} needs finite positive convex planar face geometry")
    return area


def _heat_flux_face_load(
    load: LoadBC, mesh: Any, support: ThermalSupport | None
) -> tuple[np.ndarray, np.ndarray, tuple[_OriginalFace, ...]]:
    """Integrate flux and retain the original exterior face identities."""
    from tifem.Ref_elements.face_elements import FaceQuad4

    label = f"heat_flux on '{load.region}'"
    faces, dofs, owners = _exterior_thermal_faces(load.type, load.region, mesh, support, label)
    quad = FaceQuad4()
    xyz = mesh.XYZnp[faces]
    values = np.zeros(faces.shape)
    for (xi, eta), weight in zip(quad.GP_coords, quad.GP_weights, strict=True):
        jacobian = xyz.transpose(0, 2, 1) @ quad.get_dN(xi, eta)
        area = np.linalg.norm(np.cross(jacobian[:, :, 0], jacobian[:, :, 1]), axis=1)
        if not np.all((area > 0.0) & np.isfinite(area)):
            raise ValueError(f"{label} needs finite positive face quadrature areas")
        values += area[:, None] * (quad.ShapeFunction(xi, eta) * weight * float(load.value))
    return dofs, values, _original_face_rows(owners, faces)


def _nodal_load_rows(load_bc: LoadBC, mesh: Any, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Node ids and per-node force vectors of a ``traction`` or ``body_force`` load.

    The authored vector acts once per listed node of the named node set (no element
    integration); the region goes through ``resolve_load_nodes``. A scalar value is the
    x component.
    """
    if load_bc.type in {"heat_flux", "radiation"}:
        raise NotImplementedError(
            f"{load_bc.type} requires the standalone thermal boundary context"
        )
    if load_bc.type not in ("traction", "body_force"):
        raise ValueError(f"nodal loads are traction and body_force loads, not {load_bc.type!r}")

    nodes = np.asarray(resolve_load_nodes(mesh, load_bc.type, load_bc.region), dtype=np.int64)
    if isinstance(load_bc.value, (int, float)):
        vector = np.zeros(dim, dtype=np.float64)
        vector[0] = float(load_bc.value)
    else:
        val_vec = list(load_bc.value)
        while len(val_vec) < dim:
            val_vec.append(0.0)
        vector = np.asarray(val_vec[:dim], dtype=np.float64)
    return nodes, np.tile(vector, (len(nodes), 1))


def _build_nodal_load(rows: list[tuple[np.ndarray, np.ndarray]], dim: int, ti_type: Any) -> Any:
    """One ``NodalLoadVector`` for every traction and body_force entry of a config.

    The index and value fields form one SNode tree whatever the number of entries. The
    engine allows 512 trees per program, so per-entry fields would fail setup once a
    config had a few hundred entries (one entry per node is common for consistent nodal
    forces).

    Contributions to the same node are summed on the host in config order, in the field's
    precision, so each node gets one row and the device adds have no write conflicts.
    ``f_ext`` is zeroed before loads are assembled, so the result has the same bits as
    adding the entries one after another into it.
    """
    from tifem.bc_loads import NodalLoadVector

    value_dtype = np.float32 if ti_type == ti.f32 else np.float64
    nodes = np.concatenate([node_ids for node_ids, _ in rows])
    # Round each entry's vector to the field precision before summing, as storing it did.
    values = np.concatenate([vectors.astype(value_dtype) for _, vectors in rows])
    unique_nodes, inverse = np.unique(nodes, return_inverse=True)
    summed = np.zeros((len(unique_nodes), dim), dtype=value_dtype)
    # np.add.at is unbuffered and visits the rows in order, so repeated nodes add in
    # config order.
    np.add.at(summed, inverse.reshape(-1), values)

    # Both fields are declared before either is written, so they share one SNode tree.
    idx = ti.Vector.field(1, ti.i32, shape=(len(unique_nodes),))
    vals = ti.Vector.field(dim, ti_type, shape=(len(unique_nodes),))
    idx.from_numpy(unique_nodes.astype(np.int32).reshape(-1, 1))
    vals.from_numpy(summed)
    return NodalLoadVector(idx, vals)
