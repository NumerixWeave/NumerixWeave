"""``BCContextFactory``: build the ``BCContext`` and time-dependent Dirichlet updaters from ``SimConfig``."""

from __future__ import annotations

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

        if bc_config.dirichlet:
            constraints, field_constraints, dirichlet_time_bcs = _build_dirichlet(
                bc_config.dirichlet, mesh, nnodes, dim, ti_type
            )
            time_bcs.extend(dirichlet_time_bcs)
        else:
            field_constraints = None

        explicit_loads: list[Any] = []
        for load_bc in bc_config.loads:
            if load_bc.type == "pressure":
                pressure = _build_pressure_load(load_bc, mesh)
                explicit_loads.append(pressure)
                time_bcs.append(pressure)
                continue
            loads_list.append(_build_load(load_bc, mesh, nnodes, dim, ti_type))

        return (
            BCContext(
                constraints=constraints,
                loads=loads_list or None,
                field_constraints=field_constraints or None,
                explicit_loads=explicit_loads or None,
            ),
            time_bcs,
        )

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
    """Raise if a BC names a region missing from the mesh (empty regions are allowed)."""
    referenced: set[str] = set()
    for ivc in getattr(bc_config, "initial_velocity", []):
        if ivc.region not in _SPECIAL_REGIONS:
            referenced.add(ivc.region)
    for dbc in bc_config.dirichlet:
        if dbc.region not in _SPECIAL_REGIONS:
            referenced.add(dbc.region)
    for load_bc in bc_config.loads:
        if load_bc.region not in _SPECIAL_REGIONS:
            referenced.add(load_bc.region)

    if not referenced:
        return

    missing: list[str] = []
    for region_name in sorted(referenced):
        if not hasattr(mesh, "get_nodes_by_region"):
            break
        nodes = mesh.get_nodes_by_region(region_name)
        if nodes is None:
            missing.append(region_name)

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
) -> tuple[Any, dict[str, Any], list[TimeBCUpdater]]:
    """Build vector and scalar Dirichlet constraint policies from config."""
    from tifem.bc_loads import DirichletNodesScalar, DirichletNodesVector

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
            if nodes is None or len(nodes) == 0:
                continue

            comps = [_COMP_MAP[c] for c in (dbc.components or ["x", "y", "z"])]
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

    return constraint, field_constraints, time_bcs


def _build_pressure_load(load_bc: LoadBC, mesh: Any) -> Any:
    """``PressureLoad`` on the boundary HEX8 faces of the node set ``load_bc.region``.

    The amplitude is ``TimeDependentBC.from_config(load_bc.value)``; the strategy calls the
    load with the step's end time (it is also a ``TimeBCUpdater``).
    """
    from tifem.bc_loads import PressureLoad, hex8_boundary_faces

    nodes = resolve_load_nodes(mesh, load_bc.type, load_bc.region)
    el_dict = getattr(mesh, "El_dict", {})
    if set(el_dict) != {"hexahedron"}:
        raise NotImplementedError(
            f"pressure loads need an all-HEX8 mesh; got element types {sorted(el_dict)}"
        )
    faces = hex8_boundary_faces(el_dict["hexahedron"]["connectivity"], mesh.XYZnp, nodes)
    return PressureLoad(
        faces, TimeDependentBC.from_config(load_bc.value), name=f"pressure_{load_bc.region}"
    )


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


def _build_load(
    load_bc: LoadBC,
    mesh: Any,
    nnodes: int,
    dim: int,
    ti_type: Any,
) -> Any:
    """Build the ``NodalLoadVector`` of a ``traction`` or ``body_force`` load.

    The authored vector acts once per listed node of the named node set (no element
    integration); the region goes through ``resolve_load_nodes``.
    """
    from tifem.bc_loads import NodalLoadVector

    if load_bc.type in {"heat_flux", "radiation"}:
        raise NotImplementedError(
            f"{load_bc.type} requires the standalone thermal boundary context"
        )
    if load_bc.type not in ("traction", "body_force"):
        raise ValueError(f"_build_load builds traction and body_force loads, not {load_bc.type!r}")

    nodes = resolve_load_nodes(mesh, load_bc.type, load_bc.region)

    n_loads = len(nodes)

    idx = ti.Vector.field(1, ti.i32, shape=(n_loads,))
    idx.from_numpy(np.array([[n] for n in nodes], dtype=np.int32))

    if isinstance(load_bc.value, (int, float)):
        vals_np = np.zeros((n_loads, dim), dtype=np.float64)
        vals_np[:, 0] = float(load_bc.value)
    else:
        val_vec = list(load_bc.value)
        while len(val_vec) < dim:
            val_vec.append(0.0)
        vals_np = np.tile(val_vec[:dim], (n_loads, 1)).astype(np.float64)

    vals = ti.Vector.field(dim, ti_type, shape=(n_loads,))
    vals.from_numpy(vals_np)

    return NodalLoadVector(idx, vals)
