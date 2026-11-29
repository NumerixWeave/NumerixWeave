"""Unilateral rigid-wall contact on one nodal component (explicit dynamics).

On a bilinear (HEX8) face the hold/release test is per node. On a serendipity quad8
(HEX20) face it is face-consistent: the consistent nodal force of a uniform contact
pressure is negative at the quad8 corners (``int N_a dA`` = -1/12 of the face area), so
under compression the internal force pulls the corner nodes off the wall while the
mid-side nodes are pushed into it, and a per-node sign test releases every corner the
moment the wall replaces the velocity BC. The quad8 test therefore recovers the contact
pressure from the nodal reaction impulses by the L2 projection ``M_c p = I``
(``M_c = int N_a N_b dA`` over the contact faces, reference configuration) and holds every
touching node of a face whose resultant ``int_f p dA`` is compressive. ``M_c`` is applied
matrix-free on device and the projection is solved by the tisolvers Jacobi PCG
(:class:`Quad8FaceMass`). Erosion repacks its fixed-capacity buffers; surfaces exceeding
capacity use a cached SciPy LU factorization without further Taichi allocations.
"""

# No ``from __future__ import annotations``: Taichi kernels need evaluated annotations.
import logging
from copy import copy
from typing import Any

import numpy as np
import taichi as ti

from tifem.bc_loads._contact_surface import _HEX20_FACES, Hex20ContactSurface

logger = logging.getLogger(__name__)

_QUAD8_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))  # corner pairs of mid-edge nodes 4..7


def hex20_contact_faces(conn: np.ndarray, xyz: np.ndarray, node_set: np.ndarray) -> np.ndarray:
    """Boundary quad8 faces of a HEX20 mesh whose eight nodes all lie in ``node_set``.

    ``conn`` is ``(Ne, 20)`` in the tifem / VTK hexahedron20 order. Faces come back in the
    ``FaceQuad8`` node order (corners, then mid-edges); their orientation is irrelevant here.

    Returns:
        ``(Nf, 8)`` int64 node ids; ``(0, 8)`` when no such face exists.

    Raises:
        ValueError: a mid-edge node is far from the midpoint of its corners, i.e. the
            connectivity is not in the hexahedron20 order this table assumes.
    """
    conn = np.asarray(conn, dtype=np.int64)
    if conn.ndim != 2 or conn.shape[1] != 20 or conn.shape[0] == 0:
        return np.zeros((0, 8), dtype=np.int64)
    in_set = np.zeros(xyz.shape[0], dtype=bool)
    in_set[np.asarray(node_set, dtype=np.int64)] = True
    faces = conn[:, _HEX20_FACES].reshape(-1, 8)
    _, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    boundary = counts[inverse.reshape(-1)] == 1
    faces = faces[boundary & in_set[faces].all(axis=1)]
    if faces.shape[0] == 0:
        return np.zeros((0, 8), dtype=np.int64)
    p = xyz[faces]
    for k, (a, b) in enumerate(_QUAD8_EDGES):
        edge = np.linalg.norm(p[:, b] - p[:, a], axis=1)
        off = np.linalg.norm(p[:, 4 + k] - 0.5 * (p[:, a] + p[:, b]), axis=1)
        if np.any(off > 0.25 * edge):
            raise ValueError(
                "hex20_contact_faces: a mid-edge node is not near its edge midpoint; "
                "the HEX20 connectivity is not in the hexahedron20 (VTK) node order"
            )
    return faces


def quad8_face_quadrature(
    faces: np.ndarray, xyz: np.ndarray, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quadrature of the consistent face matrix ``M_ab = int N_a N_b dA`` over quad8 ``faces``.

    ``M_ab = sum_f sum_q da_fq N_qa N_qb`` (3 x 3 Gauss, reference geometry ``xyz``); the
    matrix itself is never formed, :class:`Quad8FaceMass` applies it matrix-free. Rows
    follow ``nodes`` (every face node must be in it).

    Returns:
        ``(local, da, shape, area)``: ``local`` the ``(Nf, 8)`` face nodes as row indices,
        ``da`` the ``(Nf, 9)`` Gauss weight times surface Jacobian [m^2], ``shape`` the
        ``(9, 8)`` shape values ``N_qa``, ``area`` the ``(Nf, 8)`` per-face ``int_f N_a dA``.
    """
    from tifem.Ref_elements.face_elements import FaceQuad8

    ref = FaceQuad8("gauss")
    lookup = {int(n): i for i, n in enumerate(np.asarray(nodes, dtype=np.int64))}
    local = np.vectorize(lookup.__getitem__, otypes=[np.int64])(faces)
    n_gp = len(ref.GP_weights)
    da = np.zeros((faces.shape[0], n_gp))
    shape = np.zeros((n_gp, 8))
    area = np.zeros((faces.shape[0], 8))
    pts = xyz[faces]  # (Nf, 8, 3)
    for q, ((xi, eta), w) in enumerate(zip(ref.GP_coords, ref.GP_weights, strict=True)):
        shape[q] = ref.ShapeFunction(xi, eta)
        dn = ref.get_dN(xi, eta)
        jac = np.cross(pts.transpose(0, 2, 1) @ dn[:, 0], pts.transpose(0, 2, 1) @ dn[:, 1])
        da[:, q] = w * np.linalg.norm(jac, axis=1)
        area += da[:, q, None] * shape[q][None]
    return local, da, shape, area


@ti.data_oriented
class Quad8FaceMass:
    """Matrix-free consistent quad8 face matrix ``y = M_c x`` and its SPD solve.

    ``M_c`` (see :func:`quad8_face_quadrature`) is applied on device as a per-node gather
    ``y_i = sum_{(f, b) ni i} sum_q da_fq N_qb sum_a N_qa x_a`` over the node-to-face
    incidence (no atomics, so the product is deterministic). ``M_c x = b`` is solved by the
    tisolvers Jacobi PCG (``diag M_c > 0``), warm-started from the previous solution. Every
    field is allocated once here and refilled in place (see lesson L20261106-yrzd).
    The layout has fixed capacity; inactive rows use a positive area-scaled diagonal and
    zero RHS. Topology changes reset the warm start because local row identities can change.
    """

    # Relative residual target. Jacobi-scaled M_c has a condition number of about 18 on
    # quad8 walls; at 1e-13 the solution matches a direct solve to ~1e-12 relative or
    # better (1e-12 gave 3e-11 on a contact run, too close to the 1e-10 contract).
    rtol = 1e-13
    maxiter = 500

    def __init__(
        self,
        local: np.ndarray,
        da: np.ndarray,
        shape: np.ndarray,
        n_nodes: int,
        *,
        face_capacity: int | None = None,
        node_capacity: int | None = None,
    ):
        from tisolvers.linear import CGPCGSolver, DiagonalPreconditioner, LayoutSpec

        self.face_capacity = max(1, len(local)) if face_capacity is None else int(face_capacity)
        self.node_capacity = max(1, n_nodes) if node_capacity is None else int(node_capacity)
        if self.face_capacity < 1 or self.node_capacity < 1:
            raise ValueError("Quad8FaceMass capacities must be positive")
        if len(local) > self.face_capacity or n_nodes > self.node_capacity:
            raise ValueError("Quad8FaceMass capacity exceeded")
        self.n = self.node_capacity  # fixed LayoutSpec length
        self.active_nodes = ti.field(ti.i32, shape=())
        self.active_faces = ti.field(ti.i32, shape=())
        self.pad_diagonal = ti.field(ti.f64, shape=())
        self._local = ti.field(ti.i32, shape=(self.face_capacity, 8))
        self._da = ti.field(ti.f64, shape=(self.face_capacity, 9))
        self._shape = ti.field(ti.f64, shape=(9, 8))
        self._ptr = ti.field(ti.i32, shape=(self.n + 1,))
        self._inc_face = ti.field(ti.i32, shape=(8 * self.face_capacity,))
        self._inc_slot = ti.field(ti.i32, shape=(8 * self.face_capacity,))
        self.diag = ti.field(ti.f64, shape=(self.n,))
        self.b = ti.field(ti.f64, shape=(self.n,))
        self.x = ti.field(ti.f64, shape=(self.n,))
        self.update_topology(local, da, shape, n_nodes)
        layout = LayoutSpec(ndim=1, dims=(self.n,), kind="scalar")
        self._precond = DiagonalPreconditioner(layout, self.diag, eps=0.0)
        self._solver = CGPCGSolver(layout, dtype=ti.f64, use_precond=True, name="quad8_face_mass")
        self._solver.set_operator(self.apply)

    def update_topology(self, local, da, shape, n_nodes: int) -> None:
        """Repack active graph in fixed storage; reset pressures when row identities change.

        Overflow raises before any device buffer is changed. No Taichi storage is allocated.
        """
        local = np.asarray(local, dtype=np.int32)
        da, shape = np.asarray(da, dtype=float), np.asarray(shape, dtype=float)
        nf = len(local)
        if nf > self.face_capacity or n_nodes > self.node_capacity:
            raise ValueError("Quad8FaceMass capacity exceeded")
        if (
            local.shape != (nf, 8)
            or da.shape != (nf, 9)
            or shape.shape != (9, 8)
            or n_nodes < 0
            or (nf == 0) != (n_nodes == 0)
        ):
            raise ValueError("Invalid quad8 topology shapes")
        if not np.array_equal(np.unique(local), np.arange(n_nodes)):
            raise ValueError("Quad8 pressure nodes must be compact and supported by faces")
        diagonal = np.zeros(n_nodes)
        np.add.at(diagonal, local.ravel(), (da @ (shape * shape)).ravel())
        if (
            not np.isfinite(da).all()
            or np.any(da <= 0)
            or not np.isfinite(diagonal).all()
            or np.any(diagonal <= 0)
        ):
            raise ValueError("Quad8 quadrature must have finite positive area")
        flat = local.ravel()
        order = np.argsort(flat, kind="stable")
        ptr = np.zeros(self.n + 1, dtype=np.int32)
        np.add.at(ptr, flat + 1, 1)
        ptr = np.cumsum(ptr).astype(np.int32)
        padded_local = np.zeros((self.face_capacity, 8), dtype=np.int32)
        padded_da = np.zeros((self.face_capacity, 9))
        inc_face = np.zeros(8 * self.face_capacity, dtype=np.int32)
        inc_slot = np.zeros_like(inc_face)
        padded_local[:nf], padded_da[:nf] = local, da
        inc_face[: len(flat)], inc_slot[: len(flat)] = order // 8, order % 8
        self._local.from_numpy(padded_local)
        self._da.from_numpy(padded_da)
        self._shape.from_numpy(np.ascontiguousarray(shape))
        self._ptr.from_numpy(ptr)
        self._inc_face.from_numpy(inc_face)
        self._inc_slot.from_numpy(inc_slot)
        self.active_nodes[None], self.active_faces[None] = n_nodes, nf
        self.pad_diagonal[None] = float(np.median(diagonal)) if n_nodes else 1.0
        self.n_active_nodes, self.n_active_faces = n_nodes, nf
        self._diagonal(self.diag)
        self.x.fill(0.0)
        self.b.fill(0.0)
        self.last_info = None

    @ti.kernel
    def _diagonal(self, d: ti.template()):
        for i in range(d.shape[0]):
            acc = 0.0
            for k in range(self._ptr[i], self._ptr[i + 1]):
                f, b = self._inc_face[k], self._inc_slot[k]
                for q in ti.static(range(self._da.shape[1])):
                    acc += self._da[f, q] * self._shape[q, b] * self._shape[q, b]
            d[i] = acc if i < self.active_nodes[None] else self.pad_diagonal[None]

    @ti.kernel
    def _matvec(self, y: ti.template(), x: ti.template()):
        # One pass per node over its faces; each face's Gauss interpolant is recomputed
        # per incident node (<= 4 on a wall), cheaper than a second kernel launch.
        for i in range(y.shape[0]):
            acc = 0.0
            for k in range(self._ptr[i], self._ptr[i + 1]):
                f, b = self._inc_face[k], self._inc_slot[k]
                for q in ti.static(range(self._da.shape[1])):
                    s = 0.0
                    for a in ti.static(range(8)):
                        s += self._shape[q, a] * x[self._local[f, a]]
                    acc += self._da[f, q] * self._shape[q, b] * s
            y[i] = acc if i < self.active_nodes[None] else self.pad_diagonal[None] * x[i]

    def apply(self, y, x) -> None:
        """``y = M_c x`` [m^2 x units of x] on device fields of length ``n``."""
        self._matvec(y, x)

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """``M_c^-1 rhs``, warm-started from the previous solution.

        Raises:
            RuntimeError: the PCG did not converge (``M_c`` is SPD, so this is a defect).
        """
        rhs = np.ascontiguousarray(rhs, dtype=np.float64)
        if rhs.shape != (self.n_active_nodes,):
            raise ValueError("Quad8FaceMass RHS must match active pressure nodes")
        if not np.any(rhs):
            self.x.fill(0.0)
            self.last_info = (0, 0, 0.0)
            return np.zeros(self.n_active_nodes)
        padded = np.zeros(self.n)
        padded[: self.n_active_nodes] = rhs
        self.b.from_numpy(padded)
        info = self._solver.solve(
            self.b, self.x, rtol=self.rtol, atol=0.0, maxiter=self.maxiter, precond=self._precond
        )
        self.last_info = info
        if info[0] != 0:
            raise RuntimeError(f"Quad8FaceMass: PCG did not converge (info, iters, rnorm) = {info}")
        return self.x.to_numpy()[: self.n_active_nodes]


class RigidWallContact:
    """Frictionless rigid wall on component ``comp`` of ``nodes``: gap ``g = s (u - w) >= 0``.

    ``s = +-1`` is the wall normal along the component, pointing into the body. The wall
    ``w`` is each node's displacement when the contact activates (``arm`` marks it due, the
    strategy activates it at the next step start). Enforcement is kinematic per explicit
    step: the predictor projects a penetrating node back onto the wall, and the corrector
    holds a touching node (``v_n = a_n = 0``) while its free update would drive it into
    the wall (compressive reaction) and leaves it free when it would separate.

    With ``quad8_faces`` (HEX20 contact faces, reference coordinates ``xyz``) a touching
    node on those faces is also held while one of its faces is in compression: the reaction
    impulses ``I_a = -m_a s v_a`` of the touching nodes (zero elsewhere) are projected onto
    the quad8 pressure space, ``M_c p = I``, and a face is compressive while its resultant
    ``P_f = int_f p dA > 0``. A node is released only when it moves off the wall and every
    face it belongs to has ``P_f <= 0``, so a face leaves the wall as a whole. The nodal
    ``p_a`` alone is not used: the L2 recovery oscillates near the face perimeter. Nodes
    not on a quad8 face keep the per-node test, so an all-HEX8 wall is unchanged.
    The face solve runs only on steps where a touching face node moves off the wall; on
    the others every touching face node is held anyway.
    """

    # Host state that arming, activation, release and erosion refresh change. Rollback
    # and checkpoints save and restore exactly these attributes.
    STATE_FIELDS = (
        "armed",
        "nodes",
        "wall",
        "touching",
        "wall_plane",
        "seed_tolerance",
        "_sim",
        "topology_version",
        "max_active_nodes",
    )

    def __init__(
        self,
        nodes: np.ndarray,
        comp: int,
        normal_sign: float,
        *,
        name: str = "",
        quad8_faces: np.ndarray | None = None,
        xyz: np.ndarray | None = None,
        face_capacity: int | None = None,
        node_capacity: int | None = None,
    ):
        self.nodes = np.asarray(nodes, dtype=np.int64)
        self.comp = int(comp)
        self.normal_sign = 1.0 if normal_sign > 0.0 else -1.0
        self.name = name
        self.armed = False
        self.wall_plane: float | None = None
        self.seed_tolerance: float | None = None
        self._reference_xyz = None if xyz is None else np.asarray(xyz, dtype=float).copy()
        self.quad8_faces = np.empty((0, 8), dtype=np.int64)
        self._surface: Hex20ContactSurface | None = None
        self._sim = None
        self._face_capacity, self._node_capacity = face_capacity, node_capacity
        self.topology_version = 0
        self.max_active_faces = self.max_active_nodes = 0
        self.face_backend = "none"
        self.wall: np.ndarray | None = None
        self.touching = np.zeros(self.nodes.shape[0], dtype=bool)

        # face_nodes indexes self.nodes, not the mesh's global node array.
        # Recovered pressure impulses have units [N s / m^2];
        # face resultants have units [N s].
        self.face_nodes: np.ndarray | None = None
        self.face_area: np.ndarray | None = None
        self.pressure_impulse: np.ndarray | None = None
        self.face_resultant: np.ndarray | None = None
        self._face_local: np.ndarray | None = None
        self._face_area_f: np.ndarray | None = None
        self._face_op: Quad8FaceMass | None = None
        self._face_solve: Any = None
        self._face_mass: np.ndarray | None = None
        if quad8_faces is not None and np.asarray(quad8_faces).size:
            if xyz is None:
                raise ValueError("RigidWallContact: quad8_faces need the reference xyz")
            self._set_quad8_faces(np.asarray(quad8_faces, dtype=np.int64), np.asarray(xyz))

    def _set_quad8_faces(self, faces: np.ndarray, xyz: np.ndarray, *, refresh=False) -> None:
        face_node_ids = np.unique(faces)
        position = {int(n): i for i, n in enumerate(self.nodes)}
        missing = [int(n) for n in face_node_ids if int(n) not in position]
        if missing:
            raise ValueError(f"RigidWallContact: quad8 face nodes {missing[:5]} not in the wall")
        self.face_nodes = np.array([position[int(n)] for n in face_node_ids], dtype=np.int64)
        local, da, shape, self._face_area_f = quad8_face_quadrature(faces, xyz, face_node_ids)
        self._face_local = local
        self.face_area = np.zeros(face_node_ids.shape[0])  # int N_a dA, < 0 at corners
        np.add.at(self.face_area, local.ravel(), self._face_area_f.ravel())
        n = len(face_node_ids)
        if not refresh:
            self._face_op = Quad8FaceMass(
                local,
                da,
                shape,
                n,
                face_capacity=self._face_capacity,
                node_capacity=self._node_capacity,
            )
            self._face_solve = self._face_op.solve
            self.face_backend = "pcg"
        elif (
            self._face_op is not None
            and len(faces) <= self._face_op.face_capacity
            and n <= self._face_op.node_capacity
        ):
            self._face_op.update_topology(local, da, shape, n)
            self._face_solve = self._face_op.solve
            self.face_backend = "pcg"
        else:
            # Overflow is explicit and correctness-preserving: no new device fields.
            from scipy.sparse import csc_matrix
            from scipy.sparse.linalg import splu

            matrix = np.einsum("fq,qa,qb->fab", da, shape, shape)
            rows = np.repeat(local, 8, axis=1).ravel()
            cols = np.tile(local, (1, 8)).ravel()
            self._face_solve = splu(csc_matrix((matrix.ravel(), (rows, cols)), shape=(n, n))).solve
            if self.face_backend != "scipy":
                logger.warning(
                    "Wall %s: %d faces / %d nodes exceed device capacity; using cached SciPy LU",
                    self.name,
                    len(faces),
                    n,
                )
            self.face_backend = "scipy"
        self.quad8_faces = faces.copy()
        self.max_active_faces = max(self.max_active_faces, len(faces))
        self.max_active_nodes = max(self.max_active_nodes, n)

    @property
    def active(self) -> bool:
        return self.wall is not None

    def get_state(self) -> dict[str, Any]:
        """Return ``STATE_FIELDS`` by reference; arrays are not copied."""
        return {name: getattr(self, name) for name in self.STATE_FIELDS}

    def set_state(self, state: dict[str, Any]) -> None:
        """Install a state returned by ``get_state``."""
        for name in self.STATE_FIELDS:
            setattr(self, name, state[name])
        self.invalidate_mass()

    def arm(self) -> None:
        self.armed = True

    def _planar_seed_plane(self, xyz: np.ndarray | None, u: np.ndarray) -> tuple[float, float]:
        """Validate the deformed seed on a local geometric scale. See lesson L20261112-qvbh."""
        error = f"Grouped HEX8 erosion wall {self.name!r} needs a finite planar activation seed"
        if xyz is None or not len(self.nodes):
            raise ValueError(error)
        reference, displacement = xyz[self.nodes], u[self.nodes]
        with np.errstate(over="ignore", invalid="ignore"):
            # Subtract the anchor before adding displacement to preserve small offsets.
            relative_x = reference - reference[0]
            relative_u = displacement - displacement[0]
            relative = relative_x + relative_u
            normal = relative[:, self.comp]
            origin = reference[0, self.comp] + displacement[0, self.comp]
            plane = origin + np.median(normal)
            scale = max(
                np.max(np.abs(relative_x)), np.max(np.abs(relative_u)), np.max(np.abs(relative))
            )
            tolerance = 64.0 * np.finfo(np.float64).eps * scale
            spread = np.ptp(normal)
        if not (np.isfinite(plane) and np.isfinite(relative).all() and spread <= tolerance):
            raise ValueError(error)
        return float(plane), float(tolerance)

    def activate(self, sim: Any, *, require_planar: bool = False) -> None:
        """Put the wall at the current displacement; the nodes start at rest on it."""
        u = sim.Displacement.to_numpy()
        xyz = self._reference_xyz
        if require_planar:
            if xyz is None and hasattr(sim, "position"):
                xyz = np.asarray(sim.position.to_numpy()).reshape(-1, 3)
            plane, tolerance = self._planar_seed_plane(xyz, u)
        self.wall = u[self.nodes, self.comp].astype(np.float64)
        # The ramp's kinematic acceleration is a BC artefact, not a wall reaction.
        for name in ("Velocity", "Velocity0", "Acceleration"):
            field = getattr(sim, name, None)
            if field is None or not hasattr(field, "to_numpy"):
                continue
            data = field.to_numpy()
            data[self.nodes, self.comp] = 0.0
            field.from_numpy(data)
        self.touching[:] = True
        self._sim = sim
        if require_planar:
            self.wall_plane = plane
            self.seed_tolerance = tolerance
        else:
            if xyz is None and hasattr(sim, "position"):
                xyz = np.asarray(sim.position.to_numpy()).reshape(-1, 3)
            if xyz is not None and len(self.nodes):
                self.wall_plane = float(np.median(xyz[self.nodes, self.comp] + self.wall))
        self._refresh_mass()

    def invalidate_mass(self) -> None:
        """Drop the cached face-node mass; the next pressure evaluation re-reads ``sim.Mass``.

        Call after any write to ``sim.Mass`` that does not go through ``activate`` or
        ``refresh_after_erosion``. A wall without quad8 faces keeps no mass cache.
        """
        if self.face_nodes is not None:
            self._face_mass = None

    def _refresh_mass(self) -> None:
        """Cache the nodal mass of the face nodes [kg] (one device download)."""
        if self.face_nodes is not None:
            mass = getattr(self._sim, "Mass", None)
            if mass is None or not hasattr(mass, "to_numpy"):
                raise RuntimeError("RigidWallContact: quad8 faces need the nodal sim.Mass")
            mass = np.asarray(mass.to_numpy(), dtype=np.float64)
            mass = mass.reshape(mass.shape[0], -1)[:, 0]
            self._face_mass = mass[self.nodes[self.face_nodes]].copy()

    def refresh_after_erosion(
        self,
        *,
        connectivity,
        erosion_state,
        sim,
        pressure_only=False,
        surface=None,
    ) -> None:
        """Synchronize exposed HEX20 faces after mechanical mass rebuilding.

        see lesson L20261110-dmjg

        The wall plane is fixed at activation. New nodes retain their velocities and
        become touching only at a closed gap. Unchanged topology retains its factorization.
        """
        if not self.active:
            return
        if self.wall_plane is None:
            raise RuntimeError("HEX20 surface refresh requires the activated wall plane")
        if surface is None:
            if self._surface is None:
                self._surface = Hex20ContactSurface(connectivity)
            surface = self._surface
        xyz = np.asarray(sim.position.to_numpy(), dtype=float).reshape(-1, 3)
        displacement = np.asarray(sim.Displacement.to_numpy()).reshape(-1, 3)
        faces = surface.wall_faces(
            erosion_state,
            xyz + displacement,
            self.comp,
            self.normal_sign,
            pressure_only=pressure_only,
        )
        self._sim = sim
        if np.array_equal(faces, self.quad8_faces):
            self._refresh_mass()
            return
        nodes = np.unique(faces)
        old_positions = {int(n): i for i, n in enumerate(self.nodes)}
        wall = self.wall_plane - xyz[nodes, self.comp]
        touching = self.normal_sign * (displacement[nodes, self.comp] - wall) <= 0.0
        for i, node in enumerate(nodes):
            old = old_positions.get(int(node))
            if old is not None:
                wall[i], touching[i] = self.wall[old], self.touching[old]
        # Stage host state so a failed factorization does not publish a partial surface.
        updated = copy(self)
        updated.nodes, updated.wall, updated.touching = nodes, wall, touching
        if len(faces):
            updated._set_quad8_faces(faces, xyz, refresh=True)
        else:
            updated.quad8_faces = faces.copy()
            updated.face_nodes = updated.face_area = None
            updated._face_local = updated._face_area_f = None
            updated._face_mass = updated._face_solve = None
            updated.face_backend = "none"
            if updated._face_op is not None:
                updated._face_op.update_topology(
                    np.empty((0, 8), dtype=int), np.empty((0, 9)), np.zeros((9, 8)), 0
                )
        updated.topology_version += 1
        updated.pressure_impulse = updated.face_resultant = None
        updated._refresh_mass()
        self.__dict__.update(updated.__dict__)

    def refresh_hex8_live_nodes(self, live, reference, displacement) -> int:
        """Retain live candidates and add new ones at the fixed wall plane."""
        if self.wall_plane is None:
            raise RuntimeError("HEX8 contact refresh requires an activated wall plane")
        keep = live[self.nodes]
        held = np.zeros(len(live), dtype=bool)
        held[self.nodes[keep]] = True
        new = np.flatnonzero(live & ~held)
        if keep.all() and not new.size:
            return 0
        new_wall = self.wall_plane - reference[new, self.comp]
        gap = self.normal_sign * (displacement[new, self.comp] - new_wall)
        self.nodes = np.concatenate((self.nodes[keep], new))
        self.wall = np.concatenate((self.wall[keep], new_wall))
        self.touching = np.concatenate((self.touching[keep], gap <= 0.0))
        self.topology_version += 1
        self.max_active_nodes = max(self.max_active_nodes, len(self.nodes))
        return int(new.size)

    def gap(self, displacement: np.ndarray) -> np.ndarray:
        """Normal gap ``s (u - w)`` per node [m]; negative = penetration."""
        return self.normal_sign * (displacement[self.nodes, self.comp] - self.wall)

    def project_displacement(self, displacement_field: Any) -> None:
        """Predictor: project penetrating nodes onto the wall and flag every touching node."""
        u = displacement_field.to_numpy()
        g = self.gap(u)
        self.touching = g <= 0.0
        penetrating = g < 0.0
        if np.any(penetrating):
            u[self.nodes[penetrating], self.comp] = self.wall[penetrating]
            displacement_field.from_numpy(u)

    def _compressive_on_faces(self, vn: np.ndarray) -> np.ndarray:
        """Touching quad8-face nodes on at least one face with a compressive resultant.

        see lesson L20261106-mmp1
        """
        if self._face_mass is None:
            self._refresh_mass()
        fn = self.face_nodes
        touching = self.touching[fn]
        impulse = np.where(touching, -self._face_mass * vn[fn], 0.0)  # [N s]
        self.pressure_impulse = np.asarray(self._face_solve(impulse))
        # Face resultant int_f p dA; the nodal values alone oscillate (L2 recovery).
        self.face_resultant = (self._face_area_f * self.pressure_impulse[self._face_local]).sum(1)
        on_compressive = np.zeros(fn.shape[0], dtype=bool)
        on_compressive[self._face_local[self.face_resultant > 0.0].ravel()] = True
        held = np.zeros(self.nodes.shape[0], dtype=bool)
        held[fn] = touching & on_compressive
        return held

    def enforce_velocity(self, velocity_field: Any, acceleration_field: Any | None) -> None:
        """Corrector: hold touching nodes pushed into the wall (or under quad8 compression)."""
        if not np.any(self.touching):
            return
        v = velocity_field.to_numpy()
        vn = self.normal_sign * v[self.nodes, self.comp]
        inward = self.touching & (vn < 0.0)
        if self._face_solve is not None:
            fn = self.face_nodes
            if np.any(self.touching[fn] & (vn[fn] >= 0.0)):
                inward = inward | self._compressive_on_faces(vn)
            else:
                # Every touching face node is already held by the per-node test, so the
                # face test cannot change the outcome: skip the solve (None = not computed).
                self.pressure_impulse = self.face_resultant = None
        if not np.any(inward):
            return
        held = self.nodes[inward]
        v[held, self.comp] = 0.0
        velocity_field.from_numpy(v)
        if acceleration_field is not None and hasattr(acceleration_field, "to_numpy"):
            a = acceleration_field.to_numpy()
            a[held, self.comp] = 0.0
            acceleration_field.from_numpy(a)
