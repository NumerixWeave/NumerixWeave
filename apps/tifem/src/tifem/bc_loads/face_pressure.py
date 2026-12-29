"""Follower pressure on the triangle and quadrilateral faces of a table element mesh.

A table element lists its faces (``tri3``, ``quad4``) with their corners counter-clockwise seen
from outside, and the mesh reader refuses inverted elements, so a face in the table's node order
points out of its element. The node order of a face in the mesh file is not trusted: every
loaded face is looked up among the faces of the elements by its set of nodes and takes the
order of the one element that owns it. A face that belongs to no element, or to two (an inner
face), is refused, and so is a face listed twice.

The region is a face set of the mesh (triangles, quadrilaterals or both), or a node set, which
selects every boundary face whose nodes all lie in it, as for HEX8 (:func:`node_set_faces`).

The load acts as HEX8's ``PressureLoad`` does: in the current configuration ``x = X + u``,
positive pressure pushing into the body, ``f_a = -p int N_a (x_xi x x_eta) dxi deta``.

* Triangle: ``x_xi x x_eta`` is constant on the flat face, so ``f_a = -p A / 3`` with the area
  vector ``A = (x_1 - x_0) x (x_2 - x_0) / 2``: the one-point rule at the centroid, exact.
* Quadrilateral: 2 x 2 Gauss points, as for HEX8. On the bilinear face ``x_xi x x_eta`` is
  linear in ``xi`` and ``eta``, so ``N_a (x_xi x x_eta)`` has degree 2 in each and the rule is
  exact for every bilinear face, flat or warped.

The tangent ``K_ext v = d f_ext / du . v`` is assembled with the same rules (:meth:`apply_Kext`)
for the implicit quasi-static route; its diagonal is zero, since each term is a cross product
with the direction it acts along.
"""

from typing import Any

import numpy as np
import taichi as ti

from .loads import ExternalLoadBase

#: Face types a table load takes, with their corner counts.
FACE_NODES = {"tri3": 3, "quad4": 4}
#: meshio's name of each face type.
MESHIO_FACE = {"triangle": "tri3", "quad": "quad4"}
#: Two selected faces of a node set meet at a crease when their normals are further apart.
CREASE_COS = float(np.cos(np.radians(45.0)))

_G = 1.0 / np.sqrt(3.0)
#: The 2 x 2 Gauss points of the bilinear face (weight 1), and its shape functions and their
#: derivatives there, ``[q][a]`` in the face's node order.
_QXI = (-_G, _G, _G, -_G)
_QETA = (-_G, -_G, _G, _G)
_CORNER_XI = (-1.0, 1.0, 1.0, -1.0)
_CORNER_ETA = (-1.0, -1.0, 1.0, 1.0)
_QN = tuple(
    tuple(0.25 * (1 + xa * xi) * (1 + ea * eta) for xa, ea in zip(_CORNER_XI, _CORNER_ETA))
    for xi, eta in zip(_QXI, _QETA)
)
_QDXI = tuple(
    tuple(0.25 * xa * (1 + ea * eta) for xa, ea in zip(_CORNER_XI, _CORNER_ETA))
    for xi, eta in zip(_QXI, _QETA)
)
_QDETA = tuple(
    tuple(0.25 * ea * (1 + xa * xi) for xa, ea in zip(_CORNER_XI, _CORNER_ETA))
    for xi, eta in zip(_QXI, _QETA)
)


def element_faces(conn: np.ndarray, table: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every face of every element: ``{type: (nodes [k][n] outward, element [k])}``."""
    conn = np.asarray(conn, dtype=np.int64)
    out: dict[str, tuple[list, list]] = {}
    for face in table.faces:
        kind, local = face[0], list(face[1])
        if kind not in FACE_NODES:
            raise ValueError(
                f"element {table.name!r} has a {kind} face; a pressure load takes tri3 and quad4"
            )
        nodes, owners = out.setdefault(kind, ([], []))
        nodes.append(conn[:, local])
        owners.append(np.arange(len(conn)))
    return {
        kind: (np.concatenate(nodes, axis=0), np.concatenate(owners))
        for kind, (nodes, owners) in out.items()
    }


def _match(keys: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row of ``keys``: how many rows of ``candidates`` hold the same set of nodes, and
    the first such row (``-1`` when none)."""
    rows = np.sort(np.concatenate((keys, candidates)), axis=1)
    _, key, counts = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
    key = key.reshape(-1)
    of_key, of_candidate = key[: len(keys)], key[len(keys) :]
    found = np.bincount(of_candidate, minlength=len(counts))[of_key]
    first = np.full(len(counts), -1, dtype=np.int64)
    first[of_candidate[::-1]] = np.arange(len(candidates))[::-1]
    return found, first[of_key]


def owned_faces(
    conn: np.ndarray, table: Any, faces: dict[str, np.ndarray], *, where: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The faces of a face set in their owner's outward node order: ``{type: (nodes, owner)}``.

    ``faces`` maps a face type (``tri3``, ``quad4``) to node lists in any order. Raises
    ``ValueError`` naming ``where`` for a face of no element, of two elements or listed twice.
    """
    known = element_faces(conn, table)
    out = {}
    for kind, given in faces.items():
        given = np.asarray(given, dtype=np.int64).reshape(-1, FACE_NODES[kind])
        if not len(given):
            continue
        sorted_given = np.sort(given, axis=1)
        _, counts = np.unique(sorted_given, axis=0, return_counts=True)
        if np.any(counts > 1):
            raise ValueError(f"{where}: {int((counts > 1).sum())} {kind} face(s) are listed twice")
        candidates, owners = known.get(kind, (np.zeros((0, FACE_NODES[kind]), np.int64), None))
        found, first = _match(given, candidates)
        for count, what in ((0, "belong to no element"), (2, "are inner faces of two elements")):
            bad = np.flatnonzero(found == count) if count == 0 else np.flatnonzero(found >= count)
            if len(bad):
                shown = "; ".join(str(given[b].tolist()) for b in bad[:3])
                raise ValueError(
                    f"{where}: {len(bad)} {kind} face(s) {what} (nodes by position in the file, from 0: {shown}"
                    f"{' ...' if len(bad) > 3 else ''}); a pressure acts on boundary faces only"
                )
        out[kind] = (candidates[first].astype(np.int32), owners[first].astype(np.int32))
    if not out:
        raise ValueError(f"{where}: the face set holds no tri3 or quad4 face")
    return out


def _normals(xyz: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Unit outward normal of each face (cross product of the diagonals for a quadrilateral)."""
    p = xyz[nodes]
    if nodes.shape[1] == 3:
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    else:
        n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def node_set_faces(
    conn: np.ndarray, table: Any, xyz: np.ndarray, node_set: np.ndarray, *, where: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The boundary faces whose nodes all lie in ``node_set``: ``{type: (nodes, owner)}``.

    The faces of a node set are found without ambiguity when the set is a surface of complete
    faces; otherwise ``ValueError`` names the reason:

    * no boundary face has all its nodes in the set;
    * a node of the set lies on none of those faces, so the set is not made of whole faces;
    * a face has each of its corners on a crease of the selection (each corner also lies on a
      selected face turned by more than 45 degrees from it). Where two loaded surfaces meet,
      such a face may belong to a third surface whose corners all happen to lie on them, such
      as a triangle across a corner of a block. A triangle needs only three nodes in the set,
      so this happens on wedge meshes where it cannot on HEX8. A face set says it exactly.
    """
    xyz = np.asarray(xyz, dtype=float)
    in_set = np.zeros(len(xyz), dtype=bool)
    in_set[np.asarray(node_set, dtype=np.int64)] = True
    selected: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_faces = element_faces(conn, table)
    for kind, (nodes, owners) in all_faces.items():
        _, inverse, counts = np.unique(
            np.sort(nodes, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        boundary = counts[inverse.reshape(-1)] == 1
        chosen = boundary & in_set[nodes].all(axis=1)
        if chosen.any():
            selected[kind] = (nodes[chosen].astype(np.int32), owners[chosen].astype(np.int32))
    if not selected:
        raise ValueError(f"{where}: no boundary face of the mesh has all its nodes in the node set")
    covered = np.zeros(len(xyz), dtype=bool)
    for nodes, _ in selected.values():
        covered[nodes] = True
    loose = np.flatnonzero(in_set & ~covered)
    if len(loose):
        raise ValueError(
            f"{where}: {len(loose)} node(s) of the node set lie on no boundary face whose nodes "
            f"are all in the set (nodes by position in the file, from 0: {loose[:5].tolist()}"
            f"{' ...' if len(loose) > 5 else ''}); the set is not a surface of whole faces. "
            "Name a face set of the mesh instead"
        )
    doubtful = _creased_faces(xyz, selected)
    if doubtful:
        raise ValueError(
            f"{where}: the faces of the node set are ambiguous: {len(doubtful)} selected face(s) "
            f"have every corner on a crease of the selection (nodes by position in the file, "
            f"from 0: {'; '.join(str(np.asarray(f).tolist()) for f in doubtful[:3])}"
            f"{' ...' if len(doubtful) > 3 else ''}), so they may belong to another surface "
            "whose corners all lie in the set. Name a face set of the mesh instead"
        )
    return selected


def _creased_faces(xyz: np.ndarray, selected: dict[str, tuple[np.ndarray, np.ndarray]]) -> list:
    """The selected faces whose every corner also lies on a selected face turned from them by
    more than 45 degrees, as node lists."""
    import scipy.sparse as sp

    faces = [row for nodes, _ in selected.values() for row in nodes]
    normals = np.concatenate([_normals(xyz, nodes) for nodes, _ in selected.values()])
    rows = np.concatenate([np.full(len(f), i) for i, f in enumerate(faces)])
    cols = np.concatenate(faces)
    n_faces = len(faces)
    incidence = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_faces, len(xyz)))
    neighbours = (incidence @ incidence.T).tocoo()
    turned = np.einsum("ij,ij->i", normals[neighbours.row], normals[neighbours.col]) < CREASE_COS
    creases = sp.csr_matrix(
        (np.ones(int(turned.sum())), (neighbours.row[turned], neighbours.col[turned])),
        shape=(n_faces, n_faces),
    )
    # [f][c] > 0: the corner c of f lies on a face turned from f
    on_crease = (creases @ incidence).multiply(incidence).tocsr()
    creased = np.diff((on_crease > 0).tocsr().indptr)
    return [faces[f] for f in np.flatnonzero(creased == np.array([len(f) for f in faces]))]


@ti.data_oriented
class TableFacePressureLoad(ExternalLoadBase):
    """Follower pressure on outward-ordered ``tri3`` and ``quad4`` faces.

    ``faces`` maps ``tri3`` and ``quad4`` to ``(Nf, n)`` node ids in their owner's outward order
    (:func:`owned_faces`, :func:`node_set_faces`); ``amplitude`` is a callable ``t -> p`` [Pa].
    The positions and displacements are those of the state passed to each call, or of the sim
    given to :meth:`bind` when a caller passes none (the Krylov products of the implicit route).
    """

    def __init__(self, faces: dict[str, np.ndarray], amplitude: Any, *, name: str = "pressure"):
        super().__init__(name=name)
        tri = np.asarray(faces.get("tri3", np.zeros((0, 3))), dtype=np.int32).reshape(-1, 3)
        quad = np.asarray(faces.get("quad4", np.zeros((0, 4))), dtype=np.int32).reshape(-1, 4)
        self.n_tri, self.n_quad = len(tri), len(quad)
        if self.n_tri + self.n_quad == 0:
            raise ValueError(f"pressure load {name!r} has no face")
        self.amplitude = amplitude
        self.pressure = float(amplitude(0.0))
        # A field of shape 0 is not allowed: keep one unused row.
        self._tri = ti.Vector.field(3, ti.i32, shape=(max(self.n_tri, 1),))
        self._quad = ti.Vector.field(4, ti.i32, shape=(max(self.n_quad, 1),))
        if self.n_tri:
            self._tri.from_numpy(np.vstack([tri, np.zeros((1, 3), np.int32)])[: max(self.n_tri, 1)])
        if self.n_quad:
            self._quad.from_numpy(
                np.vstack([quad, np.zeros((1, 4), np.int32)])[: max(self.n_quad, 1)]
            )
        self._sim: Any = None

    @property
    def faces(self) -> dict[str, np.ndarray]:
        """The loaded faces as host arrays, in the order the kernels use."""
        return {
            "tri3": self._tri.to_numpy()[: self.n_tri],
            "quad4": self._quad.to_numpy()[: self.n_quad],
        }

    def bind(self, sim: Any) -> None:
        """Read positions and displacements from ``sim`` when a caller passes no state."""
        self._sim = sim

    def set_time(self, t: float) -> float:
        """Set ``self.pressure = amplitude(t)`` (a ``TimeBCUpdater``)."""
        self.pressure = float(self.amplitude(t))
        return self.pressure

    __call__ = set_time

    def _state(self, state: Any) -> Any:
        if hasattr(state, "position") and hasattr(state, "Displacement"):
            return state
        if self._sim is None:
            raise RuntimeError(f"pressure load {self.name!r} has no state to read positions from")
        return self._sim

    @ti.kernel
    def _add_force(
        self, position: ti.template(), disp: ti.template(), out: ti.template(), s: ti.f64
    ):
        """``out[a] += s int N_a (x_xi x x_eta)`` over the faces, in current coordinates."""
        for f in range(self.n_tri):
            nodes = self._tri[f]
            x0 = position[nodes[0]] + disp[nodes[0]]
            x1 = position[nodes[1]] + disp[nodes[1]]
            x2 = position[nodes[2]] + disp[nodes[2]]
            share = (x1 - x0).cross(x2 - x0) * (s / ti.f64(6.0))
            for a in ti.static(range(3)):
                ti.atomic_add(out[nodes[a]], share)
        for f in range(self.n_quad):
            nodes = self._quad[f]
            for q in ti.static(range(4)):
                x_xi = ti.Vector([ti.f64(0.0), ti.f64(0.0), ti.f64(0.0)])
                x_eta = ti.Vector([ti.f64(0.0), ti.f64(0.0), ti.f64(0.0)])
                for a in ti.static(range(4)):
                    xa = position[nodes[a]] + disp[nodes[a]]
                    x_xi += ti.f64(_QDXI[q][a]) * xa
                    x_eta += ti.f64(_QDETA[q][a]) * xa
                nA = x_xi.cross(x_eta)  # Gauss weight 1
                for a in ti.static(range(4)):
                    ti.atomic_add(out[nodes[a]], s * ti.f64(_QN[q][a]) * nA)

    @ti.kernel
    def _add_tangent(
        self,
        position: ti.template(),
        disp: ti.template(),
        v: ti.template(),
        out: ti.template(),
        s: ti.f64,
    ):
        """``out[a] += s int N_a (v_xi x x_eta + x_xi x v_eta)``: the change of the force above
        along ``v``."""
        for f in range(self.n_tri):
            nodes = self._tri[f]
            x0 = position[nodes[0]] + disp[nodes[0]]
            x1 = position[nodes[1]] + disp[nodes[1]]
            x2 = position[nodes[2]] + disp[nodes[2]]
            v0, v1, v2 = v[nodes[0]], v[nodes[1]], v[nodes[2]]
            share = ((v1 - v0).cross(x2 - x0) + (x1 - x0).cross(v2 - v0)) * (s / ti.f64(6.0))
            for a in ti.static(range(3)):
                ti.atomic_add(out[nodes[a]], share)
        for f in range(self.n_quad):
            nodes = self._quad[f]
            for q in ti.static(range(4)):
                x_xi = ti.Vector([ti.f64(0.0), ti.f64(0.0), ti.f64(0.0)])
                x_eta = ti.Vector([ti.f64(0.0), ti.f64(0.0), ti.f64(0.0)])
                v_xi = ti.Vector([ti.f64(0.0), ti.f64(0.0), ti.f64(0.0)])
                v_eta = ti.Vector([ti.f64(0.0), ti.f64(0.0), ti.f64(0.0)])
                for a in ti.static(range(4)):
                    xa = position[nodes[a]] + disp[nodes[a]]
                    x_xi += ti.f64(_QDXI[q][a]) * xa
                    x_eta += ti.f64(_QDETA[q][a]) * xa
                    v_xi += ti.f64(_QDXI[q][a]) * v[nodes[a]]
                    v_eta += ti.f64(_QDETA[q][a]) * v[nodes[a]]
                dA = v_xi.cross(x_eta) + x_xi.cross(v_eta)
                for a in ti.static(range(4)):
                    ti.atomic_add(out[nodes[a]], s * ti.f64(_QN[q][a]) * dA)

    def assemble_fext(self, state: Any, out_fext, *, add: bool = True) -> None:
        """``out_fext += f_ext`` with ``f_ext = -p int N n da``."""
        if not add:
            out_fext.fill(0.0)
        sim = self._state(state)
        self._add_force(sim.position, sim.Displacement, out_fext, -self.pressure)

    def subtract_from_internal_force(self, sim: Any, force) -> None:
        """``force -= f_ext`` (the explicit residual ``F_int - F_ext``)."""
        if self.pressure != 0.0:
            self._add_force(sim.position, sim.Displacement, force, self.pressure)

    def contributes_tangent(self) -> bool:
        return True

    def apply_Kext(self, v, state: Any, out_y) -> None:
        """``out_y += K_ext v``, ``K_ext = d f_ext / du`` at the current displacement."""
        if self.pressure != 0.0:
            sim = self._state(state)
            self._add_tangent(sim.position, sim.Displacement, v, out_y, -self.pressure)
