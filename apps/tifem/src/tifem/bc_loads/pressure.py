"""Follower boundary pressure for explicit dynamics: ``PressureLoad`` and ``hex8_boundary_faces``.

A pressure ``p(t)`` (positive = compressive, pushing into the body) acts on bilinear quad faces
in the CURRENT configuration: the traction is ``t = -p n`` with ``n`` the outward normal, and
the consistent nodal force ``f_a = -p int N_a (x_xi x x_eta) dxi deta`` is integrated with 2 x 2
Gauss points over the deformed face ``x = X + u``. The explicit strategy subtracts it from the
internal force before the corrector (``F = F_int - F_ext``, ``a = -F / M``).
"""

from typing import Any

import numpy as np
import taichi as ti

from .loads import ExternalLoadBase

# HEX8 faces, each ordered so that x_xi x x_eta points out of a positively oriented element.
# Public: tifem.Mesh.partition numbers exterior faces by row of this table, and saved partition
# pieces store those numbers, so reordering the rows changes what a saved piece means.
HEX8_FACES = np.array(
    [
        [0, 3, 2, 1],  # z-
        [4, 5, 6, 7],  # z+
        [0, 1, 5, 4],  # y-
        [1, 2, 6, 5],  # x+
        [2, 3, 7, 6],  # y+
        [3, 0, 4, 7],  # x-
    ],
    dtype=np.int64,
)
HEX8_FACES.setflags(write=False)
# 2 x 2 Gauss points (weight 1) of the bilinear face, in the face node order.
_G = 1.0 / np.sqrt(3.0)
_QXI = (-_G, _G, _G, -_G)
_QETA = (-_G, -_G, _G, _G)


def hex8_boundary_faces(conn: np.ndarray, xyz: np.ndarray, node_set: np.ndarray) -> np.ndarray:
    """Outward-ordered boundary quads of a HEX8 mesh whose four nodes all lie in ``node_set``.

    A boundary face belongs to exactly one element. The ordering is checked against the
    element centroid (reversed when the element is inverted), so ``x_xi x x_eta`` points out.

    Returns:
        ``(Nf, 4)`` int32 node ids.

    Raises:
        ValueError: no boundary face of the mesh lies in the node set.
    """
    conn = np.asarray(conn, dtype=np.int64)
    faces, owners, boundary = hex8_region_faces(conn, xyz.shape[0], node_set)
    faces, owners = faces[boundary], owners[boundary]
    if faces.shape[0] == 0:
        raise ValueError("no boundary HEX8 face has all four nodes in the pressure node set")
    p = xyz[faces]  # (Nf, 4, 3)
    area = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    outward = p.mean(axis=1) - xyz[conn[owners]].mean(axis=1)
    flip = np.einsum("ij,ij->i", area, outward) < 0.0
    faces[flip] = faces[flip][:, ::-1]
    return faces.astype(np.int32)


def hex8_region_faces(
    conn: np.ndarray, node_count: int, node_set: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return matching HEX8 quads, their element owners and exterior-face flags."""
    conn = np.asarray(conn, dtype=np.int64)
    in_set = np.zeros(node_count, dtype=bool)
    in_set[np.asarray(node_set, dtype=np.int64)] = True
    faces = conn[:, HEX8_FACES].reshape(-1, 4)
    owners = np.repeat(np.arange(conn.shape[0]), 6)
    keys = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    select = in_set[faces].all(axis=1)
    boundary = counts[inverse.reshape(-1)[select]] == 1
    return faces[select], owners[select], boundary


@ti.data_oriented
class PressureLoad(ExternalLoadBase):
    """Follower pressure on quad faces; the amplitude is set per step by ``set_time``.

    ``faces`` are ``(Nf, 4)`` node ids ordered outward (``hex8_boundary_faces``); ``amplitude`` is
    a callable ``t -> p`` [Pa]. Explicit dynamics only (no tangent).
    """

    def __init__(self, faces: np.ndarray, amplitude: Any, *, name: str = "pressure"):
        super().__init__(name=name)
        faces = np.asarray(faces, dtype=np.int32)
        self.n_faces = int(faces.shape[0])
        self.amplitude = amplitude
        self.pressure = float(amplitude(0.0))
        self._faces = ti.Vector.field(4, ti.i32, shape=(self.n_faces,))
        self._faces.from_numpy(faces)

    def set_time(self, t: float) -> float:
        """Set ``self.pressure = amplitude(t)`` (a ``TimeBCUpdater``)."""
        self.pressure = float(self.amplitude(t))
        return self.pressure

    __call__ = set_time

    @ti.kernel
    def _add_force(
        self, position: ti.template(), disp: ti.template(), out: ti.template(), s: float
    ):
        """``out[a] += s int N_a (x_xi x x_eta)`` over every face (current coordinates)."""
        for f in range(self.n_faces):
            nodes = self._faces[f]
            x = ti.Matrix.zero(float, 4, 3)
            for a in ti.static(range(4)):
                xa = position[nodes[a]] + disp[nodes[a]]
                for c in ti.static(range(3)):
                    x[a, c] = xa[c]
            for q in ti.static(range(4)):
                xi = ti.static(_QXI[q])
                eta = ti.static(_QETA[q])
                N = ti.Vector(
                    [
                        0.25 * (1 - xi) * (1 - eta),
                        0.25 * (1 + xi) * (1 - eta),
                        0.25 * (1 + xi) * (1 + eta),
                        0.25 * (1 - xi) * (1 + eta),
                    ]
                )
                dxi = ti.Vector(
                    [-0.25 * (1 - eta), 0.25 * (1 - eta), 0.25 * (1 + eta), -0.25 * (1 + eta)]
                )
                deta = ti.Vector(
                    [-0.25 * (1 - xi), -0.25 * (1 + xi), 0.25 * (1 + xi), 0.25 * (1 - xi)]
                )
                x_xi = ti.Vector([0.0, 0.0, 0.0])
                x_eta = ti.Vector([0.0, 0.0, 0.0])
                for a in ti.static(range(4)):
                    for c in ti.static(range(3)):
                        x_xi[c] += dxi[a] * x[a, c]
                        x_eta[c] += deta[a] * x[a, c]
                nA = x_xi.cross(x_eta)  # Gauss weight 1
                for a in ti.static(range(4)):
                    for c in ti.static(range(3)):
                        ti.atomic_add(out[nodes[a]][c], s * N[a] * nA[c])

    def assemble_fext(self, state: Any, out_fext, *, add: bool = True) -> None:
        """``out_fext += f_ext`` with ``f_ext = -p int N n da``; ``state`` is the sim."""
        if not add:
            out_fext.fill(0.0)
        self._add_force(state.position, state.Displacement, out_fext, -self.pressure)

    def subtract_from_internal_force(self, sim: Any, force) -> None:
        """``force -= f_ext`` (the explicit residual ``F_int - F_ext``)."""
        if self.pressure != 0.0:
            self._add_force(sim.position, sim.Displacement, force, self.pressure)
