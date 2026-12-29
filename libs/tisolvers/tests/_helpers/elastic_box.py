"""A 3-D elastic box of HEX8 elements cut into pieces, for solver tests on emulated ranks.

The box is clamped on its face ``x = 0`` and, so that some nodes are constrained in one
component only, held in ``y`` on the face ``y = 0``. Small strain, isotropic, Poisson ratio
0.3, unit cubes as elements, Young modulus 1 unless ``moduli`` (one per element) is set. The
elements are cut into blocks along the axes; a rank stores the nodes of its own elements and, with ``layers=1``, of the elements that
touch them. A node belongs to the lowest rank among those whose own elements touch it.

Ranks are those of ``_helpers.fake_ranks.LockstepWorld``. Rows a rank does not own hold NaN in
every operator output, right-hand side and block, so a solver or preconditioner that read them
would fail visibly.
"""

import numpy as np
import taichi as ti

from tisolvers.linear import LayoutSpec, NpCSR
from tisolvers.utils.collective import CollectiveSpace

CUTS = {1: (1, 1, 1), 2: (2, 1, 1), 3: (3, 1, 1), 4: (2, 2, 1), 8: (2, 2, 2)}
_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)


def hex8_stiffness(nu=0.3):
    """``24 x 24`` stiffness of a unit cube, 2 x 2 x 2 Gauss points."""
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    stiffness = np.diag([2 * mu] * 3 + [mu] * 3)
    stiffness[:3, :3] += lam
    k = np.zeros((24, 24))
    points = 0.5 + np.array([-1.0, 1.0]) / (2 * np.sqrt(3))
    for p in np.array(np.meshgrid(points, points, points)).reshape(3, -1).T:
        factors = np.where(_CORNERS == 1, p, 1 - p)
        slope = np.where(_CORNERS == 1, 1.0, -1.0)
        grad = np.stack(
            [slope[:, d] * np.prod(np.delete(factors, d, axis=1), axis=1) for d in range(3)], axis=1
        )
        b = np.zeros((6, 24))
        for a in range(8):
            gx, gy, gz = grad[a]
            b[:, 3 * a : 3 * a + 3] = [
                [gx, 0, 0],
                [0, gy, 0],
                [0, 0, gz],
                [gy, gx, 0],
                [0, gz, gy],
                [gz, 0, gx],
            ]
        k += b.T @ stiffness @ b / 8
    return 0.5 * (k + k.T)


class ElasticBox:
    def __init__(self, dims):
        self.dims = dims
        nx, ny, nz = dims
        shape = (nx + 1, ny + 1, nz + 1)
        self.coords = np.stack(np.indices(shape), axis=-1).reshape(-1, 3).astype(float)
        self.n_nodes = len(self.coords)
        self.cells = np.stack(np.indices(dims), axis=-1).reshape(-1, 3)
        self.conn = np.ravel_multi_index(
            tuple(np.moveaxis(self.cells[:, None, :] + _CORNERS[None], -1, 0)), shape
        )
        self.free = np.ones((self.n_nodes, 3))
        self.free[self.coords[:, 0] == 0] = 0.0
        self.free[self.coords[:, 1] == 0, 1] = 0.0
        self.ke = hex8_stiffness()
        self.moduli = np.ones(len(self.conn))

    def csr(self, nodes=None):
        """The constrained matrix restricted to ``nodes`` (all by default)."""
        nodes = np.arange(self.n_nodes) if nodes is None else nodes
        local = np.full(self.n_nodes, -1)
        local[nodes] = np.arange(len(nodes))
        conn = local[self.conn]
        touching = np.any(conn >= 0, axis=1)
        conn = conn[touching]
        dofs = (3 * conn[:, :, None] + np.where(conn >= 0, 0, -(10**9))[:, :, None]) + np.arange(3)
        dofs = dofs.reshape(len(conn), 24)
        rows = np.repeat(dofs, 24, axis=1).ravel()
        cols = np.tile(dofs, (1, 24)).ravel()
        free = self.free[nodes].ravel() > 0
        values = np.outer(self.moduli[touching], self.ke.ravel()).ravel()
        inside = (rows >= 0) & (cols >= 0)
        rows, cols, values = rows[inside], cols[inside], values[inside]
        both = free[rows] & free[cols]
        fixed = np.flatnonzero(~free)
        return NpCSR(
            (
                np.concatenate([values[both], np.ones(len(fixed))]),
                (np.concatenate([rows[both], fixed]), np.concatenate([cols[both], fixed])),
            ),
            shape=(len(free), len(free)),
        )

    def diagonal_blocks(self):
        """Completed, constrained ``3 x 3`` nodal blocks."""
        blocks = np.zeros((self.n_nodes, 3, 3))
        for a in range(8):
            block = self.ke[3 * a : 3 * a + 3, 3 * a : 3 * a + 3]
            np.add.at(blocks, self.conn[:, a], self.moduli[:, None, None] * block)
        blocks *= self.free[:, :, None] * self.free[:, None, :]
        blocks += np.eye(3) * (1.0 - self.free)[:, :, None]
        return blocks

    def parts(self, ranks):
        """Rank of every element."""
        part = np.zeros(len(self.conn), dtype=int)
        for axis, count in enumerate(CUTS[ranks]):
            bounds = [b[0] for b in np.array_split(np.arange(self.dims[axis]), count)]
            index = np.searchsorted(bounds, self.cells[:, axis], side="right") - 1
            part = part * count + index
        return part


class BoxPiece:
    """Storage, exchange and operator of one rank."""

    def __init__(self, box, world, rank, layers=0, provider=None):
        self.box, self.world, self.rank = box, world, rank
        part = box.parts(world.size)
        own = box.conn[part == rank]
        held = np.zeros(box.n_nodes, dtype=bool)
        held[own] = True
        for _ in range(layers):
            held[box.conn[np.any(held[box.conn], axis=1)]] = True
        self.nodes = np.flatnonzero(held)
        owner = np.full(box.n_nodes, world.size)
        np.minimum.at(owner, box.conn.ravel(), np.repeat(part, 8))
        self.owned = owner[self.nodes] == rank
        local = np.full(box.n_nodes, -1)
        local[self.nodes] = np.arange(len(self.nodes))
        self.conn = local[own]
        self.moduli = box.moduli[part == rank]
        self.coords = box.coords[self.nodes]
        self.layout = LayoutSpec(ndim=1, dims=(len(self.nodes),), kind="vector", vec_dim=3)
        self.provider = world.reductions(rank) if provider is None else provider
        self.space = CollectiveSpace(
            self.layout, self.owned.astype(np.int32), self.provider, dtype=ti.f64
        )
        self.free = box.free[self.nodes]
        self.selection = self.field()
        self.selection.from_numpy(self.free)

    def field(self):
        return ti.Vector.field(3, ti.f64, shape=self.layout.dims)

    def scatter(self, values):
        """Global nodal values on the storage, NaN where another rank owns the node."""
        out = values[self.nodes].copy()
        out[~self.owned] = np.nan
        return np.ascontiguousarray(out)

    def _sum(self, local):
        glob = np.zeros((self.box.n_nodes, 3))
        glob[self.nodes] = local
        return sum(self.world.allgather(self.rank, glob))

    def gather(self, field):
        """Collective: the global array of the owned values of ``field``."""
        values = field.to_numpy()
        values[~self.owned] = 0.0
        return self._sum(values)

    def refresh(self, field):
        field.from_numpy(np.ascontiguousarray(self.gather(field)[self.nodes]))

    def assemble(self, field):
        field.from_numpy(np.ascontiguousarray(self._sum(field.to_numpy())[self.nodes]))

    def apply(self, y, x):
        """``y = S K S x + (I - S) x`` on owned rows, from this rank's own elements."""
        self.refresh(x)
        values = x.to_numpy()
        forces = np.zeros_like(values)
        inputs = (values * self.free)[self.conn].reshape(len(self.conn), 24)
        element = (inputs @ self.box.ke) * self.moduli[:, None]
        np.add.at(forces, self.conn, element.reshape(-1, 8, 3))
        out = self._sum(forces)[self.nodes] * self.free + values * (1.0 - self.free)
        out[~self.owned] = np.nan
        y.from_numpy(np.ascontiguousarray(out))
