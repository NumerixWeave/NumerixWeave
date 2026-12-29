"""Krylov solves on emulated slab ranks with ghost planes, padding and an empty rank.

A 2-D grid of ``NX x NY`` points (scalar or 3-vector unknowns) is cut along x into owned
slabs. Each emulated rank (``_helpers.fake_ranks.LockstepWorld``) stores its owned planes
with one ghost plane on each side and, on some ranks, a trailing padding plane; one split
gives a rank that owns no plane and stores two ghost planes only. The solver's fields have
that storage shape, and a :class:`~tisolvers.utils.collective.CollectiveSpace` with the
owned box tells the solver which entries count.

The operator is a five-point stencil plus a pointwise term, applied by each rank to its
owned planes after a refresh that overwrites its ghost planes from the owners (a gather of
the owned planes of every rank). Rows it does not own are written as NaN, so a solver that
reduced over them would fail visibly. ``stale=True`` skips the refresh and zeroes the
ghost planes instead: the deliberately broken operator.

    A x = -Lap_h x + shift x + K_p x + conv * (x[i+1] - x[i-1]) / 2

with zero Dirichlet values outside the grid, ``K_p`` a seeded symmetric positive definite
``3 x 3`` block (a positive scalar for scalar unknowns) at each global point, and ``conv``
a skew convection term that makes ``A`` nonsymmetric.

No ``from __future__ import annotations``: Taichi reads kernel annotations at runtime.
"""

import numpy as np

NX, NY = 14, 5
# Owned planes [lo, hi) per rank; "three_with_empty" has a rank that owns nothing.
SPLITS = {
    "one": ((0, NX),),
    "two_unequal": ((0, 4), (4, 14)),
    "three_with_empty": ((0, 6), (6, 6), (6, 14)),
}
# Ranks whose storage ends with a padding plane, per split.
PADDED = {"one": (0,), "two_unequal": (0,), "three_with_empty": (2,)}


def components(kind: str) -> tuple:
    return () if kind == "scalar" else (3,)


def point_blocks(kind: str) -> np.ndarray:
    """``K_p`` at every global point: ``(NX, NY)`` scalars or ``(NX, NY, 3, 3)`` blocks."""
    rng = np.random.default_rng(20261215)
    if kind == "scalar":
        return rng.uniform(0.5, 1.5, size=(NX, NY))
    q = rng.standard_normal((NX, NY, 3, 3))
    return np.einsum("xyij,xykj->xyik", q, q) / 3.0 + 0.5 * np.eye(3)


def apply_planes(xg: np.ndarray, kind: str, shift: float, conv: float) -> np.ndarray:
    """The stencil part of the operator on planes ``1 .. P-2`` of ``xg`` (planes 0 and
    P-1 are only read); ``xg`` has shape ``(P, NY, *components)``, the result
    ``(P - 2, NY, *components)``. The pointwise ``K_p`` term is added by the callers.
    """
    pad = [(0, 0), (1, 1)] + [(0, 0)] * (xg.ndim - 2)
    p = np.pad(xg, pad)
    c = p[1:-1, 1:-1]
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * c
    return -lap + shift * c + conv * 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1])


def apply_global(x: np.ndarray, kind: str, shift: float, conv: float) -> np.ndarray:
    """The operator on the whole grid (zero ghost planes outside it)."""
    pad = [(1, 1)] + [(0, 0)] * (x.ndim - 1)
    y = apply_planes(np.pad(x, pad), kind, shift, conv)
    return y + _point_term(point_blocks(kind), x, kind)


def _point_term(blocks, x, kind):
    if kind == "scalar":
        return blocks * x
    return np.einsum("xyij,xyj->xyi", blocks, x)


def dense_matrix(kind: str, shift: float, conv: float) -> np.ndarray:
    """The assembled global matrix, by applying the operator to unit vectors."""
    shape = (NX, NY, *components(kind))
    n = int(np.prod(shape))
    cols = []
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        cols.append(apply_global(e.reshape(shape), kind, shift, conv).ravel())
    return np.array(cols).T


def diagonal(kind: str, shift: float) -> np.ndarray:
    """Completed diagonal of the operator: ``(NX, NY, *components)``."""
    blocks = point_blocks(kind)
    if kind == "scalar":
        return 4.0 + shift + blocks
    return 4.0 + shift + np.einsum("xyii->xyi", blocks)


def diagonal_blocks(shift: float) -> np.ndarray:
    """Completed ``3 x 3`` diagonal blocks of the vector operator: ``(NX, NY, 3, 3)``."""
    return point_blocks("vector") + (4.0 + shift) * np.eye(3)


class SlabPiece:
    """One rank's storage map: global plane of every storage plane (-1: none)."""

    def __init__(self, split: str, rank: int):
        lo, hi = SPLITS[split][rank]
        self.lo, self.hi = lo, hi
        if hi > lo:
            planes = [lo - 1, *range(lo, hi), hi]
            self.box = (1, 1 + hi - lo)
        else:
            # Owns nothing; stores the planes on either side of its empty cut.
            planes = [lo - 1, lo]
            self.box = (1, 1)
        planes = [g if 0 <= g < NX else -1 for g in planes]
        if rank in PADDED[split]:
            planes.append(-1)
        self.planes = np.array(planes)
        self.dims = (len(planes), NY)

    def owned_sel(self):
        return slice(*self.box)

    def scatter(self, glob: np.ndarray, fill=np.nan) -> np.ndarray:
        """Storage array holding ``glob`` on owned planes and ``fill`` elsewhere."""
        out = np.full((*self.dims, *glob.shape[2:]), fill, dtype=np.float64)
        out[self.owned_sel()] = glob[self.lo : self.hi]
        return out


def make_operator(world, rank: int, piece: SlabPiece, kind: str, shift, conv, *, stale=False):
    """``apply(y, x)`` for one rank: refresh ghosts, stencil on owned planes, NaN elsewhere."""
    blocks = point_blocks(kind)[piece.lo : piece.hi]

    def apply(y, x):
        raw = x.to_numpy()
        xs = raw.astype(np.float64)
        owned = xs[piece.owned_sel()]
        full = np.concatenate(world.allgather(rank, owned), axis=0)
        held = piece.planes >= 0
        if stale:
            xs[~held] = 0.0
            xs[0] = 0.0
            xs[piece.box[1]] = 0.0
        else:
            xs[held] = full[piece.planes[held]]
            xs[~held] = 0.0
            x.from_numpy(xs.astype(raw.dtype))
        lo, hi = piece.box
        ys = np.full(xs.shape, np.nan)
        if hi > lo:
            ys[lo:hi] = apply_planes(xs[lo - 1 : hi + 1], kind, shift, conv) + _point_term(
                blocks, xs[lo:hi], kind
            )
        y.from_numpy(ys.astype(raw.dtype))

    return apply


class RecordingReductions:
    """Forwards to a provider and records every reduced value, in call order."""

    def __init__(self, inner):
        self.inner = inner
        self.log: list = []

    def world_size(self):
        return self.inner.world_size()

    def rank(self):
        return self.inner.rank()

    def sum_floats(self, values):
        out = self.inner.sum_floats(values)
        self.log.append(("sum", tuple(out)))
        return out

    def max_floats(self, values):
        out = self.inner.max_floats(values)
        self.log.append(("max", tuple(out)))
        return out

    def min_floats(self, values):
        out = self.inner.min_floats(values)
        self.log.append(("min", tuple(out)))
        return out

    def or_bits(self, value):
        out = self.inner.or_bits(value)
        self.log.append(("or", out))
        return out

    def reduce_lanes(self, field, lanes, op):
        self.inner.reduce_lanes(field, lanes, op)
        self.log.append(("lanes", lanes, op))


def log_bits(log) -> bytes:
    """A byte string that equals another rank's exactly when the logs are bitwise equal."""
    parts = []
    for entry in log:
        parts.append(repr(entry[0]).encode())
        if entry[0] in ("sum", "max", "min"):
            parts.append(np.asarray(entry[1], dtype=np.float64).tobytes())
        else:
            parts.append(repr(entry[1:]).encode())
    return b"|".join(parts)
