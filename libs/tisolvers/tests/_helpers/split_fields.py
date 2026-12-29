"""Fields of one emulated rank that owns a contiguous slice of the grid points.

A :class:`RankStorage` stores the owned points between two ghost points and, on all but the first
rank, one padding point. Every entry the rank does not own is written as NaN, so a reduction that
read one would poison the result. ``rows=None`` is the whole grid without ghosts.

No ``from __future__ import annotations``: Taichi reads kernel annotations at runtime.
"""

import numpy as np
import taichi as ti

from tisolvers.utils.collective import CollectiveSpace
from tisolvers.utils.layout import Layout


class RankStorage:
    def __init__(self, points, *, world=None, rank=0, rows=None, provider=None, dtype=ti.f64):
        ghosts = 0 if rows is None else 1
        lo, hi = (0, points) if rows is None else rows
        self.world, self.rank, self.dtype = world, rank, dtype
        self.provider = provider
        self.rows = slice(lo, hi)
        self.sel = slice(ghosts, ghosts + hi - lo)
        self.size = hi - lo + 2 * ghosts + (1 if rank > 0 else 0)
        self.box = None if rows is None else ((self.sel.start, self.sel.stop),)

    def space(self, comps=(), **kw):
        """The rank's ``CollectiveSpace`` for this component shape; None without a provider."""
        if self.provider is None:
            return None
        layout = Layout.from_components((self.size,), comps)
        return CollectiveSpace(layout, self.box, self.provider, dtype=self.dtype, **kw)

    def field(self, values):
        """A field with the owned part of the global ``values`` and NaN elsewhere."""
        values = np.asarray(values, dtype=np.float64)
        comps = values.shape[1:]
        f = (
            ti.Matrix.field(*comps, self.dtype, shape=self.size)
            if len(comps) == 2
            else ti.field(self.dtype, shape=self.size)
        )
        self.store(f, values)
        return f

    def store(self, f, values):
        """Write the owned part of the global ``values``; the other entries become NaN."""
        values = np.asarray(values, dtype=np.float64)
        out = np.full((self.size, *values.shape[1:]), np.nan)
        out[self.sel] = values[self.rows]
        f.from_numpy(out.astype(np.float32 if self.dtype == ti.f32 else np.float64))

    def owned(self, f):
        return f.to_numpy()[self.sel].astype(np.float64)

    def gather(self, f):
        """The global array of a field: a collective on several ranks."""
        own = self.owned(f)
        return own if self.world is None else np.concatenate(self.world.allgather(self.rank, own))


def run_ranks(world, programs):
    """``world.run`` after Taichi allocated every field that was given by its shape.

    It does that at the next launch otherwise, which would be in the thread of a rank, and only its
    main thread may allocate.
    """
    ti.sync()
    return world.run(programs)


def outcomes(world, programs):
    """What each rank returned or raised; a rank that raises does not stop the others."""

    def caught(program):
        def run():
            try:
                return program()
            except Exception as exc:
                return exc

        return run

    return run_ranks(world, [caught(p) for p in programs])
