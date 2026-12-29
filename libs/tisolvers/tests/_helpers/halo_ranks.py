"""A periodic 1-D ghost exchange on emulated ranks (``_helpers.fake_ranks.LockstepWorld``).

Each rank stores its owned points ``[lo, hi)`` of a periodic grid of ``n`` points at
``box = (b0, b1)`` of its storage, with one ghost entry on either side (``b0 - 1`` and
``b1``). :func:`refresh_periodic_ghosts` overwrites the two ghosts with the owners'
values of the points ``lo - 1`` and ``hi`` (modulo ``n``): one collective of the world,
made by every rank on every call, a rank that owns nothing included. The emulation
gathers every rank's owned points (the world has no point-to-point messages); a rank
reads only its two neighbours' values from the gather, as a halo exchange would.
"""

import numpy as np


def refresh_periodic_ghosts(world, rank: int, xs: np.ndarray, lo: int, hi: int, box, n: int):
    """Write the two ghosts of ``xs`` (this rank's storage) in place and return it."""
    b0, b1 = box
    owned = np.array(xs[b0:b1], dtype=np.float64)
    full = np.concatenate(world.allgather(rank, owned))
    assert len(full) == n
    xs[b0 - 1] = full[(lo - 1) % n]
    xs[b1] = full[hi % n]
    return xs
