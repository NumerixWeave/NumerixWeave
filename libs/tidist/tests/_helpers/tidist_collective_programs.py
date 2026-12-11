"""Per-rank programs for the reduction and status tests, plus an in-process fake world.

The rank functions run inside ``run_ranks`` (see ``tidist_rank_programs``). ``FakeWorld``
plays the other ranks of an ``allgather_array`` in a single process, for unit tests.

No ``from __future__ import annotations`` here: Taichi reads kernel annotations at runtime.
"""

import math
import sys
from pathlib import Path

import numpy as np

from tidist.status import install_abort_handler
from tidist.transport import Message

# Per-rank contributions chosen so that the summation order shows in the result: folding in
# rank order gives (1 + 1e16) - 1e16 = 0 and (0.1 + 0.2) + 0.3 = 0.6000000000000001, while
# starting from rank 1 gives 1.0 and 0.6.
SUM_VALUES = ((1.0, 0.1), (1e16, 0.2), (-1e16, 0.3))
# Ties between signed zeros: the lower rank's value is kept, whichever rank folds.
MIN_VALUES = ((0.0,), (-0.0,), (0.0,))
MAX_VALUES = ((-0.0,), (0.0,), (-0.0,))


def as_bytes(values) -> bytes:
    """The float64 bit patterns of ``values``, for bitwise comparison."""
    return np.asarray(values, dtype=np.float64).tobytes()


def reductions(ctx) -> dict:
    """Every ``CommReductions`` method on three ranks; floats returned as raw bytes."""
    red = ctx.reductions
    r = ctx.rank
    nan_row = (math.nan if r == 1 else 1.0, 2.0)
    return {
        "world": red.world_size(),
        "sum": as_bytes(red.sum_floats(SUM_VALUES[r])),
        "min": as_bytes(red.min_floats(MIN_VALUES[r])),
        "max": as_bytes(red.max_floats(MAX_VALUES[r])),
        "or": red.or_bits(1 << (2 * r)),
        "empty": red.sum_floats(()),
        "nan_sum": as_bytes(red.sum_floats(nan_row)),
        "nan_min": as_bytes(red.min_floats(nan_row)),
        "nan_max": as_bytes(red.max_floats(nan_row)),
    }


def lanes(ctx) -> dict:
    """``reduce_lanes`` on a float64 and an int32 Taichi field; the last entry is not reduced."""
    import taichi as ti

    r = ctx.rank
    f = ti.field(ti.f64, shape=4)
    f.from_numpy(np.array([SUM_VALUES[r][0], SUM_VALUES[r][1], float(r), 100.0 + r]))
    ctx.reductions.reduce_lanes(f, 3, "sum")
    g = ti.field(ti.i32, shape=3)
    g.from_numpy(np.array([1 << r, 8 * r, -1], dtype=np.int32))
    ctx.reductions.reduce_lanes(g, 2, "or")
    return {"f": f.to_numpy().tobytes(), "g": g.to_numpy().tolist()}


def step_status(ctx) -> dict:
    """A clean boundary, a boundary where ranks 1 and 2 fail, then a clean one again."""
    status = ctx.status.step_status(
        failures={"non_finite": FloatingPointError, "inversion": RuntimeError},
        scalars={"dt": "min", "k2": "max", "work": "sum"},
    )
    r = ctx.rank
    status.contribute("dt", 0.5 / (r + 1))
    status.contribute("dt", 1.0)  # combined locally with min
    status.contribute("k2", float(r))
    status.contribute("work", SUM_VALUES[r][1])
    first = status.check()
    if r == 1:
        status.fail("non-finite value in field 'phi'", kind="non_finite")
        status.fail("second failure on the same rank", kind="inversion")
    if r == 2:
        status.fail(RuntimeError("inverted element 7"), kind="inversion")
    try:
        status.check()
    except BaseException as exc:  # every rank must land here with the same exception
        raised = (type(exc).__name__, str(exc), exc.failing_ranks, exc.__cause__ is not None)
    else:
        raised = None
    return {"first": first, "raised": raised, "after": status.check()}


def abort_outside_boundary(ctx, failing_rank: int, log_dir: str) -> None:
    """``failing_rank`` hits an uncaught exception between two exchanges, with the backstop."""
    log = open(Path(log_dir) / f"rank{ctx.rank}.log", "w")  # noqa: SIM115 -- the hook writes it
    install_abort_handler(ctx.transport, stream=log)
    t = ctx.transport
    peer = (ctx.rank + 1) % ctx.size
    src = (ctx.rank - 1) % ctx.size
    t.exchange([Message(peer, 0, np.ones(1))], [Message(src, 0, np.zeros(1))])
    if ctx.rank == failing_rank:
        try:
            raise RuntimeError("deliberate failure outside a status boundary")
        except RuntimeError:
            # The harness catches whatever the rank function raises, so hand the exception to
            # the hook the way the interpreter does for an uncaught one.
            sys.excepthook(*sys.exc_info())
    t.exchange([Message(peer, 1, np.ones(1))], [Message(src, 1, np.zeros(1))])


class Aborted(Exception):
    """Raised by ``FakeWorld.abort`` in place of ending the test process."""


class FakeWorld:
    """Rank ``rank`` of a world whose other ranks contribute fixed rows to each gather.

    ``rows`` holds one entry per ``allgather_array`` call: the full list of R rows, with
    this rank's row replaced by what it passes in.
    """

    def __init__(self, rank: int, rows: list) -> None:
        self._rank = rank
        self._rows = list(rows)
        self._size = len(self._rows[0]) if self._rows else 2
        self.gathers = 0
        self.aborted_with = None

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size

    def allgather_array(self, values, timeout=None):
        rows = [np.asarray(row) for row in self._rows.pop(0)]
        rows[self._rank] = np.asarray(values)
        self.gathers += 1
        return np.stack(rows)

    def abort(self, errorcode: int = 1):
        self.aborted_with = errorcode
        raise Aborted(errorcode)
