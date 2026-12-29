"""Shared pieces of the restarted Krylov tests on emulated ranks (GMRES and FGMRES).

* :class:`InputRecording`: a provider log that also keeps what this rank contributed to
  each collective, so a test can show that a rank's own share would have decided a branch
  differently from the reduced value.
* :func:`reduced_bits` and :func:`check_lockstep`: every rank must see the same reduced
  values bit for bit and return the same ``(info, iterations, residual)``.
* :func:`excess`: the parity rule ``|d - s| <= rtol |s| + rtol max|s|`` as a ratio
  (at most 1 passes).
* A dense ``N_DENSE``-unknown system split over four ranks owning 10, 0, 3 and 11 rows,
  each stored between one ghost entry on either side, ranks 1 and 3 with a padding entry.

No ``from __future__ import annotations``: Taichi reads kernel annotations at runtime.
"""

import numpy as np

from _helpers.slab_krylov import RecordingReductions

RTOL = 1e-10

N_DENSE = 24
DENSE_SPLIT = ((0, 10), (10, 10), (10, 13), (13, 24))
DENSE_PADDED = (1, 3)


class InputRecording(RecordingReductions):
    """Also records what this rank put into each sum and OR, and each lane field before
    and after its reduction."""

    def sum_floats(self, values):
        out = self.inner.sum_floats(values)
        self.log.append(("sum", tuple(out), tuple(float(v) for v in values)))
        return out

    def or_bits(self, value):
        out = self.inner.or_bits(value)
        self.log.append(("or", out, int(value)))
        return out

    def reduce_lanes(self, field, lanes, op):
        before = field.to_numpy()[:lanes].astype(np.float64)
        self.inner.reduce_lanes(field, lanes, op)
        after = field.to_numpy()[:lanes].astype(np.float64)
        self.log.append(("lanes", lanes, op, before, after))


def reduced_bits(log) -> bytes:
    """The reduced values of a log as bytes; rank-local inputs are left out."""
    parts = []
    for entry in log:
        parts.append(entry[0].encode())
        if entry[0] in ("sum", "max", "min"):
            parts.append(np.asarray(entry[1], dtype=np.float64).tobytes())
        elif entry[0] == "lanes" and len(entry) == 5:
            parts.append(repr(entry[1:3]).encode() + entry[4].tobytes())
        elif entry[0] == "or":
            parts.append(repr(entry[1]).encode())
        else:
            parts.append(repr(entry[1:]).encode())
    return b"|".join(parts)


def check_lockstep(results):
    """Every rank returned the same triple and saw the same reduced values."""
    outs = [r["out"] for r in results]
    assert len({(i, it, np.float64(res).tobytes()) for i, it, res in outs}) == 1, outs
    logs = [reduced_bits(r["log"]) for r in results]
    assert all(log == logs[0] for log in logs), "ranks saw different reduced values"
    assert (len(results[0]["log"]) > 3) == (len(results) > 1)


def excess(value, expected, rtol=RTOL):
    bound = rtol * np.abs(expected) + rtol * np.abs(expected).max()
    return float(np.max(np.abs(value - expected) / bound))


def dense_problem(seed, eps):
    """``A = I + eps N`` with ``N`` seeded Gaussian, and a seeded Gaussian ``b``."""
    rng = np.random.default_rng(seed)
    a = np.eye(N_DENSE) + eps * rng.standard_normal((N_DENSE, N_DENSE))
    return a, rng.standard_normal(N_DENSE)


def dense_storage(rank):
    """Storage of one rank: a ghost entry on each side of its owned rows, maybe padding.

    Returns ``(lo, hi, box, size)``: the owned global rows ``[lo, hi)``, the owned storage
    box and the storage length.
    """
    lo, hi = DENSE_SPLIT[rank]
    size = (hi - lo) + 2 + (1 if rank in DENSE_PADDED else 0)
    return lo, hi, (1, 1 + hi - lo), size
