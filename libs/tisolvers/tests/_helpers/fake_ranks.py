"""In-process reduction providers for testing the solver reduction seam.

``LockstepWorld`` emulates R ranks inside one process: each rank runs in its own thread, and
the threads take turns so that only one of them runs Taichi code at a time. A rank runs until
it enters a collective, hands the turn to the next rank, and the last rank to arrive folds
the R contributions in rank order (float64, ``((v0 + v1) + v2) + ...``, the same rule as
``tidist.reductions.fold_rank_order``) and hands the turn back to rank 0. Every rank then
reads the same Python object, so the results are bitwise identical on every rank.

``ScalingReductions`` is a one-process provider that pretends to be ``k`` identical ranks:
every sum is multiplied by ``k``. ``CountingReductions`` wraps a provider and counts calls.

No ``from __future__ import annotations``: Taichi reads kernel annotations at runtime.
"""

import threading

import numpy as np

WAIT_TIMEOUT_S = 120.0


class WorldFailure(RuntimeError):
    """Another rank of the lockstep world failed or the world timed out."""


class LockstepWorld:
    """R emulated ranks with strict turn-taking; see the module docstring."""

    def __init__(self, size: int):
        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}")
        self.size = size
        self._cond = threading.Condition()
        self._turn = 0
        self._round = 0
        self._slots = [None] * size
        self._results: dict = {}
        self._failure: BaseException | None = None

    def reductions(self, rank: int) -> "RankReductions":
        """The reduction provider of ``rank``."""
        return RankReductions(self, rank)

    def allgather(self, rank: int, array) -> list:
        """Collective: every rank's ``array`` (a copy), in rank order."""
        return self._collective(rank, np.array(array, copy=True), list)

    def run(self, programs) -> list:
        """Run ``programs[r]()`` as rank ``r`` in its own thread; return the results.

        Raises the first failure of any rank (the other ranks are released with
        :class:`WorldFailure`).
        """
        if len(programs) != self.size:
            raise ValueError(f"need {self.size} programs, got {len(programs)}")
        self._turn = 0  # the last run of this world left the turn after its last rank
        results = [None] * self.size
        errors: list = [None] * self.size

        def target(rank):
            try:
                self._wait(lambda: self._turn == rank)
                results[rank] = programs[rank]()
                with self._cond:
                    self._turn = rank + 1
                    self._cond.notify_all()
            except BaseException as exc:
                errors[rank] = exc
                with self._cond:
                    if self._failure is None:
                        self._failure = exc
                    self._cond.notify_all()

        threads = [
            threading.Thread(target=target, args=(r,), daemon=True) for r in range(self.size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(WAIT_TIMEOUT_S * 2)
        first = next((e for e in errors if e is not None and not isinstance(e, WorldFailure)), None)
        if first is None:
            first = next((e for e in errors if e is not None), None)
        if first is not None:
            raise first
        if any(t.is_alive() for t in threads):
            raise WorldFailure("lockstep world timed out")
        return results

    def _wait(self, predicate) -> None:
        with self._cond:
            ok = self._cond.wait_for(
                lambda: self._failure is not None or predicate(), timeout=WAIT_TIMEOUT_S
            )
            if self._failure is not None:
                raise WorldFailure("another rank failed") from self._failure
            if not ok:
                raise WorldFailure("timed out waiting for the turn")

    def _collective(self, rank: int, payload, fold):
        with self._cond:
            if self._failure is not None:
                raise WorldFailure("another rank failed") from self._failure
            if self._turn != rank:
                raise WorldFailure(f"rank {rank} entered a collective out of turn")
            my_round = self._round
            self._slots[rank] = payload
            if rank == self.size - 1:
                self._results[my_round] = fold(list(self._slots))
                self._slots = [None] * self.size
                self._round += 1
                self._turn = 0
            else:
                self._turn = rank + 1
            self._cond.notify_all()
        self._wait(lambda: self._round > my_round and self._turn == rank)
        return self._results[my_round]


def _fold_floats(op):
    def fold(rows):
        acc = list(rows[0])
        for row in rows[1:]:
            if len(row) != len(acc):
                raise ValueError("ranks contributed different lengths")
            acc = [op(a, b) for a, b in zip(acc, row, strict=True)]
        return tuple(acc)

    return fold


class RankReductions:
    """One rank's view of a :class:`LockstepWorld`; implements the reduction protocol."""

    def __init__(self, world: LockstepWorld, rank: int):
        self._world = world
        self._rank = rank
        self.calls = 0

    def world_size(self) -> int:
        return self._world.size

    def rank(self) -> int:
        return self._rank

    def _floats(self, values, op):
        self.calls += 1
        row = tuple(float(np.float64(v)) for v in values)
        return self._world._collective(self._rank, row, _fold_floats(op))

    def sum_floats(self, values):
        return self._floats(values, lambda a, b: float(np.float64(a) + np.float64(b)))

    def max_floats(self, values):
        return self._floats(values, lambda a, b: b if b > a else a)

    def min_floats(self, values):
        return self._floats(values, lambda a, b: b if b < a else a)

    def or_bits(self, value):
        self.calls += 1
        # The provider contract (tidist, SerialReductions): checked before the collective,
        # so a bad value fails on the rank that passed it while its peers wait.
        if isinstance(value, float):
            raise TypeError(f"or_bits takes an integer, got {value!r}")
        if not 0 <= int(value) < 2**63:
            raise ValueError(f"or_bits takes a value in [0, 2**63), got {int(value)}")

        def fold(rows):
            acc = 0
            for v in rows:
                acc |= v
            return acc

        return self._world._collective(self._rank, int(value), fold)

    def reduce_lanes(self, field, lanes, op):
        self.calls += 1
        host = field.to_numpy()
        rows = self._world._collective(self._rank, host[:lanes].astype(np.float64), list)
        acc = rows[0].copy()
        for row in rows[1:]:
            acc = {"sum": np.add, "max": np.maximum, "min": np.minimum}[op](acc, row)
        host[:lanes] = acc.astype(host.dtype)
        field.from_numpy(host)


class FoldingRankReductions(RankReductions):
    """Like :class:`RankReductions`, but each rank folds the gathered rows itself.

    Every rank gets its own result object computed from the same rows, so a test can see
    that a decision taken on reduced values is the same on every rank without the ranks
    sharing one Python object.
    """

    def _floats(self, values, op):
        self.calls += 1
        row = tuple(float(np.float64(v)) for v in values)
        rows = self._world._collective(self._rank, row, list)
        return _fold_floats(op)([tuple(r) for r in rows])


class DeviceRankReductions(RankReductions):
    """A provider with the device route. ``host`` lists the reductions of host values."""

    def __init__(self, world, rank):
        super().__init__(world, rank)
        self.host = []

    def reduces_on_device(self):
        return True

    def sum_floats(self, values):
        self.host.append("sum")
        return super().sum_floats(values)

    def max_floats(self, values):
        self.host.append("max")
        return super().max_floats(values)

    def reduce_scalars(self, fields, op):
        assert len({f.dtype for f in fields}) == 1
        assert len(fields) <= 128
        fold = {"sum": super().sum_floats, "max": super().max_floats}[op]
        values = fold(tuple(float(f[None]) for f in fields))
        for f, value in zip(fields, values, strict=True):
            f[None] = value


class ScalingReductions:
    """Pretends to be ``k`` identical ranks: sums are multiplied by ``k``, min/max unchanged."""

    def __init__(self, k: int):
        self.k = k
        self.sum_calls = 0

    def world_size(self) -> int:
        return self.k

    def sum_floats(self, values):
        self.sum_calls += 1
        return tuple(self.k * float(v) for v in values)

    def max_floats(self, values):
        return tuple(float(v) for v in values)

    def min_floats(self, values):
        return tuple(float(v) for v in values)

    def or_bits(self, value):
        return int(value)

    def reduce_lanes(self, field, lanes, op):
        if op == "sum":
            host = field.to_numpy()
            host[:lanes] = host[:lanes] * self.k
            field.from_numpy(host)


class CountingReductions:
    """A one-rank identity provider that counts every call (solvers should make none)."""

    def __init__(self):
        self.calls = 0

    def world_size(self) -> int:
        return 1

    def _count(self, out):
        self.calls += 1
        return out

    def sum_floats(self, values):
        return self._count(tuple(float(v) for v in values))

    def max_floats(self, values):
        return self._count(tuple(float(v) for v in values))

    def min_floats(self, values):
        return self._count(tuple(float(v) for v in values))

    def or_bits(self, value):
        return self._count(int(value))

    def reduce_lanes(self, field, lanes, op):
        self._count(None)
