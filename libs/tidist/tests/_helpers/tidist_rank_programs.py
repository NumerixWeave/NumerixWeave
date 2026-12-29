"""Per-rank programs for the multi-process tests.

``run_ranks`` pickles the rank function into spawned processes, so it must live in an
importable module rather than in a test file. Each function takes the rank's
``DistributedContext`` first and returns something picklable for the parent to check.

No ``from __future__ import annotations`` here: Taichi reads kernel annotations at runtime.
"""

import os
import time
from pathlib import Path

import numpy as np

from tidist.transport import Message, TransportError, TransportTimeout, message_tag

DTYPES = ("float32", "float64", "int32", "int64", "int8")


def sentinel(dtype: str, src: int, dst: int, tag: int, count: int, trial: int = 0) -> np.ndarray:
    """Values that identify the sender, receiver, tag, element and trial."""
    values = np.arange(count, dtype=np.int64) * 7 + src * 1000 + dst * 100 + tag * 10 + trial
    if dtype == "int8":
        values = values % 127
    return values.astype(dtype)


def typed_pair_exchange(ctx, count: int) -> dict:
    """Every rank sends one message of each dtype, with its own tag, to every other rank."""
    t = ctx.transport
    me = ctx.rank
    sends, recvs, expected = [], [], []
    for peer in range(ctx.size):
        if peer == me:
            continue
        for k, dtype in enumerate(DTYPES):
            tag = message_tag(3, k, 0)
            sends.append(Message(peer, tag, sentinel(dtype, me, peer, tag, count)))
            buf = np.full(count, -1, dtype=dtype)
            recvs.append(Message(peer, tag, buf))
            expected.append(sentinel(dtype, peer, me, tag, count))
    # Post the receives in reverse order: matching is by (peer, tag), not by list position.
    t.exchange(sends, list(reversed(recvs)))
    return {
        "ok": all(
            np.array_equal(m.buffer, e) and m.buffer.dtype == e.dtype
            for m, e in zip(recvs, expected)
        ),
        "transport": ctx.transport_name,
    }


def same_tag_order(ctx, trials: int) -> list[list[float]]:
    """Several messages on one (peer, tag) stream, within one post and across posts."""
    t = ctx.transport
    peer = 1 - ctx.rank
    got = []
    # Within one post: three messages with tag 5 match in list order.
    sends = [Message(peer, 5, np.full(2, 10.0 * k + ctx.rank)) for k in range(3)]
    recvs = [Message(peer, 5, np.zeros(2)) for _ in range(3)]
    t.exchange(sends, recvs)
    got.append([float(m.buffer[0]) for m in recvs])
    # Across posts, waited out of order: each receive still gets its own post's message.
    pendings, bufs = [], []
    for k in range(trials):
        buf = np.zeros(1)
        bufs.append(buf)
        pendings.append(
            t.post([Message(peer, 6, np.array([100.0 * k + ctx.rank]))], [Message(peer, 6, buf)])
        )
    for pending in reversed(pendings):
        t.wait(pending)
    got.append([float(b[0]) for b in bufs])
    return got


def ring(ctx, count: int, trials: int) -> bool:
    """Shift a sentinel around the ring, reusing the same buffers for every trial."""
    t = ctx.transport
    right, left = (ctx.rank + 1) % ctx.size, (ctx.rank - 1) % ctx.size
    out = np.empty(count, dtype=np.float64)
    inn = np.empty(count, dtype=np.float64)
    tag = message_tag(0, 0, 0)
    for trial in range(trials):
        out[:] = sentinel("float64", ctx.rank, right, tag, count, trial)
        inn[:] = np.nan  # poisoned: a missed receive cannot pass
        t.exchange([Message(right, tag, out)], [Message(left, tag, inn)])
        if not np.array_equal(inn, sentinel("float64", left, ctx.rank, tag, count, trial)):
            return False
    return True


def periodic_two_faces(ctx) -> list[list[float]]:
    """Two ranks, periodic: the same peer on both sides, told apart by the channel."""
    t = ctx.transport
    peer = 1 - ctx.rank
    lo_tag, hi_tag = message_tag(1, 0, 0), message_tag(1, 1, 0)  # channel = sender's face
    lo_out = np.array([ctx.rank, 1.0, 2.0])  # pattern of my low face
    hi_out = np.array([ctx.rank, -1.0, -2.0, -3.0])  # my high face: a different length too
    from_peer_hi = np.zeros(4)  # the peer's high face lands in my low ghost
    from_peer_lo = np.zeros(3)
    t.exchange(
        [Message(peer, lo_tag, lo_out), Message(peer, hi_tag, hi_out)],
        [Message(peer, hi_tag, from_peer_hi), Message(peer, lo_tag, from_peer_lo)],
    )
    return [from_peer_lo.tolist(), from_peer_hi.tolist()]


def zero_length_and_self(ctx) -> bool:
    """Zero-element messages to a peer and to self, mixed with a normal one."""
    t = ctx.transport
    peer = (ctx.rank + 1) % ctx.size
    src = (ctx.rank - 1) % ctx.size
    empty_in = np.zeros(0, dtype=np.int32)
    self_in = np.zeros(2)
    full_in = np.zeros(3)
    t.exchange(
        [
            Message(peer, 1, np.zeros(0, dtype=np.int32)),
            Message(ctx.rank, 2, np.array([4.0, 5.0])),
            Message(peer, 3, np.full(3, float(ctx.rank))),
        ],
        [Message(src, 1, empty_in), Message(ctx.rank, 2, self_in), Message(src, 3, full_in)],
    )
    return self_in.tolist() == [4.0, 5.0] and full_in.tolist() == [float(src)] * 3


def large_both_ways(ctx, count: int) -> bool:
    """Messages far above the pipe buffer size, sent in both directions at once."""
    peer = 1 - ctx.rank
    out = np.arange(count, dtype=np.float64) + ctx.rank
    inn = np.zeros(count)
    ctx.transport.exchange([Message(peer, 0, out)], [Message(peer, 0, inn)])
    return bool(np.array_equal(inn, np.arange(count, dtype=np.float64) + peer))


def mismatched_receive(ctx) -> str | None:
    """Rank 0 sends 4 float64; rank 1 expects 5. Returns rank 1's error text."""
    if ctx.rank == 0:
        ctx.transport.exchange([Message(1, 0, np.zeros(4))], [])
        return None
    try:
        ctx.transport.exchange([], [Message(0, 0, np.zeros(5))])
    except TransportError as exc:
        return str(exc)
    return "no error"


def wait_times_out(ctx, seconds: float) -> tuple[str, float]:
    """Wait for a message nobody sends; return the exception name and the elapsed time."""
    start = time.monotonic()
    try:
        ctx.transport.exchange([], [Message(1 - ctx.rank, 9, np.zeros(1))], timeout=seconds)
    except TransportTimeout as exc:
        name = type(exc).__name__
    else:
        name = "none"
    elapsed = time.monotonic() - start
    ctx.transport.barrier()
    return name, elapsed


def collectives(ctx) -> dict:
    """allgather_object, allgather_array and barrier, with an exchange pending meanwhile."""
    t = ctx.transport
    peer = (ctx.rank + 1) % ctx.size
    src = (ctx.rank - 1) % ctx.size
    inn = np.zeros(2)
    pending = t.post([Message(peer, 0, np.full(2, float(ctx.rank)))], [Message(src, 0, inn)])
    objects = t.allgather_object({"rank": ctx.rank, "msg": "x" * ctx.rank})
    values = np.array([0.1 * (ctx.rank + 1), 1e-17 * ctx.rank, 3.0])
    rows = t.allgather_array(values)
    flags = t.allgather_array(np.array([1 << ctx.rank], dtype=np.int64))
    t.barrier()
    t.wait(pending)
    return {
        "objects": objects,
        "rows": rows.tobytes(),
        "flags": flags.tolist(),
        "fold": float(rows.sum(axis=0)[0]),
        "exchanged": inn.tolist() == [float(src)] * 2,
    }


def mismatched_allgather(ctx) -> str:
    """Ranks pass arrays of different lengths; every rank must raise."""
    try:
        ctx.transport.allgather_array(np.zeros(2 + ctx.rank))
    except TransportError as exc:
        return str(exc)
    return "no error"


def raise_on(ctx, failing_rank: int) -> None:
    """``failing_rank`` raises between two exchanges; the others block in the second one."""
    t = ctx.transport
    peer = (ctx.rank + 1) % ctx.size
    src = (ctx.rank - 1) % ctx.size
    t.exchange([Message(peer, 0, np.ones(1))], [Message(src, 0, np.zeros(1))])
    if ctx.rank == failing_rank:
        raise RuntimeError(f"deliberate failure on rank {ctx.rank}")
    t.exchange([Message(peer, 1, np.ones(1))], [Message(src, 1, np.zeros(1))])


def sleep_on(ctx, sleeping_rank: int, seconds: float) -> None:
    """``sleeping_rank`` sleeps; the others wait for it in a barrier."""
    if ctx.rank == sleeping_rank:
        time.sleep(seconds)
    ctx.transport.barrier()


def hard_exit_on(ctx, exiting_rank: int) -> int:
    """``exiting_rank`` leaves without reporting, as a crash would."""
    if ctx.rank == exiting_rank:
        os._exit(3)
    return ctx.rank


def identity(ctx, value):
    """Return what the harness knows about this rank, plus ``value``."""
    return ctx.rank, ctx.size, ctx.local_rank, ctx.transport_name, value


def taichi_rank(ctx) -> dict:
    """Check the per-rank Taichi initialization and that ``tidist.init()`` is the same context."""
    import taichi as ti

    import tidist

    field = ti.field(ti.f64, shape=4)

    @ti.kernel
    def fill(base: ti.f64):
        for i in field:
            field[i] = base + i

    fill(10.0 * ctx.rank)
    total = ctx.transport.allgather_array(field.to_numpy()).sum(axis=0)
    return {
        "arch": str(ti.lang.impl.current_cfg().arch),
        "threads": ti.lang.impl.current_cfg().cpu_max_num_threads,
        "same_context": tidist.init() is ctx,
        "env": (os.environ["RANK"], os.environ["WORLD_SIZE"], os.environ["LOCAL_RANK"]),
        "total": total.tolist(),
    }


def gloo_suite(ctx, store_path: str) -> dict:
    """The point-to-point and collective checks over the gloo host transport."""
    from tidist.transport import GlooTransport

    t = GlooTransport(rank=ctx.rank, size=ctx.size, init_method="file://" + store_path, timeout=30)
    me, size = t.rank(), t.size()
    right, left = (me + 1) % size, (me - 1) % size
    sends, recvs, expected = [], [], []
    for k, dtype in enumerate(DTYPES):
        sends.append(Message(right, k, sentinel(dtype, me, right, k, 5)))
        buf = np.zeros(5, dtype=dtype)
        recvs.append(Message(left, k, buf))
        expected.append(sentinel(dtype, left, me, k, 5))
    sends.append(Message(right, 20, np.zeros(0)))
    recvs.append(Message(left, 20, np.zeros(0)))
    sends.append(Message(me, 21, np.array([7.0])))
    self_in = np.zeros(1)
    recvs.append(Message(me, 21, self_in))
    t.exchange(sends, list(reversed(recvs)))
    typed_ok = all(np.array_equal(m.buffer, e) for m, e in zip(recvs, expected))
    objects = t.allgather_object(("r", me))
    rows = t.allgather_array(np.array([0.1 * (me + 1)]))
    t.barrier()
    try:
        t.exchange([], [Message(left, 30, np.zeros(1))], timeout=0.5)
        timeout_name = "none"
    except TransportTimeout as exc:
        timeout_name = type(exc).__name__
    # The ranks reach their timeout at different moments. One that closed first would end the wait
    # of the others with "connection closed" instead of a timeout.
    Path(f"{store_path}.timed_out.{me}").touch()
    deadline = time.monotonic() + 20.0
    while not all(Path(f"{store_path}.timed_out.{r}").exists() for r in range(size)):
        assert time.monotonic() < deadline, "a rank did not reach its timeout"
        time.sleep(0.01)
    name = t.name()
    t.close()
    return {
        "typed_ok": typed_ok,
        "self": self_in.tolist(),
        "objects": objects,
        "rows": rows.tobytes(),
        "timeout": timeout_name,
        "name": name,
    }


def reduction_rows(size: int) -> np.ndarray:
    """One row of float64 values per rank whose sum depends on the order, with special values."""
    rows = np.stack(
        [np.random.default_rng(r).standard_normal(8) * 10.0 ** (6 * r) for r in range(size)]
    )
    rows[:, 0] = -0.0
    rows[:, 1] = 2.5e-308  # small, but not subnormal: those may be flushed to zero
    rows[size - 1, 2] = np.inf
    rows[0, 3] = np.nan
    return rows


def gloo_small_and_large_objects(ctx, store_path: str) -> dict:
    """Objects around the inline limit, the gathers each one takes, and reductions of floats."""
    from tidist.reductions import CommReductions
    from tidist.transport import GlooTransport
    from tidist.transport.base import dumps
    from tidist.transport.torchdist import INLINE_BYTES

    t = GlooTransport(rank=ctx.rank, size=ctx.size, init_method="file://" + store_path, timeout=30)
    gathers = []
    original = t._gather_bytes

    def counting(block, deadline, what):
        gathers.append(what)
        return original(block, deadline, what)

    t._gather_bytes = counting

    def taken(call):
        before = len(gathers)
        return call(), len(gathers) - before

    limit = INLINE_BYTES - (len(dumps(bytes(INLINE_BYTES))) - INLINE_BYTES)
    last = ctx.size - 1
    # Bytes of the object of each rank.
    sizes = {
        "small": [3 + r for r in range(ctx.size)],
        "at_limit": [limit] * ctx.size,
        "one_rank_above": [limit + (r == last) for r in range(ctx.size)],
        "one_rank_large": [100_000 if r == 0 else 1 for r in range(ctx.size)],
    }
    objects = {}
    for name, counts in sizes.items():
        want = [bytes([65 + r]) * n for r, n in enumerate(counts)]
        got, used = taken(lambda own=want[ctx.rank]: t.allgather_object(own))
        objects[name] = (got == want, used)
    rows = reduction_rows(ctx.size)
    gathered, used = taken(lambda: t.allgather_array(rows[ctx.rank]))
    reductions = CommReductions(t)
    own = tuple(rows[ctx.rank].tolist())
    out = {
        "limit_is_exact": len(dumps(bytes(limit))) == INLINE_BYTES,
        "objects": objects,
        "rows": (gathered.tobytes() == rows.tobytes(), used),
        "sum": np.array(reductions.sum_floats(own)).tobytes(),
        "max": np.array(reductions.max_floats(own)).tobytes(),
        "min": np.array(reductions.min_floats(own)).tobytes(),
    }
    t.close()
    return out


def init_host_gloo(ctx, store_path: str) -> tuple[str, int, int]:
    """``tidist.init("host")`` from a passed launcher environment, with a file-store rendezvous.

    The rendezvous settings are only in the mapping given to ``init``, not in ``os.environ``,
    so the transport must read them from there.
    """
    import tidist

    environ = {
        **os.environ,
        "NW_TIDIST_INIT_METHOD": "file://" + store_path,
        "NW_TIDIST_HOST_BACKEND": "gloo",
    }
    host = tidist.init("host", timeout=30, environ=environ)
    try:
        values = host.transport.allgather_object(host.rank)
    finally:
        host.close()
    return host.transport_name, host.rank, sum(values)


def gloo_close_right_after_a_collective(ctx, store_dir: str, cycles: int) -> int:
    """Create a gloo transport, run one collective and close it at once, ``cycles`` times.

    Closing straight after a collective is the window in which a teardown that freed the
    collective's tensors before the gloo groups deadlocked. Returns the cycles completed.
    """
    from tidist.transport import GlooTransport

    done = 0
    for cycle in range(cycles):
        t = GlooTransport(
            rank=ctx.rank,
            size=ctx.size,
            init_method=f"file://{store_dir}/store{cycle}",
            timeout=30,
        )
        t.allgather_object(cycle)
        t.close()
        del t
        done += 1
    return done
