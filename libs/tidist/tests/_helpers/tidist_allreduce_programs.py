"""Per-rank programs for the lane allreduce tests.

The host route runs on the loopback transport the harness sets up; the device route runs on
:class:`tidist.transport.TorchTensorTransport` with ``device="cpu"`` (CPU tensors over a gloo
group, the code path of ``nccl`` without NCCL). Every rank can rebuild every other rank's
contribution from :func:`lane_values`, so each rank computes the expected result itself.
"""

import numpy as np

from tidist.transport import TransportError, identity_value
from tidist.transport.allreduce import fold_in_work_dtype

#: (op, dtype) pairs of the allreduce table.
CASES = [
    (op, dtype)
    for op in ("sum", "min", "max", "or")
    for dtype in ("float32", "float64", "int32", "int64")
    if not (op == "or" and dtype.startswith("float"))
]
LANES = (1, 2, 7, 64, 128)
RTOL = {"float32": 1e-5, "float64": 1e-10}


def lane_values(rank: int, op: str, dtype: str, lanes: int, trial: int = 0) -> np.ndarray:
    """Rank ``rank``'s contribution: values whose sum depends on the order of the ranks,
    integer sums that overflow the buffer's width, and spread bit patterns for ``or``."""
    dt = np.dtype(dtype)
    i = np.arange(lanes, dtype=np.int64)
    seed = rank * 7919 + i * 104729 + trial * 31
    if dt.kind == "f":
        mantissa = (seed % 1999 - 999).astype(np.float64) + 0.125
        scale = 10.0 ** ((i + 3 * rank) % 13 - 6)
        values = mantissa * scale
        values[0] = (1.0, 1e16, -1e16, 3.0)[rank % 4] if op == "sum" else values[0]
        return values.astype(dt)
    if op == "or":
        return (np.int64(1) << ((rank * 5 + i * 3 + trial) % (dt.itemsize * 8 - 1))).astype(dt)
    info = np.iinfo(dt)
    if op == "sum":
        big = np.int64(1) << (dt.itemsize * 8 - 2)
        return (big + seed * 977).astype(dt)  # R >= 2 such terms overflow and wrap
    values = (seed % 2001 - 1000).astype(np.int64)
    values[0] = info.max if rank == 0 else info.min
    return values.astype(dt)


def expected(size: int, op: str, dtype: str, lanes: int, trial: int = 0, empty=()) -> np.ndarray:
    rows = np.stack(
        [
            np.full(lanes, identity_value(op, dtype), dtype=dtype)
            if r in empty
            else lane_values(r, op, dtype, lanes, trial)
            for r in range(size)
        ]
    )
    return fold_in_work_dtype(rows, op)


def _to_host(buffer) -> np.ndarray:
    return buffer.copy() if isinstance(buffer, np.ndarray) else buffer.numpy().copy()


def _fill(buffer, values: np.ndarray) -> None:
    if isinstance(buffer, np.ndarray):
        buffer[: values.size] = values
    else:
        import torch

        buffer[: values.size].copy_(torch.from_numpy(values))


def sweep(transport, orders, empty_rank=None) -> dict:
    """Every (op, dtype, lanes, order) once; returns the result bytes and the checks."""
    rank, size = transport.rank(), transport.size()
    out: dict = {"results": {}, "matches": {}, "close": {}}
    for op, dtype in CASES:
        # One buffer per dtype, longer than any lane count, reused for every call.
        buffer = transport.allocate_buffer(130, dtype)
        for lanes in LANES:
            for order in orders:
                empty = (empty_rank,) if empty_rank is not None else ()
                mine = (
                    np.full(lanes, identity_value(op, dtype), dtype=dtype)
                    if rank in empty
                    else lane_values(rank, op, dtype, lanes)
                )
                _fill(buffer, np.full(130, 7, dtype=dtype))
                _fill(buffer, mine)
                transport.allreduce_device(buffer, op, lanes=lanes, order=order)
                got = _to_host(buffer)
                key = f"{op}/{dtype}/{lanes}/{order}"
                want = expected(size, op, dtype, lanes, empty=empty)
                out["results"][key] = got[:lanes].tobytes()
                out["matches"][key] = got[:lanes].tobytes() == want.tobytes()
                magnitude = np.sum(
                    [
                        np.abs(lane_values(r, op, dtype, lanes).astype(np.float64))
                        for r in range(size)
                    ],
                    axis=0,
                )
                out["close"][key] = _close(got[:lanes], want, dtype, magnitude) and bool(
                    np.all(got[lanes:] == 7)
                )
    return out


def _close(got: np.ndarray, want: np.ndarray, dtype: str, magnitude: np.ndarray) -> bool:
    """The tolerance of a reordered sum: |d - s| <= rtol * sum over ranks of |x_r|, per lane,
    for floats; exact for integers. ``magnitude`` is that sum of absolute contributions."""
    if dtype not in RTOL:
        return bool(np.array_equal(got, want))
    g, w = got.astype(np.float64), want.astype(np.float64)
    return bool(np.all(np.abs(g - w) <= RTOL[dtype] * magnitude))


def mismatches(transport) -> dict:
    """A rank passing another lane count, op or order: the same error on every rank, and the
    ranks still in step afterwards."""
    rank = transport.rank()
    buffer = transport.allocate_buffer(8, "int64")
    out = {}
    for label, kwargs in (
        ("lanes", {"op": "sum", "lanes": 4 if rank == 1 else 3}),
        ("op", {"op": "max" if rank == 1 else "sum", "lanes": 3}),
        ("order", {"op": "sum", "lanes": 3, "order": "any" if rank == 1 else "rank"}),
    ):
        try:
            transport.allreduce_device(buffer, **kwargs)
            out[label] = "no error"
        except TransportError as exc:
            out[label] = str(exc)
    _fill(buffer, np.full(8, rank + 1, dtype=np.int64))
    transport.allreduce_device(buffer, "sum", lanes=2)
    out["after"] = _to_host(buffer).tolist()
    return out


def host_sweep(ctx) -> dict:
    """The sweep, the empty-rank case, a zero-lane call, NaN, repeatability and mismatches on
    the loopback transport (host route)."""
    t = ctx.transport
    out = {"route": t.allreduce_route("sum"), "sweep": sweep(t, ("rank", "any"))}
    out["empty"] = sweep(t, ("rank",), empty_rank=1)["matches"]
    out.update(_edge_cases(t))
    out["mismatch"] = mismatches(t)
    return out


def _edge_cases(t) -> dict:
    rank, size = t.rank(), t.size()
    out = {}
    zero = t.allocate_buffer(3, "float64")
    _fill(zero, np.array([5.0, 6.0, 7.0]))
    t.allreduce_device(zero, "sum", lanes=0)
    out["zero_lanes"] = _to_host(zero).tolist()
    nan = t.allocate_buffer(2, "float64")
    for op in ("sum", "min", "max"):
        _fill(nan, np.array([np.nan if rank == size - 1 else 1.0, float(rank)]))
        t.allreduce_device(nan, op)
        out[f"nan_{op}"] = _to_host(nan).tobytes()
    repeat = []
    buf = t.allocate_buffer(16, "float64")
    for _ in range(3):
        _fill(buf, lane_values(rank, "sum", "float64", 16))
        t.allreduce_device(buf, "sum")
        repeat.append(_to_host(buf).tobytes())
    out["repeatable"] = len(set(repeat)) == 1
    return out


def tensor_transport(ctx, store, fence):
    from _helpers.tidist_device_programs import _tensor_transport

    return _tensor_transport(ctx, store, fence)


def device_sweep(ctx, store, fence) -> dict:
    """The sweep and the edge cases on CPU tensors over gloo (the device route)."""
    t = tensor_transport(ctx, store, fence)
    try:
        out = {"name": t.name(), "route": t.allreduce_route("sum")}
        out["sweep"] = sweep(t, ("rank", "any"))
        out["empty"] = sweep(t, ("rank",), empty_rank=0)["matches"]
        out.update(_edge_cases(t))
        out["mismatch"] = mismatches(t)
        out["scratch"] = sorted(str(k) for k in t._scratch)[:3]
    finally:
        t.close()
    return out


def device_unchecked(ctx, store) -> dict:
    """``check=False`` skips the agreement gather: count the host gathers it saves."""
    t = tensor_transport(ctx, store, "stream")
    calls = {"n": 0}
    original = t.allgather_object

    def counting(obj, timeout=None):
        calls["n"] += 1
        return original(obj, timeout)

    t.allgather_object = counting
    try:
        buf = t.allocate_buffer(4, "float64")
        t.allreduce_device(buf, "sum", check=True)
        checked = calls["n"]
        t.allreduce_device(buf, "sum", check=False)
        unchecked = calls["n"] - checked
    finally:
        t.close()
    return {"checked": checked, "unchecked": unchecked}


def reduce_lanes_routes(ctx, store) -> dict:
    """``CommReductions.reduce_lanes`` with ``device_lanes=True`` on a transport buffer, and
    the capability a context on the CPU stand-in advertises."""
    import tidist
    from tidist.reductions import CommReductions
    from tidist.requirements import context_capabilities

    t = tensor_transport(ctx, store, "sync")
    rank, size = t.rank(), t.size()
    try:
        out = {}
        reductions = CommReductions(t, device_lanes=True)
        out["on_device"] = reductions.allreduce_on_device()
        buf = reductions.lane_buffer(10, "float32")
        _fill(buf, lane_values(rank, "sum", "float32", 10))
        reductions.reduce_lanes(buf, 6, "sum")
        want = expected(size, "sum", "float32", 6)
        got = _to_host(buf)
        out["device_route"] = got[:6].tobytes() == want.tobytes()
        out["untouched"] = (
            got[6:].tobytes() == lane_values(rank, "sum", "float32", 10)[6:].tobytes()
        )
        # Off by default: a tensor then takes the host route, which needs a Taichi field.
        try:
            CommReductions(t).reduce_lanes(buf, 2, "sum")
            out["default"] = "no error"
        except AttributeError as exc:
            out["default"] = type(exc).__name__
        ctx2 = tidist.init(t)
        out["capabilities"] = sorted(context_capabilities(ctx2) & {"device_allreduce"})
        out["ctx_on_device"] = ctx2.reductions.allreduce_on_device()
    finally:
        t.close()
    return out


def fields_on_device(ctx, store) -> dict:
    """The reductions of a context on the CPU stand-in, applied to Taichi fields: every (op, dtype)
    with more lanes than one allreduce takes, and three 0-d fields in one collective. The same
    0-d fields then take the host route."""
    import taichi as ti

    import tidist
    from tidist.reductions import CommReductions

    t = tensor_transport(ctx, store, "stream")
    rank, size = t.rank(), t.size()
    gathers = {"n": 0}

    def counted(call):
        def counting(*args, **kwargs):
            gathers["n"] += 1
            return call(*args, **kwargs)

        return counting

    context = tidist.init(t)
    t.allgather_object = counted(t.allgather_object)
    t.allgather_array = counted(t.allgather_array)
    device, host = context.reductions, CommReductions(t)
    short = {"float32": ti.f32, "float64": ti.f64, "int32": ti.i32, "int64": ti.i64}
    out: dict = {"route": context.reduction_route, "lanes": {}, "scalars": {}, "host": {}}
    lanes = 130
    try:
        fields = {name: ti.field(dtype, shape=lanes + 5) for name, dtype in short.items()}
        scalars = {
            name: tuple(ti.field(dtype, shape=()) for _ in range(3))
            for name, dtype in short.items()
        }
        for op, dtype in CASES:
            key = f"{op}/{dtype}"
            values = np.full(lanes + 5, 7, dtype=dtype)
            values[:lanes] = lane_values(rank, op, dtype, lanes)
            fields[dtype].from_numpy(values)
            device.reduce_lanes(fields[dtype], lanes, op)
            got = fields[dtype].to_numpy()
            want = expected(size, op, dtype, lanes)
            out["lanes"][key] = got[:lanes].tobytes() == want.tobytes() and bool(
                np.all(got[lanes:] == 7)
            )
            want = expected(size, op, dtype, 3)
            for label, provider in (("scalars", device), ("host", host)):
                for field, value in zip(
                    scalars[dtype], lane_values(rank, op, dtype, 3), strict=True
                ):
                    field[None] = value.item()
                before = gathers["n"]
                provider.reduce_scalars(scalars[dtype], op)
                reduced = np.array([f[None] for f in scalars[dtype]], dtype=dtype)
                out[label][key] = reduced.tobytes() == want.tobytes()
                out["gathers", label] = out.get(("gathers", label), 0) + gathers["n"] - before
        out["collectives"] = (dict(device.collectives), dict(host.collectives))
    finally:
        t.close()
    return out


def selftest_allreduce_cpu(ctx, store) -> dict:
    """The packaged self-test's allreduce suite on CPU tensors over gloo, both fences."""
    from tidist.selftest import run

    return run(
        device="cpu",
        fences=("stream", "sync"),
        repeat=2,
        init_method="file://" + store,
        timeout=60,
        suites=("allreduce",),
    )


def selftest_allreduce_skipped(ctx, store) -> dict:
    """The allreduce suite with a device transport that leaves the lanes as they are: what
    a collective that ran before the kernel wrote the lanes, or was never issued, delivers."""
    from tidist.transport import nccl

    original = nccl.TorchTensorTransport._allreduce
    nccl.TorchTensorTransport._allreduce = lambda self, *args: None
    try:
        from tidist.selftest import run

        return run(
            device="cpu",
            fences=("stream",),
            repeat=1,
            init_method="file://" + store,
            timeout=60,
            suites=("allreduce",),
        )
    finally:
        nccl.TorchTensorTransport._allreduce = original


def _attempt(fn) -> str:
    try:
        fn()
        return "no error"
    except TransportError as exc:
        return str(exc)


def _valid_after(t) -> list:
    """A valid allreduce after a refusal: the ranks are still in step."""
    buf = t.allocate_buffer(2, "int64")
    _fill(buf, np.array([t.rank() + 1, 10], dtype=np.int64))
    t.allreduce_device(buf, "sum")
    return _to_host(buf).tolist()


def refusals(t) -> dict:
    """Local refusals on one rank: every rank raises the same error and nothing is sent."""
    rank = t.rank()
    out = {}
    # A buffer shorter than the lanes on rank 0 only.
    short = t.allocate_buffer(3 if rank == 0 else 8, "float64")
    out["short"] = _attempt(lambda: t.allreduce_device(short, "sum", lanes=5))
    out["short_after"] = _valid_after(t)
    # Rank 1 alone believes its route is the device route.
    if rank == 1:
        route = t.allreduce_route
        t.allreduce_route = lambda op, order="rank": (
            "host" if route(op, order) == "device" else "device"
        )
    buf = t.allocate_buffer(4, "float64")
    out["route"] = _attempt(lambda: t.allreduce_device(buf, "sum"))
    if rank == 1:
        del t.allreduce_route
    out["route_after"] = _valid_after(t)
    return out


def host_refusals(ctx) -> dict:
    return refusals(ctx.transport)


def device_refusals(ctx, store) -> dict:
    """The refusals on the device route, plus a stream the fence cannot order on rank 0 and a
    transport buffer on one rank against a Taichi field on the other in ``reduce_lanes``."""
    import taichi as ti

    from tidist.reductions import CommReductions

    t = tensor_transport(ctx, store, "stream")
    rank = t.rank()
    try:
        out = refusals(t)
        if rank == 0:
            t._device_problem = lambda: "rank 0: fence='stream' needs Torch's default CUDA stream"
        buf = t.allocate_buffer(4, "float64")
        out["stream"] = _attempt(lambda: t.allreduce_device(buf, "sum"))
        if rank == 0:
            del t._device_problem
        out["stream_after"] = _valid_after(t)
        reductions = CommReductions(t, device_lanes=True)
        target = t.allocate_buffer(4, "float64") if rank == 0 else ti.field(ti.f64, shape=4)
        out["mixed_lanes"] = _attempt(lambda: reductions.reduce_lanes(target, 2, "sum"))
        out["mixed_after"] = _valid_after(t)
        # Fields on every rank: the agreement passes and the host route runs.
        field = ti.field(ti.f64, shape=3)
        field.fill(rank + 1.0)
        reductions.reduce_lanes(field, 2, "sum")
        out["fields"] = field.to_numpy().tolist()
    finally:
        t.close()
    return out


def pending_halo(ctx, store) -> dict:
    """An allreduce while an exchange is posted: allowed when every rank has posted it,
    refused on every rank when only one has."""
    import torch

    from tidist.transport import Message

    t = tensor_transport(ctx, store, "stream")
    rank, peer = t.rank(), 1 - t.rank()
    out = {}
    try:
        send, recv = t.allocate_buffer(3, "float64"), t.allocate_buffer(3, "float64")
        lanes = t.allocate_buffer(2, "float64")

        def halo():
            send.copy_(torch.tensor([rank, rank, rank], dtype=torch.float64))
            recv.fill_(-1.0)
            return t.post([Message(peer, 5, send)], [Message(peer, 5, recv)])

        # Both ranks post, then reduce, then wait.
        pending = halo()
        _fill(lanes, np.array([rank + 1.0, 2.0]))
        t.allreduce_device(lanes, "sum")
        t.wait(pending)
        out["together"] = (_to_host(lanes).tolist(), _to_host(recv).tolist())
        # Only rank 0 has posted when the allreduce starts.
        pending = halo() if rank == 0 else None
        out["one_sided"] = _attempt(lambda: t.allreduce_device(lanes, "sum"))
        if rank == 1:
            pending = halo()
        t.wait(pending)
        out["one_sided_halo"] = _to_host(recv).tolist()
        out["after"] = _valid_after(t)
    finally:
        t.close()
    return out


def late_peer(ctx, store) -> dict:
    """Rank 0 times out on an unchecked allreduce that rank 1 joins late: rank 0's device
    route is closed, and the next checked call raises the same error on both ranks."""
    import time

    from tidist.transport import Message, TransportTimeout

    t = tensor_transport(ctx, store, "sync")
    rank = t.rank()
    out = {}
    try:
        buf = t.allocate_buffer(2, "float64")
        if rank == 0:
            try:
                t.allreduce_device(buf, "sum", check=False, timeout=0.5)
                out["timeout"] = "none"
            except TransportTimeout:
                out["timeout"] = "TransportTimeout"
            out["unchecked_after"] = _attempt(lambda: t.allreduce_device(buf, "sum", check=False))
            out["post_after"] = _attempt(
                lambda: t.post([Message(1, 3, t.allocate_buffer(1, "float64"))], [])
            )
        else:
            time.sleep(2.0)
            t.allreduce_device(buf, "sum", check=False)  # completes rank 0's late collective
        out["checked_after"] = _attempt(lambda: t.allreduce_device(buf, "sum"))
    finally:
        t.close()
    return out


def device_lanes_refusals(ctx, store) -> dict:
    """``reduce_lanes`` with ``device_lanes=True``: a buffer shorter than the lanes on rank 0
    only, and a field with lanes out of range on rank 0 only, raise on every rank."""
    import taichi as ti

    from tidist.reductions import CommReductions

    t = tensor_transport(ctx, store, "stream")
    rank = t.rank()
    try:
        out = {}
        reductions = CommReductions(t, device_lanes=True)
        buf = t.allocate_buffer(1 if rank == 0 else 4, "float64")
        out["short_buffer"] = _attempt(lambda: reductions.reduce_lanes(buf, 2, "sum"))
        out["after_buffer"] = _valid_after(t)
        field = ti.field(ti.f64, shape=1 if rank == 0 else 4)
        out["short_field"] = _attempt(lambda: reductions.reduce_lanes(field, 2, "sum"))
        out["after_field"] = _valid_after(t)
    finally:
        t.close()
    return out


def selftest_allreduce_loopback(ctx) -> dict:
    """The self-test's allreduce checks with the harness's loopback transport as both the
    reference and the transport under test (host route), at whatever size the run has."""
    from tidist.selftest import _check_allreduce

    t = ctx.transport
    checks, _ = _check_allreduce(t, {"loopback": t}, t.rank(), t.size(), repeat=1)
    return checks
