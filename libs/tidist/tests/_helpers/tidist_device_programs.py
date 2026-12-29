"""Per-rank programs for the device-transport tests.

Without a GPU the ``nccl`` code path runs as :class:`tidist.transport.TorchTensorTransport`
with ``device="cpu"``: CPU tensors as message buffers, packed by the Taichi kernels by
pointer, over a gloo point-to-point group. Every rank meets the others through a file store.
The GPU programs at the end bind a device, initialise Taichi on CUDA and use the real
``nccl`` transport.

No ``from __future__ import annotations`` here: Taichi reads kernel annotations at runtime.
"""

import os
import time

import numpy as np
from _helpers import tidist_rank_programs as rank_prog
from _helpers import tidist_schedule_programs as sched_prog

import tidist
from tidist.transport import (
    Message,
    TorchTensorTransport,
    TransportError,
    TransportTimeout,
    TransportUnavailable,
    message_tag,
)

DTYPES = rank_prog.DTYPES


def _tensor_transport(ctx, store, fence, **kwargs):
    return TorchTensorTransport(
        ctx.rank,
        ctx.size,
        device="cpu",
        fence=fence,
        init_method="file://" + store,
        timeout=kwargs.pop("timeout", 60),
        **kwargs,
    )


def device_context(ctx, store, fence):
    """A context on the CPU tensor transport, with this rank's rank and size."""
    return tidist.init(_tensor_transport(ctx, store, fence))


def transport_suite(ctx, store, fence, trials):
    """Point-to-point and collective checks of the tensor transport; returns named results."""
    import torch

    t = _tensor_transport(ctx, store, fence)
    me, size = t.rank(), t.size()
    right, left = (me + 1) % size, (me - 1) % size
    out = {"name": t.name(), "fence": t.fence, "device": str(t.device)}

    # One message of every dtype to the right, received from the left; receives posted in
    # reverse order, a zero-element message and a self-message mixed in.
    sends, recvs, expected = [], [], []
    for k, dtype in enumerate(DTYPES):
        tag = message_tag(2, k, 0)
        buf = t.allocate_buffer(5, dtype)
        buf.copy_(torch.from_numpy(rank_prog.sentinel(dtype, me, right, tag, 5)))
        sends.append(Message(right, tag, buf))
        inn = t.allocate_buffer(5, dtype)
        inn.fill_(-1)
        recvs.append(Message(left, tag, inn))
        expected.append(rank_prog.sentinel(dtype, left, me, tag, 5))
    sends.append(Message(right, 31, t.allocate_buffer(0, "float64")))
    recvs.append(Message(left, 31, t.allocate_buffer(0, "float64")))
    own = t.allocate_buffer(2, "float64")
    own.copy_(torch.tensor([4.0, 5.0], dtype=torch.float64))
    own_in = t.allocate_buffer(2, "float64")
    sends.append(Message(me, 33, own))
    recvs.append(Message(me, 33, own_in))
    pending = t.post(sends, list(reversed(recvs)))
    t.wait(pending)
    out["typed"] = all(
        np.array_equal(m.buffer.numpy(), e) and m.buffer.numpy().dtype == e.dtype
        for m, e in zip(recvs, expected)
    )
    out["self"] = own_in.tolist()
    out["fence_seconds_nonnegative"] = pending.fence_seconds >= 0.0

    # The same buffers over many trials, poisoned before every post (a ring).
    send = t.allocate_buffer(1000, "float64")
    recv = t.allocate_buffer(1000, "float64")
    tag = message_tag(3, 0, 0)
    ring_ok = True
    for trial in range(trials):
        send.copy_(torch.from_numpy(rank_prog.sentinel("float64", me, right, tag, 1000, trial)))
        recv.fill_(float("nan"))
        t.exchange([Message(right, tag, send)], [Message(left, tag, recv)])
        want = rank_prog.sentinel("float64", left, me, tag, 1000, trial)
        ring_ok &= bool(np.array_equal(recv.numpy(), want))
    out["ring"] = ring_ok

    # Collectives stay on the host and are bitwise identical everywhere.
    out["objects"] = t.allgather_object(("r", me))
    out["rows"] = t.allgather_array(np.array([0.1 * (me + 1), 1e-17 * me])).tobytes()

    # Buffer checks: the wrong kind of buffer is a TypeError before anything is posted.
    errors = {}
    for label, buffer in (
        ("numpy", np.zeros(3)),
        ("non_contiguous", torch.zeros(6, dtype=torch.float64)[::2]),
        ("uint8", torch.zeros(3, dtype=torch.uint8)),
    ):
        try:
            t.post([Message(right, 40, buffer)], [])
            errors[label] = "no error"
        except TypeError as exc:
            errors[label] = type(exc).__name__
    out["buffer_errors"] = errors
    try:
        t.exchange([Message(me, 41, own)], [Message(me, 41, t.allocate_buffer(3, "float64"))])
        out["mismatch"] = "no error"
    except TransportError as exc:
        out["mismatch"] = str(exc)

    # A receive nobody sends times out under either fence on CPU. Gloo closes the connection of
    # the first rank whose time runs out, so a rank a little behind it may see that instead.
    ctx.transport.barrier()
    started = time.monotonic()
    try:
        t.exchange([], [Message(left, 42, t.allocate_buffer(1, "float64"))], timeout=0.5)
        out["timeout"] = "none"
    except TransportTimeout as exc:
        out["timeout"] = type(exc).__name__
    except TransportError as exc:
        out["timeout"] = "closed by peer" if "closed by peer" in str(exc) else str(exc)
    out["timeout_seconds"] = time.monotonic() - started
    t.close()
    return out


def schedule_program_everywhere(ctx, store, program, *args):
    """Run ``tidist_schedule_programs.<program>`` on loopback, then on the tensor transport
    with each fence, in this one process (Taichi compiles the kernels once).

    Returns ``{"host": ..., "stream": ..., "sync": ...}``; each tensor-transport run has a
    process group of its own, created and torn down in turn.
    """
    results = {"host": getattr(sched_prog, program)(ctx, *args)}
    for fence in ("stream", "sync"):
        dctx = device_context(ctx, f"{store}_{fence}", fence)
        try:
            results[fence] = getattr(sched_prog, program)(dctx, *args)
        finally:
            dctx.close()
    return results


def staging_of(ctx, store, fence):
    """Where a slab schedule's staging lives on the tensor transport, and how much there is."""
    from tidist.partition import SlabPartition

    dctx = device_context(ctx, store, fence)
    try:
        part = SlabPartition((7, 4, 3), ctx.size, periodic=True)
        sched = dctx.schedules.slab(part, components=(2,), dtype=np.float32, label="phis")
        send, recv = sched.staging()
        return {
            "location": sched.staging_location(),
            "bytes": sched.staging_bytes(),
            "types": [type(send).__name__, type(recv).__name__],
            "label": sched.label,
        }
    finally:
        dctx.close()


def count_syncs(ctx, store, cases, exchanges):
    """For each ``(fence, profile)`` case, exchange a slab ``exchanges`` times and count the
    ``ti.sync()`` calls, the profile's device synchronisations and the schedule module's
    clock reads.

    Returns one ``{"calls", "profiles", "mode"}`` per case, in order.
    """
    return [
        _count_syncs(ctx, f"{store}_{index}", fence, profile, exchanges)
        for index, (fence, profile) in enumerate(cases)
    ]


def _count_syncs(ctx, store, fence, profile, exchanges):
    import types

    import taichi as ti

    from tidist import schedule as schedule_module
    from tidist.partition import SlabPartition
    from tidist.schedule import ScheduleFactory

    calls = {"ti_sync": 0, "device_sync": 0, "clock": 0}
    real_sync = ti.sync
    real_device_sync = schedule_module.device_sync
    real_time = schedule_module.time

    def counting_clock():
        calls["clock"] += 1
        return real_time.perf_counter()

    def counting_sync():
        calls["ti_sync"] += 1
        real_sync()

    def counting_device_sync():
        calls["device_sync"] += 1
        real_device_sync()

    transport = _tensor_transport(ctx, store, fence)
    factory = ScheduleFactory(transport, profile=profile)
    part = SlabPartition((3 * ctx.size + 1, 5, 4), ctx.size, periodic=True)
    sched = factory.slab(part, check=False, label="phis")
    field = ti.field(ti.f64, shape=part.storage_shape)
    field.fill(1.0)
    ti.sync()
    ti.sync = counting_sync
    schedule_module.device_sync = counting_device_sync
    schedule_module.time = types.SimpleNamespace(perf_counter=counting_clock)
    try:
        for _ in range(exchanges):
            sched.refresh(field)
    finally:
        ti.sync = real_sync
        schedule_module.device_sync = real_device_sync
        schedule_module.time = real_time
    profiles = factory.profiles()
    transport.close()
    return {"calls": calls, "profiles": profiles, "mode": factory.profile_mode}


def nccl_refusal(ctx, store):
    """Build the nccl transport where Torch has no CUDA device; every rank must refuse."""
    import torch.distributed as dist

    from tidist.transport import NcclTransport

    try:
        NcclTransport(ctx.rank, ctx.size, init_method="file://" + store, timeout=60)
        message = "no error"
    except TransportUnavailable as exc:
        message = str(exc)
    return {"message": message, "group_left": not dist.is_initialized()}


def selftest_cpu(ctx, store, fences):
    """The packaged self-test on CPU tensors over gloo."""
    from tidist.selftest import run

    return run(
        device="cpu",
        fences=tuple(fences),
        sizes=(16,),
        repeat=2,
        trials=2,
        init_method="file://" + store,
        timeout=60,
    )


def selftest_with_stale_sends(ctx, store):
    """The self-test with a transport that sends zeros instead of the packed buffer.

    That is what a transfer that read its send buffer before the pack kernel had written it
    would deliver; the self-test must report it.
    """
    from tidist.selftest import run
    from tidist.transport import nccl

    original = nccl.TorchTensorTransport._post_remote

    def stale(self, sends, recvs):
        return original(self, [Message(m.peer, m.tag, m.buffer * 0) for m in sends], recvs)

    nccl.TorchTensorTransport._post_remote = stale
    try:
        return run(
            device="cpu",
            fences=("stream",),
            sizes=(8,),
            repeat=1,
            trials=1,
            init_method="file://" + store,
            timeout=60,
        )
    finally:
        nccl.TorchTensorTransport._post_remote = original


def selftest_summary_before_close(ctx, store):
    """The order of the summary hook and the transports' teardown on this rank."""
    from tidist.selftest import run
    from tidist.transport import GlooTransport, nccl

    events = []
    classes = (nccl.TorchTensorTransport, GlooTransport)
    originals = {cls: cls.close for cls in classes}
    own = {cls: cls.__dict__.get("close") for cls in classes}

    def recording(cls):
        def close(self):
            events.append(f"close {cls.__name__}")
            return originals[cls](self)

        return close

    for cls in originals:
        cls.close = recording(cls)
    try:
        run(
            device="cpu",
            fences=("sync",),
            sizes=(8,),
            repeat=1,
            trials=1,
            init_method="file://" + store,
            timeout=60,
            on_summary=lambda summary: events.append(f"summary ok={summary['ok']}"),
        )
    finally:
        for cls, close in own.items():
            if close is None:
                del cls.close
            else:
                cls.close = close
    return events


# --- GPU programs (two GPUs, run by the gpu-marked tests) ------------------------------------


def _start_on_gpu(mask):
    """Bind this rank's GPU (optionally isolated to it) and initialise Taichi on CUDA."""
    import taichi as ti

    from tidist.device import bind_from_environment
    from tidist.selftest import _mask_isolated

    if mask == "isolated":
        _mask_isolated(ctx_local_rank())
    binding = bind_from_environment()
    ti.init(arch=ti.cuda, offline_cache=False, enable_fallback=False)
    return binding


def ctx_local_rank():
    return int(os.environ["LOCAL_RANK"])


def gpu_selftest(ctx, store, mask):
    """The packaged self-test on two GPUs, both fence modes."""
    from tidist.selftest import run

    _start_on_gpu(mask)
    summary = run(
        device="cuda",
        fences=("stream", "sync"),
        sizes=(256,),
        repeat=3,
        trials=2,
        init_method="file://" + store,
        timeout=120,
    )
    return summary


def gpu_stream_context_refused(ctx, store):
    """With fence='stream', a post inside torch.cuda.stream(...) must raise TransportError."""
    import torch

    from tidist.transport import NcclTransport

    _start_on_gpu("permuted")
    t = NcclTransport(ctx.rank, ctx.size, fence="stream", init_method="file://" + store)
    peer = 1 - ctx.rank
    buf, inn = t.allocate_buffer(4, "float64"), t.allocate_buffer(4, "float64")
    buf.fill_(float(ctx.rank + 1))
    result = {"device": str(buf.device)}
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        try:
            t.post([Message(peer, 0, buf)], [Message(peer, 0, inn)])
            result["side_stream"] = "no error"
        except TransportError as exc:
            result["side_stream"] = "TransportError" if "default CUDA stream" in str(exc) else ""
    t.exchange([Message(peer, 0, buf)], [Message(peer, 0, inn)])
    torch.cuda.synchronize()
    result["after"] = inn.tolist()
    t.close()
    return result
