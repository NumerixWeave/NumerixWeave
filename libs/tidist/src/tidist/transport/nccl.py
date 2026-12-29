"""The device-resident transport: Torch tensors exchanged over torch.distributed.

:class:`NcclTransport` (name ``nccl``) moves halo planes and interface rows between GPUs
without a host copy. Its message buffers are one-dimensional Torch CUDA tensors on device 0,
the rank's own GPU once :func:`tidist.device.bind_from_environment` has run. The exchange
schedules allocate them once, through :meth:`TorchTensorTransport.allocate_buffer`, and the
Taichi pack and unpack kernels read and write them by device pointer (Taichi 1.7.4 passes a
contiguous CUDA tensor to a kernel without staging it). Each ``post`` is one
``torch.distributed.batch_isend_irecv`` on a private NCCL group: the receives, then the sends,
each sorted by ``(peer, tag)``. NCCL has no tags; both ends issue the messages of a pair in
that order, so the n-th send to a peer matches that peer's n-th receive (see
:mod:`tidist.transport.tags`). The collectives (status gathers, host reductions) run on a
private gloo group and never touch the device.

Fences
    Taichi launches every kernel on the legacy default (NULL) stream of the primary context
    of device 0, the stream Torch uses by default. Two orderings are implemented, chosen by
    ``fence=`` or ``NW_TIDIST_NCCL_FENCE``:

    ``stream`` (default)
        No host synchronisation. ``batch_isend_irecv`` makes the NCCL stream wait for the
        work already queued on the current stream, which includes the Taichi pack kernel, and
        ``wait`` makes the current stream wait for the transfers, so the Taichi unpack kernel
        launched afterwards runs after them. This relies on the code running on the default
        stream: a ``post`` or ``wait`` inside ``torch.cuda.stream(...)`` raises
        ``TransportError``. A Torch build that uses per-thread default streams breaks the
        assumption without being detectable; use ``sync`` there.
    ``sync``
        ``ti.sync()`` and ``torch.cuda.synchronize()`` before posting, so the send buffers are
        complete on the host's word; ``wait`` polls the transfers until they finish (or the
        timeout expires) and calls ``torch.cuda.synchronize()`` before returning. The time
        both fences block is reported in ``PendingExchange.fence_seconds``.

    Both give the same bytes; the GPU self-test (``python -m tidist.selftest``) compares them
    with the host transport bit for bit.

Lane allreduce
    :meth:`TorchTensorTransport.allreduce_device` runs on the same NCCL group as the
    exchanges, so it needs no second communicator, and under the same fences: ``stream``
    queues it behind the kernel that wrote the buffer and queues every later kernel behind
    it, with no device synchronisation (a checked call still waits on the host for the
    agreement gather; ``check=False`` avoids that wait); ``sync`` synchronises before, polls the collective
    against the timeout and synchronises after. ``order="rank"`` is one
    ``all_gather_into_tensor`` of the lanes into an R x lanes scratch tensor (kept per dtype
    and lane count) followed by the rank-order fold on the device, written back into the
    buffer: bitwise identical on every rank and equal to the host fold. ``order="any"`` is
    one in-place ``all_reduce`` (``or`` still gathers: NCCL has no bitwise reduction).

    Before a checked allreduce every rank reports whether it can run it (an earlier device
    failure, the stream checks of :meth:`TorchTensorTransport._device_problem`), and a
    refusal on any rank is raised on every rank. A failed or timed-out allreduce may still
    complete later on the device, so it closes the device route for good: a later
    ``post`` or allreduce raises ``TransportError``. The host collectives keep working, for
    a collective status check; then close the transport (or abort the job).

Timeouts
    Under ``sync`` an exchange that does not complete within the timeout raises
    :class:`~tidist.transport.TransportTimeout`. Under ``stream`` the host never waits on the
    transfer, so a stalled peer shows at the caller's next device synchronisation; Torch's
    NCCL watchdog then ends the process once the process-group timeout (the transport
    timeout) has passed, which is the abort backstop of a hang.

Start-up
    Construction is collective. It joins or creates the default process group (as the host
    gloo transport does: ``env://`` from torchrun, or ``NW_TIDIST_INIT_METHOD``), then every
    rank checks its prerequisites: Torch sees a CUDA device and has NCCL, Taichi is
    version 1.7.4 and was initialised with ``arch=ti.cuda``, the current stream is the
    default one and, under ``stream``, the engine does not report another launch stream. The
    ranks gather the results with their GPUs, and if any rank failed, or two share a GPU, every
    rank raises the
    same :class:`~tidist.transport.TransportUnavailable` before any device buffer is
    allocated. Only then is the NCCL group created and its communicator set up with one
    all-reduce on every rank.

Testing without a GPU
    :class:`TorchTensorTransport` with ``device="cpu"`` runs the same code with CPU tensors
    over a gloo point-to-point group (name ``torch_gloo``): buffer allocation, validation,
    Taichi packing into Torch tensors, ordering, both fence modes and the schedules' debug
    words, everything except NCCL itself.
"""

from __future__ import annotations

import os
import socket
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..device import cuda_device_identity
from .base import (
    SUPPORTED_DTYPES,
    Message,
    TransportError,
    TransportTimeout,
    TransportUnavailable,
    _check_timeout,
)
from .torchdist import TorchDistributedTransport

FENCE_ENV = "NW_TIDIST_NCCL_FENCE"
"""Environment variable choosing the fence mode: ``stream`` or ``sync``."""

FENCES = ("stream", "sync")
"""Fence modes of the device transport; see the module docstring."""

DEFAULT_FENCE = "stream"

TAICHI_VERSION = (1, 7, 4)
"""The Taichi release whose stream and pointer behaviour the device transport relies on."""

__all__ = [
    "DEFAULT_FENCE",
    "FENCES",
    "FENCE_ENV",
    "TAICHI_VERSION",
    "NcclTransport",
    "TorchTensorTransport",
    "fence_from_environment",
]


def fence_from_environment(environ: Mapping[str, str] | None = None) -> str:
    """The fence mode named by ``NW_TIDIST_NCCL_FENCE``, or ``stream`` when it is unset.

    Raises:
        ValueError: the variable names no fence mode.
    """
    env = os.environ if environ is None else environ
    raw = env.get(FENCE_ENV, "").strip().lower()
    if not raw:
        return DEFAULT_FENCE
    return _check_fence(raw, source=FENCE_ENV)


def _check_fence(value: Any, *, source: str = "fence") -> str:
    if value not in FENCES:
        raise ValueError(f"{source} must be one of {FENCES}, got {value!r}")
    return str(value)


def _taichi_sync() -> None:
    """``ti.sync()`` when Taichi is running in this process; nothing otherwise."""
    ti = sys.modules.get("taichi")
    if ti is None:
        return
    from taichi.lang import impl

    if impl.get_runtime().prog is not None:
        ti.sync()


@dataclass
class _Posted:
    """The work handles of one ``post``; the messages keep their tensors alive."""

    messages: list[Message]
    works: list[Any]


class TorchTensorTransport(TorchDistributedTransport):
    """Exchanges Torch tensors: CUDA tensors over NCCL, or CPU tensors over gloo.

    ``device="cuda"`` (device 0) is the ``nccl`` transport; prefer :class:`NcclTransport`,
    which is what ``tidist.init("nccl")`` builds. ``device="cpu"`` runs the same exchange
    path with CPU tensors over gloo, for tests on machines without a GPU.

    Args:
        rank, size: as for :class:`~tidist.transport.GlooTransport`; required only when no
            default process group exists yet.
        device: ``"cuda"`` (or ``"cuda:0"``) or ``"cpu"``.
        fence: ``"stream"`` or ``"sync"``; ``None`` reads ``NW_TIDIST_NCCL_FENCE``. On CPU
            both are valid: ``sync`` adds a ``ti.sync()`` before each post.
        timeout: default timeout of every blocking call, and the process-group timeout.
        init_method, environ: rendezvous, as for the gloo transport.

    Raises:
        ValueError: an unknown device or fence.
        TransportUnavailable: torch is missing, or (collectively, on every rank) some rank
            fails a prerequisite.
    """

    _NAME = "nccl"

    def __init__(
        self,
        rank: int | None = None,
        size: int | None = None,
        *,
        device: str = "cpu",
        fence: str | None = None,
        timeout: float | None = None,
        init_method: str | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        env = os.environ if environ is None else environ
        mode = fence_from_environment(env) if fence is None else _check_fence(fence)
        kind = str(device).split(":", 1)[0]
        if kind not in ("cpu", "cuda") or (kind == "cpu" and str(device) != "cpu"):
            raise ValueError(f"device must be 'cuda', 'cuda:0' or 'cpu', got {device!r}")
        if kind == "cuda" and str(device) not in ("cuda", "cuda:0"):
            raise ValueError(
                f"device {device!r}: the rank's GPU is ordinal 0 after device binding, and "
                "Taichi always runs there; use 'cuda' or 'cuda:0'"
            )
        super().__init__(rank, size, timeout, init_method, environ)
        self._fence = mode
        self._is_cuda = kind == "cuda"
        torch = self._torch
        dist_ops = self._dist.ReduceOp
        self._device = torch.device("cuda", 0) if self._is_cuda else torch.device("cpu")
        self._dtypes = {
            np.dtype(np.float32): torch.float32,
            np.dtype(np.float64): torch.float64,
            np.dtype(np.int32): torch.int32,
            np.dtype(np.int64): torch.int64,
            np.dtype(np.int8): torch.int8,
        }
        if set(self._dtypes) != set(SUPPORTED_DTYPES):  # keeps the two lists in step
            raise AssertionError("TorchTensorTransport dtypes differ from SUPPORTED_DTYPES")
        self._torch_dtypes = frozenset(self._dtypes.values())
        self._numpy_dtypes = {t: n for n, t in self._dtypes.items()}
        self._reduce_ops = {
            "sum": dist_ops.SUM,
            "min": dist_ops.MIN,
            "max": dist_ops.MAX,
        }
        self._scratch: dict[tuple[Any, int], Any] = {}
        self._device_broken = ""  # why device work is refused, once a collective failed
        # Every rank reports its prerequisites, so that a failure on one rank refuses the
        # transport on all of them before any device buffer exists.
        gpu = None
        try:
            problems = self._prerequisites()
            gpu = self._own_gpu()
        except Exception as exc:
            problems = [f"{type(exc).__name__}: {exc}"]
        gathered = self.allgather_object((list(problems), gpu))
        refusals = [f"rank {r}: {p}" for r, (items, _) in enumerate(gathered) for p in items]
        refusals.extend(_shared_gpus([gpu for _, gpu in gathered]))
        if refusals:
            self.close()
            raise TransportUnavailable(
                f"the {self.name()} transport cannot run here: " + "; ".join(refusals)
            )
        try:
            self._create_p2p_group("nccl" if self._is_cuda else "gloo")
            if self._is_cuda:
                self._warm_up()
        except BaseException:
            self.close()  # leave no half-built groups behind
            raise

    # -- identity -----------------------------------------------------------------------------

    def name(self) -> str:
        return "nccl" if self._is_cuda else "torch_gloo"

    @property
    def device(self) -> Any:
        """The ``torch.device`` of every message buffer."""
        return self._device

    @property
    def fence(self) -> str:
        """The fence mode, ``stream`` or ``sync``."""
        return self._fence

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(rank={self._rank}, size={self._size}, "
            f"device={self._device}, fence={self._fence!r})"
        )

    # -- buffers ------------------------------------------------------------------------------

    def allocate_buffer(self, count: int, dtype: Any) -> Any:
        """A zero-filled one-dimensional tensor of ``count`` elements on the transport's device."""
        try:
            torch_dtype = self._dtypes[np.dtype(dtype)]
        except (KeyError, TypeError):
            names = ", ".join(str(d) for d in SUPPORTED_DTYPES)
            raise TypeError(f"dtype {dtype!r} is not one of {names}") from None
        buffer = self._torch.zeros(int(count), dtype=torch_dtype, device=self._device)
        # Taichi accepts a tensor of another CUDA device without complaint and would then
        # write through a pointer of the wrong device.
        if buffer.device != self._device:
            raise TransportError(f"buffer allocated on {buffer.device}, not {self._device}")
        return buffer

    def _buffer_shape(self, buffer: Any) -> tuple[tuple[int, ...], np.dtype]:
        return tuple(buffer.shape), self._numpy_dtypes[buffer.dtype]

    # -- lane allreduce -----------------------------------------------------------------------

    def allreduce_route(self, op: str, order: str = "rank") -> str:
        """Always ``device``: the lanes stay in the transport's tensors (on CPU, its CPU)."""
        return "device"

    def _device_problem(self) -> str:
        """Why this rank cannot run a device collective now; empty when it can.

        Refused after an earlier device failure, and under ``fence="stream"`` on CUDA when
        the fence cannot order the collective against the kernels: Torch's current stream
        is not its default stream, or the engine reports (``ti.nw.cuda_stream()``,
        capabilities version 8 or later) that Taichi launches on another stream than the
        legacy default one. An engine or Taichi build that does not report its stream is
        assumed to launch on the legacy default stream, as Taichi 1.7.4 does.
        """
        if self._device_broken:
            return f"rank {self._rank}: {self._device_broken}"
        if not self._is_cuda or self._fence != "stream":
            return ""
        cuda = self._torch.cuda
        if cuda.current_stream(self._device) != cuda.default_stream(self._device):
            return (
                f"rank {self._rank}: fence='stream' needs Torch's default CUDA stream; leave "
                f"the torch.cuda.stream(...) context or use fence='sync' ({FENCE_ENV}=sync)"
            )
        return engine_stream_problem(sys.modules.get("taichi"))

    def _allreduce(
        self, buffer: Any, dtype: np.dtype, lanes: int, op: str, order: str, timeout: float | None
    ) -> None:
        if lanes == 0:  # every rank agrees on the count; nothing to move
            return
        dist = self._dist
        seconds = self._timeout if timeout is None else _check_timeout(timeout)
        view = buffer[:lanes]
        if not self._is_cuda:
            self._keep(view)  # the group is a gloo group then
        self._fence_before_post()
        deadline = time.monotonic() + seconds
        try:
            if order == "any" and op != "or":
                work = dist.all_reduce(
                    view, op=self._reduce_ops[op], group=self._p2p, async_op=True
                )
                self._complete(work, deadline)
            else:
                scratch = self._gather_scratch(buffer.dtype, lanes)
                work = dist.all_gather_into_tensor(scratch, view, group=self._p2p, async_op=True)
                self._complete(work, deadline)
                view.copy_(fold_rows(self._torch, scratch.view(self._size, lanes), op))
            # Under fence='sync' this synchronises and can surface an asynchronous failure.
            self._fence_before_unpack()
        except RuntimeError as exc:
            # The collective may still complete later (a late peer), so its buffers stay in
            # use: no further device work may run on this transport.
            self._device_broken = f"an earlier allreduce failed ({type(exc).__name__}: {exc})"
            if isinstance(exc, TransportError):
                raise
            raise TransportError(f"rank {self._rank}: allreduce failed: {exc}") from exc

    def _gather_scratch(self, torch_dtype: Any, lanes: int) -> Any:
        """The R x lanes receive tensor of a rank-order allreduce, allocated once per shape.

        Reusing it is safe under ``stream``: the next gather into it is queued behind the
        fold that read it, on the same stream.
        """
        key = (torch_dtype, lanes)
        scratch = self._scratch.get(key)
        if scratch is None:
            scratch = self._torch.empty(self._size * lanes, dtype=torch_dtype, device=self._device)
            self._scratch[key] = scratch
        return scratch

    def _complete(self, work: Any, deadline: float) -> None:
        """Wait for one collective as the fence mode says (see the module docstring)."""
        if not self._is_cuda:
            self._wait_work(work, deadline, "allreduce")
            return
        if self._fence == "sync":
            self._poll_completion([work], deadline)
        else:
            self._check_default_stream()
        # Orders the current stream after the collective; does not block the host.
        work.wait()

    def _check_buffer(self, buffer: Any, *, writeable: bool, what: str) -> Any:
        torch = self._torch
        if not isinstance(buffer, torch.Tensor):
            raise TypeError(
                f"{what}: buffer must be a torch.Tensor on {self._device}, "
                f"got {type(buffer).__name__}"
            )
        if buffer.dtype not in self._torch_dtypes:
            names = ", ".join(str(d) for d in sorted(self._torch_dtypes, key=str))
            raise TypeError(f"{what}: buffer dtype {buffer.dtype} is not one of {names}")
        if buffer.device != self._device:
            raise TypeError(f"{what}: buffer is on {buffer.device}, not {self._device}")
        if not buffer.is_contiguous():
            raise TypeError(f"{what}: buffer must be contiguous")
        return buffer

    def _buffer_layout(self, buffer: Any) -> tuple[str, int]:
        return str(buffer.dtype), int(buffer.numel())

    def _copy_local(self, src: Any, dst: Any) -> None:
        # Queued on the current stream, after the pack kernel and before the unpack kernel.
        dst.reshape(-1).copy_(src.reshape(-1))

    # -- point to point -----------------------------------------------------------------------

    def _fence_before_post(self) -> float:
        broken = getattr(self, "_device_broken", "")
        if broken:
            raise TransportError(f"rank {self._rank}: no device work after {broken}")
        if self._fence == "stream":
            if self._is_cuda:
                self._check_default_stream()
            return 0.0
        start = time.perf_counter()
        _taichi_sync()
        if self._is_cuda:
            self._torch.cuda.synchronize(self._device)
        return time.perf_counter() - start

    def _post_remote(self, sends: list[Message], recvs: list[Message]) -> object:
        dist = self._dist
        ops = []
        for op, messages in ((dist.irecv, recvs), (dist.isend, sends)):
            for m in messages:
                if m.buffer.numel():
                    ops.append(dist.P2POp(op, m.buffer, peer=m.peer, group=self._p2p, tag=m.tag))
        try:
            works = list(dist.batch_isend_irecv(ops)) if ops else []
        except RuntimeError as exc:
            raise TransportError(f"rank {self._rank}: posting the exchange failed: {exc}") from exc
        return _Posted([*recvs, *sends], works)

    def _wait_remote(self, backend: object, timeout: float) -> None:
        posted: _Posted = backend  # type: ignore[assignment]
        deadline = time.monotonic() + timeout
        if not self._is_cuda:
            for work in posted.works:
                self._wait_work(work, deadline, "exchange")
            return
        if self._fence == "sync":
            self._poll_completion(posted.works, deadline)
        else:
            # work.wait() orders the current stream; inside a side stream the unpack kernel
            # on the default stream would not wait for the transfer.
            self._check_default_stream()
        for work in posted.works:
            try:
                # Orders the current stream after the transfer; does not block the host.
                work.wait()
            except RuntimeError as exc:
                raise TransportError(f"rank {self._rank}: exchange failed: {exc}") from exc

    def _fence_before_unpack(self) -> float:
        if self._fence == "stream" or not self._is_cuda:
            return 0.0
        start = time.perf_counter()
        self._torch.cuda.synchronize(self._device)
        return time.perf_counter() - start

    def _poll_completion(self, works: Sequence[Any], deadline: float) -> None:
        delay = 0.0
        for work in works:
            while not work.is_completed():
                if time.monotonic() >= deadline:
                    raise TransportTimeout(f"rank {self._rank}: timed out on an exchange")
                if delay:
                    time.sleep(delay)
                delay = min(1e-3, max(1e-6, delay * 2))

    def _check_default_stream(self) -> None:
        cuda = self._torch.cuda
        if cuda.current_stream(self._device) != cuda.default_stream(self._device):
            raise TransportError(
                "the nccl transport with fence='stream' must run on the default CUDA stream, "
                "where Taichi launches its kernels; leave the torch.cuda.stream(...) context "
                f"or use fence='sync' ({FENCE_ENV}=sync)"
            )

    # -- teardown -----------------------------------------------------------------------------

    def _close(self) -> None:
        # Under fence='stream' the host never waits for a transfer, so NCCL work may still be
        # queued when the transport closes; destroying its group then can abort or hang the
        # peer. Drain the device first. Nothing to drain on CPU or before the NCCL group exists.
        if getattr(self, "_is_cuda", False) and getattr(self, "_p2p", None) is not None:
            try:
                self._torch.cuda.synchronize(self._device)
            except Exception:  # a failed device must not keep the groups from being torn down
                pass
        super()._close()
        # Released after the groups, like the collective tensors (see TorchDistributedTransport).
        self._scratch = {}

    # -- start-up -----------------------------------------------------------------------------

    def _prerequisites(self) -> list[str]:
        """What keeps this rank from running the transport; empty when nothing does."""
        if not self._is_cuda:
            return []
        torch, dist = self._torch, self._dist
        if not torch.cuda.is_available():
            return ["Torch sees no CUDA device"]
        problems = []
        if not dist.is_nccl_available():
            problems.append("this Torch build has no NCCL backend")
        torch.cuda.set_device(0)
        taichi_problems = _taichi_problems()
        problems.extend(taichi_problems)
        if self._fence == "stream" and not taichi_problems:
            stream_problem = engine_stream_problem(sys.modules.get("taichi"))
            if stream_problem:
                problems.append(stream_problem)
        if torch.cuda.current_stream(0) != torch.cuda.default_stream(0):
            problems.append(
                "the current CUDA stream is not the default stream; select the transport "
                "outside torch.cuda.stream(...)"
            )
        return problems

    def _own_gpu(self) -> tuple[str, str] | None:
        """``(host, device UUID)`` of this rank's GPU; ``None`` on CPU or when it is unknown."""
        if not self._is_cuda:
            return None
        uuid = (cuda_device_identity() or {}).get("uuid")
        return (socket.gethostname(), uuid) if uuid else None

    def _warm_up(self) -> None:
        """Set up the NCCL communicator on every rank at once, with one all-reduce."""
        torch = self._torch
        probe = torch.ones(1, dtype=torch.int32, device=self._device)
        try:
            self._dist.all_reduce(probe, group=self._p2p)
            torch.cuda.synchronize(self._device)
        except RuntimeError as exc:
            raise TransportError(f"rank {self._rank}: NCCL set-up failed: {exc}") from exc
        if int(probe.item()) != self._size:
            raise TransportError(
                f"rank {self._rank}: NCCL set-up all-reduce gave {int(probe.item())}, "
                f"expected {self._size}"
            )


def _shared_gpus(gpus: Sequence[tuple[str, str] | None]) -> list[str]:
    """One message per rank whose GPU, ``(host, UUID)``, an earlier rank already has.

    NCCL would fail on such a pair inside its set-up, with an error that does not name the cause.
    A rank with an unknown GPU is skipped.
    """
    first: dict[tuple[str, str], int] = {}
    clashes = []
    for rank, gpu in enumerate(gpus):
        if gpu is None:
            continue
        owner = first.setdefault(gpu, rank)
        if owner != rank:
            clashes.append(
                f"ranks {owner} and {rank} share GPU {gpu[1]} on {gpu[0]}; start one rank per GPU"
            )
    return clashes


def _taichi_problems() -> list[str]:
    """The Taichi prerequisites of the device transport, as messages."""
    try:
        import taichi as ti
        from taichi.lang import impl
    except ImportError as exc:  # pragma: no cover -- taichi is a core dependency
        return [f"Taichi does not import: {exc}"]
    problems = []
    version = tuple(ti.__version__)
    if version != TAICHI_VERSION:
        problems.append(
            f"Taichi {'.'.join(map(str, version))} is not "
            f"{'.'.join(map(str, TAICHI_VERSION))}, the release whose stream and pointer "
            "behaviour the device transport relies on"
        )
    if impl.get_runtime().prog is None:
        problems.append("Taichi is not initialised; call ti.init(arch=ti.cuda) first")
    elif impl.current_cfg().arch != ti.cuda:
        problems.append(
            f"Taichi runs on {impl.current_cfg().arch}, not CUDA; the device transport needs "
            "ti.init(arch=ti.cuda)"
        )
    return problems


def fold_rows(torch: Any, rows: Any, op: str) -> Any:
    """The rank-order fold of an ``(R, lanes)`` tensor, on the tensor's device.

    The same rules and the same bits as
    :func:`tidist.transport.allreduce.fold_in_work_dtype`: float rows are folded in float64,
    integer rows in int64, in ascending row order, and rounded once to the rows' dtype; a
    ``min``/``max`` tie keeps the lower row's value, a NaN in any row gives NaN. Every
    operation is queued on the current stream; nothing synchronises with the host.
    """
    is_float = rows.dtype.is_floating_point
    work = torch.float64 if is_float else torch.int64
    acc = rows[0].to(work, copy=True)
    track_nan = is_float and op in ("min", "max")
    nan = torch.isnan(acc) if track_nan else None
    for r in range(1, rows.shape[0]):
        row = rows[r].to(work)
        if op == "sum":
            acc = acc + row
        elif op == "or":
            acc = acc | row
        else:
            replace = row < acc if op == "min" else row > acc
            acc = torch.where(replace, row, acc)
            if track_nan:
                nan = nan | torch.isnan(row)
    if track_nan:
        acc = torch.where(nan, torch.full_like(acc, float("nan")), acc)
    out = acc.to(rows.dtype)
    if is_float:
        # The canonical quiet NaN of the lane dtype, as the host fold writes it: devices
        # differ in the sign and payload of a NaN from arithmetic or a narrowing cast.
        out = torch.where(torch.isnan(out), torch.full_like(out, float("nan")), out)
    return out


def engine_stream_problem(ti: Any) -> str:
    """Why ``fence="stream"`` cannot order against the engine's kernels; empty when it can.

    ``ti`` is the imported Taichi module, or ``None``. Only an engine that reports its launch
    stream (``ti.nw.cuda_stream()``, capabilities version 8 or later) can be checked; any
    other build is assumed to launch on the legacy default stream.
    """
    if ti is None:
        return ""
    from .native_nccl import _LEGACY, _kernel_stream

    try:
        stream = _kernel_stream(ti)
    except TransportUnavailable as exc:
        return f"the engine's kernel stream is unknown: {exc}"
    if stream is _LEGACY or getattr(stream, "value", None) == _LEGACY.value:
        return ""
    return (
        f"the engine launches Taichi kernels on CUDA stream {stream.value:#x}, not the legacy "
        f"default stream fence='stream' orders against; use fence='sync' ({FENCE_ENV}=sync)"
    )


class NcclTransport(TorchTensorTransport):
    """The ``nccl`` transport: Torch CUDA buffers on device 0 over torch.distributed NCCL.

    See the module docstring for the ordering, timeouts and start-up checks. Arguments are
    those of :class:`TorchTensorTransport` without ``device``.
    """

    def __init__(
        self,
        rank: int | None = None,
        size: int | None = None,
        *,
        fence: str | None = None,
        timeout: float | None = None,
        init_method: str | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(
            rank,
            size,
            device="cuda",
            fence=fence,
            timeout=timeout,
            init_method=init_method,
            environ=environ,
        )
