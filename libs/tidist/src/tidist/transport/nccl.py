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
    version 1.7.4 and was initialised with ``arch=ti.cuda``, and the current stream is the
    default one. The ranks gather the results, and if any rank failed every rank raises the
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
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import (
    SUPPORTED_DTYPES,
    Message,
    TransportError,
    TransportTimeout,
    TransportUnavailable,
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
        # Every rank reports its prerequisites, so that a failure on one rank refuses the
        # transport on all of them before any device buffer exists.
        try:
            problems = self._prerequisites()
        except Exception as exc:
            problems = [f"{type(exc).__name__}: {exc}"]
        gathered = self.allgather_object(list(problems))
        refusals = [f"rank {r}: {p}" for r, items in enumerate(gathered) for p in items]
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
        problems.extend(_taichi_problems())
        if torch.cuda.current_stream(0) != torch.cuda.default_stream(0):
            problems.append(
                "the current CUDA stream is not the default stream; select the transport "
                "outside torch.cuda.stream(...)"
            )
        return problems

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
