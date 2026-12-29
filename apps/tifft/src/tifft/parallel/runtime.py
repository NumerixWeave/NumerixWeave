"""What one rank of an x-slab run holds from admission to the last step.

``UnifiedSimManager`` builds a :class:`SlabRun` first and asks it for everything that differs from
a serial run. The order is the same on every rank:

1. admission: every rank checks the config, the process and the transport, and one gather compares
   the results and the configs. Rank 0 also checks that the output directory holds no shards of
   another run. Nothing has been allocated or written when a run is refused;
2. the transform (:class:`tifft.Math.distributed_fft.DistributedFFT`), then the space of the Krylov
   solver, then the voxel state. Each is built under one agreement, so a rank that runs out of
   memory raises on every rank;
3. the load steps. Each norm, tolerance and average is reduced over the ranks and has the same bits
   everywhere, so the ranks take the same decisions. :meth:`SlabRun.checked` closes each step with
   a gather that raises the failure of one rank on all of them.

Data goes from device to device on the NCCL transports. The blocks of the transform travel as
point-to-point messages, in buffers that the transport allocates: Torch CUDA tensors on ``nccl``,
Taichi arrays on ``nccl_native``, host arrays elsewhere. The sums of the Krylov and the phase solvers
stay in their fields through ``context.reductions`` (``reduce_scalars``, ``reduce_lanes``), and so do
those around a bounded phase solve: its certificate, energies, bounds and increment. The host reads
the reduced numbers, for the tests that end an iteration. The ``reductions`` entry of the manifest
says where the sums ran, ``device`` or ``host``.

The host still carries what is needed once per step or less, or decides about errors: the norms of
the outer loops, the averages, the status words and the gathers here, through ``sum_floats`` and its
like, ``context.status`` and ``transport.allgather_object``. New code that reduces a value inside an
iteration must keep it in a field.

A rank that fails between two transforms of an operator cannot be reported that way, because the
others already wait in the exchange. The transform ends the job there; see
:mod:`tidist.status`. A failure of one rank anywhere else in a step ends the job through
:mod:`tifft.parallel.launch`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, TypeVar

import taichi as ti

from tifft.domains.slab_state import SlabState, SlabStateError
from tifft.IOPost.slab_averages import SlabAverages
from tifft.Math.distributed_fft import DistributedFFT
from tifft.parallel.admission import (
    DECOMPOSITION,
    DEVICE_TRANSPORTS,
    refusal_message,
    x_slab_refusals,
)
from tifft.parallel.output import previous_index

__all__ = ["SlabRefused", "SlabRun"]

T = TypeVar("T")

CHANNELS = 3
"""Channels of the run's transform: one row of a 3x3 tensor at a time."""

_FAILURES: dict[str, type[BaseException]] = {
    "error": RuntimeError,
    "nonfinite": FloatingPointError,
    "os": OSError,
}


class SlabRefused(ValueError):
    """The run cannot start as configured or launched. Raised on every rank."""


class SlabRun:
    """The slab, the transform, the reductions and the step check of one rank.

    Args:
        context: the :class:`tidist.DistributedContext`. One rank works too, with the same
            storage and without messages.
        config: the ``SimConfig``, the same on every rank.
        overrides: whether the caller injected callables into the manager.
        device: this rank's device record (:func:`tidist.device.verify_rank_devices`), kept for
            the manifest.

    Raises:
        SlabRefused: on every rank, when any rank refuses the run or the configs differ.
    """

    def __init__(
        self, context: Any, config: Any, *, overrides: bool = False, device: Any = None
    ) -> None:
        self.context = context
        self.device = device
        self.fft: DistributedFFT | None = None
        self._admit(config, overrides)
        try:
            self.slab = SlabState(context, config.grid.dims, check=config.parallel.check_exchanges)
        except SlabStateError as exc:  # the same on every rank: it follows from size and dims
            raise SlabRefused(refusal_message((str(exc),))) from exc
        self.averages = SlabAverages(self.slab)
        self._status = context.status.step_status(failures=_FAILURES)

    @property
    def is_root(self) -> bool:
        """Whether this rank writes the files of the run as a whole."""
        return self.context.rank == 0

    def _admit(self, config: Any, overrides: bool) -> None:
        problem, digest = None, None
        try:
            reasons = list(x_slab_refusals(config))
            if config.parallel.decomposition != DECOMPOSITION:
                reasons.append(f"parallel.decomposition is {config.parallel.decomposition!r}")
            if overrides:
                reasons.append("callables passed to UnifiedSimManager replace parts of the loop")
            default_fp = ti.lang.impl.get_runtime().default_fp
            if default_fp != ti.f64:
                reasons.append(f"Taichi was initialised with default_fp={default_fp}, not f64")
            reasons.extend(self._backend_reasons())
            if self.is_root:  # the rank that would replace the index
                try:
                    previous_index(config.output.directory, config.name)
                except ValueError as exc:
                    reasons.append(str(exc))
            if reasons:
                problem = refusal_message(tuple(reasons))
            digest = hashlib.sha256(config.model_dump_json().encode()).hexdigest()
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
        gathered = self.context.transport.allgather_object((problem, digest))
        refused = [(rank, text) for rank, (text, _) in enumerate(gathered) if text is not None]
        if refused:
            rank, text = refused[0]
            alike = len(refused) == len(gathered) and all(t == text for _, t in refused)
            raise SlabRefused(text if alike else f"rank {rank}: {text}")
        differing = [r for r, (_, key) in enumerate(gathered) if key != gathered[0][1]]
        if differing:
            raise SlabRefused(f"the configs of ranks {differing} differ from that of rank 0")

    def _backend_reasons(self) -> list[str]:
        """What the Taichi backend of this process lacks for the transform and the transport."""
        arch = ti.lang.impl.current_cfg().arch
        reasons = []
        transport = self.context.transport_name
        if transport in DEVICE_TRANSPORTS and arch != ti.cuda:
            reasons.append(
                f"transport {transport!r} moves blocks between GPUs, but Taichi runs on {arch.name}"
            )
        try:
            self._transforms()
            if arch == ti.cuda:
                from tifft.Math.cufft_slabs import check_cufft_slabs

                check_cufft_slabs()
        except (OSError, RuntimeError) as exc:  # a NotImplementedError is a RuntimeError
            reasons.append(str(exc))
        return reasons

    @staticmethod
    def _transforms() -> Any:
        """The local transforms for the Taichi backend of this process."""
        arch = ti.lang.impl.current_cfg().arch
        if arch == ti.cuda:
            from tifft.Math.cufft_slabs import CufftSlabTransforms

            return CufftSlabTransforms
        if arch in (ti.x64, ti.arm64):
            from tifft.Math.host_slabs import HostFieldSlabTransforms

            return HostFieldSlabTransforms
        raise NotImplementedError(f"Taichi runs on {arch.name}: x_slab runs on cuda or the cpu")

    # -- setup ----------------------------------------------------------------------------------

    def build(self, what: str, factory: Callable[[], T]) -> T:
        """``factory()``, or :class:`SlabStateError` on every rank if it raised on any.

        Collective; ``factory`` must not communicate.
        """
        return self.slab.build(what, factory)

    def open_transform(self, *, check: bool) -> DistributedFFT:
        """Build the run's transform. Collective."""
        self.fft = DistributedFFT(
            self.context,
            self.slab.dims,
            channels=CHANNELS,
            transforms=self._transforms(),
            check=check,
        )
        return self.fft

    def collective_space(self, layout: Any, name: str) -> Any:
        """The inner products of one Krylov solver over all ranks. Allocates; no collective.

        A slab holds no ghosts, so every stored entry is owned.
        """
        return self.slab.space(layout, ti.f64, name)

    # -- run ------------------------------------------------------------------------------------

    def checked(self, action: Callable[[], T], *, root_only: bool = False) -> T | None:
        """Run ``action`` and raise the first failure of any rank on every rank. Collective.

        ``action`` must not communicate. With ``root_only`` the other ranks only take part in the
        check and return ``None``.
        """
        result = None
        if self.is_root or not root_only:
            try:
                result = action()
            except Exception as exc:
                self._status.fail(exc, kind=_failure_kind(exc))
        self._status.check()
        return result

    def manifest(self) -> dict[str, Any]:
        """The ``parallel`` entry of ``manifest.json``. Collective."""
        devices = self.context.transport.allgather_object(self.device)
        layout = self.slab.geometry.mixed_layout
        entry: dict[str, Any] = {
            "decomposition": DECOMPOSITION,
            "ranks": self.context.size,
            "x_ranges": [list(box[0]) for box in layout.boxes],
            "transport": self.context.transport_name,
            "reductions": getattr(self.context, "reduction_route", "host"),
        }
        if any(device is not None for device in devices):
            entry["devices"] = devices
        return entry

    def close(self) -> None:
        """Release the transform. Idempotent."""
        fft, self.fft = self.fft, None
        if fft is not None:
            fft.close()


def _failure_kind(exc: Exception) -> str:
    for kind, error in _FAILURES.items():
        if kind != "error" and isinstance(exc, error):
            return kind
    return "error"
