"""The distributed context: the applications' one entry point into tidist.

:func:`init` discovers this process's rank from the launcher's environment, selects and builds
a transport, and returns a :class:`DistributedContext`. :func:`serial_context` is the one-rank
identity, which needs no launcher and no communication.

Rank discovery reads rank and size, in this order of precedence:

1. torch-style ``RANK`` / ``WORLD_SIZE`` (torchrun, or a job kit that sets them, for example
   packed-sweep arms rendezvousing through a file store);
2. Open MPI ``OMPI_COMM_WORLD_RANK`` / ``OMPI_COMM_WORLD_SIZE``;
3. Slurm ``SLURM_PROCID`` / ``SLURM_NTASKS`` (or ``SLURM_NPROCS``);
4. otherwise rank 0 of 1.

The launcher nearest the process wins: torchrun inside an ``srun`` step sets ``RANK`` per
process while ``SLURM_PROCID`` counts the step's tasks.

The local rank comes from :func:`tidist.device.local_rank_from_environment`, the same resolver
that device binding and the per-rank kernel cache use, so the three always agree. It reads
``NW_LOCAL_RANK``, ``LOCAL_RANK``, ``OMPI_COMM_WORLD_LOCAL_RANK``, then ``SLURM_LOCALID``,
independently of which source gave the rank, and defaults to 0 (one rank per node) when none
is set.

Transport selection for ``transport="auto"``:

* inside :func:`tidist.testing.run_ranks` or ``python -m tidist.loopback``, the loopback
  context those set up;
* the transport ``NW_TIDIST_TRANSPORT`` names, when it is set (``serial``, ``host``, ``nccl``, or
  ``nccl_native``), so a launcher can choose one without changing the program;
* ``serial`` when R = 1;
* ``host`` otherwise (mpi4py under an MPI launcher, gloo otherwise; see
  :func:`tidist.transport.create_host_transport`).

``auto`` never picks a device transport by itself: it is chosen by name (argument
or ``NW_TIDIST_TRANSPORT``). ``cuda_mpi`` is a reserved name and refuses selection.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from .device import DeviceBindingError, local_rank_from_environment
from .reductions import CommReductions
from .schedule import ScheduleFactory
from .status import StatusService
from .transport import (
    BaseTransport,
    NativeNcclTransport,
    NcclTransport,
    SerialTransport,
    Transport,
    TransportError,
    TransportUnavailable,
    create_host_transport,
)
from .transport.cuda_mpi import REFUSAL as _CUDA_MPI_REFUSAL

TRANSPORT_NAMES = ("auto", "serial", "host", "loopback", "nccl", "nccl_native", "cuda_mpi")
"""Names :func:`init` accepts; ``cuda_mpi`` is reserved and refuses selection."""

TRANSPORT_ENV = "NW_TIDIST_TRANSPORT"
"""Environment variable that ``transport="auto"`` resolves to when set: ``serial``, ``host``
or ``nccl`` or ``nccl_native``."""

_ENV_TRANSPORTS = ("serial", "host", "nccl", "nccl_native")
_GPU_TRANSPORTS = ("nccl", "nccl_native")

_LOG = logging.getLogger("tidist")

__all__ = [
    "TRANSPORT_ENV",
    "TRANSPORT_NAMES",
    "DistributedContext",
    "RankEnvironment",
    "init",
    "rank_from_environment",
    "serial_context",
]


@dataclass(frozen=True)
class RankEnvironment:
    """Rank, size and local rank as the launcher's environment describes them."""

    rank: int
    size: int
    local_rank: int
    source: str
    """``torch``, ``openmpi``, ``slurm`` or ``default`` (no launcher variables found)."""


_SOURCES = (
    ("torch", "RANK", ("WORLD_SIZE",)),
    ("openmpi", "OMPI_COMM_WORLD_RANK", ("OMPI_COMM_WORLD_SIZE",)),
    ("slurm", "SLURM_PROCID", ("SLURM_NTASKS", "SLURM_NPROCS")),
)


def rank_from_environment(environ: Mapping[str, str] | None = None) -> RankEnvironment:
    """Discover rank, size and local rank from launcher environment variables.

    Raises:
        ValueError: a variable is not a non-negative integer, a rank variable is set without
            its size variable (torch, Open MPI), or a rank is outside ``[0, size)``.
    """
    env = os.environ if environ is None else environ
    try:
        local, _ = local_rank_from_environment(env)
    except DeviceBindingError as exc:
        raise ValueError(str(exc)) from None
    local = 0 if local is None else local
    found = RankEnvironment(0, 1, local, "default")
    for source, rank_var, size_vars in _SOURCES:
        if rank_var not in env:
            continue
        rank = _env_int(env, rank_var)
        size_var = next((v for v in size_vars if v in env), None)
        if size_var is None:
            if source != "slurm":
                raise ValueError(f"{rank_var} is set but {size_vars[0]} is not")
            size = 1  # a batch script outside any step: SLURM_PROCID without a task count
        else:
            size = _env_int(env, size_var)
        found = RankEnvironment(rank, size, local, source)
        break
    if found.size < 1 or not 0 <= found.rank < found.size:
        raise ValueError(
            f"launcher environment ({found.source}) gives rank {found.rank} of {found.size}"
        )
    return found


def _env_int(env: Mapping[str, str], name: str) -> int:
    raw = env[name].strip()
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None
    if value < 0:
        raise ValueError(f"{name}={raw!r} is negative")
    return value


@dataclass(frozen=True)
class DistributedContext:
    """What a distributed run knows about itself, and the services built on its transport.

    ``rank``, ``size`` and ``local_rank`` are fixed for the life of the run. ``transport``
    moves the bytes. The remaining fields are the services layered on the transport, built
    for every context, however it was made:

    * ``reductions``: SUM/MIN/MAX/bit-OR folded in rank order, the object injected into
      tisolvers as its reduction provider. Host numbers are gathered over the host; the values
      of Taichi fields stay on the device where :attr:`reduction_route` is ``device``;
    * ``status``: the per-boundary collective status check and abort routing;
    * ``schedules``: the factory that builds and validates exchange schedules.
    """

    rank: int
    size: int
    local_rank: int
    transport: Transport
    reductions: Any = None
    status: Any = None
    schedules: Any = None

    @property
    def is_serial(self) -> bool:
        """True for a one-rank run."""
        return self.size == 1

    @property
    def transport_name(self) -> str:
        """The transport name recorded with a run."""
        return self.transport.name()

    @property
    def reduction_route(self) -> str:
        """Where the values of fields are reduced over the ranks, ``device`` or ``host``; for
        the record of a run. ``host`` on one rank."""
        on_device = getattr(self.reductions, "reduces_on_device", None)
        return "device" if on_device is not None and on_device() else "host"

    def close(self) -> None:
        """Close the transport. A context from the test harness is closed by the harness."""
        if self is _AMBIENT:
            return
        self.transport.close()

    def __enter__(self) -> DistributedContext:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def init(
    transport: str | Transport = "auto",
    *,
    timeout: float | None = None,
    host_backend: str = "auto",
    fence: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> DistributedContext:
    """Create the distributed context of this process.

    Args:
        transport: one of :data:`TRANSPORT_NAMES`, or an already built transport to wrap.
        timeout: default timeout in seconds of every blocking transport call; ``None`` uses
            ``NW_TIDIST_TIMEOUT`` or 600 s.
        host_backend: ``auto``, ``gloo`` or ``mpi``, for the ``host`` transport.
        fence: ``stream`` or ``sync``, for the ``nccl`` transport; ``None`` reads
            ``NW_TIDIST_NCCL_FENCE`` (default ``stream``).
        environ: the environment to discover ranks from (default ``os.environ``).

    ``nccl`` needs Taichi initialised with ``arch=ti.cuda`` and the device bound
    (:func:`tidist.device.bind_from_environment`) before this call; its start-up checks are
    collective (:mod:`tidist.transport.nccl`).

    Raises:
        TransportUnavailable: the transport is reserved, needs a package that is not installed,
            fails its prerequisites (``nccl``, on every rank alike), or (``loopback``) is
            requested outside the test harness and launcher.
        TransportError: the transport disagrees with the environment about rank or size.
        ValueError: unknown transport name, ``NW_TIDIST_TRANSPORT`` value or fence, or
            malformed launcher variables.
    """
    if not isinstance(transport, str):
        if not isinstance(transport, Transport):
            raise TypeError(
                f"transport must be a name or a Transport, got {type(transport).__name__}"
            )
        local = rank_from_environment(environ).local_rank
        return _make_context(transport, local)
    name = transport.strip().lower()
    if name not in TRANSPORT_NAMES:
        raise ValueError(f"unknown transport {transport!r}; expected one of {TRANSPORT_NAMES}")
    if name in ("auto", "loopback") and _AMBIENT is not None:
        return _AMBIENT
    if name == "loopback":
        raise TransportUnavailable(
            "the loopback transport exists only inside tidist.testing.run_ranks and "
            "python -m tidist.loopback"
        )
    source = os.environ if environ is None else environ
    if name == "auto":
        name = _transport_from_environment(source) or "auto"
    if name == "cuda_mpi":
        raise TransportUnavailable(_CUDA_MPI_REFUSAL)
    env = rank_from_environment(environ)
    if name == "auto":
        name = "serial" if env.size == 1 else "host"
    built: BaseTransport
    if name == "nccl":
        built = NcclTransport(
            rank=env.rank, size=env.size, fence=fence, timeout=timeout, environ=source
        )
    elif name == "nccl_native":
        built = NativeNcclTransport(rank=env.rank, size=env.size, fence=fence, timeout=timeout)
    elif name == "serial":
        if env.size != 1:
            raise TransportError(
                f"transport 'serial' needs one rank, but the launcher ({env.source}) started "
                f"{env.size}"
            )
        built = SerialTransport(timeout=timeout)
    else:
        built = create_host_transport(
            rank=env.rank,
            size=env.size,
            backend=host_backend,
            timeout=timeout,
            environ=source,
        )
    return _make_context(built, env.local_rank)


def _transport_from_environment(environ: Mapping[str, str]) -> str | None:
    """The transport ``NW_TIDIST_TRANSPORT`` names, or ``None`` when it is unset or ``auto``.

    Raises:
        ValueError: the variable names no transport ``auto`` may resolve to.
    """
    raw = environ.get(TRANSPORT_ENV, "").strip().lower()
    if not raw or raw == "auto":
        return None
    if raw not in _ENV_TRANSPORTS:
        raise ValueError(f"{TRANSPORT_ENV}={raw!r}; expected one of {('auto', *_ENV_TRANSPORTS)}")
    return raw


def serial_context(timeout: float | None = None) -> DistributedContext:
    """The one-rank context: rank 0 of 1 on :class:`~tidist.transport.SerialTransport`."""
    return _make_context(SerialTransport(timeout=timeout), 0)


def _make_context(transport: Transport, local_rank: int) -> DistributedContext:
    size = transport.size()
    if not 0 <= local_rank < size:
        raise ValueError(f"local rank {local_rank} is outside [0, {size})")
    ctx = DistributedContext(
        rank=transport.rank(), size=size, local_rank=local_rank, transport=transport
    )
    return _attach_services(ctx)


def _attach_services(ctx: DistributedContext) -> DistributedContext:
    """Return ``ctx`` with ``reductions``, ``status`` and ``schedules`` built on its transport.

    Every way a context is made (:func:`init`, :func:`serial_context`, the test harness) goes
    through here. A device transport whose allreduce cannot run on the device reduces over the
    host, with the same results; rank 0 logs that once.
    """
    on_device = ctx.size > 1 and CommReductions(ctx.transport).allreduce_on_device()
    if ctx.size > 1 and not on_device and ctx.rank == 0 and ctx.transport.name() in _GPU_TRANSPORTS:
        _LOG.warning(
            "transport %s has no device allreduce in rank order here: the sums of the solvers "
            "go through the host, which costs time in every iteration",
            ctx.transport.name(),
        )
    return replace(
        ctx,
        reductions=CommReductions(ctx.transport, device_lanes=on_device, check_lanes=not on_device),
        status=StatusService(ctx.transport),
        schedules=ScheduleFactory(ctx.transport),
    )


# The context the test harness or the loopback launcher set up in this process, if any.
_AMBIENT: DistributedContext | None = None


def _install_ambient(transport: Transport, local_rank: int) -> DistributedContext:
    """Make ``transport`` the context :func:`init` returns in this process (harness only)."""
    global _AMBIENT
    _AMBIENT = None
    _AMBIENT = _make_context(transport, local_rank)
    return _AMBIENT


def _clear_ambient() -> None:
    global _AMBIENT
    _AMBIENT = None
