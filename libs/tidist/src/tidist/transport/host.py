"""Host-staged transports: NumPy buffers over torch.distributed (gloo) or mpi4py.

The ``host`` transport exchanges NumPy buffers that the pack kernels have written on the host.
Two backends implement it:

* :class:`GlooTransport` over ``torch.distributed`` with the gloo backend. It joins an
  existing default process group or creates one (``init_method`` argument, else
  ``NW_TIDIST_INIT_METHOD``, else ``env://`` with ``MASTER_ADDR``/``MASTER_PORT``, all read
  from the ``environ`` it is given), and runs exchanges and collectives on two gloo groups of
  its own so neither can interleave with the application's traffic
  (:mod:`tidist.transport.torchdist`). Needs ``nw-tidist[torch]``.
* :class:`MpiTransport` over mpi4py. Exchanges and collectives run on two duplicates of
  ``COMM_WORLD``; the tag bound is checked against ``MPI_TAG_UB`` at construction. Messages
  above 2**30 elements are sent as consecutive chunks with the same tag, which MPI's
  non-overtaking rule keeps in order. Waits poll ``Testall`` so they can time out; requests
  still pending at a timeout are left pending. Needs ``nw-tidist[mpi]``; launch with
  ``python -m mpi4py`` so that an uncaught exception calls ``MPI_Abort``.

Both import their backend lazily, in the constructor. Both skip zero-element messages on both
ends (the counts are known to both sides). :func:`create_host_transport` picks the backend.
"""

from __future__ import annotations

import os
import pickle
import time
from collections.abc import Mapping
from typing import Any, NoReturn

import numpy as np

from .base import (
    BaseTransport,
    Message,
    TransportError,
    TransportTimeout,
    TransportUnavailable,
    _check_timeout,
    _flush_std_streams,
    dumps,
)
from .tags import MAX_TAG
from .torchdist import TorchDistributedTransport

HOST_BACKEND_ENV = "NW_TIDIST_HOST_BACKEND"
"""Forces the ``host`` backend: ``gloo`` or ``mpi``."""

_MPI_ENV_MARKERS = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK", "MPI_LOCALNRANKS")
_TORCHRUN_ENV_MARKER = "TORCHELASTIC_RUN_ID"
_MPI_CHUNK_ELEMENTS = 1 << 30

_POLL_SPIN_S = 1e-4
"""An MPI wait does not sleep before it has lasted this long [s]."""
_POLL_SLEEP_MAX_S = 1e-2
"""Longest sleep between two completion tests of an MPI wait [s]."""


def launched_under_mpi(environ: Mapping[str, str] | None = None) -> bool:
    """Whether an MPI launcher started this process (Open MPI, PMI, PMIx).

    Processes of torchrun inherit the variables of the ``srun`` around it, but each of them is
    alone in ``COMM_WORLD``, so they do not count.
    """
    env = os.environ if environ is None else environ
    if _TORCHRUN_ENV_MARKER in env:
        return False
    return any(name in env for name in _MPI_ENV_MARKERS)


def create_host_transport(
    *,
    rank: int | None = None,
    size: int | None = None,
    backend: str = "auto",
    timeout: float | None = None,
    init_method: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> BaseTransport:
    """Build the ``host`` transport.

    ``backend="auto"`` (or ``NW_TIDIST_HOST_BACKEND``) chooses mpi4py when the process was
    launched under MPI and mpi4py imports, gloo otherwise. ``rank`` and ``size`` are required
    for gloo when no default process group exists yet; MPI takes them from ``COMM_WORLD`` and
    checks any value given.

    Raises:
        TransportUnavailable: the chosen backend's package is not installed.
    """
    env = os.environ if environ is None else environ
    choice = backend
    if choice == "auto":
        choice = env.get(HOST_BACKEND_ENV, "").strip().lower() or "auto"
    if choice == "auto":
        if launched_under_mpi(env) and _importable("mpi4py"):
            choice = "mpi"
        elif _importable("torch"):
            choice = "gloo"
        else:
            raise TransportUnavailable(
                "the host transport needs torch.distributed (pip install 'nw-tidist[torch]') "
                "or, under an MPI launcher, mpi4py (pip install 'nw-tidist[mpi]')"
            )
    if choice == "gloo":
        return GlooTransport(
            rank=rank, size=size, timeout=timeout, init_method=init_method, environ=env
        )
    if choice == "mpi":
        transport = MpiTransport(timeout=timeout)
        for label, given, actual in (
            ("rank", rank, transport.rank()),
            ("size", size, transport.size()),
        ):
            if given is not None and given != actual:
                transport.close()
                raise TransportError(f"MPI {label} is {actual} but the environment says {given}")
        return transport
    raise ValueError(f"host backend must be 'auto', 'gloo' or 'mpi', got {backend!r}")


def _importable(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


class GlooTransport(TorchDistributedTransport):
    """``host`` transport over torch.distributed gloo.

    Process groups, collectives and teardown are those of
    :class:`~tidist.transport.torchdist.TorchDistributedTransport`; exchanges run on a
    private gloo group. ``environ`` (default ``os.environ``) supplies
    ``NW_TIDIST_INIT_METHOD``, ``MASTER_ADDR`` and ``MASTER_PORT`` when the transport creates
    the default process group.
    """

    _NAME = "gloo"

    def __init__(
        self,
        rank: int | None = None,
        size: int | None = None,
        timeout: float | None = None,
        init_method: str | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(rank, size, timeout, init_method, environ)
        self._create_p2p_group("gloo")

    def _post_remote(self, sends: list[Message], recvs: list[Message]) -> object:
        dist, torch = self._dist, self._torch
        # Each entry keeps its tensor alive until the wait, alongside the work handle.
        works = []
        for m in recvs:
            if m.buffer.size:
                tensor = torch.from_numpy(m.buffer)
                work = dist.irecv(tensor, src=m.peer, group=self._p2p, tag=m.tag)
                works.append((m, tensor, work))
        for m in sends:
            if m.buffer.size:
                # torch.from_numpy warns on read-only arrays; send a private copy instead.
                buf = m.buffer if m.buffer.flags.writeable else m.buffer.copy()
                tensor = torch.from_numpy(buf)
                work = dist.isend(tensor, dst=m.peer, group=self._p2p, tag=m.tag)
                works.append((m, tensor, work))
        return works

    def _wait_remote(self, backend: object, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        for message, _tensor, work in backend:  # type: ignore[attr-defined]
            self._wait_work(work, deadline, f"message with rank {message.peer}, tag {message.tag}")


class MpiTransport(BaseTransport):
    """``host`` transport over mpi4py."""

    _NAME = "mpi"

    def __init__(self, timeout: float | None = None) -> None:
        try:
            from mpi4py import MPI
        except ImportError as exc:
            raise TransportUnavailable(
                "the MPI host transport needs mpi4py (pip install 'nw-tidist[mpi]')"
            ) from exc
        self._MPI = MPI
        world = MPI.COMM_WORLD
        super().__init__(world.Get_rank(), world.Get_size(), timeout)
        self._p2p = world.Dup()
        self._coll = world.Dup()
        tag_ub = self._p2p.Get_attr(MPI.TAG_UB)
        if tag_ub is not None and tag_ub < MAX_TAG:
            self._close()
            raise TransportUnavailable(f"MPI_TAG_UB is {tag_ub}, below the {MAX_TAG} tidist needs")

    def _post_remote(self, sends: list[Message], recvs: list[Message]) -> object:
        requests = []
        for m in recvs:
            for chunk in _chunks(m.buffer):
                requests.append(self._p2p.Irecv(chunk, source=m.peer, tag=m.tag))
        for m in sends:
            for chunk in _chunks(m.buffer):
                requests.append(self._p2p.Isend(chunk, dest=m.peer, tag=m.tag))
        return requests

    def _wait_remote(self, backend: object, timeout: float) -> None:
        self._poll(backend, time.monotonic() + timeout, "exchange")  # type: ignore[arg-type]

    def allgather_object(self, obj: Any, timeout: float | None = None) -> list[Any]:
        self._check_open()
        MPI = self._MPI
        seconds = self._timeout if timeout is None else _check_timeout(timeout)
        deadline = time.monotonic() + seconds
        payload = np.frombuffer(dumps(obj), dtype=np.uint8)
        lengths = np.zeros(self._size, dtype=np.int64)
        req = self._coll.Iallgather(np.array([payload.size], dtype=np.int64), lengths)
        self._poll([req], deadline, "collective (lengths)")
        counts = [int(n) for n in lengths]
        displs = [int(d) for d in np.concatenate(([0], np.cumsum(lengths)[:-1]))]
        gathered = np.zeros(int(lengths.sum()), dtype=np.uint8)
        req = self._coll.Iallgatherv([payload, MPI.BYTE], [gathered, (counts, displs), MPI.BYTE])
        self._poll([req], deadline, "collective (payload)")
        return [pickle.loads(gathered[d : d + n].tobytes()) for d, n in zip(displs, counts)]

    def barrier(self, timeout: float | None = None) -> None:
        self._check_open()
        seconds = self._timeout if timeout is None else _check_timeout(timeout)
        self._poll([self._coll.Ibarrier()], time.monotonic() + seconds, "barrier")

    def abort(self, errorcode: int = 1) -> NoReturn:
        _flush_std_streams()
        self._MPI.COMM_WORLD.Abort(errorcode)
        os._exit(errorcode)  # Abort does not return; this keeps the NoReturn promise regardless

    def _poll(self, requests: list[Any], deadline: float, what: str) -> None:
        """Wait for ``requests``; raise :class:`TransportTimeout` once ``deadline`` has passed.

        A sleep delays the completion by up to its own length, so it is a tenth of the time
        already waited, at most :data:`_POLL_SLEEP_MAX_S`. A short wait spins.
        """
        Testall = self._MPI.Request.Testall
        start = time.monotonic()
        while not Testall(requests):
            now = time.monotonic()
            if now >= deadline:
                raise TransportTimeout(f"rank {self._rank}: timed out on {what}")
            waited = now - start
            if waited >= _POLL_SPIN_S:
                time.sleep(min(_POLL_SLEEP_MAX_S, 0.1 * waited))

    def _close(self) -> None:
        for comm in (self._p2p, self._coll):
            try:
                comm.Free()
            except Exception:  # already freed or MPI finalized
                pass


def _chunks(buffer: np.ndarray) -> list[np.ndarray]:
    flat = buffer.reshape(-1)
    return [flat[i : i + _MPI_CHUNK_ELEMENTS] for i in range(0, flat.size, _MPI_CHUNK_ELEMENTS)]
