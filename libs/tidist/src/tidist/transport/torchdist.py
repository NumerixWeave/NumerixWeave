"""Process groups shared by the transports built on torch.distributed.

:class:`TorchDistributedTransport` joins an existing default process group or creates one
(``init_method`` argument, else ``NW_TIDIST_INIT_METHOD``, else ``env://`` with
``MASTER_ADDR``/``MASTER_PORT``, all read from the ``environ`` it is given), then creates
private groups of its own so that neither its exchanges nor its collectives can interleave
with the application's traffic:

* a gloo group for the collectives (``allgather_object``, ``allgather_array``, ``barrier``),
  which always move host bytes;
* a point-to-point group, created by the subclass with :meth:`_create_p2p_group` in the
  backend its buffers need (gloo for NumPy buffers, NCCL for CUDA tensors).

Subclasses implement ``_post_remote`` and ``_wait_remote``.
"""

from __future__ import annotations

import os
import pickle
import time
from collections.abc import Mapping
from datetime import timedelta
from typing import Any

import numpy as np

from .base import (
    BaseTransport,
    TransportError,
    TransportTimeout,
    TransportUnavailable,
    _check_timeout,
    default_timeout,
    dumps,
)

INIT_METHOD_ENV = "NW_TIDIST_INIT_METHOD"
"""torch.distributed rendezvous URL (``env://``, ``file://``, ``tcp://``)."""

INLINE_BYTES = 1024
"""A pickled object up to this size travels in one gloo gather, a larger one in two. The
reductions of a solver iteration, one or a few floats, stay far below it."""

_LENGTH_BYTES = 8

__all__ = ["INIT_METHOD_ENV", "INLINE_BYTES", "TorchDistributedTransport"]


def _env_rendezvous(env: Mapping[str, str]) -> str:
    """The init method for an ``env://`` rendezvous described by ``env``.

    torch's ``env://`` handler reads ``os.environ``. When ``env`` agrees with it on
    ``MASTER_ADDR`` and ``MASTER_PORT``, ``env://`` is kept, so torchrun's agent store still
    applies. Otherwise the equivalent ``tcp://`` URL is returned, which carries the values
    explicitly.
    """
    keys = ("MASTER_ADDR", "MASTER_PORT")
    if all(os.environ.get(k) == env[k] for k in keys):
        return "env://"
    addr = env["MASTER_ADDR"]
    if ":" in addr and not addr.startswith("["):  # IPv6 literal
        addr = f"[{addr}]"
    return f"tcp://{addr}:{env['MASTER_PORT']}"


class TorchDistributedTransport(BaseTransport):
    """Process-group setup, host collectives and teardown over torch.distributed.

    Teardown order matters. A gloo worker thread keeps a finished collective for a moment
    after ``wait()`` returns, and releases it, and with it the collective's tensors, while
    holding the group's work mutex. If those tensors are Python-owned, freeing them needs the
    GIL. The C++ group, when destroyed, takes the same mutex to stop its workers, and the main
    thread holds the GIL while it does. So a worker must never free a Python-owned tensor:
    every tensor given to a gloo collective stays referenced here (:meth:`_keep`) until gloo has
    released it, which on a busy host can be several collectives later. :meth:`close` first drops
    its last references to the groups (which joins the workers) and only then the tensors.
    Freeing them first, or freeing the groups later with the transport object, can deadlock the
    process at exit.

    ``environ`` (default ``os.environ``) supplies ``NW_TIDIST_INIT_METHOD``, ``MASTER_ADDR``
    and ``MASTER_PORT`` when the transport creates the default process group.
    """

    _NAME = "torch"
    _INSTALL_HINT = "pip install 'nw-tidist[torch]'"

    def __init__(
        self,
        rank: int | None = None,
        size: int | None = None,
        timeout: float | None = None,
        init_method: str | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        try:
            import torch
            import torch.distributed as dist
        except ImportError as exc:
            raise TransportUnavailable(
                f"the {self._NAME} transport needs torch ({self._INSTALL_HINT})"
            ) from exc
        if not dist.is_available() or not dist.is_gloo_available():
            raise TransportUnavailable("this torch build has no gloo backend")
        self._torch = torch
        self._dist = dist
        self._p2p: Any = None
        self._coll: Any = None
        self._collective_tensors: list[Any] = []
        env = os.environ if environ is None else environ
        self._owns_world = not dist.is_initialized()
        seconds = default_timeout() if timeout is None else _check_timeout(timeout)
        if self._owns_world:
            if rank is None or size is None:
                raise ValueError(
                    "rank and size are required to create the torch.distributed process group"
                )
            method = init_method or env.get(INIT_METHOD_ENV) or "env://"
            if method == "env://":
                missing = [v for v in ("MASTER_ADDR", "MASTER_PORT") if not env.get(v)]
                if missing:
                    raise TransportUnavailable(
                        f"{self._NAME} rendezvous over env:// needs {' and '.join(missing)}; "
                        f"set them, or set {INIT_METHOD_ENV} (for example "
                        "file:///shared/dir/rendezvous)"
                    )
                method = _env_rendezvous(env)
            dist.init_process_group(
                "gloo",
                init_method=method,
                rank=rank,
                world_size=size,
                timeout=timedelta(seconds=seconds),
            )
        world_rank, world_size = dist.get_rank(), dist.get_world_size()
        for label, given, actual in (("rank", rank, world_rank), ("size", size, world_size)):
            if given is not None and given != actual:
                raise TransportError(
                    f"torch.distributed {label} is {actual} but {given} was requested"
                )
        super().__init__(world_rank, world_size, seconds)
        self._coll = dist.new_group(backend="gloo", timeout=timedelta(seconds=self._timeout))

    def _create_p2p_group(self, backend: str) -> None:
        """Create the private point-to-point group (collective: every rank, same order)."""
        self._p2p = self._dist.new_group(backend=backend, timeout=timedelta(seconds=self._timeout))

    # -- collectives --------------------------------------------------------------------------

    def allgather_object(self, obj: Any, timeout: float | None = None) -> list[Any]:
        self._check_open()
        seconds = self._timeout if timeout is None else _check_timeout(timeout)
        deadline = time.monotonic() + seconds
        payload = np.frombuffer(dumps(obj), dtype=np.uint8)
        # The length and the first bytes travel together, so a small object needs one gather.
        # Every rank sees all lengths, so all of them agree on whether a second one follows.
        first = np.zeros(_LENGTH_BYTES + INLINE_BYTES, dtype=np.uint8)
        first[:_LENGTH_BYTES] = np.frombuffer(np.int64(payload.size).tobytes(), dtype=np.uint8)
        inline = payload[:INLINE_BYTES]
        first[_LENGTH_BYTES : _LENGTH_BYTES + inline.size] = inline
        blocks = self._gather_bytes(first, deadline, "collective (lengths)")
        counts = [int(np.frombuffer(b[:_LENGTH_BYTES], dtype=np.int64)[0]) for b in blocks]
        width = max(counts)
        if width <= INLINE_BYTES:
            blocks = [b[_LENGTH_BYTES:] for b in blocks]
        else:
            padded = np.zeros(width, dtype=np.uint8)
            padded[: payload.size] = payload
            blocks = self._gather_bytes(padded, deadline, "collective (payload)")
        return [pickle.loads(b[:n]) for b, n in zip(blocks, counts)]

    def _gather_bytes(self, block: np.ndarray, deadline: float, what: str) -> list[bytes]:
        """One gloo gather of ``block``, which has the same size on every rank."""
        dist, torch = self._dist, self._torch
        mine = torch.zeros(block.size, dtype=torch.uint8)
        mine[:] = torch.from_numpy(block)
        gathered = [torch.zeros(block.size, dtype=torch.uint8) for _ in range(self._size)]
        self._keep(mine, *gathered)
        work = dist.all_gather(gathered, mine, group=self._coll, async_op=True)
        self._wait_work(work, deadline, what)
        return [g.numpy().tobytes() for g in gathered]

    def _keep(self, *tensors: Any) -> None:
        """Reference the tensors of a gloo collective until gloo has released them.

        See the class docstring on teardown. A tensor that only Python still uses has the use
        count 1; those are dropped here, so the list stays as short as gloo's backlog.
        """
        self._collective_tensors = [t for t in self._collective_tensors if t._use_count() > 1]
        self._collective_tensors.extend(tensors)

    def barrier(self, timeout: float | None = None) -> None:
        self.allgather_object(None, timeout)

    def _wait_work(self, work: Any, deadline: float, what: str) -> None:
        """Block on a gloo work handle until ``deadline`` (``time.monotonic``)."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TransportTimeout(f"rank {self._rank}: timed out on {what}")
        try:
            work.wait(timedelta(seconds=remaining))
        except RuntimeError as exc:
            if time.monotonic() >= deadline or "timed out" in str(exc).lower():
                raise TransportTimeout(f"rank {self._rank}: timed out on {what}: {exc}") from exc
            raise TransportError(f"rank {self._rank}: {what} failed: {exc}") from exc

    # -- teardown -----------------------------------------------------------------------------

    def _close(self) -> None:
        # This order avoids the deadlock described in the class docstring:
        # 1. unregister the groups from torch.distributed;
        # 2. drop this object's references, the last ones, so each C++ group is destroyed here
        #    and joins its worker threads while the collective tensors are still referenced;
        # 3. only then release the tensors.
        # Every step tolerates having run before, or a group the application already destroyed.
        dist = self._dist
        if dist.is_initialized():
            for name in ("_p2p", "_coll"):
                if getattr(self, name) is not None:
                    self._destroy_group(getattr(self, name))
            if self._owns_world:
                self._destroy_group(None)
        self._p2p = None
        self._coll = None
        self._collective_tensors = []

    def _destroy_group(self, group: Any) -> None:
        """Unregister ``group`` (``None``: the default group); a missing group is ignored.

        A helper rather than a loop over the groups, so that no local variable keeps a group
        alive past the point where :meth:`_close` drops its references.
        """
        try:
            self._dist.destroy_process_group(group)
        except Exception:  # an already torn-down group must not hide the real error
            pass
