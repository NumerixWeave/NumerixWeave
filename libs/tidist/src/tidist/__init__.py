"""tidist: distributed-memory building blocks for Taichi solvers.

One process per rank (one rank per GPU on CUDA). The entry point is :func:`init`, which
discovers the rank from the launcher, selects a transport and returns a
:class:`DistributedContext`; :func:`serial_context` is the one-rank identity. The transports
and their contract are in :mod:`tidist.transport`; the multi-process test harness is
:mod:`tidist.testing`.

Every public name is experimental: it may change in any minor release.
"""

# Raises ImportError unless exactly one of taichi / nw-engine is installed;
# it must run before any import of Taichi.
from . import _taichi_backend

# isort: split

from . import transport
from .context import (
    TRANSPORT_ENV,
    TRANSPORT_NAMES,
    DistributedContext,
    RankEnvironment,
    init,
    rank_from_environment,
    serial_context,
)

__all__ = [
    "TRANSPORT_ENV",
    "TRANSPORT_NAMES",
    "DistributedContext",
    "RankEnvironment",
    "init",
    "rank_from_environment",
    "serial_context",
    "transport",
]
