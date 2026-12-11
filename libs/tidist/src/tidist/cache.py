"""Give each rank its own Taichi offline-cache directory.

Ranks that share an offline-cache directory contend for Taichi's file locks, and one rank's
LRU eviction can drop kernels another rank is about to load. Each rank therefore appends
``rank<local_rank>`` to the directory it would otherwise use: ``TI_OFFLINE_CACHE_FILE_PATH``
when set (the cluster job kit sets it to ``<cache root>/<slot>/<arch>``), else Taichi's
default. The result goes back into ``TI_OFFLINE_CACHE_FILE_PATH``, which ``ti.init`` reads, so
:func:`set_rank_cache_path` must run before ``ti.init``; afterwards it has no effect. An
explicit ``ti.init(offline_cache_file_path=...)`` argument still overrides the environment.

The local rank, not the global rank, keys the directory: ranks on different nodes write to
different filesystems or, on a shared filesystem, to slots the job kit already separates.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, MutableMapping
from pathlib import Path

from .device import local_rank_from_environment

__all__ = ["CACHE_PATH_VARIABLE", "default_cache_path", "rank_cache_path", "set_rank_cache_path"]

CACHE_PATH_VARIABLE = "TI_OFFLINE_CACHE_FILE_PATH"


def default_cache_path(environ: Mapping[str, str] | None = None) -> str:
    """Taichi 1.7.4's offline-cache directory when ``TI_OFFLINE_CACHE_FILE_PATH`` is unset.

    This mirrors Taichi's own rule without importing it: ``C:/taichi_cache/ticache`` on
    Windows, else ``$XDG_CACHE_HOME/taichi/ticache`` with ``XDG_CACHE_HOME`` defaulting to
    ``$HOME/.cache``.
    """
    environ = os.environ if environ is None else environ
    if sys.platform.startswith("win"):
        return "C:/taichi_cache/ticache"
    cache_home = environ.get("XDG_CACHE_HOME") or os.path.join(
        environ.get("HOME") or os.path.expanduser("~"), ".cache"
    )
    return os.path.join(cache_home, "taichi", "ticache")


def rank_cache_path(local_rank: int, environ: Mapping[str, str] | None = None) -> str:
    """The cache directory of ``local_rank``: the current base with a ``rank<k>`` suffix.

    The base is ``TI_OFFLINE_CACHE_FILE_PATH`` when set and non-empty, else
    :func:`default_cache_path`. A base whose last component already is ``rank<k>`` for this
    rank is returned unchanged, so applying the suffix twice is harmless.
    """
    if local_rank < 0:
        raise ValueError(f"local rank must be non-negative, got {local_rank}")
    environ = os.environ if environ is None else environ
    base = environ.get(CACHE_PATH_VARIABLE) or default_cache_path(environ)
    suffix = f"rank{local_rank}"
    if Path(base).name == suffix:
        return base
    return os.path.join(base, suffix)


def set_rank_cache_path(
    local_rank: int | None = None,
    environ: MutableMapping[str, str] | None = None,
) -> str | None:
    """Point ``TI_OFFLINE_CACHE_FILE_PATH`` at this rank's directory and return it.

    The local rank defaults to the one the launcher exported
    (:func:`tidist.device.local_rank_from_environment`). With no local rank known, as in a
    plain single-process run, the environment is left unchanged and ``None`` is returned.
    The directory is not created; Taichi creates it on first write.
    """
    environ = os.environ if environ is None else environ
    if local_rank is None:
        local_rank, _ = local_rank_from_environment(environ)
        if local_rank is None:
            return None
    path = rank_cache_path(local_rank, environ)
    environ[CACHE_PATH_VARIABLE] = path
    return path
