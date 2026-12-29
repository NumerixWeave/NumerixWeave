"""Sharded output of a decomposed run: per-rank directories, partition shards, run records.

Every rank writes its field output with the usual output manager into its own directory,
``output.directory / rank<k:04d>`` (:func:`tifem.parallel.local_mesh.local_config` points the
rank's config there), in local node and element order. Next to it, the rank's partition shard
maps that order to the global mesh. Rank 0 alone writes the index and the run record, and only
after a collective success check, so the index never names a shard some rank failed to write.

Directory layout under ``output.directory``::

    rank<k>/partition.npz          partition shard of rank k
    rank<k>/...                    rank k's field output (vtu or npz), run as usual
    shards_index.json              the shard index (rank 0)
    parallel.json                  run record (rank 0)
    parallel_rank<k>.json          rank record (every rank)
    run_metadata.json              experimental options, as in a serial run (rank 0 only)

``run_metadata.json`` sits at the top, never in a rank directory. A rank's config points
``output.directory`` at ``rank<k>/``, so the manager's own per-directory write
(``UnifiedSimManager._record_experimental_options``) must be skipped when
:func:`manager_writes_run_metadata` is false; the distributed setup calls
:func:`write_run_metadata` with the global config instead.

Partition shard (``.npz``, no pickled objects): ``global_node_ids`` (int64, ascending: local
node row ``i`` is global node ``global_node_ids[i]``), ``global_element_ids`` (int64, local
element row order), ``owned_nodes`` (bool, the nodes this rank owns; every global node of an
element is owned by exactly one rank), ``rank`` and ``size``. Taking the owned rows of every
rank and placing them at their global IDs rebuilds a global nodal field; element fields are
placed by ``global_element_ids`` alone, since each element is on one rank.

Shard index (JSON, ``format`` :data:`INDEX_FORMAT`, ``format_version`` :data:`FORMAT_VERSION`):
``decomposition``, ``axis`` (null for ``recursive_bisection``), ``size``, ``global_nodes``
(nodes touched by an element), ``global_elements``, ``output_format``, and ``ranks``: per rank
in rank order its ``directory``, ``partition`` file (relative to ``output.directory``),
``nodes``, ``owned_nodes`` and ``elements``. The format is the same for every decomposition.

Run records (JSON): ``parallel.json`` (decomposition, axis, rank count, global counts, the
element and owned-node count of every rank, transport, debug settings) and
``parallel_rank<k>.json`` (rank, local rank, host, transport, local, owned and ghost node
counts, element count, the rows exchanged with each peer, debug settings, and any extra
entries the caller adds, such as the device record or the start-guard bytes). They are kept
out of ``run_metadata.json``, whose schema a distributed run does not change.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tifem.parallel.local_mesh import LocalMesh, atomic_write, rank_directory

SHARD_FILE = "partition.npz"
INDEX_FILE = "shards_index.json"
RUN_RECORD = "parallel.json"
RUN_METADATA_FILE = "run_metadata.json"
INDEX_FORMAT = "tifem.centroid_slab.shards"
FORMAT_VERSION = 1
AXIS_NAMES = ("x", "y", "z")


def rank_record_name(rank: int) -> str:
    """File name of rank ``rank``'s run record."""
    return f"parallel_rank{int(rank):04d}.json"


def is_root(ctx: Any) -> bool:
    """Whether this rank writes the run-level files (``run_metadata.json``, index, record)."""
    return int(getattr(ctx, "rank", 0)) == 0


def _write_json(path: Path, record: Mapping[str, Any]) -> Path:
    text = json.dumps(record, indent=2)
    return atomic_write(path, lambda stream: stream.write(text.encode()))


def write_partition_shard(directory: Path | str, local: LocalMesh) -> dict[str, Any]:
    """Write ``rank<k>/partition.npz`` for ``local`` and return its index entry."""
    root = Path(directory)
    path = rank_directory(root, local.rank) / SHARD_FILE
    arrays = {
        "global_node_ids": np.asarray(local.node_ids, dtype=np.int64),
        "global_element_ids": np.asarray(local.element_ids, dtype=np.int64),
        "owned_nodes": np.asarray(local.owned_mask, dtype=bool),
        "rank": np.int64(local.rank),
        "size": np.int64(local.size),
    }
    atomic_write(path, lambda stream: np.savez(stream, **arrays))
    return {
        "rank": int(local.rank),
        "directory": path.parent.relative_to(root).as_posix(),
        "partition": path.relative_to(root).as_posix(),
        "nodes": len(local.node_ids),
        "owned_nodes": int(np.count_nonzero(local.owned_mask)),
        "elements": len(local.element_ids),
    }


def read_partition_shard(path: Path | str) -> dict[str, np.ndarray]:
    """The arrays of a partition shard, as written by :func:`write_partition_shard`."""
    with np.load(Path(path), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def write_shard_index(
    directory: Path | str,
    entries: Sequence[Mapping[str, Any]],
    *,
    axis: int | None,
    global_elements: int,
    output_format: str,
    decomposition: str = "centroid_slab",
) -> Path:
    """Write ``shards_index.json`` from every rank's shard entry, in rank order (rank 0).

    Raises:
        ValueError: the entries are not ranks ``0..R-1`` in order, or their element counts
            do not add up to ``global_elements``.
    """
    ranks = [int(entry["rank"]) for entry in entries]
    if ranks != list(range(len(entries))):
        raise ValueError(f"expected shard entries for ranks 0..{len(entries) - 1}, got {ranks}")
    elements = sum(int(entry["elements"]) for entry in entries)
    if elements != int(global_elements):
        raise ValueError(f"the shards hold {elements} elements, the global mesh {global_elements}")
    index = {
        "format": INDEX_FORMAT,
        "format_version": FORMAT_VERSION,
        "decomposition": decomposition,
        "axis": None if axis is None else AXIS_NAMES[int(axis)],
        "size": len(entries),
        "global_nodes": sum(int(entry["owned_nodes"]) for entry in entries),
        "global_elements": int(global_elements),
        "output_format": str(output_format),
        "ranks": [dict(entry) for entry in entries],
    }
    return _write_json(Path(directory) / INDEX_FILE, index)


def _agree(ctx: Any, outcome: tuple[str | None, Any]) -> list[Any]:
    """Allgather ``(error, value)``; raise the lowest failing rank's error on every rank."""
    gathered = ctx.transport.allgather_object(outcome)
    for rank, (error, _value) in enumerate(gathered):
        if error is not None:
            raise RuntimeError(f"rank {rank}: {error}")
    return [value for _error, value in gathered]


def publish_partition_output(
    ctx: Any,
    directory: Path | str,
    local: LocalMesh,
    *,
    axis: int | None,
    global_elements: int,
    output_format: str,
    decomposition: str = "centroid_slab",
) -> list[dict[str, Any]]:
    """Collectively write every rank's partition shard, then the index on rank 0.

    Each rank writes its shard; one allgather checks every rank's outcome, and on a failure
    every rank removes its own shard and raises the same ``RuntimeError``. Rank 0 then writes
    the index, and a second allgather raises a failure there on every rank. Returns every
    rank's shard entry in rank order.
    """
    root = Path(directory)
    try:
        outcome: tuple[str | None, Any] = (None, write_partition_shard(root, local))
    except Exception as exc:  # reported to every rank by _agree
        outcome = (f"{type(exc).__name__}: {exc}", None)
    try:
        entries = _agree(ctx, outcome)
    except RuntimeError:
        (rank_directory(root, local.rank) / SHARD_FILE).unlink(missing_ok=True)
        raise
    outcome = (None, None)
    if is_root(ctx):
        try:
            write_shard_index(
                root,
                entries,
                axis=axis,
                global_elements=global_elements,
                output_format=output_format,
                decomposition=decomposition,
            )
        except Exception as exc:  # reported to every rank by _agree
            outcome = (f"{type(exc).__name__}: {exc}", None)
    _agree(ctx, outcome)
    return entries


def write_rank_record(
    directory: Path | str,
    ctx: Any,
    local: LocalMesh,
    *,
    check_ghosts: int,
    debug: bool,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``parallel_rank<k>.json`` with this rank's run facts.

    ``extra`` entries (for example ``device``, ``exchange_schedules``, ``timings`` or
    ``start_guard_bytes``) are added as given; they must be JSON-serialisable.
    """
    owned = local.owned_mask
    record: dict[str, Any] = {
        "rank": int(ctx.rank),
        "size": int(ctx.size),
        "local_rank": int(getattr(ctx, "local_rank", 0)),
        "hostname": socket.gethostname(),
        "transport": ctx.transport_name,
        "reductions": getattr(ctx, "reduction_route", "host"),
        "nodes": len(local.node_ids),
        "owned_nodes": int(np.count_nonzero(owned)),
        "ghost_nodes": int(np.count_nonzero(~owned)),
        "elements": len(local.element_ids),
        "rows_sent_to_ghosts": {str(p): len(r) for p, r in local.owned_rows_by_peer.items()},
        "ghost_rows_by_owner": {str(p): len(r) for p, r in local.ghost_rows_by_owner.items()},
        "check_ghosts": int(check_ghosts),
        "debug": bool(debug),
    }
    record.update(extra or {})
    return _write_json(Path(directory) / rank_record_name(ctx.rank), record)


def write_run_record(
    directory: Path | str,
    ctx: Any,
    entries: Sequence[Mapping[str, Any]],
    *,
    axis: int | None,
    global_elements: int,
    check_ghosts: int,
    debug: bool,
    decomposition: str = "centroid_slab",
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``parallel.json`` with the run-level facts (rank 0).

    ``entries`` are the shard entries :func:`publish_partition_output` returns.
    """
    record: dict[str, Any] = {
        "decomposition": decomposition,
        "axis": None if axis is None else AXIS_NAMES[int(axis)],
        "size": int(ctx.size),
        "global_nodes": sum(int(entry["owned_nodes"]) for entry in entries),
        "global_elements": int(global_elements),
        "elements_per_rank": [int(entry["elements"]) for entry in entries],
        "owned_nodes_per_rank": [int(entry["owned_nodes"]) for entry in entries],
        "transport": ctx.transport_name,
        "reductions": getattr(ctx, "reduction_route", "host"),
        "check_ghosts": int(check_ghosts),
        "debug": bool(debug),
    }
    record.update(extra or {})
    return _write_json(Path(directory) / RUN_RECORD, record)


def manager_writes_run_metadata(config: Any) -> bool:
    """Whether the manager should write ``run_metadata.json`` into ``output.directory`` itself.

    False under a decomposition: every rank's config points ``output.directory`` at its own
    ``rank<k>/``, so the manager's write would leave one file per rank directory and none at
    the top. :func:`write_run_metadata` writes the run's one file there instead.
    """
    parallel = getattr(config, "parallel", None)
    return getattr(parallel, "decomposition", "none") == "none"


def _law_records(config: Any) -> list[dict[str, Any]]:
    from tifem.Sim_managers.config.predicates import is_user_law_card

    cards = [card for card in getattr(config, "materials", None) or () if is_user_law_card(card)]
    if not cards:
        return []
    from tifem.Sim_managers.config.schema import _resolve_user_law
    from tifem.Sim_managers.factories.material_factory import user_law_record

    resolved = [(card.id, _resolve_user_law(card)) for card in cards]
    return [user_law_record(id_, law) for id_, law in resolved if law is not None]


def write_run_metadata(directory: Path | str, ctx: Any, config: Any) -> Path | None:
    """Write ``run_metadata.json`` under the run's top output directory (rank 0); else ``None``.

    ``directory`` is the global ``output.directory`` and ``config`` the global config, before
    :func:`tifem.parallel.local_mesh.local_config`, so the list does not depend on which
    conditions a piece dropped. The keys are those of a serial run (``app``, ``config_name``,
    ``experimental_options``); a decomposed config always lists ``parallel.decomposition``.
    ``laws`` lists the law of each Law card, resolved from the card, as the manager does.
    The caller warns about the options once, as the manager does; this only writes.
    """
    if not is_root(ctx):
        return None
    from nw_capabilities.experimental import experimental_options_in_use

    metadata = {
        "app": "tifem",
        "config_name": config.name,
        "experimental_options": list(experimental_options_in_use(config)),
    }
    if getattr(config, "allow_pfczm_nonconvex_onset", False):
        metadata["allow_pfczm_nonconvex_onset"] = True
    laws = _law_records(config)
    if laws:
        metadata["laws"] = laws
    return _write_json(Path(directory) / RUN_METADATA_FILE, metadata)


__all__ = [
    "AXIS_NAMES",
    "FORMAT_VERSION",
    "INDEX_FILE",
    "INDEX_FORMAT",
    "RUN_METADATA_FILE",
    "RUN_RECORD",
    "SHARD_FILE",
    "is_root",
    "manager_writes_run_metadata",
    "publish_partition_output",
    "rank_record_name",
    "read_partition_shard",
    "write_partition_shard",
    "write_rank_record",
    "write_run_metadata",
    "write_run_record",
    "write_shard_index",
]
