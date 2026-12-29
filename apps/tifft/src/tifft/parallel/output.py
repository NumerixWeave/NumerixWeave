"""Sharded output of an x-slab run: every rank writes its own planes, rank 0 the index.

Layout under ``output.directory``::

    shards/step_<step:06d>/<field>.rank<r:04d>.bin   planes of one rank
    shards_index.json                                what the shards hold (rank 0)
    manifest.json                                    the run manifest, as in a serial run (rank 0)

A shard is the raw C-order content of the rank's planes. x is the first axis, so the shards of a
field, one after the other in rank order, are the bytes of the whole array. A rank reads its field
in pieces of a few planes and never holds more than one piece on the host.

``shards_index.json`` is rewritten after every dump and names a step only when every rank has
written it. It holds the grid, the x planes of each rank and, per step, the time, the dtype and
shape of each field and its average over the whole grid. :mod:`tifft.parallel.export` turns shards
into the files a serial run writes.

The index also says whose shards a directory holds. A run refuses a directory whose index belongs
to a run of another name. A run of the same name replaces the index at its first dump, or at its
end if it dumped nothing, and then removes the shards that the old one names, and no other file.

The index of a run with checkpoints has the key ``identity``. A restarted run continues the index of
the run with the same identity, dims, x planes, format and fields: the steps before the checkpoint
stay, the shards of the later ones are removed.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

import contextlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import taichi as ti
from taichi.lang.util import to_numpy_type

from tifft.Sim_managers.factories.output_factory import (
    DUMP_RECORD,
    SHARD_INDEX,
    TifftOutputManager,
    check_continues,
)

__all__ = [
    "INDEX_FILE",
    "INDEX_FORMAT",
    "SHARD_DIR",
    "SlabOutputManager",
    "field_shards",
    "previous_index",
    "read_index",
    "shard_name",
]

INDEX_FILE = SHARD_INDEX
INDEX_FORMAT = "tifft.x_slab.shards"
INDEX_VERSION = 1
SHARD_DIR = "shards"
CHUNK_BYTES = 64 * 1024 * 1024
"""Host memory of one piece of a field. A piece holds at least one x plane."""


def shard_name(step: int, field: str, rank: int) -> str:
    """Path of a shard relative to the output directory."""
    return f"{SHARD_DIR}/step_{step:06d}/{field}.rank{rank:04d}.bin"


def read_index(directory: str | Path) -> dict[str, Any]:
    """The shard index of ``directory``.

    Raises:
        ValueError: the file is not an index this version reads.
    """
    path = Path(directory) / INDEX_FILE
    try:
        index = json.loads(path.read_text())
    except ValueError as exc:
        raise ValueError(f"{path} is not a shard index: {exc}") from exc
    if not isinstance(index, dict):
        raise ValueError(f"{path} is not a shard index")
    if index.get("format") != INDEX_FORMAT or index.get("format_version") != INDEX_VERSION:
        raise ValueError(
            f"{path}: format {index.get('format')!r} version {index.get('format_version')!r}, "
            f"expected {INDEX_FORMAT!r} version {INDEX_VERSION}"
        )
    return index


def field_shards(
    directory: Path, index: dict[str, Any], step: dict[str, Any], name: str
) -> list[Path]:
    """The shards of one field of a ``step`` of ``index``, in rank order.

    Raises:
        ValueError: one is missing or has the wrong size.
    """
    field = step["fields"][name]
    plane = math.prod(field["shape"][1:]) * np.dtype(field["dtype"]).itemsize
    paths = []
    for rank, (begin, end) in enumerate(index["x_ranges"]):
        path = directory / shard_name(step["step"], name, rank)
        if not path.is_file():
            raise ValueError(f"{path} is missing")
        size, wanted = path.stat().st_size, (end - begin) * plane
        if size != wanted:
            raise ValueError(f"{path} holds {size} bytes, expected {wanted}")
        paths.append(path)
    return paths


def previous_index(directory: str | Path, name: str) -> dict[str, Any] | None:
    """The index an earlier run ``name`` left in ``directory``; ``None`` without an index.

    Raises:
        ValueError: the index belongs to another run, or cannot be read, so that its owner is
            unknown.
    """
    path = Path(directory) / INDEX_FILE
    if not path.exists():
        return None
    try:
        index = read_index(directory)
    except ValueError as exc:
        raise ValueError(f"output.directory: {exc}. Give this run another directory") from exc
    if index.get("name") != name:
        raise ValueError(
            f"output.directory: {path} belongs to the run {index.get('name')!r}. Give the run "
            f"{name!r} another directory, or move the shards and the index of that run away"
        )
    return index


@ti.kernel
def _read_scalar(values: ti.types.ndarray(), field: ti.template(), begin: ti.i32):
    for x, y, z in ti.ndrange(values.shape[0], values.shape[1], values.shape[2]):
        values[x, y, z] = field[begin + x, y, z]


@ti.kernel
def _read_tensor(values: ti.types.ndarray(), field: ti.template(), begin: ti.i32):
    for x, y, z in ti.ndrange(values.shape[0], values.shape[1], values.shape[2]):
        value = field[begin + x, y, z]
        for i, j in ti.static(ti.ndrange(3, 3)):
            values[x, y, z, i, j] = value[i, j]


def _components(field: Any) -> tuple[int, ...]:
    return (field.n, field.m) if hasattr(field, "n") else ()


class SlabOutputManager(TifftOutputManager):
    """The output manager of one rank; it keeps the schedule of the serial one.

    The constructor, ``dump`` and ``finalize`` are collectives. A failure of any rank raises on
    every rank, and the files of that dump are removed. What an earlier run of this name left stays
    until the first dump, or until ``finalize`` of a run without one, so a run that fails before
    its first dump costs nothing.

    Args:
        run: the :class:`tifft.parallel.runtime.SlabRun`.
        cfg: the ``output`` block of the config.
        grid: the whole grid (``dims`` and ``spacing``); the index of a run without a dump needs it.
        sim_name: prefix of the exported files.
        chunk_bytes: bound of the host buffer.
        identity: which run the shards are of; the index of a run without checkpoints has none.
    """

    def __init__(
        self,
        run: Any,
        cfg: Any,
        *,
        grid: Any,
        sim_name: str,
        chunk_bytes: int = CHUNK_BYTES,
        identity: dict[str, str] | None = None,
    ) -> None:
        self._run = run
        self._grid = grid
        self._chunk_bytes = int(chunk_bytes)
        self._steps: list[dict[str, Any]] = []
        self._replaced: list[Path] = []
        self._owns_directory = False
        self.largest_buffer_bytes = 0
        super().__init__(
            directory=Path(cfg.directory),
            frequency=cfg.frequency,
            time_interval=cfg.time_interval,
            mode=cfg.mode,
            format=cfg.format,
            fields=list(cfg.fields),
            sim_name=sim_name,
            identity=identity,
        )

    def __post_init__(self) -> None:
        """Create the directory on rank 0. ``_chunks`` belongs to the export."""
        self._run.checked(lambda: self.directory.mkdir(parents=True, exist_ok=True), root_only=True)

    def _take_directory(self, *, complete: bool) -> None:
        """Replace the index of an earlier run of this name and remove the shards it names.

        The new index comes first: no index ever names a shard that is gone, and from here on the
        directory is refused to runs of other names.
        """
        previous = previous_index(self.directory, self.sim_name)
        old = [] if previous is None else self._shards_of(previous, previous["steps"])
        self._write_index(complete=complete)
        self._remove(old)

    def _shards_of(self, index: dict[str, Any], steps: list[dict[str, Any]]) -> list[Path]:
        """The files of ``steps`` of ``index``, of every rank."""
        return [
            self.directory / shard_name(step["step"], field, rank)
            for step in steps
            for field in step["fields"]
            for rank in range(len(index["x_ranges"]))
        ]

    @staticmethod
    def _remove(shards: list[Path]) -> None:
        for path in shards:
            path.unlink(missing_ok=True)
        for folder in sorted({path.parent for path in shards}):
            with contextlib.suppress(OSError):  # it holds files that the index did not name
                folder.rmdir()

    def plan_resume(self, completed: int, grid: Any = None) -> None:
        """Find the dumps of the first ``completed`` steps; no file changes. Collective.

        Raises:
            RuntimeError: on every rank, when the shards are of another run or were cut in another
                way, when a kept step has other fields than ``output.fields``, when a shard of one
                is gone or has the wrong size, or when the folder holds the dumps of a serial run.
        """
        del grid  # the index takes that of the constructor
        self._run.checked(lambda: self._plan_resume(completed), root_only=True)

    def _plan_resume(self, completed: int) -> None:
        if (self.directory / DUMP_RECORD).exists():
            raise ValueError(
                f"output.directory {self.directory} holds the dumps of a serial run, which shards "
                "do not continue. Set another output.directory."
            )
        previous = previous_index(self.directory, self.sim_name)
        if previous is None:
            return
        head = self._index(complete=False)
        same = ("identity", "output_format", "dims", "x_ranges")
        check_continues(self.directory / INDEX_FILE, previous, {key: head[key] for key in same})
        kept = [step for step in previous["steps"] if step["step"] < completed]
        for step in kept:
            # The admission allows only fields that every run has, so a dump holds all it asks for.
            if set(step["fields"]) != set(self.fields):
                raise ValueError(
                    f"the dumps in {self.directory / INDEX_FILE} cannot be continued: step "
                    f"{step['step']} holds the fields {sorted(step['fields'])} and output.fields "
                    f"is {sorted(self.fields)} in this run. Set another output.directory."
                )
            for name in step["fields"]:
                try:
                    field_shards(self.directory, previous, step, name)
                except ValueError as exc:
                    raise ValueError(
                        f"the dumps cannot be continued: {exc}. Set another output.directory."
                    ) from exc
        self._steps = kept
        later = [step for step in previous["steps"] if step["step"] >= completed]
        self._replaced = self._shards_of(previous, later)

    def resume(self) -> None:
        """Take the directory with the steps :meth:`plan_resume` kept, and remove the shards of the
        later ones. Collective."""

        def take() -> None:
            self._write_index(complete=False)
            self._remove(self._replaced)

        self._run.checked(take, root_only=True)
        self._owns_directory = True

    def dump(self, step: int, fields: dict[str, Any], grid: Any = None, time: float = 0.0) -> Path:
        """Write this rank's planes of the configured ``fields``, then the index. Collective.

        ``grid`` is there for the serial signature; the index takes the grid of the constructor.
        """
        if not self._owns_directory:
            self._run.checked(lambda: self._take_directory(complete=False), root_only=True)
            self._owns_directory = True
        selected = {name: value for name, value in fields.items() if name in self.fields}
        rank = self._run.context.rank
        paths = {name: self.directory / shard_name(step, name, rank) for name in selected}

        def write() -> None:
            for name, field in selected.items():
                self._write_shard(paths[name], field)

        try:
            self._run.checked(write)
        except Exception:
            for path in paths.values():
                path.unlink(missing_ok=True)
            raise
        entry = {
            "step": int(step),
            "time": float(time),
            "fields": {name: self._describe(field) for name, field in selected.items()},
        }
        self._steps.append(entry)
        self._run.checked(lambda: self._write_index(complete=False), root_only=True)
        return self.directory / INDEX_FILE

    def _write_shard(self, path: Path, field: Any) -> None:
        planes, ny, nz = field.shape
        components = _components(field)
        dtype = np.dtype(to_numpy_type(field.dtype))
        plane_bytes = ny * nz * math.prod(components) * dtype.itemsize
        count = min(planes, max(1, self._chunk_bytes // plane_bytes))
        read = _read_tensor if components else _read_scalar
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.name}.partial")
        try:
            with open(partial, "wb") as stream:
                buffer = np.empty((count, ny, nz, *components), dtype=dtype)
                self.largest_buffer_bytes = max(self.largest_buffer_bytes, buffer.nbytes)
                for begin in range(0, planes, count):
                    piece = buffer[: min(count, planes - begin)]
                    read(piece, field, begin)
                    stream.write(memoryview(piece).cast("B"))
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)

    def _describe(self, field: Any) -> dict[str, Any]:
        """Type, shape and, for a real field, the average over the whole grid. Collective."""
        components = _components(field)
        entry: dict[str, Any] = {
            "dtype": np.dtype(to_numpy_type(field.dtype)).name,
            "shape": [*self._run.slab.dims, *components],
        }
        if field.dtype != ti.i32:
            averages = self._run.averages
            entry["average"] = (
                averages.homogenize_tensor(field).tolist()
                if components
                else averages.homogenize_scalar(field)
            )
        return entry

    def _index(self, *, complete: bool) -> dict[str, Any]:
        layout = self._run.slab.geometry.mixed_layout
        return {
            "format": INDEX_FORMAT,
            "format_version": INDEX_VERSION,
            "name": self.sim_name,
            "output_format": self.format,
            "complete": complete,
            "dims": [int(n) for n in self._grid.dims],
            "spacing": [float(h) for h in self._grid.spacing],
            "x_ranges": [list(box[0]) for box in layout.boxes],
            **({} if self.identity is None else {"identity": self.identity}),
            "steps": self._steps,
        }

    def _write_index(self, *, complete: bool) -> None:
        partial = self.directory / f".{INDEX_FILE}.partial"
        partial.write_text(json.dumps(self._index(complete=complete), indent=2))
        os.replace(partial, self.directory / INDEX_FILE)

    def finalize(self) -> None:
        """Mark the index complete. Collective. The serial files are left to the export.

        A run without a dump takes the directory here, so that the shards of an earlier run do not
        pass for its own.
        """
        finish = self._write_index if self._owns_directory else self._take_directory
        self._run.checked(lambda: finish(complete=True), root_only=True)
        self._owns_directory = True
