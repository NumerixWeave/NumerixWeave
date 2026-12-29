"""Build a :class:`TifftOutputManager` from :class:`OutputConfig` (entry: :class:`OutputFactory`).

The output directory is created but never cleared. ``format='vti'`` stages raw ``.bin``
chunks per step and converts to ``.vti`` + ``.pvd`` in :meth:`TifftOutputManager.finalize`;
``'npz'`` writes synchronously; ``'fastdump'`` enqueues per-field binaries on an async
writer. ``'vtu'`` is rejected (FFT runs have no FEM connectivity).

A run with checkpoints records its dumps in ``dumps_manifest.json``: the step, the time and the file
of each, and the ``identity`` of the run. A restarted run continues that list and refuses the
folder of another run.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tidist.files import atomic_write_text
from tifft.Sim_managers.config.schema import OutputConfig
from tiprpo.post import (
    ManifestEntry,
    NPZWriter,
    VoxelFieldDumper,
    VoxelManifest,
    VTIAssembler,
)

if TYPE_CHECKING:
    from tifft.Sim_managers.factories.grid_factory import GridMetadata

DUMP_RECORD = "dumps_manifest.json"
DUMPS_FORMAT = "tifft.fields"
DUMPS_VERSION = 1
SHARD_INDEX = "shards_index.json"
"""What an x-slab run writes in place of the record (:mod:`tifft.parallel.output`)."""


def check_continues(path: Path, found: dict[str, Any], expected: dict[str, Any]) -> None:
    """Refuse to add to the dumps that ``path`` records as ``found`` unless they have the
    ``expected`` values, among them the ``identity`` of the run.

    Raises:
        ValueError: one of them differs; the message names it.
    """
    theirs, mine = found.get("identity"), expected["identity"]
    if theirs is None:
        raise ValueError(
            f"{path} does not say which run its dumps are of, so a restart cannot continue them. "
            "Set another output.directory."
        )
    if theirs != mine:
        keys = [key for key in sorted({*theirs, *mine}) if theirs.get(key) != mine.get(key)]
        raise ValueError(
            f"{path} is of another run: {', '.join(keys)} not the same there as in this run. "
            "Set another output.directory."
        )
    for key, value in expected.items():
        if found.get(key) != value:
            raise ValueError(
                f"the dumps in {path} cannot be continued: {key} is {found.get(key)!r} there and "
                f"{value!r} in this run. Set another output.directory."
            )


@dataclass
class TifftOutputManager:
    """Voxel output manager: dump cadence plus the configured writer.

    ``identity`` says which run the dumps are of (:func:`tifft.Sim_managers.restart.run_identity`);
    without it they are not recorded in :data:`DUMP_RECORD`.
    """

    directory: Path
    frequency: int
    time_interval: float | None
    mode: str
    format: str
    fields: list[str]
    sim_name: str = "sim"
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    identity: dict[str, str] | None = None
    _chunk_root: Path | None = field(default=None, init=False, repr=False)
    _manifest_entries: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    _grid_for_assembler: Any = field(default=None, init=False, repr=False)
    _fastdump: VoxelFieldDumper | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.format == "vti":
            self._chunk_root = self.directory / "_chunks"
            self._chunk_root.mkdir(parents=True, exist_ok=True)
        elif self.format == "fastdump":
            # 6-digit step dirs to match the vti names (sim_t000123.vti), not the lib default.
            self._fastdump = VoxelFieldDumper(self.directory, step_dir_fmt="t{step:06d}")

    def should_dump(self, step: int, time: float | None = None) -> bool:
        """Return True when the current step/time crosses a dump boundary."""
        if self.mode == "step_count":
            return self.frequency > 0 and (step % self.frequency == 0)
        if self.mode == "time_interval":
            if time is None or self.time_interval is None:
                return False
            # Approximate alignment; strategies needing exact boundaries compute their own.
            quotient = time / self.time_interval
            return abs(quotient - round(quotient)) < 1e-9
        return False

    def plan_resume(self, completed: int, grid: GridMetadata) -> None:
        """Find the dumps of the first ``completed`` steps in ``directory``; no file changes.

        The record names them, whatever the schedule of this run is. A folder without any dump is
        a new one.

        Raises:
            ValueError: the dumps are of another run, have another format, are not recorded, or a
                recorded file is gone or, for a staged VTI step, has the wrong size.
        """
        record = self.directory / DUMP_RECORD
        if not record.is_file():
            dumps = [p.name for p in self.directory.iterdir() if self._is_dump(p)]
            if dumps:
                raise ValueError(
                    f"output.directory {self.directory} holds {sorted(dumps)[0]} but no "
                    f"{DUMP_RECORD}, so a restart cannot tell which run it is of. Set another "
                    "output.directory."
                )
            return
        found = json.loads(record.read_text(encoding="utf-8"))
        check_continues(record, found, self._record_head())
        entries = [entry for entry in found["steps"] if entry["step"] < completed]
        for entry in entries:
            for file, size in self._files_of(entry):
                if not file.is_file():
                    problem = f"{file} is missing"
                elif size is not None and file.stat().st_size != size:
                    problem = f"{file} holds {file.stat().st_size} bytes, expected {size}"
                else:
                    continue
                raise ValueError(
                    f"{record} names step {entry['step']}, but {problem}. Set another "
                    "output.directory."
                )
        self._manifest_entries = entries
        self._grid_for_assembler = grid

    def _files_of(self, entry: dict[str, Any]) -> Iterator[tuple[Path, int | None]]:
        """The files of a recorded dump that a restarted run needs, each with its size where that is
        known. The caller checks one before it takes the next."""
        if self._chunk_root is None:
            yield self.directory / entry["file"], None
            return
        # The .vti files are written again from the staged step, whose fields its meta.json names.
        meta = self._chunk_root / f"step_{entry['step']:06d}" / "meta.json"
        yield meta, None
        try:
            fields = json.loads(meta.read_text())["fields"]
        except ValueError as exc:
            raise ValueError(f"{meta} is damaged: {exc}. Set another output.directory.") from exc
        for name, field_meta in fields.items():
            size = math.prod(field_meta["shape"]) * np.dtype(field_meta["dtype"]).itemsize
            yield meta.with_name(f"{name}.bin"), size

    def _is_dump(self, path: Path) -> bool:
        if path.name == "_chunks":  # empty in a folder that this run has just made
            return any(path.iterdir())
        return path.name == SHARD_INDEX or path.name.startswith(f"{self.sim_name}_t")

    def resume(self) -> None:
        """Continue the dumps :meth:`plan_resume` found: the record and the final ``.pvd`` list
        them together with the new ones. The file of a later step stays until that step is written
        again."""
        self._write_record()

    def _record_head(self) -> dict[str, Any]:
        return {
            "format": DUMPS_FORMAT,
            "format_version": DUMPS_VERSION,
            "sim_name": self.sim_name,
            "output_format": self.format,
            "identity": self.identity,
        }

    def _write_record(self) -> None:
        if self.identity is not None:
            record = {**self._record_head(), "steps": self._manifest_entries}
            atomic_write_text(self.directory / DUMP_RECORD, json.dumps(record, indent=2))

    def _add_entry(self, step: int, time: float) -> None:
        file = f"{self.sim_name}_t{step:06d}.{self.format}"
        self._manifest_entries.append({"step": int(step), "time": float(time), "file": file})
        self._write_record()

    def dump(
        self,
        step: int,
        fields: dict[str, Any],
        grid: GridMetadata | None = None,
        time: float = 0.0,
    ) -> Path:
        """Serialise the selected ``fields`` for ``step`` via the configured writer.

        Args:
            fields: ``{name: ndarray-or-taichi-field}`` snapshot; filtered to the configured names.
            grid: Required for ``format='vti'``.
            time: Recorded in ``meta.json`` and the manifest (``.pvd`` timestep).
        """
        selected = {k: v for k, v in fields.items() if k in self.fields}

        if self.format == "vti":
            if grid is None:
                raise ValueError("format='vti' requires a GridMetadata argument.")
            return self._stage_vti_chunk(step, time, selected, grid)
        if self.format == "npz":
            path = self.directory / f"{self.sim_name}_t{step:06d}"
            written = NPZWriter.write(path=path, fields=selected)
            if self.identity is not None:  # only the record needs the entry
                self._add_entry(step, time)
            return written
        if self.format == "fastdump":
            assert self._fastdump is not None
            return self._fastdump.write_step(step, selected, time=time)
        raise ValueError(
            f"OutputFactory does not handle format={self.format!r}; "
            f"expected 'vti', 'npz' or 'fastdump' (the 'vtu' branch is "
            f"FEM-side only)."
        )

    def _stage_vti_chunk(
        self,
        step: int,
        time: float,
        selected: dict[str, Any],
        grid: GridMetadata,
    ) -> Path:
        """Write one step's raw chunks to ``_chunks/step_<step:06d>/`` (no VTK work here).

        Layout: ``<field>.bin`` (raw array) plus ``meta.json`` with ``{step, time, fields: {name:
        {shape, dtype}}}``; the manifest entry names ``<sim_name>_t<step:06d>.vti``.
        """
        assert self._chunk_root is not None
        step_dir = self._chunk_root / f"step_{step:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)

        meta: dict[str, Any] = {
            "step": int(step),
            "time": float(time),
            "fields": {},
        }
        for name, raw in selected.items():
            arr = raw.to_numpy() if hasattr(raw, "to_numpy") else np.asarray(raw)
            arr = np.ascontiguousarray(arr)
            (step_dir / f"{name}.bin").write_bytes(arr.tobytes())
            meta["fields"][name] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }
        (step_dir / "meta.json").write_text(json.dumps(meta))

        self._add_entry(step, time)
        # Latest grid wins; spacing/dims do not change mid-run for FFT runs.
        self._grid_for_assembler = grid

        return step_dir / "meta.json"

    def finalize(self) -> Path | None:
        """Flush output: assemble ``.vti`` + ``.pvd`` for ``'vti'``, drain the writer for
        ``'fastdump'``.

        The ``_chunks`` subtree is left in place. Returns the ``.pvd`` path for ``'vti'``, else
        ``None``.
        """
        if self.format == "fastdump":
            if self._fastdump is not None:
                self._fastdump.close()
            return None
        if self.format != "vti":
            return None
        if not self._manifest_entries:
            return None
        assert self._chunk_root is not None
        if self._grid_for_assembler is None:
            raise RuntimeError(
                "TifftOutputManager.finalize: format='vti' but no GridMetadata "
                "was captured during dump(). Did the strategy emit any steps?"
            )

        manifest = VoxelManifest(
            entries=[
                ManifestEntry(
                    step=e["step"],
                    time=e["time"],
                    file=Path(e["file"]),
                    format="vti",
                )
                for e in self._manifest_entries
            ]
        )
        assembler = VTIAssembler(
            manifest=manifest,
            chunk_dir=self._chunk_root,
            out_dir=self.directory,
            origin=self.origin,
            spacing=self._grid_for_assembler.spacing,
            dims=self._grid_for_assembler.dims,
        )
        return assembler.assemble(pvd_name=f"{self.sim_name}.pvd")


class OutputFactory:
    """Build a :class:`TifftOutputManager` from a typed :class:`OutputConfig`."""

    @staticmethod
    def build(
        cfg: OutputConfig, sim_name: str = "sim", *, identity: dict[str, str] | None = None
    ) -> TifftOutputManager:
        directory = Path(cfg.directory)
        # Create but never clear the directory; existing files are preserved.
        directory.mkdir(parents=True, exist_ok=True)

        if cfg.format == "vtu":
            raise ValueError(
                "OutputConfig.format='vtu' is FEM-side only and is not handled "
                "by the FFT OutputFactory. Use 'vti' (voxel ImageData) or "
                "'npz' (compressed numpy) for FFT runs."
            )

        return TifftOutputManager(
            directory=directory,
            frequency=cfg.frequency,
            time_interval=cfg.time_interval,
            mode=cfg.mode,
            format=cfg.format,
            fields=list(cfg.fields),
            sim_name=sim_name,
            identity=identity,
        )
