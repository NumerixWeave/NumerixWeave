"""Build a :class:`TifftOutputManager` from :class:`OutputConfig` (entry: :class:`OutputFactory`).

The output directory is created but never cleared. ``format='vti'`` stages raw ``.bin``
chunks per step and converts to ``.vti`` + ``.pvd`` in :meth:`TifftOutputManager.finalize`;
``'npz'`` writes synchronously; ``'fastdump'`` enqueues per-field binaries on an async
writer. ``'vtu'`` is rejected (FFT runs have no FEM connectivity).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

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


@dataclass
class TifftOutputManager:
    """Voxel output manager: dump cadence plus the configured writer."""

    directory: Path
    frequency: int
    time_interval: float | None
    mode: str
    format: str
    fields: list[str]
    sim_name: str = "sim"
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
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
            return NPZWriter.write(path=path, fields=selected)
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

        vti_filename = f"{self.sim_name}_t{step:06d}.vti"
        self._manifest_entries.append(
            {"step": int(step), "time": float(time), "file": vti_filename}
        )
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
    def build(cfg: OutputConfig, sim_name: str = "sim") -> TifftOutputManager:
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
        )
