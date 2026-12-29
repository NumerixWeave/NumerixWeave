"""Phase-field visualization output: :class:`TipfOutputManager` writes per-step VTI or NPZ.

For ``format='vti'`` the hot loop only stages raw ``.bin`` chunks; :meth:`finalize`
converts them into ``.vti`` files and one ``.pvd`` time series after the run. Built on
the tiprpo writers (``VTIAssembler``, ``NPZWriter``); ``tiprpo.post.output_manager.Output``
targets FFT homogenization and has a different interface.

A run started by the manager records its dumps in ``dumps_manifest.json``: the step, the time and
the file of each, and the ``identity`` of the run (the configuration digests its checkpoints
carry). A restarted run continues that list, and refuses the folder of another run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tidist.files import atomic_write_text
from tiprpo.post import ManifestEntry, NPZWriter, VoxelManifest, VTIAssembler

if TYPE_CHECKING:
    from tipf.Sim_managers.config.schema import OutputConfig

DUMP_MANIFEST = "dumps_manifest.json"
DUMPS_FORMAT = "tipf.fields"
DUMPS_VERSION = 1


def check_continues(directory: Path, found: dict[str, Any], expected: dict[str, Any]) -> None:
    """Refuse to continue the dumps ``found`` records in ``directory`` unless they have the
    ``expected`` values; without a recorded ``identity`` the run they are of is not checked.

    Raises:
        ValueError: they are of another run, or one value differs; the message names it.
    """
    theirs, mine = found.get("identity"), expected.get("identity")
    if theirs is not None and mine is not None and theirs != mine:
        keys = [key for key in sorted({*theirs, *mine}) if theirs.get(key) != mine.get(key)]
        raise ValueError(
            f"the dumps in {directory} are of another run: {', '.join(keys)} not the same there "
            "as in this run. Set another output.directory."
        )
    for key, value in expected.items():
        if key != "identity" and found.get(key) != value:
            raise ValueError(
                f"the dumps in {directory} cannot be continued: {key} is {found.get(key)!r} there "
                f"and {value!r} in this run. Set another output.directory."
            )


@dataclass
class TipfOutputManager:
    """Frequency-gated field writer used by the strategies' step loop.

    ``dims`` and ``spacing`` are always 3-tuples (``nz = 1`` for 2-D runs). ``mode`` is
    ``'step_count'`` (every ``frequency`` steps) or ``'time_interval'``. Without ``identity``
    no dump manifest is written.
    """

    directory: Path
    frequency: int
    time_interval: float | None
    mode: str
    format: str
    fields: list[str]
    sim_name: str = "sim"
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    dims: tuple[int, int, int] = (1, 1, 1)
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    identity: dict[str, str] | None = None

    _chunk_root: Path | None = field(default=None, init=False, repr=False)
    _manifest_entries: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.format == "vti":
            self._chunk_root = self.directory / "_chunks"
            self._chunk_root.mkdir(parents=True, exist_ok=True)

    def should_dump(self, step: int, t: float | None = None) -> bool:
        """Return ``True`` when the current step or time crosses a dump boundary."""
        if self.mode == "step_count":
            return self.frequency > 0 and (step % self.frequency == 0)
        if self.mode == "time_interval":
            if t is None or self.time_interval is None:
                return False
            quotient = t / self.time_interval
            return abs(quotient - round(quotient)) < 1e-9
        return False

    def prepare(self) -> None:
        """Start the dump manifest of a new run; one of an earlier run is replaced."""
        self._manifest_entries = []
        self._write_manifest()

    def plan_resume(self, completed: int) -> None:
        """Find the dumps of the first ``completed`` steps in ``directory``; no file changes.

        The dump manifest names them; the schedule of this run does not matter, since the
        earlier run may have had another. Without a manifest they are the VTI steps staged
        there. A VTI step whose staged data is gone cannot be assembled again and is left out.

        Raises:
            ValueError: the dumps are of another run or have another format.
        """
        path = self.directory / DUMP_MANIFEST
        if path.is_file():
            found = json.loads(path.read_text(encoding="utf-8"))
            check_continues(self.directory, found, self._manifest_head())
            entries = found["steps"]
        else:
            entries = self._staged_steps()
        self._manifest_entries = [
            entry
            for entry in entries
            if entry["step"] < completed
            and (self._chunk_root is None or self._staged_meta(entry["step"]).is_file())
        ]

    def resume(self) -> None:
        """Continue the dumps :meth:`plan_resume` found: the manifest and the final ``.pvd``
        list them together with the new ones. The file of a later step stays until that step
        is written again."""
        self._write_manifest()

    def _staged_meta(self, step: int) -> Path:
        """The file that completes the staged VTI data of ``step``."""
        assert self._chunk_root is not None
        return self._chunk_root / f"step_{step:06d}" / "meta.json"

    def _staged_steps(self) -> list[dict[str, Any]]:
        """The manifest entries of the VTI steps staged in ``directory``; none for NPZ."""
        if self._chunk_root is None:
            return []
        metas = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(self._chunk_root.glob("step_*/meta.json"))
        ]
        entries = [self._entry(meta["step"], meta["time"], "vti") for meta in metas]
        return sorted(entries, key=lambda entry: entry["step"])

    def _entry(self, step: int, t: float, suffix: str) -> dict[str, Any]:
        file = f"{self.sim_name}_t{step:06d}.{suffix}"
        return {"step": int(step), "time": float(t), "file": file}

    def _manifest_head(self) -> dict[str, Any]:
        return {
            "format": DUMPS_FORMAT,
            "format_version": DUMPS_VERSION,
            "sim_name": self.sim_name,
            "output_format": self.format,
            "identity": self.identity,
        }

    def _write_manifest(self) -> None:
        if self.identity is not None:
            manifest = {**self._manifest_head(), "steps": self._manifest_entries}
            atomic_write_text(self.directory / DUMP_MANIFEST, json.dumps(manifest, indent=2))

    def dump(
        self,
        step: int,
        t: float,
        fields: dict[str, Any],
    ) -> Path:
        """Write the configured subset of ``fields`` for ``step``; VTI only stages binary chunks.

        Values may be numpy arrays or Taichi fields.
        """
        selected = {k: v for k, v in fields.items() if k in self.fields}

        if self.format == "vti":
            written = self._stage_vti_chunk(step, t, selected)
        elif self.format == "npz":
            path = self.directory / f"{self.sim_name}_t{step:06d}"
            written = NPZWriter.write(path=path, fields=selected)
        else:
            raise ValueError(
                f"TipfOutputManager: unsupported format={self.format!r}; expected 'vti' or 'npz'."
            )
        self._manifest_entries.append(self._entry(step, t, self.format))
        self._write_manifest()
        return written

    def _ensure_3d_spatial(self, arr: np.ndarray) -> np.ndarray:
        """Insert an ``nz = 1`` axis into a 2-D field so its leading shape is ``(nx, ny, nz)``."""
        nx, ny, nz = self.dims
        if arr.ndim >= 2 and arr.shape[0] == nx and arr.shape[1] == ny:
            if arr.ndim == 2:
                return arr[:, :, np.newaxis]
            if arr.shape[2] != nz:
                return arr[:, :, np.newaxis, ...]
        return arr

    def _stage_vti_chunk(
        self,
        step: int,
        t: float,
        selected: dict[str, Any],
    ) -> Path:
        """Stage ``_chunks/step_<n>/<field>.bin`` plus ``meta.json`` (shapes, dtypes, time)."""
        meta_path = self._staged_meta(step)
        step_dir = meta_path.parent
        step_dir.mkdir(parents=True, exist_ok=True)

        meta: dict[str, Any] = {
            "step": int(step),
            "time": float(t),
            "fields": {},
        }
        for name, raw in selected.items():
            arr = raw.to_numpy() if hasattr(raw, "to_numpy") else np.asarray(raw)
            arr = np.ascontiguousarray(arr)
            arr = self._ensure_3d_spatial(arr)
            (step_dir / f"{name}.bin").write_bytes(memoryview(arr))
            meta["fields"][name] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return meta_path

    def finalize(self) -> Path | None:
        """Assemble staged chunks into ``.vti`` files and a ``.pvd``; return its path, or ``None`` for NPZ."""
        if self.format != "vti":
            return None
        if not self._manifest_entries:
            return None
        assert self._chunk_root is not None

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
            spacing=self.spacing,
            dims=self.dims,
        )
        return assembler.assemble(pvd_name=f"{self.sim_name}.pvd")


def build_output_manager(
    cfg: OutputConfig, sim_name: str, model: Any, *, identity: dict[str, str] | None = None
) -> TipfOutputManager:
    """Build a :class:`TipfOutputManager` for ``model``'s grid from the validated ``OutputConfig``.

    Output goes to ``cfg.directory / sim_name``; a 2-D grid becomes a single-layer 3-D slab.
    With ``identity`` the dumps are recorded in :data:`DUMP_MANIFEST` there.
    """
    directory = Path(cfg.directory) / sim_name
    directory.mkdir(parents=True, exist_ok=True)

    dx = float(model.dx)
    grid_size: tuple[int, ...] = model.grid_size
    if model.dims == 2:
        nx, ny = int(grid_size[0]), int(grid_size[1])
        nz = 1
        spacing: tuple[float, float, float] = (dx, dx, dx)
        dims: tuple[int, int, int] = (nx, ny, nz)
    else:
        nx, ny, nz = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
        spacing = (dx, dx, dx)
        dims = (nx, ny, nz)

    return TipfOutputManager(
        directory=directory,
        frequency=cfg.frequency,
        time_interval=cfg.time_interval,
        mode=cfg.mode,
        format=cfg.format,
        fields=list(cfg.fields),
        sim_name=sim_name,
        spacing=spacing,
        dims=dims,
        origin=(0.0, 0.0, 0.0),
        identity=identity,
    )


__all__ = ["DUMP_MANIFEST", "TipfOutputManager", "build_output_manager", "check_continues"]
