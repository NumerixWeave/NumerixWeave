"""Voxel assembler: manifest + per-step raw ``.bin`` chunks → ``.vti`` series + ``.pvd``.

Chunks live in ``chunk_dir/step_<step:06d>/`` with a ``meta.json`` giving each
field's shape and dtype (the :class:`~tiprpo.post.fast_dump.FastDumpManager` layout).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tiprpo.post.manifest import VoxelManifest
from tiprpo.post.voxel.vti_writer import VTIWriter


class VTIAssembler:
    """Assemble per-step ``.vti`` files and a ``.pvd`` index from a voxel manifest.

    Only ``format == 'vti'`` entries are written; ``origin``/``spacing``/``dims``
    describe the voxel grid (world units, voxel counts).
    """

    def __init__(
        self,
        manifest: VoxelManifest,
        chunk_dir: str | Path,
        out_dir: str | Path,
        origin: tuple[float, float, float],
        spacing: tuple[float, float, float],
        dims: tuple[int, int, int],
    ) -> None:
        self.manifest = manifest
        self.chunk_dir = Path(chunk_dir)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.origin = (float(origin[0]), float(origin[1]), float(origin[2]))
        self.spacing = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
        self.dims = (int(dims[0]), int(dims[1]), int(dims[2]))
        self._writer = VTIWriter()

    def assemble(self, pvd_name: str = "series.pvd") -> Path:
        """Write one ``.vti`` per step in step order and return the ``.pvd`` path."""
        vti_entries = self.manifest.filter_by_format("vti")
        vti_entries = sorted(vti_entries, key=lambda e: e.step)

        pvd_pairs: list[tuple[float, str]] = []
        for entry in vti_entries:
            fields = self._load_step_fields(entry.step)
            vti_name = Path(entry.file).name
            vti_path = self.out_dir / vti_name
            self._writer.write(
                vti_path,
                origin=self.origin,
                spacing=self.spacing,
                dims=self.dims,
                fields=fields,
            )
            pvd_pairs.append((float(entry.time), vti_name))

        pvd_path = self.out_dir / pvd_name
        self._writer.write_pvd(pvd_path, pvd_pairs)
        return pvd_path

    def _load_step_fields(self, step: int) -> dict[str, np.ndarray]:
        """Load every field declared in ``step_<step>/meta.json``."""
        step_dir = self.chunk_dir / f"step_{step:06d}"
        meta_path = step_dir / "meta.json"
        if not meta_path.exists():
            return {}
        with open(meta_path) as f:
            meta = json.load(f)
        fields: dict[str, np.ndarray] = {}
        for name, spec in meta.get("fields", {}).items():
            shp = tuple(spec["shape"])
            dt = np.dtype(spec["dtype"])
            arr = np.fromfile(step_dir / f"{name}.bin", dtype=dt).reshape(shp)
            fields[name] = arr
        return fields


__all__ = ["VTIAssembler"]
