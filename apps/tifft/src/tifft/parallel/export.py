"""Write the output files of a serial run from the shards of an x-slab run.

    python -m tifft.parallel.export results/my_run

One process reads ``shards_index.json`` and writes, for ``output.format``

- ``npz``: ``<name>_t<step>.npz`` with the same arrays under the same names, a few MiB at a time;
- ``vti``: the ``_chunks`` folder, ``<name>_t<step>.vti`` and ``<name>.pvd``, through the assembler
  of the serial run. That holds one step of all written fields in host memory.

The shards stay. The export runs after the simulation and not at its end, because its time and
memory grow with the whole grid while every other rank would wait.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tifft.parallel.output import field_shards, read_index

__all__ = ["export_shards", "main", "read_index"]

COPY_BYTES = 16 * 1024 * 1024


def export_shards(directory: str | Path) -> list[Path]:
    """Write the serial output files next to the shards and return their paths.

    The index of a run that stopped early lists the steps it completed; those are exported.

    Raises:
        ValueError: the index is not readable here, or a shard is missing or has the wrong size.
    """
    directory = Path(directory)
    index = read_index(directory)
    if index["output_format"] == "npz":
        return [_export_npz(directory, index, step) for step in index["steps"]]
    return _export_vti(directory, index)


def _concatenate(paths: Iterable[Path], stream: Any) -> None:
    for path in paths:
        with open(path, "rb") as source:
            shutil.copyfileobj(source, stream, COPY_BYTES)


def _export_npz(directory: Path, index: dict[str, Any], step: dict[str, Any]) -> Path:
    path = directory / f"{index['name']}_t{step['step']:06d}.npz"
    partial = path.with_name(f".{path.name}.partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, field in step["fields"].items():
            paths = field_shards(directory, index, step, name)
            header = {
                "descr": np.lib.format.dtype_to_descr(np.dtype(field["dtype"])),
                "fortran_order": False,
                "shape": tuple(field["shape"]),
            }
            # The size is not known to zipfile in advance and may pass 4 GiB.
            with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                np.lib.format.write_array_header_1_0(member, header)
                _concatenate(paths, member)
    partial.replace(path)
    return path


def _export_vti(directory: Path, index: dict[str, Any]) -> list[Path]:
    from tiprpo.post import ManifestEntry, VoxelManifest, VTIAssembler

    chunks = directory / "_chunks"
    entries = []
    for step in index["steps"]:
        folder = chunks / f"step_{step['step']:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {"step": step["step"], "time": step["time"], "fields": {}}
        for name, field in step["fields"].items():
            with open(folder / f"{name}.bin", "wb") as stream:
                _concatenate(field_shards(directory, index, step, name), stream)
            meta["fields"][name] = {"shape": field["shape"], "dtype": field["dtype"]}
        (folder / "meta.json").write_text(json.dumps(meta))
        file = Path(f"{index['name']}_t{step['step']:06d}.vti")
        entries.append(ManifestEntry(step=step["step"], time=step["time"], file=file, format="vti"))
    if not entries:
        return []
    series = VTIAssembler(
        manifest=VoxelManifest(entries=entries),
        chunk_dir=chunks,
        out_dir=directory,
        origin=(0.0, 0.0, 0.0),
        spacing=tuple(index["spacing"]),
        dims=tuple(index["dims"]),
    ).assemble(pvd_name=f"{index['name']}.pvd")
    return [*(directory / entry.file for entry in entries), series]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tifft.parallel.export",
        description="Write the output files of a serial run from the shards of an x-slab run.",
    )
    parser.add_argument("directory", type=Path, help="output.directory of the run")
    args = parser.parse_args(argv)
    try:
        written = export_shards(args.directory)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"tifft.parallel.export: {exc}\n")
        return 1
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
