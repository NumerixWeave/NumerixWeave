"""Compatibility export: x-slab shards streamed into the single-file archives of a serial run.

Taichi-free and bounded: every array is copied shard by shard in pieces of at most
``chunk_bytes`` into a ZIP64 member opened with the global shape, so no global array is
ever built in memory, on rank 0 or offline. The result has the keys, shapes, dtypes and
values of the serial run's archive, and ``numpy.load`` and the tiprpo readers
(``voxel_file``, ``order_parameter_voxel``) read it unchanged.

- :func:`export_handoff` writes ``handoff_label.npz`` (``phase``, int32, plus ``step``,
  ``t``, ``dt``, ``configured_dt``) and ``handoff_continuous.npz`` (``schema_version``,
  ``dims``, ``phis``, the time keys, then ``c``, ``c_i``, ``T`` when present). Stored
  members, as ``numpy.savez`` writes them. Both archives are written as temporaries and
  renamed together once both are complete, so a failed export leaves neither.
- :func:`export_and_record_handoff` runs that export in the run directory and records the
  outcome in the handoff manifest's ``export`` entry (``pending``, ``complete`` or
  ``failed``). A slab run calls it on rank 0 alone after its last collective
  (:func:`tipf.parallel.output.write_slab_handoff`), so no peer waits on the export. On a
  failure it raises :class:`HandoffExportError`; the shards and the manifest stay, and
  ``python -m tipf.parallel.export <run dir> --handoff`` repeats the export offline.
- :func:`export_field_dumps` writes ``<name>_t<step:06d>.npz`` per dumped step with the
  dumped fields, deflated as ``numpy.savez_compressed`` writes the serial dumps. It is
  offline only (``python -m tipf.parallel.export <run dir> --dumps``): a long run's dumps
  are better read from their shards. VTI dumps need no export: their ``.pvti`` index opens
  the pieces as one dataset in ParaView and VTK.

Both read the run's manifest (:mod:`tipf.parallel.output`) and refuse a directory without
one, which is what an interrupted write leaves: a manifest is only ever published after
every shard it names is complete.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tipf.parallel.admission import SHARD_DIR
from tipf.parallel.shard_io import (
    atomic_file,
    atomic_file_group,
    atomic_write_text,
    npy_member_header,
    read_npy_member,
    write_npy_array,
    write_npy_member,
)
from tipf.Sim_managers.handoff import CONTINUOUS_FILENAME, LABEL_FILENAME, SCHEMA_VERSION

SHARD_MANIFEST = "shards_manifest.json"
HANDOFF_MANIFEST = "handoff_manifest.json"
FIELDS_FORMAT = "tipf.x_slab.fields"
HANDOFF_FORMAT = "tipf.x_slab.handoff"
#: Version of both manifests. Bump on a breaking change to an existing key.
MANIFEST_VERSION = 1
#: Default read size of the export, 64 MiB.
DEFAULT_EXPORT_CHUNK_BYTES = 64 * 2**20
#: Offline command that repeats the handoff export of a run directory.
HANDOFF_EXPORT_COMMAND = "python -m tipf.parallel.export {directory} --handoff"


class HandoffExportError(RuntimeError):
    """Rank 0 could not export the handoff archives; the shards and the manifest are intact.

    Raised after every collective of the run has completed, on rank 0 only: the other ranks
    have finished normally. The handoff manifest records the failure.
    """


@dataclass
class ExportResult:
    """Files an export wrote and the largest piece of data it held at once."""

    paths: dict[str, Path] = field(default_factory=dict)
    largest_chunk_bytes: int = 0

    def observe(self, nbytes: int) -> None:
        self.largest_chunk_bytes = max(self.largest_chunk_bytes, int(nbytes))


def load_manifest(directory: Path, name: str, expected_format: str) -> dict[str, Any]:
    """Read and check a published manifest.

    Raises:
        FileNotFoundError: no manifest: the run did not finish this output, or was
            interrupted before publishing it.
        ValueError: the file is not a manifest of ``expected_format`` and a known version.
    """
    path = Path(directory) / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist: this output was never published (the run did not reach "
            "it, or was interrupted while writing it)."
        )
    manifest = json.loads(path.read_text())
    if manifest.get("format") != expected_format:
        raise ValueError(f"{path} is not a {expected_format} manifest.")
    if manifest.get("format_version") != MANIFEST_VERSION:
        raise ValueError(
            f"{path} has format_version {manifest.get('format_version')!r}; this reader "
            f"supports {MANIFEST_VERSION}."
        )
    return manifest


def _concatenate(
    out: zipfile.ZipFile,
    key: str,
    shards: list[Path],
    ranges: list[list[int]],
    global_shape: tuple[int, ...],
    dtype: np.dtype,
    chunk_bytes: int,
    result: ExportResult,
) -> None:
    """Stream member ``key`` of every shard, in rank order, into one member of ``out``."""
    with write_npy_member(out, key, global_shape, dtype) as write:
        for path, (start, stop) in zip(shards, ranges, strict=True):
            with zipfile.ZipFile(path) as shard:
                header = npy_member_header(shard, key)
                expected = (stop - start, *global_shape[1:])
                if header.shape != expected or header.dtype != dtype:
                    raise ValueError(
                        f"{path}: {key!r} has shape {header.shape} and dtype {header.dtype}; "
                        f"the manifest expects {expected} and {dtype}."
                    )
                with shard.open("global_start.npy") as stream:
                    first = int(np.lib.format.read_array(stream))
                if first != start:
                    raise ValueError(f"{path} starts at x = {first}; the manifest says {start}.")
                for _, data in read_npy_member(shard, key, chunk_bytes):
                    result.observe(len(data))
                    write(np.frombuffer(data, dtype=dtype))


def _time_arrays(manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    out = {
        "step": np.int64(manifest["step"]),
        "t": np.float64(manifest["t"]),
        "dt": np.float64(manifest["dt"]),
    }
    if manifest.get("configured_dt") is not None:
        out["configured_dt"] = np.float64(manifest["configured_dt"])
    return out


def export_handoff(
    directory: Path,
    *,
    manifest: dict[str, Any] | None = None,
    out_dir: Path | None = None,
    chunk_bytes: int | None = None,
) -> ExportResult:
    """Stream the handoff shards into ``handoff_label.npz`` / ``handoff_continuous.npz``.

    ``manifest`` is the handoff manifest; default: read ``handoff_manifest.json`` from
    ``directory``. Files go to ``out_dir`` (default ``directory``) through temporaries that
    are renamed together once every archive is complete; on a failure none is left behind.

    Raises:
        FileNotFoundError: no published handoff manifest.
        ValueError: a shard does not match the manifest.
    """
    directory = Path(directory)
    if manifest is None:
        manifest = load_manifest(directory, HANDOFF_MANIFEST, HANDOFF_FORMAT)
    out_dir = directory if out_dir is None else Path(out_dir)
    chunk = DEFAULT_EXPORT_CHUNK_BYTES if chunk_bytes is None else int(chunk_bytes)
    ranges = [list(s["owned_range"]) for s in manifest["shards"]]
    times = _time_arrays(manifest)
    result = ExportResult()
    channels = manifest["channels"]

    def shards(channel: str) -> list[Path]:
        return [directory / s[channel] for s in manifest["shards"]]

    def concatenate(out: zipfile.ZipFile, channel: str, key: str, meta: dict[str, Any]) -> None:
        _concatenate(
            out,
            key,
            shards(channel),
            ranges,
            tuple(meta["global_shape"]),
            np.dtype(meta["dtype"]),
            chunk,
            result,
        )

    targets: dict[str, Path] = {}
    with atomic_file_group() as files:
        if "label" in channels:
            targets["label"] = out_dir / LABEL_FILENAME
            with (
                files.open(targets["label"]) as handle,
                zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED, allowZip64=True) as out,
            ):
                concatenate(out, "label", "phase", channels["label"]["arrays"]["phase"])
                for key, value in times.items():
                    write_npy_array(out, key, value)
        if "continuous" in channels:
            arrays = channels["continuous"]["arrays"]
            targets["continuous"] = out_dir / CONTINUOUS_FILENAME
            with (
                files.open(targets["continuous"]) as handle,
                zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED, allowZip64=True) as out,
            ):
                write_npy_array(out, "schema_version", np.int32(SCHEMA_VERSION))
                write_npy_array(out, "dims", np.asarray(manifest["global_shape"], dtype=np.int32))
                concatenate(out, "continuous", "phis", arrays["phis"])
                for key, value in times.items():
                    write_npy_array(out, key, value)
                for key in ("c", "c_i", "T"):
                    if key in arrays:
                        concatenate(out, "continuous", key, arrays[key])
    result.paths.update(targets)
    return result


def export_and_record_handoff(directory: Path, *, chunk_bytes: int | None = None) -> ExportResult:
    """Export the published handoff of ``directory`` and record the outcome in its manifest.

    Not collective: a slab run calls it on rank 0 after its last collective. On success the
    manifest's ``export`` entry becomes ``{"status": "complete", "files": [...]}`` and
    ``published`` lists the archives. On failure it becomes ``{"status": "failed", "error":
    ..., "fallback": <offline command>}``, no archive is left, and the error is raised again
    as :class:`HandoffExportError`.

    Raises:
        FileNotFoundError: no published handoff manifest.
        HandoffExportError: the export failed.
    """
    directory = Path(directory)
    manifest = load_manifest(directory, HANDOFF_MANIFEST, HANDOFF_FORMAT)
    path = directory / HANDOFF_MANIFEST
    try:
        result = export_handoff(directory, manifest=manifest, chunk_bytes=chunk_bytes)
    except Exception as exc:
        fallback = HANDOFF_EXPORT_COMMAND.format(directory=directory)
        manifest["export"] = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "fallback": fallback,
        }
        manifest["published"] = []
        try:
            atomic_write_text(path, json.dumps(manifest, indent=2))
        except OSError:
            pass  # the raise below still reports the export failure
        raise HandoffExportError(
            f"the handoff export to {directory} failed ({type(exc).__name__}: {exc}). The "
            f"shards and {HANDOFF_MANIFEST} are complete; run `{fallback}` to export again."
        ) from exc
    names = sorted(p.name for p in result.paths.values())
    manifest["export"] = {"status": "complete", "files": names}
    manifest["published"] = names
    atomic_write_text(path, json.dumps(manifest, indent=2))
    return result


def export_field_dumps(
    directory: Path,
    *,
    steps: Sequence[int] | None = None,
    out_dir: Path | None = None,
    chunk_bytes: int | None = None,
) -> ExportResult:
    """Stream NPZ dump shards into ``<name>_t<step:06d>.npz``, one archive per dumped step.

    ``steps`` selects dumped steps (default: every step the manifest lists).

    Raises:
        FileNotFoundError: no published shard manifest.
        ValueError: the run wrote VTI pieces, a requested step was not dumped, or a shard
            does not match the manifest.
    """
    directory = Path(directory)
    manifest = load_manifest(directory, SHARD_MANIFEST, FIELDS_FORMAT)
    if manifest["output_format"] != "npz":
        raise ValueError(
            f"{directory} holds {manifest['output_format']} pieces; open the .pvti index of a "
            "step instead (the export writes the npz format only)."
        )
    out_dir = directory if out_dir is None else Path(out_dir)
    chunk = DEFAULT_EXPORT_CHUNK_BYTES if chunk_bytes is None else int(chunk_bytes)
    ranges = [list(r) for r in manifest["owned_ranges"]]
    entries = {int(e["step"]): e for e in manifest["steps"]}
    wanted = sorted(entries) if steps is None else [int(s) for s in steps]
    missing = [s for s in wanted if s not in entries]
    if missing:
        raise ValueError(f"steps {missing} were not dumped; dumped: {sorted(entries)}.")
    result = ExportResult()
    for step in wanted:
        entry = entries[step]
        target = out_dir / f"{manifest['sim_name']}_t{step:06d}.npz"
        with (
            atomic_file(target) as handle,
            zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as out,
        ):
            for key, meta in manifest["fields"].items():
                _concatenate(
                    out,
                    key,
                    [directory / name for name in entry["files"]],
                    ranges,
                    tuple(meta["global_shape"]),
                    np.dtype(meta["dtype"]),
                    chunk,
                    result,
                )
        result.paths[str(step)] = target
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tipf.parallel.export",
        description="Export the shards of an x-slab run to the single-file archives of a "
        "serial run, in bounded memory.",
    )
    parser.add_argument("directory", type=Path, help="the run directory (output.directory/name)")
    parser.add_argument("--dumps", action="store_true", help="export the npz field dumps")
    parser.add_argument("--handoff", action="store_true", help="export the handoff archives")
    parser.add_argument("--out", type=Path, default=None, help="target directory")
    parser.add_argument("--chunk-bytes", type=int, default=None, help="read size in bytes")
    args = parser.parse_args(argv)
    if not (args.dumps or args.handoff):
        parser.error("choose --dumps, --handoff or both")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    if args.handoff:
        if args.out is None:
            # In place: the manifest records the outcome, as at the end of the run.
            export_and_record_handoff(args.directory, chunk_bytes=args.chunk_bytes)
        else:
            export_handoff(args.directory, out_dir=args.out, chunk_bytes=args.chunk_bytes)
    if args.dumps:
        export_field_dumps(args.directory, out_dir=args.out, chunk_bytes=args.chunk_bytes)
    return 0


__all__ = [
    "DEFAULT_EXPORT_CHUNK_BYTES",
    "FIELDS_FORMAT",
    "HANDOFF_EXPORT_COMMAND",
    "HANDOFF_FORMAT",
    "HANDOFF_MANIFEST",
    "MANIFEST_VERSION",
    "SHARD_DIR",
    "SHARD_MANIFEST",
    "ExportResult",
    "HandoffExportError",
    "export_and_record_handoff",
    "export_field_dumps",
    "export_handoff",
    "load_manifest",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
