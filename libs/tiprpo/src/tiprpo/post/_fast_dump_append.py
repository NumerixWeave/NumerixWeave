"""Validate existing raw mesh-run output before opening it for append."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

MESH_FILES = ("X0.bin", "conn.bin", "types.bin")


def present(path: Path) -> bool:
    """Include dangling symlinks when checking reserved output paths."""
    return path.exists() or path.is_symlink()


def field_name(name: str) -> bool:
    """A field filename must stay within its step directory."""
    return (
        bool(name)
        and name not in {".", ".."}
        and "/" not in name
        and "\\" not in name
        and "\x00" not in name
    )


def _json_object(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Invalid raw output metadata path: {path}")
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError) as exc:
        raise ValueError(f"Invalid raw output metadata: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid raw output metadata: {path}")
    return data


def _int(value: object, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _check_size(path: Path, size: int) -> None:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Raw output file has an invalid path or size: {path}")


def _check_step(path: Path, number: int) -> None:
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Invalid raw output step path: {path}")
    meta = _json_object(path / "meta.json")
    if not _int(meta.get("step")) or meta["step"] != number:
        raise ValueError(f"Raw output step number differs from its directory: {path}")
    for key in ("time", "dt"):
        if key not in meta:
            continue
        value = meta[key]
        if type(value) not in {int, float} or not math.isfinite(value):
            raise ValueError(f"Invalid raw output {key}: {path}")
    if meta.get("dt", 1.0) <= 0.0:
        raise ValueError(f"Invalid raw output dt: {path}")
    fields = meta.get("fields")
    if not isinstance(fields, dict):
        raise ValueError(f"Invalid raw output field metadata: {path}")
    for name, spec in fields.items():
        if not field_name(name) or not isinstance(spec, dict):
            raise ValueError(f"Invalid raw output field metadata: {path}")
        shape = spec.get("shape")
        if not isinstance(shape, list) or not all(_int(n) for n in shape):
            raise ValueError(f"Invalid raw output field shape for {name!r}: {path}")
        dtype = spec.get("dtype")
        try:
            kind = np.dtype(dtype) if isinstance(dtype, str) else None
        except (TypeError, ValueError):
            kind = None
        if kind is None or kind.kind not in "biufc":
            raise ValueError(f"Invalid raw output dtype for {name!r}: {path}")
        _check_size(path / f"{name}.bin", math.prod(shape) * kind.itemsize)


def load_manifest(root: Path, n_gp: int, replace_from: int | None = None) -> dict[str, Any] | None:
    """Read and check a complete raw-v1 run without changing its bytes.

    A step an interrupted writer left unfinished is refused, unless its number is at least
    ``replace_from``, where the caller may write the steps again.
    """
    manifest_path = root / "manifest.json"
    manifest = _json_object(manifest_path) if present(manifest_path) else None
    steps: list[int] = []
    if manifest is not None:
        steps = manifest.get("steps")
        if (
            type(manifest.get("version")) is not int
            or manifest["version"] != 1
            or manifest.get("format") != "raw-f32-le"
            or manifest.get("mesh_written") is not True
            or not all(_int(manifest.get(key), 1) for key in ("Np", "Ne", "nverts", "nGP"))
            or manifest["nGP"] != n_gp
            or not isinstance(steps, list)
            or not all(_int(step) for step in steps)
            or steps != sorted(set(steps))
        ):
            raise ValueError(f"Invalid or incompatible raw-v1 output manifest: {manifest_path}")
        for name, size in zip(
            MESH_FILES,
            (manifest["Np"] * 12, manifest["Ne"] * manifest["nverts"] * 4, manifest["Ne"]),
            strict=True,
        ):
            _check_size(root / name, size)
        for step in steps:
            _check_step(root / f"step_{step:06d}", step)
    elif any(present(root / name) for name in MESH_FILES):
        raise ValueError(f"Raw mesh files exist without a valid manifest: {root}")

    committed = {f"step_{step:06d}" for step in steps}
    for path in root.glob("step_*"):
        if not path.name.removeprefix("step_").isdigit():
            continue
        if path.is_symlink():
            raise ValueError(f"Invalid raw output step path: {path}")
        if present(path / "metadata.npz") or any(path.glob("*.npy")):
            raise ValueError(
                f"Existing NumPy output in {root}. Use output.format='npz' or a new output directory."
            )
        if replace_from is not None and int(path.name.removeprefix("step_")) >= replace_from:
            continue
        if path.name not in committed and (
            present(path / "meta.json") or any(path.glob("*.bin")) or any(path.glob("*.bin.tmp"))
        ):
            raise ValueError(f"Uncommitted raw output step: {path}. Use a new output directory.")
    return manifest
