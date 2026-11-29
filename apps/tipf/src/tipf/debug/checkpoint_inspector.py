"""Inspect the handoff archives: :func:`inspect_handoff` (continuous, ``schema_version`` 1)
and :func:`inspect_label_handoff` (int ``phase`` labels). Numpy only, no Taichi.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_EXPECTED_SCHEMA_VERSION: int = 1


@dataclass(frozen=True)
class HandoffReport:
    """Summary of the ``phis`` array of a continuous handoff archive.

    ``simplex_deviation`` is ``max |sum(phis, axis=-1) - 1|`` over all voxels.
    """

    shape: tuple[int, ...]
    dtype: str
    min: float
    max: float
    simplex_deviation: float | None
    schema_version: int


@dataclass(frozen=True)
class LabelReport:
    """Summary of a label handoff archive.

    ``voxel_counts`` covers every label ``0 .. n_phases - 1``; label archives carry no
    ``schema_version``, so it is always 1 here.
    """

    shape: tuple[int, ...]
    dtype: str
    n_phases: int
    voxel_counts: dict[int, int]
    schema_version: int


def inspect_handoff(path: str | Path) -> HandoffReport:
    """Validate a continuous handoff archive and summarize its ``phis``.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: a required key is missing or ``schema_version`` is not 1.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Handoff file not found: {path}")

    archive = np.load(path, allow_pickle=False)

    for key in ("schema_version", "dims", "phis"):
        if key not in archive:
            raise ValueError(f"Missing required key '{key}' in continuous handoff archive: {path}")

    schema_version = int(archive["schema_version"])
    if schema_version != _EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {schema_version!r} in {path}. "
            f"Expected {_EXPECTED_SCHEMA_VERSION!r}."
        )

    phis: np.ndarray = archive["phis"]

    phi_min = float(np.min(phis))
    phi_max = float(np.max(phis))

    per_voxel_sum = phis.sum(axis=-1)
    simplex_deviation = float(np.max(np.abs(per_voxel_sum - 1.0)))

    return HandoffReport(
        shape=tuple(phis.shape),
        dtype=str(phis.dtype),
        min=phi_min,
        max=phi_max,
        simplex_deviation=simplex_deviation,
        schema_version=schema_version,
    )


def inspect_label_handoff(
    path: str | Path,
    *,
    n_phases: int,
) -> LabelReport:
    """Validate a label archive and count voxels per label (zero-count labels included).

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: ``phase`` is missing or not an integer array.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Label handoff file not found: {path}")

    archive = np.load(path, allow_pickle=False)

    if "phase" not in archive:
        raise ValueError(f"Missing required key 'phase' in label handoff archive: {path}")

    labels: np.ndarray = archive["phase"]

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"Label array 'phase' must have an integer dtype; got {labels.dtype!r} in {path}."
        )

    counts_arr = np.bincount(labels.ravel(), minlength=n_phases)
    voxel_counts: dict[int, int] = {i: int(counts_arr[i]) for i in range(n_phases)}

    return LabelReport(
        shape=tuple(labels.shape),
        dtype=str(labels.dtype),
        n_phases=n_phases,
        voxel_counts=voxel_counts,
        schema_version=_EXPECTED_SCHEMA_VERSION,
    )


__all__ = [
    "HandoffReport",
    "LabelReport",
    "inspect_handoff",
    "inspect_label_handoff",
]
