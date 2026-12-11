"""Final-state handoff archives written once at the end of ``UnifiedSimManager.run``.

``handoff_label.npz`` holds ``phase`` (int32 tie-tolerant argmax) for tiprpo ``voxel_file``;
``handoff_continuous.npz`` holds the float fields with ``schema_version`` and ``dims`` for
tiprpo ``order_parameter_voxel``. ``t``/``dt``/``configured_dt`` are in ``cfg.time.dt``
units; ``dt`` is the effective (possibly CFL-clamped) step, so ``dt < configured_dt``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

LABEL_FILENAME: str = "handoff_label.npz"
#: Phase fractions within this of the cell maximum tie for the label; the lowest index wins.
#: It sits well above f64 rounding asymmetry between mirror phases (~1e-16 per op from FMA
#: contraction or reassociation, which differ per backend) and well below any resolved
#: phase difference. It is below f32 resolution (~6e-8 at 0.5): f32 ties must be exact.
LABEL_TIE_ATOL: float = 1.0e-9
CONTINUOUS_FILENAME: str = "handoff_continuous.npz"

# Bump only on a breaking change to an existing key; additive keys do not bump it.
SCHEMA_VERSION: int = 1


@dataclass
class HandoffState:
    """Numpy snapshot of the final state; only ``phis`` is required.

    Shapes: ``phis`` ``(nx, ny[, nz], n_phases)``, ``c`` ``(..., n_species)``, ``c_i``
    ``(..., n_phases, n_species)``, ``T`` ``(nx, ny[, nz])``; dtypes are written as given.
    ``t`` comes from the strategy's final ``StepResult.t``, not ``n_steps * cfg.time.dt``;
    ``configured_dt = None`` omits that key.
    """

    phis: np.ndarray
    c: np.ndarray | None = field(default=None)
    c_i: np.ndarray | None = field(default=None)
    T: np.ndarray | None = field(default=None)
    step: int = 0
    t: float = 0.0
    dt: float = 0.0
    configured_dt: float | None = field(default=None)


def phase_labels(phis: np.ndarray) -> np.ndarray:
    """The int32 label of each voxel of ``phis`` (phases on the last axis).

    The label is the lowest phase index within ``LABEL_TIE_ATOL`` of the voxel maximum, so
    phases equal up to rounding (a mirror-symmetric boundary row) get the same label on
    every backend; a plain ``argmax`` picks whichever side the ulp noise favours. Pointwise:
    a block of voxels gets the labels it would get inside the whole array.
    """
    phis = np.asarray(phis)
    near_max = phis >= phis.max(axis=-1, keepdims=True) - LABEL_TIE_ATOL
    return np.argmax(near_max, axis=-1).astype(np.int32)


def dump_label_handoff(
    path: str | Path,
    phis: np.ndarray,
    *,
    step: int | None = None,
    t: float | None = None,
    dt: float | None = None,
    configured_dt: float | None = None,
) -> None:
    """Write the int32 ``phase`` label of ``phis`` to a ``voxel_file``-compatible ``.npz``.

    ``phase`` is :func:`phase_labels` of ``phis``. Time-metadata keys are written only when
    not ``None``; ``step`` is int64, the rest float64.
    """
    arrays: dict[str, np.ndarray] = {"phase": phase_labels(phis)}
    arrays.update(_time_metadata(step=step, t=t, dt=dt, configured_dt=configured_dt))
    np.savez(Path(path), **arrays)


def _time_metadata(
    *,
    step: int | None,
    t: float | None,
    dt: float | None,
    configured_dt: float | None,
) -> dict[str, np.ndarray]:
    """Return the scalar time-metadata arrays for the non-``None`` inputs."""
    out: dict[str, np.ndarray] = {}
    if step is not None:
        out["step"] = np.int64(step)
    if t is not None:
        out["t"] = np.float64(t)
    if dt is not None:
        out["dt"] = np.float64(dt)
    if configured_dt is not None:
        out["configured_dt"] = np.float64(configured_dt)
    return out


def dump_continuous_handoff(
    path: str | Path,
    phis: np.ndarray,
    *,
    c: np.ndarray | None = None,
    c_i: np.ndarray | None = None,
    T: np.ndarray | None = None,
    step: int = 0,
    t: float = 0.0,
    dt: float = 0.0,
    configured_dt: float | None = None,
) -> None:
    """Write the schema-versioned continuous-field archive (fields stored without casting).

    ``None`` fields are omitted; ``dims`` is the int32 spatial shape of ``phis``.
    """
    spatial_shape = phis.shape[:-1]
    dims_arr = np.array(spatial_shape, dtype=np.int32)

    arrays: dict[str, np.ndarray] = {
        "schema_version": np.int32(SCHEMA_VERSION),
        "dims": dims_arr,
        "phis": phis,
    }
    arrays.update(_time_metadata(step=step, t=t, dt=dt, configured_dt=configured_dt))
    if c is not None:
        arrays["c"] = c
    if c_i is not None:
        arrays["c_i"] = c_i
    if T is not None:
        arrays["T"] = T

    np.savez(Path(path), **arrays)


def dump_all_handoffs(
    directory: Path,
    state: HandoffState,
    *,
    mode: Literal["label", "continuous", "both"] = "both",
) -> dict[str, Path]:
    """Write the ``label``, ``continuous`` or ``both`` archives into an existing ``directory``.

    Returns:
        ``{channel: path}`` for the files actually written.
    """
    written: dict[str, Path] = {}

    if mode in ("label", "both"):
        label_path = directory / LABEL_FILENAME
        dump_label_handoff(
            label_path,
            state.phis,
            step=state.step,
            t=state.t,
            dt=state.dt,
            configured_dt=state.configured_dt,
        )
        written["label"] = label_path

    if mode in ("continuous", "both"):
        cont_path = directory / CONTINUOUS_FILENAME
        dump_continuous_handoff(
            cont_path,
            state.phis,
            c=state.c,
            c_i=state.c_i,
            T=state.T,
            step=state.step,
            t=state.t,
            dt=state.dt,
            configured_dt=state.configured_dt,
        )
        written["continuous"] = cont_path

    return written


__all__ = [
    "CONTINUOUS_FILENAME",
    "LABEL_FILENAME",
    "LABEL_TIE_ATOL",
    "SCHEMA_VERSION",
    "HandoffState",
    "dump_all_handoffs",
    "dump_continuous_handoff",
    "dump_label_handoff",
    "phase_labels",
]
