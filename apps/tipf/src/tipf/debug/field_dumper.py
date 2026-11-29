"""Dump and reload the live state of a ``UnifiedSimManager``: :func:`dump_state`, :func:`load_state`.

The archive is a superset of the continuous handoff schema (``schema_version``, ``dims``,
``phis``, ``c``, ``c_i``, ``T``, ``step``, ``t``, ``dt``); debug-only keys are prefixed
``debug:`` (``phis_rates``, ``antitrapping``, ``energy_density``, ``label``, and
``kernel_args`` as one JSON string).
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from tipf.Sim_managers.unified_manager import UnifiedSimManager


# Must match tipf.Sim_managers.handoff._SCHEMA_VERSION.
_SCHEMA_VERSION: int = 1

_KERNEL_ARG_KEYS: tuple[str, ...] = (
    "time_step",
    "space_step",
    "number_of_phases",
    "number_of_species",
    "number_of_cells_in_the_interface",
    "gas_constant",
    "molar_volume",
    "solvent_melting_temp",
    "time_factor",
    "length_factor",
    "energy_factor",
    "Newton_solve_iterations",
    "Newton_norm_tolarence",  # sic: legacy key spelling
    "Newton_res_tolarence",
)


@dataclass(frozen=True)
class DebugSnapshot:
    """Immutable captured state; arrays keep the working dtype, absent fields are ``None``.

    Spatial axes lead: ``phis`` ``(*grid, n_phases)``, ``c_i`` ``(*grid, n_phases, n_species)``,
    ``antitrapping`` ``(*grid, n_species, ndim)``. ``kernel_args`` holds the scalar legacy-dict
    constants.
    """

    phis: np.ndarray
    c: np.ndarray | None = field(default=None)
    c_i: np.ndarray | None = field(default=None)
    T: np.ndarray | None = field(default=None)
    phis_rates: np.ndarray | None = field(default=None)
    antitrapping: np.ndarray | None = field(default=None)
    energy_density: np.ndarray | None = field(default=None)
    step: int = 0
    t: float = 0.0
    dt: float = 0.0
    kernel_args: dict[str, Any] = field(default_factory=dict)


def dump_state(
    manager: UnifiedSimManager,
    path: str | Path | None = None,
    label: str = "",
    *,
    in_memory: bool = False,
    step: int | None = None,
    t: float | None = None,
) -> DebugSnapshot | None:
    """Capture the model fields and write them to ``path`` unless ``path`` is ``None`` or ``in_memory``.

    Issues exactly one ``ti.sync()`` before the reads. ``step`` and ``t`` default to 0.
    Always returns the snapshot.
    """
    import taichi as ti

    model = manager._legacy_model

    ti.sync()

    phis_np: np.ndarray = model.phis.to_numpy()

    c_np: np.ndarray | None = model.c.to_numpy() if hasattr(model, "c") else None
    c_i_np: np.ndarray | None = model.c_i.to_numpy() if hasattr(model, "c_i") else None
    T_np: np.ndarray | None = model.T.to_numpy() if hasattr(model, "T") else None

    phis_rates_np: np.ndarray | None = (
        model.phis_rates.to_numpy() if hasattr(model, "phis_rates") else None
    )
    # The storage field is antitrapping_current; the archive key stays ``antitrapping``.
    antitrapping_np: np.ndarray | None = (
        model.antitrapping_current.to_numpy() if hasattr(model, "antitrapping_current") else None
    )
    energy_density_np: np.ndarray | None = (
        model.energy_density.to_numpy() if hasattr(model, "energy_density") else None
    )

    cfg = manager.cfg
    if hasattr(model, "dt") and hasattr(model.dt, "dtype"):
        dt_val: float = float(model.dt[None])
    else:
        dt_val = float(cfg.time.dt)

    step_val: int = step if step is not None else 0
    t_val: float = t if t is not None else 0.0

    kernel_args: dict[str, Any] = {}
    legacy_dict: dict[str, Any] = getattr(model, "dictionary", {})
    for key in _KERNEL_ARG_KEYS:
        if key in legacy_dict:
            val = legacy_dict[key]
            if isinstance(val, (int, float, bool, str)):
                kernel_args[key] = val

    snapshot = DebugSnapshot(
        phis=phis_np,
        c=c_np,
        c_i=c_i_np,
        T=T_np,
        phis_rates=phis_rates_np,
        antitrapping=antitrapping_np,
        energy_density=energy_density_np,
        step=step_val,
        t=t_val,
        dt=dt_val,
        kernel_args=kernel_args,
    )

    write_to_disk: bool = (path is not None) and (not in_memory)
    if write_to_disk:
        _write_npz(Path(path), snapshot, label=label)

    return snapshot


def load_state(path: str | Path) -> DebugSnapshot:
    """Load a :class:`DebugSnapshot` written by :func:`dump_state` (``.npz`` suffix optional).

    Raises:
        FileNotFoundError: no such archive.
        ValueError: ``schema_version`` missing or not 1.
    """
    p = Path(path)
    p_check = p if p.suffix.lower() == ".npz" else Path(str(p) + ".npz")
    if p_check.exists():
        p = p_check
    elif not p.exists():
        raise FileNotFoundError(f"load_state: file not found: {p}")

    with np.load(p, allow_pickle=False) as arc:
        if "schema_version" not in arc:
            raise ValueError(
                f"schema_version key missing from archive '{p}'. "
                "This archive may not have been written by dump_state."
            )
        version = int(np.asarray(arc["schema_version"]).flat[0])
        if version != _SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version={version} in '{p}'. "
                f"This reader only supports schema_version={_SCHEMA_VERSION}."
            )

        def _load_optional(key: str) -> np.ndarray | None:
            if key in arc:
                return np.array(arc[key])
            return None

        phis = np.array(arc["phis"])
        c = _load_optional("c")
        c_i = _load_optional("c_i")
        T = _load_optional("T")
        phis_rates = _load_optional("debug:phis_rates")
        antitrapping = _load_optional("debug:antitrapping")
        energy_density = _load_optional("debug:energy_density")

        step = int(np.asarray(arc["step"]).flat[0]) if "step" in arc else 0
        t = float(np.asarray(arc["t"]).flat[0]) if "t" in arc else 0.0
        dt = float(np.asarray(arc["dt"]).flat[0]) if "dt" in arc else 0.0

        kernel_args: dict[str, Any] = {}
        if "debug:kernel_args" in arc:
            try:
                raw = str(np.asarray(arc["debug:kernel_args"]))
                kernel_args = json.loads(raw)
            except (json.JSONDecodeError, TypeError) as exc:
                warnings.warn(
                    f"load_state: could not decode 'debug:kernel_args' blob "
                    f"in '{p}': {exc}. kernel_args will be empty.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    return DebugSnapshot(
        phis=phis,
        c=c,
        c_i=c_i,
        T=T,
        phis_rates=phis_rates,
        antitrapping=antitrapping,
        energy_density=energy_density,
        step=step,
        t=t,
        dt=dt,
        kernel_args=kernel_args,
    )


def _write_npz(path: Path, snapshot: DebugSnapshot, label: str = "") -> None:
    """Write ``snapshot`` as a handoff-compatible ``.npz`` plus ``debug:`` keys."""
    spatial_shape = snapshot.phis.shape[:-1]
    dims_arr = np.array(spatial_shape, dtype=np.int32)

    arrays: dict[str, np.ndarray] = {
        "schema_version": np.int32(_SCHEMA_VERSION),
        "dims": dims_arr,
        "phis": snapshot.phis,
        "step": np.int64(snapshot.step),
        "t": np.float64(snapshot.t),
        "dt": np.float64(snapshot.dt),
    }

    if snapshot.c is not None:
        arrays["c"] = snapshot.c
    if snapshot.c_i is not None:
        arrays["c_i"] = snapshot.c_i
    if snapshot.T is not None:
        arrays["T"] = snapshot.T

    if snapshot.phis_rates is not None:
        arrays["debug:phis_rates"] = snapshot.phis_rates
    if snapshot.antitrapping is not None:
        arrays["debug:antitrapping"] = snapshot.antitrapping
    if snapshot.energy_density is not None:
        arrays["debug:energy_density"] = snapshot.energy_density
    if label:
        arrays["debug:label"] = np.array(label)

    if snapshot.kernel_args:
        arrays["debug:kernel_args"] = np.array(json.dumps(snapshot.kernel_args))

    np.savez(path, **arrays)


__all__ = ["DebugSnapshot", "dump_state", "load_state"]
