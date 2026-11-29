"""Atomic accepted-state checkpoints for the opt-in V0/V1 energy pilot.

Full fields are exported only here; optimizer snapshots and Chen21 histories are not restart payloads.
"""

import json
import math
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

SCHEMA = "nw-energy-accepted-v1"
FIELDS = (
    "mechanical",
    "bulk_damage",
    "local_coordinates",
    "interface_damage",
    "accepted_macro_strain",
    "target_macro_strain",
)


class EnergyRunStopped(RuntimeError):
    """A configured internal deadline was reached at an evaluation boundary."""


class EnergyRunDeadline:
    def __init__(
        self, seconds, *, scheduler_seconds=None, margin_seconds=120.0, clock=time.monotonic
    ):
        if not math.isfinite(seconds) or seconds <= 0.0:
            raise ValueError("internal time budget must be finite and positive")
        if not math.isfinite(margin_seconds) or margin_seconds <= 0.0:
            raise ValueError("scheduler margin must be finite and positive")
        if scheduler_seconds is not None and (
            not math.isfinite(scheduler_seconds)
            or scheduler_seconds <= margin_seconds
            or seconds > scheduler_seconds - margin_seconds
        ):
            raise ValueError("scheduler budget must exceed internal budget plus its margin")
        self.clock, self.started = clock, clock()
        self.seconds = float(seconds)

    def check(self):
        if self.clock() - self.started >= self.seconds:
            raise EnergyRunStopped("stopped_by_budget")


def _validate_arrays(arrays, dims):
    shapes = {
        "mechanical": (*dims, 3, 3),
        "bulk_damage": dims,
        "local_coordinates": (*dims, 6),
        "interface_damage": dims,
        "accepted_macro_strain": (3, 3),
        "target_macro_strain": (3, 3),
    }
    if set(arrays) != set(FIELDS):
        raise ValueError("checkpoint fields do not match the energy history schema")
    for name, shape in shapes.items():
        value = arrays[name]
        if value.dtype != np.float64 or value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError(f"checkpoint {name} must have finite FP64 shape {shape}")
    for name in ("bulk_damage", "interface_damage"):
        if np.any(arrays[name] < 0.0) or np.any(arrays[name] > 1.0):
            raise ValueError(f"checkpoint {name} lies outside [0, 1]")
    for name in ("mechanical", "accepted_macro_strain", "target_macro_strain"):
        if not np.allclose(arrays[name], np.swapaxes(arrays[name], -1, -2), rtol=0.0, atol=1e-14):
            raise ValueError(f"checkpoint {name} is not symmetric")


def write_accepted_checkpoint(
    path, backend, *, model_manifest, solver, load_index, status, accepted_summary=None
):
    """Durably replace one file only after the entire accepted payload is written."""
    if status not in {"accepted", "stopped_by_budget", "failed", "completed_target"}:
        raise ValueError("unsupported checkpoint run status")
    if isinstance(load_index, bool) or not isinstance(load_index, int) or load_index < 0:
        raise ValueError("accepted load index must be a nonnegative integer")
    backend._validate_anchor(backend.anchor)
    arrays = backend.export_accepted_state()
    _validate_arrays(arrays, backend.dims)
    if accepted_summary is not None:
        if (
            accepted_summary.get("index") != load_index
            or accepted_summary.get("history_generation") != backend.anchor.history_generation
            or accepted_summary.get("physical_commit") is not True
        ):
            raise ValueError("accepted summary disagrees with checkpoint state")
        accepted_summary = dict(
            accepted_summary,
            bulk_damage_max=float(arrays["bulk_damage"].max()),
            interface_damage_max=float(arrays["interface_damage"].max()),
        )
    metadata = {
        "schema": SCHEMA,
        "profile": backend.model_id,
        "cap_policy": "none",
        "constituent_split": "full_scalar",
        "dims": list(backend.dims),
        "anchor_id": backend.anchor.identity,
        "parent_id": backend.anchor.parent_identity,
        "history_generation": backend.anchor.history_generation,
        "vector_space": asdict(backend.vector_space),
        "model_manifest": model_manifest,
        "load_index": load_index,
        "status": status,
        "accepted_summary": accepted_summary,
        "solver_class": f"{type(solver).__module__}.{type(solver).__qualname__}",
        "solver_settings": asdict(solver.settings),
        "preconditioner_class": (
            None
            if getattr(solver, "preconditioner", None) is None
            else f"{type(solver.preconditioner).__module__}.{type(solver.preconditioner).__qualname__}"
        ),
    }
    encoded = json.dumps(metadata, sort_keys=True, allow_nan=False)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            np.savez(stream, metadata=np.array(encoded), **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return metadata


def read_accepted_checkpoint(path, *, profile, model_manifest, vector_space):
    """Reject legacy/different-profile restarts; return copied accepted arrays."""
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != {"metadata", *FIELDS}:
            raise ValueError("not an NW energy accepted-state checkpoint")
        metadata = json.loads(str(source["metadata"].item()))
        arrays = {name: source[name].copy() for name in FIELDS}
    expected_manifest = json.loads(json.dumps(model_manifest, sort_keys=True, allow_nan=False))
    if (
        metadata.get("schema") != SCHEMA
        or metadata.get("profile") != profile
        or profile not in ("V0_bulk_variational", "V1_equal_gc_interface")
        or metadata.get("cap_policy") != "none"
        or metadata.get("constituent_split") != "full_scalar"
        or metadata.get("model_manifest") != expected_manifest
        or metadata.get("vector_space") != asdict(vector_space)
    ):
        raise ValueError("incompatible energy checkpoint model, metric, or history schema")
    dims = tuple(metadata["dims"])
    if len(dims) != 3 or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in dims):
        raise ValueError("invalid checkpoint grid")
    for name in ("load_index", "history_generation"):
        value = metadata.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid checkpoint {name}")
    _validate_arrays(arrays, dims)
    if profile == "V0_bulk_variational" and np.any(arrays["interface_damage"] != 0.0):
        raise ValueError("V0 checkpoint cannot carry interface history")
    return metadata, arrays
