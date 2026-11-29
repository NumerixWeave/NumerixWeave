"""Accepted energy checkpoints: atomic round trip, model mismatch, and run deadlines."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from tifft.IOPost.energy_checkpoint import (
    EnergyRunDeadline,
    EnergyRunStopped,
    read_accepted_checkpoint,
    write_accepted_checkpoint,
)
from tisolvers.utils import EnergyVectorSpace


@dataclass
class _Settings:
    history_size: int = 5


def _fixture():
    space = EnergyVectorSpace("grid", "metric", "weights", "symmetric_tensor_3x3", 0.03, 0.5)
    arrays = {
        "mechanical": np.zeros((2, 1, 1, 3, 3)),
        "bulk_damage": np.full((2, 1, 1), 0.2),
        "local_coordinates": np.zeros((2, 1, 1, 6)),
        "interface_damage": np.full((2, 1, 1), 0.1),
        "accepted_macro_strain": np.eye(3) * 0.001,
        "target_macro_strain": np.eye(3) * 0.002,
    }
    anchor = SimpleNamespace(
        identity="accepted-7", parent_identity="accepted-6", history_generation=7
    )
    backend = SimpleNamespace(
        dims=(2, 1, 1),
        model_id="V1_equal_gc_interface",
        vector_space=space,
        anchor=anchor,
        _validate_anchor=lambda x: None,
        export_accepted_state=lambda: arrays,
    )
    return backend, SimpleNamespace(settings=_Settings()), arrays


def test_accepted_checkpoint_roundtrip_and_incompatible_model_rejection(tmp_path):
    backend, solver, arrays = _fixture()
    path = tmp_path / "accepted.npz"
    manifest = {"material": "declared-equal-gc", "geometry": "flat"}
    expected = write_accepted_checkpoint(
        path, backend, model_manifest=manifest, solver=solver, load_index=7, status="accepted"
    )
    metadata, loaded = read_accepted_checkpoint(
        path, profile=backend.model_id, model_manifest=manifest, vector_space=backend.vector_space
    )
    assert metadata == expected and metadata["history_generation"] == 7
    for name, value in arrays.items():
        np.testing.assert_array_equal(loaded[name], value)
    for profile, model in [
        ("legacy_chen21", manifest),
        ("V0_bulk_variational", manifest),
        (backend.model_id, {"material": "different"}),
    ]:
        with pytest.raises(ValueError, match="incompatible"):
            read_accepted_checkpoint(
                path, profile=profile, model_manifest=model, vector_space=backend.vector_space
            )
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, phi=np.zeros(3))
    with pytest.raises(ValueError, match="not an NW energy"):
        read_accepted_checkpoint(
            legacy,
            profile=backend.model_id,
            model_manifest=manifest,
            vector_space=backend.vector_space,
        )


def test_interrupted_checkpoint_preserves_previous_accepted_file(tmp_path, monkeypatch):
    import tifft.IOPost.energy_checkpoint as io

    backend, solver, _ = _fixture()
    path = tmp_path / "accepted.npz"
    kwargs = {"model_manifest": {}, "solver": solver, "load_index": 7, "status": "accepted"}
    write_accepted_checkpoint(path, backend, **kwargs)
    original = path.read_bytes()

    def interrupted(*args, **kwargs):
        raise OSError("interrupted before atomic replacement")

    monkeypatch.setattr(io.os, "replace", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        write_accepted_checkpoint(path, backend, **kwargs)
    assert path.read_bytes() == original
    assert tuple(tmp_path.iterdir()) == (path,)


def test_deadline_stops_at_boundary_and_rejects_short_scheduler_budget():
    now = [10.0]
    deadline = EnergyRunDeadline(
        30.0, scheduler_seconds=100.0, margin_seconds=20.0, clock=lambda: now[0]
    )
    deadline.check()
    now[0] = 40.0
    with pytest.raises(EnergyRunStopped, match="stopped_by_budget"):
        deadline.check()
    for seconds in (29.0, 49.0, float("nan")):
        with pytest.raises(ValueError, match="scheduler"):
            EnergyRunDeadline(30.0, scheduler_seconds=seconds, margin_seconds=20.0)
