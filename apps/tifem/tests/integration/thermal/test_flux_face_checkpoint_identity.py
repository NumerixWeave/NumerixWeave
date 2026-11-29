"""Restart validation for the resolved exterior heat-flux faces."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from _helpers.thermal_steps import observe_thermal_step

from tifem.Sim_managers.strategies.checkpoint import (
    CheckpointLayout,
    CheckpointManager,
    wire_identity,
)
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_spec = importlib.util.spec_from_file_location(
    "_partial_thermal_fixture", Path(__file__).with_name("test_partial_thermal_support.py")
)
assert _spec is not None and _spec.loader is not None
fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixture)
pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")
LEGACY = Path(__file__).resolve().parents[2] / "fixtures/material_domain_thermal/legacy_checkpoints"


def _configure(root, partial, *, checkpoint=False, restart=None, rebind=False):
    root.mkdir(parents=True, exist_ok=True)
    mesh = fixture._heat_flux_mesh(root, partial=partial)
    if rebind:
        lines = mesh.read_text().splitlines()
        inlet = lines.index("*NSET, NSET=inlet")
        outlet = lines.index("*NSET, NSET=outlet")
        lines[inlet + 1] = lines[outlet + 1]
        mesh.write_text("\n".join(lines) + "\n")
    path = root / "loaded.yaml"
    fixture._heat_flux_config(
        path,
        mesh,
        partial=partial,
        permute=restart is not None,
        steps=2 if checkpoint else 4,
        scheme="explicit",
        restart=restart,
        checkpoint=checkpoint,
    )
    return path, mesh


def _state(manager):
    return {
        name: getattr(manager, name).to_numpy()
        for name in ("Temperature", "Temperature0", "dTemperature", "T_GP", "Heat_Source")
    }


def _must_refuse_before_upload(
    manager, monkeypatch, match="Checkpoint layout mismatch for thermal_flux_faces"
):
    accepted = _state(manager)

    def unexpected_upload(*args, **kwargs):
        raise AssertionError("unverified thermal face identity reached upload")

    monkeypatch.setattr(CheckpointManager, "_upload_state", unexpected_upload)
    with (
        observe_thermal_step(callsites=True) as observed,
        pytest.raises(ValueError, match=match),
    ):
        manager.strategy._checkpoint_load()
    assert observed.get("from_numpy", 0) == 0
    for name, value in _state(manager).items():
        np.testing.assert_array_equal(value, accepted[name], err_msg=name)


@pytest.mark.parametrize("partial", [False, True])
def test_flux_checkpoint_rejects_same_named_exterior_face_rebinding(tmp_path, monkeypatch, partial):
    path, _ = _configure(tmp_path / "writer", partial, checkpoint=True)
    writer = UnifiedSimManager(config_path=path)
    writer.run()
    checkpoint = tmp_path / "writer/checkpoints"
    metadata = json.loads((checkpoint / "step_00000001/metadata.json").read_text())
    first = dict(metadata["identity"])
    faces = first.pop("thermal_flux_faces")
    assert faces[0] == {
        "region": "inlet",
        "faces": [{"owner_element": 0, "node_ids": [0, 1, 2, 3]}],
    }
    path, _ = _configure(tmp_path / "reader", partial, restart=checkpoint, rebind=True)
    reader = UnifiedSimManager(config_path=path)
    other = wire_identity(
        CheckpointLayout.from_components(reader.config, reader.components).identity
    )
    changed = other.pop("thermal_flux_faces")
    assert first == other
    assert faces[1] == changed[1]
    assert changed[0] == {"region": "inlet", "faces": changed[1]["faces"]}
    assert changed[0]["faces"][0]["owner_element"] == (4 if partial else 2)
    _must_refuse_before_upload(reader, monkeypatch)


@pytest.mark.parametrize("partial", [False, True])
def test_flux_checkpoint_rejects_authentic_unverifiable_archive(tmp_path, monkeypatch, partial):
    old = LEGACY / ("flux_face_compact" if partial else "flux_face_full")
    archive = tmp_path / "old/step_00000001"
    archive.mkdir(parents=True)
    shutil.copyfile(old / "metadata.json", archive / "metadata.json")
    shutil.copyfile(old / "fields.npz.data", archive / "fields.npz")
    path, _ = _configure(tmp_path / "reader", partial, restart=archive.parent)
    reader = UnifiedSimManager(config_path=path)
    layout = CheckpointLayout.from_components(reader.config, reader.components)
    actual = wire_identity(layout.identity)
    faces = actual.pop("thermal_flux_faces")
    metadata = json.loads((archive / "metadata.json").read_text())
    archived = wire_identity(metadata["identity"])
    # The archive predates the boundary/solver hash split and carries one combined hash; the
    # rest of its identity matches, so the missing flux faces are what is refused.
    assert "route_hash" in archived and "boundary_hash" not in archived
    del archived["route_hash"], actual["boundary_hash"], actual["solver_hash"]
    assert actual == archived
    _must_refuse_before_upload(reader, monkeypatch)

    # With matching flux faces the combined hash itself cannot be verified.
    metadata["identity"]["thermal_flux_faces"] = faces
    (archive / "metadata.json").write_text(json.dumps(metadata))
    _must_refuse_before_upload(
        reader, monkeypatch, match="written by an earlier revision of this work"
    )
