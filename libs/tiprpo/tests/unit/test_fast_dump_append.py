"""Checked raw-v1 append preserves completed output and unrelated files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tiprpo.post import fast_dump

XYZ = np.arange(24, dtype=np.float64).reshape(8, 3)
CONNECTIVITY = np.arange(8, dtype=np.int32).reshape(1, 8)
GAUSS_T = np.linspace(295.0, 305.0, 8).reshape(1, 8)


def _files(root):
    return {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    }


def _open(root, *, use_async=False):
    return fast_dump.FastDumpManager(
        root, delete_existing=False, append_existing=True, use_async=use_async
    )


def _step(writer, step):
    writer.begin_step(step, time=0.05 * (step + 1), dt=0.05)
    writer.dump_field(GAUSS_T, "temperature_gp")
    writer.end_step()


@pytest.fixture
def existing(tmp_path):
    root = tmp_path / "output"
    with fast_dump.FastDumpManager(root, use_async=False) as writer:
        writer.write_mesh_once(XYZ, CONNECTIVITY)
        _step(writer, 1)
    checkpoint = root / "checkpoints" / "step_00000001"
    checkpoint.mkdir(parents=True)
    (checkpoint / "fields.npz").write_bytes(b"checkpoint payload")
    (checkpoint / "metadata.json").write_text("{}")
    (root / "unowned.log").write_bytes(b"owner output")
    return root


@pytest.mark.parametrize("use_async", [False, True])
def test_append_preserves_old_steps_mesh_and_checkpoint(existing, use_async):
    before = _files(existing)
    with _open(existing, use_async=use_async) as writer:
        writer.write_mesh_once(XYZ, CONNECTIVITY)
        _step(writer, 2)
        _step(writer, 4)
    after = _files(existing)
    assert all(after[path] == data for path, data in before.items() if path.name != "manifest.json")
    old = json.loads(before[Path("manifest.json")])
    new = json.loads(after[Path("manifest.json")])
    assert new == {**old, "steps": [1, 2, 4]}
    meta = json.loads(after[Path("step_000004/meta.json")])
    written = fast_dump.FastDumpManager.load_field(existing / "step_000004", "temperature_gp", meta)
    np.testing.assert_array_equal(written, GAUSS_T.astype(np.float32))


@pytest.mark.parametrize("step", [0, 1])
def test_append_rejects_duplicate_or_earlier_step(existing, step):
    before = _files(existing)
    with _open(existing) as writer:
        writer.write_mesh_once(XYZ, CONNECTIVITY)
        with pytest.raises(ValueError, match="new later step"):
            writer.begin_step(step)
    assert _files(existing) == before


@pytest.mark.parametrize("modified", ["positions", "connectivity", "types"])
def test_append_validates_same_sized_mesh_content_before_mutation(existing, modified):
    before = _files(existing)
    xyz = XYZ + 0.25 if modified == "positions" else XYZ
    conn = CONNECTIVITY[:, ::-1] if modified == "connectivity" else CONNECTIVITY
    types = np.array([25 if modified == "types" else 12], dtype=np.uint8)
    with _open(existing) as writer, pytest.raises(ValueError, match="Current mesh differs"):
        writer.write_mesh_once(xyz, conn, types)
    assert _files(existing) == before


@pytest.mark.parametrize(
    "corruption",
    ["manifest", "metadata", "short_field", "unsafe_field", "orphan", "raw_payload_only"],
)
def test_append_rejects_incomplete_or_unsafe_existing_output(existing, corruption):
    if corruption == "manifest":
        manifest = existing / "manifest.json"
        data = json.loads(manifest.read_text())
        data["steps"] = [1, 1]
        manifest.write_text(json.dumps(data))
    elif corruption == "metadata":
        (existing / "step_000001/meta.json").write_text("{")
    elif corruption == "short_field":
        (existing / "step_000001/temperature_gp.bin").write_bytes(b"short")
    elif corruption == "unsafe_field":
        step = existing / "step_000001/meta.json"
        data = json.loads(step.read_text())
        data["fields"]["../../escaped"] = data["fields"]["temperature_gp"]
        step.write_text(json.dumps(data))
    else:
        orphan = existing / "step_000002"
        orphan.mkdir()
        if corruption == "orphan":
            (orphan / "meta.json").write_text("{}")
        else:
            (orphan / "temperature_gp.bin").write_bytes(b"uncommitted raw output")
    before = _files(existing)
    with pytest.raises(ValueError, match=r"(?i)raw(?:-v1)? output"):
        _open(existing)
    assert _files(existing) == before


def test_append_rejects_symlink_field_even_with_correct_size(existing, tmp_path):
    field = existing / "step_000001/temperature_gp.bin"
    foreign = tmp_path / "outside.bin"
    foreign.write_bytes(field.read_bytes())
    field.unlink()
    field.symlink_to(foreign)
    before = _files(existing)
    with pytest.raises(ValueError, match="invalid path or size"):
        _open(existing)
    assert field.is_symlink()
    assert _files(existing) == before


@pytest.mark.parametrize("sidecar", [True, False])
def test_append_refuses_numpy_history_without_creating_raw_manifest(tmp_path, sidecar):
    root = tmp_path / "output"
    step = root / "step_00000001"
    step.mkdir(parents=True)
    np.save(step / "temperature_gp.npy", GAUSS_T)
    if sidecar:
        np.savez(step / "metadata.npz", step=1, time=0.1)
    before = _files(root)
    with pytest.raises(ValueError, match=r"Existing NumPy output.*output.format='npz'"):
        _open(root)
    assert _files(root) == before


def test_append_requires_nondestructive_writer(existing):
    before = _files(existing)
    with pytest.raises(ValueError, match="requires delete_existing=False"):
        fast_dump.FastDumpManager(existing, append_existing=True)
    assert _files(existing) == before


@pytest.mark.parametrize("failure", ["payload", "manifest"])
def test_async_append_failure_does_not_publish_partial_step(existing, monkeypatch, failure):
    before = _files(existing)
    writer = _open(existing, use_async=True)
    writer.write_mesh_once(XYZ, CONNECTIVITY)
    if failure == "payload":
        original = fast_dump._atomic_to_file

        def fail_payload(path, data):
            if path.name == "temperature_gp.bin":
                raise OSError("output payload interrupted")
            original(path, data)

        monkeypatch.setattr(fast_dump, "_atomic_to_file", fail_payload)
    else:
        original_manifest = writer._write_append_manifest

        def fail_manifest(manifest):
            if 2 in manifest["steps"]:
                raise OSError("output manifest interrupted")
            original_manifest(manifest)

        monkeypatch.setattr(writer, "_write_append_manifest", fail_manifest)
    _step(writer, 2)
    with pytest.raises(RuntimeError, match="async dump writer failed") as error:
        writer.close()
    assert isinstance(error.value.__cause__, OSError)
    assert _files(existing) == before
    assert not (existing / "step_000002").exists()
    monkeypatch.undo()
    with _open(existing) as retry:
        retry.write_mesh_once(XYZ, CONNECTIVITY)
        _step(retry, 2)
    assert json.loads((existing / "manifest.json").read_text())["steps"] == [1, 2]


def test_async_append_preserves_step_when_manifest_was_already_committed(existing, monkeypatch):
    before = _files(existing)
    writer = _open(existing, use_async=True)
    writer.write_mesh_once(XYZ, CONNECTIVITY)
    original = writer._write_append_manifest

    def interrupt_after_replace(manifest):
        original(manifest)
        raise OSError("interrupted after manifest replace")

    monkeypatch.setattr(writer, "_write_append_manifest", interrupt_after_replace)
    _step(writer, 2)
    with pytest.raises(RuntimeError, match="async dump writer failed"):
        writer.close()
    after = _files(existing)
    assert all(after[name] == data for name, data in before.items() if name.name != "manifest.json")
    assert json.loads((existing / "manifest.json").read_text())["steps"] == [1, 2]
    with _open(existing) as retry:
        retry.write_mesh_once(XYZ, CONNECTIVITY)
        _step(retry, 3)
    assert json.loads((existing / "manifest.json").read_text())["steps"] == [1, 2, 3]


@pytest.mark.parametrize("n_gp", [0, -1, 1.5, True])
def test_append_refuses_invalid_gauss_count_on_empty_root(tmp_path, n_gp):
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="nGP must be a positive integer"):
        fast_dump.FastDumpManager(output, nGP=n_gp, append_existing=True, delete_existing=False)
    assert not output.exists()


@pytest.mark.parametrize("step", [2.5, True])
def test_append_refuses_nonintegral_steps_without_publishing(existing, step):
    before = _files(existing)
    with _open(existing) as writer:
        writer.write_mesh_once(XYZ, CONNECTIVITY)
        with pytest.raises(ValueError, match="step must be an integer"):
            writer.begin_step(step)
    assert _files(existing) == before


def test_append_resumes_after_legacy_writer_closes(tmp_path):
    root = tmp_path / "output"
    with fast_dump.FastDumpManager(root, use_async=False) as legacy:
        legacy.write_mesh_once(XYZ, CONNECTIVITY)
        _step(legacy, 1)
        _step(legacy, 2)
    with pytest.raises(RuntimeError, match="writer is closed"):
        legacy.begin_step(3)
    with _open(root) as resumed:
        resumed.write_mesh_once(XYZ, CONNECTIVITY)
        _step(resumed, 3)
    assert json.loads((root / "manifest.json").read_text())["steps"] == [1, 2, 3]


@pytest.mark.parametrize("kind", ["file", "dir"])
@pytest.mark.parametrize("mode", ["append", "replace"])
def test_leftover_lock_entry_does_not_block_writer(existing, kind, mode):
    lock = existing / ".fast-dump.lock"
    if kind == "file":
        lock.write_text('{"pid": 1}')
    else:
        lock.mkdir()
    if mode == "append":
        with _open(existing) as writer:
            writer.write_mesh_once(XYZ, CONNECTIVITY)
            _step(writer, 2)
        assert json.loads((existing / "manifest.json").read_text())["steps"] == [1, 2]
        assert lock.exists()
    else:
        with fast_dump.FastDumpManager(existing, use_async=False) as writer:
            writer.write_mesh_once(XYZ, CONNECTIVITY)
            _step(writer, 1)
        assert not lock.exists()


def test_legacy_failed_open_keeps_files_and_default_reopen_still_replaces(existing):
    before = _files(existing)
    with pytest.raises(ValueError, match="output folder is not empty"):
        fast_dump.FastDumpManager(existing, use_async=False, delete_existing=False)
    assert _files(existing) == before
    with fast_dump.FastDumpManager(existing, use_async=False):
        assert set(_files(existing)) == {Path("manifest.json")}


def test_mesh_remains_complete_after_initial_manifest_commit_error(tmp_path, monkeypatch):
    root = tmp_path / "output"
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "fields.npz").write_bytes(b"unowned checkpoint")
    (root / "notes.txt").write_text("unowned note")
    before = _files(root)
    with _open(root) as writer:
        original = writer._write_append_manifest

        def interrupt_after_replace(manifest):
            original(manifest)
            raise OSError("interrupted after mesh manifest replace")

        monkeypatch.setattr(writer, "_write_append_manifest", interrupt_after_replace)
        with pytest.raises(OSError, match="after mesh manifest replace"):
            writer.write_mesh_once(XYZ, CONNECTIVITY)
    after = _files(root)
    assert all(after[name] == payload for name, payload in before.items())
    assert json.loads(after[Path("manifest.json")])["mesh_written"] is True
    with _open(root) as resumed:
        resumed.write_mesh_once(XYZ, CONNECTIVITY)
        _step(resumed, 0)
    assert json.loads((root / "manifest.json").read_text())["steps"] == [0]
