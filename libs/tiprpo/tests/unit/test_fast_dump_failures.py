"""A dump lists a step only when its files are written, and a failed write stops the run."""

from __future__ import annotations

import json
import subprocess
import sys
import threading

import numpy as np
import pytest

from tiprpo.post import fast_dump

XYZ = np.arange(24, dtype=np.float64).reshape(8, 3)
CONNECTIVITY = np.arange(8, dtype=np.int32).reshape(1, 8)
FIELDS = ("displacement", "velocity")
WAIT_S = 30.0  # only reached when the writer thread is stuck


def _open(root, use_async, **options):
    writer = fast_dump.FastDumpManager(root, use_async=use_async, **options)
    writer.write_mesh_once(XYZ, CONNECTIVITY)
    return writer


def _step(writer, step):
    writer.begin_step(step, time=float(step))
    for name in FIELDS:
        writer.dump_field(np.full((8, 3), float(step)), name)
    writer.end_step()


def _steps(root):
    return json.loads((root / "manifest.json").read_text())["steps"]


def _fail_field(monkeypatch, step, name="displacement"):
    """The write of field ``name`` of ``step`` fails as on a full disk."""
    original = fast_dump._atomic_to_file

    def write(path, data):
        if path.parent.name == f"step_{step:06d}" and path.name == f"{name}.bin":
            raise OSError("disk full")
        original(path, data)

    monkeypatch.setattr(fast_dump, "_atomic_to_file", write)


def _raises_disk_full(use_async):
    """What a failed write raises: the error itself, or the error of the writer thread."""
    if use_async:
        return pytest.raises(RuntimeError, match="async dump writer failed")
    return pytest.raises(OSError, match="disk full")


def test_a_slow_writer_never_lists_a_step_before_its_files(tmp_path, monkeypatch):
    """The writer is held at the manifest of step 1 until step 2 is queued as a whole."""
    held, release = threading.Event(), threading.Event()
    published = []
    original = fast_dump._atomic_write_json

    def write(path, data, indent=None):
        if path.name == "manifest.json" and threading.current_thread() is writer.th:
            if data["steps"] == [1]:
                held.set()
                assert release.wait(WAIT_S)
            expected = {f"{name}.bin" for name in FIELDS} | {"meta.json"}
            for step in data["steps"]:
                files = {path.name for path in (tmp_path / f"step_{step:06d}").iterdir()}
                assert files == expected, (data["steps"], files)
            original(path, data, indent=indent)
            published.append(_steps(tmp_path))
            return
        original(path, data, indent=indent)

    # Room for all writes of one step, so that only the event holds the writer.
    writer = fast_dump.FastDumpManager(tmp_path, use_async=True, buffer_size=16)
    monkeypatch.setattr(fast_dump, "_atomic_write_json", write)
    try:
        writer.write_mesh_once(XYZ, CONNECTIVITY)
        _step(writer, 1)
        assert held.wait(WAIT_S)
        _step(writer, 2)
    finally:
        release.set()
        writer.close()
    assert published == [[], [1], [1, 2]]


def test_the_queued_metadata_does_not_change_with_the_caller_s(tmp_path):
    gate = threading.Event()
    writer = fast_dump.FastDumpManager(tmp_path, use_async=True, buffer_size=4)
    try:
        writer._worker.submit(lambda: gate.wait(WAIT_S))
        data = {"steps": [1]}
        writer._dump_json(tmp_path / "data.json", data)
        data["steps"].append(2)
    finally:
        gate.set()
        writer.close()
    assert json.loads((tmp_path / "data.json").read_text()) == {"steps": [1]}


@pytest.mark.parametrize("name", FIELDS)
@pytest.mark.parametrize("use_async", [False, True])
def test_a_failed_field_write_stops_the_run_and_the_step_is_not_listed(
    tmp_path, monkeypatch, use_async, name
):
    _fail_field(monkeypatch, 2, name)
    writer = _open(tmp_path, use_async)
    _step(writer, 1)
    with _raises_disk_full(use_async) as error:
        _step(writer, 2)
        writer.wait()
    if use_async:
        assert isinstance(error.value.__cause__, OSError)
    # A caller that goes on is refused each time, also after the disk has room again.
    monkeypatch.undo()
    for call in (writer.end_step, lambda: writer.dump_field(XYZ, "late"), lambda: _step(writer, 3)):
        with pytest.raises(RuntimeError, match="failed"):
            call()
    writer.close()
    assert _steps(tmp_path) == [1]
    assert not (tmp_path / "step_000002" / "meta.json").exists()
    assert not (tmp_path / "step_000003").exists()


@pytest.mark.parametrize("call", ["begin_step", "dump_field", "end_step", "wait", "close"])
def test_the_next_call_raises_the_failure_of_the_writer_thread(tmp_path, monkeypatch, call):
    _fail_field(monkeypatch, 1)
    writer = _open(tmp_path, True)
    writer.begin_step(1)
    writer.dump_field(XYZ, "displacement")
    writer.q.join()  # the write has failed by now
    calls = {
        "begin_step": lambda: writer.begin_step(2),
        "dump_field": lambda: writer.dump_field(XYZ, "velocity"),
        "end_step": writer.end_step,
        "wait": writer.wait,
        "close": writer.close,
    }
    with _raises_disk_full(True):
        calls[call]()
    writer.close()  # raised once, so closing afterwards is quiet
    assert _steps(tmp_path) == []


@pytest.mark.parametrize("use_async", [False, True])
def test_a_failed_mesh_write_is_not_declared_written(tmp_path, monkeypatch, use_async):
    original = fast_dump._atomic_to_file

    def write(path, data):
        if path.name == "conn.bin":
            raise OSError("disk full")
        original(path, data)

    monkeypatch.setattr(fast_dump, "_atomic_to_file", write)
    writer = fast_dump.FastDumpManager(tmp_path, use_async=use_async)
    with _raises_disk_full(use_async):
        writer.write_mesh_once(XYZ, CONNECTIVITY)
        writer.wait()
    writer.close()
    assert json.loads((tmp_path / "manifest.json").read_text())["mesh_written"] is False


@pytest.mark.parametrize("dumper", ["mesh", "voxel"])
def test_a_failed_write_does_not_replace_the_error_that_ends_the_block(
    tmp_path, monkeypatch, dumper
):
    def fail(path, data):
        raise OSError("disk full")

    monkeypatch.setattr(fast_dump, "_atomic_to_file", fail)
    with pytest.raises(ValueError, match="the solver diverged") as error:
        if dumper == "mesh":
            with fast_dump.FastDumpManager(tmp_path) as writer:
                writer.begin_step(1)
                writer.dump_field(XYZ, "displacement")
                raise ValueError("the solver diverged")
        else:
            with fast_dump.VoxelFieldDumper(tmp_path) as writer:
                writer._put_array(tmp_path / "damage.bin", XYZ)
                raise ValueError("the solver diverged")
    assert any("disk full" in note for note in error.value.__notes__)


def test_a_voxel_step_with_a_failed_field_has_no_metadata(tmp_path, monkeypatch):
    original = fast_dump._atomic_to_file

    def write(path, data):
        if path.name == "damage.bin":
            raise OSError("disk full")
        original(path, data)

    monkeypatch.setattr(fast_dump, "_atomic_to_file", write)
    writer = fast_dump.VoxelFieldDumper(tmp_path, buffer_size=8)
    with _raises_disk_full(True):
        writer.write_step(0, {"damage": XYZ, "stress": XYZ})
        writer.close()
    writer.close()
    assert not (tmp_path / "t000" / "meta.json").exists()


def test_a_program_that_does_not_close_its_writer_ends_with_the_dump_complete(tmp_path):
    program = (
        "import sys\n"
        "import numpy as np\n"
        "from tiprpo.post.fast_dump import FastDumpManager\n"
        "writer = FastDumpManager(sys.argv[1], buffer_size=16)\n"
        "writer.begin_step(1)\n"
        "writer.dump_field(np.zeros((8, 3)), 'displacement')\n"
        "writer.end_step()\n"
    )
    subprocess.run(
        [sys.executable, "-c", program, str(tmp_path / "output")], check=True, timeout=120
    )
    assert _steps(tmp_path / "output") == [1]
    assert (tmp_path / "output" / "step_000001" / "displacement.bin").is_file()
