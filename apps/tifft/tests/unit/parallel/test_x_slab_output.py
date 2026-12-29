"""An x-slab run in one process: its admission by backend and transport, and its shards (bounded
reads, clean-up and the export)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
import tifft_slab_run_programs as prog

import tidist
from tidist.transport import SerialTransport
from tifft.Math import cufft_slabs
from tifft.parallel.export import export_shards, main, read_index
from tifft.parallel.output import SlabOutputManager
from tifft.parallel.runtime import SlabRefused, SlabRun
from tifft.Sim_managers.config.schema import SimConfig

DIMS = (5, 4, 3)


@pytest.fixture
def config(tmp_path):
    output = {"fields": ["stress", "damage", "phase_indicator"]}  # those of _fields()
    return SimConfig.model_validate(prog.deck(tmp_path, "out", DIMS, output=output))


@pytest.fixture
def run(config, monkeypatch):
    """No transform runs in the shard tests, so a CUDA lane needs no cuFFT for them."""
    monkeypatch.setattr(cufft_slabs, "check_cufft_slabs", lambda: None)
    return SlabRun(tidist.serial_context(), config), config


class _Named(SerialTransport):
    """One rank under the name of a device transport."""

    def __init__(self, name):
        super().__init__()
        self._as = name

    def name(self):
        return self._as


@pytest.mark.parametrize("transport", ["nccl", "nccl_native"])
def test_a_device_transport_without_cuda_is_refused_by_name(config, monkeypatch, transport):
    on_cpu = SimpleNamespace(arch=ti.x64)
    monkeypatch.setattr(ti.lang.impl, "current_cfg", lambda: on_cpu)
    with pytest.raises(SlabRefused, match=f"transport '{transport}' moves blocks between GPUs"):
        SlabRun(tidist.init(_Named(transport)), config)


@pytest.mark.parametrize("transport", ["host", "nccl", "nccl_native"])
@pytest.mark.parametrize("missing", [None, "engine", "cufft"])
def test_what_cuda_lacks_is_refused_at_the_admission(config, monkeypatch, transport, missing):
    """Taichi's config says CUDA here, and stand-ins answer for the engine and the libraries."""

    def libraries():
        if missing == "cufft":
            raise RuntimeError("Unable to load cuFFT")

    entry = None if missing == "engine" else object()
    monkeypatch.setattr(cufft_slabs, "_engine_device_buffer", lambda: entry)
    monkeypatch.setattr(cufft_slabs, "check_cufft_libraries", libraries)
    on_cuda = SimpleNamespace(arch=ti.cuda)
    monkeypatch.setattr(ti.lang.impl, "current_cfg", lambda: on_cuda)
    context = tidist.init(_Named(transport))
    if missing is None:
        assert SlabRun(context, config).context.transport_name == transport
        return
    message = {"engine": "runtime.device_buffer", "cufft": "Unable to load cuFFT"}[missing]
    with pytest.raises(SlabRefused, match=message):
        SlabRun(context, config)


def _fields():
    rng = np.random.default_rng(0)
    values = {
        "stress": rng.standard_normal((*DIMS, 3, 3)),
        "damage": rng.random(DIMS),
        "phase_indicator": rng.integers(0, 4, DIMS).astype(np.int32),
    }
    fields = {
        "stress": ti.Matrix.field(3, 3, ti.f64, shape=DIMS),
        "damage": ti.field(ti.f64, shape=DIMS),
        "phase_indicator": ti.field(ti.i32, shape=DIMS),
    }
    for name, field in fields.items():
        field.from_numpy(values[name])
    return values, fields


GRID = SimpleNamespace(dims=DIMS, spacing=(0.5, 0.4, 0.3))


@pytest.mark.parametrize("planes", [0, 2, 9])
def test_a_field_is_read_in_pieces_and_exported_whole(run, tmp_path, planes):
    """Room for less than one plane still reads one plane at a time."""
    slab_run, config = run
    values, fields = _fields()
    plane = 4 * 3 * 9 * 8
    manager = SlabOutputManager(
        slab_run, config.output, grid=GRID, sim_name="cell", chunk_bytes=max(1, planes * plane)
    )
    manager.dump(step=3, fields=fields, grid=GRID, time=0.5)
    manager.finalize()
    assert manager.largest_buffer_bytes == min(max(planes, 1), 5) * plane

    [step] = read_index(tmp_path / "out")["steps"]
    assert (step["step"], step["time"]) == (3, 0.5)
    np.testing.assert_allclose(
        step["fields"]["stress"]["average"], values["stress"].mean(axis=(0, 1, 2)), atol=1e-14
    )
    assert step["fields"]["damage"]["average"] == pytest.approx(values["damage"].mean(), rel=1e-14)
    [path] = export_shards(tmp_path / "out")
    with np.load(path) as exported:
        assert set(exported.files) == set(values)
        for name, want in values.items():
            np.testing.assert_array_equal(exported[name], want)
            assert exported[name].dtype == want.dtype


def _files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_run_replaces_only_the_shards_its_own_index_names(run, tmp_path):
    slab_run, config = run
    out = tmp_path / "out"
    fields = _fields()[1]
    first = SlabOutputManager(slab_run, config.output, grid=GRID, sim_name="cell")
    for step in (0, 1):
        first.dump(step=step, fields=fields, grid=GRID)
    export_shards(out)
    # The earlier run had three ranks. Shards that no index names, an export and what a serial
    # run left are not the business of the next one.
    index = json.loads((out / "shards_index.json").read_text())
    index["x_ranges"] = [[0, 2], [2, 4], [4, 5]]
    (out / "shards_index.json").write_text(json.dumps(index))
    named = {
        f"shards/step_{step:06d}/{name}.rank{rank:04d}.bin"
        for step in (0, 1)
        for name in fields
        for rank in range(3)
    }
    foreign = {
        "notes.txt",
        "manifest.json",
        "cell.pvd",
        "cell_t000009.npz",
        "cell_t000009.vti",
        "other_t000000.npz",
        "_chunks/step_000000/stress.bin",
        "shards/step_000000/stress.rank0003.bin",
        "shards/step_000007/stress.rank0000.bin",
    }
    for name in (named | foreign) - set(_files(out)):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(name.encode())
    before = _files(out)
    assert named | foreign <= set(before)

    # A run that ends before its first dump costs nothing.
    second = SlabOutputManager(slab_run, config.output, grid=GRID, sim_name="cell")
    assert _files(out) == before
    second.dump(step=2, fields=fields, grid=GRID)
    after = _files(out)
    written = {f"shards/step_000002/{name}.rank0000.bin" for name in fields}
    assert set(after) == (set(before) - named) | written
    kept = set(before) - named - {"shards_index.json"}
    assert {name: after[name] for name in kept} == {name: before[name] for name in kept}
    assert not (out / "shards/step_000001").exists()  # empty, unlike that of step 0
    assert [step["step"] for step in read_index(out)["steps"]] == [2]


def test_a_run_without_a_dump_leaves_no_older_result_for_the_export(run, tmp_path):
    slab_run, config = run
    out = tmp_path / "out"
    first = SlabOutputManager(slab_run, config.output, grid=GRID, sim_name="cell")
    first.dump(step=0, fields=_fields()[1], grid=GRID)
    first.finalize()
    before = _files(out)
    second = SlabOutputManager(slab_run, config.output, grid=GRID, sim_name="cell")
    assert _files(out) == before  # a run that fails here never reaches finalize
    second.finalize()
    index = read_index(out)
    assert (index["name"], index["steps"], index["complete"]) == ("cell", [], True)
    assert set(_files(out)) == {"shards_index.json"}
    assert export_shards(out) == []
    second.finalize()
    assert read_index(out) == index


def _foreign(index):
    return json.dumps({**index, "name": "first"})


def _newer(index):
    return json.dumps({**index, "format_version": 99})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_foreign, "belongs to the run 'first'"),
        (_newer, "version 99"),
        (lambda index: "{", "is not a shard index"),
        (lambda index: "[]", "is not a shard index"),
    ],
    ids=["another run", "another version", "broken", "no index"],
)
def test_a_directory_with_the_shards_of_another_run_is_refused(run, tmp_path, change, message):
    slab_run, config = run
    out = tmp_path / "out"
    fields = _fields()[1]
    SlabOutputManager(slab_run, config.output, grid=GRID, sim_name="cell").dump(0, fields, GRID)
    index = out / "shards_index.json"
    index.write_text(change(json.loads(index.read_text())))
    before = _files(out)
    with pytest.raises(SlabRefused, match=message) as refused:
        SlabRun(tidist.serial_context(), config)
    assert "output.directory" in str(refused.value)
    # The other run can also arrive after the admission of this one.
    late = SlabOutputManager(slab_run, config.output, grid=GRID, sim_name="cell")
    with pytest.raises(RuntimeError, match=message):
        late.dump(step=0, fields=fields, grid=GRID)
    assert _files(out) == before


def test_the_directory_is_taken_before_the_first_shard_is_written(run, tmp_path, monkeypatch):
    """A run that dies in its first dump leaves shards, and another run must not mix with them."""
    slab_run, config = run
    manager = SlabOutputManager(slab_run, config.output, grid=GRID, sim_name="cell")

    def full_disk(path, field):
        raise OSError("no space left")

    monkeypatch.setattr(manager, "_write_shard", full_disk)
    with pytest.raises(OSError, match="no space left"):
        manager.dump(step=0, fields=_fields()[1], grid=GRID)
    index = read_index(tmp_path / "out")
    assert (index["name"], index["steps"], index["complete"]) == ("cell", [], False)
    assert export_shards(tmp_path / "out") == []


IDENTITY = {"config.loading": "a", "phases": "b"}


def _dumped(run, steps, identity=IDENTITY):
    slab_run, config = run
    manager = SlabOutputManager(
        slab_run, config.output, grid=GRID, sim_name="cell", identity=identity
    )
    fields = _fields()[1]
    for step in steps:
        manager.dump(step=step, fields=fields, grid=GRID)
    return manager


def _steps(out):
    return [step["step"] for step in read_index(out)["steps"]]


def test_a_restarted_run_keeps_the_shards_from_before_its_checkpoint(run, tmp_path):
    out = tmp_path / "out"
    _dumped(run, range(4)).finalize()
    before = _files(out)
    resumed = _dumped(run, [])
    resumed.plan_resume(2)
    assert _files(out) == before
    resumed.resume()
    # No index names the shards of the later steps any more, so nothing else would remove them.
    assert _steps(out) == [0, 1] and not read_index(out)["complete"]
    kept = {name for name in before if "step_000000" in name or "step_000001" in name}
    assert set(_files(out)) == kept | {"shards_index.json"}
    resumed.dump(step=3, fields=_fields()[1], grid=GRID)
    resumed.finalize()
    assert _steps(out) == [0, 1, 3]
    assert {name: content for name, content in _files(out).items() if name in kept} == {
        name: before[name] for name in kept
    }


def test_only_a_run_with_checkpoints_names_its_identity(run, tmp_path):
    _dumped(run, [0], identity=None)
    assert "identity" not in read_index(tmp_path / "out")


def test_a_restart_into_a_folder_without_shards_starts_an_index(run, tmp_path):
    resumed = _dumped(run, [])
    resumed.plan_resume(2)
    resumed.resume()
    assert _steps(tmp_path / "out") == []


def _change_index(out, **values):
    index = json.loads((out / "shards_index.json").read_text())
    (out / "shards_index.json").write_text(json.dumps({**index, **values}))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda out: _change_index(out, identity=None), "does not say which run"),
        (lambda out: _change_index(out, identity={**IDENTITY, "phases": "c"}),
         "of another run: phases not the same there"),
        (lambda out: _change_index(out, x_ranges=[[0, 3], [3, 5]]), r"x_ranges is \[\[0, 3\]"),
        (lambda out: (out / "shards/step_000001/damage.rank0000.bin").unlink(),
         r"shards/step_000001/damage\.rank0000\.bin is missing"),
        (lambda out: (out / "shards/step_000001/damage.rank0000.bin").write_bytes(b"half"),
         r"damage\.rank0000\.bin holds 4 bytes, expected 480"),
        (lambda out: (out / "dumps_manifest.json").write_text("{}"), "the dumps of a serial run"),
    ],
    ids=["no identity", "another run", "other slabs", "lost shard", "cut shard", "serial dumps"],
)  # fmt: skip
def test_shards_that_cannot_be_continued_are_refused(run, tmp_path, change, message):
    out = tmp_path / "out"
    _dumped(run, range(3))
    change(out)
    before = _files(out)
    with pytest.raises(RuntimeError, match=message):
        _dumped(run, []).plan_resume(2)
    assert _files(out) == before


@pytest.mark.parametrize("fields", [["stress"], ["stress", "damage", "phase_indicator", "strain"]])
def test_shards_with_other_fields_are_not_continued(run, tmp_path, fields):
    slab_run, config = run
    _dumped(run, range(3))
    before = _files(tmp_path / "out")
    other = config.output.model_copy(update={"fields": fields})
    resumed = SlabOutputManager(slab_run, other, grid=GRID, sim_name="cell", identity=IDENTITY)
    with pytest.raises(RuntimeError, match=r"step 0 holds the fields \['damage', 'phase_ind"):
        resumed.plan_resume(2)
    assert _files(tmp_path / "out") == before


def test_the_export_refuses_a_shard_of_the_wrong_size_and_a_foreign_index(run, tmp_path, capsys):
    slab_run, config = run
    out = tmp_path / "out"
    manager = SlabOutputManager(slab_run, config.output, grid=GRID, sim_name="cell")
    manager.dump(step=0, fields=_fields()[1], grid=GRID)
    shard = out / "shards/step_000000/damage.rank0000.bin"
    shard.write_bytes(shard.read_bytes()[:-8])
    with pytest.raises(ValueError, match="holds 472 bytes, expected 480"):
        export_shards(out)
    index = json.loads((out / "shards_index.json").read_text())
    index["format_version"] = 99
    (out / "shards_index.json").write_text(json.dumps(index))
    assert main([str(out)]) == 1
    assert "version 99" in capsys.readouterr().err
