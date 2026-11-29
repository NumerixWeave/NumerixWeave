"""``VoxelFieldDumper``: async per-step voxel dumps, atomic writes, backpressure, error surfacing, codec."""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from tiprpo.post.fast_dump import VoxelFieldDumper, _AsyncWriteWorker


def _fields(seed: int = 42) -> dict[str, np.ndarray]:
    """f16 damage + f32 Voigt-6 stress/strain."""
    rng = np.random.default_rng(seed)
    return {
        "damage": rng.random((4, 3, 2)).astype(np.float16),
        "stress_v6": rng.standard_normal((4, 3, 2, 6)).astype(np.float32),
        "strain_v6": rng.standard_normal((4, 3, 2, 6)).astype(np.float32),
    }


def test_async_round_trip_is_bit_identical_with_native_dtypes(tmp_path):
    """async write → close → load_step returns bit-identical arrays."""
    fields0, fields1 = _fields(0), _fields(1)
    with VoxelFieldDumper(tmp_path / "dump") as dumper:
        d0 = dumper.write_step(0, fields0)
        d1 = dumper.write_step(1, fields1, time=0.25)

    assert d0 == tmp_path / "dump" / "t000"
    assert d1 == tmp_path / "dump" / "t001"
    for step_dir, expected in ((d0, fields0), (d1, fields1)):
        back = VoxelFieldDumper.load_step(step_dir)
        assert set(back) == set(expected)
        for name, arr in expected.items():
            assert back[name].dtype == arr.dtype
            np.testing.assert_array_equal(back[name], arr)

    meta = json.loads((d1 / "meta.json").read_text())
    assert meta["step"] == 1
    assert meta["time"] == 0.25
    assert meta["codec"] is None
    assert meta["fields"]["damage"]["dtype"] == "float16"


def test_single_field_fetch_reads_one_file(tmp_path):
    """``load_step(dir, field='damage')`` returns just that array."""
    fields = _fields()
    with VoxelFieldDumper(tmp_path) as dumper:
        step_dir = dumper.write_step(0, fields)

    (step_dir / "stress_v6.bin").unlink()
    (step_dir / "strain_v6.bin").unlink()
    damage = VoxelFieldDumper.load_step(step_dir, field="damage")
    np.testing.assert_array_equal(damage, fields["damage"])


def test_no_tmp_files_survive_close(tmp_path):
    """atomic tmp-then-rename leaves no ``.tmp`` residue after close."""
    with VoxelFieldDumper(tmp_path) as dumper:
        for step in range(4):
            dumper.write_step(step, _fields(step))
        dumper.write_once("phi0", np.zeros((4, 3, 2), dtype=np.float16))

    leftovers = list(tmp_path.rglob("*.tmp"))
    assert leftovers == []
    for step in range(4):
        assert (tmp_path / f"t{step:03d}" / "meta.json").exists()


def test_sync_mode_round_trip(tmp_path):
    """``use_async=False`` writes inline with the same layout."""
    fields = _fields()
    dumper = VoxelFieldDumper(tmp_path, use_async=False)
    step_dir = dumper.write_step(7, fields)
    dumper.close()  # no-op without a worker

    assert step_dir == tmp_path / "t007"
    back = VoxelFieldDumper.load_step(step_dir)
    for name, arr in fields.items():
        np.testing.assert_array_equal(back[name], arr)


def test_write_once_writes_exactly_once(tmp_path):
    """``write_once`` skips repeat calls (session and on-disk)."""
    damage = _fields()["damage"]
    with VoxelFieldDumper(tmp_path) as dumper:
        assert dumper.write_once("damage", damage) is True
        assert dumper.write_once("damage", np.ones_like(damage)) is False

    np.testing.assert_array_equal(VoxelFieldDumper.load_once(tmp_path, "damage"), damage)

    with VoxelFieldDumper(tmp_path) as dumper2:
        assert dumper2.write_once("damage", np.ones_like(damage)) is False
    np.testing.assert_array_equal(VoxelFieldDumper.load_once(tmp_path, "damage"), damage)


def test_backpressure_blocks_producer_instead_of_dropping():
    """a full bounded queue blocks ``submit`` (backpressure)."""
    gate = threading.Event()
    started = threading.Event()
    ran = []

    def gated_job():
        started.set()
        gate.wait()

    worker = _AsyncWriteWorker(buffer_size=2, error_mode="raise")
    try:
        worker.submit(gated_job)
        assert started.wait(2.0), "worker never picked up the gated job"
        worker.submit(lambda: ran.append(1))
        worker.submit(lambda: ran.append(2))  # queue now at its bound

        unblocked = threading.Event()

        def producer():
            worker.submit(lambda: ran.append(3))  # must block: queue is full
            unblocked.set()

        t = threading.Thread(target=producer)
        t.start()
        assert not unblocked.wait(0.3), "submit returned although the bounded queue was full"
        gate.set()
        assert unblocked.wait(5.0), "submit never unblocked after the worker drained"
        t.join(timeout=5.0)
    finally:
        gate.set()
        worker.close()
    assert ran == [1, 2, 3]


def test_worker_exception_surfaces_on_close(tmp_path):
    """an exception raised on the writer thread re-raises at close."""
    dumper = VoxelFieldDumper(tmp_path)

    def boom():
        raise OSError("disk on fire")

    assert dumper._worker is not None
    dumper._worker.submit(boom)
    with pytest.raises(RuntimeError, match="async dump writer failed"):
        dumper.close()


def test_worker_exception_surfaces_on_next_write(tmp_path):
    """a worker error surfaces from the next ``write_step``."""
    dumper = VoxelFieldDumper(tmp_path)

    def boom():
        raise OSError("disk on fire")

    assert dumper._worker is not None
    dumper._worker.submit(boom)
    dumper._worker.q.join()  # error is now recorded on the worker
    with pytest.raises(RuntimeError, match="async dump writer failed"):
        dumper.write_step(0, {"a": np.zeros(2, dtype=np.float32)})
    dumper.close()  # surfaced once — close succeeds afterwards


def test_codec_round_trip_and_meta(tmp_path):
    """opt-in blosc-zstd codec round-trips bit-identically."""
    pytest.importorskip("numcodecs")
    arr = np.full((16, 16, 4, 6), 1.5, dtype=np.float32)  # highly compressible
    with VoxelFieldDumper(tmp_path, codec="blosc-zstd") as dumper:
        step_dir = dumper.write_step(0, {"stress_v6": arr})

    meta = json.loads((step_dir / "meta.json").read_text())
    assert meta["codec"] == {"name": "blosc", "cname": "zstd", "clevel": 5, "shuffle": "byte"}
    assert (step_dir / "stress_v6.bin").stat().st_size < arr.nbytes

    back = VoxelFieldDumper.load_step(step_dir, field="stress_v6")
    assert back.dtype == np.float32
    np.testing.assert_array_equal(back, arr)


def test_unknown_codec_rejected(tmp_path):
    """an unsupported codec name fails fast at construction."""
    with pytest.raises(ValueError, match="codec"):
        VoxelFieldDumper(tmp_path, codec="lzma")


def test_taichi_style_fields_are_materialized_on_caller_thread(tmp_path):
    """objects with ``.to_numpy()`` are snapshotted before enqueue."""

    class FakeTaichiField:
        def __init__(self, arr):
            self.arr = arr

        def to_numpy(self):
            return self.arr

    backing = np.arange(24, dtype=np.float32).reshape(4, 3, 2)
    snapshot = backing.copy()
    with VoxelFieldDumper(tmp_path) as dumper:
        step_dir = dumper.write_step(0, {"phi": FakeTaichiField(backing)})
        backing[:] = -1.0  # sim thread keeps mutating after the enqueue

    np.testing.assert_array_equal(VoxelFieldDumper.load_step(step_dir, field="phi"), snapshot)
