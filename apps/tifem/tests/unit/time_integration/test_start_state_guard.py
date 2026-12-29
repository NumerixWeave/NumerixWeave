"""``StartStateGuard`` restores the start state bitwise from device clones it then frees.

The guard clones every field into one ``FieldsBuilder`` tree, compares on the device and copies
back only the fields whose bits changed; ``restore`` destroys the tree, so the program's SNode
tree count in use returns to its value before ``take``, also when the evaluation or the
comparison raises, and a failed placement leaves no pending builder behind. On CUDA the guard
clones only when the device keeps its free-memory margin afterwards, and otherwise keeps host
copies. The arch-specific tests fake the arch the guard sees and its free-memory reading, so they
hold on whichever backend the session runs (``TI_ARCH`` overrides the fixture's ``arch=ti.cpu``).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tifem.Sim_managers.strategies import _initial_state
from tifem.Sim_managers.strategies._initial_state import StartStateGuard, clone_margin_bytes
from tisolvers.utils import snode_trees

GIB = 1 << 30

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")


def _fields():
    """Fields of every layout the guard sees, filled with values that need bit-exact handling."""
    import taichi as ti

    builder = ti.FieldsBuilder()
    a = ti.field(ti.f64)
    b = ti.Vector.field(3, ti.f64)
    builder.dense(ti.i, 4).place(a, b)
    builder.finalize()
    fields = {
        "scalar_f64": a,
        "vector_f64": b,
        "matrix_f64": ti.Matrix.field(2, 3, ti.f64, shape=(2, 2)),
        "scalar_f32": ti.field(ti.f32, shape=5),
        "scalar_i32": ti.field(ti.i32, shape=(2, 3)),
        "zero_d": ti.field(ti.f64, shape=()),
    }
    rng = np.random.default_rng(7)
    a.from_numpy(np.array([0.0, -0.0, np.nan, 1.5]))
    b.from_numpy(rng.standard_normal((4, 3)))
    fields["matrix_f64"].from_numpy(rng.standard_normal((2, 2, 2, 3)))
    fields["scalar_f32"].from_numpy(rng.standard_normal(5).astype(np.float32))
    fields["scalar_i32"].from_numpy(np.arange(6, dtype=np.int32).reshape(2, 3))
    fields["zero_d"][None] = 3.25
    return fields


def _bytes(fields):
    return {name: field.to_numpy().tobytes() for name, field in fields.items()}


def test_restore_writes_back_exactly_the_changed_fields_and_frees_the_tree():
    fields = _fields()
    before = _bytes(fields)
    trees_before = snode_trees.snode_trees_in_use()

    guard = StartStateGuard(fields.values())
    guard.take()
    assert snode_trees.snode_trees_in_use() == trees_before + 1

    a = fields["scalar_f64"].to_numpy()
    a[0] = -0.0  # a sign-bit change only: equal as a value, different as bytes
    fields["scalar_f64"].from_numpy(a)
    fields["matrix_f64"][1, 0][1, 2] = 99.0
    fields["scalar_i32"][1, 1] = -4
    fields["zero_d"][None] = 0.0

    assert guard.restore() == 4
    assert _bytes(fields) == before
    assert snode_trees.snode_trees_in_use() == trees_before


def test_an_untouched_state_writes_nothing_back():
    fields = _fields()
    before = _bytes(fields)
    guard = StartStateGuard(fields.values())
    guard.take()
    assert guard.restore() == 0
    assert _bytes(fields) == before


def test_kept_fields_keep_their_new_values():
    fields = _fields()
    guard = StartStateGuard(fields.values(), keep=(fields["scalar_f32"], None))
    guard.take()
    fields["scalar_f32"][0] = 123.0
    fields["vector_f64"][2] = [1.0, 2.0, 3.0]
    assert guard.restore() == 1
    assert fields["scalar_f32"][0] == 123.0


def test_transient_bytes_are_one_clone_and_one_flag_per_guarded_field():
    fields = _fields()
    guard = StartStateGuard(fields.values(), keep=(fields["scalar_i32"],))
    payload = 4 * 8 + 4 * 3 * 8 + 2 * 2 * 6 * 8 + 5 * 4 + 1 * 8
    assert guard.transient_device_bytes == payload + 4 * 5


def test_a_second_take_reuses_the_freed_slot():
    fields = _fields()
    guard = StartStateGuard(fields.values())
    guard.take()
    guard.restore()
    trees = snode_trees.snode_trees_in_use()
    guard.take()
    guard.release()
    guard.release()
    assert snode_trees.snode_trees_in_use() == trees


def test_without_a_free_tree_slot_the_guard_keeps_host_copies(monkeypatch):
    fields = _fields()
    before = _bytes(fields)
    monkeypatch.setattr(snode_trees, "snode_trees_in_use", lambda: snode_trees.SNODE_TREE_LIMIT)
    guard = StartStateGuard(fields.values())
    assert guard.transient_device_bytes == 0
    guard.take()
    monkeypatch.undo()
    trees = snode_trees.snode_trees_in_use()
    fields["vector_f64"][0] = [5.0, 5.0, 5.0]
    assert guard.restore() == 1
    assert _bytes(fields) == before
    assert snode_trees.snode_trees_in_use() == trees


class _HostDouble:
    """A numpy-backed stand-in with the field interface the host path uses."""

    def __init__(self, values):
        self.values = np.array(values)

    def to_numpy(self):
        return self.values.copy()

    def from_numpy(self, values):
        self.values = np.array(values)


def test_objects_that_are_not_taichi_fields_are_copied_on_the_host():
    fields = _fields()
    double = _HostDouble([1.0, 2.0])
    guard = StartStateGuard([*fields.values(), double])
    guard.take()
    double.values[1] = 7.0
    fields["scalar_f64"][3] = 0.5
    assert guard.restore() == 2
    np.testing.assert_array_equal(double.values, [1.0, 2.0])
    assert fields["scalar_f64"][3] == 1.5


def _on_cuda(monkeypatch, memory):
    """Make the guard see a CUDA runtime whose memory query returns ``memory``."""
    monkeypatch.setattr(_initial_state, "_runtime_arch", lambda: "cuda")
    monkeypatch.setattr(_initial_state, "_cuda_memory_info", lambda: memory)


def test_the_margin_is_a_tenth_of_the_device_but_at_least_one_gib():
    assert clone_margin_bytes(24 * GIB) == int(2.4 * GIB)
    assert clone_margin_bytes(4 * GIB) == GIB


def test_on_cuda_the_guard_keeps_host_copies_when_the_clones_would_crowd_the_device(
    monkeypatch,
):
    fields = _fields()
    before = _bytes(fields)
    guard = StartStateGuard(fields.values())
    total = 24 * GIB
    free = clone_margin_bytes(total) + guard.clone_bytes - 1
    _on_cuda(monkeypatch, (free, total))
    trees = snode_trees.snode_trees_in_use()

    assert guard.transient_device_bytes == 0
    guard.take()
    assert guard.mode == "host"
    assert snode_trees.snode_trees_in_use() == trees
    record = guard.record()
    assert record["mode"] == "host"
    assert record["transient_device_bytes"] == 0
    assert record["clone_bytes"] == guard.clone_bytes
    assert (record["free_device_bytes"], record["total_device_bytes"]) == (free, total)
    assert "free" in record["reason"]
    json.dumps(record)

    fields["vector_f64"][0] = [5.0, 5.0, 5.0]
    assert guard.restore() == 1
    assert _bytes(fields) == before
    assert guard.record()["mode"] == "host"  # the record outlives the restore


def test_on_cuda_the_guard_clones_when_the_device_keeps_its_margin(monkeypatch):
    fields = _fields()
    before = _bytes(fields)
    guard = StartStateGuard(fields.values())
    total = 24 * GIB
    _on_cuda(monkeypatch, (clone_margin_bytes(total) + guard.clone_bytes, total))
    trees = snode_trees.snode_trees_in_use()

    assert guard.transient_device_bytes == guard.clone_bytes
    guard.take()
    assert guard.mode == "device"
    assert guard.record()["transient_device_bytes"] == guard.clone_bytes > 0
    assert snode_trees.snode_trees_in_use() == trees + 1
    fields["scalar_i32"][0, 0] = 9
    assert guard.restore() == 1
    assert _bytes(fields) == before
    assert snode_trees.snode_trees_in_use() == trees


def test_on_cuda_an_unknown_free_memory_keeps_host_copies(monkeypatch):
    fields = _fields()
    guard = StartStateGuard(fields.values())
    _on_cuda(monkeypatch, None)
    guard.take()
    assert guard.mode == "host"
    assert guard.record()["free_device_bytes"] is None
    assert guard.restore() == 0


def test_on_the_cpu_the_guard_clones_without_asking_for_device_memory(monkeypatch):
    def refuse():
        raise AssertionError("the CPU path must not query device memory")

    monkeypatch.setattr(_initial_state, "_runtime_arch", lambda: "cpu")
    monkeypatch.setattr(_initial_state, "_cuda_memory_info", refuse)
    fields = _fields()
    guard = StartStateGuard(fields.values())
    guard.take()
    assert guard.mode == "device"
    assert guard.restore() == 0


def test_a_failed_clone_placement_leaves_no_pending_builder(monkeypatch):
    import taichi as ti

    fields = _fields()
    before = _bytes(fields)
    trees = snode_trees.snode_trees_in_use()
    place = _initial_state._place_clone
    placed = []

    def fail_on_the_second(owned, field):
        placed.append(field)
        if len(placed) == 2:
            raise RuntimeError("placement failed")
        return place(owned, field)

    monkeypatch.setattr(_initial_state, "_place_clone", fail_on_the_second)
    guard = StartStateGuard(fields.values())
    with pytest.raises(RuntimeError, match="placement failed"):
        guard.take()
    monkeypatch.undo()
    assert snode_trees.snode_trees_in_use() == trees

    # Taichi refuses every launch while a builder is pending; these would raise.
    probe = ti.field(ti.f64, shape=3)
    probe.from_numpy(np.arange(3.0))
    fields["scalar_f32"].from_numpy(fields["scalar_f32"].to_numpy())
    assert _bytes(fields) == before

    guard.take()
    fields["scalar_f64"][1] = 2.0
    assert guard.restore() == 1
    assert _bytes(fields) == before


def test_the_tree_is_freed_and_the_state_restored_when_the_evaluation_raises():
    fields = _fields()
    before = _bytes(fields)
    trees = snode_trees.snode_trees_in_use()
    guard = StartStateGuard(fields.values())
    guard.take()
    with pytest.raises(RuntimeError, match="evaluation failed"):
        try:
            fields["scalar_i32"][0, 0] = 77
            raise RuntimeError("evaluation failed")
        finally:
            guard.restore()
    assert _bytes(fields) == before
    assert snode_trees.snode_trees_in_use() == trees


def test_the_tree_is_freed_when_the_comparison_raises(monkeypatch):
    from tifem.Sim_managers.strategies import _state_compare_kernels

    fields = _fields()
    trees = snode_trees.snode_trees_in_use()
    guard = StartStateGuard(fields.values())
    guard.take()

    def broken(*_args):
        raise RuntimeError("comparison failed")

    monkeypatch.setattr(_state_compare_kernels, "mark_differences", broken)
    with pytest.raises(RuntimeError, match="comparison failed"):
        guard.restore()
    assert snode_trees.snode_trees_in_use() == trees
    monkeypatch.undo()
    guard.take()
    assert guard.restore() == 0
    assert snode_trees.snode_trees_in_use() == trees


def _block_tidist(monkeypatch):
    """Make every ``import tidist...`` fail, as in an install without the experimental library."""
    import builtins
    import sys

    for name in [n for n in sys.modules if n == "tidist" or n.startswith("tidist.")]:
        monkeypatch.delitem(sys.modules, name)
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "tidist" or name.startswith("tidist."):
            raise ImportError(f"No module named {name!r} (blocked by the test)")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)


def test_the_guard_needs_no_tidist(monkeypatch):
    _block_tidist(monkeypatch)
    fields = _fields()
    before = _bytes(fields)
    guard = StartStateGuard(fields.values())
    guard.take()
    assert guard.mode == "device"
    fields["vector_f64"][1] = [9.0, 9.0, 9.0]
    assert guard.restore() == 1
    assert _bytes(fields) == before


def test_the_cuda_memory_query_needs_no_tidist(monkeypatch):
    """With tidist blocked, the guard still runs the real memory query.

    On a CUDA session the query reads the current context, so the reading is there. On any
    other backend there is no CUDA context, and the guard falls back to host copies, as for any
    unreadable free memory.
    """
    on_cuda = _initial_state._runtime_arch() == "cuda"
    _block_tidist(monkeypatch)
    monkeypatch.setattr(_initial_state, "_runtime_arch", lambda: "cuda")
    guard = StartStateGuard(_fields().values())
    guard.take()
    record = guard.record()
    if on_cuda:
        assert record["free_device_bytes"] is not None, record
        assert record["total_device_bytes"] >= record["free_device_bytes"] > 0, record
    else:
        assert guard.mode == "host"
        assert record["reason"] == "the free CUDA memory could not be read"
    guard.restore()


class _FakeDriver:
    """The four CUDA driver entry points the memory query calls."""

    def __init__(self, *, context=True, status=0, free=3 * GIB, total=8 * GIB):
        self.context, self.status, self.free, self.total = context, status, free, total

    def cuInit(self, flags):
        return 0

    def cuCtxGetCurrent(self, out):
        out._obj.value = 1 if self.context else None
        return 0

    def cuMemGetInfo_v2(self, free, total):
        free._obj.value, total._obj.value = self.free, self.total
        return self.status


def test_the_memory_query_reads_the_current_context_only():
    from tifem.utils._cuda_memory import cuda_memory_info

    assert cuda_memory_info(library=_FakeDriver()) == (3 * GIB, 8 * GIB)
    assert cuda_memory_info(library=_FakeDriver(context=False)) is None
    assert cuda_memory_info(library=_FakeDriver(status=2)) is None


class _FakeIntegratedDriver(_FakeDriver):
    """A driver whose device shares the system memory (or not: ``integrated=0``)."""

    def __init__(self, *, integrated=1, attribute_status=0, **kwargs):
        super().__init__(**kwargs)
        self.integrated, self.attribute_status = integrated, attribute_status

    def cuCtxGetDevice(self, device):
        device._obj.value = 0
        return 0

    def cuDeviceGetAttribute(self, value, attribute, device):
        assert attribute == 18  # CU_DEVICE_ATTRIBUTE_INTEGRATED
        value._obj.value = self.integrated
        return self.attribute_status


@pytest.mark.parametrize(
    ("driver", "available", "free"),
    [
        (_FakeIntegratedDriver(), 7 * GIB, 7 * GIB),  # the file cache counts as free
        (_FakeIntegratedDriver(), 9 * GIB, 8 * GIB),  # never more than the device has
        (_FakeIntegratedDriver(), 0, 3 * GIB),  # /proc/meminfo unreadable
        (_FakeIntegratedDriver(integrated=0), 7 * GIB, 3 * GIB),
        (_FakeIntegratedDriver(attribute_status=1), 7 * GIB, 3 * GIB),
    ],
)
def test_an_integrated_gpu_counts_reclaimable_system_memory(monkeypatch, driver, available, free):
    from tifem.utils import _cuda_memory

    monkeypatch.setattr(_cuda_memory, "_available_system_bytes", lambda: available)
    assert _cuda_memory.cuda_memory_info(library=driver) == (free, 8 * GIB)


def test_available_system_bytes(tmp_path):
    from tifem.utils._cuda_memory import _available_system_bytes

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemFree:  5 kB\nMemAvailable:   12 kB\n", encoding="ascii")
    assert _available_system_bytes(str(meminfo)) == 12 * 1024
    assert _available_system_bytes(str(tmp_path / "missing")) == 0
