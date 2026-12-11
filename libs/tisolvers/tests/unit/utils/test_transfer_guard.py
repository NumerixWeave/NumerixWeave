"""TransferGuard counts Python-scope transfers and waits, not device code."""

from collections import Counter
from statistics import median
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tisolvers.utils.transfer_guard import TransferGuard


def test_counts_each_category_and_call_site():
    x = ti.field(ti.f64, shape=4)
    v = ti.Vector.field(2, ti.f64, shape=4)
    w = ti.Vector.field(2, ti.f64, shape=4)
    s = ti.field(ti.f64, shape=())

    @ti.kernel
    def total() -> ti.f64:
        acc = 0.0
        for i in x:
            acc += x[i]
        return acc

    @ti.kernel
    def device_only():
        s[None] = 2.0 * s[None] + x[0]

    with TransferGuard() as guard:
        x.from_numpy(np.arange(4.0))
        s[None] = 1.0
        device_only()
        value = s[None]
        v.to_numpy()
        w.copy_from(v)
        total()
        ti.sync()
    assert value == 2.0
    assert guard.counts["from_numpy"] == 1
    assert guard.counts["field_write"] == 1
    assert guard.counts["field_read"] == 1
    assert guard.counts["to_numpy"] == 1
    assert guard.counts["copy_from"] == 1
    assert guard.counts["kernel_return"] == 1
    assert guard.counts["sync"] == 1
    assert all(site.startswith(__file__) for _, site in guard.sites)
    with pytest.raises(AssertionError, match="field_read: 1 > 0"):
        guard.assert_at_most(
            from_numpy=1, field_write=1, to_numpy=1, copy_from=1, kernel_return=1, sync=1
        )
    guard.assert_at_most(**dict.fromkeys(guard.counts, 1))


def test_guards_nest_and_unpatch():
    from taichi.lang.field import ScalarField

    original = ScalarField.__getitem__
    s = ti.field(ti.f64, shape=())
    with TransferGuard() as outer:
        _ = s[None]
        with TransferGuard() as inner:
            _ = s[None]
        _ = s[None]
    assert outer.counts["field_read"] == 3
    assert inner.counts["field_read"] == 1
    assert ScalarField.__getitem__ is original
    with TransferGuard() as later:
        pass
    assert later.total() == 0


def test_plain_and_profiling_limits_on_compound_lookup():
    vector = ti.Vector.field(2, ti.f32, shape=())
    with TransferGuard() as plain, TransferGuard(on_record=[].append) as profiled:
        assert vector[None][0] == 0
    assert plain.counts == {"field_read": 1}
    assert plain.total() == 1
    plain.assert_at_most(field_read=1)
    assert profiled.outside_run == {"component_lookup": 1, "component_read": 1}
    profiled.assert_at_most()
    with pytest.raises(AssertionError, match="component_read"):
        profiled.assert_at_most(component_read=0)


def _assert_counts_reconcile(guard, records):
    accounted = Counter(guard.outside_run)
    unmeasured = Counter()
    for observed in records:
        unmeasured.update(observed.get("unmeasured_in_iteration", {}))
        for kind, values in observed.get("kinds", {}).items():
            category = "field_read" if kind in ("scalar_read", "indexed_read") else kind
            accounted[category] += values["count"]
    assert unmeasured == guard.unmeasured_in_iteration
    assert accounted + unmeasured == guard.counts


@pytest.mark.parametrize("split", [False, True])
def test_iteration_guard_on_tiny_cg(split, monkeypatch):
    from tisolvers.linear import CGPCGSolver, LayoutSpec
    from tisolvers.utils import transfer_guard

    solver = CGPCGSolver(
        LayoutSpec(ndim=1, dims=(3,), kind="scalar"),
        reduction_mode="pairwise",
        recurrence_backend="host",
    )
    b, x = (solver.build_field(name) for name in ("b", "x"))
    solver.place_fields(b, x)
    solver.finalize()

    @ti.kernel
    def scale(
        y: ti.template(),
        n: ti.i32,
        weight: ti.f32,
        v: ti.types.vector(2, ti.f32),
        m: ti.types.matrix(2, 2, ti.i32),
    ):
        for i in range(n):
            y[i] *= weight * v[0] * m[0, 0]

    marker = ti.field(ti.i32, shape=())

    extra_upload = False

    def identity(y, v):
        if extra_upload:
            marker.from_numpy(np.array(0, dtype=np.int32))
        y.from_numpy(v.to_numpy())
        marker[None] = 0
        scale(y, 3, 1.0, ti.Vector([1.0, 0.0]), ti.Matrix([[1, 0], [0, 1]]))
        ti.sync()

    solver.set_operator(identity)
    b.from_numpy(np.ones(3))
    records = []
    ticks = 0

    def clock():
        nonlocal ticks
        ticks += 1
        return ticks

    sync = ti.sync

    def slow_sync():
        nonlocal ticks
        ticks += 5
        return sync()

    monkeypatch.setattr(transfer_guard, "time", SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(ti, "sync", slow_sync)
    with TransferGuard(on_record=records.append, split=split) as guard:
        assert solver.solve(b, x)[:2] == (0, 1)
        extra_upload = True
        assert solver.solve(b, x)[:2] == (0, 0)
        assert solver.solve(b, x)[:2] == (0, 0)
        x.to_numpy()
        marker[None] = 0

    setup, row, summary, zero_setup, initial_convergence, repeat_setup, _ = records
    assert zero_setup["first_use_read"] and not repeat_setup["first_use_read"]
    assert setup["iteration"] == zero_setup["iteration"] == 0
    assert (
        setup["kinds"]["scalar_read"]["count"] == zero_setup["kinds"]["scalar_read"]["count"] == 2
    )
    assert row["solver"] == "cg" and row["iteration"] == 1
    # The operator runs twice: once for Ap and once to verify convergence.
    expected = {
        "scalar_read": (3, 24),
        "to_numpy": (2, 48),
        "from_numpy": (2, 48),
        "sync": (2, 0),
        "kernel_arg_upload": (9, 72),
    }
    for kind, (count, size) in expected.items():
        metric = row["kinds"][kind]
        assert (metric["count"], metric["bytes"]) == (count, size)
        assert metric["seconds"] > 0
        assert metric["backlog_seconds"] == (
            6 * count if split and kind != "kernel_arg_upload" else 0
        )
        assert metric["seconds"] == (6 if kind == "sync" else 1) * count
    assert guard.counts["to_numpy"] > row["kinds"]["to_numpy"]["count"]
    assert row["solve_id"] == summary["solve_id"] != initial_convergence["solve_id"]
    assert summary["iterations"] == 1
    wait = sum(m["seconds"] for k, m in row["kinds"].items() if k != "kernel_arg_upload")
    assert summary["mean_host_wait_seconds"] == summary["median_host_wait_seconds"] == wait
    assert summary["mean_backlog_seconds"] == sum(
        m["backlog_seconds"] for m in row["kinds"].values()
    )
    assert summary["steady_state_iterations"] == int(not row["first_use_read"])
    assert guard.outside_run["to_numpy"] == 1
    assert guard.outside_run["field_write"] == 1
    assert row["unmeasured_in_iteration"]["field_write"] >= 2
    _assert_counts_reconcile(guard, records)
    assert initial_convergence["iterations"] == 0
    assert initial_convergence["mean_host_wait_seconds"] is None


@pytest.mark.parametrize(
    "backend,mode,reorth,trigger,launches,reads",
    [
        ("host", "kahan", False, False, 9, 3),
        ("fused", "kahan", True, False, 8, 0),
        ("device", "kahan", False, False, 4, 1),
        ("device", "kahan", True, False, 4, 1),
        ("device", "pairwise", True, False, 3, 1),
        ("device", "kahan", True, True, 7, 2),
        ("device", "pairwise", True, True, 5, 2),
        ("fused_v2", "kahan", True, False, 5, 1),
        ("fused_v2", "pairwise", True, False, 3, 1),
    ],
)
def test_gmres_restart_two_crossings(monkeypatch, backend, mode, reorth, trigger, launches, reads):
    from taichi.lang.kernel_impl import Kernel

    from tisolvers.linear import GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2, LayoutSpec

    preset = backend
    backend = {"fused": "host", "fused_v2": "device"}.get(preset, backend)
    if backend == "device":
        nw = getattr(ti, "nw", None)
        arch = ti.lang.impl.current_cfg().arch
        if (
            nw is None
            or nw.capabilities().get("version", 0) < 7
            or arch not in (ti.cpu, ti.cuda)
            or not nw.supports("solvers.givens_rotation", dtype=ti.f64, arch=arch)
        ):
            pytest.skip("requires device Givens rotations")
    solver_type = {"fused": GMRESSolverFused, "fused_v2": GMRESSolverFusedV2}.get(
        preset, GMRESSolver
    )
    solver = solver_type(
        LayoutSpec(ndim=1, dims=(4,), kind="scalar"),
        restart=2,
        reduction_mode=mode,
        reorth=reorth,
        small_solve_backend=backend,
    )

    @ti.kernel
    def diagonal(y: ti.template(), x: ti.template()):
        for i in x:
            coefficient = 1 + i
            if ti.static(reorth and not trigger):
                coefficient *= 1 - 2 * (i % 2)
            y[i] = coefficient * x[i]

    solver.set_operator(diagonal)
    b, x = solver.build_and_place("b", "x")
    solver.finalize()
    b.fill(1.0)
    records = []
    launched = 0
    starts, ends = [], []
    launch = Kernel.launch_kernel
    precond = solver.apply_precond
    view = solver._get_V_view
    if preset in ("fused", "fused_v2"):
        # Revisiting a basis vector must reuse the operator's template specialization.
        assert view(0) is view(0)

    def count_launch(kernel, *args, **kwargs):
        nonlocal launched
        launched += 1
        return launch(kernel, *args, **kwargs)

    def apply_precond(z, r):
        precond(z, r)
        if z is solver.w:
            starts.append(launched)

    def get_view(j):
        ends.append(launched)
        return view(j)

    monkeypatch.setattr(Kernel, "launch_kernel", count_launch)
    monkeypatch.setattr(solver, "apply_precond", apply_precond)
    monkeypatch.setattr(solver, "_get_V_view", get_view)
    with TransferGuard(on_record=records.append) as guard:
        assert solver.solve(b, x, rtol=0, atol=0, maxiter=3)[:2] == (1, 3)
    _assert_counts_reconcile(guard, records)
    *rows, summary = records
    assert summary["iterations"] == 3
    expected_name = f"gmres_{preset}" if preset.startswith("fused") else "gmres"
    assert all(row["solver"] == expected_name for row in records)
    assert [r["iteration"] for r in rows] == [0, 1, 2, 3]
    counts = [{k: m["count"] for k, m in r["kinds"].items() if m["count"]} for r in rows]
    if backend == "device":
        assert ends[1] - starts[0] == launches
        assert all("to_numpy" not in row for row in counts)
        uploads = (11 if trigger else 6) if mode == "kahan" else (7 if trigger else 4)
        if preset == "fused_v2":
            uploads = 7 if mode == "kahan" else 3
        assert counts[1] == {"kernel_arg_upload": uploads, "kernel_return": reads}
        assert rows[1]["kinds"]["kernel_return"]["bytes"] == 4 * reads
        if not reorth:
            assert counts[2:] == [
                {"scalar_read": 2, "kernel_arg_upload": 14, "kernel_return": 3},
                {"scalar_read": 2, "kernel_arg_upload": 11, "kernel_return": 3},
            ]
        return
    if preset == "fused":
        assert ends[1] - starts[0] == launches
        # The corrected column and squared norm arrive together.
        assert counts == [
            {"scalar_read": 3, "kernel_arg_upload": 6},
            {"to_numpy": 1, "kernel_arg_upload": 10},
            {"scalar_read": 2, "to_numpy": 1, "kernel_arg_upload": 21, "kernel_return": 1},
            {"scalar_read": 2, "to_numpy": 1, "kernel_arg_upload": 19, "kernel_return": 1},
        ]
        return
    # Restart correction and true-residual verification occur after steps 2 and 3.
    assert counts == [
        {"scalar_read": 3, "kernel_arg_upload": 6},
        {"scalar_read": 2, "to_numpy": 1, "kernel_arg_upload": 9},
        {"scalar_read": 4, "to_numpy": 1, "kernel_arg_upload": 20, "kernel_return": 1},
        {"scalar_read": 4, "to_numpy": 1, "kernel_arg_upload": 18, "kernel_return": 1},
    ]
    assert [r["kinds"]["kernel_return"]["bytes"] for r in rows] == [0, 0, 4, 4]
    assert [r["first_use_read"] for r in rows] == [True, True, True, False]
    waits = [
        sum(m["seconds"] for k, m in r["kinds"].items() if k != "kernel_arg_upload")
        for r in rows[1:]
    ]
    assert summary["median_host_wait_seconds"] == median(waits)
    assert summary["steady_state_iterations"] == 1
    assert summary["steady_state_mean_host_wait_seconds"] == waits[-1]


def test_nested_solve_keeps_setup_and_resumes_outer_row():
    from tisolvers.linear import CGPCGSolver, LayoutSpec

    layout = LayoutSpec(ndim=1, dims=(2,), kind="scalar")
    outer, inner = (
        CGPCGSolver(layout, recurrence_backend="host"),
        CGPCGSolver(layout, recurrence_backend="host"),
    )
    b, x = outer.build_and_place("b", "x")
    c, z = inner.build_and_place("c", "z")
    outer.finalize()
    inner.finalize()
    b.fill(1)

    @ti.kernel
    def copy(y: ti.template(), v: ti.template()):
        for i in v:
            y[i] = v[i]

    inner.set_operator(copy)

    vector = ti.Vector.field(2, ti.f32, shape=())
    matrix = ti.Matrix.ndarray(2, 2, ti.i32, shape=(1,))

    def apply(y, v):
        assert vector[None][1] == matrix[0][1, 1] == 0
        assert inner.solve(c, z)[:2] == (0, 0)
        copy(y, v)
        ti.sync()

    outer.set_operator(apply)
    records = []
    with TransferGuard(on_record=records.append) as guard:
        assert outer.solve(b, x)[:2] == (0, 1)
    _assert_counts_reconcile(guard, records)
    from tisolvers.utils.transfer_guard import CATEGORIES

    limits = {k: guard.counts[k] for k in CATEGORIES}
    guard.assert_at_most(**limits)
    with pytest.raises(AssertionError, match="component_lookup"):
        guard.assert_at_most(**limits, component_lookup=0)
    outer_setup, outer_step, outer_summary = [r for r in records if r["parent_solve_id"] is None]
    inner_setups = [r for r in records if r["type"] == "setup" and r["parent_solve_id"]]
    assert len(inner_setups) == 3
    assert all(r["parent_solve_id"] == outer_summary["solve_id"] for r in inner_setups)
    assert [r["parent_iteration"] for r in inner_setups] == [0, 1, 1]
    assert all(r["kinds"]["scalar_read"]["count"] == 2 for r in inner_setups)
    assert [r["kinds"]["sync"]["count"] for r in (outer_setup, outer_step)] == [1, 2]
    assert [r["kinds"]["scalar_read"]["count"] for r in (outer_setup, outer_step)] == [2, 3]
    for row, n in ((outer_setup, 2), (outer_step, 4)):
        assert row["kinds"]["component_lookup"] == {
            "count": n,
            "bytes": 0,
            "seconds": 0,
            "backlog_seconds": 0,
        }
    assert [r["kinds"]["component_read"]["count"] for r in (outer_setup, outer_step)] == [2, 4]
    assert [r["kinds"]["component_read"]["bytes"] for r in (outer_setup, outer_step)] == [8, 16]


def test_failed_profiler_install_restores_patches(monkeypatch):
    from taichi.lang.field import ScalarField

    from tisolvers.utils import transfer_guard

    original = ScalarField.__getitem__
    marker = type("Marker", (), {"value": 1})

    def fail(patch, guards):
        patch(marker, "value", 2)
        raise RuntimeError("installation interrupted")

    monkeypatch.setattr(transfer_guard.iterations, "install", fail)
    with pytest.raises(RuntimeError, match="interrupted"), TransferGuard(on_record=list.append):
        pass
    assert marker.value == 1
    assert ScalarField.__getitem__ is original
    assert transfer_guard.iteration_started is None
