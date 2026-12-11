import math
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from taichi.lang.kernel_impl import Kernel

from tisolvers.linear import (
    BiCGSTABSolver,
    CGPCGSolver,
    DiagonalPreconditioner,
    LayoutSpec,
    PreconditionerBase,
)
from tisolvers.linear._device_recurrence import (
    fold_lane_native,
    has_device_recurrence_support,
    resolve_recurrence_backend,
)
from tisolvers.linear.bicgstab import _BREAK, _BREAK_NEXT
from tisolvers.utils import _iteration_transfers, partials
from tisolvers.utils.transfer_guard import TransferGuard


def require_device():
    supported, reason = has_device_recurrence_support(ti.f64)
    if not supported:
        pytest.skip(reason)


def test_selector(monkeypatch):
    assert resolve_recurrence_backend("host", ti.f64) == "host"
    with pytest.raises(ValueError):
        resolve_recurrence_backend("other", ti.f64)
    monkeypatch.delattr(ti, "nw", raising=False)
    assert resolve_recurrence_backend("auto", ti.f64) == "host"
    with pytest.raises(ValueError):
        resolve_recurrence_backend("device", ti.f64)


@pytest.mark.parametrize("cls", [CGPCGSolver, BiCGSTABSolver])
@pytest.mark.parametrize("supported", [False, True])
def test_solver_recurrence_selection(cls, supported, monkeypatch):
    if supported:
        require_device()
    else:
        monkeypatch.delattr(ti, "nw", raising=False)
    layout = LayoutSpec(1, (4,), "scalar")
    assert cls(layout).recurrence_backend == ("device" if supported else "host")
    assert cls(layout, recurrence_backend="host").recurrence_backend == "host"
    if supported:
        assert cls(layout, recurrence_backend="device").recurrence_backend == "device"
    else:
        with pytest.raises(ValueError, match="missing capabilities"):
            cls(layout, recurrence_backend="device")


def test_native_fold():
    require_device()
    bank = ti.field(ti.f64, shape=(1, 4))
    out = ti.field(ti.f64, shape=())

    @ti.kernel
    def fold():
        fold_lane_native(out, bank, 0, 4, 1, ti.f64)

    for values, expected in (
        ([2**54, 2, 2, -(2**54)], 4.0),
        ([1e308, 1e308, 0, 0], np.inf),
        ([1, np.nan, 0, 0], np.nan),
    ):
        bank.from_numpy(np.array([values], dtype=np.float64))
        fold()
        np.testing.assert_equal(out[None], expected)


@pytest.mark.parametrize("count", [32, 64, 128])
@pytest.mark.parametrize("dtype,np_dtype", [(ti.f32, np.float32), (ti.f64, np.float64)])
def test_compensated_device_dot(count, dtype, np_dtype, monkeypatch):
    require_device()
    monkeypatch.setattr(partials, "_MIN_PARTIALS", count)
    solver = CGPCGSolver(
        LayoutSpec(1, (count,), "scalar"), dtype=dtype, recurrence_backend="device"
    )
    assert solver._num_partials == count
    rng = np.random.default_rng(19)
    x = rng.uniform(0.5, 2, count).astype(np_dtype)
    y = rng.uniform(0.5, 2, count).astype(np_dtype)
    y[::2] *= -1
    solver.p.from_numpy(x)
    solver.Ap.from_numpy(y)

    @ti.kernel
    def dot():
        solver._device_dot(solver.dot_acc, solver.p, solver.Ap)

    dot()
    products = x * y
    tolerance = 4 * np.finfo(np_dtype).eps * math.fsum(abs(products))
    assert solver.dot_acc[None] == pytest.approx(math.fsum(products), abs=float(tolerance), rel=0)


@pytest.mark.parametrize("count", [64, 128])
def test_fold_block_overflow(count):
    require_device()
    bank = ti.field(ti.f64, shape=(1, count))
    out = ti.field(ti.f64, shape=())
    values = np.zeros((1, count))
    values[0, :2] = 1e308
    bank.from_numpy(values)

    @ti.kernel
    def fold():
        fold_lane_native(out, bank, 0, count, 1, ti.f64)

    fold()
    assert out[None] == np.inf
    if count > 64:
        assert bank[0, 0] == np.inf


@pytest.mark.parametrize("backend", ["host", "device"])
def test_pcg_default_mask_apply_count(backend):

    if backend == "device":
        require_device()
    solver = CGPCGSolver(LayoutSpec(1, (4,), "scalar"), recurrence_backend=backend)

    class Counting(PreconditionerBase):
        calls = 0

        def apply(self, z, r):
            self.calls += 1
            solver.copy(z, r)

    pc = Counting()
    solver.set_operator(solver.copy)
    b = ti.field(ti.f64, shape=4)
    x = ti.field(ti.f64, shape=4)
    b.fill(1)
    info, iterations, norm = solver.solve(b, x, precond=pc)
    assert (info, iterations) == (0, 1)
    initial_norm = np.sqrt(b.shape[0])
    assert norm == pytest.approx(0.0, abs=float(np.finfo(np.float64).eps * initial_norm))
    assert pc.calls == (2 if backend == "device" else 1)


def test_unsupported_arch(monkeypatch):

    op = {"dtypes": ["f64"], "archs": ["metal"]}
    nw = SimpleNamespace(
        capabilities=lambda: {"version": 2, "operations": {"_compensated.kahan_step": op}},
        _compensated=SimpleNamespace(kahan_step=lambda: None),
    )
    monkeypatch.setattr(ti, "nw", nw, raising=False)
    monkeypatch.setattr(ti.lang.impl, "current_cfg", lambda: SimpleNamespace(arch=ti.metal))
    assert resolve_recurrence_backend("auto", ti.f64) == "host"
    with pytest.raises(ValueError):
        resolve_recurrence_backend("device", ti.f64)


@pytest.mark.parametrize("method", ["cg", "pcg-diagonal", "pcg-block", "bicgstab"])
@pytest.mark.parametrize(
    "dtype,mode,dims,kind",
    [
        (ti.f64, "kahan", (8, 4), "vector"),
        (ti.f32, "pairwise", (8, 2, 2), "matrix"),
        (ti.f64, "pairwise", (32,), "scalar"),
        (ti.f32, "kahan", (8, 2, 2), "scalar"),
    ],
)
def test_replacement_parity(method, dtype, mode, dims, kind):

    require_device()
    layout = LayoutSpec(len(dims), dims, kind, 2, 2)
    diagonal = np.linspace(1, 8, 32).reshape(dims)
    d = ti.field(dtype, shape=dims)
    d.from_numpy(diagonal)
    cls = BiCGSTABSolver if method == "bicgstab" else CGPCGSolver

    @ti.kernel
    def operator(y: ti.template(), v: ti.template()):
        for I in ti.grouped(y):
            y[I] = d[I] * v[I]

    @ti.kernel
    def block(z: ti.template(), r: ti.template()):
        for I in ti.grouped(z):
            J = I
            J[0] = I[0] ^ 1
            z[I] = r[I] + 0.125 * r[J]

    class Block(PreconditionerBase):
        def apply(self, z, r):
            block(z, r)

    pc = None
    if method == "pcg-block":
        pc = Block()
    elif method == "pcg-diagonal":
        scale = ti.field(dtype, shape=dims)
        scale.from_numpy(np.sqrt(diagonal))
        pc = DiagonalPreconditioner(layout, scale)

    solve_rtol = 1e-11 if dtype == ti.f64 else 1e-5
    results = []
    for backend in ("host", "device"):
        solver = cls(
            layout,
            dtype=dtype,
            reduction_mode=mode,
            recurrence_backend=backend,
            residual_replace_period=5,
        )
        solver.set_operator(operator)
        b, x = solver.build_and_place("b", "x")
        solver.finalize()
        b.fill(1)
        info, count, norm = solver.solve(b, x, rtol=solve_rtol, precond=pc)
        assert info == 0 and count > 5
        result = x.to_numpy()
        expected = 1 / diagonal.reshape((*dims, *(1,) * (result.ndim - len(dims))))
        np.testing.assert_allclose(
            result, np.broadcast_to(expected, result.shape), rtol=5e-8 if dtype == ti.f64 else 1e-4
        )
        results.append((count, norm, result))
    host, device = results
    assert abs(host[0] - device[0]) <= (0 if dtype == ti.f64 else 1)
    tol = {"rtol": 1e-11, "atol": 1e-12} if dtype == ti.f64 else {"rtol": 1e-4, "atol": 1e-5}
    np.testing.assert_allclose(device[2], host[2], **tol)
    if method == "bicgstab" and dtype == ti.f64:
        # With x0=0 and b=1, ||r0|| is the square root of the component count.
        initial_norm = np.sqrt(result.size)
        # Equal iteration counts and solution agreement check the recurrence.
        # Cancellation near convergence makes the residual a check for gross errors only.
        budget = 4096 * np.finfo(result.dtype).eps * initial_norm
        np.testing.assert_allclose(device[1], host[1], rtol=0, atol=budget)
        # Each relative solution error is bounded by kappa(A) times its
        # relative true residual. Use the known solution to scale the bound.
        condition = diagonal.max() / diagonal.min()
        solution_norm = np.linalg.norm(np.broadcast_to(expected, result.shape).ravel())
        solution_difference = np.linalg.norm((device[2] - host[2]).ravel())
        assert solution_difference <= 2 * condition * solve_rtol * solution_norm
        return
    # True residuals near zero lose absolute precision in b - A*x.
    floor = 8 * np.finfo(result.dtype).eps * np.sqrt(result.size)
    np.testing.assert_allclose(device[1], host[1], rtol=tol["rtol"], atol=floor)


@pytest.mark.parametrize("method,reads", [("cg", 1), ("pcg", 1), ("bicgstab", 2)])
@pytest.mark.parametrize(
    "mode,kind,outer",
    [
        ("kahan", "scalar", False),
        ("pairwise", "vector", False),
        ("kahan", "scalar", True),
    ],
)
def test_steady_iteration_transfers(method, reads, mode, kind, outer, monkeypatch):

    require_device()
    cls = BiCGSTABSolver if method == "bicgstab" else CGPCGSolver
    solver = cls(LayoutSpec(1, (32,), kind, 2), reduction_mode=mode, recurrence_backend="device")

    @ti.kernel
    def op(y: ti.template(), v: ti.template()):
        for i in v:
            y[i] = (i + 1) * v[i]

    pc = None
    if method == "pcg":
        diagonal = ti.field(ti.f64, shape=32)
        diagonal.fill(2)
        pc = DiagonalPreconditioner(solver.layout, diagonal)
    solver.set_operator(op)
    b, x = solver.build_and_place("b", "x")
    solver.finalize()
    b.fill(1)
    rows = []
    guard = TransferGuard(on_record=rows.append)
    launches = Counter()
    launch = Kernel.launch_kernel

    def count_launch(kernel, *args, **kwargs):
        for run in _iteration_transfers.current_runs():
            if run.guard is guard and run.instance is solver:
                launches[run.iterations, kernel.func.__name__] += 1
                break
        return launch(kernel, *args, **kwargs)

    monkeypatch.setattr(Kernel, "launch_kernel", count_launch)
    with TransferGuard(on_record=lambda row: None) if outer else nullcontext(), guard:
        assert solver.solve(b, x, rtol=0, atol=0, maxiter=4, precond=pc)[:2] == (1, 4)
    assert guard.counts["field_write"] == 0
    init = "_init_bicgstab_device" if method == "bicgstab" else "_init_cg_device"
    assert launches[0, init] == 1
    interior = [row for row in rows if row.get("iteration") in (1, 2, 3)]
    assert len(interior) == 3
    for row in interior:
        iteration = row["iteration"]
        # Include the operator and preconditioner calls in the observed total.
        expected = {"cg": 1 + 1, "pcg": 2 + 2, "bicgstab": 3 + 4}
        assert sum(n for (i, _), n in launches.items() if i == iteration) == expected[method]
        kinds = row["kinds"]
        assert kinds["kernel_return"]["count"] == reads
        assert kinds["kernel_return"]["bytes"] == reads * 4
        assert kinds.get("scalar_read", {}).get("count", 0) == 0
        # The diagonal preconditioner uploads its clamp epsilon once.
        assert kinds.get("kernel_arg_upload", {}).get("count", 0) == int(method == "pcg")


@pytest.mark.parametrize("pcg", [False, True])
@pytest.mark.parametrize("curvature", [-1.0, 0.0, np.nan, np.inf])
@pytest.mark.parametrize("after,dtype,mode", [(0, ti.f64, "kahan"), (1, ti.f32, "pairwise")])
def test_invalid_curvature(pcg, curvature, after, dtype, mode):

    require_device()
    solver = CGPCGSolver(
        LayoutSpec(1, (2,), "scalar"), dtype=dtype, reduction_mode=mode, recurrence_backend="device"
    )
    b, x = solver.build_and_place("b", "x")
    solver.finalize()
    b.fill(1)

    class Copy(PreconditionerBase):
        def apply(self, z, r):
            solver.copy(z, r)

    calls = 0

    def operator(y, v):
        nonlocal calls
        if v is x:
            y.fill(0)
        elif calls < after:
            y.from_numpy(np.array([1, 3], dtype=np.float32))
            calls += 1
        else:
            # Keep every product positive infinite for the infinity case.
            y.from_numpy(
                np.copysign(curvature, v.to_numpy())
                if curvature == np.inf
                else curvature * v.to_numpy()
            )

    solver.set_operator(operator)
    info, it, norm = solver.solve(b, x, precond=Copy() if pcg else None)
    assert (info, it) == (2, after)
    assert norm == np.sqrt(0.5 if after else 2.0)
    np.testing.assert_array_equal(x.to_numpy(), np.full(2, 0.5 if after else 0.0))


@pytest.mark.parametrize(
    "bad_call", [1, 2, 3], ids=["host-prologue", "device-step", "device-refresh"]
)
@pytest.mark.parametrize("factor", [-1.0, 0.0, np.nan])
def test_invalid_preconditioned_product(bad_call, factor):

    if bad_call != 1:
        require_device()
    solver = CGPCGSolver(
        LayoutSpec(1, (2,), "scalar"),
        residual_replace_period=1,
        recurrence_backend="host" if bad_call == 1 else "device",
    )
    b, x = solver.build_and_place("b", "x")
    solver.finalize()
    b.fill(1)

    @ti.kernel
    def diagonal(y: ti.template(), v: ti.template()):
        for i in v:
            y[i] = (1 + 2 * i) * v[i]

    @ti.kernel
    def scale(z: ti.template(), r: ti.template(), a: ti.f64):
        for i in r:
            z[i] = a * r[i]

    class Invalid(PreconditionerBase):
        calls = 0

        def apply(self, z, r):
            self.calls += 1
            scale(z, r, factor if self.calls == bad_call else 1.0)

    solver.set_operator(diagonal)
    info, it, norm = solver.solve(b, x, precond=Invalid())
    assert (info, it) == (2, int(bad_call != 1))
    np.testing.assert_allclose(norm, np.sqrt(2.0) if bad_call == 1 else np.sqrt(0.5))
    np.testing.assert_array_equal(x.to_numpy(), np.full(2, 0.0 if bad_call == 1 else 0.5))


@pytest.mark.parametrize(
    "image,it",
    [([0, 0], 0), ([np.nan, 1], 0), ([0, 0], 1), ([np.nan, 0], 1), ([1, 1], 1)],
)
def test_bicgstab_invalid_image(image, it):

    require_device()
    solver = BiCGSTABSolver(LayoutSpec(1, (2,), "scalar"), recurrence_backend="device")
    b, x = solver.build_and_place("b", "x")
    solver.finalize()
    b.fill(1)

    def operator(out, v):
        if v is x:
            out.fill(0)
        elif v is solver.y and it == 1:
            # alpha=1 gives s=(1,-1), orthogonal to t=(1,1).
            out.from_numpy(np.array([0.0, 2.0]))
        else:
            out.from_numpy(np.asarray(image, dtype=float))

    solver.set_operator(operator)
    assert solver.solve(b, x) == (2, it, np.sqrt(2.0))
    np.testing.assert_array_equal(x.to_numpy(), np.zeros(2))


def test_bicgstab_half_step_skips_second_operator():

    require_device()
    solver = BiCGSTABSolver(LayoutSpec(1, (4,), "scalar"), recurrence_backend="device")
    b, x = solver.build_and_place("b", "x")
    solver.finalize()
    b.fill(2)
    calls = []

    def identity(y, v):
        calls.append(v)
        solver.copy(y, v)

    solver.set_operator(identity)
    assert solver.solve(b, x) == (0, 1, 0.0)
    assert len(calls) == 2
    np.testing.assert_array_equal(x.to_numpy(), np.full(4, 2.0))


@pytest.mark.parametrize("rho_next,rho", [(0.0, 1.0), (np.nan, 1.0), (1e200, 1e-200)])
def test_bicgstab_replacement_rejects_invalid_next_direction(rho_next, rho):

    require_device()
    solver = BiCGSTABSolver(LayoutSpec(1, (1,), "scalar"), recurrence_backend="device")
    solver.r_hat.fill(1)
    solver.r.fill(rho_next)
    solver._rho_dev[None] = rho
    solver._alpha_dev[None] = solver._omega_dev[None] = 1
    assert solver._bicgstab_refresh_device() == _BREAK


@pytest.mark.parametrize("missing", ["version", "operation", "dtype", "implementation"])
def test_incomplete_capabilities(monkeypatch, missing):

    op = {"dtypes": ["f32" if missing == "dtype" else "f64"], "archs": ["arm64", "x64", "cuda"]}
    capabilities = {
        "version": 1 if missing == "version" else 2,
        "operations": {} if missing == "operation" else {"_compensated.kahan_step": op},
    }
    nw = SimpleNamespace(
        capabilities=lambda: capabilities,
        _compensated=SimpleNamespace(
            kahan_step=None if missing == "implementation" else lambda: None
        ),
    )
    monkeypatch.setattr(ti, "nw", nw, raising=False)
    assert resolve_recurrence_backend("auto", ti.f64) == "host"
    with pytest.raises(ValueError):
        resolve_recurrence_backend("device", ti.f64)


def test_bicgstab_alpha_overflow_preserves_iterate():

    require_device()
    solver = BiCGSTABSolver(LayoutSpec(1, (1,), "scalar"), recurrence_backend="device")
    solver.r_hat.fill(1)
    solver.v.fill(1e-200)
    solver._rho_new_dev[None] = 1e200
    x = ti.field(ti.f64, shape=1)
    x.fill(3)
    assert solver._bicgstab_step_s_device(x) == _BREAK
    assert x[0] == 3


@pytest.mark.parametrize("s,t", [(np.nan, 1.0), (1e200, 1e-150)])
def test_bicgstab_invalid_omega_preserves_iterate(s, t):

    require_device()
    solver = BiCGSTABSolver(LayoutSpec(1, (1,), "scalar"), recurrence_backend="device")
    solver.r.fill(3)
    solver.s.fill(s)
    solver.t.fill(t)
    solver._r2_dev[None] = 9
    x = ti.field(ti.f64, shape=1)
    x.fill(3)
    assert solver._bicgstab_step_omega_r_device(x) == _BREAK
    assert x[0] == 3 and solver.r[0] == 3 and solver._r2_dev[None] == 9


@pytest.mark.parametrize("limit,period,expected", [(1, 0, (1, 1)), (2, 0, (2, 1)), (2, 1, (0, 2))])
def test_bicgstab_deferred_breakdown(limit, period, expected, monkeypatch):
    require_device()
    solver = BiCGSTABSolver(
        LayoutSpec(1, (3,), "scalar"), recurrence_backend="device", residual_replace_period=period
    )
    b, x = solver.build_and_place("b", "x")
    solver.finalize()
    b.from_numpy(np.array([1.0, 0.0, 0.0]))
    directions = 0

    def operator(out, v):
        nonlocal directions
        if v is x:
            out.fill(0)
        elif v is solver.y:
            directions += 1
            out.from_numpy(np.array([1.0, -1.0 if directions == 1 else 0.0, 0.0]))
        else:
            out.from_numpy(np.array([0.0, 1.0, 1.0]))

    solver.set_operator(operator)
    statuses = []
    step = solver._bicgstab_step_omega_r_device

    def observe_step(x):
        status = step(x)
        statuses.append(status)
        return status

    monkeypatch.setattr(solver, "_bicgstab_step_omega_r_device", observe_step)
    info, count, norm = solver.solve(b, x, maxiter=limit, atol=0, rtol=0)
    assert statuses == [_BREAK_NEXT]
    assert (info, count) == expected
    assert norm == (0.0 if period else np.sqrt(0.5))
    assert directions == count


def test_bicgstab_invalid_initial_direction():
    require_device()
    solver = BiCGSTABSolver(LayoutSpec(1, (1,), "scalar"), recurrence_backend="device")
    b, x = solver.build_and_place("b", "x")
    solver.finalize()
    solver._init_bicgstab_device(0.0, 9.0, 0.0)
    assert solver._solve_device(b, x, 1, 0.0) == (2, 0, 3.0)
