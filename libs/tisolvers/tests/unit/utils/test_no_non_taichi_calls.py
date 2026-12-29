"""Kernels compile without Taichi's "Calling non-taichi function" warning.

Taichi warns at compilation for every call from kernel scope to a plain Python function
(outside ``ti.static``). The suite runs with ``-W ignore``, so such a call went unseen:
``local_dtype`` inside the f64-local kernels printed a SyntaxWarning on ordinary solves.
One solve or kernel run per family that holds those locals (Krylov solvers with both
reduction modes and recurrences, deflation, the projected block preconditioner, the
nonlinear base and arc length, L-BFGS, mixed-device L-BFGS, PDAS), under an f64
default and under an f32 default with f64 fields. Warnings are recorded with
``simplefilter("always")``, which overrides the suite's ``-W ignore``.
"""

import contextlib
import importlib.util
import pathlib
import warnings

import numpy as np
import pytest
import taichi as ti

from tisolvers.damage import DamageLayout, PDASCGSolver, PDASVISolver
from tisolvers.linear import (
    BiCGSTABSolver,
    CGPCGSolver,
    DiagonalPreconditioner,
    LayoutSpec,
    MINRESSolver,
)
from tisolvers.linear.deflation import _axpy_indexed, _normalise_into
from tisolvers.linear.projected_block_diagonal import ProjectedBlockDiagonalPreconditioner
from tisolvers.nonlinear import ArcLengthSolver, NonlinLayout
from tisolvers.nonlinear.arc_length import _SPHERICAL
from tisolvers.nonlinear.lbfgs_adapt import LBFGSAdapter

pytestmark = pytest.mark.unit

N = 32


@pytest.fixture(params=[ti.f64, ti.f32], ids=["f64-default", "f32-default"])
def program(request, taichi_suite_init):
    """A fresh program on the given default; every field below is f64."""
    taichi_suite_init(default_fp=request.param)
    return request.param


@contextlib.contextmanager
def no_non_taichi_calls():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    calls = sorted({str(w.message) for w in caught if "non-taichi function" in str(w.message)})
    assert not calls, "\n".join(calls)


@ti.kernel
def _laplacian(out: ti.template(), v: ti.template()):
    for i in range(N):
        left = v[i - 1] if i > 0 else ti.zero(v[i])
        right = v[i + 1] if i < N - 1 else ti.zero(v[i])
        out[i] = 2.5 * v[i] - left - right


def _krylov(cls, **kwargs):
    solver = cls(LayoutSpec(ndim=1, dims=(N,), kind="scalar"), dtype=ti.f64, **kwargs)
    solver.set_operator(_laplacian)
    b, x = (solver.build_field(name) for name in ("b", "x"))
    solver.place_fields(b, x)
    solver.finalize()
    b.fill(1.0)
    x.fill(0.0)
    return solver, b, x


@pytest.mark.parametrize("reduction_mode", ["kahan", "pairwise"])
def test_krylov_solves(program, reduction_mode):
    with no_non_taichi_calls():
        for backend in ("host", "device"):
            solver, b, x = _krylov(
                CGPCGSolver, reduction_mode=reduction_mode, recurrence_backend=backend
            )
            diag = ti.field(ti.f64, shape=N)
            diag.fill(2.5)
            precond = DiagonalPreconditioner(solver.layout, diag)
            solver.solve(b, x, rtol=1e-10, atol=0.0, maxiter=40, precond=precond)
        for cls in (BiCGSTABSolver, MINRESSolver):
            solver, b, x = _krylov(cls, reduction_mode=reduction_mode)
            solver.solve(b, x, rtol=1e-10, atol=0.0, maxiter=40)


def test_deflation_kernels(program):
    with no_non_taichi_calls():
        src, dst = ti.field(ti.f64, shape=N), ti.field(ti.f64, shape=N)
        sq = ti.field(ti.f64, shape=2)
        src.fill(1.0)
        sq.fill(4.0)
        _normalise_into(dst, src, sq, 0)
        _axpy_indexed(dst, sq, 1, 0.5, src)


@ti.kernel
def _identity_projector(out: ti.template(), v: ti.template()):
    for I in ti.grouped(out):
        out[I] = v[I]


def test_projected_block_preconditioner(program):
    with no_non_taichi_calls():
        dims = (2, 1, 1)
        blocks = ti.Matrix.field(6, 6, ti.f64, shape=dims)
        blocks.from_numpy(np.broadcast_to(np.eye(6) * 2.0, (*dims, 6, 6)).copy())
        tensors = ti.Matrix.field(3, 3, ti.f64, shape=dims)
        precond = ProjectedBlockDiagonalPreconditioner(
            blocks, tensors, _identity_projector, lambda: None
        )
        precond.assemble()
        out = ti.Matrix.field(3, 3, ti.f64, shape=dims)
        tensors.fill(1.0)
        precond.apply(out, tensors)


def test_nonlinear_base_and_arc_length(program):
    with no_non_taichi_calls():
        solver = ArcLengthSolver(NonlinLayout(ndim=1, dims=(N,), kind="scalar"), dtype=ti.f64)
        u = solver.build_field("u")
        solver.place_fields(u)
        solver.finalize()
        u.fill(0.5)
        solver.norm_inf(u)
        solver.dot(u, u)
        solver._acc_bb[None] = 1.0
        solver.par.fill(1.0)
        solver._k_predict_tangent(_SPHERICAL, 1.0, 0, 0)
        solver.prev_norm2[None] = 1.0
        solver._k_predict_secant(_SPHERICAL)
        solver._k_check(_SPHERICAL, 0)
        solver._k_closure(_SPHERICAL, False, 0)
        solver._k_closure(_SPHERICAL, True, 0)


def test_lbfgs(program):
    with no_non_taichi_calls():
        solver = LBFGSAdapter(NonlinLayout(ndim=1, dims=(N,), kind="scalar"), dtype=ti.f64)
        x, g = (solver.build_field(name) for name in ("x", "g"))
        solver.place_fields(x, g)
        loss = ti.field(ti.f64, shape=())

        @ti.kernel
        def energy():
            loss[None] = 0.0
            for i in range(N):
                loss[None] += 0.5 * (1.0 + i) * x[i] * x[i]

        @ti.kernel
        def gradient():
            for i in range(N):
                g[i] = (1.0 + i) * x[i]

        solver.set_objective(energy, gradient)
        solver.finalize()
        x.fill(1.0)
        solver.solve(x, g, loss, max_iters=10, verbose=False)


def _mixed_device_module():
    path = pathlib.Path(__file__).parents[1] / "nonlinear" / "test_lbfgs_mixed_device.py"
    spec = importlib.util.spec_from_file_location("_mixed_device_problems", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mixed_device_lbfgs(program):
    mixed = _mixed_device_module()
    mixed.require_device_history()
    with no_non_taichi_calls():
        problem = mixed.Quadratic(ti.f64)
        settings = mixed.MixedLBFGSSettings(history_backend="device", history_size=4)
        mixed.MixedProjectedLBFGS(problem, settings).solve(problem.vector_factory())


@pytest.mark.parametrize("cls", [PDASCGSolver, PDASVISolver], ids=["pdas-cg", "pdas-vi"])
def test_pdas(program, cls):
    with no_non_taichi_calls():
        d, d_old, rhs = (ti.field(ti.f64, shape=N) for _ in range(3))
        rhs.from_numpy(np.sin(np.linspace(0.0, np.pi, N)))
        d_old.fill(0.2)
        d.fill(0.2)
        solver = cls(DamageLayout(ndim=1, dims=(N,), kind="scalar"), dtype=ti.f64)
        solver.set_operator(_laplacian)
        solver.set_rhs(rhs)
        solver.finalize()
        if cls is PDASCGSolver:
            solver.solve(d, d_old, max_pdas_iter=5, max_cg_iter=40, verbose=0)
        else:
            solver.solve(d, d_old, max_pdas_iter=5, inner_maxiter=40, verbose=0)
