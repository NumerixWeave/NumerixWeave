"""Opt-in Metal smoke lane for tisolvers: Krylov solvers and NewtonKrylov on Metal f32.

Runs only on macOS arm64 with ``TI_BACKEND=metal`` or ``NW_METAL_LANE=1`` (see
docs/testing_strategy.md, "Metal smoke lane"); the lane also selects the ``metal``-marked
16x16 smoke tests and the L-BFGS-box Metal test. Sizes are 64x64. Tolerances are f32
ones: CG converges at rtol 1e-5; MINRES and GMRES stall near a true relative residual of
1.5-2.7e-5 in f32, so they are run at rtol 1e-4.
"""

# No future-annotations: the test kernels need evaluated ti.template() annotations.
import gc
import os
import platform
import sys

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import BiCGSTABSolver, CGPCGSolver, GMRESSolver, LayoutSpec, MINRESSolver
from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import NewtonKrylov

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


def _metal_lane_enabled() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    return (
        os.environ.get("TI_BACKEND", "").strip().lower() == "metal"
        or os.environ.get("NW_METAL_LANE", "") == "1"
    )


pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(
        not _metal_lane_enabled(),
        reason="Metal lane: macOS arm64 with TI_BACKEND=metal or NW_METAL_LANE=1",
    ),
]

N = 64
SHIFT = 4.01  # periodic -Laplacian + 0.01 I: SPD


@pytest.fixture
def metal_f32():
    """Runs after the conftest's autouse CPU init; the conftest resets afterwards."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.metal, default_fp=ti.f32, **_TI_CACHE, log_level=ti.ERROR)
    assert ti.lang.impl.current_cfg().arch == ti.metal
    yield


def _operator():
    @ti.kernel
    def apply(y: ti.template(), x: ti.template()):
        for i, j in ti.ndrange(N, N):
            im = (i - 1 + N) % N
            ip = (i + 1) % N
            jm = (j - 1 + N) % N
            jp = (j + 1) % N
            y[i, j] = SHIFT * x[i, j] - x[im, j] - x[ip, j] - x[i, jm] - x[i, jp]

    return apply


def _rhs() -> np.ndarray:
    i, j = np.meshgrid(np.arange(N) + 0.5, np.arange(N) + 0.5, indexing="ij")
    return (np.sin(2 * np.pi * i / N) * np.cos(2 * np.pi * j / N) + 0.1).astype(np.float32)


def _true_rel_residual(x: np.ndarray, b: np.ndarray) -> float:
    x = x.astype(np.float64)
    b = b.astype(np.float64)
    ax = SHIFT * x - sum(np.roll(x, s, a) for s in (1, -1) for a in (0, 1))
    return float(np.linalg.norm(b - ax) / np.linalg.norm(b))


def _solve(cls, rtol: float):
    solver = cls(LayoutSpec(ndim=2, dims=(N, N), kind="scalar"), dtype=ti.f32)
    solver.set_operator(_operator())
    b, x = solver.build_field("b"), solver.build_field("x")
    solver.place_fields(b, x)
    solver.finalize()
    b_np = _rhs()
    b.from_numpy(b_np)
    info, iters, _ = solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=2000)
    return int(info), int(iters), _true_rel_residual(x.to_numpy(), b_np)


@pytest.mark.parametrize(
    ("cls", "rtol"),
    [
        (CGPCGSolver, 1e-5),
        (MINRESSolver, 1e-4),
        (GMRESSolver, 1e-4),
        pytest.param(
            BiCGSTABSolver,
            1e-4,
            marks=pytest.mark.xfail(
                strict=False,
                reason="BiCGSTAB reports breakdown (info=2) on Metal at 64x64 while CPU f32 "
                "converges; not claimed for Metal until investigated",
            ),
        ),
    ],
    ids=["cg", "minres", "gmres", "bicgstab"],
)
def test_krylov_converges_on_metal_f32(metal_f32, cls, rtol):
    info, iters, true_rel = _solve(cls, rtol)
    assert info == 0, (info, iters, true_rel)
    assert true_rel < 3 * rtol, true_rel


def test_newton_krylov_defaults_converge_on_metal_f32(metal_f32):
    """dtype follows default_fp (f32) and the FD step is sized for f32 without user knobs."""
    nk = NewtonKrylov(NonlinLayout(ndim=2, dims=(N, N), kind="scalar"), krylov_maxiter=50)
    assert nk.dtype == ti.f32
    x = nk.build_field("x")
    F = nk.build_field("F")
    nk.place_fields(x, F)
    nk.finalize()

    @ti.kernel
    def residual():
        for i, j in x:
            F[i, j] = x[i, j] ** 3 - x[i, j] - 2.0

    nk.set_residual(residual)
    x.fill(1.0)
    out = nk.solve(x, F, max_iters=30, tol=1e-4)
    assert out["status"] == "converged", out
    root = 1.5213797068045676  # real root of x^3 - x - 2
    assert np.abs(x.to_numpy().astype(np.float64) - root).max() < 1e-4
