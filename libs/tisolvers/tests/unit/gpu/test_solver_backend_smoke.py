"""CG, BiCGSTAB, GMRES and MINRES converge on CUDA, Vulkan and Metal at small sizes and GPU
tolerances; each test skips when its backend is unavailable.
"""

import gc

import pytest
import taichi as ti

from tisolvers.linear import (
    BiCGSTABSolver,
    CGPCGSolver,
    GMRESSolver,
    LayoutSpec,
    MINRESSolver,
)

# ----------------------------
# Backend availability detection
# ----------------------------


def is_cuda_available():
    """Check if CUDA backend is available."""
    try:
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cuda, default_fp=ti.f64)
        # Taichi falls back to the CPU instead of raising for a missing arch.
        selected = ti.lang.impl.current_cfg().arch == ti.cuda
    except Exception:
        selected = False
    gc.collect()
    ti.reset()
    return selected


def is_vulkan_available():
    """Check if Vulkan backend is available."""
    try:
        gc.collect()
        ti.reset()
        ti.init(arch=ti.vulkan, default_fp=ti.f32)  # Vulkan may not support f64
        # Taichi falls back to the CPU instead of raising for a missing arch.
        selected = ti.lang.impl.current_cfg().arch == ti.vulkan
    except Exception:
        selected = False
    gc.collect()
    ti.reset()
    return selected


def is_metal_available():
    """Check if Metal backend is available."""
    try:
        gc.collect()
        ti.reset()
        ti.init(arch=ti.metal, default_fp=ti.f32)  # Metal may not support f64
        # Taichi falls back to the CPU instead of raising for a missing arch.
        selected = ti.lang.impl.current_cfg().arch == ti.metal
    except Exception:
        selected = False
    gc.collect()
    ti.reset()
    return selected


# Skip markers
requires_cuda = pytest.mark.skipif(not is_cuda_available(), reason="CUDA backend not available")
requires_vulkan = pytest.mark.skipif(
    not is_vulkan_available(), reason="Vulkan backend not available"
)
requires_metal = pytest.mark.skipif(not is_metal_available(), reason="Metal backend not available")


# ----------------------------
# Fixtures for GPU backends
# ----------------------------


@pytest.fixture
def cuda_init():
    """Initialize Taichi with CUDA backend."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


@pytest.fixture
def vulkan_init():
    """Initialize Taichi with Vulkan backend (f32 only)."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.vulkan, default_fp=ti.f32)
    yield
    gc.collect()
    ti.reset()


@pytest.fixture
def metal_init():
    """Initialize Taichi with Metal backend (f32 only)."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.metal, default_fp=ti.f32)
    yield
    gc.collect()
    ti.reset()


# ----------------------------
# Helpers
# ----------------------------


def new_fields(solver, names):
    """Create and place fields."""
    fs = [solver.build_field(n) for n in names]
    solver.place_fields(*fs)
    solver.finalize()
    return fs


def fill_with_sine_2d(field, freq=1.0):
    """Fill 2D field with sine pattern."""
    nx, ny = field.shape

    @ti.kernel
    def _fill(f: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            x = (i + 0.5) / nx
            y = (j + 0.5) / ny
            f[i, j] = ti.sin(2 * 3.14159265 * freq * x) * ti.cos(2 * 3.14159265 * freq * y)

    _fill(field)


def simple_laplacian_2d(layout: LayoutSpec):
    """Simple 2D Laplacian operator with periodic BC."""
    nx, ny = layout.dims

    @ti.kernel
    def A(y: ti.template(), x: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            im = (i - 1 + nx) % nx
            ip = (i + 1) % nx
            jm = (j - 1 + ny) % ny
            jp = (j + 1) % ny
            y[i, j] = 4.0 * x[i, j] - x[im, j] - x[ip, j] - x[i, jm] - x[i, jp]

    return A


def compute_residual_norm(solver, A, b, x):
    """Compute ||b - Ax||."""
    r = solver.build_field("r_check")
    solver.place_fields(r)
    solver.finalize()

    @ti.kernel
    def copy_b(dst: ti.template(), src: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = src[I]

    copy_b(r, b)
    A(r, x)

    @ti.kernel
    def compute_b_minus_Ax(r_: ti.template(), b_: ti.template()):
        for I in ti.grouped(r_):
            r_[I] = b_[I] - r_[I]

    compute_b_minus_Ax(r, b)
    return solver.norm2(r)


# ----------------------------
# CUDA Backend Tests
# ----------------------------


@requires_cuda
def test_cg_cuda_smoke(cuda_init):
    """Smoke test CG solver on CUDA backend."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    # Looser tolerance for GPU nondeterminism
    info, iters, rnorm = solver.solve(b, x, rtol=1e-5, atol=1e-8, maxiter=500)
    print(f"CG CUDA: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"CG on CUDA failed: info={info}"

    # Verify solution
    res = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)
    assert res <= 1e-4 * b_norm, f"CG CUDA residual too high: {res / b_norm:.2e}"


@requires_cuda
def test_bicgstab_cuda_smoke(cuda_init):
    """Smoke test BiCGSTAB solver on CUDA backend."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = BiCGSTABSolver(layout, dtype=ti.f64, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-5, atol=1e-8, maxiter=500)
    print(f"BiCGSTAB CUDA: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"BiCGSTAB on CUDA failed: info={info}"

    res = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)
    assert res <= 1e-4 * b_norm, f"BiCGSTAB CUDA residual too high: {res / b_norm:.2e}"


@requires_cuda
def test_gmres_cuda_smoke(cuda_init):
    """Smoke test GMRES solver on CUDA backend."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = GMRESSolver(layout, dtype=ti.f64, restart=20, reorth=True, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-5, atol=1e-8, maxiter=500)
    print(f"GMRES CUDA: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"GMRES on CUDA failed: info={info}"

    res = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)
    assert res <= 1e-4 * b_norm, f"GMRES CUDA residual too high: {res / b_norm:.2e}"


@requires_cuda
def test_cg_cuda_kahan_reduction(cuda_init):
    """Test CG on CUDA with Kahan reduction for numerical stability."""
    layout = LayoutSpec(ndim=2, dims=(32, 32), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=2.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-9, maxiter=500)
    print(f"CG CUDA kahan: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"CG Kahan on CUDA failed: info={info}"


# ----------------------------
# Vulkan Backend Tests (f32 only)
# ----------------------------


@requires_vulkan
def test_cg_vulkan_smoke(vulkan_init):
    """Smoke test CG solver on Vulkan backend (f32)."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    # Vulkan typically only supports f32
    solver = CGPCGSolver(layout, dtype=ti.f32, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    # Much looser tolerance for f32
    info, iters, rnorm = solver.solve(b, x, rtol=1e-4, atol=1e-6, maxiter=500)
    print(f"CG Vulkan f32: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"CG on Vulkan failed: info={info}"


@requires_vulkan
def test_bicgstab_vulkan_smoke(vulkan_init):
    """Smoke test BiCGSTAB solver on Vulkan backend (f32)."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = BiCGSTABSolver(layout, dtype=ti.f32, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-4, atol=1e-6, maxiter=500)
    print(f"BiCGSTAB Vulkan f32: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"BiCGSTAB on Vulkan failed: info={info}"


@requires_vulkan
def test_minres_vulkan_smoke(vulkan_init):
    """Smoke test MINRES solver on Vulkan backend (f32)."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = MINRESSolver(layout, dtype=ti.f32, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-4, atol=1e-6, maxiter=500)
    print(f"MINRES Vulkan f32: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"MINRES on Vulkan failed: info={info}"


# ----------------------------
# Metal Backend Tests (f32 only)
# ----------------------------


@pytest.mark.metal
@requires_metal
def test_cg_metal_smoke(metal_init):
    """Smoke test CG solver on Metal backend (f32)."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = CGPCGSolver(layout, dtype=ti.f32, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-4, atol=1e-6, maxiter=500)
    print(f"CG Metal f32: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"CG on Metal failed: info={info}"


@pytest.mark.metal
@requires_metal
def test_bicgstab_metal_smoke(metal_init):
    """Smoke test BiCGSTAB solver on Metal backend (f32)."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = BiCGSTABSolver(layout, dtype=ti.f32, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-4, atol=1e-6, maxiter=500)
    print(f"BiCGSTAB Metal f32: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"BiCGSTAB on Metal failed: info={info}"


@pytest.mark.metal
@requires_metal
def test_minres_metal_smoke(metal_init):
    """Smoke test MINRES solver on Metal backend (f32)."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = MINRESSolver(layout, dtype=ti.f32, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-4, atol=1e-6, maxiter=500)
    print(f"MINRES Metal f32: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"MINRES on Metal failed: info={info}"


@pytest.mark.metal
@requires_metal
def test_gmres_metal_smoke(metal_init):
    """Smoke test GMRES solver on Metal backend (f32)."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = GMRESSolver(layout, dtype=ti.f32, restart=10, reorth=False, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-4, atol=1e-6, maxiter=500)
    print(f"GMRES Metal f32: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"GMRES on Metal failed: info={info}"


@requires_vulkan
def test_gmres_vulkan_smoke(vulkan_init):
    """Smoke test GMRES solver on Vulkan backend (f32)."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
    A = simple_laplacian_2d(layout)

    solver = GMRESSolver(layout, dtype=ti.f32, restart=10, reorth=False, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine_2d(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-4, atol=1e-6, maxiter=500)
    print(f"GMRES Vulkan f32: info={info}, iters={iters}, rnorm={rnorm:.2e}")

    assert info == 0, f"GMRES on Vulkan failed: info={info}"
