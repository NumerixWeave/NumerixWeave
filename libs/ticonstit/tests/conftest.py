"""
Pytest configuration for tiConstit tests.

GPU Backend Testing Notes:
=========================
- Default backend: ti.cpu (always available)
- GPU backends: ti.cuda, ti.vulkan, ti.metal (platform-dependent)

Tolerances:
-----------
- CPU (f64): 1e-12 relative tolerance (baseline)
- GPU (f64): 1e-10 relative tolerance (atomic operations may differ)
- GPU (f32): 1e-5 relative tolerance (reduced precision)

Nondeterminism Notes:
--------------------
- simulation_failed_flag uses atomic_max, which is deterministic
- Parallel reductions may have different ordering but same final result
- Floating-point associativity differences between backends are expected
"""

import gc
import os
import sys
from pathlib import Path

import pytest

# Defensive src-path insert (workspace install normally makes this a no-op).
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
# tests/ on path so constitutive_harness package and _helpers resolve
_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

# Tier auto-marker hook (docs/testing_strategy.md §2): placement under
# tests/<tier>/ IS the classification, so the matching pytest marker is
# applied automatically instead of hand-decorated per test. Orthogonal
# markers (slow, gpu, gui, requires_*) are still applied explicitly where
# needed.
_TIERS = ("unit", "integration", "regression", "e2e")


def _apply_tier_markers(items):
    for item in items:
        path = getattr(item, "path", None)
        if path is None:
            continue
        parts = path.parts
        for tier in _TIERS:
            if tier in parts:
                item.add_marker(tier)
                break


# ==============================================================================
# Taichi offline-cache sizing (compile-time mitigation)
# ==============================================================================
# The finite-strain Hencky kernels (eval_pk1/eval_pk2 in bricks/hencky_anisotropic.py)
# compile to ~1.3 MB cache artifacts each. Taichi 1.7.4 defaults the offline cache to
# a 100 MB cap with LRU eviction (offline_cache_cleaning_factor=0.25), so a full Hencky
# suite (~16 monster kernels ≈ 21 MB) routinely crosses the cap and evicts *unchanged*
# kernels — presenting as "an unrelated edit busted the cache" and forcing a full cold
# recompile (measured 131 s warm → 2240+ s cold). Raising the cap keeps unchanged
# kernels warm across runs; it is pure eviction policy and has zero effect on codegen or
# numerics. setdefault() so CI or a developer can still override via the environment.
os.environ.setdefault("TI_OFFLINE_CACHE_MAX_SIZE_OF_FILES", "2000000000")  # 2 GB (< int32 max)

# ==============================================================================
# GPU Backend Detection
# ==============================================================================


def _check_gpu_backend(arch_name):
    """Check if a GPU backend is available."""
    try:
        import taichi as ti

        arch = getattr(ti, arch_name, None)
        if arch is None:
            return False
        # Try to initialize - Taichi will fall back to CPU if unavailable
        gc.collect()
        ti.reset()
        ti.init(arch=arch, debug=False, log_level=ti.WARN)
        # Check if we actually got the requested arch
        return ti.cfg.arch == arch
    except Exception:
        return False
    finally:
        try:
            import taichi as ti

            gc.collect()
            ti.reset()
        except Exception:
            pass


# Cache GPU availability at module load
_CUDA_AVAILABLE = None
_VULKAN_AVAILABLE = None
_METAL_AVAILABLE = None


def cuda_available():
    """Check if CUDA backend is available."""
    global _CUDA_AVAILABLE
    if _CUDA_AVAILABLE is None:
        _CUDA_AVAILABLE = _check_gpu_backend("cuda")
    return _CUDA_AVAILABLE


def vulkan_available():
    """Check if Vulkan backend is available."""
    global _VULKAN_AVAILABLE
    if _VULKAN_AVAILABLE is None:
        _VULKAN_AVAILABLE = _check_gpu_backend("vulkan")
    return _VULKAN_AVAILABLE


def metal_available():
    """Check if Metal backend is available."""
    global _METAL_AVAILABLE
    if _METAL_AVAILABLE is None:
        _METAL_AVAILABLE = _check_gpu_backend("metal")
    return _METAL_AVAILABLE


# ==============================================================================
# Pytest Configuration
# ==============================================================================


def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line("markers", "taichi: mark test as requiring taichi")
    config.addinivalue_line("markers", "sympy_only: mark test as using only sympy (no taichi)")
    config.addinivalue_line("markers", "cuda: mark test as requiring CUDA backend")
    config.addinivalue_line("markers", "vulkan: mark test as requiring Vulkan backend")
    config.addinivalue_line("markers", "metal: mark test as requiring Metal backend")
    config.addinivalue_line("markers", "gpu: mark test as requiring any GPU backend")


def pytest_collection_modifyitems(config, items):
    """Apply tier markers from directory placement; skip GPU tests if unavailable."""
    _apply_tier_markers(items)

    skip_cuda = pytest.mark.skip(reason="CUDA backend not available")
    skip_vulkan = pytest.mark.skip(reason="Vulkan backend not available")
    skip_metal = pytest.mark.skip(reason="Metal backend not available")
    skip_gpu = pytest.mark.skip(reason="No GPU backend available")

    for item in items:
        if "cuda" in item.keywords and not cuda_available():
            item.add_marker(skip_cuda)
        if "vulkan" in item.keywords and not vulkan_available():
            item.add_marker(skip_vulkan)
        if "metal" in item.keywords and not metal_available():
            item.add_marker(skip_metal)
        if "gpu" in item.keywords and not (
            cuda_available() or vulkan_available() or metal_available()
        ):
            item.add_marker(skip_gpu)


# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture(scope="session")
def taichi_initialized():
    """Initialize Taichi once per test session."""
    try:
        import taichi as ti

        gc.collect()
        ti.init(default_fp=ti.f64, arch=ti.cpu)
        return True
    except ImportError:
        return False


@pytest.fixture
def skip_if_no_taichi(taichi_initialized):
    """Skip test if Taichi is not available."""
    if not taichi_initialized:
        pytest.skip("Taichi not available")


@pytest.fixture(autouse=True)
def _ensure_taichi_runtime(taichi_initialized):
    """Restore the shared CPU runtime after a sibling module resets Taichi.

    Several legacy test modules own a module-scoped ``ti.reset()`` fixture.
    The session fixture above cannot run again after one of those teardowns, so
    the next test must restore the runtime before allocating fields.
    see lesson L050
    """
    if not taichi_initialized:
        return

    import taichi as ti
    from taichi.lang import impl

    if impl.get_runtime().prog is None:
        gc.collect()
        ti.init(default_fp=ti.f64, arch=ti.cpu)


# ==============================================================================
# Tolerance Constants
# ==============================================================================

# Standard tolerances for different backends
TOLERANCE_CPU_F64 = 1e-12  # Baseline precision
TOLERANCE_GPU_F64 = 1e-10  # Slightly relaxed for GPU atomic ops
TOLERANCE_GPU_F32 = 1e-5  # Single precision GPU


@pytest.fixture
def cpu_tolerance():
    """Return CPU f64 tolerance."""
    return TOLERANCE_CPU_F64


@pytest.fixture
def gpu_tolerance():
    """Return GPU f64 tolerance."""
    return TOLERANCE_GPU_F64


@pytest.fixture
def gpu_f32_tolerance():
    """Return GPU f32 tolerance."""
    return TOLERANCE_GPU_F32


# ==============================================================================
# Shared constitutive-probe fixtures
# ==============================================================================


@pytest.fixture(scope="module")
def steel_probes():
    """Steel-like material probe tensors shared across ticonstit tests.

    Shared by the phase-field decomposition tests so the literals live in one
    place.

    Returns
    -------
    dict
        - ``K``  : bulk modulus, Pa  (steel-like, ~80 GPa)
        - ``mu`` : shear modulus, Pa (~30 GPa)
        - ``stress_voigt``: non-zero hydrostatic stress (trace = 70 MPa) so
          the deviatoric projection exercises more than just the trace-free
          shears.
        - ``strain_voigt``: tensile volumetric strain (εᵥ = 4.5e-3 > 0) so
          the Macaulay ⟨·⟩₊ branch of ``volumetric_energy_tensile`` is
          non-vacuous.

    The values are deliberately module-scoped and read-only; do not mutate
    the returned arrays inside tests.
    """
    import numpy as np

    return {
        "K": 80e9,
        "mu": 30e9,
        "stress_voigt": np.array([100e6, -50e6, 20e6, 10e6, -5e6, 15e6], dtype=np.float64),
        "strain_voigt": np.array([1e-3, 2e-3, 1.5e-3, 0.5e-3, -0.3e-3, 0.2e-3], dtype=np.float64),
    }
