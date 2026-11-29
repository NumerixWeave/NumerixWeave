"""
Pytest configuration for tiFEM tests.

This is the SINGLE source of truth for Taichi initialization across all tests.
Individual test files should NOT call ti.init() directly unless they need to:
1. Switch backends (e.g., GPU vs CPU) - must call ti.reset() first
2. Test SNode introspection behavior - must call ti.reset() first

Tier placement under tests/<tier>/ is classification (docs/testing_strategy.md §2);
the auto-marker hook applies unit/integration/regression/e2e from the path.
"""

from __future__ import annotations

import gc
import importlib.util
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_TESTS_DIR = Path(__file__).resolve().parent
_TIFEM_DIR = _TESTS_DIR.parent  # apps/tifem
_SRC_DIR = _TIFEM_DIR / "src"
_REPO_ROOT = _TIFEM_DIR.parents[1]  # apps/tifem -> apps -> monorepo root

_OPTIONAL_GUI_TEST_DIRS = {
    _TESTS_DIR / "gui",
    _TESTS_DIR / "integration" / "gui",
    _TESTS_DIR / "unit" / "gui",
    _TESTS_DIR / "regression" / "gui",
}

if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# Public path anchors for test modules (prefer these over parents[N] walks).
TESTS_DIR = _TESTS_DIR
TIFEM_DIR = _TIFEM_DIR
REPO_ROOT = _REPO_ROOT


# ---------------------------------------------------------------------------
# Optional GUI collection gate
# ---------------------------------------------------------------------------


def pytest_ignore_collect(collection_path: Path, config):
    """Skip optional GUI collection when its FastAPI dependency is absent.

    This hook runs before GUI test modules import FastAPI, keeping the base
    workspace suite usable without FastAPI.
    see lesson L047
    """
    try:
        path = Path(collection_path)
    except TypeError:
        return None
    # Match any path under an optional GUI test directory
    for gui_dir in _OPTIONAL_GUI_TEST_DIRS:
        try:
            path.relative_to(gui_dir)
        except ValueError:
            continue
        else:
            if importlib.util.find_spec("fastapi") is None:
                return True
            return None
    return None


def pytest_report_header(config):
    """Report when optional GUI tests are excluded from the base environment."""
    if importlib.util.find_spec("fastapi") is None:
        return "FastAPI unavailable: optional tifem GUI tests are excluded (install FastAPI to collect)."
    return None


# ---------------------------------------------------------------------------
# Markers + tier auto-marker (docs/testing_strategy.md §2)
# ---------------------------------------------------------------------------

_TIERS = ("unit", "integration", "regression", "e2e")


def pytest_configure(config):
    """Register member-local markers (root also declares the strategy tiers)."""
    config.addinivalue_line("markers", "taichi: mark test as requiring taichi")
    config.addinivalue_line("markers", "sympy_only: mark test as using only sympy (no taichi)")
    config.addinivalue_line("markers", "kernel: exercises a Taichi kernel directly")
    config.addinivalue_line(
        "markers",
        "benchmark: performance measurement, not a correctness assertion",
    )
    # Legacy tier vocabulary (still present on residual marks).
    # Mapped for migration purposes: a→unit, b→unit, c→integration, d→regression.
    config.addinivalue_line("markers", "tier_a: Pure unit tests, no Taichi required")
    config.addinivalue_line("markers", "tier_b: Taichi kernel tests")
    config.addinivalue_line("markers", "tier_c: Integration tests")
    config.addinivalue_line("markers", "tier_d: Benchmark/regression tests")
    config.addinivalue_line("markers", "slow: Slow tests (> 10s)")
    config.addinivalue_line("markers", "gpu: Requires GPU")


def pytest_collection_modifyitems(items):
    """Apply strategy tier markers from directory placement.

    Placement under tests/<tier>/ *is* classification. Orthogonal markers
    (slow, gpu, gui, kernel, …) remain explicit.
    """
    for item in items:
        path = getattr(item, "path", None)
        if path is None:
            # Fallback for older pytest item shapes
            fspath = getattr(item, "fspath", None)
            if fspath is None:
                continue
            path = Path(str(fspath))
        parts = path.parts
        for tier in _TIERS:
            if tier in parts:
                item.add_marker(getattr(pytest.mark, tier))
                break


# ---------------------------------------------------------------------------
# Taichi session fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def taichi_initialized():
    """Initialize Taichi once per test session.

    This is the centralized Taichi initialization point.
    All test files should use this fixture instead of calling ti.init() directly.

    If a test needs to reset Taichi (e.g., for GPU testing or SNode inspection),
    it MUST call ti.reset() before ti.init().

    Yields:
        ti: The taichi module on success, None on ImportError
    """
    try:
        import taichi as ti

        gc.collect()
        ti.init(default_fp=ti.f64, arch=ti.cpu)
        yield ti
        gc.collect()
        ti.reset()  # Clean up after all tests
    except ImportError:
        yield None


@pytest.fixture(scope="module")
def fresh_taichi_cpu_runtime(taichi_initialized):
    """Give allocation-heavy modules a clean runtime and restore the suite defaults afterward."""
    ti = taichi_initialized
    if ti is None:
        pytest.skip("Taichi not available")
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    try:
        yield ti
    finally:
        gc.collect()
        ti.reset()
        ti.init(default_fp=ti.f64, arch=ti.cpu)


@pytest.fixture
def fresh_taichi_cpu_runtime_per_test(taichi_initialized):
    """One Taichi program per test, for modules that build many managers.

    Each manager build adds about 45 SNode trees that are never freed, and Taichi
    1.7.4 segfaults on the 513th tree of one program, so a module that builds more
    than about ten managers cannot share one runtime. ``gc.collect()`` runs before
    every reset so the old program's objects are freed while it is still current.
    """
    ti = taichi_initialized
    if ti is None:
        pytest.skip("Taichi not available")
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    try:
        yield ti
    finally:
        gc.collect()
        ti.reset()
        ti.init(default_fp=ti.f64, arch=ti.cpu)


@pytest.fixture
def skip_if_no_taichi(taichi_initialized):
    """Skip test if Taichi is not available"""
    if taichi_initialized is None:
        pytest.skip("Taichi not available")
