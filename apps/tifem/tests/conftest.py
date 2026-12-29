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
    config.addinivalue_line(
        "markers",
        "small_models: compile without the control-flow optimization and run on four threads "
        "(needs fresh_taichi_cpu_runtime_per_test)",
    )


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
        _SUITE_CFG.update(_cfg_snapshot())
        yield ti
        gc.collect()
        ti.reset()  # Clean up after all tests
    except ImportError:
        yield None


# Reset before a test once the shared program holds this many SNode trees. Taichi
# 1.7.4 segfaults on the 513th tree of one program; one manager build adds about
# 45 trees and none are freed before ``ti.reset()``, so a run that builds many
# managers on the shared runtime must start a new program before it gets there.
_TREE_BUDGET = 384
_SUITE_CFG = {}


def _cfg_snapshot():
    from taichi.lang import impl

    cfg = impl.current_cfg()
    snap = {}
    for name in dir(cfg):
        if name.startswith("_"):
            continue
        value = getattr(cfg, name)
        if not callable(value):
            snap[name] = str(value)
    return snap


def _holds_wider_scoped_state(request):
    """Whether the test uses a class-, module- or package-scoped fixture.

    Such a fixture may hold fields or kernels of the current program, so the
    guard must not reset under it.
    """
    for defs in request.node._fixtureinfo.name2fixturedefs.values():
        if defs and defs[-1].scope in ("class", "module", "package"):
            return True
    return False


@pytest.fixture(autouse=True)
def _taichi_runtime_guard(request, taichi_initialized):
    """Keep the shared CPU runtime usable for every test.

    The suite shares one program for the whole run (``taichi_initialized``). This
    guard restores it when an earlier fixture or test left Taichi without one
    (a bare ``ti.reset()``), and starts a new one when the shared program is
    close to Taichi's SNode-tree limit. A program that a test or a wider-scoped
    fixture set up with other settings is left alone; ask for a clean program
    with ``fresh_taichi_cpu_runtime_per_test`` or ``fresh_taichi_cpu_runtime``.
    """
    ti = taichi_initialized
    if ti is None:
        yield
        return
    from taichi.lang import impl

    prog = impl.get_runtime().prog
    if prog is None:
        gc.collect()
        ti.init(default_fp=ti.f64, arch=ti.cpu)
    elif (
        prog.get_snode_tree_size() >= _TREE_BUDGET
        and _cfg_snapshot() == _SUITE_CFG
        and not _holds_wider_scoped_state(request)
    ):
        gc.collect()
        ti.reset()
        ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield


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
def fresh_taichi_cpu_runtime_per_test(taichi_initialized, request):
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
    try:
        with pytest.MonkeyPatch.context() as env:
            # Some manager builders reinitialize Taichi between the two solves.
            if request.node.get_closest_marker("bit_identity"):
                env.setenv("TI_FAST_MATH", "0")
            if request.node.get_closest_marker("no_cfg_optimization"):
                env.setenv("TI_CFG_OPTIMIZATION", "0")
            if request.node.get_closest_marker("small_models"):
                env.setenv("TI_CFG_OPTIMIZATION", "0")
                # They also compile the kernels; waking more of them costs a small loop its time.
                env.setenv("TI_CPU_MAX_NUM_THREADS", "4")
            ti.init(default_fp=ti.f64, arch=ti.cpu)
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
