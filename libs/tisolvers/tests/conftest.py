"""tisolvers test fixtures: per-test Taichi reset on the backend chosen by ``TI_ARCH`` /
``TI_DEFAULT_FP``, and the tier auto-marker.
"""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

import pytest
import taichi as ti

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
# tests/ on the path so shared ``_helpers`` modules resolve under importlib mode.
_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

# Tier auto-marker hook (docs/testing_strategy.md §2): placement under
# tests/<tier>/ IS the classification, so the matching pytest marker is
# applied automatically instead of hand-decorated per test. Orthogonal
# markers (slow, gpu, gui, requires_*) are still applied explicitly where
# needed.
_TIERS = ("unit", "integration", "regression", "e2e")


def pytest_collection_modifyitems(items):
    for item in items:
        path = getattr(item, "path", None)  # custom/plugin items may carry no path
        if path is None:
            continue
        parts = path.parts
        for tier in _TIERS:
            if tier in parts:
                item.add_marker(tier)
                break


# ----------------------------
# Taichi reset fixture for clean state between tests
# ----------------------------
#
# Default: ``arch=ti.cpu, default_fp=ti.f64``. Override via env vars to drive
# the smoke suite against alternate Taichi backends:
#
#   TI_ARCH=metal  uv run pytest libs/tisolvers/tests -k 'bicgstab or minres'
#   TI_ARCH=vulkan uv run pytest libs/tisolvers/tests -k 'bicgstab or minres'
#
# Taichi itself reads ``TI_ARCH`` in every ``ti.init`` and it overrides the
# ``arch`` keyword, so the backend is Taichi's choice; this file only derives
# the default precision from it. Taichi accepts its own lower-case arch names
# (``x64``, ``arm64``, ``cuda``, ``metal``, ``vulkan``, ``opengl``, ...) and
# aborts the process on any other value, ``cpu`` and upper case included. For
# the CPU leave ``TI_ARCH`` unset (or give ``x64``/``arm64``).
#
# ``TI_DEFAULT_FP`` (``f32`` | ``f64``) is optional. When unset, we default to
# ``f64`` on cpu/cuda and ``f32`` on metal/vulkan, mirroring the portability
# rule for mobile backends, which lack reliable f64 support, so
# fused kernels with scalar params typed as ``: float`` (= default_fp) follow
# the active arch's natural precision.
_ARCH_MAP = {
    "cpu": ti.cpu,
    "cuda": ti.cuda,
    "metal": ti.metal,
    "vulkan": ti.vulkan,
}
_FP_MAP = {
    "f32": ti.f32,
    "f64": ti.f64,
}


# Bit identity needs fixed operation order. Fast math permits reassociation.
# TISOLVERS_TEST_FAST_MATH sets the default for tests without exact comparisons.
_FAST_MATH_ENV = "TISOLVERS_TEST_FAST_MATH"


def suite_fast_math() -> bool:
    """Whether the per-test ``ti.init`` uses fast math (``TISOLVERS_TEST_FAST_MATH``)."""
    value = os.environ.get(_FAST_MATH_ENV, "1").strip().lower()
    if value in ("0", "false", "off", "no"):
        return False
    if value in ("1", "true", "on", "yes", ""):
        return True
    raise ValueError(f"{_FAST_MATH_ENV} must be 0 or 1, got {value!r}")


def _resolve_arch_fp():
    arch_name = os.environ.get("TI_ARCH", "cpu").lower()
    arch = _ARCH_MAP.get(arch_name, ti.cpu)
    fp_name = os.environ.get("TI_DEFAULT_FP", "").lower()
    fp_default = ti.f32 if arch_name in ("metal", "vulkan") else ti.f64
    fp = _FP_MAP.get(fp_name, fp_default)
    return arch, fp


def _suite_init_kwargs(request, **overrides):
    arch, fp = _resolve_arch_fp()
    kwargs = {"arch": arch, "default_fp": fp, "fast_math": suite_fast_math()}
    kwargs.update(overrides)
    if request.node.get_closest_marker("bit_identity"):
        kwargs["fast_math"] = False
    return kwargs


@pytest.fixture
def taichi_suite_init(request):
    """Return ``init(**overrides)``: a new program on the suite settings.

    For tests that reset Taichi themselves or need one setting changed (for example
    ``init(default_fp=ti.f32)``); everything not overridden, fast math included,
    follows the suite (``TI_ARCH``, ``TI_DEFAULT_FP``, ``TISOLVERS_TEST_FAST_MATH``).
    """

    def init(**overrides):
        gc.collect()
        ti.reset()
        ti.init(**_suite_init_kwargs(request, **overrides))

    return init


@pytest.fixture(autouse=True, scope="function")
def _taichi_clean(request):
    # Reset and init before each test
    gc.collect()
    ti.reset()
    gc.collect()
    ti.init(**_suite_init_kwargs(request))
    yield
    # Cleanup after test
    gc.collect()
    ti.reset()
