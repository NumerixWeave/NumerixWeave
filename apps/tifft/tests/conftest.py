"""conftest.py — tifft test-suite fixtures and the tier auto-marker hook.

tifft is a ``[tool.uv.workspace]`` member (installed editable via
``uv sync --all-packages``), so the sys.path insert is normally a no-op;
it remains as a defensive fallback for running pytest against the source
tree without a prior workspace sync.
"""

from __future__ import annotations

import gc
import os
import shutil
import sys
from pathlib import Path

import pytest
import taichi as ti

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# tests/_helpers is not a package (no __init__.py; tests never import tests).
_HELPERS = Path(__file__).resolve().parent / "_helpers"
if str(_HELPERS) not in sys.path:
    sys.path.insert(0, str(_HELPERS))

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
@pytest.fixture(autouse=True, scope="function")
def _taichi_clean(request, bit_identity_init_kwargs):
    # Reset and init before each test
    gc.collect()
    ti.reset()
    kwargs = bit_identity_init_kwargs if request.node.get_closest_marker("bit_identity") else {}
    ti.init(arch=ti.cpu, default_fp=ti.f64, **kwargs)
    yield
    # Cleanup after test
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    """The compiled kernels of the rank processes that a file starts; see ``launch`` of
    ``tifft_restart_programs``."""
    folder = tmp_path_factory.mktemp("kernels")
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def require_cufft():
    import torch

    from tifft.Math.cufft_fields import check_cufft_libraries

    if os.getenv("NW_TIFFT_TEST_CUFFT_FIELDS") == "0":
        pytest.skip("cuFFT reference tests disabled")
    if os.getenv("TI_ARCH") not in (None, "cuda"):
        pytest.skip("requires the CUDA test lane")
    if not torch.cuda.is_available() or not ti.lang.misc.is_arch_supported(ti.cuda):
        pytest.skip("CUDA is unavailable")
    try:
        check_cufft_libraries()
    except (OSError, RuntimeError) as exc:
        pytest.skip(str(exc))
