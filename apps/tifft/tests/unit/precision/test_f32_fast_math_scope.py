"""``_FastMathOffForF32``: a kernel first launched inside the scope compiles without fast math
at f32, f64 keeps fast math, and the live config is restored either way.
"""

import gc
import os

import pytest
import taichi as ti
from taichi.lang import impl

from tifft.SimManager.SimData import _FastMathOffForF32

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


def _folded_residue(fp):
    """``((a + 1e7) - 1e7) - a``: exactly 0 when reassociation folds it, the rounding otherwise."""
    out = ti.field(fp, shape=())

    @ti.kernel
    def residue(a: fp):
        t = a + 1.0e7
        out[None] = (t - 1.0e7) - a

    with _FastMathOffForF32(fp):
        residue(3.3)
    return float(out[None])


@pytest.fixture
def _cpu(request):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=request.param, fast_math=True, **_TI_CACHE)
    yield request.param
    gc.collect()
    ti.reset()


@pytest.mark.parametrize("_cpu", [ti.f32], indirect=True)
def test_f32_kernel_compiles_without_fast_math(_cpu) -> None:
    assert _folded_residue(ti.f32) != 0.0
    assert impl.current_cfg().fast_math is True


@pytest.mark.parametrize("_cpu", [ti.f64], indirect=True)
def test_f64_kernel_keeps_fast_math(_cpu) -> None:
    assert _folded_residue(ti.f64) == 0.0
    assert impl.current_cfg().fast_math is True
