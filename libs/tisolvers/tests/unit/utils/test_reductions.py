"""The compensated reductions of ``tisolvers.utils`` (bit tests, guarded Kahan and
Neumaier steps, the library folds) give the compensated result bitwise under strict and fast math.

see lessons L392, L396
"""

import gc
import math
import os

import numpy as np
import pytest
import taichi as ti
from _helpers import fold_reduction_child as child

from tisolvers.utils import reductions
from tisolvers.utils.reductions import (
    finite_as,
    isnan_as,
    kahan_add_as,
    kahan_fold_into,
    opaque_zero,
)
from tisolvers.utils.signed_reduction import SignedCompensatedReduction

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

pytestmark = pytest.mark.unit


SPECIALS = [0.0, -0.0, 1.0, -2.5, 1e-310, 3.0e38, np.inf, -np.inf, np.nan, -np.nan]


@pytest.fixture(params=[False, True], ids=["strict", "fast_math"])
def fast_math(request):
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=request.param, **_TI_CACHE)
    yield request.param
    gc.collect()
    ti.reset()


@pytest.mark.parametrize(("dtype", "np_dtype"), [(ti.f32, np.float32), (ti.f64, np.float64)])
def test_bit_tests_classify_special_values(fast_math, dtype, np_dtype):
    values = np.array(SPECIALS, dtype=np_dtype)
    field = ti.field(dtype, shape=len(values))
    field.from_numpy(values)
    finite_out = ti.field(ti.i32, shape=len(values))
    nan_out = ti.field(ti.i32, shape=len(values))

    @ti.kernel
    def classify():
        for i in field:
            finite_out[i] = 1 if finite_as(field[i], dtype) else 0
            nan_out[i] = 1 if isnan_as(field[i], dtype) else 0

    classify()
    np.testing.assert_array_equal(finite_out.to_numpy(), np.isfinite(values).astype(np.int32))
    np.testing.assert_array_equal(nan_out.to_numpy(), np.isnan(values).astype(np.int32))


COUNT = 512


def kahan_emulation(terms, np_dtype):
    total = np_dtype(0.0)
    correction = np_dtype(0.0)
    for value in terms.astype(np_dtype):
        y = np_dtype(value - correction)
        update = np_dtype(total + y)
        correction = np_dtype(np_dtype(update - total) - y)
        total = update
    return total, correction


def naive(terms, np_dtype):
    total = np_dtype(0.0)
    for value in terms.astype(np_dtype):
        total = np_dtype(total + value)
    return total


def tail_terms(np_dtype):
    """``[1, t, t, ...]`` with ``t`` a quarter ulp of 1: the naive sum drops every ``t``."""
    eps = np.finfo(np_dtype).eps
    terms = np.full(COUNT, eps / 4.0, dtype=np_dtype)
    terms[0] = 1.0
    return terms


@pytest.fixture
def fast_math_on():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=True, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


@pytest.mark.parametrize(("dtype", "np_dtype"), [(ti.f32, np.float32), (ti.f64, np.float64)])
def test_guarded_kahan_step_survives_fast_math(fast_math_on, dtype, np_dtype):
    terms = tail_terms(np_dtype)
    assert naive(terms, np_dtype) != kahan_emulation(terms, np_dtype)[0]  # discriminating input
    bank = ti.field(dtype, shape=COUNT)
    bank.from_numpy(terms)
    out = ti.field(dtype, shape=())

    # The guard's source is its own argument: inside ``range(count)`` the compiler
    # may prove ``count > 0``, fold the zero and drop the guard (see opaque_zero).
    @ti.kernel
    def fold(count: ti.i32, guard_source: ti.i32):
        total = ti.cast(0.0, dtype)
        correction = ti.cast(0.0, dtype)
        ti.loop_config(serialize=True)
        for i in range(count):
            zero = opaque_zero(guard_source)
            total, correction = kahan_add_as(total, correction, bank[i], zero, True, dtype)
        out[None] = total

    fold(COUNT, 0)
    assert out[None] == kahan_emulation(terms, np_dtype)[0]


@pytest.mark.parametrize(("dtype", "np_dtype"), [(ti.f32, np.float32), (ti.f64, np.float64)])
@pytest.mark.parametrize("stride", [1, 16])
def test_guarded_bank_fold_survives_fast_math(fast_math_on, dtype, np_dtype, stride):
    terms = tail_terms(np_dtype)
    bank = ti.field(dtype, shape=(2, COUNT * stride))
    host = np.zeros((2, COUNT * stride), dtype=np_dtype)
    host[1, ::stride] = terms
    bank.from_numpy(host)
    out = ti.field(dtype, shape=())
    comp = ti.field(dtype, shape=())

    @ti.kernel
    def fold(lane: ti.i32):
        kahan_fold_into(out, comp, bank, lane, COUNT, stride, lane, True, dtype)

    fold(1)
    assert out[None] == kahan_emulation(terms, np_dtype)[0]


@pytest.mark.parametrize(("dtype", "np_dtype"), [(ti.f32, np.float32), (ti.f64, np.float64)])
@pytest.mark.parametrize("count", [63, 64, 65, pytest.param(81, id="cancelling-blocks"), 117])
def test_fold_dispatch_and_accuracy(fast_math, monkeypatch, dtype, np_dtype, count):
    # Alternating block signs cause cancellation; quarter-ulp terms exercise the guard.
    eps = np.finfo(np_dtype).eps
    terms = np.full(count, eps / 4, dtype=np_dtype)
    terms[::64] = 1
    terms[32] = -1
    terms[-1] += eps / 4
    if count == 81:
        # The second block rounds -1 + eps/8 to -1. Only its correction holds the tail.
        terms.fill(0)
        terms[0], terms[9], terms[17] = 1, -1, eps / 8
    host = np.full((2, count * 2), np.nan, dtype=np_dtype)
    host[1, ::2] = terms
    bank = ti.field(dtype, shape=host.shape)
    bank.from_numpy(host)
    out = ti.field(dtype, shape=())
    comp = ti.field(dtype, shape=())
    blocks = ti.field(dtype, shape=(2, reductions.fold_block_count(count)))
    blocks.fill(np.nan)

    def run_fold(scratch):
        @ti.kernel
        def fold(lane: ti.i32):
            kahan_fold_into(out, comp, bank, lane, count, 2, lane, fast_math, dtype, scratch)

        fold(1)
        return np.array([out[None], comp[None]], dtype=np_dtype)

    cpu = reductions.is_cpu_arch()
    serial = run_fold(blocks if cpu else None)
    assert serial.tobytes() == np.asarray(kahan_emulation(terms, np_dtype)).tobytes()
    assert np.isnan(blocks.to_numpy()).all()

    if cpu:
        monkeypatch.setattr(reductions, "is_cpu_arch", lambda: False)
    result = run_fold(blocks)
    exact = math.fsum(terms)
    eps = float(eps)
    magnitude = math.fsum(abs(x) for x in terms)
    if count <= 64:
        assert np.isnan(blocks.to_numpy()).all()
        assert result.tobytes() == serial.tobytes()
        assert abs(float(result[0]) - exact) <= 2 * eps * magnitude
    else:
        bound = 2 * eps * abs(exact) + count * eps**2 * magnitude
        assert abs(float(result[0]) - exact) <= bound
        assert abs(float(result[0]) - float(serial[0])) <= 2 * bound

        size = math.isqrt(count)
        pairs = np.array(
            [kahan_emulation(terms[i : i + size], np_dtype) for i in range(0, count, size)]
        )
        np.testing.assert_array_equal(blocks.to_numpy(), pairs.T)
        pairs[:, 1] *= -1
        assert result.tobytes() == np.asarray(kahan_emulation(pairs.ravel(), np_dtype)).tobytes()


@pytest.mark.parametrize("length", [125, 2049])
def test_signed_compensated_reduction_matches_fsum(fast_math, length):
    reducer = SignedCompensatedReduction(length)
    assert reducer.guarded is fast_math
    out = ti.field(ti.f64, shape=())
    values = np.zeros(length)
    values[0] = 2.0**54
    values[-3] = -(2.0**54)
    values[2:-3:2] = 1.0
    reducer.terms.from_numpy(values)
    reducer.reduce_into(out)
    assert out[None] == math.fsum(values)
    identity = id(reducer.terms)
    reducer.reduce_into(out)
    assert id(reducer.terms) == identity
    assert out[None] == math.fsum(values)


@pytest.mark.parametrize("group_size", [16, 128])
def test_dominant_term_alternation_is_exact(fast_math, group_size):
    """``[1, 1e100, 1, -1e100, ...]``: Kahan loses every 1, Neumaier keeps them."""
    length = 677
    values = np.ones(length)
    values[1::4] = 1.0e100
    values[3::4] = -1.0e100
    reducer = SignedCompensatedReduction(length, group_size=group_size)
    out = ti.field(ti.f64, shape=())
    reducer.terms.from_numpy(values)
    reducer.reduce_into(out)
    assert out[None] == math.fsum(values)


KERNELS = (
    "partials._reduce_lane",
    "partials._reduce_lanes_into",
    "fgmres._finish_column",
    "energy_block_ti._fold_sum",
    "signed_reduction.SignedCompensatedReduction",
)


@pytest.fixture(scope="module")
def results():
    """Every library fold on adversarial inputs, run in strict and fast-math child processes."""
    return child.run_both()


def _rows(results, setting, kernel):
    rows = [r for r in results[setting]["rows"] if r["kernel"] == kernel]
    assert rows, f"no rows for {kernel}"
    return rows


def _label(row):
    return f"{row['kernel']}[{row['case']},{row['family']}]"


@pytest.mark.parametrize("setting", ["strict", "fast_math"])
@pytest.mark.parametrize("kernel", KERNELS)
def test_library_folds_equal_the_compensated_emulation(results, setting, kernel):
    rows = _rows(results, setting, kernel)
    bad = [
        f"{_label(r)}: kernel {r['value']!r} != emulation {r['ref_compensated']!r}"
        for r in rows
        if r["value"] != r["ref_compensated"]
    ]
    assert not bad, "\n".join(bad)


def test_neumaier_is_exact_where_kahan_is_not(results):
    for r in _rows(results, "strict", "signed_reduction.SignedCompensatedReduction"):
        if r["family"] in ("cancel", "alt"):
            assert r["value"] == r["ref_fsum"], _label(r)
