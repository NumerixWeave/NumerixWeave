"""Anderson acceleration: the type-II ``AndersonMixer`` (weighted multi-field least squares,
rank rejection, clipping, reject and discard), ``TensorAndersonMixer``, and the safeguarded
fixed point ``SafeguardedAndersonFixedPoint`` against independent NumPy references.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels are used
# indirectly through the classes under test.
import itertools
import math

import numpy as np
import pytest
import taichi as ti

from tisolvers.nonlinear import AndersonMixer, AndersonProposal
from tisolvers.nonlinear.anderson import default_anderson_rank_tol
from tisolvers.nonlinear.safeguarded_anderson import (
    FixedPointEvaluation,
    SafeguardedAndersonConfig,
    SafeguardedAndersonFixedPoint,
    TensorAndersonMixer,
)
from tisolvers.utils.layout import Layout

_RTOL_F64 = 1.0e-10


_RTOL_F32 = 1.0e-5


def _np_dtype(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


def _rtol(dtype) -> float:
    return _RTOL_F32 if dtype == ti.f32 else _RTOL_F64


def _layout(n: int) -> Layout:
    return Layout(ndim=1, dims=(n,), kind="scalar")


def _field(values, dtype):
    arr = np.asarray(values, dtype=_np_dtype(dtype))
    f = ti.field(dtype, shape=arr.shape)
    f.from_numpy(arr)
    return f


def _fields(arrays, dtype):
    return [_field(a, dtype) for a in arrays]


def _lower_fields(sizes, dtype, value=0.0):
    return [_field(np.full(n, value, dtype=_np_dtype(dtype)), dtype) for n in sizes]


def _concat(channels) -> np.ndarray:
    return np.concatenate([np.asarray(ch, dtype=np.float64).ravel() for ch in channels])


def _split(vec: np.ndarray, sizes):
    out = []
    i = 0
    for n in sizes:
        out.append(np.asarray(vec[i : i + n], dtype=np.float64))
        i += n
    return out


def _weight_vec(sizes) -> np.ndarray:
    return np.concatenate([np.full(n, 1.0 / n, dtype=np.float64) for n in sizes])


def type2_numpy(d_hist, r_hist, sizes, beta, lam, lower, upper):
    """Independent Type-II proposal on concatenated weighted channels.

    ``d_hist`` / ``r_hist`` are lists of concatenated float64 vectors, oldest
    to newest. ``lower`` is concatenated; ``upper`` is a scalar.
    """
    m = len(d_hist) - 1
    delta_d = np.column_stack([d_hist[j + 1] - d_hist[j] for j in range(m)])
    delta_r = np.column_stack([r_hist[j + 1] - r_hist[j] for j in range(m)])
    w = _weight_vec(sizes)
    gram = delta_r.T @ (w[:, None] * delta_r)
    rhs = delta_r.T @ (w * r_hist[-1])
    system = gram + lam * np.eye(m, dtype=np.float64)
    gamma = np.linalg.lstsq(system, rhs, rcond=None)[0]
    combo = (delta_d + beta * delta_r) @ gamma
    unclipped = d_hist[-1] + beta * r_hist[-1] - combo
    clipped = np.clip(unclipped, lower, upper)
    proj = float(np.sqrt(np.dot(combo, w * combo)))
    return clipped, gamma, proj, unclipped


def _observe_numpy_pair(d_list, p_list, mixer, dtype):
    mixer.observe(_fields(d_list, dtype), _fields(p_list, dtype))


def _candidate_numpy(mixer, sizes):
    return _concat([f.to_numpy() for f in mixer.candidate_fields()])


def _mixer(sizes, dtype=ti.f64, **kwargs):
    return AndersonMixer([_layout(n) for n in sizes], dtype=dtype, **kwargs)


# ---------------------------------------------------------------------------
# 1. NumPy reference, weighted multi-field, projection
# ---------------------------------------------------------------------------
def test_type2_matches_numpy_weighted_multifield_and_projection():
    dtype = ti.f64
    sizes = (4, 7)
    beta = 1.0
    lam = 0.0
    rng = np.random.default_rng(4)
    mixer = _mixer(sizes, dtype=dtype, depth=3, beta=beta, warmup=1, regularizer=lam)

    d_hist = []
    r_hist = []
    lowers_ch = [
        np.array([0.15, 0.0, 0.4, 0.0], dtype=np.float64),
        np.array([0.0, 0.25, 0.0, 0.0, 0.35, 0.0, 0.1], dtype=np.float64),
    ]
    lower = _concat(lowers_ch)

    for k in range(3):
        d_ch = [0.2 + 0.05 * k + 0.02 * rng.random(n) for n in sizes]
        # Picard with some components outside [d_L, 1] so clipping is exercised
        p_ch = [
            np.array([-0.2, 0.3, 1.4, 0.5]) if k == 2 else 0.25 + 0.08 * k + 0.03 * rng.random(4),
            0.15 + 0.07 * k + 0.04 * rng.random(7),
        ]
        if k == 2:
            p_ch[1] = np.array([1.2, -0.1, 0.4, 0.9, 0.2, 1.5, 0.05], dtype=np.float64)
        d_hist.append(_concat(d_ch))
        r_hist.append(_concat(p_ch) - _concat(d_ch))
        _observe_numpy_pair(d_ch, p_ch, mixer, dtype)

    lb = _fields(lowers_ch, dtype)
    prop = mixer.propose(lb, upper=1.0)
    assert prop.usable and prop.reason == ""
    assert prop.depth_used == 2 and prop.rank == 2
    assert math.isfinite(prop.conditioning)
    assert prop.regularization == pytest.approx(lam)

    ref, gamma, proj, unclipped = type2_numpy(d_hist, r_hist, sizes, beta, lam, lower, 1.0)
    got = _candidate_numpy(mixer, sizes)
    np.testing.assert_allclose(got, ref, rtol=_RTOL_F64, atol=_RTOL_F64)
    assert prop.coefficient_norm == pytest.approx(np.linalg.norm(gamma), rel=_RTOL_F64)
    assert prop.projection_magnitude == pytest.approx(proj, rel=_RTOL_F64)
    # projection always respects [d_L, 1] even though unclipped left the box
    assert np.any(unclipped < lower - 1e-12) or np.any(unclipped > 1.0 + 1e-12)
    split = _split(got, sizes)
    for ch, lo in zip(split, lowers_ch, strict=True):
        assert np.all(ch + 1e-15 >= lo) and np.all(ch - 1e-15 <= 1.0)

    # propose must not write the caller Picard / lower fields
    for src, orig in zip(lb, lowers_ch, strict=True):
        np.testing.assert_allclose(src.to_numpy(), orig)


# ---------------------------------------------------------------------------
# 2. Pathological windows, f32 and f64
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_zero_duplicate_near_collinear_nonfinite_fallback(dtype):
    rtol = _rtol(dtype)
    n = 8
    sizes = (n,)
    rank_tol = default_anderson_rank_tol(dtype)
    npd = _np_dtype(dtype)
    rng = np.random.default_rng(11)
    v = rng.normal(size=n).astype(np.float64)
    v /= np.linalg.norm(v)
    w = rng.normal(size=n).astype(np.float64)
    w -= w.dot(v) * v
    w /= np.linalg.norm(w)
    lb = _lower_fields(sizes, dtype)

    # --- zero / duplicate window: identical (d, r) twice → G = 0
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    d0 = (0.3 * np.ones(n, dtype=npd),)
    p0 = (0.4 * np.ones(n, dtype=npd),)
    mixer.observe(_fields(d0, dtype), _fields(p0, dtype))
    mixer.observe(_fields(d0, dtype), _fields(p0, dtype))
    prop = mixer.propose(lb)
    assert not prop.usable
    assert prop.reason == "zero_window"
    assert math.isnan(prop.coefficient_norm) and math.isnan(prop.projection_magnitude)

    # --- duplicate residual with a nonzero DeltaD still yields G = 0
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    d1 = (0.5 * np.ones(n, dtype=npd),)
    mixer.observe(_fields(d0, dtype), _fields(p0, dtype))
    mixer.observe(_fields(d1, dtype), _fields((p0[0] + (d1[0] - d0[0]),), dtype))
    prop = mixer.propose(lb)
    assert not prop.usable and prop.reason == "zero_window"

    # --- near-collinear DeltaR columns: Gram eigenvalue ratio ~ eps^2
    # f64: eps=1e-6 → lam_min/lam_max ~ 2.5e-13 < 1e-12 (above f64 Gram noise)
    # f32: eps=1e-3 → lam_min/lam_max ~ 2.5e-7  < 1e-5
    eps = 1.0e-3 if dtype == ti.f32 else 1.0e-6
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    r0 = v
    r1 = 2.0 * v
    r2 = 3.0 * v + eps * w
    ds = [0.20 * np.ones(n), 0.30 * np.ones(n), 0.40 * np.ones(n)]
    rs = [r0, r1, r2]
    for d, r in zip(ds, rs, strict=True):
        p = d + r
        mixer.observe(_fields((d.astype(npd),), dtype), _fields((p.astype(npd),), dtype))
    prop = mixer.propose(lb)
    assert not prop.usable, f"near-collinear window must fall back (dtype={dtype})"
    assert prop.reason == "rank_deficient"
    assert prop.depth_used == 2
    assert prop.rank < prop.depth_used

    # --- nonfinite window
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    d_ok = (np.linspace(0.1, 0.4, n, dtype=npd),)
    p_ok = (np.linspace(0.2, 0.5, n, dtype=npd),)
    p_nan = d_ok[0].copy()
    p_nan[3] = np.nan
    mixer.observe(_fields(d_ok, dtype), _fields(p_ok, dtype))
    mixer.observe(_fields(d_ok, dtype), _fields((p_nan,), dtype))
    prop = mixer.propose(lb)
    assert not prop.usable and prop.reason == "nonfinite"

    # --- well-conditioned f64/f32 window still solves (control for the collinear case)
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1, rank_tol=rank_tol)
    d_hist = []
    r_hist = []
    for k in range(3):
        d = (0.1 * (k + 1) + 0.02 * rng.random(n)).astype(npd)
        p = (0.15 * (k + 1) + 0.05 * rng.standard_normal(n)).astype(npd)
        d_hist.append(np.asarray(d, dtype=np.float64))
        r_hist.append(np.asarray(p, dtype=np.float64) - np.asarray(d, dtype=np.float64))
        mixer.observe(_fields((d,), dtype), _fields((p,), dtype))
    prop = mixer.propose(lb)
    assert prop.usable, f"independent columns must mix (dtype={dtype}, reason={prop.reason})"
    ref, _, _, _ = type2_numpy(d_hist, r_hist, sizes, 1.0, 0.0, np.zeros(n), 1.0)
    got = _candidate_numpy(mixer, sizes)
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_regularizer_does_not_rescue_zero_window(dtype):
    n = 5
    mixer = _mixer((n,), dtype=dtype, depth=2, warmup=1, regularizer=1.0e-2)
    d = (np.full(n, 0.25, dtype=_np_dtype(dtype)),)
    p = (np.full(n, 0.4, dtype=_np_dtype(dtype)),)
    mixer.observe(_fields(d, dtype), _fields(p, dtype))
    mixer.observe(_fields(d, dtype), _fields(p, dtype))
    prop = mixer.propose(_lower_fields((n,), dtype))
    assert not prop.usable and prop.reason == "zero_window"


@pytest.mark.parametrize(
    ("dtype", "small_scale"),
    [(ti.f64, 1.0e-10), (ti.f32, 1.0e-8)],
)
def test_nonzero_depth_one_window_is_scale_covariant(dtype, small_scale):
    """A nonzero one-column Gram has rank one independent of its magnitude."""
    n = 8
    npd = _np_dtype(dtype)
    v0 = np.linspace(-0.4, 0.6, n, dtype=np.float64)
    v1 = np.linspace(0.7, -0.2, n, dtype=np.float64)
    d0 = np.linspace(0.1, 0.2, n, dtype=np.float64)
    d1 = np.linspace(0.15, 0.3, n, dtype=np.float64)
    proposals = []

    for scale in (1.0, small_scale):
        mixer = _mixer((n,), dtype=dtype, depth=1, warmup=1)
        for d, r in ((d0, v0), (d1, v1)):
            d_scaled = (scale * d).astype(npd)
            p_scaled = (scale * (d + r)).astype(npd)
            mixer.observe(_fields((d_scaled,), dtype), _fields((p_scaled,), dtype))
        lower = _fields((np.full(n, -10.0 * scale, dtype=npd),), dtype)
        prop = mixer.propose(lower, upper=10.0 * scale)
        assert prop.usable and prop.rank == prop.depth_used == 1
        proposals.append((prop, _candidate_numpy(mixer, (n,)) / scale))

    large, small = proposals
    np.testing.assert_allclose(small[1], large[1], rtol=_rtol(dtype), atol=_rtol(dtype))
    assert small[0].coefficient_norm == pytest.approx(
        large[0].coefficient_norm, rel=5.0 * _rtol(dtype)
    )
    assert small[0].projection_magnitude / small_scale == pytest.approx(
        large[0].projection_magnitude, rel=5.0 * _rtol(dtype)
    )


@pytest.mark.parametrize(
    ("dtype", "small_scale", "eps"),
    [(ti.f64, 1.0e-10, 1.0e-6), (ti.f32, 1.0e-5, 1.0e-3)],
)
def test_near_collinear_rank_rejection_is_scale_covariant(dtype, small_scale, eps):
    n = 8
    npd = _np_dtype(dtype)
    rng = np.random.default_rng(37)
    v = rng.normal(size=n)
    v /= np.linalg.norm(v)
    w = rng.normal(size=n)
    w -= w.dot(v) * v
    w /= np.linalg.norm(w)

    for scale in (1.0, small_scale):
        mixer = _mixer((n,), dtype=dtype, depth=2, warmup=1)
        for k, r in enumerate((v, 2.0 * v, 3.0 * v + eps * w)):
            d = np.full(n, scale * (0.2 + 0.1 * k), dtype=npd)
            p = (d.astype(np.float64) + scale * r).astype(npd)
            mixer.observe(_fields((d,), dtype), _fields((p,), dtype))
        prop = mixer.propose(_lower_fields((n,), dtype))
        assert not prop.usable
        assert prop.reason == "rank_deficient"
        assert prop.rank < prop.depth_used == 2


# ---------------------------------------------------------------------------
# 3. Distinct sizes / lower bounds
# ---------------------------------------------------------------------------
def test_distinct_field_sizes_and_lower_bounds_clip():
    sizes = (3, 5)
    dtype = ti.f64
    mixer = _mixer(sizes, dtype=dtype, depth=2, warmup=1)
    d_hist = []
    r_hist = []
    lo_ch = [np.array([0.2, 0.0, 0.5]), np.array([0.0, 0.3, 0.0, 0.4, 0.1])]
    for k in range(2):
        d_ch = [np.full(3, 0.25 + 0.05 * k), np.full(5, 0.2 + 0.04 * k)]
        p_ch = [
            np.array([-0.5, 0.6, 1.7]),
            np.array([1.4, -0.2, 0.5, 0.9, 1.3]),
        ]
        d_hist.append(_concat(d_ch))
        r_hist.append(_concat(p_ch) - _concat(d_ch))
        mixer.observe(_fields(d_ch, dtype), _fields(p_ch, dtype))
    prop = mixer.propose(_fields(lo_ch, dtype), upper=1.0)
    assert prop.usable
    got_ch = [f.to_numpy() for f in mixer.candidate_fields()]
    for ch, lo in zip(got_ch, lo_ch, strict=True):
        assert ch.shape == lo.shape
        assert np.all(ch >= lo - 1e-15) and np.all(ch <= 1.0 + 1e-15)
    ref, _, _, _ = type2_numpy(d_hist, r_hist, sizes, 1.0, 0.0, _concat(lo_ch), 1.0)
    np.testing.assert_allclose(_concat(got_ch), ref, rtol=_RTOL_F64, atol=_RTOL_F64)


# ---------------------------------------------------------------------------
# 4. No-window / disabled / depth-0
# ---------------------------------------------------------------------------
def test_no_window_and_disabled_are_unusable_picard():
    sizes = (6,)
    dtype = ti.f64
    lb = _lower_fields(sizes, dtype)
    d = _fields((np.linspace(0.1, 0.4, 6),), dtype)
    p = _fields((np.linspace(0.2, 0.5, 6),), dtype)

    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    sentinel = np.array(mixer.candidate_fields()[0].to_numpy(), copy=True)
    mixer.candidate_fields()[0].from_numpy(np.full(6, 0.77))
    sentinel_marked = np.full(6, 0.77)
    prop = mixer.propose(lb)
    assert isinstance(prop, AndersonProposal)
    assert not prop.usable and prop.reason == "warmup"
    np.testing.assert_allclose(mixer.candidate_fields()[0].to_numpy(), sentinel_marked)

    mixer.observe(d, p)
    prop = mixer.propose(lb)
    assert not prop.usable and prop.reason == "empty_window"
    np.testing.assert_allclose(mixer.candidate_fields()[0].to_numpy(), sentinel_marked)

    dead = _mixer(sizes, dtype=dtype, depth=0)
    dead.observe(d, p)
    prop = dead.propose(lb)
    assert not prop.usable and prop.reason == "disabled"

    off = _mixer(sizes, dtype=dtype, depth=3, disabled=True)
    off.observe(d, p)
    off.observe(d, p)
    prop = off.propose(lb)
    assert not prop.usable and prop.reason == "disabled"

    # buffers of the live mixer were not overwritten on unusable propose
    assert sentinel.shape == (6,)


# ---------------------------------------------------------------------------
# 5. reject() never inserts an unretained trial
# ---------------------------------------------------------------------------
def test_reject_clears_history_and_does_not_insert_trial():
    sizes = (5,)
    dtype = ti.f64
    rng = np.random.default_rng(21)
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    lb = _lower_fields(sizes, dtype)

    pairs = []
    for _k in range(3):
        d = rng.random(5) * 0.3 + 0.1
        p = rng.random(5) * 0.3 + 0.2
        pairs.append((d, p))
        mixer.observe(_fields((d,), dtype), _fields((p,), dtype))

    prop = mixer.propose(lb)
    assert prop.usable
    rejected = np.array(mixer.candidate_fields()[0].to_numpy(), copy=True)
    mixer.reject()

    # one observe after reject is not a window
    d_a = rng.random(5) * 0.3 + 0.15
    p_a = rng.random(5) * 0.3 + 0.25
    mixer.observe(_fields((d_a,), dtype), _fields((p_a,), dtype))
    prop = mixer.propose(lb)
    assert not prop.usable and prop.reason == "empty_window"

    d_b = rng.random(5) * 0.3 + 0.18
    p_b = rng.random(5) * 0.3 + 0.28
    mixer.observe(_fields((d_b,), dtype), _fields((p_b,), dtype))
    prop = mixer.propose(lb)
    assert prop.usable
    got = _candidate_numpy(mixer, sizes)

    d_hist = [_concat((d_a,)), _concat((d_b,))]
    r_hist = [_concat((p_a,)) - d_hist[0], _concat((p_b,)) - d_hist[1]]
    ref, _, _, _ = type2_numpy(d_hist, r_hist, sizes, 1.0, 0.0, np.zeros(5), 1.0)
    np.testing.assert_allclose(got, ref, rtol=_RTOL_F64, atol=_RTOL_F64)

    # a window that wrongly kept the rejected candidate (or the pre-reject
    # pairs) cannot match the two-point post-reject reference
    leaked = [_concat((d,)) for d, _ in pairs] + [rejected, d_hist[0], d_hist[1]]
    assert not np.allclose(got, rejected)
    assert got.shape == ref.shape
    assert len(leaked) == 6


def test_reject_resets_warmup_counter():
    """reject() must restart warm-up, not keep the pre-rejection observe count."""
    sizes = (4,)
    dtype = ti.f64
    rng = np.random.default_rng(29)
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=5)
    lb = _lower_fields(sizes, dtype)
    for _k in range(5):
        d = rng.random(4) * 0.2 + 0.1
        p = rng.random(4) * 0.2 + 0.2
        mixer.observe(_fields((d,), dtype), _fields((p,), dtype))
    assert mixer.propose(lb).usable
    mixer.reject()
    for _k in range(2):
        d = rng.random(4) * 0.2 + 0.15
        p = rng.random(4) * 0.2 + 0.25
        mixer.observe(_fields((d,), dtype), _fields((p,), dtype))
    prop = mixer.propose(lb)
    assert not prop.usable
    assert prop.reason == "warmup"


def test_discard_latest_observation_preserves_wrapped_older_pairs():
    """Controller rejection drops one pair without corrupting ring order."""
    sizes = (7,)
    dtype = ti.f64
    rng = np.random.default_rng(91)
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    lb = _lower_fields(sizes, dtype)
    pairs = []
    for _ in range(5):
        d = 0.2 + 0.2 * rng.random(7)
        p = 0.3 + 0.3 * rng.random(7)
        pairs.append((d, p))
        mixer.observe(_fields((d,), dtype), _fields((p,), dtype))

    assert mixer.propose(lb).usable
    mixer.discard_latest_observation()

    d_new = 0.2 + 0.2 * rng.random(7)
    p_new = 0.3 + 0.3 * rng.random(7)
    mixer.observe(_fields((d_new,), dtype), _fields((p_new,), dtype))
    prop = mixer.propose(lb)
    assert prop.usable and prop.depth_used == 3

    retained = [*pairs[-4:-1], (d_new, p_new)]
    d_hist = [_concat((d,)) for d, _ in retained]
    r_hist = [_concat((p,)) - d for d, p in retained]
    ref, _, _, _ = type2_numpy(d_hist, r_hist, sizes, 1.0, 0.0, np.zeros(7), 1.0)
    np.testing.assert_allclose(_candidate_numpy(mixer, sizes), ref, rtol=_RTOL_F64, atol=_RTOL_F64)


def test_propose_does_not_record_the_candidate():
    sizes = (4,)
    dtype = ti.f64
    rng = np.random.default_rng(22)
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    lb = _lower_fields(sizes, dtype)
    hist_d = []
    hist_r = []
    for _k in range(2):
        d = rng.random(4) * 0.2 + 0.2
        p = rng.random(4) * 0.2 + 0.3
        hist_d.append(d.copy())
        hist_r.append(p - d)
        mixer.observe(_fields((d,), dtype), _fields((p,), dtype))
    prop = mixer.propose(lb)
    assert prop.usable
    trial = np.array(mixer.candidate_fields()[0].to_numpy(), copy=True)

    d3 = rng.random(4) * 0.2 + 0.25
    p3 = rng.random(4) * 0.2 + 0.35
    mixer.observe(_fields((d3,), dtype), _fields((p3,), dtype))
    prop = mixer.propose(lb)
    assert prop.usable
    got = _candidate_numpy(mixer, sizes)

    d_hist = [_concat((x,)) for x in (*hist_d, d3)]
    r_hist = [_concat((x,)) for x in (*hist_r, p3 - d3)]
    ref, _, _, _ = type2_numpy(d_hist, r_hist, sizes, 1.0, 0.0, np.zeros(4), 1.0)
    np.testing.assert_allclose(got, ref, rtol=_RTOL_F64, atol=_RTOL_F64)
    # if propose() had observed ``trial``, the 4-iterate window would differ
    leaked_d = [_concat((x,)) for x in (*hist_d, trial, d3)]
    leaked_r = [*list(r_hist[:2]), np.zeros(4), r_hist[2]]
    leaked, _, _, _ = type2_numpy(leaked_d, leaked_r, sizes, 1.0, 0.0, np.zeros(4), 1.0)
    assert not np.allclose(ref, leaked)


# ---------------------------------------------------------------------------
# 6. accept() then observe uses the retained state
# ---------------------------------------------------------------------------
def test_accept_then_observe_uses_retained_state():
    sizes = (6,)
    dtype = ti.f64
    rng = np.random.default_rng(23)
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    lb = _lower_fields(sizes, dtype)

    d_hist = []
    r_hist = []
    for _k in range(2):
        d = rng.random(6) * 0.2 + 0.2
        p = rng.random(6) * 0.2 + 0.35
        d_hist.append(d.copy())
        r_hist.append(p - d)
        mixer.observe(_fields((d,), dtype), _fields((p,), dtype))

    prop = mixer.propose(lb)
    assert prop.usable
    retained = np.array(mixer.candidate_fields()[0].to_numpy(), copy=True)
    mixer.accept()

    # residual that depends on the accepted iterate
    p_next = 0.5 * retained
    mixer.observe(_fields((retained,), dtype), _fields((p_next,), dtype))
    prop = mixer.propose(lb)
    assert prop.usable
    got = _candidate_numpy(mixer, sizes)

    d_all = [_concat((x,)) for x in (*d_hist, retained)]
    r_all = [_concat((x,)) for x in (*r_hist, p_next - retained)]
    ref, _, _, _ = type2_numpy(d_all, r_all, sizes, 1.0, 0.0, np.zeros(6), 1.0)
    np.testing.assert_allclose(got, ref, rtol=_RTOL_F64, atol=_RTOL_F64)

    # using Picard instead of the accepted iterate as next d_k would differ
    p_wrong = 0.5 * d_hist[-1]
    d_wrong = [_concat((x,)) for x in (*d_hist, d_hist[-1])]
    r_wrong = [_concat((x,)) for x in (*r_hist, p_wrong - d_hist[-1])]
    wrong, _, _, _ = type2_numpy(d_wrong, r_wrong, sizes, 1.0, 0.0, np.zeros(6), 1.0)
    assert not np.allclose(ref, wrong)


# ---------------------------------------------------------------------------
# 7. Recorded residual history on a contractive affine map
# ---------------------------------------------------------------------------
def _affine_residuals(backend):
    n = 8
    dtype = ti.f64
    # diagonal contraction, spectral radius 0.4; this is NOT a bound on
    # Anderson iteration count and the test does not claim a speedup.
    a_diag = np.linspace(0.05, 0.40, n)
    c = np.linspace(-0.1, 0.1, n)
    mixer = _mixer((n,), dtype=dtype, depth=3, beta=1.0, warmup=1, small_solve_backend=backend)
    lb = _field(np.full(n, -2.0), dtype)
    x = np.linspace(0.2, -0.2, n)
    residuals = []
    for _k in range(25):
        y = c + a_diag * x
        residuals.append(float(np.linalg.norm(y - x)))
        if residuals[-1] < 1e-12:
            x = y
            break
        mixer.observe(_fields((x,), dtype), _fields((y,), dtype))
        prop = mixer.propose((lb,), upper=2.0)
        if prop.usable:
            x = np.array(mixer.candidate_fields()[0].to_numpy(), dtype=np.float64)
            mixer.accept()
        else:
            x = y
    return residuals


def test_recorded_convergence_on_affine_contraction():
    residuals = _affine_residuals("auto")
    assert len(residuals) >= 2
    assert all(math.isfinite(r) for r in residuals)
    assert residuals[-1] < residuals[0]
    # recorded history is the deliverable; spectral radius is not an AA bound
    assert residuals[-1] < 1e-8


def _require_device_small_solvers():
    solvers = getattr(getattr(ti, "nw", None), "solvers", None)
    if not all(callable(getattr(solvers, name, None)) for name in ("sym_eigvals", "sym_lstsq")):
        pytest.skip("NW Engine small dense solvers unavailable")
    if ti.lang.impl.current_cfg().arch not in (ti.cpu, ti.cuda):
        pytest.skip("NW Engine small dense solvers require CPU or CUDA")


def test_small_solve_backend_selection():
    assert _mixer((2,), small_solve_backend="host").small_solve_backend == "host"
    assert _mixer((2,), depth=9).small_solve_backend == "host"
    with pytest.raises(ValueError, match="depth <= 8"):
        _mixer((2,), depth=9, small_solve_backend="device")
    with pytest.raises(ValueError, match="small_solve_backend"):
        _mixer((2,), small_solve_backend="unknown")


def test_auto_uses_host_without_small_solvers(monkeypatch):
    monkeypatch.delattr(ti, "nw", raising=False)
    assert _mixer((2,)).small_solve_backend == "host"
    with pytest.raises(ValueError, match="requires NW Engine"):
        _mixer((2,), small_solve_backend="device")


def test_device_and_host_affine_convergence():
    _require_device_small_solvers()
    assert _mixer((2,)).small_solve_backend == "device"
    host = _affine_residuals("host")
    device = _affine_residuals("device")
    assert abs(len(device) - len(host)) <= 1
    assert max(device[-1], host[-1]) < 1e-12
    assert device[-1] == pytest.approx(host[-1], abs=1e-14)


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("factor, expected_rank", [(0.999, 1), (1.001, 2)])
@pytest.mark.parametrize("backend", ["host", "device"])
def test_rank_near_relative_cutoff(dtype, factor, expected_rank, backend):
    if backend == "device":
        _require_device_small_solvers()
    # Orthogonal secants give a diagonal Gram with this eigenvalue ratio.
    small = math.sqrt(factor * default_anderson_rank_tol(dtype))
    mixer = _mixer((2,), dtype=dtype, depth=2, regularizer=1.0, small_solve_backend=backend)
    zero = _field([0, 0], dtype)
    for residual in ([0, 0], [1, 0], [1, small]):
        mixer.observe([zero], [_field(residual, dtype)])
    proposal = mixer.propose_unbounded()
    assert proposal.rank == expected_rank
    assert proposal.reason == ("" if expected_rank == 2 else "rank_deficient")


# ---------------------------------------------------------------------------
# 8. reset()
# ---------------------------------------------------------------------------
def test_reset_clears_attempt_local_history():
    sizes = (4,)
    dtype = ti.f64
    rng = np.random.default_rng(24)
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    lb = _lower_fields(sizes, dtype)
    for _k in range(3):
        d = rng.random(4) * 0.3
        p = rng.random(4) * 0.3 + 0.1
        mixer.observe(_fields((d,), dtype), _fields((p,), dtype))
    assert mixer.propose(lb).usable

    mixer.reset()
    prop = mixer.propose(lb)
    assert not prop.usable and prop.reason == "warmup"

    d = rng.random(4) * 0.3
    p = rng.random(4) * 0.3 + 0.1
    mixer.observe(_fields((d,), dtype), _fields((p,), dtype))
    prop = mixer.propose(lb)
    assert not prop.usable and prop.reason == "empty_window"


# ---------------------------------------------------------------------------
# 9. field-valued upper bounds + bounded rank-window reduction
#
# One bounded *linear* fixed-point
# fixture carries all three required properties at once:
#   - a slow scalar contraction a=0.814 (the measured target rate) shared by
#     every component, so unclipped secant columns point in exactly the same
#     direction (rank 1) for any window -- a genuine dependent-column history,
#     not a hand-perturbed near-collinear vector;
#   - a nonuniform (cap-like) per-DOF upper bound that only a subset of
#     components reach, so the fourth iterate's secant column decorrelates
#     from the first two: depth-3 is exactly rank-deficient (rank=2) while
#     depth-2 (the two most recent columns) is exactly rank=2=m, i.e. usable;
#   - the bound is a genuine per-channel field array (0.40/0.42/1.0/1.0/0.44/1.0),
#     not a scalar.
# ---------------------------------------------------------------------------
def _bounded_linear_fixture():
    """Four (d, r) pairs from d_{k+1} = clip(f(d_k)), f(x) = c + a*x, a=0.814.

    Returns ``(d_list, p_list, lower, upper)`` as float64 numpy arrays,
    oldest to newest. Verified (see dev-scratch prototype, not committed):
    depth-3 Gram has rank 2 (< 3, deficient); the depth-2 window built from
    the 3 most recent pairs has rank 2 (= 2, usable).
    """
    n = 6
    a = 0.814
    lower = np.zeros(n, dtype=np.float64)
    upper = np.array([0.40, 0.42, 1.0, 1.0, 0.44, 1.0], dtype=np.float64)
    x_star = np.array([0.9, 0.9, 0.8, 0.8, 0.9, 0.8], dtype=np.float64)
    c = x_star * (1.0 - a)
    x0 = np.full(n, 0.10, dtype=np.float64)

    def f(x):
        return c + a * x

    d = [x0]
    p = [f(x0)]
    for _ in range(3):
        d_next = np.clip(p[-1], lower, upper)
        d.append(d_next)
        p.append(f(d_next))
    return d, p, lower, upper


def _clip_upper_ref(d_hist, r_hist, sizes, beta, lam, lower, upper_arr):
    """Independent Type-II reference (module docstring §5) with array upper."""
    return type2_numpy(d_hist, r_hist, sizes, beta, lam, lower, upper_arr)


def test_field_upper_bound_reduces_dependent_depth3_to_usable_depth2():
    """Formula match, feasibility, untouched caller fields, depth reduction."""
    dtype = ti.f64
    n = 6
    sizes = (n,)
    d_list, p_list, lower_np, upper_np = _bounded_linear_fixture()

    lower_field = _field(lower_np, dtype)
    upper_field = _field(upper_np, dtype)

    # --- default (reduce_rank_window=False): depth-3 is reported deficient,
    # no smaller window is attempted -- old behavior for existing callers.
    mixer_off = _mixer(sizes, dtype=dtype, depth=3, warmup=1)
    for dd, pp in zip(d_list, p_list, strict=True):
        mixer_off.observe(_fields((dd,), dtype), _fields((pp,), dtype))
    prop_off = mixer_off.propose([lower_field], upper=[upper_field])
    assert not prop_off.usable
    assert prop_off.reason == "rank_deficient"
    assert prop_off.depth_used == 3
    assert prop_off.rank == 2

    # --- opt-in (reduce_rank_window=True): retries at depth 2 and succeeds.
    mixer_on = _mixer(sizes, dtype=dtype, depth=3, warmup=1, reduce_rank_window=True)
    for dd, pp in zip(d_list, p_list, strict=True):
        mixer_on.observe(_fields((dd,), dtype), _fields((pp,), dtype))

    lower_before = np.array(lower_field.to_numpy(), copy=True)
    upper_before = np.array(upper_field.to_numpy(), copy=True)
    prop_on = mixer_on.propose([lower_field], upper=[upper_field])
    assert prop_on.usable and prop_on.reason == ""
    assert prop_on.depth_used == 2
    assert prop_on.rank == 2
    assert math.isfinite(prop_on.conditioning)

    # caller's lower/upper fields are untouched by propose()
    np.testing.assert_array_equal(lower_field.to_numpy(), lower_before)
    np.testing.assert_array_equal(upper_field.to_numpy(), upper_before)

    # depth-2 window uses the 3 most recent pairs (drops the oldest)
    d_hist = [d_list[1], d_list[2], d_list[3]]
    r_hist = [p_list[1] - d_list[1], p_list[2] - d_list[2], p_list[3] - d_list[3]]
    ref, gamma_ref, _, _ = _clip_upper_ref(d_hist, r_hist, sizes, 1.0, 0.0, lower_np, upper_np)

    got = _candidate_numpy(mixer_on, sizes)
    np.testing.assert_allclose(got, ref, rtol=_RTOL_F64, atol=_RTOL_F64)
    assert prop_on.coefficient_norm == pytest.approx(np.linalg.norm(gamma_ref), rel=_RTOL_F64)

    # feasibility: elementwise within [lower, upper]
    assert np.all(got >= lower_np - 1e-12)
    assert np.all(got <= upper_np + 1e-12)


def test_zero_and_nonfinite_windows_never_reduce_even_when_enabled():
    """reduce_rank_window=True must not fabricate acceleration on zero/NaN windows."""
    dtype = ti.f64
    n = 6
    sizes = (n,)
    lb = _lower_fields(sizes, dtype)

    # zero window (duplicate pair): stays unusable, not retried at a smaller depth
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1, reduce_rank_window=True)
    d0 = np.full(n, 0.3)
    p0 = np.full(n, 0.4)
    mixer.observe(_fields((d0,), dtype), _fields((p0,), dtype))
    mixer.observe(_fields((d0,), dtype), _fields((p0,), dtype))
    prop = mixer.propose(lb)
    assert not prop.usable and prop.reason == "zero_window"
    assert math.isnan(prop.coefficient_norm)

    # nonfinite window: stays unusable, not retried at a smaller depth
    mixer2 = _mixer(sizes, dtype=dtype, depth=3, warmup=1, reduce_rank_window=True)
    d_ok = np.linspace(0.1, 0.4, n)
    p_ok = np.linspace(0.2, 0.5, n)
    p_nan = d_ok.copy()
    p_nan[3] = np.nan
    mixer2.observe(_fields((d_ok,), dtype), _fields((p_ok,), dtype))
    mixer2.observe(_fields((d_ok,), dtype), _fields((p_nan,), dtype))
    prop2 = mixer2.propose(lb)
    assert not prop2.usable and prop2.reason == "nonfinite"


def test_scalar_upper_unaffected_by_reduce_rank_window_flag():
    """Existing scalar-upper callers see identical results whether or not the new opt-in flag is set, as long as the window is not rank-deficient."""
    dtype = ti.f64
    n = 6
    sizes = (n,)
    rng = np.random.default_rng(3)
    lb = _lower_fields(sizes, dtype)

    d_hist = []
    r_hist = []
    triples = []
    for k in range(3):
        d = 0.1 * (k + 1) + 0.01 * rng.random(n)
        p = 0.15 * (k + 1) + 0.02 * rng.random(n)
        triples.append((d.copy(), p.copy()))
        d_hist.append(d)
        r_hist.append(p - d)

    results = []
    for reduce_flag in (False, True):
        mixer = _mixer(sizes, dtype=dtype, depth=2, warmup=1, reduce_rank_window=reduce_flag)
        for d, p in triples:
            mixer.observe(_fields((d,), dtype), _fields((p,), dtype))
        prop = mixer.propose(lb, upper=1.0)
        assert prop.usable and prop.depth_used == 2
        results.append((prop, _candidate_numpy(mixer, sizes)))

    (prop_off, cand_off), (prop_on, cand_on) = results
    np.testing.assert_allclose(cand_on, cand_off, rtol=_RTOL_F64, atol=_RTOL_F64)
    assert prop_on.rank == prop_off.rank
    assert prop_on.depth_used == prop_off.depth_used

    ref, _, _, _ = type2_numpy(d_hist, r_hist, sizes, 1.0, 0.0, np.zeros(n), 1.0)
    np.testing.assert_allclose(cand_off, ref, rtol=_RTOL_F64, atol=_RTOL_F64)
    assert np.all(cand_off >= -1e-12) and np.all(cand_off <= 1.0 + 1e-12)


def test_field_upper_shape_mismatch_raises():
    dtype = ti.f64
    n = 6
    sizes = (n,)
    mixer = _mixer(sizes, dtype=dtype, depth=2, warmup=1)
    lb = _lower_fields(sizes, dtype)
    bad_upper = [_field(np.ones(n + 1), dtype)]
    with pytest.raises(ValueError):
        mixer.propose(lb, upper=bad_upper)


# ---------------------------------------------------------------------------
# 10. clipping_change_norm vs projection_magnitude
# ---------------------------------------------------------------------------
def _weighted(vec, sizes):
    return float(np.sqrt(np.dot(vec, _weight_vec(sizes) * vec)))


def test_clipping_change_norm_is_the_box_projection_not_the_extrapolation():
    """Multi-channel, scalar upper, clipping on both channels: matches NumPy."""
    dtype = ti.f64
    sizes = (4, 7)
    rng = np.random.default_rng(4)
    mixer = _mixer(sizes, dtype=dtype, depth=3, beta=1.0, warmup=1)
    lowers_ch = [
        np.array([0.15, 0.0, 0.4, 0.0], dtype=np.float64),
        np.array([0.0, 0.25, 0.0, 0.0, 0.35, 0.0, 0.1], dtype=np.float64),
    ]
    lower = _concat(lowers_ch)
    d_hist, r_hist = [], []
    for k in range(3):
        d_ch = [0.2 + 0.05 * k + 0.02 * rng.random(n) for n in sizes]
        p_ch = [
            np.array([-0.2, 0.3, 1.4, 0.5]) if k == 2 else 0.25 + 0.08 * k + 0.03 * rng.random(4),
            0.15 + 0.07 * k + 0.04 * rng.random(7),
        ]
        if k == 2:
            p_ch[1] = np.array([1.2, -0.1, 0.4, 0.9, 0.2, 1.5, 0.05], dtype=np.float64)
        d_hist.append(_concat(d_ch))
        r_hist.append(_concat(p_ch) - _concat(d_ch))
        _observe_numpy_pair(d_ch, p_ch, mixer, dtype)

    prop = mixer.propose(_fields(lowers_ch, dtype), upper=1.0)
    assert prop.usable
    ref, _gamma, proj, unclipped = type2_numpy(d_hist, r_hist, sizes, 1.0, 0.0, lower, 1.0)
    expected_clip = _weighted(ref - unclipped, sizes)
    assert expected_clip > 0.0  # the fixture really clips
    assert prop.clipping_change_norm == pytest.approx(expected_clip, rel=_RTOL_F64)
    # the two diagnostics measure different things and disagree here
    assert prop.projection_magnitude == pytest.approx(proj, rel=_RTOL_F64)
    assert abs(prop.projection_magnitude - prop.clipping_change_norm) > 1e-3


def test_clipping_change_norm_with_field_upper_bounds():
    """Per-DOF cap (the AA-02 bounded fixture): the clip norm is the cap's."""
    dtype = ti.f64
    sizes = (6,)
    d_list, p_list, lower_np, upper_np = _bounded_linear_fixture()
    mixer = _mixer(sizes, dtype=dtype, depth=3, warmup=1, reduce_rank_window=True)
    for dd, pp in zip(d_list, p_list, strict=True):
        mixer.observe(_fields((dd,), dtype), _fields((pp,), dtype))
    prop = mixer.propose([_field(lower_np, dtype)], upper=[_field(upper_np, dtype)])
    assert prop.usable and prop.depth_used == 2
    d_hist = [d_list[1], d_list[2], d_list[3]]
    r_hist = [p_list[k] - d_list[k] for k in (1, 2, 3)]
    ref, _g, _p, unclipped = type2_numpy(d_hist, r_hist, sizes, 1.0, 0.0, lower_np, upper_np)
    assert prop.clipping_change_norm == pytest.approx(
        _weighted(ref - unclipped, sizes), rel=_RTOL_F64, abs=1e-15
    )


def test_clipping_change_norm_is_zero_inside_the_box_and_nan_when_unusable():
    dtype = ti.f64
    sizes = (5,)
    mixer = _mixer(sizes, dtype=dtype, depth=2, warmup=1)
    lb = _lower_fields(sizes, dtype)
    # Unusable (one observation): nan, never a fabricated 0.
    mixer.observe(_fields((np.full(5, 0.10),), dtype), _fields((np.full(5, 0.20),), dtype))
    prop0 = mixer.propose(lb)
    assert not prop0.usable and math.isnan(prop0.clipping_change_norm)
    # A contraction well inside [0, 1]: nothing is clipped.
    rng = np.random.default_rng(11)
    for k in range(2):
        d = 0.2 + 0.05 * k + 0.01 * rng.random(5)
        mixer.observe(_fields((d,), dtype), _fields((0.5 * d + 0.1,), dtype))
    prop = mixer.propose(lb)
    assert prop.usable
    assert prop.clipping_change_norm == 0.0
    assert prop.projection_magnitude > 0.0


def test_history_count_tracks_observe_discard_and_reset():
    dtype = ti.f64
    sizes = (3,)
    mixer = _mixer(sizes, dtype=dtype, depth=2, warmup=1)
    assert mixer.history_count == 0
    for k in range(4):
        d = np.full(3, 0.1 * (k + 1))
        mixer.observe(_fields((d,), dtype), _fields((d + 0.05,), dtype))
    assert mixer.history_count == 3  # depth + 1 slots, oldest evicted
    mixer.discard_latest_observation()
    assert mixer.history_count == 2
    mixer.reset()
    assert mixer.history_count == 0


# ---------------------------------------------------------------------------
# Shared NumPy helpers
# ---------------------------------------------------------------------------


def _field_f64(values, dtype=ti.f64):
    arr = np.asarray(values, dtype=np.float64)
    f = ti.field(dtype, shape=arr.shape)
    f.from_numpy(arr)
    return f


def _pack_scalar(vec) -> np.ndarray:
    """(n,) -> (n, 1), the to_numpy()/from_numpy() layout of a mat_dim=1
    matrix field (Taichi collapses a 1x1 "matrix" field to a vector-shaped
    array, not (n, 1, 1))."""
    n = vec.shape[0]
    arr = np.zeros((n, 1), dtype=np.float64)
    arr[:, 0] = vec
    return arr


def _unpack_scalar(field) -> np.ndarray:
    return np.asarray(field.to_numpy()[:, 0], dtype=np.float64)


def _matrix_field(dims, mat_dim, dtype=ti.f64):
    return ti.Matrix.field(mat_dim, mat_dim, dtype=dtype, shape=dims)


def _set_matrix_field(field, arr) -> None:
    field.from_numpy(np.ascontiguousarray(arr, dtype=np.float64))


def type2_ref_unbounded(d_hist, r_hist, weights, beta, lam):
    """Independent Type-II Anderson candidate, NO box projection.

    ``d_hist``/``r_hist`` are lists of concatenated float64 vectors, oldest
    to newest (length m+1). Mirrors the module docstring formula; never
    calls AndersonMixer/TensorAndersonMixer.
    """
    m = len(d_hist) - 1
    delta_d = np.column_stack([d_hist[j + 1] - d_hist[j] for j in range(m)])
    delta_r = np.column_stack([r_hist[j + 1] - r_hist[j] for j in range(m)])
    w = weights
    gram = delta_r.T @ (w[:, None] * delta_r)
    rhs = delta_r.T @ (w * r_hist[-1])
    system = gram + lam * np.eye(m, dtype=np.float64)
    gamma = np.linalg.lstsq(system, rhs, rcond=None)[0]
    combo = (delta_d + beta * delta_r) @ gamma
    candidate = d_hist[-1] + beta * r_hist[-1] - combo
    return candidate, gamma


def _spd_matrix(rng, n, cond=1.0):
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    vals = np.geomspace(1.0, cond, n)
    return (q * vals) @ q.T


# ---------------------------------------------------------------------------
# 1. AndersonMixer.propose_unbounded vs NumPy; propose() still clips
# ---------------------------------------------------------------------------


def test_propose_unbounded_matches_numpy_and_propose_still_clips():
    dtype = ti.f64
    n = 5
    beta = 1.0
    lam = 0.0
    mixer = AndersonMixer(
        [Layout(ndim=1, dims=(n,), kind="scalar")],
        dtype=dtype,
        depth=2,
        beta=beta,
        warmup=1,
        regularizer=lam,
    )

    # values far outside [0, 1], including negative, so clipping (if it
    # happened) would be unmissable
    d_vals = [
        np.array([-40.0, 12.0, 80.0, -5.0, 3.0]),
        np.array([-30.0, 25.0, 60.0, -2.0, 9.0]),
        np.array([-55.0, 5.0, 95.0, -20.0, -1.0]),
    ]
    p_vals = [
        np.array([-20.0, 30.0, 55.0, -60.0, 40.0]),
        np.array([15.0, -45.0, 100.0, -8.0, 22.0]),
        np.array([-90.0, 70.0, 10.0, -33.0, 65.0]),
    ]
    d_hist, r_hist = [], []
    for d, p in zip(d_vals, p_vals, strict=True):
        d_hist.append(d.copy())
        r_hist.append(p - d)
        mixer.observe([_field_f64(d, dtype)], [_field_f64(p, dtype)])

    prop_unb = mixer.propose_unbounded()
    assert prop_unb.usable and prop_unb.reason == ""
    assert prop_unb.clipping_change_norm == 0.0
    got_unb = mixer.candidate_fields()[0].to_numpy()

    w = np.full(n, 1.0 / n)
    ref, gamma_ref = type2_ref_unbounded(d_hist, r_hist, w, beta, lam)
    np.testing.assert_allclose(got_unb, ref, rtol=1e-10, atol=1e-8)
    assert prop_unb.coefficient_norm == pytest.approx(np.linalg.norm(gamma_ref), rel=1e-10)
    # the fixture genuinely leaves [0, 1]
    assert np.any(got_unb < 0.0) or np.any(got_unb > 1.0)

    # regression: propose() on the SAME window still clips to [lower, upper]
    lb = [_field_f64(np.zeros(n), dtype)]
    prop_clip = mixer.propose(lb, upper=1.0)
    assert prop_clip.usable
    got_clip = mixer.candidate_fields()[0].to_numpy()
    assert np.all(got_clip >= -1e-12) and np.all(got_clip <= 1.0 + 1e-12)
    assert not np.allclose(got_clip, got_unb)


# ---------------------------------------------------------------------------
# 2. TensorAndersonMixer: Frobenius/voxel reference, affine invariant
# ---------------------------------------------------------------------------


def test_tensor_anderson_mixer_matches_numpy_frobenius_reference():
    dims = (4, 4, 2)
    mat_dim = 3
    n = 4 * 4 * 2
    beta = 1.0
    dtype = ti.f64
    mixer = TensorAndersonMixer(dims, mat_dim, dtype=dtype, depth=3, beta=beta)

    rng = np.random.default_rng(13)
    d_hist_flat, r_hist_flat = [], []
    for k in range(3):
        x_arr = 5.0 * (k + 1) * rng.standard_normal((*dims, mat_dim, mat_dim))
        f_arr = x_arr + 2.0 * rng.standard_normal((*dims, mat_dim, mat_dim))
        xf = _matrix_field(dims, mat_dim, dtype)
        ff = _matrix_field(dims, mat_dim, dtype)
        _set_matrix_field(xf, x_arr)
        _set_matrix_field(ff, f_arr)
        mixer.observe(xf, ff)
        d_hist_flat.append(x_arr.reshape(-1).astype(np.float64))
        r_hist_flat.append((f_arr - x_arr).reshape(-1).astype(np.float64))

    out = _matrix_field(dims, mat_dim, dtype)
    prop = mixer.propose_into(out)
    assert prop.usable and prop.reason == ""
    got = out.to_numpy().reshape(-1).astype(np.float64)

    # Frobenius-per-voxel weighting: uniform 1/n on all mat_dim**2 channels,
    # no Voigt shear weighting -- a flat concatenation with uniform weight
    # 1/n reproduces exactly this metric.
    w = np.full(n * mat_dim * mat_dim, 1.0 / n)
    ref, gamma_ref = type2_ref_unbounded(d_hist_flat, r_hist_flat, w, beta, 0.0)
    np.testing.assert_allclose(got, ref, rtol=1e-7, atol=1e-6)
    assert prop.coefficient_norm == pytest.approx(np.linalg.norm(gamma_ref), rel=1e-6)
    assert prop.clipping_change_norm == 0.0


def test_tensor_anderson_mixer_preserves_mean_and_symmetry_without_clipping_strain():
    dims = (3, 3, 2)
    mat_dim = 3
    dtype = ti.f64
    mixer = TensorAndersonMixer(dims, mat_dim, dtype=dtype, depth=3, beta=1.0)
    rng = np.random.default_rng(21)

    # a large "strain-like" mean, far outside any [0, 1] damage-style box
    mean_m = np.array(
        [[200.0, 30.0, -15.0], [30.0, -80.0, 5.0], [-15.0, 5.0, 60.0]], dtype=np.float64
    )
    spatial_axes = tuple(range(len(dims)))

    def sym_zero_mean(scale):
        raw = scale * rng.standard_normal((*dims, mat_dim, mat_dim))
        sym = 0.5 * (raw + np.swapaxes(raw, -1, -2))
        sym -= sym.mean(axis=spatial_axes, keepdims=True)
        return sym

    for k in range(3):
        x_arr = mean_m + sym_zero_mean(50.0 * (k + 1))
        f_arr = mean_m + sym_zero_mean(80.0 * (k + 1))
        xf = _matrix_field(dims, mat_dim, dtype)
        ff = _matrix_field(dims, mat_dim, dtype)
        _set_matrix_field(xf, x_arr)
        _set_matrix_field(ff, f_arr)
        mixer.observe(xf, ff)

    out = _matrix_field(dims, mat_dim, dtype)
    prop = mixer.propose_into(out)
    assert prop.usable

    got = out.to_numpy()
    mean_got = got.mean(axis=spatial_axes)
    np.testing.assert_allclose(mean_got, mean_m, rtol=1e-13, atol=1e-8)
    np.testing.assert_allclose(got, np.swapaxes(got, -1, -2), rtol=1e-12, atol=1e-9)
    # unbounded: the large strain-like values are not clipped to [0, 1]
    assert np.any(got > 1.0)
    assert np.any(got < 0.0)


# ---------------------------------------------------------------------------
# Physics fixtures for the full safeguarded solver
# ---------------------------------------------------------------------------


class LinearOps:
    """R(x) = K @ (x - x_star); P a caller-supplied approximate inverse.

    The scalar unknown lives in the (0, 0) entry of a mat_dim=1 matrix
    field, driving SafeguardedAndersonFixedPoint((n,), 1, ...) directly.
    """

    def __init__(self, K, P, x_star, x0, tol, admissible_fn=None):
        self.K = np.asarray(K, dtype=np.float64)
        self.P = np.asarray(P, dtype=np.float64)
        self.x_star = np.asarray(x_star, dtype=np.float64)
        self.tol = float(tol)
        self.n = self.K.shape[0]
        self.x = ti.Matrix.field(1, 1, dtype=ti.f64, shape=(self.n,))
        self.x.from_numpy(_pack_scalar(np.asarray(x0, dtype=np.float64)))
        self._admissible_fn = admissible_fn
        self._R_last = None
        self.evaluate_calls = 0
        self.increment_calls = 0
        self.on_increment = None

    def evaluate(self) -> FixedPointEvaluation:
        self.evaluate_calls += 1
        xv = _unpack_scalar(self.x)
        finite = bool(np.all(np.isfinite(xv)))
        admissible = finite
        if admissible and self._admissible_fn is not None:
            admissible = bool(self._admissible_fn(xv))
        R = self.K @ (xv - self.x_star) if finite else np.full(self.n, np.nan)
        self._R_last = R
        norm = float(np.linalg.norm(R)) if finite else float("nan")
        converged = bool(admissible and math.isfinite(norm) and norm <= self.tol)
        return FixedPointEvaluation(residual_norm=norm, converged=converged, admissible=admissible)

    def increment(self, out, omega: float) -> None:
        self.increment_calls += 1
        g = -float(omega) * (self.P @ self._R_last)
        out.from_numpy(_pack_scalar(g))
        if self.on_increment is not None:
            self.on_increment(self)


class NonlinearOps:
    """R(x) = k*(x-x*) + c*(x-x*)**3 - b, elementwise (diagonal K)."""

    def __init__(self, k, c, b, x_star, x0, tol, p=None, admissible_fn=None):
        self.k = np.asarray(k, dtype=np.float64)
        self.c = float(c)
        self.b = np.asarray(b, dtype=np.float64)
        self.x_star = np.asarray(x_star, dtype=np.float64)
        self.tol = float(tol)
        self.n = self.k.shape[0]
        self.p = np.asarray(p, dtype=np.float64) if p is not None else 1.0 / self.k
        self.x = ti.Matrix.field(1, 1, dtype=ti.f64, shape=(self.n,))
        self.x.from_numpy(_pack_scalar(np.asarray(x0, dtype=np.float64)))
        self._admissible_fn = admissible_fn
        self._R_last = None
        self.evaluate_calls = 0
        self.increment_calls = 0

    def _residual(self, xv):
        u = xv - self.x_star
        return self.k * u + self.c * u**3 - self.b

    def evaluate(self) -> FixedPointEvaluation:
        self.evaluate_calls += 1
        xv = _unpack_scalar(self.x)
        finite = bool(np.all(np.isfinite(xv)))
        admissible = finite
        if admissible and self._admissible_fn is not None:
            admissible = bool(self._admissible_fn(xv))
        R = self._residual(xv) if finite else np.full(self.n, np.nan)
        self._R_last = R
        norm = float(np.linalg.norm(R)) if finite else float("nan")
        converged = bool(admissible and math.isfinite(norm) and norm <= self.tol)
        return FixedPointEvaluation(residual_norm=norm, converged=converged, admissible=admissible)

    def increment(self, out, omega: float) -> None:
        self.increment_calls += 1
        g = -float(omega) * (self.p * self._R_last)
        out.from_numpy(_pack_scalar(g))


class RankOneModeOps:
    """R(x) = (lam*t + mu*t**3) * v, t = v @ (x - x_star): a single scalar mode."""

    def __init__(self, v, lam, mu, x_star, x0, tol, p_scale=1.0):
        self.v = np.asarray(v, dtype=np.float64)
        self.lam = float(lam)
        self.mu = float(mu)
        self.x_star = np.asarray(x_star, dtype=np.float64)
        self.tol = float(tol)
        self.n = self.v.shape[0]
        self.p_scale = float(p_scale)
        self.x = ti.Matrix.field(1, 1, dtype=ti.f64, shape=(self.n,))
        self.x.from_numpy(_pack_scalar(np.asarray(x0, dtype=np.float64)))
        self._R_last = None
        self.evaluate_calls = 0
        self.increment_calls = 0

    def evaluate(self) -> FixedPointEvaluation:
        self.evaluate_calls += 1
        xv = _unpack_scalar(self.x)
        finite = bool(np.all(np.isfinite(xv)))
        t = float(self.v @ (xv - self.x_star)) if finite else float("nan")
        R = (self.lam * t + self.mu * t**3) * self.v if finite else np.full(self.n, np.nan)
        self._R_last = R
        norm = float(np.linalg.norm(R)) if finite else float("nan")
        converged = bool(finite and math.isfinite(norm) and norm <= self.tol)
        return FixedPointEvaluation(residual_norm=norm, converged=converged, admissible=finite)

    def increment(self, out, omega: float) -> None:
        self.increment_calls += 1
        g = -float(omega) * self.p_scale * self._R_last
        out.from_numpy(_pack_scalar(g))


# ---------------------------------------------------------------------------
# 3. Linear SPD fixed point
# ---------------------------------------------------------------------------


def test_solve_linear_spd_converges_to_numpy_solution():
    n = 6
    rng = np.random.default_rng(101)
    K = _spd_matrix(rng, n, cond=8.0)
    x_star = np.linspace(-1.0, 1.5, n)
    b = K @ x_star
    x0 = x_star + rng.normal(scale=1.0, size=n)
    P = np.diag(1.0 / np.diag(K))
    tol = 1e-9

    ops = LinearOps(K, P, x_star, x0, tol)
    cfg = SafeguardedAndersonConfig(depth=4, omega=1.0, max_iterations=200, max_evaluations=4000)
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)
    result = solver.solve(ops)

    assert result.converged, result.status
    x_ref = np.linalg.solve(K, b)
    np.testing.assert_allclose(_unpack_scalar(ops.x), x_ref, rtol=1e-6, atol=1e-6)


def test_solve_exact_preconditioner_converges_in_one_iteration():
    n = 6
    rng = np.random.default_rng(101)
    K = _spd_matrix(rng, n, cond=8.0)
    x_star = np.linspace(-1.0, 1.5, n)
    x0 = x_star + rng.normal(scale=1.0, size=n)
    P = np.linalg.inv(K)
    tol = 1e-6

    ops = LinearOps(K, P, x_star, x0, tol)
    cfg = SafeguardedAndersonConfig(depth=4, omega=1.0, max_iterations=50, max_evaluations=50)
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)
    result = solver.solve(ops)

    assert result.converged
    assert result.iterations == 1
    assert result.evaluations == 2
    assert result.base_accepted == 1
    assert result.anderson_accepted == 0
    assert result.damped_accepted == 0


def test_anderson_gets_accepted_on_a_slow_jacobi_preconditioned_problem():
    n = 10
    rng = np.random.default_rng(202)
    K = _spd_matrix(rng, n, cond=500.0)
    x_star = rng.normal(scale=1.0, size=n)
    x0 = x_star + rng.normal(scale=2.0, size=n)
    P = np.diag(1.0 / np.diag(K))
    tol = 1e-7

    def _run(depth):
        ops = LinearOps(K, P, x_star, x0, tol)
        cfg = SafeguardedAndersonConfig(
            depth=depth, omega=1.0, max_iterations=3000, max_evaluations=30000
        )
        solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)
        return solver.solve(ops)

    res_shallow = _run(1)
    res_deep = _run(5)

    assert res_deep.converged, res_deep.status
    assert res_deep.anderson_accepted > 0
    assert res_shallow.converged, res_shallow.status
    # NOT a claimed speedup factor -- just that more history did not hurt.
    assert res_deep.iterations <= res_shallow.iterations


# ---------------------------------------------------------------------------
# 4. Small nonlinear (cubic) constitutive case vs independent Newton root
# ---------------------------------------------------------------------------


def _newton_root_1d(k, c, b, x_star, n_iter=60):
    u = np.zeros_like(x_star)
    for _ in range(n_iter):
        f = k * u + c * u**3 - b
        fp = k + 3.0 * c * u**2
        u = u - f / fp
    return x_star + u


def test_solve_nonlinear_cubic_matches_independent_newton_root():
    n = 5
    rng = np.random.default_rng(303)
    k = rng.uniform(2.0, 5.0, size=n)
    c = 0.4
    x_star = np.linspace(-0.5, 0.5, n)
    b = rng.uniform(-0.3, 0.3, size=n)
    x0 = x_star + rng.normal(scale=0.3, size=n)
    tol = 1e-10

    ops = NonlinearOps(k, c, b, x_star, x0, tol)
    cfg = SafeguardedAndersonConfig(depth=4, omega=1.0, max_iterations=200, max_evaluations=4000)
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)
    result = solver.solve(ops)

    assert result.converged, result.status
    root_ref = _newton_root_1d(k, c, b, x_star)
    np.testing.assert_allclose(_unpack_scalar(ops.x), root_ref, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Immediately converged
# ---------------------------------------------------------------------------


def test_immediately_converged_zero_iterations_one_evaluation_no_increment():
    n = 4
    K = np.eye(n) * 2.0
    x_star = np.array([0.1, -0.2, 0.3, 0.05])
    P = np.linalg.inv(K)
    tol = 1e-9

    ops = LinearOps(K, P, x_star, x_star.copy(), tol)
    cfg = SafeguardedAndersonConfig(depth=2, max_iterations=10, max_evaluations=10)
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)
    result = solver.solve(ops)

    assert result.status == "converged_initial"
    assert result.converged
    assert result.iterations == 0
    assert result.evaluations == 1
    assert result.reference_actions == 0
    assert ops.increment_calls == 0


# ---------------------------------------------------------------------------
# 6. True-residual stopping is not fooled by a tiny preconditioned increment
# ---------------------------------------------------------------------------


def test_true_residual_stopping_not_fooled_by_tiny_preconditioned_step():
    n = 4
    K = np.diag([2.0, 3.0, 1.5, 4.0])
    P = 1e-12 * np.linalg.inv(K)
    x_star = np.zeros(n)
    x0 = np.array([5.0, -4.0, 6.0, -3.0])
    tol = 1e-6

    ops = LinearOps(K, P, x_star, x0, tol)
    # A generous budget: the preconditioned increments are ~1e-12 of the
    # residual for 50 iterations, a "stopped moving" test would declare
    # victory at once; the solver must not.
    cfg = SafeguardedAndersonConfig(depth=2, omega=1.0, max_iterations=50, max_evaluations=2000)
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)
    result = solver.solve(ops)

    assert result.iterations == 50
    assert not result.converged
    assert result.status in (
        "iteration_budget_exhausted",
        "evaluation_budget_exhausted",
        "damping_exhausted",
    )
    # the TRUE residual (not the preconditioned step size) is what's reported
    assert result.final["residual_norm"] > 1.0


# ---------------------------------------------------------------------------
# 7. Budget failures + restore
# ---------------------------------------------------------------------------


def test_iteration_budget_exhausted():
    n = 6
    rng = np.random.default_rng(404)
    K = _spd_matrix(rng, n, cond=20.0)
    x_star = rng.normal(size=n)
    x0 = x_star + rng.normal(scale=1.0, size=n)
    P = np.diag(1.0 / np.diag(K))
    tol = 1e-15

    ops = LinearOps(K, P, x_star, x0, tol)
    cfg = SafeguardedAndersonConfig(depth=3, omega=1.0, max_iterations=2, max_evaluations=1000)
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)
    result = solver.solve(ops)

    assert result.status == "iteration_budget_exhausted"
    assert not result.converged
    assert result.iterations == 2


def test_evaluation_budget_exhausted_restores_last_accepted_iterate():
    n = 5
    rng = np.random.default_rng(505)
    K = _spd_matrix(rng, n, cond=10.0)
    x_star = rng.normal(size=n)
    x0 = x_star + rng.normal(scale=1.0, size=n)
    P = np.diag(1.0 / np.diag(K))
    tol = 1e-15

    ops = LinearOps(K, P, x_star, x0, tol)
    cfg = SafeguardedAndersonConfig(depth=3, omega=1.0, max_iterations=50, max_evaluations=3)
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)

    snapshots = []

    def hook(kind, theta, ev, ok):
        snapshots.append((ok, np.array(_unpack_scalar(ops.x), copy=True)))

    solver.trial_hook = hook
    result = solver.solve(ops)

    assert result.status == "evaluation_budget_exhausted"
    assert not result.converged
    assert result.restore_evaluations == 1
    # The restore is counted and the budget holds INCLUDING it.
    assert result.evaluations == cfg.max_evaluations
    assert ops.evaluate_calls == result.evaluations

    accepted = [snap for ok, snap in snapshots if ok]
    assert accepted, "expected at least one accepted trial before the budget cut off"
    np.testing.assert_allclose(_unpack_scalar(ops.x), accepted[-1], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 8. Rejected proposals, damped fallback, damping_exhausted
# ---------------------------------------------------------------------------


def _independent_replay(
    k,
    c,
    b,
    x_star,
    x0,
    omega,
    admissible_fn,
    *,
    tol,
    depth,
    max_damping_reductions,
    ratio,
    window,
    max_iter,
    beta=1.0,
    rank_tol=1e-12,
):
    """From-scratch NumPy reimplementation of the safeguarded loop.

    Mirrors the ``solve()`` algorithm in the module docstring for a diagonal
    P and elementwise cubic R (``reduce_rank_window=False``, a single
    depth-``m`` attempt, no retry). Never calls AndersonMixer /
    TensorAndersonMixer / SafeguardedAndersonFixedPoint -- used purely as an
    independent ground truth for the trial-by-trial log.
    """
    n = len(k)

    def residual(xv):
        u = xv - x_star
        return k * u + c * u**3 - b

    x = x0.copy()
    ev_norm = float(np.linalg.norm(residual(x)))
    if not admissible_fn(x):
        return {"status": "initial_state_invalid", "log": []}
    if ev_norm <= tol:
        return {"status": "converged_initial", "log": []}

    x_k = x.copy()
    p = 1.0 / k
    g = -omega * p * residual(x_k)
    accepted_norms = [ev_norm]
    d_hist: list = []
    r_hist: list = []
    log: list = []
    counts = {
        "anderson_accepted": 0,
        "anderson_rejected": 0,
        "damped_accepted": 0,
        "base_accepted": 0,
        "window_restarts": 0,
    }

    for _it in range(max_iter):
        f_k = x_k + g
        d_hist.append(x_k.copy())
        r_hist.append(f_k - x_k)
        if len(d_hist) > depth + 1:
            d_hist.pop(0)
            r_hist.pop(0)
        count = len(d_hist)
        reference = ratio * max(accepted_norms[-window:])

        usable, cand = False, None
        if count >= 2:
            m = min(depth, count - 1)
            dd, rr = d_hist[-(m + 1) :], r_hist[-(m + 1) :]
            delta_d = np.column_stack([dd[j + 1] - dd[j] for j in range(m)])
            delta_r = np.column_stack([rr[j + 1] - rr[j] for j in range(m)])
            w = np.full(n, 1.0 / n)
            gram = delta_r.T @ (w[:, None] * delta_r)
            gram_scale = float(np.max(np.abs(gram)))
            if gram_scale > 0.0:
                evals = np.linalg.eigvalsh(gram / gram_scale)
                lam_max = float(evals[-1])
                rank = int(np.count_nonzero(evals > rank_tol * lam_max))
                if rank == m:
                    rhs = delta_r.T @ (w * rr[-1])
                    gamma = np.linalg.lstsq(gram, rhs, rcond=None)[0]
                    combo = (delta_d + beta * delta_r) @ gamma
                    cand = dd[-1] + beta * rr[-1] - combo
                    usable = bool(np.all(np.isfinite(cand)))

        trials = []
        if usable:
            trials.append(("anderson", None, cand))
        theta = 1.0
        for r in range(max_damping_reductions + 1):
            xt = x_k + theta * g
            trials.append(("base" if r == 0 else "damped", theta, xt))
            theta *= 0.5

        accepted = None
        for kind, theta, xt in trials:
            adm = bool(np.all(np.isfinite(xt))) and bool(admissible_fn(xt))
            rnorm = float(np.linalg.norm(residual(xt))) if adm else float("nan")
            ok = bool(adm and math.isfinite(rnorm) and rnorm <= reference)
            log.append(
                {"kind": kind, "theta": theta, "ok": ok, "x": xt.copy(), "residual_norm": rnorm}
            )
            if ok:
                accepted = (kind, xt, rnorm)
                break
            if kind == "anderson":
                counts["anderson_rejected"] += 1
                counts["window_restarts"] += 1
                d_hist, r_hist = [], []
        if accepted is None:
            return {"status": "damping_exhausted", "log": log, **counts}

        kind, xt, rnorm = accepted
        counts[f"{kind}_accepted"] += 1
        x_k = xt
        accepted_norms.append(rnorm)
        if rnorm <= tol:
            return {"status": "converged", "log": log, **counts}
        g = -omega * p * residual(x_k)

    return {"status": "iteration_budget_exhausted", "log": log, **counts}


def test_rejected_trials_fall_back_to_damped_and_never_enter_history():
    n = 3
    k = np.array([1.0, 1.0, 1.0])
    c = 0.5
    b = np.zeros(n)
    x_star = np.zeros(n)
    x0 = np.array([3.0, -3.0, 2.5])
    omega = 2.5
    max_dev = 3.5
    tol = 1e-9
    depth = 3
    max_damping_reductions = 6
    ratio = 1.0
    window = 5
    max_iterations = 15

    def admissible_fn(xv):
        return bool(np.all(np.abs(xv - x_star) <= max_dev))

    ref = _independent_replay(
        k,
        c,
        b,
        x_star,
        x0,
        omega,
        admissible_fn,
        tol=tol,
        depth=depth,
        max_damping_reductions=max_damping_reductions,
        ratio=ratio,
        window=window,
        max_iter=max_iterations,
    )
    # sanity on the fixture itself: it must actually exercise all three paths
    assert ref["anderson_rejected"] > 0
    assert ref["window_restarts"] > 0
    assert ref["damped_accepted"] > 0

    ops = NonlinearOps(k, c, b, x_star, x0, tol, p=1.0 / k, admissible_fn=admissible_fn)
    cfg = SafeguardedAndersonConfig(
        depth=depth,
        omega=omega,
        max_iterations=max_iterations,
        max_evaluations=10000,
        max_damping_reductions=max_damping_reductions,
        safeguard_ratio=ratio,
        safeguard_window=window,
        reduce_rank_window=False,
    )
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)

    got_log = []

    def hook(kind, theta, ev, ok):
        got_log.append(
            {
                "kind": kind,
                "theta": theta,
                "ok": ok,
                "x": np.array(_unpack_scalar(ops.x), copy=True),
                "residual_norm": ev.residual_norm,
            }
        )

    solver.trial_hook = hook
    result = solver.solve(ops)

    assert result.status == ref["status"]
    assert result.anderson_rejected == ref["anderson_rejected"]
    assert result.window_restarts == ref["window_restarts"]
    assert result.damped_accepted == ref["damped_accepted"]
    assert result.base_accepted == ref["base_accepted"]
    assert result.anderson_accepted == ref["anderson_accepted"]

    assert len(got_log) == len(ref["log"])
    for got, exp in zip(got_log, ref["log"], strict=True):
        assert got["kind"] == exp["kind"]
        assert got["ok"] == exp["ok"]
        if math.isfinite(exp["residual_norm"]):
            assert got["residual_norm"] == pytest.approx(exp["residual_norm"], rel=1e-5, abs=1e-6)
            np.testing.assert_allclose(got["x"], exp["x"], rtol=1e-5, atol=1e-6)

    anderson_entries = [g for g in got_log if g["kind"] == "anderson"]
    assert any(not g["ok"] for g in anderson_entries), "fixture must exercise an anderson rejection"
    assert any(g["ok"] for g in anderson_entries), "fixture must also exercise an anderson accept"


def test_damping_exhausted_when_every_trial_is_rejected():
    n = 3
    K = np.diag([1.0, 2.0, 1.5])
    P = np.diag(1.0 / np.diag(K))
    x_star = np.zeros(n)
    x0 = np.array([1.0, -1.0, 0.8])
    tol = 1e-12

    def never_moves(xv):
        # admissible only exactly at x0: forces every trial (which moves
        # away from x0 by construction, since R(x0) != 0) to be rejected.
        return bool(np.allclose(xv, x0, atol=1e-15))

    ops = LinearOps(K, P, x_star, x0, tol, admissible_fn=never_moves)
    cfg = SafeguardedAndersonConfig(
        depth=2, max_iterations=5, max_evaluations=100, max_damping_reductions=3
    )
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)
    result = solver.solve(ops)

    assert result.status == "damping_exhausted"
    assert not result.converged


# ---------------------------------------------------------------------------
# 9. Rank-deficient history (single scalar mode)
# ---------------------------------------------------------------------------


def test_rank_one_mode_history_is_rank_deficient_and_solver_still_progresses():
    n = 5
    rng = np.random.default_rng(707)
    v = rng.uniform(0.2, 1.0, size=n)
    v /= np.linalg.norm(v)
    lam, mu = 1.0, 0.3
    x_star = np.zeros(n)
    t0 = 2.5
    x0 = x_star + t0 * v + 0.01 * rng.standard_normal(n)
    tol = 1e-10

    ops = RankOneModeOps(v, lam, mu, x_star, x0, tol, p_scale=1.0)
    cfg = SafeguardedAndersonConfig(
        depth=3,
        omega=0.5,
        max_iterations=40,
        max_evaluations=4000,
        reduce_rank_window=False,
    )
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)

    accepted_xs = []

    def hook(kind, theta, ev, ok):
        if ok:
            accepted_xs.append(np.array(_unpack_scalar(ops.x), copy=True))

    solver.trial_hook = hook
    result = solver.solve(ops)

    # no crash, no NaN
    assert math.isfinite(result.final["residual_norm"])
    assert np.all(np.isfinite(_unpack_scalar(ops.x)))
    assert result.status != "initial_state_invalid"
    assert result.base_accepted + result.damped_accepted + result.anderson_accepted > 0

    reasons = set(result.anderson_unusable)
    assert reasons & {"rank_deficient", "zero_window"}, result.anderson_unusable

    # independent confirmation, computed from scratch in NumPy from the
    # ACCEPTED trajectory only: three consecutive EARLY accepted iterates
    # (before the run has converged away all signal) give an exactly rank-1
    # (not rank-2) secant Gram, matching "R depends on x only through one
    # scalar mode". Early iterates are used deliberately -- late in a
    # converged run the true differences are rounding noise in every
    # direction, which is not what this property is about.
    assert len(accepted_xs) >= 3
    d0, d1, d2 = accepted_xs[0], accepted_xs[1], accepted_xs[2]

    def r_of(xv):
        t = float(v @ (xv - x_star))
        return (lam * t + mu * t**3) * v

    delta_r = np.column_stack([r_of(d1) - r_of(d0), r_of(d2) - r_of(d1)])
    assert np.linalg.norm(delta_r) > 1e-6, "fixture converged before 3 accepted steps"
    assert np.linalg.matrix_rank(delta_r) == 1


# ---------------------------------------------------------------------------
# 10. notify_map_changed resets the window exactly once
# ---------------------------------------------------------------------------


def test_notify_map_changed_resets_window_exactly_once():
    n = 6
    rng = np.random.default_rng(808)
    K = _spd_matrix(rng, n, cond=6.0)
    x_star = rng.normal(size=n)
    x0 = x_star + rng.normal(scale=1.0, size=n)
    P = np.diag(1.0 / np.diag(K))
    tol = 1e-9

    ops = LinearOps(K, P, x_star, x0, tol)
    cfg = SafeguardedAndersonConfig(depth=3, omega=1.0, max_iterations=30, max_evaluations=2000)
    solver = SafeguardedAndersonFixedPoint((n,), 1, config=cfg)

    def on_increment(o):
        if o.increment_calls == 3:
            solver.notify_map_changed()

    ops.on_increment = on_increment

    history_trace = []

    def hook(kind, theta, ev, ok):
        history_trace.append(solver.mixer.history_count)

    solver.trial_hook = hook
    result = solver.solve(ops)

    assert result.map_changes == 1

    # collapse consecutive-equal values (constant within one outer
    # iteration) to a per-iteration sequence; it must start at 1 (the very
    # first observe) and see a SECOND 1 later (the post-reset observe),
    # not a monotonic climb.
    per_iter = [val for val, _ in itertools.groupby(history_trace)]
    assert per_iter[0] == 1
    assert 1 in per_iter[1:], per_iter


# ---------------------------------------------------------------------------
# 11. SafeguardedAndersonConfig validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"depth": 0},
        {"depth": -1},
        {"omega": 0.0},
        {"omega": -1.0},
        {"beta": 0.0},
        {"beta": 1.5},
        {"max_evaluations": 2},
        {"max_evaluations": 0},
        {"safeguard_window": 0},
        {"safeguard_window": -1},
    ],
)
def test_config_validation_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SafeguardedAndersonConfig(**kwargs)


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_device_counts_nonfinite_entries(dtype):
    values = [np.nan, np.inf, -np.inf, 0.0, np.finfo(_np_dtype(dtype)).max]
    mixer = _mixer([len(values)], dtype)
    count = ti.field(ti.i32, shape=())
    mixer._count_nonfinite(_field(values, dtype), count, 0)
    assert count[None] == 3


@pytest.mark.parametrize("problem", ["linear", "cubic"])
def test_safeguarded_device_matches_host(problem):
    _require_device_small_solvers()
    if problem == "linear":
        n = 6
        rng = np.random.default_rng(101)
        K = _spd_matrix(rng, n, cond=8.0)
        x_star = np.linspace(-1.0, 1.5, n)
        x0 = x_star + rng.normal(size=n)
        ops_type = LinearOps
        args = (K, np.diag(1.0 / np.diag(K)), x_star, x0, 1e-9)
    else:
        n = 5
        rng = np.random.default_rng(303)
        k = rng.uniform(2.0, 5.0, size=n)
        x_star = np.linspace(-0.5, 0.5, n)
        b = rng.uniform(-0.3, 0.3, size=n)
        x0 = x_star + rng.normal(scale=0.3, size=n)
        ops_type = NonlinearOps
        args = (k, 0.4, b, x_star, x0, 1e-10)

    results = []
    for backend in ("host", "device"):
        config = SafeguardedAndersonConfig(depth=4, small_solve_backend=backend)
        solver = SafeguardedAndersonFixedPoint((n,), 1, config=config)
        assert solver.mixer.small_solve_backend == backend
        results.append(solver.solve(ops_type(*args)))
    host, device = results
    assert host.converged and device.converged
    assert host.anderson_accepted == device.anderson_accepted > 0
    assert device.iterations == host.iterations
    assert device.final["residual_norm"] == pytest.approx(host.final["residual_norm"], abs=1e-13)


def test_safeguarded_small_solve_backend_selection(monkeypatch):
    def backend(request, depth):
        config = SafeguardedAndersonConfig(depth=depth, small_solve_backend=request)
        return SafeguardedAndersonFixedPoint((2,), 1, config=config).mixer.small_solve_backend

    assert backend("host", 2) == "host"
    assert backend("auto", 9) == "host"
    with pytest.raises(ValueError, match="depth <= 8"):
        backend("device", 9)
    monkeypatch.delattr(ti, "nw", raising=False)
    assert backend("auto", 2) == "host"
    with pytest.raises(ValueError, match="requires NW Engine"):
        backend("device", 2)


@pytest.mark.parametrize("default_fp", [ti.f32, ti.f64], ids=["default-f32", "default-f64"])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_the_channel_weight_of_f64_fields_is_not_rounded(taichi_suite_init, dtype, default_fp):
    """Each residual has one entry 1 of three, so its energy is the weight 1/3 itself. Only f32
    fields under an f32 default take the weight in f32."""
    taichi_suite_init(default_fp=default_fp)
    _require_device_small_solvers()
    depth = 1
    mixer = _mixer((3,), dtype=dtype, depth=depth, small_solve_backend="device")
    zero = _field(np.zeros(3), dtype)
    for entry in range(depth + 1):
        mixer.observe([zero], [_field(np.eye(3)[entry], dtype)])
    mixer.propose_unbounded()
    narrow = dtype == default_fp == ti.f32
    weight = float(np.float32(1.0 / 3.0)) if narrow else 1.0 / 3.0
    energies = mixer._pack.to_numpy()[depth**2 + depth :][: depth + 1]
    assert energies.tolist() == [weight] * (depth + 1)
