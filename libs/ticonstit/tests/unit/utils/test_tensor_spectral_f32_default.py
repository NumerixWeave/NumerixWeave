"""``sym_eig3``, ``spd_log`` and ``spd_exp`` of ``ticonstit.utils.tensor_spectral`` on f64
input under both defaults.

Under ``default_fp=ti.f32`` a float literal is f32: the magnitude seed ``amax = 0.0`` made
``amax`` an f32 local (its reciprocal off by 6e-8 relative, 0 below 1e-45 so every root came
out 0, inf above 3e38 so every root was NaN), and the constants ``2π/3`` (used for a
negative half-determinant), the isotropy threshold and the ``1e-300`` guard were rounded
to f32. The same cases as ``test_eig3_scale_keeps_f64`` in tisolvers, whose ``sym_eig3`` is
the twin of this one (INV-DG-1: fixed together, tested alike).
"""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.utils.tensor_spectral import sym_eig3

pytestmark = pytest.mark.unit


@pytest.fixture(params=[ti.f32, ti.f64], ids=["f32_default", "f64_default"])
def default_fp(request):
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=request.param)
    yield request.param
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _half_determinant(m):
    """``det((A - qI) / p) / 2`` of ``sym_eig3`` on ``m`` scaled to unit entries: its sign
    picks the root taken from ``acos``."""
    m = m / np.abs(m).max()
    b = m - np.trace(m) / 3.0 * np.eye(3)
    return 0.5 * np.linalg.det(b / np.sqrt(np.sum(b * b) / 6.0))


def _eig3_cases():
    """Random symmetric matrices (both signs of the half-determinant), near-degenerate pairs
    (low and high, gaps 1e-3 to 1e-12), and the random ones scaled from 1e-150 to 1e250."""
    rng = np.random.default_rng(20261220)
    g = rng.normal(size=(200, 3, 3))
    cases = {"random": 0.5 * (g + g.transpose(0, 2, 1))}
    q, _ = np.linalg.qr(rng.normal(size=(60, 3, 3)))
    gaps = 10.0 ** -rng.uniform(3, 12, size=60)
    roots = np.array(
        [[1.0, 1.0 + e, 3.0] if k % 2 else [1.0, 3.0, 3.0 + e] for k, e in enumerate(gaps)]
    )
    cases["near_degenerate"] = np.einsum("nij,nj,nkj->nik", q, roots, q)
    for scale in (1e-150, 1e-30, 1e30, 1e100, 1e250):
        cases[f"scaled_{scale:g}"] = cases["random"][:40] * scale
    return cases


def test_sym_eig3_keeps_f64_under_either_default(default_fp):
    """Roots against ``numpy.linalg.eigh`` at 1e-13 of the largest root, and the
    reconstruction from the eigenvectors at the same level."""
    cases = _eig3_cases()
    halves = np.array([_half_determinant(m) for m in cases["random"]])
    assert (halves < 0).sum() > 50 and (halves > 0).sum() > 50
    stack = np.concatenate(list(cases.values()))
    n = len(stack)
    matrices = ti.Matrix.field(3, 3, ti.f64, shape=n)
    values = ti.Vector.field(3, ti.f64, shape=n)
    vectors = ti.Matrix.field(3, 3, ti.f64, shape=n)
    matrices.from_numpy(stack)

    @ti.kernel
    def decompose():
        for i in range(n):
            vals, vecs = sym_eig3(matrices[i])
            values[i] = vals
            vectors[i] = vecs

    decompose()
    got, basis = values.to_numpy(), vectors.to_numpy()
    want = np.linalg.eigvalsh(stack)
    scale = np.abs(want).max(axis=1)
    value_error = np.abs(got - want).max(axis=1) / scale
    rebuilt = np.einsum("nij,nj,nkj->nik", basis, got, basis)
    rebuilt_error = np.abs(rebuilt - stack).max(axis=(1, 2)) / scale
    start = 0
    for name, block in cases.items():
        part = slice(start, start + len(block))
        start += len(block)
        assert value_error[part].max() < 1e-13, (name, value_error[part].max())
        assert rebuilt_error[part].max() < 1e-13, (name, rebuilt_error[part].max())


@pytest.mark.parametrize("path", ["reference", "native"])
def test_spd_log_and_exp_keep_f64_under_either_default(default_fp, path):
    """``spd_log`` and ``spd_exp`` and their engine adapters on SPD matrices near the
    identity (Hencky strains of order 1e-3 to 1) against ``numpy.linalg.eigh``. Under an
    f32 default the reference once accumulated in ``ti.math.mat3``, an f32 matrix there
    (errors of 5e-10 in the logarithm and 1e-7 in the exponential)."""
    from ticonstit.utils.tensor_spectral import (
        _spectral_engine_ready,
        spd_exp,
        spd_exp_nw,
        spd_log,
        spd_log_nw,
    )

    if path == "native" and not _spectral_engine_ready():
        pytest.skip("the engine's spectral helpers are not available here")
    log_f, exp_f = (spd_log, spd_exp) if path == "reference" else (spd_log_nw, spd_exp_nw)
    rng = np.random.default_rng(20261227)
    g = rng.normal(size=(100, 3, 3)) * 10.0 ** rng.uniform(-3, 0, size=(100, 1, 1))
    sym = 0.5 * (g + g.transpose(0, 2, 1))
    w, V = np.linalg.eigh(sym)
    spd = np.einsum("nij,nj,nkj->nik", V, np.exp(w), V)
    n = len(sym)
    a_in = ti.Matrix.field(3, 3, ti.f64, shape=n)
    b_in = ti.Matrix.field(3, 3, ti.f64, shape=n)
    logs = ti.Matrix.field(3, 3, ti.f64, shape=n)
    exps = ti.Matrix.field(3, 3, ti.f64, shape=n)
    a_in.from_numpy(spd)
    b_in.from_numpy(sym)

    @ti.kernel
    def evaluate():
        for i in range(n):
            logs[i] = log_f(a_in[i])
            exps[i] = exp_f(b_in[i])

    evaluate()
    w_spd, V_spd = np.linalg.eigh(spd)
    log_want = np.einsum("nij,nj,nkj->nik", V_spd, np.log(w_spd), V_spd)
    exp_want = np.einsum("nij,nj,nkj->nik", V, np.exp(w), V)
    log_error = np.abs(logs.to_numpy() - log_want).max(axis=(1, 2))
    exp_error = np.abs(exps.to_numpy() - exp_want).max(axis=(1, 2))
    assert log_error.max() < 1e-14, log_error.max()
    assert exp_error.max() < 1e-14 * np.abs(exp_want).max(), exp_error.max()
