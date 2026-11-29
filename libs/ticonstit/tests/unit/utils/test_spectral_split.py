"""``ticonstit.utils.spectral_split.sym_spectral_split`` against an independent
``numpy.linalg.eigh`` oracle (absolute tolerance 2e-12)."""

import gc

import numpy as np
import taichi as ti

from ticonstit.utils.spectral_split import sym_spectral_split

_TOL = 2e-12

_MIXED = np.array(
    [
        [0.75, -1.25, 0.5],
        [-1.25, -0.25, 0.875],
        [0.5, 0.875, -1.5],
    ],
    dtype=np.float64,
)
_TENSION = np.diag([0.25, 1.0, 3.0]).astype(np.float64)
_COMPRESSION = np.diag([-0.5, -1.0, -2.0]).astype(np.float64)
_Q_ROTATION = np.array(
    [
        [0.8, -0.6, 0.0],
        [0.6, 0.8, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_POSITIVE_SCALE = 1_000_000.0

_ZERO_3X3 = np.zeros((3, 3), dtype=np.float64)


def _run_split(matrix):
    """Run ``sym_spectral_split`` inside a small Taichi kernel.

    ``matrix`` is passed through ``np.asarray(matrix, dtype=np.float64)``
    directly into the field's ``from_numpy`` -- never ``.tolist()`` -- so the
    typed Taichi kernel boundary sees a real f64 ndarray.
    """
    a_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    ap_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    an_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    a_field.from_numpy(np.asarray(matrix, dtype=np.float64))

    @ti.kernel
    def _kernel():
        ap_field[None], an_field[None] = sym_spectral_split(a_field[None])

    _kernel()
    return ap_field.to_numpy(), an_field.to_numpy()


def _oracle_split(matrix):
    """Independent NumPy ``eigh``-based reference split."""
    eigvals, eigvecs = np.linalg.eigh(matrix)
    pos_ref = np.zeros((3, 3), dtype=np.float64)
    neg_ref = np.zeros((3, 3), dtype=np.float64)
    for k in range(3):
        v = eigvecs[:, k]
        pos_ref += max(eigvals[k], 0.0) * np.outer(v, v)
        neg_ref += min(eigvals[k], 0.0) * np.outer(v, v)
    return pos_ref, neg_ref


def test_independent_numpy_eigh_mixed_tensor():
    a_pos, a_neg = _run_split(_MIXED)
    pos_ref, neg_ref = _oracle_split(_MIXED)

    assert np.allclose(a_pos, pos_ref, atol=_TOL, rtol=0.0)
    assert np.allclose(a_neg, neg_ref, atol=_TOL, rtol=0.0)


def test_exact_diagonal_limits():
    ap_t, an_t = _run_split(_TENSION)
    assert np.allclose(ap_t, _TENSION, atol=_TOL, rtol=0.0)
    assert np.allclose(an_t, _ZERO_3X3, atol=_TOL, rtol=0.0)

    ap_c, an_c = _run_split(_COMPRESSION)
    assert np.allclose(an_c, _COMPRESSION, atol=_TOL, rtol=0.0)
    assert np.allclose(ap_c, _ZERO_3X3, atol=_TOL, rtol=0.0)


def test_reconstruction_and_eigenvalue_signs():
    a_pos, a_neg = _run_split(_MIXED)

    assert np.allclose(a_pos + a_neg, _MIXED, atol=_TOL, rtol=0.0)

    pos_eigvals = np.linalg.eigvalsh(a_pos)
    neg_eigvals = np.linalg.eigvalsh(a_neg)
    assert np.all(pos_eigvals >= -_TOL)
    assert np.all(neg_eigvals <= _TOL)


def test_pure_sign_limiting_behavior():
    """Splitting an already-signed tensor is idempotent on its own sign."""
    a_pos, a_neg = _run_split(_MIXED)

    pos_pos, pos_neg = _run_split(a_pos)
    assert np.allclose(pos_pos, a_pos, atol=_TOL, rtol=0.0)
    assert np.allclose(pos_neg, _ZERO_3X3, atol=_TOL, rtol=0.0)

    neg_pos, neg_neg = _run_split(a_neg)
    assert np.allclose(neg_neg, a_neg, atol=_TOL, rtol=0.0)
    assert np.allclose(neg_pos, _ZERO_3X3, atol=_TOL, rtol=0.0)


def test_rotation_covariance():
    rotated = _Q_ROTATION @ _MIXED @ _Q_ROTATION.T

    a_pos, a_neg = _run_split(_MIXED)
    r_pos, r_neg = _run_split(rotated)

    assert np.allclose(r_pos, _Q_ROTATION @ a_pos @ _Q_ROTATION.T, atol=_TOL, rtol=0.0)
    assert np.allclose(r_neg, _Q_ROTATION @ a_neg @ _Q_ROTATION.T, atol=_TOL, rtol=0.0)


def test_positive_unit_scale_covariance():
    a_pos, a_neg = _run_split(_MIXED)
    s_pos, s_neg = _run_split(_POSITIVE_SCALE * _MIXED)

    assert np.allclose(s_pos / _POSITIVE_SCALE, a_pos, atol=_TOL, rtol=0.0)
    assert np.allclose(s_neg / _POSITIVE_SCALE, a_neg, atol=_TOL, rtol=0.0)


def test_hostile_default_fp_f32_preserves_f64():
    """Under ``ti.init(arch=ti.cpu, default_fp=ti.f32)`` results stay f64-accurate."""
    pos_ref, neg_ref = _oracle_split(_MIXED)

    gc.collect()
    ti.reset()
    try:
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f32)
        a_pos, a_neg = _run_split(_MIXED)
        assert np.allclose(a_pos, pos_ref, atol=_TOL, rtol=0.0)
        assert np.allclose(a_neg, neg_ref, atol=_TOL, rtol=0.0)
    finally:
        # Restore the shared CPU f64 runtime for any sibling test module that
        # runs after this one in the same session (see
        # lesson L050 for the general pattern).
        gc.collect()
        ti.reset()
        ti.init(default_fp=ti.f64, arch=ti.cpu)
