"""Host-side oracles and validators for generalized pencils ``A x = lambda B x``.

The device solver (``LOBPCGSolver.set_metric``) does not test that ``B`` is
SPD and cannot certify that a converged pair is the lowest one. These helpers
are the independent host checks, sized for small dense test
problems:

- :func:`validate_spd_metric` rejects a non-SPD ``B`` before it is registered;
- :func:`count_below` is the Sylvester inertia count of pencil eigenvalues
  below a shift (LDL^T of ``A - sigma B``);
- :func:`host_acceptance` separates host acceptance (small ``B^-1``-norm
  residual, B-orthonormality, nothing missed below) from device convergence.
"""

import numpy as np
import scipy.linalg as sla
import taichi as ti


def validate_spd_metric(matrix, *, symmetry_rtol=1e-12):
    """Return ``matrix`` as f64 if it is a finite symmetric positive-definite matrix.

    Raises ``ValueError`` naming the failed property. Positive definiteness is
    decided by a Cholesky factorization, which fails for indefinite and
    singular (semidefinite) matrices alike.
    """
    b = np.asarray(matrix, dtype=np.float64)
    if b.ndim != 2 or b.shape[0] != b.shape[1]:
        raise ValueError("metric must be a square matrix")
    if not np.isfinite(b).all():
        raise ValueError("metric has nonfinite entries")
    scale = np.abs(b).max()
    if scale == 0.0:
        raise ValueError("metric is zero")
    if np.abs(b - b.T).max() > symmetry_rtol * scale:
        raise ValueError("metric is not symmetric")
    try:
        np.linalg.cholesky(0.5 * (b + b.T))
    except np.linalg.LinAlgError as error:
        raise ValueError("metric is not positive definite") from error
    return b


def pencil_oracle(a, b):
    """Dense ``scipy.linalg.eigh(A, B)``: ascending values, B-orthonormal vectors."""
    return sla.eigh(np.asarray(a, dtype=np.float64), validate_spd_metric(b))


def count_below(a, b, sigma):
    """Number of pencil eigenvalues below ``sigma`` from the inertia of ``A - sigma B``.

    Sylvester's law of inertia: for SPD ``B``, the negative inertia of
    ``A - sigma B`` equals the number of eigenvalues of ``(A, B)`` below
    ``sigma``. ``scipy.linalg.ldl`` gives a symmetric indefinite
    factorization with 1x1/2x2 diagonal blocks.
    """
    _, d, _ = sla.ldl(np.asarray(a) - sigma * validate_spd_metric(b))
    return int(np.sum(np.linalg.eigvalsh(d) < 0))


def b_orthonormal_pencil(b, spectrum, seed):
    """``A = B V diag(spectrum) V^T B`` with ``V^T B V = I``: known eigenpairs ``(spectrum, V)``."""
    b = validate_spd_metric(b)
    n = b.shape[0]
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, n)))
    lower = np.linalg.cholesky(b)
    vectors = sla.solve_triangular(lower.T, q, lower=False)  # V = L^-T Q
    a = b @ vectors @ np.diag(spectrum) @ vectors.T @ b
    return 0.5 * (a + a.T), vectors


def host_acceptance(a, b, values, vectors, which="smallest_algebraic", tolerance=1e-8):
    """Independent host check of device pairs; never reads device state."""
    a = np.asarray(a, dtype=np.float64)
    b = validate_spd_metric(b)
    x = np.asarray(vectors, dtype=np.float64)
    theta = np.asarray(values, dtype=np.float64)
    residual = a @ x - (b @ x) * theta
    delta = np.sqrt(np.einsum("ij,ij->j", residual, sla.solve(b, residual, assume_a="pos")))
    b_orthogonality = np.abs(x.T @ b @ x - np.eye(x.shape[1])).max()
    n = a.shape[0]
    if which == "smallest_algebraic":
        beyond = count_below(a, b, theta[0] - delta[0])
    else:
        beyond = n - count_below(a, b, theta[0] + delta[0])
    reasons = []
    if not np.all(delta <= tolerance * np.maximum(1.0, np.abs(theta))):
        reasons.append("residual")
    if b_orthogonality > 1e-12:
        reasons.append("b_orthogonality")
    if beyond:
        reasons.append("missed_mode")
    return {
        "accepted": not reasons,
        "reasons": reasons,
        "delta": delta,
        "b_orthogonality": b_orthogonality,
        "beyond": beyond,
    }


def dense_action(matrix):
    """Scalar device callback ``out = M inp``; the upload stays outside any solve."""
    n = matrix.shape[0]
    storage = ti.field(ti.f64, shape=(n, n))
    storage.from_numpy(np.ascontiguousarray(matrix, dtype=np.float64))

    @ti.kernel
    def apply(out: ti.template(), inp: ti.template()):
        for i in range(n):
            value = ti.cast(0.0, ti.f64)
            for j in range(n):
                value += storage[i, j] * inp[j]
            out[i] = value

    return apply


def dense_block_action(matrix):
    """Block device callback ``out[:, :columns] = M inp[:, :columns]``."""
    n = matrix.shape[0]
    storage = ti.field(ti.f64, shape=(n, n))
    storage.from_numpy(np.ascontiguousarray(matrix, dtype=np.float64))

    @ti.kernel
    def apply(out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(n, columns):
            value = ti.cast(0.0, ti.f64)
            for k in range(n):
                value += storage[i, k] * inp[k, j]
            out[i, j] = value

    return apply
