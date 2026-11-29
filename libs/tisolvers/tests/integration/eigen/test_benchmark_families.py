"""Exported N=16 benchmark families (diffusion, indefinite, tangent, ...) converge with original-operator certificates, plain and with each fixed SPD preconditioner."""

import json
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from scipy.sparse import load_npz

from tisolvers.eigen import EigenStatus, LOBPCGSolver
from tisolvers.eigen.preconditioners import (
    ChebyshevPreconditioner,
    JacobiPreconditioner,
    attach_spd_preconditioner,
    estimate_lambda_max,
)

FIXTURES = Path(__file__).resolve().parents[2] / "data" / "eigen_benchmarks"


@ti.data_oriented
class ExportedCSR:
    def __init__(self, matrix, free):
        self.n = matrix.shape[0]
        self.rows = ti.field(ti.i32, shape=self.n + 1)
        self.columns = ti.field(ti.i32, shape=matrix.nnz)
        self.data = ti.field(ti.f64, shape=matrix.nnz)
        self.free = ti.field(ti.i32, shape=self.n)
        self.inverse = ti.field(ti.f64, shape=self.n)
        self.rows.from_numpy(matrix.indptr.astype(np.int32))
        self.columns.from_numpy(matrix.indices.astype(np.int32))
        self.data.from_numpy(matrix.data)
        self.free.from_numpy(free.astype(np.int32))
        inverse = np.ones(self.n)
        diagonal = matrix.diagonal()
        if np.all(diagonal[free] > 0):
            inverse[free] = 1.0 / diagonal[free]
        self.inverse.from_numpy(inverse)

    @ti.kernel
    def action(self, out: ti.template(), inp: ti.template()):
        for i in range(self.n):
            value = ti.cast(0.0, ti.f64)
            for entry in range(self.rows[i], self.rows[i + 1]):
                value += self.data[entry] * inp[self.columns[entry]]
            out[i] = value

    @ti.kernel
    def projector(self, out: ti.template(), inp: ti.template()):
        for i in range(self.n):
            out[i] = inp[i] * self.free[i]

    @ti.kernel
    def jacobi(self, out: ti.template(), inp: ti.template()):
        for i in range(self.n):
            out[i] = self.inverse[i] * inp[i]


@pytest.mark.parametrize("which", ["smallest_algebraic", "largest_algebraic"])
@pytest.mark.parametrize(
    "family", ["diffusion", "indefinite", "tangent", "damage_free", "optimizer"]
)
def test_exported_sibling_family_eigenpairs_have_original_certificates(family, which):
    path = FIXTURES / f"{family}_n16"
    metadata = json.loads((path / "metadata.json").read_text())
    assert metadata["symmetric"]
    matrix = load_npz(path / "matrix.npz").tocsr()
    n = matrix.shape[0]
    free = np.ones(n, dtype=bool)
    if family == "damage_free":
        with np.load(path / "arrays.npz", allow_pickle=False) as arrays:
            free = arrays["free_mask"].astype(bool)
    with np.load(path / "oracle.npz", allow_pickle=False) as oracle:
        spectrum = oracle["values"].copy()
        oracle_vectors = oracle["vectors"].copy()
        vector_indices = oracle["eigenvector_indices"].copy()
    k = 1 if family == "optimizer" else 3
    b = 1 if family == "optimizer" else 4
    target = np.arange(k) if which == "smallest_algebraic" else len(spectrum) - 1 - np.arange(k)
    expected = spectrum[target]
    device = ExportedCSR(matrix, free)
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(1729).normal(size=(n, b)))
    solver = LOBPCGSolver(n, nev=k, block_size=b, which=which, maxiter=100, rtol=1e-8, atol=1e-10)
    solver.set_operator(device.action)
    if family != "indefinite":
        assert np.all(matrix.diagonal()[free] > 0)
        solver.set_preconditioner(device.jacobi, spd=True)
    if family == "damage_free":
        solver.set_projector(device.projector)
    result = solver.solve_device(start)
    assert result.status[None] == EigenStatus.CONVERGED
    assert result.converged_count[None] == k
    assert np.all(result.converged.to_numpy()[:k] == 1)
    values = result.values.to_numpy()[:k]
    vectors = result.vectors.to_numpy()[:, :k]
    assert np.isfinite(values).all() and np.isfinite(vectors).all()
    np.testing.assert_allclose(values, expected, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(k), atol=1e-8)
    np.testing.assert_allclose(vectors[~free], 0.0, atol=1e-12)
    images = matrix @ vectors
    images[~free] = 0.0
    residuals = np.linalg.norm(images - vectors * values, axis=0)
    thresholds = 1e-10 + 1e-8 * (np.linalg.norm(images, axis=0) + np.abs(values))
    assert np.all(residuals <= 1.01 * thresholds + 1e-12), (residuals, thresholds)
    np.testing.assert_allclose(result.residuals.to_numpy()[:k], residuals, atol=1e-10)
    positions = {int(index): column for column, index in enumerate(vector_indices)}
    reference = oracle_vectors[:, [positions[int(index)] for index in target]]
    if reference.shape[0] != n:
        extended = np.zeros((n, k))
        extended[free] = reference
        reference = extended
    np.testing.assert_allclose(vectors @ vectors.T, reference @ reference.T, atol=1e-5)


def build(kind, device, matrix, free):
    diagonal = matrix.diagonal().copy()
    diagonal[~free] = 1.0
    jacobi = JacobiPreconditioner(diagonal)
    if kind == "jacobi":
        return jacobi
    inner = jacobi if kind == "chebyshev_jacobi" else None
    degree = 9 if inner is not None else 5
    estimate = estimate_lambda_max(device.action, device.n, inner=inner)
    upper = estimate.upper
    return ChebyshevPreconditioner(
        device.action, device.n, upper / (10 * degree**2), upper, degree, inner=inner
    )


@pytest.mark.parametrize(
    "family,kind",
    [
        ("diffusion", "jacobi"),
        ("diffusion", "chebyshev_identity"),
        ("diffusion", "chebyshev_jacobi"),
        ("tangent", "chebyshev_identity"),
        ("tangent", "chebyshev_jacobi"),
        ("optimizer", "chebyshev_identity"),
        ("optimizer", "chebyshev_jacobi"),
        ("damage_free", "chebyshev_identity"),
        ("damage_free", "chebyshev_jacobi"),
    ],
)
def test_fixed_spd_preconditioners_converge_with_original_certificates(family, kind):
    path = FIXTURES / f"{family}_n16"
    metadata = json.loads((path / "metadata.json").read_text())
    assert metadata["symmetric"]
    matrix = load_npz(path / "matrix.npz").tocsr()
    n = matrix.shape[0]
    free = np.ones(n, dtype=bool)
    if family == "damage_free":
        with np.load(path / "arrays.npz", allow_pickle=False) as arrays:
            free = arrays["free_mask"].astype(bool)
    with np.load(path / "oracle.npz", allow_pickle=False) as oracle:
        spectrum = oracle["values"].copy()
        oracle_vectors = oracle["vectors"].copy()
        vector_indices = oracle["eigenvector_indices"].copy()
    k = 1 if family == "optimizer" else 3
    b = 1 if family == "optimizer" else 4
    target = np.arange(k)
    device = ExportedCSR(matrix, free)
    action = build(kind, device, matrix, free)
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(1729).normal(size=(n, b)))
    solver = LOBPCGSolver(n, nev=k, block_size=b, maxiter=60, rtol=1e-8, atol=1e-10)
    solver.set_operator(device.action)
    attach_spd_preconditioner(solver, action)
    if family == "damage_free":
        solver.set_projector(device.projector)
    result = solver.solve_device(start)
    assert result.status[None] == EigenStatus.CONVERGED
    assert result.converged_count[None] == k
    values = result.values.to_numpy()[:k]
    vectors = result.vectors.to_numpy()[:, :k]
    assert np.isfinite(values).all() and np.isfinite(vectors).all()
    np.testing.assert_allclose(values, spectrum[target], rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(k), atol=1e-8)
    np.testing.assert_allclose(vectors[~free], 0.0, atol=1e-12)
    images = matrix @ vectors
    images[~free] = 0.0
    residuals = np.linalg.norm(images - vectors * values, axis=0)
    thresholds = 1e-10 + 1e-8 * (np.linalg.norm(images, axis=0) + np.abs(values))
    assert np.all(residuals <= 1.01 * thresholds + 1e-12), (residuals, thresholds)
    positions = {int(index): column for column, index in enumerate(vector_indices)}
    reference = oracle_vectors[:, [positions[int(index)] for index in target]]
    if reference.shape[0] != n:
        extended = np.zeros((n, k))
        extended[free] = reference
        reference = extended
    np.testing.assert_allclose(vectors @ vectors.T, reference @ reference.T, atol=1e-5)
    diagnostics = solver.read_diagnostics()
    assert diagnostics["preconditioner_count"] == 60 * b
