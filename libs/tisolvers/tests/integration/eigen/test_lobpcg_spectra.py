"""Standard LOBPCG solves: extreme pairs, clusters and Laplacian spectra with original-operator certificates, the same pairs from dense, CSR and stencil storage and from the batched and serial orthogonalization schedules, the three-group recurrence and the projected-symmetry knob."""

import json
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from scipy.sparse import csr_matrix, load_npz

from tisolvers.eigen import EigenStatus, LOBPCGSolver


def dense_action(matrix):
    """Upload is deliberately outside the solve interval."""
    n = matrix.shape[0]
    storage = ti.field(ti.f64, shape=(n, n))
    storage.from_numpy(matrix)

    @ti.kernel
    def apply(out: ti.template(), inp: ti.template()):
        for i in range(n):
            value = ti.cast(0.0, ti.f64)
            for j in range(n):
                value += storage[i, j] * inp[j]
            out[i] = value

    return apply


def start_block(n, b, seed=18):
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(seed).normal(size=(n, b)))
    return start


def certify(matrix, result, expected, rtol=1e-7, atol=1e-9):
    assert result.status[None] == EigenStatus.CONVERGED
    assert result.converged_count[None] == len(expected)
    assert np.all(result.converged.to_numpy()[: len(expected)] == 1)
    values = result.values.to_numpy()[: len(expected)]
    vectors = result.vectors.to_numpy()[:, : len(expected)]
    assert np.isfinite(values).all()
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(values, expected, rtol=rtol, atol=atol)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(len(expected)), atol=1e-8)
    residual = matrix @ vectors - vectors * values
    norms = np.linalg.norm(residual, axis=0)
    np.testing.assert_allclose(
        result.residuals.to_numpy()[: len(expected)], norms, rtol=1e-5, atol=1e-12
    )
    threshold = atol + rtol * (np.linalg.norm(matrix @ vectors, axis=0) + np.abs(values))
    assert np.all(norms <= threshold), (norms, threshold)
    return vectors


@pytest.mark.parametrize("which", ["smallest_algebraic", "largest_algebraic"])
@pytest.mark.parametrize(
    "spectrum",
    [np.arange(1.0, 17.0), np.arange(16.0), np.arange(-8.0, 8.0)],
    ids=["spd", "psd", "indefinite"],
)
def test_extreme_pairs_have_original_residual_certificate(which, spectrum):
    q, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(16, 16)))
    matrix = (q * spectrum) @ q.T
    solver = LOBPCGSolver(16, nev=2, block_size=3, which=which, maxiter=100, rtol=1e-8, atol=1e-10)
    solver.set_operator(dense_action(matrix))
    result = solver.solve_device(start_block(16, 3))
    expected = spectrum[:2] if which == "smallest_algebraic" else spectrum[-2:][::-1]
    certify(matrix, result, expected)


def test_repeated_modes_match_cluster_subspace_and_workspace_reuses():
    q, _ = np.linalg.qr(np.random.default_rng(27).normal(size=(18, 18)))
    spectrum = np.concatenate(([1.0, 1.0, 1.0], np.arange(4.0, 19.0)))
    matrix = (q * spectrum) @ q.T
    solver = LOBPCGSolver(18, nev=3, block_size=4, maxiter=100, rtol=1e-8, atol=1e-10)
    solver.set_operator(dense_action(matrix))
    for seed in (33, 34):
        result = solver.solve_device(start_block(18, 4, seed))
        vectors = certify(matrix, result, spectrum[:3])
        np.testing.assert_allclose(vectors @ vectors.T, q[:, :3] @ q[:, :3].T, atol=1e-6)


def test_dirichlet_laplacian_matches_discrete_spectrum():
    n = 24
    matrix = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    expected = 2 - 2 * np.cos(np.pi * np.arange(1, 4) / (n + 1))

    @ti.kernel
    def stencil(out: ti.template(), inp: ti.template()):
        for i in range(n):
            value = 2.0 * inp[i]
            if i > 0:
                value -= inp[i - 1]
            if i + 1 < n:
                value -= inp[i + 1]
            out[i] = value

    solver = LOBPCGSolver(n, nev=3, block_size=4, maxiter=120, rtol=1e-8, atol=1e-10)
    solver.set_operator(stencil)
    certify(matrix, solver.solve_device(start_block(n, 4)), expected)


@pytest.mark.parametrize("shift", [0.0, 8.0], ids=["spd", "indefinite"])
def test_fixed_spd_scaling_preconditions_without_changing_operator(shift):
    n, b, k = 18, 3, 2
    positive = np.geomspace(1.0, 30.0, n)
    matrix = np.diag(positive - shift)
    scaling = ti.field(ti.f64, shape=n)
    scaling.from_numpy(1.0 / positive)

    @ti.kernel
    def precondition(out: ti.template(), inp: ti.template()):
        for i in range(n):
            out[i] = scaling[i] * inp[i]

    solver = LOBPCGSolver(n, nev=k, block_size=b, maxiter=120, rtol=1e-8, atol=1e-10)
    solver.set_operator(dense_action(matrix))
    solver.set_preconditioner(precondition, spd=True)
    certify(matrix, solver.solve_device(start_block(n, b, 53)), positive[:k] - shift)
    assert solver.read_diagnostics()["preconditioner_count"] > 0


def test_dense_csr_and_stencil_actions_return_the_same_pairs():
    n, b, k = 16, 3, 2
    matrix = 3 * np.eye(n) - np.eye(n, k=-1) - np.eye(n, k=1)
    sparse = csr_matrix(matrix)
    dense = ti.field(ti.f64, shape=(n, n))
    dense.from_numpy(matrix)
    indptr = ti.field(ti.i32, shape=n + 1)
    indices = ti.field(ti.i32, shape=sparse.nnz)
    data = ti.field(ti.f64, shape=sparse.nnz)
    indptr.from_numpy(sparse.indptr.astype(np.int32))
    indices.from_numpy(sparse.indices.astype(np.int32))
    data.from_numpy(sparse.data)

    @ti.kernel
    def dense_action(out: ti.template(), inp: ti.template()):
        for i in range(n):
            value = ti.cast(0.0, ti.f64)
            for j in range(n):
                value += dense[i, j] * inp[j]
            out[i] = value

    @ti.kernel
    def csr_action(out: ti.template(), inp: ti.template()):
        for i in range(n):
            value = ti.cast(0.0, ti.f64)
            for entry in range(indptr[i], indptr[i + 1]):
                value += data[entry] * inp[indices[entry]]
            out[i] = value

    @ti.kernel
    def stencil_action(out: ti.template(), inp: ti.template()):
        for i in range(n):
            value = 3.0 * inp[i]
            if i > 0:
                value -= inp[i - 1]
            if i + 1 < n:
                value -= inp[i + 1]
            out[i] = value

    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(10).normal(size=(n, b)))
    expected = np.linalg.eigvalsh(matrix)[:k]
    projectors = []
    for action in (dense_action, csr_action, stencil_action):
        solver = LOBPCGSolver(n, nev=k, block_size=b, maxiter=100, rtol=1e-8, atol=1e-10)
        solver.set_operator(action)
        result = solver.solve_device(start)
        assert result.status[None] == EigenStatus.CONVERGED
        values = result.values.to_numpy()[:k]
        vectors = result.vectors.to_numpy()[:, :k]
        np.testing.assert_allclose(values, expected, atol=1e-8)
        assert np.isfinite(vectors).all()
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(k), atol=1e-8)
        assert np.max(np.linalg.norm(matrix @ vectors - vectors * values, axis=0)) < 1e-7
        projectors.append(vectors @ vectors.T)
    for projector in projectors[1:]:
        np.testing.assert_allclose(projector, projectors[0], atol=1e-6)


def test_second_iteration_retains_and_combines_previous_search_direction():
    n, b = 24, 2
    diagonal = ti.field(ti.f64, shape=n)
    diagonal.from_numpy(np.geomspace(1.0, 100.0, n))

    @ti.kernel
    def action(out: ti.template(), inp: ti.template()):
        for i in range(n):
            out[i] = diagonal[i] * inp[i]

    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(74).normal(size=(n, b)))
    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=2, rtol=1e-12, atol=1e-14)
    solver.set_operator(action)
    result = solver.solve_device(start)
    assert result.status[None] == EigenStatus.MAXITER
    assert result.iterations[None] == 2
    trial = solver.S.to_numpy()
    coefficients = solver.coeff.to_numpy()
    prior_direction = trial[:, 2 * b :]
    assert np.linalg.norm(prior_direction) > 1e-8
    assert np.linalg.norm(coefficients[2 * b :]) > 1e-8
    np.testing.assert_allclose(result.vectors.to_numpy(), trial @ coefficients, atol=1e-10)
    np.testing.assert_allclose(solver.P.to_numpy(), trial[:, b:] @ coefficients[b:], atol=1e-10)
    values = result.values.to_numpy()
    vectors = result.vectors.to_numpy()
    original_residual = diagonal.to_numpy()[:, None] * vectors - vectors * values
    np.testing.assert_allclose(
        result.residuals.to_numpy(), np.linalg.norm(original_residual, axis=0), rtol=1e-10
    )
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(b), atol=1e-10)


FIXTURES = Path(__file__).resolve().parents[2] / "data" / "eigen_benchmarks"


@ti.data_oriented
class CSRAction:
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


def solve(family, which, schedule):
    path = FIXTURES / f"{family}_n16"
    assert json.loads((path / "metadata.json").read_text())["symmetric"]
    matrix = load_npz(path / "matrix.npz").tocsr()
    n = matrix.shape[0]
    free = np.ones(n, dtype=bool)
    if family == "damage_free":
        with np.load(path / "arrays.npz", allow_pickle=False) as arrays:
            free = arrays["free_mask"].astype(bool)
    with np.load(path / "oracle.npz", allow_pickle=False) as oracle:
        spectrum = oracle["values"].copy()
    k, b = 3, 4
    device = CSRAction(matrix, free)
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(1729).normal(size=(n, b)))
    solver = LOBPCGSolver(n, nev=k, block_size=b, which=which, maxiter=100, rtol=1e-8, atol=1e-10)
    if schedule == "reference":
        solver.orth.compress_device = solver.orth.compress_device_reference
    solver.set_operator(device.action)
    if family != "indefinite":
        solver.set_preconditioner(device.jacobi, spd=True)
    if family == "damage_free":
        solver.set_projector(device.projector)
    result = solver.solve_device(start)
    target = np.arange(k) if which == "smallest_algebraic" else len(spectrum) - 1 - np.arange(k)
    values = result.values.to_numpy()[:k]
    vectors = result.vectors.to_numpy()[:, :k]
    images = matrix @ vectors
    images[~free] = 0.0
    residuals = np.linalg.norm(images - vectors * values, axis=0)
    thresholds = 1e-10 + 1e-8 * (np.linalg.norm(images, axis=0) + np.abs(values))
    return {
        "status": result.status[None],
        "iterations": result.iterations[None],
        "converged": result.converged.to_numpy()[:k].tolist(),
        "orthogonality": result.orthogonality[None],
        "values": values,
        "vectors": vectors,
        "expected": spectrum[target],
        "certified": bool(np.all(residuals <= 1.01 * thresholds + 1e-12)),
    }


@pytest.mark.parametrize(
    "family, which",
    [
        ("diffusion", "smallest_algebraic"),
        ("indefinite", "largest_algebraic"),
        ("damage_free", "smallest_algebraic"),
    ],
)
def test_batched_and_serial_schedules_reach_the_same_certified_pairs(family, which):
    batched = solve(family, which, "batched")
    reference = solve(family, which, "reference")
    for out in (batched, reference):
        assert out["status"] == EigenStatus.CONVERGED
        assert out["converged"] == [1, 1, 1]
        assert out["certified"]
        assert out["orthogonality"] < 1e-12
        np.testing.assert_allclose(out["values"], out["expected"], rtol=1e-7, atol=1e-9)
    assert abs(batched["iterations"] - reference["iterations"]) <= 1
    np.testing.assert_allclose(batched["values"], reference["values"], rtol=1e-9, atol=1e-10)
    u, v = batched["vectors"], reference["vectors"]
    np.testing.assert_allclose(u @ u.T, v @ v.T, atol=1e-5)


pytestmark = pytest.mark.integration


N, B = 24, 2


def _operator(skew_scale):
    """Dense diag(1..N) plus an antisymmetric part of size ``skew_scale``."""
    rng = np.random.default_rng(11)
    q, _ = np.linalg.qr(rng.normal(size=(N, N)))
    symmetric = (q * np.arange(1.0, N + 1.0)) @ q.T
    skew = rng.normal(size=(N, N))
    skew = (skew - skew.T) * skew_scale
    matrix = ti.field(ti.f64, shape=(N, N))
    matrix.from_numpy(symmetric + skew)

    @ti.kernel
    def apply(out: ti.template(), inp: ti.template()):
        for i in range(N):
            total = ti.cast(0.0, ti.f64)
            for k in range(N):
                total += matrix[i, k] * inp[k]
            out[i] = total

    return apply, symmetric


def _solve(apply, **kwargs):
    solver = LOBPCGSolver(N, nev=1, block_size=B, maxiter=60, rtol=1e-6, **kwargs)
    solver.set_operator(apply)
    start = ti.field(ti.f64, shape=(N, B))
    start.from_numpy(np.random.default_rng(3).normal(size=(N, B)))
    solver.solve_device(start)
    return solver, solver.read_diagnostics()


def test_rounding_level_asymmetry_fails_by_default_and_passes_with_the_knob():
    # Antisymmetric part ~1e-11 of an O(N) operator: projected asymmetry of a
    # few 1e-12, above the default 1e-12 gate.
    apply, symmetric = _operator(1e-11)
    _, strict = _solve(apply)
    assert strict["status"] == EigenStatus.PROJECTED_FAILURE
    assert strict["projected_asymmetry"] > 1e-12

    solver, loose = _solve(apply, projected_symmetry_tolerance=1e-9)
    assert solver.projected.symmetry_tolerance == 1e-9
    assert loose["status"] == EigenStatus.CONVERGED
    assert 1e-12 < loose["projected_asymmetry"] < 1e-9
    assert loose["values"][0] == pytest.approx(np.linalg.eigvalsh(symmetric)[0], abs=1e-6)


def test_symmetric_operator_reports_rounding_level_asymmetry():
    apply, _ = _operator(0.0)
    _, report = _solve(apply)
    assert report["status"] == EigenStatus.CONVERGED
    assert 0.0 <= report["projected_asymmetry"] <= 1e-12


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_projected_symmetry_tolerance_is_validated(bad):
    with pytest.raises(ValueError):
        LOBPCGSolver(N, nev=1, block_size=B, projected_symmetry_tolerance=bad)
