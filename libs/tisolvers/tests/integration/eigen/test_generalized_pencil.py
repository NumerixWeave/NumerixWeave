"""Generalized pencils ``A x = lambda B x`` through ``LOBPCGSolver.set_metric``: the device
certifies residuals and B-orthonormality, the host checks certify the wanted extreme pairs.
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla
import taichi as ti
from _helpers.eigen_pencil import (
    b_orthonormal_pencil,
    count_below,
    dense_action,
    dense_block_action,
    host_acceptance,
    pencil_oracle,
    validate_spd_metric,
)
from scipy.sparse import load_npz
from taichi.lang.field import ScalarField

from tisolvers.eigen import EigenStatus, LOBPCGSolver

FIXTURES = Path(__file__).resolve().parents[2] / "data" / "eigen_benchmarks"
# Host delta bound used here: the tests exercise minimality and B-orthogonality;
# the residual level is the device test's job.
HOST_TOLERANCE = 1e-6


def make_start(n, b, seed, zero_rows=()):
    start = ti.field(ti.f64, shape=(n, b))
    values = np.random.default_rng(seed).normal(size=(n, b))
    values[list(zero_rows)] = 0.0
    start.from_numpy(values)
    return start


def diagonal_action(diagonal):
    storage = ti.field(ti.f64, shape=len(diagonal))
    storage.from_numpy(np.asarray(diagonal, dtype=np.float64))

    @ti.kernel
    def apply(out: ti.template(), inp: ti.template()):
        for i in range(storage.shape[0]):
            out[i] = storage[i] * inp[i]

    return apply


def random_spd(n, seed, shift=1.0):
    """``B = L^T L`` with a random dense ``L``; ``shift`` bounds cond(B) (~1e3 at n = 30)."""
    factor = np.random.default_rng(seed).normal(size=(n, n)) / np.sqrt(n)
    factor += shift * np.eye(n)
    return validate_spd_metric(factor.T @ factor)


def mass_matrix(n):
    """Linear finite-element mass matrix stencil (h = 1): tridiag(1, 4, 1) / 6."""
    return (4 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)) / 6.0


def solve(a, b, nev, block_size, which="smallest_algebraic", seed=7, maxiter=200, **options):
    # rtol 1e-9 sits above the Rayleigh-Ritz attainable floor of these pencils
    # (~eps ||A||^2 / (gap |theta| ||B x||), measured 1e-10 to 3e-10).
    n = a.shape[0]
    rtol = options.pop("rtol", 1e-9)
    atol = options.pop("atol", 1e-12)
    solver = LOBPCGSolver(
        n, nev=nev, block_size=block_size, which=which, maxiter=maxiter, rtol=rtol, atol=atol
    )
    solver.set_operator(options.pop("operator", None) or dense_action(a))
    solver.set_metric(options.pop("metric", None) or dense_action(b))
    if "preconditioner" in options:
        solver.set_preconditioner(options.pop("preconditioner"), spd=True)
    if "projector" in options:
        solver.set_projector(options.pop("projector"))
    start = options.pop("start", None) or make_start(n, block_size, seed)
    assert not options, options
    result = solver.solve_device(start)
    return solver, result


def certify(solver, result, a, b, expected):
    """Device status and fields against independent host recomputation."""
    k = len(expected)
    report = solver.read_diagnostics()
    assert report["status"] == EigenStatus.CONVERGED
    assert report["converged_count"] == k
    values = result.values.to_numpy()[:k]
    vectors = result.vectors.to_numpy()[:, :k]
    assert np.isfinite(values).all() and np.isfinite(vectors).all()
    np.testing.assert_allclose(values, expected, rtol=1e-9, atol=1e-11)
    # B-orthonormality over the whole working block: host and device diagnostic.
    block = result.vectors.to_numpy()
    identity = np.eye(block.shape[1])
    assert np.abs(block.T @ b @ block - identity).max() <= 1e-12
    assert report["b_orthogonality"] <= 1e-12
    assert result.b_orthogonality is solver.b_orthogonality
    # The Euclidean diagnostic is reported alongside (informational with B != I).
    euclidean = np.abs(block.T @ block - identity).max()
    assert abs(report["orthogonality"] - euclidean) <= 1e-12 * max(1.0, euclidean)
    # Declared Euclidean norm: ||A x - theta B x|| <= atol + rtol (||A x|| + |theta| ||B x||).
    images, metric_images = a @ vectors, b @ vectors
    residual = np.linalg.norm(images - metric_images * values, axis=0)
    scale = np.linalg.norm(images, axis=0) + np.abs(values) * np.linalg.norm(metric_images, axis=0)
    assert np.all(residual <= solver.atol + solver.rtol * scale), (residual, scale)
    # Host and device residuals are both cancellation-limited near eps * scale,
    # plus the entrywise rounding eps (|A| |x| + |theta| |B| |x|) of A x - theta B x,
    # which dominates for an ill-conditioned A at its smallest mode (diffusion
    # n16 with the mass metric: 1.8e3 x scale).
    eps = np.finfo(np.float64).eps
    componentwise = np.linalg.norm(np.abs(a) @ np.abs(vectors), axis=0) + np.abs(
        values
    ) * np.linalg.norm(np.abs(b) @ np.abs(vectors), axis=0)
    rounding = 64 * eps * scale + 4 * eps * componentwise
    device_residuals = result.residuals.to_numpy()[:k]
    assert np.all(np.abs(device_residuals - residual) <= 1e-6 * residual + rounding)
    normalized = result.normalized_residuals.to_numpy()[:k]
    assert np.all(
        np.abs(normalized - residual / scale) <= 1e-6 * residual / scale + rounding / scale
    )
    return values, vectors, report


def b_projector(vectors, b):
    """B-orthogonal projector onto span(vectors) for B-orthonormal columns."""
    return vectors @ vectors.T @ b


@pytest.mark.parametrize("which", ["smallest_algebraic", "largest_algebraic"])
@pytest.mark.parametrize("metric", ["diagonal", "cholesky"])
def test_analytic_pencil_pairs_both_ends(metric, which):
    n, nev, b = 30, 2, 3
    diagonal = np.diag(np.random.default_rng(31).uniform(0.5, 20.0, n))
    mass = diagonal if metric == "diagonal" else random_spd(n, 32)
    spectrum = np.concatenate(([-3.0, -2.0], np.linspace(0.0, 8.0, n - 4), [11.0, 13.0]))
    a, exact_vectors = b_orthonormal_pencil(mass, spectrum, seed=33)
    oracle_values, _ = pencil_oracle(a, mass)
    np.testing.assert_allclose(oracle_values, spectrum, atol=1e-10)
    expected = spectrum[:nev] if which == "smallest_algebraic" else spectrum[::-1][:nev]
    solver, result = solve(a, mass, nev, b, which=which)
    values, vectors, report = certify(solver, result, a, mass, expected)
    target = slice(0, nev) if which == "smallest_algebraic" else slice(n - nev, n)
    reference = exact_vectors[:, target]
    np.testing.assert_allclose(b_projector(vectors, mass), b_projector(reference, mass), atol=1e-7)
    assert host_acceptance(a, mass, values, vectors, which, HOST_TOLERANCE)["accepted"]
    # One metric block per compression plus the final B X: c (1 + maxiter) + b.
    c = 3 * b
    assert report["metric_count"] == c * (1 + solver.maxiter) + b
    assert report["operator_count"] == c * (1 + solver.maxiter) + b


@pytest.mark.parametrize("which", ["smallest_algebraic", "largest_algebraic"])
@pytest.mark.parametrize("preconditioned", [False, True], ids=["plain", "jacobi"])
def test_sibling_diffusion_fixture_with_mass_metric(which, preconditioned):
    matrix = load_npz(FIXTURES / "diffusion_n16" / "matrix.npz").toarray()
    n, nev, b = matrix.shape[0], 3, 4
    mass = mass_matrix(n)
    oracle_values, oracle_vectors = pencil_oracle(matrix, mass)
    target = np.arange(nev) if which == "smallest_algebraic" else n - 1 - np.arange(nev)
    options = {}
    if preconditioned:
        # Fixed SPD residual action T = diag(A)^-1; unchanged by the metric.
        options["preconditioner"] = diagonal_action(1.0 / np.diag(matrix))
    # rtol 1e-8 as for the standard sibling-family test: the unpreconditioned
    # smallest end stagnates near 3e-10 (Rayleigh-Ritz floor, cond(A) ~ 6e3).
    solver, result = solve(
        matrix, mass, nev, b, which=which, seed=1729, maxiter=300, rtol=1e-8, atol=1e-10, **options
    )
    values, vectors, report = certify(solver, result, matrix, mass, oracle_values[target])
    np.testing.assert_allclose(
        b_projector(vectors, mass), b_projector(oracle_vectors[:, target], mass), atol=1e-6
    )
    assert host_acceptance(matrix, mass, values, vectors, which, HOST_TOLERANCE)["accepted"]
    assert (report["preconditioner_count"] > 0) == preconditioned


def test_block_metric_reproduces_scalar_metric():
    n, nev, b = 24, 2, 3
    mass = random_spd(n, 41, shift=2.0)
    a, _ = b_orthonormal_pencil(mass, np.linspace(1.0, 10.0, n), seed=42)
    scalar_solver, scalar = solve(a, mass, nev, b, seed=43)
    block_solver = LOBPCGSolver(n, nev=nev, block_size=b, maxiter=200, rtol=1e-9, atol=1e-12)
    block_solver.set_operator(dense_block_action(a), block=True)
    block_solver.set_metric(dense_block_action(mass), block=True)
    blocked = block_solver.solve_device(make_start(n, b, 43))
    left, right = scalar_solver.read_diagnostics(), block_solver.read_diagnostics()
    assert left["status"] == right["status"] == EigenStatus.CONVERGED
    assert left["iterations"] == right["iterations"]
    for name in ("operator_count", "metric_count", "projector_count", "preconditioner_count"):
        assert left[name] == right[name], name
    for name in ("vectors", "values", "residuals", "normalized_residuals"):
        np.testing.assert_allclose(
            getattr(scalar, name).to_numpy(), getattr(blocked, name).to_numpy(), atol=1e-12
        )


def test_deliberately_missed_lowest_mode_is_device_converged_but_host_rejected():
    """Device/host status split: this is the documented contract, not a bug."""
    n, nev, b, m = 24, 2, 3, 5
    mass = random_spd(n, 51)
    a, _ = b_orthonormal_pencil(mass, np.linspace(1.0, 12.0, n), seed=52)
    for matrix in (a, mass):
        matrix[m, :] = 0.0
        matrix[:, m] = 0.0
    mass[m, m] = 2.0
    a[m, m] = 0.2 * mass[m, m]  # lowest pencil eigenvalue 0.2 < every other
    oracle_values, _ = pencil_oracle(a, mass)
    assert oracle_values[0] == pytest.approx(0.2, rel=1e-12)
    start = make_start(n, b, 53, zero_rows=(m,))
    lowest = np.zeros(n)
    lowest[m] = 1.0 / np.sqrt(mass[m, m])
    assert np.abs(start.to_numpy().T @ mass @ lowest).max() == 0.0
    solver, result = solve(a, mass, nev, b, start=start)
    # Device: CONVERGED with certified residuals, for the second and third pairs.
    values, vectors, _ = certify(solver, result, a, mass, oracle_values[1 : nev + 1])
    assert np.all(vectors[m] == 0.0)
    # Host: the inertia count finds the missed eigenvalue below the device value.
    acceptance = host_acceptance(a, mass, values, vectors, tolerance=HOST_TOLERANCE)
    assert not acceptance["accepted"]
    assert acceptance["reasons"] == ["missed_mode"]
    shift = values[0] - acceptance["delta"][0]
    assert acceptance["beyond"] == 1 == count_below(a, mass, shift)
    # The dense solver confirms it at the same shift. Not at values[0] itself: the device value
    # is the second eigenvalue to a few ulps, so a strict "<" against it counts that eigenvalue
    # or not depending on rounding (both happen across platforms).
    assert np.sum(sla.eigh(a, mass, eigvals_only=True) < shift) == 1


@pytest.mark.parametrize("cluster", [2, 3])
def test_clustered_pencil_eigenvalues_match_oracle_subspace(cluster):
    """Eigenvalues within 1e-6 relative: certify the invariant subspace, not vectors."""
    n, b = 30, cluster + 2
    mass = random_spd(n, 61)
    spectrum = np.concatenate((1.0 + 5e-7 * np.arange(cluster), np.linspace(2.0, 9.0, n - cluster)))
    a, exact_vectors = b_orthonormal_pencil(mass, spectrum, seed=62)
    oracle_values, oracle_vectors = pencil_oracle(a, mass)
    # The dense oracle is backward stable, so each of its eigenvalues carries an absolute
    # error of order n * eps * cond(B) * max|lambda|. Its cluster spread therefore matches
    # the constructed one (5e-7 * (cluster - 1), exactly 1e-6 for cluster = 3) only to
    # that budget, and a one-sided "<= 1e-6" test sits on the rounding boundary.
    budget = n * np.finfo(np.float64).eps * np.linalg.cond(mass) * spectrum.max()
    assert abs(np.ptp(oracle_values[:cluster]) - np.ptp(spectrum[:cluster])) <= budget
    solver, result = solve(a, mass, cluster, b, seed=63, maxiter=300)
    values, vectors, _ = certify(solver, result, a, mass, spectrum[:cluster])
    projector = b_projector(vectors, mass)
    for reference in (exact_vectors[:, :cluster], oracle_vectors[:, :cluster]):
        np.testing.assert_allclose(projector, b_projector(reference, mass), atol=1e-7)
    assert host_acceptance(a, mass, values, vectors, tolerance=HOST_TOLERANCE)["accepted"]


def test_mask_projector_with_uncoupled_diagonal_metric():
    """A coordinate mask is B-self-adjoint when B does not couple masked and free coordinates."""
    n, nev, b = 30, 2, 3
    a = 3 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    mass = np.diag(np.random.default_rng(71).uniform(0.5, 4.0, n))
    free = np.arange(n) % 5 != 0
    mask = np.diag(free.astype(np.float64))
    np.testing.assert_array_equal(mask.T @ mass, mass @ mask)  # Pi^T B = B Pi

    @ti.kernel
    def projector(out: ti.template(), inp: ti.template()):
        for i in range(n):
            out[i] = ti.cast(i % 5 != 0, ti.f64) * inp[i]

    solver, result = solve(a, mass, nev, b, projector=projector, seed=72)
    restricted_values, restricted_vectors = pencil_oracle(
        a[np.ix_(free, free)], mass[np.ix_(free, free)]
    )
    effective = mask @ a @ mask
    _, vectors, report = certify(solver, result, effective, mass, restricted_values[:nev])
    assert np.all(vectors[~free] == 0.0)
    reference = np.zeros((n, nev))
    reference[free] = restricted_vectors[:, :nev]
    np.testing.assert_allclose(b_projector(vectors, mass), b_projector(reference, mass), atol=1e-7)
    # Pi is never chained to B; B X is recomputed after every projection.
    c = 3 * b
    assert report["metric_count"] == c * (1 + solver.maxiter) + b * (2 + solver.maxiter)


@pytest.mark.parametrize("block", [False, True], ids=["scalar", "block"])
@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_nonfinite_metric_output_reports_nonfinite(invalid, block):
    n, b = 12, 2
    bad = ti.field(ti.f64, shape=())
    bad[None] = invalid

    @ti.kernel
    def scalar(out: ti.template(), inp: ti.template()):
        for i in range(n):
            out[i] = bad[None] * inp[i]

    @ti.kernel
    def blocked(out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(n, columns):
            out[i, j] = bad[None] * inp[i, j]

    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=3)
    solver.set_operator(diagonal_action(np.arange(1.0, n + 1)))
    solver.set_metric(blocked if block else scalar, block=block)
    result = solver.solve_device(make_start(n, b, 81))
    assert result.status[None] == EigenStatus.NONFINITE
    assert result.converged_count[None] == 0
    assert np.all(result.converged.to_numpy() == 0)


@pytest.mark.parametrize(
    "case",
    ["indefinite", "semidefinite", "nonsymmetric", "nonfinite", "rectangular"],
)
def test_non_spd_metric_is_rejected_by_the_host_validator(case):
    """The device does not detect a non-SPD B; qualification is a host step."""
    n = 8
    spd = random_spd(n, 91)
    if case == "indefinite":
        bad = spd - 2.0 * np.linalg.eigvalsh(spd)[0] * np.eye(n)
        bad[0, 0] = -1.0
    elif case == "semidefinite":
        vector = np.ones((n, 1))
        bad = vector @ vector.T
    elif case == "nonsymmetric":
        bad = spd.copy()
        bad[0, 1] += 1e-6
    elif case == "nonfinite":
        bad = spd.copy()
        bad[2, 2] = np.nan
    else:
        bad = spd[:, :-1]
    np.testing.assert_array_equal(validate_spd_metric(spd), spd)
    with pytest.raises(ValueError):
        validate_spd_metric(bad)


def test_metric_solve_keeps_numerical_state_on_device(monkeypatch):
    n, b = 16, 2
    mass = np.diag(np.linspace(1.0, 3.0, n))
    a, _ = b_orthonormal_pencil(mass, np.linspace(1.0, 8.0, n), seed=101)
    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=80, rtol=1e-9, atol=1e-11)
    solver.set_operator(dense_action(a))
    solver.set_metric(dense_block_action(mass), block=True)
    start = make_start(n, b, 102)
    solver.solve_device(start)  # compile outside the guarded interval

    def forbidden(*args, **kwargs):
        raise AssertionError("host numerical field access during device interval")

    with monkeypatch.context() as guard:
        for name in ("__getitem__", "__setitem__", "to_numpy", "from_numpy"):
            guard.setattr(ScalarField, name, forbidden)
        result = solver.solve_device(start)
    assert result.status[None] == EigenStatus.CONVERGED
    np.testing.assert_allclose(result.values.to_numpy(), [1.0, 1.0 + 7.0 / (n - 1)], atol=1e-8)


def test_metric_workspace_is_counted_and_budgeted():
    n, b = 40, 2
    c = 3 * b
    plain = LOBPCGSolver(n, nev=b, block_size=b)
    assert plain.allocation_manifest["metric_bytes"] == 0
    assert plain.result.b_orthogonality is plain.orthogonality
    metric_bytes = 8 * (n * b + n * c + 2 * n + 1) + 4  # B X, orth image, two image columns
    solver = LOBPCGSolver(n, nev=b, block_size=b, memory_budget_bytes=plain.memory_bytes)
    with pytest.raises(MemoryError):
        solver.set_metric(diagonal_action(np.ones(n)))
    assert solver.metric is None and solver.BX is None and not solver.orth.metric
    solver = LOBPCGSolver(
        n, nev=b, block_size=b, memory_budget_bytes=plain.memory_bytes + metric_bytes
    )
    with pytest.raises(MemoryError):  # metric plus block staging exceeds the budget
        solver.set_metric(dense_block_action(np.eye(n)), block=True)
    solver.set_metric(diagonal_action(np.ones(n)))
    manifest = solver.allocation_manifest
    assert manifest["metric_bytes"] == metric_bytes
    assert solver.memory_bytes == manifest["total_bytes"] == plain.memory_bytes + metric_bytes
    assert manifest["total_bytes"] == manifest["floating_point_bytes"] + manifest["integer_bytes"]
    with pytest.raises(TypeError):
        solver.set_metric(None)
