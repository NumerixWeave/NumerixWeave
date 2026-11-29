"""``LOBPCGSolver`` and ``EigenLayout``: metadata validation, memory budgets, the fused per-iteration kernels against host recomputation, final re-orthogonalization and compensated certificates."""

import math

import numpy as np
import pytest
import taichi as ti
from _helpers.eigen_pencil import dense_action, dense_block_action, validate_spd_metric

from tisolvers.eigen import (
    EigenLayout,
    EigenStatus,
    LOBPCGSolver,
)


@pytest.mark.parametrize("shape", [0, -1, (), (3, 0)])
def test_invalid_layout_rejected(shape):
    with pytest.raises(ValueError):
        EigenLayout(shape)


def test_layout_sizes_and_explicit_scalar_coordinates():
    assert EigenLayout((3, 4)).size == 12
    with pytest.raises(ValueError):
        EigenLayout(4, components=3)


def test_insufficient_workspace_budget_rejected_before_solve():
    with pytest.raises((ValueError, MemoryError)):
        LOBPCGSolver(10000, nev=4, block_size=8, memory_budget_bytes=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nev": 0},
        {"nev": 5, "block_size": 2},
        {"nev": 1, "which": "smallest_magnitude"},
        {"nev": 1, "rtol": -1.0},
        {"nev": 1, "atol": -1.0},
        {"nev": 1, "maxiter": -1},
    ],
)
def test_invalid_solver_metadata_rejected(kwargs):
    with pytest.raises(ValueError):
        LOBPCGSolver(12, **kwargs)


@pytest.mark.parametrize("poll_interval", [0, -2, True, 1.5, "5"])
def test_invalid_poll_interval_rejected(poll_interval):
    with pytest.raises(ValueError):
        LOBPCGSolver(12, nev=1, poll_interval=poll_interval)


def test_unsupported_dtype_is_not_silently_promoted():
    with pytest.raises((ValueError, TypeError)):
        LOBPCGSolver(12, nev=2, dtype=ti.i32)


@ti.kernel
def _identity_metric(out: ti.template(), inp: ti.template()):
    for i in out:
        out[i] = inp[i]


@pytest.mark.parametrize("metric", [False, True], ids=["standard", "metric"])
@pytest.mark.parametrize("n, nev, b", [(12, 1, 1), (300, 3, 4), (2048, 8, 16), (1000, 4, 32)])
def test_allocation_manifest_counts_every_solver_field(n, nev, b, metric):
    solver = LOBPCGSolver(n, nev=nev, block_size=b)
    c, chunks = 3 * b, (n + 255) // 256
    floats = 20 * n * b + 5 * n + 4 * c * c + c * b + 9 * b + 3 * c + 6
    floats += chunks * (c * c + (3 + 2 * b) * b + 3 * b + 2 * c + 2)
    metric_bytes = 0
    if metric:
        solver.set_metric(_identity_metric)
        metric_bytes = 8 * (n * b + n * c + 2 * n + 1) + 4
    # Documented formula: 20Nb + 5N + 4c^2 + cb + 9b + 3c + 6 +
    # K(c^2 + (3 + 2b)b + 3b + 2c + 2) f64 and b + c + 13 i32, plus
    # 4Nb + 2N + 1 f64 and 1 i32 with a metric.
    assert solver.allocation_manifest["metric_bytes"] == metric_bytes
    assert solver.memory_bytes == 8 * floats + 4 * (b + c + 13) + metric_bytes
    seen, floats, integers = set(), 0, 0
    for owner in (solver, solver.orth, solver.projected):
        for value in vars(owner).values():
            if isinstance(value, ti.Field) and id(value) not in seen:
                seen.add(id(value))
                entries = int(np.prod(value.shape)) if value.shape else 1
                if value.dtype == ti.f64:
                    floats += entries
                else:
                    assert value.dtype == ti.i32
                    integers += entries
    manifest = solver.allocation_manifest
    assert manifest["floating_point_bytes"] == 8 * floats
    assert manifest["integer_bytes"] == 4 * integers
    assert manifest["total_bytes"] == solver.memory_bytes == 8 * floats + 4 * integers


pytestmark = pytest.mark.unit


RESULT_FIELDS = (
    "vectors",
    "values",
    "residuals",
    "normalized_residuals",
    "converged",
    "status",
    "converged_count",
    "iterations",
    "orthogonality",
    "b_orthogonality",
)


def _pencil(n, seed):
    """SPD ``A`` with spread spectrum and ``B = L^T L`` (cond ~1e3)."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    a = (q * np.linspace(1.0, 50.0, n)) @ q.T
    factor = rng.normal(size=(n, n)) / np.sqrt(n) + np.eye(n)
    return a, validate_spd_metric(factor.T @ factor)


def _solve(a, b, *, block=False, metric=True, final_reorthogonalize=False, maxiter=300, seed=5):
    n, k = a.shape[0], 4
    solver = LOBPCGSolver(
        n,
        nev=k,
        block_size=k,
        maxiter=maxiter,
        rtol=1e-10,
        atol=1e-13,
        final_reorthogonalize=final_reorthogonalize,
    )
    action = dense_block_action if block else dense_action
    solver.set_operator(action(a), block=block)
    if metric:
        solver.set_metric(action(b), block=block)
    start = ti.field(ti.f64, shape=(n, k))
    start.from_numpy(np.random.default_rng(seed).normal(size=(n, k)))
    result = solver.solve_device(start)
    fields = {name: getattr(result, name).to_numpy() for name in RESULT_FIELDS}
    return solver, fields


@pytest.mark.parametrize("flag", [0, 1, None, "yes"])
def test_flag_must_be_a_bool(flag):
    with pytest.raises(ValueError):
        LOBPCGSolver(12, nev=1, final_reorthogonalize=flag)


@pytest.mark.parametrize("block", [False, True], ids=["scalar", "block"])
def test_metric_block_is_b_orthonormal_with_consistent_pairs(block):
    a, b = _pencil(60, 2)
    plain, baseline = _solve(a, b, block=block)
    solver, fields = _solve(a, b, block=block, final_reorthogonalize=True)
    report = solver.read_diagnostics()
    assert report["status"] == EigenStatus.CONVERGED
    assert report["final_reorthogonalized"] == 1
    x, values = fields["vectors"], fields["values"]
    assert np.abs(x.T @ b @ x - np.eye(4)).max() <= 1e-13
    assert report["b_orthogonality"] <= 1e-13
    np.testing.assert_allclose(values, baseline["values"], rtol=1e-10, atol=0)
    # The values are the Rayleigh quotients of the returned block.
    quotients = np.einsum("ij,ij->j", x, a @ x) / np.einsum("ij,ij->j", x, b @ x)
    np.testing.assert_allclose(values, quotients, rtol=1e-12, atol=0)
    # Residuals of the returned block still satisfy the declared stopping rule.
    images, metric_images = a @ x, b @ x
    residual = np.linalg.norm(images - metric_images * values, axis=0)
    scale = np.linalg.norm(images, axis=0) + np.abs(values) * np.linalg.norm(metric_images, axis=0)
    assert np.all(residual <= solver.atol + solver.rtol * scale)
    assert np.all(fields["residuals"] <= solver.atol + solver.rtol * scale)
    assert fields["converged"].all()
    # The final compression costs 3b more scheduled metric actions, no operator action.
    assert report["metric_count"] == plain.read_diagnostics()["metric_count"] + 3 * solver.b
    assert report["operator_count"] == plain.read_diagnostics()["operator_count"]
    assert report["iterations"] == int(baseline["iterations"])


def test_euclidean_block_is_orthonormal_with_consistent_pairs():
    a, b = _pencil(48, 4)
    _, baseline = _solve(a, b, metric=False)
    solver, fields = _solve(a, b, metric=False, final_reorthogonalize=True)
    report = solver.read_diagnostics()
    assert report["status"] == EigenStatus.CONVERGED and report["final_reorthogonalized"] == 1
    x, values = fields["vectors"], fields["values"]
    assert np.abs(x.T @ x - np.eye(4)).max() <= 1e-13
    assert report["orthogonality"] <= 1e-13
    np.testing.assert_allclose(values, baseline["values"], rtol=1e-10, atol=0)
    quotients = np.einsum("ij,ij->j", x, a @ x) / np.einsum("ij,ij->j", x, x)
    np.testing.assert_allclose(values, quotients, rtol=1e-12, atol=0)
    assert report["metric_count"] == 0


def test_drifted_block_is_repaired_on_the_device():
    """A block that lost B-orthonormality at 1e-9 comes back at 1e-13 with fresh Rayleigh quotients."""
    n, k = 64, 4
    a, b = _pencil(n, 6)
    solver, _ = _solve(a, b, final_reorthogonalize=True, maxiter=200)
    assert int(solver.status[None]) == EigenStatus.CONVERGED
    rng = np.random.default_rng(8)
    x = solver.X.to_numpy()
    drifted = x + 1e-9 * rng.normal(size=x.shape)
    assert np.abs(drifted.T @ b @ drifted - np.eye(k)).max() > 1e-10
    solver.X.from_numpy(drifted)
    solver.status[None] = EigenStatus.CONVERGED
    solver._final_reorthogonalize()
    solver._apply(solver.X, solver.AX, k, solver.operator, final=True)
    solver._apply(solver.X, solver.BX, k, solver.metric, final=True, metric=True)
    solver._residual(True)
    assert int(solver.reorthogonalized[None]) == 1
    repaired = solver.X.to_numpy()
    assert np.abs(repaired.T @ b @ repaired - np.eye(k)).max() <= 1e-13
    assert float(solver.b_orthogonality[None]) <= 1e-13
    values = solver.values.to_numpy()
    quotients = np.einsum("ij,ij->j", repaired, a @ repaired)
    quotients /= np.einsum("ij,ij->j", repaired, b @ repaired)
    np.testing.assert_allclose(values, quotients, rtol=1e-12, atol=0)
    # Gram-Schmidt on a nearly orthonormal block is a near-identity transform.
    assert np.abs(repaired - drifted).max() <= 1e-7
    # The certificate is honest: the 1e-9 perturbation left residuals above rtol 1e-10,
    # so the final status is recomputed from the repaired block, not kept from before.
    assert int(solver.status[None]) == EigenStatus.MAXITER
    assert float(solver.normalized_residuals.to_numpy().max()) > solver.rtol


def test_terminal_failure_skips_the_commit_and_keeps_the_plain_result():
    """A duplicate start column breaks down at the initial compression (status 3); X is untouched."""
    n = 32
    a, b = _pencil(n, 7)
    start = np.random.default_rng(9).normal(size=(n, 4))
    start[:, 3] = start[:, 0]
    outputs = {}
    for flag in (False, True):
        solver = LOBPCGSolver(n, nev=4, block_size=4, maxiter=5, final_reorthogonalize=flag)
        solver.set_operator(dense_action(a))
        solver.set_metric(dense_action(b))
        x0 = ti.field(ti.f64, shape=(n, 4))
        x0.from_numpy(start)
        result = solver.solve_device(x0)
        outputs[flag] = {name: getattr(result, name).to_numpy() for name in RESULT_FIELDS}
        if flag:
            assert solver.read_diagnostics()["final_reorthogonalized"] == 0
    assert int(outputs[False]["status"]) == EigenStatus.RANK_BREAKDOWN
    for name in RESULT_FIELDS:
        np.testing.assert_array_equal(outputs[True][name], outputs[False][name], err_msg=name)


def test_allocation_manifest_counts_the_flag_field():
    n, k = 300, 4
    plain = LOBPCGSolver(n, nev=k, block_size=k)
    flagged = LOBPCGSolver(n, nev=k, block_size=k, final_reorthogonalize=True)
    for solver in (plain, flagged):
        manifest = solver.allocation_manifest
        assert manifest["total_bytes"] == solver.memory_bytes
        assert manifest["total_bytes"] == sum(
            manifest[key] for key in ("floating_point_bytes", "integer_bytes")
        )
    assert (
        flagged.allocation_manifest["floating_point_bytes"]
        == (plain.allocation_manifest["floating_point_bytes"])
    )
    assert flagged.allocation_manifest["integer_bytes"] == (
        plain.allocation_manifest["integer_bytes"] + 4
    )
    # Exact i32 count: b flags, c orth flags, 13 scalars, plus the outcome flag.
    assert flagged.allocation_manifest["integer_bytes"] == 4 * (k + 3 * k + 13 + 1)
    # The metric workspace adds the same amount in both.
    before = flagged.allocation_manifest["total_bytes"]
    flagged.set_metric(dense_action(np.eye(n)))
    plain.set_metric(dense_action(np.eye(n)))
    assert (
        flagged.allocation_manifest["total_bytes"] - before
        == (plain.allocation_manifest["metric_bytes"])
    )
    assert flagged.allocation_manifest["total_bytes"] == flagged.memory_bytes


RTOL = 1e-13


def _diagonal_action(values):
    storage = ti.field(ti.f64, shape=len(values))
    storage.from_numpy(np.asarray(values, dtype=np.float64))

    @ti.kernel
    def action(out: ti.template(), inp: ti.template()):
        for i in range(storage.shape[0]):
            out[i] = storage[i] * inp[i]

    return action


def _solve_diagonal(metric, unfused_orthogonalization):
    n, b = 48, 3
    diagonal = np.linspace(100.0, 200.0, n)
    diagonal[:b] = np.arange(1.0, b + 1)
    # The schedule is chosen explicitly: the default depends on the arch (fused on
    # CPU, per-column on CUDA), and this comparison needs one run of each.
    fused = not unfused_orthogonalization
    solver = LOBPCGSolver(
        n,
        nev=2,
        block_size=b,
        maxiter=60,
        rtol=1e-8,
        atol=1e-10,
        fused_orthogonalization=fused,
    )
    assert solver.orth.fused is fused
    solver.set_operator(_diagonal_action(diagonal))
    if metric:
        solver.set_metric(_diagonal_action(np.linspace(1.0, 2.0, n)))
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(11).normal(size=(n, b)))
    result = solver.solve_device(start)
    return {name: getattr(result, name).to_numpy() for name in RESULT_FIELDS}


@pytest.mark.parametrize("metric", [False, True], ids=["standard", "metric"])
def test_solver_results_agree_with_the_unfused_orthogonalization(metric):
    fused = _solve_diagonal(metric, False)
    unfused = _solve_diagonal(metric, True)
    assert int(fused["status"]) == 1
    for name in ("converged", "status", "converged_count", "iterations"):
        np.testing.assert_array_equal(fused[name], unfused[name], err_msg=name)
    for name in ("vectors", "values"):
        # Near-zero entries of a converged eigenvector carry no relative meaning.
        scale = np.abs(unfused[name]).max()
        np.testing.assert_allclose(
            fused[name], unfused[name], rtol=RTOL, atol=RTOL * scale, err_msg=name
        )
    # A converged residual ||A x - lambda x|| is a small difference of O(1)
    # terms, so its rounding is relative to the certificate's own denominator
    # ||A x|| + |lambda| ||x||, not to the residual: the fused and unfused
    # paths (different kernels, different FMA contraction on x86-64) agree on
    # 6.8e-9 residuals to ~2e-21 absolute, i.e. 3e-13 relative. Compare in the
    # units the convergence test itself uses (nr <= atol + rtol * denominator).
    denominator = unfused["residuals"] / unfused["normalized_residuals"]
    assert np.all(np.isfinite(denominator)) and np.all(denominator > 0.0)
    assert np.all(np.abs(fused["residuals"] - unfused["residuals"]) <= RTOL * denominator)
    assert np.all(np.abs(fused["normalized_residuals"] - unfused["normalized_residuals"]) <= RTOL)
    for name in ("orthogonality", "b_orthogonality"):
        assert abs(float(fused[name]) - float(unfused[name])) <= 1e-15


def _prepared_solver(n=20, b=2, metric=False, seed=3):
    rng = np.random.default_rng(seed)
    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=1)
    solver.set_operator(_diagonal_action(np.linspace(1.0, 3.0, n)))
    if metric:
        solver.set_metric(_diagonal_action(np.linspace(1.0, 2.0, n)))
    state = {
        name: rng.normal(size=(n, b))
        for name in ("X", "W", "P", "R", "AX", "AP", "BX" if metric else "AW")
    }
    for name, value in state.items():
        getattr(solver, name).from_numpy(value)
    solver.values.from_numpy(rng.normal(size=b))
    solver.converged.from_numpy(np.array([1, 0][:b] + [0] * max(0, b - 2), dtype=np.int32))
    solver.status[None] = 0
    return solver, state


def test_trial_kernels_fill_the_block_as_specified():
    solver, state = _prepared_solver()
    b = solver.b
    solver._trial(0, 0)
    assert int(solver.order[None]) == b
    s = solver.S.to_numpy()
    np.testing.assert_array_equal(s[:, :b], state["X"])
    assert not s[:, b:].any()
    solver._trial(1, 0)
    assert int(solver.order[None]) == 3 * b
    np.testing.assert_array_equal(
        solver.S.to_numpy(), np.hstack([state["X"], state["W"], state["P"]])
    )
    solver._residual_trial()
    expected_w = state["R"].copy()
    expected_w[:, solver.converged.to_numpy() == 1] = 0.0
    np.testing.assert_array_equal(solver.W.to_numpy(), expected_w)
    np.testing.assert_array_equal(
        solver.S.to_numpy(), np.hstack([state["X"], expected_w, state["P"]])
    )
    assert int(solver.order[None]) == 3 * b
    # A terminal status zeroes the trial block and the residual direction.
    solver.status[None] = 1
    solver._residual_trial()
    assert not solver.S.to_numpy().any() and not solver.W.to_numpy().any()


@pytest.mark.parametrize("metric", [False, True], ids=["standard", "metric"])
def test_extract_kernel_matches_the_host_recurrence(metric):
    solver, state = _prepared_solver(metric=metric)
    n, b, c = solver.n, solver.b, solver.c
    rng = np.random.default_rng(9)
    rank = c - 1
    basis = rng.normal(size=(n, c))
    basis[:, rank:] = 0.0
    transform = rng.normal(size=(c, c))
    transform[:, rank:] = 0.0
    images = rng.normal(size=(n, c))
    trial = rng.normal(size=(n, c))
    y = np.linalg.qr(rng.normal(size=(c, c)))[0]
    theta = np.sort(rng.normal(size=c))
    solver.orth.basis.from_numpy(basis)
    solver.orth.transform.from_numpy(transform)
    solver.orth.rank[None] = rank
    solver.AU.from_numpy(images)
    solver.S.from_numpy(trial)
    solver.projected.vectors.from_numpy(y)
    solver.projected.values.from_numpy(theta)
    solver.projected.status[None] = 1
    solver.iterations[None] = 4
    if metric:
        metric_images = rng.normal(size=(n, c))
        solver.orth.image.from_numpy(metric_images)
    solver._extract_step(1)
    yk = y[:rank, :b]
    coeff = transform[:, :rank] @ yk
    np.testing.assert_allclose(solver.coeff.to_numpy(), coeff, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(solver.values.to_numpy(), theta[:b], rtol=0, atol=0)
    x = basis[:, :rank] @ yk
    ax = images[:, :rank] @ yk
    np.testing.assert_allclose(solver.X.to_numpy(), x, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(solver.AX.to_numpy(), ax, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(
        solver.P.to_numpy(), trial[:, b:] @ coeff[b:], rtol=1e-13, atol=1e-15
    )
    np.testing.assert_allclose(
        solver.AP.to_numpy(), ax - state["AX"] @ coeff[:b], rtol=1e-13, atol=1e-14
    )
    if metric:
        np.testing.assert_allclose(
            solver.BX.to_numpy(), metric_images[:, :rank] @ yk, rtol=1e-13, atol=1e-15
        )
    assert int(solver.iterations[None]) == 5
    assert int(solver.status[None]) == 0
    # A failed projected decomposition raises PROJECTED_FAILURE and freezes the iterate.
    frozen = solver.X.to_numpy()
    solver.projected.status[None] = 2
    solver._extract_step(1)
    assert int(solver.status[None]) == 5
    np.testing.assert_array_equal(solver.X.to_numpy(), frozen)
    assert not solver.coeff.to_numpy().any()
    assert int(solver.iterations[None]) == 5


def test_metric_certificate_matches_independent_host_recomputation():
    solver, state = _prepared_solver(n=24, b=2, metric=True)
    values = solver.values.to_numpy()
    solver._metric_residual_certificate(1, 0)
    x, ax, bx = state["X"], state["AX"], state["BX"]
    residual = ax - bx * values
    np.testing.assert_allclose(solver.R.to_numpy(), residual, rtol=1e-13, atol=1e-16)
    norms = np.linalg.norm(residual, axis=0)
    scale = np.linalg.norm(ax, axis=0) + np.abs(values) * np.linalg.norm(bx, axis=0)
    np.testing.assert_allclose(solver.residuals.to_numpy(), norms, rtol=1e-13)
    np.testing.assert_allclose(solver.normalized_residuals.to_numpy(), norms / scale, rtol=1e-13)
    expected = (norms <= solver.atol + solver.rtol * scale).astype(np.int32)
    np.testing.assert_array_equal(solver.converged.to_numpy(), expected)
    gram = x.T @ x
    b_gram = x.T @ bx
    assert abs(float(solver.orthogonality[None]) - np.abs(gram - np.eye(2)).max()) <= 1e-13
    assert abs(float(solver.b_orthogonality[None]) - np.abs(b_gram - np.eye(2)).max()) <= 1e-13
    assert int(solver.status[None]) == 2  # final, not converged: MAXITER


CHUNK = 256


N = 16 * CHUNK  # 16 chunks: orthogonality scale 2^-2 makes sum(x^2) ~ 1


def tail_terms(root=False):
    chunk = np.full(CHUNK, 2.0**-27 if root else 2.0**-54)
    chunk[0] = 1.0
    return np.tile(chunk, N // CHUNK)


def relative_error(value, reference):
    return abs(value - reference) / abs(reference)


def test_solver_gram_and_certificate_keep_kahan_accuracy_under_fast_math():
    @ti.kernel
    def identity(out: ti.template(), inp: ti.template()):
        for i in range(N):
            out[i] = inp[i]

    solver = LOBPCGSolver(N, nev=1, block_size=1, maxiter=0)
    solver.set_operator(identity)
    terms = tail_terms()
    reference = math.fsum(terms.tolist())
    basis = np.zeros((N, solver.c))
    basis[:, 0] = 1.0
    images = np.zeros((N, solver.c))
    images[:, 0] = terms
    solver.orth.basis.from_numpy(basis)
    solver.AU.from_numpy(images)
    solver.orth.rank[None] = 1
    solver._gram(solver.orth.basis, solver.AU)
    assert relative_error(float(solver.projected.matrix[0, 0]), reference) <= 2.3e-16

    # Certificate on a crafted state: X = roots / 4 (sum x^2 = 1 + 1.4e-14), AX = roots, theta = 0.
    start = ti.field(ti.f64, shape=(N, 1))
    start.from_numpy(np.ones((N, 1)))
    solver.solve_device(start)
    roots = tail_terms(root=True)
    solver.X.from_numpy(roots[:, None] / 4)
    solver.AX.from_numpy(roots[:, None])
    solver.values.from_numpy(np.zeros(1))
    solver.status[None] = 0
    solver._residual_certificate(1, 0)
    assert relative_error(float(solver.residuals[0]), math.sqrt(reference)) <= 2.3e-16
    defect = math.fsum([*(roots / 4) ** 2, -1.0])  # 1.416e-14
    # Naive summation reports ~1.8e-15 here; Kahan keeps the defect to <1%.
    assert relative_error(float(solver.orthogonality[None]), defect) < 1e-2
