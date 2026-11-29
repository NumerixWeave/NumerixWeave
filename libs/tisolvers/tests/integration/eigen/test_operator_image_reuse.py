"""Fixed-operator cached recurrence versus explicit applications on CPU Taichi."""

import numpy as np
import pytest
import taichi as ti

from tisolvers.eigen import EigenStatus, LOBPCGSolver


def solve(
    matrix,
    cache,
    *,
    steps=100,
    seed=74,
    block=False,
    refresh=20,
    initial=None,
    polish=False,
    rtol=1e-8,
    atol=1e-10,
):
    n, b = len(matrix), 3
    storage = ti.field(ti.f64, shape=matrix.shape)
    storage.from_numpy(matrix)

    @ti.kernel
    def action(out: ti.template(), inp: ti.template()):
        for i in range(n):
            value = ti.cast(0.0, ti.f64)
            for j in range(n):
                value += storage[i, j] * inp[j]
            out[i] = value

    @ti.kernel
    def block_action(out: ti.template(), inp: ti.template(), columns: ti.i32):
        for i, k in ti.ndrange(n, columns):
            value = ti.cast(0.0, ti.f64)
            for j in range(n):
                value += storage[i, j] * inp[j, k]
            out[i, k] = value

    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(
        np.random.default_rng(seed).normal(size=(n, b)) if initial is None else initial
    )
    solver = LOBPCGSolver(
        n,
        nev=2,
        block_size=b,
        maxiter=steps,
        rtol=rtol,
        atol=atol,
        reuse_operator_images=cache,
        image_refresh_interval=refresh,
        final_reorthogonalize=polish,
    )
    solver.set_operator(block_action if block else action, block=block, fixed_linear=True)
    result = solver.solve_device(start)
    return solver, result


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("polish", [False, True])
def test_cached_clustered_indefinite_spectrum_has_fresh_original_certificate(block, polish):
    n = 18
    q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(n, n)))
    values = np.concatenate(([-2.0, -2.0, -0.5], np.arange(1.0, 16.0)))
    matrix = (q * values) @ q.T
    plain, reference = solve(matrix, False, block=block, polish=polish)
    cached, result = solve(matrix, True, block=block, polish=polish)
    assert reference.status[None] == result.status[None] == EigenStatus.CONVERGED
    np.testing.assert_allclose(result.values.to_numpy()[:2], values[:2], atol=1e-8)
    vectors = result.vectors.to_numpy()
    residual = matrix @ vectors - vectors * result.values.to_numpy()
    np.testing.assert_allclose(
        result.residuals.to_numpy(), np.linalg.norm(residual, axis=0), atol=2e-12
    )
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-8)
    assert cached.operator_count[None] < plain.operator_count[None]
    assert cached.memory_bytes == plain.memory_bytes
    assert cached.allocation_manifest == plain.allocation_manifest


def test_cached_zero_search_and_rank_loss_match_reference():
    matrix = np.diag(np.arange(1.0, 13.0))
    initial = np.zeros((12, 3))
    initial[0, :] = 1.0
    for cache in [False, True]:
        solver, result = solve(matrix, cache, initial=initial, steps=3)
        assert result.status[None] == EigenStatus.RANK_BREAKDOWN
        assert np.isfinite(result.values.to_numpy()).all()
        assert np.isfinite(solver.AU.to_numpy()).all()


def test_long_tail_and_refresh_only_schedule():
    matrix = np.diag(np.geomspace(1.0, 1000.0, 36))
    plain, reference = solve(matrix, False, steps=140)
    refreshed, exact = solve(matrix, True, steps=140, refresh=1)
    cached, result = solve(matrix, True, steps=140, refresh=5)
    np.testing.assert_array_equal(exact.values.to_numpy(), reference.values.to_numpy())
    assert plain.operator_count[None] == refreshed.operator_count[None]
    assert cached.operator_count[None] < plain.operator_count[None]
    assert result.status[None] in (EigenStatus.CONVERGED, EigenStatus.MAXITER)
    np.testing.assert_allclose(
        result.values.to_numpy()[:2], reference.values.to_numpy()[:2], rtol=2e-4
    )
    v = result.vectors.to_numpy()
    np.testing.assert_allclose(
        result.residuals.to_numpy(),
        np.linalg.norm(matrix @ v - v * result.values.to_numpy(), axis=0),
        atol=3e-12,
    )


def test_fixed_contract_and_generalized_refusal():
    solver = LOBPCGSolver(6, 1, reuse_operator_images=True)
    with pytest.raises(ValueError, match="fixed_linear"):
        solver.set_operator(lambda out, inp: None)
    with pytest.raises(ValueError, match="Euclidean"):
        solver.set_metric(lambda out, inp: None)
    with pytest.raises(ValueError, match="positive integer"):
        LOBPCGSolver(6, 1, image_refresh_interval=False)


def test_cached_images_follow_trial_transform_and_refresh_search_image():
    matrix = np.diag(np.linspace(-2.0, 12.0, 24))
    solver, result = solve(matrix, True, steps=4, refresh=2)
    assert result.status[None] == EigenStatus.MAXITER
    np.testing.assert_allclose(
        solver.AU.to_numpy(), matrix @ solver.orth.basis.to_numpy(), atol=5e-11
    )
    np.testing.assert_allclose(solver.AP.to_numpy(), matrix @ solver.P.to_numpy(), atol=5e-12)
    # Initial 3b + two cached b + two refreshed 5b + final b.
    assert solver.operator_count[None] == (3 + 2 + 10 + 1) * solver.b


def test_cached_path_preserves_symmetry_gate():
    matrix = np.diag(np.arange(1.0, 13.0))
    matrix[0, 1] = 10.0
    _, result = solve(matrix, True, steps=3)
    assert result.status[None] == EigenStatus.PROJECTED_FAILURE


def test_cached_path_does_not_read_numerical_host_state(monkeypatch):
    from taichi.lang.field import ScalarField

    matrix = np.diag(np.arange(1.0, 19.0))
    solver, _ = solve(matrix, True, steps=8, refresh=3)
    start = ti.field(ti.f64, shape=(18, 3))
    start.from_numpy(np.random.default_rng(74).normal(size=(18, 3)))

    def forbidden(*args, **kwargs):
        raise AssertionError("host numerical state during device interval")

    with monkeypatch.context() as guard:
        for name in ("__getitem__", "__setitem__", "to_numpy", "from_numpy"):
            guard.setattr(ScalarField, name, forbidden)
        result = solver.solve_device(start)
    assert result.status[None] in (EigenStatus.CONVERGED, EigenStatus.MAXITER)


def test_cache_meets_the_absolute_device_stopping_rule():
    n = 18
    q, _ = np.linalg.qr(np.random.default_rng(83).normal(size=(n, n)))
    matrix = (q * np.linspace(-0.5, 0.1, n)) @ q.T
    _, reference = solve(matrix, False, steps=200, rtol=0.0, atol=2e-12)
    _, result = solve(matrix, True, steps=200, rtol=0.0, atol=2e-12)
    assert reference.status[None] == result.status[None] == EigenStatus.CONVERGED
    assert np.max(result.residuals.to_numpy()[:2]) <= 2e-12
    np.testing.assert_allclose(
        result.values.to_numpy()[:2], np.linalg.eigvalsh(matrix)[:2], atol=2e-13
    )


def test_exact_start_preserves_converged_masks_and_zero_directions():
    matrix = np.diag(np.arange(1.0, 13.0))
    initial = np.eye(12)[:, :3]
    for cache in (False, True):
        solver, result = solve(matrix, cache, initial=initial, steps=8, refresh=3)
        assert result.status[None] == EigenStatus.CONVERGED
        np.testing.assert_array_equal(result.converged.to_numpy(), np.ones(3))
        np.testing.assert_array_equal(result.values.to_numpy(), [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(solver.W.to_numpy(), np.zeros((12, 3)))
        np.testing.assert_array_equal(solver.P.to_numpy(), np.zeros((12, 3)))
