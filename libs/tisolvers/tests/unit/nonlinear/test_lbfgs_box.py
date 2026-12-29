"""Box-constrained L-BFGS: the two-metric projected ``LBFGSBoxAdapter`` (exact active set
against FISTA, concave and convex energies, fixed components, stalled-not-success exits,
non-finite gradients, f32 Metal solve) and the referenced L-BFGS-B driver
``minimize_referenced_lbfgsb``.
"""

import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.lbfgs import require_device_history

from tisolvers.nonlinear.lbfgsb_reference import minimize_referenced_lbfgsb

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.fixture(scope="module", autouse=True)
def _ti():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


N = 200


def _quadratic_problem(seed: int = 3):
    """``E = 1/2 x^T A x - b^T x`` with ``A = diag(a) + Laplacian`` (SPD), random box."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.5, 3.0, N)
    b = rng.uniform(-2.0, 2.0, N)
    lb = rng.uniform(-0.3, 0.3, N)
    return a, b, lb


@ti.data_oriented
class _Quadratic:
    def __init__(self, a, b, lb, history_backend="auto"):
        from tisolvers.nonlinear import LBFGSBoxAdapter
        from tisolvers.utils.layout import Layout

        self.solver = LBFGSBoxAdapter(
            Layout(ndim=1, dims=(N,), kind="scalar"),
            history_size=8,
            history_backend=history_backend,
        )
        self.x = self.solver.build_field("x")
        self.g = self.solver.build_field("g")
        self.solver.place_fields(self.x, self.g)
        self.loss = ti.field(ti.f64, shape=())
        self.lb = ti.field(ti.f64, shape=N)
        self.a = ti.field(ti.f64, shape=N)
        self.b = ti.field(ti.f64, shape=N)
        self.solver.finalize()
        self.a.from_numpy(a)
        self.b.from_numpy(b)
        self.lb.from_numpy(lb)
        self.solver.set_objective(self.energy, self.grad)

    @ti.func
    def _Ax(self, i):
        v = self.a[i] * self.x[i] + 2.0 * self.x[i]
        if i > 0:
            v -= self.x[i - 1]
        if i < N - 1:
            v -= self.x[i + 1]
        return v

    @ti.kernel
    def energy(self):
        for i in range(N):
            self.loss[None] += 0.5 * self.x[i] * self._Ax(i) - self.b[i] * self.x[i]

    @ti.kernel
    def grad(self):
        for i in range(N):
            self.g[i] = self._Ax(i) - self.b[i]

    def matrix(self, a):
        A = np.diag(a + 2.0) - np.eye(N, k=1) - np.eye(N, k=-1)
        return A


def _natural_map_np(x, g, lb, ub, a0):
    return np.max(np.abs(x - np.clip(x - g / a0, lb, ub)))


def test_convex_box_quadratic_matches_fista_and_the_exact_active_set():
    a, b, lb = _quadratic_problem()
    prob = _Quadratic(a, b, lb)
    A = prob.matrix(a)
    a0 = float(np.max(np.diag(A)))
    prob.x.from_numpy(np.zeros(N))
    # 1e-7 in a0 units: an ENERGY line search cannot resolve decreases below the
    # round-off of |E| ~ 24 (a tighter tolerance ends in the honest ``stalled``)
    out = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, ub=1.0, residual_scale=a0, max_iters=500, kkt_tol=1e-7
    )
    assert out["status"] == "converged" and out["converged"]
    x = prob.x.to_numpy()
    g = A @ x - b
    nm = _natural_map_np(x, g, lb, 1.0, a0)
    assert nm < 1e-7 and out["kkt_over_a0"] == pytest.approx(nm, abs=1e-12)
    # reference: SciPy's L-BFGS-B on the same box QP (independent implementation)
    scipy_opt = pytest.importorskip("scipy.optimize")
    ref = scipy_opt.minimize(
        lambda v: 0.5 * v @ A @ v - b @ v,
        np.zeros(N),
        jac=lambda v: A @ v - b,
        method="L-BFGS-B",
        bounds=list(zip(lb, np.ones(N), strict=True)),
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000},
    )
    assert ref.success
    np.testing.assert_allclose(x, ref.x, atol=2e-6)
    # exact active set: bound components carry an outward gradient, free ones zero gradient
    at_lb = np.isclose(x, lb)
    at_ub = np.isclose(x, 1.0)
    free = ~(at_lb | at_ub)
    assert np.all(g[at_lb] >= -1e-6) and np.all(g[at_ub] <= 1e-6)
    assert np.max(np.abs(g[free])) < 1e-6 * a0
    assert out["skipped_pairs"] == 0 and out["energy_evals"] >= out["iterations"]


@ti.data_oriented
class _Separable:
    """``E = sum_i e(x_i)`` with a per-component scalar energy kernel."""

    def __init__(self, n, energy_fn, grad_fn):
        from tisolvers.nonlinear import LBFGSBoxAdapter
        from tisolvers.utils.layout import Layout

        self.n = n
        self.solver = LBFGSBoxAdapter(Layout(ndim=1, dims=(n,), kind="scalar"), history_size=5)
        self.x = self.solver.build_field("x")
        self.g = self.solver.build_field("g")
        self.solver.place_fields(self.x, self.g)
        self.loss = ti.field(ti.f64, shape=())
        self.lb = ti.field(ti.f64, shape=n)
        self.solver.finalize()
        self.e_fn = energy_fn
        self.g_fn = grad_fn
        self.solver.set_objective(self.energy, self.grad)

    @ti.kernel
    def energy(self):
        for i in range(self.n):
            self.loss[None] += self.e_fn(self.x[i])

    @ti.kernel
    def grad(self):
        for i in range(self.n):
            self.g[i] = self.g_fn(self.x[i])


@ti.func
def _e_concave(d):  # the review's E = d - (1 - 5e-5) d^2 on [0, 1]: concave, minimum at d = 0
    return d - (1.0 - 5.0e-5) * d * d


@ti.func
def _g_concave(d):
    return 1.0 - 2.0 * (1.0 - 5.0e-5) * d


@ti.func
def _e_exp(d):  # E = e^{5d} - 20 d on [0, 1]: interior minimum at ln(4)/5
    return ti.exp(5.0 * d) - 20.0 * d


@ti.func
def _g_exp(d):
    return 5.0 * ti.exp(5.0 * d) - 20.0


def test_concave_energy_goes_to_the_bound_with_skipped_pairs():
    n = 16
    prob = _Separable(n, _e_concave, _g_concave)
    prob.lb.from_numpy(np.zeros(n))
    prob.x.from_numpy(np.linspace(0.05, 0.45, n))
    out = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, ub=1.0, residual_scale=1.0, kkt_tol=1e-10
    )
    assert out["status"] == "converged"
    np.testing.assert_allclose(prob.x.to_numpy(), 0.0, atol=1e-12)
    assert out["skipped_pairs"] >= 1  # negative curvature: the pair rule fired


def test_interior_minimum_of_a_convex_exponential_energy():
    n = 8
    prob = _Separable(n, _e_exp, _g_exp)
    prob.lb.from_numpy(np.zeros(n))
    prob.x.from_numpy(np.full(n, 0.9))
    out = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, ub=1.0, residual_scale=20.0, kkt_tol=1e-10
    )
    assert out["status"] == "converged"
    np.testing.assert_allclose(prob.x.to_numpy(), np.log(4.0) / 5.0, atol=1e-8)
    assert out["iterations"] < 40


def test_fixed_components_never_move_and_history_reset_is_honoured():
    n = 8
    prob = _Separable(n, _e_exp, _g_exp)
    lb = np.zeros(n)
    lb[::2] = 1.0  # lb == ub: fixed at 1
    prob.lb.from_numpy(lb)
    prob.x.from_numpy(np.full(n, 0.5))
    out = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, ub=1.0, residual_scale=20.0, kkt_tol=1e-10
    )
    x = prob.x.to_numpy()
    assert out["status"] == "converged"
    np.testing.assert_array_equal(x[::2], 1.0)
    np.testing.assert_allclose(x[1::2], np.log(4.0) / 5.0, atol=1e-8)
    assert int(prob.solver.m_size[None]) > 0
    # a new solve with reset_history=True starts from an empty history
    prob.x.from_numpy(np.full(n, 0.5))
    prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, ub=1.0, residual_scale=20.0, kkt_tol=1e-10, max_iters=0
    )
    assert int(prob.solver.m_size[None]) == 0


def test_a_second_tolerance_on_the_two_norm_is_a_condition_of_success():
    """The start has a residual of 8e-5 in every entry: below the largest one allowed, but above the
    RMS allowed."""
    a, b, _ = _quadratic_problem()
    prob = _Quadratic(a, b, np.full(N, -10.0))
    A = prob.matrix(a)
    a0 = float(np.max(np.diag(A)))
    start = np.linalg.solve(A, b + 8e-5 * a0)
    options = {"ub": 10.0, "residual_scale": a0, "kkt_tol": 1e-4}

    def solve(**more):
        prob.x.from_numpy(start)
        return prob.solver.solve(prob.x, prob.g, prob.loss, prob.lb, **{**options, **more})

    assert solve()["iterations"] == 0
    l2_tol = 5e-5 * np.sqrt(N)
    refused = solve(kkt_l2_tol=l2_tol, max_iters=0)
    assert refused["status"] == "budget" and not refused["converged"]
    assert refused["kkt_over_a0"] == pytest.approx(8e-5, rel=1e-6)
    assert refused["kkt_l2_over_a0"] == pytest.approx(8e-5 * np.sqrt(N), rel=1e-6)
    solved = solve(kkt_l2_tol=l2_tol)
    assert solved["converged"] and solved["iterations"] > 0
    residual = (A @ prob.x.to_numpy() - b) / a0
    assert solved["kkt_l2_over_a0"] == pytest.approx(np.linalg.norm(residual), rel=1e-6)
    assert solved["kkt_l2_over_a0"] < l2_tol
    assert len(solved["kkt_l2_history"]) == len(solved["kkt_history"]) == solved["iterations"] + 1
    assert solve(kkt_l2_tol=1e-14, dtol=1.0)["status"] == "stalled"  # a small step is no success


def test_dtol_exit_is_reported_as_stalled_never_success():
    n = 8
    prob = _Separable(n, _e_exp, _g_exp)
    prob.lb.from_numpy(np.zeros(n))
    prob.x.from_numpy(np.full(n, 0.9))
    # a huge dtol makes every accepted step "too small": the honest status is
    # stalled, with converged False and the residual far from tol
    out = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, ub=1.0, residual_scale=20.0, kkt_tol=1e-12, dtol=10.0
    )
    assert out["status"] == "stalled" and out["converged"] is False
    assert out["kkt_over_a0"] >= 1e-12


def test_a_tolerance_below_the_energy_round_off_ends_in_stalled_not_success():
    a, b, lb = _quadratic_problem()
    prob = _Quadratic(a, b, lb)
    a0 = float(np.max(np.diag(prob.matrix(a))))
    prob.x.from_numpy(np.zeros(N))
    out = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, ub=1.0, residual_scale=a0, max_iters=500, kkt_tol=1e-13
    )
    assert out["status"] == "stalled" and out["converged"] is False
    assert out["kkt_over_a0"] < 1e-7  # it got as far as the energy can resolve


# ---------------------------------------------------------------------------
# non-finite gradients, tiny curvature pairs and stiff backtracking
# ---------------------------------------------------------------------------
@ti.data_oriented
class _NaNProblem:
    """Energy / gradient that are NaN everywhere; x sits AT the upper bound."""

    def __init__(self, n):
        from tisolvers.nonlinear import LBFGSBoxAdapter
        from tisolvers.utils.layout import Layout

        self.n = n
        self.solver = LBFGSBoxAdapter(Layout(ndim=1, dims=(n,), kind="scalar"))
        self.x = self.solver.build_field("x")
        self.g = self.solver.build_field("g")
        self.solver.place_fields(self.x, self.g)
        self.loss = ti.field(ti.f64, shape=())
        self.lb = ti.field(ti.f64, shape=n)
        self.solver.finalize()
        self.solver.set_objective(self.energy, self.grad)

    @ti.kernel
    def energy(self):
        self.loss[None] += ti.math.nan

    @ti.kernel
    def grad(self):
        for i in range(self.n):
            self.g[i] = ti.math.nan


def test_nan_gradient_at_the_bound_never_certifies():
    n = 8
    prob = _NaNProblem(n)
    prob.lb.from_numpy(np.zeros(n))
    prob.x.from_numpy(np.ones(n))
    out = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, ub=1.0, residual_scale=1.0, kkt_tol=1e-4
    )
    assert out["status"] == "nonfinite" and out["converged"] is False
    assert out["iterations"] == 0 and np.isnan(out["kkt_over_a0"])


@ti.func
def _e_scaled(d):  # 1/2 c (d - 0.3)^2 with c = 1e-10: valid pairs have s.y ~ 1e-14
    return 0.5e-10 * (d - 0.3) * (d - 0.3)


@ti.func
def _g_scaled(d):
    return 1e-10 * (d - 0.3)


def test_tiny_curvature_pairs_are_stored_by_the_relative_rule_not_an_absolute_floor():
    n = 8
    prob = _Separable(n, _e_scaled, _g_scaled)
    prob.lb.from_numpy(np.zeros(n))
    prob.x.from_numpy(np.full(n, 0.9))
    out = prob.solver.solve(
        prob.x,
        prob.g,
        prob.loss,
        prob.lb,
        ub=1.0,
        residual_scale=1e-10,
        max_iters=100,
        kkt_tol=1e-8,
    )
    assert out["status"] == "converged"
    np.testing.assert_allclose(prob.x.to_numpy(), 0.3, atol=1e-7)
    assert out["skipped_pairs"] == 0 and int(prob.solver.m_size[None]) >= 1
    assert out["iterations"] < 20


def test_stiff_quadratic_needs_more_than_twenty_initial_backtracks():
    # With H0=I, curvature 1e10 requires alpha < 2e-10. A 20-trial
    # backtracking budget cannot even reach the first descent step.
    a = np.full(N, 1e10)
    target = np.full(N, 0.2)
    b = a * target
    b[0] += target[0]
    b[-1] += target[-1]
    prob = _Quadratic(a, b, np.zeros(N))
    prob.solver.max_ls_evals = 20
    rejected = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, residual_scale=1e10, max_iters=100, kkt_tol=1e-7
    )
    assert rejected["status"] == "line_search_failed"
    assert rejected["last_line_search_failure"]["ls_evals"] == 20
    prob.x.fill(0.0)
    prob.solver.max_ls_evals = 60
    solved = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, residual_scale=1e10, max_iters=100, kkt_tol=1e-7
    )
    assert solved["converged"]
    np.testing.assert_allclose(prob.x.to_numpy(), target, atol=1e-7)


def _metal_available() -> bool:
    """True only when ``ti.init(arch=ti.metal)`` really selects Metal.

    Off macOS, Taichi does not raise for an unsupported arch: it warns and falls
    back to the CPU, so a bare try/except probe reports Metal on Linux x64.
    """
    try:
        gc.collect()
        ti.reset()
        ti.init(arch=ti.metal, default_fp=ti.f32)
        selected = ti.lang.impl.current_cfg().arch == ti.metal
    except Exception:
        selected = False
    gc.collect()
    ti.reset()
    return selected


# Applies to the Metal test only; a module-level ``pytestmark`` would also skip
# every CPU test above whenever Metal is absent.
requires_metal = pytest.mark.skipif(not _metal_available(), reason="Metal backend not available")


@pytest.fixture
def metal_init():
    """Function-scoped and requested explicitly: runs AFTER the conftest's autouse CPU
    init (the pattern of ``unit/gpu/test_solver_backend_smoke.py``)."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.metal, default_fp=ti.f32, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


@ti.data_oriented
class _Quadratic32:
    """``E = 1/2 x^T A x - b^T x`` with ``A = diag(a) + Laplacian`` (SPD), f32 fields."""

    def __init__(self, a, b, lb, history_backend="auto"):
        from tisolvers.nonlinear import LBFGSBoxAdapter
        from tisolvers.utils.layout import Layout

        self.solver = LBFGSBoxAdapter(
            Layout(ndim=1, dims=(N,), kind="scalar"),
            dtype=ti.f32,
            history_size=8,
            history_backend=history_backend,
        )
        self.x = self.solver.build_field("x")
        self.g = self.solver.build_field("g")
        self.solver.place_fields(self.x, self.g)
        self.loss = ti.field(self.solver._reduce_dtype, shape=())
        self.lb = ti.field(ti.f32, shape=N)
        self.a = ti.field(ti.f32, shape=N)
        self.b = ti.field(ti.f32, shape=N)
        self.solver.finalize()
        self.a.from_numpy(a.astype(np.float32))
        self.b.from_numpy(b.astype(np.float32))
        self.lb.from_numpy(lb.astype(np.float32))
        self.solver.set_objective(self.energy, self.grad)

    @ti.func
    def _Ax(self, i):
        v = self.a[i] * self.x[i] + 2.0 * self.x[i]
        if i > 0:
            v -= self.x[i - 1]
        if i < N - 1:
            v -= self.x[i + 1]
        return v

    @ti.kernel
    def energy(self):
        for i in range(N):
            self.loss[None] += 0.5 * self.x[i] * self._Ax(i) - self.b[i] * self.x[i]

    @ti.kernel
    def grad(self):
        for i in range(N):
            self.g[i] = self._Ax(i) - self.b[i]


@requires_metal
@pytest.mark.metal
def test_complete_metal_solve_with_populated_history_certifies_the_box_qp(metal_init):
    rng = np.random.default_rng(3)
    a = rng.uniform(0.5, 3.0, N)
    b = rng.uniform(-2.0, 2.0, N)
    lb = rng.uniform(-0.3, 0.3, N)
    prob = _Quadratic32(a, b, lb)
    assert ti.lang.impl.current_cfg().arch == ti.metal
    assert prob.solver._reduce_dtype == ti.f32 and prob.solver._box_out.dtype == ti.f32
    A = np.diag(a + 2.0) - np.eye(N, k=1) - np.eye(N, k=-1)
    a0 = float(np.max(np.diag(A)))
    prob.x.from_numpy(np.zeros(N, dtype=np.float32))
    # 5e-3 in a0 units: the f32 ENERGY (|E| ~ 24, round-off ~3e-6) cannot resolve the
    # Armijo decrease of a smaller residual — a tighter tolerance ends in the honest
    # ``stalled`` (never a false ``converged``), which the second solve below checks
    out = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, ub=1.0, residual_scale=a0, max_iters=500, kkt_tol=5e-3
    )
    assert out["status"] == "converged" and out["converged"], out
    # history populated (the f32 energy legitimately skips a few late, tiny-curvature pairs)
    assert int(prob.solver.m_size[None]) > 0
    assert out["skipped_pairs"] <= out["iterations"] // 2
    x = prob.x.to_numpy().astype(np.float64)
    g = A @ x - b
    nm = np.max(np.abs(x - np.clip(x - g / a0, lb, 1.0)))
    assert nm < 5e-3 and out["kkt_over_a0"] == pytest.approx(nm, abs=2e-6)
    assert np.all(x >= lb - 1e-6) and np.all(x <= 1.0 + 1e-6)
    # against SciPy's L-BFGS-B on the same box QP (f64): |x - x*| <~ r a0 / lambda_min
    scipy_opt = pytest.importorskip("scipy.optimize")
    ref = scipy_opt.minimize(
        lambda v: 0.5 * v @ A @ v - b @ v,
        np.zeros(N),
        jac=lambda v: A @ v - b,
        method="L-BFGS-B",
        bounds=list(zip(lb, np.ones(N), strict=True)),
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000},
    )
    assert ref.success
    np.testing.assert_allclose(x, ref.x, atol=5e-2)
    # below the f32 energy round-off the certificate is never faked: either the
    # NumPy natural map confirms the tolerance or the solve reports a non-success
    out2 = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, ub=1.0, residual_scale=a0, max_iters=500, kkt_tol=1e-6
    )
    x2 = prob.x.to_numpy().astype(np.float64)
    nm2 = np.max(np.abs(x2 - np.clip(x2 - (A @ x2 - b) / a0, lb, 1.0)))
    if out2["converged"]:
        assert nm2 < 1e-6 + 2e-6
    else:
        assert out2["status"] in ("stalled", "budget", "line_search_failed"), out2


def test_declared_reference_restart_resolves_large_constant_without_changing_gradient():
    centered = False
    calls = []

    def fun(x):
        calls.append(x.copy())
        return 0.5 * float(x @ x) + (0.0 if centered else 1e20), x.copy()

    def recenter():
        nonlocal centered
        centered = True

    def certify(x):
        passed = np.linalg.norm(x) < 1e-10
        return SimpleNamespace(
            passed=passed, status="accepted" if passed else "physical_gate_failed"
        )

    result, certificate, count = minimize_referenced_lbfgsb(
        fun,
        np.array([3.0]),
        bounds=[(None, None)],
        options={"maxfun": 30, "maxiter": 20, "gtol": 1e-12, "ftol": 0, "maxls": 20},
        certificate=certify,
        recenter=recenter,
    )
    assert certificate.passed
    assert count == 2
    assert result.reference_stages[0]["certificate_status"] == "physical_gate_failed"
    assert result.nfev == len(calls)
    assert abs(result.x[0]) < 1e-10


def test_callback_budget_includes_every_reference_and_reserved_certificate():
    calls = 0

    def fun(x):
        nonlocal calls
        calls += 1
        return float(np.exp(x[0])), np.exp(x)

    def certify(x):
        return SimpleNamespace(passed=False, status="physical_gate_failed")

    result, _, count = minimize_referenced_lbfgsb(
        fun,
        np.array([2.0]),
        bounds=[(-100.0, 100.0)],
        options={"maxfun": 4, "maxiter": 20, "gtol": 1e-20, "ftol": 0, "maxls": 20},
        certificate=certify,
        recenter=lambda: None,
        certificate_cost=2,
    )
    assert calls == result.nfev
    assert calls + 2 * count <= 6
    assert not result.success


class _Poisoned:
    """``E = sum (x - 0.2)^2`` on ``[0, 1]``, whose energy or gradient turns NaN once every
    component has moved below 0.99 (after the first accepted step from ``x = 1``)."""

    def __init__(self, n, *, nan_energy=False, nan_gradient=False):
        from tisolvers.nonlinear import LBFGSBoxAdapter
        from tisolvers.utils.layout import Layout

        self.solver = LBFGSBoxAdapter(Layout(ndim=1, dims=(n,), kind="scalar"))
        self.x = self.solver.build_field("x")
        self.g = self.solver.build_field("g")
        self.solver.place_fields(self.x, self.g)
        self.loss = ti.field(ti.f64, shape=())
        self.lb = ti.field(ti.f64, shape=n)
        self.solver.finalize()
        self.nan_energy, self.nan_gradient = nan_energy, nan_gradient

        def energy():
            x = self.x.to_numpy()
            moved = x.max() < 0.99
            self.loss[None] = float("nan") if self.nan_energy and moved else ((x - 0.2) ** 2).sum()

        def gradient():
            x = self.x.to_numpy()
            g = 2.0 * (x - 0.2)
            if self.nan_gradient and x.max() < 0.99:
                g[:] = np.nan
            self.g.from_numpy(g)

        self.solver.set_objective(energy, gradient)


def test_nan_gradient_after_the_last_iteration_is_nonfinite_not_budget():
    prob = _Poisoned(8, nan_gradient=True)
    prob.lb.from_numpy(np.zeros(8))
    prob.x.from_numpy(np.ones(8))
    out = prob.solver.solve(prob.x, prob.g, prob.loss, prob.lb, max_iters=1, kkt_tol=1e-8)
    assert out["iterations"] == 1
    assert out["status"] == "nonfinite" and not out["converged"]


def test_nan_trial_energy_is_nonfinite_when_asked():
    """``stop_on_nonfinite_trial``: a NaN energy at a trial point ends the solve ``nonfinite``
    instead of being backtracked through (the default)."""
    prob = _Poisoned(8, nan_energy=True)
    prob.lb.from_numpy(np.zeros(8))
    prob.x.from_numpy(np.ones(8))
    out = prob.solver.solve(
        prob.x, prob.g, prob.loss, prob.lb, max_iters=20, stop_on_nonfinite_trial=True
    )
    assert out["status"] == "nonfinite" and not out["converged"]
    assert out["iterations"] == 1


@pytest.mark.parametrize("bad", ["x", "lb", "ub"])
def test_nan_in_start_iterate_or_bounds_is_nonfinite_before_projection(bad):
    """The box projection must not erase a NaN in ``x``, ``lb`` or ``ub`` before finiteness
    is checked: ``min(1, NaN)`` evaluates to 1, which then looks like a converged bound."""
    prob = _Poisoned(4)
    start = np.array([0.1, np.nan if bad == "x" else 0.1, 0.2, 0.3])
    bounds = np.array([0.0, np.nan if bad == "lb" else 0.0, 0.0, 0.0])
    prob.x.from_numpy(start)
    prob.lb.from_numpy(bounds)
    ub = float("nan") if bad == "ub" else 1.0
    out = prob.solver.solve(prob.x, prob.g, prob.loss, prob.lb, ub=ub, max_iters=5, kkt_tol=1e-6)
    assert out["status"] == "nonfinite" and not out["converged"]
    assert out["iterations"] == 0 and out["energy_evals"] == 0
    np.testing.assert_array_equal(prob.x.to_numpy(), start)


def test_armijo_does_not_accept_a_zero_change_absorbed_by_a_large_f0():
    """With ``|c1 gTd|`` below half an ulp of ``f0``, ``f0 + c1 gTd == f0``; the test must be
    ``f_trial - f0 <= c1 gTd`` so a flat objective is not accepted as a decrease."""
    from tisolvers.nonlinear import LBFGSBoxAdapter
    from tisolvers.utils.layout import Layout

    solver = LBFGSBoxAdapter(Layout(ndim=1, dims=(1,), kind="scalar"))
    x = solver.build_field("x")
    g = solver.build_field("g")
    solver.place_fields(x, g)
    loss = ti.field(ti.f64, shape=())
    lb = ti.field(ti.f64, shape=1)
    solver.finalize()

    def energy():
        loss[None] = 1.0e15

    def gradient():
        g.from_numpy(np.array([-1.0e-2]))

    solver.set_objective(energy, gradient)
    x.from_numpy(np.array([0.0]))
    lb.from_numpy(np.array([0.0]))
    out = solver.solve(x, g, loss, lb, ub=1.0, residual_scale=1.0, max_iters=5, kkt_tol=1e-6)
    assert not out["converged"]
    assert out["status"] in ("stalled", "line_search_failed")
    assert float(x.to_numpy()[0]) == 0.0


@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_box_history_device_matches_host(dtype, taichi_suite_init):
    taichi_suite_init(default_fp=dtype)
    require_device_history()
    data = _quadratic_problem()
    problem_type = _Quadratic32 if dtype == ti.f32 else _Quadratic
    host, device = [problem_type(*data, backend) for backend in ("host", "device")]

    def solve(problem):
        return problem.solver.solve(
            problem.x,
            problem.g,
            problem.loss,
            problem.lb,
            ub=1.0,
            residual_scale=float(max(data[0]) + 2),
            kkt_tol=2e-5 if dtype == ti.f32 else 1e-7,
        )

    expected = solve(host)
    actual = solve(device)
    assert expected["iterations"] > 10
    assert abs(expected["iterations"] - actual["iterations"]) <= (3 if dtype == ti.f32 else 1)
    rtol, atol = (1e-4, 1e-5) if dtype == ti.f32 else (1e-10, 1e-12)
    assert actual["status"] == expected["status"]
    np.testing.assert_allclose(actual["kkt_over_a0"], expected["kkt_over_a0"], rtol=rtol, atol=atol)
    np.testing.assert_allclose(device.x.to_numpy(), host.x.to_numpy(), rtol=rtol, atol=atol)
    np.testing.assert_array_equal(host.solver.mask.to_numpy(), device.solver.mask.to_numpy())


@pytest.mark.parametrize("fast_math", [False, True])
def test_box_device_breakdowns_and_transfers(taichi_suite_init, fast_math):
    from tisolvers.utils.transfer_guard import TransferGuard

    taichi_suite_init(fast_math=fast_math)
    require_device_history()
    problem = _Separable(8, _e_scaled, _g_scaled)
    problem.x.fill(0.9)
    records = []
    with TransferGuard(on_record=records.append):
        result = problem.solver.solve(
            problem.x,
            problem.g,
            problem.loss,
            problem.lb,
            ub=1.0,
            residual_scale=1e-10,
            max_iters=100,
            kkt_tol=1e-8,
        )
    assert result["status"] == "converged" and result["skipped_pairs"] == 0
    assert problem.solver.m_size[None] > 0
    rows = [r for r in records if r["type"] == "iteration"]
    assert len(rows) == result["iterations"] > 1
    for row in rows:
        assert row["sections"]["history_update"]["kernel_arg_upload"]["count"] > 0
        assert row["kinds"]["to_numpy"]["count"] == 1
        if row["iteration"] > 1:
            assert row["sections"]["two_loop"]["kernel_arg_upload"]["count"] > 0
        for name in ("two_loop", "history_update"):
            assert all(
                row["sections"][name][kind]["count"] == 0
                for kind in ("scalar_read", "indexed_read", "to_numpy", "kernel_return")
            )
    for energy, gradient, status in [(True, False, "nonfinite"), (False, True, "nonfinite")]:
        poisoned = _Poisoned(8, nan_energy=energy, nan_gradient=gradient)
        poisoned.x.fill(1)
        result = poisoned.solver.solve(
            poisoned.x,
            poisoned.g,
            poisoned.loss,
            poisoned.lb,
            max_iters=1,
            stop_on_nonfinite_trial=True,
        )
        assert result["status"] == status
        assert result["skipped_pairs"] == int(gradient)
        assert poisoned.solver.m_size[None] == 0

    problem.solver.max_ls_evals = 0
    problem.x.fill(0.5)
    for value, expected_sd in [(0.0, True), (1.0, False)]:
        problem.solver.reset()
        problem.g.fill(value)
        failed = problem.solver._box_step(problem.lb, 1.0, 0.0, 1.0)
        assert not failed["accepted"] and failed["used_steepest_descent"] == expected_sd


def test_box_natural_map_detects_overflow_of_the_poison_sum():
    problem = _Separable(8, _e_exp, _g_exp)
    problem.g.fill(1e308)
    assert np.isnan(problem.solver.natural_map_residual(problem.x, problem.g, problem.lb, 1.0))


def test_device_natural_map_hook_observes_accepted_iterates(monkeypatch):
    require_device_history()
    problem = _Quadratic(*_quadratic_problem(), history_backend="device")
    natural_map = problem.solver._natural_map
    observed = []

    def record(x, g, lb, inv_a0, out):
        natural_map(x, g, lb, inv_a0, out)
        observed.append(float(out[0]))

    monkeypatch.setattr(problem.solver, "_natural_map", record)
    result = problem.solver.solve(problem.x, problem.g, problem.loss, problem.lb, max_iters=3)
    assert len(observed) == result["iterations"] + 1 == 4
    np.testing.assert_allclose(observed, result["kkt_history"], rtol=1e-12, atol=0)
