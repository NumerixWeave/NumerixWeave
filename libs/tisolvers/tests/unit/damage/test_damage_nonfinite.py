"""Non-finite input and non-finite values during the solve in the constrained damage solvers.

The box projection ``max(lb, min(ub, x))`` returns the finite operand when the other is NaN,
so a NaN in the start, a bound or the load would be replaced by a feasible value and the
solve certified. FISTA, PDAS-CG, PDAS-VI and the hybrid report ``nonfinite`` instead
(``stop_reason`` / ``status``), leave the iterate as given on bad input, and end a solve
whose operator turns non-finite with the same report.

Probe problem: ``A = I``, ``b = 0.5``, ``0 <= d <= 1``; the solution is 0.5 everywhere.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.damage import (
    DamageLayout,
    FISTASolver,
    HybridDamageSolver,
    PDASCGSolver,
    PDASVISolver,
)
from tisolvers.damage.pdas_vi import _projected_gradient
from tisolvers.utils.reductions import nonzero_as

N = 8
BAD = 3
START = 0.1
RHS = 0.5


@ti.data_oriented
class _Operator:
    """``y = x``; after ``clean_calls`` applications ``y[BAD]`` is set to ``value``."""

    def __init__(self, clean_calls=None, value=float("nan")):
        self.clean_calls = clean_calls
        self.value = value
        self.calls = 0

    @ti.kernel
    def _apply(self, y: ti.template(), x: ti.template(), poison: ti.i32, value: ti.f64):
        for i in range(N):
            y[i] = x[i]
        if poison != 0:
            y[BAD] = value

    def __call__(self, y, x):
        self.calls += 1
        poison = self.clean_calls is not None and self.calls > self.clean_calls
        self._apply(y, x, 1 if poison else 0, self.value)


def _fields(bad=None, value=float("nan")):
    d, lb, rhs, ub = [ti.field(ti.f64, shape=N) for _ in range(4)]
    start, lower, load, upper = (np.full(N, v) for v in (START, 0.0, RHS, 1.0))
    arrays = {"x": start, "lb": lower, "rhs": load, "ub_field": upper}
    if bad in arrays:
        arrays[bad][BAD] = value
    d.from_numpy(start)
    lb.from_numpy(lower)
    rhs.from_numpy(load)
    ub.from_numpy(upper)
    return d, lb, rhs, ub, start


def _solver(cls, operator, rhs, name):
    layout = DamageLayout(ndim=1, dims=(N,), kind="scalar")
    kwargs = {} if cls is PDASVISolver else {"name": name}
    solver = cls(layout, dtype=ti.f64, **kwargs)
    if hasattr(solver, "finalize"):
        solver.finalize()
    solver.set_operator(operator)
    solver.set_rhs(rhs)
    return solver


def _assert_nonfinite(result, key="stop_reason"):
    assert result[key] == "nonfinite", result
    assert result.get("converged", False) is False


VALUES = [float("nan"), float("inf"), -float("inf")]
VALUE_IDS = ["nan", "inf", "-inf"]


# --------------------------------------------------------------------------
# FISTA
# --------------------------------------------------------------------------


def test_probe_problem_converges_to_one_half():
    d, lb, rhs, _, _ = _fields()
    solver = _solver(FISTASolver, _Operator(), rhs, "fista_probe")
    result = solver.solve(d, lb, max_iter=50, verbose=0)
    assert result["converged"]
    np.testing.assert_allclose(d.to_numpy(), RHS, atol=1e-6)


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
@pytest.mark.parametrize("bad", ["x", "lb", "ub", "ub_field", "rhs"])
@pytest.mark.parametrize("lipschitz", [None, 1.0], ids=["estimated", "given"])
def test_fista_nonfinite_input_is_reported_and_x_is_left_as_given(bad, value, lipschitz):
    d, lb, rhs, ub, start = _fields(bad, value)
    operator = _Operator()
    solver = _solver(FISTASolver, operator, rhs, f"fista_in_{bad}")
    kwargs = {"ub_field": ub} if bad == "ub_field" else {}
    if bad == "ub":
        kwargs["ub_scalar"] = value
    result = solver.solve(d, lb, lipschitz=lipschitz, max_iter=50, verbose=0, **kwargs)
    _assert_nonfinite(result)
    assert result["iterations"] == 0
    assert operator.calls == 0
    np.testing.assert_array_equal(d.to_numpy(), start)


@pytest.mark.parametrize("lipschitz", [float("nan"), float("inf")], ids=VALUE_IDS[:2])
def test_fista_nonfinite_lipschitz_is_reported(lipschitz):
    d, lb, rhs, _, start = _fields()
    solver = _solver(FISTASolver, _Operator(), rhs, "fista_lip")
    result = solver.solve(d, lb, lipschitz=lipschitz, max_iter=50, verbose=0)
    _assert_nonfinite(result)
    np.testing.assert_array_equal(d.to_numpy(), start)


def test_fista_operator_nonfinite_from_the_start_fails_the_estimate():
    d, lb, rhs, _, start = _fields()
    solver = _solver(FISTASolver, _Operator(clean_calls=0), rhs, "fista_est_nan")
    result = solver.solve(d, lb, lipschitz=None, max_iter=50, verbose=0)
    _assert_nonfinite(result)
    assert result["iterations"] == 0
    np.testing.assert_array_equal(d.to_numpy(), start)


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"max_iter": 5},
        {"atol_state": 1e-8, "dtol": 1e-12},
        {"stop_units": "gradient", "certificate_scale": 1.0, "certificate_tol": 1e-8},
        {"diagonal_majorizer": True, "stop_units": "gradient"},
    ],
    ids=["default", "iteration_cap", "state_dtol", "certificate", "metric"],
)
def test_fista_operator_turning_nonfinite_mid_solve_is_a_nonfinite_failure(value, options):
    d, lb, rhs, _, _ = _fields()
    solver = _solver(FISTASolver, _Operator(clean_calls=1, value=value), rhs, "fista_mid")
    kwargs = {"max_iter": 50, "check_interval": 2, **options}
    if kwargs.get("diagonal_majorizer"):
        metric = ti.field(ti.f64, shape=N)
        metric.fill(1.0)
        kwargs["diagonal_majorizer"] = metric
    result = solver.solve(d, lb, lipschitz=1.0, verbose=0, **kwargs)
    _assert_nonfinite(result)


# --------------------------------------------------------------------------
# PDAS-CG, PDAS-VI, hybrid
# --------------------------------------------------------------------------


def _solve_pdas_cg(solver, d, lb, ub_scalar=1.0):
    return solver.solve(d, lb, ub_scalar=ub_scalar, verbose=0)


def _solve_pdas_vi(solver, d, lb, ub_scalar=1.0):
    return solver.solve(d, lb, ub_scalar=ub_scalar, verbose=0)


def _solve_hybrid(solver, d, lb, ub_scalar=1.0):
    return solver.solve(d, lb, ub_scalar=ub_scalar, fista_iters=5, verbose=0)


SIBLINGS = [
    (PDASCGSolver, _solve_pdas_cg, "stop_reason"),
    (PDASVISolver, _solve_pdas_vi, "status"),
    (HybridDamageSolver, _solve_hybrid, "stop_reason"),
]
SIBLING_IDS = ["pdas_cg", "pdas_vi", "hybrid"]


@pytest.mark.parametrize(("cls", "run", "key"), SIBLINGS, ids=SIBLING_IDS)
def test_sibling_probe_problem_converges_to_one_half(cls, run, key):
    d, lb, rhs, _, _ = _fields()
    solver = _solver(cls, _Operator(), rhs, f"{cls.__name__}_probe")
    result = run(solver, d, lb)
    assert result.get("converged", result.get("status") == "converged")
    np.testing.assert_allclose(d.to_numpy(), RHS, atol=1e-6)


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
@pytest.mark.parametrize("bad", ["x", "lb", "ub", "rhs"])
@pytest.mark.parametrize(("cls", "run", "key"), SIBLINGS, ids=SIBLING_IDS)
def test_sibling_nonfinite_input_is_reported_and_x_is_left_as_given(cls, run, key, bad, value):
    d, lb, rhs, _, start = _fields(bad, value)
    operator = _Operator()
    solver = _solver(cls, operator, rhs, f"{cls.__name__}_in_{bad}")
    result = run(solver, d, lb, ub_scalar=value if bad == "ub" else 1.0)
    _assert_nonfinite(result, key)
    assert operator.calls == 0
    np.testing.assert_array_equal(d.to_numpy(), start)


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
@pytest.mark.parametrize(("cls", "run", "key"), SIBLINGS, ids=SIBLING_IDS)
def test_sibling_operator_turning_nonfinite_mid_solve_is_a_nonfinite_failure(cls, run, key, value):
    d, lb, rhs, _, _ = _fields()
    solver = _solver(cls, _Operator(clean_calls=2, value=value), rhs, f"{cls.__name__}_mid")
    result = run(solver, d, lb)
    _assert_nonfinite(result, key)


# --------------------------------------------------------------------------
# A non-finite gradient where the start is otherwise the solution
# --------------------------------------------------------------------------

VDIM = 2


@ti.kernel
def _identity(y: ti.template(), x: ti.template()):
    for i in x:
        y[i] = x[i]


def _layout(kind):
    return DamageLayout(ndim=1, dims=(N,), kind=kind, vec_dim=VDIM if kind == "vector" else 1)


def _constant_field(kind, level):
    vector = kind == "vector"
    f = ti.Vector.field(VDIM, ti.f64, shape=N) if vector else ti.field(ti.f64, shape=N)
    f.from_numpy(np.full((N, VDIM) if vector else (N,), level))
    return f


def _put(f, kind, value):
    """``value`` at one node; one component of it for a vector field, the other is zero."""
    f[BAD] = ti.Vector([0.0, value]) if kind == "vector" else value


def _run_at_solution(cls, kind, reduction, atol_state, level, poisoned_calls, value):
    """``A = I``, ``b = d = level``: the gradient is zero except where the operator is poisoned."""
    calls = 0

    def apply_A(y, x):
        nonlocal calls
        calls += 1
        _identity(y, x)
        if poisoned_calls(calls):
            _put(y, kind, value)

    d, lb, rhs = (_constant_field(kind, v) for v in (level, 0.0, level))
    solver = cls(_layout(kind), dtype=ti.f64, reduction_mode=reduction)
    solver.finalize()
    solver.set_operator(apply_A)
    solver.set_rhs(rhs)
    return solver.solve(d, lb, ub_scalar=1.0, atol_state=atol_state, verbose=0)


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
@pytest.mark.parametrize("level", [0.0, 0.5, 1.0], ids=["lower", "free", "upper"])
@pytest.mark.parametrize("atol_state", [None, 1e-8], ids=["l2_stop", "state_stop"])
@pytest.mark.parametrize("reduction", ["kahan", "pairwise"])
@pytest.mark.parametrize("kind", ["scalar", "vector"])
@pytest.mark.parametrize(
    ("cls", "key"),
    [(PDASVISolver, "status"), (PDASCGSolver, "stop_reason")],
    ids=["pdas_vi", "pdas_cg"],
)
def test_active_set_solvers_refuse_a_nonfinite_gradient_at_the_solution(
    cls, key, kind, reduction, atol_state, level, value
):
    """At a bound ``min(NaN, 0)`` is 0 and an infinite gradient can point outward, so neither
    shows in a projected norm or in a residual over the free set."""
    clean = _run_at_solution(cls, kind, reduction, atol_state, level, lambda n: False, value)
    assert clean[key] == "converged"
    bad = _run_at_solution(cls, kind, reduction, atol_state, level, lambda n: True, value)
    _assert_nonfinite(bad, key)


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
@pytest.mark.parametrize("kind", ["scalar", "vector"])
def test_pdas_cg_refuses_a_nonfinite_gradient_of_its_last_iterate(kind, value):
    """The state-aware stop applies ``A`` once more after the masked CG.

    Here the solve applies it once for the operator scale and then three times per outer
    iteration (gradient, CG start, stop test). The first iteration converges, so call 4 is the
    gradient that the stop is decided on.
    """
    bad = _run_at_solution(PDASCGSolver, kind, "kahan", 1e-8, 0.0, lambda n: n == 4, value)
    assert bad["iterations"] == 1
    _assert_nonfinite(bad)


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
@pytest.mark.parametrize("atol_state", [None, 1e-8], ids=["l2_stop", "state_stop"])
@pytest.mark.parametrize("kind", ["scalar", "vector"])
def test_pdas_cg_does_not_converge_with_a_nonfinite_final_residual(kind, atol_state, value):
    """The last application of ``A`` is for the reported residual, after the stop."""
    calls = []  # ``append`` returns None: nothing is poisoned
    clean = _run_at_solution(PDASCGSolver, kind, "kahan", atol_state, 0.5, calls.append, value)
    assert clean["converged"]
    last = calls[-1]
    bad = _run_at_solution(PDASCGSolver, kind, "kahan", atol_state, 0.5, lambda n: n == last, value)
    assert not np.isfinite(bad["residual_norm"])
    _assert_nonfinite(bad)


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
@pytest.mark.parametrize("reduction", ["kahan", "pairwise"])
@pytest.mark.parametrize("kind", ["scalar", "vector"])
def test_a_nonfinite_entry_counts_as_one_moving_entry(kind, reduction, value):
    """The counts stay whole numbers, and the norms next to them are not finite."""
    d, lb, g = (_constant_field(kind, v) for v in (0.5, 0.0, 0.0))
    fista = FISTASolver(_layout(kind), dtype=ti.f64, reduction_mode=reduction, name="counts")
    pdas = PDASVISolver(_layout(kind), dtype=ti.f64, reduction_mode=reduction)
    fista.finalize()
    pdas.finalize()

    _put(g, kind, value)
    l2, moving, _ = pdas._projected_gradient_stats(d, g, lb, 1.0, 1e-8)
    assert moving == 1 and not np.isfinite(l2)

    # The other component of a vector node is zero in ``g`` and on its bound in ``d``.
    g.fill(0.0)
    _put(d, kind, value)
    l2, moving, _ = fista.projected_grad_stats(d, g, lb, 1.0)
    assert moving == 1 and not np.isfinite(l2)
    kkt = fista.kkt_diagnostics(d, g, lb, 1.0)
    assert kkt["n_moving"] == 1
    assert not np.isfinite(kkt["projected_residual_l2"])
    assert not np.isfinite(kkt["projected_residual_rms"])


def test_the_state_aware_residual_of_a_nan_norm_is_nan():
    """With no moving entry the residual is 0, unless a norm says the state is not a number."""
    f = FISTASolver.state_aware_residual
    assert f(0.0, 0, 0.0) == 0.0
    for l2, count, inf_norm in ((np.nan, 0, 0.0), (np.nan, 1, 0.0), (0.0, 0, np.nan)):
        assert np.isnan(f(l2, count, inf_norm))
    assert FISTASolver._as_count(np.nan) == -1
    assert FISTASolver._as_count(3.0) == 3


@ti.kernel
def _count_nonzero(x: ti.template()) -> ti.i32:
    n = 0
    for i in x:
        if nonzero_as(x[i], x.dtype):
            n += 1
    return n


@pytest.mark.parametrize("dtype", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_nonzero_as_reads_the_bits(dtype):
    x = ti.field(dtype, shape=8)
    x.from_numpy(
        np.array(
            [0.0, -0.0, 1.0, -1e-30, 1e30, np.nan, np.inf, -np.inf],
            np.float64 if dtype == ti.f64 else np.float32,
        )
    )
    assert _count_nonzero(x) == 6


@ti.kernel
def _count_changed(d: ti.template(), g: ti.template(), lb: ti.template(), ub: ti.f32) -> ti.i32:
    """Entries whose projected gradient differs in any bit from the plain clip."""
    n = 0
    eps_x = ti.cast(1e-8, ti.f32)
    for i in d:
        want = g[i]
        if d[i] <= lb[i] + eps_x:
            want = ti.min(g[i], 0.0)
        if d[i] >= ub - eps_x:
            want = ti.max(g[i], 0.0)
        got = _projected_gradient(d[i], g[i], lb[i], ub, eps_x, ti.f64)
        if ti.bit_cast(got, ti.i64) != ti.bit_cast(want, ti.i64):
            n += 1
    return n


def test_pdas_vi_projected_gradient_of_finite_values_is_unchanged():
    rng = np.random.default_rng(20261223)
    n = 3000
    d, g, lb = (ti.field(ti.f64, shape=n) for _ in range(3))
    state = rng.uniform(0.0, 1.0, n)
    state[: n // 3] = 0.0
    state[n // 3 : 2 * n // 3] = 1.0
    gradient = rng.normal(size=n)
    gradient[::50] *= 1e300  # large and finite
    d.from_numpy(state)
    g.from_numpy(gradient)
    assert _count_changed(d, g, lb, 1.0) == 0
