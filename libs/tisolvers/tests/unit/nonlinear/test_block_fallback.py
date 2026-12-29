"""The staggered fallback of the block Newton solver on systems with a known solution.

At every point two scalars ``a`` and ``b`` satisfy ``a = phi(b)`` and ``b = a``. One staggered
pass is the fixed-point step ``b <- phi(b)``. The coupled Newton method sees the scalar equation
``b - phi(b) = 0``.

The fold: ``phi(b) = b + (eps + b^2)(1 - b)``. The only solution is ``a = b = 1``. Near ``b = 0``
the residual ``(eps + b^2)(1 - b)`` has a minimum of about ``eps`` that is not a solution. Newton
with a decreasing residual ends there when it starts on the left. The fixed-point step is
positive all the way, so the passes go through the gap to 1.

The matrices of single fields (``field_solver``) are compared with the full matrix on the fold and
on ``Coupled``, whose fields have dense, unsymmetric matrices of different sizes.
"""

import math
import subprocess
import sys

import numpy as np
import pytest
import taichi as ti

import tisolvers.linear.sparse_direct as sd
from tisolvers import _nw_engine
from tisolvers.linear import (
    GMRESSolver,
    LayoutSpec,
    NpCSR,
    SparseDirectSolver,
    TaichiLUBackend,
)
from tisolvers.nonlinear import (
    BlockFallback,
    BlockField,
    BlockLayout,
    BlockNewtonSettings,
    BlockOperator,
    BlockVector,
    BoundedBlockNewton,
)

POINTS = 3
NODES = 6
GAP = 0.01
#: With this gap the coupled matrix is exactly singular at ``b = 0.25``.
SINGULAR_GAP = 0.3125
STAGGERED = BlockFallback(kind="staggered")


def fold(b, gap=GAP):
    return b + (gap + b * b) * (1.0 - b)


def fold_slope(b, gap=GAP):
    return 1.0 + 2.0 * b * (1.0 - b) - (gap + b * b)


def _csr(dense, stored):
    """The entries of ``dense`` where ``stored`` holds, zeros included."""
    rows, cols = np.nonzero(stored)
    indptr = np.concatenate(([0], np.cumsum(stored.sum(axis=1))))
    return NpCSR((dense[rows, cols], cols, indptr), shape=dense.shape)


class TwoFields:
    """``R_a = a - phi(b)``, ``R_b = b - a``; ``R_a`` is NaN where ``hole`` holds for ``b``."""

    def __init__(self, phi=fold, slope=fold_slope, hole=None, interleaved=False):
        self.phi, self.slope, self.hole = phi, slope, hole
        fields = [BlockField("a", (POINTS,)), BlockField("b", (POINTS,))]
        self.layout = BlockLayout(fields, interleaved=interleaved)
        self.stored = np.ones((2 * POINTS, 2 * POINTS), dtype=bool)
        self.at = np.zeros(POINTS)
        self.operator = BlockOperator(
            self.layout,
            residual=self.residual,
            blocks={
                ("a", "a"): lambda y, v: y.copy_from(v),
                ("a", "b"): lambda y, v: y.from_numpy(-self.slope(self.at) * v.to_numpy()),
                ("b", "a"): lambda y, v: y.from_numpy(-v.to_numpy()),
                ("b", "b"): lambda y, v: y.copy_from(v),
            },
            linearize=self.linearize,
            csr=self.csr,
        )

    def residual(self, R, x):
        a, b = x["a"].to_numpy(), x["b"].to_numpy()
        first = a - self.phi(b)
        if self.hole is not None:
            first = np.where(self.hole(b), np.nan, first)
        R["a"].from_numpy(first)
        R["b"].from_numpy(b - a)

    def linearize(self, x):
        self.at = x["b"].to_numpy()

    def dense(self):
        a, b = (self.layout.dofs(name).ravel() for name in ("a", "b"))
        dense = np.eye(2 * POINTS)
        dense[a, b] = -self.slope(self.at)
        dense[b, a] = -1.0
        return dense

    def csr(self):
        return _csr(self.dense(), self.stored)


class Coupled:
    """``A x + x^3 / 2 = load`` for ``a`` with two components per point and a scalar ``b``.

    ``A`` is diagonally dominant and unsymmetric, so there is one solution, also with bounds. With
    ``0.1 <= b <= 0.4`` two values of ``b`` end at each bound. The matrix is NaN while
    ``fail_next`` is set, for one assembly, so the first coupled solve fails.
    """

    def __init__(self, interleaved):
        fields = [BlockField("a", (NODES,), 2), BlockField("b", (NODES,))]
        self.layout = BlockLayout(fields, interleaved=interleaved)
        n = self.layout.size
        rng = np.random.default_rng(7)
        natural = 0.08 * rng.normal(size=(n, n))
        natural[np.abs(natural) < 0.02] = 0.0
        natural += 4.0 * np.eye(n)
        load = rng.normal(size=n)
        load[2 * NODES :] = [-3.0, -1.0, 1.0, 1.1, 4.0, 5.0]
        # The same problem in both orders: number the fields one after the other first.
        order = np.concatenate([self.dofs(name) for name in self.layout.names])
        self.A, self.load = np.zeros((n, n)), np.zeros(n)
        self.A[np.ix_(order, order)] = natural
        self.load[order] = load
        self.stored = np.ones((n, n), dtype=bool)
        self.J, self.fail_next = None, True
        names = self.layout.names
        self.operator = BlockOperator(
            self.layout,
            residual=self.residual,
            blocks={(r, c): self._block(r, c) for r in names for c in names},
            linearize=self.linearize,
            csr=self.csr,
        )

    def dofs(self, name):
        return self.layout.dofs(name).ravel()

    def flat(self, x):
        out = np.zeros(self.layout.size)
        for name in self.layout.names:
            out[self.dofs(name)] = x[name].to_numpy().ravel()
        return out

    def residual(self, R, x):
        values = self.flat(x)
        out = self.A @ values + 0.5 * values**3 - self.load
        for name in self.layout.names:
            R[name].from_numpy(out[self.dofs(name)].reshape(R[name].to_numpy().shape))

    def linearize(self, x):
        self.J = self.A + np.diag(1.5 * self.flat(x) ** 2)
        if self.fail_next:
            self.J, self.fail_next = self.J * np.nan, False

    def _block(self, row, column):
        def apply(y, v):
            block = self.J[np.ix_(self.dofs(row), self.dofs(column))]
            y.from_numpy((block @ v.to_numpy().ravel()).reshape(y.to_numpy().shape))

        return apply

    def dense(self):
        return self.J

    def csr(self):
        return _csr(self.dense(), self.stored)


class _DeviceLU(TaichiLUBackend):
    """The CPU factorisation behind the interface for device values."""

    accepts_device_values = True

    def analyze_device(self, n, indptr, indices, values):
        rows = np.repeat(np.arange(n), np.diff(indptr))
        self.analyze(n, rows, indices, values.to_numpy())
        self.bound = values

    def factorize_device(self):
        return self.factorize(self.bound.to_numpy())


class _DeviceSource:
    """The matrix of ``system`` in a Taichi array. ``copies`` counts its copies to the host."""

    def __init__(self, system):
        self.system, self.copies, self.pattern_revision = system, 0, -1
        self.shape = system.stored.shape
        self.set_pattern(system.stored)
        system.operator.csr_provider = None
        system.operator.device_source = self

    def set_pattern(self, stored):
        self.system.stored = stored
        pattern = _csr(np.ones(self.shape), stored)
        self.indptr, self.indices = pattern.indptr, pattern.indices
        self.values = values = ti.ndarray(ti.f64, shape=self.indices.size)
        to_numpy = values.to_numpy

        def counted():
            self.copies += 1
            return to_numpy()

        values.to_numpy = counted
        self.pattern_revision += 1

    def refresh(self):
        self.values.from_numpy(self.system.csr().data)


def _direct(layout, stand_in=False):
    return SparseDirectSolver(layout, ti.f64, backend=_DeviceLU(ti.f64) if stand_in else "auto")


def _maker(made, stand_in=False):
    """A ``field_solver`` that keeps the solvers it gives in ``made``."""

    def field_solver(name, layout):
        assert name not in made
        made[name] = _direct(layout, stand_in)
        return made[name]

    return field_solver


def _newton(
    system, fallback=STAGGERED, kind="direct", field_solver=None, scales=None, stand_in=False,
    **settings,
):  # fmt: skip
    layout = system.layout.flat_layout()
    if kind == "direct":
        linear = _direct(layout, stand_in)
    else:
        linear = GMRESSolver(layout, dtype=ti.f64, restart=2 * POINTS)
    options = {
        "rtol": {"a": 1e-11, "b": 1e-11},
        "atol": {"a": 1e-11, "b": 1e-11},
        "linear_rtol": 1e-11,
        "max_iters": 50,
        "max_failed_searches": 1,
    }
    return BoundedBlockNewton(
        system.operator,
        linear,
        scales=scales,
        settings=BlockNewtonSettings(**{**options, **settings}),
        fallback=fallback,
        field_solver=field_solver,
    )


def _start(system, value):
    x = BlockVector(system.layout)
    x.fill(value)
    return x


def _values(x):
    return x["a"].to_numpy(), x["b"].to_numpy()


@pytest.mark.parametrize("kind", ["direct", "gmres"])
def test_the_passes_go_through_a_fold_where_newton_stops(kind):
    system = TwoFields()
    x = _start(system, -0.5)
    alone = _newton(system, fallback=None, kind=kind).solve(x)
    assert alone.status == "line_search" and alone.fallback is None
    assert np.abs(_values(x)[1]).max() < 0.1  # in the gap

    x = _start(system, -0.5)
    result = _newton(system, kind=kind).solve(x)
    assert result.converged, result.status
    for values in _values(x):
        np.testing.assert_allclose(values, 1.0, rtol=0, atol=1e-10)

    report = result.fallback
    assert (report.trigger, report.reason) == ("line_search", "converged")
    assert 10 < report.passes < 100
    assert set(report.iterations) == {"a", "b"}
    assert report.failed_field is None
    assert report.linear_solves == result.linear_solves - alone.linear_solves
    assert report.factorisations == (report.linear_solves if kind == "direct" else 0)
    assert result.linear_solves == result.iterations + sum(report.iterations.values())
    # The failed solve keeps its history; the entries of the fallback say what they are.
    first = [entry for entry in result.history if "phase" not in entry]
    assert len(first) == len(alone.history)
    passes = [entry for entry in result.history if entry.get("phase") == "pass"]
    assert max(entry["pass"] for entry in passes) == report.passes
    assert {entry.get("field") for entry in passes} == {"a", "b", None}


def test_the_coupled_tolerances_decide():
    """The accepted state meets them, however loose the test for settled passes is."""
    system = TwoFields()
    x = _start(system, -0.5)
    loose = BlockFallback(kind="staggered", tol=0.05, resume=0.9)
    result = _newton(system, fallback=loose).solve(x)
    assert result.converged, result.status
    assert result.fallback.resumes > 1  # tried in the gap, refused, and tried again later
    for name, norm in result.residual_norms.items():
        assert norm <= result.tolerances[name]
    np.testing.assert_allclose(_values(x)[1], 1.0, rtol=0, atol=1e-10)


def test_max_iters_starts_the_fallback():
    system = TwoFields()
    x = _start(system, -0.5)
    result = _newton(system, max_iters=2).solve(x)
    assert result.converged, result.status
    assert result.fallback.trigger == "max_iters"
    np.testing.assert_allclose(_values(x)[1], 1.0, rtol=0, atol=1e-10)


def test_a_singular_matrix_starts_the_fallback():
    system = TwoFields(lambda b: fold(b, SINGULAR_GAP), lambda b: fold_slope(b, SINGULAR_GAP))
    x = _start(system, 0.25)
    assert _newton(system, fallback=None).solve(x).status == "linear_solve"
    result = _newton(system).solve(x)
    assert result.converged, result.status
    assert result.fallback.trigger == "linear_solve"
    np.testing.assert_allclose(_values(x)[1], 1.0, rtol=0, atol=1e-10)


def test_a_failed_first_step_still_moves_the_prescribed_values():
    system = TwoFields(lambda b: fold(b, SINGULAR_GAP), lambda b: fold_slope(b, SINGULAR_GAP))
    x = _start(system, 0.25)
    newton = _newton(system)
    newton.set_fixed("b", np.array([1, 0, 0]), np.array([0.3, 0.0, 0.0]))
    result = newton.solve(x)
    assert result.converged, result.status
    assert result.fallback.trigger == "linear_solve"
    a, b = _values(x)
    assert b[0] == 0.3
    np.testing.assert_allclose(a[0], fold(0.3, SINGULAR_GAP), rtol=0, atol=1e-10)
    np.testing.assert_allclose(b[1:], 1.0, rtol=0, atol=1e-10)


def test_a_nonfinite_line_search_starts_the_fallback():
    """The coupled step from -0.5 ends at -0.28; a pass jumps from -0.5 to -0.11."""
    system = TwoFields(hole=lambda b: (b > -0.5) & (b < -0.2))
    x = _start(system, -0.5)
    result = _newton(system).solve(x)
    assert result.converged, result.status
    assert result.fallback.trigger == "nonfinite"
    np.testing.assert_allclose(_values(x)[1], 1.0, rtol=0, atol=1e-10)


def test_a_failed_field_ends_the_fallback_with_its_name():
    system = TwoFields(hole=lambda b: (b > -0.2) & (b < 2.0))
    x = _start(system, -0.5)
    result = _newton(system).solve(x)
    assert result.status == "fallback_failed" and not result.converged
    report = result.fallback
    assert (report.reason, report.failed_field) == ("field_failed", "b")
    assert report.field_status in ("nonfinite", "line_search")
    assert "'b'" in report.describe()
    assert np.isfinite(_values(x)).all()


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("call", [40, 41, 42])
def test_a_solve_after_an_exception_in_a_pass_equals_that_of_a_fresh_solver(call, single):
    system = TwoFields()
    newton = _newton(system, field_solver=_maker({}) if single else None)
    evaluate, calls = system.operator.residual, []

    def failing(R, x):
        calls.append(1)
        if len(calls) == call:
            raise FloatingPointError("broken law")
        evaluate(R, x)

    system.operator.residual = failing
    with pytest.raises(FloatingPointError, match="broken law"):
        newton.solve(_start(system, -0.5))
    x, y = _start(system, -0.5), _start(system, -0.5)
    after, fresh = newton.solve(x), _newton(TwoFields()).solve(y)
    assert after.converged and fresh.converged
    assert after.linear_solves == fresh.linear_solves
    assert after.fallback.iterations == fresh.fallback.iterations
    np.testing.assert_allclose(_values(x), _values(y), rtol=0, atol=1e-13)


def test_passes_that_repeat_a_state_stop():
    """``b <- 1 / b`` goes back and forth between 3 and 1/3."""
    system = TwoFields(lambda b: 1.0 / b, lambda b: -1.0 / b**2)
    x = _start(system, 3.0)
    result = _newton(system, max_iters=1).solve(x)
    assert result.status == "fallback_failed"
    report = result.fallback
    assert (report.trigger, report.reason, report.passes) == ("max_iters", "no_progress", 2)
    np.testing.assert_allclose(_values(x), 3.0, rtol=1e-12)


def test_the_number_of_passes_is_bounded():
    system = TwoFields()
    x = _start(system, -0.5)
    result = _newton(system, fallback=BlockFallback(kind="staggered", max_passes=3)).solve(x)
    assert result.status == "fallback_failed"
    assert (result.fallback.reason, result.fallback.passes) == ("max_passes", 3)
    expected = fold(fold(fold(-0.5)))
    np.testing.assert_allclose(_values(x)[1], expected, rtol=0, atol=1e-2)
    assert not math.isclose(expected, -0.5, abs_tol=0.1)


def test_bounds_hold_in_the_passes():
    """With ``b <= 0.9`` the solution is ``b = 0.9``, where ``R_b < 0``, and ``a = phi(0.9)``."""
    system = TwoFields()
    x = _start(system, -0.5)
    newton = _newton(system)
    newton.set_bounds("b", -1.0, 0.9)
    result = newton.solve(x)
    assert result.converged, result.status
    assert result.fallback.trigger == "line_search" and result.active == POINTS
    a, b = _values(x)
    assert b.max() <= 0.9
    np.testing.assert_allclose(b, 0.9, rtol=0, atol=1e-14)
    np.testing.assert_allclose(a, fold(0.9), rtol=0, atol=1e-10)


def test_prescribed_values_hold_in_the_passes():
    system = TwoFields()
    x = _start(system, -0.5)
    newton = _newton(system)
    newton.set_fixed("b", np.array([1, 0, 0]), np.array([0.3, 0.0, 0.0]))
    result = newton.solve(x)
    assert result.converged, result.status
    assert result.fallback is not None
    a, b = _values(x)
    assert b[0] == 0.3
    np.testing.assert_allclose(a[0], fold(0.3), rtol=0, atol=1e-10)
    np.testing.assert_allclose(b[1:], 1.0, rtol=0, atol=1e-10)


def test_the_order_of_a_pass():
    system = TwoFields()
    x = _start(system, -0.5)
    plan = BlockFallback(kind="staggered", order=["b", "a"])
    result = _newton(system, fallback=plan).solve(x)
    assert result.converged, result.status
    assert list(result.fallback.iterations) == ["b", "a"]
    fields = [entry["field"] for entry in result.history if "field" in entry]
    assert fields[0] == "b"
    with pytest.raises(ValueError, match="each of the fields"):
        _newton(system, fallback=BlockFallback(kind="staggered", order=("a", "c")))


# ----------------------------------------------------------------------- a matrix of one field
def _assert_same(first, second):
    """Two pairs of result and state agree: outcome, counts and report, and the state."""
    (a, x), (b, y) = first, second
    assert (a.status, a.iterations, a.linear_solves, a.active) == (
        b.status, b.iterations, b.linear_solves, b.active,
    )  # fmt: skip
    reports = [{**result.fallback.as_dict(), "seconds": 0.0} for result in (a, b)]
    assert reports[0] == reports[1]
    for values, expected in zip(y, x, strict=True):
        np.testing.assert_allclose(values, expected, rtol=1e-10)


@pytest.mark.parametrize("interleaved", [False, True])
def test_matrices_of_single_fields_give_the_same_passes_through_the_fold(interleaved):
    outcomes, made = [], {}
    for field_solver in (None, _maker(made)):
        system = TwoFields(interleaved=interleaved)
        x = _start(system, -0.5)
        newton = _newton(system, field_solver=field_solver)
        assert made == {}  # nothing before the first pass
        outcomes.append((newton.solve(x), _values(x)))
    _assert_same(*outcomes)
    result = outcomes[1][0]
    assert result.converged and result.fallback.passes > 10
    iterations = result.fallback.iterations
    assert set(made) == {"a", "b"}
    for name, solver in made.items():
        assert solver.ndof == POINTS and solver.n_analyses == 1
        assert solver.n_factorizations == solver.n_solves == iterations[name]
    coupled = newton.linear_solver
    assert coupled.n_factorizations == result.linear_solves - sum(iterations.values())

    # The next solve uses the same solvers and analyses.
    assert newton.solve(_start(system, -0.5)).converged
    assert [solver.n_analyses for solver in made.values()] == [1, 1]


def _dense(csr):
    out = np.zeros(csr.shape)
    rows = np.repeat(np.arange(csr.shape[0]), np.diff(csr.indptr))
    out[rows, csr.indices] = csr.data
    return out


def _solve_coupled(system, newton):
    """Solve from one start with bounds on ``b``; a failed first matrix starts the fallback."""
    system.fail_next = True
    newton.set_bounds("b", 0.1, 0.4)
    x = _start(system, 0.35)
    result = newton.solve(x)
    assert result.converged, result.status
    assert result.fallback.trigger == "linear_solve" and result.fallback.passes > 1
    assert result.active == 4
    return result, _values(x)


#: Passes until the fields have settled, and scales that differ between the fields.
_COUPLED = {
    "fallback": BlockFallback(kind="staggered", resume=0.0),
    "scales": {"a": 0.5, "b": 2.0},
}


@pytest.mark.parametrize("interleaved", [False, True])
def test_matrices_of_single_fields_with_active_bounds(interleaved):
    outcomes, made = [], {}
    for field_solver in (None, _maker(made)):
        system = Coupled(interleaved)
        newton = _newton(system, field_solver=field_solver, **_COUPLED)
        outcomes.append(_solve_coupled(system, newton))
    _assert_same(*outcomes)
    assert {name: solver.ndof for name, solver in made.items()} == {"a": 2 * NODES, "b": NODES}
    assert [solver.n_analyses for solver in made.values()] == [1, 1]


@pytest.mark.parametrize("interleaved", [False, True])
def test_the_matrix_of_a_field_is_its_part_of_the_full_one(interleaved):
    """Entry by entry, with values held at their bounds and the scales of both fields."""
    system, made = Coupled(interleaved), {}
    newton = _newton(system, field_solver=_maker(made), **_COUPLED)
    _solve_coupled(system, newton)
    for name in ("a", "b", "a"):
        newton._solving = name
        assert newton._direction()
        part = made[name]._csr
        newton._solving = None
        assert newton._direction()
        full = newton.linear_solver._csr
        dofs = system.layout.dofs(name).ravel()
        expected = _dense(full)[np.ix_(dofs, dofs)]
        np.testing.assert_array_equal(_dense(part), expected)
        held = newton._state.to_numpy()[dofs] != 0
        assert held.sum() == (4 if name == "b" else 0)
        np.testing.assert_array_equal(expected[held], np.eye(dofs.size)[held])


def test_the_factors_of_a_field_are_never_reused():
    """A solver that may skip an unchanged matrix would skip the sorting of the values too."""
    outcomes = []
    for constant in (False, True):
        system, made = Coupled(False), {}

        def field_solver(name, layout, made=made, constant=constant):
            solver = _maker(made)(name, layout)
            if constant:
                solver._revision_provider = lambda: 1
                keep = solver.set_csr_provider
                solver.set_csr_provider = lambda provider: keep(provider, lambda: 1)
            return solver

        outcomes.append(
            _solve_coupled(system, _newton(system, field_solver=field_solver, **_COUPLED))
        )
        assert all(solver.n_factorizations == solver.n_solves > 1 for solver in made.values())
    _assert_same(*outcomes)


def test_a_pattern_that_changes_before_the_first_pass_is_refused():
    system = TwoFields()
    newton = _newton(system, field_solver=_maker({}))
    assert newton.solve(_start(system, 0.9)).fallback is None
    system.stored = system.dense() != 0.0
    with pytest.raises(ValueError, match="pattern of the assembled matrix changed"):
        newton.solve(_start(system, -0.5))


def _check_device_values(interleaved, stand_in):
    """Device values against the host route with full matrices, then with another pattern."""
    host = Coupled(interleaved)
    expected = _solve_coupled(host, _newton(host, **_COUPLED))

    system, made = Coupled(interleaved), {}
    source = _DeviceSource(system)
    newton = _newton(
        system, field_solver=_maker(made, stand_in), stand_in=stand_in, **_COUPLED
    )  # fmt: skip
    for _ in range(2):
        _assert_same(expected, _solve_coupled(system, newton))
        assert [solver.n_analyses for solver in made.values()] == [1, 1]
    source.set_pattern(system.A != 0.0)
    assert source.indices.size < system.A.size
    _assert_same(expected, _solve_coupled(system, newton))
    assert [solver.n_analyses for solver in made.values()] == [2, 2]
    # Only the stand-in of the coupled solver copies the full matrix to the host.
    coupled = newton.linear_solver
    assert source.copies == (coupled.n_analyses + coupled.n_factorizations if stand_in else 0)


@pytest.mark.parametrize("interleaved", [False, True])
def test_matrices_of_single_fields_from_device_values(interleaved):
    if ti.cfg.arch not in (ti.x64, ti.arm64):
        pytest.skip("the stand-in for a device backend factorises on the CPU")
    _check_device_values(interleaved, stand_in=True)


@pytest.mark.skipif(
    not _nw_engine.supports(sd.ENGINE_DIRECT_OPERATION, dtype="f64", arch="cuda"),
    reason="needs NW_Engine with sparse.direct_solver on CUDA (capability version 32)",
)
@pytest.mark.gpu
@pytest.mark.parametrize("interleaved", [False, True])
def test_matrices_of_single_fields_on_cudss(taichi_suite_init, interleaved):
    taichi_suite_init(arch=ti.cuda)
    if ti.lang.impl.current_cfg().arch != ti.cuda:
        pytest.skip("no CUDA device")
    _check_device_values(interleaved, stand_in=False)


def test_a_nonfinite_entry_outside_the_field_ends_its_solve():
    """The entry couples ``a`` to ``b``, so it is in neither matrix of a single field."""
    outcomes, made = [], {}
    for field_solver in (None, _maker(made)):
        system = TwoFields(slope=lambda b: np.full_like(b, np.nan))
        x = _start(system, -0.5)
        outcomes.append((_newton(system, field_solver=field_solver).solve(x), _values(x)))
    _assert_same(*outcomes)
    report = outcomes[1][0].fallback
    assert (report.reason, report.failed_field) == ("field_failed", "a")
    assert (report.field_status, report.linear_solves) == ("linear_solve", 1)
    assert (made["a"].n_factorizations, made["a"].n_solves) == (1, 0)


def test_field_solvers_are_made_only_when_they_are_used():
    system, made = TwoFields(), {}
    result = _newton(system, field_solver=_maker(made)).solve(_start(system, 0.9))
    assert result.converged and result.fallback is None
    # An iterative solver keeps the full system in the passes.
    result = _newton(system, kind="gmres", field_solver=_maker(made)).solve(_start(system, -0.5))
    assert result.converged and result.fallback is not None
    assert made == {}


def test_field_solvers_that_cannot_be_used_are_refused():
    system = TwoFields()
    shared = SparseDirectSolver(LayoutSpec(ndim=1, dims=(POINTS,), kind="scalar"), ti.f64)
    refused = {
        "must return a direct solver, got GMRESSolver": (
            lambda _name, layout: GMRESSolver(layout, dtype=ti.f64, restart=POINTS)
        ),
        "a scalar one of size 3": lambda _name, _layout: _direct(system.layout.flat_layout()),
        "must return a new solver for field 'b'": lambda _name, _layout: shared,
    }
    for message, field_solver in refused.items():
        with pytest.raises(ValueError, match=message):
            _newton(system, field_solver=field_solver).solve(_start(system, -0.5))


def test_a_pattern_that_changes_between_passes_is_refused():
    system, made = TwoFields(), {}
    newton = _newton(system, field_solver=_maker(made))
    linearize = system.operator.linearize

    def changing(x):
        linearize(x)
        if made and made["a"].n_factorizations:
            system.stored = system.dense() != 0.0

    system.operator.linearize = changing
    with pytest.raises(ValueError, match="pattern of the assembled matrix changed"):
        newton.solve(_start(system, -0.5))


@pytest.mark.parametrize(
    "setting, message",
    [
        ({"kind": "always"}, "kind"),
        ({"max_passes": 0}, "max_passes"),
        ({"max_passes": 2.5}, "max_passes"),
        ({"tol": 0.0}, "tol"),
        ({"tol": math.inf}, "tol"),
        ({"resume": 1.0}, "resume"),
        ({"resume": -0.1}, "resume"),
        ({"order": "ab"}, "list of fields"),
        ({"order": ()}, "each field once"),
        ({"order": ("a", "a")}, "each field once"),
    ],
)
def test_settings_out_of_range(setting, message):
    with pytest.raises(ValueError, match=message):
        BlockFallback(**setting)


def test_the_settings_need_no_taichi():
    script = (
        "import sys\n"
        "from tisolvers.block_fallback import BlockFallback\n"
        "assert not BlockFallback().active\n"
        "assert 'taichi' not in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
