"""Block layout, block operator and the bounded Newton solver on small dense systems.

``DenseSystem`` is ``R(x) = A x + a x^3 - b`` with a diagonally dominant, unsymmetric ``A``: a
strongly monotone residual, for which the conditions of the bounded problem have exactly one
solution. A result is therefore correct when it satisfies them. The other systems have a solution
that is known in closed form, and most of them a state that a wrong test would accept.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import GMRESSolver, NpCSR, SparseDirectSolver, TaichiLUBackend
from tisolvers.nonlinear import (
    BlockFallback,
    BlockField,
    BlockLayout,
    BlockNewtonSettings,
    BlockOperator,
    BlockVector,
    BoundedBlockNewton,
)

NODES = 6
LOWER, UPPER = 0.1, 0.4
TIGHT = {"rtol": {"u": 1e-11, "d": 1e-11}, "atol": {"u": 1e-11, "d": 1e-11}}


class FlatSystem:
    """A block system given by the residual and the dense tangent as functions of a flat array."""

    def __init__(self, fields, residual_of=None, tangent_of=None, interleaved=False, matrix=True):
        self.layout = BlockLayout(fields, interleaved=interleaved)
        if residual_of is not None:
            self.residual_of, self.tangent_of = residual_of, tangent_of
        self.J = None
        names = self.layout.names
        self.operator = BlockOperator(
            self.layout,
            residual=self.residual,
            blocks={(r, c): self._block(r, c) for r in names for c in names},
            linearize=self.linearize,
            csr=self.csr if matrix else None,
        )

    def flat(self, vector):
        out = np.zeros(self.layout.size)
        for name in self.layout.names:
            dofs = self.layout.dofs(name)
            out[dofs] = vector[name].to_numpy().reshape(dofs.shape)
        return out

    def store(self, vector, values):
        for name in self.layout.names:
            shape = vector[name].to_numpy().shape
            vector[name].from_numpy(values[self.layout.dofs(name)].reshape(shape))

    def residual(self, R, x):
        self.store(R, self.residual_of(self.flat(x)))

    def linearize(self, x):
        self.J = self.tangent_of(self.flat(x))

    def _block(self, row, column):
        def apply(y, v):
            rows, cols = self.layout.dofs(row), self.layout.dofs(column)
            out = self.J[np.ix_(rows.ravel(), cols.ravel())] @ v.to_numpy().reshape(-1)
            y.from_numpy(out.reshape(y.to_numpy().shape))

        return apply

    def csr(self):
        n = self.layout.size
        return NpCSR((self.J.ravel(), np.tile(np.arange(n), n), np.arange(n + 1) * n), shape=(n, n))


class DenseSystem(FlatSystem):
    """``R(x) = A x + a x^3 - b`` over a two-component ``u`` and a scalar ``d``."""

    def __init__(self, interleaved=True, sign=1.0, matrix=True):
        fields = [BlockField("u", (NODES,), 2), BlockField("d", (NODES,))]
        super().__init__(fields, interleaved=interleaved, matrix=matrix)
        n = self.layout.size
        rng = np.random.default_rng(7)
        natural = 4.0 * np.eye(n) + 0.08 * rng.normal(size=(n, n))
        load = rng.normal(size=n)
        # Two values of d below the lower bound, two inside and two above the upper bound.
        load[2 * NODES :] = [-3.0, -1.0, 1.0, 1.1, 4.0, 5.0]
        # The same problem in both orders: number the blocks one after the other first.
        order = np.concatenate([self.layout.dofs(name).ravel() for name in ("u", "d")])
        self.A = np.zeros((n, n))
        self.A[np.ix_(order, order)] = natural
        self.b = np.zeros(n)
        self.b[order] = load
        self.cubic = 0.5
        self.sign = sign

    def residual_of(self, x):
        return self.A @ x + self.cubic * x**3 - self.b

    def tangent_of(self, x):
        return self.sign * (self.A + np.diag(3.0 * self.cubic * x**2))


def _points(residual, slope, count=3):
    """The scalar equation ``residual(d) = 0`` at ``count`` points of a field ``d``."""
    return FlatSystem([BlockField("d", (count,))], residual, lambda d: np.diag(slope(d)))


def _linear(system, kind="direct"):
    if kind == "direct":
        return SparseDirectSolver(system.layout.flat_layout(), ti.f64)
    return GMRESSolver(system.layout.flat_layout(), dtype=ti.f64, restart=18)


def _solver(system, bounds=None, fallback=None, scales=None, **settings):
    newton = BoundedBlockNewton(
        system.operator,
        _linear(system),
        scales=scales,
        settings=BlockNewtonSettings(**settings),
        fallback=fallback,
    )
    if bounds is not None:
        newton.set_bounds("d", *bounds)
    return newton


def _newton(system, kind="direct", bounds=True, scales=None, **settings):
    newton = BoundedBlockNewton(
        system.operator,
        _linear(system, kind),
        scales=scales,
        settings=BlockNewtonSettings(**{**TIGHT, "linear_rtol": 1e-11, **settings}),
    )
    if bounds:
        newton.set_bounds("d", np.full(NODES, LOWER), UPPER)
    return newton


def _start(system, value=0.2):
    x = BlockVector(system.layout)
    x.fill(value)
    return x


def _assert_solves(system, x, tol=1e-9):
    """The conditions of the bounded problem, checked with NumPy."""
    values = system.flat(x)
    residual = system.residual_of(values)
    u, d = system.layout.dofs("u").ravel(), system.layout.dofs("d").ravel()
    assert np.abs(residual[u]).max() <= tol
    d_values, r = values[d], residual[d]
    at_lower, at_upper = d_values == LOWER, d_values == UPPER
    assert d_values.min() >= LOWER and d_values.max() <= UPPER
    assert (at_lower.sum(), at_upper.sum()) == (2, 2)
    assert r[at_lower].min() > 0.0 and r[at_upper].max() < 0.0
    assert np.abs(r[~at_lower & ~at_upper]).max() <= tol


def test_flat_order_and_round_trip():
    fields = [BlockField("u", (2, 3), 2), BlockField("d", (6,))]
    apart, mixed = BlockLayout(fields), BlockLayout(fields, interleaved=True)
    assert apart.dofs("u")[4].tolist() == [8, 9] and apart.dofs("d")[4].tolist() == [16]
    assert mixed.dofs("u")[4].tolist() == [12, 13] and mixed.dofs("d")[4].tolist() == [14]
    for layout in (apart, mixed):
        x, back = BlockVector(layout), BlockVector(layout)
        x["u"].from_numpy(np.arange(12.0).reshape(2, 3, 2))
        x["d"].from_numpy(100.0 + np.arange(6.0))
        flat = ti.field(ti.f64, shape=layout.size)
        x.to_flat(flat)
        # Grid points count row by row: (1, 1) is point 4.
        assert flat.to_numpy()[layout.dofs("u")[4]].tolist() == [8.0, 9.0]
        back.from_flat(flat)
        np.testing.assert_array_equal(back["u"].to_numpy(), x["u"].to_numpy())
        np.testing.assert_array_equal(back["d"].to_numpy(), x["d"].to_numpy())


def test_layout_and_vector_refusals():
    with pytest.raises(ValueError, match="same number of points"):
        BlockLayout([BlockField("a", (4,)), BlockField("b", (5,))], interleaved=True)
    with pytest.raises(ValueError, match="distinct names"):
        BlockLayout([BlockField("a", (4,)), BlockField("a", (4,))])
    layout = BlockLayout([BlockField("a", (4,))])
    with pytest.raises(ValueError, match="components"):
        BlockVector(layout, {"a": ti.Vector.field(2, ti.f64, shape=4)})


@pytest.mark.parametrize("kind", ["direct", "gmres"])
@pytest.mark.parametrize("interleaved", [True, False])
def test_bounded_solution(kind, interleaved):
    system = DenseSystem(interleaved=interleaved)
    x = _start(system)
    result = _newton(system, kind).solve(x)
    assert result.converged, result.status
    assert result.active == 4
    assert result.linear_solves == result.iterations
    _assert_solves(system, x)


def test_scales_change_the_path_not_the_solution():
    system = DenseSystem()
    x = _start(system)
    result = _newton(system, scales={"u": 1e-3, "d": 50.0}, max_iters=80).solve(x)
    assert result.converged, result.status
    _assert_solves(system, x)


def test_diagonal_scales():
    system = DenseSystem()
    system.linearize(_start(system))
    scales = system.operator.diagonal_scales()
    diagonal = np.diag(system.J)
    for name, scale in scales.items():
        assert np.mean(diagonal[system.layout.dofs(name)]) * scale**2 == pytest.approx(1.0)


def test_bounded_solution_in_f64_under_an_f32_default(taichi_suite_init):
    taichi_suite_init(default_fp=ti.f32)
    system = DenseSystem()
    x = _start(system)
    result = _newton(system).solve(x)
    assert result.converged, result.status
    _assert_solves(system, x)


# ------------------------------------------------------------------------------ the measure
def test_residual_norms_judge_any_state():
    """Zero at the solution, also where the plain residual is not; the residual elsewhere."""
    system = DenseSystem()
    x = _start(system)
    newton = _newton(system)
    assert newton.solve(x).converged
    solution = system.flat(x)
    assert max(newton.residual_norms(x).values()) <= 1e-9
    np.testing.assert_array_equal(system.flat(x), solution)
    d = system.layout.dofs("d").ravel()
    assert np.linalg.norm(system.residual_of(solution)[d]) > 1e-3  # held at the bounds

    start = _start(system)
    expected = system.residual_of(system.flat(start))
    for name, norm in newton.residual_norms(start).items():
        assert norm == pytest.approx(np.linalg.norm(expected[system.layout.dofs(name)]))

    x["d"].fill(UPPER + 1e-3)
    assert newton.residual_norms(x) == {}  # outside its bounds


def test_a_value_just_inside_its_bound_is_not_accepted():
    """With ``R = 1 + d`` and ``d >= 0`` the solution is the bound itself."""
    system = _points(lambda d: 1.0 + d, np.ones_like)
    newton = _solver(system, bounds=(0.0, 1.0))
    x = _start(system, 1e-9)
    assert newton.residual_norms(x) == {"d": pytest.approx(np.sqrt(3.0))}
    result = newton.solve(x)
    assert result.converged and result.iterations == 1
    np.testing.assert_array_equal(x["d"].to_numpy(), 0.0)


def test_a_held_value_ends_on_the_bound_itself():
    """From starts for which ``x + (bound - x)`` is not always the bound in f64."""
    count = 50
    push = np.where(np.arange(count) % 2 == 0, 5.0, -5.0)
    system = _points(lambda d: d + push, np.ones_like, count)
    x = _start(system)
    x["d"].from_numpy(np.random.default_rng(5).uniform(LOWER, UPPER, count))
    result = _solver(system, bounds=(LOWER, UPPER)).solve(x)
    assert result.converged and (result.iterations, result.active) == (1, count)
    np.testing.assert_array_equal(x["d"].to_numpy(), np.where(push > 0.0, LOWER, UPPER))


# ``R(d) = d - 1e-9`` for ``d >= 0.5`` and ``1e6 (d - 9e-10)`` below. With ``d >= 0`` the solution
# is 9e-10. A Newton step from 1 ends at 1e-9, where the residual is 1e-4.
KINK_SOLUTION, KINK_STEP_END = 9e-10, 1e-9


def _kinked():
    return _points(
        lambda d: np.where(d >= 0.5, d - KINK_STEP_END, 1e6 * (d - KINK_SOLUTION)),
        lambda d: np.where(d >= 0.5, 1.0, 1e6),
    )


def test_a_small_distance_to_the_bound_does_not_hide_a_residual():
    system = _kinked()
    x = _start(system, 1.0)
    result = _solver(system, bounds=(0.0, 2.0)).solve(x)
    assert result.converged and (result.iterations, result.active) == (2, 0)
    np.testing.assert_allclose(x["d"].to_numpy(), KINK_SOLUTION, rtol=1e-6)


def test_a_fallback_accepts_by_the_same_measure():
    """Its first pass ends at 1e-9, like the coupled iteration."""
    system = _kinked()
    x = _start(system, 1.0)
    fallback = BlockFallback(kind="staggered")
    result = _solver(system, bounds=(0.0, 2.0), fallback=fallback, max_iters=1).solve(x)
    assert result.converged, result.status
    assert result.fallback.trigger == "max_iters"
    np.testing.assert_allclose(x["d"].to_numpy(), KINK_SOLUTION, rtol=1e-6)


def test_residual_norms_do_not_depend_on_what_was_solved_before():
    system = _kinked()
    state = _start(system, KINK_STEP_END)
    expected = {"d": pytest.approx(1e-4 * np.sqrt(3.0), rel=1e-6)}
    newton = _solver(system, bounds=(0.0, 2.0), max_iters=1)
    assert newton.residual_norms(state) == expected
    newton.residual_norms(_start(system, 1.0))
    assert newton.residual_norms(state) == expected
    assert newton.solve(_start(system, 1.0)).status == "max_iters"
    assert newton.residual_norms(state) == expected


@pytest.mark.parametrize("broken_at", [1.0, KINK_STEP_END])
def test_a_matrix_that_is_not_finite_ends_the_solve(broken_at):
    """At the start, and at the state after the first step."""
    system = _kinked()
    tangent = system.tangent_of
    system.tangent_of = lambda d: tangent(d) * (np.nan if np.allclose(d, broken_at, 1e-3, 0) else 1)
    x = _start(system, 1.0)
    result = _solver(system, bounds=(0.0, 2.0)).solve(x)
    assert result.status == "linear_solve"
    np.testing.assert_allclose(x["d"].to_numpy(), broken_at, rtol=1e-3)


# --------------------------------------------------------------- iterates that lead nowhere
# ``R(d) = -1 + d + 48 d^2 - 52 d^3`` with ``0 <= d <= 2``. From 0 the full step does not lower the
# merit and half of it leads to 0.5, where ``R = 5``; from there Newton steps back to 0.
CUBIC = (-52.0, 48.0, 1.0, -1.0)


def _cubic():
    return _points(lambda d: np.polyval(CUBIC, d), lambda d: np.polyval(np.polyder(CUBIC), d))


def test_a_circle_of_iterates_is_never_accepted():
    system = _cubic()
    x = _start(system, 0.0)
    result = _solver(system, bounds=(0.0, 2.0)).solve(x)
    assert (result.status, result.iterations) == ("max_iters", 30)
    assert np.abs(system.residual_of(x["d"].to_numpy())).min() > 0.5
    assert result.residual_norms["d"] > result.tolerances["d"]


def test_a_circle_of_iterates_starts_the_fallback_early():
    """The passes of a single field go round in the same circle, so nothing is accepted."""
    system = _cubic()
    x = _start(system, 0.0)
    result = _solver(system, bounds=(0.0, 2.0), fallback=BlockFallback(kind="staggered")).solve(x)
    assert result.status == "fallback_failed" and result.iterations < 30
    assert result.fallback.trigger == "stalled"
    assert np.abs(system.residual_of(x["d"].to_numpy())).min() > 0.5


# ------------------------------------------------------------- prescribed values and references
def _held(system, value, **settings):
    """A solver that prescribes ``value`` at one component of ``u``."""
    mask, target = np.zeros((NODES, 2)), np.zeros((NODES, 2))
    mask[1, 0], target[1, 0] = 1, value
    newton = _newton(system, **settings)
    newton.set_fixed("u", mask, target)
    return newton


def test_prescribed_values_move_in_one_step():
    system = DenseSystem()
    x = _start(system)
    newton = _newton(system)
    mask, target = np.zeros((NODES, 2)), np.zeros((NODES, 2))
    mask[1, 0] = mask[4, 1] = 1
    target[1, 0], target[4, 1] = 0.7, -0.3
    newton.set_fixed("u", mask, target)
    result = newton.solve(x)
    assert result.converged, result.status
    assert result.linear_solves == result.iterations + 1
    u = x["u"].to_numpy()
    assert (u[1, 0], u[4, 1]) == (0.7, -0.3)
    residual = system.residual_of(system.flat(x))[system.layout.dofs("u")]
    assert np.abs(residual[mask == 0]).max() <= 1e-9
    # The prescribed values need a reaction, which is not part of the residual norm.
    assert np.abs(residual[mask != 0]).min() > 1e-3


def test_the_reference_is_the_residual_of_the_increment_and_not_the_reaction():
    system = DenseSystem()
    x = _start(system)
    assert _held(system, 0.7).solve(x).converged
    u = system.layout.dofs("u")
    fixed, free = u[1, 0], np.delete(u.ravel(), 2)
    plain = system.flat(x)
    reaction = abs(system.residual_of(plain)[fixed])
    plain[fixed] = 0.71
    load = np.linalg.norm(system.residual_of(plain)[free])
    result = _held(system, 0.71, rtol={"u": 1e-8, "d": 1e-8}, atol={}).solve(x)
    assert result.converged, result.status
    assert result.references["u"] == pytest.approx(load, rel=1e-10)
    assert load < 0.1 * reaction
    assert np.linalg.norm(system.residual_of(system.flat(x))[free]) <= 1.01e-8 * load


@pytest.mark.parametrize("start", [(0.0, 0.5, 1.0, -1.0), (0.0, 0.5, 0.0, 0.0)])
def test_large_prescribed_forces_do_not_hide_a_free_residual(start):
    """``R1 = 1e12 (2 u1 - p - q)`` with ``p = 1`` and ``q = -1`` prescribed, and ``R2 = u2``."""
    k = 1e12
    K = np.array([[2 * k, 0, -k, -k], [0, 1, 0, 0], [-k, 0, k, 0], [-k, 0, 0, k]])
    system = FlatSystem([BlockField("u", (4,))], lambda x: K @ x, lambda _x: K.copy())
    newton = _solver(system)
    newton.set_fixed("u", np.array([0, 0, 1, 1]), np.array([0.0, 0.0, 1.0, -1.0]))
    x = _start(system)
    x["u"].from_numpy(np.array(start))
    result = newton.solve(x)
    assert result.converged, result.status
    assert np.abs(x["u"].to_numpy()[:2]).max() <= 5e-9


def test_a_change_from_compression_to_tension_is_solved():
    """Two springs in series of stiffness 1 in compression, 1e-8 and 1e-9 in tension.

    From compression the end is pulled to 1. The linear step puts the middle at 0.5, where the
    residual is 4.5e-9; the solution is 1/11.
    """

    def stiffness(x):
        left, right = x[0], x[1] - x[0]
        return (1.0 if left < 0.0 else 1e-8), (1.0 if right < 0.0 else 1e-9)

    def residual(x):
        a, b = stiffness(x)
        return np.array([a * x[0] - b * (x[1] - x[0]), b * (x[1] - x[0])])

    def tangent(x):
        a, b = stiffness(x)
        return np.array([[a + b, -b], [-b, b]])

    system = FlatSystem([BlockField("u", (2,))], residual, tangent)
    newton = _solver(system)
    newton.set_fixed("u", np.array([0, 1]), np.array([0.0, 1.0]))
    x = _start(system)
    x["u"].from_numpy(np.array([-1e-6, -2e-6]))
    result = newton.solve(x)
    assert result.converged, result.status
    assert x["u"].to_numpy()[0] == pytest.approx(1.0 / 11.0, rel=1e-5)


@pytest.mark.parametrize(
    ("k", "length", "energy"), [(1e5, 1.0, 1.0), (1e8, 1e-3, 1e-3)], ids=["N-mm", "SI"]
)
def test_a_load_path_with_holds_in_two_unit_systems(k, length, energy):
    """A spring ``k (m + m^3 / L^2)`` pulled through one of stiffness ``2 k``.

    ``d`` follows ``h / (1 + h)`` with ``h = (m / L)^2`` and never decreases.
    """

    def residual(x):
        m, p, d = x
        h = (m / length) ** 2
        pull = 2.0 * k * (p - m)
        return np.array([k * m * (1.0 + h) - pull, pull, energy * (d * (1.0 + h) - h)])

    def tangent(x):
        m, _p, d = x
        h = (m / length) ** 2
        slope = energy * (d - 1.0) * 2.0 * m / length**2
        return np.array(
            [
                [k * (3.0 + 3.0 * h), -2.0 * k, 0.0],
                [-2.0 * k, 2.0 * k, 0.0],
                [slope, 0.0, energy * (1.0 + h)],
            ]
        )

    system = FlatSystem([BlockField("u", (2,)), BlockField("d", (1,))], residual, tangent)
    newton = _solver(system, scales={"u": (3.0 * k) ** -0.5, "d": energy**-0.5})
    x = _start(system, 0.0)
    accepted, lower, largest, before, error = {}, 0.0, 0.0, 0.0, 0.0
    path = ((0.0, True), (1.0, False), (1.0001, False), (1.0001, True), (0.0, False), (0.0, True))
    for load, hold in path:
        newton.set_fixed("u", np.array([0, 1]), np.array([0.0, load * length]))
        newton.set_bounds("d", lower, 1.0)
        result = newton.solve(x, {"d": energy}, accepted)
        assert result.converged, (load, result.status)
        assert (result.linear_solves == 0) is hold, load
        if not hold:
            error = 1e-8 * abs(load - before) + 1e-15
        root = np.sqrt(load**2 + 1.0)
        exact = np.cbrt(load + root) + np.cbrt(load - root)
        assert abs(x["u"].to_numpy()[0] / length - exact) <= error
        largest = max(largest, exact**2 / (1.0 + exact**2))
        lower = float(x["d"].to_numpy()[0])
        assert lower == pytest.approx(largest, abs=1e-7)
        accepted, before = result.tolerances, load


@pytest.mark.parametrize("load", [1.00005, 0.99995])
def test_a_small_step_after_a_large_one_is_solved(load):
    """Two equal springs. The tolerance of the large step, 1e-4, is above the whole small one."""
    K = np.array([[2.0, -1.0], [-1.0, 1.0]])
    system = FlatSystem([BlockField("u", (2,))], lambda x: K @ x, lambda _x: K.copy())
    newton = _solver(system, rtol={"u": 1e-4})
    x = _start(system, 0.0)
    newton.set_fixed("u", np.array([0, 1]), np.array([0.0, 1.0]))
    large = newton.solve(x)
    assert large.converged and large.tolerances["u"] == pytest.approx(1e-4)

    newton.set_fixed("u", np.array([0, 1]), np.array([0.0, load]))
    small = newton.solve(x, accepted=large.tolerances)
    assert small.converged and small.linear_solves > 0
    assert small.tolerances["u"] == pytest.approx(5e-9, rel=1e-6)
    assert x["u"].to_numpy()[0] == pytest.approx(load / 2.0, abs=5e-9)

    # A target that differs by rounding is still the same load.
    newton.set_fixed("u", np.array([0, 1]), np.array([0.0, np.nextafter(load, 2.0)]))
    held = newton.solve(x, accepted=small.tolerances)
    assert held.converged and held.linear_solves == 0
    assert held.tolerances == small.tolerances


# --------------------------------------------------------------- matrices, failures, refusals
@pytest.mark.parametrize("call", [2, 4])
def test_a_solve_after_an_exception_equals_that_of_a_fresh_solver(call):
    """The residual raises in the middle of a solve; then the system changes."""
    system, other = DenseSystem(), DenseSystem()
    newton = _newton(system)
    evaluate, calls = system.operator.residual, []

    def failing(R, x):
        calls.append(1)
        if len(calls) == call:
            raise FloatingPointError("broken law")
        evaluate(R, x)

    system.operator.residual = failing
    with pytest.raises(FloatingPointError, match="broken law"):
        newton.solve(_start(system, 0.35))
    for changed in (system, other):
        changed.A, changed.b = 1e3 * changed.A, 1e3 * changed.b
    x, y = _start(system), _start(other)
    after, fresh = newton.solve(x), _newton(other).solve(y)
    assert after.converged and fresh.converged
    assert (after.iterations, after.linear_solves) == (fresh.iterations, fresh.linear_solves)
    np.testing.assert_allclose(system.flat(x), other.flat(y), rtol=0, atol=1e-13)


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
    """The matrix of a dense system in a Taichi array."""

    pattern_revision = 0

    def __init__(self, system):
        self.system = system
        n = system.layout.size
        self.shape = (n, n)
        self.indptr = np.arange(n + 1, dtype=np.int32) * n
        self.indices = np.tile(np.arange(n, dtype=np.int32), n)
        self.values = ti.ndarray(ti.f64, shape=n * n)
        self.refreshes = 0

    def refresh(self):
        self.refreshes += 1
        self.values.from_numpy(self.system.J.ravel())


def test_device_values_give_the_host_iterates():
    if ti.cfg.arch not in (ti.x64, ti.arm64):
        pytest.skip("the stand-in for a device backend factorises on the CPU")
    host, device = DenseSystem(), DenseSystem()
    device.operator.csr_provider = None
    device.operator.device_source = _DeviceSource(device)
    x_host, x_device = _start(host), _start(device)
    a = _newton(host).solve(x_host)
    newton = BoundedBlockNewton(
        device.operator,
        SparseDirectSolver(device.layout.flat_layout(), ti.f64, backend=_DeviceLU(ti.f64)),
        settings=BlockNewtonSettings(**TIGHT, linear_rtol=1e-11),
    )
    newton.set_bounds("d", LOWER, UPPER)
    b = newton.solve(x_device)
    assert a.converged and b.converged and a.iterations == b.iterations
    assert device.operator.device_source.refreshes == b.linear_solves
    np.testing.assert_allclose(device.flat(x_device), host.flat(x_host), rtol=0, atol=1e-13)


def test_failures_are_named_and_leave_a_finite_iterate():
    system = DenseSystem()
    x = _start(system, value=0.35)
    result = _newton(system, max_iters=1).solve(x)
    assert (result.status, result.iterations) == ("max_iters", 1)
    assert not result.converged

    # A tangent of the wrong sign: no step along the direction lowers the merit.
    wrong = DenseSystem(sign=-1.0)
    x = _start(wrong)
    assert _newton(wrong, bounds=False).solve(x).status == "line_search"
    assert np.isfinite(wrong.flat(x)).all()

    singular = DenseSystem(sign=0.0)
    x = _start(singular)
    result = _newton(singular, bounds=False).solve(x)
    assert (result.status, result.iterations, result.linear_solves) == ("linear_solve", 0, 1)
    np.testing.assert_array_equal(singular.flat(x), 0.2)

    broken = DenseSystem()
    broken.b[0] = np.nan
    x = _start(broken)
    assert _newton(broken, bounds=False).solve(x).status == "nonfinite"
    np.testing.assert_array_equal(broken.flat(x), 0.2)


@pytest.mark.parametrize("kind", ["direct", "gmres"])
def test_a_fallback_that_is_not_needed_changes_nothing(kind):
    histories, solutions = [], []
    for fallback in (None, BlockFallback(), BlockFallback(kind="staggered")):
        system = DenseSystem()
        newton = BoundedBlockNewton(
            system.operator,
            _linear(system, kind),
            settings=BlockNewtonSettings(**TIGHT, linear_rtol=1e-11),
            fallback=fallback,
        )
        newton.set_bounds("d", LOWER, UPPER)
        x = _start(system)
        result = newton.solve(x)
        assert result.converged and result.fallback is None
        assert result.linear_solves == result.iterations
        assert not any("phase" in entry for entry in result.history)
        histories.append([(entry["alpha"], entry["active"]) for entry in result.history])
        solutions.append(system.flat(x))
    assert histories[0] == histories[1] == histories[2]
    for solution in solutions[1:]:
        np.testing.assert_allclose(solution, solutions[0], rtol=0, atol=1e-13)


def test_solver_refusals():
    system = DenseSystem(matrix=False)
    with pytest.raises(ValueError, match="needs an operator with a matrix"):
        _newton(system)

    system = DenseSystem()
    full = system.csr

    def without_one_diagonal():
        csr = full()
        n = csr.shape[0]
        keep = np.ones(csr.data.size, dtype=bool)
        keep[0] = False
        indptr = csr.indptr.copy()
        indptr[1:] -= 1
        assert indptr[-1] == n * n - 1
        return NpCSR((csr.data[keep], csr.indices[keep], indptr), shape=csr.shape)

    system.operator.csr_provider = without_one_diagonal
    with pytest.raises(ValueError, match="store no diagonal entry"):
        _newton(system).solve(_start(system))
    with pytest.raises(ValueError, match="max_iters"):
        BlockNewtonSettings(max_iters=0)
