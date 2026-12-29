"""FR-NCG, L-BFGS and the box L-BFGS on emulated ranks through a ``CollectiveSpace``.

The energy is ``E(x) = 0.5 x.A x - b.x + sum(c x^4) / 4``, cut into the entries that each rank
owns (``_helpers.fake_ranks.LockstepWorld``). A rank stores its entries between two ghost
entries and, on all but the first rank, one padding entry. Every entry it does not own holds
NaN, so a reduction that read one would poison the solve. The closures gather ``x``, write the
rank's share of the energy and complete the gradient on the owned entries.

Oracles: the solution the problem is built from, the serial solve, and for the decisions the
values worked out in the docstring of each test. Every rank must report the same diagnostics
and see the same reduced values, bit for bit.

No ``from __future__ import annotations``: Taichi reads kernel annotations at runtime.
"""

from typing import NamedTuple

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import (
    CountingReductions,
    DeviceRankReductions,
    LockstepWorld,
    ScalingReductions,
)
from _helpers.fletcher_reeves import conjugate_gradients, take_exact_steps
from _helpers.krylov_ranks import InputRecording, excess, reduced_bits
from _helpers.lbfgs import require_device_history

from tisolvers.nonlinear import FRNCGOptimizer, LBFGSAdapter, LBFGSBoxAdapter, NonlinLayout
from tisolvers.utils.collective import (
    CollectiveFailure,
    CollectiveSpace,
    DistributedReductionsUnsupported,
)

PATTERN = "LULFFUF"
N = len(PATTERN)
SPLITS = {
    "one": ((0, 7),),
    "two": ((0, 2), (2, 7)),
    "three": ((0, 3), (3, 4), (4, 7)),
    "three_with_empty": ((0, 3), (3, 3), (3, 7)),
    "three_four": ((0, 3), (3, 7)),
}
# name: (class, constructor options, solve options)
CASES = {
    "fr_ncg": (FRNCGOptimizer, {}, {"tol": 1e-6, "max_iters": 200, "verbose": True}),
    "lbfgs": (LBFGSAdapter, {}, {"tol": 1e-6, "factr": 0.0}),
    "lbfgs-short": (
        LBFGSAdapter,
        {"history_size": 2, "gamma_rule": "(sTs)/(sTy)"},
        {"tol": 1e-6, "factr": 0.0},
    ),
    "lbfgs-wolfe": (
        LBFGSAdapter,
        {"line_search": "strong_wolfe", "alpha0": 0.1, "wolfe_c2": 0.3},
        {"tol": 1e-6, "factr": 0.0},
    ),
    "lbfgs_box": (LBFGSBoxAdapter, {}, {"kkt_tol": 1e-6}),
}
CLASSES = ("fr_ncg", "lbfgs", "lbfgs_box")


class Problem(NamedTuple):
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    lb: np.ndarray
    start: np.ndarray
    x: np.ndarray | None = None
    kind: str = "scalar"


def convex_problem(case, kind="scalar"):
    """Eigenvalues of ``A`` in [1.4, 2.6]. The box problem has the active set ``PATTERN`` and
    multipliers of at least 1; in every split the first of several ranks owns no free entry."""
    comps = {"scalar": 1, "vector": 2, "matrix": 4}[kind]
    rng = np.random.default_rng(20261227)
    n = N * comps
    s = rng.uniform(-1.0, 1.0, (n, n))
    a = 0.6 / n * 0.5 * (s + s.T)
    np.fill_diagonal(a, 2.0)
    lb = rng.uniform(0.05, 0.2, n)
    x = rng.uniform(0.4, 0.7, n)
    b = a @ x
    if case == "lbfgs_box":
        letters = np.array(list(PATTERN))
        x = np.where(letters == "L", lb, np.where(letters == "U", 1.0, x))
        sign = np.where(letters == "L", 1.0, np.where(letters == "U", -1.0, 0.0))
        b = a @ x - sign * rng.uniform(1.0, 1.5, n)
    return Problem(a, b, np.zeros(n), lb, lb, x, kind)


def concave_and_convex(c=1.0):
    """Entry ``i < 3``: ``-x^2 / 2 + c x^4 / 4`` from 0.1. The others: ``x^2 / 4 - 0.05 x`` from 0,
    with the minimum at 0.1."""
    first = np.arange(N) < 3
    return Problem(
        np.diag(np.where(first, -1.0, 0.5)),
        np.where(first, 0.0, 0.05),
        np.where(first, c, 0.0),
        np.zeros(N),
        np.where(first, 0.1, 0.0),
    )


class RankSolve:
    """One rank's fields, space and solver. Calling it runs the solve.

    ``rows=None`` is the whole problem without ghosts: the serial solve, or with a
    ``provider`` a solve on a space that owns every entry. Everything is allocated here,
    because the emulated ranks run in threads and Taichi allocates on the main thread.
    """

    def __init__(
        self,
        problem,
        case,
        *,
        world=None,
        rank=0,
        rows=None,
        provider=None,
        dtype=ti.f64,
        solver_dtype=None,
        mode="kahan",
        borrow_mask=False,
        ctor=None,
        poison_after=None,
        use_ad=False,
        replace=None,
        closures=None,
        **options,
    ):
        cls, case_ctor, case_options = CASES[case]
        self.problem, self.world, self.rank = problem, world, rank
        self.boxed = cls is LBFGSBoxAdapter
        self.np_dtype = np.float32 if dtype == ti.f32 else np.float64
        self.dtype, self.calls, self.poison_after = dtype, 0, poison_after
        kind = problem.kind
        self.component_shape = {"scalar": (), "vector": (2,), "matrix": (2, 2)}[kind]
        comps = int(np.prod(self.component_shape))
        points = len(problem.b) // comps
        ghosts = 0 if rows is None else 1
        lo, hi = (0, points) if rows is None else rows
        size = hi - lo + 2 * ghosts + (1 if rank > 0 else 0)
        self.size = size
        self.rows, self.sel = slice(lo * comps, hi * comps), slice(ghosts, ghosts + hi - lo)
        self.layout = NonlinLayout(ndim=1, dims=(size,), kind=kind, vec_dim=2, mat_dim=2)
        self.provider = provider
        self.space = None
        if provider is not None:
            owned = None if rows is None else ((self.sel.start, self.sel.stop),)
            if borrow_mask:
                owned = ti.field(ti.i32, shape=size)
                mask = np.zeros(size, dtype=np.int32)
                mask[self.sel] = 1
                owned.from_numpy(mask)
            self.space = CollectiveSpace(self.layout, owned, provider, dtype=dtype)

        self.x, self.g, self.lb = (
            self.field(v) for v in (problem.start, np.zeros_like(problem.b), problem.lb)
        )
        self.loss = ti.field(dtype, shape=())
        # ``replace[name](size)`` is a wrong field in place of the one that the problem needs.
        for name, make in (replace or {}).items():
            setattr(self, name, make(size))
        self.options = {**case_options, **options}
        self.solver = cls(
            self.layout,
            dtype=dtype if solver_dtype is None else solver_dtype,
            reduction_mode=mode,
            space=self.space,
            **{**case_ctor, **(ctor or {})},
        )
        self.solver.finalize()
        closures = {"eval_objective": self.energy, "eval_gradient": self.gradient} | (
            closures or {}
        )
        self.solver.set_objective(**closures, use_ad=use_ad)

    def field(self, values):
        """A field with the owned part of the global ``values`` and NaN elsewhere."""
        if self.component_shape == ():
            f = ti.field(self.dtype, shape=self.size)
        elif len(self.component_shape) == 1:
            f = ti.Vector.field(2, self.dtype, shape=self.size)
        else:
            f = ti.Matrix.field(2, 2, self.dtype, shape=self.size)
        self.store(f, np.asarray(values, dtype=np.float64)[self.rows])
        return f

    def store(self, f, owned):
        out = np.full((self.size, *self.component_shape), np.nan)
        out[self.sel] = owned.reshape(out[self.sel].shape)
        f.from_numpy(out.astype(self.np_dtype))

    def owned(self, f):
        return f.to_numpy()[self.sel].astype(np.float64).ravel()

    def gather(self, f):
        """The global array of a field: a collective on several ranks."""
        own = self.owned(f)
        return own if self.world is None else np.concatenate(self.world.allgather(self.rank, own))

    def gathered_x(self):
        self.calls += 1
        return self.gather(self.x)

    def energy(self):
        p, full = self.problem, self.gathered_x()
        x, rows = full[self.rows], self.rows
        share = x * (0.5 * (p.a[rows] @ full) - p.b[rows]) + 0.25 * p.c[rows] * x**4
        value = float(share.sum())
        if self.poison_after is not None and self.calls > self.poison_after:
            value = np.nan
        self.loss[None] = value

    def gradient(self):
        p, full = self.problem, self.gathered_x()
        x, rows = full[self.rows], self.rows
        self.store(self.g, p.a[rows] @ full - p.b[rows] + p.c[rows] * x**3)

    def __call__(self):
        args = (self.x, self.g, self.loss, *((self.lb,) if self.boxed else ()))
        info = self.solver.solve(*args, **self.options)
        return {"info": info, "x": self.owned(self.x), "log": getattr(self.provider, "log", None)}


def rank_solves(split, problem, case, *, per_rank=None, provider=None, **kw):
    """The rank programs of one split; ``per_rank[r]`` holds arguments of rank ``r`` only."""
    rows = SPLITS[split]
    world = LockstepWorld(len(rows))
    provider = provider or (lambda world, r: InputRecording(world.reductions(r)))
    per_rank = per_rank or {}
    solves = [
        RankSolve(
            problem,
            **{"case": case, **kw, **per_rank.get(r, {})},
            world=world,
            rank=r,
            rows=rows[r],
            provider=provider(world, r),
        )
        for r in range(len(rows))
    ]
    ti.sync()  # allocates the fields given by shape on this thread
    return world, solves


def outcomes(world, solves):
    """What each rank returned or raised; a rank that raises does not stop the others."""

    def caught(solve):
        def run():
            try:
                return solve()
            except Exception as exc:
                return exc

        return run

    return world.run([caught(s) for s in solves])


def check_same_path(results):
    infos = [repr(r["info"]) for r in results]
    assert all(i == infos[0] for i in infos), infos
    logs = [reduced_bits(r["log"]) for r in results]
    assert all(log == logs[0] for log in logs), "ranks saw different reduced values"
    # One rank never calls its provider.
    assert bool(results[0]["log"]) == (len(results) > 1)


def gathered(results):
    return np.concatenate([r["x"] for r in results])


def iterations(info):
    return info.get("iterations", info.get("iters"))


def check_against_serial(results, serial, rtol=1e-10):
    """The same decisions, and the same iterate to rounding."""
    info, expected = results[0]["info"], serial["info"]
    assert info["status"] == expected["status"]
    assert iterations(info) == iterations(expected)
    for key in ("energy_evals", "gradient_evals", "skipped_pairs", "n_active", "total_ls_iters"):
        assert info.get(key) == expected.get(key)
    if info.get("history"):
        for key in ("alpha", "restart_reason", "ls_iters"):
            assert [h[key] for h in info["history"]] == [h[key] for h in expected["history"]]
    assert excess(gathered(results), serial["x"], rtol) <= 1.0


# --------------------------------------------------------------------------
# The solution and the path
# --------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["one", "two", "three", "three_with_empty"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_every_rank_takes_the_serial_path_to_the_minimum(case, split):
    problem = convex_problem(case)
    world, solves = rank_solves(split, problem, case)
    results = world.run(solves)
    check_same_path(results)
    assert results[0]["info"]["status"] == "converged"
    # The smallest eigenvalue is above 1, so a gradient of 1e-6 bounds the error.
    assert np.abs(gathered(results) - problem.x).max() <= 1e-6
    ctor = {} if case == "fr_ncg" else {"history_backend": "host"}
    check_against_serial(results, RankSolve(problem, case, ctor=ctor)())
    if case == "lbfgs_box":
        x = gathered(results)
        letters = np.array(list(PATTERN))
        assert np.array_equal(x[letters == "L"], problem.lb[letters == "L"])
        assert np.all(x[letters == "U"] == 1.0)
        assert results[0]["info"]["n_active"] == 4


@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.parametrize("kind", ["vector", "matrix"])
@pytest.mark.parametrize("case", ["fr_ncg", "lbfgs", "lbfgs-wolfe"])
def test_vector_and_matrix_unknowns(case, kind, mode):
    problem = convex_problem(case, kind)
    world, solves = rank_solves("three_with_empty", problem, case, mode=mode)
    results = world.run(solves)
    check_same_path(results)
    assert results[0]["info"]["status"] == "converged"
    assert np.abs(gathered(results) - problem.x).max() <= 1e-6


F32_OPTIONS = {
    "fr_ncg": {"tol": 1e-3},
    "lbfgs": {"tol": 1e-3},
    "lbfgs_box": {"kkt_tol": 1e-3},
}


@pytest.mark.parametrize("loss", [ti.f32, ti.f64], ids=["f32-loss", "f64-loss"])
@pytest.mark.parametrize("case", CLASSES)
def test_f32_fields(taichi_suite_init, case, loss):
    """The energy may be wider than the fields."""
    taichi_suite_init(default_fp=ti.f32)
    problem = convex_problem(case)
    options = {**F32_OPTIONS[case], "replace": {"loss": lambda size: ti.field(loss, shape=())}}
    world, solves = rank_solves("three_with_empty", problem, case, dtype=ti.f32, **options)
    results = world.run(solves)
    check_same_path(results)
    assert results[0]["info"]["status"] == "converged"
    assert np.abs(gathered(results) - problem.x).max() <= 1.1e-3


@pytest.mark.parametrize("case", CLASSES)
def test_a_borrowed_mask_gives_the_owned_entries(case):
    problem = convex_problem(case)
    results = []
    for borrow_mask in (False, True):
        world, solves = rank_solves("three_with_empty", problem, case, borrow_mask=borrow_mask)
        results.append(world.run(solves))
        check_same_path(results[-1])
    box, mask = results
    assert gathered(box).tobytes() == gathered(mask).tobytes()
    assert repr(box[0]["info"]) == repr(mask[0]["info"])


def three_eigenvalues():
    """``A`` has the eigenvalues 1, 4 and 9, so CG ends after three steps from any start."""
    a = np.array([1.0, 4.0, 9.0, 1.0, 4.0, 9.0, 4.0])
    zero = np.zeros(N)
    b = np.array([1.0, -2.0, 3.0, 2.0, 1.0, -1.0, 0.5])
    return Problem(np.diag(a), b, zero, zero, zero, b / a)


@pytest.mark.parametrize("split", [None, "one", "three_four", "three_with_empty"])
@pytest.mark.parametrize("restart", [10, 2])
def test_fletcher_reeves_with_exact_steps_is_linear_cg(restart, split):
    """Without a restart CG needs three steps. With one every second step, the step after a
    restart must divide by the gradient norm at that restart."""
    problem = three_eigenvalues()
    steps = 3 if restart == 10 else 8
    expected = conjugate_gradients(
        problem.a, problem.b, problem.start, restart=restart, tol=1e-6, max_iters=8
    )
    assert len(expected) == steps
    options = {"ctor": {"restart_period": restart}, "max_iters": 8}
    if split is None:
        world, solves = None, [RankSolve(problem, "fr_ncg", **options)]
    else:
        world, solves = rank_solves(split, problem, "fr_ncg", **options)
    iterates = [take_exact_steps(s.solver, problem.a, s.gather) for s in solves]
    results = [solves[0]()] if world is None else world.run(solves)
    if split is not None:
        check_same_path(results)
    info = results[0]["info"]
    assert info["iters"] == steps
    assert info["status"] == ("converged" if restart == 10 else "max_iters")
    for own in iterates:
        np.testing.assert_allclose(own, expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(gathered(results), expected[-1], rtol=0.0, atol=1e-12)


def test_a_restart_step_reduces_the_gradient_norm_once():
    """Along ``-g`` the slope is ``-||g||^2``. With the exact step an iteration then sums over the
    ranks three times: the energy, that norm and the norm of the new gradient."""
    problem = three_eigenvalues()

    def sums(iterations):
        options = {"ctor": {"restart_period": 1}, "max_iters": iterations, "tol": 0.0}
        world, solves = rank_solves("three_with_empty", problem, "fr_ncg", **options)
        for s in solves:
            take_exact_steps(s.solver, problem.a, s.gather)
        results = world.run(solves)
        check_same_path(results)
        assert [h["restarted"] for h in results[0]["info"]["history"]] == [True] * iterations
        return sum(entry[0] == "sum" for entry in results[0]["log"])

    assert sums(5) - sums(2) == 3 * 3


@pytest.mark.parametrize(("tol", "status"), [(1e-6, "max_iters"), (1e3, "converged")])
@pytest.mark.parametrize("split", ["one", "three_with_empty"])
def test_an_lbfgs_solve_without_iterations_returns_the_start(split, tol, status):
    problem = convex_problem("lbfgs")
    world, solves = rank_solves(split, problem, "lbfgs", max_iters=0, tol=tol)
    results = world.run(solves)
    check_same_path(results)
    x = problem.start
    g = problem.a @ x - problem.b
    info = results[0]["info"]
    assert (info["status"], info["iters"]) == (status, 0)
    assert info["f"] == pytest.approx(0.5 * x @ (g - problem.b), rel=1e-12)
    assert info["grad_norm"] == pytest.approx(np.linalg.norm(g), rel=1e-12)
    assert np.array_equal(gathered(results), x)


# --------------------------------------------------------------------------
# Decisions that one rank's own values would take differently
# --------------------------------------------------------------------------


def two_stiffnesses():
    """``A`` is 1.1 on the first rank and 0.1 on the second, the first gradient -1 everywhere."""
    a = np.array([1.1] * 3 + [0.1] * 4)
    zero = np.zeros(N)
    return Problem(np.diag(a), np.ones(N), zero, zero, zero, 1.0 / a)


def test_a_direction_that_descends_on_one_rank_only_is_kept_on_every_rank():
    """The first step has length 1, which leaves the gradient entries 0.1 on the first rank and
    -0.9 on the second. The direction ``-g + beta d`` of the second step has ``beta = (3 * 0.01 +
    4 * 0.81) / 7``, so ``g.d`` is positive on the first rank and negative on the second and in
    sum."""
    problem = two_stiffnesses()
    world, solves = rank_solves("three_four", problem, "fr_ncg", max_iters=4)
    slopes = [[] for _ in solves]
    for solve, own in zip(solves, slopes, strict=True):

        def spy(out, x, y, solve=solve, own=own, plain=solve.solver.dot_into):
            plain(out, x, y)
            if out is solve.solver.g_dot_d:
                own.append((float(solve.owned(x) @ solve.owned(y)), float(out[None])))

        solve.solver.dot_into = spy
    results = world.run(solves)
    check_same_path(results)
    history = results[0]["info"]["history"]
    assert history[1]["beta"] == pytest.approx(3.27 / 7.0, rel=1e-12)
    assert [h["restart_reason"] for h in history[:3]] == ["first_iter", None, None]
    # A restart takes its slope from the norm, so the second step makes the first of these.
    (stiff, total), (soft, _) = slopes[0][0], slopes[1][0]
    assert stiff > 0.0 > total
    assert soft < 0.0
    check_against_serial(results, RankSolve(problem, "fr_ncg", max_iters=4)())


@pytest.mark.parametrize("case", ["fr_ncg", "lbfgs"])
def test_a_step_that_one_rank_would_accept_is_halved_on_every_rank(case):
    """Per entry a step ``a`` along ``-g`` changes the energy by ``-a + a^2 A / 2``. Step 4 gives
    3 * 4.8 - 4 * 3.2 > 0 although the share of the second rank falls; step 2 gives
    3 * 0.2 - 4 * 1.8 < 0 although that of the first rank rises."""
    problem = two_stiffnesses()
    ctor = {"alpha_init" if case == "fr_ncg" else "alpha0": 4.0}
    world, solves = rank_solves("three_four", problem, case, ctor=ctor, max_iters=1)
    results = world.run(solves)
    check_same_path(results)
    assert gathered(results) == pytest.approx(np.full(N, 2.0), rel=1e-12)
    # Sums with one lane: (global, own). The trials at steps 4 and 2 start from zero energy.
    energies = [np.array([4.8, -3.2]) * [3, 4], np.array([0.2, -1.8]) * [3, 4]]
    for shares in energies:
        for rank, result in enumerate(results):
            seen = [e for e in result["log"] if e[0] == "sum" and len(e[1]) == 1]
            assert any(
                e[1][0] == pytest.approx(shares.sum(), rel=1e-12)
                and e[2][0] == pytest.approx(shares[rank], rel=1e-12)
                for e in seen
            )


def spy_on_pairs(solve):
    """``(own s.y, global s.y, accepted)`` of every curvature pair of an L-BFGS solve."""
    solver, pairs = solve.solver, []
    plain = solver._update_history

    def update(s, y):
        own = float(solve.owned(s) @ solve.owned(y))
        plain(s, y)
        pairs.append((own, float(solver.sTy[None]), int(solver.curvature_ok_flag[None])))

    solver._update_history = update
    return pairs


def test_a_curvature_pair_rejected_in_sum_is_rejected_on_every_rank():
    """The first step goes along ``-g`` with length 1. The energy of the first rank is concave
    there, ``s.y = -0.0091`` per entry; that of the second is convex, 0.00125 per entry, so it
    would store the pair on its own."""
    problem = concave_and_convex()
    kw = {"ctor": {"history_backend": "host"}}
    world, solves = rank_solves("three_four", problem, "lbfgs", **kw)
    pairs = [spy_on_pairs(s) for s in solves]
    results = world.run(solves)
    check_same_path(results)
    serial = RankSolve(problem, "lbfgs", **kw)
    serial_pairs = spy_on_pairs(serial)
    check_against_serial(results, serial())
    x = np.where(np.arange(N) < 3, 1.0, 0.1)
    assert np.abs(gathered(results) - x).max() <= 3e-6

    flags = [p[2] for p in serial_pairs]
    assert 0 in flags and 1 in flags
    assert all([p[2] for p in own] == flags for own in pairs)
    assert [p[1] for p in pairs[0]] == pytest.approx([p[1] for p in serial_pairs], rel=1e-6)
    concave, convex = pairs[0][0], pairs[1][0]
    assert concave[1] == convex[1] < 0.0 < convex[0]
    assert convex[0] == pytest.approx(4 * 0.00125, rel=1e-12)


def test_the_box_solver_skips_the_pair_that_only_one_rank_would_store():
    """Without the quartic term the first three entries are concave and end at the upper bound."""
    problem = concave_and_convex(c=0.0)
    kw = {"ctor": {"history_backend": "host"}}
    world, solves = rank_solves("three_four", problem, "lbfgs_box", **kw)
    results = world.run(solves)
    check_same_path(results)
    check_against_serial(results, RankSolve(problem, "lbfgs_box", **kw)())
    info = results[0]["info"]
    assert info["status"] == "converged"
    assert info["skipped_pairs"] >= 1
    x = gathered(results)
    assert np.all(x[:3] == 1.0)
    assert np.abs(x[3:] - 0.1).max() <= 3e-6
    # The triple (s.y, y.y, s.s) of the first pair: negative in sum, positive on the second rank.
    # The first sum of three is that of the natural map of the start.
    _, first, *_ = (e for e in results[1]["log"] if e[0] == "sum" and len(e[1]) == 3)
    assert first[1][0] < 0.0 < first[2][0]


def test_the_natural_map_is_that_of_the_whole_problem():
    problem = convex_problem("lbfgs_box")
    world, solves = rank_solves("three_with_empty", problem, "lbfgs_box")
    rng = np.random.default_rng(3)
    x, g = rng.uniform(0.2, 1.0, N), rng.standard_normal(N)
    fields = [(s.field(x), s.field(g)) for s in solves]
    values = world.run(
        [
            # The solve before it sets the upper bound.
            lambda s=s, f=f: (s(), s.solver.natural_map_residual(*f, s.lb, 2.0))[1]
            for s, f in zip(solves, fields, strict=True)
        ]
    )
    expected = np.abs(x - np.clip(x - g / 2.0, problem.lb, 1.0)).max()
    assert values == [values[0]] * world.size
    assert values[0] == pytest.approx(expected, rel=1e-14)


def test_the_two_norm_of_the_natural_map_covers_every_rank():
    problem = convex_problem("lbfgs_box")
    options = {"kkt_tol": 1.0, "kkt_l2_tol": 1e-6}
    world, solves = rank_solves("three_with_empty", problem, "lbfgs_box", **options)
    results = world.run(solves)
    serial = RankSolve(problem, "lbfgs_box", **options)()
    found = [result["info"]["kkt_l2_history"] for result in results]
    assert found == [found[0]] * world.size
    assert found[0][0] == pytest.approx(serial["info"]["kkt_l2_history"][0], rel=1e-13)
    assert found[0][0] > found[0][-1] < 1e-6 and results[0]["info"]["converged"]


def short_field(size):
    return ti.field(ti.f64, shape=size - 1)


def one_vector_field(size):
    """One component per point, but not a scalar field."""
    return ti.Vector.field(1, ti.f64, shape=size)


def f32_field(size):
    return ti.field(ti.f32, shape=size)


@pytest.mark.parametrize(
    ("position", "make"),
    [
        (0, short_field),
        (1, lambda size: None),
        (1, one_vector_field),
        (2, short_field),
        (2, f32_field),
    ],
    ids=["short x", "no g", "vector g", "short lb", "f32 lb"],
)
def test_the_natural_map_refuses_a_wrong_field_of_one_rank_on_every_rank(position, make):
    problem = convex_problem("lbfgs_box")
    world, solves = rank_solves("two", problem, "lbfgs_box")
    fields = [[s.field(problem.start), s.field(np.ones(N)), s.lb] for s in solves]
    fields[1][position] = make(solves[1].size)
    ti.sync()
    peer, own = outcomes(
        world,
        [
            # The solve before it sets the upper bound.
            lambda s=s, f=f: (s(), s.solver.natural_map_residual(*f, 2.0))[1]
            for s, f in zip(solves, fields, strict=True)
        ],
    )
    assert [s.calls > 0 for s in solves] == [True, True]
    assert type(peer) is type(own) is CollectiveFailure
    assert "failed on a peer rank" in str(peer)
    what = "have the solver's dtype" if make is f32_field else "be a Taichi field"
    assert f"{('x', 'g', 'lb')[position]} must {what}" in str(own)


def test_the_default_restart_period_counts_every_rank():
    world = LockstepWorld(2)
    layout = NonlinLayout(ndim=1, dims=(132,), kind="scalar")
    boxes = (((1, 101),), ((1, 131),))
    solvers = [
        FRNCGOptimizer(layout, space=CollectiveSpace(layout, boxes[r], world.reductions(r)))
        for r in range(2)
    ]
    for solver in solvers:
        solver.finalize()
    ti.sync()
    assert world.run([s._restart_every for s in solvers]) == [23, 23]


# --------------------------------------------------------------------------
# One rank, and the device route
# --------------------------------------------------------------------------


@pytest.mark.bit_identity
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32], ids=["f64", "f32"])
@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_one_rank_that_owns_every_entry_gives_the_serial_bits(taichi_suite_init, case, mode, dtype):
    # One thread fixes the order of the atomic sums.
    taichi_suite_init(default_fp=dtype, cpu_max_num_threads=1)
    problem = convex_problem(case)
    serial = RankSolve(problem, case, mode=mode, dtype=dtype)()
    provider = CountingReductions()
    spaced = RankSolve(problem, case, mode=mode, dtype=dtype, provider=provider)
    result = spaced()
    assert repr(result["info"]) == repr(serial["info"])
    assert result["x"].tobytes() == serial["x"].tobytes()
    assert provider.calls == 0


NARROW = {"x": f32_field, "g": f32_field, "loss": lambda size: ti.field(ti.f32, shape=())}
NARROW_FIELDS = [(case, name) for case in CLASSES for name in NARROW]


@pytest.mark.parametrize(
    ("case", "name", "make"),
    [
        *((case, name, NARROW[name]) for case, name in NARROW_FIELDS),
        ("lbfgs_box", "lb", f32_field),
    ],
)
def test_one_rank_that_owns_every_entry_refuses_a_narrower_field(case, name, make):
    """An f64 solver would round its values in it without a message."""
    problem, provider = convex_problem(case), CountingReductions()
    solve = RankSolve(problem, case, provider=provider, replace={name: make})
    with pytest.raises(ValueError, match=f"{name} must (have|not be narrower than) the solver's"):
        solve()
    assert (solve.calls, provider.calls) == (0, 0)


@pytest.mark.parametrize("name", sorted(NARROW))
@pytest.mark.parametrize("case", ["fr_ncg", "lbfgs"])
def test_a_direct_step_of_one_rank_refuses_a_narrower_field(case, name):
    problem = convex_problem(case)
    solve = RankSolve(problem, case, provider=CountingReductions(), replace={name: NARROW[name]})
    solver = solve.solver
    solver.x, solver.g, solver.loss = solve.x, solve.g, solve.loss
    with pytest.raises(ValueError, match=f"{name} must (have|not be narrower than) the solver's"):
        solver.step(*((0,) if case == "fr_ncg" else ()))
    assert solve.calls == 0


def test_the_natural_map_of_one_rank_refuses_a_narrower_field():
    problem = convex_problem("lbfgs_box")
    solve = RankSolve(problem, "lbfgs_box", provider=CountingReductions())
    solve()
    with pytest.raises(ValueError, match="lb must have the solver's dtype"):
        solve.solver.natural_map_residual(solve.x, solve.g, f32_field(solve.size), 2.0)


@pytest.mark.bit_identity
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_device_route_gives_the_bits_of_the_host_route(case):
    problem = convex_problem(case)
    world, solves = rank_solves("three_with_empty", problem, case)
    host = world.run(solves)
    world, solves = rank_solves("three_with_empty", problem, case, provider=DeviceRankReductions)
    device = world.run(solves)
    for a, b in zip(host, device, strict=True):
        assert repr(a["info"]) == repr(b["info"])
        assert a["x"].tobytes() == b["x"].tobytes()
    # The agreement of the space and that of the solve are the only reductions of host values.
    assert [s.provider.host for s in solves] == [["sum", "max"]] * world.size


# --------------------------------------------------------------------------
# Refusals and failures, on every rank
# --------------------------------------------------------------------------


@pytest.mark.parametrize("clean", [0, 4])
@pytest.mark.parametrize(
    ("case", "status"),
    [("fr_ncg", "line_search_failed"), ("lbfgs", "line_search_failed"), ("lbfgs_box", "nonfinite")],
)
def test_an_energy_that_fails_on_one_rank_ends_every_rank(case, status, clean):
    options = {"stop_on_nonfinite_trial": True} if case == "lbfgs_box" else {}
    world, solves = rank_solves(
        "three_with_empty",
        convex_problem(case),
        case,
        per_rank={2: {"poison_after": clean}},
        **options,
    )
    results = world.run(solves)
    check_same_path(results)
    assert results[0]["info"]["status"] == status


def test_a_nonfinite_start_on_one_rank_stops_the_box_solver_on_every_rank():
    problem = convex_problem("lbfgs_box")
    start = problem.start.copy()
    start[-1] = np.nan
    world, solves = rank_solves("three_with_empty", problem._replace(start=start), "lbfgs_box")
    results = world.run(solves)
    check_same_path(results)
    assert results[0]["info"]["status"] == "nonfinite"
    assert [s.calls for s in solves] == [0] * world.size


@pytest.mark.parametrize("case", ["lbfgs", "lbfgs_box"])
@pytest.mark.parametrize("ranks", [(0, 1), (1,)], ids=["all", "one"])
def test_the_device_history_is_refused_by_name_on_every_rank(case, ranks):
    per_rank = {r: {"ctor": {"history_backend": "device"}} for r in ranks}
    world, solves = rank_solves("two", convex_problem(case), case, per_rank=per_rank)
    results = outcomes(world, solves)
    assert [type(r) for r in results] == [DistributedReductionsUnsupported] * 2
    assert "history_backend='device' is not qualified" in str(results[1])
    assert [s.calls for s in solves] == [0, 0]


@pytest.mark.parametrize("case", ["lbfgs", "lbfgs_box"])
def test_the_history_is_on_the_host_where_the_space_owns_a_part(case):
    require_device_history()
    problem = convex_problem(case)
    assert RankSolve(problem, case).solver.history_backend == "device"
    whole = RankSolve(problem, case, provider=CountingReductions())
    assert whole.solver.history_backend == "device"
    for split in ("one", "two"):
        _, solves = rank_solves(split, problem, case)
        assert {s.solver.history_backend for s in solves} == {"host"}
    with pytest.raises(DistributedReductionsUnsupported, match="history_backend='device'"):
        rank_solves("one", problem, case, ctor={"history_backend": "device"})


@pytest.mark.parametrize("case", CLASSES)
def test_automatic_differentiation_is_refused_on_every_rank(case):
    world, solves = rank_solves("two", convex_problem(case), case, use_ad=True)
    for exc in outcomes(world, solves):
        assert type(exc) is DistributedReductionsUnsupported
        assert "use_ad=True" in str(exc)


@pytest.mark.parametrize("case", CLASSES)
def test_a_direct_step_is_refused_on_every_rank(case):
    world, solves = rank_solves("two", convex_problem(case), case)
    args = (0,) if case == "fr_ncg" else ()
    for exc in outcomes(world, [lambda s=s: s.solver.step(*args) for s in solves]):
        assert type(exc) is DistributedReductionsUnsupported
        assert "direct step()" in str(exc)


@pytest.mark.parametrize(
    ("case", "other", "message"),
    [
        ("fr_ncg", {"tol": 1e-5}, "ranks disagree on tol"),
        ("fr_ncg", {"ctor": {"restart_period": 5}}, "restart_period"),
        ("fr_ncg", {"case": "lbfgs"}, "solver class"),
        ("lbfgs", {"factr": 1.0}, "ranks disagree on factr"),
        ("lbfgs", {"ctor": {"history_size": 3}}, "ranks disagree on history_size"),
        ("lbfgs", {"case": "lbfgs-wolfe"}, "ranks disagree on line_search"),
        ("lbfgs_box", {"ub": 0.9}, "ranks disagree on ub"),
        ("lbfgs_box", {"ctor": {"eps_active": 0.1}}, "ranks disagree on eps_active"),
        ("lbfgs_box", {"mode": "pairwise"}, "ranks disagree on reduction_mode"),
    ],
)
def test_ranks_with_different_options_fail_together_before_any_work(case, other, message):
    world, solves = rank_solves("two", convex_problem(case), case, per_rank={1: other})
    for exc in outcomes(world, solves):
        assert type(exc) is CollectiveFailure
        assert message in str(exc)
    assert [s.calls for s in solves] == [0, 0]


@pytest.mark.parametrize(
    ("case", "wrong", "message"),
    [
        ("fr_ncg", {"ctor": {"line_search": "wolfe"}}, "Only Armijo"),
        ("fr_ncg", {"log_every": 0}, "log_every"),
        ("fr_ncg", {"solver_dtype": ti.f32}, "dtype differ"),
        ("fr_ncg", {"max_iters": 200.0}, "max_iters must be an integer"),
        (
            "fr_ncg",
            {"replace": {"x": short_field}},
            "x must be a Taichi field with the solver's dims",
        ),
        ("fr_ncg", {"replace": {"x": one_vector_field}}, "x must be a Taichi field"),
        ("lbfgs", {"replace": {"g": one_vector_field}}, "g must be a Taichi field"),
        ("lbfgs_box", {"replace": {"lb": one_vector_field}}, "lb must be a Taichi field"),
        ("fr_ncg", {"replace": {"x": f32_field}}, "x must have the solver's dtype"),
        ("lbfgs", {"replace": {"g": f32_field}}, "g must have the solver's dtype"),
        ("lbfgs_box", {"replace": {"lb": f32_field}}, "lb must have the solver's dtype"),
        (
            "lbfgs",
            {"replace": {"loss": lambda size: ti.field(ti.f32, shape=())}},
            "loss must not be narrower",
        ),
        ("lbfgs", {"replace": {"loss": lambda size: None}}, "loss must be a 0-d scalar"),
        (
            "lbfgs",
            {"replace": {"loss": lambda size: ti.field(ti.f64, 1)}},
            "loss must be a 0-d scalar",
        ),
        (
            "lbfgs",
            {"replace": {"loss": lambda size: ti.Vector.field(1, ti.f64, shape=())}},
            "loss must be a 0-d scalar",
        ),
        ("fr_ncg", {"verbose": np.array([1, 2])}, "truth value"),
        ("lbfgs", {"verbose": np.array([1, 2])}, "truth value"),
        ("lbfgs_box", {"verbose": np.array([1, 2])}, "truth value"),
        ("lbfgs_box", {"reset_history": np.array([1, 2])}, "reset_history must be a number"),
        ("fr_ncg", {"closures": {"eval_gradient": 5}}, "eval_gradient must be callable"),
        ("lbfgs", {"closures": {"eval_gradient": 5}}, "eval_gradient must be callable"),
        ("lbfgs_box", {"closures": {"eval_objective": 5}}, "eval_objective must be callable"),
        ("lbfgs", {"mode": "exact"}, "unknown reduction_mode"),
        ("lbfgs", {"ctor": {"history_backend": "disk"}}, "unknown history_backend"),
        ("lbfgs", {"ctor": {"history_size": 0}}, "history_size must be"),
        ("lbfgs_box", {"residual_scale": -1.0}, "residual_scale must be > 0"),
        ("lbfgs_box", {"residual_scale": "stiff"}, "could not convert"),
        ("lbfgs_box", {"dtol": [1.0, 2.0]}, "dtol must be a number"),
        ("lbfgs_box", {"ctor": {"eps_active": "wide"}}, "could not convert"),
    ],
)
def test_a_wrong_argument_on_one_rank_fails_every_rank(case, wrong, message):
    world, solves = rank_solves("two", convex_problem(case), case, per_rank={1: wrong})
    peer, own = outcomes(world, solves)
    assert type(peer) is type(own) is CollectiveFailure
    assert "failed on a peer rank" in str(peer)
    assert message in str(own)
    assert [s.calls for s in solves] == [0, 0]


@pytest.mark.parametrize("case", ["fr_ncg", "lbfgs"])
def test_a_vector_field_in_place_of_a_matrix_field_fails_every_rank(case):
    """Four components per point either way."""
    wrong = {"replace": {"x": lambda size: ti.Vector.field(4, ti.f64, shape=size)}}
    world, solves = rank_solves("two", convex_problem(case, "matrix"), case, per_rank={1: wrong})
    peer, own = outcomes(world, solves)
    assert type(peer) is type(own) is CollectiveFailure
    assert "x must be a Taichi field" in str(own)
    assert [s.calls for s in solves] == [0, 0]


def test_a_solve_without_a_space_does_not_read_the_history_size(monkeypatch):
    """Only ranks compare it, and a read makes the host wait for the device."""
    solve = RankSolve(convex_problem("lbfgs_box"), "lbfgs_box", max_iters=0, reset_history=False)
    history_size, reads = solve.solver.m_size, []
    plain = type(history_size).__getitem__

    def spy(field, key):
        if field is history_size:
            reads.append(key)
        return plain(field, key)

    monkeypatch.setattr(type(history_size), "__getitem__", spy)
    assert solve()["info"]["status"] == "budget"
    assert reads == []


@pytest.mark.parametrize("cls", [CASES[c][0] for c in CLASSES])
def test_a_space_that_does_not_fit_is_refused_at_construction_on_one_rank(cls):
    layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
    other = CollectiveSpace(NonlinLayout(ndim=1, dims=(5,), kind="scalar"), dtype=ti.f64)
    with pytest.raises(ValueError, match="dims, kind, component shape or dtype differ"):
        cls(layout, space=other)
    with pytest.raises(TypeError, match="must be a CollectiveSpace"):
        cls(layout, space=object())


@pytest.mark.parametrize("cls", [CASES[c][0] for c in CLASSES])
def test_a_subclass_does_not_inherit_the_admission(cls):
    """A subclass may add a reduction, so it says itself that it routes them."""

    class Extended(cls):
        pass

    layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
    space = CollectiveSpace(layout, dtype=ti.f64, provider=ScalingReductions(2))
    with pytest.raises(DistributedReductionsUnsupported, match="Extended cannot run on 2 ranks"):
        Extended(layout, space=space)
