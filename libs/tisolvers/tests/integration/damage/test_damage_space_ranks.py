"""FISTA, PDAS-CG, PDAS-VI and the hybrid on emulated ranks through a ``CollectiveSpace``.

A dense box problem ``min 0.5 d.A d - b.d``, ``lb <= d <= 1``, is cut into the rows that each
rank owns (``_helpers.fake_ranks.LockstepWorld``). A rank stores its rows between two ghost
entries and, on all but the first rank, one padding entry. Every entry it does not own holds
NaN in the start, the bounds, the load and the operator output, so a reduction that read one
would poison the solve.

Oracle: the problem is built from its solution. ``A`` is symmetric with diagonal 2 and
off-diagonal row sums of at most 0.6, so its eigenvalues are in [1.4, 2.6]. The pattern says
which entries are on the lower bound (L), free (F) or on the upper bound (U), and the bound
entries get a multiplier of at least 1. For the scalar problem an enumeration of all ``3^7``
active sets confirms that it is the only KKT point. In every split of ``PATTERN`` the first of
several ranks owns no free entry, and in one split the second rank owns nothing.

Every rank must report the same diagnostics and see the same reduced values, bit for bit.

No ``from __future__ import annotations``: Taichi reads kernel annotations at runtime.
"""

import itertools
from typing import NamedTuple

import _helpers.fake_ranks as fake_ranks
import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import (
    CountingReductions,
    DeviceRankReductions,
    LockstepWorld,
    ScalingReductions,
)
from _helpers.krylov_ranks import InputRecording, excess, reduced_bits

from tisolvers.damage import (
    DamageLayout,
    FISTASolver,
    HybridDamageSolver,
    PDASCGSolver,
    PDASVISolver,
)
from tisolvers.linear import CGPCGSolver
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
    # Every rank stores its entries at the same local indices.
    "one_each": ((0, 1), (1, 2)),
    "halves": ((0, 64), (64, 128)),
}
# One letter per component, for two components: L, F and U meet at one point.
MIXED = "LFULFULLFFUFFL"
TIMES = ("wall_time", "fista_time", "pdas_time")

GRADIENT = {"max_iter": 400, "stop_units": "gradient"}
# name: (class, constructor options, solve options)
CASES = {
    "fista": (FISTASolver, {}, {**GRADIENT, "tol": 1e-12}),
    "fista-state": (FISTASolver, {}, {**GRADIENT, "tol": 0.0, "atol_state": 1e-12}),
    "fista-dtol": (FISTASolver, {}, {**GRADIENT, "tol": 0.0, "dtol": 1e-13}),
    "fista-ub-field": (FISTASolver, {}, {**GRADIENT, "tol": 1e-12, "ub_field": 1.0}),
    # 2.7 is above every eigenvalue of ``A``.
    "fista-metric": (FISTASolver, {}, {**GRADIENT, "tol": 1e-12, "diagonal_majorizer": 2.7}),
    "pdas_cg": (PDASCGSolver, {}, {"tol_cg": 1e-13}),
    "pdas_cg-state": (PDASCGSolver, {}, {"tol_cg": 1e-13, "atol_state": 1e-10}),
    "pdas_vi-cg": (PDASVISolver, {}, {"tol_pdas": 1e-10, "inner_rtol": 1e-12}),
    "pdas_vi-minres": (
        PDASVISolver,
        {"inner_method": "minres"},
        {"tol_pdas": 1e-10, "inner_rtol": 1e-12},
    ),
    "pdas_vi-gmres": (
        PDASVISolver,
        {"inner_method": "gmres"},
        {"tol_pdas": 1e-10, "inner_rtol": 1e-12},
    ),
    "pdas_vi-state": (PDASVISolver, {}, {"atol_state": 1e-10, "inner_rtol": 1e-12}),
    "hybrid": (HybridDamageSolver, {}, {"fista_iters": 10, "pdas_tol": 1e-12, "cg_tol": 1e-13}),
}
# One case per class.
CLASSES = ("fista", "pdas_cg", "pdas_vi-cg", "hybrid")
FIELD_OPTIONS = ("ub_field", "diagonal_majorizer")


class Problem(NamedTuple):
    a: np.ndarray
    b: np.ndarray
    lb: np.ndarray
    x: np.ndarray
    comps: int


def box_problem(pattern=PATTERN, comps=1):
    """The problem whose solution has ``pattern``, one letter per point or per component."""
    rng = np.random.default_rng(20261227)
    n = N * comps
    s = rng.uniform(-1.0, 1.0, (n, n))
    a = 0.6 / n * 0.5 * (s + s.T)
    np.fill_diagonal(a, 2.0)
    kind = np.repeat(list(pattern), n // len(pattern))
    lb = rng.uniform(0.05, 0.2, n)
    x = np.where(kind == "L", lb, np.where(kind == "U", 1.0, rng.uniform(0.4, 0.7, n)))
    sign = np.where(kind == "L", 1.0, np.where(kind == "U", -1.0, 0.0))
    b = a @ x - sign * rng.uniform(1.0, 1.5, n)
    return Problem(a, b, lb, x, comps)


def kkt_points(p):
    """Every KKT point of the problem, by enumeration of the active sets."""
    points = []
    n = len(p.b)
    for sets in itertools.product("LFU", repeat=n):
        kind = np.array(sets)
        x = np.where(kind == "L", p.lb, 1.0)
        free = kind == "F"
        if free.any():
            rhs = p.b[free] - p.a[np.ix_(free, ~free)] @ x[~free]
            x[free] = np.linalg.solve(p.a[np.ix_(free, free)], rhs)
        g = p.a @ x - p.b
        inside = np.all(x[free] >= p.lb[free]) and np.all(x[free] <= 1.0)
        if inside and np.all(g[kind == "L"] >= 0.0) and np.all(g[kind == "U"] <= 0.0):
            points.append(x)
    return points


class RankSolve:
    """One rank's fields, space and solver. Calling it runs the solve.

    ``rows=None`` is the whole problem without ghosts: the serial solve, or with a
    ``provider`` a solve on a space that owns every entry, given as ``owned``. ``raw`` holds
    solve options that are passed as they are. Everything is allocated here, because the
    emulated ranks run in threads and Taichi allocates on the main thread.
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
        owned=None,
        raw=None,
        **options,
    ):
        cls, case_ctor, case_options = CASES[case]
        self.problem, self.world, self.rank = problem, world, rank
        self.np_dtype = np.float32 if dtype == ti.f32 else np.float64
        self.dtype, self.calls, self.poison_after = dtype, 0, poison_after
        comps = problem.comps
        points = len(problem.b) // comps
        ghosts = 0 if rows is None else 1
        lo, hi = (0, points) if rows is None else rows
        size = hi - lo + 2 * ghosts + (1 if rank > 0 else 0)
        self.rows, self.sel = slice(lo * comps, hi * comps), slice(ghosts, ghosts + hi - lo)
        self.shape = (size,) if comps == 1 else (size, comps)
        self.layout = (
            DamageLayout(ndim=1, dims=(size,), kind="scalar")
            if comps == 1
            else DamageLayout(ndim=1, dims=(size,), kind="vector", vec_dim=comps)
        )
        self.provider = provider
        self.space = None
        if provider is not None:
            owned = owned if rows is None else ((self.sel.start, self.sel.stop),)
            if borrow_mask:
                owned = ti.field(ti.i32, shape=size)
                mask = np.zeros(size, dtype=np.int32)
                mask[self.sel] = 1
                owned.from_numpy(mask)
            self.space = CollectiveSpace(self.layout, owned, provider, dtype=dtype)

        self.d, self.lb, self.b = (self.field(v) for v in (problem.lb, problem.lb, problem.b))
        self.options = {"verbose": 0, **case_options, **options}
        for key in FIELD_OPTIONS:
            if self.options.get(key) is not None:
                self.options[key] = self.field(np.broadcast_to(self.options[key], problem.b.shape))
        self.options.update(raw or {})
        ctor = {**case_ctor, **(ctor or {})}
        for made_here in ("inner_solver", "global_index"):
            if callable(ctor.get(made_here)):
                ctor[made_here] = ctor[made_here](self)
        self.solver = cls(
            self.layout,
            dtype=dtype if solver_dtype is None else solver_dtype,
            reduction_mode=mode,
            space=self.space,
            **ctor,
        )
        if cls is not HybridDamageSolver:
            self.solver.finalize()
        self.solver.set_operator(self.apply)
        self.solver.set_rhs(self.b)

    def field(self, values):
        """A field with the owned part of the global ``values`` and NaN elsewhere."""
        f = (
            ti.field(self.dtype, shape=self.shape[0])
            if len(self.shape) == 1
            else ti.Vector.field(self.shape[1], self.dtype, shape=self.shape[0])
        )
        self.store(f, np.asarray(values, dtype=np.float64)[self.rows])
        return f

    def store(self, f, owned):
        out = np.full(self.shape, np.nan)
        out[self.sel] = owned.reshape(out[self.sel].shape)
        f.from_numpy(out.astype(self.np_dtype))

    def owned(self, f):
        return f.to_numpy()[self.sel].astype(np.float64).ravel()

    def apply(self, y, x):
        """``y = A x`` on the owned rows, NaN elsewhere."""
        self.calls += 1
        full = self.owned(x)
        if self.world is not None:
            full = np.concatenate(self.world.allgather(self.rank, full))
        out = self.problem.a[self.rows] @ full
        if self.poison_after is not None and self.calls > self.poison_after:
            out[-1] = np.nan
        self.store(y, out)

    def __call__(self):
        info = self.solver.solve(self.d, self.lb, **self.options)
        return {
            "info": {k: v for k, v in info.items() if k not in TIMES},
            "d": self.owned(self.d),
            "log": getattr(self.provider, "log", None),
        }


def rank_solves(split, problem, case, *, per_rank=None, provider=None, **kw):
    """The rank programs of one split; ``per_rank[r]`` holds arguments of rank ``r`` only."""
    rows = SPLITS[split]
    world = LockstepWorld(len(rows))
    provider = provider or (lambda world, r: InputRecording(world.reductions(r)))
    per_rank = per_rank or {}
    return world, [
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
    return np.concatenate([r["d"] for r in results])


def is_converged(info):
    return info.get("converged", info.get("status") == "converged")


def iterations(info):
    return info.get("iterations", info.get("pdas_iters", info.get("pdas_iterations")))


def check_solution(results, problem, rtol=1e-10):
    info = results[0]["info"]
    assert is_converged(info), info
    d = gathered(results)
    assert excess(d, problem.x, rtol) <= 1.0
    # The natural residual of the whole problem, computed outside the solver.
    residual = d - np.clip(d - (problem.a @ d - problem.b), problem.lb, 1.0)
    assert np.abs(residual).max() <= 5.0 * rtol


def test_the_constructed_solution_is_the_only_kkt_point():
    problem = box_problem()
    points = kkt_points(problem)
    assert len(points) == 1
    np.testing.assert_allclose(points[0], problem.x, rtol=1e-12)
    for name in ("two", "three", "three_with_empty"):
        assert "F" not in PATTERN[slice(*SPLITS[name][0])]


# --------------------------------------------------------------------------
# The solution and the path
# --------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["one", "two", "three", "three_with_empty"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_every_rank_takes_the_same_path_to_the_kkt_point(case, split):
    problem = box_problem()
    world, solves = rank_solves(split, problem, case)
    results = world.run(solves)
    check_same_path(results)
    check_solution(results, problem)

    info = results[0]["info"]
    serial = RankSolve(problem, case)()["info"]
    # FISTA tests every 10 iterations; rounding may move its stop by one test.
    slack = 10 if case.startswith("fista") else 0
    assert abs(iterations(info) - iterations(serial)) <= slack
    if case.startswith("fista"):
        counts = (info["n_lower_active"], info["n_free"], info["n_upper_active"])
        assert counts == tuple(PATTERN.count(c) for c in "LFU")
    if case.startswith("pdas_vi"):
        assert info["free_dofs_history"] == serial["free_dofs_history"]


@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.parametrize("pattern", [PATTERN, MIXED], ids=["per_point", "per_component"])
@pytest.mark.parametrize("case", CLASSES)
def test_a_vector_problem_reaches_its_kkt_point_on_every_rank(case, pattern, mode):
    problem = box_problem(pattern, comps=2)
    world, solves = rank_solves("three_with_empty", problem, case, mode=mode)
    results = world.run(solves)
    check_same_path(results)
    check_solution(results, problem)


@pytest.mark.parametrize("case", CLASSES)
def test_a_problem_without_any_free_entry_ends_on_every_rank(case):
    problem = box_problem("LULULUL")
    world, solves = rank_solves("three", problem, case)
    results = world.run(solves)
    check_same_path(results)
    check_solution(results, problem)
    if case.startswith("pdas_vi"):
        assert results[0]["info"]["free_dofs_history"][-1] == 0


F32_OPTIONS = {
    "fista": {"tol": 1e-5},
    "pdas_cg": {"tol_cg": 1e-6},
    "pdas_vi-cg": {"tol_pdas": 1e-5, "inner_rtol": 1e-6, "inner_atol": 1e-7},
}


@pytest.mark.parametrize("case", sorted(F32_OPTIONS))
def test_f32_fields_reach_the_kkt_point_on_every_rank(taichi_suite_init, case):
    taichi_suite_init(default_fp=ti.f32)
    problem = box_problem()
    world, solves = rank_solves(
        "three_with_empty", problem, case, dtype=ti.f32, **F32_OPTIONS[case]
    )
    results = world.run(solves)
    check_same_path(results)
    # The stopping tolerances above are about 1e-5 in ``d``.
    check_solution(results, problem, rtol=2e-5)


@pytest.mark.parametrize("case", CLASSES)
def test_a_borrowed_mask_gives_the_owned_entries(case):
    problem = box_problem()
    world, solves = rank_solves("three_with_empty", problem, case, borrow_mask=True)
    results = world.run(solves)
    check_same_path(results)
    check_solution(results, problem)


@pytest.mark.parametrize("case", CLASSES)
def test_verbosity_may_differ_between_the_ranks(case):
    problem = box_problem()
    per_rank = {0: {"verbose": 2}, 1: {"verbose": 1}}
    world, solves = rank_solves("three", problem, case, per_rank=per_rank)
    results = world.run(solves)
    check_same_path(results)
    check_solution(results, problem)


# --------------------------------------------------------------------------
# Pseudo-random vectors
# --------------------------------------------------------------------------

# Eigenvalue 1 for a vector that is equal on both halves, 9 for one of opposite sign.
COUPLED = np.array([[5.0, -4.0], [-4.0, 5.0]])


def test_the_step_size_estimate_sees_a_mode_that_differs_between_the_ranks():
    """Each rank owns one entry, at the same local index. From equal starts the power iteration
    would stay in the eigenspace of 1, and a step of 1/1.1 diverges."""
    problem = Problem(COUPLED, np.array([1.0, 0.0]), np.zeros(2), np.array([5.0, 4.0]) / 9.0, 1)
    world, solves = rank_solves("one_each", problem, "fista")
    results = world.run(solves)
    check_same_path(results)
    assert results[0]["info"]["lipschitz"] == pytest.approx(1.1 * 9.0, rel=1e-6)
    check_solution(results, problem)


def test_the_operator_scale_sees_a_mode_that_differs_between_the_ranks():
    """With independent signs the scale is about ``sqrt((1 + 81) / 2)``, with equal ones 1."""
    n = 128
    half = np.full(n, 0.5)
    problem = Problem(np.kron(COUPLED, np.eye(n // 2)), half, np.zeros(n), half, 1)
    world, solves = rank_solves("halves", problem, "pdas_cg")
    results = world.run(solves)
    check_same_path(results)
    check_solution(results, problem)
    assert solves[0].solver._grad_scale[None] > 3.0


def first_index(solve):
    """The global index of local entry 0, which is a ghost."""
    return solve.rows.start - solve.sel.start


def index_field(solve):
    """The global index of every entry; the ghosts and the padding have none."""
    index = np.full(solve.shape[0], -1, dtype=np.int32)
    index[solve.sel] = np.arange(solve.rows.start, solve.rows.stop)
    field = ti.field(ti.i32, shape=solve.shape[0])
    field.from_numpy(index)
    return field


@pytest.mark.parametrize("split", ["one_each", "three_with_empty"])
@pytest.mark.parametrize("index", [first_index, index_field])
def test_with_global_indices_the_seeds_are_those_of_the_serial_solve(split, index):
    """Without them the two rows of ``COUPLED`` get opposite signs on two ranks and equal ones
    serially: a scale of 9 instead of 1, and with it another tie tolerance of the active set."""
    pair = Problem(COUPLED, np.array([1.0, 0.0]), np.zeros(2), np.array([5.0, 4.0]) / 9.0, 1)
    problem = pair if split == "one_each" else box_problem()
    if split == "one_each":
        world, solves = rank_solves(split, problem, "pdas_cg")
        world.run(solves)
        assert solves[0].solver._grad_scale[None] == pytest.approx(9.0)
    for case in ("pdas_cg", "fista"):
        serial = RankSolve(problem, case)
        want = serial()
        world, solves = rank_solves(split, problem, case, ctor={"global_index": index})
        results = world.run(solves)
        check_same_path(results)
        check_solution(results, problem)
        assert iterations(results[0]["info"]) == iterations(want["info"])
        if case == "fista":
            got, expected = results[0]["info"]["lipschitz"], want["info"]["lipschitz"]
        else:
            got, expected = (s.solver._grad_scale[None] for s in (solves[0], serial))
        assert got == pytest.approx(expected, rel=1e-13)


def test_global_indices_need_no_rank_and_are_checked():
    layout = DamageLayout(ndim=1, dims=(4,), kind="scalar")
    space = CollectiveSpace(layout, dtype=ti.f64, provider=ScalingReductions(2))
    HybridDamageSolver(layout, dtype=ti.f64, space=space, global_index=4)
    wrong = ti.field(ti.i32, shape=3)
    for index, kind in (
        (wrong, ValueError),
        (ti.field(ti.f64, shape=4), ValueError),
        (0.5, TypeError),
    ):
        with pytest.raises(kind, match="global_index"):
            PDASCGSolver(layout, dtype=ti.f64, global_index=index)


@pytest.mark.parametrize("cls", [FISTASolver, PDASCGSolver, HybridDamageSolver])
def test_a_provider_without_a_rank_is_refused_at_construction(cls):
    layout = DamageLayout(ndim=1, dims=(4,), kind="scalar")
    space = CollectiveSpace(layout, dtype=ti.f64, provider=ScalingReductions(2))
    with pytest.raises(DistributedReductionsUnsupported, match=r"no rank\(\) method"):
        cls(layout, dtype=ti.f64, space=space)


# --------------------------------------------------------------------------
# Decisions that one rank's own values would take differently
# --------------------------------------------------------------------------


def test_a_momentum_restart_on_one_ranks_share_happens_on_every_rank():
    """``A`` is diagonal: 0.2 on the first rank, 1e-3 on the second, step 1, solution 0.5.

    The error of a 0.2 entry changes sign in the extrapolation of iteration 6, so its restart
    product is positive for the first time at iteration 7. The soft entries still move
    downhill there, so the share of the second rank is negative.
    """
    diagonal = np.array([0.2] * 3 + [1e-3] * 4)
    zero = np.zeros(N)
    problem = Problem(np.diag(diagonal), 0.5 * diagonal, zero, np.full(N, 0.5), 1)
    options = {"lipschitz": 1.0, "tol": 0.0, "max_iter": 12, "check_interval": 12}
    world, solves = rank_solves("three_four", problem, "fista", **options)
    results = world.run(solves)
    check_same_path(results)
    assert results[0]["info"]["restart_iterations"] == [7]

    stiff, soft = (r["log"] for r in results)
    outvoted = [
        k
        for k, entry in enumerate(soft)
        if entry[0] == "sum" and len(entry[1]) == 1 and entry[1][0] > 0.0 > entry[2][0]
    ]
    assert len(outvoted) == 1
    assert stiff[outvoted[0]][2][0] > 0.0

    serial = RankSolve(problem, "fista", **options)()
    assert serial["info"]["restart_iterations"] == [7]
    assert excess(gathered(results), serial["d"]) <= 1.0


def test_an_active_set_change_on_one_rank_keeps_every_rank_iterating():
    """The start is the lower bound. Iteration 1 pins the three L entries of the first rank,
    the free solve pushes the U entry of the second rank out of the box, iteration 2 pins it
    and iteration 3 finds no change."""
    problem = box_problem("LLLFFUF")
    world, solves = rank_solves("three_four", problem, "pdas_cg")
    results = world.run(solves)
    check_same_path(results)
    check_solution(results, problem)
    assert results[0]["info"]["iterations"] == 3
    first, second = ([e[1:] for e in r["log"] if e[0] == "sum"] for r in results)
    # (global count, own count)
    assert ((3.0,), (0.0,)) in second
    assert ((1.0,), (0.0,)) in first


def test_the_active_fraction_is_that_of_the_whole_problem():
    """After one step the three F entries move: more than 0.4 of the 7 entries. The first rank
    has no F entry, and the last stores more entries than it owns."""
    problem = box_problem()
    options = {
        "lipschitz": 2.7,
        "tol": 0.0,
        "atol_state": 1e-30,
        "check_interval": 1,
        "max_iter": 5,
    }
    for borrow_mask in (False, True):
        world, solves = rank_solves(
            "three_with_empty",
            problem,
            "fista",
            active_frac_cap=0.4,
            borrow_mask=borrow_mask,
            **options,
        )
        results = world.run(solves)
        check_same_path(results)
        info = results[0]["info"]
        assert (info["stop_reason"], info["iterations"]) == ("active_frac_cap", 1)


@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.parametrize("comps", [1, 2])
def test_diagnostics_are_those_of_the_whole_problem(comps, mode):
    """Away from a solution, against NumPy on the gathered arrays."""
    problem = box_problem(comps=comps)
    rng = np.random.default_rng(5)
    n, lb, step = len(problem.b), problem.lb, 0.5
    d = rng.uniform(0.3, 0.9, n)
    d[::4], d[1::4] = lb[::4], 1.0
    g = rng.standard_normal(n)
    outside = rng.uniform(-0.5, 1.5, n)
    world, fista = rank_solves("three_with_empty", problem, "fista", mode=mode)
    vi = [
        RankSolve(
            problem,
            "pdas_vi-cg",
            world=world,
            rank=s.rank,
            rows=SPLITS["three_with_empty"][s.rank],
            provider=world.reductions(s.rank),
            mode=mode,
        )
        for s in fista
    ]
    fields = [[s.field(v) for v in (d, g, outside)] for s in fista]

    def program(rank):
        solver, lower = fista[rank].solver, fista[rank].lb
        fd, fg, fo = fields[rank]
        return lambda: (
            solver.kkt_diagnostics(fd, fg, lower, 1.0, step),
            solver.projected_grad_stats(fd, fg, lower, 1.0, step),
            solver.count_constraint_violations(fo, lower, 1.0),
            solver.momentum_restart_dot(fg, fd, lower),
            vi[rank].solver._projected_gradient_stats(fd, fg, lower, 1.0, 1e-8),
        )

    results = world.run([program(r) for r in range(world.size)])
    assert len({repr(r) for r in results}) == 1
    kkt, stats, violations, restart, vi_stats = results[0]

    r = d - np.clip(d - step * g, lb, 1.0)
    lower = (d <= lb) & (g >= 0.0)
    upper = ~lower & (d >= 1.0) & (g <= 0.0)
    free = ~(lower | upper)
    moving = np.count_nonzero(r)
    norm = np.linalg.norm
    expected = {
        "raw_gradient_l2": norm(g),
        "free_set_residual_l2": norm(g[free]),
        "projected_residual_l2": norm(r),
        "projected_residual_inf": np.abs(r).max(),
        "projected_residual_rms": norm(r) / moving**0.5,
        "n_free": free.sum(),
        "n_lower_active": lower.sum(),
        "n_upper_active": upper.sum(),
        "n_moving": moving,
    }
    assert kkt == pytest.approx(expected, rel=1e-12)
    assert stats == pytest.approx((norm(r), moving, np.abs(r).max()), rel=1e-12)
    assert violations == np.count_nonzero((outside < lb - 1e-6) | (outside > 1.0 + 1e-6))
    assert restart == pytest.approx(g @ (d - lb), rel=1e-12)
    pg = np.where(d <= lb, np.minimum(g, 0.0), np.where(d >= 1.0, np.maximum(g, 0.0), g))
    assert vi_stats == pytest.approx((norm(pg), np.count_nonzero(pg), np.abs(pg).max()), rel=1e-12)


# --------------------------------------------------------------------------
# One rank, and the device route
# --------------------------------------------------------------------------


@pytest.mark.bit_identity
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32], ids=["f64", "f32"])
@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.parametrize("case", [*CLASSES, "fista-dtol"])
def test_one_rank_that_owns_every_entry_gives_the_serial_bits(taichi_suite_init, case, mode, dtype):
    # One thread fixes the order of the atomic sums.
    taichi_suite_init(default_fp=dtype, cpu_max_num_threads=1)
    problem = box_problem()
    serial = RankSolve(problem, case, mode=mode, dtype=dtype)()
    provider = CountingReductions()
    spaced = RankSolve(problem, case, mode=mode, dtype=dtype, provider=provider)()
    assert repr(spaced["info"]) == repr(serial["info"])
    assert spaced["d"].tobytes() == serial["d"].tobytes()
    assert provider.calls == 0


@pytest.mark.bit_identity
@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.parametrize("case", CLASSES)
def test_a_copied_mask_of_ones_gives_the_serial_bits_in_f32(taichi_suite_init, case, mode):
    """The kernels over a mask form f32 products in f64, those of the serial solve do not."""
    taichi_suite_init(default_fp=ti.f32, cpu_max_num_threads=1)
    problem = box_problem()
    options = {"mode": mode, "dtype": ti.f32}
    serial = RankSolve(problem, case, **options)()
    ones = np.ones(N, dtype=np.int32)
    solve = RankSolve(problem, case, provider=CountingReductions(), owned=ones, **options)
    assert not solve.space.excludes_entries
    spaced = solve()
    assert repr(spaced["info"]) == repr(serial["info"])
    assert spaced["d"].tobytes() == serial["d"].tobytes()


@pytest.mark.bit_identity
@pytest.mark.parametrize("case", ["fista", "fista-state", "fista-dtol", "pdas_cg", "pdas_vi-cg"])
def test_the_device_route_gives_the_bits_of_the_host_route(case):
    problem = box_problem()
    world, solves = rank_solves("three_with_empty", problem, case)
    host = world.run(solves)
    world, solves = rank_solves("three_with_empty", problem, case, provider=DeviceRankReductions)
    device = world.run(solves)
    for a, b in zip(host, device, strict=True):
        assert repr(a["info"]) == repr(b["info"])
        assert a["d"].tobytes() == b["d"].tobytes()
    if case != "pdas_vi-cg":  # its inner solver makes an agreement of its own per solve
        # The agreement of the space and that of the solve are the only sums of host values.
        assert [s.provider.host for s in solves] == [["sum", "max"]] * world.size


# --------------------------------------------------------------------------
# Refusals and failures, on every rank
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case", CLASSES)
def test_a_nonfinite_load_on_one_rank_ends_every_rank(case):
    problem = box_problem()
    world, solves = rank_solves("three_with_empty", problem, case)
    bad = problem.b.copy()
    bad[-1] = np.nan
    solves[-1].store(solves[-1].b, bad[solves[-1].rows])
    results = world.run(solves)
    check_same_path(results)
    info = results[0]["info"]
    assert info.get("status", info.get("stop_reason")) == "nonfinite"
    assert [s.calls for s in solves] == [0] * world.size
    assert gathered(results).tobytes() == problem.lb.tobytes()


# Operator calls before the first NaN. PDAS-CG measures its scale with the first call.
@pytest.mark.parametrize(
    ("case", "clean", "options"),
    [
        ("fista", 0, {}),
        ("fista", 1, {"lipschitz": 2.7}),
        ("pdas_cg", 0, {}),
        ("pdas_cg", 1, {}),
        ("pdas_vi-cg", 0, {}),
        ("hybrid", 0, {}),
    ],
)
def test_an_operator_that_fails_on_one_rank_ends_every_rank(case, clean, options):
    problem = box_problem()
    per_rank = {2: {"poison_after": clean}}
    world, solves = rank_solves("three_with_empty", problem, case, per_rank=per_rank, **options)
    results = world.run(solves)
    check_same_path(results)
    info = results[0]["info"]
    assert info.get("status", info.get("stop_reason")) == "nonfinite"
    assert not is_converged(info)


def test_a_nonfinite_final_residual_on_one_rank_withdraws_convergence_on_every_rank():
    """The last application of ``A`` is for the reported residual, after the stop."""
    problem = box_problem()
    world, solves = rank_solves("three_with_empty", problem, "pdas_cg")
    assert is_converged(world.run(solves)[0]["info"])
    per_rank = {2: {"poison_after": solves[2].calls - 1}}
    world, solves = rank_solves("three_with_empty", problem, "pdas_cg", per_rank=per_rank)
    results = world.run(solves)
    check_same_path(results)
    info = results[0]["info"]
    assert (info["stop_reason"], info["converged"]) == ("nonfinite", False)


def test_a_bad_majorizer_entry_on_one_rank_is_refused_on_every_rank():
    metric = np.full(N, 2.7)
    metric[-1] = 0.0
    world, solves = rank_solves("two", box_problem(), "fista-metric", diagonal_majorizer=metric)
    for exc in outcomes(world, solves):
        assert type(exc) is ValueError
        assert "finite and strictly positive" in str(exc)


@pytest.mark.parametrize(
    ("case", "other", "message"),
    [
        ("fista", {"tol": 1e-11}, "ranks disagree on tol"),
        ("fista", {"dtol": 0.0}, "dtol"),
        ("fista", {"case": "pdas_cg"}, "solver class"),
        ("pdas_cg", {"ub_scalar": 0.9}, "ranks disagree on ub_scalar"),
        ("pdas_vi-cg", {"eps_x": 1e-9}, "ranks disagree on eps_x"),
        ("pdas_vi-cg", {"case": "pdas_vi-minres"}, "ranks disagree on inner_solver"),
        ("hybrid", {"skip_pdas": True}, "ranks disagree on skip_pdas"),
        ("pdas_cg", {"ctor": {"global_index": 1}}, "ranks disagree on global_index set"),
    ],
)
def test_ranks_with_different_options_fail_together_before_any_work(case, other, message):
    world, solves = rank_solves("two", box_problem(), case, per_rank={1: other})
    for exc in outcomes(world, solves):
        assert type(exc) is CollectiveFailure
        assert message in str(exc)
    assert [s.calls for s in solves] == [0, 0]


@pytest.mark.parametrize(
    ("case", "wrong", "message"),
    [
        ("fista", {"stop_units": "metres"}, "stop_units must be"),
        ("fista", {"solver_dtype": ti.f32}, "dtype differ"),
        ("fista", {"ctor": {"global_index": 0.5}}, "global_index must be"),
        ("pdas_cg", {"solver_dtype": ti.f32}, "dtype differ"),
        ("hybrid", {"solver_dtype": ti.f32}, "dtype differ"),
        ("pdas_vi-cg", {"solver_dtype": ti.f32}, "dtype differ"),
        ("pdas_vi-cg", {"ctor": {"inner_method": "lu"}}, "Unknown inner_method: lu"),
        # Equal in value to the budget of the peer, but no integer.
        ("fista", {"max_iter": 400.0}, "max_iter must be an integer"),
        ("pdas_cg", {"max_pdas_iter": 20.0}, "max_pdas_iter must be an integer"),
        ("pdas_cg", {"max_cg_iter": 100.0}, "max_cg_iter must be an integer"),
        ("pdas_vi-cg", {"inner_maxiter": 200.0}, "inner_maxiter must be an integer"),
        ("hybrid", {"fista_iters": 10.0}, "fista_iters must be an integer"),
        ("hybrid", {"cg_max_iter": 100.0}, "cg_max_iter must be an integer"),
        # A number where the peer has a field.
        ("fista-metric", {"raw": {"diagonal_majorizer": 2.7}}, "diagonal_majorizer must be a"),
        ("fista-ub-field", {"raw": {"ub_field": 1.0}}, "ub_field must be a Taichi field"),
        ("fista", {"verbose": None}, "not supported"),
        ("hybrid", {"verbose": None}, "not supported"),
        ("pdas_cg", {"verbose": np.array([1, 2])}, "truth value"),
        ("hybrid", {"verbose": np.array([1, 2])}, "truth value"),
    ],
)
def test_a_wrong_argument_on_one_rank_fails_every_rank(case, wrong, message):
    world, solves = rank_solves("two", box_problem(), case, per_rank={1: wrong})
    peer, own = outcomes(world, solves)
    assert type(peer) is type(own) is CollectiveFailure
    assert "failed on a peer rank" in str(peer)
    assert message in str(own)
    assert [s.calls for s in solves] == [0, 0]


def wrong_field(solve, form):
    """Something a kernel refuses, or misreads, in place of a field of ``solve``.

    It is written here, because Taichi allocates on the main thread.
    """
    if form == "number":
        return 1.0
    size, comps, dtype = solve.shape[0], solve.problem.comps, solve.dtype
    scalar = comps == 1
    if form == "dtype":
        dtype = ti.f32 if dtype == ti.f64 else ti.f64
        f = ti.field(dtype, size) if scalar else ti.Vector.field(comps, dtype, size)
    elif form == "size":
        shape = size + 1
        f = ti.field(dtype, shape) if scalar else ti.Vector.field(comps, dtype, shape)
    elif form == "components":
        f = ti.Vector.field(comps + 1, dtype, size)
    else:  # As many numbers per point as the layout, in a field of another kind.
        f = ti.Vector.field(1, dtype, size) if scalar else ti.Matrix.field(comps, 1, dtype, size)
    f.fill(0.0)
    return f


MUST = ("be a Taichi field", "have the solver's dtype")
FIELD_ARGUMENTS = [
    *itertools.product(CLASSES, ("d", "d_old", "the right-hand side")),
    ("fista-ub-field", "ub_field"),
    ("fista-metric", "diagonal_majorizer"),
]


@pytest.mark.parametrize("comps", [1, 2], ids=["scalar", "vector"])
@pytest.mark.parametrize("form", ["number", "size", "components", "kind", "dtype"])
@pytest.mark.parametrize(("case", "argument"), FIELD_ARGUMENTS)
def test_a_wrong_field_on_one_rank_fails_every_rank(case, argument, form, comps):
    if comps == 2 and argument == "diagonal_majorizer":
        pytest.skip("the diagonal majorizer is for scalar layouts")
    world, solves = rank_solves("two", box_problem(MIXED if comps == 2 else PATTERN, comps), case)
    bad = wrong_field(solves[1], form)
    if argument == "the right-hand side":
        solves[1].solver.set_rhs(bad)
    elif argument in FIELD_OPTIONS:
        solves[1].options[argument] = bad
    else:
        setattr(solves[1], {"d": "d", "d_old": "lb"}[argument], bad)
    peer, own = outcomes(world, solves)
    assert type(peer) is type(own) is CollectiveFailure
    assert "failed on a peer rank" in str(peer)
    assert f"{argument} must {MUST[form == 'dtype']}" in str(own)
    assert [s.calls for s in solves] == [0, 0]


# A public method that makes collectives: (case, field arguments, call).
DIRECT_CALLS = {
    "kkt_diagnostics": (
        "fista",
        ("d", "g", "lb"),
        lambda s, d, g, lb, step=0.5: s.kkt_diagnostics(d, g, lb, 1.0, step),
    ),
    "projected_grad_norm": (
        "pdas_cg",
        ("d", "g", "lb"),
        lambda s, d, g, lb, step=0.5: s.projected_grad_norm(d, g, lb, 1.0, step),
    ),
    "projected_grad_stats": (
        "pdas_vi-cg",
        ("d", "g", "lb"),
        lambda s, d, g, lb, step=0.5: s.projected_grad_stats(d, g, lb, 1.0, step),
    ),
    "count_constraint_violations": (
        "pdas_vi-cg",
        ("d", "lb"),
        lambda s, d, lb, eps=1e-6: s.count_constraint_violations(d, lb, 0.5, eps),
    ),
    "has_nonfinite_input": (
        "pdas_cg",
        ("d", "lb"),
        lambda s, d, lb, ub=1.0: s.has_nonfinite_input(d, lb, ub),
    ),
    "momentum_restart_fold": (
        "fista",
        ("g", "d_new", "d_prev_iter"),
        lambda s, g, new, old, delta=False: s.momentum_restart_dot(g, new, old, delta),
    ),
    "estimate_lipschitz": (
        "fista",
        ("d_seed",),
        lambda s, seed, num_iter=10: s.estimate_lipschitz(seed, num_iter),
    ),
    "masked_dot": ("pdas_cg", ("x", "y", "mask"), lambda s, x, y, mask: s.masked_dot(x, y, mask)),
    "solve_cg_masked": (
        "pdas_cg",
        ("d", "b", "mask"),
        lambda s, d, b, mask, **options: s.solve_cg_masked(d, b, mask, **options),
    ),
}


def direct_call(solve, name, *, wrong=None, form=None, **option):
    """The call ``name`` on fields of the solution and the lower bound of the problem, with a
    :func:`wrong_field` for the argument ``wrong``. The fields are allocated here."""
    fields = []
    for argument in DIRECT_CALLS[name][1]:
        if argument == wrong:
            fields.append(wrong_field(solve, form))
        elif argument == "mask":
            fields.append(ti.field(ti.u8, solve.shape[0]))
            fields[-1].fill(1)
        else:
            low = argument in ("lb", "d_prev_iter")
            fields.append(solve.field(solve.problem.lb if low else solve.problem.x))
    return lambda: DIRECT_CALLS[name][2](solve.solver, *fields, **option)


@pytest.mark.parametrize("form", ["number", "dtype"])
@pytest.mark.parametrize(
    ("name", "argument"), [(n, a) for n, (_, args, _) in DIRECT_CALLS.items() for a in args]
)
def test_a_wrong_field_of_a_direct_call_on_one_rank_fails_every_rank(name, argument, form):
    if argument == "mask" and form == "dtype":
        pytest.skip("a mask is compared with 1 and may have any type")
    world, solves = rank_solves("two", box_problem(), DIRECT_CALLS[name][0])
    wrong = {"wrong": argument, "form": form}
    peer, own = outcomes(
        world, [direct_call(solves[0], name), direct_call(solves[1], name, **wrong)]
    )
    assert type(peer) is type(own) is CollectiveFailure
    assert f"{name}: failed on a peer rank" in str(peer)
    assert f"{argument} must {MUST[form == 'dtype']}" in str(own)
    assert [s.calls for s in solves] == [0, 0]


@pytest.mark.parametrize("name", sorted(DIRECT_CALLS))
def test_a_direct_call_agrees_once_and_gives_the_serial_value(name):
    """One maximum over the ranks carries the agreement; it is the only long one. One rank does
    not call its provider."""
    problem, case = box_problem(), DIRECT_CALLS[name][0]
    world, solves = rank_solves("three_with_empty", problem, case)
    results = world.run([direct_call(s, name) for s in solves])
    for solve in solves:
        maxima = [len(e[1]) for e in solve.provider.log if e[0] == "max"]
        assert sum(n > 10 for n in maxima) == 1
    assert len({repr(r) for r in results}) == 1
    serial = direct_call(RankSolve(problem, case), name)()
    assert results[0] == pytest.approx(serial, rel=1e-6, abs=1e-12)
    provider = CountingReductions()
    whole = direct_call(RankSolve(problem, case, provider=provider), name)()
    assert whole == pytest.approx(serial, rel=1e-6, abs=1e-12)
    assert provider.calls == 0


@pytest.mark.parametrize(
    ("name", "option", "message"),
    [
        ("kkt_diagnostics", {"step": 0.25}, "step"),
        ("projected_grad_norm", {"step": 0.25}, "step"),
        ("projected_grad_stats", {"step": 0.25}, "step"),
        ("count_constraint_violations", {"eps": 0.0}, "eps"),
        ("has_nonfinite_input", {"ub": np.inf}, "ub_scalar"),
        ("momentum_restart_fold", {"delta": True}, "accumulate_delta"),
        ("estimate_lipschitz", {"num_iter": 3}, "num_iter"),
        ("solve_cg_masked", {"tol": 1e-3}, "tol"),
    ],
)
def test_direct_calls_with_different_options_fail_together(name, option, message):
    world, solves = rank_solves("two", box_problem(), DIRECT_CALLS[name][0])
    calls = [direct_call(solves[0], name), direct_call(solves[1], name, **option)]
    for exc in outcomes(world, calls):
        assert type(exc) is CollectiveFailure
        assert f"{name}: ranks disagree on {message}" in str(exc)
    assert [s.calls for s in solves] == [0, 0]


def test_ranks_that_call_different_methods_with_equal_options_fail_together(monkeypatch):
    """Both take the same fields and options, but one makes one sum and the other a sum of two
    values and a maximum."""
    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    world, solves = rank_solves("two", box_problem(), "fista")
    names = ("projected_grad_norm", "projected_grad_stats")
    calls = [direct_call(s, name) for s, name in zip(solves, names, strict=True)]
    for exc, name in zip(outcomes(world, calls), names, strict=True):
        assert type(exc) is CollectiveFailure
        assert f"{name}: ranks disagree on entry point" in str(exc)


@pytest.mark.parametrize(
    ("verbose", "message"), [(None, "not supported"), (np.array([1, 2]), "truth value")]
)
def test_the_masked_cg_checks_verbose_on_every_rank_and_does_not_compare_it(
    monkeypatch, verbose, message
):
    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)

    def run(other):
        world, solves = rank_solves("two", box_problem(), "pdas_cg")
        levels = (0, other)
        calls = [
            direct_call(s, "solve_cg_masked", verbose=v)
            for s, v in zip(solves, levels, strict=True)
        ]
        return outcomes(world, calls), solves

    (peer, own), solves = run(verbose)
    assert type(peer) is type(own) is CollectiveFailure
    assert "solve_cg_masked: failed on a peer rank" in str(peer)
    assert message in str(own)
    assert [s.calls for s in solves] == [0, 0]

    (quiet, loud), _ = run(2)
    assert quiet["converged"]
    assert repr(quiet) == repr(loud)


def _inner(solve):
    return CGPCGSolver(solve.layout, dtype=solve.dtype, space=solve.space)


def _inner_without_space(solve):
    return CGPCGSolver(solve.layout, dtype=solve.dtype)


def test_an_injected_inner_solver_must_be_on_the_same_space():
    problem = box_problem()
    good = {"ctor": {"inner_solver": _inner}}
    bad = {"ctor": {"inner_solver": _inner_without_space}}
    world, solves = rank_solves("two", problem, "pdas_vi-cg", **good)
    results = world.run(solves)
    check_same_path(results)
    check_solution(results, problem)

    world, solves = rank_solves("two", problem, "pdas_vi-cg", per_rank={0: good, 1: bad})
    peer, own = outcomes(world, solves)
    assert type(peer) is type(own) is DistributedReductionsUnsupported
    assert "not built on the same CollectiveSpace" in str(own)

    # One rank refuses at construction where its space excludes entries.
    with pytest.raises(DistributedReductionsUnsupported, match="same CollectiveSpace"):
        rank_solves("one", problem, "pdas_vi-cg", **bad)
    with pytest.raises(ValueError, match="Unknown inner_method"):
        rank_solves("one", problem, "pdas_vi-cg", ctor={"inner_method": "lu"})
    # The refused solvers leave no open field tree behind, so Taichi still runs kernels.
    whole = RankSolve(problem, "pdas_vi-cg", provider=CountingReductions(), **bad)
    check_solution([whole()], problem)


class _UnevenInner:
    """A CG on the solve's space whose last rank returns another status and residual."""

    def __init__(self, solve, info, rnorm):
        self.inner = _inner(solve)
        self.space = solve.space
        self.result = (info, rnorm) if solve.rank == solve.world.size - 1 else None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def solve(self, *args, **kwargs):
        info, iterations, rnorm = self.inner.solve(*args, **kwargs)
        if self.result is None:
            return info, iterations, rnorm
        return self.result[0], iterations + 5, self.result[1]


@pytest.mark.parametrize(
    ("info", "rnorm", "status"), [(3, 1.0, "inner_failed"), (0, np.nan, "nonfinite")]
)
def test_an_injected_inner_solver_that_fails_on_one_rank_ends_every_rank(info, rnorm, status):
    ctor = {"inner_solver": lambda solve: _UnevenInner(solve, info, rnorm)}
    world, solves = rank_solves("three", box_problem(), "pdas_vi-cg", ctor=ctor)
    results = world.run(solves)
    check_same_path(results)
    assert results[0]["info"]["status"] == status


@pytest.mark.parametrize("case", CLASSES)
def test_a_space_that_does_not_fit_is_refused_at_construction_on_one_rank(case):
    cls = CASES[case][0]
    layout = DamageLayout(ndim=1, dims=(4,), kind="scalar")
    other = CollectiveSpace(DamageLayout(ndim=1, dims=(5,), kind="scalar"), dtype=ti.f64)
    with pytest.raises(ValueError, match="dims, kind, component shape or dtype differ"):
        cls(layout, dtype=ti.f64, space=other)
    space = CollectiveSpace(layout, dtype=ti.f64)
    with pytest.raises(ValueError, match="through the space only"):
        cls(layout, dtype=ti.f64, space=space, reductions=CountingReductions())
    with pytest.raises(TypeError, match="must be a CollectiveSpace"):
        cls(layout, dtype=ti.f64, space=object())


@pytest.mark.parametrize("case", CLASSES)
def test_a_subclass_does_not_inherit_the_admission(case):
    """A subclass may add a reduction, so it says itself that it routes them."""

    class Extended(CASES[case][0]):
        pass

    layout = DamageLayout(ndim=1, dims=(4,), kind="scalar")
    space = CollectiveSpace(layout, dtype=ti.f64, provider=ScalingReductions(2))
    with pytest.raises(DistributedReductionsUnsupported, match="Extended cannot run on 2 ranks"):
        Extended(layout, dtype=ti.f64, space=space)
