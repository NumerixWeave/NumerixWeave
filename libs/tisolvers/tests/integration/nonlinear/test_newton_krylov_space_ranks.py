"""``NewtonKrylov`` on emulated ranks through a ``CollectiveSpace``.

The ranks are ``_helpers.fake_ranks.LockstepWorld`` threads. A dense 24-unknown problem is
split over four ranks owning 10, 0, 3 and 11 rows (``_helpers.krylov_ranks``), each stored
between ghost entries, two with padding. Every non-owned entry of ``x``, ``F`` and of the
directions is NaN, so a reduction that counted one would fail visibly. The residual
callback gathers the owned rows of ``x`` from every rank on each call (the halo refresh)
and writes ``F`` on owned rows only.

* Dense Jv: the masked and unmasked finite-difference products against
  ``(F(x + h v) - F(x)) / h`` with ``h`` from the global ``v.v``.
* Remote-only scale: the round-off scale and floor when all the magnitude is on one rank.
* A nonlinear problem ``F(x) = A x + c x^3 - b`` (``A`` nonsymmetric) on one rank without a
  space and on four ranks: same history, same solution, same infinity norms.
* Recovery: an invalid residual on one rank in the line search (with the user product:
  flags with the finite-difference product are refused on several ranks), an inner-solve
  failure on one rank followed by the restart retry, and the restore of ``F`` after a
  rejected line search.
* The Newton agreement, and the several-rank envelope: each option outside it refused by
  name on every rank; a one-rank space not narrowed.
* The Armijo decision at its threshold.

Each test names the rank-local mutation it catches.
"""

import zlib

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import CountingReductions, LockstepWorld
from _helpers.halo_ranks import refresh_periodic_ghosts
from _helpers.krylov_problems import new_fields
from _helpers.krylov_ranks import (
    DENSE_SPLIT,
    N_DENSE,
    InputRecording,
    dense_problem,
    dense_storage,
    excess,
    reduced_bits,
)
from taichi.lang.exception import TaichiCompilationError

from tisolvers.linear.base import DiagonalPreconditioner, IdentityPreconditioner
from tisolvers.linear.fgmres import FGMRESSolver
from tisolvers.linear.gmres import GMRESSolver
from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import KRYLOV_METHODS, NewtonKrylov
from tisolvers.utils.collective import CollectiveSpace, DistributedReductionsUnsupported
from tisolvers.utils.partials import InvalidResidual

EPS64 = 2.220446049250313e-16
FD_EPS = 1e-8  # the f64 default step norm

# The keys of a step's diagnostics that are decisions, and those that are values.
DISCRETE = (
    "krylov_iters",
    "krylov_info",
    "restart_escalations",
    "effective_restart",
    "ls_success",
    "ls_backtracks",
    "ls_skipped",
    "zero_direction",
    "stagnated",
)
CONTINUOUS = ("F_norm", "F_norm_old", "alpha", "eta", "krylov_res")


# ---------------------------------------------------------------------------
# The problem and one rank's solver.
# ---------------------------------------------------------------------------


class Model:
    """``F(x) = A x + quad x^2 + cubic x^3 - b`` (elementwise powers)."""

    def __init__(self, a, b, *, quad=0.0, cubic=0.0):
        self.a, self.b, self.quad, self.cubic = a, b, quad, cubic

    def rows(self, full, lo, hi):
        part = full[lo:hi]
        return self.a[lo:hi] @ full + self.quad * part**2 + self.cubic * part**3 - self.b[lo:hi]

    def residual(self, x):
        return self.rows(x, 0, len(x))

    def jacobian(self, x):
        return self.a + np.diag(2.0 * self.quad * x + 3.0 * self.cubic * x**2)


def newton_model(seed=4):
    a, b = dense_problem(seed, 0.05)
    return Model(a, 2.0 * b, cubic=0.5)


def exact_root(model, x):
    """Dense Newton from ``x`` to machine precision."""
    for _ in range(20):
        x = x - np.linalg.solve(model.jacobian(x), model.residual(x))
    return x


def storage(split, rank):
    """``(lo, hi, box, size)`` of a rank: owned rows ``[lo, hi)`` between two ghosts."""
    if split is DENSE_SPLIT:
        return dense_storage(rank)
    lo, hi = split[rank]
    return lo, hi, (1, 1 + hi - lo), hi - lo + 2


class Rank:
    """One rank's space, ``NewtonKrylov``, fields and residual callback.

    ``world=None`` is the serial run: the whole problem, no space. ``nan_row`` (a global
    row) makes the next residual NaN in that row, on the rank that owns it;
    ``invalid_next`` raises this rank's failure flag in the next residual.
    """

    def __init__(
        self,
        world,
        rank,
        model,
        *,
        split=DENSE_SPLIT,
        flags=0,
        space_dtype=None,
        inner=None,
        dtype=ti.f64,
        nk_layout=None,
        **kw,
    ):
        self.world, self.rank, self.model = world, rank, model
        n = len(model.b)
        if world is None:
            self.lo, self.hi, self.box, self.size = 0, n, (0, n), n
        else:
            self.lo, self.hi, self.box, self.size = storage(split, rank)
        layout = NonlinLayout(ndim=1, dims=(self.size,), kind="scalar")
        self.provider = None
        space = None
        if world is not None:
            self.provider = InputRecording(world.reductions(rank))
            space = CollectiveSpace(
                layout, (self.box,), self.provider, dtype=space_dtype or ti.f64, flags=flags
            )
        kw.setdefault("krylov_restart", 8)
        kw.setdefault("krylov_maxiter", 40)
        if inner is not None:
            kw["linear_solver"] = inner(world, rank, layout, space)
        self.solver = NewtonKrylov(
            layout if nk_layout is None else nk_layout, dtype=dtype, space=space, **kw
        )
        self.x, self.F = new_fields(self.solver, ["x", "F"])
        self.flags = tuple(ti.field(ti.i32, shape=()) for _ in range(flags))
        if flags:
            self.solver.set_residual_failure_flags(self.flags)
        self.solver.set_residual(self.residual)
        self.solver.x, self.solver.F = self.x, self.F
        self.evaluations = 0
        self.nan_row = None
        self.invalid_next = False
        self.set_x(np.zeros(n))

    @property
    def owned(self):
        return slice(*self.box)

    def scatter(self, glob):
        out = np.full(self.size, np.nan)
        out[self.owned] = glob[self.lo : self.hi]
        return out

    def set_x(self, glob):
        self.x.from_numpy(self.scatter(glob))

    def own(self, field):
        return field.to_numpy()[self.owned].astype(np.float64)

    def residual(self):
        xs = self.x.to_numpy().astype(np.float64)
        mine = xs[self.owned]
        full = mine if self.world is None else np.concatenate(self.world.allgather(self.rank, mine))
        fs = np.full(self.size, np.nan)
        fs[self.owned] = self.model.rows(full, self.lo, self.hi)
        if self.nan_row is not None:
            if self.lo <= self.nan_row < self.hi:
                fs[self.box[0] + self.nan_row - self.lo] = np.nan
            self.nan_row = None
        if self.invalid_next:
            self.flags[0][None] = 1
            self.invalid_next = False
        self.F.from_numpy(fs)
        self.evaluations += 1

    def log(self):
        return [] if self.provider is None else list(self.provider.log)


def run_world(build, size=len(DENSE_SPLIT)):
    """Build one ``Rank`` per rank (main thread), run ``build(rank_obj)()`` on each."""
    world = LockstepWorld(size)
    programs = [build(world, r) for r in range(size)]
    return world.run(programs)


def gather(results, key):
    return np.concatenate([r[key] for r in results])


def history_of(result):
    return [{k: h[k] for k in DISCRETE + CONTINUOUS} for h in result["history"]]


def check_same_on_every_rank(results):
    """Every rank returned the same status and history bit for bit and saw the same
    reduced values in the same order."""
    first = results[0]
    for r in results[1:]:
        assert r["status"] == first["status"]
        assert repr(history_of(r)) == repr(history_of(first))
    logs = [reduced_bits(r["log"]) for r in results]
    assert all(log == logs[0] for log in logs), "ranks saw different reduced values"


#: Relative noise of a forward-difference product: the rounding of ``F`` (``eps ||a||``,
#: ``a`` the magnitude of the terms summed into ``F``) divided by the step ``FD_EPS``.
FD_NOISE = EPS64 / FD_EPS


def check_same_history(dist, serial, *, fd):
    """Decisions equal on every step; values within the stated rounding bound.

    With an exact ``J v`` (``fd=False``) the one- and four-rank runs differ only in the order
    of their reductions, so every value agrees to ``1e-8`` relative plus ``64 eps ||F_0||``.

    With a finite-difference ``J v`` (``fd=True``) each product carries the rounding of the
    two residuals divided by the step, about ``FD_NOISE ||a||``, and that noise differs
    between the runs because their reductions (the step's ``||v||``, the Arnoldi dots) round
    differently: the serial run with ``F`` perturbed by one ulp moves ``krylov_res`` by
    3e-3 relative. The norms, ``krylov_res`` and the solution are then compared to
    ``16 FD_NOISE ||F_0||`` absolute (measured worst: ``4 FD_NOISE ||F_0||``), ``eta`` and
    ``alpha`` (ratios of norms) to the propagated bound of the norms they come from.
    """
    hd, hs = history_of(dist), history_of(serial)
    assert len(hd) == len(hs), (len(hd), len(hs))
    f0 = hs[0]["F_norm_old"]
    floor = 16.0 * FD_NOISE * f0 if fd else 64.0 * EPS64 * f0
    rtol = 1e-6 if fd else 1e-8
    for k, (d, s) in enumerate(zip(hd, hs, strict=True)):
        assert {key: d[key] for key in DISCRETE} == {key: s[key] for key in DISCRETE}, k
        start = s["F_norm_old"]
        before = hs[k - 1]["F_norm_old"] if k else start
        for key in CONTINUOUS:
            if np.isnan(s[key]):
                assert np.isnan(d[key]), (k, key)
                continue
            if not fd or key in ("F_norm", "F_norm_old", "krylov_res"):
                tol = rtol * abs(s[key]) + floor
            elif key == "eta":
                tol = rtol * s[key] + 2.0 * s[key] * (floor / start + floor / before)
            else:  # alpha
                tol = rtol * s[key] + 2.0 * s[key] * floor / start
            assert abs(d[key] - s[key]) <= tol, (k, key, d[key], s[key], tol)


def exact_jvp(node):
    """``setup``: the exact product ``J(x) v`` of the model, gathered like the residual
    (one all-gather of ``x`` and one of ``v`` per call, on every rank and every slot)."""

    def full(field):
        mine = node.own(field)
        return mine if node.world is None else np.concatenate(node.world.allgather(node.rank, mine))

    def jvp(out, v):
        x, vf = full(node.x), full(v)
        o = np.full(node.size, np.nan)
        o[node.owned] = node.model.jacobian(x)[node.lo : node.hi] @ vf
        out.from_numpy(o)

    # Unmasked: a user masked product is outside the several-rank envelope.
    node.solver.set_jacobian_vector_product(jvp)


# ---------------------------------------------------------------------------
# Dense Jv.
# ---------------------------------------------------------------------------

JV_QUAD = 1e6


def jv_model():
    a, _ = dense_problem(1, 0.3)
    return Model(a, np.zeros(N_DENSE), quad=JV_QUAD)


def jv_directions():
    rng = np.random.default_rng(11)
    generic = rng.standard_normal(N_DENSE)
    zero_on_rank2 = generic.copy()
    zero_on_rank2[10:13] = 0.0
    remote_heavy = 0.01 * rng.standard_normal(N_DENSE)
    remote_heavy[13:] = 10.0 * rng.standard_normal(N_DENSE - 13)
    return {
        "generic": generic,
        "zero_on_rank_2": zero_on_rank2,
        "remote_heavy": remote_heavy,
        "zero": np.zeros(N_DENSE),
    }


def expected_jv(model, v, h):
    """``(F(h v) - F(0)) / h`` at ``x = 0`` with ``b = 0``: ``A v + quad h v^2``."""
    return model.a @ v + model.quad * h * v**2


@pytest.mark.parametrize("case", sorted(jv_directions()))
def test_dense_fd_products_use_the_step_of_the_global_direction_norm(case):
    """Mutation caught: a step formed from the rank's own ``v.v``. With ``quad = 1e6`` the
    product carries ``quad h v^2``, so a rank-local ``h`` moves it far outside rtol 1e-10;
    a rank whose owned ``v`` is zero (rank 1 always, rank 2 in ``zero_on_rank_2``) would
    take the zero-direction branch and write 0 where ``A v`` is not. Counting non-owned
    (NaN) entries makes the step NaN. A collective skipped for a locally zero direction
    leaves the ranks out of lockstep."""
    model = jv_model()
    v_glob = jv_directions()[case]

    def build(world, rank):
        node = Rank(world, rank, model, method="fgmres")
        v, out, out2 = new_fields(node.solver, ["v", "out", "out2"])
        active = ti.field(ti.i32, shape=())
        v.from_numpy(node.scatter(v_glob))

        def run():
            solver = node.solver
            solver.space.global_size()  # the space's own first agreement, out of the logs below
            solver._eval_F()
            evaluations = node.evaluations
            active[None] = 1
            mark = len(node.provider.log)
            solver._jacobian_vector_product_masked(out, v, active)
            masked_calls = node.provider.log[mark:]
            masked_evals = node.evaluations - evaluations
            step = float(solver._fd_step[None])
            state = int(solver._fd_state[None])
            masked = node.own(out)
            mark = len(node.provider.log)
            evaluations = node.evaluations
            solver._jacobian_vector_product(out2, v)
            unmasked_evals = node.evaluations - evaluations
            unmasked_calls = node.provider.log[mark:]
            unmasked = node.own(out2)
            # An inactive slot: the same collective, one evaluation, a zero product.
            active[None] = 0
            evaluations = node.evaluations
            mark = len(node.provider.log)
            solver._jacobian_vector_product_masked(out, v, active)
            inactive_calls = node.provider.log[mark:]
            return {
                "masked": masked,
                "unmasked": unmasked,
                "inactive": node.own(out),
                "step": step,
                "state": state,
                "masked_calls": masked_calls,
                "masked_evals": masked_evals,
                "unmasked_calls": unmasked_calls,
                "unmasked_evals": unmasked_evals,
                "inactive_calls": inactive_calls,
                "inactive_evals": node.evaluations - evaluations,
                "local_vv": float(np.dot(node.own(v), node.own(v))),
                "log": node.log(),
            }

        return run

    results = run_world(build)
    logs = [reduced_bits(r["log"]) for r in results]
    assert all(log == logs[0] for log in logs)
    vv = float(v_glob @ v_glob)
    for r in results:
        # The masked product: one lane of one entry summed over the ranks, whatever this
        # rank's share (rank 1 sends 0), then one residual evaluation.
        assert [c[:3] for c in r["masked_calls"]] == [("lanes", 1, "sum")]
        before, after = r["masked_calls"][0][3], r["masked_calls"][0][4]
        assert before[0] == pytest.approx(r["local_vv"], rel=1e-14, abs=0.0)
        assert after[0] == pytest.approx(vv, rel=1e-14, abs=0.0)
        assert r["masked_evals"] == 1
        assert [c[:3] for c in r["inactive_calls"]] == [("lanes", 1, "sum")]
        assert r["inactive_evals"] == 1
        assert not r["inactive"].any()
        # The unmasked product: one global norm, then one evaluation on every rank (none for
        # the zero direction), also where the rank's own share of v is zero.
        assert [c[0] for c in r["unmasked_calls"]] == ["sum"]
        assert r["unmasked_evals"] == (0 if case == "zero" else 1)
    assert results[1]["local_vv"] == 0.0
    assert len({(r["step"], r["state"]) for r in results}) == 1
    masked = gather(results, "masked")
    unmasked = gather(results, "unmasked")
    if case == "zero":
        assert results[0]["state"] == 0 and results[0]["step"] == 0.0
        assert not masked.any() and not unmasked.any()
        return
    h = results[0]["step"]
    assert results[0]["state"] == 1
    assert h == pytest.approx(FD_EPS / np.sqrt(vv), rel=1e-14)
    want = expected_jv(model, v_glob, h)
    assert excess(masked, want) <= 1.0
    assert excess(unmasked, want) <= 1.0
    # The mutation: each rank forming its own step would miss the bound.
    local = np.concatenate(
        [
            expected_jv(model, v_glob, FD_EPS / np.sqrt(r["local_vv"]))[lo:hi]
            if r["local_vv"] > 0.0
            else np.zeros(hi - lo)
            for r, (lo, hi) in zip(results, DENSE_SPLIT, strict=True)
        ]
    )
    assert excess(local, want) > 1e3


# ---------------------------------------------------------------------------
# Remote-only residual scale.
# ---------------------------------------------------------------------------

# Owned magnitudes ``a`` on rank 3 only; every other rank owns zeros (or nothing).
REMOTE_MAGNITUDE = np.concatenate([np.zeros(13), np.linspace(1.0, 3.0, 11)])
REMOTE_SCALE = float(np.linalg.norm(REMOTE_MAGNITUDE))


def test_remote_only_scale_gives_every_rank_the_same_floor_decision():
    """Mutation caught: a rank-local scale. Ranks 0 to 2 own no magnitude, so from their own
    share ``S = 0`` and the floor 0: below the floor they would continue while rank 3
    stops. Rank 2 returning a NaN number must remove the floor on every rank."""
    model = newton_model()
    floor = 64.0 * EPS64 * REMOTE_SCALE

    def build(world, rank):
        node = Rank(world, rank, model)
        poisoned = {"on": False}

        def scale():
            if poisoned["on"] and rank == 2:
                return float("nan")
            return float(np.linalg.norm(REMOTE_MAGNITUDE[node.lo : node.hi]))

        node.solver.set_residual_scale(scale)

        def run():
            solver = node.solver
            solver._eval_F()
            out = {}
            for label, f_new, alpha in (
                ("below", 0.5 * floor, 1.0),
                ("above", 2.0 * floor, 1.0),
                ("below_rejected", 0.5 * floor, 0.0),
            ):
                evaluations = node.evaluations
                diags = {
                    "krylov_info": 0,
                    "zero_direction": False,
                    "F_norm": f_new,
                    "F_norm_old": f_new,
                    "alpha": alpha,
                }
                out[label] = (solver._residual_floor_reached(diags), node.evaluations - evaluations)
            poisoned["on"] = True
            out["poisoned"] = solver._residual_floor_reached(
                {
                    "krylov_info": 0,
                    "zero_direction": False,
                    "F_norm": 0.5 * floor,
                    "F_norm_old": 0.5 * floor,
                    "alpha": 1.0,
                }
            )
            out["log"] = node.log()
            return out

        return run

    results = run_world(build)
    logs = [reduced_bits(r["log"]) for r in results]
    assert all(log == logs[0] for log in logs)
    for label in ("below", "above", "below_rejected"):
        assert len({repr(r[label]) for r in results}) == 1, label
    reached, evals = results[0]["below"]
    assert evals == 0
    assert reached is not None
    got_floor, got_scale = reached
    assert got_scale == pytest.approx(REMOTE_SCALE, rel=1e-14)
    assert got_floor == pytest.approx(floor, rel=1e-14)
    assert results[0]["above"][0] is None
    # A rejected step re-evaluates F at x on every rank before the scale is read.
    assert results[0]["below_rejected"][0] is not None
    assert {r["below_rejected"][1] for r in results} == {1}
    assert all(r["poisoned"] is None for r in results)


# ---------------------------------------------------------------------------
# A nonlinear solve on one rank and on four.
# ---------------------------------------------------------------------------


def _solve_program(world, rank, model, *, tol=1e-9, setup=None, **kw):
    node = Rank(world, rank, model, **kw)
    if setup is not None:
        setup(node)

    def run():
        try:
            result = node.solver.solve(node.x, node.F, max_iters=30, tol=tol, collect_history=True)
        except InvalidResidual as exc:
            return {
                "status": "InvalidResidual",
                "flag": exc.flag_index,
                "x": node.own(node.x),
                "log": node.log(),
                "history": [],
                "node": node,
            }
        return {
            "status": result["status"],
            "iters": result["iters"],
            "history": result["history"],
            "x": node.own(node.x),
            "F": node.own(node.F),
            "norm_inf_F": node.solver.norm_inf(node.F),
            "norm_inf_x": node.solver.norm_inf(node.x),
            "log": node.log(),
            "node": node,
        }

    return run


def _serial(model, **kw):
    return _solve_program(None, 0, model, **kw)()


@pytest.mark.parametrize("jvp", ["fd", "exact"])
@pytest.mark.parametrize("eta_choice", ["constant", "eisenstat_walker"])
@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_nonlinear_solve_matches_the_serial_solve_step_by_step(method, eta_choice, jvp):
    """Mutations caught: any rank-local norm (``||F||``, ``||delta||``, ``||x||``, a trial
    norm) changes the forcing term, the Armijo decision or the stopping test on some rank
    and breaks the bit-for-bit history check; with the exact product a rank-local inner
    or outer reduction moves a value far outside 1e-8 of the serial run, with the
    finite-difference product the decisions and inner iteration counts must still equal
    the serial ones (the step itself is pinned by the dense Jv test); a rank-local
    infinity norm differs from the gathered one."""
    model = newton_model()
    kw = {"method": method, "eta_choice": eta_choice, "eta_constant": 1e-4}
    setup = exact_jvp if jvp == "exact" else None
    serial = _serial(model, setup=setup, **kw)
    results = run_world(lambda w, r: _solve_program(w, r, model, setup=setup, **kw))
    check_same_on_every_rank(results)
    assert serial["status"] == "converged"
    assert results[0]["status"] == "converged"
    assert results[0]["iters"] == serial["iters"]
    check_same_history(results[0], serial, fd=jvp == "fd")
    # The line search backtracked at least once, so the Armijo branch was exercised.
    assert any(h["ls_backtracks"] > 0 for h in serial["history"])

    x = gather(results, "x")
    root = exact_root(model, serial["x"])
    assert excess(x, root, 1e-8) <= 1.0
    assert excess(serial["x"], root, 1e-8) <= 1.0
    # Infinity norms: global over owned entries, the same on every rank.
    F = gather(results, "F")
    assert {r["norm_inf_F"] for r in results} == {float(np.abs(F).max())}
    assert {r["norm_inf_x"] for r in results} == {float(np.abs(x).max())}
    # The solve starts with the space's and then the Newton agreement.
    assert [c[0] for c in results[0]["log"][:2]] == ["sum", "max"]


def test_a_one_rank_space_never_calls_its_provider():
    """The serial identity: a one-rank space adds no provider call to a Newton solve."""
    model = newton_model()
    provider = CountingReductions()
    n = len(model.b)
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    space = CollectiveSpace(layout, None, provider, dtype=ti.f64)
    solver = NewtonKrylov(layout, dtype=ti.f64, method="fgmres", space=space, krylov_restart=8)
    x, F = new_fields(solver, ["x", "F"])

    def residual():
        F.from_numpy(model.residual(x.to_numpy()))

    solver.set_residual(residual)
    result = solver.solve(x, F, tol=1e-9)
    assert result["status"] == "converged"
    assert provider.calls == 0


def test_the_masked_product_on_a_one_rank_space_forms_its_step_from_the_dot():
    """Medium review finding: on a one-rank space owning every entry the masked
    finite-difference product read its ``v.v`` through a one-entry lane, one more launch
    per FGMRES slot than without a space. Now the step is formed from the space's dot
    accumulator: no lane, no lane launch, and the solve is bit for bit the one without a
    space."""
    model = newton_model()
    n = len(model.b)
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    outcomes = []
    for space in (None, CollectiveSpace(layout, None, CountingReductions(), dtype=ti.f64)):
        solver = NewtonKrylov(layout, dtype=ti.f64, method="fgmres", space=space, krylov_restart=8)
        x, F = new_fields(solver, ["x", "F"])

        def residual(x=x, F=F):
            F.from_numpy(model.residual(x.to_numpy()))

        solver.set_residual(residual)
        lane_loads = []
        if space is not None:
            assert not solver._fd_on_lane and not hasattr(solver, "_fd_lane")
            solver._load_fd_lane = lane_loads.append
        result = solver.solve(x, F, tol=1e-9, collect_history=True)
        assert result["status"] == "converged" and lane_loads == []
        outcomes.append((repr(result["history"]), x.to_numpy().tobytes()))
    assert outcomes[0] == outcomes[1]


# ---------------------------------------------------------------------------
# Recovery from a failure on one rank.
# ---------------------------------------------------------------------------


def _poison_first_trial(culprit):
    """Setup: the exact product, and before the first line-search trial ``culprit`` raises
    its failure flag (flags are qualified on several ranks with a user product only)."""

    def setup(node):
        exact_jvp(node)
        solver = node.solver
        inner = solver._eval_F_on_field
        trials = []

        def trial(x_field, F_out):
            if not trials and (node.world is None or node.rank == culprit):
                node.invalid_next = True
            inner(x_field, F_out)
            trials.append(1)

        solver._eval_F_on_field = trial

    return setup


@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_an_invalid_trial_on_one_rank_raises_on_every_rank(method):
    """Mutation caught: flags read rank-locally. ``InvalidResidual`` raised on rank 2 alone
    while the others accepted the trial would hang the world or fail it out of turn. Every
    rank raises flag 0 from the same reduction and keeps the base iterate, as the serial
    run with the same poisoned trial does."""
    model = newton_model()
    kw = {"method": method, "flags": 1}
    results = run_world(
        lambda w, r: _solve_program(w, r, model, setup=_poison_first_trial(2), **kw)
    )
    assert [(r["status"], r["flag"]) for r in results] == [("InvalidResidual", 0)] * 4
    logs = [reduced_bits(r["log"]) for r in results]
    assert all(log == logs[0] for log in logs)
    serial = _serial(model, setup=_poison_first_trial(0), **kw)
    assert (serial["status"], serial["flag"]) == ("InvalidResidual", 0)
    assert not gather(results, "x").any() and not serial["x"].any()


def test_an_invalid_trial_on_one_rank_is_shortened_on_every_rank():
    """Mutation caught: a flag cleared or a step shortened on the flagged rank only."""
    model = newton_model()

    def setup(culprit):
        poison = _poison_first_trial(culprit)

        def apply(node):
            poison(node)
            node.solver.set_residual_failure_flags(node.flags, retry_flagged_trials=True)

        return apply

    kw = {"method": "gmres", "flags": 1}
    results = run_world(lambda w, r: _solve_program(w, r, model, setup=setup(2), **kw))
    check_same_on_every_rank(results)
    serial = _serial(model, setup=setup(0), **kw)
    for result in (results[0], serial):
        assert result["status"] == "converged"
        assert result["history"][0]["ls_backtracks"] >= 1
    root = exact_root(model, np.zeros(N_DENSE))
    np.testing.assert_allclose(gather(results, "x"), root, atol=1e-8)
    np.testing.assert_allclose(serial["x"], root, atol=1e-8)


#: Rank 2's first owned row; the serial run poisons the same global row.
NAN_ROW = DENSE_SPLIT[2][0]


def _poison_inner(row=NAN_ROW, row_call=2):
    """Setup: wrap the inner solves; the ``row_call``-th masked product (the first
    Arnoldi slot of the first inner solve) evaluates a residual that is NaN in global
    ``row``, on the rank that owns it."""

    def setup(node):
        solver = node.solver
        masked = solver._jacobian_vector_product_masked
        count = [0]

        def poisoned(out, v, active):
            count[0] += 1
            if count[0] == row_call:
                node.nan_row = row
            masked(out, v, active)

        solver._jacobian_vector_product_masked = poisoned
        inner = solver.linear_solver
        solve = inner.solve
        node.inner_results = []

        def recorded(*args, **kw):
            out = solve(*args, **kw)
            node.inner_results.append((int(out[0]), int(out[1])))
            return out

        inner.solve = recorded

    return setup


def test_an_inner_failure_on_one_rank_gives_every_rank_the_same_retry():
    """Mutation caught: a retry decided from rank-local data. Rank 2's NaN makes the agreed
    inner result ``info=2`` with a null direction on every rank; every rank then widens the
    restart and re-solves the same system once, as the serial run does, and the provider
    calls are the same on every rank."""
    model = newton_model()
    kw = {"method": "fgmres"}
    results = run_world(lambda w, r: _solve_program(w, r, model, setup=_poison_inner(), **kw))
    check_same_on_every_rank(results)
    serial = _serial(model, setup=_poison_inner(), **kw)
    inner = [r["node"].inner_results for r in results]
    assert all(i == inner[0] for i in inner)
    # The poisoned solve fails (info 2, null direction), the retry converges.
    assert inner[0][0][0] == 2 and inner[0][1][0] == 0
    assert serial["node"].inner_results == inner[0]
    assert results[0]["history"][0]["restart_escalations"] >= 1
    assert results[0]["status"] == serial["status"] == "converged"
    check_same_history(results[0], serial, fd=True)


def _rejected_start(restores):
    """Setup: start at ``x = 3`` and record, around each restore of the base residual, the
    number of provider calls (the restore must make none)."""

    def setup(node):
        node.set_x(np.full(len(node.model.b), 3.0))
        solver = node.solver
        restore = solver._restore_base_residual

        def recorded(F):
            before = len(node.log())
            restore(F)
            restores.append((node.rank, len(node.log()) - before))

        solver._restore_base_residual = recorded

    return setup


def test_a_rejected_line_search_restores_f_on_every_rank_without_a_collective():
    """Mutation caught: a rank that skips the restore (or restores from rank-local data
    after a collective). With ``c1 = 0.99`` and one trial the line search fails, the FGMRES
    retry runs and fails too: every rank restores ``F`` twice (before the retry, at the
    final failure) with no provider call, returns ``failed`` with the base ``x`` and holds
    ``F(x)`` bit for bit on its owned rows; decisions equal the serial run's."""
    model = newton_model()
    kw = {
        "method": "fgmres",
        "max_ls_iters": 1,
        "armijo_c1": 0.99,
        "krylov_restart": 4,
        "krylov_restart_max": 8,
        "eta_choice": "constant",
        "eta_constant": 1e-6,
    }
    restores = []
    results = run_world(
        lambda w, r: _solve_program(w, r, model, setup=_rejected_start(restores), **kw)
    )
    check_same_on_every_rank(results)
    serial_restores = []
    serial = _serial(model, setup=_rejected_start(serial_restores), **kw)
    assert serial["status"] == results[0]["status"] == "failed"
    check_same_history(results[0], serial, fd=True)
    assert results[0]["history"][0]["restart_escalations"] == 1
    assert sorted(restores) == sorted((r, 0) for r in range(len(DENSE_SPLIT)) for _ in range(2))
    assert serial_restores == [(0, 0), (0, 0)]
    x = gather(results, "x")
    assert x.tobytes() == np.full(N_DENSE, 3.0).tobytes()
    for r, (lo, hi) in zip(results, DENSE_SPLIT, strict=True):
        assert r["F"].tobytes() == model.rows(x, lo, hi).tobytes()
    assert serial["F"].tobytes() == model.residual(serial["x"]).tobytes()


def _product_of_the_last_evaluation(points):
    """Setup: start at ``x = 3`` with the exact product at the point of the last residual
    evaluation, as a cached material tangent gives it. ``points`` collects, for each product,
    the rank and its owned part of that point."""

    def setup(node):
        node.set_x(np.full(len(node.model.b), 3.0))
        last = {}

        def full(mine):
            if node.world is None:
                return mine
            return np.concatenate(node.world.allgather(node.rank, mine))

        def residual():
            node.residual()
            last["x"] = node.own(node.x)

        def product(out, v):
            rows = node.model.jacobian(full(last["x"]))[node.lo : node.hi]
            values = np.full(node.size, np.nan)
            values[node.owned] = rows @ full(node.own(v))
            out.from_numpy(values)
            points.append((node.rank, last["x"]))

        node.solver.set_residual(residual)
        node.solver.set_jacobian_vector_product(product)

    return setup


@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_a_stateful_product_is_taken_at_the_base_point_in_the_retry_of_every_rank(method):
    """Mutation caught: the retry after a rejected line search used the state of the rejected
    trial, or one rank skipped the evaluation, which its peers' residual gathers would wait
    for. Both solves of the failing step see the base point only."""
    kw = {
        "method": method,
        "max_ls_iters": 1,
        "armijo_c1": 0.99,
        "krylov_restart": 4,
        "krylov_restart_max": 8,
        "eta_choice": "constant",
        "eta_constant": 1e-6,
        "reevaluate_before_retry": True,
    }
    model, points, serial_points = newton_model(), [], []
    results = run_world(
        lambda w, r: _solve_program(
            w, r, model, setup=_product_of_the_last_evaluation(points), **kw
        )
    )
    check_same_on_every_rank(results)
    serial = _serial(model, setup=_product_of_the_last_evaluation(serial_points), **kw)
    check_same_history(results[0], serial, fd=False)
    assert results[0]["status"] == serial["status"] == "failed"
    assert results[0]["history"][0]["restart_escalations"] == 1
    assert {rank for rank, _ in points} == set(range(len(DENSE_SPLIT)))
    assert all((x == 3.0).all() for _, x in points + serial_points)


# ---------------------------------------------------------------------------
# The Newton agreement.
# ---------------------------------------------------------------------------

AGREE_SPLIT = ((0, 2), (2, 6))


def _agree_model():
    rng = np.random.default_rng(5)
    a = np.eye(6) + 0.05 * rng.standard_normal((6, 6))
    return Model(a, rng.standard_normal(6), cubic=0.5)


def _agreement_program(world, rank, *, solve_kw=None, default_fp_as=None, scale=False, **kw):
    options = {"method": "fgmres", "split": AGREE_SPLIT}
    options.update(kw)
    node = Rank(world, rank, _agree_model(), **options)
    if scale:
        node.solver.set_residual_scale(lambda: 1.0)
    if default_fp_as is not None:
        space = node.solver.space
        agree = space.agree
        index = NewtonKrylov.NEWTON_SIGNATURE.index("default_fp")

        def agree_as(signature, **akw):
            if akw.get("what", "").startswith("NewtonKrylov"):
                signature = list(signature)
                signature[index] = zlib.crc32(default_fp_as.encode())
            return agree(tuple(signature), **akw)

        space.agree = agree_as

    solve_kw = {"tol": 1e-9, **(solve_kw or {})}

    def run():
        try:
            out = node.solver.solve(node.x, node.F, **solve_kw)
            return ("ok", out["status"])
        except Exception as exc:  # the test compares what each rank raised
            return (type(exc).__name__, str(exc))

    return run


MISMATCHES = {
    "method": ({"method": "gmres"}, "method"),
    "line_search": ({"line_search": False}, "line_search"),
    "reevaluate_before_retry": ({"reevaluate_before_retry": True}, "reevaluate_before_retry"),
    "ls_interp": ({"ls_interp": "halving"}, "ls_interp"),
    "eta_choice": ({"eta_choice": "constant"}, "eta_choice"),
    "finite_diff_epsilon": ({"finite_diff_epsilon": 2e-8}, "finite_diff_epsilon"),
    "krylov_maxiter": ({"krylov_maxiter": 41}, "krylov_maxiter"),
    "residual_scale": ({"scale": True}, "residual scale"),
    "tolerance": ({"solve_kw": {"tol": 1e-8}}, "tolerance"),
    "default_fp": ({"default_fp_as": "f32"}, "default_fp"),
    "space_dtype": ({"space_dtype": ti.f32}, "dtype"),
}


@pytest.mark.parametrize("name", sorted(MISMATCHES))
def test_one_rank_s_newton_setting_is_the_same_error_on_every_rank(monkeypatch, name):
    """Mutation caught: an option that changes the collectives compared on one rank only
    would let the ranks run different schedules; every rank raises instead."""
    import _helpers.fake_ranks as fake_ranks

    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    overrides, fragment = MISMATCHES[name]
    world = LockstepWorld(2)
    results = world.run([_agreement_program(world, 0), _agreement_program(world, 1, **overrides)])
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert any(fragment in r[1] for r in results), results


def test_matching_ranks_pass_the_newton_agreement():
    world = LockstepWorld(2)
    results = world.run([_agreement_program(world, r, name=f"NK{r}") for r in range(2)])
    assert results == [("ok", "converged")] * 2, results


def test_an_injected_inner_solver_on_one_rank_space_is_refused_at_construction():
    """One rank: nothing to defer to, so a mismatched inner solver is refused at once."""
    layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
    space = CollectiveSpace(layout, ((1, 3),), None, dtype=ti.f64)
    with pytest.raises(DistributedReductionsUnsupported, match="same space"):
        NewtonKrylov(layout, space=space, linear_solver=FGMRESSolver(layout, restart=4))
    inner = FGMRESSolver(layout, restart=4, space=space)
    solver = NewtonKrylov(layout, space=space, linear_solver=inner)
    assert solver.linear_solver is inner


# ---------------------------------------------------------------------------
# Every inner method, pointwise preconditioners and the linearized solve.
# ---------------------------------------------------------------------------


def _symmetric_model():
    """A symmetric positive definite Jacobian with an uneven diagonal, for CG and MINRES."""
    a, b = dense_problem(4, 0.05)
    half = 0.5 * (a + a.T)
    return Model(half @ half + np.diag(np.linspace(1.0, 30.0, len(b))), 2.0 * b, cubic=0.5)


def _diagonal(node):
    """``setup``: the exact product, and a diagonal whose rows this rank does not own are NaN."""
    exact_jvp(node)
    (diag,) = new_fields(node.solver, ["diag"])
    diag.from_numpy(node.scatter(np.diag(node.model.jacobian(np.zeros(len(node.model.b))))))
    node.solver.preconditioner = DiagonalPreconditioner(node.solver.layout, diag)
    inner = node.solver.linear_solver
    if getattr(inner, "z", diag) is None:
        # CG places z at its first preconditioned solve; Taichi allows that on this thread only.
        inner.z = inner.build_field("z")
        inner.place_fields(inner.z)
        inner.finalize()


@pytest.mark.parametrize(
    ("method", "preconditioned"),
    [(m, False) for m in KRYLOV_METHODS] + [(m, True) for m in KRYLOV_METHODS if m != "minres"],
)
def test_every_inner_method_matches_the_serial_solve(method, preconditioned):
    """Mutations caught: an inner solver built off the space, or a preconditioner whose rows
    outside this rank's ownership reach a sum (they are NaN)."""
    model = _symmetric_model()
    setup = _diagonal if preconditioned else exact_jvp
    kw = {"method": method, "krylov_maxiter": 100, "setup": setup}
    serial = _serial(model, **kw)
    results = run_world(lambda w, r: _solve_program(w, r, model, **kw))
    check_same_on_every_rank(results)
    assert serial["status"] == results[0]["status"] == "converged"
    assert results[0]["iters"] == serial["iters"]
    root = exact_root(model, serial["x"])
    assert excess(gather(results, "x"), root, 1e-8) <= 1.0
    if preconditioned:
        plain = _serial(model, **{**kw, "setup": exact_jvp})
        inner = [sum(h["krylov_iters"] for h in run["history"]) for run in (results[0], plain)]
        assert inner[0] < inner[1]


def test_a_linearized_solve_with_a_user_product_matches_the_dense_one():
    model = _symmetric_model()
    rhs = np.linspace(-1.0, 2.0, len(model.b))
    start = np.linspace(0.0, 0.5, len(model.b))

    def program(world, rank):
        node = Rank(world, rank, model, method="cg", krylov_maxiter=200)
        _diagonal(node)
        node.set_x(start)
        b, out = new_fields(node.solver, ["b", "out"])
        b.from_numpy(node.scatter(rhs))

        def run():
            record = node.solver.solve_linearized(node.x, node.F, b, out, atol=1e-11)
            return {**record, "out": node.own(out)}

        return run

    results = run_world(program)
    assert {r["krylov_info"] for r in results} == {0}
    assert len({r["krylov_iters"] for r in results}) == 1
    assert excess(gather(results, "out"), np.linalg.solve(model.jacobian(start), rhs), 1e-9) <= 1.0


# ---------------------------------------------------------------------------
# The several-rank envelope: everything outside it is refused by name.
# ---------------------------------------------------------------------------


def _entry_program(world, rank, *, entry="solve", setup=None, linearized=None, **kw):
    """One rank's program on the small agreement problem, entering through ``entry``
    (``"solve"``, ``"step"`` or ``"linearized"``, the last with the options ``linearized``);
    returns ``(outcome, detail)``."""
    options = {"method": "fgmres", "split": AGREE_SPLIT}
    options.update(kw)
    node = Rank(world, rank, _agree_model(), **options)
    if setup is not None:
        setup(node)
    rhs, out = new_fields(node.solver, ["rhs", "out"])
    rhs.from_numpy(node.scatter(np.ones(len(node.model.b))))

    def run():
        try:
            if entry == "solve":
                result = node.solver.solve(node.x, node.F, tol=1e-9)
                return ("ok", result["status"])
            if entry == "step":
                node.solver.step(node.x, node.F)
                return ("ok", "step")
            result = node.solver.solve_linearized(
                node.x, node.F, rhs, out, atol=1e-9, **(linearized or {})
            )
            return ("ok", result["krylov_info"])
        except Exception as exc:  # the test compares what each rank raised
            return (type(exc).__name__, str(exc))

    return run


@pytest.fixture
def short_wait(monkeypatch):
    import _helpers.fake_ranks as fake_ranks

    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)


def _inner_gmres(world, rank, layout, space):
    from tisolvers.linear.gmres import GMRESSolver

    return GMRESSolver(layout, dtype=ti.f64, restart=8, space=space)


class _Coupled:
    """A preconditioner (the identity) that does not declare a pointwise apply."""

    def assemble(self):
        pass

    def apply(self, z, r):
        z.copy_from(r)


def _with(attribute, value):
    def setup(node):
        setattr(node.solver, attribute, value)

    return setup


def _user_masked(node):
    exact_jvp(node)
    product = node.solver.jac_vec_product_user
    node.solver.set_jacobian_vector_product(product, masked_apply=lambda out, v, a: product(out, v))


#: Each refusal: the rank programs' options and a fragment of the message naming it.
REFUSALS = {
    "direct_step": ({"entry": "step"}, "a direct step() is not qualified on several ranks"),
    "solve_linearized_with_fd": (
        {"entry": "linearized"},
        "solve_linearized with the built-in finite-difference product is not qualified",
    ),
    "injected_linear_solver": (
        {"inner": _inner_gmres},
        "an injected or replaced linear_solver is not",
    ),
    "coupled_preconditioner": (
        {"setup": _with("preconditioner", _Coupled())},
        "the preconditioner _Coupled, whose apply is neither pointwise nor exchanges its ghosts, is not",
    ),
    "preconditioned_minres": (
        {"method": "minres", "setup": _diagonal},
        "method='minres' with the preconditioner DiagonalPreconditioner is not",
    ),
    "flags_with_fd": ({"flags": 1}, "failure flags with the built-in finite-difference"),
    "masked_apply": ({"setup": _user_masked}, "masked_apply"),
    "direction_observer": (
        {"setup": _with("direction_observer", lambda solver, info: None)},
        "direction_observer is",
    ),
    "nonmonotone": ({"ls_nonmonotone_M": 3}, "ls_nonmonotone_M=3 is"),
    "adaptive_c1": ({"armijo_c1_adapt": True}, "armijo_c1_adapt=True is"),
    "f32_dtype": ({"dtype": ti.f32, "space_dtype": ti.f32}, "dtype f32"),
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_an_option_outside_the_envelope_is_refused_on_every_rank(short_wait, name):
    """Mutation caught: an option outside the several-rank envelope admitted (or refused
    on one rank only, leaving its peer in the first collective). Both ranks use it, and
    both raise ``CollectiveFailure`` at the agreement naming it, before any residual
    evaluation."""
    overrides, fragment = REFUSALS[name]
    world = LockstepWorld(2)
    results = world.run([_entry_program(world, r, **overrides) for r in range(2)])
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert all(fragment in r[1] for r in results), results


def test_an_option_outside_the_envelope_on_one_rank_is_raised_on_every_rank(short_wait):
    """Mutation caught: a refusal raised rank-locally. Rank 1 alone uses a window of 3;
    rank 0, inside the envelope, would wait in the solve's first collective. Both raise at
    the agreement."""
    world = LockstepWorld(2)
    results = world.run([_entry_program(world, 0), _entry_program(world, 1, ls_nonmonotone_M=3)])
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert "ls_nonmonotone_M=3" in results[1][1] and "peer rank" in results[0][1], results


def test_an_f32_default_fp_is_refused_on_every_rank(short_wait, taichi_suite_init):
    """Mutation caught: an f32 ``default_fp`` admitted with f64 fields."""
    taichi_suite_init(default_fp=ti.f32)
    world = LockstepWorld(2)
    results = world.run([_entry_program(world, r) for r in range(2)])
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert all("default_fp f32" in r[1] for r in results), results


def test_the_envelope_with_a_user_product_flags_scale_and_assembler_solves():
    """Inside the envelope: a user product with failure flags, a number scale and a tangent
    assembler on both ranks solve together."""

    def setup(node):
        exact_jvp(node)
        node.solver.set_residual_scale(lambda: 1.0)
        node.solver.set_tangent_assembler(lambda: None)

    world = LockstepWorld(2)
    results = world.run([_entry_program(world, r, setup=setup, flags=1) for r in range(2)])
    assert results == [("ok", "converged")] * 2, results


@pytest.mark.parametrize(
    ("other", "messages"),
    [
        (False, ("ranks disagree on assemble_tangent",) * 2),
        (np.array([1, 2]), ("failed on a peer rank", "assemble_tangent=")),
    ],
    ids=["another value", "no truth value"],
)
def test_ranks_agree_on_whether_a_linearized_solve_assembles_the_tangent(
    short_wait, other, messages
):
    """An assembler may exchange data, so either every rank runs it or none does."""
    world, assembled = LockstepWorld(2), []

    def setup(node):
        exact_jvp(node)
        node.solver.set_tangent_assembler(lambda: assembled.append(node.rank))

    programs = [
        _entry_program(
            world, r, entry="linearized", setup=setup, linearized={"assemble_tangent": switch}
        )
        for r, switch in enumerate((True, other))
    ]
    results = world.run(programs)
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert all(m in r[1] for m, r in zip(messages, results, strict=True)), results
    assert assembled == []


def test_ranks_in_different_entry_points_with_equal_options_fail_together(short_wait):
    """50 is the default iteration limit of ``solve``; the tolerances are equal too."""
    world = LockstepWorld(2)
    programs = [
        _entry_program(world, 0, setup=exact_jvp),
        _entry_program(world, 1, entry="linearized", setup=exact_jvp, linearized={"maxiter": 50}),
    ]
    results = world.run(programs)
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert all("ranks disagree on entry point" in r[1] for r in results), results


def test_a_one_rank_space_is_not_narrowed():
    """One rank: a direct step and ``solve_linearized`` run, with ``cg``."""
    world = LockstepWorld(1)
    results = world.run([_entry_program(world, 0, entry="step", method="cg", split=((0, 6),))])
    assert results == [("ok", "step")], results
    world = LockstepWorld(1)
    results = world.run([_entry_program(world, 0, entry="linearized", split=((0, 6),))])
    assert results[0][0] == "ok", results


# ---------------------------------------------------------------------------
# The Armijo test at its threshold.
# ---------------------------------------------------------------------------


def _trial_norms(records):
    """Setup: record every line-search trial norm of each rank, in order."""

    def setup(node):
        norm = node.solver._residual_norm

        def recorded(field):
            value = norm(field)
            if field is node.solver.F_trial:
                records.setdefault(node.rank, []).append(value)
            return value

        node.solver._residual_norm = recorded

    return setup


def _straddling_c1(trial, base, alpha):
    """The largest ``c1`` that accepts the trial at ``alpha``, and the next float above."""
    assert trial < base

    def accept(c):
        return trial < base and trial <= (1.0 - c * alpha) * base

    c1 = (1.0 - trial / base) / alpha
    while accept(np.nextafter(c1, 4.0)):
        c1 = np.nextafter(c1, 4.0)
    while not accept(c1):
        c1 = np.nextafter(c1, -4.0)
    above = np.nextafter(c1, 4.0)
    assert accept(c1) and not accept(above)
    return float(c1), float(above)


@pytest.mark.parametrize("world_size", [1, 4], ids=["serial", "four_ranks"])
def test_the_armijo_decision_at_its_threshold_is_the_same_on_every_rank(world_size):
    """At ``c1`` one float apart around ``(1 - ||F_trial|| / ||F||) / alpha`` of the trial
    the first search accepts (the second, at ``alpha = 0.1``; the full step raises
    ``||F||`` for any ``c1``), the trial is accepted, then rejected, by every rank
    together: the comparison reads the same reduced trial norm everywhere. A rank comparing
    a rank-local or differently ordered norm would split exactly here. ``c1`` changes
    nothing before that comparison, and the 4-rank norms are reproducible for a fixed
    partition, so the threshold is the one the ranks compute."""
    model = newton_model()
    kw = {"method": "gmres", "eta_choice": "constant", "eta_constant": 1e-4}

    def first_search(c1):
        records = {}
        options = dict(kw, armijo_c1=c1)
        if world_size == 1:
            out = [_serial(model, setup=_trial_norms(records), **options)]
        else:
            out = run_world(
                lambda w, r: _solve_program(w, r, model, setup=_trial_norms(records), **options)
            )
            check_same_on_every_rank(out)
        assert all(v == records[0] for v in records.values())
        return out[0]["history"][0], records[0]

    first, trials = first_search(1e-4)
    k = first["ls_backtracks"]
    assert k >= 1 and first["ls_success"]
    accept_c1, reject_c1 = _straddling_c1(trials[k], first["F_norm_old"], first["alpha"])
    again, trials_again = first_search(accept_c1)
    assert trials_again[: k + 1] == trials[: k + 1]
    assert (again["ls_backtracks"], again["alpha"]) == (k, first["alpha"])
    rejected, trials_rejected = first_search(reject_c1)
    assert trials_rejected[: k + 1] == trials[: k + 1]
    assert rejected["ls_backtracks"] > k


# ---------------------------------------------------------------------------
# A periodic stencil whose residual refreshes its ghosts (tipf-shaped).
# ---------------------------------------------------------------------------

#: One implicit Allen-Cahn step on a periodic grid of ``N_DENSE`` points (unit spacing):
#: ``F(u) = u - u_old + DT (-D Lap u + u^3 - u)``, ``Lap`` the 3-point Laplacian.
HALO_DT, HALO_D = 0.4, 1.0


def _halo_u_old():
    grid = np.arange(N_DENSE)
    rng = np.random.default_rng(21)
    return 0.9 * np.sin(2.0 * np.pi * grid / N_DENSE) + 0.2 * rng.standard_normal(N_DENSE)


def _halo_rows(ext, u_old):
    """``F`` of the points of ``ext`` (one ghost on either side of the owned points)."""
    u = ext[1:-1]
    lap = ext[:-2] - 2.0 * u + ext[2:]
    return u - u_old + HALO_DT * (-HALO_D * lap + u**3 - u)


def _halo_program(world, rank, *, method):
    """One rank (``world=None``: the serial run on the whole periodic grid, no ghosts).

    The residual refreshes the ghosts of ``x`` through the world on every call, the
    perturbed evaluations of the finite-difference product included, then applies the
    stencil to the owned points (NaN elsewhere)."""
    u_old_glob = _halo_u_old()
    node = Rank(world, rank, Model(np.eye(N_DENSE), np.zeros(N_DENSE)), method=method)
    node.set_x(u_old_glob)
    u_old = u_old_glob[node.lo : node.hi]
    solver = node.solver

    def residual():
        xs = node.x.to_numpy().astype(np.float64)
        fs = np.full(node.size, np.nan)
        if world is None:
            fs[:] = _halo_rows(np.concatenate([xs[-1:], xs, xs[:1]]), u_old)
        else:
            refresh_periodic_ghosts(world, rank, xs, node.lo, node.hi, node.box, N_DENSE)
            node.x.from_numpy(xs)
            b0, b1 = node.box
            if b1 > b0:
                fs[b0:b1] = _halo_rows(xs[b0 - 1 : b1 + 1], u_old)
        node.F.from_numpy(fs)
        node.evaluations += 1

    solver.set_residual(residual)

    def run():
        result = solver.solve(node.x, node.F, max_iters=30, tol=1e-10, collect_history=True)
        return {
            "status": result["status"],
            "iters": result["iters"],
            "history": result["history"],
            "x": node.own(node.x),
            "log": node.log(),
            "evaluations": node.evaluations,
        }

    return run


@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_a_periodic_stencil_with_a_ghost_refresh_matches_the_serial_solve(method):
    """The tipf contract: four ranks (rank 1 owns nothing), a periodic 3-point stencil plus
    a cubic reaction, the residual refreshing its ghosts through the world on every call,
    finite-difference products. Every rank takes the same decisions as the serial run,
    step by step, and the solution matches it."""
    serial = _halo_program(None, 0, method=method)()
    results = run_world(lambda w, r: _halo_program(w, r, method=method))
    check_same_on_every_rank(results)
    assert len({r["evaluations"] for r in results}) == 1
    assert serial["status"] == results[0]["status"] == "converged"
    assert results[0]["iters"] == serial["iters"] >= 3
    check_same_history(results[0], serial, fd=True)
    assert excess(gather(results, "x"), serial["x"], 1e-8) <= 1.0


def _halo_jv_program(world, rank, *, method, stale_perturbed):
    """One rank's finite-difference product ``J v`` of the halo residual at ``u_old``.

    ``stale_perturbed`` is the mutation: the perturbed evaluation (the product's first,
    on every rank alike, so the collectives still match, a rank owning nothing included)
    skips the ghost refresh and reads the ghosts the storage holds; the evaluation at the
    base iterate still refreshes them. ``v`` is zero on the ghosts, so the stale ghosts are
    the base values, finite."""
    u_glob = _halo_u_old()
    node = Rank(world, rank, Model(np.eye(N_DENSE), np.zeros(N_DENSE)), method=method)
    node.set_x(u_glob)
    u_old = u_glob[node.lo : node.hi]
    solver = node.solver
    since_base = [None]  # evaluations since the base one

    def residual():
        xs = node.x.to_numpy().astype(np.float64)
        perturbed = since_base[0] == 1
        if since_base[0] is not None:
            since_base[0] += 1
        if not (stale_perturbed and perturbed):
            refresh_periodic_ghosts(world, rank, xs, node.lo, node.hi, node.box, N_DENSE)
            node.x.from_numpy(xs)
        fs = np.full(node.size, np.nan)
        b0, b1 = node.box
        if b1 > b0:
            fs[b0:b1] = _halo_rows(xs[b0 - 1 : b1 + 1], u_old)
        node.F.from_numpy(fs)

    solver.set_residual(residual)
    v, out = new_fields(solver, ["v", "out"])
    vs = np.zeros(node.size)
    vs[node.owned] = HALO_V[node.lo : node.hi]
    v.from_numpy(vs)
    active = ti.field(ti.i32, shape=())
    active[None] = 1

    def run():
        solver._eval_F()  # F(x) at the base iterate, ghosts refreshed
        since_base[0] = 1
        if method == "fgmres":
            solver._jacobian_vector_product_masked(out, v, active)
        else:
            solver._jacobian_vector_product(out, v)
        return node.own(out)

    return run


HALO_V = np.random.default_rng(23).uniform(0.5, 1.5, N_DENSE)  # no zero neighbour


def _halo_exact_jv(u, v):
    lap_v = np.roll(v, 1) - 2.0 * v + np.roll(v, -1)
    return v + HALO_DT * (-HALO_D * lap_v + (3.0 * u**2 - 1.0) * v)


@pytest.mark.parametrize("stale_perturbed", [False, True], ids=["refreshed", "stale_mutation"])
@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_a_perturbed_evaluation_without_a_ghost_refresh_misses_the_neighbour_derivative(
    method, stale_perturbed
):
    """The mutation isolated: only the perturbed evaluations skip the refresh, for a known
    direction with a nonzero perturbation on every neighbour. With the refresh every row of
    ``J v`` matches the exact product to the finite-difference noise. Without it each row
    next to a rank boundary misses exactly ``DT D v_nb`` for each neighbour ``nb`` owned
    by another rank (the stencil's ``-DT D`` coupling read from a stale ghost), and every
    interior row is unchanged."""
    u = _halo_u_old()
    want = _halo_exact_jv(u, HALO_V)
    results = run_world(
        lambda w, r: _halo_jv_program(w, r, method=method, stale_perturbed=stale_perturbed)
    )
    got = np.concatenate(results)
    missing = np.zeros(N_DENSE)
    if stale_perturbed:
        for lo, hi in DENSE_SPLIT:
            if hi > lo:
                missing[lo] += HALO_DT * HALO_D * HALO_V[(lo - 1) % N_DENSE]
                missing[hi - 1] += HALO_DT * HALO_D * HALO_V[hi % N_DENSE]
    boundary = missing != 0.0
    assert boundary.sum() == (6 if stale_perturbed else 0)
    assert np.abs(got - (want + missing)).max() <= 1e-6, got - want
    if stale_perturbed:
        assert np.abs(got - want)[boundary].min() >= 0.1  # the error is the whole coupling


# ---------------------------------------------------------------------------
# Admission from the state the solve will use (not from the construction).
# ---------------------------------------------------------------------------


def _admission_program(world, rank, *, setup=None, between=None, split=AGREE_SPLIT, **kw):
    """One rank on the small agreement problem. With ``between`` a first solve runs, then
    ``between(node)`` changes the solver and a second solve starts from zero. Returns
    ``(outcome, detail, residual evaluations of the last solve)``."""
    options = {"method": "fgmres", "split": split}
    options.update(kw)
    node = Rank(world, rank, _agree_model() if split is AGREE_SPLIT else newton_model(), **options)
    if setup is not None:
        setup(node)

    def run():
        before = node.evaluations
        try:
            if between is not None:
                node.solver.solve(node.x, node.F, tol=1e-9)
                node.set_x(np.zeros(len(node.model.b)))
                between(node)
                before = node.evaluations
            result = node.solver.solve(node.x, node.F, tol=1e-9)
            return ("ok", result["status"], node.evaluations - before)
        except Exception as exc:  # the test compares what each rank raised
            return (type(exc).__name__, str(exc), node.evaluations - before)

    return run


def _on_rank(rank, change):
    """``change(node)`` on ``rank`` only."""

    def apply(node):
        if node.rank == rank:
            change(node)

    return apply


def _refused_before_any_evaluation(results, fragment, *, culprit=None):
    """Every rank raised ``CollectiveFailure`` at the Newton agreement, before its first
    residual evaluation; the culprit names ``fragment`` (every rank does if ``culprit`` is
    None) and its peers say a peer failed."""
    assert [r[0] for r in results] == ["CollectiveFailure"] * len(results), results
    assert [r[2] for r in results] == [0] * len(results), results
    for k, r in enumerate(results):
        if culprit is None or k == culprit:
            assert fragment in r[1], results
        else:
            assert "peer rank" in r[1], results


class _PointwiseScaled(IdentityPreconditioner):
    """A pointwise preconditioner the inner solver accepts on several ranks."""

    POINTWISE_APPLY = True


def _spare_gmres(*, on_space):
    """Setup: build (on the main thread, as Taichi requires) a GMRES of the same class as
    the method-built one, serial or on the same space, for ``_swap_in_spare``."""

    def setup(node):
        space = node.solver.space if on_space else None
        node.spare = GMRESSolver(node.solver.layout, dtype=ti.f64, restart=8, space=space)

    return setup


def _swap_in_spare(node):
    node.solver.linear_solver = node.spare


#: Blocking review findings: what each case changes, the culprit rank (None: every rank)
#: and the fragment the refusal names.
EFFECTIVE_STATE = {
    # A rank without a residual callback (the agreement recorded no residual).
    "residual_missing": (
        {"setup": _on_rank(1, lambda node: node.solver.set_residual(None))},
        1,
        "residual callback is missing or not callable",
    ),
    "residual_not_callable": (
        {"setup": _on_rank(0, lambda node: node.solver.set_residual(42))},
        0,
        "residual callback is missing or not callable",
    ),
    # Rank 1 owns nothing; its caller assumed it had no residual to give.
    "residual_missing_on_an_empty_rank": (
        {
            "split": DENSE_SPLIT,
            "setup": _on_rank(1, lambda node: node.solver.set_residual(None)),
        },
        1,
        "residual callback is missing or not callable",
    ),
    # The inner solver replaced between solves (injection recorded only at construction).
    "inner_replaced_by_a_serial_gmres_on_one_rank": (
        {
            "method": "gmres",
            "setup": _spare_gmres(on_space=False),
            "between": _on_rank(1, _swap_in_spare),
        },
        1,
        "an injected or replaced linear_solver",
    ),
    "inner_replaced_on_every_rank": (
        {"method": "gmres", "setup": _spare_gmres(on_space=True), "between": _swap_in_spare},
        None,
        "an injected or replaced linear_solver",
    ),
    # A preconditioner installed on the inner solver (nk.preconditioner stays None).
    "inner_preconditioner_on_one_rank": (
        {
            "between": _on_rank(
                1, lambda node: node.solver.linear_solver.set_preconditioner(_PointwiseScaled())
            )
        },
        1,
        "a preconditioner set on the inner solver",
    ),
    "inner_preconditioner_on_every_rank": (
        {"between": lambda node: node.solver.linear_solver.set_preconditioner(_PointwiseScaled())},
        None,
        "a preconditioner set on the inner solver",
    ),
}


@pytest.mark.parametrize("name", sorted(EFFECTIVE_STATE))
def test_the_admission_reads_the_state_the_solve_will_use(short_wait, name):
    """Mutation caught: an admission built from the construction. A missing residual, an
    inner solver replaced or given a preconditioner after construction passed the Newton
    agreement, and a rank then failed (or ran a local inner solve) while its peers waited
    in a residual's halo exchange or a reduction. Now every rank raises at the agreement,
    before any residual evaluation."""
    overrides, culprit, fragment = EFFECTIVE_STATE[name]
    world = LockstepWorld(len(DENSE_SPLIT) if overrides.get("split") is DENSE_SPLIT else 2)
    results = world.run([_admission_program(world, r, **overrides) for r in range(world.size)])
    _refused_before_any_evaluation(results, fragment, culprit=culprit)


def test_inner_restart_ceilings_that_differ_are_refused_although_the_public_values_match(
    short_wait,
):
    """Mutation caught: the agreement compared the public ``krylov_restart_max``. Both
    FGMRES ranks start at restart 4, with ceilings 4 and 8; both public values are then set
    to 8. At restart 4 a rejected direction would make rank 0 leave the retry loop while
    rank 1 escalates into another inner agreement. Now the allocated ceilings are compared."""

    def public_eight(node):
        node.solver.krylov_restart_max = 8

    world = LockstepWorld(2)
    results = world.run(
        [
            _admission_program(
                world, r, krylov_restart=4, krylov_restart_max=4 + 4 * r, setup=public_eight
            )
            for r in range(2)
        ]
    )
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert [r[2] for r in results] == [0, 0], results
    assert all("inner restart ceiling" in r[1] for r in results), results


def test_the_agreement_carries_the_inner_solver_s_restart_and_ceiling():
    """The two restart entries of the agreement are the inner solver's allocated base
    restart and ceiling, not the public attributes (which no longer reach the agreement)."""
    model = _agree_model()
    world = LockstepWorld(1)
    node = Rank(world, 0, model, split=((0, 6),), method="fgmres", krylov_restart=4)
    solver = node.solver
    solver.krylov_restart, solver.krylov_restart_max = 99, 99
    signature = dict(
        zip(NewtonKrylov.NEWTON_SIGNATURE, solver._newton_signature(5, 1e-9), strict=True)
    )
    assert signature["inner restart"] == 4.0
    assert signature["inner restart ceiling"] == float(solver.linear_solver._max_restart)


def _scale_calls_step(node):
    """Setup: a residual scale whose callback calls the public ``step`` once."""
    solver = node.solver
    seen = []

    def scale():
        if not seen:
            try:
                solver.step(node.x, node.F)
                seen.append("ok")
            except RuntimeError as exc:
                seen.append(f"RuntimeError: {exc}")
        return 1.0

    solver.set_residual_scale(scale)
    node.scale_seen = seen


def test_a_scale_callback_that_calls_step_is_refused_on_every_rank(short_wait):
    """Mutation caught: the public ``step`` admitted any call made while ``solve`` runs as
    the loop's own. A scale callback (it runs after the step returns) calling ``step``
    skipped the agreement and ran a nested step. Now the call raises ``RuntimeError`` in the
    callback on every rank (each rank's callback does the same here; the guard is
    rank-local) and the solve goes on as without it."""
    model = newton_model()
    kw = {"method": "gmres", "eta_choice": "constant", "eta_constant": 1e-4}

    def with_scale(node):
        node.solver.set_residual_scale(lambda: 1.0)

    want = run_world(lambda w, r: _solve_program(w, r, model, setup=with_scale, **kw))
    got = run_world(lambda w, r: _solve_program(w, r, model, setup=_scale_calls_step, **kw))
    for r in got:
        seen = r["node"].scale_seen
        assert len(seen) == 1 and seen[0].startswith("RuntimeError"), seen
        assert "running" in seen[0]
    check_same_on_every_rank(got)
    assert repr(history_of(got[0])) == repr(history_of(want[0]))
    assert gather(got, "x").tobytes() == gather(want, "x").tobytes()


#: Medium review finding: invalid or unknown option values. ``construct`` is passed to the
#: culprit's constructor (``None``: every rank), ``setup`` changes an attribute afterwards.
INVALID_OPTIONS = {
    "stall_ratio_at_construction": ({"krylov_stall_ratio": -1.0}, 1, "krylov_stall_ratio"),
    "floor_factor_at_construction": ({"residual_floor_factor": 0.0}, 1, "residual_floor_factor"),
    "unknown_method_at_construction": ({"method": "lu"}, 1, "method='lu'"),
    "restart_at_construction": ({"krylov_restart": 1}, 1, "krylov_restart"),
    "restart_above_the_cap": ({"krylov_restart": 101}, 0, "krylov_restart"),
    "stall_ratio_changed_everywhere": (
        {"setup": lambda node: setattr(node.solver, "krylov_stall_ratio", float("nan"))},
        None,
        "krylov_stall_ratio=nan",
    ),
    "ls_interp_unknown_everywhere": (
        {"setup": lambda node: setattr(node.solver, "ls_interp", "cubic")},
        None,
        "ls_interp='cubic'",
    ),
    "eta_choice_unknown_everywhere": ({"eta_choice": "fixed"}, None, "eta_choice='fixed'"),
}


@pytest.mark.parametrize("name", sorted(INVALID_OPTIONS))
def test_an_invalid_option_value_is_an_admission_error_on_every_rank(short_wait, name):
    """Mutations caught: a bad value raised at construction on one rank only (its peers
    then wait in the first collective), and an unknown ``ls_interp`` or ``eta_choice`` on
    every rank silently selecting the fallback. On several ranks both are kept for the
    agreement and raised there by every rank, before any residual evaluation."""
    options, culprit, fragment = INVALID_OPTIONS[name]
    setup = options.get("setup")
    construct = {k: v for k, v in options.items() if k != "setup"}
    world = LockstepWorld(2)

    def program(r):
        kw = construct if culprit is None or r == culprit else {}
        if setup is not None and (culprit is None or r == culprit):
            kw = dict(kw, setup=setup)
        return _admission_program(world, r, **kw)

    results = world.run([program(r) for r in range(2)])
    _refused_before_any_evaluation(results, fragment, culprit=culprit)


@pytest.mark.parametrize(
    "options, error",
    [
        ({"krylov_stall_ratio": -1.0}, ValueError),
        ({"residual_floor_factor": 0.0}, ValueError),
        ({"method": "lu"}, ValueError),
        ({"krylov_restart": 1}, AssertionError),
    ],
)
@pytest.mark.parametrize("on_space", [False, True], ids=["serial", "one_rank_space"])
def test_serial_and_one_rank_validation_raise_at_construction_as_before(options, error, on_space):
    """Serial (and one-rank) validation is unchanged: the constructor raises."""
    layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
    space = CollectiveSpace(layout, None, None, dtype=ti.f64) if on_space else None
    with pytest.raises(error):
        NewtonKrylov(layout, dtype=ti.f64, space=space, **options)


HUGE_SCALE = 1e200  # above sqrt(DBL_MAX): its square overflows


def test_a_finite_scale_above_sqrt_dbl_max_keeps_its_floor():
    """Mutation caught: squaring each rank's scale before the sum. ``1e200`` on rank 0 and
    zero elsewhere is the representable global scale ``1e200``; its square overflowed and
    the floor vanished on every rank. Now each rank divides by the global maximum before
    squaring (one ``max_floats`` and one ``sum_floats``, only when a scale is set)."""

    def build(world, rank):
        node = Rank(world, rank, _agree_model(), split=AGREE_SPLIT, method="fgmres")
        node.solver.set_residual_scale(lambda: HUGE_SCALE if rank == 0 else 0.0)

        def run():
            before = len(node.log())
            value = node.solver._residual_scale_value()
            return value, [c[0] for c in node.log()[before:]]

        return run

    results = run_world(build, size=2)
    assert [r[0] for r in results] == [HUGE_SCALE] * 2, results
    assert all(r[1][-2:] == ["max", "sum"] for r in results), results


# ---------------------------------------------------------------------------
# Malformed caller values: no rank raises alone before the agreement.
# ---------------------------------------------------------------------------

_SURROGATE = "\ud800"  # a string UTF-8 cannot encode

#: Each malformed value: where it goes (a constructor argument, an attribute set after
#: construction, the failure flags, a ``solve`` argument), its name and value, and what a
#: serial solve and a one-rank space raise with it, construction and solve together
#: (``None``: it completes; a pair where the two differ). These are the types of the code
#: before this change (932802860's serial validation; on a one-rank space a method that
#: UTF-8 cannot encode, set after construction, raised ``UnicodeEncodeError`` in the
#: agreement before and now falls back as in a serial solve).
MALFORMED = {
    "restart_string": ("init", "krylov_restart", "8", TypeError),
    "restart_none": ("init", "krylov_restart", None, TypeError),
    "restart_nan": ("init", "krylov_restart", float("nan"), ValueError),
    "restart_huge": ("init", "krylov_restart", 10**400, ValueError),
    "restart_max_string": ("init", "krylov_restart_max", "x", TypeError),
    "maxiter_string": ("init", "krylov_maxiter", "40", TypeError),
    "maxiter_none": ("init", "krylov_maxiter", None, TypeError),
    "method_surrogate": ("init", "method", _SURROGATE, ValueError),
    "method_none": ("init", "method", None, ValueError),
    "nonmonotone_string": ("init", "ls_nonmonotone_M", "x", ValueError),
    "nonmonotone_inf": ("init", "ls_nonmonotone_M", float("inf"), OverflowError),
    "c1_adapt_array": ("init", "armijo_c1_adapt", np.array([1, 2]), ValueError),
    "c1_min_string": ("init", "armijo_c1_min", "x", ValueError),
    "tangent_freq_unknown": ("init", "tangent_update_freq", "weekly", ValueError),
    "tangent_freq_none": ("init", "tangent_update_freq", None, ValueError),
    "stall_ratio_string": ("init", "krylov_stall_ratio", "x", ValueError),
    "stall_ratio_inf": ("init", "krylov_stall_ratio", float("inf"), ValueError),
    "floor_factor_none": ("init", "residual_floor_factor", None, TypeError),
    "floor_factor_negative": ("init", "residual_floor_factor", -1.0, ValueError),
    "reduction_mode_unknown": ("init", "reduction_mode", "fast", AssertionError),
    "dtype_string": ("init", "dtype", "f64", ValueError),
    "layout_string": ("init", "nk_layout", "scalar", AttributeError),
    "name_surrogate": ("init", "name", _SURROGATE, TypeError),
    "fd_epsilon_string": ("init", "finite_diff_epsilon", "1e-8", TypeError),
    "fd_epsilon_nan": ("init", "finite_diff_epsilon", float("nan"), ValueError),
    "ls_iters_float": ("init", "max_ls_iters", 10.0, TypeError),
    "c1_string": ("init", "armijo_c1", "x", TypeError),
    "eta_initial_none": ("init", "eta_initial", None, TypeError),
    "line_search_array": ("init", "line_search", np.array([1, 2]), ValueError),
    "jvp_not_callable": ("init", "jac_vec_product", 42, TypeError),
    "ls_interp_surrogate_later": ("attr", "ls_interp", _SURROGATE, None),
    "restart_max_string_later": ("attr", "krylov_restart_max", "8", None),
    "stall_ratio_string_later": ("attr", "krylov_stall_ratio", "0.5", None),
    "flags_not_fields": ("flags", None, ("x",), (TaichiCompilationError, ValueError)),
    "max_iters_string": ("solve", "max_iters", "30", TypeError),
    "max_iters_float": ("solve", "max_iters", 30.0, TypeError),
    "tol_string": ("solve", "tol", "1e-9", TypeError),
    "tol_none": ("solve", "tol", None, TypeError),
    "collect_history_array": ("solve", "collect_history", np.array([1, 2]), ValueError),
}


def _malformed_program(world, rank, case, *, culprit=1):
    """One rank on the small agreement problem (``world=None``: serial, the whole problem);
    rank ``culprit`` takes the malformed value. Returns ``(outcome, detail)``."""
    where, key, value, _ = MALFORMED[case]
    bad = world is None or world.size == 1 or rank == culprit
    options = {
        "method": "fgmres",
        "split": AGREE_SPLIT if world is None or world.size > 1 else ((0, 6),),
    }
    if world is None:
        options.pop("split")
    if bad and where == "init":
        options[key] = value
    solve_kw = {"tol": 1e-9}
    if bad and where == "solve":
        solve_kw[key] = value
    # Built on the main thread, as Taichi requires; a construction error is this rank's
    # outcome (its peer then meets it, or not, in the first collective).
    try:
        node = Rank(world, rank, _agree_model(), **options)
        if bad and where == "attr":
            setattr(node.solver, key, value)
        if bad and where == "flags":
            node.solver.set_residual_failure_flags(value)
        built = None
    except Exception as exc:  # the test compares what each rank raised
        built = (type(exc).__name__, str(exc))

    def run():
        if built is not None:
            return built
        try:
            result = node.solver.solve(node.x, node.F, **solve_kw)
            return ("ok", result["status"])
        except Exception as exc:  # the test compares what each rank raised
            return (type(exc).__name__, str(exc))

    return run


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_a_malformed_value_on_one_rank_fails_every_rank_at_the_agreement(
    short_wait, taichi_suite_init, case
):
    """Mutation caught: a caller value that raises on one rank before the agreement
    (``krylov_restart="8"`` in the ceiling arithmetic, a method that UTF-8 cannot encode
    in the signature, ...), or that passes the agreement and then raises on that rank
    alone (``max_iters=30.0`` reaching ``range``, ``tol="1e-9"`` reaching a comparison):
    its peer waits in a collective until the timeout. On two ranks, with the value on rank
    1, both raise ``CollectiveFailure`` at the agreement and neither times out. Serial and
    on a one-rank space the same exception type as before is raised (or the solve runs)."""
    expected = MALFORMED[case][3]
    if not isinstance(expected, tuple):
        expected = (expected, expected)
    world = LockstepWorld(2)
    results = world.run([_malformed_program(world, r, case) for r in range(2)])
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert "peer rank" in results[0][1] and "peer rank" not in results[1][1], results
    # A construction that raises leaves Taichi's fields builder open: a new program each.
    taichi_suite_init()
    serial = _malformed_program(None, 0, case)()
    taichi_suite_init()
    one = LockstepWorld(1)
    one_rank = one.run([_malformed_program(one, 0, case)])[0]
    for outcome, want in zip((serial, one_rank), expected, strict=True):
        if want is None:
            assert outcome[0] == "ok", outcome
        else:
            assert outcome[0] == want.__name__, (outcome, want)


@pytest.mark.parametrize("argument", ["x", "F"])
@pytest.mark.parametrize("form", ["dtype", "size"])
def test_a_wrong_field_on_one_rank_fails_every_rank_at_the_agreement(short_wait, argument, form):
    world = LockstepWorld(2)
    nodes = [Rank(world, r, _agree_model(), method="fgmres", split=AGREE_SPLIT) for r in range(2)]
    size = nodes[1].size
    wrong = ti.field(ti.f32, shape=size) if form == "dtype" else ti.field(ti.f64, shape=size + 1)
    wrong.fill(0.0)
    fields = [{"x": n.x, "F": n.F} for n in nodes]
    fields[1][argument] = wrong

    def program(node, operands):
        def run():
            try:
                return ("ok", node.solver.solve(operands["x"], operands["F"], tol=1e-9)["status"])
            except Exception as exc:  # the test compares what each rank raised
                return (type(exc).__name__, str(exc))

        return run

    peer, own = world.run([program(n, f) for n, f in zip(nodes, fields, strict=True)])
    assert peer[0] == own[0] == "CollectiveFailure", (peer, own)
    assert "peer rank" in peer[1]
    what = "have the solver's dtype" if form == "dtype" else "be a Taichi field"
    assert f"{argument} must {what}" in own[1]
    assert [n.evaluations for n in nodes] == [0, 0]
