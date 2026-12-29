"""Mixed energy vectors and the bounded trust region on emulated ranks.

The points of a grid with unequal weights are cut into the slices that the ranks own
(``_helpers.fake_ranks.LockstepWorld``). Every entry a rank does not own holds NaN
(``_helpers.split_fields``). A point has a 3x3 mechanical tensor and a damage value.

The energy is a dense quadratic form, so NumPy checks the optimality conditions of the result
on the gathered arrays. The mechanical block has zero weighted mean. In ``remote`` the first rank
owns no load and no free damage, and only the mean couples its entries to the others.

No ``from __future__ import annotations``: Taichi reads kernel annotations at runtime.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import CountingReductions, DeviceRankReductions, LockstepWorld
from _helpers.krylov_ranks import InputRecording, reduced_bits
from _helpers.split_fields import RankStorage, outcomes, run_ranks

from tisolvers.nonlinear import MixedLBFGSSettings, MixedObjectiveEvaluation, MixedProjectedLBFGS
from tisolvers.nonlinear.bound_trust_region import BoundTrustRegion, TrustRegionSettings
from tisolvers.nonlinear.lbfgs_mixed_box import TrialEvaluationFailure
from tisolvers.utils import EnergyVectorSpace, TaichiEnergyBlockVector
from tisolvers.utils.collective import CollectiveFailure, DistributedReductionsUnsupported

POINTS, COMPS = 9, 10
SPLITS = {
    "one": ((0, 9),),
    "two": ((0, 3), (3, 9)),
    "three": ((0, 3), (3, 4), (4, 9)),
    "three_with_empty": ((0, 3), (3, 3), (3, 9)),
}
WEIGHTS = np.array([0.1, 3.0, 0.4, 7.0, 0.02, 1.0, 5.0, 0.3, 2.0])
# Far enough from round-off, which the smallest weight amplifies, that it decides no step.
TOL = 1e-9
SETTINGS = {"mechanical_tolerance": TOL, "damage_tolerance": TOL, "rms_tolerance": TOL}
SPACE = EnergyVectorSpace("test-grid", "weighted", "weights", "symmetric_tensor_3x3", 2.0, 5.0)


def recording(world, rank):
    return InputRecording(world.reductions(rank))


def storages(split, provider=recording):
    rows = SPLITS[split]
    world = LockstepWorld(len(rows))
    return world, [
        RankStorage(POINTS, world=world, rank=r, rows=rows[r], provider=provider(world, r))
        for r in range(world.size)
    ]


class Vectors:
    """One rank's mixed vectors; the projector removes the weighted mean of the whole grid."""

    def __init__(self, storage, weights=WEIGHTS, space=SPACE):
        self.storage, self.space = storage, space
        self.weights = storage.field(weights)
        self.collective = storage.space()

    def new(self, mechanical=None, damage=None):
        s = self.storage
        zero = np.zeros(POINTS)
        return TaichiEnergyBlockVector(
            s.field(np.zeros((POINTS, 3, 3)) if mechanical is None else mechanical),
            s.field(zero if damage is None else damage),
            self.weights,
            space=self.space,
            projector=self.project,
            collective=self.collective,
        )

    def project(self, out, inp):
        value = self.storage.gather(inp)
        self.storage.store(out, value - np.tensordot(WEIGHTS / WEIGHTS.sum(), value, 1))

    def full(self, vector):
        """The global ``(POINTS, 10)`` array of a vector."""
        gather = self.storage.gather
        mechanical = gather(vector.mechanical).reshape(POINTS, 9)
        return np.column_stack((mechanical, gather(vector.damage)))

    def write(self, out, values):
        values = values.reshape(POINTS, COMPS)
        self.storage.store(out.mechanical, values[:, :9].reshape(POINTS, 3, 3))
        self.storage.store(out.damage, values[:, 9])


# --------------------------------------------------------------------------
# The vectors
# --------------------------------------------------------------------------


def samples():
    rng = np.random.default_rng(8)
    return [
        (rng.uniform(-2.0, 2.0, (POINTS, 3, 3)), rng.uniform(-1.0, 1.0, POINTS)) for _ in range(2)
    ]


@pytest.mark.parametrize("provider", [recording, DeviceRankReductions], ids=["host", "device"])
@pytest.mark.parametrize("split", list(SPLITS))
def test_products_and_norms_are_those_of_the_whole_grid(split, provider):
    a, b = samples()
    world, ranks = storages(split, provider)
    vectors = [Vectors(s) for s in ranks]
    pairs = [(v.new(*a), v.new(*b)) for v in vectors]

    def program(x, y):
        return lambda: (x.dot(y), x.rms_norm(), x.block_max_norms(), x.all_finite())

    results = run_ranks(world, [program(*p) for p in pairs])
    assert len({repr(r) for r in results}) == 1
    dot, rms, largest, finite = results[0]

    def pairing(x, y):
        local = np.einsum("nij,nij->n", x[0], y[0]) + x[1] * y[1]
        return WEIGHTS @ local / WEIGHTS.sum()

    assert dot == pytest.approx(pairing(a, b), rel=1e-12)
    assert rms == pytest.approx(pairing(a, a) ** 0.5, rel=1e-12)
    assert (largest.mechanical_max, largest.damage_max) == tuple(np.abs(v).max() for v in a)
    assert finite is True


def test_a_rank_may_own_only_entries_of_weight_zero():
    a, b = samples()
    weights = WEIGHTS.copy()
    weights[:3] = 0.0
    world, ranks = storages("two")
    pairs = [(v.new(*a), v.new(*b)) for v in (Vectors(s, weights) for s in ranks)]
    results = run_ranks(world, [lambda x=x, y=y: x.dot(y) for x, y in pairs])
    local = np.einsum("nij,nij->n", a[0], b[0]) + a[1] * b[1]
    assert results[0] == results[1] == pytest.approx(weights @ local / weights.sum(), rel=1e-12)


def test_a_failed_test_on_one_rank_fails_every_rank_and_leaves_the_damage():
    (mechanical, damage), _ = samples()
    world, ranks = storages("three_with_empty")
    vectors = [Vectors(s) for s in ranks]
    nan = mechanical.copy()
    nan[-1, 0, 2] = np.nan
    x = [v.new(mechanical, damage) for v in vectors]
    bad = [v.new(nan, damage) for v in vectors]
    crossed = np.zeros(POINTS)
    crossed[-1] = 0.9
    lower = [s.field(np.zeros(POINTS)) for s in ranks]
    raised = [s.field(crossed) for s in ranks]
    upper = [s.field(np.full(POINTS, 0.5)) for s in ranks]
    short = ti.field(ti.f64, shape=2)

    def program(r):
        def run():
            out = [bad[r].all_finite()]
            for lo in (raised[r], short if r == 0 else lower[r]):
                try:
                    x[r].project_damage(lo, upper[r])
                except ValueError as exc:
                    out.append(type(exc).__name__)
                out.append(vectors[r].full(x[r])[:, 9].tolist())
            x[r].project_damage(lower[r], upper[r])
            return [*out, vectors[r].full(x[r])[:, 9].tolist()]

        return run

    kept, clipped = damage.tolist(), np.clip(damage, 0.0, 0.5).tolist()
    for out in run_ranks(world, [program(r) for r in range(3)]):
        assert out == [False, "ValueError", kept, "ValueError", kept, clipped]


def test_bad_weights_or_another_metric_on_one_rank_fail_every_rank():
    a, _ = samples()
    weights = WEIGHTS.copy()
    weights[-1] = -0.5
    world, ranks = storages("two")
    vectors = [Vectors(s, weights).new(*a) for s in ranks]
    for exc in outcomes(world, [v.rms_norm for v in vectors]):
        assert type(exc) is ValueError
        assert "nonnegative" in str(exc)

    other = EnergyVectorSpace("test-grid", "weighted", "w", "symmetric_tensor_3x3", 3.0, 5.0)
    world, ranks = storages("two")
    vectors = [
        Vectors(s, space=space).new(*a) for s, space in zip(ranks, (SPACE, other), strict=True)
    ]
    for exc in outcomes(world, [v.rms_norm for v in vectors]):
        assert type(exc) is CollectiveFailure
        assert "ranks disagree on strain_scale" in str(exc)


# --------------------------------------------------------------------------
# The trust region
# --------------------------------------------------------------------------


class Model:
    """``0.5 x.A x - b.x`` with ``lower <= damage <= upper``; ``M`` is the diagonal metric."""

    def __init__(self, kind):
        rng = np.random.default_rng(21)
        n = POINTS * COMPS
        self.metric = np.repeat(WEIGHTS / WEIGHTS.sum(), COMPS)
        q = np.linalg.qr(rng.standard_normal((n, n)))[0]
        s = (q * np.linspace(1.0, 6.0, n)) @ q.T
        load = rng.standard_normal(n)
        damage = np.arange(9, n, COMPS)
        self.lower, self.upper = np.zeros(POINTS), np.full(POINTS, 0.4)
        if kind == "concave":
            s[damage, damage] -= 6.0
            self.upper[:] = 2.0
        if kind == "remote":
            first = slice(0, 3 * COMPS)
            s[first, :], s[:, first] = 0.0, 0.0
            s[first, first] = 2.0 * np.eye(3 * COMPS)
            load[first] = 0.0
            self.lower[:3] = self.upper[:3] = 0.1
        root = np.sqrt(self.metric)
        self.a, self.b = root[:, None] * s * root, root * load

    def project_mean(self, v):
        v = v.reshape(POINTS, COMPS).copy()
        v[:, :9] -= WEIGHTS / WEIGHTS.sum() @ v[:, :9]
        return v.ravel()

    def gradient(self, x):
        return self.project_mean((self.a @ x - self.b) / self.metric)

    def natural_residual(self, x):
        z = (x - self.gradient(x)).reshape(POINTS, COMPS)
        z[:, 9] = np.clip(z[:, 9], self.lower, self.upper)
        return self.project_mean(z.ravel()) - x


class RankProblem:
    """The model on one rank's fields. ``box_step_limit`` is that of the rank's own entries.

    ``fail`` maps the number of the latest evaluation to what this rank does there: raise the
    exception of a pair ``(operation, exception)`` after the last collective of that operation, or
    for ``"nan gradient"`` spoil an entry of the gradient. Every operation that may fail gathers
    a field first, as a problem that reduces its own numbers does.
    """

    def __init__(
        self, storage, model, *, fail=None, objective=None, certificate="accepted", resolution=0.0
    ):
        self.storage, self.model = storage, model
        self.vectors, self.fail = Vectors(storage), fail or {}
        self.vector_factory = self.vectors.new
        self.objective, self.certificate = objective, certificate
        self.resolution = resolution
        self.lower, self.upper = (storage.field(v) for v in (model.lower, model.upper))
        self.mask = ti.field(ti.i32, shape=storage.size)
        self.calls = 0

    def project(self, out, state):
        if out is not state:
            out.copy_from(state)
        out.project_mechanics()
        out.project_damage(self.lower, self.upper)

    def may_fail(self, operation):
        self.storage.gather(self.lower)
        failure = self.fail.get(self.calls)
        if isinstance(failure, tuple) and failure[0] == operation:
            raise failure[1]

    def evaluate(self, state):
        self.calls += 1
        x = self.vectors.full(state).ravel()
        self.may_fail("evaluate")
        energy = float(0.5 * x @ self.model.a @ x - self.model.b @ x)
        if self.objective is not None:
            energy = self.objective
        return MixedObjectiveEvaluation(energy, "smooth", (x, self.fail.get(self.calls)))

    def copy_gradient(self, out, evaluation):
        x, failure = evaluation.payload
        self.may_fail("copy_gradient")
        g = self.model.gradient(x)
        if failure == "nan gradient":
            g[-1] = np.nan
        self.vectors.write(out, g)

    def energy_change(self, base, trial):
        self.may_fail("energy_change")
        x, p = base.payload[0], trial.payload[0] - base.payload[0]
        model = self.model
        # The projected gradient: the round-off in the mean of ``p`` does no work against it.
        return float((model.metric * model.gradient(x)) @ p + 0.5 * p @ model.a @ p)

    def energy_resolution(self, base, trial):
        self.may_fail("energy_resolution")
        return self.resolution

    def freeze_hessian(self, evaluation):
        return None

    def apply_hessian(self, out, direction, generation):
        d = self.vectors.full(direction).ravel()
        self.vectors.write(out, self.model.project_mean(self.model.a @ d / self.model.metric))

    def own(self, vector):
        rows, owned = self.storage.rows, self.storage.owned(vector.damage)
        return owned, self.model.lower[rows], self.model.upper[rows]

    def free_face(self, point):
        d, lo, hi = self.own(point)
        mask = np.zeros(self.storage.size, dtype=np.int32)
        mask[self.storage.sel] = (d > lo) & (d < hi)
        self.mask.from_numpy(mask)
        return self.mask

    def box_step_limit(self, point, direction):
        d, lo, hi = self.own(point)
        step = self.storage.owned(direction.damage)
        moves = step != 0.0
        room = np.where(step > 0.0, hi - d, lo - d)[moves] / step[moves]
        return max(0.0, float(np.min(room, initial=np.inf)))

    def curvature_diagnostic(self, state, evaluation, generation, budget):
        return SimpleNamespace(
            status="no_negative_curvature_detected", hvps=0, objective_evaluations=0
        )

    def certificate_evaluation_cost(self):
        return 1

    def certify(self, evaluation):
        return SimpleNamespace(
            passed=True, status=self.certificate, objective_evaluations=1, gradient_evaluations=1
        )


class SolveProgram:
    """One rank's trust region. Calling it solves from the lower bound."""

    def __init__(self, storage, model, settings=None, **problem):
        settings = TrustRegionSettings(**SETTINGS, **(settings or {}))
        self.storage = storage
        self.problem = RankProblem(storage, model, **problem)
        self.region = BoundTrustRegion(self.problem, settings)
        self.state = self.problem.vector_factory(None, model.lower)

    def __call__(self):
        r = self.region.solve(self.state)
        path = (r.status, r.iterations, r.work, r.certificate_status)
        values = (r.objective, r.radius, r.trial_log)
        return SimpleNamespace(
            result=r, path=path, values=values, x=self.problem.vectors.full(self.state)
        )


def check_solves(world, programs, serial):
    results = run_ranks(world, programs)
    assert len({repr((r.path, r.values)) for r in results}) == 1
    assert len({r.x.tobytes() for r in results}) == 1
    if world.size > 1:
        assert len({reduced_bits(p.storage.provider.log) for p in programs}) == 1
    reference = serial()
    assert results[0].path == reference.path
    steps = [
        [(t["accepted"], t["valid"], t["radius"]) for t in r.values[2]]
        for r in (results[0], reference)
    ]
    assert steps[0] == steps[1]
    # A field agrees to the f64 parity bound times the condition of the metric.
    assert np.abs(results[0].x - reference.x).max() <= 1e-9
    return results[0]


@pytest.mark.parametrize(
    ("kind", "split"),
    [
        ("convex", "one"),
        ("convex", "two"),
        ("convex", "three"),
        ("convex", "three_with_empty"),
        ("remote", "three_with_empty"),
        ("concave", "three_with_empty"),
    ],
)
def test_every_rank_takes_the_same_path_to_the_bounded_minimum(kind, split):
    model = Model(kind)
    world, ranks = storages(split)
    programs = [SolveProgram(s, model) for s in ranks]
    out = check_solves(world, programs, SolveProgram(RankStorage(POINTS), model))
    assert out.result.accepted, out.path
    x = out.x.ravel()
    assert np.abs(model.natural_residual(x)).max() <= 2.0 * TOL
    damage = x[9::COMPS]
    assert np.all((damage >= model.lower) & (damage <= model.upper))
    bound = (damage == model.lower) | (damage == model.upper)
    assert bound.any()
    if kind != "concave":
        assert not bound.all()
    if kind == "remote":
        # The free damage is on the other ranks.
        assert bound[:3].all()
    if kind == "concave":
        assert any(t["model_status"] == "negative_curvature" for t in out.values[2])


INVALID = TrialEvaluationFailure("local_minimization_failed")


@pytest.mark.parametrize(
    "failure",
    [
        ("evaluate", INVALID),
        ("energy_change", INVALID),
        ("copy_gradient", INVALID),
        "nan gradient",
    ],
    ids=str,
)
def test_a_trial_that_fails_on_one_rank_shrinks_the_radius_on_every_rank(failure):
    model, fail = Model("convex"), {2: failure}
    world, ranks = storages("three_with_empty")
    programs = [SolveProgram(s, model, fail=fail if r == 2 else {}) for r, s in enumerate(ranks)]
    out = check_solves(world, programs, SolveProgram(RankStorage(POINTS), model, fail=fail))
    assert out.result.accepted
    assert out.result.work.invalid_trials == 1
    first = out.values[2][0]
    assert (first["valid"], first["next_radius"]) == (False, 0.25 * first["radius"])


@pytest.mark.parametrize("operation", ["evaluate", "energy_change", "copy_gradient"])
def test_a_floating_point_error_on_one_rank_ends_the_solve_on_every_rank(operation):
    model, fail = Model("convex"), {2: (operation, FloatingPointError("bad entry"))}
    world, ranks = storages("three_with_empty")
    # Another rank's recoverable failure does not turn the end into a smaller step.
    fails = ({2: (operation, INVALID)}, {}, fail)
    programs = [SolveProgram(s, model, fail=f) for s, f in zip(ranks, fails, strict=True)]
    out = check_solves(world, programs, SolveProgram(RankStorage(POINTS), model, fail=fail))
    assert (out.result.status, out.values[2]) == ("nonfinite", ())


@pytest.mark.parametrize("resolution", [np.inf, np.nan])
def test_an_energy_resolution_that_is_not_finite_ends_the_solve_before_a_trial(resolution):
    model = Model("convex")
    world, ranks = storages("two")
    programs = [SolveProgram(s, model, resolution=resolution) for s in ranks]
    serial = SolveProgram(RankStorage(POINTS), model, resolution=resolution)
    out = check_solves(world, programs, serial)
    assert (out.result.status, out.values[2]) == ("energy_resolution_limit", ())


def test_a_state_without_the_space_of_the_region_is_refused_on_every_rank():
    model = Model("convex")
    world, ranks = storages("two")
    programs = [SolveProgram(s, model) for s in ranks]
    vectors = programs[1].problem.vectors
    space, weights = vectors.collective, vectors.weights
    # Such a vector also reads the weights of the entries that the rank does not own.
    vectors.collective, vectors.weights = None, ti.field(ti.f64, shape=ranks[1].size)
    vectors.weights.fill(1.0)
    programs[1].state = vectors.new(None, model.lower)
    vectors.collective, vectors.weights = space, weights
    peer, own = outcomes(world, programs)
    assert type(peer) is type(own) is CollectiveFailure
    assert "must share one collective=" in str(own)
    assert "failed on a peer rank" in str(peer)


def test_a_first_evaluation_that_fails_has_one_status_on_every_rank():
    model = Model("convex")
    failure = {1: ("evaluate", TrialEvaluationFailure("local_reduced_nonsmooth"))}
    for failing, status in (((1,), "evaluation_failed"), ((0, 1), "local_reduced_nonsmooth")):
        world, ranks = storages("two")
        programs = [
            SolveProgram(s, model, fail=failure if r in failing else {})
            for r, s in enumerate(ranks)
        ]
        results = run_ranks(world, programs)
        assert [r.result.status for r in results] == [status] * 2
        assert [r.result.accepted for r in results] == [False] * 2


@pytest.mark.parametrize(
    ("other", "message"),
    [
        ({"settings": {"max_pcg_hvps": 7}}, "ranks disagree on max_pcg_hvps"),
        ({"objective": 1.0}, "ranks disagree on objective"),
        ({"certificate": "refused"}, "ranks disagree on certificate_status"),
    ],
)
def test_what_differs_between_the_ranks_fails_on_every_rank(other, message):
    model = Model("remote")
    world, ranks = storages("two")
    programs = [SolveProgram(s, model, **(other if r else {})) for r, s in enumerate(ranks)]
    for exc in outcomes(world, programs):
        assert type(exc) is CollectiveFailure
        assert message in str(exc)


@pytest.mark.bit_identity
def test_a_one_rank_space_gives_the_serial_bits_and_the_device_route_those_of_the_host(
    taichi_suite_init,
):
    taichi_suite_init(cpu_max_num_threads=1)
    model, provider = Model("convex"), CountingReductions()
    serial = SolveProgram(RankStorage(POINTS), model)()
    spaced = SolveProgram(RankStorage(POINTS, provider=provider), model)()
    assert repr((spaced.path, spaced.values)) == repr((serial.path, serial.values))
    assert spaced.x.tobytes() == serial.x.tobytes()
    assert provider.calls == 0

    results = []
    for reductions in (recording, DeviceRankReductions):
        world, ranks = storages("two", reductions)
        results.append(run_ranks(world, [SolveProgram(s, model) for s in ranks])[0])
    host, device = results
    assert repr((host.path, host.values)) == repr((device.path, device.values))
    assert host.x.tobytes() == device.x.tobytes()


def test_the_mixed_lbfgs_refuses_vectors_that_are_split_between_ranks():
    _, ranks = storages("two")
    problem = RankProblem(ranks[0], Model("convex"))
    with pytest.raises(DistributedReductionsUnsupported, match="MixedProjectedLBFGS"):
        MixedProjectedLBFGS(problem, MixedLBFGSSettings())
