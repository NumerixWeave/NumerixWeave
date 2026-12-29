"""The Anderson mixers and the safeguarded fixed point on emulated ranks through a
``CollectiveSpace``.

The grid points of each channel are cut into the slices that the ranks own
(``_helpers.fake_ranks.LockstepWorld``); a rank may own no point of one channel, or of any.
Every entry a rank does not own holds NaN (``_helpers.split_fields``).

Oracles: the same calls on the whole fields without a space, and the solution of a dense linear
system. Every rank must report the same proposal and see the same reduced values, bit for bit.

No ``from __future__ import annotations``: Taichi reads kernel annotations at runtime.
"""

import dataclasses
import itertools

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
from _helpers.split_fields import RankStorage, outcomes, run_ranks

from tisolvers.nonlinear import AndersonMixer
from tisolvers.nonlinear.safeguarded_anderson import (
    FixedPointEvaluation,
    SafeguardedAndersonConfig,
    SafeguardedAndersonFixedPoint,
    TensorAndersonMixer,
)
from tisolvers.utils.collective import (
    CollectiveFailure,
    CollectiveSpace,
    DistributedReductionsUnsupported,
)
from tisolvers.utils.layout import Layout

SIZES = (23, 9)
# Owned points per rank, one row per channel.
SPLITS = {
    "one": (((0, 23),), ((0, 9),)),
    "two": (((0, 5), (5, 23)), ((0, 7), (7, 9))),
    "three": (((0, 4), (4, 16), (16, 23)), ((0, 5), (5, 6), (6, 9))),
    # The second rank owns nothing, the first only entries of the first channel.
    "three_with_empty": (((0, 5), (5, 5), (5, 23)), ((0, 0), (0, 0), (0, 9))),
}
BACKENDS = ("host", "device")


def require(backend):
    solvers = getattr(getattr(ti, "nw", None), "solvers", None)
    if backend == "device" and not hasattr(solvers, "sym_lstsq"):
        pytest.skip("Taichi has no device small solvers")


def recording(world, rank):
    return InputRecording(world.reductions(rank))


def storages(split, sizes, provider=recording, dtype=ti.f64):
    """The world and, per rank, one storage per channel on one provider."""
    cuts = SPLITS[split]
    world = LockstepWorld(len(cuts[0]))
    ranks = []
    for r in range(world.size):
        p = provider(world, r)
        ranks.append(
            [
                RankStorage(n, world=world, rank=r, rows=cuts[c][r], provider=p, dtype=dtype)
                for c, n in enumerate(sizes)
            ]
        )
    return world, ranks


def whole(sizes, provider=None, dtype=ti.f64):
    return [RankStorage(n, provider=provider, dtype=dtype) for n in sizes]


def history(pairs=4, seed=7):
    """``(d, d_P)`` per pair and channel."""
    rng = np.random.default_rng(seed)
    return [
        ([rng.uniform(0.0, 1.0, n) for n in SIZES], [rng.uniform(0.0, 1.0, n) for n in SIZES])
        for _ in range(pairs)
    ]


def dependent_history():
    """Four pairs whose third residual difference is the sum of the first two."""
    pairs = history(3, seed=11)
    r = [[p - d for d, p in zip(*pair, strict=True)] for pair in pairs]
    d3 = [np.random.default_rng(12).uniform(0.0, 1.0, n) for n in SIZES]
    r3 = [2.0 * c - a for a, _, c in zip(*r, strict=True)]
    return [*pairs, (d3, [d + v for d, v in zip(d3, r3, strict=True)])]


class MixerProgram:
    """One rank's mixer and fields. Calling it observes the pairs and makes every proposal.

    Everything is allocated here, because the emulated ranks run in threads and Taichi
    allocates on the main thread.
    """

    def __init__(self, channels, pairs, *, spaces=None, extra=0, **options):
        self.channels = channels
        self.log = getattr(channels[0].provider, "log", None)
        layouts = [Layout.scalar(1, (s.size,)) for s in channels]
        if channels[0].provider is not None:
            options["space"] = spaces or [s.space() for s in channels]
        self.mixer = AndersonMixer(layouts, dtype=channels[0].dtype, **{"depth": 3, **options})
        self.pairs = [tuple(self.fields(v) for v in pair) for pair in pairs]
        self.pairs += self.pairs[:extra]
        self.lower = self.fields([np.full(n, 0.2) for n in SIZES])
        self.upper = self.fields([np.full(n, 0.7) for n in SIZES])

    def fields(self, arrays):
        return [s.field(a) for s, a in zip(self.channels, arrays, strict=True)]

    def result(self, proposal):
        # nan != nan: the repr compares every field, bit for bit.
        fields = self.mixer.candidate_fields()
        own = [s.owned(f) for s, f in zip(self.channels, fields, strict=True)]
        return proposal, own if proposal.usable else None

    def __call__(self):
        out = []
        for d, p in self.pairs:
            self.mixer.observe(d, p)
            out.append(self.result(self.mixer.propose(self.lower, 0.7)))
            out.append(self.result(self.mixer.propose(self.lower, self.upper)))
            out.append(self.result(self.mixer.propose_unbounded()))
        return out


def check_proposals(ranks, serial, logs):
    """``ranks[r]`` and ``serial`` are lists of ``(proposal, owned arrays per channel)``."""
    for steps in zip(serial, *ranks, strict=True):
        (expected, reference), *mine = steps
        assert len({repr(p) for p, _ in mine}) == 1
        got = mine[0][0]
        for name in ("usable", "reason", "rank", "depth_used"):
            assert getattr(got, name) == getattr(expected, name), name
        for name in ("conditioning", "coefficient_norm", "projection_magnitude"):
            assert getattr(got, name) == pytest.approx(
                getattr(expected, name), rel=1e-10, nan_ok=True
            )
        assert got.clipping_change_norm == pytest.approx(
            expected.clipping_change_norm, rel=1e-10, nan_ok=True
        )
        if expected.usable:
            for c, values in enumerate(reference):
                joined = np.concatenate([own[c] for _, own in mine])
                assert excess(joined, values) <= 1.0
    if len(ranks) > 1:
        assert len({reduced_bits(log) for log in logs}) == 1


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("split", list(SPLITS))
def test_every_rank_mixes_with_the_window_of_the_whole_fields(split, backend):
    require(backend)
    options = {"small_solve_backend": backend, "regularizer": 1e-3, "beta": 0.8}
    pairs = history(6)
    serial = MixerProgram(whole(SIZES), pairs, **options)()
    assert [p.depth_used for p, _ in serial[::3]] == [0, 1, 2, 3, 3, 3]
    world, ranks = storages(split, SIZES)
    programs = [MixerProgram(channels, pairs, **options) for channels in ranks]
    results = run_ranks(world, programs)
    check_proposals(results, serial, [p.log for p in programs])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reduce_rank_window", [False, True])
def test_the_rank_of_the_window_is_that_of_all_ranks(backend, reduce_rank_window):
    """The four-pair window has rank 2 of 3. The first rank also sees rank 1 at depth 2, where
    its own two residual differences are equal, so on its own entries it would mix with less."""
    require(backend)
    pairs = dependent_history()
    first = slice(*SPLITS["two"][0][0])
    # Make the differences r1 - r0 and r2 - r1 equal on the first rank's points.
    r = [[p - d for d, p in zip(*pair, strict=True)] for pair in pairs]
    own_1 = slice(*SPLITS["two"][1][0])
    for c, sel in enumerate((first, own_1)):
        r[2][c][sel] = 2.0 * r[1][c][sel] - r[0][c][sel]
        r[3][c] = 2.0 * r[2][c] - r[0][c]
    pairs = [
        (d, [x + v for x, v in zip(d, rr, strict=True)])
        for (d, _), rr in zip(pairs, r, strict=True)
    ]
    delta = [np.concatenate([(b[c] - a[c]) for c in (0, 1)]) for a, b in itertools.pairwise(r)]
    mine = [
        np.concatenate([(b[0] - a[0])[first], (b[1] - a[1])[own_1]])
        for a, b in itertools.pairwise(r)
    ]
    assert np.linalg.matrix_rank(np.array(delta), tol=1e-9) == 2
    assert np.linalg.matrix_rank(np.array(mine), tol=1e-9) == 1

    options = {"small_solve_backend": backend, "reduce_rank_window": reduce_rank_window}
    serial = MixerProgram(whole(SIZES), pairs, **options)()
    last = serial[-1][0]
    if reduce_rank_window:
        assert (last.usable, last.rank, last.depth_used) == (True, 2, 2)
    else:
        assert (last.reason, last.rank, last.depth_used) == ("rank_deficient", 2, 3)
    world, ranks = storages("two", SIZES)
    programs = [MixerProgram(channels, pairs, **options) for channels in ranks]
    check_proposals(run_ranks(world, programs), serial, [p.log for p in programs])


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_nonfinite_entry_on_one_rank_rejects_the_window_on_every_rank(backend):
    require(backend)
    pairs = history(3)
    pairs[1][1][0][-1] = np.nan  # a point of the last rank
    world, ranks = storages("three_with_empty", SIZES)
    programs = [MixerProgram(c, pairs, small_solve_backend=backend) for c in ranks]
    results = run_ranks(world, programs)
    serial = MixerProgram(whole(SIZES), pairs, small_solve_backend=backend)()
    check_proposals(results, serial, [p.log for p in programs])
    assert [p.reason for p, _ in results[0][3:]] == ["nonfinite"] * 6


@pytest.mark.bit_identity
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_one_rank_that_owns_every_entry_gives_the_serial_bits(taichi_suite_init, backend, dtype):
    require(backend)
    taichi_suite_init(default_fp=dtype, cpu_max_num_threads=1)
    pairs, provider = history(6), CountingReductions()
    options = {"small_solve_backend": backend, "reduce_rank_window": True}
    serial = MixerProgram(whole(SIZES, dtype=dtype), pairs, **options)()
    spaced = MixerProgram(whole(SIZES, provider, dtype), pairs, **options)()
    assert [repr(p) for p, _ in spaced] == [repr(p) for p, _ in serial]
    for (_, a), (_, b) in zip(serial, spaced, strict=True):
        assert (a is None) == (b is None)
        assert a is None or [x.tobytes() for x in a] == [x.tobytes() for x in b]
    assert provider.calls == 0


@pytest.mark.bit_identity
def test_the_device_route_gives_the_bits_of_the_host_route():
    require("device")
    pairs, results = history(5), []
    for provider in (recording, DeviceRankReductions):
        world, ranks = storages("three_with_empty", SIZES, provider)
        programs = [MixerProgram(c, pairs, small_solve_backend="device") for c in ranks]
        results.append(run_ranks(world, programs))
    host, device = results
    for a, b in zip(host, device, strict=True):
        assert repr(a) == repr(b)
    # Sums of host values: the agreement of the space of each channel. The maxima are the
    # agreements of the proposals.
    for channels in ranks:
        assert channels[0].provider.host.count("sum") == 2


BETA = ({}, {"beta": 0.5}, "ranks disagree on beta")
WINDOW = ({}, {"extra": 1}, "ranks disagree on number of observations")


@pytest.mark.parametrize(("first", "second", "message"), [BETA, WINDOW])
def test_ranks_with_different_windows_fail_together(first, second, message):
    world, ranks = storages("two", SIZES)
    programs = [
        MixerProgram(c, history(3), **o) for c, o in zip(ranks, (first, second), strict=True)
    ]

    def last_proposal(p):
        def run():
            for d, dp in p.pairs:
                p.mixer.observe(d, dp)
            return p.mixer.propose(p.lower)

        return run

    for exc in outcomes(world, [last_proposal(p) for p in programs]):
        assert type(exc) is CollectiveFailure
        assert message in str(exc)


def test_a_wrong_argument_on_one_rank_fails_every_rank():
    pairs = history(3)
    world, ranks = storages("two", SIZES)
    programs = [MixerProgram(c, pairs) for c in ranks]
    plane = ti.field(ti.f64, shape=(4, 4))

    def call(p, wrong):
        def run():
            seen = []
            d, dp = p.pairs[0]
            for observed, lower, upper in (
                ((d[:1], dp), p.lower, 1.0),
                ((d, dp), p.lower[:1], 1.0),
                ((d, dp), p.lower, "high"),
                (([None, d[1]], dp), p.lower, 1.0),
                ((d, [dp[0], plane]), p.lower, 1.0),
                ((d, dp), [p.lower[0], None], 1.0),
                ((d, dp), [plane, p.lower[1]], 1.0),
            ):
                p.mixer.reset()
                p.mixer.observe(*(observed if wrong else (d, dp)))
                p.mixer.observe(*p.pairs[1])
                try:
                    p.mixer.propose(lower if wrong else p.lower, upper if wrong else 1.0)
                except Exception as exc:
                    seen.append(exc)
            p.mixer.reset()
            return seen, [p.result(p.mixer.propose(p.lower))[0].reason, *p()]

        return run

    peer, own = run_ranks(world, [call(programs[0], False), call(programs[1], True)])
    assert [type(e) for e in peer[0]] == [type(e) for e in own[0]] == [CollectiveFailure] * 7
    assert all("failed on a peer rank" in str(e) for e in peer[0])
    messages = (
        "d_k has 1 fields",
        "lower has 1",
        "convert",
        "d_k[0] must be a Taichi scalar field",
        "d_P[1] has shape (4, 4)",
        "lower[1] must be a Taichi scalar field",
        "lower[0] has shape (4, 4)",
    )
    for exc, message in zip(own[0], messages, strict=True):
        assert message in str(exc)
    # A reset clears the refusal on every rank.
    assert peer[1][0] == own[1][0] == "warmup"
    assert peer[1][-1][0].usable


def test_a_field_of_another_dtype_on_one_rank_fails_every_rank():
    pairs = history(2)
    world, ranks = storages("two", SIZES)
    programs = [MixerProgram(c, pairs) for c in ranks]
    narrow = ti.field(ti.f32, shape=ranks[1][0].size)

    def call(p, *, observed=False, lower=False):
        def run():
            d, dp = p.pairs[0]
            p.mixer.observe([narrow, d[1]] if observed else d, dp)
            p.mixer.observe(*p.pairs[1])
            return p.mixer.propose([narrow, p.lower[1]] if lower else p.lower)

        return run

    for wrong, name in (({"observed": True}, "d_k[0]"), ({"lower": True}, "lower[0]")):
        peer, own = outcomes(world, [call(programs[0]), call(programs[1], **wrong)])
        assert type(peer) is type(own) is CollectiveFailure
        assert f"{name} must have the mixer's dtype" in str(own)
        for p in programs:
            p.mixer.reset()


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ({"beta": 2.0}, "beta must satisfy"),
        ({"channel_sizes": SIZES}, "channel_sizes cannot be given with a space"),
        ({"depth": 9, "small_solve_backend": "device"}, "depth <= 8"),
    ],
)
def test_a_wrong_constructor_argument_on_one_rank_fails_every_rank(wrong, message):
    world, ranks = storages("two", SIZES)
    programs = [MixerProgram(ranks[0], history(2)), MixerProgram(ranks[1], history(2), **wrong)]
    peer, own = outcomes(world, programs)
    assert type(peer) is type(own) is CollectiveFailure
    assert message in str(own)
    assert "failed on a peer rank" in str(peer)


def test_channels_that_share_a_space_on_one_rank_only_fail_every_rank():
    """The entries are counted once per distinct space, so the ranks would lose step."""
    world, ranks = storages("two", (POINTS,))
    mixers = []
    for r, (s,) in enumerate(ranks):
        space = s.space()
        layouts = [Layout.scalar(1, (s.size,))] * 2
        mixers.append(AndersonMixer(layouts, space=[space, s.space()] if r else space))
    for exc in outcomes(world, [m.propose_unbounded for m in mixers]):
        assert type(exc) is CollectiveFailure
        assert "ranks disagree on space of each channel" in str(exc)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_global_number_of_entries_may_exceed_32_bits(backend):
    """Equal ranks: the means over all entries, so the proposal, are those of one rank."""
    require(backend)
    world, n = 2**24, 200
    layout = Layout.scalar(1, (n,))
    rng = np.random.default_rng(4)
    pairs = [[ti.field(ti.f64, shape=n) for _ in range(2)] for _ in range(4)]
    lower = ti.field(ti.f64, shape=n)
    for f in itertools.chain(*pairs):
        f.from_numpy(rng.uniform(0.0, 1.0, n))
    space = CollectiveSpace(layout, dtype=ti.f64, provider=ScalingReductions(world))
    proposals = []
    for options in ({}, {"space": space}):
        mixer = AndersonMixer([layout], small_solve_backend=backend, **options)
        for d, dp in pairs:
            mixer.observe([d], [dp])
        proposals.append(mixer.propose([lower], 0.5))
        proposals.append(mixer.candidate_fields()[0].to_numpy())
    one, reference, many, values = proposals
    assert space.global_size() == world * n > 2**31
    assert many.usable
    for name in ("coefficient_norm", "projection_magnitude", "clipping_change_norm"):
        assert getattr(many, name) == pytest.approx(getattr(one, name), rel=1e-10)
    assert excess(values, reference) <= 1.0


def test_spaces_that_do_not_fit_are_refused_at_construction_on_one_rank():
    layout, other = Layout.scalar(1, (4,)), Layout.scalar(1, (5,))
    space = CollectiveSpace(layout, dtype=ti.f64)
    with pytest.raises(ValueError, match="dims, kind, component shape or dtype differ"):
        AndersonMixer([other], space=space)
    with pytest.raises(ValueError, match="2 spaces were given for 1 channels"):
        AndersonMixer([layout], space=[space, space])
    with pytest.raises(ValueError, match="share one provider"):
        second = CollectiveSpace(layout, dtype=ti.f64, provider=CountingReductions())
        AndersonMixer([layout, layout], space=[space, second])
    with pytest.raises(TypeError, match="must be a CollectiveSpace"):
        AndersonMixer([layout], space=object())

    class Extended(AndersonMixer):
        pass

    two = CollectiveSpace(layout, dtype=ti.f64, provider=ScalingReductions(2))
    with pytest.raises(DistributedReductionsUnsupported, match="Extended cannot run on 2 ranks"):
        Extended([layout], space=two)


# --------------------------------------------------------------------------
# One tensor field
# --------------------------------------------------------------------------

POINTS, DIM = 23, 2


class TensorProgram:
    """One rank's tensor mixer: observes the pairs and proposes after each."""

    def __init__(self, storage, pairs, **options):
        self.storage, self.log = storage, getattr(storage.provider, "log", None)
        self.mixer = TensorAndersonMixer(
            (storage.size,),
            DIM,
            dtype=storage.dtype,
            space=storage.space((DIM, DIM)),
            **{"depth": 3, **options},
        )
        self.pairs = [tuple(storage.field(v) for v in pair) for pair in pairs]
        self.out = storage.field(np.zeros((POINTS, DIM, DIM)))

    def __call__(self):
        results = []
        for x, fx in self.pairs:
            self.mixer.observe(x, fx)
            proposal = self.mixer.propose_into(self.out)
            results.append((proposal, [self.storage.owned(self.out)]))
        return results


def tensor_history(dependent=False):
    rng = np.random.default_rng(3)
    x = [rng.standard_normal((POINTS, DIM, DIM)) for _ in range(5)]
    r = [rng.standard_normal((POINTS, DIM, DIM)) for _ in range(5)]
    if dependent:
        r[3] = 2.0 * r[2] - r[0]
    return [(a, a + b) for a, b in zip(x, r, strict=True)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dependent", [False, True])
@pytest.mark.parametrize("split", list(SPLITS))
def test_every_rank_mixes_one_tensor_field_with_the_whole_window(split, dependent, backend):
    require(backend)
    pairs = tensor_history(dependent)
    serial = TensorProgram(RankStorage(POINTS), pairs, small_solve_backend=backend)()
    assert serial[3][0].depth_used == (2 if dependent else 3)
    world, ranks = storages(split, (POINTS,))
    programs = [TensorProgram(s, pairs, small_solve_backend=backend) for (s,) in ranks]
    check_proposals(run_ranks(world, programs), serial, [p.log for p in programs])


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_tensor_window_with_a_nonfinite_entry_or_another_option_fails_on_every_rank(backend):
    require(backend)
    pairs = tensor_history()
    pairs[1][1][-1, 0, 1] = np.inf
    world, ranks = storages("three_with_empty", (POINTS,))
    programs = [TensorProgram(s, pairs[:3], small_solve_backend=backend) for (s,) in ranks]
    for results in run_ranks(world, programs):
        assert [p.reason for p, _ in results] == ["empty_window", "nonfinite", "nonfinite"]

    world, ranks = storages("two", (POINTS,))
    programs = [
        TensorProgram(s, pairs[:1], regularizer=v)
        for (s,), v in zip(ranks, (0.0, 1e-3), strict=True)
    ]
    for exc in outcomes(world, programs):
        assert type(exc) is CollectiveFailure
        assert "ranks disagree on regularizer" in str(exc)


def test_a_wrong_tensor_field_on_one_rank_fails_every_rank():
    pairs = tensor_history()[:3]
    world, ranks = storages("two", (POINTS,))
    programs = [TensorProgram(s, pairs) for (s,) in ranks]
    scalar = ti.field(ti.f64, shape=ranks[1][0].size)
    short = ti.Matrix.field(DIM, DIM, ti.f64, shape=3)

    def call(p, wrong):
        def run():
            seen, (x, fx) = [], p.pairs[0]
            for observed, out in (((x, fx), scalar), ((x, short), p.out), ((None, fx), p.out)):
                p.mixer.reset()
                p.mixer.observe(*(observed if wrong else (x, fx)))
                p.mixer.observe(*p.pairs[1])
                try:
                    p.mixer.propose_into(out if wrong else p.out)
                except Exception as exc:
                    seen.append(exc)
            p.mixer.reset()
            return seen, p()[-1][0]

        return run

    peer, own = run_ranks(world, [call(programs[0], False), call(programs[1], True)])
    assert [type(e) for e in peer[0]] == [type(e) for e in own[0]] == [CollectiveFailure] * 3
    messages = ("out_mat must be", "fx_mat has shape (3,)", "x_mat must be")
    for exc, message in zip(own[0], messages, strict=True):
        assert message in str(exc)
    assert peer[1].usable
    assert own[1].usable


# --------------------------------------------------------------------------
# The safeguarded fixed point
# --------------------------------------------------------------------------

N = POINTS * DIM * DIM


def system():
    """A symmetric matrix with eigenvalues in [1, 30], and the solution."""
    rng = np.random.default_rng(5)
    q = np.linalg.qr(rng.standard_normal((N, N)))[0]
    return (q * np.geomspace(1.0, 30.0, N)) @ q.T, rng.standard_normal(N)


class DenseOps:
    """``R(x) = K (x - x*)`` with ``P = I / 30`` on one rank's part of ``x``.

    ``refuse`` maps an evaluation number to the verdict of this rank: ``"nan"`` (a residual norm
    that is not finite) or ``"inadmissible"``. ``local_norm`` returns the norm of the rank's own
    part, which is a wrong use.
    """

    def __init__(self, storage, refuse=None, local_norm=False, notify_at=None):
        self.k, self.solution = system()
        self.storage, self.refuse = storage, refuse or {}
        self.local_norm, self.notify_at = local_norm, notify_at
        self.x = storage.field(np.zeros((POINTS, DIM, DIM)))
        self.calls = self.increments = 0
        self.solver = None

    def evaluate(self):
        self.calls += 1
        x = self.storage.gather(self.x).ravel()
        self.r = self.k @ (x - self.solution)
        own = self.r.reshape(POINTS, -1)[self.storage.rows]
        norm = float(np.linalg.norm(own if self.local_norm else self.r))
        verdict = self.refuse.get(self.calls)
        if verdict == "nan":
            norm = float("nan")
        return FixedPointEvaluation(norm, norm <= 1e-9, verdict != "inadmissible")

    def increment(self, out, omega):
        self.increments += 1
        self.storage.store(out, (-omega / 30.0 * self.r).reshape(POINTS, DIM, DIM))
        if self.increments == self.notify_at:
            self.solver.notify_map_changed()


class SolveProgram:
    def __init__(self, storage, config=None, **ops):
        self.storage, self.log = storage, getattr(storage.provider, "log", None)
        self.ops = DenseOps(storage, **ops)
        self.solver = self.ops.solver = SafeguardedAndersonFixedPoint(
            (storage.size,),
            DIM,
            config=SafeguardedAndersonConfig(**(config or {})),
            space=storage.space((DIM, DIM)),
        )
        self.trials = []
        self.solver.trial_hook = lambda *trial: self.trials.append(repr(trial))

    def __call__(self):
        result = self.solver.solve(self.ops)
        return result.as_dict(), self.storage.owned(self.ops.x), self.trials


def check_solves(world, programs, serial):
    results = run_ranks(world, programs)
    assert len({repr((r[0], r[2])) for r in results}) == 1
    if world.size > 1:
        assert len({reduced_bits(p.log) for p in programs}) == 1
    info, reference, _ = serial()
    got = results[0][0]
    for name, value in info.items():
        if name not in ("residual_history", "final"):
            assert got[name] == value, name
    x = np.concatenate([r[1] for r in results])
    assert got["converged"]
    # The smallest eigenvalue is 1, so the error is at most the residual norm.
    assert np.abs(x.ravel() - system()[1]).max() <= 1e-9
    assert np.abs(x - reference).max() <= 2e-9
    return got


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("split", list(SPLITS))
def test_the_fixed_point_takes_the_same_path_on_every_rank(split, backend):
    require(backend)
    config = {"small_solve_backend": backend}
    world, ranks = storages(split, (POINTS,))
    programs = [SolveProgram(s, config) for (s,) in ranks]
    info = check_solves(world, programs, SolveProgram(RankStorage(POINTS), config))
    assert info["anderson_accepted"] > 5


@pytest.mark.parametrize("verdict", ["nan", "inadmissible"])
def test_a_trial_that_one_rank_refuses_is_rejected_on_every_rank(verdict):
    """Evaluation 4 is the first Anderson trial; the last rank refuses it."""
    refuse = {4: verdict}
    world, ranks = storages("three_with_empty", (POINTS,))
    programs = [SolveProgram(s, refuse=refuse if r == 2 else {}) for r, (s,) in enumerate(ranks)]
    serial = SolveProgram(RankStorage(POINTS), refuse=refuse)
    info = check_solves(world, programs, serial)
    assert (info["anderson_rejected"], info["window_restarts"]) == (1, 1)


@pytest.mark.parametrize("verdict", ["nan", "inadmissible"])
def test_an_initial_state_that_one_rank_refuses_ends_every_rank(verdict):
    world, ranks = storages("two", (POINTS,))
    programs = [SolveProgram(s, refuse={1: verdict} if r else {}) for r, (s,) in enumerate(ranks)]
    for info, _, _ in run_ranks(world, programs):
        assert info["status"] == "initial_state_invalid"
        # The refusing rank need not hold the norm of the others, so none is reported.
        assert np.isnan([*info["residual_history"], info["final"]["residual_norm"]]).all()


def test_an_unknown_that_does_not_fit_on_one_rank_fails_before_the_first_evaluation():
    world, ranks = storages("two", (POINTS,))
    programs = [SolveProgram(s) for (s,) in ranks]
    programs[1].ops.x = ti.field(ti.f64, shape=ranks[1][0].size)
    peer, own = outcomes(world, programs)
    assert type(peer) is type(own) is CollectiveFailure
    assert "ops.x must be a Taichi field of 2x2 matrices" in str(own)
    assert [p.ops.calls for p in programs] == [0, 0]


def test_a_changed_map_that_one_rank_reports_restarts_every_window():
    world, ranks = storages("two", (POINTS,))
    programs = [SolveProgram(s, notify_at=4 if r else None) for r, (s,) in enumerate(ranks)]
    info = check_solves(world, programs, SolveProgram(RankStorage(POINTS), notify_at=4))
    assert info["map_changes"] == 1


def test_a_residual_norm_of_one_rank_only_is_refused():
    world, ranks = storages("two", (POINTS,))
    for exc in outcomes(world, [SolveProgram(s, local_norm=True) for (s,) in ranks]):
        assert type(exc) is CollectiveFailure
        assert "ranks disagree on residual_norm" in str(exc)


@pytest.mark.parametrize(
    ("other", "message"),
    [
        ({"safeguard_window": 3}, "ranks disagree on safeguard_window"),
        ({"depth": 9, "small_solve_backend": "device"}, "depth <= 8"),
    ],
)
def test_ranks_with_different_configurations_fail_before_the_first_evaluation(other, message):
    world, ranks = storages("two", (POINTS,))
    programs = [SolveProgram(s, other if r else {}) for r, (s,) in enumerate(ranks)]
    raised = outcomes(world, programs)
    assert [type(e) for e in raised] == [CollectiveFailure] * 2
    assert message in str(raised[1])
    assert [p.ops.calls for p in programs] == [0, 0]


@pytest.mark.bit_identity
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_one_rank_space_solves_with_the_serial_bits(taichi_suite_init, backend):
    require(backend)
    taichi_suite_init(cpu_max_num_threads=1)
    provider = CountingReductions()
    config = dataclasses.asdict(SafeguardedAndersonConfig(small_solve_backend=backend))
    serial = SolveProgram(RankStorage(POINTS), config)()
    spaced = SolveProgram(RankStorage(POINTS, provider=provider), config)()
    assert repr(spaced[0]) == repr(serial[0])
    assert spaced[1].tobytes() == serial[1].tobytes()
    assert provider.calls == 0


def test_a_tensor_field_of_another_dtype_on_one_rank_fails_every_rank():
    world, ranks = storages("two", (POINTS,))
    programs = [TensorProgram(s, tensor_history()[:2]) for (s,) in ranks]
    programs[1].out = ti.Matrix.field(DIM, DIM, ti.f32, shape=ranks[1][0].size)
    peer, own = outcomes(world, programs)
    assert type(peer) is type(own) is CollectiveFailure
    assert "out_mat must have the mixer's dtype" in str(own)
