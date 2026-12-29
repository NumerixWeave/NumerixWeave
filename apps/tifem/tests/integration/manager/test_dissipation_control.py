"""``solver.arc_length.control.type: dissipation`` through the manager.

Two HEX8 blocks bonded by a cohesive interface, pulled apart by a ramp on the top face
(the cohesive snap-back deck): the run starts in the indirect control, switches to the
energy the interface dissipates per step, follows the snap-back on the analytic path
``U = delta + T(delta) L / E``, and switches back. Each energy step dissipates its arc length
and the sum is the analytic dissipation. Replay: after an energy attempt that is refused, and
after an energy step that fails and hands over to the indirect control, displacement, load
factor, committed quadrature history, the solver's previous increment and the next step are
those of a clean run from the same base.
"""

import math

import numpy as np
import pytest
from _helpers.cohesive_two_blocks import G_IC, K_N, LOWER, SIGMA_N, TOP, UPPER, E
from _helpers.cohesive_two_blocks import build_two_block_manager as _manager
from _helpers.cohesive_two_blocks import cohesive_card as _cohesive
from _helpers.cohesive_two_blocks import two_block_raw as _raw
from _helpers.roller_decks import elastic, fixed, ramp, sim_of

STROKE = 4.0e-4
LENGTH, AREA = 2.0, 1.0
DELTA_0 = SIGMA_N / K_N
DELTA_F = 2.0 * G_IC / SIGMA_N


def _traction(delta):
    if delta <= DELTA_0:
        return K_N * delta
    return max(SIGMA_N * (DELTA_F - delta) / (DELTA_F - DELTA_0), 0.0)


def _dissipated(delta):
    """``int T - T delta / 2`` on monotone opening, per unit area."""
    if delta <= DELTA_0:
        return 0.0
    rho = DELTA_F / (DELTA_F - DELTA_0)
    return 0.5 * K_N * rho * DELTA_0 * (min(delta, DELTA_F) - DELTA_0)


def _deck(tmp_path, modulus=E, **control):
    raw = _raw(
        tmp_path,
        materials=[elastic(0, [1, 2], modulus, nu=0.0), _cohesive()],
        dirichlet=[fixed("bottom"), fixed("top", ("z",), ramp(0.0, STROKE))],
        rtol=1.0e-10,
        atol=1.0e-14,
    )
    raw["allow_experimental"] = True
    raw["solver"]["path"] = "arc_length"
    raw["solver"]["arc_length"] = {
        "dlam0": 0.05,
        "max_steps": 200,
        "lam_max": 1.0,
        "control": {
            "type": "dissipation",
            "plus": "iface_upper",
            "minus": "iface_lower",
            "direction": [0.0, 0.0, 1.0],
            "lambda_weight": 5.0e-6,
            **control,
        },
        "predictor": "secant",
        "step_control": "iterations",
        "max_cutbacks": 8,
        "ds_max_factor": 4.0,
        "krylov_rtol": 1.0e-10,
        "tol_constraint": 1.0e-10,
    }
    return raw


def _start(tmp_path, name, modulus=E, dlam0=None, line_search="off", **control):
    path = tmp_path / name
    path.mkdir()
    raw = _deck(path, modulus, **control)
    raw["solver"]["arc_length"]["line_search"] = line_search
    if dlam0 is not None:
        raw["solver"]["arc_length"]["dlam0"] = dlam0
    if control.get("start", "indirect") != "indirect":
        for key in ("plus", "minus", "direction", "lambda_weight"):
            del raw["solver"]["arc_length"]["control"][key]
    manager = _manager(raw)
    manager.strategy.initialize()
    return manager


def _opening(manager):
    u = np.asarray(sim_of(manager).Displacement.to_numpy(), dtype=np.float64)
    return u[UPPER, 2].mean() - u[LOWER, 2].mean(), u[TOP, 2].mean()


def test_the_snap_back_is_traced_under_dissipation_control(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    manager = _start(tmp_path, "run")
    strategy = manager.strategy
    follower = strategy._path_follower
    sw = follower.dissipation
    assert sw is not None and sw.floor == pytest.approx(1e-8 * G_IC * AREA, rel=1e-12)
    rows = []
    for step in range(200):
        if strategy._stop_requested:
            break
        result = strategy._advance_execution_step(step)
        meta = result.metadata["arc_length"]
        delta, U = _opening(manager)
        lam = float(result.metadata["lam"])
        rows.append({"lam": lam, "delta": delta, "U": U, **meta})
        T = _traction(delta)
        assert abs(U - (delta + T * LENGTH / E)) <= 1.0e-6 * DELTA_F
        if delta >= 0.95 * DELTA_F:
            break
    kinds = [e[0] for e in sw.events]
    assert kinds[0] == "enter" and kinds.count("enter") == 1
    energy = [r for r in rows if r["constraint"] == "trial"]
    assert len(energy) >= 4
    lam_e = np.array([r["lam"] for r in energy])
    assert np.any(np.diff(lam_e) < 0)  # the snap-back is followed under energy control
    for r in energy:
        assert r["constraint_measure"] == pytest.approx(r["ds"], rel=1e-9)
        assert r["dissipation"] == pytest.approx(r["ds"], rel=1e-9)
    # Total dissipation along the path equals the analytic D(delta) at the last state.
    total = sum(r["dissipation"] for r in rows)
    assert total == pytest.approx(_dissipated(rows[-1]["delta"]) * AREA, rel=1e-7)
    # The ratio uses the trapezoidal work of the ramp: work = 1/2 (Q0 + Q1) dlambda.
    first = rows[0]
    assert first["work"] == pytest.approx(0.5 * first["Q"] * first["lam"], rel=1e-12)
    assert first["Q"] == pytest.approx(K_N * rows[0]["delta"] * AREA * STROKE, rel=1e-6)
    assert all(r["lam"] > 0.0 for r in energy)


def _state(manager):
    strategy = manager.strategy
    sim = sim_of(manager)
    f = strategy._path_follower
    coh = sim.cohesive_element
    return {
        "u": sim.Displacement.to_numpy().copy(),
        "lam": float(f.arc.lam[None]),
        "damage": coh.damage.to_numpy().copy(),
        "max_delta": coh.max_delta.to_numpy().copy(),
        "du_prev": f.arc.du_prev.to_numpy().copy(),
        "dlam_prev": float(f.arc.dlam_prev[None]),
        "kind": f.arc.constraint_kind,
    }


def _same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key


def _to_energy(manager, extra=2):
    strategy = manager.strategy
    sw = strategy._path_follower.dissipation
    step = 0
    while not sw.active:
        assert strategy._advance_execution_step(step).converged
        step += 1
        assert step < 100
    for _ in range(extra):
        assert strategy._advance_execution_step(step).converged
        step += 1
    assert sw.active
    return step


#: The replay tests run with the corrector line search off and on (the selector reaches the
#: solver and leaves the transaction intact). On this deck the secant predictor lands on the
#: converged state, so these steps take no corrector trial; the replay through backtracked
#: trial states is test_roller_cohesive_decks::test_backtracked_attempts_leave_the_committed_
#: history_untouched (and, in tisolvers, test_arc_length_line_search).
_LINE_SEARCH = ("off", "armijo", "armijo_on_cycle")


@pytest.mark.parametrize("line_search", _LINE_SEARCH)
def test_replay_after_a_refused_energy_attempt(
    fresh_taichi_cpu_runtime_per_test, tmp_path, line_search
):
    """The first energy attempt of a step is refused and cut back; the accepted state and the
    next step equal a clean run from the same base that takes the cut-back arc length."""
    clean = _start(tmp_path, "clean", line_search=line_search)
    run = _start(tmp_path, "run", line_search=line_search)
    k = _to_energy(clean)
    assert _to_energy(run) == k
    _same(_state(clean), _state(run))
    f = run.strategy._path_follower
    check = f.transaction.check
    calls = {"n": 0}

    def refuse_first(record):
        calls["n"] += 1
        return "injected" if calls["n"] == 1 else check(record)

    f.transaction.check = refuse_first
    meta = run.strategy._advance_execution_step(k).metadata["arc_length"]
    f.transaction.check = check
    assert meta["cutbacks"] == 1 and meta["constraint"] == "trial"
    clean.strategy._path_follower.ds = meta["ds"]
    clean.strategy._advance_execution_step(k)
    _same(_state(clean), _state(run))
    clean.strategy._advance_execution_step(k + 1)
    run.strategy._advance_execution_step(k + 1)
    _same(_state(clean), _state(run))


@pytest.mark.parametrize("line_search", _LINE_SEARCH)
def test_replay_after_a_failed_energy_step(
    fresh_taichi_cpu_runtime_per_test, tmp_path, line_search
):
    """Every energy attempt of a step is refused: the step fails, the indirect control comes
    back with its last arc length and retries from the same base. The result equals a clean
    run that leaves energy control at that base by itself."""
    clean = _start(tmp_path, "clean", line_search=line_search)
    run = _start(tmp_path, "run", line_search=line_search)
    k = _to_energy(clean)
    assert _to_energy(run) == k
    f = run.strategy._path_follower
    check = f.transaction.check

    refused = []

    def refuse_energy(record):
        if f.arc.constraint_kind == "trial":
            refused.append(record["ds"])
            return "injected"
        return check(record)

    f.transaction.check = refuse_energy
    meta = run.strategy._advance_execution_step(k).metadata["arc_length"]
    f.transaction.check = check
    assert meta["constraint"] == "linear"
    failures = [r for r in f.failed_attempts if r["step"] == k and r["control"] == "trial"]
    assert len(refused) > 1
    assert [r["ds"] for r in failures] == refused
    assert all(r["reason"] == "rejected:injected" for r in failures)
    assert [e[0] for e in f.dissipation.events][-1] == "leave_after_failure"
    cf = clean.strategy._path_follower
    cf.dissipation.leave("leave_after_failure", k, math.nan)
    clean.strategy._advance_execution_step(k)
    _same(_state(clean), _state(run))
    clean.strategy._advance_execution_step(k + 1)
    run.strategy._advance_execution_step(k + 1)
    _same(_state(clean), _state(run))


def _viscous_path(path):
    path.mkdir()
    raw = _deck(path, 1.0e15, start="load_factor")
    raw["materials"][1]["Cohesive"]["eta_visc"] = 5e-5
    raw["solver"]["mechanical"].update(linear_solver="direct", preconditioner="none")
    arc = raw["solver"]["arc_length"]
    arc.update(dlam0=0.001, time_per_length=2.0, eta_energy=0.5)
    for key in ("plus", "minus", "direction", "lambda_weight"):
        del arc["control"][key]
    manager = _manager(raw)
    manager.strategy.initialize()
    return manager


def test_viscous_switch_and_cutback_replay(fresh_taichi_cpu_runtime_per_test, tmp_path):
    """A rejected energy attempt must leave the next attempt at the same viscous base."""
    clean = _viscous_path(tmp_path / "clean")
    run = _viscous_path(tmp_path / "run")
    for manager in (clean, run):
        f = manager.strategy._path_follower
        sw = f.dissipation
        changes = []
        setter = f.mech_op.set_time_increment
        measure = sw.provider.value
        work = sw.work_rate
        staged = []

        def set_time(dt, setter=setter, changes=changes):
            changes.append(dt)
            setter(dt)

        def probe(measure=measure, f=f, sw=sw):
            assert sw.provider.dt == f.mech_op._time_increment > 0
            return measure()

        def rate(snapshot, work=work, f=f, staged=staged):
            assert f.mech_op._time_increment == f.attempt_dt > 0
            staged.append(f.sim.cohesive_element.damage_new.to_numpy().copy())
            return work(snapshot)

        f.mech_op.set_time_increment = set_time
        sw.provider.value = probe
        sw.work_rate = rate
        first = f.step().metadata["arc_length"]
        assert sw.events[0][0] == "enter"
        assert len(changes) == 4
        assert changes[0] == 0.002 and changes[1] == changes[3] == 0
        assert changes[2] == pytest.approx(first["dissipation"] * 5e-5 / f.cfg.eta_energy)
        assert sw.provider.dt == f.mech_op._time_increment == 0
        np.testing.assert_array_equal(_state(manager)["damage"], staged[-1])
        assert first["attempt_dt"] == pytest.approx(0.002)
        assert first["relaxation"] == 0.0
        assert first["driven"] == first["dissipation"]
        assert first["ratio"] >= f.dissipation.enter_ratio
        assert f.dissipation.active
        delta, _ = _opening(manager)
        d_ri = 1.0 - _traction(delta) / (K_N * delta)
        np.testing.assert_allclose(_state(manager)["damage"], d_ri * 0.002 / 0.00205)
    _same(_state(clean), _state(run))
    f = run.strategy._path_follower
    check = f.transaction.check
    increments = []

    def refuse_first(record):
        increments.append(f.attempt_dt)
        return "injected" if len(increments) == 1 else check(record)

    f.transaction.check = refuse_first
    meta = f.step().metadata["arc_length"]
    f.transaction.check = check
    assert meta["constraint"] == "trial" and meta["cutbacks"] == 1
    assert meta["dissipation"] == pytest.approx(meta["ds"])
    assert increments[1] == pytest.approx(meta["ds"] * 0.0001)
    assert 0 < meta["relaxation"] < meta["dissipation"]
    assert meta["relaxation"] + meta["driven"] == pytest.approx(meta["dissipation"])
    refusal = f.failed_attempts[-1]
    assert refusal["reason"] == "rejected:injected"
    assert refusal["dt"] == increments[0]
    assert refusal["ds"] == 2 * meta["ds"]
    assert increments[0] == changes[2]
    assert increments[1] < increments[0]
    cf = clean.strategy._path_follower
    cf.ds = meta["ds"]
    cf.step()
    _same(_state(clean), _state(run))
    # Exercise the low-ratio exit independently of the onset threshold.
    for follower in (cf, f):
        follower.dissipation.exit_ratio = math.inf
        assert follower.step().metadata["arc_length"]["constraint"] == "trial"
        assert follower.dissipation.events[-1][0] == "leave"
        assert follower.arc.constraint_kind == "load"
    _same(_state(clean), _state(run))


def test_energy_travel_limit_retries_from_committed_load_factor(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    clean = _start(tmp_path, "clean")
    k = _to_energy(clean, extra=0)
    lam0 = _state(clean)["lam"]
    clean.strategy._advance_execution_step(k)
    limit = 0.75 * abs(_state(clean)["lam"] - lam0)
    run = _start(tmp_path, "limited", max_energy_dlam=limit)
    assert _to_energy(run, extra=0) == k
    sw = run.strategy._path_follower.dissipation
    for sign in (-1, 1):
        assert sw.admissible({"lam": lam0 + sign * 2 * limit}) == "energy_travel"
    result = run.strategy._advance_execution_step(k)
    assert result.metadata["arc_length"]["constraint"] == "trial"
    assert abs(result.metadata["lam"] - lam0) <= limit
    assert run.strategy._path_follower.failed_attempts[-1]["reason"] == "rejected:energy_travel"


def _energy_run(manager):
    """Steps to 0.95 of the final opening: per accepted energy step its largest damage
    increment, and the dissipation summed over the path with the last opening."""
    strategy = manager.strategy
    coh = sim_of(manager).cohesive_element
    increments, total, delta = [], 0.0, 0.0
    for step in range(200):
        if strategy._stop_requested or delta >= 0.95 * DELTA_F:
            break
        before = coh.damage.to_numpy().copy()
        meta = strategy._advance_execution_step(step).metadata["arc_length"]
        total += meta["dissipation"]
        delta, _ = _opening(manager)
        if meta["constraint"] == "trial":
            increments.append(float(np.max(coh.damage.to_numpy() - before)))
    return np.array(increments), total, delta


def test_driven_damage_bound_holds_on_every_accepted_energy_step(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    from tifem.Elements.CohesiveInterface import CohesiveInterface

    check = CohesiveInterface.driven_damage

    def refuse(self, X, U, dt):
        raise AssertionError("the driven damage is evaluated with the bound off")

    monkeypatch.setattr(CohesiveInterface, "driven_damage", refuse)
    clean, clean_total, clean_delta = _energy_run(_start(tmp_path, "clean"))
    assert clean_total == pytest.approx(_dissipated(clean_delta) * AREA, rel=1e-7)
    monkeypatch.setattr(CohesiveInterface, "driven_damage", check)

    bound = 0.5 * clean.max()
    run = _start(tmp_path, "bounded", max_driven_damage=bound)
    increments, total, delta = _energy_run(run)
    sw = run.strategy._path_follower.dissipation
    # Without viscosity the driven increment of a consistent history is the damage increment.
    assert np.all(increments <= bound * (1 + 1e-12)), (increments, bound)
    assert len(increments) > len(clean)
    assert sw.driven_rejections + sw.driven_capped > 0
    reasons = [a["reason"] for a in run.strategy._path_follower.failed_attempts]
    assert reasons.count("rejected:driven_damage") == sw.driven_rejections
    # Energy control still books the analytic dissipation along the path.
    assert total == pytest.approx(_dissipated(delta) * AREA, rel=1e-7)
    assert run.strategy.run_counters()["cohesive_driven_damage"] == {
        "route": "energy_control",
        "limit": bound,
        "rejected_attempts": sw.driven_rejections,
        "capped_steps": sw.driven_capped,
    }


def _energy_state(manager):
    """``_state`` with the committed opening and the energy totals of the switch."""
    coh = sim_of(manager).cohesive_element
    sw = manager.strategy._path_follower.dissipation
    return {
        **_state(manager),
        "opening_n": coh.opening_n.to_numpy().copy(),
        "opening_s": coh.opening_s.to_numpy().copy(),
        "prev": sw.prev,
        "work_total": sw.work_total,
        "dissipation_total": sw.dissipation_total,
    }


def test_a_driven_damage_refusal_replays_as_a_clean_smaller_energy_step(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """A converged energy attempt over the bound is refused and cut back; the accepted state
    and the energy totals equal those of a clean run that takes the smaller arc length from
    the same base, and so does the next step, capped alike."""
    probe, clean, run = (_start(tmp_path, name) for name in ("probe", "clean", "run"))
    k = _to_energy(probe)
    assert _to_energy(clean) == k and _to_energy(run) == k
    _same(_energy_state(clean), _energy_state(run))

    # The driven increment of the attempt a run without the bound would accept.
    probe_sw = probe.strategy._path_follower.dissipation
    probe_sw.max_driven_damage = 1.0
    coh = probe_sw.provider.coh
    driven_damage, seen = coh.driven_damage, []

    def record_driven(X, U, dt):
        values = driven_damage(X, U, dt)
        seen.append(float(values.max()))
        return values

    coh.driven_damage = record_driven
    assert probe.strategy._advance_execution_step(k).metadata["arc_length"]["cutbacks"] == 0
    assert len(seen) == 1 and seen[0] > 0.0
    bound = 0.75 * seen[0]

    for manager in (clean, run):
        manager.strategy._path_follower.dissipation.max_driven_damage = bound
    meta = run.strategy._advance_execution_step(k).metadata["arc_length"]
    f = run.strategy._path_follower
    assert meta["cutbacks"] == 1 and meta["constraint"] == "trial"
    assert [a["reason"] for a in f.failed_attempts] == ["rejected:driven_damage"]
    assert f.dissipation.driven_rejections == 1

    clean.strategy._path_follower.ds = meta["ds"]
    clean_meta = clean.strategy._advance_execution_step(k).metadata["arc_length"]
    assert clean_meta["cutbacks"] == 0
    assert clean.strategy._path_follower.dissipation.driven_rejections == 0
    _same(_energy_state(clean), _energy_state(run))
    assert clean.strategy._path_follower.ds == f.ds

    clean.strategy._advance_execution_step(k + 1)
    run.strategy._advance_execution_step(k + 1)
    _same(_energy_state(clean), _energy_state(run))


def test_relaxation_guard_preserves_driven_snapback(fresh_taichi_cpu_runtime_per_test, tmp_path):
    f = _viscous_path(tmp_path / "guard").strategy._path_follower
    f.step()
    sw = f.dissipation
    lam, q = sw.prev
    assert sw.active and q > 0
    sw.work_rate = lambda snapshot: q
    reverse = {"lam": lam / 2, "constraint_measure": 1.0}
    sw._held_work = lambda: 0.4
    assert sw.admissible(reverse) is None
    sw._held_work = lambda: 0.6
    assert sw.admissible(reverse) == "relaxation_dominated"
    assert sw.admissible(dict(reverse, lam=lam)) == "relaxation_dominated"
    assert sw.admissible(dict(reverse, lam=lam * 2)) is None


def test_viscous_energy_clock_refines_after_fixed_entry(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """Halve the energy target at fixed total dissipation and pseudo-time after entry."""

    def solve(n):
        manager = _viscous_path(tmp_path / str(n))
        f = manager.strategy._path_follower
        entry = f.step().metadata["arc_length"]["dissipation"]
        assert f.dissipation.active
        elapsed = 0.0
        for _ in range(n):
            f.ds = 2 * entry / n
            meta = f.step().metadata["arc_length"]
            assert meta["constraint"] == "trial" and meta["cutbacks"] == 0
            elapsed += meta["attempt_dt"]
        assert elapsed == pytest.approx(2 * entry * 5e-5 / f.cfg.eta_energy)
        assert f.dissipation.dissipation_total == pytest.approx(3 * entry)
        state = _state(manager)
        return np.array([state["damage"].mean(), state["lam"]])

    coarse, medium, fine = [solve(n) for n in (4, 8, 16)]
    ratio = abs((medium - fine) / (coarse - medium))
    assert np.all((ratio > 0.3) & (ratio < 0.75)), (coarse, medium, fine)


def test_viscous_path_refines_at_fixed_length(fresh_taichi_cpu_runtime_per_test, tmp_path):
    """Compare equal arc lengths with the same clock, including a forced half step."""

    def solve(n, refuse=False):
        path = tmp_path / str((n, refuse))
        path.mkdir()
        raw = _deck(path, 1.0e15)
        raw["materials"][1]["Cohesive"]["eta_visc"] = 2.0
        raw["solver"]["mechanical"].update(linear_solver="direct", preconditioner="none", atol=1e-6)
        arc = raw["solver"]["arc_length"]
        arc["control"]["type"] = "indirect"
        arc["ds_max_factor"] = 1.0
        manager = _manager(raw)
        manager.strategy.initialize()
        f = manager.strategy._path_follower
        h = 6 * f.ds0 / n
        original = f.transaction.check
        increments = []

        def check(record):
            increments.append(f.attempt_dt)
            if refuse and len(increments) == n // 2:
                return "forced"
            return original(record)

        f.transaction.check = check
        elapsed = 0.0
        for i in range(n):
            f.ds = h
            meta = f.step().metadata["arc_length"]
            elapsed += meta["attempt_dt"]
            if refuse and i == n // 2 - 1:
                assert meta["cutbacks"] == 1
                assert increments[-1] == increments[-2] / 2
                f.ds = h / 2
                elapsed += f.step().metadata["arc_length"]["attempt_dt"]
            else:
                assert meta["cutbacks"] == 0
        assert elapsed == pytest.approx(6.0)
        state = _state(manager)
        return np.array([state["damage"].mean(), state["lam"]])

    coarse, medium, fine = [solve(n) for n in (16, 32, 64)]
    ratio = abs((medium - fine) / (coarse - medium))
    assert np.all((ratio > 0.3) & (ratio < 0.75)), (coarse, medium, fine, ratio)
    assert np.all(abs(solve(32, True) - medium) < abs(medium - fine))


def test_dissipation_control_needs_a_cohesive_interface_and_the_ratios_are_checked(tmp_path):
    from pydantic import ValidationError

    from tifem.Sim_managers.config.schema import SimConfig

    raw = _deck(tmp_path, enter_ratio=0.01, exit_ratio=0.05)
    with pytest.raises(ValidationError, match="exit_ratio"):
        SimConfig(**raw)
    raw = _deck(tmp_path)
    raw["solver"]["arc_length"]["control"]["type"] = "indirect"
    raw["solver"]["arc_length"]["control"]["enter_ratio"] = 0.1
    with pytest.raises(ValidationError, match="belong to type 'dissipation'"):
        SimConfig(**raw)
    raw = _deck(tmp_path)
    raw.pop("allow_experimental")
    raw["solver"]["arc_length"]["control"]["type"] = "dissipation"
    with pytest.raises(ValidationError, match="allow_experimental"):
        SimConfig(**raw)


def test_a_region_whose_resolved_law_has_no_dissipation_gradient_is_refused_by_name(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """The global card (B-K, bk_eta 1, G_Ic != G_IIc) is admitted; a replacement card on a
    region with bk_eta 0.25 and the same unequal toughnesses is not, and the refusal names
    the region (the check runs on the resolved per-element parameters)."""
    raw = _deck(tmp_path)
    card = raw["materials"][1]["Cohesive"]
    card.update(law="bk", bk_eta=1.0)
    raw["mesh"]["cohesive_regions"] = [
        {
            "name": "soft_patch",
            "element_set": "COHESIVE_QUAD4",
            "law": {
                **{k: card[k] for k in ("sigma_n", "sigma_s", "G_Ic", "G_IIc", "K_n", "K_s")},
                "law": "bk",
                "bk_eta": 0.25,
            },
        }
    ]
    with pytest.raises(NotImplementedError, match="soft_patch") as info:
        _manager(raw).strategy.initialize()
    assert "bk_eta = 0.25" in str(info.value)


def test_a_failed_look_ahead_leaves_the_accepted_step_accepted_and_the_control_indirect(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """The entry test probes the continuing secant after the step is committed. A provider
    that raises there must not turn the committed step into a reported failure (a retry
    would then advance twice): the step is accepted, the control stays indirect, the reason
    is recorded, the state is that of a clean run, and the next step advances once and
    enters when the probe works again."""
    clean, run = _start(tmp_path, "clean"), _start(tmp_path, "run")
    f = run.strategy._path_follower
    sw = f.dissipation
    value = sw.provider.value

    def flaky():
        if f.arc._in_secant:
            raise FloatingPointError("injected look-ahead failure")
        return value()

    sw.provider.value = flaky
    k = 0
    while True:
        a = clean.strategy._advance_execution_step(k)
        b = run.strategy._advance_execution_step(k)
        assert b.converged and f.step_index == k + 1
        _same(_state(clean), _state(run) | {"kind": _state(clean)["kind"]})
        if clean.strategy._path_follower.dissipation.active:
            break
        k += 1
        assert k < 50
    meta = b.metadata["arc_length"]
    assert not sw.active and f.arc.constraint_kind == "linear"
    assert [e[0] for e in meta["events"]] == ["lookahead_failed"]
    assert "injected look-ahead failure" in meta["lookahead_failure"]
    assert a.metadata["lam"] == b.metadata["lam"]
    sw.provider.value = value
    run.strategy._advance_execution_step(k + 1)
    assert f.step_index == k + 2 and sw.active
    assert [e[0] for e in sw.events] == ["lookahead_failed", "enter"]


def test_roller_history_carries_the_energy_balance_under_dissipation_control(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """With control.type dissipation, roller_history.csv adds per step the constraint kind and
    measure, the step's external work and dissipation, their ratio and the running totals.
    The totals are the sums of the step values; on this deck the stored energy is known, so
    the balance W = U + D is checked against the analytic U of the bar and the interface. An
    idle roller (seated under the fixed bottom face, never loaded) makes the run write the
    file."""
    from _helpers.roller_decks import history_rows, roller

    raw = _deck(tmp_path)
    raw["contact"] = {
        "rollers": [
            roller(
                "idle",
                "bottom",
                axis=(0.0, 1.0, 0.0),
                radius=0.1,
                center=(0.5, 0.5, -5.0),
                penalty=1.0e13,
            )
        ]
    }
    raw["solver"]["arc_length"]["max_steps"] = 15
    manager = _manager(raw)
    manager.run()
    rows = history_rows(tmp_path / "out")
    assert len(rows) == 15
    keys = (
        "constraint",
        "constraint_measure",
        "step_work",
        "step_dissipation",
        "ratio",
        "work_total",
        "dissipation_total",
    )
    assert all(k in rows[0] for k in keys)
    kinds = [r["constraint"] for r in rows]
    assert kinds[0] == "linear" and "trial" in kinds
    W = np.cumsum([float(r["step_work"]) for r in rows])
    D = np.cumsum([float(r["step_dissipation"]) for r in rows])
    assert np.allclose([float(r["work_total"]) for r in rows], W, rtol=1e-12, atol=0.0)
    assert np.allclose([float(r["dissipation_total"]) for r in rows], D, rtol=1e-12, atol=0.0)
    for r in rows:
        if r["constraint"] == "trial":
            assert float(r["constraint_measure"]) == pytest.approx(float(r["step_dissipation"]))
    # Balance against the exact stored energy of the deck at the last state: bar 1/2 E A eps^2 L
    # over two unit blocks (the stroke drives the top, the bar strain is T / E) plus the
    # interface's recoverable 1/2 T delta.
    delta, _ = _opening(manager)
    T = _traction(delta)
    stored = 0.5 * T * T / E * LENGTH * AREA + 0.5 * T * delta * AREA
    assert W[-1] == pytest.approx(stored + D[-1], rel=1e-3)


#: A bulk stiff enough that the ramp has no snap-back (``|dT/ddelta| L / E < 1``): under load
#: control the interface softens and dissipates while lambda still grows. The interface
#: then fails between lambda = 7.6e-4 and 0.047, so the first step is 5e-4.
STIFF = 1.0e13


@pytest.mark.parametrize("start", ["load_factor", "spherical"])
def test_dissipation_control_starts_from_load_factor_and_spherical(
    fresh_taichi_cpu_runtime_per_test, tmp_path, start
):
    """``start`` names the control before the switch and after it: the path enters energy
    control from it, each energy step dissipates its arc length, the total is the analytic
    dissipation, and leaving puts the start constraint back.

    Entry needs an accepted step that dissipates. ``load_factor`` cannot accept one where
    the limit point in lambda is the damage onset (the snap-back deck), and the spherical
    control fails its first damaged step there (the snap-back turns the path back at once),
    so both run the stiff-bulk deck, where lambda still grows while the interface softens."""
    manager = _start(tmp_path, "run", STIFF, dlam0=5.0e-4, start=start)
    strategy = manager.strategy
    follower = strategy._path_follower
    sw = follower.dissipation
    rows = []
    for step in range(200):
        result = strategy._advance_execution_step(step)
        meta = result.metadata["arc_length"]
        delta, U = _opening(manager)
        rows.append({"lam": float(result.metadata["lam"]), "delta": delta, **meta})
        T = _traction(delta)
        assert abs(U - (delta + T * LENGTH / STIFF)) <= 1.0e-6 * DELTA_F
        if sw.active and len([r for r in rows if r["constraint"] == "trial"]) >= 4:
            break
    kinds = [e[0] for e in sw.events]
    assert kinds == ["enter"]
    before = [r for r in rows if r["constraint"] != "trial"]
    energy = [r for r in rows if r["constraint"] == "trial"]
    assert before and len(energy) >= 4
    if start == "load_factor":
        assert {r["constraint"] for r in before} == {"load"}
        lam = [0.0] + [r["lam"] for r in before]
        for r, dlam in zip(before, np.diff(lam), strict=True):
            assert dlam == pytest.approx(r["ds"], rel=1e-9)  # dlambda = ds
    else:
        assert before[-1]["constraint"] == "spherical"
    for r in energy:
        assert r["dissipation"] == pytest.approx(r["ds"], rel=1e-9)
    total = sum(r["dissipation"] for r in rows)
    assert total == pytest.approx(_dissipated(rows[-1]["delta"]) * AREA, rel=1e-7)

    # Leaving restores the start constraint (load control or the calibrated sphere).
    sw.leave("leave", follower.step_index, 0.0)
    assert follower.arc.constraint_kind == ("load" if start == "load_factor" else "spherical")
    if start == "load_factor":
        lam0 = float(follower.arc.lam[None])
        result = strategy._advance_execution_step(len(rows))
        meta = result.metadata["arc_length"]
        assert meta["constraint"] == "load"
        assert float(result.metadata["lam"]) - lam0 == pytest.approx(meta["ds"], rel=1e-9)


def test_a_load_factor_start_that_stops_at_the_limit_point_before_entry_says_why(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """On the snap-back deck the limit point in lambda is the damage onset: load control
    accepts no dissipating step, so the switch never enters and the step after the peak
    fails. The error says that entry needs an accepted dissipating step."""
    manager = _start(tmp_path, "run", start="load_factor")
    strategy = manager.strategy
    with pytest.raises(RuntimeError) as error:
        for step in range(200):
            strategy._advance_execution_step(step)
    message = str(error.value)
    assert strategy._path_follower.dissipation.events == []
    assert "'load_factor'" in message and "limit point" in message
    assert "accepted step that dissipates" in message


def test_the_energy_floor_takes_the_toughness_of_each_region(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """A region that doubles the toughness doubles its share of the floor (the floor used the
    global card's G_Ic for the whole interface)."""
    raw = _deck(tmp_path)
    raw["mesh"]["cohesive_regions"] = [
        {
            "name": "tough",
            "box": {"min": [-1.0, -1.0, -1.0], "max": [2.0, 2.0, 1.0]},
            "scale": {"toughness": 2.0},
        }
    ]
    manager = _manager(raw)
    manager.strategy.initialize()
    sw = manager.strategy._path_follower.dissipation
    assert sw.floor == pytest.approx(1.0e-8 * 2.0 * G_IC * AREA, rel=1e-12)


def test_an_energy_attempt_with_one_driven_roller_lifted_off_is_refused():
    """The admission of an energy attempt asks every driven roller for a compressive load:
    the sum over the driven rollers can stay positive while one of them has lifted off."""
    from tifem.Sim_managers.strategies._path_following import _DissipationSwitch

    class _Rollers:
        names = ("load_left", "load_right", "support")
        driven_mask = np.array([True, True, False])

        def __init__(self, loads):
            self._loads = np.asarray(loads, dtype=np.float64)

        def loads(self):
            return self._loads

        def actuator_load(self):
            return float(self._loads[self.driven_mask].sum())

    class _Follower:
        rollers = None

    sw = _DissipationSwitch.__new__(_DissipationSwitch)
    sw._f = _Follower()
    sw.start_u = None
    sw.max_energy_dlam = None
    sw.max_driven_damage = None
    record = {"lam": 0.2}
    sw._f.rollers = _Rollers([150.0, 140.0, 290.0])
    assert sw.admissible(record) is None
    sw._f.rollers = _Rollers([300.0, -1.0e-3, 290.0])  # sum positive, one roller lifted off
    assert sw._f.rollers.actuator_load() > 0.0
    assert sw.admissible(record) == "actuator_load_not_positive"
    sw._f.rollers = None
    assert sw.admissible({"lam": -0.1}) == "lambda_not_positive"


@pytest.mark.parametrize("leaves", [False, True])
def test_the_driven_cap_is_counted_only_when_the_next_energy_step_keeps_it(leaves):
    """A retained energy step caps the next arc length at ds * bound / driven exactly; a step
    that leaves the control restores the start arc length and counts no cap."""
    from tifem.Sim_managers.strategies._path_following import _DissipationSwitch

    class _Arc:
        def next_ds(self, record, ds, ds_min, ds_max):
            return min(2.0 * ds, ds_max)

    class _Follower:
        arc = _Arc()
        ds, ds0, step_index, start_kind = 0.0, 0.7, 5, "indirect"
        restored = 0

        def restore_start_constraint(self):
            self.restored += 1

    sw = _DissipationSwitch.__new__(_DissipationSwitch)
    sw._f = _Follower()
    sw.active, sw.ds_entry, sw.indirect_ds = True, 1.0, 0.3
    sw.prev, sw.work_total, sw.dissipation_total = (0.0, 0.0), 0.0, 0.0
    sw.floor, sw.enter_ratio, sw.exit_ratio = 1.0e-12, 1.0, 0.5
    sw.max_driven_damage, sw.driven_capped, sw._driven_last = 0.1, 0, 0.4
    sw.events = []
    # dW = 0.5 * (0 + 2) * 1 = 1, so the ratio is dD.
    dD = 0.2 if leaves else 3.0
    sw.after_accept({"lam": 1.0, "ds": 2.0}, {"dD": dD, "Q": 2.0})
    assert sw._driven_last is None
    if leaves:
        assert not sw.active and sw._f.restored == 1
        assert sw._f.ds == 0.3 and sw.driven_capped == 0
    else:
        assert sw.active and sw._f.restored == 0
        assert sw._f.ds == 2.0 * 0.1 / 0.4 and sw.driven_capped == 1


def test_the_switch_reads_the_host_once_per_accepted_step(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """Documented cost: one host read of M and one of the work rate per accepted step, one
    more M on the entry step (the look-ahead), whatever the iterations and cut-backs."""
    manager = _start(tmp_path, "run")
    strategy = manager.strategy
    sw = strategy._path_follower.dissipation
    count = {"value": 0, "work": 0}
    value, work_rate = sw.provider.value, sw.work_rate

    def counted_value():
        count["value"] += 1
        return value()

    def counted_work(snapshot):
        count["work"] += 1
        return work_rate(snapshot)

    sw.provider.value, sw.work_rate = counted_value, counted_work
    cutbacks = 0
    for step in range(25):
        was_active = sw.active
        before = dict(count)
        meta = strategy._advance_execution_step(step).metadata["arc_length"]
        cutbacks += meta.get("cutbacks") or 0
        entered = sw.active and not was_active
        assert count["value"] - before["value"] == (2 if entered else 1), step
        assert count["work"] - before["work"] == 1, step
    assert [e[0] for e in sw.events][:1] == ["enter"] and cutbacks > 0
