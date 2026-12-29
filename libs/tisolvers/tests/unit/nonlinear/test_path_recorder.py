"""``PathRecorder`` tags limit and turning points from accepted step records, and
``ArcLengthSolver.solve`` reports the same points as a caller that drives ``step`` and the
recorder itself, under every ``history`` mode.
"""

import pytest
from _helpers.arc_length_problems import softening_spring

from tisolvers.nonlinear import PathRecorder

# 70 steps of at most 0.1 carry the softening spring past its second fold.
DS0, DS_MIN, DS_MAX, TOL, N_STEPS = 0.05, 1e-4, 0.1, 1e-10, 70


def _steps_and_kinds(turning_points):
    return [(tp["step"], tp["kind"]) for tp in turning_points]


def _record(step, lam, dlam, sign=0.0, monitor=None):
    rec = {"step": step, "lam": lam, "dlam": dlam, "tangent_sign": sign}
    if monitor is not None:
        rec["monitor"] = monitor
    return rec


class TestTags:
    def test_load_turning_point_is_the_step_whose_increment_reversed(self):
        recorder = PathRecorder()
        recs = [
            recorder.add(_record(0, 1.0, 1.0)),
            recorder.add(_record(1, 2.0, 1.0)),
            recorder.add(_record(2, 1.5, -0.5)),
            recorder.add(_record(3, 1.0, -0.5)),
        ]
        assert [r["turning"] for r in recs] == [None, None, ["load"], None]
        assert recorder.turning_points == [{"step": 2, "lam": 1.5, "kind": "load"}]
        assert recorder.lam_history == [1.0, 2.0, 1.5, 1.0]
        assert recorder.limit_points == []

    def test_limit_point_is_listed_for_the_previous_step(self):
        # The tangent predictor of step 2 ran at the state of step 1 and found the sign reversed.
        recorder = PathRecorder()
        recs = [
            recorder.add(_record(0, 1.0, 1.0, sign=1.0)),
            recorder.add(_record(1, 2.0, 1.0, sign=1.0)),
            recorder.add(_record(2, 1.5, -0.5, sign=-1.0)),
        ]
        assert recorder.limit_points == [(1, 2.0)]
        assert [r["limit_point"] for r in recs] == [False, False, False]

    def test_steps_without_a_tangent_sign_keep_the_last_one(self):
        # A secant step reports sign 0; it neither marks nor hides a reversal.
        recorder = PathRecorder()
        recorder.add(_record(0, 1.0, 1.0, sign=1.0))
        recorder.add(_record(1, 2.0, 1.0, sign=0.0))
        assert recorder.limit_points == []
        recorder.add(_record(2, 1.5, -0.5, sign=-1.0))
        assert recorder.limit_points == [(1, 2.0)]

    def test_displacement_turning_point_needs_two_monitor_increments(self):
        recorder = PathRecorder()
        recs = [
            recorder.add(_record(0, 1.0, 1.0, monitor=0.0)),
            recorder.add(_record(1, 2.0, 1.0, monitor=1.0)),
            recorder.add(_record(2, 3.0, 1.0, monitor=0.5)),
            recorder.add(_record(3, 2.5, -0.5, monitor=1.5)),
        ]
        turning = [r["turning"] for r in recs]
        assert turning == [None, None, ["displacement"], ["load", "displacement"]]
        kinds = [tp["kind"] for tp in recorder.turning_points]
        assert kinds == ["displacement", "load", "displacement"]

    def test_add_returns_the_record_it_was_given(self):
        recorder = PathRecorder()
        rec = _record(0, 1.0, 1.0)
        assert recorder.add(rec) is rec
        assert rec["limit_point"] is False and rec["turning"] is None


def _reference_tags(history):
    """Tags by the plain rule: sign reversals between successive accepted steps.

    Returns ``(limit_flags, turning, limit_points, turning_points)`` for the full
    records of a path with a monitor.
    """
    limit_flags = [False] * len(history)
    turning = []
    limit_points = []
    turning_points = []
    last_sign = 0.0
    for k, rec in enumerate(history):
        sign = rec["tangent_sign"]
        if sign != 0.0 and last_sign != 0.0 and sign != last_sign:
            limit_flags[k - 1] = True
            limit_points.append((k - 1, history[k - 1]["lam"]))
        if sign != 0.0:
            last_sign = sign
        kinds = []
        if k > 0 and history[k - 1]["dlam"] * rec["dlam"] < 0.0:
            kinds.append("load")
        if k > 1:
            inc = rec["monitor"] - history[k - 1]["monitor"]
            prev_inc = history[k - 1]["monitor"] - history[k - 2]["monitor"]
            if prev_inc * inc < 0.0:
                kinds.append("displacement")
        turning.append(kinds or None)
        turning_points.extend({"step": k, "lam": rec["lam"], "kind": kind} for kind in kinds)
    return limit_flags, turning, limit_points, turning_points


def _solve(mode, name):
    prob = softening_spring(psi=0.1, name=name)
    return prob.solver.solve(
        prob.u,
        prob.R,
        lam0=0.0,
        ds0=DS0,
        ds_min=DS_MIN,
        ds_max=DS_MAX,
        max_steps=N_STEPS,
        tol=TOL,
        history=mode,
    )


class TestSolveUsesTheRecorder:
    def test_step_mode_with_the_recorder_matches_solve(self):
        result = _solve("full", "arc_solve")
        assert result["status"] == "max_steps", result["reason"]
        assert len(result["limit_points"]) == 2  # the path was followed through both folds

        prob = softening_spring(psi=0.1, name="arc_steps")
        solver = prob.solver
        recorder = PathRecorder()
        ds = DS0
        for k in range(N_STEPS):
            rec = solver.step(prob.u, prob.R, ds, tol=TOL, ds_min=DS_MIN, step_idx=k)
            assert rec["accepted"], rec["failure"]
            recorder.add(rec)
            ds = solver.next_ds(rec, rec["ds"], ds_min=DS_MIN, ds_max=DS_MAX)

        assert recorder.lam_history == pytest.approx(result["lam_history"], rel=1e-12, abs=1e-12)
        limit_steps, limit_lams = zip(*recorder.limit_points)
        ref_steps, ref_lams = zip(*result["limit_points"])
        assert limit_steps == ref_steps
        assert limit_lams == pytest.approx(ref_lams, rel=1e-12, abs=1e-12)
        turns = _steps_and_kinds(recorder.turning_points)
        assert turns == _steps_and_kinds(result["turning_points"])
        assert len(turns) == 2
        assert ds == pytest.approx(result["ds"], rel=1e-12)

    def test_history_modes_carry_the_same_tags(self):
        full = _solve("full", "arc_full")
        summary = _solve("summary", "arc_summary")
        none = _solve("none", "arc_none")
        assert full["status"] == summary["status"] == none["status"] == "max_steps"

        limit_flags, turning, limit_points, turning_points = _reference_tags(full["history"])
        assert sum(limit_flags) == 2 and len(turning_points) == 2
        # The load factors the accepted steps reported, not a history list of solve().
        lams = [rec["lam"] for rec in full["history"]]
        assert len(lams) == N_STEPS
        for result in (full, summary, none):
            assert result["limit_points"] == limit_points
            assert result["turning_points"] == turning_points
            assert result["lam_history"] == lams
        for result in (full, summary):
            assert [rec["lam"] for rec in result["history"]] == lams
            assert [rec["limit_point"] for rec in result["history"]] == limit_flags
            assert [rec["turning"] for rec in result["history"]] == turning
            assert [rec["step"] for rec in result["history"]] == list(range(N_STEPS))
        assert none["history"] == []
