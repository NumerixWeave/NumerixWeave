"""``ArcLengthSolver.step`` with a ``StepTransaction``: which hooks run for accepted, failed
and refused attempts, and that the unknown, the load factor and the application's own state
are back at the last accepted values after a refusal, an exhausted step or an exception,
one raised by a hook or by the solver's own acceptance included.
"""

import pytest
from _helpers.arc_length_problems import cubic_truss, softening_spring, state

TOL = 1e-10
DS = 0.1


class _Spy:
    """Records the hook calls and keeps one host value the way an application would.

    ``history`` stands for state a trial evaluation dirties: every residual
    evaluation overwrites it, ``commit`` stores the accepted load factor in it
    and ``rollback`` puts the last stored one back.
    """

    def __init__(self, prob, refuse=None):
        self.prob = prob
        self.refuse = refuse
        self.calls = []
        self.rollback_states = []  # (u, lam) seen by each rollback
        self.committed = None
        self.history = None
        prob.before_residual = self.mark_trial

    def mark_trial(self):
        self.history = "trial"

    def begin(self):
        self.calls.append("begin")

    def check(self, record):
        self.calls.append("check")
        return self.refuse(record) if self.refuse is not None else None

    def commit(self, record):
        self.calls.append("commit")
        self.committed = record["lam"]
        self.history = self.committed

    def rollback(self, record):
        self.calls.append("rollback")
        self.rollback_states.append(state(self.prob))
        self.history = self.committed


class _ThrowingSpy(_Spy):
    """A spy whose ``begin`` or ``commit`` raises once when armed, before it stores anything."""

    def __init__(self, prob):
        super().__init__(prob)
        self.throw_in = None

    def _call(self, hook):
        self.calls.append(hook)
        if self.throw_in == hook:
            self.throw_in = None
            raise RuntimeError(f"{hook} failed")

    def begin(self):
        self._call("begin")

    def commit(self, record):
        self._call("commit")
        self.committed = record["lam"]
        self.history = self.committed


class _RejectOnce:
    """Step controller that refuses the next converged attempt when armed."""

    def __init__(self):
        self.armed = False

    def next_ds(self, record, ds):
        return ds

    def reject(self, record):
        if self.armed:
            self.armed = False
            return "once"
        return False


def _step(prob, k, ds=DS, transaction=None, **kw):
    return prob.solver.step(prob.u, prob.R, ds, tol=TOL, step_idx=k, transaction=transaction, **kw)


def _two_accepted_steps(prob, transaction=None):
    """Move the spring off the origin so that a wrong restore cannot pass for zero."""
    for k in (0, 1):
        rec = _step(prob, k, transaction=transaction)
        assert rec["accepted"], rec["failure"]
    return state(prob)


def _undisturbed(u2, lam2, **kw):
    """A second solver brought to the same state by the same two steps, with no transaction."""
    ref = softening_spring(psi=0.1, name="arc_ref", **kw)
    assert _two_accepted_steps(ref) == pytest.approx((u2, lam2), rel=1e-12, abs=1e-12)
    return ref


def _assert_same_step(rec, rec_ref):
    assert rec["accepted"] and rec_ref["accepted"]
    assert rec["lam"] == pytest.approx(rec_ref["lam"], rel=1e-12, abs=1e-12)
    assert rec["monitor"] == pytest.approx(rec_ref["monitor"], rel=1e-12, abs=1e-12)
    assert rec["dlam"] == pytest.approx(rec_ref["dlam"], rel=1e-12, abs=1e-12)


class TestHookCounts:
    def test_accepted_step(self):
        prob = softening_spring(psi=0.1)
        spy = _Spy(prob)
        rec = _step(prob, 0, transaction=spy)
        assert rec["accepted"] and rec["cutbacks"] == 0
        assert spy.calls == ["begin", "check", "commit"]
        assert spy.history == rec["lam"] == state(prob)[1]

    def test_refused_attempts_each_get_a_check_and_a_rollback(self):
        prob = softening_spring(psi=0.1)
        spy = _Spy(prob, refuse=lambda record: "too_long" if record["ds"] > 0.03 else None)
        lengths = []
        spy.begin_attempt = lengths.append
        rec = _step(prob, 0, transaction=spy)
        assert lengths == [DS, DS / 2, DS / 4]
        assert rec["accepted"] and rec["cutbacks"] == 2
        assert rec["ds"] == pytest.approx(DS / 4.0)
        assert rec["last_failure"] == "rejected:too_long"
        assert spy.calls == ["begin", "check", "rollback", "check", "rollback", "check", "commit"]
        # Every rollback found the solver back at the start state.
        assert spy.rollback_states == [(0.0, 0.0), (0.0, 0.0)]

    def test_exception_on_retry_does_not_repeat_the_first_failure(self):
        prob = softening_spring(psi=0.1)
        spy = _Spy(prob, refuse=lambda record: "too_long")
        failures = []

        def begin_attempt(ds):
            if ds < DS:
                raise RuntimeError("retry failed")

        def rollback(record):
            failures.append((record["last_failure"], record.get("corrector_iters")))

        spy.begin_attempt = begin_attempt
        spy.rollback = rollback
        with pytest.raises(RuntimeError, match="retry failed"):
            _step(prob, 0, transaction=spy)
        assert failures[0][0] == "rejected:too_long"
        assert failures[0][1] > 0
        assert failures[1] == ("exception:RuntimeError", None)

    def test_failed_attempts_get_a_rollback_and_no_check(self):
        # Two corrector iterations are not enough for a ds = 1 step on the cubic.
        prob = cubic_truss(max_corrector_iters=2, ds_growth=1.0)
        spy = _Spy(prob)
        rec = prob.solver.step(prob.u, prob.R, 1.0, tol=1e-8, step_idx=0, transaction=spy)
        assert rec["accepted"] and rec["cutbacks"] >= 1
        rollbacks = ["rollback"] * rec["cutbacks"]
        assert spy.calls == ["begin", *rollbacks, "check", "commit"]
        assert spy.rollback_states == [(0.0, 0.0)] * rec["cutbacks"]

    def test_exhausted_step_rolls_back_the_last_attempt_too(self):
        prob = softening_spring(psi=0.1, max_cutbacks=2)
        spy = _Spy(prob, refuse=lambda record: "never")
        rec = _step(prob, 0, transaction=spy)
        assert not rec["accepted"]
        assert rec["failure"] == "step_rejected:never" and rec["cutbacks"] == 2
        assert spy.calls == ["begin", *["check", "rollback"] * 3]

    def test_solve_passes_the_transaction_to_every_step(self):
        prob = softening_spring(psi=0.1)
        spy = _Spy(prob)
        result = prob.solver.solve(
            prob.u, prob.R, lam0=0.0, ds0=DS, ds_max=DS, max_steps=3, tol=TOL, transaction=spy
        )
        assert result["status"] == "max_steps", result["reason"]
        assert spy.calls == ["begin", "check", "commit"] * 3
        assert spy.history == result["lam"]


class TestRestoreFromNonzeroState:
    def test_exception_in_the_residual(self):
        prob = softening_spring(psi=0.1)
        spy = _Spy(prob)
        u2, lam2 = _two_accepted_steps(prob, spy)
        assert u2 > 0.0 and lam2 > 0.0
        n_calls = len(spy.calls)

        # The first evaluation of a step is at the start state; the second is at the
        # predicted one, so the unknown and the load factor hold trial values there.
        seen = []

        def fail_at_the_trial_state():
            spy.mark_trial()
            seen.append(state(prob))
            if len(seen) == 2:
                raise RuntimeError("residual failed")

        prob.before_residual = fail_at_the_trial_state
        with pytest.raises(RuntimeError, match="residual failed"):
            _step(prob, 2, transaction=spy)
        assert seen[0] == (u2, lam2) and seen[1] != (u2, lam2)
        assert state(prob) == (u2, lam2)
        assert spy.calls[n_calls:] == ["begin", "rollback"]
        assert spy.rollback_states == [(u2, lam2)]
        assert spy.history == lam2

        # A new attempt with another ds starts clean.
        prob.before_residual = spy.mark_trial
        rec = _step(prob, 2, ds=0.05, transaction=spy)
        ref = _undisturbed(u2, lam2)
        _assert_same_step(rec, _step(ref, 2, ds=0.05))
        assert spy.history == rec["lam"]

    def test_check_refuses_until_the_cutbacks_run_out(self):
        prob = softening_spring(psi=0.1, max_cutbacks=2)
        spy = _Spy(prob)
        u2, lam2 = _two_accepted_steps(prob, spy)
        spy.refuse = lambda record: "never"
        rec = _step(prob, 2, transaction=spy)
        assert not rec["accepted"] and rec["failure"] == "step_rejected:never"
        assert state(prob) == (u2, lam2)
        assert spy.rollback_states == [(u2, lam2)] * 3
        assert spy.history == lam2

        spy.refuse = None
        rec = _step(prob, 2, ds=0.05, transaction=spy)
        ref = _undisturbed(u2, lam2, max_cutbacks=2)
        _assert_same_step(rec, _step(ref, 2, ds=0.05))

    def test_controller_rejects_once(self):
        ctrl = _RejectOnce()
        prob = softening_spring(psi=0.1, step_control=ctrl)
        spy = _Spy(prob)
        u2, lam2 = _two_accepted_steps(prob, spy)
        n_calls = len(spy.calls)
        ctrl.armed = True
        rec = _step(prob, 2, transaction=spy)
        assert rec["accepted"] and rec["cutbacks"] == 1 and rec["ds"] == DS / 2.0
        assert rec["last_failure"] == "rejected:once"
        # The controller refused the first attempt, so the transaction was not asked about it.
        assert spy.calls[n_calls:] == ["begin", "rollback", "check", "commit"]
        assert spy.rollback_states == [(u2, lam2)]
        assert spy.history == rec["lam"]

        # Same path as a solver that took the shorter step at once, this step and the next.
        ref = _undisturbed(u2, lam2, step_control=_RejectOnce())
        _assert_same_step(rec, _step(ref, 2, ds=DS / 2.0))
        _assert_same_step(_step(prob, 3, ds=0.08, transaction=spy), _step(ref, 3, ds=0.08))


class TestThrowingHook:
    """``begin``, the solver's own acceptance or ``commit`` raises in the third step of a
    secant path.
    """

    @staticmethod
    def _assert_retry_matches_undisturbed(prob, spy, u2, lam2):
        # The secant predictor of the retry scales the increment of the last accepted
        # step. An increment kept from the step that was undone would show in dlam_pred:
        # the path is curved, so the two increments differ in direction.
        rec = _step(prob, 2, ds=0.05, transaction=spy)
        ref = _undisturbed(u2, lam2, predictor="secant")
        rec_ref = _step(ref, 2, ds=0.05)
        _assert_same_step(rec, rec_ref)
        assert rec["tangent_sign"] == 0.0  # a secant step
        assert rec["dlam_pred"] == pytest.approx(rec_ref["dlam_pred"], rel=1e-12, abs=1e-12)
        assert rec["corrector_iters"] == rec_ref["corrector_iters"]
        assert spy.history == rec["lam"]

    @pytest.mark.parametrize("hook", ["begin", "commit"])
    def test_step_is_undone_and_the_retry_matches_an_undisturbed_solver(self, hook):
        prob = softening_spring(psi=0.1, predictor="secant")
        spy = _ThrowingSpy(prob)
        u2, lam2 = _two_accepted_steps(prob, spy)
        assert u2 > 0.0 and lam2 > 0.0
        n_calls = len(spy.calls)

        spy.throw_in = hook
        with pytest.raises(RuntimeError, match=f"{hook} failed"):
            _step(prob, 2, transaction=spy)
        assert state(prob) == (u2, lam2)
        seen = ["begin"] if hook == "begin" else ["begin", "check", "commit"]
        assert spy.calls[n_calls:] == [*seen, "rollback"]
        assert spy.rollback_states == [(u2, lam2)]
        assert spy.history == lam2

        # By the time commit raises the solver has replaced its previous increment, so
        # for that hook the retry also checks that the replacement was undone.
        self._assert_retry_matches_undisturbed(prob, spy, u2, lam2)

    @pytest.mark.parametrize("when", ["entry", "after_writing"])
    def test_exception_in_the_solver_acceptance_never_reaches_commit(self, when):
        prob = softening_spring(psi=0.1, predictor="secant")
        spy = _Spy(prob)
        u2, lam2 = _two_accepted_steps(prob, spy)
        assert u2 > 0.0 and lam2 > 0.0
        n_calls = len(spy.calls)

        solver = prob.solver
        accept = solver._k_accept

        def failing_accept():
            if when == "after_writing":
                accept()  # the previous increment is already replaced when it raises
            raise RuntimeError("accept failed")

        solver._k_accept = failing_accept  # shadows the kernel on this instance
        try:
            with pytest.raises(RuntimeError, match="accept failed"):
                _step(prob, 2, transaction=spy)
        finally:
            del solver._k_accept
        assert state(prob) == (u2, lam2)
        # The application was never told to keep the step, and was told to undo the attempt.
        assert spy.calls[n_calls:] == ["begin", "check", "rollback"]
        assert spy.rollback_states == [(u2, lam2)]
        assert spy.committed == lam2 and spy.history == lam2

        self._assert_retry_matches_undisturbed(prob, spy, u2, lam2)


class TestStepBelowMinimum:
    def test_refused_at_entry_without_touching_anything(self):
        prob = softening_spring(psi=0.1)
        spy = _Spy(prob)
        u2, lam2 = _two_accepted_steps(prob, spy)
        calls = list(spy.calls)
        for ds in (1e-6, 0.0, -DS):
            rec = _step(prob, 2, ds=ds, ds_min=1e-3, transaction=spy)
            assert not rec["accepted"] and rec["failure"] == "ds_below_min"
            assert rec["cutbacks"] == 0 and rec["host_transfers"] == 0
            assert state(prob) == (u2, lam2)
        assert spy.calls == calls  # neither begin nor rollback
        assert spy.history == lam2
        # The path continues from the same state.
        rec = _step(prob, 2, transaction=spy)
        assert rec["accepted"] and rec["lam"] > lam2

    def test_cut_back_below_the_minimum_restores_and_rolls_back(self):
        prob = softening_spring(psi=0.1)
        spy = _Spy(prob, refuse=lambda record: "never")
        rec = _step(prob, 0, ds_min=0.75 * DS, transaction=spy)
        assert not rec["accepted"] and rec["failure"] == "ds_below_min"
        assert rec["cutbacks"] == 1
        assert spy.calls == ["begin", "check", "rollback"]
        assert state(prob) == (0.0, 0.0)
