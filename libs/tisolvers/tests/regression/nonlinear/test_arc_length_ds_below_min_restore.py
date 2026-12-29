"""A step whose first ``ds`` is below ``ds_min`` leaves the unknown and the load factor alone.

The refusal used to restore the load factor from the start of the previous step while the
unknown kept its current value, so the pair no longer lay on the path.
"""

from _helpers.arc_length_problems import softening_spring, spring_lam, state


class TestStepBelowDsMinKeepsTheState:
    def test_load_factor_is_not_moved_back_one_step(self):
        prob = softening_spring(psi=0.1)
        solver = prob.solver
        lams = []
        for k in (0, 1):
            rec = solver.step(prob.u, prob.R, 0.1, tol=1e-10, step_idx=k)
            assert rec["accepted"], rec["failure"]
            lams.append(rec["lam"])
        u2, lam2 = state(prob)
        assert lam2 == lams[1] != lams[0]

        rec = solver.step(prob.u, prob.R, 1e-6, tol=1e-10, ds_min=1e-3, step_idx=2)
        assert not rec["accepted"] and rec["failure"] == "ds_below_min"
        assert state(prob) == (u2, lam2)
        assert abs(lam2 - spring_lam(u2)) <= 1e-8

        # The next step starts from that state, not from a mixed one.
        rec = solver.step(prob.u, prob.R, 0.1, tol=1e-10, step_idx=2)
        assert rec["accepted"], rec["failure"]
        u3, lam3 = state(prob)
        assert u3 > u2 and lam3 > lam2
        assert abs(lam3 - spring_lam(u3)) <= 1e-8
