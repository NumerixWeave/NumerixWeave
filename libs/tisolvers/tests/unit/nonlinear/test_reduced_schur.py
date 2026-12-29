"""``ReducedSchurNewton`` and its bordered continuation form: the Schur operator and recovery
step against dense blocks, masking, the finite-difference audit, the trust radius and the
capped-solve ladder, the injectable outer Krylov class, and fold following with deflation.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels in the
# module under test.

import gc

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear.base import PreconditionerBase
from tisolvers.linear.fgmres import FGMRESSolver
from tisolvers.linear.gmres import GMRESSolver
from tisolvers.nonlinear.reduced_schur import (
    BorderedReducedSchurNewton,
    ReducedSchurNewton,
    ReducedSchurOperator,
    ReducedSchurOps,
    TrialOutcome,
)
from tisolvers.utils.layout import Layout

NX = 6


ND = 4


def _blocks(seed=7):
    """A well-conditioned dense ``[[A, B], [C, D]]``.

    The off-diagonals are scaled so ``C A^-1 B`` is COMPARABLE to ``D``: with
    weak coupling the Schur complement is numerically indistinguishable from
    the diagonal block, and every test below would pass against a solver that
    dropped the term entirely.
    """
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(NX, NX)) + 4.0 * NX * np.eye(NX)
    B = 6.0 * rng.normal(size=(NX, ND))
    C = 6.0 * rng.normal(size=(ND, NX))
    D = rng.normal(size=(ND, ND)) + 3.0 * ND * np.eye(ND)
    return A, B, C, D


class _Dense:
    """Field-backed dense blocks with the callback signatures the ops want."""

    def __init__(self, A, B, C, D):
        self.A, self.B, self.C, self.D = A, B, C, D
        self.solve_calls = 0
        self.inner_tols = []

    def make_x(self):
        return _field(NX)

    def make_d(self):
        return _field(ND)

    def apply_A(self, out, v):
        out.from_numpy(self.A @ v.to_numpy())

    def solve_A(self, rhs, out, tol):
        self.solve_calls += 1
        self.inner_tols.append(float(tol))
        out.from_numpy(np.linalg.solve(self.A, rhs.to_numpy()))
        return {"certified": True, "true_residual": 0.0}

    def apply_B(self, out, v):
        out.from_numpy(self.B @ v.to_numpy())

    def apply_C(self, out, v):
        out.from_numpy(self.C @ v.to_numpy())

    def apply_D(self, out, v):
        out.from_numpy(self.D @ v.to_numpy())

    def ops(self, **kw):
        return ReducedSchurOps(
            apply_A=self.apply_A,
            solve_A=self.solve_A,
            apply_B=self.apply_B,
            apply_C=self.apply_C,
            apply_D=self.apply_D,
            **kw,
        )

    def schur(self):
        return self.D - self.C @ np.linalg.solve(self.A, self.B)


def _field(n):
    builder = ti.FieldsBuilder()
    f = ti.field(ti.f64)
    builder.dense(ti.i, n).place(f)
    builder.finalize()
    return f


def _operator(dense, **kw):
    return ReducedSchurOperator(
        dense.ops(**kw),
        make_x_field=dense.make_x,
        make_d_field=dense.make_d,
        inner_tol=1.0e-14,
    )


# ---------------------------------------------------------------------------
# The composition
# ---------------------------------------------------------------------------


def test_apply_reproduces_the_dense_schur_complement_column_by_column():
    dense = _Dense(*_blocks())
    op = _operator(dense)
    v, out = _field(ND), _field(ND)
    got = np.zeros((ND, ND))
    for j in range(ND):
        e = np.zeros(ND)
        e[j] = 1.0
        v.from_numpy(e)
        op.apply(out, v)
        got[:, j] = out.to_numpy()
    assert np.allclose(got, dense.schur(), rtol=1.0e-12, atol=0.0)
    assert op.applications == ND
    assert op.sensitivity_solves == ND


def test_dropping_the_off_diagonal_would_be_visible_and_is_not_what_apply_does():
    """Guard the guard: ``S`` must differ substantially from ``D``."""
    dense = _Dense(*_blocks())
    s = dense.schur()
    rel = np.max(np.abs(s - dense.D)) / np.max(np.abs(s))
    assert rel > 0.2, f"fixture makes C A^-1 B invisible (rel={rel:.3e})"


def test_the_right_hand_side_carries_the_mechanical_residual_term():
    dense = _Dense(*_blocks())
    op = _operator(dense)
    rng = np.random.default_rng(1)
    rd, rx, out = _field(ND), _field(NX), _field(ND)
    rd_h, rx_h = rng.normal(size=ND), rng.normal(size=NX)
    rd.from_numpy(rd_h)
    rx.from_numpy(rx_h)

    op.rhs(out, rd, None)
    assert np.allclose(out.to_numpy(), -rd_h, rtol=0.0, atol=0.0)

    op.rhs(out, rd, rx)
    want = -rd_h + dense.C @ np.linalg.solve(dense.A, rx_h)
    assert np.allclose(out.to_numpy(), want, rtol=1.0e-12, atol=0.0)


def test_the_recovered_correction_solves_the_first_block_equation():
    dense = _Dense(*_blocks())
    op = _operator(dense)
    rng = np.random.default_rng(2)
    dd, rx, dx = _field(ND), _field(NX), _field(NX)
    dd_h, rx_h = rng.normal(size=ND), rng.normal(size=NX)
    dd.from_numpy(dd_h)
    rx.from_numpy(rx_h)
    op.recover_x_correction(dx, dd, rx)
    residual = dense.A @ dx.to_numpy() + dense.B @ dd_h + rx_h
    assert np.max(np.abs(residual)) < 1.0e-10 * max(1.0, np.max(np.abs(rx_h)))


# ---------------------------------------------------------------------------
# The free set
# ---------------------------------------------------------------------------


def test_the_free_mask_is_applied_on_entry_and_on_exit():
    """``S_FF``: active rows AND active columns must both drop out."""
    dense = _Dense(*_blocks())
    mask_h = np.array([1.0, 0.0, 1.0, 0.0])
    mask = _field(ND)
    mask.from_numpy(mask_h)
    op = _operator(dense, free_mask=mask)
    v, out = _field(ND), _field(ND)
    got = np.zeros((ND, ND))
    for j in range(ND):
        e = np.zeros(ND)
        e[j] = 1.0
        v.from_numpy(e)
        op.apply(out, v)
        got[:, j] = out.to_numpy()
    want = np.diag(mask_h) @ dense.schur() @ np.diag(mask_h)
    assert np.allclose(got, want, rtol=1.0e-12, atol=0.0)
    # Entry masking is the half a row-only implementation would get wrong.
    assert np.all(got[:, 1] == 0.0) and np.all(got[:, 3] == 0.0)
    assert np.all(got[1, :] == 0.0) and np.all(got[3, :] == 0.0)


# ---------------------------------------------------------------------------
# Failing closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["apply_A", "solve_A", "apply_B", "apply_C", "apply_D"])
def test_a_missing_block_raises_rather_than_defaulting_to_zero(missing):
    dense = _Dense(*_blocks())
    ops = dense.ops()
    setattr(ops, missing, None)
    with pytest.raises(ValueError, match="fails closed"):
        ReducedSchurOperator(
            ops, make_x_field=dense.make_x, make_d_field=dense.make_d, inner_tol=1e-12
        )


def test_an_uncertified_inner_solve_is_counted_and_never_hidden():
    dense = _Dense(*_blocks())
    ops = dense.ops()
    real = ops.solve_A

    def sloppy(rhs, out, tol):
        real(rhs, out, tol)
        return {"certified": False, "true_residual": 1.0}

    ops.solve_A = sloppy
    op = ReducedSchurOperator(
        ops, make_x_field=dense.make_x, make_d_field=dense.make_d, inner_tol=1e-12
    )
    v, out = _field(ND), _field(ND)
    v.from_numpy(np.ones(ND))
    op.apply(out, v)
    assert op.uncertified_inner_solves == 1


def test_a_nonpositive_inner_tolerance_is_refused():
    dense = _Dense(*_blocks())
    with pytest.raises(ValueError, match="positive finite"):
        ReducedSchurOperator(
            dense.ops(), make_x_field=dense.make_x, make_d_field=dense.make_d, inner_tol=0.0
        )


def test_the_reduced_block_must_be_a_scalar_layout():
    dense = _Dense(*_blocks())
    with pytest.raises(ValueError, match="scalar layout"):
        ReducedSchurNewton(
            dense.ops(),
            Layout(ndim=1, dims=(ND,), kind="matrix", mat_dim=3),
            make_x_field=dense.make_x,
            make_d_field=dense.make_d,
            inner_tol=1e-12,
        )


# ---------------------------------------------------------------------------
# The directional audit
# ---------------------------------------------------------------------------


def _audit_oracle(dense, d0, v_h, *, perturb_S=None):
    """``R_d`` at a re-equilibrated ``d + step*v``, for a genuinely coupled model.

    With ``R_m = A x + B d`` and ``R_d = C x + D d``, eliminating ``x`` at
    equilibrium gives ``R_d(d) = (D - C A^-1 B) d`` -- so a central difference
    of THIS function has the true Schur complement as its derivative, and the
    audit is asked whether the operator matches that derivative on a real state.
    """
    S = dense.schur() if perturb_S is None else perturb_S
    out = _field(ND)

    def reduced_residual(step):
        out.from_numpy(S @ (d0 + step * v_h))
        return out

    return reduced_residual


def test_the_audit_confirms_a_correct_operator_at_every_h():
    dense = _Dense(*_blocks())
    op = _operator(dense)
    rng = np.random.default_rng(5)
    d0, v_h = rng.normal(size=ND), rng.normal(size=ND)
    v = _field(ND)
    v.from_numpy(v_h)
    rep = op.directional_audit(v, _audit_oracle(dense, d0, v_h), (1e-3, 1e-4, 1e-5))
    assert max(rep["relative_error"]) < 1.0e-9, rep
    assert rep["cosine"][-1] == pytest.approx(1.0, abs=1e-12)


def test_the_audit_plateaus_when_the_operator_is_wrong():
    """A wrong ``S`` must NOT be smoothed over: error flat in ``h`` is the signal."""
    dense = _Dense(*_blocks())
    op = _operator(dense)
    rng = np.random.default_rng(5)
    d0, v_h = rng.normal(size=ND), rng.normal(size=ND)
    v = _field(ND)
    v.from_numpy(v_h)
    # The oracle differentiates a DIFFERENT reduced model: the staggered one
    # that drops -C A^-1 B, which is precisely the mistake being guarded.
    rep = op.directional_audit(
        v, _audit_oracle(dense, d0, v_h, perturb_S=dense.D), (1e-3, 1e-4, 1e-5)
    )
    errs = rep["relative_error"]
    assert min(errs) > 1.0e-2, f"a dropped off-diagonal was not detected: {rep}"
    assert max(errs) / min(errs) < 1.5, f"error fell with h despite a wrong S: {rep}"


# ---------------------------------------------------------------------------
# The Newton/GMRES layer
# ---------------------------------------------------------------------------


def test_gmres_solves_the_reduced_system_and_the_step_is_the_dense_answer():
    dense = _Dense(*_blocks())
    nk = _newton(dense, trust_radius=1.0e9)
    rng = np.random.default_rng(6)
    rd = _field(ND)
    rd_h = rng.normal(size=ND)
    rd.from_numpy(rd_h)
    want = np.linalg.solve(dense.schur(), -rd_h)

    seen = {}

    def evaluate(alpha, dd, dx):
        seen["alpha"] = alpha
        seen["dd"] = dd.to_numpy()
        seen["dx"] = dx.to_numpy()
        return TrialOutcome(gate=0.1)

    rec = nk.step(rd, None, evaluate, base_gate=1.0)
    assert rec["accepted"], rec
    assert seen["alpha"] == 1.0
    assert np.allclose(seen["dd"], want, rtol=1.0e-8, atol=0.0)
    # dx solves A dx = -B dd, since R_m was declared zero.
    assert np.allclose(dense.A @ seen["dx"], -dense.B @ seen["dd"], rtol=1.0e-8)
    assert nk.work()["schur_apply_count"] >= 1


def test_the_trust_radius_caps_the_step_without_changing_its_direction():
    dense = _Dense(*_blocks())
    radius = 1.0e-3
    # alpha_min below the cap's own alpha: the floor exists to stop
    # BACKTRACKING, not to veto the trust region's first trial.
    nk = _newton(dense, trust_radius=radius, alpha_min=1.0e-8)
    rng = np.random.default_rng(6)
    rd = _field(ND)
    rd_h = rng.normal(size=ND)
    rd.from_numpy(rd_h)
    full = np.linalg.solve(dense.schur(), -rd_h)

    seen = {}

    def evaluate(alpha, dd, dx):
        seen["alpha"] = alpha
        seen["dd"] = dd.to_numpy()
        return TrialOutcome(gate=0.1)

    rec = nk.step(rd, None, evaluate, base_gate=1.0)
    assert rec["accepted"]
    # The cap scales alpha, NOT the stored direction: dd is still the full
    # Newton correction and the caller multiplies by alpha.
    assert np.allclose(seen["dd"], full, rtol=1.0e-8)
    assert seen["alpha"] * np.max(np.abs(full)) == pytest.approx(radius, rel=1e-12)


def test_a_trial_that_does_not_decrease_the_gate_is_backtracked_then_refused():
    dense = _Dense(*_blocks())
    nk = _newton(dense, trust_radius=1.0e9, alpha_min=0.2)
    rd = _field(ND)
    rd.from_numpy(np.ones(ND))
    alphas = []

    def evaluate(alpha, dd, dx):
        alphas.append(alpha)
        return TrialOutcome(gate=5.0)  # never better than base_gate=1.0

    rec = nk.step(rd, None, evaluate, base_gate=1.0)
    assert not rec["accepted"]
    assert rec["termination_reason"] == "schur_globalization_failure"
    assert alphas == [1.0, 0.5, 0.25]


def test_an_invalid_trial_is_rejected_even_with_a_small_gate():
    dense = _Dense(*_blocks())
    nk = _newton(dense, trust_radius=1.0e9, alpha_min=0.4)
    rd = _field(ND)
    rd.from_numpy(np.ones(ND))

    def evaluate(alpha, dd, dx):
        return TrialOutcome(gate=0.0, valid=(alpha < 0.75))

    rec = nk.step(rd, None, evaluate, base_gate=1.0)
    assert rec["accepted"] and rec["alpha"] == 0.5


# ---------------------------------------------------------------------------
# Outer preconditioning
# ---------------------------------------------------------------------------


@ti.data_oriented
class _DiagonalInverse(PreconditionerBase):
    """Exact inverse of the dense Schur diagonal -- a fixed linear operator."""

    def __init__(self, diagonal):
        self.inv = ti.field(ti.f64, shape=ND)
        self.inv.from_numpy(np.ascontiguousarray(1.0 / diagonal))
        self.calls = 0

    @ti.kernel
    def _scale(self, z: ti.template(), r: ti.template()):
        for i in z:
            z[i] = r[i] * self.inv[i]

    def apply(self, z, r):
        self._scale(z, r)
        self.calls += 1


def test_a_preconditioner_reaches_gmres_and_does_not_change_the_answer():
    """The outer hook for candidate 3 (frozen phase operator)."""
    dense = _Dense(*_blocks())
    rng = np.random.default_rng(6)
    rd_h = rng.normal(size=ND)
    want = np.linalg.solve(dense.schur(), -rd_h)

    def _run(precond):
        nk = _newton(dense, trust_radius=1.0e9, preconditioner=precond)
        rd = _field(ND)
        rd.from_numpy(rd_h)
        seen = {}

        def evaluate(alpha, dd, dx):
            seen["dd"] = dd.to_numpy()
            return TrialOutcome(gate=0.1)

        rec = nk.step(rd, None, evaluate, base_gate=1.0)
        assert rec["accepted"], rec
        return seen["dd"]

    plain = _run(None)
    precond = _DiagonalInverse(np.diag(dense.schur()))
    got = _run(precond)

    assert precond.calls > 0, "the preconditioner never reached GMRES"
    assert np.allclose(plain, want, rtol=1.0e-8, atol=0.0)
    assert np.allclose(got, want, rtol=1.0e-8, atol=0.0), (
        "preconditioning changed the solution of the same linear system"
    )


def test_no_preconditioner_is_the_default_and_nothing_is_passed_down():
    """Absent by default: the production route must be untouched until asked."""
    dense = _Dense(*_blocks())
    nk = _newton(dense)
    assert nk.preconditioner is None


# ---------------------------------------------------------------------------
# A capped inner solve: what it is called, and what ladder it earns.
#
# A production run took the outer reduced GMRES at a 60-iteration cap and hit it on
# 63-72% of steps in both Schur arms. GMRES reports that as ``info=1`` -- the
# ESTIMATE converged, the true residual did not -- and returns normally, so the
# direction arrives indistinguishable from a converged one. These four pin the
# three separate decisions that follow from it.
# ---------------------------------------------------------------------------


def _capped_newton(dense, maxiter, **kw):
    """A newton whose outer GMRES cannot possibly converge in ``maxiter``."""
    return ReducedSchurNewton(
        dense.ops(),
        Layout.scalar(ndim=1, dims=(ND,)),
        make_x_field=dense.make_x,
        make_d_field=dense.make_d,
        inner_tol=1.0e-14,
        restart=ND,
        krylov_maxiter=maxiter,
        krylov_rtol=1.0e-14,
        **kw,
    )


def test_a_capped_solve_is_named_for_its_cause_not_for_the_line_search():
    """``schur_unconverged_direction``, never ``schur_globalization_failure``."""
    dense = _Dense(*_blocks())
    nk = _capped_newton(dense, maxiter=1, trust_radius=1.0e9, alpha_min=0.2)
    rd = _field(ND)
    rd.from_numpy(np.ones(ND))

    rec = nk.step(rd, None, lambda a, dd, dx: TrialOutcome(gate=5.0), base_gate=1.0)

    assert not rec["accepted"]
    assert rec["krylov_info"] != 0
    assert rec["krylov_converged"] is False
    assert rec["termination_reason"] == "schur_unconverged_direction"


def test_a_capped_solve_walks_the_short_ladder():
    dense = _Dense(*_blocks())
    nk = _capped_newton(
        dense, maxiter=1, trust_radius=1.0e9, alpha_min=1.0 / 64.0, alpha_min_unconverged=0.25
    )
    rd = _field(ND)
    rd.from_numpy(np.ones(ND))
    alphas = []

    def evaluate(alpha, dd, dx):
        alphas.append(alpha)
        return TrialOutcome(gate=5.0)

    rec = nk.step(rd, None, evaluate, base_gate=1.0)

    assert not rec["accepted"]
    # Three rungs, not the seven that 1/64 would give.
    assert alphas == [1.0, 0.5, 0.25]
    assert rec["backtrack_floor"] == pytest.approx(0.25)


def test_the_short_ladder_does_not_apply_to_a_converged_solve():
    """The floor is conditional on convergence -- otherwise it is just a worse line search for everyone."""
    dense = _Dense(*_blocks())
    nk = _capped_newton(
        dense, maxiter=200, trust_radius=1.0e9, alpha_min=0.2, alpha_min_unconverged=0.9
    )
    rd = _field(ND)
    rd.from_numpy(np.ones(ND))
    alphas = []

    def evaluate(alpha, dd, dx):
        alphas.append(alpha)
        return TrialOutcome(gate=5.0)

    rec = nk.step(rd, None, evaluate, base_gate=1.0)

    assert rec["krylov_info"] == 0
    assert rec["krylov_converged"] is True
    assert alphas == [1.0, 0.5, 0.25]  # walked to alpha_min, not to 0.9
    assert rec["backtrack_floor"] == pytest.approx(0.2)
    assert rec["termination_reason"] == "schur_globalization_failure"


def test_an_unconverged_direction_is_still_offered_to_the_line_search():
    """The regression guard against the fix that was NOT made."""
    dense = _Dense(*_blocks())
    nk = _capped_newton(dense, maxiter=1, trust_radius=1.0e9, alpha_min_unconverged=0.25)
    rd = _field(ND)
    rd.from_numpy(np.ones(ND))

    rec = nk.step(rd, None, lambda a, dd, dx: TrialOutcome(gate=0.1), base_gate=1.0)

    assert rec["accepted"]
    assert rec["krylov_info"] != 0
    assert rec["krylov_converged"] is False
    assert rec["alpha"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Trust scaling and backtracking are two factors, and the certificate
# ---------------------------------------------------------------------------


def test_a_large_capped_direction_still_gets_its_trust_limited_first_trial():
    """The floor is on the backtracking FRACTION, not on the trust-scaled alpha."""
    dense = _Dense(*_blocks())
    radius = 1.0e-3
    nk = _capped_newton(
        dense, maxiter=1, trust_radius=radius, alpha_min=1.0 / 64.0, alpha_min_unconverged=0.25
    )
    rd = _field(ND)
    rd.from_numpy(np.ones(ND))
    seen = []

    def evaluate(alpha, dd, dx):
        seen.append((alpha, np.max(np.abs(dd.to_numpy()))))
        return TrialOutcome(gate=5.0)

    rec = nk.step(rd, None, evaluate, base_gate=1.0)

    assert rec["krylov_converged"] is False
    assert not rec["accepted"]
    assert len(seen) == 3, "three rungs relative to the trust-limited candidate"
    alpha_trust = rec["alpha_trust"]
    assert alpha_trust < 0.25, "the case the old ladder skipped entirely"
    assert seen[0][0] * seen[0][1] == pytest.approx(radius, rel=1e-12)
    assert [a for a, _ in seen] == pytest.approx(
        [alpha_trust, 0.5 * alpha_trust, 0.25 * alpha_trust]
    )
    assert rec["backtrack_floor"] == pytest.approx(0.25)
    assert [t["beta"] for t in rec["trials"]] == [1.0, 0.5, 0.25]


def test_the_certificate_is_small_for_an_exact_solve_and_large_for_a_capped_one():
    """``eta_d`` is the residual of the equation the step MEANT to solve."""
    dense = _Dense(*_blocks())
    rd = _field(ND)
    rd.from_numpy(np.ones(ND))
    rx = _field(NX)
    rx.from_numpy(np.linspace(-1.0, 1.0, NX))

    exact = _newton(dense, trust_radius=1.0e9)
    rec = exact.step(rd, rx, lambda a, dd, dx: TrialOutcome(gate=0.1), base_gate=1.0)
    cert = rec["linear_certificate"]
    assert rec["accepted"]
    assert cert["eta_d"] < 1.0e-8, cert
    assert cert["eta_m"] < 1.0e-8, cert
    assert cert["R_d"] == pytest.approx(np.sqrt(ND))
    assert cert["R_m"] == pytest.approx(np.linalg.norm(np.linspace(-1.0, 1.0, NX)))

    capped = _capped_newton(dense, maxiter=1, trust_radius=1.0e9)
    rec = capped.step(rd, rx, lambda a, dd, dx: TrialOutcome(gate=5.0), base_gate=1.0)
    cert = rec["linear_certificate"]
    assert not rec["accepted"]
    assert cert["eta_d"] > 1.0e-3, cert
    # The mechanical block is recovered by an exact inner solve here, so its
    # certificate is clean even when the reduced one is not: the two blocks
    # are reported separately for exactly this reason.
    assert cert["eta_m"] < 1.0e-8, cert


def test_the_certificate_is_taken_on_the_free_set_only():
    dense = _Dense(*_blocks())
    mask = _field(ND)
    held = np.ones(ND)
    held[1] = 0.0
    mask.from_numpy(held)
    ops = dense.ops()
    ops.free_mask = mask
    nk = ReducedSchurNewton(
        ops,
        Layout.scalar(ndim=1, dims=(ND,)),
        make_x_field=dense.make_x,
        make_d_field=dense.make_d,
        inner_tol=1.0e-14,
        restart=ND,
        krylov_maxiter=200,
        krylov_rtol=1.0e-12,
        trust_radius=1.0e9,
    )
    rd = _field(ND)
    rd.from_numpy(np.ones(ND))
    rec = nk.step(rd, None, lambda a, dd, dx: TrialOutcome(gate=0.1), base_gate=1.0)
    cert = rec["linear_certificate"]
    assert cert["R_d"] == pytest.approx(np.sqrt(ND - 1))
    assert cert["eta_d"] < 1.0e-8, cert


def test_the_restart_is_reported_on_the_solver():
    dense = _Dense(*_blocks())
    assert _newton(dense).restart == ND


def _newton(dense, **kw):
    return ReducedSchurNewton(
        dense.ops(),
        Layout.scalar(ndim=1, dims=(ND,)),
        make_x_field=dense.make_x,
        make_d_field=dense.make_d,
        inner_tol=1.0e-14,
        restart=kw.pop("restart", ND),
        krylov_maxiter=200,
        krylov_rtol=1.0e-12,
        **kw,
    )


def _one_step(nk, rd_h):
    """Run one reduced Newton step; return ``(record, delta_d)``."""
    rd = _field(ND)
    rd.from_numpy(rd_h)
    seen = {}

    def evaluate(alpha, dd, dx):
        seen["dd"] = dd.to_numpy().copy()
        return TrialOutcome(gate=0.1)

    rec = nk.step(rd, None, evaluate, base_gate=1.0)
    return rec, seen.get("dd")


def test_an_injected_class_is_the_one_constructed():
    """Recording ``solver_cls`` and then building a GMRES anyway would pass (1)."""
    nk = _newton(_Dense(*_blocks()), solver_cls=FGMRESSolver)
    assert type(nk.linear_solver) is FGMRESSolver


def test_the_injected_class_receives_the_callers_restart():
    """A ``restart`` dropped on the way to the injected class is a silent lie."""
    nk = _newton(_Dense(*_blocks()), solver_cls=FGMRESSolver, restart=7)
    assert nk.linear_solver.restart == 7


def test_the_injected_solver_is_the_one_step_actually_calls():
    """Constructing the right class means nothing if ``step`` solves with another."""
    calls = []

    class _RecordingFGMRES(FGMRESSolver):
        def solve(self, *args, **kwargs):
            calls.append(type(self).__name__)
            return super().solve(*args, **kwargs)

    nk = _newton(_Dense(*_blocks()), solver_cls=_RecordingFGMRES, trust_radius=1.0e9)
    rec, _ = _one_step(nk, np.random.default_rng(6).normal(size=ND))
    assert rec["accepted"], rec
    assert calls == ["_RecordingFGMRES"], calls


def test_the_injected_solver_is_given_the_live_schur_operator():
    """An injected solver with no operator returns ``info=-1`` and solves nothing."""
    nk = _newton(_Dense(*_blocks()), solver_cls=FGMRESSolver, trust_radius=1.0e9)
    assert nk.linear_solver._A_apply is not None
    rec, _ = _one_step(nk, np.random.default_rng(6).normal(size=ND))
    assert rec["krylov_info"] == 0, rec
    assert rec["krylov_iterations"] > 0, rec


@pytest.mark.parametrize("solver_cls", [GMRESSolver, FGMRESSolver], ids=["gmres", "fgmres"])
def test_either_admissible_class_finds_the_dense_reduced_step(solver_cls):
    """Both must solve ``S dd = -r_d``; the injected one must not change the answer."""
    dense = _Dense(*_blocks())
    rd_h = np.random.default_rng(6).normal(size=ND)
    want = np.linalg.solve(dense.schur(), -rd_h)

    nk = _newton(dense, solver_cls=solver_cls, trust_radius=1.0e9)
    rec, dd = _one_step(nk, rd_h)
    assert rec["accepted"], rec
    assert dd is not None
    assert np.allclose(dd, want, rtol=1.0e-8, atol=0.0), (dd, want)


def test_both_classes_report_convergence_the_same_way():
    """``step`` branches on ``info != 0``; the two classes must agree on ``0``."""
    dense = _Dense(*_blocks())
    rd_h = np.random.default_rng(6).normal(size=ND)
    infos = {}
    for name, cls in (("gmres", GMRESSolver), ("fgmres", FGMRESSolver)):
        nk = _newton(dense, solver_cls=cls, trust_radius=1.0e9)
        rec, _ = _one_step(nk, rd_h)
        infos[name] = rec["krylov_info"]
    assert infos == {"gmres": 0, "fgmres": 0}, infos


class _BorderedDense:
    """Field-backed dense blocks plus the two load columns."""

    def __init__(self, A, B, C, D, load_x, load_d):
        self.A, self.B, self.C, self.D = A, B, C, D
        self.load_x, self.load_d = load_x, load_d
        self.nx, self.nd = A.shape[0], D.shape[0]

    def make_x(self):
        return _field(self.nx)

    def make_d(self):
        return _field(self.nd)

    def apply_A(self, out, v):
        out.from_numpy(self.A @ v.to_numpy())

    def solve_A(self, rhs, out, tol):
        out.from_numpy(np.linalg.solve(self.A, rhs.to_numpy()))
        return {"certified": True, "true_residual": 0.0}

    def apply_B(self, out, v):
        out.from_numpy(self.B @ v.to_numpy())

    def apply_C(self, out, v):
        out.from_numpy(self.C @ v.to_numpy())

    def apply_D(self, out, v):
        out.from_numpy(self.D @ v.to_numpy())

    def apply_load_x(self, out):
        out.from_numpy(self.load_x)

    def apply_load_d(self, out):
        out.from_numpy(self.load_d)

    def ops(self, **kw):
        return ReducedSchurOps(
            apply_A=self.apply_A,
            solve_A=self.solve_A,
            apply_B=self.apply_B,
            apply_C=self.apply_C,
            apply_D=self.apply_D,
            **kw,
        )

    def schur(self):
        return self.D - self.C @ np.linalg.solve(self.A, self.B)

    def s_lam(self):
        return self.load_d - self.C @ np.linalg.solve(self.A, self.load_x)


def _random_dense(seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(NX, NX)) + 4.0 * NX * np.eye(NX)
    B = 6.0 * rng.normal(size=(NX, ND))
    C = 6.0 * rng.normal(size=(ND, NX))
    D = rng.normal(size=(ND, ND)) + 3.0 * ND * np.eye(ND)
    return _BorderedDense(A, B, C, D, rng.normal(size=NX), rng.normal(size=ND))


def _bordered(dense, **kw):
    return BorderedReducedSchurNewton(
        dense.ops(),
        Layout.scalar(ndim=1, dims=(dense.nd,)),
        make_x_field=dense.make_x,
        make_d_field=dense.make_d,
        apply_load_x=dense.apply_load_x,
        apply_load_d=dense.apply_load_d,
        inner_tol=1.0e-14,
        restart=dense.nd,
        krylov_maxiter=200,
        krylov_rtol=1.0e-12,
        **kw,
    )


def _dense_bordered_answer(dense, rd, rm, c, g):
    """The (n+1) system solved directly: the answer the elimination must match."""
    S = dense.schur()
    rhs = -rd + dense.C @ np.linalg.solve(dense.A, rm)
    M = np.zeros((ND + 1, ND + 1))
    M[:ND, :ND] = S
    M[:ND, ND] = dense.s_lam()
    M[ND, :ND] = c
    b = np.concatenate([rhs, [-g]])
    sol = np.linalg.solve(M, b)
    return sol[:ND], sol[ND]


# ---------------------------------------------------------------------------
# Exact checks on dense blocks
# ---------------------------------------------------------------------------


def test_the_bordered_step_is_the_dense_bordered_answer():
    dense = _random_dense()
    nk = _bordered(dense, trust_radius=1.0e9)
    rng = np.random.default_rng(3)
    rd_h, rm_h, c_h, g = rng.normal(size=ND), rng.normal(size=NX), rng.normal(size=ND), 0.37
    rd, rm, c = _field(ND), _field(NX), _field(ND)
    rd.from_numpy(rd_h)
    rm.from_numpy(rm_h)
    c.from_numpy(c_h)
    want_dd, want_dlam = _dense_bordered_answer(dense, rd_h, rm_h, c_h, g)

    seen = {}

    def evaluate(alpha, dd, dx, dlam):
        seen.update(alpha=alpha, dd=dd.to_numpy(), dx=dx.to_numpy(), dlam=dlam)
        return TrialOutcome(gate=0.1)

    rec = nk.step(rd, rm, c, g, evaluate, base_gate=1.0)
    assert rec["accepted"], rec
    assert seen["alpha"] == 1.0
    assert np.allclose(seen["dd"], want_dd, rtol=1.0e-8, atol=0.0)
    assert seen["dlam"] == pytest.approx(want_dlam, rel=1.0e-8)
    assert rec["dlam"] == pytest.approx(want_dlam, rel=1.0e-8)
    # The constraint holds on the direction, and the mechanical predictor
    # carries the load term: A dx = -R_m - B dd - dlam dR_m/dlam.
    assert c_h @ seen["dd"] == pytest.approx(-g, rel=1.0e-8)
    assert np.allclose(
        dense.A @ seen["dx"],
        -rm_h - dense.B @ seen["dd"] - seen["dlam"] * dense.load_x,
        rtol=1.0e-8,
    )
    cert = rec["linear_certificate"]
    assert cert["eta_d"] < 1.0e-9 and cert["eta_m"] < 1.0e-9
    assert abs(cert["r_c_lin"]) < 1.0e-9
    assert rec["krylov_iterations_load"] >= 1 and rec["krylov_iterations_rhs"] >= 1


def test_a_constraint_blind_to_the_load_column_is_refused_not_divided_by():
    """``c . z = 0`` with ``z = S^-1 s_lam``: the bordered matrix is singular."""
    dense = _random_dense()
    z = np.linalg.solve(dense.schur(), dense.s_lam())
    rng = np.random.default_rng(5)
    c_h = rng.normal(size=ND)
    c_h -= (c_h @ z) / (z @ z) * z  # exactly orthogonal to z
    rd, rm, c = _field(ND), _field(NX), _field(ND)
    rd.from_numpy(rng.normal(size=ND))
    rm.from_numpy(rng.normal(size=NX))
    c.from_numpy(c_h)
    nk = _bordered(dense, pivot_floor=1.0e-9)
    called = []
    rec = nk.step(rd, rm, c, 0.1, lambda *a: called.append(a) or TrialOutcome(gate=0.0), 1.0)
    assert rec["termination_reason"] == "bordering_singular", rec
    assert not rec["accepted"] and not called
    assert rec["pivot_relative"] < 1.0e-9


def test_a_missing_load_sensitivity_raises():
    dense = _random_dense()
    with pytest.raises(ValueError, match="both load sensitivities"):
        BorderedReducedSchurNewton(
            dense.ops(),
            Layout.scalar(ndim=1, dims=(ND,)),
            make_x_field=dense.make_x,
            make_d_field=dense.make_d,
            apply_load_x=dense.apply_load_x,
            apply_load_d=None,
            inner_tol=1.0e-14,
        )


def test_the_trust_radius_scales_dlam_with_the_direction():
    """The trial gets ``alpha * dlam``: a capped direction moves the load by the same fraction."""
    dense = _random_dense()
    nk = _bordered(dense, trust_radius=1.0e-3)
    rng = np.random.default_rng(11)
    rd, rm, c = _field(ND), _field(NX), _field(ND)
    rd.from_numpy(rng.normal(size=ND))
    rm.from_numpy(rng.normal(size=NX))
    c.from_numpy(rng.normal(size=ND))
    seen = {}

    def evaluate(alpha, dd, dx, dlam):
        seen.update(alpha=alpha, step=float(abs(dd.to_numpy()).max()), dlam=dlam)
        return TrialOutcome(gate=0.1)

    rec = nk.step(rd, rm, c, 0.2, evaluate, base_gate=1.0)
    assert rec["accepted"]
    assert seen["alpha"] < 1.0
    assert seen["alpha"] * seen["step"] == pytest.approx(1.0e-3, rel=1.0e-8)
    # dlam is handed over unscaled; the caller applies alpha to all three.
    assert seen["dlam"] == pytest.approx(rec["dlam"])


# ---------------------------------------------------------------------------
# The fold
# ---------------------------------------------------------------------------

FOLD_D = 1.0 / np.sqrt(3.0)


FOLD_LAM = 2.0 / np.sqrt(27.0)


class _Fold:
    """``r_1 = d_1 - d_1^3 - lam``, ``r_2 = 5 d_2 + lam``; uncoupled unit mechanics.

    ``D = diag(1 - 3 d_1^2, 5)`` turns indefinite past ``d_1 = 1/sqrt(3)``, the
    same signature measured on the real reduced operator.
    """

    def __init__(self):
        self.d = np.zeros(2)
        self.lam = 0.0
        self.nx, self.nd = 2, 2

    def residual(self, d, lam):
        return np.array([d[0] - d[0] ** 3 - lam, 5.0 * d[1] + lam])

    def make_x(self):
        return _field(2)

    def make_d(self):
        return _field(2)

    def apply_A(self, out, v):
        out.from_numpy(v.to_numpy())

    def solve_A(self, rhs, out, tol):
        out.from_numpy(rhs.to_numpy())
        return {"certified": True}

    def apply_B(self, out, v):
        out.from_numpy(np.zeros(2))

    def apply_C(self, out, v):
        out.from_numpy(np.zeros(2))

    def apply_D(self, out, v):
        vv = v.to_numpy()
        out.from_numpy(np.array([(1.0 - 3.0 * self.d[0] ** 2) * vv[0], 5.0 * vv[1]]))

    def apply_load_x(self, out):
        out.from_numpy(np.zeros(2))

    def apply_load_d(self, out):
        out.from_numpy(np.array([-1.0, 1.0]))

    def ops(self):
        return ReducedSchurOps(
            apply_A=self.apply_A,
            solve_A=self.solve_A,
            apply_B=self.apply_B,
            apply_C=self.apply_C,
            apply_D=self.apply_D,
        )


def _fold_bordered(model):
    return BorderedReducedSchurNewton(
        model.ops(),
        Layout.scalar(ndim=1, dims=(2,)),
        make_x_field=model.make_x,
        make_d_field=model.make_d,
        apply_load_x=model.apply_load_x,
        apply_load_d=model.apply_load_d,
        inner_tol=1.0e-14,
        restart=2,
        krylov_maxiter=50,
        krylov_rtol=1.0e-13,
        trust_radius=1.0e9,
    )


def _continuation_increment(model, nk, tau, tol=1.0e-10, max_newton=8):
    """Fracture control: ``d_1 - d_1,n = tau``; returns the Newton count."""
    d_n = model.d.copy()
    c = _field(2)
    c.from_numpy(np.array([1.0, 0.0]))
    rd = _field(2)
    for it in range(max_newton):
        r = model.residual(model.d, model.lam)
        g = (model.d[0] - d_n[0]) - tau
        if abs(r).max() < tol and abs(g) < tol:
            return it
        rd.from_numpy(r)
        base = abs(r).max() + abs(g)

        def evaluate(alpha, dd, dx, dlam, _base=base):
            d_try = model.d + alpha * dd.to_numpy()
            lam_try = model.lam + alpha * dlam
            r_try = model.residual(d_try, lam_try)
            g_try = (d_try[0] - d_n[0]) - tau
            return TrialOutcome(
                gate=abs(r_try).max() + abs(g_try),
                info={"d": d_try, "lam": lam_try},
            )

        rec = nk.step(rd, None, c, g, evaluate, base_gate=base)
        assert rec["accepted"], rec
        model.d = rec["info"]["d"]
        model.lam = rec["info"]["lam"]
    raise AssertionError("continuation increment did not converge")


def test_fracture_control_follows_the_branch_through_the_fold_and_back():
    model = _Fold()
    nk = _fold_bordered(model)
    tau = 0.15
    path = []
    for _ in range(6):
        newton = _continuation_increment(model, nk, tau)
        assert newton <= 3, newton  # the constraint is linear: one or two steps
        path.append((model.d[0], model.lam))
    d1 = np.array([p[0] for p in path])
    lam = np.array([p[1] for p in path])
    # Every point is on the branch, the damage increment is exactly tau ...
    assert np.allclose(lam, d1 - d1**3, atol=1.0e-9)
    assert np.allclose(np.diff(d1), tau, atol=1.0e-9) and d1[0] == pytest.approx(tau)
    # ... the load rises to the fold and then FALLS: the snap-back, traversed.
    fold_index = int(np.argmax(lam))
    assert 0 < fold_index < len(lam) - 1
    assert lam[fold_index] == pytest.approx(FOLD_LAM, abs=2.0e-2)
    assert lam[-1] < lam[fold_index] and d1[-1] > FOLD_D
    # The diagonal is indefinite there, which is what the parent could not pass.
    assert 1.0 - 3.0 * d1[-1] ** 2 < 0.0


def test_strain_control_cannot_reach_a_load_past_the_fold():
    """The parent, at a prescribed ``lam`` above the limit point: no root to find."""
    model = _Fold()
    model.d = np.array([0.55, 0.0])
    model.lam = 0.5  # > FOLD_LAM: the branch never gets here
    nk = ReducedSchurNewton(
        model.ops(),
        Layout.scalar(ndim=1, dims=(2,)),
        make_x_field=model.make_x,
        make_d_field=model.make_d,
        inner_tol=1.0e-14,
        restart=2,
        krylov_maxiter=50,
        krylov_rtol=1.0e-13,
        trust_radius=1.0e9,
        alpha_min=1.0 / 1024.0,
    )
    rd = _field(2)
    refused = 0
    for _ in range(10):
        r = model.residual(model.d, model.lam)
        rd.from_numpy(r)
        base = abs(r).max()

        def evaluate(alpha, dd, dx):
            d_try = model.d + alpha * dd.to_numpy()
            return TrialOutcome(gate=abs(model.residual(d_try, model.lam)).max(), info={"d": d_try})

        rec = nk.step(rd, None, evaluate, base_gate=base)
        if rec["accepted"]:
            model.d = rec["info"]["d"]
        else:
            refused += 1
    # The residual cannot fall below the gap between lam and the limit point.
    assert abs(model.residual(model.d, model.lam)).max() > 0.5 - FOLD_LAM - 1.0e-6
    assert refused >= 1


def test_the_parent_class_is_unchanged_by_the_load_terms():
    """``recover_x_correction`` and ``_certify`` without load terms are what they were."""
    dense = _random_dense()
    nk = ReducedSchurNewton(
        dense.ops(),
        Layout.scalar(ndim=1, dims=(ND,)),
        make_x_field=dense.make_x,
        make_d_field=dense.make_d,
        inner_tol=1.0e-14,
        restart=ND,
        krylov_maxiter=200,
        krylov_rtol=1.0e-12,
        trust_radius=1.0e9,
    )
    rng = np.random.default_rng(9)
    rd_h = rng.normal(size=ND)
    rd = _field(ND)
    rd.from_numpy(rd_h)
    want = np.linalg.solve(dense.schur(), -rd_h)
    seen = {}
    rec = nk.step(
        rd, None, lambda a, dd, dx: seen.update(dd=dd.to_numpy()) or TrialOutcome(gate=0.1), 1.0
    )
    assert rec["accepted"]
    assert np.allclose(seen["dd"], want, rtol=1.0e-8, atol=0.0)
    assert rec["linear_certificate"]["eta_d"] < 1.0e-9


# ---------------------------------------------------------------------------
# Deflation and the load-solve cap
# ---------------------------------------------------------------------------


def _eigenpair_of_schur(dense):
    """A real eigenpair of the (non-symmetric) reduced operator, unit mode."""
    vals, vecs = np.linalg.eig(dense.schur())
    real = [i for i in range(len(vals)) if abs(vals[i].imag) < 1e-12]
    i = min(real, key=lambda k: abs(vals[k].real))
    w = vecs[:, i].real
    return w / np.linalg.norm(w), float(vals[i].real)


def test_deflating_an_exact_eigenpair_keeps_the_bordered_answer_exact():
    dense = _random_dense(seed=13)
    w_h, mu = _eigenpair_of_schur(dense)
    nk = _bordered(dense, trust_radius=1.0e9)
    w = _field(ND)
    w.from_numpy(w_h)
    nk.set_deflation(w, mu)
    rng = np.random.default_rng(4)
    rd_h, rm_h, c_h, g = rng.normal(size=ND), rng.normal(size=NX), rng.normal(size=ND), -0.2
    rd, rm, c = _field(ND), _field(NX), _field(ND)
    rd.from_numpy(rd_h)
    rm.from_numpy(rm_h)
    c.from_numpy(c_h)
    want_dd, want_dlam = _dense_bordered_answer(dense, rd_h, rm_h, c_h, g)
    seen = {}

    def evaluate(alpha, dd, dx, dlam):
        seen.update(dd=dd.to_numpy(), dlam=dlam)
        return TrialOutcome(gate=0.1)

    rec = nk.step(rd, rm, c, g, evaluate, base_gate=1.0)
    assert rec["accepted"], rec
    assert np.allclose(seen["dd"], want_dd, rtol=1.0e-8, atol=0.0)
    assert seen["dlam"] == pytest.approx(want_dlam, rel=1.0e-8)
    defl = rec["deflation"]
    assert defl["mu"] == pytest.approx(mu)
    assert defl["deflation_residual"] < 1.0e-10
    assert rec["linear_certificate"]["eta_d"] < 1.0e-9


def test_deflating_a_wrong_mode_is_visible_in_the_certificate_not_hidden():
    """A non-eigenvector deflation gives a wrong answer; the certificate says so."""
    dense = _random_dense(seed=13)
    nk = _bordered(dense, trust_radius=1.0e9)
    rng = np.random.default_rng(8)
    w_h = rng.normal(size=ND)
    w_h /= np.linalg.norm(w_h)
    w = _field(ND)
    w.from_numpy(w_h)
    nk.set_deflation(w, 1.7)
    rd, rm, c = _field(ND), _field(NX), _field(ND)
    rd.from_numpy(rng.normal(size=ND))
    rm.from_numpy(rng.normal(size=NX))
    c.from_numpy(rng.normal(size=ND))
    rec = nk.step(rd, rm, c, 0.3, lambda *a: TrialOutcome(gate=0.1), base_gate=1.0)
    assert rec["deflation"]["deflation_residual"] > 0.1
    assert rec["linear_certificate"]["eta_d"] > 1.0e-3


def test_switching_deflation_off_restores_the_plain_solve():
    dense = _random_dense(seed=13)
    nk = _bordered(dense, trust_radius=1.0e9)
    w = _field(ND)
    w.from_numpy(np.ones(ND))
    nk.set_deflation(w, 2.0)
    nk.set_deflation(None, 0.0)
    rng = np.random.default_rng(2)
    rd_h, rm_h, c_h = rng.normal(size=ND), rng.normal(size=NX), rng.normal(size=ND)
    rd, rm, c = _field(ND), _field(NX), _field(ND)
    rd.from_numpy(rd_h)
    rm.from_numpy(rm_h)
    c.from_numpy(c_h)
    want_dd, _ = _dense_bordered_answer(dense, rd_h, rm_h, c_h, 0.1)
    seen = {}
    rec = nk.step(
        rd,
        rm,
        c,
        0.1,
        lambda a, dd, dx, dl: seen.update(dd=dd.to_numpy()) or TrialOutcome(gate=0.1),
        1.0,
    )
    assert rec["deflation"] is None
    assert np.allclose(seen["dd"], want_dd, rtol=1.0e-8, atol=0.0)


def test_a_zero_or_nonfinite_deflated_eigenvalue_is_refused():
    dense = _random_dense()
    nk = _bordered(dense)
    w = _field(ND)
    w.from_numpy(np.ones(ND))
    for bad in (0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and non-zero"):
            nk.set_deflation(w, bad)


def test_the_load_solve_has_its_own_cap_reported():
    dense = _random_dense()
    nk = _bordered(dense, krylov_maxiter_load=3)
    assert nk.krylov_maxiter_load == 3 and nk.krylov_maxiter == 200
    rng = np.random.default_rng(1)
    rd, rm, c = _field(ND), _field(NX), _field(ND)
    rd.from_numpy(rng.normal(size=ND))
    rm.from_numpy(rng.normal(size=NX))
    c.from_numpy(rng.normal(size=ND))
    rec = nk.step(rd, rm, c, 0.1, lambda *a: TrialOutcome(gate=0.1), 1.0)
    assert rec["krylov_iterations_load"] <= 3
    assert "s_lam_norm" in rec and rec["s_lam_norm"] > 0.0
    default = _bordered(dense)
    assert default.krylov_maxiter_load == default.krylov_maxiter


def test_step_norm_keeps_a_nan():
    """The step is refused on ``isfinite(norm)``, so a NaN entry must reach the norm."""
    import tisolvers.nonlinear.reduced_schur as rs

    x = ti.field(ti.f64, shape=4)
    x.from_numpy(np.array([0.5, -1.7e308, 1.7e308, 0.0]))
    assert rs._norm_inf(x) == 1.7e308
    x[1] = np.nan
    assert np.isnan(rs._norm_inf(x))
    x[1] = -np.inf
    assert not np.isfinite(rs._norm_inf(x))


def test_reduction_scratch_is_rebuilt_after_taichi_reset(taichi_suite_init):
    """``ti.reset()`` + ``ti.init()`` never hands a reduction a field of the old program.

    A recycled ``id(prog)`` must not resurrect a finalized scratch field (that raised
    ``TaichiIndexError`` in ``_norm_inf_kernel``). Exercised in the same order the
    suite's per-test fixtures use.
    """
    from taichi.lang import impl

    import tisolvers.nonlinear.reduced_schur as rs

    x = ti.field(ti.f64, shape=3)
    x.from_numpy(np.array([1.0, -4.0, 2.0]))
    assert rs._norm_inf(x) == 4.0
    assert rs._norm2(x) == pytest.approx(np.sqrt(21.0))
    assert rs._dot(x, x) == pytest.approx(21.0)
    old_fields = dict(rs._NORM_SCRATCH)
    old_ref = rs._NORM_SCRATCH_PROG_REF
    assert set(old_fields) == {"inf", "sumsq", "dot"}

    gc.collect()
    ti.reset()
    taichi_suite_init()

    y = ti.field(ti.f64, shape=4)
    y.from_numpy(np.array([0.5, -7.0, 2.0, 1.0]))
    assert rs._norm_inf(y) == 7.0
    assert rs._norm2(y) == pytest.approx(np.sqrt(54.25))
    assert rs._dot(y, y) == pytest.approx(54.25)

    assert rs._NORM_SCRATCH_PROG_REF is not old_ref
    assert rs._NORM_SCRATCH_PROG_REF() is impl.get_runtime().prog
    for name, old in old_fields.items():
        assert rs._NORM_SCRATCH[name] is not old


def test_reduction_scratch_does_not_keep_a_reset_program_alive(taichi_suite_init):
    """After ``ti.reset()`` the module holds no strong reference to the old ``Program``.

    A strong reference keeps the reset program alive past ``ti.reset()``; its
    destructor then runs later, under the next program, and corrupts it.
    """
    import weakref

    from taichi.lang import impl

    import tisolvers.nonlinear.reduced_schur as rs

    x = ti.field(ti.f64, shape=3)
    x.from_numpy(np.array([1.0, -4.0, 2.0]))
    assert rs._norm_inf(x) == 4.0
    old_prog_ref = weakref.ref(impl.get_runtime().prog)
    old_scratch = rs._NORM_SCRATCH["inf"]
    del x, old_scratch

    gc.collect()
    ti.reset()
    gc.collect()

    old_prog = old_prog_ref()
    if old_prog is not None:
        holders = [r for r in gc.get_referrers(old_prog) if r is vars(rs)]
        del old_prog
        assert not holders, "reduced_schur keeps the reset Program alive"
    assert old_prog_ref() is None

    taichi_suite_init()
    y = ti.field(ti.f64, shape=2)
    y.from_numpy(np.array([0.5, -7.0]))
    assert rs._norm_inf(y) == 7.0
    assert rs._NORM_SCRATCH_PROG_REF() is impl.get_runtime().prog
