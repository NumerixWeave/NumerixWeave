"""Reduced Schur-complement Newton for a two-block coupled problem.

Entry points: :class:`ReducedSchurNewton`, :class:`BorderedReducedSchurNewton`.
For ``[A B; C D] [dx; dd] = -[R_m; R_d]`` it solves
``S dd = -R_d + C A^-1 R_m`` with ``S = D - C A^-1 B`` matrix-free by GMRES
(or FGMRES), then ``A dx = -R_m - B dd``. All blocks are caller callables;
a missing one raises rather than silently decoupling (INV-DG-1, INV-IMP-4).
"""

# No ``from __future__ import annotations``: Taichi rejects stringified
# ``ti.template()`` annotations in the kernels below.

import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import taichi as ti

from tisolvers.linear.base import LinearSolverBase
from tisolvers.linear.gmres import GMRESSolver
from tisolvers.utils.layout import Layout

from ..utils.backend import coefficient_kernel
from ..utils.reductions import isnan_as

__all__ = [
    "ReducedSchurNewton",
    "ReducedSchurOperator",
    "ReducedSchurOps",
    "TrialOutcome",
]


@dataclass
class ReducedSchurOps:
    """The caller's blocks, as callables over the caller's own fields (outputs are overwritten).

    ``apply_A(out_x, v_x)``: tangent action at the frozen base linearization,
    repeatable within a solve. ``solve_A(rhs_x, out_x, tol) -> Mapping``: zero-start
    solve certified on the true residual; ``certified=False`` is counted, not
    raised. ``apply_B`` / ``apply_C``: couplings. ``apply_D``: the physical damage
    diagonal, never floored here. ``free_mask``: 1.0 free / 0.0 active on the
    ``d`` layout, applied on entry and exit of every Schur application.
    """

    apply_A: Callable[[Any, Any], None]
    solve_A: Callable[[Any, Any, float], Any]
    apply_B: Callable[[Any, Any], None]
    apply_C: Callable[[Any, Any], None]
    apply_D: Callable[[Any, Any], None]
    free_mask: Any = None

    def validate(self) -> None:
        missing = [
            name
            for name in ("apply_A", "solve_A", "apply_B", "apply_C", "apply_D")
            if getattr(self, name) is None
        ]
        if missing:
            raise ValueError(
                "reduced Schur needs every block; missing "
                f"{sorted(missing)}. Substituting zero for an off-diagonal, or a "
                "frozen diagonal for D, turns the coupled solve back into the "
                "staggered one it replaces -- so it fails closed here."
            )


@dataclass
class TrialOutcome:
    """The caller's verdict on one globalization trial.

    ``gate`` is the worst physical residual over its own tolerance (``< 1``
    passes all) and the only number the line search reads; ``valid=False``
    rejects regardless.
    """

    gate: float
    valid: bool = True
    accepted_by_caller: bool = False
    info: dict[str, Any] = field(default_factory=dict)


class ReducedSchurOperator:
    """``S v = D v - C A^-1 B v`` as a matrix-free callback, plus its directional audit."""

    def __init__(
        self,
        ops: ReducedSchurOps,
        *,
        make_x_field: Callable[[], Any],
        make_d_field: Callable[[], Any],
        inner_tol: float,
    ):
        ops.validate()
        if not (inner_tol > 0.0 and math.isfinite(inner_tol)):
            raise ValueError(
                f"inner_tol must be a positive finite absolute tolerance; got {inner_tol}"
            )
        self.ops = ops
        self.inner_tol = float(inner_tol)
        self._bx = make_x_field()
        self._wx = make_x_field()
        self._cd = make_d_field()
        self._vd = make_d_field()
        self.applications = 0
        self.sensitivity_solves = 0
        self.uncertified_inner_solves = 0
        self.inner_reports: list[Any] = []

    def _mask(self, f) -> None:
        if self.ops.free_mask is not None:
            _mask_in_place(f, self.ops.free_mask)

    def apply(self, out_d, v_d) -> None:
        """``out = free_mask * ( D v - C A^-1 B v )`` with ``v`` masked on entry."""
        _copy(self._vd, v_d)
        self._mask(self._vd)
        self.ops.apply_B(self._bx, self._vd)
        report = self.ops.solve_A(self._bx, self._wx, self.inner_tol)
        self.sensitivity_solves += 1
        self._record(report)
        self.ops.apply_C(self._cd, self._wx)
        self.ops.apply_D(out_d, self._vd)
        _axpy(out_d, -1.0, self._cd)
        self._mask(out_d)
        self.applications += 1

    # ``LinearSolverBase.set_operator`` wants exactly this signature.
    __call__ = apply

    def _record(self, report) -> None:
        if report is None:
            return
        self.inner_reports.append(report)
        try:
            certified = report.get("certified")
        except AttributeError:
            certified = getattr(report, "certified", None)
        if certified is False:
            self.uncertified_inner_solves += 1

    def rhs(self, out_d, residual_d, residual_x=None) -> None:
        """``out = free_mask * (-R_d + C A^-1 R_m)``; ``residual_x=None`` means no mechanical residual."""
        _copy(out_d, residual_d)
        _scale(out_d, -1.0)
        if residual_x is not None:
            report = self.ops.solve_A(residual_x, self._wx, self.inner_tol)
            self.sensitivity_solves += 1
            self._record(report)
            self.ops.apply_C(self._cd, self._wx)
            _axpy(out_d, 1.0, self._cd)
        self._mask(out_d)

    def recover_x_correction(self, out_x, delta_d, residual_x=None, *, load_x=None, dlam=0.0):
        """Solve ``A dx = -R_m - B dd - dlam dR_m/dlam`` (load terms only for continuation)."""
        self.ops.apply_B(self._bx, delta_d)
        _scale(self._bx, -1.0)
        if residual_x is not None:
            _axpy(self._bx, -1.0, residual_x)
        if load_x is not None and dlam != 0.0:
            _axpy(self._bx, -float(dlam), load_x)
        report = self.ops.solve_A(self._bx, out_x, self.inner_tol)
        self.sensitivity_solves += 1
        self._record(report)
        return report

    def load_sensitivity(self, out_d, load_d, load_x) -> None:
        """``out = free_mask * (dR_d/dlam - C A^-1 dR_m/dlam)``: the reduced load sensitivity."""
        report = self.ops.solve_A(load_x, self._wx, self.inner_tol)
        self.sensitivity_solves += 1
        self._record(report)
        self.ops.apply_C(self._cd, self._wx)
        _copy(out_d, load_d)
        _axpy(out_d, -1.0, self._cd)
        self._mask(out_d)

    def directional_audit(self, v_d, reduced_residual, h_values, *, work=None) -> dict[str, Any]:
        """Compare ``S v`` with central differences of the re-equilibrated ``R_d``.

        ``reduced_residual(step)`` installs ``d + step v``, re-equilibrates the first
        block and returns ``R_d``; the caller restores the base state. Returns
        per-``h`` relative errors and cosines: a wrong operator plateaus as ``h`` shrinks.
        """
        sv = work if work is not None else _like(v_d)
        self.apply(sv, v_d)
        sv_host = sv.to_numpy()
        out: dict[str, Any] = {"h": [], "relative_error": [], "cosine": []}
        finest = None
        for h in h_values:
            plus = reduced_residual(+float(h)).to_numpy()
            minus = reduced_residual(-float(h)).to_numpy()
            fd = (plus - minus) / (2.0 * float(h))
            if self.ops.free_mask is not None:
                fd = fd * self.ops.free_mask.to_numpy()
            scale = float(abs(fd).max())
            out["h"].append(float(h))
            out["relative_error"].append(
                float(abs(sv_host - fd).max()) / scale if scale > 0.0 else float("inf")
            )
            out["cosine"].append(_cosine(sv_host, fd))
            finest = fd
        out["Sv_max"] = float(abs(sv_host).max())
        out["fd_max"] = float(abs(finest).max()) if finest is not None else 0.0
        out["monotone"] = all(
            b <= a for a, b in zip(out["relative_error"], out["relative_error"][1:], strict=False)
        )
        return out


class ReducedSchurNewton:
    """Newton on the reduced block: Krylov solve inside, trust region outside.

    Per step: build the reduced rhs, solve ``S dd = rhs``, cap ``|dd|_inf`` at the
    trust radius, recover ``dx``, certify against the full block linearization,
    then backtrack on ``beta`` until the caller's gate decreases. A small linear
    residual never means physical convergence.

    Runs on one rank only: the inner Krylov solver is built without a reduction
    provider, so on fields split between ranks its dot products, the step cap and
    the residual norms are rank-local and the result is wrong.
    """

    def __init__(
        self,
        ops: ReducedSchurOps,
        layout_d: Layout,
        *,
        make_x_field: Callable[[], Any],
        make_d_field: Callable[[], Any],
        inner_tol: float,
        dtype=ti.f64,
        restart: int = 30,
        krylov_maxiter: int = 200,
        krylov_rtol: float = 1.0e-6,
        trust_radius: float = 0.05,
        alpha_min: float = 1.0 / 64.0,
        alpha_min_unconverged: float | None = None,
        preconditioner=None,
        solver_cls: type[LinearSolverBase] = GMRESSolver,
    ):
        if layout_d.kind != "scalar":
            raise ValueError(
                f"the reduced block must be a scalar layout; got kind={layout_d.kind!r}"
            )
        self.operator = ReducedSchurOperator(
            ops,
            make_x_field=make_x_field,
            make_d_field=make_d_field,
            inner_tol=inner_tol,
        )
        self.ops = ops
        self.solver_cls = solver_cls
        self.linear_solver = solver_cls(layout=layout_d, dtype=dtype, restart=restart)
        self.linear_solver.set_operator(self.operator)
        self.restart = int(restart)
        self.krylov_maxiter = int(krylov_maxiter)
        self.krylov_rtol = float(krylov_rtol)
        self.trust_radius = float(trust_radius)
        self.alpha_min = float(alpha_min)
        # Backtracking floor when the Krylov solve missed its own tolerance; None = alpha_min.
        self.alpha_min_unconverged = (
            None if alpha_min_unconverged is None else float(alpha_min_unconverged)
        )
        # GMRESSolver is not flexible: the preconditioner must be a fixed linear map.
        # FGMRESSolver keeps the preconditioned basis, so a varying preconditioner is
        # legitimate there (at about twice the workspace). The caller owns the pairing.
        self.preconditioner = preconditioner
        self._rhs = make_d_field()
        self._delta_d = make_d_field()
        self._delta_x = make_x_field()
        self._cert_x = make_x_field()
        self._cert_x2 = make_x_field()
        self._cert_d = make_d_field()
        self._cert_d2 = make_d_field()

    def step(self, residual_d, residual_x, evaluate_trial, base_gate: float) -> dict[str, Any]:
        """One reduced Newton iteration; returns a record and mutates nothing the caller owns.

        ``evaluate_trial(alpha, delta_d, delta_x) -> TrialOutcome`` installs and
        evaluates the trial; restoring the base state on rejection is the caller's job.
        """
        self.operator.rhs(self._rhs, residual_d, residual_x)
        self.linear_solver.set_operator(self.operator)
        self.linear_solver.zero_fields(self._delta_d)
        precond_kwargs = {}
        if self.preconditioner is not None:
            precond_kwargs["precond"] = self.preconditioner
        info, iterations, linear_residual = self.linear_solver.solve(
            self._rhs,
            self._delta_d,
            rtol=self.krylov_rtol,
            atol=0.0,
            maxiter=self.krylov_maxiter,
            **precond_kwargs,
        )
        if int(info) == 2 or not math.isfinite(float(linear_residual)):
            return {
                "termination_reason": "schur_linear_failure",
                "accepted": False,
                "krylov_info": int(info),
                "krylov_iterations": int(iterations),
                "linear_residual": float(linear_residual),
            }
        step_inf = _norm_inf(self._delta_d)
        if not math.isfinite(step_inf):
            return {"termination_reason": "schur_linear_failure", "accepted": False}
        # The trust radius scales the first trial (alpha_trust); the floor applies to
        # the backtracking fraction beta only, never to the product.
        alpha_trust = 1.0 if step_inf <= self.trust_radius else self.trust_radius / step_inf
        self.operator.recover_x_correction(self._delta_x, self._delta_d, residual_x)
        certificate = self._certify(residual_d, residual_x)

        # info: 0 true residual passed, 1 schedule exhausted with it failing, 2 breakdown.
        # An info=1 direction is still tried (its residual does not predict acceptance),
        # but on a shorter ladder, since refused directions walk the whole ladder.
        converged_solve = int(info) == 0
        backtrack_floor = self.alpha_min
        if not converged_solve and self.alpha_min_unconverged is not None:
            backtrack_floor = max(self.alpha_min, self.alpha_min_unconverged)

        trials: list[dict[str, Any]] = []
        beta = 1.0
        while beta >= backtrack_floor:
            alpha = alpha_trust * beta
            outcome = evaluate_trial(alpha, self._delta_d, self._delta_x)
            trials.append(
                {"alpha": alpha, "beta": beta, "gate": outcome.gate, "valid": outcome.valid}
            )
            if outcome.valid and (
                outcome.accepted_by_caller
                or (math.isfinite(outcome.gate) and outcome.gate < base_gate)
            ):
                return {
                    "termination_reason": "accepted",
                    "accepted": True,
                    "alpha": alpha,
                    "alpha_initial": alpha_trust,
                    "alpha_trust": alpha_trust,
                    "beta": beta,
                    "gate": outcome.gate,
                    "krylov_info": int(info),
                    "krylov_iterations": int(iterations),
                    "linear_residual": float(linear_residual),
                    "linear_certificate": certificate,
                    "step_inf": step_inf,
                    "krylov_converged": converged_solve,
                    "backtrack_floor": backtrack_floor,
                    "trials": trials,
                    "info": outcome.info,
                }
            beta *= 0.5
        return {
            # Name the cause: an unconverged direction is not a globalization failure.
            "termination_reason": (
                "schur_globalization_failure" if converged_solve else "schur_unconverged_direction"
            ),
            "accepted": False,
            "alpha_initial": alpha_trust,
            "alpha_trust": alpha_trust,
            "krylov_info": int(info),
            "krylov_iterations": int(iterations),
            "linear_residual": float(linear_residual),
            "linear_certificate": certificate,
            "step_inf": step_inf,
            "krylov_converged": converged_solve,
            "backtrack_floor": backtrack_floor,
            "trials": trials,
        }

    def _certify(
        self, residual_d, residual_x, *, load_x=None, load_d=None, dlam: float = 0.0
    ) -> dict[str, Any]:
        """Residuals of the intended block linearization on the recovered pair.

        ``r_m = R_m + A dx + B dd``, ``r_d = free_mask (R_d + C dx + D dd)``, each
        against its own right-hand side. The Krylov residual cannot bound this
        because the inner ``A^-1`` is inexact.
        """
        ops = self.ops
        ops.apply_A(self._cert_x, self._delta_x)
        ops.apply_B(self._cert_x2, self._delta_d)
        _axpy(self._cert_x, 1.0, self._cert_x2)
        if load_x is not None and dlam != 0.0:
            _axpy(self._cert_x, float(dlam), load_x)
        r_m_ref = 0.0
        if residual_x is not None:
            _axpy(self._cert_x, 1.0, residual_x)
            r_m_ref = _norm2(residual_x)
        r_m = _norm2(self._cert_x)

        ops.apply_C(self._cert_d, self._delta_x)
        ops.apply_D(self._cert_d2, self._delta_d)
        _axpy(self._cert_d, 1.0, self._cert_d2)
        _axpy(self._cert_d, 1.0, residual_d)
        if load_d is not None and dlam != 0.0:
            _axpy(self._cert_d, float(dlam), load_d)
        _copy(self._cert_d2, residual_d)
        if ops.free_mask is not None:
            _mask_in_place(self._cert_d, ops.free_mask)
            _mask_in_place(self._cert_d2, ops.free_mask)
        r_d = _norm2(self._cert_d)
        r_d_ref = _norm2(self._cert_d2)
        return {
            "r_m_lin": r_m,
            "R_m": r_m_ref,
            "eta_m": (r_m / r_m_ref) if r_m_ref > 0.0 else None,
            "r_d_lin": r_d,
            "R_d": r_d_ref,
            "eta_d": (r_d / r_d_ref) if r_d_ref > 0.0 else None,
        }

    def work(self) -> dict[str, Any]:
        """Schur application and sensitivity-solve counts."""
        return {
            "schur_apply_count": self.operator.applications,
            "schur_A_sensitivity_solves": self.operator.sensitivity_solves,
            "schur_uncertified_inner_solves": self.operator.uncertified_inner_solves,
        }


class BorderedReducedSchurNewton(ReducedSchurNewton):
    """Continuation on the reduced block with the load factor ``lam`` as an unknown.

    Bordered system ``[S s_lam; c^T 0] [dd; dlam] = [rhs; -g]`` with
    ``s_lam = free_mask (dR_d/dlam - C A^-1 dR_m/dlam)``, solved by Keller
    bordering on the same GMRES: ``S y = rhs``, ``S z = s_lam``,
    ``dlam = (g + c.y) / (c.z)``, ``dd = y - dlam z``. A vanishing pivot ``c.z``
    returns ``bordering_singular``. ``evaluate_trial`` gets ``dlam`` as a fourth argument.

    Runs on one rank only, like :class:`ReducedSchurNewton`: the Krylov solves and
    the bordering dot products ``c.y`` and ``c.z`` are rank-local on split fields.
    """

    def __init__(
        self,
        ops: ReducedSchurOps,
        layout_d: Layout,
        *,
        make_x_field: Callable[[], Any],
        make_d_field: Callable[[], Any],
        apply_load_x: Callable[[Any], None],
        apply_load_d: Callable[[Any], None],
        pivot_floor: float = 1.0e-12,
        krylov_maxiter_load: int | None = None,
        **kw,
    ):
        super().__init__(ops, layout_d, make_x_field=make_x_field, make_d_field=make_d_field, **kw)
        # The load column lies mostly along the near-null mode, so it gets its own cap.
        self.krylov_maxiter_load = (
            self.krylov_maxiter if krylov_maxiter_load is None else int(krylov_maxiter_load)
        )
        self._deflation = None
        if apply_load_x is None or apply_load_d is None:
            raise ValueError(
                "continuation needs both load sensitivities (dR_m/dlam and dR_d/dlam); "
                "a missing one would silently turn the bordered column into the "
                "other block's alone"
            )
        self.apply_load_x = apply_load_x
        self.apply_load_d = apply_load_d
        self.pivot_floor = float(pivot_floor)
        self._y = make_d_field()
        self._z = make_d_field()
        self._s_lam = make_d_field()
        self._load_x = make_x_field()
        self._load_d = make_d_field()
        self._defl_tmp = make_d_field()

    def set_deflation(self, mode, eigenvalue: float) -> None:
        """Deflate a near-eigenpair ``S w ~ mu w`` out of both solves (``None`` switches it off).

        ``u = S^-1 (b - (w.b) w) + (w.b / mu) w``; ``deflation_residual`` reports
        ``|S w - mu w| / |mu|``.
        """
        if mode is None:
            self._deflation = None
            return
        mu = float(eigenvalue)
        if not (math.isfinite(mu) and mu != 0.0):
            raise ValueError(f"the deflated eigenvalue must be finite and non-zero; got {mu}")
        self._deflation = (mode, mu)

    def _solve_deflated(self, rhs, out, maxiter, precond_kwargs):
        self.linear_solver.zero_fields(out)
        if self._deflation is None:
            info, its, res = self.linear_solver.solve(
                rhs, out, rtol=self.krylov_rtol, atol=0.0, maxiter=int(maxiter), **precond_kwargs
            )
            return int(info), int(its), float(res), 0.0
        w, mu = self._deflation
        coef = _dot(w, rhs) / _dot(w, w)
        _copy(self._defl_tmp, rhs)
        _axpy(self._defl_tmp, -coef, w)
        info, its, res = self.linear_solver.solve(
            self._defl_tmp,
            out,
            rtol=self.krylov_rtol,
            atol=0.0,
            maxiter=int(maxiter),
            **precond_kwargs,
        )
        _axpy(out, coef / mu, w)
        return int(info), int(its), float(res), float(coef)

    def _deflation_residual(self) -> float | None:
        if self._deflation is None:
            return None
        w, mu = self._deflation
        self.operator.apply(self._defl_tmp, w)
        _axpy(self._defl_tmp, -mu, w)
        return _norm2(self._defl_tmp) / (abs(mu) * _norm2(w))

    def step(  # type: ignore[override]
        self,
        residual_d,
        residual_x,
        constraint,
        constraint_residual: float,
        evaluate_trial,
        base_gate: float,
    ) -> dict[str, Any]:
        """One bordered Newton iteration; ``evaluate_trial(alpha, dd, dx, dlam)``."""
        op = self.operator
        precond_kwargs = {}
        if self.preconditioner is not None:
            precond_kwargs["precond"] = self.preconditioner
        self.linear_solver.set_operator(op)

        op.rhs(self._rhs, residual_d, residual_x)
        info_y, it_y, res_y, coef_y = self._solve_deflated(
            self._rhs, self._y, self.krylov_maxiter, precond_kwargs
        )
        self.apply_load_x(self._load_x)
        self.apply_load_d(self._load_d)
        op.load_sensitivity(self._s_lam, self._load_d, self._load_x)
        info_z, it_z, res_z, coef_z = self._solve_deflated(
            self._s_lam, self._z, self.krylov_maxiter_load, precond_kwargs
        )
        krylov = {
            "krylov_info": max(int(info_y), int(info_z)),
            "krylov_iterations": int(it_y) + int(it_z),
            "krylov_iterations_rhs": int(it_y),
            "krylov_iterations_load": int(it_z),
            "linear_residual": float(res_y),
            "linear_residual_load": float(res_z),
            "s_lam_norm": _norm2(self._s_lam),
            "deflation": (
                None
                if self._deflation is None
                else {
                    "mu": self._deflation[1],
                    "mode_coefficient_rhs": coef_y,
                    "mode_coefficient_load": coef_z,
                    "deflation_residual": self._deflation_residual(),
                }
            ),
        }
        bad = (
            int(info_y) == 2
            or int(info_z) == 2
            or not math.isfinite(float(res_y))
            or not math.isfinite(float(res_z))
        )
        if bad:
            return {"termination_reason": "schur_linear_failure", "accepted": False, **krylov}

        c_y = _dot(constraint, self._y)
        c_z = _dot(constraint, self._z)
        pivot_scale = _norm2(constraint) * _norm2(self._z)
        pivot_relative = abs(c_z) / pivot_scale if pivot_scale > 0.0 else 0.0
        if not (pivot_scale > 0.0) or pivot_relative <= self.pivot_floor:
            return {
                "termination_reason": "bordering_singular",
                "accepted": False,
                "pivot": c_z,
                "pivot_relative": pivot_relative,
                **krylov,
            }
        g = float(constraint_residual)
        dlam = (g + c_y) / c_z
        _copy(self._delta_d, self._y)
        _axpy(self._delta_d, -dlam, self._z)
        step_inf = _norm_inf(self._delta_d)
        if not math.isfinite(step_inf) or not math.isfinite(dlam):
            return {"termination_reason": "schur_linear_failure", "accepted": False, **krylov}
        alpha_trust = 1.0 if step_inf <= self.trust_radius else self.trust_radius / step_inf
        op.recover_x_correction(
            self._delta_x, self._delta_d, residual_x, load_x=self._load_x, dlam=dlam
        )
        certificate = self._certify(
            residual_d, residual_x, load_x=self._load_x, load_d=self._load_d, dlam=dlam
        )
        certificate["r_c_lin"] = g + _dot(constraint, self._delta_d)
        certificate["g"] = g

        converged_solve = int(info_y) == 0 and int(info_z) == 0
        backtrack_floor = self.alpha_min
        if not converged_solve and self.alpha_min_unconverged is not None:
            backtrack_floor = max(self.alpha_min, self.alpha_min_unconverged)
        common = {
            "alpha_initial": alpha_trust,
            "alpha_trust": alpha_trust,
            "dlam": dlam,
            "pivot": c_z,
            "pivot_relative": pivot_relative,
            "linear_certificate": certificate,
            "step_inf": step_inf,
            "krylov_converged": converged_solve,
            "backtrack_floor": backtrack_floor,
            **krylov,
        }
        trials: list[dict[str, Any]] = []
        beta = 1.0
        while beta >= backtrack_floor:
            alpha = alpha_trust * beta
            outcome = evaluate_trial(alpha, self._delta_d, self._delta_x, dlam)
            trials.append(
                {"alpha": alpha, "beta": beta, "gate": outcome.gate, "valid": outcome.valid}
            )
            if outcome.valid and (
                outcome.accepted_by_caller
                or (math.isfinite(outcome.gate) and outcome.gate < base_gate)
            ):
                return {
                    "termination_reason": "accepted",
                    "accepted": True,
                    "alpha": alpha,
                    "beta": beta,
                    "gate": outcome.gate,
                    "trials": trials,
                    "info": outcome.info,
                    **common,
                }
            beta *= 0.5
        return {
            "termination_reason": (
                "schur_globalization_failure" if converged_solve else "schur_unconverged_direction"
            ),
            "accepted": False,
            "trials": trials,
            **common,
        }


@ti.kernel
def _copy(dst: ti.template(), src: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = src[I]


@coefficient_kernel
def _scale(dst: ti.template(), a: float):
    for I in ti.grouped(dst):
        dst[I] = a * dst[I]


@coefficient_kernel
def _axpy(dst: ti.template(), a: float, x: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = dst[I] + a * x[I]


@ti.kernel
def _mask_in_place(dst: ti.template(), mask: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = dst[I] * mask[I]


@ti.kernel
def _norm_inf_kernel(x: ti.template(), out: ti.template()):
    """``max |x|``, NaN when an entry is NaN (``atomic_max`` alone would drop it)."""
    out[None] = 0.0
    n_nan = 0
    for I in ti.grouped(x):
        ti.atomic_max(out[None], ti.abs(x[I]))
        if isnan_as(x[I], x.dtype):
            n_nan += 1
    if n_nan > 0:
        out[None] = ti.math.nan


_NORM_SCRATCH: dict[str, Any] = {}
_NORM_SCRATCH_PROG_REF: weakref.ref | None = None


def _scratch(name: str):
    """A cached 0-d ``ti.f64`` reduction target, valid for the live Taichi program only.

    The cache is keyed on a weak reference to the ``Program``, never on ``id(prog)``
    and never on a strong reference. After ``ti.reset()`` the next program can land on
    the recycled id, and a field of the finalized program would then be handed back
    and raise ``TaichiIndexError`` inside the reduction kernel (lesson L488); a weak
    reference to a dead program returns ``None`` and never matches. A strong
    reference would keep the reset program alive until this module re-keys, and its
    destructor would then run under the new program and corrupt it. The first
    reduction on a new program drops every cached field.
    """
    global _NORM_SCRATCH_PROG_REF
    from taichi.lang import impl

    prog = impl.get_runtime().prog
    ref = _NORM_SCRATCH_PROG_REF
    if prog is None or ref is None or ref() is not prog:
        _NORM_SCRATCH.clear()
        _NORM_SCRATCH_PROG_REF = None if prog is None else weakref.ref(prog)
    scratch = _NORM_SCRATCH.get(name)
    if scratch is None:
        scratch = ti.field(ti.f64, shape=())
        _NORM_SCRATCH[name] = scratch
        # ``ti.field`` on an uninitialised runtime auto-inits a program: re-key on it.
        _NORM_SCRATCH_PROG_REF = weakref.ref(impl.get_runtime().prog)
    return scratch


def _norm_inf(x) -> float:
    """One scalar reduction; the scratch is cached per Taichi program."""
    scratch = _scratch("inf")
    _norm_inf_kernel(x, scratch)
    return float(scratch[None])


@ti.kernel
def _dot_kernel(x: ti.template(), y: ti.template(), out: ti.template()):
    out[None] = 0.0
    for I in ti.grouped(x):
        out[None] += x[I] * y[I]


def _dot(x, y) -> float:
    """``sum(x * y)`` over a scalar layout; the scratch is cached per Taichi program."""
    scratch = _scratch("dot")
    _dot_kernel(x, y, scratch)
    return float(scratch[None])


@ti.kernel
def _sumsq_scalar_kernel(x: ti.template(), out: ti.template()):
    out[None] = 0.0
    for I in ti.grouped(x):
        out[None] += x[I] * x[I]


@ti.kernel
def _sumsq_matrix_kernel(x: ti.template(), out: ti.template()):
    out[None] = 0.0
    for I in ti.grouped(x):
        v = x[I]
        out[None] += (v * v).sum()


def _norm2(x) -> float:
    """Euclidean norm of a scalar, vector or matrix field, one reduction."""
    scratch = _scratch("sumsq")
    kernel = _sumsq_matrix_kernel if isinstance(x, ti.MatrixField) else _sumsq_scalar_kernel
    kernel(x, scratch)
    return math.sqrt(float(scratch[None]))


def _like(f):
    """A fresh field with the same shape/dtype, on its own SNode tree."""
    builder = ti.FieldsBuilder()
    g = ti.field(f.dtype)
    builder.dense(ti.axes(*range(len(f.shape))), f.shape).place(g)
    builder.finalize()
    return g


def _cosine(a, b) -> float:
    import numpy as np

    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.vdot(a, b) / (na * nb))
