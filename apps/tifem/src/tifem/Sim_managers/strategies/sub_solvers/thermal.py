"""Thermal sub-solver ``ThermalSubSolver`` for the temperature field.

``solver.thermal.type``: ``implicit`` (backward Euler, one linear solve of
``(C/dt + K) dT = -R``),
``implicit_mcv`` (Maxwell-Cattaneo-Vernotte damped wave, Newmark) or
``explicit`` (forward Euler, lumped capacity). Linear solves use
``set_operator`` + positional ``solve(b, x, rtol, atol, maxiter)`` on Taichi fields.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.Sim_managers.allocation.thermal_support import ThermalSupport
from tifem.Sim_managers.strategies.sub_solvers._result import SubSolveResult
from tifem.utils.field_ops import negate_field
from tisolvers.utils.partials import InvalidResidual

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.solver_factory import SolverSet

logger = logging.getLogger(__name__)


class ThermalSolveError(RuntimeError):
    """A thermal trial did not return a usable temperature increment."""


class ThermalSubSolver:
    """Advance the temperature one step; the owning strategy keeps time."""

    def __init__(
        self,
        operator: Any,
        solver_set: SolverSet,
        config: SimConfig,
        sim: Any,
    ) -> None:
        self._operator = operator
        self._solver_set = solver_set
        self._config = config
        self._sim = sim

        thermal_config = config.physics.thermal
        self._solver_type = "implicit"
        if thermal_config is not None:
            solver_cfg = config.solver.thermal
            self._solver_type = solver_cfg.type if solver_cfg else "implicit"

        solver_cfg = config.solver.thermal
        if solver_cfg is not None:
            self._rtol = solver_cfg.rtol
            self._atol = getattr(solver_cfg, "atol", 1e-12)
            self._maxiter = solver_cfg.maxiter
        else:
            self._rtol = 1e-8
            self._atol = 1e-12
            self._maxiter = 500

        self._preconditioner = getattr(solver_set, "thermal_preconditioner", None)

        self._cfl_factor = config.solver.time.cfl_factor
        self._explicit_ready = False
        self._support = ThermalSupport.for_sim(sim)
        self._checked_trial = (
            getattr(getattr(operator, "integrator", None), "has_checked_trial", False) is True
        )
        self._trial_support = "compact" if self._support is not None else "full-support"

    @property
    def solver_type(self) -> str:
        return self._solver_type

    def _get_constraints(self, field: str) -> Any:
        """Return field-specific Dirichlet constraints from the operator BC context."""
        bc_ctx = getattr(self._operator, "bc_context", None)
        if bc_ctx is None:
            return None
        if hasattr(bc_ctx, "get_constraints"):
            return bc_ctx.get_constraints(field)
        field_constraints = getattr(bc_ctx, "field_constraints", None)
        if field_constraints is None:
            return None
        return field_constraints.get(field)

    def initialize(self) -> float | None:
        """Prepare the scheme; return the CFL dt for explicit thermal, else ``None``."""
        if self._solver_type == "explicit":
            return self._initialize_explicit()
        if self._checked_trial:
            self._operator.integrator.interpolate_T_to_GP()
        return None

    def step(self, t: float, dt: float) -> SubSolveResult:
        """Advance one thermal step with the configured scheme."""
        if self._solver_type == "implicit":
            return self._implicit_step(t, dt)
        elif self._solver_type == "implicit_mcv":
            return self._mcv_step(t, dt)
        elif self._solver_type == "explicit":
            return self._explicit_step(t, dt)
        else:
            raise ValueError(f"Unknown thermal solver type: {self._solver_type}")

    def _implicit_step(self, t: float, dt: float) -> SubSolveResult:
        """Backward-Euler step from the current temperature ``T_n``: one projected linear solve.

        ``(C/dt + K) dT = -R`` with ``R = C (T - T_n)/dt + K T - Q - f_ext`` evaluated after the
        new Dirichlet values are applied; ``K`` (and ``C``) are reassembled at the current
        temperature, so a temperature-dependent ``k``/``rho c_p`` is lagged one step. Exact
        backward Euler for constant properties; see lesson L20261107-k7z2.
        """
        op = self._operator
        transient = hasattr(op, "begin_backward_euler_step")
        if transient:
            # T_n before the new Dirichlet values: the capacity term needs the old state.
            op.begin_backward_euler_step(dt)
        try:
            if self._checked_trial:
                return self._solve_checked_backward_euler(t, dt)
            return self._implicit_solve(t, dt)
        finally:
            if transient and hasattr(op, "use_steady"):
                op.use_steady()

    def _solve_checked_backward_euler(self, t: float, dt: float) -> SubSolveResult:
        """Publish a checked CG increment. See lessons L20261111-wehq and L20261112-1q3j."""
        sim = self._sim
        op = self._operator
        solver = self._solver_set.thermal
        integ = op.integrator
        trial = integ.trial_increment
        rhs = sim.Residual_T
        constraints = (
            self._get_constraints("temperature")
            if getattr(op, "held_temperature_values", None) is not None
            else None
        )
        try:
            op.update_operator(state=sim)
            op.assemble_residual(x=sim.Temperature, state=sim, out_r=rhs)
            if constraints is not None:
                constraints.project_free(rhs, rhs)
            residual_norm = self._checked_residual_norm(rhs, t)
            if not math.isfinite(residual_norm):
                raise ThermalSolveError(
                    f"Nonfinite {self._trial_support} thermal residual at t={t:.6g}"
                )

            if constraints is None:
                solver.set_operator(lambda out, v: op.apply_A(v, sim, out))
            else:

                def projected_matvec(out, v):
                    constraints.project_free(v, v)
                    op.apply_A(v, sim, out)
                    constraints.project_free(out, out)

                solver.set_operator(projected_matvec)
            # ``preconditioner: none`` gives None; the Krylov solve then runs unpreconditioned.
            preconditioner = self._implicit_preconditioner()
            if preconditioner is not None:
                preconditioner.assemble()
            trial.fill(0.0)
            negate_field(rhs)
            try:
                info, iterations, residual = solver.solve(
                    rhs, trial, self._rtol, self._atol, self._maxiter, precond=preconditioner
                )
            finally:
                negate_field(rhs)
            if info != 0 or not math.isfinite(residual):
                raise ThermalSolveError(
                    f"{self._trial_support.capitalize()} thermal backward-Euler CG failed "
                    f"at t={t:.6g}, dt={dt:.6g} "
                    f"(info={info}, iterations={iterations}, residual={residual:.6g})"
                )
            norm_sq = integ.checked_increment_norm(trial)
            if norm_sq < 0.0 or not math.isfinite(norm_sq):
                reason = "Nonfinite"
                if getattr(integ, "require_positive_temperature", False) is True:
                    reason = "Invalid radiation temperature in"
                elif constraints is not None:
                    reason = "Invalid held-temperature"
                raise ThermalSolveError(
                    f"{reason} {self._trial_support} thermal trial at t={t:.6g}, dt={dt:.6g}"
                )
        except Exception:
            trial.fill(0.0)
            rhs.fill(0.0)
            raise

        integ.accept_temperature_increment()
        integ.interpolate_T_to_GP()
        return _implicit_result(residual_norm, math.sqrt(norm_sq), iterations)

    def _checked_residual_norm(self, rhs, t: float) -> float:
        integ = self._operator.integrator
        if not integ.residual_failure_flags:
            return float(np.linalg.norm(rhs.to_numpy()))
        integ.flag_nonfinite_rhs(rhs)
        try:
            return self._solver_set.thermal.norm2_checked(rhs, integ.residual_failure_flags)
        except InvalidResidual as exc:
            raise ThermalSolveError(
                f"Nonfinite {self._trial_support} thermal residual at t={t:.6g}"
            ) from exc

    def _implicit_solve(self, t: float, dt: float) -> SubSolveResult:
        sim = self._sim
        op = self._operator
        thermal_solver = self._solver_set.thermal
        constraints = self._get_constraints("temperature")

        if constraints is not None and hasattr(sim, "Temperature"):
            constraints.apply_state(sim.Temperature, sim)

        T_shape = sim.Temperature.to_numpy().shape if hasattr(sim, "Temperature") else ()

        if hasattr(op, "apply_bcs"):
            op.apply_bcs(t + dt, dt)

        # K (and C) at the current temperature, plus the Jacobi diagonal of C/dt + K.
        if hasattr(op, "update_operator"):
            op.update_operator(state=sim)

        # Pass sim.Temperature itself: the thermal adapter checks ``x is sim.Temperature``.
        rhs_field = getattr(sim, "Residual_T", None)
        r = (
            op.assemble_residual(
                x=sim.Temperature if hasattr(sim, "Temperature") else None,
                state=sim,
                out_r=rhs_field,
            )
            if hasattr(op, "assemble_residual")
            else np.zeros(T_shape)
        )

        if isinstance(r, np.ndarray):
            residual_norm = float(np.linalg.norm(r))
        elif rhs_field is not None and hasattr(rhs_field, "to_numpy"):
            residual_norm = float(np.linalg.norm(rhs_field.to_numpy()))
        else:
            residual_norm = 0.0

        if constraints is not None and rhs_field is not None:
            constraints.project_free(rhs_field, rhs_field)

        can_use_canonical = (
            thermal_solver is not None
            and hasattr(thermal_solver, "solve")
            and hasattr(thermal_solver, "set_operator")
            and rhs_field is not None
            and hasattr(sim, "dTemperature")
        )

        if can_use_canonical:
            assert thermal_solver is not None
            solver = thermal_solver
            if constraints is not None:

                def projected_matvec(out, v):
                    constraints.project_free(v, v)
                    if hasattr(op, "apply_A"):
                        op.apply_A(v, sim, out)
                    else:
                        _copy_field(out, v)
                    constraints.project_free(out, out)

                solver.set_operator(projected_matvec)
            else:
                solver.set_operator(
                    lambda out, v: (
                        op.apply_A(v, sim, out) if hasattr(op, "apply_A") else _copy_field(out, v)
                    )
                )
            sim.dTemperature.fill(0.0)
            # Residual_T holds +R; negate in place for A dT = -R, then restore.
            negate_field(rhs_field)
            try:
                outcome = self._invoke_linear_solve(
                    solver,
                    rhs_field,
                    sim.dTemperature,
                    preconditioner=self._implicit_preconditioner(),
                )
            finally:
                negate_field(rhs_field)
            raise_on_failed_linear_solve(outcome, "backward-Euler", t, dt)

            if constraints is not None:
                constraints.project_free(sim.dTemperature, sim.dTemperature)

            dT = sim.dTemperature.to_numpy()
        else:
            dT = np.zeros(T_shape)

        if hasattr(sim, "Temperature") and dT.size:
            T = sim.Temperature.to_numpy()
            T_new = T + dT.reshape(T.shape)
            sim.Temperature.from_numpy(T_new)
            if constraints is not None:
                constraints.apply_state(sim.Temperature, sim)

        field_change = float(np.linalg.norm(dT))

        return _implicit_result(residual_norm, field_change)

    def _implicit_preconditioner(self) -> Any | None:
        """The configured preconditioner; ``diagonal`` is the operator's Jacobi on diag(C/dt + K)."""
        return implicit_preconditioner(
            self._config.solver.thermal, self._preconditioner, self._operator
        )

    def _mcv_step(self, t: float, dt: float) -> SubSolveResult:
        """One Newmark step of the MCV damped-wave temperature equation.

        Solves ``A T_ddot = F - M_c T_dot_pred - K T_pred`` matrix-free for the
        acceleration, ``A = M_tau + gamma dt M_c + beta dt^2 K``, then corrects
        T and T_dot. CG uses a Jacobi preconditioner on diag(A) when
        ``sim.Thermal_mcv_diag`` exists.
        """
        sim = self._sim
        op = self._operator
        integ = getattr(op, "integrator", None)
        solver = self._solver_set.thermal
        cfg = self._config.solver.thermal
        beta, gamma = cfg.mcv_beta, cfg.mcv_gamma

        if integ is None or solver is None:
            raise RuntimeError(
                "implicit_mcv thermal step requires a thermal FE operator with an "
                "`integrator` handle and a thermal linear solver."
            )
        if cfg.include_dsource_dt:
            raise NotImplementedError(
                "solver.thermal.include_dsource_dt=True (τ·ds/dt source-rate term) "
                "is not implemented; it is only meaningful for monolithic "
                "coupling and stays off by default."
            )

        constraints = self._get_constraints("temperature")
        if constraints is not None:
            constraints.apply_state(sim.Temperature, sim)
            # Fixed-T nodes carry zero rate/acceleration; zero them before the predictor.
            constraints.project_free(sim.Temperature_dot, sim.Temperature_dot)
            constraints.project_free(sim.Temperature_ddot, sim.Temperature_ddot)

        # Constant properties: reassembly is idempotent.
        integ.assemble_capacity_matrix()
        integ.assemble_capacity_matrix_tau()
        integ.assemble_conductivity_matrix()

        integ.mcv_predict(dt, beta, gamma)

        # b = F_source + F_ext - K T_pred - M_c T_dot_pred; F_ext (e.g. Neumann flux)
        # must be added here, since the adapter's Fourier residual is not used.
        integ.assemble_thermal_source(sim.Residual_T)
        bc_ctx = getattr(op, "bc_context", None)
        if bc_ctx is not None and getattr(bc_ctx, "loads", None):
            bc_ctx.assemble_fext(sim, sim.Thermal_mcv_tmp, add=False)
            integ.mcv_axpy(sim.Residual_T, sim.Thermal_mcv_tmp, 1.0)
        integ.apply_K_thermal(sim.Temperature_pred, sim.Thermal_mcv_tmp)
        integ.mcv_axpy(sim.Residual_T, sim.Thermal_mcv_tmp, -1.0)
        integ.apply_M_thermal(sim.Temperature_dot_pred, sim.Thermal_mcv_tmp)
        integ.mcv_axpy(sim.Residual_T, sim.Thermal_mcv_tmp, -1.0)

        if constraints is not None:
            constraints.project_free(sim.Residual_T, sim.Residual_T)

        if constraints is not None:

            def mcv_matvec(out, v):
                constraints.project_free(v, v)
                integ.apply_effective_stiffness_mcv(v, out, dt, beta, gamma)
                constraints.project_free(out, out)

            solver.set_operator(mcv_matvec)
        else:
            solver.set_operator(
                lambda out, v: integ.apply_effective_stiffness_mcv(v, out, dt, beta, gamma)
            )

        # Jacobi on diag(A): unpreconditioned CG leaves residual noise in T_ddot
        # that accumulates over steps.
        precond = None
        if hasattr(sim, "Thermal_mcv_diag"):
            from tisolvers.linear import DiagonalPreconditioner, LayoutSpec

            integ.assemble_effective_diag_mcv(sim.Thermal_mcv_diag, dt, beta, gamma)
            precond = DiagonalPreconditioner(
                LayoutSpec(ndim=1, dims=(sim.Nnodes,), kind="scalar"),
                sim.Thermal_mcv_diag,
            )

        sim.Temperature_ddot.fill(0.0)
        outcome = self._invoke_linear_solve(
            solver, sim.Residual_T, sim.Temperature_ddot, preconditioner=precond
        )
        raise_on_failed_linear_solve(outcome, "Maxwell-Cattaneo (implicit_mcv)", t, dt)
        if constraints is not None:
            constraints.project_free(sim.Temperature_ddot, sim.Temperature_ddot)

        integ.mcv_correct(dt, beta, gamma)
        if constraints is not None:
            constraints.apply_state(sim.Temperature, sim)
            # mcv_correct updates T_dot/T_ddot everywhere; re-zero constrained nodes.
            constraints.project_free(sim.Temperature_dot, sim.Temperature_dot)
            constraints.project_free(sim.Temperature_ddot, sim.Temperature_ddot)

        field_change = float(np.linalg.norm(sim.Temperature_ddot.to_numpy()) * dt * dt)
        residual_norm = float(np.linalg.norm(sim.Residual_T.to_numpy()))
        return SubSolveResult(
            converged=True,
            iterations=getattr(solver, "iters", 1),
            residual_norm=residual_norm,
            field_change=field_change,
            metadata={"analysis_type": "thermal_implicit_mcv"},
        )

    def _explicit_integrator(self) -> Any:
        """The thermal integrator the explicit route drives; raises when it lacks a kernel."""
        integ = getattr(self._operator, "integrator", None)
        needed = (
            "assemble_capacity_matrix",
            "compute_lumped_capacity_inverse",
            "min_lumped_capacity",
            "assemble_conductivity_matrix",
            "compute_dt_cfl_thermal",
            "explicit_update",
        )
        missing = [name for name in needed if not hasattr(integ, name)]
        if missing:
            raise TypeError(
                "solver.thermal.type='explicit' needs a thermal operator whose integrator "
                f"provides {list(needed)}; {type(self._operator).__name__} "
                f"(integrator {type(integ).__name__}) lacks {missing}."
            )
        return integ

    def _initialize_explicit(self) -> float:
        """Assemble the lumped capacity and return ``cfl_factor * dt_crit`` [s] (device kernels).

        See lesson L20261106-p0ax.

        Raises:
            ValueError: a node has a non-positive lumped capacity (row-sum lumping of the
                serendipity HEX20 / TET10 capacity), which forward Euler cannot invert.
        """
        integ = self._explicit_integrator()
        integ.assemble_capacity_matrix()
        cap_min = integ.min_lumped_capacity()
        if not cap_min > 0.0:
            raise ValueError(
                "solver.thermal.type='explicit': the row-sum lumped heat capacity has a "
                f"non-positive node (min {cap_min:.3e} J/K); use a linear element (HEX8 / TET4) "
                "or an implicit thermal scheme."
            )
        integ.compute_lumped_capacity_inverse()
        integ.assemble_conductivity_matrix()
        dt_crit = integ.compute_dt_cfl_thermal()
        if self._checked_trial:
            integ.interpolate_T_to_GP()
        self._explicit_ready = True
        return self._cfl_factor * dt_crit

    def _explicit_step(self, t: float, dt: float) -> SubSolveResult:
        """Forward-Euler step ``T -= dt C_L^-1 R(T)``, ``R = K T - Q - f_ext``, on device."""
        if not self._explicit_ready:
            raise RuntimeError("ThermalSubSolver: explicit step before initialize().")
        sim = self._sim
        op = self._operator
        integ = op.integrator
        constraints = self._get_constraints("temperature")

        if hasattr(op, "apply_bcs"):
            op.apply_bcs(t + dt, dt)
        if constraints is not None:
            constraints.apply_state(sim.Temperature, sim)

        op.assemble_residual(x=sim.Temperature, state=sim, out_r=sim.Residual_T)
        if constraints is not None:
            constraints.project_free(sim.Residual_T, sim.Residual_T)

        dT_sq = integ.explicit_update(dt, sim.Residual_T)
        if self._checked_trial:
            if dT_sq < 0.0 or not math.isfinite(dT_sq):
                integ.trial_increment.fill(0.0)
                sim.Residual_T.fill(0.0)
                raise ThermalSolveError(
                    f"Nonfinite {self._trial_support} thermal trial at t={t:.6g} with dt={dt:.6g}"
                )
            integ.accept_temperature_increment()
            integ.interpolate_T_to_GP()
        if constraints is not None:
            constraints.apply_state(sim.Temperature, sim)

        return SubSolveResult(
            converged=True,
            iterations=1,
            residual_norm=0.0,
            field_change=float(dT_sq) ** 0.5,
            metadata={"analysis_type": "thermal_explicit"},
        )

    def _invoke_linear_solve(
        self, solver: Any, b: Any, x: Any, *, preconditioner: Any | None = None
    ) -> Any:
        """Call ``solver.solve(b, x, ...)``, dropping ``precond=`` / tolerances on ``TypeError``.

        Returns what the solver returned: ``(info, iterations, residual)`` for the tisolvers
        Krylov solvers, which :func:`raise_on_failed_linear_solve` checks.
        """
        if preconditioner is not None:
            if hasattr(preconditioner, "assemble"):
                preconditioner.assemble()
            try:
                return solver.solve(
                    b, x, self._rtol, self._atol, self._maxiter, precond=preconditioner
                )
            except TypeError:
                pass
        try:
            return solver.solve(b, x, self._rtol, self._atol, self._maxiter)
        except TypeError:
            return solver.solve(b, x)


def implicit_preconditioner(solver_cfg: Any, configured: Any | None, operator: Any) -> Any | None:
    """``configured`` if given; for ``diagonal`` the operator's Jacobi on diag(C/dt + K)."""
    if configured is not None:
        return configured
    if getattr(solver_cfg, "preconditioner", None) != "diagonal":
        return None
    get_diag = getattr(operator, "diagonal_preconditioner", None)
    return get_diag() if callable(get_diag) else None


def implicit_solve_kwargs(solver_cfg: Any, configured: Any | None, operator: Any) -> dict[str, Any]:
    """``solver.thermal`` ``rtol``, ``maxiter`` and preconditioner as keywords of a Krylov solve.

    Call after ``update_operator``: the preconditioner is refreshed here.
    """
    kwargs: dict[str, Any] = {
        name: getattr(solver_cfg, name) for name in ("rtol", "maxiter") if hasattr(solver_cfg, name)
    }
    precond = implicit_preconditioner(solver_cfg, configured, operator)
    if precond is not None:
        if hasattr(precond, "assemble"):
            precond.assemble()
        kwargs["precond"] = precond
    return kwargs


def linear_solve_failed(outcome: Any) -> bool:
    """Whether a linear solve outcome reports failure.

    The tisolvers Krylov solvers return ``(info, iterations, residual)`` with ``info == 0`` on
    convergence; a nonzero ``info`` (iteration cap, breakdown) or a nonfinite residual is a
    failure. Any other return value (a solver without that contract) is not judged: False.
    """
    if not isinstance(outcome, tuple) or len(outcome) < 3:
        return False
    info, _, residual = outcome[:3]
    if not isinstance(info, (int, np.integer)) or isinstance(info, bool):
        return False
    return info != 0 or not math.isfinite(float(residual))


def raise_on_failed_linear_solve(outcome: Any, scheme: str, t: float, dt: float) -> None:
    """Raise :class:`ThermalSolveError` when a linear solve failed (:func:`linear_solve_failed`).

    A failed solve leaves the temperature increment unconverged, and the step must not be
    accepted as if it were.
    """
    if not linear_solve_failed(outcome):
        return
    info, iterations, residual = outcome[:3]
    raise ThermalSolveError(
        f"Thermal {scheme} linear solve failed at t={t:.6g}, dt={dt:.6g} "
        f"(info={int(info)}, iterations={iterations}, residual={float(residual):.6g}); "
        "raise solver.thermal.maxiter or loosen solver.thermal.rtol."
    )


def _implicit_result(
    residual_norm: float, field_change: float, iterations: int = 1
) -> SubSolveResult:
    return SubSolveResult(
        converged=True,
        iterations=iterations,
        residual_norm=residual_norm,
        field_change=field_change,
        metadata={
            "history_rows": [
                {
                    "iter": 1,
                    "residual_norm": residual_norm,
                    "relative_residual": 1.0 if residual_norm > 0.0 else 0.0,
                    "field_change": field_change,
                    "status": "implicit",
                }
            ],
            "analysis_type": "thermal_implicit",
        },
    )


def _copy_field(dst: Any, src: Any) -> None:
    """Identity-operator fallback for operators without ``apply_A``."""
    if hasattr(dst, "from_numpy") and hasattr(src, "to_numpy"):
        dst.from_numpy(src.to_numpy())
    elif hasattr(dst, "copy_from"):
        dst.copy_from(src)
