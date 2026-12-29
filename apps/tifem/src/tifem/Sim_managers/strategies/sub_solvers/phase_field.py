"""Phase-field fracture sub-solver ``PFFSubSolver``.

``solver_approach``: ``history`` (``H = max(psi_plus, H_old)``, one linear
Newton increment, or with a box ``phi_solver.type`` the tisolvers solve on
``[d_old, 1]`` through ``solve_phase_field``) or ``damage_solver`` (the same constrained
FISTA/PDAS solve with ``d >= d_old``, through ``solve_phase_field``). ``phi >= phi_old`` is enforced after every solve. The
``FieldTriplet`` passed as ``fields`` selects the spall or shear field group.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.Sim_managers.strategies._pf_helper import (
    SPALL,
    FieldTriplet,
    _linear_history_pf_solve,
    solve_phase_field,
    update_history,
)
from tifem.Sim_managers.strategies._prescribed_phase import prescribed_phase_of
from tifem.Sim_managers.strategies.sub_solvers._result import SubSolveResult
from tifem.Sim_managers.strategies.sub_solvers.thermal import linear_solve_failed

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.solver_factory import SolverSet

logger = logging.getLogger(__name__)


class PFFSubSolver:
    """Advance one phase field (spall or shear triplet) by one stagger solve."""

    def __init__(
        self,
        operator: Any,
        solver_set: SolverSet,
        config: SimConfig,
        sim: Any,
        *,
        fields: FieldTriplet = SPALL,
        uses_history: bool | None = None,
    ) -> None:
        self._operator = operator
        self._solver_set = solver_set
        self._config = config
        self._sim = sim
        self._fields = fields

        damage_config = config.physics.damage
        self._solver_approach = "history"
        if damage_config is not None:
            self._solver_approach = damage_config.solver_approach

        # Mirrors the operator factory's allocation gate: History exists iff
        # solver_approach == "history" or initial_damage is set (never without a
        # damage config). ``uses_history`` overrides it.
        if uses_history is None:
            if damage_config is not None:
                self._uses_history = (
                    self._solver_approach == "history"
                    or getattr(damage_config, "initial_damage", None) is not None
                )
            else:
                self._uses_history = False
        else:
            self._uses_history = uses_history

        damage_solver_config = config.solver.damage
        if damage_solver_config is not None:
            self._stagger_tol = damage_solver_config.stagger_tol
            self._max_stagger = damage_solver_config.max_stagger
        else:
            self._stagger_tol = 1e-6
            self._max_stagger = 10

    @property
    def solver_approach(self) -> str:
        return self._solver_approach

    @property
    def fields(self) -> FieldTriplet:
        """Phase-field triplet bound at construction."""
        return self._fields

    @property
    def uses_history(self) -> bool:
        """Whether the bound ``History*`` field is read and written."""
        return self._uses_history

    def step(self, t: float, dt: float) -> SubSolveResult:
        """Update history, solve the phase field, enforce irreversibility.

        If any part fails, the live phase field and history go back to their values on entry
        before the error propagates, so the owner of the step decides from an unchanged state.
        """
        phi_entry = self._copy_of(self._fields.phi)
        history_entry = self._copy_of(self._fields.history) if self._uses_history else None
        try:
            self._update_history()

            if self._solver_approach == "history":
                result = self._history_linear_step(t, dt)
            elif self._solver_approach == "damage_solver":
                result = self._damage_solver_step(t, dt)
            else:
                raise ValueError(f"Unknown solver_approach: {self._solver_approach}")

            self._enforce_irreversibility()
        except BaseException:
            self._restore(self._fields.phi, phi_entry)
            self._restore(self._fields.history, history_entry)
            raise

        return result

    def _copy_of(self, name: str) -> np.ndarray | None:
        field = getattr(self._sim, name, None)
        return None if field is None else np.array(field.to_numpy(), copy=True)

    def _restore(self, name: str, data: np.ndarray | None) -> None:
        if data is not None:
            getattr(self._sim, name).from_numpy(data)

    def _update_history(self) -> None:
        """Set ``H = max(H0, drive)`` on the bound history field on device (no-op if unused)."""
        if not self._uses_history:
            return
        # The operator's integrator was bound to this triplet's history field by the factory.
        update_history(self._sim, self._operator, self._fields)

    def _history_linear_step(self, t: float, dt: float) -> SubSolveResult:
        """History approach: one linear Newton increment ``K_phi dPhi = -R``.

        A box damage solver (``set_rhs``; ``phi_solver.type`` fista / pdas / hybrid) takes the
        constrained path of ``solve_phase_field`` instead: the same increment as a box QP on
        ``[phi0, 1]``, with the history drive. ``converged`` is False when the linear solve
        reported failure; its increment is applied, and the caller decides what the step does.
        """
        sim = self._sim
        op = self._operator
        damage_solver = self._solver_set.damage
        if damage_solver is not None and hasattr(damage_solver, "set_rhs"):
            report: dict[str, Any] = {}
            change, residual_norm = solve_phase_field(
                sim,
                damage_solver,
                op,
                logger=logger,
                return_phi_change=True,
                return_residual=True,
                fields=self._fields,
                solve_kwargs=getattr(self._solver_set, "damage_solve_kwargs", None),
                report=report,
            )
            return SubSolveResult(
                converged=True,
                iterations=int(report.get("box_iterations", 0)),
                residual_norm=float(residual_norm),
                field_change=float(change),
            )
        phi_field = getattr(sim, self._fields.phi, None)
        dphi_field = getattr(sim, self._fields.dphi, None)
        rhs_field = getattr(sim, self._fields.force, None)

        phi_old = phi_field.to_numpy().copy() if phi_field is not None else np.zeros(0)

        # Hold the prescribed dofs before assembling, as solve_phase_field does.
        phi0_field = getattr(sim, self._fields.phi0, None)
        prescribed = prescribed_phase_of(op)
        if prescribed is not None and phi_field is not None and phi0_field is not None:
            prescribed.refresh(phi0_field)
            prescribed.hold(phi_field)

        r = (
            op.assemble_residual(
                phi_field,
                sim,
                rhs_field,
            )
            if hasattr(op, "assemble_residual")
            else np.zeros_like(phi_old)
        )

        if isinstance(r, np.ndarray):
            residual_norm = float(np.linalg.norm(r))
        elif rhs_field is not None and hasattr(rhs_field, "to_numpy"):
            residual_norm = float(np.linalg.norm(rhs_field.to_numpy()))
        else:
            residual_norm = 0.0

        can_use_canonical = (
            damage_solver is not None
            and hasattr(damage_solver, "solve")
            and hasattr(damage_solver, "set_operator")
            and rhs_field is not None
            and dphi_field is not None
        )

        outcome: Any = None
        if can_use_canonical:
            assert damage_solver is not None
            assert rhs_field is not None
            if not hasattr(rhs_field, "from_numpy"):
                raise RuntimeError(
                    f"history phase-field solve requires '{self._fields.force}' "
                    "to support to_numpy()/from_numpy() for temporary RHS negation"
                )

            def apply_operator(out: Any, v: Any) -> None:
                if hasattr(op, "apply_A"):
                    op.apply_A(v, sim, out)
                else:
                    _copy_field(out, v)

            outcome = _linear_history_pf_solve(
                sim,
                damage_solver,
                apply_operator,
                solve_kwargs=self._linear_solve_kwargs(),
                fields=self._fields,
                prescribed=prescribed,
            )

        if phi_field is not None:
            phi_new = phi_field.to_numpy()
            field_change = (
                float(np.linalg.norm(phi_new - phi_old)) if phi_old.size == phi_new.size else 0.0
            )
        else:
            field_change = 0.0

        return SubSolveResult(
            converged=not linear_solve_failed(outcome),
            iterations=1,
            residual_norm=residual_norm,
            field_change=field_change,
        )

    def _damage_solver_step(self, t: float, dt: float) -> SubSolveResult:
        """Constrained approach: the box solve on ``[phi0, 1]`` of ``solve_phase_field``.

        Requires the ``ConstrainedDamageBase`` API (``set_operator`` / ``set_rhs`` /
        ``solve(d, d_old)``). The solver's load is the constrained-Newton load
        ``b = A Phi - R(Phi)``, exact for any start field of an affine model. ``field_change``
        is the L2 norm of the phase-field change.
        """
        sim = self._sim
        damage_solver = self._solver_set.damage

        if damage_solver is None:
            raise RuntimeError(
                "damage_solver approach requires a damage solver in SolverSet. "
                "Check solver.damage config."
            )
        if not (hasattr(damage_solver, "set_rhs") and hasattr(damage_solver, "solve")):
            raise RuntimeError(
                "damage_solver approach requires a box damage solver (set_operator / set_rhs / "
                f"solve); got {type(damage_solver).__name__}."
            )

        report: dict[str, Any] = {}
        try:
            change, residual_norm = solve_phase_field(
                sim,
                damage_solver,
                self._operator,
                logger=logger,
                return_phi_change=True,
                return_residual=True,
                fields=self._fields,
                solve_kwargs=getattr(self._solver_set, "damage_solve_kwargs", None),
                change_norm="l2",
                report=report,
            )
        except ZeroDivisionError:
            logger.debug("PF solve skipped: damage solver spectral radius ~ 0")
            change, residual_norm = 0.0, 0.0

        result = report.get("box_result")
        converged = bool(result.get("converged", True)) if isinstance(result, dict) else True
        return SubSolveResult(
            converged=converged,
            iterations=int(report.get("box_iterations", 0)),
            residual_norm=float(residual_norm),
            field_change=float(change),
        )

    def _linear_solve_kwargs(self) -> dict[str, Any] | None:
        """``phi_solver`` rtol/maxiter (atol 1e-12) for the history CG, or ``None`` without a damage config."""
        damage_cfg = self._config.solver.damage
        if damage_cfg is None:
            return None
        # DamageSolverConfig has no rtol/maxiter of its own. see lesson L20261106-z9aq
        phi_cfg = damage_cfg.phi_solver
        return {"rtol": float(phi_cfg.rtol), "atol": 1e-12, "maxiter": int(phi_cfg.maxiter)}

    def _enforce_irreversibility(self) -> None:
        """Enforce ``phi >= phi0`` on the bound triplet."""
        sim = self._sim
        phi_field = getattr(sim, self._fields.phi, None)
        phi0_field = getattr(sim, self._fields.phi0, None)
        if phi_field is None or phi0_field is None:
            return

        phi = phi_field.to_numpy()
        phi_old = phi0_field.to_numpy()
        phi_enforced = np.maximum(phi, phi_old)
        phi_field.from_numpy(phi_enforced)


def _copy_field(dst: Any, src: Any) -> None:
    """Identity-operator fallback for operators without ``apply_A``."""
    if hasattr(dst, "from_numpy") and hasattr(src, "to_numpy"):
        dst.from_numpy(src.to_numpy())
    elif hasattr(dst, "copy_from"):
        dst.copy_from(src)
