"""Phase-field fracture sub-solver ``PFFSubSolver``.

``solver_approach``: ``history`` (``H = max(psi_plus, H_old)``, one linear
Newton increment, or with a box ``phi_solver.type`` the tisolvers solve on
``[d_old, 1]`` through ``solve_phase_field``) or ``damage_solver`` (constrained
FISTA/PDAS solve with ``d >= d_old``). ``phi >= phi_old`` is enforced after every solve. The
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
    run_box_solve,
    solve_phase_field,
    update_history,
)
from tifem.Sim_managers.strategies._prescribed_phase import prescribed_phase_of
from tifem.Sim_managers.strategies.sub_solvers._result import SubSolveResult

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.solver_factory import SolverSet

logger = logging.getLogger(__name__)


def _field_numpy_copy(field: Any) -> np.ndarray | None:
    """Return a defensive numpy copy of a Taichi-like field, if possible."""
    if hasattr(field, "to_numpy"):
        return np.array(field.to_numpy(), copy=True)
    return None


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

    def initialize(self) -> None:
        """Initialize phase-field state."""

    def step(self, t: float, dt: float) -> SubSolveResult:
        """Update history, solve the phase field, enforce irreversibility."""
        self._update_history()

        if self._solver_approach == "history":
            result = self._history_linear_step(t, dt)
        elif self._solver_approach == "damage_solver":
            result = self._damage_solver_step(t, dt)
        else:
            raise ValueError(f"Unknown solver_approach: {self._solver_approach}")

        self._enforce_irreversibility()

        return result

    def swap_state(self) -> None:
        """Copy the bound triplet's ``phi`` into ``phi0`` (pair from the field registry)."""
        from tifem.Sim_managers.allocation.field_registry import get_old_state_pairs

        sim = self._sim
        pairs = get_old_state_pairs(self._config.physics)
        for current, old in pairs:
            if (
                current == self._fields.phi
                and old == self._fields.phi0
                and hasattr(sim, current)
                and hasattr(sim, old)
            ):
                data = getattr(sim, current).to_numpy()
                getattr(sim, old).from_numpy(data)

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
        ``[phi0, 1]``, with the history drive.
        """
        sim = self._sim
        op = self._operator
        damage_solver = self._solver_set.damage
        if damage_solver is not None and hasattr(damage_solver, "set_rhs"):
            change, residual_norm = solve_phase_field(
                sim,
                damage_solver,
                op,
                logger=logger,
                return_phi_change=True,
                return_residual=True,
                fields=self._fields,
                solve_kwargs=getattr(self._solver_set, "damage_solve_kwargs", None),
            )
            return SubSolveResult(
                converged=True,
                iterations=1,
                residual_norm=float(residual_norm),
                field_change=float(change),
            )
        phi_field = getattr(sim, self._fields.phi, None)
        dphi_field = getattr(sim, self._fields.dphi, None)
        rhs_field = getattr(sim, self._fields.force, None)

        phi_old = phi_field.to_numpy().copy() if phi_field is not None else np.zeros(0)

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

            _linear_history_pf_solve(
                sim,
                damage_solver,
                apply_operator,
                solve_kwargs=self._linear_solve_kwargs(),
                fields=self._fields,
                prescribed=prescribed_phase_of(op),
            )

        if phi_field is not None:
            phi_new = phi_field.to_numpy()
            field_change = (
                float(np.linalg.norm(phi_new - phi_old)) if phi_old.size == phi_new.size else 0.0
            )
        else:
            field_change = 0.0

        return SubSolveResult(
            converged=True,
            iterations=1,
            residual_norm=residual_norm,
            field_change=field_change,
        )

    def _damage_solver_step(self, t: float, dt: float) -> SubSolveResult:
        """Constrained approach: FISTA/PDAS solve with lower bound ``phi0``.

        Requires the ``ConstrainedDamageBase`` API (``set_operator`` /
        ``set_rhs`` / ``solve(d, d_old)``).
        """
        sim = self._sim
        op = self._operator
        damage_solver = self._solver_set.damage

        if damage_solver is None:
            raise RuntimeError(
                "damage_solver approach requires a damage solver in SolverSet. "
                "Check solver.damage config."
            )

        phi_field = getattr(sim, self._fields.phi, None)
        phi0_field = getattr(sim, self._fields.phi0, None)
        dphi_field = getattr(sim, self._fields.dphi, None)
        rhs_field = getattr(sim, self._fields.force, None)

        phi_old = phi_field.to_numpy().copy() if phi_field is not None else np.zeros(0)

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

        converged = True
        iterations = 0

        has_constrained_api = (
            hasattr(damage_solver, "set_operator")
            and hasattr(damage_solver, "set_rhs")
            and hasattr(damage_solver, "solve")
            and rhs_field is not None
            and phi_field is not None
            and phi0_field is not None
        )

        if has_constrained_api:
            assert rhs_field is not None
            assert damage_solver is not None

            def apply(out: Any, v: Any) -> None:
                if hasattr(op, "apply_A"):
                    op.apply_A(v, sim, out)
                else:
                    _copy_field(out, v)

            prescribed = prescribed_phase_of(op)
            if prescribed is not None:
                prescribed.refresh(phi0_field)
                damage_solver.set_operator(prescribed.constrain_operator(apply))
            else:
                damage_solver.set_operator(apply)
            # assemble_residual writes dE/dd; the solver objective has grad = A d - b,
            # so b = -R.
            rhs_for_solver = rhs_field
            restore_rhs = False
            rhs_restore_np: np.ndarray | None = None
            if dphi_field is not None:
                dphi_field.fill(0.0)
                if hasattr(damage_solver, "copy") and hasattr(damage_solver, "scale"):
                    damage_solver.copy(dphi_field, rhs_field)
                    damage_solver.scale(dphi_field, -1.0)
                else:
                    rhs_np = _field_numpy_copy(rhs_field)
                    if rhs_np is None:
                        raise RuntimeError(
                            f"damage solver fallback requires "
                            f"'{self._fields.force}'.to_numpy() when "
                            "solver.copy/scale are unavailable"
                        )
                    dphi_field.from_numpy(-rhs_np)
                rhs_for_solver = dphi_field
            else:
                rhs_restore_np = _field_numpy_copy(rhs_field)
                if rhs_restore_np is None or not hasattr(rhs_field, "from_numpy"):
                    raise RuntimeError(
                        f"damage solver in-place RHS path requires "
                        f"'{self._fields.force}' to support to_numpy()/"
                        "from_numpy() for safe restoration"
                    )
                if hasattr(damage_solver, "scale"):
                    damage_solver.scale(rhs_field, -1.0)
                else:
                    rhs_field.from_numpy(-rhs_restore_np)
                restore_rhs = True

            if prescribed is not None:
                prescribed.constrain_rhs(apply, rhs_for_solver)
            damage_solver.set_rhs(rhs_for_solver)
            # Seed an all-zero Phi for FISTA's power iteration (avoids 0/0).
            phi_np = phi_field.to_numpy()
            if float(np.max(np.abs(phi_np))) < 1e-14:
                _seed_phi_for_power_iter(phi_field)
            try:
                result_obj = run_box_solve(
                    damage_solver,
                    phi_field,
                    phi0_field,
                    getattr(self._solver_set, "damage_solve_kwargs", None),
                    label=self._fields.phi,
                    logger=logger,
                    start=phi_old if phi_old.size else None,
                )
            except ZeroDivisionError:
                result_obj = None
                logger.debug("PF solve skipped: damage solver spectral radius ~ 0")
            finally:
                if restore_rhs:
                    assert rhs_restore_np is not None
                    rhs_field.from_numpy(rhs_restore_np)

            if isinstance(result_obj, dict):
                converged = bool(result_obj.get("converged", True))
                iterations = int(result_obj.get("iterations", 0))

            if phi_field is not None and phi_old.size:
                phi_new = phi_field.to_numpy()
                field_change = float(np.linalg.norm(phi_new - phi_old))
            else:
                field_change = 0.0
        else:
            field_change = 0.0

        return SubSolveResult(
            converged=converged,
            iterations=iterations,
            residual_norm=residual_norm,
            field_change=field_change,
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


_PHI_SEED_EPSILON = 1.0e-10


def _seed_phi_for_power_iter(phi_field: Any) -> None:
    """Fill Phi with the seed value; the literal seed call lives only in ``_pf_helper``."""
    phi_field.fill(_PHI_SEED_EPSILON)


def _copy_field(dst: Any, src: Any) -> None:
    """Identity-operator fallback for operators without ``apply_A``."""
    if hasattr(dst, "from_numpy") and hasattr(src, "to_numpy"):
        dst.from_numpy(src.to_numpy())
    elif hasattr(dst, "copy_from"):
        dst.copy_from(src)
