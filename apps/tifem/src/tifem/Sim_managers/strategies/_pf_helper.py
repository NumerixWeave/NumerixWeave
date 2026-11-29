"""Shared phase-field (PF) sub-solve used by the PF-capable strategies.

``solve_phase_field`` dispatches on the damage-solver API (constrained FISTA /
PDAS / hybrid vs. linear history); ``FieldTriplet`` with ``SPALL`` / ``SHEAR``
names the ``sim`` fields to drive. See lesson L039.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from tifem.Sim_managers.strategies._prescribed_phase import prescribed_phase_of

_LOG = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable

    from tifem.fe_operators import FEOperatorBase


class FieldTriplet(NamedTuple):
    """Names of the ``sim`` attributes holding one phase field's state.

    ``phi0`` is the irreversibility baseline, ``dphi`` doubles as solver
    scratch, ``force`` is the PF residual ``R``; ``history`` is optional
    (resolved with ``getattr(..., None)``).
    """

    phi: str
    phi0: str
    dphi: str
    force: str
    history: str


SPALL = FieldTriplet("Phi", "Phi0", "dPhi", "Force_phi", "History")
"""Spall (volumetric/tensile) phase-field triplet; the default ``fields=`` of both helpers."""

SHEAR = FieldTriplet("Phi_shear", "Phi0_shear", "dPhi_shear", "Force_phi_shear", "History_shear")
"""Shear (deviatoric) phase-field triplet; coupled-mode callers pass ``fields=SHEAR`` explicitly."""


def update_history(sim: Any, pf_op: Any, fields: FieldTriplet = SPALL) -> None:
    """History route: ``H = max(H0, drive)`` for one driver, on device.

    ``H0`` is the committed history of the last accepted step (``History0`` /
    ``History0_shear``), so repeated passes of one step overwrite each other and only the last
    one is committed. ``pf_op`` is the driver's phase-field operator (``phase_field`` or ``phase_field_shear``),
    whose integrator is bound to ``fields.history``. A route that asks for history but lacks the
    operator or the field raises instead of leaving ``H`` at its initial value.
    """
    if pf_op is None:
        raise RuntimeError(
            f"PF history update for '{fields.history}': no phase-field operator for this driver."
        )
    if getattr(sim, fields.history, None) is None:
        raise RuntimeError(
            f"PF history update: sim has no '{fields.history}' field; the history route needs "
            "it (field registry: solver_approach='history' or initial_damage)."
        )
    pf_op.update_history()


def _linear_history_pf_solve(
    sim: Any,
    solver: Any,
    apply_operator: Callable[[Any, Any], None],
    *,
    solve_kwargs: dict[str, Any] | None = None,
    fields: FieldTriplet = SPALL,
    preconditioner: Any | None = None,
    require_converged: bool = False,
    prescribed: Any | None = None,
) -> None:
    """One linear *history* PF Newton increment: ``K_phi dPhi = -R``, ``Phi += dPhi``.

    For a ``LinearSolverBase`` damage solver (``set_operator`` + ``solve(b, x)``,
    no ``set_rhs``). The caller has assembled the operator and left ``R`` in the
    force field, which is restored on exit. Strict solves propagate solver
    exceptions so the trial can be rolled back without applying a second solve.
    ``prescribed`` (a ``PrescribedPhase``) holds its dofs at ``max(phi_bar, Phi0)`` by
    elimination: the increment there is the held value minus ``Phi``.
    """
    phi_field = getattr(sim, fields.phi)
    dphi_field = getattr(sim, fields.dphi)
    force_field = getattr(sim, fields.force)

    solve_operator = apply_operator
    if prescribed is not None:
        prescribed.refresh(getattr(sim, fields.phi0))
        solve_operator = prescribed.constrain_operator(apply_operator)
    solver.set_operator(solve_operator)
    dphi_field.fill(0.0)
    # K dPhi = -R: negate R into the RHS, restore it after the solve.
    r_np = force_field.to_numpy()
    force_field.from_numpy(-r_np)
    if prescribed is not None:
        prescribed.constrain_rhs(apply_operator, force_field, shift=phi_field)
    try:
        if require_converged:
            kwargs = dict(solve_kwargs or {})
            if preconditioner is not None:
                preconditioner.assemble()
                kwargs["precond"] = preconditioner
            result = solver.solve(force_field, dphi_field, **kwargs)
        elif preconditioner is not None:
            if hasattr(preconditioner, "assemble"):
                preconditioner.assemble()
            kwargs = dict(solve_kwargs or {})
            kwargs["precond"] = preconditioner
            try:
                result = solver.solve(force_field, dphi_field, **kwargs)
            except TypeError:
                if solve_kwargs:
                    try:
                        result = solver.solve(force_field, dphi_field, **solve_kwargs)
                    except TypeError:
                        result = solver.solve(force_field, dphi_field)
                else:
                    result = solver.solve(force_field, dphi_field)
        elif solve_kwargs:
            try:
                result = solver.solve(force_field, dphi_field, **solve_kwargs)
            except TypeError:
                result = solver.solve(force_field, dphi_field)
        else:
            result = solver.solve(force_field, dphi_field)
    finally:
        force_field.from_numpy(r_np)
    if require_converged:
        info, iterations, residual = result
        if info != 0 or not math.isfinite(residual):
            raise PhaseFieldSolveError(
                f"{fields.phi} history CG did not converge "
                f"(info={info}, iterations={iterations}, residual={residual:.3e})"
            )
    # Device-side Phi += dPhi; the host fallback is for numpy-backed test stubs.
    if hasattr(solver, "axpy"):
        solver.axpy(phi_field, 1.0, dphi_field)
    else:
        phi_field.from_numpy(phi_field.to_numpy() + dphi_field.to_numpy())


def damage_solve_kwargs_of(solvers: Any) -> dict[str, Any] | None:
    """``SolverSet.damage_solve_kwargs`` when it is a dict (``None`` for stubs and mocks)."""
    kwargs = getattr(solvers, "damage_solve_kwargs", None)
    return kwargs if isinstance(kwargs, dict) else None


class PhaseFieldSolveError(RuntimeError):
    """A phase-field trial did not return a usable increment."""


def box_solve_converged(result: Any) -> bool:
    """Whether a tisolvers damage-solver result dict reports convergence.

    FISTA / PDAS-CG / hybrid set ``converged``; PDAS-VI sets ``status``. A result that says
    neither (a test stub, ``None``) counts as converged.
    """
    if not isinstance(result, dict):
        return True
    if "converged" in result:
        return bool(result["converged"])
    if "status" in result:
        return result["status"] == "converged"
    return True


#: Keyword names of the iteration budget per solver, doubled on the retry.
_BUDGET_KEYS = ("max_iter", "max_cg_iter", "inner_maxiter", "cg_max_iter", "maxiter")


def _retry_kwargs(damage_solver: Any, phi_field: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keywords of the one retry: twice the iteration budget, and a fresh FISTA step size.

    On demo 12 the box solves that fail stop at the iteration budget with a residual just
    above the 1e-6 floor and a sound step (budget exhaustion), so the retry doubles the budget.
    FISTA also gets ``1/L`` from a 50-iteration power estimate (10 in the first attempt) on the
    restored start iterate: a collapsed or under-estimated ``L`` (lesson L20261106-y014)
    would otherwise fail the retry the same way.
    """
    retry = dict(kwargs)
    for key in _BUDGET_KEYS:
        if key in retry:
            retry[key] = 2 * int(retry[key])
    if type(damage_solver).__name__ == "FISTASolver":
        retry.setdefault("max_iter", 200)
        retry["lipschitz"] = float(
            damage_solver.estimate_lipschitz(phi_field, num_iter=50, safety_factor=1.1)
        )
    return retry


def _describe(result: Any) -> str:
    if not isinstance(result, dict):
        return repr(result)
    keys = ("iterations", "pdas_iters", "residual_norm", "pg_norm", "stop_reason", "lipschitz")
    parts = []
    for key in keys:
        if key in result:
            value = result[key]
            parts.append(f"{key}={value:.3e}" if isinstance(value, float) else f"{key}={value}")
    if "lipschitz_clamped" in result:
        parts.append(f"lipschitz_clamped={result['lipschitz_clamped']}")
    return ", ".join(parts)


def run_box_solve(
    damage_solver: Any,
    phi_field: Any,
    phi0_field: Any,
    solve_kwargs: dict[str, Any] | None,
    *,
    label: str = "Phi",
    logger: logging.Logger | None = None,
    start: np.ndarray | None = None,
) -> Any:
    """Box solve on ``[phi0, 1]`` with one retry; raise ``PhaseFieldSolveError`` if both fail.

    An unconverged box solve is not a usable iterate (a collapsed Lipschitz estimate drives
    every free dof to the upper bound; see lesson L20261106-y014), so it is never passed on.
    The retry restarts from ``start`` (the iterate the first attempt began from; taken here
    when not given) with the keywords of ``_retry_kwargs``.
    """
    log = logger or _LOG
    kwargs = dict(solve_kwargs or {})
    if start is None and hasattr(phi_field, "to_numpy"):
        start = phi_field.to_numpy().copy()
    result = damage_solver.solve(phi_field, phi0_field, verbose=0, **kwargs)
    if isinstance(result, dict) and result.get("lipschitz_clamped", False):
        log.debug("FISTA Lipschitz clamped to floor — zero-operator PF state")
    if box_solve_converged(result):
        return result
    first = _describe(result)
    if start is not None:
        phi_field.from_numpy(start)
    retry = _retry_kwargs(damage_solver, phi_field, kwargs)
    log.warning(
        "%s box solve did not converge (%s); retrying from the start iterate with %s",
        label,
        first,
        ", ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}" for k, v in retry.items()),
    )
    result = damage_solver.solve(phi_field, phi0_field, verbose=0, **retry)
    if box_solve_converged(result):
        return result
    raise PhaseFieldSolveError(
        f"{label} box solve did not converge on its retry either (first: {first}; retry: "
        f"{_describe(result)}). Raise solver.damage.phi_solver.maxiter, loosen its rtol, or "
        "check the PF operator (a damaged region with no live element?)."
    )


def solve_phase_field(
    sim: Any,
    damage_solver: Any,
    pf_op: FEOperatorBase,
    *,
    logger: logging.Logger | None = None,
    return_phi_change: bool = False,
    seed: bool = True,
    return_residual: bool = False,
    fields: FieldTriplet = SPALL,
    preconditioner: Any | None = None,
    solve_kwargs: dict[str, Any] | None = None,
    require_converged_history: bool = False,
) -> float | tuple[float, float]:
    """Run the phase-field solve for one stagger iteration.

    ``damage_solver`` with ``set_rhs`` takes the constrained path (``d >= d_old``
    box constraint); without it, the linear history path; ``None`` is a no-op.
    ``seed`` fills an all-zero Phi with 1e-10 to start FISTA's power iteration.
    ``solve_kwargs`` (``SolverSet.damage_solve_kwargs``: ``phi_solver.rtol`` / ``maxiter`` in
    the solver's keywords) go to the solve; the box solve runs through ``run_box_solve``
    (one retry, then ``PhaseFieldSolveError``). see lesson L20261106-z9aq

    Returns:
        ``max|Phi_new - Phi_old|`` if ``return_phi_change`` else ``0.0``; with
        ``return_residual``, the tuple ``(phi_change, ||R||)`` where ``R`` is the
        residual assembled before the solve.
    """
    # ``getattr(..., None)`` treats a missing field and a gated-off (None) field alike.
    phi_field = getattr(sim, fields.phi, None) if sim is not None else None
    phi0_field = getattr(sim, fields.phi0, None) if sim is not None else None
    dphi_field = getattr(sim, fields.dphi, None) if sim is not None else None
    force_field = getattr(sim, fields.force, None) if sim is not None else None

    has_phi = phi_field is not None
    has_phi0 = phi0_field is not None
    has_dphi = dphi_field is not None
    has_force = force_field is not None

    # The start iterate doubles as the restart point of a failed box solve.
    phi_old = None
    if has_phi and (return_phi_change or hasattr(damage_solver, "set_rhs")):
        phi_old = phi_field.to_numpy().copy()

    # Zero dPhi before assembly on every path: PF_R/PF_K assemble at Phi + dPhi.
    if has_dphi:
        dphi_field.fill(0.0)

    pf_op.update_operator(state=None)
    pf_op.assemble_residual(x=None, state=None, out_r=None)

    residual_norm_snapshot = 0.0
    if return_residual and has_force:
        residual_norm_snapshot = float(np.linalg.norm(force_field.to_numpy()))

    if damage_solver is not None and sim is not None and has_phi and has_phi0 and has_force:
        if hasattr(damage_solver, "set_rhs"):
            # Constrained path: minimize 0.5 d^T A d - b^T d s.t. d >= d_old.
            # -R(Phi) equals b only at Phi == 0, so use the constrained-Newton load
            # b = A*Phi - R(Phi) (exact for affine models). dPhi is scratch for it;
            # Force_phi keeps R(Phi) for the residual snapshot.
            if not has_dphi:
                raise AttributeError(
                    f"constrained damage_solver path requires a "
                    f"'{fields.dphi}' scratch field on sim to assemble the "
                    "constrained-Newton load b = A*Phi - R(Phi) (issue "
                    "#322); none was found."
                )

            def apply(y: Any, x: Any) -> None:
                pf_op.apply_A(x, None, y)

            prescribed = prescribed_phase_of(pf_op)
            if prescribed is not None:
                prescribed.refresh(phi0_field)
                damage_solver.set_operator(prescribed.constrain_operator(apply))
            else:
                damage_solver.set_operator(apply)
            # dPhi = A*Phi, then dPhi -= R(Phi).
            pf_op.apply_A(phi_field, None, dphi_field)
            if hasattr(damage_solver, "axpy"):
                damage_solver.axpy(dphi_field, -1.0, force_field)
            else:
                a_phi_np = dphi_field.to_numpy()
                dphi_field.from_numpy(a_phi_np - force_field.to_numpy())
            if prescribed is not None:
                prescribed.constrain_rhs(apply, dphi_field)

            damage_solver.set_rhs(dphi_field)
            # Seed an all-zero Phi so FISTA's power iteration does not start from 0
            # (speed only; the L_FLOOR clamp keeps the zero case safe).
            if seed:
                phi_np = phi_field.to_numpy()
                if float(np.max(np.abs(phi_np))) < 1e-14:
                    phi_field.fill(1e-10)
            run_box_solve(
                damage_solver,
                phi_field,
                phi0_field,
                solve_kwargs,
                label=fields.phi,
                logger=logger,
                start=phi_old,
            )
        elif has_dphi:
            # Linear history path: K_phi dPhi = -R, Phi += dPhi; the caller
            # enforces Phi >= Phi0 afterwards.
            _linear_history_pf_solve(
                sim,
                damage_solver,
                lambda y, x: pf_op.apply_A(x, None, y),
                solve_kwargs=solve_kwargs or None,
                fields=fields,
                preconditioner=preconditioner,
                require_converged=require_converged_history,
                prescribed=prescribed_phase_of(pf_op),
            )

    phi_change = 0.0
    if return_phi_change and phi_old is not None and has_phi:
        phi_new = phi_field.to_numpy()
        delta = np.abs(phi_new - phi_old)
        if require_converged_history:
            delta[phi_new > 1.0] = np.inf
        phi_change = float(np.max(delta))
        if require_converged_history and not math.isfinite(phi_change):
            raise PhaseFieldSolveError(f"{fields.phi} history CG produced an invalid phase field")

    if return_residual:
        return phi_change, residual_norm_snapshot

    return phi_change
