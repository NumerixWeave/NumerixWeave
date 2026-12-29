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
) -> Any:
    """One linear *history* PF Newton increment: ``K_phi dPhi = -R``, ``Phi += dPhi``, then the bounds.

    For a ``LinearSolverBase`` damage solver (``set_operator`` + ``solve(b, x)``,
    no ``set_rhs``). The caller has assembled the operator and left ``R`` in the
    force field, which is restored on exit. Strict solves propagate solver
    exceptions so the trial can be rolled back without applying a second solve.
    ``prescribed`` (a ``PrescribedPhase``) holds its dofs at ``max(phi_bar, Phi0)`` by
    elimination: the increment there is the held value minus ``Phi``.

    The CG increment is unconstrained, so ``Phi`` is clamped to ``[Phi0, 1]`` afterwards
    (``Phi <= 1`` alone when the sim has no ``Phi0`` field). The field left in ``Phi`` is the
    enforced one, and a change measured on it is the change the stagger actually makes: the
    part of an increment that the bounds undo does not count. A strict solve
    (``require_converged``) rejects a non-finite field or one above 1 with
    ``PhaseFieldSolveError`` before clamping, so the step is cut back instead.
    see lesson L20261203-j3fg

    Returns what the solver returned (``(info, iterations, residual)`` for the tisolvers Krylov
    solvers). Without ``require_converged`` a failed solve is applied all the same, so the caller
    must judge this value.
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
    _clamp_history_phi(sim, fields, strict=require_converged)
    return result


def _clamp_history_phi(sim: Any, fields: FieldTriplet, *, strict: bool) -> None:
    """Clamp ``Phi`` to ``[Phi0, 1]`` after a history increment (``Phi <= 1`` without ``Phi0``).

    Taichi fields are checked and clamped on the device; only the count of invalid entries
    comes back to the host. The numpy path is for numpy-backed test stubs.
    """
    from taichi.lang.field import Field

    from tifem.utils.field_ops import clamp_field, count_invalid_above

    phi_field = getattr(sim, fields.phi)
    phi0_field = getattr(sim, fields.phi0, None)
    if isinstance(phi_field, Field) and (phi0_field is None or isinstance(phi0_field, Field)):
        if strict and count_invalid_above(phi_field, 1.0) > 0:
            raise PhaseFieldSolveError(f"{fields.phi} history CG produced an invalid phase field")
        clamp_field(phi_field, phi0_field, 1.0)
        return
    phi = np.asarray(phi_field.to_numpy())
    if strict and not (np.all(np.isfinite(phi)) and float(np.max(phi, initial=0.0)) <= 1.0):
        raise PhaseFieldSolveError(f"{fields.phi} history CG produced an invalid phase field")
    lower = None if phi0_field is None else np.asarray(phi0_field.to_numpy())
    # Non-finite entries stay as they are, as on the device path.
    phi_field.from_numpy(np.where(np.isfinite(phi), np.clip(phi, lower, 1.0), phi))


def damage_solve_kwargs_of(solvers: Any) -> dict[str, Any] | None:
    """``SolverSet.damage_solve_kwargs`` when it is a dict (``None`` for stubs and mocks)."""
    kwargs = getattr(solvers, "damage_solve_kwargs", None)
    return kwargs if isinstance(kwargs, dict) else None


class PhaseFieldSolveError(RuntimeError):
    """A phase-field trial did not return a usable increment, or the stagger over it did not end.

    On ranks it is raised from reduced values only, so by every rank at the same place.
    """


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


def box_solve_nonfinite(result: Any) -> bool:
    """Whether a damage-solver result reports a non-finite start, bound, load or gradient.

    FISTA / PDAS-CG / hybrid say so in ``stop_reason``, PDAS-VI in ``status``.
    """
    if not isinstance(result, dict):
        return False
    return "nonfinite" in (result.get("stop_reason"), result.get("status"))


def box_solve_iterations(result: Any) -> int:
    """Iterations a tisolvers damage-solver result reports (0 when it reports none).

    The hybrid solver reports its two stages apart (``fista_iterations`` + ``pdas_iterations``);
    FISTA and PDAS-CG report ``iterations``, PDAS-VI ``pdas_iters``.
    """
    if not isinstance(result, dict):
        return 0
    if "fista_iterations" in result or "pdas_iterations" in result:
        return int(result.get("fista_iterations", 0)) + int(result.get("pdas_iterations", 0))
    for key in ("iterations", "pdas_iters"):
        if key in result:
            return int(result[key])
    return 0


def _largest_over_ranks(pf_op: Any, value: float) -> float:
    """``value``, or the largest one of all ranks where ``pf_op`` works on a piece of the mesh."""
    if getattr(type(pf_op), "publishes_phase", False) is not True:
        return value
    return pf_op.largest(value)


def _publish_phase(pf_op: Any, phi_field: Any) -> None:
    """Make a solved phase field current at the ghosts of a piece (a solver leaves them open)."""
    if getattr(type(pf_op), "publishes_phase", False) is True:
        pf_op.publish_phase(phi_field)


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
    keys = (
        "iterations",
        "pdas_iters",
        "residual_norm",
        "pg_norm",
        "stop_reason",
        "status",
        "lipschitz",
    )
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
    attempts: list[Any] | None = None,
) -> Any:
    """Box solve on ``[phi0, 1]`` with one retry; raise ``PhaseFieldSolveError`` if both fail.

    ``attempts``, when given, receives the result of every attempt (one or two).

    A solve that reports a non-finite start, bound, load or gradient raises at once.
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
    if attempts is not None:
        attempts.append(result)
    if isinstance(result, dict) and result.get("lipschitz_clamped", False):
        log.debug("FISTA Lipschitz clamped to floor — zero-operator PF state")
    if box_solve_converged(result):
        return result
    first = _describe(result)
    # A doubled budget or a fresh step size cannot repair a non-finite start, bound or operator.
    if box_solve_nonfinite(result):
        raise PhaseFieldSolveError(
            f"{label} box solve stopped on a non-finite value ({first}); not retried. Check "
            f"{label}, its lower bound and the PF operator for NaN/inf."
        )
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
    if attempts is not None:
        attempts.append(result)
    if box_solve_converged(result):
        return result
    raise PhaseFieldSolveError(
        f"{label} box solve did not converge on its retry either (first: {first}; retry: "
        f"{_describe(result)}). Raise solver.damage.phi_solver.maxiter, loosen its rtol, or "
        "check the PF operator (a damaged region with no live element?)."
    )


# Round-off allowance of an f64 energy change, in units of eps64 times the summed absolute
# element energies: a few dozen operations per density (power, rational function, products).
_ENERGY_ROUNDOFF_FACTOR = 64.0
_energy_rise_counts: dict[str, int] = {}
_energy_skip_noted = False


def _energy_reference(pf_op: Any, phi_field: Any) -> Any | None:
    """Device copy of ``phi_field`` for the energy report, or ``None`` if it is not available."""
    global _energy_skip_noted
    # Declared on the class, so a stand-in operator without the hooks is never asked.
    if getattr(type(pf_op), "reports_energy_change", False) is not True:
        return None
    reference = pf_op.energy_reference(phi_field)
    if reference is None and not _energy_skip_noted:
        _energy_skip_noted = True
        logging.getLogger(__name__).info(
            "phase-field energy report skipped: the backend has no f64 to form the change in"
        )
    return reference


def _report_energy_change(
    pf_op: Any,
    phi_field: Any,
    reference: Any | None,
    *,
    label: str,
    logger: logging.Logger | None,
    report: dict[str, Any] | None,
) -> None:
    """Measure the energy change of one box solve; WARN when it is a rise above round-off.

    Diagnostic only: it reads the fields and changes nothing the solve returns. The box solve
    minimises a quadratic model of the energy; for a law whose reaction tangent is negative
    (a PF-CZM law below its onset-convexity floor) the model's minimiser can raise the energy.
    The warning is logged on the 1st, 10th, 100th, ... rise of a field.
    """
    if reference is None:
        return
    measured = pf_op.energy_change(phi_field, reference)
    change, scale = measured["change"], measured["scale"]
    roundoff = _ENERGY_ROUNDOFF_FACTOR * float(np.finfo(np.float64).eps) * scale
    if report is not None:
        report["energy_change"] = change
        report["energy_roundoff"] = roundoff
        report["energy_nonfinite_elements"] = measured["nonfinite"]
    if not change > roundoff:
        return
    count = _energy_rise_counts.get(label, 0) + 1
    _energy_rise_counts[label] = count
    if count != 10 ** (len(str(count)) - 1):  # 1, 10, 100, ...
        return
    (logger or logging.getLogger(__name__)).warning(
        "%s box solve raised the phase-field energy by %.6e (round-off estimate %.1e, element "
        "energy scale %.6e; occurrence %d): the box model's minimiser is not an energy "
        "decrease, as for a law below its onset-convexity floor. The result is kept.",
        label,
        change,
        roundoff,
        scale,
        count,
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
    change_norm: str = "max",
    report: dict[str, Any] | None = None,
) -> float | tuple[float, float]:
    """Run the phase-field solve for one stagger iteration.

    ``damage_solver`` with ``set_rhs`` takes the constrained path (``d >= d_old``
    box constraint); without it, the linear history path; ``None`` is a no-op.
    ``seed`` fills an all-zero Phi with 1e-10 to start FISTA's power iteration.
    ``solve_kwargs`` (``SolverSet.damage_solve_kwargs``: ``phi_solver.rtol`` / ``maxiter`` in
    the solver's keywords) go to the solve; the box solve runs through ``run_box_solve``
    (one retry, then ``PhaseFieldSolveError``). see lesson L20261106-z9aq
    ``change_norm`` is ``"max"`` (``max|Phi_new - Phi_old|``) or ``"l2"`` (its L2 norm).
    ``Phi_new`` is the field after the bounds ``[Phi0, 1]`` (the box solve keeps them, the
    history path clamps to them), so the change is the one irreversibility leaves; stagger
    tests compare it with ``stagger_tol``.
    ``report``, when given, receives on the constrained path ``box_result`` (the box solver's
    result dict) and ``box_iterations`` (the iterations of every attempt, retry included), on
    the history path ``history_result`` (what the linear solver returned).

    On ranks (``PhaseFieldOperatorPartial.bind_exchange``) the solver reduces over them, so its
    result, its retry and its failure are the same on every rank; the ``"max"`` change is that of
    the whole mesh, and the solved field is current at the ghosts. The ``"l2"`` change and
    ``||R||`` are those of the piece: the route that runs on ranks takes neither.

    Returns:
        the phase-field change in ``change_norm`` if ``return_phi_change`` else ``0.0``; with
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

    # Entry state: restored if the solve fails anywhere (seed and prescribed hold included),
    # and the reference of the reported change.
    phi_old = None
    if has_phi and (return_phi_change or damage_solver is not None):
        phi_old = phi_field.to_numpy().copy()

    residual_norm_snapshot = 0.0
    phi_change = 0.0
    try:
        # Hold the prescribed dofs at their values before the first assembly, so the operator and
        # residual are formed at the point the solve keeps there.
        solves = damage_solver is not None and has_phi and has_phi0 and has_force
        prescribed = prescribed_phase_of(pf_op) if solves else None
        if prescribed is not None:
            prescribed.refresh(phi0_field)
            prescribed.hold(phi_field)

        # Zero dPhi before assembly on every path: PF_R/PF_K assemble at Phi + dPhi.
        if has_dphi:
            dphi_field.fill(0.0)

        pf_op.update_operator(state=None)
        pf_op.assemble_residual(x=None, state=None, out_r=None)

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

                if prescribed is not None:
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
                # The field the model was assembled at (seed excluded): the energy reference.
                energy_reference = _energy_reference(pf_op, phi_field)
                # Seed an all-zero Phi so FISTA's power iteration does not start from 0
                # (speed only; the L_FLOOR clamp keeps the zero case safe).
                # The retry of a failed attempt starts from this same seeded, held field.
                start = phi_old
                if seed and _largest_over_ranks(pf_op, float(np.max(np.abs(phi_old)))) < 1e-14:
                    phi_field.fill(1e-10)
                    start = phi_field.to_numpy().copy()
                elif prescribed is not None:
                    start = phi_field.to_numpy().copy()
                attempts: list[Any] = []
                box_result = run_box_solve(
                    damage_solver,
                    phi_field,
                    phi0_field,
                    solve_kwargs,
                    label=fields.phi,
                    logger=logger,
                    start=start,
                    attempts=attempts,
                )
                _publish_phase(pf_op, phi_field)
                if report is not None:
                    report["box_result"] = box_result
                    report["box_iterations"] = sum(box_solve_iterations(r) for r in attempts)
                _report_energy_change(
                    pf_op,
                    phi_field,
                    energy_reference,
                    label=fields.phi,
                    logger=logger,
                    report=report,
                )
            elif has_dphi:
                # Linear history path: K_phi dPhi = -R, Phi += dPhi, clamped to [Phi0, 1].
                history_result = _linear_history_pf_solve(
                    sim,
                    damage_solver,
                    lambda y, x: pf_op.apply_A(x, None, y),
                    solve_kwargs=solve_kwargs or None,
                    fields=fields,
                    preconditioner=preconditioner,
                    require_converged=require_converged_history,
                    prescribed=prescribed,
                )
                _publish_phase(pf_op, phi_field)
                if report is not None:
                    report["history_result"] = history_result

        if return_phi_change and phi_old is not None and has_phi:
            phi_new = phi_field.to_numpy()
            delta = np.abs(phi_new - phi_old)
            if change_norm == "l2":
                phi_change = float(np.linalg.norm(delta))
            else:
                phi_change = _largest_over_ranks(pf_op, float(np.max(delta)))
            if require_converged_history and not math.isfinite(phi_change):
                raise PhaseFieldSolveError(
                    f"{fields.phi} history CG produced an invalid phase field"
                )
    except BaseException:
        if phi_old is not None:
            phi_field.from_numpy(phi_old)
        raise

    if return_residual:
        return phi_change, residual_norm_snapshot

    return phi_change
