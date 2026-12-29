"""Arc-length (Riks / Crisfield) path following for ``R(u, lambda) = 0`` on Taichi fields.

Entry point: :class:`ArcLengthSolver`. Constraint ``|Du|^2 + psi^2 Dlambda^2 = ds^2``
(``psi`` in units of ``|u| / lambda``; ``psi = 0`` is cylindrical), or the linear
constraint ``c . Du + c_lam Dlambda = ds`` set with
:meth:`ArcLengthSolver.set_linear_constraint`, or a trial constraint ``M(u, lambda) = ds``
supplied by a provider (:meth:`ArcLengthSolver.set_trial_constraint`); tangent or secant predictor;
bordered Newton corrector by Keller's two-solve split on a matrix-free tangent.
Exactly one device-to-host read per corrector iteration (the scalar block
``sc``); step size via a pluggable :class:`StepController`.
"""

import contextlib
import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol

import numpy as np
import taichi as ti

from ..linear import LinearSolverBase, PreconditionerBase
from ..utils.backend import as_local, coefficient_kernel
from ..utils.collective import refuse_distributed_inner_solver
from ._direct_inner import check_direct_inner, refuse_direct_preconditioner
from ._line_search import CycleDetector, armijo_accepts, next_step_length, nonmonotone_reference
from .base import NonlinearBase, NonlinLayout
from .path import PathRecorder, StepTransaction

__all__ = [
    "ArcLengthSolver",
    "CorrectorLineSearch",
    "IterationCountController",
    "IterationRatioController",
    "StepController",
]

_DEFAULT_KRYLOV_RTOL = {ti.f64: 1e-10, ti.f32: 1e-5}

# Slots of the device scalar block ``sc`` (read back once per corrector iteration).
_R2 = 0  # |R|^2
_G = 1  # constraint residual g
_DLAM = 2  # current step increment Dlambda
_DDLAM = 3  # last corrector delta lambda
_NONFINITE = 4  # flag: a non-finite scalar was met
_PIVOT = 5  # flag: bordered pivot below the floor
_FALLBACK = 6  # count: spherical closure fell back to the linearised one
_CONVERGED = 7  # flag: corrector converged
_DU2 = 8  # |Du|^2
_U2 = 9  # |u|^2
_LAM = 10  # lambda
_TSIGN = 11  # tangent predictor sign (0 for a secant step)
_MON = 12  # user monitor value
_B2 = 13  # |b|^2 at the predictor
_TURN = 14  # Du_prev . Du + psi^2 Dlambda_prev Dlambda (increment-angle numerator)
_PN2 = 15  # |Du_prev|^2 + psi^2 Dlambda_prev^2 with the current psi (0 on the first step)
_INNER = 16  # flag: a tangent solve returned a non-finite b (set only with reject_inner_failures)
_NSLOTS = 17

# Slots of the device parameter block ``par``: the host scalars of a step, uploaded once
# per attempt as one array of the reduction dtype. A kernel argument declared ``float``
# would round them to Taichi's ``default_fp``.
_P_DS = 0  # arc length of the current attempt
_P_PSI = 1
_P_CLAM = 2
_P_TOL = 3
_P_TOLC = 4
_P_FLOOR = 5
_P_SEC = 6  # trial constraint: scale of the previous increment in the secant predictor
_NPAR = 7

# Constraint modes. Kernels take the mode as a template argument, so one solver
# instance can change its constraint between steps.
_SPHERICAL = 0  # |Du|^2 + psi^2 Dlambda^2 = ds^2
_LINEAR_C = 1  # c . Du + c_lam Dlambda = ds
_LINEAR_LAM = 2  # c_lam Dlambda = ds (no field c)
_PROVIDER = 3  # M(u, lambda) = ds, M from a provider, relative to the accepted base
_MODE_NAMES = {
    _SPHERICAL: "spherical",
    _LINEAR_C: "linear",
    _LINEAR_LAM: "load",
    _PROVIDER: "trial",
}

_HISTORY_MODES = ("summary", "full", "none")
_RESTARTED_METHODS = ("gmres", "fgmres")
# Keys an accepted step keeps under ``history="summary"`` (plus ``failure`` on a failed one).
_SUMMARY_KEYS = (
    "step",
    "accepted",
    "lam",
    "u_norm",
    "ds",
    "dlam",
    "corrector_iters",
    "cutbacks",
    "limit_point",
    "turning",
    "host_transfers",
    "failure",
)

# Defaults of the acceptance guards (see ArcLengthSolver), set from the ratios of every
# accepted step of the repository's arc-length tests and of demo 29 before its jump
# (numbers in docs/libs/tisolvers/arc_length.md, "Acceptance guards"): each default lies
# well above the largest accepted value and well below the value of the jump it refuses.
# Measure reversal is off by default: its margin over accepted steps was only a factor of 6
# (3.35 against 20) and it refuses steps that are equilibrated; pass a limit to use it.
DEFAULT_MAX_STEP_GROWTH = 1.0e2
DEFAULT_MAX_MEASURE_REVERSAL: float | None = None
DEFAULT_MAX_RESIDUAL_GROWTH = 1.0e3


def _guard_limit(name: str, value: float | None) -> float:
    """A guard threshold: ``None`` -> ``inf`` (off); otherwise a positive number."""
    if value is None:
        return math.inf
    value = float(value)
    if not value > 0.0:  # also refuses NaN
        raise ValueError(f"{name} must be positive or None; got {value}")
    return value


@dataclasses.dataclass(frozen=True)
class CorrectorLineSearch:
    """Backtracking line search of the bordered corrector (``ArcLengthSolver(line_search=)``).

    Merit of an iterate: ``m = sqrt((|R| / tol)^2 + (g / g_tol)^2)``, the residual and the
    constraint residual each over its own convergence tolerance (``g_tol = tol_constraint
    ds^2`` for the spherical constraint, ``tol_constraint |ds|`` otherwise), so ``m <= 1``
    roughly where the corrector converges. A full step ``s = a + ddlam b`` (with its
    ``ddlam``) is tried first; the trial is kept when :func:`armijo_accepts` holds against the
    largest of the last ``nonmonotone_window`` accepted merits, otherwise the length shrinks
    by :func:`next_step_length` (both shared with ``NewtonKrylov``), at most
    ``max_backtracks`` times, after which the attempt fails as ``line_search_failed``.
    A cycle detector (``cycle_window``, ``cycle_rtol``, see :class:`CycleDetector`) watches
    ``|R|`` at the predictor and at the first trial of every iteration, the pattern of the
    undamped Newton map. Each detection multiplies the first trial length of the following
    iterations by ``cycle_damping``, whatever the decrease test says; an iteration whose first
    trial is kept divides it by ``cycle_damping`` again, up to 1. It catches a cycle of full
    steps and repeated overshoots into the same state that the backtracking would answer with
    steps of negligible decrease.

    ``engage="always"`` searches from the first corrector iteration. ``engage="on_cycle"`` takes
    full Newton steps, through the same kernel as without a line search, until the detector
    first fires in the attempt, and searches from then on: an attempt whose residuals never
    repeat is the attempt without a line search, bit for bit.
    """

    c1: float = 1.0e-4
    rho: float = 0.5
    interp: Literal["quadratic", "halving"] = "quadratic"
    max_backtracks: int = 8
    nonmonotone_window: int = 1
    cycle_window: int = 4
    cycle_rtol: float = 1.0e-6
    cycle_damping: float = 0.5
    engage: Literal["always", "on_cycle"] = "always"

    def __post_init__(self):
        if not 0.0 < self.c1 < 1.0:
            raise ValueError(f"line search c1 must lie in (0, 1); got {self.c1}")
        if not 0.0 < self.rho < 1.0:
            raise ValueError(f"line search rho must lie in (0, 1); got {self.rho}")
        if self.interp not in ("quadratic", "halving"):
            raise ValueError(
                f"line search interp must be 'quadratic' or 'halving'; got {self.interp!r}"
            )
        if self.max_backtracks < 0:
            raise ValueError(f"line search max_backtracks must be >= 0; got {self.max_backtracks}")
        if self.nonmonotone_window < 1:
            raise ValueError(
                f"line search nonmonotone_window must be >= 1; got {self.nonmonotone_window}"
            )
        if not 0.0 < self.cycle_damping < 1.0:
            raise ValueError(
                f"line search cycle_damping must lie in (0, 1); got {self.cycle_damping}"
            )
        if self.engage not in ("always", "on_cycle"):
            raise ValueError(
                f"line search engage must be 'always' or 'on_cycle'; got {self.engage!r}"
            )
        CycleDetector(self.cycle_window, self.cycle_rtol)  # validates both


class StepController(Protocol):
    """Host-side rule for the next arc length; must not touch device fields.

    ``next_ds(record, ds)`` after an accepted step (clamped to ``[ds_min,
    ds_max]``). Optional ``cutback_ds(record, ds)`` after a failed attempt
    (default ``ds * ds_shrink``) and ``reject(record)``, whose truthy return
    (a string is the reason) refuses a converged attempt like a corrector failure.
    """

    def next_ds(self, record: Mapping[str, Any], ds: float) -> float: ...


class IterationCountController:
    """``ds * ds_growth`` when the step took fewer than ``target_corrector_iters``, else ``ds``."""

    def __init__(
        self,
        target_corrector_iters: int = 5,
        ds_growth: float = 1.5,
        ds_shrink: float = 0.5,
    ):
        if int(target_corrector_iters) < 1:
            raise ValueError("target_corrector_iters must be >= 1")
        if not ds_growth >= 1.0:
            raise ValueError(f"ds_growth must be >= 1; got {ds_growth}")
        if not 0.0 < ds_shrink < 1.0:
            raise ValueError(f"ds_shrink must lie in (0, 1); got {ds_shrink}")
        self.target_corrector_iters = int(target_corrector_iters)
        self.ds_growth = float(ds_growth)
        self.ds_shrink = float(ds_shrink)

    def next_ds(self, record: Mapping[str, Any], ds: float) -> float:
        if record["corrector_iters"] < self.target_corrector_iters:
            return ds * self.ds_growth
        return ds

    def cutback_ds(self, record: Mapping[str, Any], ds: float) -> float:
        return ds * self.ds_shrink


class IterationRatioController:
    """Ramm / Crisfield ``ds * clip((n_target / n_used) ** exponent, shrink_floor, growth_cap)``.

    Also shrinks ``ds`` after a hard but converged step; ``exponent = 0.5`` is Ramm's rule.
    """

    def __init__(
        self,
        target_corrector_iters: int = 5,
        exponent: float = 0.5,
        shrink_floor: float = 0.5,
        growth_cap: float = 2.0,
        ds_shrink: float = 0.5,
    ):
        if int(target_corrector_iters) < 1:
            raise ValueError("target_corrector_iters must be >= 1")
        if not (math.isfinite(exponent) and exponent > 0.0):
            raise ValueError(f"exponent must be finite and positive; got {exponent}")
        if not 0.0 < shrink_floor <= 1.0:
            raise ValueError(f"shrink_floor must lie in (0, 1]; got {shrink_floor}")
        if not (math.isfinite(growth_cap) and growth_cap >= 1.0):
            raise ValueError(f"growth_cap must be finite and >= 1; got {growth_cap}")
        if not 0.0 < ds_shrink < 1.0:
            raise ValueError(f"ds_shrink must lie in (0, 1); got {ds_shrink}")
        self.target_corrector_iters = int(target_corrector_iters)
        self.exponent = float(exponent)
        self.shrink_floor = float(shrink_floor)
        self.growth_cap = float(growth_cap)
        self.ds_shrink = float(ds_shrink)

    def next_ds(self, record: Mapping[str, Any], ds: float) -> float:
        n_used = max(int(record["corrector_iters"]), 1)
        factor = (self.target_corrector_iters / n_used) ** self.exponent
        return ds * min(max(factor, self.shrink_floor), self.growth_cap)

    def cutback_ds(self, record: Mapping[str, Any], ds: float) -> float:
        return ds * self.ds_shrink


class _CallableController:
    def __init__(self, fn: Callable[[Mapping[str, Any], float], float]):
        self.fn = fn

    def next_ds(self, record: Mapping[str, Any], ds: float) -> float:
        return self.fn(record, ds)


# Kernels whose ``float`` arguments (``ds``, ``psi``, tolerances) meet the continuation
# scalars, which live in the reduction dtype: they take f64 arguments wherever the
# reduction is f64, so ``ds`` keeps its bits under an f32 default.
_continuation_kernel = coefficient_kernel(dtype=lambda self: self._reduce_dtype)


@ti.data_oriented
class ArcLengthSolver(NonlinearBase):
    """Crisfield arc-length continuation of ``R(u, lambda) = 0`` on Taichi fields.

    The residual kernel reads the unknown field and :attr:`lam` as they are at
    call time; the solver restores both after every FD probe. Callbacks that
    mutate other application state restore it themselves.
    """

    def __init__(
        self,
        layout: NonlinLayout,
        dtype=ti.f64,
        reduction_mode: str = "kahan",
        method: Literal["gmres", "fgmres", "bicgstab", "cg", "direct"] = "gmres",
        linear_solver: LinearSolverBase | None = None,
        jac_vec_product: Callable | None = None,
        load_derivative: Callable | None = None,
        finite_diff_epsilon: float = 1e-7,
        psi: float = 1.0,
        predictor: Literal["tangent", "secant"] = "tangent",
        corrector: Literal["linearized", "spherical"] = "linearized",
        krylov_maxiter: int = 200,
        krylov_restart: int = 30,
        krylov_restart_max: int | None = None,
        krylov_rtol: float | None = None,
        krylov_atol: float = 0.0,
        preconditioner: PreconditionerBase | None = None,
        max_corrector_iters: int = 25,
        target_corrector_iters: int = 5,
        ds_growth: float = 1.5,
        ds_shrink: float = 0.5,
        max_cutbacks: int = 8,
        step_control: (
            Literal["iterations", "ratio"]
            | StepController
            | Callable[[Mapping[str, Any], float], float]
        ) = "iterations",
        pivot_floor: float = 1e-14,
        name: str = "ArcLength",
        *,
        reductions=None,
        reject_inner_failures: bool = False,
        max_step_growth: float | None = DEFAULT_MAX_STEP_GROWTH,
        max_measure_reversal: float | None = DEFAULT_MAX_MEASURE_REVERSAL,
        max_residual_growth: float | None = DEFAULT_MAX_RESIDUAL_GROWTH,
        line_search: CorrectorLineSearch | None = None,
    ):
        """Construct the solver and its matrix-free tangent solver.

        Args:
            method: ``"gmres"`` / ``"fgmres"`` / ``"bicgstab"`` handle the indefinite
                tangents past a limit point; ``"cg"`` only while ``K`` is SPD.
                ``"direct"`` names an injected direct inner solver (below).
            linear_solver: an inner solver to use instead of building one from ``method``.
                A direct one (:class:`~tisolvers.linear.SparseDirectSolver`, ``IS_DIRECT``)
                is refactorised once after every tangent assembly and shared by the
                predictor, residual and load-direction solves of that tangent. Any nonzero
                ``info`` from it fails the attempt as ``inner_solve_failed`` whatever
                ``reject_inner_failures`` says, before a direction is used. It takes no
                preconditioner (refused); ``krylov_restart_max`` is refused and
                ``krylov_restart`` / ``krylov_maxiter`` are ignored; ``krylov_rtol`` /
                ``krylov_atol`` reach its residual check unless it sets its own.
            jac_vec_product: ``(out, v)`` writing ``(dR/du) v``; default forward FD
                with ``eps = finite_diff_epsilon / |v|``, accurate only to about
                ``finite_diff_epsilon``, so keep ``krylov_rtol`` no tighter than that.
            load_derivative: ``(out)`` writing ``dR/dlambda``; default FD with step
                ``finite_diff_epsilon * max(1, |lambda|)``.
            psi: load-factor scaling (units ``|u| / lambda``), finite and >= 0.
            krylov_restart: GMRES / FGMRES cycle length (>= 2, no upper bound). Each
                basis vector has the size of the unknown field; FGMRES keeps two bases.
            krylov_restart_max: basis capacity (``>= krylov_restart``) for restart
                escalation; ``None`` means ``krylov_restart`` and no escalation. A tangent
                solve that ends ``info == 1`` (iteration cap) with capacity left is
                re-solved from zero with the cycle doubled (capped at the capacity), until
                it converges or the capacity is reached; its iterations all count in
                ``krylov_iters``, and a solve still unconverged at the capacity counts in
                ``krylov_failures`` as before. The wider cycle is kept for later solves
                and reset by :meth:`solve`. GMRES / FGMRES built here only.
            krylov_rtol: default ``1e-10`` (f64) or ``1e-5`` (f32); ``krylov_atol`` 0.
            preconditioner: ``assemble()`` runs once per corrector iteration.
            step_control: ``"iterations"``, ``"ratio"``, a :class:`StepController`,
                or a callable ``(record, ds) -> float``.
            pivot_floor: relative floor on the bordered pivot: ``2 Du.b + 2 psi^2 Dlambda``
                for the spherical constraint, ``c.b + c_lam`` for the linear one.
            reject_inner_failures: treat a tangent solve that reports failure, or that
                returns a non-finite ``b``, as a failed attempt (``inner_solve_failed``,
                cut back like any corrector failure) instead of using its output. The
                two-solve split needs an invertible tangent, so this is what happens
                when a trial state lands on a fold. A tangent predictor whose solve
                fails does not depend on ``ds`` and ends the step at once with
                ``predictor_failed:inner_solve``; the secant predictor makes no solve
                at the start state.
            max_step_growth: refuse a converged attempt whose displacement increment per
                unit arc length, ``|Du| / ds``, is more than this many times that of the
                previous accepted step (``"rejected:step_growth"``, cut back). ``Dlambda``
                is left out: it passes through zero at every limit point of the load.
                Compared only with a previous step taken under the same constraint,
                ``c_lam`` and ``psi``; the first step after :meth:`set_linear_constraint`,
                after a change of :attr:`psi`, after a step with ``Du = 0`` or with
                ``step_idx = 0`` is not checked. ``None`` disables.
            max_measure_reversal: linear constraint with a field ``c`` only: refuse a
                converged attempt whose ``c . Du`` runs against ``ds`` by more than this
                many arc lengths, ``-c.Du / ds`` (``"rejected:measure_reversal"``); the
                load term ``c_lam Dlambda`` then carries the whole constraint. ``None``
                (the default) disables; 20 was the default before.
            max_residual_growth: fail a corrector attempt (``"residual_growth"``, cut back)
                once ``|R|`` exceeds this many times ``max(|R_0|, tol)``, ``|R_0|`` the
                residual at the predictor. ``None`` disables.
            line_search: a :class:`CorrectorLineSearch` globalises the corrector (backtracking
                on the scaled bordered residual, a cycle detector); ``None`` (default) takes
                every full Newton step, as before. Each backtrack costs one residual
                evaluation (and one provider evaluation under a trial constraint) and one
                device-to-host read; an iterate whose full step passes costs nothing more.
                The guards and the step transaction see only accepted iterates.

        Under a trial constraint (:meth:`set_trial_constraint`) the guards mean: step growth
        compares ``|Du| / ds`` (``ds`` in the provider's units) with the previous step taken
        under the same provider and units, and is not checked on the first step after a
        switch; the measure reversal does not apply (``measure_reversal`` is ``None``: the
        constraint is the actual ``M``, tested by the corrector, and ``grad M . Du`` of a
        rotating gradient measures nothing finite); the residual guard is unchanged; the
        provider's optional admissibility check refuses a converged attempt by name
        (``"rejected:<reason>"``).

        The three guards use only values the corrector already reads back (the scalar
        block) and host scalars: no added kernel launch or device-to-host read. The
        ratios are kept in the record (``step_growth``, ``measure_reversal``,
        ``residual_growth``, ``None`` where they do not apply).
        """
        max_step_growth = _guard_limit("max_step_growth", max_step_growth)
        max_measure_reversal = _guard_limit("max_measure_reversal", max_measure_reversal)
        max_residual_growth = _guard_limit("max_residual_growth", max_residual_growth)
        if not (math.isfinite(psi) and psi >= 0.0):
            raise ValueError(f"psi must be finite and non-negative; got {psi}")
        if predictor not in ("tangent", "secant"):
            raise ValueError(f"predictor must be 'tangent' or 'secant'; got {predictor!r}")
        if corrector not in ("linearized", "spherical"):
            raise ValueError(f"corrector must be 'linearized' or 'spherical'; got {corrector!r}")
        if not ds_growth >= 1.0:
            raise ValueError(f"ds_growth must be >= 1; got {ds_growth}")
        if not 0.0 < ds_shrink < 1.0:
            raise ValueError(f"ds_shrink must lie in (0, 1); got {ds_shrink}")
        if max_corrector_iters < 1:
            raise ValueError("max_corrector_iters must be >= 1")
        if target_corrector_iters < 1:
            raise ValueError("target_corrector_iters must be >= 1")
        if max_cutbacks < 0:
            raise ValueError("max_cutbacks must be >= 0")
        if krylov_restart_max is not None:
            if linear_solver is not None:
                raise ValueError(
                    "krylov_restart_max sizes the GMRES / FGMRES basis built here; "
                    "it cannot apply to a supplied linear_solver"
                )
            if method not in _RESTARTED_METHODS:
                raise ValueError(
                    f"krylov_restart_max applies to method 'gmres' or 'fgmres'; got {method!r}"
                )
            if int(krylov_restart_max) < int(krylov_restart):
                raise ValueError(
                    f"krylov_restart_max ({krylov_restart_max}) must be >= "
                    f"krylov_restart ({krylov_restart})"
                )
        self._step_control = self._make_step_controller(
            step_control, target_corrector_iters, ds_growth, ds_shrink
        )

        if linear_solver is not None:
            refuse_distributed_inner_solver(type(self).__name__, linear_solver)
        direct = check_direct_inner(type(self).__name__, method, linear_solver, preconditioner)
        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=name,
            reductions=reductions,
        )

        self.method = "direct" if direct else method
        #: True with an injected direct inner solver (see ``linear_solver``).
        self._direct = direct
        #: Direct factorisations requested, one per tangent assembly.
        self.direct_refreshes = 0
        self.jac_vec_product_user = jac_vec_product
        self.load_derivative_user = load_derivative
        self.finite_diff_epsilon = float(finite_diff_epsilon)
        self.psi = float(psi)
        self.predictor = predictor
        self.corrector = corrector
        self.krylov_maxiter = int(krylov_maxiter)
        self.krylov_restart = int(krylov_restart)
        self.krylov_restart_max = (
            self.krylov_restart if krylov_restart_max is None else int(krylov_restart_max)
        )
        self.krylov_rtol = (
            float(_DEFAULT_KRYLOV_RTOL.get(dtype, 1e-10))
            if krylov_rtol is None
            else float(krylov_rtol)
        )
        self.krylov_atol = float(krylov_atol)
        self.preconditioner = preconditioner
        self.max_corrector_iters = int(max_corrector_iters)
        self.target_corrector_iters = int(target_corrector_iters)
        self.ds_growth = float(ds_growth)
        self.ds_shrink = float(ds_shrink)
        self.max_cutbacks = int(max_cutbacks)
        self.pivot_floor = float(pivot_floor)
        self.reject_inner_failures = bool(reject_inner_failures)
        # A direct solve's failure is never used as a direction, whatever the flag says.
        self._fail_inner = self.reject_inner_failures or direct
        #: Acceptance guards (``math.inf`` = off); see the constructor.
        self.max_step_growth = max_step_growth
        self.max_measure_reversal = max_measure_reversal
        self.max_residual_growth = max_residual_growth
        if line_search is not None and not isinstance(line_search, CorrectorLineSearch):
            raise TypeError(
                f"line_search must be a CorrectorLineSearch or None; got {type(line_search).__name__}"
            )
        self.line_search = line_search
        #: Line-search trials refused and cut back (all steps), and cycles detected.
        self.line_search_backtracks = 0
        self.line_search_cycles = 0
        # (ds, |Du|, mode, c_lam, c, psi) of the last accepted step: the reference of the
        # step-growth guard, valid only while the constraint and psi stay the same.
        self._growth_ref: tuple | None = None
        # Absolute corrector tolerance of the current step (floor of the residual guard).
        self._tol = 0.0

        self._mode = _SPHERICAL
        self._c = None
        self._c_lam = 0.0
        # Trial constraint (set_trial_constraint): the provider, its optional admissibility
        # check and units, the field of dM/du of the last evaluation, and the provider measure
        # of the previous accepted increment (None where it is not known in these units).
        self._provider: Callable[[], tuple] | None = None
        self._admissible: Callable[[Mapping[str, Any]], Any] | None = None
        self._provider_units: str | None = None
        self._provider_grad = None
        self._provider_prev: float | None = None
        self._provider_prev_kept: float | None = None
        # True from the start of step() to its return: the constraint cannot change then,
        # and step() / solve() refuse to be entered again.
        self._in_step = False
        # True from the start of solve() to its return (its own steps go through _step).
        self._in_solve = False
        # True inside secant_state(): x and lam hold the prediction and x_start / lam_start
        # hold the base, so neither a nested probe nor a step may run.
        self._in_secant = False
        # True once an accepted increment exists (the secant predictor needs one).
        self._has_prev = False

        self._eval_residual: Callable[[], None] | None = None
        self._tangent_assembler: Callable[[], None] | None = None
        self._monitor: Callable[[Any], None] | None = None

        self.residual_evaluations = 0
        self.jvp_calls = 0
        self.load_derivative_calls = 0
        #: Times a tangent solve was repeated with a wider Krylov cycle.
        self.restart_escalations = 0
        #: Device-to-host transfers made by this layer (one per corrector iteration).
        self.host_transfers = 0

        # Taichi allows one active FieldsBuilder: finalize ours before the child solver's.
        if linear_solver is None:
            self.finalize()
            self._create_linear_solver()
        else:
            self.linear_solver = linear_solver

        self.x = None
        self.F = None

    @staticmethod
    def _make_step_controller(spec, target: int, growth: float, shrink: float):
        if isinstance(spec, str):
            if spec == "iterations":
                return IterationCountController(target, growth, shrink)
            if spec == "ratio":
                return IterationRatioController(target, ds_shrink=shrink)
            raise ValueError(
                f"step_control must be 'iterations', 'ratio', a controller or a callable; got {spec!r}"
            )
        if callable(getattr(spec, "next_ds", None)):
            for hook in ("cutback_ds", "reject"):
                h = getattr(spec, hook, None)
                if h is not None and not callable(h):
                    raise TypeError(f"step_control.{hook} must be callable; got {type(h).__name__}")
            return spec
        if callable(spec):
            return _CallableController(spec)
        raise TypeError(
            "step_control must be 'iterations', 'ratio', an object with next_ds(record, ds), "
            f"or a callable (record, ds) -> float; got {type(spec).__name__}"
        )

    @property
    def step_control(self):
        return self._step_control

    def _next_ds(self, record: Mapping[str, Any], ds: float) -> float:
        value = float(self._step_control.next_ds(record, ds))
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"step controller returned a non-positive or non-finite ds: {value}")
        return value

    def _cutback_ds(self, record: Mapping[str, Any], ds: float) -> float:
        hook = getattr(self._step_control, "cutback_ds", None)
        if hook is None:
            return ds * self.ds_shrink
        value = float(hook(record, ds))
        if not (math.isfinite(value) and 0.0 < value < ds):
            raise ValueError(f"step controller cut-back must shrink ds = {ds}; got {value}")
        return value

    def _reject(self, record: Mapping[str, Any]) -> str | None:
        """Controller veto of a converged attempt: ``None`` accepts, a string is the reason."""
        hook = getattr(self._step_control, "reject", None)
        if hook is None:
            return None
        verdict = hook(record)
        if not verdict:
            return None
        return verdict if isinstance(verdict, str) else "rejected"

    def _growth_key(self, ds: float, du_norm: float) -> tuple:
        """Reference of the step-growth guard: ``ds``, ``|Du|`` and what fixes the units of ``ds``."""
        return (
            float(ds),
            float(du_norm),
            self._mode,
            self._c_lam,
            self._c,
            self.psi,
            self._provider,
            self._provider_units,
        )

    def _guard(self, record: dict[str, Any], blk: list[float], par: np.ndarray) -> str | None:
        """Step-growth and measure-reversal guards of a converged attempt.

        Host arithmetic on the scalar block already read and on the attempt's parameters;
        writes ``step_growth`` and ``measure_reversal`` (``None`` where not applicable) to
        the record and returns the name of the guard that refuses, else ``None``.
        """
        ds = float(par[_P_DS])
        growth = None
        ref = self._growth_ref
        if (
            ref is not None
            and ref[2] == self._mode
            and ref[3] == self._c_lam
            and ref[4] is self._c  # identity: a field's == is elementwise
            and ref[5] == self.psi
            and ref[6] is self._provider
            and ref[7] == self._provider_units
            and ref[0] > 0.0
            and ref[1] > 0.0
            and ds > 0.0
        ):
            # |Du| per unit arc length against the previous step's; Dlambda is left out,
            # since it passes through zero at every limit point of the load.
            growth = (math.sqrt(max(blk[_DU2], 0.0)) / ds) / (ref[1] / ref[0])
        reversal = None
        if self._mode == _LINEAR_C and ds > 0.0:
            # c.Du from the constraint residual g = c.Du + c_lam Dlambda - ds.
            cdu = blk[_G] + ds - float(par[_P_CLAM]) * blk[_DLAM]
            reversal = -cdu / ds
        record["step_growth"] = growth
        record["measure_reversal"] = reversal
        if growth is not None and growth > self.max_step_growth:
            return "step_growth"
        if reversal is not None and reversal > self.max_measure_reversal:
            return "measure_reversal"
        if self._mode == _PROVIDER and self._admissible is not None:
            verdict = self._admissible(record)
            if verdict:
                return verdict if isinstance(verdict, str) else "inadmissible"
        return None

    def _create_linear_solver(self) -> None:
        if self.method == "gmres":
            from ..linear.gmres import GMRESSolver

            self.linear_solver = GMRESSolver(
                layout=self.layout,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=self.krylov_restart,
                max_restart=self.krylov_restart_max,
                name=f"{self.name}_GMRES",
            )
        elif self.method == "fgmres":
            from ..linear.fgmres import FGMRESSolver

            self.linear_solver = FGMRESSolver(
                layout=self.layout,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=self.krylov_restart,
                max_restart=self.krylov_restart_max,
                name=f"{self.name}_FGMRES",
            )
        elif self.method == "bicgstab":
            from ..linear.bicgstab import BiCGSTABSolver

            self.linear_solver = BiCGSTABSolver(
                layout=self.layout,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                name=f"{self.name}_BiCGSTAB",
            )
        elif self.method == "cg":
            from ..linear.cg_pcg import CGPCGSolver

            self.linear_solver = CGPCGSolver(
                layout=self.layout,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                name=f"{self.name}_CG",
                use_precond=isinstance(self.preconditioner, PreconditionerBase),
            )
        else:
            raise ValueError(f"Unknown Krylov method: {self.method!r}")

    def allocate_workspace(self) -> None:
        rd = self._reduce_dtype
        # Device-resident so residual kernels can read lam[None].
        self.lam = ti.field(dtype=self.dtype, name=f"{self.name}_lam")
        self.lam_start = ti.field(dtype=rd, name=f"{self.name}_lam_start")
        self.dlam_prev = ti.field(dtype=rd, name=f"{self.name}_dlam_prev")
        # |Du_prev|^2 alone. The load term psi^2 Dlambda_prev^2 is added where it is used,
        # with the psi of that step, so psi may change between steps.
        self.prev_norm2 = ti.field(dtype=rd, name=f"{self.name}_prev_norm2")
        # Copies of the two scalars above, held from the solver's acceptance of a step
        # until the transaction has committed it (see _k_keep_history).
        self._dlam_prev_kept = ti.field(dtype=rd, name=f"{self.name}_dlam_prev_kept")
        self._prev_norm2_kept = ti.field(dtype=rd, name=f"{self.name}_prev_norm2_kept")
        # Device scalar block read back once per corrector iteration.
        self.sc = ti.field(dtype=rd, name=f"{self.name}_sc")
        self.par = ti.field(dtype=rd, name=f"{self.name}_par")
        names = (
            "rr",
            "dudu",
            "dua",
            "dub",
            "bb",
            "ww",
            "wb",
            "duw",
            "uu",
            "proj",
            "vv",
            "mon",
            "dup",
            # Linear constraint: c.Du, c.a, c.b, |c| and c.Du_prev (c.a, c.b and |c| hold
            # grad M . a, grad M . b and |grad M| under a trial constraint).
            "cdu",
            "ca",
            "cb",
            "cnorm",
            "cprev",
            # Trial constraint: M and dM/dlambda at the current iterate.
            "pm",
            "pml",
        )
        self._acc = {n: ti.field(dtype=rd, name=f"{self.name}_acc_{n}") for n in names}
        for n, f in self._acc.items():
            setattr(self, f"_acc_{n}", f)  # attribute access is what the kernels use
        self._fd_step = ti.field(dtype=rd, name=f"{self.name}_fd_step")
        self._fd_inv = ti.field(dtype=rd, name=f"{self.name}_fd_inv")
        self.builder.place(
            self.lam,
            self.lam_start,
            self.dlam_prev,
            self.prev_norm2,
            self._dlam_prev_kept,
            self._prev_norm2_kept,
            self._fd_step,
            self._fd_inv,
            *self._acc.values(),
        )
        self.builder.dense(ti.i, _NSLOTS).place(self.sc)
        self.builder.dense(ti.i, _NPAR).place(self.par)
        self.x_start = self.build_field("x_start")
        self.du = self.build_field("du")
        self.du_prev = self.build_field("du_prev")
        # Two-solve split: a = -K^-1 R, b = -K^-1 dR/dlambda, and the rhs.
        self.a_dir = self.build_field("a_dir")
        self.b_dir = self.build_field("b_dir")
        self.rhs = self.build_field("rhs")
        self.dR_dlam = self.build_field("dR_dlam")
        self.x_save = self.build_field("x_save")
        self.F_save = self.build_field("F_save")
        self.place_fields(
            self.x_start,
            self.du,
            self.du_prev,
            self.a_dir,
            self.b_dir,
            self.rhs,
            self.dR_dlam,
            self.x_save,
            self.F_save,
        )

    def set_residual(self, eval_residual: Callable[[], None]) -> None:
        """Register the zero-arg kernel writing ``R(u, lambda)``, reading the unknown and :attr:`lam` at call time."""
        self._eval_residual = eval_residual

    def set_jacobian_vector_product(self, jac_vec_product: Callable | None) -> None:
        """Register ``(out, v) -> None`` computing ``out = (dR/du) v``; ``None`` restores the FD path."""
        self.jac_vec_product_user = jac_vec_product

    def set_load_derivative(self, load_derivative: Callable | None) -> None:
        """Register ``(out) -> None`` writing ``out = dR/dlambda``; ``None`` restores the FD path."""
        self.load_derivative_user = load_derivative

    def set_tangent_assembler(self, assembler: Callable[[], None] | None) -> None:
        """Register a zero-arg hook run before the tangent solves of each corrector iteration and predictor."""
        self._tangent_assembler = assembler

    def set_monitor(self, monitor: Callable[[Any], None] | None) -> None:
        """Register a device monitor ``(out)`` writing a state scalar into ``out[None]``.

        Rides along in the per-iteration block read; a sign reversal of its
        increment between accepted steps is a ``"displacement"`` turning point.
        """
        self._monitor = monitor

    def set_linear_constraint(self, c, c_lam: float = 0.0) -> None:
        """Replace the spherical constraint by ``c . Du + c_lam Dlambda = ds``.

        Args:
            c: a field of the solver's layout holding the weights on the unknown,
                read at every step, or ``None`` for no displacement term.
            c_lam: weight on the load increment.

        ``set_linear_constraint(None, c_lam)`` with ``c_lam != 0`` is pure load
        control, ``Dlambda = ds / c_lam``. ``set_linear_constraint(None, 0.0)``
        restores the spherical constraint. The call takes effect at the next
        step and may be repeated between steps of one path.

        Under a linear constraint ``ds`` is in the units of ``c . u`` (of
        ``c_lam * lambda`` without ``c``). The constraint fixes the sign of the
        predictor, so ``direction`` is ignored, and so is ``corrector="spherical"``.
        """
        c_lam = float(c_lam)
        if not math.isfinite(c_lam):
            raise ValueError(f"c_lam must be finite; got {c_lam}")
        if self._mode == _PROVIDER:
            if self._in_step:
                raise RuntimeError(
                    "the trial constraint cannot be replaced inside a step; switch between steps"
                )
            self._provider = None
            self._admissible = None
            self._provider_units = None
            self._provider_grad = None
            self._provider_prev = None
        if c is not None:
            self._mode = _LINEAR_C
        elif c_lam != 0.0:
            self._mode = _LINEAR_LAM
        else:
            self._mode = _SPHERICAL
        self._c = c
        self._c_lam = c_lam

    def set_trial_constraint(
        self,
        provider: Callable[[], tuple],
        *,
        previous_measure: float | None = None,
        admissible: Callable[[Mapping[str, Any]], Any] | None = None,
        units: str | None = None,
    ) -> None:
        """Replace the constraint by ``M(u, lambda) = ds`` with ``M`` from ``provider``.

        Args:
            provider: zero-arg callable evaluated at every corrector iterate, right after the
                residual of that iterate, returning ``(M, grad, dM_dlam)``: the constraint
                measure of the trial state relative to the last accepted (committed) state,
                a field of the solver's layout holding ``dM/du`` (read before the next
                provider call), and ``dM/dlambda``. ``M`` and ``dM_dlam`` are host numbers or
                0-d fields of the reduction dtype (a field stays on the device: no added
                host read). Prescribed entries of ``grad`` are the provider's to fold.
            previous_measure: ``M`` of the last accepted increment, in the provider's units,
                when that step was taken under another constraint. The first trial predicts
                by the continuing secant: the last accepted increment scaled by
                ``ds / previous_measure``. When ``None`` the first attempt takes the whole
                increment (scale 1) and a cut-back retry scales it by its ``ds`` over the
                step's first one. Later steps under the same provider scale by ``ds`` over
                the ``M`` their previous step reached.
            admissible: optional ``(record) -> reason or None``, called on every converged
                attempt after the solver's guards; a reason (or a true non-string) refuses the
                attempt (``"rejected:<reason>"``) and cuts it back like a guard.
            units: name of the provider's units; the step-growth guard compares only steps
                taken under the same provider and units.

        The corrector solves ``grad . du + dM_dlam dlam = ds - M`` on the bordered system
        (the two-solve split on the tangent of the iterate; one factorisation per tangent
        with a direct inner solver) and converges on the actual ``M``:
        ``|M - ds| <= tol_constraint |ds|`` and ``|R| <= tol``. The predictor is always the
        continuing secant, so a step under a trial constraint needs an accepted increment
        before it (``step_idx > 0``); otherwise the step fails with
        ``"predictor_failed:trial_needs_secant"``, untouched. ``ds`` and the step controller's
        arc lengths are in the provider's units. The constraint changes only between steps:
        this call, and :meth:`set_linear_constraint` while a trial constraint is set, raise
        inside :meth:`step`. :meth:`set_linear_constraint` leaves the trial constraint.
        """
        if self._in_step:
            raise RuntimeError("the constraint cannot change inside a step; switch between steps")
        if not callable(provider):
            raise TypeError(f"provider must be callable; got {type(provider).__name__}")
        if admissible is not None and not callable(admissible):
            raise TypeError(f"admissible must be callable; got {type(admissible).__name__}")
        if previous_measure is not None:
            previous_measure = float(previous_measure)
            if not (math.isfinite(previous_measure) and previous_measure > 0.0):
                raise ValueError(
                    f"previous_measure must be positive and finite; got {previous_measure}"
                )
        self._mode = _PROVIDER
        self._c = None
        self._c_lam = 0.0
        self._provider = provider
        self._admissible = admissible
        self._provider_units = units
        self._provider_grad = None
        self._provider_prev = previous_measure

    @contextlib.contextmanager
    def secant_state(self, x):
        """Move ``x`` and ``lam`` to the continuing-secant prediction, base plus the last
        accepted increment, for the body of the ``with``; restore both bit for bit on exit.

        For a caller that evaluates a quantity (for example a trial-constraint measure) at the
        state the next secant step would start its corrector from. Between steps only: raises
        inside :meth:`step` / :meth:`solve` and before the first accepted increment. The
        caller re-applies whatever it derives from ``lam`` (prescribed values) inside and
        after the block. Uses the start-state buffers that every step overwrites first, so it
        does not nest, and :meth:`step` / :meth:`solve` are refused inside it (both raise). The
        base is restored also when the body raises.
        """
        if self._in_step or self._in_solve:
            raise RuntimeError("secant_state() is for use between steps, not inside one")
        if self._in_secant:
            raise RuntimeError(
                "secant_state() does not nest: the inner probe would overwrite the outer one's "
                "backup of the base"
            )
        if not self._has_prev:
            raise RuntimeError("secant_state() needs an accepted increment")
        self.copy(self.x_start, x)
        self._k_save_lam_start()
        self.axpy(x, 1.0, self.du_prev)
        self._k_lam_add_prev()
        self._in_secant = True
        try:
            yield
        finally:
            self._in_secant = False
            self.copy(x, self.x_start)
            self._k_restore_lam()

    @ti.kernel
    def _k_lam_add_prev(self):
        self.lam[None] = ti.cast(self.lam_start[None] + self.dlam_prev[None], self.dtype)

    @property
    def constraint_kind(self) -> str:
        """``"spherical"``, ``"linear"``, ``"load"`` (``c_lam Dlambda = ds``) or ``"trial"``."""
        return _MODE_NAMES[self._mode]

    @ti.kernel
    def _k_set_pair(self, a: ti.f64, b: ti.f64):
        self._acc_pm[None] = ti.cast(a, self._reduce_dtype)
        self._acc_pml[None] = ti.cast(b, self._reduce_dtype)

    @ti.kernel
    def _k_copy_pair(self, fa: ti.template(), fb: ti.template()):
        self._acc_pm[None] = ti.cast(fa[None], self._reduce_dtype)
        self._acc_pml[None] = ti.cast(fb[None], self._reduce_dtype)

    @ti.kernel
    def _k_copy_first(self, fa: ti.template(), b: ti.f64):
        self._acc_pm[None] = ti.cast(fa[None], self._reduce_dtype)
        self._acc_pml[None] = ti.cast(b, self._reduce_dtype)

    @ti.kernel
    def _k_copy_second(self, a: ti.f64, fb: ti.template()):
        self._acc_pm[None] = ti.cast(a, self._reduce_dtype)
        self._acc_pml[None] = ti.cast(fb[None], self._reduce_dtype)

    def _eval_provider(self) -> None:
        """Call the provider at the current iterate; ``M``, ``dM/dlambda`` and ``|grad M|`` to device."""
        out = self._provider()
        try:
            m, grad, m_lam = out
        except (TypeError, ValueError):
            raise TypeError(
                "the trial-constraint provider must return (M, grad field, dM_dlam)"
            ) from None
        self._provider_grad = grad
        m_host = isinstance(m, (int, float, np.floating, np.integer))
        l_host = isinstance(m_lam, (int, float, np.floating, np.integer))
        if m_host and l_host:
            self._k_set_pair(float(m), float(m_lam))
        elif m_host:
            self._k_copy_second(float(m), m_lam)
        elif l_host:
            self._k_copy_first(m, float(m_lam))
        else:
            self._k_copy_pair(m, m_lam)
        self.dot_into(self._acc["cnorm"], grad, grad)
        self._k_root(self._acc["cnorm"])

    @coefficient_kernel
    def _k_set_scalar(self, f: ti.template(), v: float):
        f[None] = v

    @ti.kernel
    def _k_fd_prepare(self, eps: float):
        """``step = eps / |v|`` on device (0 for a zero direction)."""
        self._fd_step[None] = 0.0
        self._fd_inv[None] = 0.0
        vv = self._acc_vv[None]
        if vv > 0.0 and not ti.math.isnan(vv) and not ti.math.isinf(vv):
            step = eps / ti.sqrt(vv)
            self._fd_step[None] = step
            self._fd_inv[None] = 1.0 / step

    @ti.kernel
    def _k_fd_perturb(self, x: ti.template(), v: ti.template()):
        step = ti.cast(self._fd_step[None], self.dtype)
        for I in ti.grouped(x):
            x[I] += step * v[I]

    @ti.kernel
    def _k_fd_finish(self, out: ti.template(), F_new: ti.template(), F_base: ti.template()):
        inv = ti.cast(self._fd_inv[None], self.dtype)
        for I in ti.grouped(out):
            out[I] = (F_new[I] - F_base[I]) * inv

    @ti.kernel
    def _k_lam_perturb(self, eps0: float):
        lam = ti.cast(self.lam[None], self._reduce_dtype)
        eps = eps0 * ti.max(1.0, ti.abs(lam))
        self._fd_step[None] = eps
        self._fd_inv[None] = 1.0 / eps
        self.lam[None] = ti.cast(lam + eps, self.dtype)

    @ti.kernel
    def _k_lam_restore(self):
        lam = ti.cast(self.lam[None], self._reduce_dtype)
        self.lam[None] = ti.cast(lam - self._fd_step[None], self.dtype)

    @ti.kernel
    def _k_save_lam_start(self):
        self.lam_start[None] = ti.cast(self.lam[None], self._reduce_dtype)

    @ti.kernel
    def _k_begin_attempt(self):
        for k in range(_NSLOTS):
            self.sc[k] = 0.0

    @ti.kernel
    def _k_reset_history(self):
        self.dlam_prev[None] = 0.0
        self.prev_norm2[None] = 0.0

    @ti.kernel
    def _k_root(self, f: ti.template()):
        f[None] = ti.sqrt(ti.max(f[None], 0.0))

    @_continuation_kernel
    def _k_predict_tangent(
        self,
        mode: ti.template(),
        sign0: float,
        use_prev: ti.i32,
        reject_inner: ti.i32,
    ):
        """``Du = Dlambda b`` with ``Dlambda`` from the constraint.

        Spherical: ``Dlambda = sign ds / sqrt(b.b + psi^2)``, the sign following
        the previous increment. Linear: ``Dlambda = ds / (c.b + c_lam)``; the
        constraint fixes the sign, and a pivot below the floor flags the attempt
        instead of dividing.
        """
        ds = self.par[_P_DS]
        bb = self._acc_bb[None]
        self.sc[_B2] = bb
        # Locals are typed by their first value: a bare literal would make them default_fp.
        sign = ti.cast(sign0, self._reduce_dtype)
        dlam = as_local(0.0, self._reduce_dtype)
        if reject_inner != 0 and (ti.math.isnan(bb) or ti.math.isinf(bb)):
            self.sc[_INNER] = 1.0
        else:
            if ti.static(mode == _SPHERICAL):
                psi = self.par[_P_PSI]
                denom2 = bb + psi * psi
                if use_prev != 0:
                    proj = self._acc_proj[None] + psi * psi * self.dlam_prev[None]
                    if proj > 0.0:
                        sign = 1.0
                    elif proj < 0.0:
                        sign = -1.0
                if denom2 > 0.0 and not ti.math.isnan(denom2) and not ti.math.isinf(denom2):
                    dlam = sign * ds / ti.sqrt(denom2)
                else:
                    self.sc[_NONFINITE] = 1.0
            else:
                pivot = self.par[_P_CLAM]
                scale = ti.abs(pivot)
                if ti.static(mode == _LINEAR_C):
                    pivot += self._acc_cb[None]
                    # |c| |b| from the two roots: the product c.c b.b can overflow.
                    scale += self._acc_cnorm[None] * ti.sqrt(ti.max(bb, 0.0))
                floor = self.par[_P_FLOOR] * ti.max(scale, 1e-300)
                sign = 0.0
                if ti.abs(pivot) <= floor or ti.math.isnan(pivot) or ti.math.isinf(pivot):
                    self.sc[_PIVOT] = 1.0
                else:
                    dlam = ds / pivot
                    sign = 1.0
                    if pivot < 0.0:
                        sign = -1.0
        self.sc[_TSIGN] = sign
        self.sc[_DLAM] = dlam
        dd = ti.cast(dlam, self.dtype)
        for I in ti.grouped(self.du):
            self.du[I] = dd * self.b_dir[I]

    @_continuation_kernel
    def _k_predict_secant(self, mode: ti.template()):
        """Scale the previous increment to the new ``ds``.

        Spherical: by ``ds / sqrt(|Du_prev|^2 + psi^2 Dlambda_prev^2)`` with the
        current ``psi``. Linear: by ``ds / (c.Du_prev + c_lam Dlambda_prev)``, which
        is the previous ``ds`` unless the constraint changed since; below the floor
        the attempt is flagged.
        """
        ds = self.par[_P_DS]
        dlam_prev = self.dlam_prev[None]
        s = as_local(0.0, self._reduce_dtype)
        if ti.static(mode == _SPHERICAL):
            psi = self.par[_P_PSI]
            pn2 = self.prev_norm2[None] + psi * psi * dlam_prev * dlam_prev
            if pn2 > 0.0:
                s = ds / ti.sqrt(pn2)
            else:
                self.sc[_NONFINITE] = 1.0
        elif ti.static(mode == _PROVIDER):
            # Continuing secant: the host's ds / M_prev (ds / ds_first when it is not known).
            s = self.par[_P_SEC]
            if not (s > 0.0) or ti.math.isinf(s):
                self.sc[_PIVOT] = 1.0
                s = 0.0
        else:
            denom = self.par[_P_CLAM] * dlam_prev
            scale = ti.abs(denom)
            if ti.static(mode == _LINEAR_C):
                denom += self._acc_cprev[None]
                scale += self._acc_cnorm[None] * ti.sqrt(ti.max(self.prev_norm2[None], 0.0))
            floor = self.par[_P_FLOOR] * ti.max(scale, 1e-300)
            if ti.abs(denom) <= floor or ti.math.isnan(denom) or ti.math.isinf(denom):
                self.sc[_PIVOT] = 1.0
            else:
                s = ds / denom
        self.sc[_TSIGN] = 0.0
        self.sc[_DLAM] = s * dlam_prev
        sd = ti.cast(s, self.dtype)
        for I in ti.grouped(self.du):
            self.du[I] = sd * self.du_prev[I]

    @ti.kernel
    def _k_apply_increment(self, x: ti.template()):
        """``x = x_start + Du``; left at the start state when ``b`` was flagged non-finite."""
        self.lam[None] = ti.cast(self.lam_start[None] + self.sc[_DLAM], self.dtype)
        skip = self.sc[_INNER] != 0.0
        for I in ti.grouped(x):
            if not skip:
                x[I] = self.x_start[I] + self.du[I]

    @_continuation_kernel
    def _k_check(self, mode: ti.template(), has_mon: ti.i32):
        ds = self.par[_P_DS]
        psi = self.par[_P_PSI]
        tol = self.par[_P_TOL]
        tol_constraint = self.par[_P_TOLC]
        rr = self._acc_rr[None]
        dudu = self._acc_dudu[None]
        dlam = self.sc[_DLAM]
        dlam_prev = self.dlam_prev[None]
        # Spherical: g = |Du|^2 + psi^2 Dlambda^2 - ds^2, converged at |g| <= tol ds^2.
        # Linear: g = c.Du + c_lam Dlambda - ds, converged at |g| <= tol |ds|.
        g = dudu + psi * psi * dlam * dlam - ds * ds
        g_tol = tol_constraint * ds * ds
        if ti.static(mode == _PROVIDER):
            # Trial constraint: the actual M of the iterate against ds.
            g = self._acc_pm[None] - ds
            g_tol = tol_constraint * ti.abs(ds)
        elif ti.static(mode != _SPHERICAL):
            g = self.par[_P_CLAM] * dlam - ds
            if ti.static(mode == _LINEAR_C):
                g += self._acc_cdu[None]
            g_tol = tol_constraint * ti.abs(ds)
        self.sc[_R2] = rr
        self.sc[_G] = g
        self.sc[_DU2] = dudu
        self.sc[_U2] = self._acc_uu[None]
        self.sc[_LAM] = ti.cast(self.lam[None], self._reduce_dtype)
        if has_mon != 0:
            self.sc[_MON] = self._acc_mon[None]
        # Increment-angle pieces: previous vs current increment, both in the (Du, psi Dlambda)
        # metric of the current psi.
        self.sc[_TURN] = self._acc_dup[None] + psi * psi * dlam_prev * dlam
        self.sc[_PN2] = self.prev_norm2[None] + psi * psi * dlam_prev * dlam_prev
        finite = (
            not ti.math.isnan(rr)
            and not ti.math.isinf(rr)
            and not ti.math.isnan(g)
            and not ti.math.isinf(g)
            and not ti.math.isnan(dlam)
            and not ti.math.isinf(dlam)
        )
        if not finite:
            self.sc[_NONFINITE] = 1.0
        conv = 0.0
        if finite and rr <= tol * tol and ti.abs(g) <= g_tol:
            conv = 1.0
        self.sc[_CONVERGED] = conv

    @_continuation_kernel
    def _k_closure(self, mode: ti.template(), spherical: ti.template(), reject_inner: ti.i32):
        """Bordered row -> ``ddlam`` into ``sc[_DDLAM]`` (flags on failure).

        Spherical constraint, linearised: ``ddlam = (-g - 2 Du.a) / (2 Du.b + 2 psi^2
        Dlambda)``; with ``spherical``, Crisfield's quadratic root by the angle
        criterion, falling back to the linearised row when there is no real root.
        Linear constraint: ``ddlam = (-g - c.a) / (c.b + c_lam)``, the pivot floor
        relative to ``|c| |b| + |c_lam|``.
        """
        ds = self.par[_P_DS]
        pivot_floor = self.par[_P_FLOOR]
        dlam = self.sc[_DLAM]
        g = self.sc[_G]
        bb = self._acc_bb[None]
        ddlam = as_local(0.0, self._reduce_dtype)
        if reject_inner != 0 and (ti.math.isnan(bb) or ti.math.isinf(bb)):
            self.sc[_INNER] = 1.0
        else:
            if ti.static(mode == _SPHERICAL):
                psi = self.par[_P_PSI]
                dua = self._acc_dua[None]
                dub = self._acc_dub[None]
                dudu = self._acc_dudu[None]
                psi2 = psi * psi
                use_lin = 1
                if ti.static(spherical):
                    ww = self._acc_ww[None]
                    wb = self._acc_wb[None]
                    duw = self._acc_duw[None]
                    c2 = bb + psi2
                    c1 = 2.0 * wb + 2.0 * psi2 * dlam
                    c0 = ww + psi2 * dlam * dlam - ds * ds
                    disc = c1 * c1 - 4.0 * c2 * c0
                    if (
                        disc >= 0.0
                        and c2 > 0.0
                        and not ti.math.isnan(disc)
                        and not ti.math.isinf(disc)
                    ):
                        sq = ti.sqrt(disc)
                        q = -0.5 * sq
                        if c1 > 0.0:
                            q = -0.5 * (c1 + sq)
                        elif c1 < 0.0:
                            q = -0.5 * (c1 - sq)
                        r1 = q / c2
                        r2 = -q / c2
                        if q != 0.0:
                            r2 = c0 / q
                        # Angle criterion: maximise Du_old.(Du+a+x b) + psi^2 Dlam (Dlam + x).
                        s1 = duw + r1 * dub + psi2 * dlam * (dlam + r1)
                        s2 = duw + r2 * dub + psi2 * dlam * (dlam + r2)
                        ddlam = r1
                        if s2 > s1:
                            ddlam = r2
                        use_lin = 0
                    else:
                        self.sc[_FALLBACK] += 1.0
                if use_lin == 1:
                    pivot = 2.0 * dub + 2.0 * psi2 * dlam
                    scale = (
                        2.0 * ti.sqrt(ti.max(dudu + psi2 * dlam * dlam, 0.0)) * ti.sqrt(bb + psi2)
                    )
                    floor = pivot_floor * ti.max(ti.max(scale, ds * ds), 1e-300)
                    if ti.abs(pivot) <= floor or ti.math.isnan(pivot) or ti.math.isinf(pivot):
                        self.sc[_PIVOT] = 1.0
                        ddlam = 0.0
                    else:
                        ddlam = (-g - 2.0 * dua) / pivot
            elif ti.static(mode == _PROVIDER):
                # grad M . (a + ddlam b) + dM/dlambda ddlam = ds - M = -g.
                pivot = self._acc_pml[None] + self._acc_cb[None]
                scale = ti.abs(self._acc_pml[None]) + self._acc_cnorm[None] * ti.sqrt(
                    ti.max(bb, 0.0)
                )
                rhs = -g - self._acc_ca[None]
                floor = pivot_floor * ti.max(scale, 1e-300)
                if ti.abs(pivot) <= floor or ti.math.isnan(pivot) or ti.math.isinf(pivot):
                    self.sc[_PIVOT] = 1.0
                else:
                    ddlam = rhs / pivot
            else:
                pivot = self.par[_P_CLAM]
                scale = ti.abs(pivot)
                rhs = -g
                if ti.static(mode == _LINEAR_C):
                    pivot += self._acc_cb[None]
                    scale += self._acc_cnorm[None] * ti.sqrt(ti.max(bb, 0.0))
                    rhs -= self._acc_ca[None]
                floor = pivot_floor * ti.max(scale, 1e-300)
                if ti.abs(pivot) <= floor or ti.math.isnan(pivot) or ti.math.isinf(pivot):
                    self.sc[_PIVOT] = 1.0
                else:
                    ddlam = rhs / pivot
        if ti.math.isnan(ddlam) or ti.math.isinf(ddlam):
            self.sc[_NONFINITE] = 1.0
            ddlam = 0.0
        self.sc[_DDLAM] = ddlam

    @ti.kernel
    def _k_update(self, x: ti.template()):
        """Apply ``a + ddlam b``.

        Skipped when the closure flagged the tangent solve, the pivot or a
        non-finite value. There is no load correction then, and ``a`` alone is not
        a Newton step: it could carry the unknown to a state where the residual is
        not defined, before the host has read the flag.
        """
        ddlam = self.sc[_DDLAM]
        self.sc[_DLAM] += ddlam
        self.lam[None] = ti.cast(self.lam_start[None] + self.sc[_DLAM], self.dtype)
        dd = ti.cast(ddlam, self.dtype)
        skip = self.sc[_INNER] != 0.0 or self.sc[_PIVOT] != 0.0 or self.sc[_NONFINITE] != 0.0
        for I in ti.grouped(x):
            if not skip:
                self.du[I] += self.a_dir[I] + dd * self.b_dir[I]
                x[I] = self.x_start[I] + self.du[I]

    @ti.kernel
    def _k_update_scaled(self, x: ti.template(), alpha: ti.f64):
        """Line search: store the full step ``s = a + ddlam b`` in ``a`` and apply ``alpha s``.

        The same skip rule as :meth:`_k_update`; ``ddlam`` stays in ``sc[_DDLAM]`` so that
        :meth:`_k_retreat` can shorten the step.
        """
        ddlam = self.sc[_DDLAM]
        al = ti.cast(alpha, self._reduce_dtype)
        self.sc[_DLAM] += al * ddlam
        self.lam[None] = ti.cast(self.lam_start[None] + self.sc[_DLAM], self.dtype)
        dd = ti.cast(ddlam, self.dtype)
        a = ti.cast(alpha, self.dtype)
        skip = self.sc[_INNER] != 0.0 or self.sc[_PIVOT] != 0.0 or self.sc[_NONFINITE] != 0.0
        for I in ti.grouped(x):
            if not skip:
                self.a_dir[I] += dd * self.b_dir[I]
                self.du[I] += a * self.a_dir[I]
                x[I] = self.x_start[I] + self.du[I]

    @ti.kernel
    def _k_store_step(self):
        """Line search after :meth:`_k_update`: ``a = a + ddlam b``, the step just applied."""
        dd = ti.cast(self.sc[_DDLAM], self.dtype)
        skip = self.sc[_INNER] != 0.0 or self.sc[_PIVOT] != 0.0 or self.sc[_NONFINITE] != 0.0
        for I in ti.grouped(self.a_dir):
            if not skip:
                self.a_dir[I] += dd * self.b_dir[I]

    @ti.kernel
    def _k_retreat(self, x: ti.template(), dalpha: ti.f64):
        """Line search: take ``dalpha`` of the stored step back (``Du``, ``Dlambda``, ``x``)."""
        self.sc[_DLAM] -= ti.cast(dalpha, self._reduce_dtype) * self.sc[_DDLAM]
        self.sc[_NONFINITE] = 0.0
        self.lam[None] = ti.cast(self.lam_start[None] + self.sc[_DLAM], self.dtype)
        d = ti.cast(dalpha, self.dtype)
        for I in ti.grouped(x):
            self.du[I] -= d * self.a_dir[I]
            x[I] = self.x_start[I] + self.du[I]

    @ti.kernel
    def _k_keep_history(self):
        """Copy the previous increment aside so that :meth:`_k_accept` can be undone.

        The vector goes to ``rhs``, which is scratch once the corrector has converged.
        Nothing writes ``rhs`` until the step ends: an undo after a failed acceptance or
        commit reads it back, and after a successful commit the next tangent solve
        overwrites it.
        """
        self._dlam_prev_kept[None] = self.dlam_prev[None]
        self._prev_norm2_kept[None] = self.prev_norm2[None]
        for I in ti.grouped(self.du_prev):
            self.rhs[I] = self.du_prev[I]

    @_continuation_kernel
    def _k_accept(self):
        self.dlam_prev[None] = self.sc[_DLAM]
        self.prev_norm2[None] = self._acc_dudu[None]
        for I in ti.grouped(self.du_prev):
            self.du_prev[I] = self.du[I]

    @ti.kernel
    def _k_undo_accept(self):
        """Put back what :meth:`_k_keep_history` copied; valid however far the acceptance got."""
        self.dlam_prev[None] = self._dlam_prev_kept[None]
        self.prev_norm2[None] = self._prev_norm2_kept[None]
        for I in ti.grouped(self.du_prev):
            self.du_prev[I] = self.rhs[I]

    @ti.kernel
    def _k_restore_lam(self):
        self.lam[None] = ti.cast(self.lam_start[None], self.dtype)

    def _eval_R(self) -> None:
        assert self._eval_residual is not None, "Residual function not set"
        self.residual_evaluations += 1
        self._eval_residual()

    def _assemble_tangent(self) -> None:
        if self._tangent_assembler is not None:
            self._tangent_assembler()
        if self._direct:
            # One refresh per assembled tangent, shared by every solve on it.
            refuse_direct_preconditioner(type(self).__name__, self.preconditioner)
            self.direct_refreshes += 1
            self.linear_solver.factorize()
            return
        if self.preconditioner is not None:
            self.preconditioner.assemble()
            self.linear_solver.set_preconditioner(self.preconditioner)

    def _jvp(self, out, v) -> None:
        """``out = (dR/du) v``; the FD scaling stays on device."""
        self.jvp_calls += 1
        if self.jac_vec_product_user is not None:
            self.jac_vec_product_user(out, v)
            return
        eps0 = self.finite_diff_epsilon
        if not math.isfinite(eps0) or eps0 <= 0:
            raise ValueError("finite_diff_epsilon must be finite and positive")
        self.dot_into(self._acc["vv"], v, v)
        self._k_fd_prepare(eps0)
        self.copy(self.x_save, self.x)
        self.copy(self.F_save, self.F)
        try:
            self._k_fd_perturb(self.x, v)
            self._eval_R()
            self._k_fd_finish(out, self.F, self.F_save)
        finally:
            self.copy(self.x, self.x_save)
            self.copy(self.F, self.F_save)

    def _load_deriv(self, out) -> None:
        self.load_derivative_calls += 1
        if self.load_derivative_user is not None:
            self.load_derivative_user(out)
            return
        self.copy(self.F_save, self.F)
        self._k_lam_perturb(self.finite_diff_epsilon)
        try:
            self._eval_R()
            self._k_fd_finish(out, self.F, self.F_save)
        finally:
            self._k_lam_restore()
            self.copy(self.F, self.F_save)

    def _setup_linear_solver(self) -> None:
        def A_apply(out, v):
            self._jvp(out, v)

        self.linear_solver.set_operator(A_apply)

    def _solve_tangent(self, out, rhs) -> tuple[int, int, float]:
        """``K out = rhs`` from a zero start, widening the cycle after an iteration cap.

        Returns the last attempt's ``info`` and residual and the iterations of all attempts.
        """
        solver = self.linear_solver
        total = 0
        while True:
            self.zero_fields(out)
            info, iters, res = solver.solve(
                rhs,
                out,
                rtol=self.krylov_rtol,
                atol=self.krylov_atol,
                maxiter=self.krylov_maxiter,
                precond=self.preconditioner,
            )
            total += int(iters)
            if int(info) != 1 or not self._can_escalate_restart():
                return int(info), total, float(res)
            solver.escalate_restart()
            self.restart_escalations += 1

    def _can_escalate_restart(self) -> bool:
        can = getattr(self.linear_solver, "can_escalate_restart", None)
        return can is not None and bool(can())

    def _solve_ab(self, need_a: bool) -> dict[str, int]:
        """``a = -K^-1 R`` (optional) and ``b = -K^-1 dR/dlambda`` on one frozen tangent."""
        self._assemble_tangent()
        self._setup_linear_solver()
        work = {"krylov_iters": 0, "krylov_failures": 0}
        if need_a:
            self.copy(self.rhs, self.F)
            self.scale(self.rhs, -1.0)
            info, its, _ = self._solve_tangent(self.a_dir, self.rhs)
            work["krylov_iters"] += its
            work["krylov_failures"] += int(info != 0)
            if self._direct and info != 0:
                return work  # the attempt fails; the load direction is not needed
        self._load_deriv(self.dR_dlam)
        self.copy(self.rhs, self.dR_dlam)
        self.scale(self.rhs, -1.0)
        info, its, _ = self._solve_tangent(self.b_dir, self.rhs)
        work["krylov_iters"] += its
        work["krylov_failures"] += int(info != 0)
        return work

    def _read_block(self) -> list[float]:
        """The one device-to-host transfer per corrector iteration."""
        self.host_transfers += 1
        return [float(v) for v in self.sc.to_numpy()]

    def _predict(self, sign: float, step_idx: int) -> dict[str, Any]:
        """Write the predicted increment and apply it.

        ``work["failed"]`` reports a tangent solve refused under
        ``reject_inner_failures``; the state is then still the start state.
        """
        work: dict[str, Any] = {"krylov_iters": 0, "krylov_failures": 0, "failed": False}
        mode = self._mode
        if mode == _PROVIDER:
            # The continuing secant only: at the accepted base a dissipation-like M has a
            # zero gradient (frozen history), so the tangent predictor has no pivot.
            if step_idx == 0 or not self._has_prev:
                work["failed"] = True
                work["failure"] = "trial_needs_secant"
                return work
            self._k_predict_secant(mode)
        elif self.predictor == "secant" and step_idx > 0:
            if mode == _LINEAR_C:
                self.dot_into(self._acc["cprev"], self._c, self.du_prev)
            self._k_predict_secant(mode)
        else:
            # F must hold R at the start state: it is the FD base and is stale after a cut-back.
            self._eval_R()
            work.update(self._solve_ab(need_a=False))
            if self._fail_inner and work["krylov_failures"]:
                work["failed"] = True
                return work
            self.dot_into(self._acc["bb"], self.b_dir, self.b_dir)
            self.dot_into(self._acc["proj"], self.du_prev, self.b_dir)
            if mode == _LINEAR_C:
                self.dot_into(self._acc["cb"], self._c, self.b_dir)
            self._k_predict_tangent(mode, sign, int(step_idx > 0), int(self._fail_inner))
        self._k_apply_increment(self.x)
        return work

    def _measure(self) -> None:
        self._eval_R()
        if self._mode == _PROVIDER:
            self._eval_provider()
        self.dot_into(self._acc["rr"], self.F, self.F)
        self.dot_into(self._acc["dudu"], self.du, self.du)
        self.dot_into(self._acc["uu"], self.x, self.x)
        self.dot_into(self._acc["dup"], self.du_prev, self.du)
        if self._mode == _LINEAR_C:
            self.dot_into(self._acc["cdu"], self._c, self.du)
        if self._monitor is not None:
            self._monitor(self._acc["mon"])
        self._k_check(self._mode, int(self._monitor is not None))

    def _merit(self, blk: list[float]) -> float:
        """Scaled bordered residual ``sqrt((|R|/tol)^2 + (g/g_tol)^2)`` (see CorrectorLineSearch)."""
        par = self._par_host
        ds = float(par[_P_DS])
        tol = max(float(par[_P_TOL]), 1e-300)
        if self._mode == _SPHERICAL:
            g_tol = float(par[_P_TOLC]) * ds * ds
        else:
            g_tol = float(par[_P_TOLC]) * abs(ds)
        g_tol = max(g_tol, 1e-300)
        rr, g = blk[_R2], blk[_G]
        if not (math.isfinite(rr) and math.isfinite(g) and rr >= 0.0):
            return math.inf
        return math.sqrt(rr / (tol * tol) + (g / g_tol) ** 2)

    def _correct(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "corrector_iters": 0,
            "krylov_iters": 0,
            "krylov_failures": 0,
            "converged": False,
            "failure": None,
            "corrector_residuals": [],
            "dlam_pred": None,
            # True for a failure of the predictor that a smaller ds cannot cure.
            "final": False,
            # Largest |R| / max(|R_0|, tol) of the unconverged iterates (1 = no growth).
            "residual_growth": 1.0,
        }
        mode = self._mode
        spherical_closure = self.corrector == "spherical" and mode == _SPHERICAL
        ls = self.line_search
        # True while the line search governs the steps: from the start under "always", from
        # the first detected cycle under "on_cycle" (full steps, as without it, before that).
        engaged = ls is not None and ls.engage == "always"
        if ls is not None:
            rec["line_search_backtracks"] = 0
            rec["line_search_cycles"] = 0
            rec["line_search_engaged_at"] = 0 if engaged else None
            rec["line_search_alphas"] = []
            merits: list[float] = []  # accepted merits (nonmonotone reference window)
            cycles = CycleDetector(ls.cycle_window, ls.cycle_rtol)
            # First trial length of the next iteration: cut by cycle_damping at each detected
            # cycle, grown back by the same factor (to 1) after a first trial that is kept.
            alpha_first = 1.0
        # Line search state: the trial being measured is ``alpha`` of the stored step from a
        # base of merit ``base`` (None: no step taken yet, the measured state is accepted).
        alpha = 1.0
        base: float | None = None
        backtracks = 0
        blk: list[float] = []
        it = 0
        while True:
            self._measure()
            blk = self._read_block()  # the single sync of this iteration
            if it == 0 and base is None:
                # Nothing has corrected the increment yet, so this is the predictor's value.
                rec["dlam_pred"] = blk[_DLAM]
            r_norm = (
                math.sqrt(blk[_R2])
                if (math.isfinite(blk[_R2]) and blk[_R2] >= 0.0)
                else float("nan")
            )
            trial = ls is not None and base is not None
            # The first trial of each iteration (and the predictor): the residual pattern of the
            # undamped Newton map. A repeat caps the first length of later iterations.
            if ls is not None and backtracks == 0 and cycles.observe(r_norm):
                alpha_first *= ls.cycle_damping
                rec["line_search_cycles"] += 1
                self.line_search_cycles += 1
                if not engaged:
                    engaged = True
                    rec["line_search_engaged_at"] = it
            # A trial whose residual is not finite is shortened, not failed (line search only):
            # the closure flags (inner, pivot, non-finite ddlam) skip the update, so the state
            # is then the finite base and those flags fail the attempt below as before.
            bad_trial = (
                trial
                and blk[_INNER] == 0.0
                and blk[_PIVOT] == 0.0
                and not (math.isfinite(blk[_R2]) and math.isfinite(blk[_G]))
            )
            if not bad_trial:
                if not trial:
                    rec["corrector_residuals"].append(r_norm)
                if blk[_INNER] != 0.0 or blk[_NONFINITE] != 0.0 or blk[_PIVOT] != 0.0:
                    if trial:
                        rec["corrector_residuals"].append(r_norm)
                    if blk[_INNER] != 0.0:
                        rec["failure"] = "inner_solve_failed"
                        rec["final"] = it == 0
                    elif blk[_NONFINITE] != 0.0:
                        rec["failure"] = "nonfinite"
                    else:
                        rec["failure"] = "singular_bordered_pivot"
                        # Before any correction the flag is the predictor's, and its pivot is
                        # taken at the start state: it is the same for every ds.
                        rec["final"] = it == 0
                    break
                if blk[_CONVERGED] != 0.0:
                    if trial:
                        rec["corrector_residuals"].append(r_norm)
                        rec["line_search_alphas"].append(alpha)
                    rec["converged"] = True
                    break
            if trial:
                merit = math.inf if bad_trial else self._merit(blk)
                reference = nonmonotone_reference(merits[-ls.nonmonotone_window :], base)
                if not armijo_accepts(merit, reference, alpha, ls.c1):
                    if backtracks >= ls.max_backtracks:
                        rec["corrector_residuals"].append(r_norm)
                        rec["failure"] = "line_search_failed"
                        break
                    shorter = next_step_length(alpha, base, merit, ls.rho, ls.interp)
                    self._k_retreat(self.x, alpha - shorter)
                    alpha = shorter
                    backtracks += 1
                    rec["line_search_backtracks"] += 1
                    self.line_search_backtracks += 1
                    continue
                rec["corrector_residuals"].append(r_norm)
                rec["line_search_alphas"].append(alpha)
                if backtracks == 0:
                    alpha_first = min(1.0, alpha_first / ls.cycle_damping)
            # Residual guard: |R| against its predictor value, floored at the tolerance.
            growth = r_norm / max(rec["corrector_residuals"][0], self._tol, 1e-300)
            if growth > rec["residual_growth"]:
                rec["residual_growth"] = growth
            if growth > self.max_residual_growth:
                rec["failure"] = "residual_growth"
                break
            if it == self.max_corrector_iters:
                rec["failure"] = "max_corrector_iters"
                break
            rec["corrector_iters"] = it + 1
            work = self._solve_ab(need_a=True)
            rec["krylov_iters"] += work["krylov_iters"]
            rec["krylov_failures"] += work["krylov_failures"]
            if self._fail_inner and work["krylov_failures"]:
                rec["failure"] = "inner_solve_failed"
                break
            self.dot_into(self._acc["bb"], self.b_dir, self.b_dir)
            if mode == _SPHERICAL:
                self.dot_into(self._acc["dua"], self.du, self.a_dir)
                self.dot_into(self._acc["dub"], self.du, self.b_dir)
            elif mode == _LINEAR_C:
                self.dot_into(self._acc["ca"], self._c, self.a_dir)
                self.dot_into(self._acc["cb"], self._c, self.b_dir)
            elif mode == _PROVIDER:
                self.dot_into(self._acc["ca"], self._provider_grad, self.a_dir)
                self.dot_into(self._acc["cb"], self._provider_grad, self.b_dir)
            if spherical_closure:
                # w = Du + a (scratch in rhs)
                self.copy(self.rhs, self.du)
                self.axpy(self.rhs, 1.0, self.a_dir)
                self.dot_into(self._acc["ww"], self.rhs, self.rhs)
                self.dot_into(self._acc["wb"], self.rhs, self.b_dir)
                self.dot_into(self._acc["duw"], self.du, self.rhs)
            self._k_closure(mode, spherical_closure, int(self._fail_inner))
            if not engaged:
                self._k_update(self.x)
            else:
                base = self._merit(blk)
                merits.append(base)
                alpha = alpha_first
                backtracks = 0
                if alpha == 1.0:
                    # The full step through the same kernel as without a line search (bit for
                    # bit), then the step itself kept for a retreat.
                    self._k_update(self.x)
                    self._k_store_step()
                else:
                    self._k_update_scaled(self.x, alpha)
            it += 1
        rec["block"] = blk
        rec["residual_norm"] = rec["corrector_residuals"][-1]
        rec["constraint_residual"] = blk[_G]
        rec["spherical_fallbacks"] = int(blk[_FALLBACK])
        return rec

    def _refuse_reentry(self, entry: str) -> None:
        """Refuse a call of ``step`` / ``solve`` from inside a running one, before any state is touched.

        A callback of a step (residual, tangent, provider, controller, transaction) or of a
        solve (accept / stop callback) that entered the solver again would overwrite the saved
        start state, the previous increment and the counters the running call restores.
        """
        if self._in_step or self._in_solve:
            running = "step()" if self._in_step else "solve()"
            raise RuntimeError(
                f"ArcLengthSolver.{entry}() re-entered from a callback of a running {running}; "
                "a solver runs one step at a time"
            )
        if self._in_secant:
            raise RuntimeError(
                f"ArcLengthSolver.{entry}() inside secant_state(): the state is the secant "
                "prediction, not an accepted base, and the probe's backups would be overwritten"
            )

    def step(
        self,
        x,
        F,
        ds: float,
        *,
        tol: float = 1e-8,
        tol_constraint: float = 1e-10,
        ds_min: float = 0.0,
        direction: float = 1.0,
        step_idx: int = 0,
        transaction: StepTransaction | None = None,
    ) -> dict[str, Any]:
        """One arc-length step; see :meth:`_step`.

        Raises ``RuntimeError`` before touching any state when called from a callback of a
        running :meth:`step` or :meth:`solve` of the same solver.
        """
        self._refuse_reentry("step")
        return self._step(
            x,
            F,
            ds,
            tol=tol,
            tol_constraint=tol_constraint,
            ds_min=ds_min,
            direction=direction,
            step_idx=step_idx,
            transaction=transaction,
        )

    def _step(
        self,
        x,
        F,
        ds: float,
        *,
        tol: float = 1e-8,
        tol_constraint: float = 1e-10,
        ds_min: float = 0.0,
        direction: float = 1.0,
        step_idx: int = 0,
        transaction: StepTransaction | None = None,
    ) -> dict[str, Any]:
        """One arc-length step with cut-backs from the converged state in ``x`` / :attr:`lam`.

        ``x`` and :attr:`lam` are back at their start values after every failed or
        refused attempt, when the step fails, and when a callback raises (the
        exception is passed on). A ``ds`` below ``ds_min`` or not positive returns
        ``"ds_below_min"`` before anything is written.

        A converged attempt goes to the controller's ``reject`` hook and then to
        ``transaction.check``; a refusal by either counts as a cut-back.
        ``transaction`` (see :class:`~tisolvers.nonlinear.path.StepTransaction`)
        gets ``begin`` before the first attempt, ``rollback`` after each failed or
        refused attempt and after an exception, and ``commit`` when the step is
        accepted. The solver records the accepted increment before ``commit`` and
        keeps the one it replaces until ``commit`` has returned. An exception from
        ``begin``, from that recording or from ``commit`` is treated like one from
        an attempt: the step is not accepted, ``rollback`` runs, and the next step
        predicts from the increment of the last accepted one.

        A predictor that fails for a reason no shorter step can cure (a refused
        tangent solve, or a singular pivot of the linear constraint, both taken at
        the start state) ends the step after one attempt.
        Prefer :meth:`solve`, which drives this and applies :meth:`next_ds`.
        """
        record: dict[str, Any] = {
            "step": step_idx,
            "accepted": False,
            "cutbacks": 0,
            "krylov_iters": 0,
            "krylov_failures": 0,
            "failure": None,
            "last_failure": None,
            "host_transfers": 0,
        }
        ds_used = float(ds)
        record["ds"] = ds_used
        if ds_used < ds_min or ds_used <= 0.0:
            record["failure"] = "ds_below_min"
            return record

        # Set before the first write: a callback entering step() or solve() again is refused.
        self._in_step = True
        try:
            return self._step_body(
                record, x, F, ds_used, tol, tol_constraint, ds_min, direction, step_idx, transaction
            )
        finally:
            self._in_step = False

    def _step_body(
        self, record, x, F, ds_used, tol, tol_constraint, ds_min, direction, step_idx, transaction
    ) -> dict[str, Any]:
        self.x = x
        self.F = F
        # The start state is saved once: every attempt of this step returns to it.
        self.copy(self.x_start, x)
        self._k_save_lam_start()
        if step_idx == 0:
            self._k_reset_history()
            self.zero_fields(self.du_prev)
            self._growth_ref = None
            self._has_prev = False
            self._provider_prev = None
        self._tol = float(tol)
        if self._mode == _LINEAR_C:
            # |c| is rooted here, once, and stored. The pivot floors multiply it by a
            # second root; a root of the product c.c b.b would overflow first, and inside
            # one kernel fast math may merge two roots back into that form.
            self.dot_into(self._acc["cnorm"], self._c, self._c)
            self._k_root(self._acc["cnorm"])
        # Host copy of the parameter block in the reduction dtype. Each attempt uploads it
        # whole, in one write; only the arc length differs between attempts.
        par = np.zeros(_NPAR, dtype=np.float64 if self._reduce_dtype == ti.f64 else np.float32)
        par[_P_PSI] = self.psi
        par[_P_CLAM] = self._c_lam
        par[_P_TOL] = tol
        par[_P_TOLC] = tol_constraint
        par[_P_FLOOR] = self.pivot_floor
        sign = 1.0 if direction >= 0.0 else -1.0
        transfers0 = self.host_transfers

        # True while the transaction has a begin or an attempt that no rollback has answered.
        attempt_open = True
        committed = False
        # True once the previous increment has been copied aside for the acceptance.
        history_kept = False
        provider_kept = (self._provider_prev, self._has_prev)
        # The step's first arc length (the base of the secant scale without a known measure).
        ds_first = ds_used
        try:
            if transaction is not None:
                transaction.begin()
            while True:
                attempt_open = True
                # A failed predictor has no corrector diagnostics of its own.
                for key in (
                    "corrector_iters",
                    "corrector_residuals",
                    "residual_norm",
                    "constraint_residual",
                ):
                    record.pop(key, None)
                self._k_begin_attempt()
                par[_P_DS] = ds_used
                if self._mode == _PROVIDER:
                    # Continuing secant: ds over the measure the last increment reached. Not
                    # known (no previous_measure at the switch): the whole last increment for
                    # the step's first ds, scaled with the cut-backs from there.
                    prev = self._provider_prev
                    par[_P_SEC] = ds_used / prev if prev is not None else ds_used / ds_first
                self.par.from_numpy(par)
                self._par_host = par
                record["ds"] = ds_used
                # A failure that a smaller ds cannot cure ends the step without cut-backs.
                final = False
                begin_attempt = getattr(transaction, "begin_attempt", None)
                if begin_attempt is not None:
                    begin_attempt(ds_used)
                pred = self._predict(sign, step_idx)
                record["krylov_iters"] += pred["krylov_iters"]
                record["krylov_failures"] += pred["krylov_failures"]
                converged = False
                if pred["failed"]:
                    failure = pred.get("failure", "inner_solve_failed")
                    final = True
                else:
                    corr = self._correct()
                    blk = corr["block"]
                    record["krylov_iters"] += corr["krylov_iters"]
                    record["krylov_failures"] += corr["krylov_failures"]
                    record["corrector_iters"] = corr["corrector_iters"]
                    record["corrector_residuals"] = corr["corrector_residuals"]
                    record["spherical_fallbacks"] = corr["spherical_fallbacks"]
                    record["residual_norm"] = corr["residual_norm"]
                    record["constraint_residual"] = corr["constraint_residual"]
                    record["tangent_sign"] = blk[_TSIGN]
                    record["dlam_pred"] = corr["dlam_pred"]
                    record["residual_growth"] = corr["residual_growth"]
                    if "line_search_backtracks" in corr:
                        # Summed over the attempts of the step (cost); the lengths of the last.
                        for key in ("line_search_backtracks", "line_search_cycles"):
                            record[key] = record.get(key, 0) + corr[key]
                        record["line_search_alphas"] = corr["line_search_alphas"]
                        record["line_search_engaged_at"] = corr["line_search_engaged_at"]
                        # Attempts of the step in which the search governed any step.
                        record["line_search_engaged_attempts"] = record.get(
                            "line_search_engaged_attempts", 0
                        ) + int(corr["line_search_engaged_at"] is not None)
                    converged = corr["converged"]
                    failure = corr["failure"]
                    final = corr["final"]
                if converged:
                    if self._mode == _PROVIDER:
                        record["constraint_measure"] = blk[_G] + ds_used
                    record["dlam"] = blk[_DLAM]
                    record["lam"] = blk[_LAM]
                    record["u_norm"] = math.sqrt(max(blk[_U2], 0.0))
                    record["du_norm"] = math.sqrt(max(blk[_DU2], 0.0))
                    if self._monitor is not None:
                        record["monitor"] = blk[_MON]
                    # cos of the angle between previous and current increments; None on step 0.
                    cur2 = blk[_DU2] + self.psi**2 * blk[_DLAM] ** 2
                    record["turn_cos"] = (
                        blk[_TURN] / math.sqrt(blk[_PN2] * cur2)
                        if blk[_PN2] > 0.0 and cur2 > 0.0
                        else None
                    )
                    reason = self._guard(record, blk, par)
                    if reason is None:
                        reason = self._reject(record)
                    if reason is None and transaction is not None:
                        verdict = transaction.check(record)
                        if verdict:
                            reason = verdict if isinstance(verdict, str) else "rejected"
                    if reason is None:
                        record["accepted"] = True
                        record["host_transfers"] = self.host_transfers - transfers0
                        # The solver accepts first and stays reversible: the previous
                        # increment is copied aside before it is replaced, and the start
                        # state is still saved. If the acceptance or the commit raises, the
                        # handler below puts both back and rolls the transaction back, so
                        # the application never keeps a step the caller got an exception for.
                        self._k_keep_history()
                        history_kept = True
                        self._k_accept()
                        self._has_prev = True
                        self._provider_prev = (
                            record["constraint_measure"] if self._mode == _PROVIDER else None
                        )
                        if transaction is not None:
                            transaction.commit(record)
                        committed = True
                        self._growth_ref = self._growth_key(ds_used, record["du_norm"])
                        break
                    record["last_failure"] = f"rejected:{reason}"
                    exhausted = f"step_rejected:{reason}"
                else:
                    # No candidate state: drop fields a refused earlier attempt may have left.
                    for key in (
                        "dlam",
                        "lam",
                        "u_norm",
                        "du_norm",
                        "monitor",
                        "turn_cos",
                        "step_growth",
                        "measure_reversal",
                        "constraint_measure",
                    ):
                        record.pop(key, None)
                    record["last_failure"] = failure
                    if final and failure == "inner_solve_failed":
                        exhausted = "predictor_failed:inner_solve"
                    elif final and failure == "trial_needs_secant":
                        exhausted = "predictor_failed:trial_needs_secant"
                    else:
                        exhausted = f"corrector_failed:{failure}"
                self.copy(x, self.x_start)
                self._k_restore_lam()
                attempt_open = False
                if transaction is not None:
                    transaction.rollback(record)
                if final or record["cutbacks"] >= self.max_cutbacks:
                    record["failure"] = exhausted
                    break
                record["cutbacks"] += 1
                ds_used = self._cutback_ds(record, ds_used)
                if ds_used < ds_min or ds_used <= 0.0:
                    record["failure"] = "ds_below_min"
                    break
        except BaseException as exc:
            # Once commit has returned the step stands; nothing is undone after it.
            if not committed:
                record["accepted"] = False
                if history_kept:
                    self._k_undo_accept()
                    self._provider_prev, self._has_prev = provider_kept
                self.copy(x, self.x_start)
                self._k_restore_lam()
                if attempt_open and transaction is not None:
                    record["last_failure"] = f"exception:{type(exc).__name__}"
                    transaction.rollback(record)
            raise
        record["ds"] = ds_used
        record["host_transfers"] = self.host_transfers - transfers0
        return record

    def next_ds(
        self, record: Mapping[str, Any], ds: float, *, ds_min: float, ds_max: float
    ) -> float:
        """Arc length for the step after an accepted one.

        The step controller's value for the accepted ``record`` and the ``ds`` it
        used, kept in ``[ds_min, ds_max]``. :meth:`solve` applies the same rule.
        """
        return min(max(self._next_ds(record, ds), ds_min), ds_max)

    def solve(
        self,
        x,
        F,
        *,
        lam0: float = 0.0,
        ds0: float,
        max_steps: int = 100,
        tol: float = 1e-8,
        tol_constraint: float = 1e-10,
        lam_min: float = -math.inf,
        lam_max: float = math.inf,
        ds_min: float | None = None,
        ds_max: float | None = None,
        direction: float = 1.0,
        accept_callback: Callable[[dict[str, Any]], None] | None = None,
        stop_callback: Callable[[dict[str, Any]], bool] | None = None,
        history: Literal["summary", "full", "none"] = "summary",
        verbose: bool = False,
        transaction: StepTransaction | None = None,
    ) -> dict[str, Any]:
        """Trace the equilibrium path from ``(x, lam0)`` with adaptive arc length.

        Args:
            ds0: initial arc length, in units of ``|u|``.
            tol: absolute corrector tolerance on ``|R|``; ``tol_constraint`` bounds
                ``|g| / ds^2`` (``|g| / ds`` under a linear constraint).
            lam_min, lam_max: stop with ``"lambda_bound"`` once a step lands outside.
            ds_min, ds_max: defaults ``ds0 * ds_shrink**max_cutbacks`` and ``4 * ds0``.
            direction: sign of the first predictor's ``dlambda``.
            accept_callback / stop_callback: get each accepted full record; the
                latter returns ``True`` to stop.
            history: ``"summary"`` / ``"full"`` / ``"none"`` records kept (host memory only).
            transaction: passed to every :meth:`step`.

        Returns:
            dict with ``status`` (``max_steps``, ``lambda_bound``, ``stopped``,
            ``failed``), ``reason``, ``n_steps``, ``lam``, ``ds``, per-step histories,
            ``limit_points`` ``[(step, lam)]``, ``turning_points``, ``history``,
            work totals, ``restart_escalations`` and ``effective_restart`` (the inner
            GMRES / FGMRES cycle at the end, ``None`` for other inner solvers).

        Raises ``RuntimeError`` before touching any state when called from a callback of a
        running :meth:`step` or :meth:`solve` of the same solver.
        """
        self._refuse_reentry("solve")
        self._in_solve = True
        try:
            return self._solve_body(
                x,
                F,
                lam0=lam0,
                ds0=ds0,
                max_steps=max_steps,
                tol=tol,
                tol_constraint=tol_constraint,
                lam_min=lam_min,
                lam_max=lam_max,
                ds_min=ds_min,
                ds_max=ds_max,
                direction=direction,
                accept_callback=accept_callback,
                stop_callback=stop_callback,
                history=history,
                verbose=verbose,
                transaction=transaction,
            )
        finally:
            self._in_solve = False

    def _solve_body(
        self,
        x,
        F,
        *,
        lam0: float = 0.0,
        ds0: float,
        max_steps: int = 100,
        tol: float = 1e-8,
        tol_constraint: float = 1e-10,
        lam_min: float = -math.inf,
        lam_max: float = math.inf,
        ds_min: float | None = None,
        ds_max: float | None = None,
        direction: float = 1.0,
        accept_callback: Callable[[dict[str, Any]], None] | None = None,
        stop_callback: Callable[[dict[str, Any]], bool] | None = None,
        history: Literal["summary", "full", "none"] = "summary",
        verbose: bool = False,
        transaction: StepTransaction | None = None,
    ) -> dict[str, Any]:
        """Body of :meth:`solve` (re-entry refused and flagged by the caller)."""
        if not (math.isfinite(ds0) and ds0 > 0.0):
            raise ValueError(f"ds0 must be finite and positive; got {ds0}")
        if history not in _HISTORY_MODES:
            raise ValueError(f"history must be one of {_HISTORY_MODES}; got {history!r}")
        self.x = x
        self.F = F
        self.finalize()
        self.linear_solver.finalize()
        if hasattr(self.linear_solver, "reset_effective_restart"):
            self.linear_solver.reset_effective_restart()
        self.residual_evaluations = 0
        self.jvp_calls = 0
        self.load_derivative_calls = 0
        self.restart_escalations = 0
        self.host_transfers = 0

        ds_min = ds0 * self.ds_shrink**self.max_cutbacks if ds_min is None else float(ds_min)
        ds_max = 4.0 * ds0 if ds_max is None else float(ds_max)
        if not ds_min <= ds_max:
            raise ValueError(f"ds_min must not exceed ds_max; got {ds_min} > {ds_max}")
        ds = float(ds0)
        self._k_set_scalar(self.lam, float(lam0))

        def keep(rec: dict[str, Any]) -> dict[str, Any] | None:
            if history == "full":
                return rec
            if history == "summary":
                out = {k: rec[k] for k in _SUMMARY_KEYS if k in rec}
                if out.get("failure") is None:
                    out.pop("failure", None)  # only a failed step carries it
                return out
            return None

        records: list[dict[str, Any]] = []
        prev_kept: dict[str, Any] | None = None
        recorder = PathRecorder()
        u_hist: list[float] = []
        mon_hist: list[float] = []
        totals = {
            "total_corrector_iters": 0,
            "total_krylov_iters": 0,
            "total_cutbacks": 0,
        }
        lam_last = float(lam0)

        status, reason = "max_steps", f"{max_steps} steps accepted"
        for k in range(max_steps):
            rec = self._step(
                x,
                F,
                ds,
                tol=tol,
                tol_constraint=tol_constraint,
                ds_min=ds_min,
                direction=direction,
                step_idx=k,
                transaction=transaction,
            )
            totals["total_corrector_iters"] += rec.get("corrector_iters", 0)
            totals["total_krylov_iters"] += rec["krylov_iters"]
            totals["total_cutbacks"] += rec["cutbacks"]
            if not rec["accepted"]:
                kept = keep(rec)
                if kept is not None:
                    records.append(kept)
                status, reason = "failed", f"step {k}: {rec['failure']}"
                break
            lam_last = rec["lam"]

            # A limit point found by this step belongs to the previous state: step k's
            # predictor runs at state k-1. The recorder lists it; the kept row is marked here.
            n_limit = len(recorder.limit_points)
            recorder.add(rec)
            if len(recorder.limit_points) > n_limit and prev_kept is not None:
                prev_kept["limit_point"] = True
            if self._monitor is not None:
                mon_hist.append(rec["monitor"])

            prev_kept = keep(rec)
            if prev_kept is not None:
                records.append(prev_kept)
            u_hist.append(rec["u_norm"])
            if verbose:
                print(
                    f"arc step {k}: lam = {rec['lam']:.6e}, |u| = {rec['u_norm']:.6e}, "
                    f"ds = {rec['ds']:.3e}, dlam = {rec['dlam']:+.3e}, "
                    f"its = {rec['corrector_iters']}, cutbacks = {rec['cutbacks']}, "
                    f"turn = {rec['turning']}"
                )
            if accept_callback is not None:
                accept_callback(rec)

            # The controller sees host values only; the driver owns the bounds.
            ds = self.next_ds(rec, rec["ds"], ds_min=ds_min, ds_max=ds_max)

            if rec["lam"] < lam_min or rec["lam"] > lam_max:
                status, reason = (
                    "lambda_bound",
                    f"lam = {rec['lam']:.6e} left [{lam_min}, {lam_max}]",
                )
                break
            if stop_callback is not None and stop_callback(rec):
                status, reason = "stopped", f"stop_callback at step {k}"
                break

        result: dict[str, Any] = {
            "status": status,
            "reason": reason,
            "n_steps": len(recorder.lam_history),
            "lam": lam_last,
            "ds": ds,
            "lam_history": recorder.lam_history,
            "u_norm_history": u_hist,
            "limit_points": recorder.limit_points,
            "turning_points": recorder.turning_points,
            "history": records,
            "residual_evaluations": self.residual_evaluations,
            "jvp_calls": self.jvp_calls,
            "load_derivative_calls": self.load_derivative_calls,
            "host_transfers": self.host_transfers,
            "restart_escalations": self.restart_escalations,
            "effective_restart": getattr(self.linear_solver, "restart", None),
            **totals,
        }
        if self._monitor is not None:
            result["monitor_history"] = mon_hist
        return result
