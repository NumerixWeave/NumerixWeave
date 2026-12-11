"""Jacobian-free Newton-Krylov for ``F(x) = 0`` on Taichi fields.

Entry point: :class:`NewtonKrylov` (GMRES/fused GMRES/FGMRES/BiCGSTAB/CG/MINRES inner solves,
Eisenstat-Walker forcing, Armijo backtracking, restart escalation). Rebuild
cadences: ``'per_newton'``, ``'per_step'`` (first iteration of a step) or
``'every_N_iters:<N>'``; the preconditioner's must be no finer than the tangent's.
"""

import math
from collections.abc import Callable
from typing import Any, Literal

import taichi as ti

from ..linear import LinearSolverBase, PreconditionerBase
from ..utils.collective import refuse_distributed_inner_solver
from .base import NonlinearBase, NonlinLayout

FREQ_PER_NEWTON: str = "per_newton"

FREQ_PER_STEP: str = "per_step"

FREQ_EVERY_N: str = "every_N_iters"

# per_step is treated as period +inf when comparing coarseness.
_PERIOD_INF: float = float("inf")

#: Values of ``method`` that select the inner Krylov solver NewtonKrylov builds itself.
KRYLOV_METHODS: tuple[str, ...] = ("gmres", "gmres_fused", "fgmres", "bicgstab", "cg", "minres")

# Inner-solver ``info`` codes that mean breakdown: 2 (CG/PCG, BiCGSTAB, GMRES variants),
# 3 / 4 (MINRES: gamma or beta collapse) and -2 (MINRES: r.M^-1 r <= 0 at the start).
_INNER_BREAKDOWN_INFO = frozenset({2, 3, 4, -2})

# A step shorter than this times max(1, ||x||) is below the resolution of x (about 45 f64
# ulps of ||x||): most entries of x do not change. It marks a null Newton direction and is
# the shortest step the line search will try.
_STEP_RESOLUTION_RTOL = 1e-14

# A Newton iteration whose inner solve converged but that leaves ``||F_new|| >= 0.5 ||F_old||``
# made no progress: near a root an inexact Newton step contracts by about its forcing term.
_FLOOR_PROGRESS_RATIO = 0.5

#: Default ``C`` of the residual round-off floor ``C * eps * S`` (see ``set_residual_scale``).
DEFAULT_RESIDUAL_FLOOR_FACTOR = 64.0

_GMRES_WORK_COUNT_KEYS = (
    "arnoldi_operator_applications",
    "true_residual_verification_applications",
    "estimated_pass_true_fail_events",
    "residual_replacement_restarts",
    "singular_pivot_rejections",
)


def _empty_gmres_work() -> dict[str, int | float | None]:
    """Zeroed Newton-level linear work ledger (inner-solver counts plus restart escalations)."""
    work: dict[str, int | float | None] = dict.fromkeys(_GMRES_WORK_COUNT_KEYS, 0)
    work.update(
        final_true_residual=float("nan"),
        acceptance_threshold=float("nan"),
        restart_escalations=0,
        effective_restart=None,
    )
    return work


def _accumulate_gmres_work(target: dict, source: dict | None) -> None:
    if not source:
        return
    for key in _GMRES_WORK_COUNT_KEYS:
        target[key] += int(source.get(key, 0))
    target["final_true_residual"] = float(source.get("final_true_residual", float("nan")))
    target["acceptance_threshold"] = float(source.get("acceptance_threshold", float("nan")))
    # Escalation fields exist only in NewtonKrylov's own ledgers.
    target["restart_escalations"] = int(target.get("restart_escalations", 0) or 0) + int(
        source.get("restart_escalations", 0) or 0
    )
    if source.get("effective_restart") is not None:
        target["effective_restart"] = int(source["effective_restart"])
    else:
        target.setdefault("effective_restart", None)


def _parse_freq(spec: str) -> tuple[str, float]:
    """``(kind, period)`` from a freq spec: ``per_newton`` -> 1, ``per_step`` -> inf, ``every_N_iters:N`` -> N.

    ``every_N_iters:1`` normalises to ``per_newton``. Raises ``ValueError`` on
    anything else or ``N <= 0``.
    """
    if spec is None:
        raise ValueError(
            "freq spec must be a string, got None. "
            "Valid values: 'per_newton', 'per_step', 'every_N_iters:<N>'"
        )
    if not isinstance(spec, str):
        raise ValueError(
            f"freq spec must be a string, got {type(spec).__name__!r}. "
            "Valid values: 'per_newton', 'per_step', 'every_N_iters:<N>'"
        )
    spec = spec.strip()
    if not spec:
        raise ValueError(
            "freq spec must not be empty. "
            "Valid values: 'per_newton', 'per_step', 'every_N_iters:<N>'"
        )

    if spec == FREQ_PER_NEWTON:
        return (FREQ_PER_NEWTON, 1.0)

    if spec == FREQ_PER_STEP:
        return (FREQ_PER_STEP, _PERIOD_INF)

    if spec.startswith("every_N_iters:"):
        raw_n = spec[len("every_N_iters:") :]
        try:
            n = int(raw_n)
        except ValueError as exc:
            raise ValueError(
                f"freq spec 'every_N_iters:<N>' requires an integer N, "
                f"got {raw_n!r} in spec {spec!r}"
            ) from exc
        if n <= 0:
            raise ValueError(
                f"freq spec 'every_N_iters:<N>' requires N > 0, got N={n} in spec {spec!r}"
            )
        # N=1 is per_newton; canonicalise to one representation.
        if n == 1:
            return (FREQ_PER_NEWTON, 1.0)
        return (FREQ_EVERY_N, float(n))

    raise ValueError(
        f"Unknown freq spec {spec!r}. Valid values: 'per_newton', 'per_step', 'every_N_iters:<N>'"
    )


def _validate_freq_coarseness(
    tangent_spec: str,
    precond_spec: str,
) -> None:
    """Raise ``ValueError`` if the preconditioner period is shorter than the tangent's."""
    _, tangent_period = _parse_freq(tangent_spec)
    _, precond_period = _parse_freq(precond_spec)

    if precond_period < tangent_period:
        raise ValueError(
            f"Preconditioner freq {precond_spec!r} (period={precond_period}) "
            f"is finer than tangent freq {tangent_spec!r} (period={tangent_period}). "
            "The preconditioner must be rebuilt at equal or coarser cadence than the "
            "tangent. Valid fix: use a coarser precond freq (larger period) or set "
            "preconditioner_update_freq=None to mirror the tangent freq."
        )


#: Legacy absolute forward-difference step for f64 (close to sqrt(eps_f64) = 1.49e-8);
#: kept so f64 results stay bitwise-identical.
_F64_FINITE_DIFF_EPSILON = 1e-8


def _active_default_fp():
    """``default_fp`` of the active Taichi runtime (``ti.f64`` before ``ti.init``)."""
    try:
        return ti.lang.impl.current_cfg().default_fp
    except Exception:
        return ti.f64


def machine_epsilon(dtype) -> float:
    """Unit roundoff spacing ``eps`` of ``dtype`` (f64: 2**-52, f32: 2**-23, otherwise f16)."""
    if dtype == ti.f64:
        return 2.0**-52
    return 2.0**-23 if dtype == ti.f32 else 2.0**-10


def default_finite_diff_epsilon(dtype, n_dofs: int) -> float:
    """Default absolute FD step norm ``||x_+ - x||`` of the JVP for ``dtype``.

    f64 keeps the legacy ``1e-8``. Other dtypes use ``sqrt(eps(dtype)) * sqrt(n_dofs)``:
    the RMS per-entry perturbation is ``sqrt(eps)`` (about 3.5e-4 for f32), the textbook
    step for O(1) unknowns. An f64-sized 1e-8 step is below the f32 resolution of
    ``x ~ 1``, so the f32 JVP would be identically zero.
    """
    if dtype == ti.f64:
        return _F64_FINITE_DIFF_EPSILON
    eps_mach = 2.0**-23 if dtype == ti.f32 else 2.0**-10  # f32, else f16
    return math.sqrt(eps_mach) * math.sqrt(max(int(n_dofs), 1))


@ti.data_oriented
class NewtonKrylov(NonlinearBase):
    """Inexact Newton for ``F(x) = 0``: each step solves ``J(x_k) delta = -F(x_k)`` matrix-free."""

    def __init__(
        self,
        layout: NonlinLayout,
        dtype=None,
        reduction_mode: str = "kahan",
        method: Literal["gmres", "gmres_fused", "fgmres", "bicgstab", "cg", "minres"] = "gmres",
        linear_solver: LinearSolverBase | None = None,
        jac_vec_product: Callable | None = None,
        finite_diff_epsilon: float | None = None,
        line_search: bool = True,
        armijo_c1: float = 1e-4,
        armijo_rho: float = 0.5,
        ls_interp: Literal["halving", "quadratic"] = "quadratic",
        ls_nonmonotone_M: int = 1,
        armijo_c1_adapt: bool = False,
        armijo_c1_min: float = 1e-8,
        armijo_c1_max: float = 0.5,
        max_ls_iters: int = 10,
        eta_choice: Literal["constant", "eisenstat_walker"] = "eisenstat_walker",
        eta_constant: float = 1e-4,
        eta_initial: float = 0.5,
        krylov_maxiter: int = 100,
        krylov_restart: int = 30,
        krylov_restart_max: int | None = None,
        krylov_stall_ratio: float | None = 0.5,
        preconditioner: PreconditionerBase | None = None,
        tangent_update_freq: str = "per_newton",
        preconditioner_update_freq: str | None = None,
        name: str = "NewtonKrylov",
        *,
        reductions=None,
        residual_floor_factor: float = DEFAULT_RESIDUAL_FLOOR_FACTOR,
    ):
        """Configure the solver; unlisted arguments are the knobs their names say.

        Args:
            dtype: unknown/residual dtype; ``None`` follows the active ``default_fp``.
            method: inner Krylov solver built when ``linear_solver`` is not given (one of
                :data:`KRYLOV_METHODS`). ``gmres_fused`` allocates its basis at the requested restart
                with no escalation headroom. ``minres`` needs a symmetric Jacobian and, if preconditioned, a
                preconditioner with a true metric (``has_metric()``); see :meth:`step`.
            jac_vec_product: ``(out, v)`` computing ``J v``; default forward FD.
            finite_diff_epsilon: norm of the forward-difference perturbation;
                ``None`` takes :func:`default_finite_diff_epsilon` (f64: ``1e-8``;
                f32: ``sqrt(eps_f32) * sqrt(n_dofs)``). An explicit value wins.
            ls_interp: ``'quadratic'`` fits ``0.5 ||F(x + a delta)||^2`` with
                ``phi'(0) ~ -||F||^2`` and clamps to ``[0.1 a, 0.5 a]``;
                ``'halving'`` uses ``a *= armijo_rho``.
            armijo_c1_adapt: after each accepted step with ``r = ||F_new|| /
                ||F_old|| < 0.1`` halve ``c1`` (down to ``armijo_c1_min``); for
                ``r >= 0.5`` never exceed the constructor value. Reset every
                :meth:`solve` (see lesson L301).
            ls_nonmonotone_M: GLL window; ``M > 1`` accepts against the max of the
                last ``M`` norms, which can drift without a growth safeguard.
            eta_initial: first Eisenstat-Walker forcing term.
            krylov_restart_max: effective-restart ceiling; default
                ``max(krylov_restart, min(60, krylov_maxiter))``.
            krylov_stall_ratio: widen the restart for the next iteration when the
                inner solve ends ``info == 1`` with ``||F + J delta|| > ratio ||F||``;
                ``None`` disables it. A line-search rejection also retries with a
                wider restart. Escalation is reset each :meth:`solve`
                (see lesson L382).
            tangent_update_freq / preconditioner_update_freq: rebuild cadences;
                the latter defaults to the former and may not be finer.
            residual_floor_factor: ``C`` of the round-off floor ``C * eps * S`` of
                ``||F||``; read only when a scale ``S`` is registered with
                :meth:`set_residual_scale`.
        """
        if dtype is None:
            dtype = _active_default_fp()
        if linear_solver is not None:
            refuse_distributed_inner_solver(type(self).__name__, linear_solver)
        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=name,
            reductions=reductions,
        )

        self.method = method
        self.jac_vec_product_user = jac_vec_product
        if finite_diff_epsilon is None:
            n_dofs = self._total_elements * {
                "scalar": 1,
                "vector": int(self._vdim or 1),
                "matrix": int(self._mdim or 1) ** 2,
            }.get(self._kind, 1)
            finite_diff_epsilon = default_finite_diff_epsilon(self.dtype, n_dofs)
        self.finite_diff_epsilon = finite_diff_epsilon
        self.use_line_search = line_search
        self.armijo_c1 = armijo_c1
        # Baseline c1, restored at the start of every solve().
        self._armijo_c1_initial = armijo_c1
        self.armijo_rho = armijo_rho
        self.ls_interp = ls_interp
        self.ls_nonmonotone_M = max(1, int(ls_nonmonotone_M))
        self.armijo_c1_adapt = bool(armijo_c1_adapt)
        self.armijo_c1_min = float(armijo_c1_min)
        self.armijo_c1_max = float(armijo_c1_max)
        # Last M accepted ||F|| (GLL nonmonotone reference); reset per solve().
        self._F_history: list[float] = []
        self.max_ls_iters = max_ls_iters
        self.eta_choice = eta_choice
        self.eta_constant = eta_constant
        self.eta_initial = eta_initial
        self.krylov_maxiter = krylov_maxiter
        # Set by solve(); read by the Eisenstat-Walker oversolving guard.
        self._tol_current: float | None = None
        self.krylov_restart = krylov_restart
        # Effective-restart ceiling for stagnation recovery; the inner basis is
        # pre-allocated to it, clamped to GMRES's hard cap (100) and krylov_maxiter.
        if krylov_restart_max is None:
            krylov_restart_max = max(krylov_restart, min(60, krylov_maxiter))
        self.krylov_restart_max = max(krylov_restart, min(100, krylov_restart_max, krylov_maxiter))
        if krylov_stall_ratio is not None:
            krylov_stall_ratio = float(krylov_stall_ratio)
            if not math.isfinite(krylov_stall_ratio) or krylov_stall_ratio < 0.0:
                raise ValueError("krylov_stall_ratio must be finite and non-negative, or None")
        self.krylov_stall_ratio: float | None = krylov_stall_ratio
        residual_floor_factor = float(residual_floor_factor)
        if not math.isfinite(residual_floor_factor) or residual_floor_factor <= 0.0:
            raise ValueError("residual_floor_factor must be finite and positive")
        self.residual_floor_factor = residual_floor_factor
        self._residual_scale: Callable[[], float] | None = None

        self.preconditioner: PreconditionerBase | None = preconditioner

        self.tangent_update_freq: str = tangent_update_freq
        self.preconditioner_update_freq: str | None = preconditioner_update_freq

        self._tangent_freq: tuple[str, float] = _parse_freq(tangent_update_freq)

        if preconditioner_update_freq is None:
            self._precond_freq: tuple[str, float] = self._tangent_freq
        else:
            _validate_freq_coarseness(tangent_update_freq, preconditioner_update_freq)
            self._precond_freq = _parse_freq(preconditioner_update_freq)

        self._eval_residual: Callable[[], None] | None = None
        self._residual_failure_flags: tuple = ()

        # Optional fixed-schedule analytic JVP; FGMRES passes a device ``active`` mask.
        self.jac_vec_product_masked_user: Callable | None = None

        self._tangent_assembler: Callable[[], None] | None = None

        # Load-step counter across solve() calls (first solve() gives 0).
        self._step_idx: int = -1

        # Taichi allows one active FieldsBuilder: finalize ours before the child solver's.
        if linear_solver is None:
            self.finalize()
            self._create_linear_solver()
        else:
            self.linear_solver = linear_solver

        self.x = None
        self.F = None

    def _create_linear_solver(self):
        layout_spec = self.layout

        if self.method == "gmres":
            from ..linear.gmres import GMRESSolver

            self.linear_solver = GMRESSolver(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=self.krylov_restart,
                max_restart=self.krylov_restart_max,
                name=f"{self.name}_GMRES",
            )
        elif self.method == "fgmres":
            from ..linear.fgmres import FGMRESSolver

            self.linear_solver = FGMRESSolver(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=self.krylov_restart,
                max_restart=self.krylov_restart_max,
                name=f"{self.name}_FGMRES",
            )
        elif self.method == "bicgstab":
            from ..linear.bicgstab import BiCGSTABSolver

            self.linear_solver = BiCGSTABSolver(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                name=f"{self.name}_BiCGSTAB",
            )
        elif self.method == "gmres_fused":
            from ..linear.gmres import GMRESSolverFused

            self.linear_solver = GMRESSolverFused(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=self.krylov_restart,
                name=f"{self.name}_GMRESFused",
            )
        elif self.method == "minres":
            from ..linear.minres import MINRESSolver

            self.linear_solver = MINRESSolver(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                name=f"{self.name}_MINRES",
            )
        elif self.method == "cg":
            from ..linear.base import PreconditionerBase
            from ..linear.cg_pcg import CGPCGSolver

            self.linear_solver = CGPCGSolver(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                name=f"{self.name}_CG",
                use_precond=isinstance(self.preconditioner, PreconditionerBase),
            )
        else:
            raise ValueError(
                f"Unknown Krylov method: {self.method!r}; supported: {list(KRYLOV_METHODS)}"
            )

    def _attach_preconditioner(self) -> None:
        """Hand ``self.preconditioner`` to the inner solver.

        MINRES runs Lanczos in the ``M`` inner product and needs ``M x`` as well as
        ``M^-1 x``; a preconditioner whose ``apply_metric`` is the identity stub
        (``has_metric()`` False, e.g. block Jacobi, additive Schwarz, AMG) would give a
        wrong recurrence, so it is refused instead of run.
        """
        from ..linear.minres import MINRESSolver

        precond = self.preconditioner
        if isinstance(self.linear_solver, MINRESSolver):
            has_metric = getattr(precond, "has_metric", None)
            if not (callable(has_metric) and has_metric()):
                raise ValueError(
                    f"MINRES inner solve needs a preconditioner with a metric action "
                    f"(has_metric() True, e.g. DiagonalPreconditioner); got "
                    f"{type(precond).__name__}. Use no preconditioner, a diagonal one, "
                    f"or a non-MINRES inner solver."
                )
        self.linear_solver.set_preconditioner(precond)

    def _should_rebuild(
        self,
        kind: Literal["tangent", "precond"],
        iter_idx: int,
        step_idx: int,
    ) -> bool:
        """Whether the tangent or preconditioner should be rebuilt at ``iter_idx`` (no side effects).

        ``per_newton`` always, ``per_step`` at ``iter_idx == 0``, ``every_N_iters:N``
        when ``iter_idx % N == 0``.
        """
        if kind == "tangent":
            freq_kind, period = self._tangent_freq
        elif kind == "precond":
            freq_kind, period = self._precond_freq
        else:
            raise ValueError(f"kind must be 'tangent' or 'precond', got {kind!r}")

        if freq_kind == FREQ_PER_NEWTON:
            return True
        if freq_kind == FREQ_PER_STEP:
            return iter_idx == 0
        return iter_idx % int(period) == 0

    def allocate_workspace(self):
        self.delta = self.build_field("delta")

        self.F_temp = self.build_field("F_temp")
        self.x_temp = self.build_field("x_temp")

        self.x_trial = self.build_field("x_trial")
        self.F_trial = self.build_field("F_trial")

        self.place_fields(self.delta, self.F_temp, self.x_temp, self.x_trial, self.F_trial)

        # FD scaling state on device: 0 inactive/zero direction, 1 valid, -1 nonfinite.
        self._fd_norm_sq = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_fd_norm_sq")
        self._fd_step = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_fd_step")
        self._fd_inv_step = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_fd_inv_step")
        self._fd_state = ti.field(dtype=ti.i32, name=f"{self.name}_fd_state")
        self.builder.place(self._fd_norm_sq, self._fd_step, self._fd_inv_step, self._fd_state)

    def set_residual_failure_flags(self, flags: tuple) -> None:
        """Observe sticky device flags when reading the base or trial residual norm."""
        self._residual_failure_flags = flags

    def _residual_norm(self, field) -> float:
        if self._residual_failure_flags:
            return self.norm2_checked(field, self._residual_failure_flags)
        return self.norm2(field)

    def set_residual(self, eval_residual: Callable[[], None]):
        self._eval_residual = eval_residual

    def set_residual_scale(self, scale: Callable[[], float] | None) -> None:
        """Register the round-off scale of the residual, or ``None`` to drop it (the default).

        ``scale()`` returns ``S = ||a||_2`` for the residual of the last evaluation, where
        ``a_i`` is the sum of the absolute values of the terms summed into ``F_i`` (for a
        finite-element residual ``a_i = sum_e |f^e_i| + |f_ext_i|``), over the same entries
        as ``||F||``. Floating-point assembly loses about ``eps * a_i`` in ``F_i``, so
        ``||F||`` cannot be resolved below ``floor = residual_floor_factor * eps * S``.

        With a scale, :meth:`solve` ends with ``status='converged_at_floor'`` when an
        iteration whose inner solve converged (``krylov_info == 0``) fails to halve
        ``||F||`` (it stagnated below the resolution of ``x``, its line search was rejected,
        or it took a step at the noise level) and ``||F|| <= floor``. Neither condition
        alone is enough: a stall also happens above the floor, and the floor is an upper
        bound of the round-off, not a measurement of it. Without a scale nothing changes.
        """
        self._residual_scale = scale

    def set_jacobian_vector_product(
        self,
        jac_vec_product: Callable,
        *,
        masked_apply: Callable | None = None,
    ):
        """Set ``J v`` as ``(out, v)``; ``masked_apply(out, v, active)`` is the fixed-schedule variant.

        Stateful callbacks need ``masked_apply`` unless an inactive slot may call the
        ordinary one.
        """
        self.jac_vec_product_user = jac_vec_product
        self.jac_vec_product_masked_user = masked_apply

    @ti.kernel
    def _prepare_fd_step(self, active: ti.template(), epsilon: ti.template()):
        self._fd_state[None] = 0
        self._fd_step[None] = 0.0
        self._fd_inv_step[None] = 0.0
        if active[None] != 0:
            norm_sq = self._fd_norm_sq[None]
            invalid_norm = norm_sq < 0.0 or ti.math.isnan(norm_sq) or ti.math.isinf(norm_sq)
            if invalid_norm:
                self._fd_state[None] = -1
            elif norm_sq > 0.0:
                step = epsilon / ti.sqrt(norm_sq)
                # The perturbation is applied in ``self.dtype``; validate that representable step.
                field_step = ti.cast(step, self.dtype)
                field_inv_step = 1.0 / field_step
                if (
                    field_step == 0.0
                    or ti.math.isnan(field_step)
                    or ti.math.isinf(field_step)
                    or ti.math.isnan(field_inv_step)
                    or ti.math.isinf(field_inv_step)
                ):
                    self._fd_state[None] = -1
                else:
                    self._fd_step[None] = field_step
                    self._fd_inv_step[None] = field_inv_step
                    self._fd_state[None] = 1

    @ti.kernel
    def _perturb_for_fd(self, x: ti.template(), v: ti.template()):
        step = ti.cast(self._fd_step[None], self.dtype)
        for I in ti.grouped(x):
            if self._fd_state[None] == 1:
                x[I] += step * v[I]

    @ti.kernel
    def _finish_masked_fd_jvp(
        self,
        out: ti.template(),
        F_perturbed: ti.template(),
        F_base: ti.template(),
    ):
        state = self._fd_state[None]
        inv_step = ti.cast(self._fd_inv_step[None], self.dtype)
        for I in ti.grouped(out):
            if state == 1:
                out[I] = (F_perturbed[I] - F_base[I]) * inv_step
            elif state == 0:
                if ti.static(self._kind == "scalar"):
                    out[I] = ti.cast(0.0, self.dtype)
                elif ti.static(self._kind == "vector"):
                    out[I] = ti.Vector.zero(self.dtype, self._vdim)
                else:
                    out[I] = ti.Matrix.zero(self.dtype, self._mdim, self._mdim)
            else:
                out[I] = ti.cast(float("nan"), self.dtype)

    def _jacobian_vector_product_masked(self, out, v, active):
        """Fixed-schedule FGMRES JVP with device-side FD scaling.

        One residual evaluation per scheduled slot, inactive ones included; ``x`` and
        ``F`` are restored even if the callback raises.
        """
        self.jvp_calls = getattr(self, "jvp_calls", 0) + 1
        if self.jac_vec_product_user is not None:
            if self.jac_vec_product_masked_user is not None:
                self.jac_vec_product_masked_user(out, v, active)
            else:
                self.jac_vec_product_user(out, v)
            return

        eps = self.finite_diff_epsilon
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("finite_diff_epsilon must be finite and positive")

        self.dot_into(self._fd_norm_sq, v, v)
        self._prepare_fd_step(active, eps)

        # Save live x and F: the saved F is the FD baseline, saving one residual
        # evaluation per slot. Callbacks restore any application state they mutate.
        self.copy(self.x_trial, self.x)
        self.copy(self.F_trial, self.F)
        try:
            self._perturb_for_fd(self.x, v)
            self._eval_F()
            self.copy(self.F_temp, self.F)
            self._finish_masked_fd_jvp(out, self.F_temp, self.F_trial)
        finally:
            self.copy(self.x, self.x_trial)
            self.copy(self.F, self.F_trial)

    def set_tangent_assembler(self, assembler: Callable[[], None]) -> None:
        """Register a zero-arg tangent assembler, run in :meth:`step` under ``tangent_update_freq``."""
        self._tangent_assembler = assembler

    def _eval_F(self):
        assert self._eval_residual is not None, "Residual function not set"
        self.residual_evaluations = getattr(self, "residual_evaluations", 0) + 1
        self._eval_residual()

    def _eval_F_on_field(self, x_field, F_out):
        """Residual at ``x_field`` into ``F_out``; ``x`` is restored."""
        self.copy(self.x_temp, self.x)
        self.copy(self.x, x_field)
        self._eval_F()
        self.copy(F_out, self.F)
        self.copy(self.x, self.x_temp)

    def _jacobian_vector_product(self, out, v):
        """``J v`` by the user product or the forward difference ``(F(x + eps v) - F(x)) / eps``.

        ``eps = finite_diff_epsilon / ||v||``; ``x`` and ``F`` are restored.
        """
        self.jvp_calls = getattr(self, "jvp_calls", 0) + 1
        if self.jac_vec_product_user is not None:
            self.jac_vec_product_user(out, v)
        else:
            eps = self.finite_diff_epsilon
            if not math.isfinite(eps) or eps <= 0:
                raise ValueError("finite_diff_epsilon must be finite and positive")

            v_norm = self.norm2(v)
            # see lesson L261
            if not math.isfinite(v_norm):
                raise FloatingPointError("nonfinite finite-difference direction norm")
            if v_norm == 0:
                self.zero_fields(out)
                return
            eps = eps / v_norm
            if eps == 0 or not math.isfinite(1.0 / eps):
                raise FloatingPointError("unrepresentable finite-difference step")

            self.copy(self.x_trial, self.x)

            self.axpy(self.x, eps, v)

            self._eval_F()
            self.copy(self.F_temp, self.F)

            self.copy(self.x, self.x_trial)

            self._eval_F()

            self.axpby(out, 1.0 / eps, self.F_temp, -1.0 / eps, self.F)

    def _setup_linear_solver(self):

        def A_apply(out, v):
            self._jacobian_vector_product(out, v)

        from ..linear.fgmres import FGMRESSolver

        if isinstance(self.linear_solver, FGMRESSolver):

            def A_apply_masked(out, v, active):
                self._jacobian_vector_product_masked(out, v, active)

            self.linear_solver.set_operator(A_apply, masked_apply=A_apply_masked)
        else:
            self.linear_solver.set_operator(A_apply)

    def _compute_forcing_term(self, F_norm, F_norm_old, eta_old):
        """Eisenstat-Walker (1996) choice-2 forcing term with the eq. (2.7) and terminal safeguards.

        ``eta = 0.9 (||F_k|| / ||F_{k-1}||)^2``, clamped to ``[1e-10, 0.9]``;
        ``eta_initial`` on the first iteration.
        """
        if self.eta_choice == "constant":
            return self.eta_constant

        if not math.isfinite(F_norm_old) or F_norm_old <= 0:
            return self.eta_initial

        gamma = 0.9
        alpha = 2.0
        eta_max = 0.9
        eta_min = 1e-10
        floor_threshold = 0.1

        eta = gamma * (F_norm / F_norm_old) ** alpha

        # EW96 eq. (2.7) safeguard: floor eta by gamma eta_old^alpha when that floor is non-trivial.
        eta_floor = gamma * eta_old**alpha if eta_old > 0 else 0.0
        if eta_floor > floor_threshold:
            eta = max(eta, eta_floor)

        # EW96 terminal guard: do not ask for better than half the remaining gap to tol.
        if self._tol_current is not None and F_norm > 0:
            eta = max(eta, 0.5 * self._tol_current / F_norm)

        # Absolute floor keeps a zero residual from giving krylov_atol = 0.
        eta = min(max(eta, eta_min), eta_max)

        return eta

    def _backtracking_line_search(
        self, x, F, delta, F_norm, *, delta_norm: float, min_step: float
    ) -> tuple[float, bool, int]:
        """Armijo backtracking on ``||F||``; returns ``(alpha, success, n_backtracks)``.

        Accepts ``||F_trial|| <= (1 - c1 a) F_ref`` with ``||F_trial|| < F_ref``,
        ``F_ref = max(last M ||F||)``; on failure the next ``a`` is the safeguarded
        quadratic minimiser (or ``armijo_rho * a``). Full Newton steps often overshoot
        the quadratic basin in plastic regimes even with an exact tangent.

        The search fails once ``a * delta_norm < min_step``. Below the resolution of
        ``x`` the trial is ``x`` itself and ``1 - c1 a`` rounds to 1, so without the
        floor and the strict decrease a direction that cannot lower ``||F||`` is
        accepted with an unchanged ``||F||`` and the iteration repeats to ``max_iters``.
        """
        alpha = 1.0
        c1 = self.armijo_c1
        rho = self.armijo_rho
        n_backtracks = 0

        F_ref = max(self._F_history) if self._F_history else F_norm
        F_ref = max(F_ref, F_norm)

        # phi'(0) ~ -||F||^2 for a Newton direction (J delta ~ -F).
        phi0 = 0.5 * F_norm * F_norm
        phi_prime0 = -F_norm * F_norm

        for _ in range(self.max_ls_iters):
            if alpha * delta_norm < min_step:
                break
            self.copy(self.x_trial, x)
            self.axpy(self.x_trial, alpha, delta)

            self._eval_F_on_field(self.x_trial, self.F_trial)
            F_trial_norm = self._residual_norm(self.F_trial)

            if F_trial_norm < F_ref and F_trial_norm <= (1.0 - c1 * alpha) * F_ref:
                return alpha, True, n_backtracks

            alpha_new = alpha * rho
            if self.ls_interp == "quadratic":
                phi_alpha = 0.5 * F_trial_norm * F_trial_norm
                denom = phi_alpha - phi0 - alpha * phi_prime0
                # denom <= 0 means a degenerate (linear or concave) model: keep halving.
                if denom > 1e-30:
                    alpha_q = -(phi_prime0) * alpha * alpha / (2.0 * denom)
                    alpha_new = min(max(alpha_q, 0.1 * alpha), 0.5 * alpha)
            alpha = alpha_new
            n_backtracks += 1

        return alpha, False, n_backtracks

    def step(self, x, F, iter_idx: int = 0, step_idx: int = 0) -> dict[str, Any]:
        """One Newton-Krylov iteration: solve ``J delta = -F``, then ``x += alpha delta`` (``x`` updated).

        ``iter_idx`` / ``step_idx`` drive the rebuild gates; direct calls default
        to 0, which rebuilds every time. Returns step diagnostics.
        """
        self.x = x
        self.F = F

        self._eval_F()
        check_status = bool(self._residual_failure_flags)
        if not check_status:
            F_norm = self.norm2(F)

        # Tangent rebuild before operator setup, so the assembler updates what it reads.
        if self._tangent_assembler is not None and self._should_rebuild(
            "tangent", iter_idx, step_idx
        ):
            self._tangent_assembler()
        if check_status:
            F_norm = self._residual_norm(F)

        self._setup_linear_solver()

        # Always rebuild the preconditioner on the first iteration of a step; it is
        # re-attached before every linear solve.
        if self.preconditioner is not None:
            if iter_idx == 0 or self._should_rebuild("precond", iter_idx, step_idx):
                self.preconditioner.assemble()
            self._attach_preconditioner()

        eta = self._compute_forcing_term(
            F_norm,
            getattr(self, "_F_norm_old", F_norm),
            getattr(self, "_eta_old", self.eta_constant),
        )

        self.copy(self.tmp, F)
        self.scale(self.tmp, -1.0)

        # eta enters as an absolute target: as rtol it would hit the solver's unit floor.
        krylov_atol = eta * F_norm

        # Retry escalation: if the line search rejects the direction, re-solve the same
        # system with a wider restart. Forward escalation (below) widens it after a
        # stalled solve. EW, nonmonotone and c1 state update once, after this loop
        # (see lesson L382).
        krylov_iters = 0
        restart_escalations = 0
        effective_restart = None
        info = 1
        krylov_res = float("nan")
        linear_work = _empty_gmres_work()
        can_escalate = self.use_line_search and hasattr(self.linear_solver, "escalate_restart")
        while True:
            self.zero_fields(self.delta)
            effective_restart = getattr(self.linear_solver, "restart", None)
            info, k_iters, krylov_res = self.linear_solver.solve(
                self.tmp,
                self.delta,
                rtol=0.0,
                atol=krylov_atol,
                maxiter=self.krylov_maxiter,
                precond=self.preconditioner,  # explicit, so solve() does not substitute the identity
            )
            krylov_iters += k_iters
            _accumulate_gmres_work(
                linear_work,
                getattr(self.linear_solver, "last_solve_diagnostics", None),
            )

            # Observer runs while the linearization is pinned, before the line search.
            observer = getattr(self, "direction_observer", None)
            if observer is not None:
                observer(
                    self,
                    {
                        "eta": eta,
                        "krylov_atol": krylov_atol,
                        "krylov_info": info,
                        "krylov_res": krylov_res,
                    },
                )

            delta_norm = self.norm2(self.delta)
            min_step = 0.0
            if math.isfinite(delta_norm):
                min_step = _STEP_RESOLUTION_RTOL * max(1.0, self.norm2(x))

            ls_backtracks = 0
            ls_skipped = False
            zero_direction = False
            small_step = False
            if not math.isfinite(delta_norm):
                # A non-finite direction (an inner solve that overflowed) is never a step; see lesson L20261108-4frg.
                alpha = 0.0
                ls_success = False
                ls_skipped = True
                zero_direction = True
            elif delta_norm < min_step:
                # A (near-)null step skips the line search. From an inner breakdown (e.g. CG/PCG
                # with p.Ap <= 0 or r.z <= 0 returns delta = 0 with info = 2) it is rejected
                # unless ||F|| is already at tolerance: accepting it would repeat this iteration
                # to max_iters. Any other small step is taken. If it does not lower ||F||
                # (checked after the update), ||F|| sits at its round-off floor when the inner
                # solve converged; after an unconverged one (e.g. info 1, iteration cap) the
                # step is undone and rejected like a breakdown.
                tol_now = self._tol_current
                at_tol = F_norm == 0.0 if tol_now is None else F_norm < tol_now
                alpha = 1.0
                ls_skipped = True
                zero_direction = not at_tol and int(info) in _INNER_BREAKDOWN_INFO
                ls_success = not zero_direction
                small_step = not at_tol and not zero_direction
            elif self.use_line_search:
                alpha, ls_success, ls_backtracks = self._backtracking_line_search(
                    x, F, self.delta, F_norm, delta_norm=delta_norm, min_step=min_step
                )
            else:
                alpha = 1.0
                ls_success = True
                ls_skipped = True

            if can_escalate and not ls_success and self.linear_solver.can_escalate_restart():
                self.linear_solver.escalate_restart()
                restart_escalations += 1
                continue
            break

        # Forward escalation: the step is kept; the next iteration gets a wider cycle.
        if self._krylov_stalled(info, krylov_res, F_norm):
            self.linear_solver.escalate_restart()
            restart_escalations += 1

        effective_restart = None if effective_restart is None else int(effective_restart)
        linear_work["restart_escalations"] = restart_escalations
        linear_work["effective_restart"] = effective_restart

        stagnated = False
        if zero_direction:
            F_norm_new = F_norm
            alpha = 0.0
        elif ls_success or not self.use_line_search:
            if small_step:
                self.copy(self.x_trial, x)
                self.copy(self.F_trial, F)
            self.axpy(x, alpha, self.delta)
            self._eval_F()
            F_norm_new = self._residual_norm(F)
            if small_step and not F_norm_new < F_norm:
                if int(info) == 0:
                    stagnated = True
                else:
                    self.copy(x, self.x_trial)
                    self.copy(F, self.F_trial)
                    F_norm_new = F_norm
                    alpha = 0.0
                    ls_success = False
                    zero_direction = True
        else:
            F_norm_new = F_norm
            alpha = 0.0

        self._F_history.append(F_norm_new)
        if len(self._F_history) > self.ls_nonmonotone_M:
            self._F_history.pop(0)

        # Adaptive c1 from the realized contraction r = ||F_new|| / ||F||; skipped on the
        # first iteration of a load step. Never stricter than the constructor's c1.
        _f_old_safe = getattr(self, "_F_norm_old", float("inf"))
        if self.armijo_c1_adapt and ls_success and F_norm > 0.0 and _f_old_safe < float("inf"):
            realized_ratio = F_norm_new / F_norm
            if realized_ratio < 0.1:
                self.armijo_c1 = max(self.armijo_c1 * 0.5, self.armijo_c1_min)
            elif realized_ratio >= 0.5:
                self.armijo_c1 = min(
                    self.armijo_c1,
                    self._armijo_c1_initial,
                    self.armijo_c1_max,
                )
            # else: 0.1 <= r < 0.5, leave c1 alone (good linear rate).

        self._F_norm_old = F_norm
        self._eta_old = eta

        return {
            "F_norm": F_norm_new,
            "F_norm_old": F_norm,
            "alpha": alpha,
            "eta": eta,
            "krylov_iters": krylov_iters,
            "krylov_info": info,
            "krylov_res": krylov_res,
            "restart_escalations": restart_escalations,
            "effective_restart": effective_restart,
            "ls_success": ls_success,
            "ls_backtracks": int(ls_backtracks),
            "ls_skipped": bool(ls_skipped),
            "zero_direction": bool(zero_direction),
            "stagnated": bool(stagnated),
            "linear_work": linear_work,
        }

    def solve_linearized(
        self,
        x,
        F,
        rhs,
        out,
        *,
        atol: float,
        maxiter: int | None = None,
        assemble_tangent: bool = True,
    ) -> dict[str, Any]:
        """Solve the linearized system ``J(x) out = rhs`` once, without a Newton update.

        Uses the same tangent assembler, Jacobian-vector product, inner Krylov method
        and preconditioner as :meth:`step`, so a caller can build a load-step
        predictor (e.g. a Dirichlet lifting ``J_ff du_f = -J_fd du_d``) on exactly
        the operator Newton will use. ``F`` is the residual field the callbacks
        write (the finite-difference product overwrites it with ``F(x)``); ``x`` is
        restored. ``out`` is zeroed first. ``assemble_tangent=False`` skips the tangent
        assembler when the caller has just assembled it at ``x`` (e.g. to form ``rhs``).

        Returns:
            dict with ``krylov_info``, ``krylov_iters`` and ``krylov_res``.
        """
        self.x = x
        self.F = F
        self.finalize()
        self.linear_solver.finalize()

        if assemble_tangent and self._tangent_assembler is not None:
            self._tangent_assembler()
        self._setup_linear_solver()
        if self.preconditioner is not None:
            self.preconditioner.assemble()
            self._attach_preconditioner()

        self.zero_fields(out)
        info, k_iters, krylov_res = self.linear_solver.solve(
            rhs,
            out,
            rtol=0.0,
            atol=float(atol),
            maxiter=int(self.krylov_maxiter if maxiter is None else maxiter),
            precond=self.preconditioner,
        )
        return {
            "krylov_info": int(info),
            "krylov_iters": int(k_iters),
            "krylov_res": float(krylov_res),
        }

    def _krylov_stalled(self, info: int, krylov_res: float, F_norm: float) -> bool:
        """Whether the last inner solve stalled (``info == 1``, residual above ratio) with headroom left."""
        ratio = self.krylov_stall_ratio
        if ratio is None or int(info) != 1:
            return False
        if not hasattr(self.linear_solver, "escalate_restart"):
            return False
        krylov_res = float(krylov_res)
        if not (math.isfinite(krylov_res) and math.isfinite(F_norm)):
            return False
        if krylov_res <= ratio * F_norm:
            return False
        return bool(self.linear_solver.can_escalate_restart())

    def _residual_floor_reached(self, diags: dict[str, Any]) -> tuple[float, float] | None:
        """``(floor, S)`` when the last iteration ended at the round-off floor, else ``None``.

        A rejected line search leaves the last trial residual in ``F``; it is re-evaluated at
        ``x`` first, so ``F`` and the scale belong to the returned iterate.
        """
        if self._residual_scale is None:
            return None
        if int(diags.get("krylov_info", 1)) != 0 or diags.get("zero_direction", False):
            return None
        F_new = float(diags["F_norm"])
        if not F_new >= _FLOOR_PROGRESS_RATIO * float(diags["F_norm_old"]):
            return None
        if diags["alpha"] == 0.0:
            self._eval_F()
        scale = float(self._residual_scale())
        if not (math.isfinite(scale) and scale >= 0.0):
            return None
        floor = self.residual_floor_factor * machine_epsilon(self.dtype) * scale
        if F_new <= floor:
            return floor, scale
        return None

    def solve(
        self,
        x,
        F,
        max_iters: int = 50,
        tol: float = 1e-8,
        verbose: bool = False,
        collect_history: bool = False,
    ) -> dict[str, Any]:
        """Solve ``F(x) = 0`` from ``x`` (updated in place).

        Returns:
            dict with ``status`` (``'converged'``, ``'max_iters'``, ``'failed'``,
            ``'stagnated'``, ``'diverged'``), ``iters``, ``F_norm``, ``total_krylov_iters``,
            ``last_step``, ``linear_work`` and, with ``collect_history``, ``history``.
            ``krylov_cap_hits`` counts the Newton iterations whose inner solve stopped at
            its iteration cap (``krylov_info == 1``, ``krylov_maxiter`` iterations of
            ``krylov_method``) without meeting the forcing-term target ``eta * ||F||``; such
            a step is still taken as an inexact Newton direction.
            ``'failed'`` carries a ``reason``: the line search found no step above the
            resolution of ``x`` that lowers ``||F||``, or the inner solve returned a null or
            non-finite direction above tolerance (a Krylov breakdown, or a below-resolution
            step from an unconverged inner solve that did not lower ``||F||``). Either would
            otherwise repeat the same iteration to ``max_iters``; ``x`` is left at the last
            accepted iterate. ``'stagnated'``: the below-resolution step of a converged inner
            solve did not lower ``||F||``, which is at its round-off floor above ``tol``.
            ``'converged_at_floor'`` (only with :meth:`set_residual_scale`): ``||F||`` is
            above ``tol`` but at or below the round-off floor and the last iteration made no
            progress; the result adds ``reason``, ``residual_floor``, ``residual_scale`` and
            ``residual_floor_factor``. It is checked before ``'stagnated'`` and ``'failed'``,
            and ``x`` and ``F`` hold the last accepted iterate and its residual.
        """
        self.x = x
        self.F = F
        self.jvp_calls = 0
        self.residual_evaluations = 0

        self.finalize()
        self.linear_solver.finalize()

        # Restart escalations ratchet within a solve() but must not leak into the next.
        if hasattr(self.linear_solver, "reset_effective_restart"):
            self.linear_solver.reset_effective_restart()

        self._step_idx += 1

        self._F_norm_old = float("inf")
        self._eta_old = (
            self.eta_initial if self.eta_choice == "eisenstat_walker" else self.eta_constant
        )
        self._tol_current = tol
        self._F_history = []
        if self.armijo_c1_adapt:
            self.armijo_c1 = self._armijo_c1_initial

        total_krylov_iters = 0
        diagnostics = {
            "last_step": None,
            "linear_work": _empty_gmres_work(),
            "krylov_cap_hits": 0,
            "krylov_maxiter": int(self.krylov_maxiter),
            "krylov_method": str(self.method),
        }
        if collect_history:
            diagnostics["history"] = []

        try:
            for i in range(max_iters):
                diags = self.step(x, F, iter_idx=i, step_idx=self._step_idx)
                diagnostics["last_step"] = dict(diags)
                _accumulate_gmres_work(diagnostics["linear_work"], diags.get("linear_work"))
                if collect_history:
                    diagnostics["history"].append(dict(diags))

                F_norm = diags["F_norm"]
                total_krylov_iters += diags["krylov_iters"]
                if int(diags.get("krylov_info", 0)) == 1:
                    diagnostics["krylov_cap_hits"] += 1

                if verbose:
                    print(
                        f"Newton iter {i}: ||F|| = {F_norm:.6e}, "
                        f"alpha = {diags['alpha']:.4e}, "
                        f"eta = {diags['eta']:.4e}, "
                        f"Krylov iters = {diags['krylov_iters']}"
                    )

                if F_norm < tol:
                    if verbose:
                        print(f"Converged in {i + 1} iterations")
                    return {
                        "status": "converged",
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": F_norm,
                        "total_krylov_iters": total_krylov_iters,
                    }

                at_floor = self._residual_floor_reached(diags)
                if at_floor is not None:
                    floor, scale = at_floor
                    reason = (
                        f"converged at the round-off floor: ||F|| = {F_norm:.6e} <= floor = "
                        f"{floor:.6e} (C = {self.residual_floor_factor:g}, S = {scale:.6e}) "
                        f"with no progress in the last iteration, tol = {tol:.6e}"
                    )
                    if verbose:
                        print(f"Newton iteration {i} stopped: {reason}")
                    return {
                        "status": "converged_at_floor",
                        "reason": reason,
                        "residual_floor": floor,
                        "residual_scale": scale,
                        "residual_floor_factor": self.residual_floor_factor,
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": F_norm,
                        "total_krylov_iters": total_krylov_iters,
                    }

                if diags.get("stagnated", False):
                    reason = (
                        "stagnated: a Newton step at the resolution of x did not lower "
                        f"||F|| = {F_norm:.6e} (its round-off floor, tol = {tol:.6e})"
                    )
                    if verbose:
                        print(f"Newton iteration {i} stopped: {reason}")
                    return {
                        "status": "stagnated",
                        "reason": reason,
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": F_norm,
                        "total_krylov_iters": total_krylov_iters,
                    }

                if diags["alpha"] == 0.0:
                    if diags.get("zero_direction", False):
                        reason = (
                            "no usable Newton direction: the linear solve returned a null, "
                            "non-finite or unconverged below-resolution step "
                            f"(krylov_info={diags['krylov_info']}, 2 = breakdown, 1 = cap) "
                            f"at ||F|| = {F_norm:.6e} above tol = {tol:.6e}"
                        )
                    else:
                        reason = "line search failed to reduce ||F||"
                    if verbose:
                        print(f"Newton iteration {i} stopped: {reason}")
                    return {
                        "status": "failed",
                        "reason": reason,
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": F_norm,
                        "total_krylov_iters": total_krylov_iters,
                    }

                if F_norm > 1e10:
                    if verbose:
                        print(f"Diverged at iteration {i}")
                    return {
                        "status": "diverged",
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": F_norm,
                        "total_krylov_iters": total_krylov_iters,
                    }

            F_norm = self._residual_norm(F)
            return {
                "status": "max_iters",
                **diagnostics,
                "iters": max_iters,
                "F_norm": F_norm,
                "total_krylov_iters": total_krylov_iters,
            }
        finally:
            self._tol_current = None
