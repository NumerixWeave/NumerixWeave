"""Arc-length (Riks / Crisfield) path following for ``R(u, lambda) = 0`` on Taichi fields.

Entry point: :class:`ArcLengthSolver`. Constraint ``|Du|^2 + psi^2 Dlambda^2 = ds^2``
(``psi`` in units of ``|u| / lambda``; ``psi = 0`` is cylindrical); tangent or
secant predictor; bordered Newton corrector by Keller's two-solve split on a
matrix-free tangent. Exactly one device-to-host read per corrector iteration
(the 16-slot block ``sc``); step size via a pluggable :class:`StepController`.
"""

import math
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol

import taichi as ti

from ..linear import LinearSolverBase, PreconditionerBase
from ..utils.collective import refuse_distributed_inner_solver
from .base import NonlinearBase, NonlinLayout

__all__ = [
    "ArcLengthSolver",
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
_PN2 = 15  # |Du_prev|^2 + psi^2 Dlambda_prev^2 (0 on the first step)
_NSLOTS = 16

_HISTORY_MODES = ("summary", "full", "none")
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
        method: Literal["gmres", "fgmres", "bicgstab", "cg"] = "gmres",
        linear_solver: LinearSolverBase | None = None,
        jac_vec_product: Callable | None = None,
        load_derivative: Callable | None = None,
        finite_diff_epsilon: float = 1e-7,
        psi: float = 1.0,
        predictor: Literal["tangent", "secant"] = "tangent",
        corrector: Literal["linearized", "spherical"] = "linearized",
        krylov_maxiter: int = 200,
        krylov_restart: int = 30,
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
    ):
        """Construct the solver and its matrix-free tangent solver.

        Args:
            method: ``"gmres"`` / ``"fgmres"`` / ``"bicgstab"`` handle the indefinite
                tangents past a limit point; ``"cg"`` only while ``K`` is SPD.
            jac_vec_product: ``(out, v)`` writing ``(dR/du) v``; default forward FD
                with ``eps = finite_diff_epsilon / |v|``, accurate only to about
                ``finite_diff_epsilon``, so keep ``krylov_rtol`` no tighter than that.
            load_derivative: ``(out)`` writing ``dR/dlambda``; default FD with step
                ``finite_diff_epsilon * max(1, |lambda|)``.
            psi: load-factor scaling (units ``|u| / lambda``), finite and >= 0.
            krylov_rtol: default ``1e-10`` (f64) or ``1e-5`` (f32); ``krylov_atol`` 0.
            preconditioner: ``assemble()`` runs once per corrector iteration.
            step_control: ``"iterations"``, ``"ratio"``, a :class:`StepController`,
                or a callable ``(record, ds) -> float``.
            pivot_floor: relative floor on the bordered pivot ``2 Du.b + 2 psi^2 Dlambda``.
        """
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
        self._step_control = self._make_step_controller(
            step_control, target_corrector_iters, ds_growth, ds_shrink
        )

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
        self.load_derivative_user = load_derivative
        self.finite_diff_epsilon = float(finite_diff_epsilon)
        self.psi = float(psi)
        self.predictor = predictor
        self.corrector = corrector
        self.krylov_maxiter = int(krylov_maxiter)
        self.krylov_restart = int(krylov_restart)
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

        self._eval_residual: Callable[[], None] | None = None
        self._tangent_assembler: Callable[[], None] | None = None
        self._monitor: Callable[[Any], None] | None = None

        self.residual_evaluations = 0
        self.jvp_calls = 0
        self.load_derivative_calls = 0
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

    def _create_linear_solver(self) -> None:
        if self.method == "gmres":
            from ..linear.gmres import GMRESSolver

            restart = min(self.krylov_restart, 100)
            self.linear_solver = GMRESSolver(
                layout=self.layout,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=restart,
                max_restart=restart,
                name=f"{self.name}_GMRES",
            )
        elif self.method == "fgmres":
            from ..linear.fgmres import FGMRESSolver

            restart = min(self.krylov_restart, 100)
            self.linear_solver = FGMRESSolver(
                layout=self.layout,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=restart,
                max_restart=restart,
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
        self.prev_norm2 = ti.field(dtype=rd, name=f"{self.name}_prev_norm2")
        # Device scalar block read back once per corrector iteration.
        self.sc = ti.field(dtype=rd, name=f"{self.name}_sc")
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
            self._fd_step,
            self._fd_inv,
            *self._acc.values(),
        )
        self.builder.dense(ti.i, _NSLOTS).place(self.sc)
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

    @ti.kernel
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
    def _k_begin_step(self):
        self.lam_start[None] = ti.cast(self.lam[None], self._reduce_dtype)
        for k in range(_NSLOTS):
            self.sc[k] = 0.0

    @ti.kernel
    def _k_reset_history(self):
        self.dlam_prev[None] = 0.0
        self.prev_norm2[None] = 0.0

    @ti.kernel
    def _k_predict_tangent(self, ds: float, psi: float, sign0: float, use_prev: ti.i32):
        bb = self._acc_bb[None]
        denom2 = bb + psi * psi
        self.sc[_B2] = bb
        sign = sign0
        if use_prev != 0:
            proj = self._acc_proj[None] + psi * psi * self.dlam_prev[None]
            if proj > 0.0:
                sign = 1.0
            elif proj < 0.0:
                sign = -1.0
        self.sc[_TSIGN] = sign
        dlam = 0.0
        if denom2 > 0.0 and not ti.math.isnan(denom2) and not ti.math.isinf(denom2):
            dlam = sign * ds / ti.sqrt(denom2)
        else:
            self.sc[_NONFINITE] = 1.0
        self.sc[_DLAM] = dlam
        dd = ti.cast(dlam, self.dtype)
        for I in ti.grouped(self.du):
            self.du[I] = dd * self.b_dir[I]

    @ti.kernel
    def _k_predict_secant(self, ds: float):
        pn2 = self.prev_norm2[None]
        s = 0.0
        if pn2 > 0.0:
            s = ds / ti.sqrt(pn2)
        else:
            self.sc[_NONFINITE] = 1.0
        self.sc[_TSIGN] = 0.0
        self.sc[_DLAM] = s * self.dlam_prev[None]
        sd = ti.cast(s, self.dtype)
        for I in ti.grouped(self.du):
            self.du[I] = sd * self.du_prev[I]

    @ti.kernel
    def _k_apply_increment(self, x: ti.template()):
        self.lam[None] = ti.cast(self.lam_start[None] + self.sc[_DLAM], self.dtype)
        for I in ti.grouped(x):
            x[I] = self.x_start[I] + self.du[I]

    @ti.kernel
    def _k_check(self, ds: float, psi: float, tol: float, tol_constraint: float, has_mon: ti.i32):
        rr = self._acc_rr[None]
        dudu = self._acc_dudu[None]
        dlam = self.sc[_DLAM]
        g = dudu + psi * psi * dlam * dlam - ds * ds
        self.sc[_R2] = rr
        self.sc[_G] = g
        self.sc[_DU2] = dudu
        self.sc[_U2] = self._acc_uu[None]
        self.sc[_LAM] = ti.cast(self.lam[None], self._reduce_dtype)
        if has_mon != 0:
            self.sc[_MON] = self._acc_mon[None]
        # Increment-angle pieces: previous vs current increment in the (Du, psi Dlambda) metric.
        self.sc[_TURN] = self._acc_dup[None] + psi * psi * self.dlam_prev[None] * dlam
        self.sc[_PN2] = self.prev_norm2[None]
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
        if finite and rr <= tol * tol and ti.abs(g) <= tol_constraint * ds * ds:
            conv = 1.0
        self.sc[_CONVERGED] = conv

    @ti.kernel
    def _k_closure(self, spherical: ti.template(), ds: float, psi: float, pivot_floor: float):
        """Bordered row -> ``ddlam`` into ``sc[_DDLAM]`` (flags on failure).

        Linearised: ``ddlam = (-g - 2 Du.a) / (2 Du.b + 2 psi^2 Dlambda)``.
        Spherical: Crisfield's quadratic root by the angle criterion, falling back
        to the linearised row when there is no real root.
        """
        dlam = self.sc[_DLAM]
        g = self.sc[_G]
        dua = self._acc_dua[None]
        dub = self._acc_dub[None]
        bb = self._acc_bb[None]
        dudu = self._acc_dudu[None]
        psi2 = psi * psi
        use_lin = 1
        ddlam = 0.0
        if ti.static(spherical):
            ww = self._acc_ww[None]
            wb = self._acc_wb[None]
            duw = self._acc_duw[None]
            c2 = bb + psi2
            c1 = 2.0 * wb + 2.0 * psi2 * dlam
            c0 = ww + psi2 * dlam * dlam - ds * ds
            disc = c1 * c1 - 4.0 * c2 * c0
            if disc >= 0.0 and c2 > 0.0 and not ti.math.isnan(disc) and not ti.math.isinf(disc):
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
            scale = 2.0 * ti.sqrt(ti.max(dudu + psi2 * dlam * dlam, 0.0)) * ti.sqrt(bb + psi2)
            floor = pivot_floor * ti.max(ti.max(scale, ds * ds), 1e-300)
            if ti.abs(pivot) <= floor or ti.math.isnan(pivot) or ti.math.isinf(pivot):
                self.sc[_PIVOT] = 1.0
                ddlam = 0.0
            else:
                ddlam = (-g - 2.0 * dua) / pivot
        if ti.math.isnan(ddlam) or ti.math.isinf(ddlam):
            self.sc[_NONFINITE] = 1.0
            ddlam = 0.0
        self.sc[_DDLAM] = ddlam

    @ti.kernel
    def _k_update(self, x: ti.template()):
        ddlam = self.sc[_DDLAM]
        self.sc[_DLAM] += ddlam
        self.lam[None] = ti.cast(self.lam_start[None] + self.sc[_DLAM], self.dtype)
        dd = ti.cast(ddlam, self.dtype)
        for I in ti.grouped(x):
            self.du[I] += self.a_dir[I] + dd * self.b_dir[I]
            x[I] = self.x_start[I] + self.du[I]

    @ti.kernel
    def _k_accept(self, psi: float):
        self.dlam_prev[None] = self.sc[_DLAM]
        self.prev_norm2[None] = self._acc_dudu[None] + psi * psi * self.sc[_DLAM] * self.sc[_DLAM]
        for I in ti.grouped(self.du_prev):
            self.du_prev[I] = self.du[I]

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
        """``K out = rhs`` from a zero start."""
        self.zero_fields(out)
        info, iters, res = self.linear_solver.solve(
            rhs,
            out,
            rtol=self.krylov_rtol,
            atol=self.krylov_atol,
            maxiter=self.krylov_maxiter,
            precond=self.preconditioner,
        )
        return int(info), int(iters), float(res)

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

    def _predict(self, ds: float, sign: float, step_idx: int) -> dict[str, int]:
        work = {"krylov_iters": 0, "krylov_failures": 0}
        if self.predictor == "secant" and step_idx > 0:
            self._k_predict_secant(ds)
        else:
            # F must hold R at the start state: it is the FD base and is stale after a cut-back.
            self._eval_R()
            work = self._solve_ab(need_a=False)
            self.dot_into(self._acc["bb"], self.b_dir, self.b_dir)
            self.dot_into(self._acc["proj"], self.du_prev, self.b_dir)
            self._k_predict_tangent(ds, self.psi, sign, int(step_idx > 0))
        self._k_apply_increment(self.x)
        return work

    def _measure(self, ds: float, tol: float, tol_constraint: float) -> None:
        self._eval_R()
        self.dot_into(self._acc["rr"], self.F, self.F)
        self.dot_into(self._acc["dudu"], self.du, self.du)
        self.dot_into(self._acc["uu"], self.x, self.x)
        self.dot_into(self._acc["dup"], self.du_prev, self.du)
        if self._monitor is not None:
            self._monitor(self._acc["mon"])
        self._k_check(ds, self.psi, tol, tol_constraint, int(self._monitor is not None))

    def _correct(self, ds: float, tol: float, tol_constraint: float) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "corrector_iters": 0,
            "krylov_iters": 0,
            "krylov_failures": 0,
            "converged": False,
            "failure": None,
            "corrector_residuals": [],
        }
        blk: list[float] = []
        for it in range(self.max_corrector_iters + 1):
            self._measure(ds, tol, tol_constraint)
            blk = self._read_block()  # the single sync of this iteration
            r_norm = (
                math.sqrt(blk[_R2])
                if (math.isfinite(blk[_R2]) and blk[_R2] >= 0.0)
                else float("nan")
            )
            rec["corrector_residuals"].append(r_norm)
            if blk[_NONFINITE] != 0.0:
                rec["failure"] = "nonfinite"
                break
            if blk[_PIVOT] != 0.0:
                rec["failure"] = "singular_bordered_pivot"
                break
            if blk[_CONVERGED] != 0.0:
                rec["converged"] = True
                break
            if it == self.max_corrector_iters:
                rec["failure"] = "max_corrector_iters"
                break
            rec["corrector_iters"] = it + 1
            work = self._solve_ab(need_a=True)
            rec["krylov_iters"] += work["krylov_iters"]
            rec["krylov_failures"] += work["krylov_failures"]
            self.dot_into(self._acc["dua"], self.du, self.a_dir)
            self.dot_into(self._acc["dub"], self.du, self.b_dir)
            self.dot_into(self._acc["bb"], self.b_dir, self.b_dir)
            if self.corrector == "spherical":
                # w = Du + a (scratch in rhs)
                self.copy(self.rhs, self.du)
                self.axpy(self.rhs, 1.0, self.a_dir)
                self.dot_into(self._acc["ww"], self.rhs, self.rhs)
                self.dot_into(self._acc["wb"], self.rhs, self.b_dir)
                self.dot_into(self._acc["duw"], self.du, self.rhs)
            self._k_closure(self.corrector == "spherical", ds, self.psi, self.pivot_floor)
            self._k_update(self.x)
        rec["block"] = blk
        rec["residual_norm"] = rec["corrector_residuals"][-1]
        rec["constraint_residual"] = blk[_G]
        rec["spherical_fallbacks"] = int(blk[_FALLBACK])
        return rec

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
    ) -> dict[str, Any]:
        """One arc-length step with cut-backs from the converged state in ``x`` / :attr:`lam`.

        On failure ``x`` and :attr:`lam` are restored. A converged attempt goes to
        the controller's ``reject`` hook first; a refusal counts as a cut-back.
        Prefer :meth:`solve`, which drives this and applies ``next_ds``.
        """
        self.x = x
        self.F = F
        self.copy(self.x_start, x)
        if step_idx == 0:
            self._k_reset_history()
            self.zero_fields(self.du_prev)
        sign = 1.0 if direction >= 0.0 else -1.0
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
        transfers0 = self.host_transfers
        while True:
            if ds_used < ds_min or ds_used <= 0.0:
                record["failure"] = "ds_below_min"
                break
            self._k_begin_step()
            pred = self._predict(ds_used, sign, step_idx)
            record["krylov_iters"] += pred["krylov_iters"]
            record["krylov_failures"] += pred["krylov_failures"]
            corr = self._correct(ds_used, tol, tol_constraint)
            blk = corr["block"]
            record["krylov_iters"] += corr["krylov_iters"]
            record["krylov_failures"] += corr["krylov_failures"]
            record["corrector_iters"] = corr["corrector_iters"]
            record["corrector_residuals"] = corr["corrector_residuals"]
            record["spherical_fallbacks"] = corr["spherical_fallbacks"]
            record["residual_norm"] = corr["residual_norm"]
            record["constraint_residual"] = corr["constraint_residual"]
            record["tangent_sign"] = blk[_TSIGN]
            record["dlam_pred"] = None
            record["ds"] = ds_used
            if corr["converged"]:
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
                reason = self._reject(record)
                if reason is None:
                    record["accepted"] = True
                    break
                record["last_failure"] = f"rejected:{reason}"
                exhausted = f"step_rejected:{reason}"
            else:
                # No candidate state: drop fields a refused earlier attempt may have left.
                for key in ("dlam", "lam", "u_norm", "du_norm", "monitor", "turn_cos"):
                    record.pop(key, None)
                record["last_failure"] = corr["failure"]
                exhausted = f"corrector_failed:{corr['failure']}"
            if record["cutbacks"] >= self.max_cutbacks:
                record["failure"] = exhausted
                break
            record["cutbacks"] += 1
            ds_used = self._cutback_ds(record, ds_used)
            self.copy(x, self.x_start)
            self._k_restore_lam()
        record["ds"] = ds_used
        record["host_transfers"] = self.host_transfers - transfers0
        if record["accepted"]:
            self._k_accept(self.psi)
        else:
            self.copy(x, self.x_start)
            self._k_restore_lam()
        return record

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
    ) -> dict[str, Any]:
        """Trace the equilibrium path from ``(x, lam0)`` with adaptive arc length.

        Args:
            ds0: initial arc length, in units of ``|u|``.
            tol: absolute corrector tolerance on ``|R|``; ``tol_constraint`` bounds ``|g| / ds^2``.
            lam_min, lam_max: stop with ``"lambda_bound"`` once a step lands outside.
            ds_min, ds_max: defaults ``ds0 * ds_shrink**max_cutbacks`` and ``4 * ds0``.
            direction: sign of the first predictor's ``dlambda``.
            accept_callback / stop_callback: get each accepted full record; the
                latter returns ``True`` to stop.
            history: ``"summary"`` / ``"full"`` / ``"none"`` records kept (host memory only).

        Returns:
            dict with ``status`` (``max_steps``, ``lambda_bound``, ``stopped``,
            ``failed``), ``reason``, ``n_steps``, ``lam``, ``ds``, per-step histories,
            ``limit_points`` ``[(step, lam)]``, ``turning_points``, ``history`` and
            work totals.
        """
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
        lam_hist: list[float] = []
        u_hist: list[float] = []
        mon_hist: list[float] = []
        limit_points: list[tuple[int, float]] = []
        turning_points: list[dict[str, Any]] = []
        totals = {
            "total_corrector_iters": 0,
            "total_krylov_iters": 0,
            "total_cutbacks": 0,
        }
        prev_tangent_sign = 0.0
        prev_dlam = 0.0
        prev_mon_inc = 0.0
        mon_prev: float | None = None
        lam_last = float(lam0)

        status, reason = "max_steps", f"{max_steps} steps accepted"
        for k in range(max_steps):
            rec = self.step(
                x,
                F,
                ds,
                tol=tol,
                tol_constraint=tol_constraint,
                ds_min=ds_min,
                direction=direction,
                step_idx=k,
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

            # Limit point: the tangent predictor's dlambda sign reversed. Step k's predictor
            # runs at state k-1, so state k-1 is the first past the fold and is reported.
            ts = rec["tangent_sign"]
            rec["limit_point"] = False
            if ts != 0.0 and prev_tangent_sign != 0.0 and ts != prev_tangent_sign:
                if prev_kept is not None:
                    prev_kept["limit_point"] = True
                limit_points.append((k - 1, lam_hist[-1]))
            if ts != 0.0:
                prev_tangent_sign = ts

            kinds = []
            if k > 0 and prev_dlam * rec["dlam"] < 0.0:
                kinds.append("load")
            if self._monitor is not None:
                mon = rec["monitor"]
                if mon_prev is not None:
                    inc = mon - mon_prev
                    if k > 1 and prev_mon_inc * inc < 0.0:
                        kinds.append("displacement")
                    prev_mon_inc = inc
                mon_prev = mon
                mon_hist.append(mon)
            rec["turning"] = kinds or None
            for kind in kinds:
                turning_points.append({"step": k, "lam": rec["lam"], "kind": kind})
            prev_dlam = rec["dlam"]

            prev_kept = keep(rec)
            if prev_kept is not None:
                records.append(prev_kept)
            lam_hist.append(rec["lam"])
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
            ds = min(max(self._next_ds(rec, rec["ds"]), ds_min), ds_max)

            if rec["lam"] < lam_min or rec["lam"] > lam_max:
                status, reason = (
                    "lambda_bound",
                    f"lam = {rec['lam']:.6e} left [{lam_min}, {lam_max}]",
                )
                break
            if stop_callback is not None and stop_callback(rec):
                status, reason = "stopped", f"stop_callback at step {k}"
                break

        n_steps = len(lam_hist)
        result: dict[str, Any] = {
            "status": status,
            "reason": reason,
            "n_steps": n_steps,
            "lam": lam_last,
            "ds": ds,
            "lam_history": lam_hist,
            "u_norm_history": u_hist,
            "limit_points": limit_points,
            "turning_points": turning_points,
            "history": records,
            "residual_evaluations": self.residual_evaluations,
            "jvp_calls": self.jvp_calls,
            "load_derivative_calls": self.load_derivative_calls,
            "host_transfers": self.host_transfers,
            **totals,
        }
        if self._monitor is not None:
            result["monitor_history"] = mon_hist
        return result
