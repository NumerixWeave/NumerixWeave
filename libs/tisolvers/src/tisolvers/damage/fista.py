"""FISTA (projected Nesterov gradient) for ``min 0.5 d^T A d - b^T d`` s.t. ``d_old <= d <= ub``.

Entry point: :class:`FISTASolver`. Adaptive restart is the O'Donoghue-Candès
gradient scheme (restart when ``<g(y^k), d^{k+1} - d^k> > 0``), which needs no
extra operator application. Every convergence check re-evaluates ``g(d) = A d - b``
at the stored iterate: the gradient at the extrapolated point cannot certify KKT.
"""

import math
import time
from typing import Any

import taichi as ti

from .base import ConstrainedDamageBase, DamageLayout

#: Cap on ``diagnostics["restart_iterations"]``; ``n_restarts`` always has the full count.
_MAX_RECORDED_RESTARTS = 32


@ti.data_oriented
class FISTASolver(ConstrainedDamageBase):
    """FISTA for the box-constrained quadratic damage problem (standalone or hybrid warmup)."""

    def __init__(
        self,
        layout: DamageLayout,
        dtype=ti.f32,
        reduction_mode: str = "kahan",
        name: str = "FISTA",
        *,
        reductions=None,
    ):
        super().__init__(layout, dtype, reduction_mode, name, reductions=reductions)

    def allocate_workspace(self):
        """Allocate FISTA fields: ``d_prev``, extrapolated ``y``, gradient ``g`` at ``y``."""
        self.d_prev = self.build_field(f"{self.name}_d_prev")
        self.y = self.build_field(f"{self.name}_y")
        self.g = self.build_field(f"{self.name}_g")
        self._momentum_coef = ti.field(dtype=self.dtype, name=f"{self.name}_momentum_coef")
        # Momentum/restart state lives on device so the loop never syncs with the host;
        # ``t_k`` uses the reduce dtype (f64, or ``self.dtype`` on Metal/Vulkan).
        self._t_scalar = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_t_scalar")
        self._n_restarts_dev = ti.field(dtype=ti.i32, name=f"{self.name}_n_restarts")
        self._restart_iters_dev = ti.field(dtype=ti.i32, name=f"{self.name}_restart_iters")
        self.place_fields(self.d_prev, self.y, self.g)
        self._ensure_open_builder()
        self.builder.place(self._momentum_coef, self._t_scalar, self._n_restarts_dev)
        self.builder.dense(ti.i, _MAX_RECORDED_RESTARTS).place(self._restart_iters_dev)

    @ti.kernel
    def _fill_power_seed(self, x: ti.template()):
        """Fill x with a deterministic index-hashed pseudo-random vector in [0.1, 1.1)."""
        for I in ti.grouped(x):
            phase = 0.0
            for a in ti.static(range(self.layout.ndim)):
                phase += (12.9898 + 7.1717 * a) * I[a]
            if ti.static(self._kind == "scalar"):
                s = ti.sin(phase + 78.233) * 43758.5453
                x[I] = 0.1 + (s - ti.floor(s))
            else:
                for k in ti.static(range(self._vdim)):
                    s = ti.sin(phase + 78.233 + 17.1717 * k) * 43758.5453
                    x[I][k] = 0.1 + (s - ti.floor(s))

    def estimate_lipschitz(
        self, d_seed, num_iter: int = 10, safety_factor: float = 1.1, rtol: float = 1e-6
    ) -> float:
        """Upper bound on ``lambda_max(A)`` by power iteration, times ``safety_factor``.

        A (near-)zero ``d_seed``, or one in the null space of ``A`` (``A d_seed = 0``),
        falls back to a deterministic pseudo-random seed.
        """
        x = self.tmp
        Ax = self.tmp2

        self.copy(x, d_seed)

        # A zero seed (cold start d = 0) would give L = 0 and, after the L_FLOOR clamp,
        # a ~1e12 step with a false converged=True. see lesson L060
        x_norm = self.norm2(x, _label="fista:estimate_lipschitz")
        reseeded = False
        if x_norm <= 1e-14:
            self._fill_power_seed(x)
            reseeded = True
            x_norm = self.norm2(x, _label="fista:estimate_lipschitz")
        self.scale(x, 1.0 / x_norm)
        Ax_norm_prev = 0.0
        k = 0
        while k < num_iter:
            self.apply_A(Ax, x)
            Ax_norm = self.norm2(Ax, _label="fista:estimate_lipschitz")
            if Ax_norm < 1e-14:
                if reseeded:
                    break
                # A nonzero seed in A's null space (damage only on dofs whose rows A
                # drops, e.g. eroded-element orphans pinned to 1) collapses L the same
                # way: restart once from the hashed seed. see lesson L20261106-y014
                self._fill_power_seed(x)
                reseeded = True
                self.scale(x, 1.0 / self.norm2(x, _label="fista:estimate_lipschitz"))
                Ax_norm_prev = 0.0
                k = 0
                continue
            if k > 0 and abs(Ax_norm - Ax_norm_prev) < rtol * Ax_norm:
                # ||x|| = 1, so Ax_norm ~ lambda_max.
                return float(Ax_norm) * safety_factor
            Ax_norm_prev = Ax_norm
            self.scale(Ax, 1.0 / Ax_norm)
            self.copy(x, Ax)
            k += 1

        self.apply_A(Ax, x)
        lam_max = self.dot(x, Ax, _label="fista:estimate_lipschitz")
        # The gradient's Lipschitz constant is the spectral radius. On an indefinite A (a
        # non-convex phase-field increment) the power iterate aligns with a negative eigenvalue
        # and the Rayleigh quotient is <= 0, which the L_FLOOR clamp turns into a 1e12 step;
        # ||A x|| (||x|| = 1) is a lower bound of the spectral radius that the iteration raises
        # towards it. It replaces the quotient only when the two disagree (x not near a positive
        # eigenvector), so a converging SPD estimate is unchanged. see lesson L20261106-19f6
        ax_norm = self.norm2(Ax, _label="fista:estimate_lipschitz")
        if lam_max <= 0.5 * ax_norm:
            lam_max = ax_norm

        return float(lam_max) * safety_factor

    @ti.kernel
    def _fista_project_step(
        self,
        d_new: ti.template(),
        y: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.template(),
        step: ti.template(),
        ub_is_field: ti.template(),
    ):
        """``d_new = proj_[lb,ub](y - step*g)``; ``ub_scalar`` is a per-dof field when ``ub_is_field``."""
        for I in ti.grouped(y):
            ub_I = self._ub_scalar[None]
            if ti.static(ub_is_field):
                ub_I = ub_scalar[I]
            if ti.static(self._kind == "scalar"):
                z = y[I] - step[None] * g[I]
                d_new[I] = ti.max(lb[I], ti.min(ub_I, z))
            else:
                for k in ti.static(range(self._vdim)):
                    z = y[I][k] - step[None] * g[I][k]
                    d_new[I][k] = ti.max(lb[I][k], ti.min(ub_I, z))

    @ti.kernel
    def _validate_majorizer(self, metric: ti.template()) -> ti.i32:
        invalid = 0
        for I in ti.grouped(metric):
            if not (metric[I] > 0.0) or ti.math.isinf(metric[I]):
                invalid += 1
        return invalid

    @ti.kernel
    def _diagonal_project_step(
        self,
        out: ti.template(),
        y: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        metric: ti.template(),
        ub: ti.template(),
        ub_is_field: ti.template(),
    ):
        """Metric projection and projected-gradient restart vector in one pass."""
        for I in ti.grouped(y):
            ub_I = self._ub_scalar[None]
            if ti.static(ub_is_field):
                ub_I = ub[I]
            candidate = ti.max(lb[I], ti.min(ub_I, y[I] - g[I] / metric[I]))
            out[I] = candidate
            # The caller folds <P(y-out), out-old> on device; the physical
            # gradient is rebuilt before every KKT check.
            g[I] = metric[I] * (y[I] - candidate)

    @ti.kernel
    def _fista_momentum_restart(
        self,
        y: ti.template(),
        d_new: ti.template(),
        d: ti.template(),
        k: ti.i32,
        restart_armed: ti.i32,
    ):
        """Momentum update with the restart decision taken on device.

        The serial prologue reads the sign of ``self._restart_dot``, updates ``t_k``
        and the restart record, and writes the momentum coefficient into a
        ``self.dtype`` field (so it is rounded to f32 like the per-element math);
        the parallel loop then copies (restart) or extrapolates.
        """
        restart = 0
        if restart_armed != 0 and self._restart_dot[None] > 0.0:
            restart = 1
            self._t_scalar[None] = 1.0
            n = self._n_restarts_dev[None]
            self._n_restarts_dev[None] = n + 1
            if n < ti.static(_MAX_RECORDED_RESTARTS):
                self._restart_iters_dev[n] = k
        else:
            t_k = self._t_scalar[None]
            t_k_new = 0.5 * (1.0 + ti.sqrt(1.0 + 4.0 * t_k * t_k))
            self._momentum_coef[None] = (t_k - 1.0) / t_k_new
            self._t_scalar[None] = t_k_new
        for I in ti.grouped(y):
            if ti.static(self._kind == "scalar"):
                if restart == 1:
                    y[I] = d_new[I]
                else:
                    y[I] = d_new[I] + self._momentum_coef[None] * (d_new[I] - d[I])
            else:
                for c in ti.static(range(self._vdim)):
                    if restart == 1:
                        y[I][c] = d_new[I][c]
                    else:
                        y[I][c] = d_new[I][c] + self._momentum_coef[None] * (d_new[I][c] - d[I][c])

    def solve(
        self,
        d: ti.template(),
        d_old: ti.template(),
        lipschitz: float | None = None,
        max_iter: int = 100,
        tol: float = 1e-6,
        rtol: float = 0.0,
        atol: float | None = None,
        atol_state: float | None = None,
        dtol: float | None = None,
        active_frac_cap: float | None = None,
        ub_scalar: float = 1.0,
        ub_field: Any = None,
        adaptive_restart: bool = True,
        verbose: int = 1,
        check_interval: int = 10,
        stop_units: str = "step",
        diagonal_majorizer: Any = None,
        certificate_scale: float | None = None,
        certificate_tol: float | None = None,
    ) -> dict[str, Any]:
        """Solve in place with FISTA; returns the diagnostics dict.

        Stops on the first of: ``||r||_2 <= max(atol, rtol*||r_0||_2)`` with
        ``r = d - P(d - step*grad)``; ``min(||r||_inf, ||r||_2/sqrt(N_active)) < atol_state``
        (``N_active = #{r_i != 0}``, grid-size independent); ``max|Δd| < dtol`` over
        the last ``check_interval`` iterations (absolute: a tiny ``1/L`` step can
        trip it while still crawling).

        Args:
            tol: absolute floor used when ``atol`` is None.
            stop_units: ``"step"`` tests ``r`` with ``step = 1/L`` (a tolerance of
                ``L*tol`` on the gradient); ``"gradient"`` uses ``step = 1``,
                the KKT residual in operator units.
            ub_field: per-dof upper bound replacing ``ub_scalar`` everywhere.
            diagonal_majorizer: frozen positive field ``P`` with ``diag(P) >= A``
                (Loewner); uses metric projection, requires ``stop_units="gradient"``.
            certificate_scale, certificate_tol: arm the natural-map certificate
                ``max|d - clip(d - grad/a0)| < tol`` as the only successful exit;
                ``atol_state``/``dtol`` then stop with ``converged=False``.
            active_frac_cap: with ``atol_state``, exit unconverged once more than
                this fraction of the grid is moving.
            verbose: 0 silent, 1 final, 2 every check (also counts bound violations).
        """
        self.reset_diagnostics()
        t_start = time.time()

        if not self._finalized:
            self.finalize()

        if (certificate_scale is None) != (certificate_tol is None):
            raise ValueError("certificate_scale and certificate_tol must be supplied together")
        if certificate_tol is not None and (
            stop_units != "gradient"
            or not all(math.isfinite(v) and v > 0 for v in (certificate_scale, certificate_tol))
        ):
            raise ValueError(
                "KKT certificate requires finite positive scale/tolerance and gradient units"
            )

        if diagonal_majorizer is not None:
            if self._kind != "scalar" or tuple(diagonal_majorizer.shape) != tuple(d.shape):
                raise ValueError("diagonal_majorizer requires a matching scalar layout")
            if stop_units != "gradient":
                raise ValueError("diagonal_majorizer requires physical gradient stopping units")
            if self._validate_majorizer(diagonal_majorizer):
                raise ValueError("diagonal_majorizer must be finite and strictly positive")
            # Contract: diag(P) >= A in the Loewner order (not an arbitrary Jacobi diagonal).
            lipschitz = 1.0

        if lipschitz is None:
            if verbose >= 1:
                print(f"[{self.name}] Estimating Lipschitz constant via power iteration...")
            lipschitz = self.estimate_lipschitz(d, num_iter=10, rtol=tol)
            if verbose >= 1:
                print(f"[{self.name}] Estimated L = {lipschitz:.3e}")

        L_FLOOR = 1e-12 if self.dtype == ti.f64 else 1e-6
        lipschitz_clamped = False
        if lipschitz < L_FLOOR:
            lipschitz_clamped = True
            lipschitz = L_FLOOR
        step_size = 1.0 / lipschitz

        self._step_scalar[None] = step_size
        if stop_units not in ("step", "gradient"):
            raise ValueError(f"stop_units must be 'step' or 'gradient'; got {stop_units!r}")
        # step the stopping tests certify with; the iteration always uses step_size
        kkt_step = step_size if stop_units == "step" else 1.0
        if certificate_scale is not None:
            kkt_step = 1.0 / certificate_scale
        self._ub_scalar[None] = ub_scalar
        ub_is_field = ub_field is not None
        ub_obj = ub_field if ub_is_field else self._ub_scalar
        if ub_is_field:
            self.project_box(d, d, d_old, ub_field)
        else:
            self.project_box_scalar_ub(d, d, d_old, ub_scalar)

        self.copy(self.y, d)  # y^0 = d^0
        self.copy(self.d_prev, d)  # d^{-1} = d^0
        self._t_scalar[None] = 1.0
        self._n_restarts_dev[None] = 0

        atol_eff = tol if atol is None else atol
        pg_norm_0 = 0.0
        if rtol > 0.0:
            self.apply_A(self.tmp, d)
            self._compute_grad(self.g, self.tmp, self._rhs)
            pg_norm_0 = self.projected_grad_norm(
                d, self.g, d_old, ub_scalar, kkt_step, ub_field=ub_field
            )
            self._step_scalar[None] = step_size  # the helper wrote kkt_step there
        stop_thresh = max(atol_eff, rtol * pg_norm_0)

        converged = False
        pg_norm = 0.0

        track_delta = dtol is not None
        stop_reason: str | None = None
        pg_inf = float("nan")
        n_active = -1
        state_resid = float("nan")
        delta_inf = float("nan")
        raw_gradient_l2 = float("nan")
        free_set_residual_l2 = float("nan")
        projected_residual_inf = float("nan")
        projected_residual_rms = float("nan")
        n_free = -1
        n_lower_active = -1
        n_upper_active = -1
        if track_delta:
            self.reset_delta_max()

        # Restart evidence accumulates on device; read back once after the loop.
        restart_test_ran = False

        for k in range(max_iter):
            self.apply_A(self.tmp, self.y)
            self._compute_grad(self.g, self.tmp, self._rhs)

            d_new = self.tmp2
            if diagonal_majorizer is None:
                self._fista_project_step(
                    d_new, self.y, self.g, d_old, ub_obj, self._step_scalar, ub_is_field
                )
            else:
                self._diagonal_project_step(
                    d_new, self.y, self.g, d_old, diagonal_majorizer, ub_obj, ub_is_field
                )

            # Restart dot and max|Δd| read (d_new, d), so both run before ``d`` is
            # overwritten, fused into one pass when both are armed.
            restart_armed = adaptive_restart and k > 0
            if restart_armed:
                self.momentum_restart_fold(self.g, d_new, d, accumulate_delta=track_delta)
                restart_test_ran = True
            elif track_delta:
                self._accumulate_delta_max(d_new, d)

            self._fista_momentum_restart(self.y, d_new, d, k, 1 if restart_armed else 0)

            self.copy(d, d_new)

            if (k + 1) % check_interval == 0 or k == max_iter - 1:
                # Certify the stored iterate: self.g above is the gradient at y^k.
                self.apply_A(self.tmp, d)
                self._compute_grad(self.g, self.tmp, self._rhs)
                kkt = self.kkt_diagnostics(d, self.g, d_old, ub_scalar, kkt_step, ub_field=ub_field)
                # kkt_diagnostics overwrote the step scalar the update kernels read.
                self._step_scalar[None] = step_size
                pg_norm = float(kkt["projected_residual_l2"])
                raw_gradient_l2 = float(kkt["raw_gradient_l2"])
                free_set_residual_l2 = float(kkt["free_set_residual_l2"])
                projected_residual_inf = float(kkt["projected_residual_inf"])
                projected_residual_rms = float(kkt["projected_residual_rms"])
                n_free = int(kkt["n_free"])
                n_lower_active = int(kkt["n_lower_active"])
                n_upper_active = int(kkt["n_upper_active"])
                if atol_state is not None:
                    n_active = int(kkt["n_moving"])
                    pg_inf = projected_residual_inf
                    state_resid = self.state_aware_residual(pg_norm, n_active, pg_inf)
                if track_delta:
                    delta_inf = self.read_delta_max()
                    self.reset_delta_max()

                if verbose >= 2:
                    self.print_convergence(k + 1, pg_norm)

                # A supplied certificate is the only successful exit; state/delta
                # thresholds only limit work. see lesson L304
                if certificate_tol is not None:
                    if (
                        math.isfinite(raw_gradient_l2)
                        and math.isfinite(pg_norm)
                        and projected_residual_inf < certificate_tol
                    ):
                        converged, stop_reason = True, "kkt_certificate"
                    elif atol_state is not None and state_resid < atol_state:
                        stop_reason = "atol_state_uncertified"
                        break
                    elif track_delta and delta_inf < dtol:
                        stop_reason = "dtol_uncertified"
                        break
                elif pg_norm <= stop_thresh:
                    converged, stop_reason = True, "pg_norm"
                elif atol_state is not None and state_resid < atol_state:
                    converged, stop_reason = True, "atol_state"
                elif track_delta and delta_inf < dtol:
                    converged, stop_reason = True, "dtol"
                elif (
                    active_frac_cap is not None
                    and atol_state is not None
                    and n_active > active_frac_cap * self._total_elements
                ):
                    # Relief valve: when more than ``active_frac_cap`` of the grid is
                    # moving (broad nucleation), exit unconverged; the box keeps the progress.
                    stop_reason = "active_frac_cap"
                    break

                if converged:
                    if verbose >= 1:
                        print(
                            f"[{self.name}] Converged in {k + 1} iterations "
                            f"(pg_norm={pg_norm:.3e}, reason={stop_reason})"
                        )
                    break

        t_end = time.time()
        n_restarts = int(self._n_restarts_dev[None]) if restart_test_ran else 0
        restart_iters: list[int] = []
        if n_restarts > 0:
            recorded = self._restart_iters_dev.to_numpy()
            restart_iters = [int(v) for v in recorded[: min(n_restarts, _MAX_RECORDED_RESTARTS)]]
        restart_dot = float(self._restart_dot[None]) if restart_test_ran else float("nan")
        violations = 0
        if verbose >= 2:
            violations = self.count_constraint_violations(
                d, d_old, ub_scalar, eps=1e-6, ub_field=ub_field
            )

        self.diagnostics.update(
            {
                "converged": converged,
                "iterations": min(k + 1, max_iter),
                "residual_norm": pg_norm,
                "stop_units": stop_units,
                "pg_norm_0": pg_norm_0,
                "stop_thresh": stop_thresh,
                "constraint_violations": violations,
                "wall_time": t_end - t_start,
                "diagonal_preconditioned": diagonal_majorizer is not None,
                "certificate_scale": certificate_scale,
                "certificate_tol": certificate_tol,
                "lipschitz": lipschitz,
                "lipschitz_clamped": lipschitz_clamped,
                # NaN/-1 mean "not measured" (knob off), never zero.
                "stop_reason": stop_reason,
                "atol_state": atol_state,
                "dtol": dtol,
                "pg_inf_norm": pg_inf,
                "n_active": n_active,
                "state_residual": state_resid,
                "delta_inf": delta_inf,
                # The raw gradient is diagnostic only: nonzero at a bound-constrained optimum.
                "raw_gradient_l2": raw_gradient_l2,
                "free_set_residual_l2": free_set_residual_l2,
                "projected_residual_l2": pg_norm,
                "projected_residual_inf": projected_residual_inf,
                "projected_residual_rms": projected_residual_rms,
                "n_free": n_free,
                "n_lower_active": n_lower_active,
                "n_upper_active": n_upper_active,
                # ``restart_dot`` is NaN when the test never ran.
                "adaptive_restart": adaptive_restart,
                "n_restarts": n_restarts,
                "restart_iterations": restart_iters,
                "restart_dot": restart_dot,
            }
        )

        if verbose >= 1 and not converged:
            print(f"[{self.name}] Max iterations reached ({max_iter}), pg_norm={pg_norm:.3e}")
        if verbose >= 1 and violations > 0:
            print(f"[{self.name}] WARNING: {violations} constraint violations detected!")

        return self.get_diagnostics()

    def solve_warmup(
        self,
        d: ti.template(),
        d_old: ti.template(),
        max_iter: int = 50,
        lipschitz: float | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Fixed-budget FISTA solve with relaxed ``tol=1e-4`` (hybrid warmup)."""
        return self.solve(
            d,
            d_old,
            lipschitz=lipschitz,
            max_iter=max_iter,
            tol=1e-4,
            verbose=kwargs.get("verbose", 1),
            **{k: v for k, v in kwargs.items() if k != "verbose"},
        )
