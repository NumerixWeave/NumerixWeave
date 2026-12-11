"""Fletcher-Reeves nonlinear CG on Taichi fields with Armijo backtracking.

Entry point: :class:`FRNCGOptimizer`. ``beta = ||g_{k+1}||^2 / ||g_k||^2``;
restarts with steepest descent on a non-descent direction and every
``restart_period`` iterations.
"""

from typing import Any

import taichi as ti

from .base import NonlinearBase, NonlinLayout

float_type = ti.f64


@ti.data_oriented
class FRNCGOptimizer(NonlinearBase):
    """Fletcher-Reeves nonlinear CG optimizer over a :class:`NonlinLayout` field.

    With ``use_ad=True`` in :meth:`set_objective`, ``x`` and ``loss`` must be
    created with ``needs_grad=True``.
    """

    def __init__(
        self,
        layout: NonlinLayout,
        dtype=ti.f64,
        reduction_mode: str = "kahan",
        line_search: str = "armijo",
        armijo_c1: float = 1e-4,
        armijo_rho: float = 0.5,
        alpha_init: float = 1.0,
        restart_period: int | None = None,
        max_ls_iters: int = 20,
        tol_grad: float = 1e-6,
        name: str = "FR_NCG",
        *,
        reductions=None,
    ):
        """``restart_period`` defaults to ``total_dof // 10`` clamped to ``[10, 50]``; only ``"armijo"`` line search."""
        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=name,
            reductions=reductions,
        )

        assert line_search == "armijo", "Only Armijo line search currently supported"

        self.line_search = line_search
        self.armijo_c1 = armijo_c1
        self.armijo_rho = armijo_rho
        self.alpha_init = alpha_init
        self.max_ls_iters = max_ls_iters
        self.tol_grad = tol_grad

        # Default restart period: problem size / 10, capped at 50
        if restart_period is None:
            restart_period = min(max(layout.total_dof() // 10, 10), 50)
        self.restart_period = restart_period

        self.x = None
        self.g = None
        self.loss = None

        self.alpha_prev = alpha_init

    def allocate_workspace(self):
        self.d = self.build_field("d")
        self.g_old = self.build_field("g_old")
        self.x_trial = self.build_field("x_trial")

        self.place_fields(self.d, self.g_old, self.x_trial)

        self._ensure_open_builder()
        self.g_norm_sq = ti.field(dtype=self.dtype, name=f"{self.name}_g_norm_sq")
        self.g_old_norm_sq = ti.field(dtype=self.dtype, name=f"{self.name}_g_old_norm_sq")
        self.beta_fr = ti.field(dtype=self.dtype, name=f"{self.name}_beta_fr")
        self.g_dot_d = ti.field(dtype=self.dtype, name=f"{self.name}_g_dot_d")

        self.builder.place(self.g_norm_sq, self.g_old_norm_sq, self.beta_fr, self.g_dot_d)

    def reset(self):
        self.zero_fields(self.d, self.g_old)
        self.g_norm_sq[None] = 0.0
        self.g_old_norm_sq[None] = 0.0
        self.beta_fr[None] = 0.0
        self.alpha_prev = self.alpha_init

    def _eval_f(self) -> float:
        self.loss[None] = 0.0
        assert self._eval_objective is not None, "Objective not set"
        self._eval_objective()
        return float(self.loss[None])

    def _eval_f_at(self, x_field) -> float:
        """Objective at ``x_field``; ``self.x`` is restored afterwards (``tmp`` is the backup)."""
        self.copy(self.tmp, self.x)
        self.copy(self.x, x_field)
        f_val = self._eval_f()
        self.copy(self.x, self.tmp)
        return f_val

    def _eval_g(self) -> None:
        if self._use_ad:
            self.x.grad.fill(0)
            self.loss[None] = 0.0
            with ti.ad.Tape(loss=self.loss):
                self._eval_objective()
            self.copy(self.g, self.x.grad)
        else:
            assert self._eval_gradient is not None, "Gradient kernel required when use_ad=False"
            self._eval_gradient()

    @ti.kernel
    def _compose_trial(
        self,
        x_trial: ti.template(),
        x: ti.template(),
        d: ti.template(),
        alpha: float_type,
    ):
        for I in ti.grouped(x):
            x_trial[I] = x[I] + alpha * d[I]

    @ti.kernel
    def _compute_beta_and_direction(self, d: ti.template(), g: ti.template(), beta: ti.template()):
        for I in ti.grouped(d):
            d[I] = -g[I] + beta[None] * d[I]

    @ti.kernel
    def _steepest_descent_direction(self, d: ti.template(), g: ti.template()):
        for I in ti.grouped(d):
            d[I] = -g[I]

    def _compute_fr_coefficient(self) -> float:
        """``beta = ||g_k||^2 / ||g_{k-1}||^2`` (0 when the old norm is below 1e-14)."""
        self.dot_into(self.g_norm_sq, self.g, self.g)

        g_norm_sq_val = self.g_norm_sq[None]
        g_old_norm_sq_val = self.g_old_norm_sq[None]

        beta = 0.0 if g_old_norm_sq_val < 1e-14 else g_norm_sq_val / g_old_norm_sq_val

        self.beta_fr[None] = beta
        return beta

    def _check_descent_direction(self) -> tuple:
        """``(g^T d < 0, g^T d)``."""
        self.dot_into(self.g_dot_d, self.g, self.d)
        g_dot_d_val = self.g_dot_d[None]
        return (g_dot_d_val < 0.0, g_dot_d_val)

    def _armijo_line_search(self, f0: float, g_dot_d_val: float) -> dict[str, Any]:
        """Armijo backtracking ``f(x + a d) <= f(x) + c1 a g^T d``, warm-started from the last step.

        Returns:
            dict with ``alpha``, ``f_new``, ``accepted``, ``ls_iters``.
        """
        alpha = self.alpha_prev

        if alpha <= 0 or alpha > 10.0:
            alpha = self.alpha_init

        for ls_iter in range(self.max_ls_iters):
            self._compose_trial(self.x_trial, self.x, self.d, alpha)

            f_trial = self._eval_f_at(self.x_trial)

            armijo_rhs = f0 + self.armijo_c1 * alpha * g_dot_d_val

            if f_trial <= armijo_rhs:
                self.alpha_prev = alpha
                return {
                    "alpha": alpha,
                    "f_new": f_trial,
                    "accepted": True,
                    "ls_iters": ls_iter + 1,
                }

            alpha *= self.armijo_rho

            if alpha < 1e-16:
                break

        return {
            "alpha": alpha,
            "f_new": f_trial if "f_trial" in locals() else f0,
            "accepted": False,
            "ls_iters": self.max_ls_iters,
        }

    def step(self, iter_num: int) -> dict[str, Any]:
        """One FR-NCG iteration; ``iter_num`` drives the periodic restart. Returns a diagnostics dict."""
        f0 = self._eval_f()
        self._eval_g()

        is_first_or_restart = iter_num == 0 or (
            self.restart_period > 0 and iter_num % self.restart_period == 0
        )

        restarted = False
        restart_reason = None
        beta = 0.0

        g_dot_d_val = None

        if is_first_or_restart:
            self._steepest_descent_direction(self.d, self.g)
            restarted = True
            restart_reason = "first_iter" if iter_num == 0 else "periodic"
            beta = 0.0
            self.dot_into(self.g_dot_d, self.g, self.d)
            g_dot_d_val = self.g_dot_d[None]
        else:
            beta = self._compute_fr_coefficient()

            self._compute_beta_and_direction(self.d, self.g, self.beta_fr)

            is_descent, g_dot_d_val = self._check_descent_direction()
            if not is_descent:
                self._steepest_descent_direction(self.d, self.g)
                restarted = True
                restart_reason = "non_descent"
                beta = 0.0
                self.dot_into(self.g_dot_d, self.g, self.d)
                g_dot_d_val = self.g_dot_d[None]

        if g_dot_d_val >= 0:
            self._steepest_descent_direction(self.d, self.g)
            self.dot_into(self.g_dot_d, self.g, self.d)
            g_dot_d_val = self.g_dot_d[None]
            restarted = True
            restart_reason = "emergency_descent"
            beta = 0.0

        ls_result = self._armijo_line_search(f0, g_dot_d_val)

        alpha = ls_result["alpha"]
        f_new = ls_result["f_new"]
        ls_accepted = ls_result["accepted"]

        if not ls_accepted:
            self._steepest_descent_direction(self.d, self.g)
            self.dot_into(self.g_dot_d, self.g, self.d)
            g_dot_d_val = self.g_dot_d[None]
            ls_result = self._armijo_line_search(f0, g_dot_d_val)

            alpha = ls_result["alpha"]
            f_new = ls_result["f_new"]
            ls_accepted = ls_result["accepted"]

            if ls_accepted:
                restarted = True
                restart_reason = "ls_failure_recovery"
                beta = 0.0

        if ls_accepted and alpha > 0:
            self.copy(self.g_old, self.g)
            self.copy_scalar(self.g_old_norm_sq, self.g_norm_sq)

            # x_trial already holds x + alpha d from the line search.
            self.copy(self.x, self.x_trial)

            self._eval_g()

        g_norm = self.norm2(self.g)

        return {
            "f_new": f_new,
            "f_old": f0,
            "alpha": alpha,
            "beta": beta,
            "restarted": restarted,
            "restart_reason": restart_reason,
            "ls_iters": ls_result["ls_iters"],
            "ls_accepted": ls_accepted,
            "g_norm": g_norm,
            "g_dot_d": g_dot_d_val,
        }

    def solve(
        self,
        x,
        g,
        loss,
        max_iters: int = 100,
        tol: float | None = None,
        tol_f: float | None = None,
        verbose: bool = False,
        log_every: int = 1,
        max_consecutive_failures: int = 5,
    ) -> dict[str, Any]:
        """Run FR-NCG from ``x`` (updated in place).

        ``tol`` is the gradient-norm tolerance (default ``tol_grad``); ``tol_f`` an
        optional relative objective-change tolerance.

        Returns:
            dict with ``status`` (``"converged"``, ``"converged_f"``, ``"max_iters"``,
            ``"line_search_failed"``), ``iters``, ``f``, ``grad_norm``,
            ``total_ls_iters``, ``num_restarts``, ``history`` (verbose only).
        """
        self.x = x
        self.g = g
        self.loss = loss

        self.finalize()

        tol = tol if tol is not None else self.tol_grad

        self.reset()

        consecutive_failures = 0
        total_ls_iters = 0
        num_restarts = 0
        history = [] if verbose else None

        f_old = None

        for i in range(max_iters):
            diags = self.step(i)

            total_ls_iters += diags["ls_iters"]
            if diags["restarted"]:
                num_restarts += 1

            if not diags["ls_accepted"]:
                consecutive_failures += 1
                if verbose and i % log_every == 0:
                    print(f"Iter {i:4d}: Line search failed ({consecutive_failures} consecutive)")

                if consecutive_failures >= max_consecutive_failures:
                    if verbose:
                        print(
                            f"\nStopping: {consecutive_failures} consecutive line search failures"
                        )
                    return {
                        "status": "line_search_failed",
                        "iters": i + 1,
                        "f": diags["f_new"],
                        "grad_norm": diags["g_norm"],
                        "total_ls_iters": total_ls_iters,
                        "num_restarts": num_restarts,
                        "history": history,
                    }
            else:
                consecutive_failures = 0

            if verbose and i % log_every == 0:
                restart_str = f" [R:{diags['restart_reason']}]" if diags["restarted"] else ""
                print(
                    f"Iter {i:4d}: f={diags['f_new']:.6e}, ||g||={diags['g_norm']:.6e}, "
                    f"α={diags['alpha']:.4e}, β={diags['beta']:.4e}, "
                    f"ls={diags['ls_iters']}{restart_str}"
                )

            if history is not None:
                history.append(diags)

            if diags["g_norm"] < tol:
                if verbose:
                    print(f"\nConverged: ||g|| = {diags['g_norm']:.6e} < {tol:.6e}")
                return {
                    "status": "converged",
                    "iters": i + 1,
                    "f": diags["f_new"],
                    "grad_norm": diags["g_norm"],
                    "total_ls_iters": total_ls_iters,
                    "num_restarts": num_restarts,
                    "history": history,
                }

            if tol_f is not None and f_old is not None:
                f_change = abs(diags["f_new"] - f_old)
                f_scale = max(1.0, abs(f_old), abs(diags["f_new"]))
                rel_f_change = f_change / f_scale

                if rel_f_change < tol_f:
                    if verbose:
                        print(f"\nConverged: relative f change = {rel_f_change:.6e} < {tol_f:.6e}")
                    return {
                        "status": "converged_f",
                        "iters": i + 1,
                        "f": diags["f_new"],
                        "grad_norm": diags["g_norm"],
                        "total_ls_iters": total_ls_iters,
                        "num_restarts": num_restarts,
                        "history": history,
                    }

            f_old = diags["f_new"]

        if verbose:
            print(f"\nMax iterations ({max_iters}) reached")

        final_f = self._eval_f()
        self._eval_g()
        final_g_norm = self.norm2(self.g)

        return {
            "status": "max_iters",
            "iters": max_iters,
            "f": final_f,
            "grad_norm": final_g_norm,
            "total_ls_iters": total_ls_iters,
            "num_restarts": num_restarts,
            "history": history,
        }
