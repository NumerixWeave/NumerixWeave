"""Box-constrained two-metric projected L-BFGS on scalar fields.

Entry point: :class:`LBFGSBoxAdapter`, minimising ``E(x)`` over
``lb <= x <= ub`` (``lb == ub`` freezes a component). Epsilon-active set from
gradient projection, ``-H g`` on the free set and ``-g`` on the active set,
projected Armijo on the actual displacement, relative curvature-pair test.
Success only when ``|x - P(x - g / a0)|_inf`` (units of ``a0``) is below tolerance.
"""

# No ``from __future__ import annotations``: Taichi kernels below.

import math
from typing import Any

import numpy as np
import taichi as ti

from .base import NonlinLayout
from .lbfgs_adapt import LBFGSAdapter

_ACTIVE = 1
_FIXED = 2


@ti.data_oriented
class LBFGSBoxAdapter(LBFGSAdapter):
    """Two-metric projected L-BFGS on a box (scalar layouts).

    Kernel scalars are ``float`` (``default_fp``). The closures read ``x`` and
    write ``g`` / ``loss[None]``; the solver swaps trial points into ``x``.
    """

    def __init__(
        self,
        layout: NonlinLayout,
        dtype=ti.f64,
        reduction_mode: str = "kahan",
        history_size: int = 10,
        armijo_c1: float = 1e-4,
        max_ls_evals: int = 60,
        eps_active: float = 1e-3,
        curvature_eps: float = 1e-8,
        name: str = "LBFGSB",
    ):
        if layout.kind != "scalar":
            raise ValueError("LBFGSBoxAdapter supports scalar layouts only (per-dof box).")
        self.eps_active = float(eps_active)
        self.curvature_eps = float(curvature_eps)
        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            history_size=history_size,
            line_search="armijo",
            armijo_c1=armijo_c1,
            max_ls_evals=max_ls_evals,
            name=name,
        )
        self._n_f = 0
        self._n_g = 0
        # Energy round-off in the backend's reduction dtype (f32 on Metal/Vulkan).
        self._energy_eps = float(
            np.finfo(np.float32 if self._reduce_dtype == ti.f32 else np.float64).eps
        )

    def allocate_workspace(self):
        super().allocate_workspace()
        self.mask = ti.field(dtype=ti.i32, name=f"{self.name}_mask")
        self.builder.dense(self.layout.axes(), self.layout.dims).place(self.mask)
        self._ub = ti.field(dtype=self.dtype, name=f"{self.name}_ub")
        self._box_out = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_box_out")
        self.builder.place(self._ub)
        self.builder.dense(ti.i, 8).place(self._box_out)

    @ti.kernel
    def _mark_active(
        self,
        x: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        eps: float,
        n_active: ti.template(),
    ):
        """``mask``: FIXED where ``lb >= ub``, ACTIVE within ``eps`` of a bound with outward gradient, else 0."""
        n_active[2] = 0.0
        ub = self._ub[None]
        for I in ti.grouped(x):
            m = 0
            lo = lb[I]
            if lo >= ub:
                m = _FIXED
            elif (x[I] <= lo + eps and g[I] > 0.0) or (x[I] >= ub - eps and g[I] < 0.0):
                m = _ACTIVE
            self.mask[I] = m
            if m != 0:
                n_active[2] += 1.0

    @ti.kernel
    def _zero_masked(self, v: ti.template()):
        for I in ti.grouped(v):
            if self.mask[I] != 0:
                v[I] = 0.0

    @ti.kernel
    def _direction_on_active(self, p: ti.template(), g: ti.template()):
        """``p = -g`` on active components, 0 on fixed ones; free ones untouched."""
        for I in ti.grouped(p):
            if self.mask[I] == _ACTIVE:
                p[I] = -g[I]
            elif self.mask[I] == _FIXED:
                p[I] = 0.0

    @ti.kernel
    def _project_trial(
        self,
        x_trial: ti.template(),
        x: ti.template(),
        p: ti.template(),
        alpha: float,
        lb: ti.template(),
    ):
        ub = self._ub[None]
        for I in ti.grouped(x):
            x_trial[I] = ti.max(lb[I], ti.min(ub, x[I] + alpha * p[I]))

    @ti.kernel
    def _project_in_place(self, x: ti.template(), lb: ti.template()):
        ub = self._ub[None]
        for I in ti.grouped(x):
            x[I] = ti.max(lb[I], ti.min(ub, x[I]))

    @ti.kernel
    def _natural_map(
        self,
        x: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        inv_a0: float,
        out: ti.template(),
    ):
        """``out[0] = max |x - P(x - g / a0)|``; ``out[1]`` sums raw ``x + g`` so a NaN survives the projection."""
        out[0] = 0.0
        out[1] = 0.0
        ub = self._ub[None]
        for I in ti.grouped(x):
            ti.atomic_add(out[1], x[I] + g[I])
            target = ti.max(lb[I], ti.min(ub, x[I] - inv_a0 * g[I]))
            n = x[I] - target
            ti.atomic_max(out[0], ti.abs(n))

    @ti.kernel
    def _max_abs_diff(self, a: ti.template(), b: ti.template(), out: ti.template()):
        out[3] = 0.0
        for I in ti.grouped(a):
            ti.atomic_max(out[3], ti.abs(a[I] - b[I]))

    @ti.kernel
    def _gather_pair_scalars(self, out: ti.template()):
        """``out[4:7] = (sTy, yTy, sTs)`` on device, so they ride the single bank readback."""
        out[4] = self.sTy[None]
        out[5] = self.yTy[None]
        out[6] = self.sTs[None]

    def _eval_f(self) -> float:
        self._n_f += 1
        return super()._eval_f()

    def _eval_g(self) -> None:
        self._n_g += 1
        super()._eval_g()

    def _read_bank(self, x, g, lb, residual_scale: float) -> tuple[float, int, float]:
        """``(natural map inf-norm, n_active, max |last step|)`` in one transfer; NaN on non-finite input."""
        self._natural_map(x, g, lb, 1.0 / float(residual_scale), self._box_out)
        return self._decode_bank(self._box_out.to_numpy())[:3]

    @staticmethod
    def _decode_bank(bank) -> tuple[float, int, float, float, float, float]:
        m, poison, n_active, step_inf, sTy, yTy, sTs = (float(v) for v in bank[:7])
        if not math.isfinite(poison):
            m = float("nan")
        return m, round(n_active), step_inf, sTy, yTy, sTs

    def natural_map_residual(self, x, g, lb, residual_scale: float) -> float:
        """``|x - P(x - g / a0)|_inf`` (NaN if any component is non-finite)."""
        return self._read_bank(x, g, lb, residual_scale)[0]

    def _box_step(self, lb, f0: float, eps: float, inv_a0: float) -> dict[str, Any]:
        """One two-metric projected L-BFGS iteration at the current ``(x, g)``; one bank readback."""
        self._mark_active(self.x, self.g, lb, eps, self._box_out)
        self.copy(self.g_cache, self.g)
        self._zero_masked(self.g)
        self._compute_direction()  # p = -H g_free (p = -g_free without history)
        self.copy(self.g, self.g_cache)
        self._direction_on_active(self.p, self.g)
        gTp = self.dot(self.g, self.p)
        used_sd = False
        if not (gTp < 0.0):
            # Projected steepest descent; Armijo below measures the actual displacement.
            used_sd = True
            self.copy(self.p, self.g)
            self.scale(self.p, -1.0)
            self._zero_masked(self.p)
            self._direction_on_active(self.p, self.g)
        # Projected Armijo on the actual displacement
        # see lesson L244
        alpha = self.alpha0
        evals = 0
        accepted = False
        f_new = f0
        gTd = 0.0
        gTd_first = 0.0
        f_trial = float("nan")
        for _ in range(self.max_ls_evals):
            evals += 1
            self._project_trial(self.x_trial, self.x, self.p, alpha, lb)
            f_trial = self._eval_f_on_field(self.x_trial)
            self.axpby(self.q, 1.0, self.x_trial, -1.0, self.x)
            gTd = self.dot(self.g, self.q)
            if evals == 1:
                gTd_first = gTd
            if math.isfinite(f_trial) and gTd < 0.0 and f_trial <= f0 + self.armijo_c1 * gTd:
                accepted = True
                f_new = f_trial
                break
            alpha *= 0.5
        if not accepted:
            # Largest requested decrease is below the energy's round-off: report ``stalled``.
            eps = self._energy_eps
            at_roundoff = abs(self.armijo_c1 * gTd_first) <= 16.0 * eps * max(1.0, abs(f0))
            return {
                "accepted": False,
                "f_new": f0,
                "alpha": 0.0,
                "ls_evals": evals,
                "used_steepest_descent": used_sd,
                "pair_accepted": False,
                "at_roundoff": at_roundoff,
                "f_trial": f_trial,
                "g_dot_displacement": gTd,
                "last_trial_alpha": alpha * 2.0,
            }
        self._max_abs_diff(self.x_trial, self.x, self._box_out)
        self.copy(self.g_trial, self.g)
        self.copy(self.x, self.x_trial)
        self._eval_g()
        self.axpby(self.p, 1.0, self.g, -1.0, self.g_trial)
        # Free-set pair with a relative curvature test, stored from these scalars: the
        # inherited ``_update_history`` would re-apply an absolute 1e-12 floor that
        # rejects valid pairs on a small-curvature energy.
        self._zero_masked(self.q)
        self._zero_masked(self.p)
        self.sTy[None] = 0.0
        self.yTy[None] = 0.0
        self.sTs[None] = 0.0
        self._triple_dots(self.q, self.p, self.sTy, self.yTy, self.sTs)
        self._gather_pair_scalars(self._box_out)
        self._natural_map(self.x, self.g, lb, inv_a0, self._box_out)
        kkt, n_active, step_inf, sTy, yTy, sTs = self._decode_bank(self._box_out.to_numpy())
        pair_ok = (
            math.isfinite(sTy)
            and sTy > 0.0
            and sTy > self.curvature_eps * math.sqrt(max(sTs, 0.0) * max(yTy, 0.0))
        )
        if pair_ok:
            self._store_pair(self.q, self.p, sTy, yTy, sTs)
        return {
            "accepted": True,
            "f_new": f_new,
            "alpha": alpha,
            "ls_evals": evals,
            "used_steepest_descent": used_sd,
            "pair_accepted": pair_ok,
            "kkt": kkt,
            "n_active": n_active,
            "step_inf": step_inf,
        }

    def _store_pair(self, s, y, sTy: float, yTy: float, sTs: float) -> None:
        """Push ``(s, y)`` with already-reduced scalars (no absolute-floor re-test)."""
        head_idx = int(self.head[None])
        self.rho[head_idx] = 1.0 / sTy
        self._update_history_kernel(s, y, head_idx)
        self.head[None] = (head_idx + 1) % self.M
        if int(self.m_size[None]) < self.M:
            self.m_size[None] = int(self.m_size[None]) + 1
        if self.gamma_rule == "(sTy)/(yTy)":
            gamma = sTy / max(yTy, 1e-300)
        else:
            gamma = sTs / max(sTy, 1e-300)
        self.gamma_last[None] = gamma

    def solve(  # type: ignore[override]
        self,
        x,
        g,
        loss,
        lb,
        *,
        ub: float = 1.0,
        residual_scale: float = 1.0,
        max_iters: int = 200,
        kkt_tol: float = 1e-4,
        dtol: float | None = None,
        eps_active: float | None = None,
        reset_history: bool = True,
        max_consecutive_failures: int = 3,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """Minimise over ``[lb, ub]`` from ``x`` (projected first).

        ``status`` is ``"converged"`` (natural-map residual in ``residual_scale``
        units below ``kkt_tol``), ``"stalled"``, ``"budget"``, ``"nonfinite"`` or
        ``"line_search_failed"``. ``reset_history=True`` drops the curvature pairs of
        a previous solve, which describe a different objective.
        """
        self.x, self.g, self.loss = x, g, loss
        self.finalize()
        if reset_history:
            self.reset()
        self._n_f = 0
        self._n_g = 0
        a0 = float(residual_scale)
        if not (math.isfinite(a0) and a0 > 0.0):
            raise ValueError(
                f"LBFGSBoxAdapter.solve: residual_scale must be > 0, got {residual_scale!r}"
            )
        self._ub[None] = float(ub)
        eps_cap = self.eps_active if eps_active is None else float(eps_active)
        self._box_out.fill(0.0)
        self._project_in_place(x, lb)
        f = self._eval_f()
        self._eval_g()
        kkt, n_active, step_inf = self._read_bank(x, g, lb, a0)
        step_inf = float("nan")
        history: list[float] = [kkt]
        skipped = 0
        failures = 0
        status = "budget"
        iterations = 0
        last_line_search = None
        for i in range(int(max_iters)):
            if not (math.isfinite(kkt) and math.isfinite(f)):
                # A non-finite energy or poisoned gradient can never certify.
                status = "nonfinite"
                break
            if kkt < kkt_tol:
                status = "converged"
                break
            eps = min(eps_cap, kkt)  # Box width is 1 in damage units, so eps is in x units.
            out = self._box_step(lb, f, eps, 1.0 / a0)
            iterations = i + 1
            if not out["accepted"]:
                last_line_search = {
                    k: out[k]
                    for k in (
                        "f_trial",
                        "g_dot_displacement",
                        "last_trial_alpha",
                        "ls_evals",
                        "at_roundoff",
                    )
                }
                failures += 1
                if out.get("at_roundoff", False):
                    status = "stalled"
                    break
                if failures >= max_consecutive_failures:
                    status = "line_search_failed"
                    break
                self.reset()
                continue
            failures = 0
            f = out["f_new"]
            if not out["pair_accepted"]:
                skipped += 1
            kkt, n_active, step_inf = out["kkt"], out["n_active"], out["step_inf"]
            history.append(kkt)
            if verbose:
                print(
                    f"[{self.name}] it {iterations}: f={f:.6e} kkt/a0={kkt:.3e} "
                    f"alpha={out['alpha']:.3e} active={n_active} pair={out['pair_accepted']}"
                )
            if dtol is not None and step_inf < float(dtol) and kkt >= kkt_tol:
                status = "stalled"
                break
        else:
            status = "converged" if (kkt < kkt_tol and math.isfinite(f)) else "budget"
        return {
            "status": status,
            "converged": status == "converged",
            "iterations": iterations,
            "energy_evals": self._n_f,
            "gradient_evals": self._n_g,
            "kkt_over_a0": kkt,
            "kkt_history": history,
            "skipped_pairs": skipped,
            "n_active": n_active,
            "f": f,
            "step_inf": step_inf,
            "last_line_search_failure": last_line_search,
        }


__all__ = ["LBFGSBoxAdapter"]
