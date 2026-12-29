"""Box-constrained two-metric projected L-BFGS on scalar fields.

Entry point: :class:`LBFGSBoxAdapter`, minimising ``E(x)`` over
``lb <= x <= ub`` (``lb == ub`` freezes a component). Epsilon-active set from
gradient projection, ``-H g`` on the free set and ``-g`` on the active set,
projected Armijo on the actual displacement, relative curvature-pair test.
Success only when ``|x - P(x - g / a0)|_inf`` (units of ``a0``) is below tolerance, and with a second
tolerance its Euclidean norm too.
"""

# No ``from __future__ import annotations``: Taichi kernels below.

import math
from typing import Any

import numpy as np
import taichi as ti

from ..utils.backend import coefficient_kernel
from ..utils.reductions import finite_as, isnan_as
from .base import NonlinLayout, spans_ranks
from .lbfgs_adapt import LBFGSAdapter

_ACTIVE = 1
_FIXED = 2


@ti.data_oriented
class LBFGSBoxAdapter(LBFGSAdapter):
    """Two-metric projected L-BFGS on a box (scalar layouts).

    Kernel scalars are ``float`` (``default_fp``; f64 for f64 fields, see
    ``coefficient_kernel``). The closures read ``x`` and write ``g`` / ``loss[None]``;
    the solver swaps trial points into ``x``.

    A ``space`` works as in :class:`LBFGSAdapter`; the active count, the natural map, the test
    for non-finite input and the largest step also cover the owned entries of all ranks, and
    ``x`` and ``lb`` are read on owned entries only. :meth:`natural_map_residual` is then a
    collective.
    """

    ROUTES_COLLECTIVE_SPACE = True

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
        *,
        reductions=None,
        history_backend: str = "auto",
        space=None,
    ):
        problem = None
        self.eps_active = self.curvature_eps = 0.0
        try:
            if layout.kind != "scalar":
                raise ValueError("LBFGSBoxAdapter supports scalar layouts only (per-dof box).")
            self.eps_active = float(eps_active)
            self.curvature_eps = float(curvature_eps)
        except (TypeError, ValueError) as exc:
            if not spans_ranks(space):
                raise
            problem = exc
        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            history_size=history_size,
            line_search="armijo",
            armijo_c1=armijo_c1,
            max_ls_evals=max_ls_evals,
            name=name,
            reductions=reductions,
            history_backend=history_backend,
            space=space,
        )
        if problem is not None:
            self._refuse(problem)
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
        if self.history_backend == "device":
            self._invalid_map = ti.field(ti.i32)
            self.builder.place(self._invalid_map)
        if self._owned_only:
            # Lanes 0 to 3 and 8 of ``_box_out`` on their way through the reduction over the ranks.
            self._map_max = ti.field(self._reduce_dtype)
            self._step_max = ti.field(self._reduce_dtype)
            self._poison_sum = ti.field(self._reduce_dtype)
            self._active_sum = ti.field(self._reduce_dtype)
            self._map_sq = ti.field(self._reduce_dtype)
            self.builder.place(self._map_max, self._step_max, self._poison_sum, self._active_sum)
            self.builder.place(self._map_sq)
        self.builder.place(self._ub)
        self.builder.dense(ti.i, 9).place(self._box_out)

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
                if ti.static(self._owned_only):
                    n_active[2] += ti.cast(self._owned_space._is_owned(I), self._reduce_dtype)
                else:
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

    @coefficient_kernel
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
    def _count_nonfinite(self, x: ti.template(), lb: ti.template()) -> ti.i32:
        """Components where ``x`` or ``lb`` is not finite (bit test, safe under fast math)."""
        n = 0
        for I in ti.grouped(x):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            if not (finite_as(x[I], self.dtype) and finite_as(lb[I], self.dtype)):
                n += 1
        return n

    def _nonfinite_inputs(self, x, lb) -> int:
        """:meth:`_count_nonfinite`, over every rank."""
        n = self._count_nonfinite(x, lb)
        if self._owned_space is None:
            return n
        self.dot_acc[None] = n
        self._sum_over_ranks(self.dot_acc)
        return round(self.dot_acc[None])

    @ti.kernel
    def _project_in_place(self, x: ti.template(), lb: ti.template()):
        ub = self._ub[None]
        for I in ti.grouped(x):
            x[I] = ti.max(lb[I], ti.min(ub, x[I]))

    @coefficient_kernel
    def _natural_map(
        self,
        x: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        inv_a0: float,
        out: ti.template(),
    ):
        """``out[0] = max |x - P(x - g / a0)|`` and ``out[8]`` the sum of its squares; ``out[1]`` flags
        nonfinite input before projection."""
        out[0] = 0.0
        out[1] = 0.0
        out[8] = 0.0
        if ti.static(self.history_backend == "device"):
            self._invalid_map[None] = 0
        ub = self._ub[None]
        for I in ti.grouped(x):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            valid = finite_as(x[I], self.dtype) and finite_as(g[I], self.dtype)
            if ti.static(self.history_backend == "device"):
                if not valid:
                    self._invalid_map[None] = 1
                out[1] += ti.select(valid, x[I] + g[I], 0.0)
            else:
                out[1] += ti.select(valid, x[I] + g[I], float("nan"))
            target = ti.max(lb[I], ti.min(ub, x[I] - inv_a0 * g[I]))
            n = x[I] - target
            ti.atomic_max(out[0], ti.abs(n))
            out[8] += ti.cast(n, self._reduce_dtype) ** 2
        if ti.static(self.history_backend == "device"):
            out[1] = self._invalid_map[None] or not finite_as(out[1], self._reduce_dtype)

    @ti.kernel
    def _max_abs_diff(self, a: ti.template(), b: ti.template(), out: ti.template()):
        out[3] = 0.0
        for I in ti.grouped(a):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            ti.atomic_max(out[3], ti.abs(a[I] - b[I]))

    @ti.kernel
    def _gather_pair_scalars(self, out: ti.template()):
        """``out[4:7] = (sTy, yTy, sTs)`` on device, so they ride the single bank readback."""
        out[4] = self.sTy[None]
        out[5] = self.yTy[None]
        out[6] = self.sTs[None]

    @ti.kernel
    def _unpack_bank(self):
        self._map_max[None] = self._box_out[0]
        self._poison_sum[None] = self._box_out[1]
        self._active_sum[None] = self._box_out[2]
        self._step_max[None] = self._box_out[3]
        self._map_sq[None] = self._box_out[8]

    @ti.kernel
    def _pack_bank(self):
        self._box_out[0] = self._map_max[None]
        self._box_out[1] = self._poison_sum[None]
        self._box_out[2] = self._active_sum[None]
        self._box_out[3] = self._step_max[None]
        self._box_out[8] = self._map_sq[None]

    def _bank(self):
        """``_box_out`` on the host. With a space its lanes 0 to 3 and 8, local until here, are
        reduced over the ranks first; the pair products in lanes 4 to 6 are global already."""
        if self._owned_space is not None:
            self._unpack_bank()
            self._owned_space.max_scalars((self._map_max, self._step_max))
            self._sum_over_ranks(self._poison_sum, self._active_sum, self._map_sq)
            self._pack_bank()
        return self._box_out.to_numpy()

    def _eval_f(self) -> float:
        self._n_f += 1
        return super()._eval_f()

    def _eval_g(self) -> None:
        self._n_g += 1
        super()._eval_g()

    def _read_bank(self, x, g, lb, residual_scale: float) -> tuple[float, float, int]:
        """``(natural map inf-norm, its 2-norm, n_active)`` in one transfer; NaN inf-norm on
        non-finite input."""
        self._natural_map(x, g, lb, 1.0 / float(residual_scale), self._box_out)
        bank = self._bank()
        kkt, n_active = self._decode_bank(bank)[:2]
        return kkt, math.sqrt(bank[8]), n_active

    def _decode_bank(self, bank) -> tuple[float, int, float, float, float, float]:
        m, poison, n_active, step_inf, sTy, yTy, sTs = (float(v) for v in bank[:7])
        if not math.isfinite(poison) or (self.history_backend == "device" and poison != 0):
            m = float("nan")
        return m, round(n_active), step_inf, sTy, yTy, sTs

    @staticmethod
    def _check_scale(residual_scale) -> None:
        a0 = float(residual_scale)
        if not (math.isfinite(a0) and a0 > 0.0):
            raise ValueError(
                f"LBFGSBoxAdapter.solve: residual_scale must be > 0, got {residual_scale!r}"
            )

    def natural_map_residual(self, x, g, lb, residual_scale: float) -> float:
        """``|x - P(x - g / a0)|_inf`` (NaN if any component is non-finite)."""
        if self._owned_only:
            self._admit_solve(
                lambda: self._check_scale(residual_scale),
                fields={"x": x, "g": g, "lb": lb},
                call="natural_map_residual",
                residual_scale=residual_scale,
            )
        elif self.space is not None:
            self._check_fields({"x": x, "g": g, "lb": lb})
        return self._read_bank(x, g, lb, residual_scale)[0]

    @ti.kernel
    def _box_direction_finish(self, g: ti.template()):
        for I in ti.grouped(self.p):
            if self.mask[I] == _ACTIVE:
                self.p[I] = -g[I]
            elif self.mask[I] == _FIXED:
                self.p[I] = 0
        self._device_dot(g, self.p, 0, False, self.reduction_mode == "pairwise")
        self._box_out[7] = isnan_as(self.dot_acc[None], self._reduce_dtype) or not (
            self.dot_acc[None] < 0
        )
        for I in ti.grouped(self.p):
            if self._box_out[7] != 0:
                self.p[I] = ti.select(self.mask[I] == _FIXED, 0.0, -g[I])

    @ti.kernel
    def _displacement_and_slope(self, x: ti.template(), g: ti.template()) -> ti.f64:
        for I in ti.grouped(x):
            self.q[I] = self.x_trial[I] - x[I]
        self._device_dot(g, self.q, 0, False, self.reduction_mode == "pairwise")
        return self.dot_acc[None]

    @ti.kernel
    def _accept_box_trial(self, x: ti.template(), g: ti.template()):
        self._box_out[3] = 0
        for I in ti.grouped(x):
            ti.atomic_max(self._box_out[3], ti.abs(self.x_trial[I] - x[I]))
            self.g_trial[I] = g[I]
            x[I] = self.x_trial[I]

    @ti.kernel
    def _finish_box_step_device(self, g: ti.template()):
        for I in ti.grouped(g):
            self.p[I] = g[I] - self.g_trial[I]
            if self.mask[I] != 0:
                self.p[I] = 0
                self.q[I] = 0
        self._store_pair_device(self.q, self.p, True)
        self._box_out[4] = self._write_slot[None] >= 0

    def _finish_box_step(self, lb, inv_a0):
        self._finish_box_step_device(self.g)
        self._natural_map(self.x, self.g, lb, inv_a0, self._box_out)

    def _box_step(
        self,
        lb,
        f0: float,
        eps: float,
        inv_a0: float,
        stop_on_nonfinite: bool = False,
        depth_bound=None,
    ) -> dict[str, Any]:
        """One two-metric projected L-BFGS iteration at the current ``(x, g)``; one bank readback.

        ``stop_on_nonfinite``: a non-finite trial energy ends the line search with
        ``nonfinite`` set instead of halving the step.
        """
        self._mark_active(self.x, self.g, lb, eps, self._box_out)
        device = self.history_backend == "device"
        if device:
            self._compute_direction(masked=True, depth_bound=depth_bound)
            self._box_direction_finish(self.g)
        else:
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
            if stop_on_nonfinite and not math.isfinite(f_trial):
                return {"accepted": False, "nonfinite": True, "f_new": f0, "ls_evals": evals}
            if device:
                gTd = float(self._displacement_and_slope(self.x, self.g))
            else:
                self.axpby(self.q, 1.0, self.x_trial, -1.0, self.x)
                gTd = self.dot(self.g, self.q)
            if evals == 1:
                gTd_first = gTd
            # Compared as a difference: ``f0 + c1 gTd`` rounds to ``f0`` when the requested
            # decrease is below half an ulp of ``f0``, which would accept a flat trial.
            if math.isfinite(f_trial) and gTd < 0.0 and f_trial - f0 <= self.armijo_c1 * gTd:
                accepted = True
                f_new = f_trial
                break
            alpha *= 0.5
        if not accepted:
            if device:
                used_sd = bool(self._box_out[7])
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
        if device:
            self._accept_box_trial(self.x, self.g)
        else:
            self._max_abs_diff(self.x_trial, self.x, self._box_out)
            self.copy(self.g_trial, self.g)
            self.copy(self.x, self.x_trial)
        self._eval_g()
        if device:
            self._finish_box_step(lb, inv_a0)
            bank = self._box_out.to_numpy()
            kkt_l2 = math.sqrt(bank[8])
            kkt, n_active, step_inf = self._decode_bank(bank)[:3]
            pair_ok = bool(bank[4])
            used_sd = bool(bank[7])
            self._accepted_steps = min(self.M, self._accepted_steps + int(pair_ok))
        else:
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
            bank = self._bank()
            kkt_l2 = math.sqrt(bank[8])
            kkt, n_active, step_inf, sTy, yTy, sTs = self._decode_bank(bank)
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
            "kkt_l2": kkt_l2,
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
        kkt_l2_tol: float | None = None,
        dtol: float | None = None,
        eps_active: float | None = None,
        reset_history: bool = True,
        max_consecutive_failures: int = 3,
        stop_on_nonfinite_trial: bool = False,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """Minimise over ``[lb, ub]`` from ``x`` (projected first).

        ``status`` is ``"converged"`` (natural-map residual in ``residual_scale``
        units below ``kkt_tol`` and, with ``kkt_l2_tol``, its 2-norm below that), ``"stalled"``, ``"budget"``, ``"nonfinite"`` or
        ``"line_search_failed"``. ``nonfinite``: ``x``, ``lb`` or ``ub`` is not finite on entry
        (``x`` is then left as given), or the energy or the gradient is not finite at
        the start or at an accepted iterate (the last one included), or, with
        ``stop_on_nonfinite_trial``, the energy is not finite at a trial point; without it a
        non-finite trial energy halves the step like a rejected one. ``reset_history=True``
        drops the curvature pairs of a previous solve, which describe a different objective.

        With a ``space`` every rank passes the same options (``verbose`` may differ); a
        difference raises ``CollectiveFailure`` on every rank before the first evaluation.
        """
        eps_cap = self.eps_active if eps_active is None else eps_active
        self.finalize()
        # Only ranks compare the stored pairs. ``is not True``: a wrong ``reset_history`` must
        # not raise before the agreement.
        stored_pairs = 0
        if self._owned_space is not None and reset_history is not True:
            stored_pairs = self.m_size[None]
        self._admit_solve(
            lambda: self._check_scale(residual_scale),
            fields={"x": x, "g": g, "lb": lb, "loss": loss},
            verbose=verbose,
            stored_pairs=stored_pairs,
            history_size=self.M,
            armijo_c1=self.armijo_c1,
            alpha0=self.alpha0,
            gamma_rule=self.gamma_rule,
            max_ls_evals=self.max_ls_evals,
            curvature_eps=self.curvature_eps,
            ub=ub,
            residual_scale=residual_scale,
            max_iters=max_iters,
            kkt_tol=kkt_tol,
            kkt_l2_tol=kkt_l2_tol,
            dtol=dtol,
            eps_active=eps_cap,
            reset_history=reset_history,
            max_consecutive_failures=max_consecutive_failures,
            stop_on_nonfinite_trial=stop_on_nonfinite_trial,
        )
        self.x, self.g, self.loss = x, g, loss
        if reset_history:
            self.reset()
        self._n_f = 0
        self._n_g = 0
        a0 = float(residual_scale)
        self._ub[None] = float(ub)
        eps_cap = float(eps_cap)
        self._box_out.fill(0.0)
        # Checked before the projection: ``min(ub, NaN)`` evaluates to ``ub``, so a NaN in the
        # start or the bounds would otherwise be replaced by a feasible value and certified.
        if not math.isfinite(float(ub)) or self._nonfinite_inputs(x, lb) > 0:
            return {
                "status": "nonfinite",
                "converged": False,
                "iterations": 0,
                "energy_evals": 0,
                "gradient_evals": 0,
                "kkt_over_a0": float("nan"),
                "kkt_l2_over_a0": float("nan"),
                "kkt_history": [float("nan")],
                "kkt_l2_history": [float("nan")],
                "skipped_pairs": 0,
                "n_active": 0,
                "f": float("nan"),
                "step_inf": float("nan"),
                "last_line_search_failure": None,
            }
        self._project_in_place(x, lb)
        f = self._eval_f()
        self._eval_g()
        kkt, kkt_l2, n_active = self._read_bank(x, g, lb, a0)
        step_inf = float("nan")
        l2_tol = math.inf if kkt_l2_tol is None else float(kkt_l2_tol)
        history: list[float] = [kkt]
        l2_history: list[float] = [kkt_l2]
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
            if kkt < kkt_tol and kkt_l2 < l2_tol:
                status = "converged"
                break
            eps = min(eps_cap, kkt)  # Box width is 1 in damage units, so eps is in x units.
            out = self._box_step(
                lb,
                f,
                eps,
                1.0 / a0,
                stop_on_nonfinite_trial,
                self._accepted_steps if reset_history else self.M,
            )
            iterations = i + 1
            if out.get("nonfinite", False):
                status = "nonfinite"
                break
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
            kkt_l2 = out["kkt_l2"]
            history.append(kkt)
            l2_history.append(kkt_l2)
            if verbose:
                print(
                    f"[{self.name}] it {iterations}: f={f:.6e} kkt/a0={kkt:.3e} "
                    f"alpha={out['alpha']:.3e} active={n_active} pair={out['pair_accepted']}"
                )
            passed = kkt < kkt_tol and kkt_l2 < l2_tol
            if dtol is not None and step_inf < float(dtol) and not passed:
                status = "stalled"
                break
        else:
            if not (math.isfinite(kkt) and math.isfinite(f)):
                status = "nonfinite"
            else:
                status = "converged" if kkt < kkt_tol and kkt_l2 < l2_tol else "budget"
        return {
            "status": status,
            "converged": status == "converged",
            "iterations": iterations,
            "energy_evals": self._n_f,
            "gradient_evals": self._n_g,
            "kkt_over_a0": kkt,
            "kkt_l2_over_a0": kkt_l2,
            "kkt_history": history,
            "kkt_l2_history": l2_history,
            "skipped_pairs": skipped,
            "n_active": n_active,
            "f": f,
            "step_inf": step_inf,
            "last_line_search_failure": last_line_search,
        }


__all__ = ["LBFGSBoxAdapter"]
