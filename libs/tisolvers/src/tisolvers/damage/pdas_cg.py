"""Primal-dual active set (PDAS) with matrix-free masked CG for box-constrained damage.

Entry point: :class:`PDASCGSolver`. Each outer iteration classifies the active
set from the KKT signs, clamps active DOFs, and solves the free block with an
unpreconditioned masked CG. Masks are ``1 = free, 0 = active``.
"""

import time
import warnings
from typing import Any

import taichi as ti

from .base import ConstrainedDamageBase, DamageLayout


@ti.func
def _component_is_active(dk, gk, lbk, ub, eps) -> ti.i32:
    """1 if the DOF sits on a bound with the gradient pushing outward."""
    at_lower = dk <= lbk + eps and gk > -eps
    at_upper = dk >= ub - eps and gk < eps
    return ti.cast(at_lower or at_upper, ti.i32)


@ti.data_oriented
class PDASCGSolver(ConstrainedDamageBase):
    """PDAS + masked CG for ``min 0.5 d^T A d - b^T d`` s.t. ``d_old <= d <= ub``."""

    def __init__(
        self,
        layout: DamageLayout,
        dtype=ti.f32,
        reduction_mode: str = "kahan",
        name: str = "PDAS-CG",
        *,
        reductions=None,
    ):
        super().__init__(layout, dtype, reduction_mode, name, reductions=reductions)

    def allocate_workspace(self):
        """Allocate PDAS+CG workspace fields."""
        self.g = self.build_field(f"{self.name}_g")
        self.mask_free = ti.field(dtype=ti.u8, name=f"{self.name}_mask_free")

        self.r = self.build_field(f"{self.name}_r")
        self.p = self.build_field(f"{self.name}_p")
        self.Ap = self.build_field(f"{self.name}_Ap")
        self.z = self.build_field(f"{self.name}_z")

        self.place_fields(self.g, self.r, self.p, self.Ap, self.z)
        self._ensure_open_builder()
        self.builder.dense(self.layout.axes(), self.layout.dims).place(self.mask_free)

        self.active_set_changes = ti.field(dtype=ti.i32, shape=())

        self._alpha_field = ti.field(dtype=self.dtype, shape=())
        self._beta_field = ti.field(dtype=self.dtype, shape=())
        self._one_field = ti.field(dtype=self.dtype, shape=())
        # CG scalars stay on device; the only per-iteration host read is ``_cg_check``
        # (||r||², breakdown flag). Placed on the solver's FieldsBuilder, not the root
        # (arm64 SNode landmine; see lesson L235).
        self._neg_alpha_field = ti.field(dtype=self.dtype, name=f"{self.name}_neg_alpha")
        self._rz_dev = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_rz_dev")
        self._rz_new_dev = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_rz_new_dev")
        self._pAp_dev = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_pAp_dev")
        self._cg_check = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_cg_check")
        self._ensure_open_builder()
        self.builder.place(self._neg_alpha_field, self._rz_dev, self._rz_new_dev, self._pAp_dev)
        self.builder.dense(ti.i, 2).place(self._cg_check)
        self._cg_fields_initialized = False
        self.mask_old = ti.field(dtype=ti.u8, name=f"{self.name}_mask_old")
        self._ensure_open_builder()
        self.builder.dense(self.layout.axes(), self.layout.dims).place(self.mask_old)

    @ti.kernel
    def _classify_active_set(
        self,
        mask: ti.template(),
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.template(),
        eps: ti.template(),
    ):
        """``mask = 1`` (free) unless ``d <= lb + eps and g > -eps`` or ``d >= ub - eps and g < eps``.

        For vector layouts a point is active if any component is.
        """
        for I in ti.grouped(d):
            active = 0
            if ti.static(self._kind == "scalar"):
                active = _component_is_active(d[I], g[I], lb[I], ub_scalar[None], eps[None])
            else:
                # Flag folded over the unrolled components: Taichi rejects `for ... else`.
                for k in ti.static(range(self._vdim)):
                    active = ti.max(
                        active,
                        _component_is_active(
                            d[I][k], g[I][k], lb[I][k], ub_scalar[None], eps[None]
                        ),
                    )
            mask[I] = 1 - active

    @ti.kernel
    def _enforce_active_bounds(
        self,
        d: ti.template(),
        mask: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.template(),
    ):
        """Clamp the active DOFs (``mask == 0``) into ``[lb, ub]``."""
        for I in ti.grouped(d):
            if mask[I] == 0:
                if ti.static(self._kind == "scalar"):
                    d[I] = ti.max(lb[I], ti.min(ub_scalar[None], d[I]))
                else:
                    for k in ti.static(range(self._vdim)):
                        d[I][k] = ti.max(lb[I][k], ti.min(ub_scalar[None], d[I][k]))

    @ti.kernel
    def _count_active_set_diff(
        self, out: ti.template(), mask_new: ti.template(), mask_old: ti.template()
    ):
        """Count mask entries that changed."""
        out[None] = 0
        for I in ti.grouped(mask_new):
            ti.atomic_add(out[None], ti.cast(mask_new[I] != mask_old[I], ti.i32))

    @ti.kernel
    def _masked_apply_A(
        self,
        Ap: ti.template(),
        p: ti.template(),
        Ap_full: ti.template(),
        mask: ti.template(),
    ):
        """``Ap = Ap_full`` on the free set, 0 on active DOFs.

        The full ``A p`` is computed first so stencils see correct values across
        the free/active boundary.
        """
        for I in ti.grouped(Ap):
            is_free = mask[I] == 1
            if ti.static(self._kind == "scalar"):
                Ap[I] = ti.select(is_free, Ap_full[I], 0.0)
            else:
                for k in ti.static(range(self._vdim)):
                    Ap[I][k] = ti.select(is_free, Ap_full[I][k], 0.0)

    @ti.kernel
    def _masked_dot_atomic(
        self,
        out: ti.template(),
        x: ti.template(),
        y: ti.template(),
        mask: ti.template(),
    ):
        """Free-set dot via one scalar atomic (``"pairwise"`` mode)."""
        out[None] = 0.0
        for I in ti.grouped(x):
            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = x[I] * y[I]
            else:
                for k in ti.static(range(self._vdim)):
                    s += x[I][k] * y[I][k]
            ti.atomic_add(out[None], ti.select(mask[I] == 1, s, 0.0))

    @ti.kernel
    def _masked_dot_partials(
        self,
        x: ti.template(),
        y: ti.template(),
        mask: ti.template(),
    ):
        """Two-phase free-set dot into lane 0."""
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(x):
            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = x[I] * y[I]
            else:
                for k in ti.static(range(self._vdim)):
                    s += x[I][k] * y[I][k]
            ti.atomic_add(
                self.acc_partials[0, self._partial_slot(self._lin_index(I))],
                ti.select(mask[I] == 1, s, 0.0),
            )

    def _masked_dot(self, out, x, y, mask):
        """``out[None] = <x, y>`` restricted to the free set."""
        if self.reduction_mode == "pairwise":
            self._masked_dot_atomic(out, x, y, mask)
        else:
            self._masked_dot_partials(x, y, mask)
            self._reduce_lane(out, self.dot_comp, 0)

    def masked_dot(self, x, y, mask) -> float:
        """``<x, y>`` on the free set."""
        self._masked_dot(self.dot_acc, x, y, mask)
        return float(self.dot_acc[None])

    @ti.kernel
    def _cg_alpha_from_dots(self):
        """``alpha = <r,z>/<p,Ap>``; on ``|pAp| < 1e-14`` set ``_cg_check[1]`` and alpha = 0.

        A zero alpha makes the following masked axpys exact no-ops.
        """
        pAp = self._pAp_dev[None]
        if ti.abs(pAp) < 1e-14:
            self._cg_check[1] = 1.0
            self._alpha_field[None] = 0.0
            self._neg_alpha_field[None] = 0.0
        else:
            self._cg_check[1] = 0.0
            alpha = self._rz_dev[None] / pAp
            self._alpha_field[None] = alpha
            self._neg_alpha_field[None] = -alpha

    @ti.kernel
    def _cg_pack_residual(self):
        """Stage ``||r||²`` (just reduced into ``dot_acc``) next to the flag."""
        self._cg_check[0] = self.dot_acc[None]

    @ti.kernel
    def _cg_beta_from_dots(self):
        """``beta = <r_new,z_new>/<r_old,z_old>``; roll ``rz`` forward."""
        self._beta_field[None] = self._rz_new_dev[None] / self._rz_dev[None]
        self._rz_dev[None] = self._rz_new_dev[None]

    @ti.kernel
    def _masked_axpy(
        self, y: ti.template(), a: ti.template(), x: ti.template(), mask: ti.template()
    ):
        """``y += a*x`` on the free set."""
        for I in ti.grouped(y):
            if ti.static(self._kind == "scalar"):
                y[I] += ti.select(mask[I] == 1, a[None] * x[I], 0.0)
            else:
                # local read-modify-write, no `y[I][k] +=`: see lesson L502
                y_I = y[I]
                for k in ti.static(range(self._vdim)):
                    y_I[k] += ti.select(mask[I] == 1, a[None] * x[I][k], 0.0)
                y[I] = y_I

    @ti.kernel
    def _masked_axpby(
        self,
        out: ti.template(),
        a: ti.template(),
        x: ti.template(),
        b: ti.template(),
        y: ti.template(),
        mask: ti.template(),
    ):
        """``out = a*x + b*y`` on the free set, 0 on active."""
        for I in ti.grouped(out):
            if ti.static(self._kind == "scalar"):
                out[I] = ti.select(mask[I] == 1, a[None] * x[I] + b[None] * y[I], 0.0)
            else:
                for k in ti.static(range(self._vdim)):
                    out[I][k] = ti.select(mask[I] == 1, a[None] * x[I][k] + b[None] * y[I][k], 0.0)

    @ti.kernel
    def _masked_zero(self, f: ti.template(), mask: ti.template()):
        """Zero the free set, leaving active DOFs unchanged."""
        for I in ti.grouped(f):
            if ti.static(self._kind == "scalar"):
                f[I] = ti.select(mask[I] == 1, 0.0, f[I])
            else:
                for k in ti.static(range(self._vdim)):
                    f[I][k] = ti.select(mask[I] == 1, 0.0, f[I][k])

    @ti.kernel
    def _init_residual(
        self, r: ti.template(), b: ti.template(), tmp: ti.template(), mask: ti.template()
    ):
        """``r = b - tmp`` on the free set, 0 on active (``tmp = A d``)."""
        for I in ti.grouped(r):
            if ti.static(self._kind == "scalar"):
                r[I] = ti.select(mask[I] == 1, b[I] - tmp[I], 0.0)
            else:
                for k in ti.static(range(self._vdim)):
                    r[I][k] = ti.select(mask[I] == 1, b[I][k] - tmp[I][k], 0.0)

    def solve_cg_masked(
        self,
        d: ti.template(),
        b: ti.template(),
        mask: ti.template(),
        max_iter: int = 100,
        tol: float = 1e-8,
        verbose: int = 0,
        atol: float | None = None,
    ) -> dict[str, Any]:
        """Solve ``A d = b`` on the free set by CG; active DOFs are not modified.

        Args:
            tol: relative tolerance.
            atol: absolute floor. None stops at ``tol * max(r0, ||b||)``, which can
                sit far above the outer test when pinned components dominate ``b``;
                given, the threshold is ``max(atol, tol * r0)``.

        Returns:
            ``{"converged", "iterations", "residual"}``.
        """
        if not self._cg_fields_initialized:
            self._one_field[None] = 1.0
            self._cg_fields_initialized = True

        self.apply_A(self.tmp, d)
        self._masked_apply_A(self.Ap, d, self.tmp, mask)

        self._init_residual(self.r, b, self.tmp, mask)

        r_norm = self.masked_dot(self.r, self.r, mask) ** 0.5
        r0_norm = r_norm
        b_norm = self.masked_dot(b, b, mask) ** 0.5

        if r0_norm < 1e-14:
            return {"converged": True, "iterations": 0, "residual": 0.0}

        # Unpreconditioned: z = r.
        self.copy(self.z, self.r)
        self._masked_dot(self._rz_dev, self.r, self.z, mask)

        self.copy(self.p, self.z)

        converged = False
        for k in range(max_iter):
            self.apply_A(self.tmp, self.p)
            self._masked_apply_A(self.Ap, self.p, self.tmp, mask)

            self._masked_dot(self._pAp_dev, self.p, self.Ap, mask)
            self._cg_alpha_from_dots()

            # No-ops when the breakdown guard zeroed alpha.
            self._masked_axpy(d, self._alpha_field, self.p, mask)
            self._masked_axpy(self.r, self._neg_alpha_field, self.Ap, mask)

            # The one host read per iteration.
            self._masked_dot(self.dot_acc, self.r, self.r, mask)
            self._cg_pack_residual()
            chk = self._cg_check.to_numpy()
            r_norm = float(chk[0]) ** 0.5
            if chk[1] != 0.0:
                break
            if atol is None:
                thresh = max(tol * max(r0_norm, b_norm), 1e-14)
            else:
                thresh = max(atol, tol * r0_norm, 1e-14)

            if verbose >= 2 and (k + 1) % 10 == 0:
                print(f"  [CG] iter={k + 1:3d}  res={r_norm:.3e}")

            if r_norm <= thresh:
                converged = True
                if verbose >= 1:
                    print(f"  [CG] Converged in {k + 1} iterations (res={r_norm:.3e})")
                break

            self.copy(self.z, self.r)

            self._masked_dot(self._rz_new_dev, self.r, self.z, mask)
            self._cg_beta_from_dots()

            # tmp2 avoids aliasing p.
            self._masked_axpby(self.tmp2, self._one_field, self.z, self._beta_field, self.p, mask)
            self.copy(self.p, self.tmp2)

        return {
            "converged": converged,
            "iterations": min(k + 1, max_iter),
            "residual": r_norm,
        }

    def solve(
        self,
        d: ti.template(),
        d_old: ti.template(),
        max_pdas_iter: int = 20,
        max_cg_iter: int = 100,
        tol_pdas: float = 1e-6,
        tol_cg: float = 1e-8,
        ub_scalar: float = 1.0,
        eps_active: float = 1e-8,
        verbose: int = 1,
        atol_state: float | None = None,
        inner_atol: float | None = None,
    ) -> dict[str, Any]:
        """Solve in place with PDAS+CG; returns the diagnostics dict.

        Args:
            tol_pdas: outer tolerance on the free-set CG residual.
            tol_cg: relative tolerance of the inner CG.
            eps_active: active-set classification tolerance.
            atol_state: when given, the outer test is the gradient-unit state-aware
                residual ``min(||r||_inf, ||r||_2/sqrt(n_moving))`` with
                ``r = d - P(d - grad)`` instead of ``tol_pdas`` (one extra ``A d``).
            inner_atol: absolute floor of the masked CG (see :meth:`solve_cg_masked`).

        The outer test runs after every iteration, the last one included, so ``converged``
        is False only when ``max_pdas_iter`` ran out (``stop_reason`` ``"maxiter"``).
        ``outer_residual`` / ``outer_tolerance`` are the last test's residual and tolerance
        (state-aware residual against ``atol_state``, else free-set CG residual against
        ``tol_pdas``); ``outer_active_set_changes`` and ``outer_violations`` are its other two
        conditions, both required to be zero.
        """
        self.reset_diagnostics()
        t_start = time.time()

        if not self._finalized:
            self.finalize()

        self._eps_scalar[None] = eps_active
        self._ub_scalar[None] = ub_scalar

        self.project_box_scalar_ub(d, d, d_old, ub_scalar)

        @ti.kernel
        def init_mask():
            for I in ti.grouped(self.mask_free):
                self.mask_free[I] = 1

        init_mask()

        converged = False
        total_cg_iters = 0
        state_resid = float("nan")
        # The outer test of the last iteration: its residual, tolerance, active-set changes and
        # box violations, so a solve that stops at ``max_pdas_iter`` says which part failed.
        outer_residual = float("nan")
        outer_tolerance = float(atol_state if atol_state is not None else tol_pdas)
        active_changes = -1
        n_violations = -1

        for pdas_iter in range(max_pdas_iter):
            self.apply_A(self.tmp, d)
            self._compute_grad(self.g, self.tmp, self._rhs)

            self.copy(self.mask_old, self.mask_free)
            self._classify_active_set(
                self.mask_free,
                d,
                self.g,
                d_old,
                self._ub_scalar,
                self._eps_scalar,
            )

            self._enforce_active_bounds(d, self.mask_free, d_old, self._ub_scalar)

            cg_result = self.solve_cg_masked(
                d,
                self._rhs,
                self.mask_free,
                max_iter=max_cg_iter,
                tol=tol_cg,
                verbose=verbose if verbose >= 2 else 0,
                atol=inner_atol,
            )
            total_cg_iters += cg_result["iterations"]

            self._count_active_set_diff(self.active_set_changes, self.mask_free, self.mask_old)
            active_changes = int(self.active_set_changes[None])

            free_res = cg_result["residual"]

            # The masked CG solves the free block unconstrained, so require zero
            # box violations: an all-free first iterate otherwise "converges" infeasible.
            # Raw kernel, so the loop's _eps_scalar/_ub_scalar are not clobbered.
            self._count_violations(
                self._violation_count, d, d_old, self._ub_scalar, self._eps_scalar, False
            )
            n_violations = int(self._violation_count[None])

            if verbose >= 2:
                print(
                    f"[{self.name}] PDAS iter {pdas_iter + 1}: "
                    f"active_changes={active_changes}, "
                    f"free_res={free_res:.3e}, "
                    f"violations={n_violations}, "
                    f"cg_iters={cg_result['iterations']}"
                )

            # Test the unprojected iterate (so the violation gate sees overshoot) and
            # break before the projection below, which would perturb free DOFs near a bound.
            outer_ok = free_res < tol_pdas
            if atol_state is not None:
                self.apply_A(self.tmp, d)
                self._compute_grad(self.g, self.tmp, self._rhs)
                kkt = self.kkt_diagnostics(d, self.g, d_old, ub_scalar, 1.0)
                state_resid = self.state_aware_residual(
                    float(kkt["projected_residual_l2"]),
                    int(kkt["n_moving"]),
                    float(kkt["projected_residual_inf"]),
                )
                outer_ok = state_resid < atol_state
            outer_residual = float(state_resid if atol_state is not None else free_res)
            if active_changes == 0 and outer_ok and n_violations == 0:
                converged = True
                if verbose >= 1:
                    print(
                        f"[{self.name}] Converged in {pdas_iter + 1} PDAS iterations ({total_cg_iters} total CG iters)"
                    )
                break

            # Re-project non-converged iterates: an under-converged free solve can land
            # far outside the box, and the overshoot compounds across outer iterations
            # to overflow (d ~ 1e95 -> NaN observed).
            self.project_box_scalar_ub(d, d, d_old, ub_scalar)

        t_end = time.time()
        violations = 0
        if verbose >= 2:
            violations = self.count_constraint_violations(d, d_old, ub_scalar, eps=1e-6)

        self.apply_A(self.tmp, d)
        self._compute_grad(self.g, self.tmp, self._rhs)
        final_res = self.masked_dot(self.g, self.g, self.mask_free) ** 0.5

        self.diagnostics.update(
            {
                "converged": converged,
                "stop_reason": "converged" if converged else "maxiter",
                "iterations": min(pdas_iter + 1, max_pdas_iter),
                "residual_norm": final_res,
                "outer_residual": outer_residual,
                "outer_tolerance": outer_tolerance,
                "outer_active_set_changes": active_changes,
                "outer_violations": n_violations,
                "constraint_violations": violations,
                "wall_time": t_end - t_start,
                "total_cg_iterations": total_cg_iters,
                "state_residual": state_resid,
                "stop_units": "gradient" if atol_state is not None else "step",
            }
        )

        if verbose >= 1 and not converged:
            print(
                f"[{self.name}] Max PDAS iterations reached ({max_pdas_iter}), res={final_res:.3e}"
            )
        if violations > 0:
            warnings.warn(
                f"[{self.name}] {violations} constraint violations after solve. "
                "This may indicate numerical issues or infeasible bounds.",
                UserWarning,
                stacklevel=2,
            )

        return self.get_diagnostics()
