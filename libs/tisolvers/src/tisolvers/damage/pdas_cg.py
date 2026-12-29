"""Primal-dual active set (PDAS) with matrix-free masked CG for box-constrained damage.

Entry point: :class:`PDASCGSolver`. Each outer iteration classifies the active
set from the KKT signs, pins active DOFs to their bound, and solves the free block
with an unpreconditioned masked CG. Masks are ``1 = free, 0 = active``, one per component,
so one component of a vector point can be free while another is on a bound.

Tolerances on ``d`` are dimensionless. Gradients are compared with zero or with a scale
measured on the operator and the load, never with a fixed number: their size depends on
the units and on the element volume.
"""

import math
import time
import warnings
from typing import Any

import taichi as ti

from ..utils.backend import as_local
from ..utils.reductions import finite_as
from .base import ConstrainedDamageBase, DamageLayout, admits_itself

# Relative outer tolerance of ``tol_pdas=None``, and the residual (relative to the load) below
# which the masked CG has nothing left to solve.
_OUTER_RTOL = 1e-6
_CG_FLOOR = 1e-14


@ti.func
def _active_bound(dk, gk, lbk, ub, eps, scale) -> ti.i32:
    """-1 if the DOF is active at the lower bound, 1 at the upper bound, 0 if it is free.

    Primal-dual test ``g > scale * (d - lb)`` (``g < scale * (d - ub)`` above) for a DOF within
    ``eps`` of the bound. On the bound it is the sign of the gradient, however small: a DOF
    that a tiny drive pushes into the box is free. Off the bound, a gradient that is only
    the CG error does not make the DOF active.
    """
    side = 0
    if dk <= lbk + eps and gk > scale * (dk - lbk):
        side = -1
    elif dk >= ub - eps and gk < scale * (dk - ub):
        side = 1
    return side


@ti.func
def _random_sign(n) -> ti.i32:
    """A fixed pseudo-random +1 or -1 for the integer ``n``."""
    h = n * 1103515245 + 12345
    h = h ^ (h >> 13)
    h = h * 1103515245 + 12345
    return 1 - 2 * ((h >> 16) & 1)


@ti.data_oriented
class PDASCGSolver(ConstrainedDamageBase):
    """PDAS + masked CG for ``min 0.5 d^T A d - b^T d`` s.t. ``d_old <= d <= ub``.

    The scale of the operator is measured with random signs, and it decides which changes of the
    active set count. On several ranks (``space``) the signs are those of the serial solve with a
    ``global_index``. Without one they are formed from the local index and the rank, for which the
    reduction provider must have ``rank()``: the scale, and with it the iteration count, can then
    differ from a serial solve. It is the same on every rank.
    """

    ROUTES_COLLECTIVE_SPACE = True
    _SEEDS_BY_RANK = True

    def __init__(
        self,
        layout: DamageLayout,
        dtype=ti.f32,
        reduction_mode: str = "kahan",
        name: str = "PDAS-CG",
        *,
        reductions=None,
        space=None,
        global_index=None,
    ):
        super().__init__(
            layout,
            dtype,
            reduction_mode,
            name,
            reductions=reductions,
            space=space,
            global_index=global_index,
        )

    def allocate_workspace(self):
        """Allocate PDAS+CG workspace fields."""
        self.g = self.build_field(f"{self.name}_g")
        self.mask_free = self._build_mask(f"{self.name}_mask_free")

        self.r = self.build_field(f"{self.name}_r")
        self.p = self.build_field(f"{self.name}_p")
        self.Ap = self.build_field(f"{self.name}_Ap")
        self.z = self.build_field(f"{self.name}_z")

        self.place_fields(self.g, self.r, self.p, self.Ap, self.z)
        self._ensure_open_builder()
        self.builder.dense(self.layout.axes(), self.layout.dims).place(self.mask_free)

        # Every scalar goes on the solver's FieldsBuilder, not the root (arm64 SNode landmine;
        # see lesson L235), so ``finalize`` allocates all of them and a solve allocates nothing.
        self.active_set_changes = ti.field(dtype=ti.i32, name=f"{self.name}_active_set_changes")
        self._alpha_field = ti.field(dtype=self.dtype, name=f"{self.name}_alpha")
        self._beta_field = ti.field(dtype=self.dtype, name=f"{self.name}_beta")
        self._one_field = ti.field(dtype=self.dtype, name=f"{self.name}_one")
        # CG scalars stay on device; the only per-iteration host read is ``_cg_check``
        # (||r||², breakdown flag).
        self._neg_alpha_field = ti.field(dtype=self.dtype, name=f"{self.name}_neg_alpha")
        self._rz_dev = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_rz_dev")
        self._rz_new_dev = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_rz_new_dev")
        self._pAp_dev = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_pAp_dev")
        self._curvature_ref = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_curvature_ref")
        self._cg_check = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_cg_check")
        self._ensure_open_builder()
        self.builder.place(self.active_set_changes)
        self.builder.place(self._alpha_field, self._beta_field, self._one_field)
        self.builder.place(self._neg_alpha_field, self._rz_dev, self._rz_new_dev, self._pAp_dev)
        self.builder.place(self._curvature_ref)
        # Operator scale (gradient per unit of ``d``) and the tie tolerance in units of ``d``.
        self._grad_scale = ti.field(dtype=self.dtype, name=f"{self.name}_grad_scale")
        self._tie_scalar = ti.field(dtype=self.dtype, name=f"{self.name}_tie_scalar")
        self.builder.place(self._grad_scale, self._tie_scalar)
        self.builder.dense(ti.i, 2).place(self._cg_check)
        self._cg_fields_initialized = False
        self.mask_old = self._build_mask(f"{self.name}_mask_old")
        self._ensure_open_builder()
        self.builder.dense(self.layout.axes(), self.layout.dims).place(self.mask_old)
        # Shift of the index that the random signs are hashed from; an i32, 0 on the first rank.
        self._sign_shift = self._rank * 1000003 % 2**31

    @ti.kernel
    def _fill_random_signs(self, v: ti.template()):
        """``v = +1 or -1`` per component, the same in every run."""
        for I in ti.grouped(v):
            lin = self._lin_index(self._global_index(I))
            if ti.static(self._sign_shift != 0):
                lin += self._sign_shift
            if ti.static(self._kind == "scalar"):
                v[I] = ti.cast(_random_sign(lin), self.dtype)
            else:
                for k in ti.static(range(self._vdim)):
                    v[I][k] = ti.cast(_random_sign(lin * self._vdim + k), self.dtype)

    def _operator_scale(self) -> float:
        """RMS norm of a row of ``A``, estimated as ``||A v|| / sqrt(n)`` for random signs ``v``.

        It converts a gradient into units of ``d``. One operator application; overwrites
        ``p`` and ``tmp``, the pair the CG applies the operator to, so that an operator that
        compiles per pair of fields compiles nothing new.
        """
        self._fill_random_signs(self.p)
        self.apply_A(self.tmp, self.p)
        return self.norm2(self.tmp) / float(self._global_dofs()) ** 0.5

    @ti.kernel
    def _classify_active_set(
        self,
        mask: ti.template(),
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.template(),
        eps: ti.template(),
        scale: ti.template(),
    ):
        """``mask = 0`` where :func:`_active_bound` finds an active bound, else 1 (free).

        A DOF with a non-finite gradient is always free: the outer test reads the residual of
        the free set only, and the comparisons call an infinite gradient outward and are
        undefined for a NaN.
        """
        for I in ti.grouped(d):
            if ti.static(self._kind == "scalar"):
                active = ti.abs(
                    _active_bound(d[I], g[I], lb[I], ub_scalar[None], eps[None], scale[None])
                )
                if not finite_as(g[I], self.dtype):
                    active = 0
                mask[I] = 1 - active
            else:
                for k in ti.static(range(self._vdim)):
                    active = ti.abs(
                        _active_bound(
                            d[I][k], g[I][k], lb[I][k], ub_scalar[None], eps[None], scale[None]
                        )
                    )
                    if not finite_as(g[I][k], self.dtype):
                        active = 0
                    mask[I][k] = 1 - active

    @ti.kernel
    def _enforce_active_bounds(
        self,
        d: ti.template(),
        mask: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.template(),
        eps: ti.template(),
        scale: ti.template(),
    ):
        """Put the active DOFs (``mask == 0``) exactly on their bound.

        ``d`` and ``g`` are those of the classification.
        """
        for I in ti.grouped(d):
            ub = ub_scalar[None]
            if ti.static(self._kind == "scalar"):
                if mask[I] == 0:
                    side = _active_bound(d[I], g[I], lb[I], ub, eps[None], scale[None])
                    value = ti.max(lb[I], ti.min(ub, d[I]))
                    if side == -1:
                        value = lb[I]
                    elif side == 1:
                        value = ti.max(lb[I], ub)
                    d[I] = value
            else:
                for k in ti.static(range(self._vdim)):
                    if mask[I][k] == 0:
                        side = _active_bound(d[I][k], g[I][k], lb[I][k], ub, eps[None], scale[None])
                        value = ti.max(lb[I][k], ti.min(ub, d[I][k]))
                        if side == -1:
                            value = lb[I][k]
                        elif side == 1:
                            value = ti.max(lb[I][k], ub)
                        d[I][k] = value

    @ti.kernel
    def _count_strong_changes(
        self,
        mask_new: ti.template(),
        mask_old: ti.template(),
        g: ti.template(),
        scale: ti.template(),
        tie: ti.template(),
    ) -> ti.i32:
        """DOFs that changed set with a gradient above ``tie * scale``.

        A DOF changes set on a bound, so the others are weakly active: both its distance to
        the bound and its gradient are zero within the tolerance.
        """
        n = 0
        for I in ti.grouped(mask_new):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            bound = tie[None] * scale[None]
            if ti.static(self._kind == "scalar"):
                if mask_new[I] != mask_old[I] and ti.abs(g[I]) > bound:
                    n += 1
            else:
                for k in ti.static(range(self._vdim)):
                    if mask_new[I][k] != mask_old[I][k] and ti.abs(g[I][k]) > bound:
                        n += 1
        return n

    @ti.kernel
    def _count_active_set_diff(
        self, out: ti.template(), mask_new: ti.template(), mask_old: ti.template()
    ):
        """Count mask entries that changed."""
        out[None] = 0
        for I in ti.grouped(mask_new):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            if ti.static(self._kind == "scalar"):
                ti.atomic_add(out[None], ti.cast(mask_new[I] != mask_old[I], ti.i32))
            else:
                for k in ti.static(range(self._vdim)):
                    ti.atomic_add(out[None], ti.cast(mask_new[I][k] != mask_old[I][k], ti.i32))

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
            if ti.static(self._kind == "scalar"):
                Ap[I] = ti.select(mask[I] == 1, Ap_full[I], 0.0)
            else:
                for k in ti.static(range(self._vdim)):
                    Ap[I][k] = ti.select(mask[I][k] == 1, Ap_full[I][k], 0.0)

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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            s = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                s = x[I] * y[I]
                ti.atomic_add(out[None], ti.select(mask[I] == 1, s, 0.0))
            else:
                for k in ti.static(range(self._vdim)):
                    s += ti.select(mask[I][k] == 1, x[I][k] * y[I][k], 0.0)
                ti.atomic_add(out[None], s)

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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            slot = self._partial_slot(self._lin_index(I))
            s = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                s = x[I] * y[I]
                ti.atomic_add(self.acc_partials[0, slot], ti.select(mask[I] == 1, s, 0.0))
            else:
                for k in ti.static(range(self._vdim)):
                    s += ti.select(mask[I][k] == 1, x[I][k] * y[I][k], 0.0)
                ti.atomic_add(self.acc_partials[0, slot], s)

    def _masked_dot(self, out, x, y, mask):
        """``out[None] = <x, y>`` restricted to the free set, over every rank."""
        if self.reduction_mode == "pairwise":
            self._masked_dot_atomic(out, x, y, mask)
        else:
            self._masked_dot_partials(x, y, mask)
            self._reduce_lane(out, self.dot_comp, 0)
        self._sum_over_ranks(out)

    def masked_dot(self, x, y, mask) -> float:
        """``<x, y>`` on the free set."""
        self._admit_call("masked_dot", {"x": x, "y": y}, masks=(mask,))
        self._masked_dot(self.dot_acc, x, y, mask)
        return float(self.dot_acc[None])

    def _free_norm(self, x, mask) -> float:
        """``||x||`` on the free set."""
        self._masked_dot(self.dot_acc, x, x, mask)
        return float(self.dot_acc[None]) ** 0.5

    @ti.kernel
    def _cg_alpha_from_dots(self, first: ti.i32):
        """``alpha = <r,z>/<p,Ap>``; on a breakdown set ``_cg_check[1]`` and alpha = 0.

        Breakdown: the curvature ``|pAp| / <r,r>`` is at most 1e-14 of that of the ``first``
        iteration, or zero. The ratio does not depend on the units of the problem. ``pAp``
        itself does: it falls with the square of the residual, so a fixed bound on it would
        end a solve with small numbers before it converged.

        A zero alpha makes the following masked axpys exact no-ops.
        """
        pAp = self._pAp_dev[None]
        rz = self._rz_dev[None]
        if first == 1:
            self._curvature_ref[None] = ti.abs(pAp) / rz
        if not (ti.abs(pAp) > ti.f64(1e-14) * self._curvature_ref[None] * rz):
            self._cg_check[1] = 1.0
            self._alpha_field[None] = 0.0
            self._neg_alpha_field[None] = 0.0
        else:
            self._cg_check[1] = 0.0
            alpha = rz / pAp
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
                    y_I[k] += ti.select(mask[I][k] == 1, a[None] * x[I][k], 0.0)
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
                    out[I][k] = ti.select(
                        mask[I][k] == 1, a[None] * x[I][k] + b[None] * y[I][k], 0.0
                    )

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
                    r[I][k] = ti.select(mask[I][k] == 1, b[I][k] - tmp[I][k], 0.0)

    def solve_cg_masked(
        self,
        d: ti.template(),
        b: ti.template(),
        mask: ti.template(),
        max_iter: int = 100,
        tol: float = 1e-8,
        verbose: int = 0,
        atol: float | None = None,
        floor: float = 0.0,
    ) -> dict[str, Any]:
        """Solve ``A d = b`` on the free set by CG; active DOFs are not modified.

        Args:
            tol: relative tolerance.
            atol: absolute floor. None stops at ``tol * max(r0, ||b||)``, which can
                sit far above the outer test when pinned components dominate ``b``;
                given, the threshold is ``max(atol, tol * r0)``.
            floor: round-off level of the residual. A start at or below it is returned as
                converged, and no threshold is below it.

        With a ``space`` every rank passes the same options; ``verbose`` may differ.

        Returns:
            ``{"converged", "iterations", "residual", "reference"}``, with ``reference`` the
            larger of the first residual and ``||b||`` on the free set.
        """
        self._admit_call(
            "solve_cg_masked",
            {"d": d, "b": b},
            masks=(mask,),
            budgets={"max_iter": max_iter},
            verbose=verbose,
            tol=tol,
            atol=atol,
            floor=floor,
            **{"operator set": self._apply_A is not None},
        )
        if not self._cg_fields_initialized:
            self._one_field[None] = 1.0
            self._cg_fields_initialized = True

        self.apply_A(self.tmp, d)
        self._masked_apply_A(self.Ap, d, self.tmp, mask)

        self._init_residual(self.r, b, self.tmp, mask)

        r_norm = self._free_norm(self.r, mask)
        r0_norm = r_norm
        b_norm = self._free_norm(b, mask)

        reference = max(r0_norm, b_norm)

        if not math.isfinite(r0_norm):
            # Iterating would only spread it; ``d`` keeps its last finite value.
            return {
                "converged": False,
                "iterations": 0,
                "residual": r0_norm,
                "reference": reference,
            }
        if r0_norm <= floor:
            return {
                "converged": True,
                "iterations": 0,
                "residual": r0_norm,
                "reference": reference,
            }

        # Unpreconditioned: z = r.
        self.copy(self.z, self.r)
        self._masked_dot(self._rz_dev, self.r, self.z, mask)

        self.copy(self.p, self.z)

        converged = False
        k = -1  # no iteration when ``max_iter`` is 0
        for k in range(max_iter):
            self.apply_A(self.tmp, self.p)
            self._masked_apply_A(self.Ap, self.p, self.tmp, mask)

            self._masked_dot(self._pAp_dev, self.p, self.Ap, mask)
            self._cg_alpha_from_dots(1 if k == 0 else 0)

            # No-ops when the breakdown guard zeroed alpha.
            self._masked_axpy(d, self._alpha_field, self.p, mask)
            self._masked_axpy(self.r, self._neg_alpha_field, self.Ap, mask)

            # The one host read per iteration, where the sums over the ranks stay on the device.
            self._masked_dot(self.dot_acc, self.r, self.r, mask)
            self._cg_pack_residual()
            chk = self._cg_check.to_numpy()
            r_norm = float(chk[0]) ** 0.5
            if chk[1] != 0.0:
                break
            if atol is None:
                thresh = max(tol * reference, floor)
            else:
                thresh = max(atol, tol * r0_norm, floor)

            if verbose >= 2 and (k + 1) % 10 == 0:
                print(f"  [CG] iter={k + 1:3d}  res={r_norm:.3e}")

            if r_norm <= thresh:
                converged = True
                if verbose >= 1:
                    print(f"  [CG] Converged in {k + 1} iterations (res={r_norm:.3e})")
                break

            self.copy(self.z, self.r)

            if self._owned_space is None:
                self._masked_dot(self._rz_new_dev, self.r, self.z, mask)
            else:  # z = r: the sum over the ranks is in ``dot_acc`` already
                self._cast_scalar(self._rz_new_dev, self.dot_acc)
            self._cg_beta_from_dots()

            # tmp2 avoids aliasing p.
            self._masked_axpby(self.tmp2, self._one_field, self.z, self._beta_field, self.p, mask)
            self.copy(self.p, self.tmp2)

        return {
            "converged": converged,
            "iterations": k + 1,
            "residual": r_norm,
            "reference": reference,
        }

    def _report_nonfinite_start(self, t_start, outer_tolerance, stop_units) -> dict[str, Any]:
        """Diagnostics of a solve that ended before its first iteration, ``d`` as given."""
        self.diagnostics.update(
            {
                "converged": False,
                "stop_reason": "nonfinite",
                "iterations": 0,
                "residual_norm": float("nan"),
                "outer_residual": float("nan"),
                "outer_tolerance": outer_tolerance,
                "outer_active_set_changes": -1,
                "outer_violations": -1,
                "constraint_violations": 0,
                "wall_time": time.time() - t_start,
                "total_cg_iterations": 0,
                "state_residual": float("nan"),
                "stop_units": stop_units,
            }
        )
        return self.get_diagnostics()

    @admits_itself
    def solve(
        self,
        d: ti.template(),
        d_old: ti.template(),
        max_pdas_iter: int = 20,
        max_cg_iter: int = 100,
        tol_pdas: float | None = None,
        tol_cg: float = 1e-8,
        ub_scalar: float = 1.0,
        eps_active: float = 1e-8,
        verbose: int = 1,
        atol_state: float | None = None,
        inner_atol: float | None = None,
    ) -> dict[str, Any]:
        """Solve in place with PDAS+CG; returns the diagnostics dict.

        Args:
            tol_pdas: absolute outer tolerance on the free-set CG residual, in the units of the
                right-hand side. None: ``max(tol_cg, 1e-6)`` times the load, the largest of
                ``||b||``, ``||A d||`` at the start and the reference of the CG, and at least
                ``inner_atol``; a masked CG that converged then always meets it.
            tol_cg: relative tolerance of the inner CG.
            eps_active: distance to a bound, in units of ``d``, within which a DOF can be active
                and a violation of the bound is accepted.
            atol_state: when given, the outer test is the gradient-unit state-aware
                residual ``min(||r||_inf, ||r||_2/sqrt(n_moving))`` with
                ``r = d - P(d - grad)`` instead of ``tol_pdas`` (one extra ``A d``).
            inner_atol: absolute floor of the masked CG (see :meth:`solve_cg_masked`).

        The outer test runs after every iteration, the last one included, so ``converged``
        is False when ``max_pdas_iter`` ran out (``stop_reason`` ``"maxiter"``) or on
        ``"nonfinite"``: ``d``, ``d_old``, ``ub_scalar``, the right-hand side or ``A`` applied
        to a finite field is not finite (``d`` is then left as given), or an outer residual or
        the final ``residual_norm`` is not finite. ``outer_residual`` / ``outer_tolerance`` are
        the last test's residual and tolerance (state-aware residual against ``atol_state``,
        else free-set CG residual against ``tol_pdas``); ``outer_active_set_changes`` and
        ``outer_violations`` are its other two conditions. The violations must be zero. The
        changes must be zero, or all in
        weakly active DOFs (on a bound with a gradient of round-off size, whose sign can alternate
        for ever) at an iterate with ``|d - P(d - grad / scale)|`` within the same tolerance
        everywhere. The accepted iterate is put back into the box, which moves it by at most
        ``eps_active``.

        With a ``space`` every rank passes the same options (``verbose`` may differ); a
        difference raises ``CollectiveFailure`` on every rank before the first operator call.
        """
        self.reset_diagnostics()
        t_start = time.time()

        if not self._finalized:
            self.finalize()

        max_pdas_iter, max_cg_iter = self._admit_solve(
            {"max_pdas_iter": max_pdas_iter, "max_cg_iter": max_cg_iter},
            {"d": d, "d_old": d_old},
            verbose=verbose,
            tol_pdas=tol_pdas,
            tol_cg=tol_cg,
            ub_scalar=ub_scalar,
            eps_active=eps_active,
            atol_state=atol_state,
            inner_atol=inner_atol,
        )

        stop_units = "gradient" if atol_state is not None else "step"
        # NaN until the load is measured, when no absolute tolerance is given.
        outer_tolerance = float("nan")
        if atol_state is not None:
            outer_tolerance = float(atol_state)
        elif tol_pdas is not None:
            outer_tolerance = float(tol_pdas)

        # Checked before the projection, which would turn a non-finite start, bound or load
        # into a finite, feasible iterate. ``d`` is left as given.
        if self.has_nonfinite_input(d, d_old, ub_scalar):
            if verbose >= 1:
                print(f"[{self.name}] Non-finite start, bound or load")
            return self._report_nonfinite_start(t_start, outer_tolerance, stop_units)

        grad_scale = self._operator_scale()
        if not math.isfinite(grad_scale):
            if verbose >= 1:
                print(f"[{self.name}] Non-finite operator")
            return self._report_nonfinite_start(t_start, outer_tolerance, stop_units)

        # A gradient cannot be told from zero below a few round-off units of the operator.
        machine_eps = 2.0**-52 if self.dtype == ti.f64 else 2.0**-23
        tie = max(float(eps_active), 64.0 * machine_eps)
        self._grad_scale[None] = grad_scale
        self._tie_scalar[None] = tie
        self._eps_scalar[None] = eps_active
        self._ub_scalar[None] = ub_scalar

        self.project_box_scalar_ub(d, d, d_old, ub_scalar)

        self.mask_free.fill(1)

        converged = False
        nonfinite = False
        total_cg_iters = 0
        state_resid = float("nan")
        # The outer test of the last iteration: its residual, tolerance, active-set changes and
        # box violations, so a solve that stops at ``max_pdas_iter`` says which part failed.
        outer_residual = float("nan")
        active_changes = -1
        n_violations = -1
        load = 0.0

        pdas_iter = -1  # no iteration when ``max_pdas_iter`` is 0
        for pdas_iter in range(max_pdas_iter):
            self.apply_A(self.tmp, d)
            if pdas_iter == 0:
                load = max(self.norm2(self._rhs), self.norm2(self.tmp))
            self._compute_grad(self.g, self.tmp, self._rhs)

            self.copy(self.mask_old, self.mask_free)
            self._classify_active_set(
                self.mask_free,
                d,
                self.g,
                d_old,
                self._ub_scalar,
                self._eps_scalar,
                self._grad_scale,
            )
            self._count_active_set_diff(self.active_set_changes, self.mask_free, self.mask_old)
            (active_changes,) = self._global_counts(self.active_set_changes)
            strong_changes = 0
            if active_changes > 0:
                (strong_changes,) = self._global_counts(
                    self._count_strong_changes(
                        self.mask_free, self.mask_old, self.g, self._grad_scale, self._tie_scalar
                    )
                )

            self._enforce_active_bounds(
                d,
                self.mask_free,
                self.g,
                d_old,
                self._ub_scalar,
                self._eps_scalar,
                self._grad_scale,
            )

            cg_result = self.solve_cg_masked(
                d,
                self._rhs,
                self.mask_free,
                max_iter=max_cg_iter,
                tol=tol_cg,
                verbose=verbose if verbose >= 2 else 0,
                atol=inner_atol,
                floor=_CG_FLOOR * load,
            )
            total_cg_iters += cg_result["iterations"]

            free_res = cg_result["residual"]
            free_tol = tol_pdas
            if free_tol is None:
                free_tol = max(
                    max(tol_cg, _OUTER_RTOL) * max(load, cg_result["reference"]),
                    inner_atol or 0.0,
                )
            if atol_state is None:
                outer_tolerance = float(free_tol)

            # The masked CG solves the free block unconstrained, so require zero
            # box violations: an all-free first iterate otherwise "converges" infeasible.
            # Raw kernel, so the loop's _eps_scalar/_ub_scalar are not clobbered.
            self._count_violations(
                self._violation_count, d, d_old, self._ub_scalar, self._eps_scalar, False
            )
            (n_violations,) = self._global_counts(self._violation_count)

            if verbose >= 2:
                print(
                    f"[{self.name}] PDAS iter {pdas_iter + 1}: "
                    f"active_changes={active_changes} ({strong_changes} strong), "
                    f"free_res={free_res:.3e}, "
                    f"violations={n_violations}, "
                    f"cg_iters={cg_result['iterations']}"
                )

            # Test the unprojected iterate, so that the violation gate sees an overshoot.
            # ``<=``: a problem without load has a zero residual and a zero tolerance.
            outer_ok = free_res <= free_tol
            raw_gradient_l2 = 0.0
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
                # The projected norms lose a NaN on a bound; the raw one does not.
                raw_gradient_l2 = float(kkt["raw_gradient_l2"])
            outer_residual = float(state_resid if atol_state is not None else free_res)
            # A non-finite residual (the operator or the load gave NaN/inf) ends the solve.
            if not all(map(math.isfinite, (free_res, outer_residual, raw_gradient_l2))):
                nonfinite = True
                break
            settled = active_changes == 0
            if not settled and strong_changes == 0 and outer_ok and n_violations == 0:
                # Only weakly active DOFs changed. The gradient at the new iterate decides
                # whether it solves the problem whichever set they are put in.
                if atol_state is None:
                    self.apply_A(self.tmp, d)
                    self._compute_grad(self.g, self.tmp, self._rhs)
                if grad_scale > 0.0:
                    kkt = self.kkt_diagnostics(d, self.g, d_old, ub_scalar, 1.0 / grad_scale)
                    # The maximum can lose a NaN; the raw norm does not.
                    settled = (
                        math.isfinite(float(kkt["raw_gradient_l2"]))
                        and float(kkt["projected_residual_inf"]) <= tie
                    )
            if settled and outer_ok and n_violations == 0:
                converged = True
                if verbose >= 1:
                    print(
                        f"[{self.name}] Converged in {pdas_iter + 1} PDAS iterations ({total_cg_iters} total CG iters)"
                    )
                # A free DOF next to its bound can be outside by the CG error. The caller relies on
                # the bounds, e.g. for irreversibility.
                self.project_box_scalar_ub(d, d, d_old, ub_scalar)
                break

            # Re-project non-converged iterates: an under-converged free solve can land
            # far outside the box, and the overshoot compounds across outer iterations
            # to overflow (d ~ 1e95 -> NaN observed).
            self.project_box_scalar_ub(d, d, d_old, ub_scalar)

        t_end = time.time()
        violations = 0
        # Several ranks always count, so that ``verbose`` does not change their collectives.
        if verbose >= 2 or self._distributed:
            violations = self.count_constraint_violations(d, d_old, ub_scalar, eps=1e-6)

        self.apply_A(self.tmp, d)
        self._compute_grad(self.g, self.tmp, self._rhs)
        final_res = self.masked_dot(self.g, self.g, self.mask_free) ** 0.5
        # The global residual: every rank withdraws the convergence, or none does.
        if not math.isfinite(final_res):
            converged, nonfinite = False, True

        self.diagnostics.update(
            {
                "converged": converged,
                "stop_reason": "converged"
                if converged
                else ("nonfinite" if nonfinite else "maxiter"),
                "iterations": pdas_iter + 1,
                "residual_norm": final_res,
                "outer_residual": outer_residual,
                "outer_tolerance": outer_tolerance,
                "outer_active_set_changes": active_changes,
                "outer_violations": n_violations,
                "constraint_violations": violations,
                "wall_time": t_end - t_start,
                "total_cg_iterations": total_cg_iters,
                "state_residual": state_resid,
                "stop_units": stop_units,
            }
        )

        if verbose >= 1 and nonfinite:
            print(f"[{self.name}] Non-finite residual at PDAS iteration {pdas_iter + 1}")
        elif verbose >= 1 and not converged:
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
