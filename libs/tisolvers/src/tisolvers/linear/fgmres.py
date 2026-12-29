"""Right-flexible restarted GMRES (:class:`FGMRESSolver`) with device-resident iteration state.

Convergence, breakdown and candidate commits are decided on device; within a
restart block nothing is read back. ``host_stop_check=True`` reads one i32 flag
per block; ``False`` runs the full ``maxiter`` schedule with only the final export.
With a ``CollectiveSpace`` the partial sums are summed over the ranks between the
kernels that produce them and the kernels that read them (see :class:`FGMRESSolver`).
"""

import math
import warnings

import taichi as ti

from ..utils.reductions import finite_as
from ..utils.snode_trees import finalize_tree
from .base import LayoutSpec, LinearSolverBase, PreconditionerBase, check_restart_capacity


@ti.data_oriented
class FGMRESSolver(LinearSolverBase):
    """Right-flexible GMRES with retained preconditioned vectors ``Z``.

    Each restart block runs Arnoldi with two classical Gram-Schmidt passes per column,
    then builds one candidate iterate, certifies it on the true residual and commits or
    rejects it. ``solve`` returns ``(info, iters, rnorm)``: 0 converged, 1 maxiter,
    2 breakdown or a non-finite value, -1 no operator.

    Distributed use: with a ``space`` (a ``CollectiveSpace``) every partial sum counts
    owned entries only and is summed over the ranks before a kernel reads it: the initial
    residual, right-hand side and non-finite count; both Gram-Schmidt coefficient sets
    (the first with the incoming ``||w||^2``); the squared norm after the second pass;
    the candidate's true residual and non-finite count. The numerical-failure flag of the
    candidate accumulation is OR-ed over the ranks before the candidate is masked,
    applied, judged or committed. Every breakdown, convergence, commit, restart and
    failure is therefore decided from the same numbers on every rank. Products and
    squared norms are formed in the reduction dtype. Each solve starts with one
    agreement collective (``agree_solve``) that also compares the restart length,
    ``host_stop_check`` and whether a masked operator is set; ``reduction_mode`` is
    not compared, since this class always folds partial lanes.

    The preconditioner may change from one application to the next (that is what the
    flexible variant is for), but where ownership matters only classes declaring
    ``POINTWISE_APPLY`` are accepted, and any change must follow the count of active
    applications, which every rank sees alike, not rank-local data. On a space without
    ghosts a class that declares ``COLLECTIVE_APPLY`` is accepted too, with ghosts only one
    that also declares ``EXCHANGES_GHOSTS``; it is one fixed
    operator, and it is applied in inactive slots as well, so that the ranks stay in step.
    An inner Krylov solve or any other preconditioner is refused there. The operator must
    refresh the halo entries of its input and complete the owned rows of its output on
    every call, also when the masked form is called with an inactive slot.
    """

    supports_masked_operator = True
    ROUTES_COLLECTIVE_SPACE = True

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        restart: int = 20,
        max_restart: int | None = None,
        host_stop_check: bool = True,
        name="FGMRES",
        *,
        reductions=None,
        space=None,
    ):
        restart, max_restart = check_restart_capacity(type(self).__name__, restart, max_restart)
        # The bases hold ``max_restart + 1`` (V) and ``max_restart`` (Z) vectors of the
        # layout's size; there is no fixed ceiling.
        if not 2 <= restart <= max_restart:
            raise ValueError("require 2 <= restart <= max_restart")
        if restart > 40:
            warnings.warn(
                f"FGMRES restart={restart} has quadratic orthogonalization cost",
                UserWarning,
                stacklevel=2,
            )
        self.restart = restart
        self._base_restart = restart
        self._max_restart = max_restart
        # One host read of state[0] per block makes maxiter an upper bound, not a fixed
        # cost (measured: 1926 residual evaluations vs 184 needed). False keeps the
        # fully device-resident schedule; callbacks then see zero input after convergence.
        self.host_stop_check = bool(host_stop_check)
        # Needed by _partials_lanes_needed(), called from the base constructor.
        self._fgmres_lanes = max_restart + 2
        # Local scalars of the small QR solve are Taichi's default float unless typed.
        # Under default_fp=ti.f32 they would round f64 Hessenberg entries to f32 and
        # overflow or flush for f64 fields, so those fields type them as f64; every
        # other dtype combination keeps its arithmetic.
        default_fp = ti.lang.impl.get_runtime().default_fp
        self._coeff_dtype = ti.f64 if dtype == ti.f64 and default_fp != ti.f64 else float
        # With a space every partial sum counts owned entries only and the squared norm
        # of each column is summed over the ranks between its fold and the QR update.
        self._owned_sums = space is not None
        super().__init__(
            layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=name,
            reductions=reductions,
            space=space,
        )

    def _partials_lanes_needed(self):
        return self._fgmres_lanes

    def allocate_workspace(self):
        self.r = self.build_field("fgmres_r")
        self.Ax = self.build_field("fgmres_Ax")
        self.v_in = self.build_field("fgmres_v_in")
        self.z_work = self.build_field("fgmres_z_work")
        self.w = self.build_field("fgmres_w")
        self.w1 = self.build_field("fgmres_w1")
        self.candidate = self.build_field("fgmres_candidate")
        self.candidate_Ax = self.build_field("fgmres_candidate_Ax")
        self.place_fields(
            self.r,
            self.Ax,
            self.v_in,
            self.z_work,
            self.w,
            self.w1,
            self.candidate,
            self.candidate_Ax,
        )

        dims = self.layout.dims
        if self.layout.ndim == 1:
            basis_axes = ti.ij
        elif self.layout.ndim == 2:
            basis_axes = ti.ijk
        else:
            basis_axes = ti.ijkl
        if self.layout.kind == "scalar":
            self.V = ti.field(self.dtype, name="fgmres_V")
            self.Z = ti.field(self.dtype, name="fgmres_Z")
        elif self.layout.kind == "vector":
            self.V = ti.Vector.field(self.layout.vec_dim, self.dtype, name="fgmres_V")
            self.Z = ti.Vector.field(self.layout.vec_dim, self.dtype, name="fgmres_Z")
        else:
            self.V = ti.Matrix.field(
                self.layout.mat_dim, self.layout.mat_dim, self.dtype, name="fgmres_V"
            )
            self.Z = ti.Matrix.field(
                self.layout.mat_dim, self.layout.mat_dim, self.dtype, name="fgmres_Z"
            )
        self.builder.dense(basis_axes, (self._max_restart + 1, *dims)).place(self.V)
        self.builder.dense(basis_axes, (self._max_restart, *dims)).place(self.Z)

        rd = self._reduce_dtype
        self.H = ti.field(rd, name="fgmres_H")
        self.R = ti.field(rd, name="fgmres_R")
        self.h_first = ti.field(rd, name="fgmres_h_first")
        self.h_second = ti.field(rd, name="fgmres_h_second")
        self.cs = ti.field(rd, name="fgmres_cs")
        self.sn = ti.field(rd, name="fgmres_sn")
        self.g = ti.field(rd, name="fgmres_g")
        self.y = ti.field(rd, name="fgmres_y")
        self.scalars = ti.field(rd, name="fgmres_scalars")
        self.state = ti.field(ti.i32, name="fgmres_state")
        self.active = ti.field(ti.i32, name="fgmres_active")
        self.diag = ti.field(rd, name="fgmres_diag")
        self.norm_acc = ti.field(rd, name="fgmres_norm_acc")
        self.norm_comp = ti.field(rd, name="fgmres_norm_comp")
        self.builder.dense(ti.ij, (self._max_restart + 1, self._max_restart)).place(self.H)
        self.builder.dense(ti.ij, (self._max_restart + 1, self._max_restart)).place(self.R)
        self.builder.dense(ti.i, self._max_restart + 1).place(self.h_first, self.h_second, self.g)
        self.builder.dense(ti.i, self._max_restart).place(self.cs, self.sn, self.y)
        self.builder.dense(ti.i, 8).place(self.scalars)
        self.builder.dense(ti.i, 8).place(self.state)
        self.builder.place(self.active)
        self.builder.dense(ti.i, 8).place(self.diag)
        self.builder.place(self.norm_acc, self.norm_comp)
        if self._device_sums:
            self._failure = ti.field(ti.i32, name="fgmres_failure")
            self.builder.place(self._failure)
        self.fields = finalize_tree(self.builder)

    def can_escalate_restart(self):
        return self.restart < self._max_restart

    def escalate_restart(self, factor: int = 2):
        self.restart = min(max(self.restart * factor, self.restart + 1), self._max_restart)
        return self.restart

    def reset_effective_restart(self):
        self.restart = self._base_restart

    @ti.func
    def _basis_get(self, basis: ti.template(), k: ti.i32, I: ti.template()):
        value = self._zero_value()
        if ti.static(self._kind == "scalar"):
            if ti.static(self.layout.ndim == 1):
                value = basis[k, I[0]]
            elif ti.static(self.layout.ndim == 2):
                value = basis[k, I[0], I[1]]
            else:
                value = basis[k, I[0], I[1], I[2]]
        elif ti.static(self._kind == "vector"):
            for p in ti.static(range(self._vdim)):
                if ti.static(self.layout.ndim == 1):
                    value[p] = basis[k, I[0]][p]
                elif ti.static(self.layout.ndim == 2):
                    value[p] = basis[k, I[0], I[1]][p]
                else:
                    value[p] = basis[k, I[0], I[1], I[2]][p]
        else:
            for p in ti.static(range(self._mdim)):
                for q in ti.static(range(self._mdim)):
                    if ti.static(self.layout.ndim == 1):
                        value[p, q] = basis[k, I[0]][p, q]
                    elif ti.static(self.layout.ndim == 2):
                        value[p, q] = basis[k, I[0], I[1]][p, q]
                    else:
                        value[p, q] = basis[k, I[0], I[1], I[2]][p, q]
        return value

    @ti.func
    def _zero_value(self):
        if ti.static(self._kind == "scalar"):
            return ti.cast(0.0, self.dtype)
        elif ti.static(self._kind == "vector"):
            return ti.Vector.zero(self.dtype, self._vdim)
        else:
            return ti.Matrix.zero(self.dtype, self._mdim, self._mdim)

    @ti.func
    def _basis_set(self, basis: ti.template(), k: ti.i32, I: ti.template(), value: ti.template()):
        if ti.static(self._kind == "scalar"):
            if ti.static(self.layout.ndim == 1):
                basis[k, I[0]] = value
            elif ti.static(self.layout.ndim == 2):
                basis[k, I[0], I[1]] = value
            else:
                basis[k, I[0], I[1], I[2]] = value
        elif ti.static(self._kind == "vector"):
            for p in ti.static(range(self._vdim)):
                if ti.static(self.layout.ndim == 1):
                    basis[k, I[0]][p] = value[p]
                elif ti.static(self.layout.ndim == 2):
                    basis[k, I[0], I[1]][p] = value[p]
                else:
                    basis[k, I[0], I[1], I[2]][p] = value[p]
        else:
            for p in ti.static(range(self._mdim)):
                for q in ti.static(range(self._mdim)):
                    if ti.static(self.layout.ndim == 1):
                        basis[k, I[0]][p, q] = value[p, q]
                    elif ti.static(self.layout.ndim == 2):
                        basis[k, I[0], I[1]][p, q] = value[p, q]
                    else:
                        basis[k, I[0], I[1], I[2]][p, q] = value[p, q]

    @ti.func
    def _inner(self, a: ti.template(), b: ti.template()):
        s = ti.cast(0.0, self._reduce_dtype)
        if ti.static(self._kind == "scalar"):
            s = ti.cast(a, self._reduce_dtype) * ti.cast(b, self._reduce_dtype)
        elif ti.static(self._kind == "vector"):
            for p in ti.static(range(self._vdim)):
                s += ti.cast(a[p], self._reduce_dtype) * ti.cast(b[p], self._reduce_dtype)
        else:
            for p in ti.static(range(self._mdim)):
                for q in ti.static(range(self._mdim)):
                    s += ti.cast(a[p, q], self._reduce_dtype) * ti.cast(b[p, q], self._reduce_dtype)
        return s

    @ti.func
    def _owned_entry(self, I) -> ti.i32:
        """1 if entry ``I`` enters a reduction: every entry, or the owned ones with a space."""
        owned = 1
        if ti.static(self._owned_sums):
            owned = self.space._is_owned(I)
        return owned

    @ti.func
    def _finite_value(self, a: ti.template()):
        # Exponent-bit test: ``a == a`` folds to true under fast math.
        ok = 1
        if ti.static(self._kind == "scalar"):
            ok = finite_as(a, self.dtype)
        elif ti.static(self._kind == "vector"):
            for p in ti.static(range(self._vdim)):
                ok = ok and finite_as(a[p], self.dtype)
        else:
            for p in ti.static(range(self._mdim)):
                for q in ti.static(range(self._mdim)):
                    ok = ok and finite_as(a[p, q], self.dtype)
        return ok

    @ti.kernel
    def _activate_initial_operator(self):
        self.active[None] = 1

    @ti.kernel
    def _initial_partials(self, b: ti.template(), x: ti.template()):
        for lane, c in ti.ndrange(3, ti.static(self._num_partials)):
            self.acc_partials[lane, c * ti.static(self._partial_stride)] = 0.0
        for I in ti.grouped(b):
            rv = b[I] - self.Ax[I]
            self.r[I] = rv
            if self._owned_entry(I):
                slot = self._partial_slot(self._lin_index(I))
                ti.atomic_add(self.acc_partials[0, slot], self._inner(rv, rv))
                ti.atomic_add(self.acc_partials[1, slot], self._inner(b[I], b[I]))
                if (
                    not self._finite_value(rv)
                    or not self._finite_value(b[I])
                    or not self._finite_value(x[I])
                ):
                    ti.atomic_add(self.acc_partials[2, slot], 1.0)

    @ti.kernel
    def _setup_initial(self, rtol: float, atol: float):
        rnorm = ti.sqrt(self.h_first[0])
        bnorm = ti.sqrt(self.h_first[1])
        # Exponent-bit tests: ``x == x`` folds to true under fast math (see lesson L392).
        finite = (
            self.h_first[2] == 0.0
            and finite_as(rnorm, self._reduce_dtype)
            and finite_as(bnorm, self._reduce_dtype)
        )
        self.scalars[0] = rnorm
        self.scalars[1] = bnorm
        self.scalars[2] = ti.max(atol, rtol * ti.max(rnorm, bnorm))
        self.scalars[3] = rnorm  # initial true residual
        finite = finite and finite_as(self.scalars[2], self._reduce_dtype)
        self.state[0] = 1 if finite and rnorm > self.scalars[2] else 0  # active
        self.active[None] = self.state[0]
        self.state[1] = 2 if not finite else (0 if self.state[0] == 0 else 1)
        self.state[2] = 0  # useful iterations
        self.state[3] = 0  # cycle length
        self.state[4] = 0  # numerical failure
        self.state[5] = 0  # candidate active
        self.state[6] = 0  # Arnoldi frozen: 1 near-breakdown, 2 estimated residual small enough
        self.state[7] = 1  # operator useful calls (initial residual)
        for i in range(ti.static(self._max_restart + 1)):
            self.g[i] = 0.0
        self.g[0] = rnorm

    @ti.kernel
    def _seed_basis(self):
        beta = self.scalars[0]
        for I in ti.grouped(self.r):
            if self.state[0] != 0 and beta > 0.0:
                self._basis_set(self.V, 0, I, self.r[I] / beta)
            else:
                self._basis_set(self.V, 0, I, self._zero_value())

    @ti.kernel
    def _prepare_slot(self, j: ti.i32):
        active = self.state[0] and (self.state[4] == 0) and (self.state[6] == 0)
        self.active[None] = active
        if active != 0:
            self.state[7] += 1
        self.state[5] = 0
        for I in ti.grouped(self.v_in):
            value = self._zero_value()
            if active != 0:
                value = self._basis_get(self.V, j, I)
            self.v_in[I] = value
            self.z_work[I] = self._zero_value()

    @ti.kernel
    def _store_z(self, j: ti.i32):
        for I in ti.grouped(self.z_work):
            if self.active[None] != 0:
                self._basis_set(self.Z, j, I, self.z_work[I])

    @ti.kernel
    def _first_cgs_partials(self, j: ti.i32):
        for lane, c in ti.ndrange(j + 2, ti.static(self._num_partials)):
            self.acc_partials[lane, c * ti.static(self._partial_stride)] = 0.0
        for I in ti.grouped(self.w):
            slot = self._partial_slot(self._lin_index(I))
            value = self.w[I] if self.active[None] != 0 else self._zero_value()
            self.w[I] = value
            if self._owned_entry(I):
                for i in range(j + 1):
                    ti.atomic_add(
                        self.acc_partials[i, slot],
                        self._inner(self._basis_get(self.V, i, I), value),
                    )
                ti.atomic_add(self.acc_partials[j + 1, slot], self._inner(value, value))

    @ti.kernel
    def _subtract_first_second_partials(self, j: ti.i32):
        for lane, c in ti.ndrange(j + 1, ti.static(self._num_partials)):
            self.acc_partials[lane, c * ti.static(self._partial_stride)] = 0.0
        for I in ti.grouped(self.w):
            value = self.w[I]
            for i in range(j + 1):
                value -= self.h_first[i] * self._basis_get(self.V, i, I)
            value = ti.cast(value, self.dtype)
            self.w1[I] = value
            if self._owned_entry(I):
                slot = self._partial_slot(self._lin_index(I))
                for i in range(j + 1):
                    ti.atomic_add(
                        self.acc_partials[i, slot],
                        self._inner(self._basis_get(self.V, i, I), value),
                    )

    @ti.kernel
    def _second_subtract_norm_partials(self, j: ti.i32):
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0
        for I in ti.grouped(self.w1):
            value = self.w1[I]
            for i in range(j + 1):
                value -= self.h_second[i] * self._basis_get(self.V, i, I)
            value = ti.cast(value, self.dtype)
            self.w1[I] = value
            if self._owned_entry(I):
                ti.atomic_add(
                    self.acc_partials[0, self._partial_slot(self._lin_index(I))],
                    self._inner(value, value),
                )

    @ti.kernel
    def _finish_column(self, j: ti.i32):
        """Hessenberg column, Givens QR and breakdown or failure status of column ``j``.

        Serially the squared norm of the new vector is folded here, in the same launch.
        On a space the caller has folded it and summed it over the ranks into
        ``norm_acc`` (:meth:`_sum_column_norm`), so this kernel and every test in it
        read the same values on every rank.
        """
        if ti.static(not self._owned_sums):
            self._fold_lane_into(self.norm_acc, self.norm_comp, 0, j)
        if self.active[None] != 0:
            eps = 2.220446049250313e-16
            if ti.static(self.dtype == ti.f32):
                eps = 1.1920928955078125e-7
            norm_az = ti.sqrt(self.h_first[j + 1])
            hnext = ti.sqrt(self.norm_acc[None])
            finite = finite_as(hnext, self._reduce_dtype) and finite_as(norm_az, self._reduce_dtype)
            for i in range(j + 1):
                self.H[i, j] = self.h_first[i] + self.h_second[i]
                if not finite_as(self.H[i, j], self._reduce_dtype):
                    finite = False
            self.H[j + 1, j] = hnext
            for i in range(j + 2):
                self.R[i, j] = self.H[i, j]
            for i in range(j):
                a0 = self.R[i, j]
                b0 = self.R[i + 1, j]
                self.R[i, j] = self.cs[i] * a0 + self.sn[i] * b0
                self.R[i + 1, j] = -self.sn[i] * a0 + self.cs[i] * b0
            a = self.R[j, j]
            b = self.R[j + 1, j]
            scale = ti.max(ti.abs(a), ti.abs(b))
            den = ti.cast(0.0, self._coeff_dtype)
            if scale > 0.0:
                den = scale * ti.sqrt((a / scale) * (a / scale) + (b / scale) * (b / scale))
            if den > 0.0 and finite:
                self.cs[j] = a / den
                self.sn[j] = b / den
            else:
                self.cs[j] = 1.0
                self.sn[j] = 0.0
            self.R[j, j] = self.cs[j] * a + self.sn[j] * b
            self.R[j + 1, j] = 0.0
            gj = self.g[j]
            if not finite_as(gj, self._reduce_dtype) or not finite_as(den, self._reduce_dtype):
                finite = False
            self.g[j] = self.cs[j] * gj
            self.g[j + 1] = -self.sn[j] * gj
            breakdown = hnext <= 64.0 * eps * norm_az
            self.state[2] += 1
            self.state[3] = j + 1
            if not finite:
                self.state[4] = 1
            elif breakdown:
                # Freeze the remaining slots; the candidate is certified at the block boundary.
                self.state[6] = 1
            elif ti.abs(self.g[j + 1]) <= self.scalars[2]:
                # The estimated residual meets the tolerance. More columns would only add
                # normalized rounding errors; on a singular consistent system these lie in the
                # null space, where the residual cannot see them.
                self.state[6] = 2

    @ti.kernel
    def _normalize_next(self, j: ti.i32):
        hnext = self.norm_acc[None]
        for I in ti.grouped(self.w1):
            if self.state[0] != 0 and self.state[4] == 0 and self.state[6] == 0 and hnext > 0.0:
                self._basis_set(self.V, j + 1, I, self.w1[I] / ti.sqrt(hnext))

    @ti.kernel
    def _mark_boundary(self, is_boundary: ti.i32):
        if self.state[0] != 0 and is_boundary != 0:
            self.state[5] = 1
        self.active[None] = self.state[5] if self.state[4] == 0 else 0

    @ti.kernel
    def _build_candidate(self, x: ti.template()):
        m = self.state[3]
        singular = 0
        eps = 2.220446049250313e-16
        if ti.static(self.dtype == ti.f32):
            eps = 1.1920928955078125e-7
        ti.loop_config(serialize=True)
        for ii in range(ti.static(self._max_restart)):
            i = m - 1 - ii
            if 0 <= i < m:
                rhs = self.g[i]
                rowmax = ti.cast(0.0, self._coeff_dtype)
                for k in range(i, m):
                    rowmax = ti.max(rowmax, ti.abs(self.R[i, k]))
                for k in range(i + 1, m):
                    rhs -= self.R[i, k] * self.y[k]
                pivot = self.R[i, i]
                if ti.abs(pivot) <= 64.0 * eps * rowmax:
                    singular = 1
                    self.y[i] = 0.0
                else:
                    self.y[i] = rhs / pivot
                    if not finite_as(self.y[i], self._reduce_dtype):
                        singular = 1
        if singular != 0:
            self.state[4] = 1

    @ti.kernel
    def _accumulate_candidate(self, x: ti.template()):
        m = self.state[3]
        for I in ti.grouped(x):
            value = x[I]
            if self.state[5] != 0 and self.state[4] == 0:
                for k in range(m):
                    value += self.y[k] * self._basis_get(self.Z, k, I)
            else:
                value = self._zero_value()
            self.candidate[I] = value
            if self._owned_entry(I) and self.state[5] != 0 and not self._finite_value(value):
                self.state[4] = 1

    @ti.kernel
    def _candidate_input_mask(self):
        for I in ti.grouped(self.candidate):
            if self.state[5] == 0 or self.state[4] != 0:
                self.candidate[I] = self._zero_value()

    @ti.kernel
    def _refresh_candidate_active(self):
        self.active[None] = 1 if self.state[5] != 0 and self.state[4] == 0 else 0
        if self.active[None] != 0:
            self.state[7] += 1

    @ti.kernel
    def _candidate_residual_partials(self, b: ti.template()):
        for lane, c in ti.ndrange(2, ti.static(self._num_partials)):
            self.acc_partials[lane, c * ti.static(self._partial_stride)] = 0.0
        for I in ti.grouped(b):
            rv = b[I] - self.candidate_Ax[I]
            finite = self._finite_value(self.candidate[I]) and self._finite_value(rv)
            slot = self._partial_slot(self._lin_index(I))
            if self.state[5] != 0 and self.state[4] == 0 and self._owned_entry(I):
                ti.atomic_add(self.acc_partials[0, slot], self._inner(rv, rv))
                if not finite:
                    ti.atomic_add(self.acc_partials[1, slot], 1.0)

    @ti.kernel
    def _candidate_decision(self):
        norm = ti.sqrt(self.h_first[0])
        bad = self.h_first[1] != 0.0 or not finite_as(norm, self._reduce_dtype)
        if self.state[5] != 0:
            if self.state[4] != 0 or bad:
                self.state[4] = 1
                self.state[0] = 0
                self.state[1] = 2
            else:
                self.scalars[0] = norm
                if norm <= self.scalars[2]:
                    self.state[0] = 0
                    self.state[1] = 0
                elif self.state[6] == 1:
                    self.state[0] = 0
                    self.state[1] = 2

    @ti.kernel
    def _commit_candidate_vector(self, x: ti.template()):
        for I in ti.grouped(x):
            if self.state[5] != 0 and self.state[4] == 0 and self.h_first[1] == 0.0:
                x[I] = self.candidate[I]

    @ti.kernel
    def _commit_residual_and_restart(self, b: ti.template()):
        norm = self.scalars[0]
        for I in ti.grouped(b):
            if self.state[5] != 0 and self.state[4] == 0 and self.state[0] != 0:
                rv = b[I] - self.candidate_Ax[I]
                self.r[I] = rv
                value = self._zero_value()
                if norm > 0.0:
                    value = rv / norm
                self._basis_set(self.V, 0, I, value)

    @ti.kernel
    def _reset_restart_state(self):
        if self.state[5] != 0 and self.state[4] == 0 and self.state[0] != 0:
            for i in range(ti.static(self._max_restart + 1)):
                self.g[i] = 0.0
            self.g[0] = self.scalars[0]
            self.state[3] = 0
            self.state[5] = 0
            self.state[6] = 0
            self.active[None] = self.state[0]

    @ti.kernel
    def _finalize(self, scheduled: ti.i32, blocks: ti.i32):
        if self.state[0] != 0:
            self.state[1] = 1
            self.state[0] = 0
        self.diag[0] = ti.cast(self.state[1], self._reduce_dtype)
        self.diag[1] = ti.cast(self.state[2], self._reduce_dtype)
        self.diag[2] = self.scalars[0]
        self.diag[3] = ti.cast(scheduled, self._reduce_dtype)
        self.diag[4] = ti.cast(self.state[7], self._reduce_dtype)
        self.diag[5] = self.scalars[2]
        self.diag[6] = self.scalars[3]
        self.diag[7] = ti.cast(blocks, self._reduce_dtype)

    def _fold_lanes(self, count, target):
        """Fold partial lanes ``[0, count)`` into ``target``; on ranks, sum them over the ranks.

        No kernel reads ``target`` before this returns, so the kernels after it see the
        global values.
        """
        self._reduce_lanes_into(target, count)
        if self._distributed:
            self.reductions.reduce_lanes(target, count, "sum")

    def _sum_column_norm(self):
        """Fold this rank's squared column norm into ``norm_acc`` and sum it over the ranks.

        Only on a space: there :meth:`_finish_column` reads ``norm_acc`` instead of folding
        the lane itself, so its breakdown test and QR update read the global norm.
        """
        self._reduce_lane(self.norm_acc, self.norm_comp, 0)
        self._sum_over_ranks(self.norm_acc)

    @ti.kernel
    def _load_failure(self):
        self._failure[None] = self.state[4]

    @ti.kernel
    def _store_failure(self):
        self.state[4] = self._failure[None]

    def _agree_candidate_failure(self):
        """OR the candidate's numerical-failure flag ``state[4]`` over the ranks.

        The accumulation tests only this rank's owned entries, so one rank may see a
        non-finite candidate the others do not. Every later step of the block (the input
        mask, the masked operator call, the decision and the commit) reads the OR-ed flag,
        so all ranks discard the candidate together or keep it together.
        """
        if self._device_sums:
            self._load_failure()
            self.reductions.reduce_scalars((self._failure,), "or")
            self._store_failure()
        elif self._distributed:
            self.state[4] = self.reductions.or_bits(int(self.state[4]))

    def _apply_operator_masked(self, out, inp, active):
        if self._A_apply_masked is not None:
            self._A_apply_masked(out, inp, active)
        else:
            self._A_apply(out, inp)

    def solve(
        self,
        b,
        x,
        rtol=1e-8,
        atol=1e-12,
        maxiter=500,
        precond: PreconditionerBase | None = None,
    ):
        """Solve ``A x = b`` from the given ``x``; see the class docstring for ``info``.

        A NaN or infinite tolerance returns ``info = 2`` with ``x`` unchanged and the
        initial true residual: an outer solver that scales its tolerance by a non-finite
        residual norm then sees a failed solve, as with ``GMRESSolver``.

        Raises:
            ValueError: ``rtol`` or ``atol`` is negative.
            DistributedReductionsUnsupported: with a space, the preconditioner is refused
                by :meth:`refuse_unqualified_preconditioner` on some rank (raised on
                every rank).
            CollectiveFailure: with a space on more than one rank, the ranks disagree on
                the solve's controls or one failed its admission (see :meth:`agree_solve`).
        """
        if self.space is not None:
            # The installed preconditioner is used when ``precond`` is None.
            self.agree_solve(
                precond if precond is not None else self._precond,
                rtol,
                atol,
                maxiter,
                fields={"b": b, "x": x},
            )
        if self._A_apply is None:
            return -1, 0, math.inf
        if rtol < 0.0 or atol < 0.0:
            raise ValueError("rtol and atol must be nonnegative")
        if precond is not None:
            self.set_preconditioner(precond)
        maxiter = max(0, int(maxiter))
        cycle = self.restart

        self._activate_initial_operator()
        self._apply_operator_masked(self.Ax, x, self.active)
        self._initial_partials(b, x)
        self._fold_lanes(3, self.h_first)
        if not (math.isfinite(rtol) and math.isfinite(atol)):
            return self._reject_tolerances()
        self._setup_initial(rtol, atol)
        self._seed_basis()

        blocks = 0
        launched = 0
        for block_start in range(0, maxiter, cycle):
            # state[0]: device "still active" flag; the only host read, once per block.
            if self.host_stop_check and int(self.state[0]) == 0:
                break
            block_len = min(cycle, maxiter - block_start)
            blocks += 1
            launched += block_len
            for j in range(block_len):
                self._prepare_slot(j)
                if self._precond is None:
                    self.copy(self.z_work, self.v_in)
                else:
                    self._precond.apply_masked(self.z_work, self.v_in, self.active)
                self._store_z(j)
                self._apply_operator_masked(self.w, self.z_work, self.active)
                self._first_cgs_partials(j)
                self._fold_lanes(j + 2, self.h_first)
                self._subtract_first_second_partials(j)
                self._fold_lanes(j + 1, self.h_second)
                self._second_subtract_norm_partials(j)
                if self._owned_sums:
                    self._sum_column_norm()
                self._finish_column(j)
                self._normalize_next(j)

            # One verified candidate transaction per restart block.
            self._mark_boundary(1)
            self._build_candidate(x)
            self._accumulate_candidate(x)
            self._agree_candidate_failure()
            self._candidate_input_mask()
            self._refresh_candidate_active()
            self._apply_operator_masked(self.candidate_Ax, self.candidate, self.active)
            self._candidate_residual_partials(b)
            self._fold_lanes(2, self.h_first)
            self._candidate_decision()
            self._commit_candidate_vector(x)
            self._commit_residual_and_restart(b)
            self._reset_restart_state()

        self._finalize(1 + launched + blocks, blocks)
        return self._export_result()

    def _reject_tolerances(self):
        """End a solve whose tolerance is NaN or infinite: ``info = 2``, no iteration.

        Decided on the host because the kernels' ``ti.max`` may drop a NaN. The ranks have
        agreed on the tolerances, so all of them end here, after the same collectives.
        """
        self._setup_initial(0.0, 0.0)  # the initial residual norm and the counters
        self.active[None] = 0
        self.state[0] = 0
        self.state[1] = 2
        self.scalars[2] = math.nan  # no acceptance threshold
        self._finalize(1, 0)
        return self._export_result()

    def solve_signature_extras(self) -> tuple[tuple[str, float], ...]:
        """The controls that set the number and order of collectives of a solve.

        The restart length sets the columns per block; ``host_stop_check`` whether the
        schedule stops at the first converged block; a masked operator whether masked
        slots call the operator at all, which matters to an operator that exchanges halos.
        """
        return (
            ("restart", float(self.restart)),
            ("host_stop_check", float(self.host_stop_check)),
            ("masked operator", float(self._A_apply_masked is not None)),
        )

    def solve_reduction_mode(self) -> str:
        """Always ``"kahan"``: this class folds partial lanes whatever ``reduction_mode``."""
        return "kahan"

    def _export_result(self):
        """Export the terminal diagnostic (the only bulk transfer) and return ``(info, iters, rnorm)``.

        Keys match ``GMRESSolver``'s so ``NewtonKrylov`` can fold them; useful operator
        calls split into Arnoldi slots and true-residual verifications.
        """
        payload = self.diag.to_numpy()
        info = int(payload[0])
        useful_iterations = int(payload[1])
        useful_operator_calls = int(payload[4])
        self.last_solve_diagnostics = {
            "info": info,
            "iterations": useful_iterations,
            "arnoldi_operator_applications": useful_iterations,
            "true_residual_verification_applications": useful_operator_calls - useful_iterations,
            "initial_true_residual": float(payload[6]),
            "final_true_residual": float(payload[2]),
            "acceptance_threshold": float(payload[5]),
            "scheduled_operator_calls": int(payload[3]),
            "useful_operator_calls": useful_operator_calls,
            "restart_blocks": int(payload[7]),
            "host_stop_check": self.host_stop_check,
        }
        return info, useful_iterations, float(payload[2])
