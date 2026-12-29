"""Device ring and weighted two-loop inverse for mixed Taichi fields."""

import taichi as ti

from ..utils.backend import as_local, coefficient_kernel
from ..utils.reductions import finite_as
from ._lbfgs_backend import fold_lane_compensated

_Slope = ti.types.struct(value=ti.f64, invalid=ti.i32)
_Norms = ti.types.struct(rms=ti.f64, mechanical=ti.f64, damage=ti.f64, invalid=ti.i32)


@ti.data_oriented
class _DeviceMixedHistory:
    def __init__(self, history):
        self.q = history._q
        self.capacity = history.capacity
        self.eps = history.curvature_epsilon
        self.initial = history.initial_scale
        self.minimum = history.minimum_scale
        self.maximum = history.maximum_scale
        shape = (self.capacity, *self.q._shape)
        dtype = self.q._dtype
        self.dtype = self.q._reduce_dtype
        self.s_mech = ti.Matrix.field(3, 3, dtype, shape=shape)
        self.y_mech = ti.Matrix.field(3, 3, dtype, shape=shape)
        self.s_dmg = ti.field(dtype, shape=shape)
        self.y_dmg = ti.field(dtype, shape=shape)
        self.rho = ti.field(self.dtype, shape=self.capacity)
        self.alphas = ti.field(self.dtype, shape=self.capacity)
        self.depth = ti.field(ti.i32, shape=())
        self.head = ti.field(ti.i32, shape=())
        self.scale = ti.field(self.dtype, shape=())
        self.status = ti.field(ti.i32, shape=())
        self.coeff = ti.field(self.dtype, shape=())
        self.size = 0
        self.reset()

    def reset(self):
        self.size = 0
        self._reset_ring()

    @ti.kernel
    def _reset_ring(self):
        self.head[None] = 0
        self.depth[None] = 0
        self.scale[None] = self.initial

    @ti.func
    def _clear(self, lanes: ti.template()):
        for lane, p in ti.ndrange(lanes, self.q._num_partials):
            self.q._partials[lane, p * self.q._partial_stride] = 0

    @ti.func
    def _add(self, lane, I, a, b, da, db):
        product = ti.cast(0, self.dtype)
        for i, j in ti.static(ti.ndrange(3, 3)):
            product += ti.cast(a[i, j] * b[i, j], self.dtype)
        term = self.q.weights[I] * (product + ti.cast(da * db, self.dtype))
        self.q._partials[lane, self.q._partial_slot(self.q._linear_index(I))] += term

    @ti.func
    def _fold(self, lane):
        return (
            fold_lane_compensated(
                self.q._partials, lane, self.q._num_partials, self.q._partial_stride, self.dtype
            )
            / self.q._total_weight
        )

    @ti.kernel
    def update(
        self, step: ti.template(), y: ti.template(), cs: ti.template(), cy: ti.template()
    ) -> ti.i32:
        self._clear(3)
        self.status[None] = 0
        for I in ti.grouped(step.damage):
            a, b = cs.mechanical[I], cy.mechanical[I]
            da, db = step.damage[I], y.damage[I]
            valid = finite_as(da, self.q._dtype) and finite_as(db, self.q._dtype)
            for i, j in ti.static(ti.ndrange(3, 3)):
                valid = (
                    valid
                    and finite_as(a[i, j], self.q._dtype)
                    and finite_as(b[i, j], self.q._dtype)
                )
            if not valid:
                self.status[None] = -1
            self._add(0, I, a, b, da, db)
            self._add(1, I, a, a, da, da)
            self._add(2, I, b, b, db, db)
        sy, ss, yy = self._fold(0), self._fold(1), self._fold(2)
        threshold = self.eps * ti.sqrt(ti.max(0.0, ss * yy))
        if (
            self.status[None] == 0
            and finite_as(sy, self.dtype)
            and finite_as(ss, self.dtype)
            and finite_as(yy, self.dtype)
            and finite_as(threshold, self.dtype)
            and sy > threshold
            and yy > 0
        ):
            self.status[None] = 1
            self.rho[self.head[None]] = 1.0 / sy
            self.scale[None] = ti.min(self.maximum, ti.max(self.minimum, sy / yy))
        else:
            self.status[None] = 0
        for I in ti.grouped(step.damage):
            if self.status[None]:
                slot = self.head[None]
                self.s_mech[slot, I] = cs.mechanical[I]
                self.s_dmg[slot, I] = step.damage[I]
                self.y_mech[slot, I] = cy.mechanical[I]
                self.y_dmg[slot, I] = y.damage[I]
        if self.status[None]:
            self.depth[None] = ti.min(self.depth[None] + 1, self.capacity)
            self.head[None] = (self.head[None] + 1) % self.capacity
        return self.status[None]

    @ti.kernel
    def _prepare(self, gradient: ti.template(), mask: ti.template()):
        self.status[None] = 0
        for I in ti.grouped(self.q.damage):
            self.q.mechanical[I] = self.q._mechanical_scratch[I]
            self.q.damage[I] = ti.select(mask[I], gradient.damage[I], 0.0)
            if not self.q._entry_finite(I):
                self.status[None] = 1
            if self.depth[None] == 0:
                self.q.mechanical[I] *= as_local(self.scale[None], self.q._dtype)
                self.q.damage[I] *= as_local(self.scale[None], self.q._dtype)

        if (
            self.depth[None] == 0
            and self.status[None] == 0
            and not finite_as(self.scale[None], self.dtype)
        ):
            self.status[None] = 7

    @ti.kernel
    def _loop(self, age: ti.i32, backward: ti.template()):
        slot = (self.head[None] - 1 - age + self.capacity) % self.capacity
        self._clear(1)
        for I in ti.grouped(self.q.damage):
            if ti.static(backward):
                self._add(
                    0,
                    I,
                    self.s_mech[slot, I],
                    self.q.mechanical[I],
                    self.s_dmg[slot, I],
                    self.q.damage[I],
                )
            else:
                self._add(
                    0,
                    I,
                    self.y_mech[slot, I],
                    self.q.mechanical[I],
                    self.y_dmg[slot, I],
                    self.q.damage[I],
                )
        rho = self.rho[slot]
        coefficient = rho * self._fold(0)
        if self.status[None] == 0:
            if not finite_as(rho, self.dtype) or rho <= 0:
                self.status[None] = 2
            elif not finite_as(coefficient, self.dtype):
                self.status[None] = 3 if backward else 4
            elif ti.static(backward):
                self.alphas[slot] = coefficient
                self.coeff[None] = -coefficient
            else:
                self.coeff[None] = self.alphas[slot] - coefficient
                if not finite_as(self.coeff[None], self.dtype):
                    self.status[None] = 6
        for I in ti.grouped(self.q.damage):
            if self.status[None] == 0:
                if ti.static(backward):
                    self.q.mechanical[I] += (
                        as_local(self.coeff[None], self.q._dtype) * self.y_mech[slot, I]
                    )
                    self.q.damage[I] += (
                        as_local(self.coeff[None], self.q._dtype) * self.y_dmg[slot, I]
                    )
                    if age + 1 == self.depth[None]:
                        self.q.mechanical[I] *= as_local(self.scale[None], self.q._dtype)
                        self.q.damage[I] *= as_local(self.scale[None], self.q._dtype)
                else:
                    self.q.mechanical[I] += (
                        as_local(self.coeff[None], self.q._dtype) * self.s_mech[slot, I]
                    )
                    self.q.damage[I] += (
                        as_local(self.coeff[None], self.q._dtype) * self.s_dmg[slot, I]
                    )

        if (
            backward
            and age + 1 == self.depth[None]
            and self.status[None] == 0
            and not finite_as(self.scale[None], self.dtype)
        ):
            self.status[None] = 7

    @ti.kernel
    def _finish(self, gradient: ti.template(), out: ti.template(), mask: ti.template()) -> ti.i32:
        self._clear(1)
        for I in ti.grouped(self.q.damage):
            self.q.damage[I] = ti.select(mask[I], self.q.damage[I], 0.0)
            self._add(
                0,
                I,
                gradient.mechanical[I],
                self.q._mechanical_scratch[I],
                gradient.damage[I],
                self.q.damage[I],
            )
        action = self._fold(0)
        if self.status[None] == 0 and (not finite_as(action, self.dtype) or action <= 0):
            self.status[None] = 5
        for I in ti.grouped(self.q.damage):
            if self.status[None] == 0:
                out.mechanical[I] = self.q._mechanical_scratch[I]
                out.damage[I] = self.q.damage[I]
        return self.status[None]

    def apply(self, out, gradient, mask):
        if tuple(mask.shape) != self.q._shape:
            raise ValueError("damage mask must share the mixed-vector grid shape")
        self.q._projector(self.q._mechanical_scratch, gradient.mechanical)
        self._prepare(gradient, mask)
        for age in range(self.size):
            self._loop(age, True)
        for age in reversed(range(self.size)):
            self._loop(age, False)
        self.q._projector(self.q._mechanical_scratch, self.q.mechanical)
        status = self._finish(gradient, out, mask)
        if status == 1:
            raise FloatingPointError("nonfinite mixed gradient before inverse action")
        if status == 2:
            self.reset()
            raise RuntimeError("corrupted mixed L-BFGS reciprocal curvature")
        if status in (3, 4):
            which = "backward" if status == 3 else "forward"
            raise FloatingPointError(f"nonfinite mixed L-BFGS {which} coefficient")
        if status == 7:
            raise ValueError("scale coefficient must be finite")
        if status == 6:
            raise ValueError("axpy coefficient must be finite")
        if status == 5:
            self.reset()
            out.copy_from(gradient)
            out.project_mechanics()
            out.apply_damage_mask(mask)
            out.scale(self.initial)
        return bool(self.size)

    @ti.kernel
    def copy_scaled(self, out: ti.template(), src: ti.template(), alpha: ti.template()):
        for I in ti.grouped(out.damage):
            out.mechanical[I] = alpha * src.mechanical[I]
            out.damage[I] = alpha * src.damage[I]

    @ti.func
    def _combine_entry(self, out: ti.template(), x: ti.template(), a, y: ti.template(), I):
        out.mechanical[I] = x.mechanical[I] + a * y.mechanical[I]
        out.damage[I] = x.damage[I] + a * y.damage[I]

    @coefficient_kernel(dtype=lambda self: self.q._dtype)
    def trial_and_finite(
        self, out: ti.template(), state: ti.template(), alpha: float, direction: ti.template()
    ) -> ti.i32:
        self.status[None] = 0
        for I in ti.grouped(state.damage):
            self._combine_entry(out, state, alpha, direction, I)
            if not out._entry_finite(I):
                self.status[None] = 1
        return self.status[None] == 0

    @ti.kernel
    def displacement_slope(
        self,
        out: ti.template(),
        trial: ti.template(),
        state: ti.template(),
        gradient: ti.template(),
    ) -> _Slope:
        self.status[None] = 0
        self._clear(1)
        for I in ti.grouped(out.damage):
            if not trial._entry_finite(I):
                self.status[None] = 1
            self._combine_entry(out, trial, -1.0, state, I)
            self._add(
                0, I, gradient.mechanical[I], out.mechanical[I], gradient.damage[I], out.damage[I]
            )
        return _Slope(value=self._fold(0), invalid=self.status[None])

    @ti.kernel
    def diff_and_finite(self, out: ti.template(), new: ti.template(), old: ti.template()) -> ti.i32:
        self.status[None] = 0
        for I in ti.grouped(out.damage):
            if not new._entry_finite(I):
                self.status[None] = 1
            self._combine_entry(out, new, -1.0, old, I)
        return self.status[None] == 0

    @ti.kernel
    def commit_and_step(
        self,
        state: ti.template(),
        trial: ti.template(),
        gradient: ti.template(),
        new: ti.template(),
        projected: ti.template(),
    ):
        for I in ti.grouped(state.damage):
            state.mechanical[I], state.damage[I] = trial.mechanical[I], trial.damage[I]
            gradient.mechanical[I], gradient.damage[I] = new.mechanical[I], new.damage[I]
            self._combine_entry(projected, state, -1.0, gradient, I)

    @ti.kernel
    def residual_and_norms(
        self,
        out: ti.template(),
        state: ti.template(),
        projected: ti.template(),
        residual: ti.template(),
    ) -> _Norms:
        self._clear(3)
        for I in ti.grouped(out.damage):
            if ti.static(residual):
                self._combine_entry(out, state, -1.0, projected, I)
                self._add(0, I, out.mechanical[I], out.mechanical[I], out.damage[I], out.damage[I])
            slot = self.q._partial_slot(self.q._linear_index(I))
            ti.atomic_max(self.q._partials[1, slot], abs(out.mechanical[I]).max())
            ti.atomic_max(self.q._partials[2, slot], abs(out.damage[I]))
        mech = ti.cast(0, self.dtype)
        dmg = ti.cast(0, self.dtype)
        ti.loop_config(serialize=True)
        for p in range(self.q._num_partials):
            mech = ti.max(mech, self.q._partials[1, p * self.q._partial_stride])
            dmg = ti.max(dmg, self.q._partials[2, p * self.q._partial_stride])
        invalid = 0
        rms = ti.cast(0, self.dtype)
        if ti.static(residual):
            squared = self._fold(0)
            invalid = not finite_as(squared, self.dtype) or squared < 0
            rms = ti.sqrt(squared)
        return _Norms(rms=rms, mechanical=mech, damage=dmg, invalid=invalid)
