"""Taichi-owned periodic forward-difference JFFT stencil."""

import math

import taichi as ti

_V6 = ti.types.vector(6, ti.f64)


@ti.data_oriented
class JFFTFieldStencil:
    def __init__(self, dims, spacing, stiffness, damage, *, dtype=ti.f64):
        self.dims = tuple(dims)
        self.spacing = tuple(spacing)
        self.dtype = dtype
        self.voxels = math.prod(dims)
        self.K = ti.Matrix.field(6, 6, dtype)
        self.damage = ti.field(dtype)
        self.eps = ti.Vector.field(6, dtype)
        self.sigma = ti.Vector.field(6, dtype)
        self.mean = ti.Vector.field(3, ti.f64)
        self.total_energy = ti.field(ti.f64)
        self.range = ti.Vector.field(2, ti.f64)
        self.invalid = ti.field(ti.i32)
        b = ti.FieldsBuilder()
        b.dense(ti.ijk, dims).place(self.K, self.damage, self.eps, self.sigma)
        b.place(self.mean, self.total_energy, self.range, self.invalid)
        self.tree = b.finalize()
        try:
            self.K.from_numpy(stiffness)
            self.load_damage(damage)
        except BaseException:
            self.close()
            raise

    @ti.kernel
    def load_damage(self, damage: ti.types.ndarray()):
        for I in ti.grouped(self.damage):
            self.damage[I] = damage[I]

    @ti.kernel
    def fill_damage_domain(
        self,
        indices: ti.template(),
        sd: ti.template(),
        degradation: ti.template(),
    ):
        for k in range(indices.shape[0]):
            I = sd._unflatten(indices[k])
            self.damage[I] = degradation(sd._read_damage_at(I))

    @ti.kernel
    def _damage_bounds(self):
        self.range[None] = ti.Vector([1.7976931348623157e308, -1.7976931348623157e308])
        self.invalid[None] = 0
        for I in ti.grouped(self.damage):
            g = self.damage[I]
            if ti.math.isnan(g) or ti.math.isinf(g):
                ti.atomic_max(self.invalid[None], 1)
            else:
                ti.atomic_min(self.range[None][0], g)
                ti.atomic_max(self.range[None][1], g)

    def damage_bounds(self):
        self._damage_bounds()
        if self.invalid[None]:
            return float("nan"), float("nan")
        v = self.range[None]
        return float(v[0]), float(v[1])

    @ti.kernel
    def copy_damage_to_tensor(self, damage: ti.types.ndarray()):
        for I in ti.grouped(self.damage):
            damage[I] = self.damage[I]

    @ti.func
    def _neighbor(self, I, axis: ti.template(), shift: ti.template()):
        J = I
        J[axis] = (J[axis] + self.dims[axis] + shift) % self.dims[axis]
        return J

    @ti.kernel
    def _build(self, u: ti.template(), macro: _V6, fluctuate: ti.template()):
        for I in ti.grouped(self.eps):
            e = ti.cast(macro, self.dtype)
            if ti.static(fluctuate):
                du = ti.Matrix.zero(self.dtype, 3, 3)
                for a in ti.static(range(3)):
                    z = (u[self._neighbor(I, a, 1)] - u[I]) / self.spacing[a]
                    for i in ti.static(range(3)):
                        du[i, a] = z[i]
                e += ti.Vector(
                    [
                        du[0, 0],
                        du[1, 1],
                        du[2, 2],
                        (du[0, 1] + du[1, 0]) * 0.5,
                        (du[0, 2] + du[2, 0]) * 0.5,
                        (du[1, 2] + du[2, 1]) * 0.5,
                    ]
                )
            self.eps[I] = e
            self.sigma[I] = self.damage[I] * (self.K[I] @ e)

    @ti.func
    def _matrix(self, v):
        return ti.Matrix([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])

    @ti.kernel
    def _divergence(self, out: ti.template(), sign: ti.f64):
        self.mean[None] = ti.Vector.zero(ti.f64, 3)
        for I in ti.grouped(out):
            s = self._matrix(self.sigma[I])
            v = ti.Vector.zero(self.dtype, 3)
            for a in ti.static(range(3)):
                previous = self._matrix(self.sigma[self._neighbor(I, a, -1)])
                for i in ti.static(range(3)):
                    v[i] += (previous[i, a] - s[i, a]) / self.spacing[a]
            out[I] = sign * v
            self.mean[None] += out[I] / self.voxels
        for I in ti.grouped(out):
            out[I] -= self.mean[None]

    @ti.kernel
    def _write_state(self, strains: ti.template(), stresses: ti.template()):
        for I in ti.grouped(self.eps):
            strains[I] = self._matrix(self.eps[I])
            stresses[I] = self._matrix(self.sigma[I])

    @ti.kernel
    def _energy(self, volume: ti.f64):
        self.total_energy[None] = 0.0
        for I in ti.grouped(self.eps):
            value = ti.cast(0.0, ti.f64)
            for i in ti.static(range(6)):
                value += (1.0 if i < 3 else 2.0) * self.eps[I][i] * self.sigma[I][i]
            self.total_energy[None] += 0.5 * volume * value

    def apply(self, out, u):
        self._build(u, ti.Vector([0.0] * 6), True)
        self._divergence(out, 1.0)

    def rhs(self, out, macro):
        self._build(out, ti.Vector(macro), False)
        self._divergence(out, -1.0)

    def commit(self, sd, u, macro):
        self._build(u, ti.Vector(macro), True)
        self._write_state(sd.strain, sd.stress)
        if sd.staggered:
            self._write_state(sd.strain_nr, sd.stress)

    def energy(self, u, macro):
        self._build(u, ti.Vector(macro), True)
        self._energy(math.prod(self.spacing))
        return float(self.total_energy[None])

    def close(self):
        if self.tree is not None:
            ti.sync()
            self.tree.destroy()
            self.tree = None
