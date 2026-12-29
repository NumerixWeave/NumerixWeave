# SPDX-License-Identifier: MIT
import taichi as ti

from ticonstit.user_law import ops

v1 = ti.types.vector(1, ti.f64)
v6 = ti.types.vector(6, ti.f64)
m1x1 = ti.types.matrix(1, 1, ti.f64)
m1x6 = ti.types.matrix(1, 6, ti.f64)
m6x1 = ti.types.matrix(6, 1, ti.f64)


@ti.data_oriented
class J2SwiftResidual:
    @ti.func
    def radius(self, p, row):
        base = p + row[3]
        power = base ** row[2]
        R = row[0] + row[1] * (power - row[3] ** row[2])
        dR = row[1] * row[2] * power / base
        return R, dR

    @ti.func
    def trial(self, sn, de, dt, s, el, row):
        sigma = sn + ops.iso_stress(de, el)
        R, _ = self.radius(s[0], row)
        active = 0
        if ops.q_mises(sigma) > R:
            active = 1
        return sigma, active

    @ti.func
    def guess(self, sn, de, dt, s, el, row):
        sigma_tr = sn + ops.iso_stress(de, el)
        hair = ti.f64(1.0e-9) * ops.q_mises(sigma_tr) / (ti.f64(3.0) * el[1])
        return v1(hair)

    @ti.func
    def bounds(self, sn, de, dt, s, el, row):
        sigma_tr = sn + ops.iso_stress(de, el)
        x_max = ops.q_mises(sigma_tr) / (ti.f64(3.0) * el[1])
        return v1(ti.f64(0.0)), v1(x_max * (ti.f64(1.0) + ti.f64(1.0e-6)))

    @ti.func
    def residual(self, x, sn, de, dt, s, el, row):
        sigma_tr = sn + ops.iso_stress(de, el)
        q_tr = ops.q_mises(sigma_tr)
        R, _ = self.radius(s[0] + x[0], row)
        return v1((q_tr - ti.f64(3.0) * el[1] * x[0] - R) / row[0])

    @ti.func
    def jacobian(self, x, sn, de, dt, s, el, row):
        _, dR = self.radius(s[0] + x[0], row)
        return m1x1(-(ti.f64(3.0) * el[1] + dR) / row[0])

    @ti.func
    def finish(self, x, sn, de, dt, s, el, row):
        sigma_tr = sn + ops.iso_stress(de, el)
        q_tr = ops.q_mises(sigma_tr)
        N = ti.f64(1.5) * ops.dev(sigma_tr) / q_tr
        d_eps_p = x[0] * N
        sigma = sigma_tr - ti.f64(2.0) * el[1] * x[0] * N
        s_new = v1(s[0] + x[0])
        radius_new, slope_new = self.radius(s_new[0], row)
        status = 0
        if not (radius_new > ti.f64(0.0) and slope_new >= ti.f64(0.0)):
            status = 2
        return sigma, s_new, x[0], d_eps_p, status

    @ti.func
    def tangent_parts(self, x, sn, de, dt, s, el, row):
        sigma_tr = sn + ops.iso_stress(de, el)
        q_tr = ops.q_mises(sigma_tr)
        N = ti.f64(1.5) * ops.dev(sigma_tr) / q_tr
        two_g = ti.f64(2.0) * el[1]
        r_eps = m1x6(ti.f64(0.0))
        for b in ti.static(range(3)):
            r_eps[0, b] = two_g * N[b] / row[0]
        for b in ti.static(range(3, 6)):
            r_eps[0, b] = ti.f64(2.0) * two_g * N[b] / row[0]
        s_x = m6x1(ti.f64(0.0))
        for a in ti.static(range(6)):
            s_x[a, 0] = -two_g * N[a]
        identity = ti.Matrix.identity(ti.f64, 6)
        dN = (ti.f64(1.5) * identity - ops.dyad(N, N)) @ (two_g * ops.dev_projector()) / q_tr
        s_eps = ops.iso_tangent(el) - two_g * x[0] * dN
        return r_eps, s_x, s_eps
