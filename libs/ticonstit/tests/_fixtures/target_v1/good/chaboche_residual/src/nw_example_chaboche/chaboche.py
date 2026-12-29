# SPDX-License-Identifier: MIT
import taichi as ti

from ticonstit.user_law import ops

N_BACK = 2
v1 = ti.types.vector(1, ti.f64)
v6 = ti.types.vector(6, ti.f64)
v13 = ti.types.vector(13, ti.f64)
m1x1 = ti.types.matrix(1, 1, ti.f64)
m1x6 = ti.types.matrix(1, 6, ti.f64)
m6x1 = ti.types.matrix(6, 1, ti.f64)


@ti.data_oriented
class ChabocheResidual:
    @ti.func
    def radius(self, p, row):
        e = ti.exp(-row[2] * p)
        R = row[0] + row[1] * (ti.f64(1.0) - e)
        dR = row[1] * row[2] * e
        return R, dR

    @ti.func
    def shifted(self, x, sn, de, s, el, row):
        sigma_tr = sn + ops.iso_stress(de, el)
        eta = ops.dev(sigma_tr)
        Y = v6(ti.f64(0.0))
        c_a = ti.f64(0.0)
        c_aa = ti.f64(0.0)
        for i in ti.static(range(N_BACK)):
            a = ti.f64(1.0) / (ti.f64(1.0) + row[4 + 2 * i] * x)
            for k in ti.static(range(6)):
                eta[k] = eta[k] - a * s[1 + 6 * i + k]
                Y[k] = Y[k] + row[4 + 2 * i] * a * a * s[1 + 6 * i + k]
            c_a = c_a + row[3 + 2 * i] * a
            c_aa = c_aa + row[3 + 2 * i] * a * a
        return sigma_tr, eta, c_a, c_aa, Y

    @ti.func
    def x_max(self, sn, de, s, el):
        sigma_tr = sn + ops.iso_stress(de, el)
        q_sum = ops.q_mises(sigma_tr)
        for i in ti.static(range(N_BACK)):
            X = v6(ti.f64(0.0))
            for k in ti.static(range(6)):
                X[k] = s[1 + 6 * i + k]
            q_sum = q_sum + ops.q_mises(X)
        return q_sum / (ti.f64(3.0) * el[1])

    @ti.func
    def trial(self, sn, de, dt, s, el, row):
        sigma, eta, _c_a, _c_aa, _Y = self.shifted(ti.f64(0.0), sn, de, s, el, row)
        R, _dR = self.radius(s[0], row)
        active = 0
        # On the surface within the tolerance of the solve the step is elastic.
        if ops.q_mises(eta) - R > ti.f64(1.0e-12) * ti.max(ops.q_mises(eta), R):
            active = 1
        return sigma, active

    @ti.func
    def guess(self, sn, de, dt, s, el, row):
        return v1(ti.f64(1.0e-9) * self.x_max(sn, de, s, el))

    @ti.func
    def bounds(self, sn, de, dt, s, el, row):
        upper = self.x_max(sn, de, s, el) * (ti.f64(1.0) + ti.f64(1.0e-6))
        return v1(ti.f64(0.0)), v1(upper)

    @ti.func
    def residual(self, x, sn, de, dt, s, el, row):
        _sigma, eta, c_a, _c_aa, _Y = self.shifted(x[0], sn, de, s, el, row)
        R, _dR = self.radius(s[0] + x[0], row)
        f = ops.q_mises(eta) - ti.f64(3.0) * el[1] * x[0] - x[0] * c_a - R
        return v1(f / row[0])

    @ti.func
    def jacobian(self, x, sn, de, dt, s, el, row):
        _sigma, eta, _c_a, c_aa, Y = self.shifted(x[0], sn, de, s, el, row)
        _R, dR = self.radius(s[0] + x[0], row)
        N = ti.f64(1.5) * eta / ops.q_mises(eta)
        slope = ops.ddot(N, Y) - ti.f64(3.0) * el[1] - c_aa - dR
        return m1x1(slope / row[0])

    @ti.func
    def finish(self, x, sn, de, dt, s, el, row):
        sigma_tr, eta, _c_a, _c_aa, _Y = self.shifted(x[0], sn, de, s, el, row)
        N = ti.f64(1.5) * eta / ops.q_mises(eta)
        sigma = sigma_tr - ti.f64(2.0) * el[1] * x[0] * N
        s_new = v13(ti.f64(0.0))
        s_new[0] = s[0] + x[0]
        for i in ti.static(range(N_BACK)):
            a = ti.f64(1.0) / (ti.f64(1.0) + row[4 + 2 * i] * x[0])
            for k in ti.static(range(6)):
                step = ti.f64(2.0) / ti.f64(3.0) * row[3 + 2 * i] * x[0] * N[k]
                s_new[1 + 6 * i + k] = a * (s[1 + 6 * i + k] + step)
        return sigma, s_new, x[0], x[0] * N, 0

    @ti.func
    def tangent_parts(self, x, sn, de, dt, s, el, row):
        _sigma, eta, _c_a, _c_aa, Y = self.shifted(x[0], sn, de, s, el, row)
        q = ops.q_mises(eta)
        N = ti.f64(1.5) * eta / q
        two_g = ti.f64(2.0) * el[1]
        r_eps = m1x6(ti.f64(0.0))
        for b in ti.static(range(3)):
            r_eps[0, b] = two_g * N[b] / row[0]
        for b in ti.static(range(3, 6)):
            r_eps[0, b] = ti.f64(2.0) * two_g * N[b] / row[0]
        dN_dx = (ti.f64(1.5) * Y - N * ops.ddot(N, Y)) / q
        s_x = m6x1(ti.f64(0.0))
        for a in ti.static(range(6)):
            s_x[a, 0] = -two_g * (N[a] + x[0] * dN_dx[a])
        # d sigma / d de = C_el - 2 G x dN, dN = 2 G (3/2 P - N (M N)^T) / q.
        P = ops.dev_projector()
        MN = v6(N[0], N[1], N[2], ti.f64(2.0) * N[3], ti.f64(2.0) * N[4], ti.f64(2.0) * N[5])
        s_eps = ops.iso_tangent(el)
        factor = two_g * two_g * x[0] / q
        for a in ti.static(range(6)):
            for b in ti.static(range(6)):
                s_eps[a, b] = s_eps[a, b] - factor * (ti.f64(1.5) * P[a, b] - N[a] * MN[b])
        return r_eps, s_x, s_eps
