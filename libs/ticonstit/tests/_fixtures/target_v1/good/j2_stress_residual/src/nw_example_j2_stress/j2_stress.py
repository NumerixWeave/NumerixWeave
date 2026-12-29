# SPDX-License-Identifier: MIT
import taichi as ti

from ticonstit.user_law import ops

N_BACK = 2
v6 = ti.types.vector(6, ti.f64)
v7 = ti.types.vector(7, ti.f64)
v13 = ti.types.vector(13, ti.f64)
m7x7 = ti.types.matrix(7, 7, ti.f64)
m7x6 = ti.types.matrix(7, 6, ti.f64)
m6x7 = ti.types.matrix(6, 7, ti.f64)
m6x6 = ti.types.matrix(6, 6, ti.f64)


@ti.data_oriented
class J2StressResidual:
    @ti.func
    def radius(self, p, row):
        e = ti.exp(-row[2] * p)
        R = row[0] + row[1] * (ti.f64(1.0) - e)
        dR = row[1] * row[2] * e
        return R, dR

    @ti.func
    def flow(self, x, s, row):
        sigma = row[0] * v6(x[0], x[1], x[2], x[3], x[4], x[5])
        eta = ops.dev(sigma)
        Y = v6(ti.f64(0.0))
        c_a = ti.f64(0.0)
        c_aa = ti.f64(0.0)
        for i in ti.static(range(N_BACK)):
            a = ti.f64(1.0) / (ti.f64(1.0) + row[4 + 2 * i] * x[6])
            for k in ti.static(range(6)):
                eta[k] = eta[k] - a * s[1 + 6 * i + k]
                Y[k] = Y[k] + row[4 + 2 * i] * a * a * s[1 + 6 * i + k]
            c_a = c_a + row[3 + 2 * i] * a
            c_aa = c_aa + row[3 + 2 * i] * a * a
        q = ops.q_mises(eta)
        N = ti.f64(1.5) * eta / q
        return sigma, N, q, c_a, c_aa, Y

    @ti.func
    def trial(self, sn, de, dt, s, el, row):
        sigma = sn + ops.iso_stress(de, el)
        eta = ops.dev(sigma)
        for i in ti.static(range(N_BACK)):
            for k in ti.static(range(6)):
                eta[k] = eta[k] - s[1 + 6 * i + k]
        R, _dR = self.radius(s[0], row)
        active = 0
        # On the surface within the tolerance of the solve the step is elastic.
        if ops.q_mises(eta) - R > ti.f64(1.0e-12) * ti.max(ops.q_mises(eta), R):
            active = 1
        return sigma, active

    @ti.func
    def dp_max(self, sn, de, s, el):
        sigma_tr = sn + ops.iso_stress(de, el)
        q_sum = ops.q_mises(sigma_tr)
        for i in ti.static(range(N_BACK)):
            X = v6(ti.f64(0.0))
            for k in ti.static(range(6)):
                X[k] = s[1 + 6 * i + k]
            q_sum = q_sum + ops.q_mises(X)
        return q_sum / (ti.f64(3.0) * el[1])

    @ti.func
    def guess(self, sn, de, dt, s, el, row):
        sigma_tr = sn + ops.iso_stress(de, el)
        x = v7(ti.f64(0.0))
        for k in ti.static(range(6)):
            x[k] = sigma_tr[k] / row[0]
        x[6] = ti.f64(1.0e-9) * self.dp_max(sn, de, s, el)
        return x

    @ti.func
    def bounds(self, sn, de, dt, s, el, row):
        lo = v7(ti.f64(-1.0e300))
        hi = v7(ti.f64(1.0e300))
        lo[6] = ti.f64(0.0)
        hi[6] = self.dp_max(sn, de, s, el) * (ti.f64(1.0) + ti.f64(1.0e-6))
        return lo, hi

    @ti.func
    def residual(self, x, sn, de, dt, s, el, row):
        sigma_tr = sn + ops.iso_stress(de, el)
        _sigma, N, q, c_a, _c_aa, _Y = self.flow(x, s, row)
        R, _dR = self.radius(s[0] + x[6], row)
        r = v7(ti.f64(0.0))
        for k in ti.static(range(6)):
            r[k] = x[k] - (sigma_tr[k] - ti.f64(2.0) * el[1] * x[6] * N[k]) / row[0]
        r[6] = (q - x[6] * c_a - R) / row[0]
        return r

    @ti.func
    def jacobian(self, x, sn, de, dt, s, el, row):
        _sigma, N, q, _c_a, c_aa, Y = self.flow(x, s, row)
        _R, dR = self.radius(s[0] + x[6], row)
        two_g = ti.f64(2.0) * el[1]
        # dN/dsigma = (3/2 P - N (M N)^T) / q, P the deviatoric projector.
        P = ops.dev_projector()
        MN = v6(N[0], N[1], N[2], ti.f64(2.0) * N[3], ti.f64(2.0) * N[4], ti.f64(2.0) * N[5])
        dN_dp = (ti.f64(1.5) * Y - N * ops.ddot(N, Y)) / q
        factor = two_g * x[6] / q
        J = m7x7(ti.f64(0.0))
        for k in ti.static(range(6)):
            for j in ti.static(range(6)):
                J[k, j] = factor * (ti.f64(1.5) * P[k, j] - N[k] * MN[j])
            J[k, k] = J[k, k] + ti.f64(1.0)
            J[k, 6] = two_g * (N[k] + x[6] * dN_dp[k]) / row[0]
        for j in ti.static(range(6)):
            J[6, j] = MN[j]
        J[6, 6] = (ops.ddot(N, Y) - c_aa - dR) / row[0]
        return J

    @ti.func
    def finish(self, x, sn, de, dt, s, el, row):
        sigma, N, _q, _c_a, _c_aa, _Y = self.flow(x, s, row)
        s_new = v13(ti.f64(0.0))
        s_new[0] = s[0] + x[6]
        for i in ti.static(range(N_BACK)):
            a = ti.f64(1.0) / (ti.f64(1.0) + row[4 + 2 * i] * x[6])
            for k in ti.static(range(6)):
                step = ti.f64(2.0) / ti.f64(3.0) * row[3 + 2 * i] * x[6] * N[k]
                s_new[1 + 6 * i + k] = a * (s[1 + 6 * i + k] + step)
        return sigma, s_new, x[6], x[6] * N, 0

    @ti.func
    def tangent_parts(self, x, sn, de, dt, s, el, row):
        C_el = ops.iso_tangent(el)
        r_eps = m7x6(ti.f64(0.0))
        s_x = m6x7(ti.f64(0.0))
        for k in ti.static(range(6)):
            for b in ti.static(range(6)):
                r_eps[k, b] = -C_el[k, b] / row[0]
            s_x[k, k] = row[0]
        return r_eps, s_x, m6x6(ti.f64(0.0))
