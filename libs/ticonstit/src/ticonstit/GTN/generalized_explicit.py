"""Locally implicit generalized GTN update for an explicit global solver.

``GeneralizedGTNExplicit`` keeps the exact local Newton Jacobian but evaluates
final states and rejected line-search candidates with the gradient-only
residual. No material tangent is computed (``Cep`` is zero).
"""

import taichi as ti

from ticonstit.GTN.generalized_stress_return import _ROW_INDEX, GeneralizedGTNReturn


@ti.data_oriented
class GeneralizedGTNExplicit(GeneralizedGTNReturn):
    """Tangent-free :class:`GeneralizedGTNReturn`; same constructor, state and failure codes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.explicit_global = True

    @ti.func
    def _eval_residual(
        self,
        z,
        sigma_trial,
        alpha0,
        f0,
        chi0,
        dt_k,
        isnuc,
        active,
        temperature,
        yield_scale,
        crit_params,
        row,
    ):
        """The nine residuals and commit data, with no criterion Hessian or J."""
        zero = self._c(0.0)
        one = self._c(1.0)
        sigma = ti.Vector([z[i] for i in range(6)])
        lam, da, f = z[6], z[7], z[8]
        alpha = alpha0 + da
        R_h, H_h, Q_h, R_a, H_r, _Q_T = self._hardening_components_p(
            alpha, da / dt_k, temperature, yield_scale, crit_params
        )
        S = (R_h * H_h) * Q_h
        S_alpha = (R_a * H_h) * Q_h
        S_r = (R_h * H_r) * Q_h
        q = zero
        n = ti.Vector.zero(self.float_ti, 6)
        _q_a = zero
        params = self._criterion_params(crit_params)
        if ti.static(self.piecewise):
            q, n, _q_a = self.criterion.value_grad_frozen_segment(sigma, alpha, active, params)
        else:
            q, n, _q_a = self.criterion.value_grad(sigma, alpha, params)
        p = self.potential.pressure(sigma)
        q1, q2 = row[_ROW_INDEX["q1"]], row[_ROW_INDEX["q2"]]
        fc, xk = row[_ROW_INDEX["fc"]], row[_ROW_INDEX["xk"]]
        N, apex, admissible = self.potential.flow_direction_terms_p(q, n, p, S, f, q1, q2, fc, xk)
        phi = self.potential.phi_p(q, p, S, f, q1, q2, fc, xk)
        psi = self._gv(sigma).dot(N)
        tau = N[0] + N[1] + N[2]
        k_w = self._shear_weight(row)
        omega, Z = zero, zero
        shear_cut = 0
        if ti.static(self.shear_damage):
            delta = ti.Vector([one, one, one, zero, zero, zero])
            s_dev = sigma - p * delta
            qvm = ti.sqrt(ti.max(self._c(1.5) * s_dev.dot(self._gv(s_dev)), zero))
            if k_w > zero:
                if qvm > self._c(32.0 * self.eps) * S:
                    s0, s1, s2 = s_dev[0], s_dev[1], s_dev[2]
                    s3, s4, s5 = s_dev[3], s_dev[4], s_dev[5]
                    j3 = (
                        s0 * (s1 * s2 - s5 * s5)
                        - s3 * (s3 * s2 - s5 * s4)
                        + s4 * (s3 * s5 - s1 * s4)
                    )
                    xi = self._c(13.5) * j3 / (qvm * qvm * qvm)
                    omega = (one - xi * xi) / qvm
                    Z = self._gv(s_dev).dot(N)
                else:
                    shear_cut = 1
        a_val, _a_der = self._strain_nucleation(alpha, row)
        b_val, _b_der = self._stress_nucleation(S + p, row)
        b_val *= ti.cast(isnuc, self.float_ti)
        d_load = S + p - chi0
        growth = (one - f) * lam * tau
        strain = a_val * da
        stress = b_val * ti.max(d_load, zero)
        shear = k_w * f * lam * omega * Z
        R = ti.Vector.zero(self.float_ti, 9)
        R_sig = sigma - sigma_trial + lam * (self.stiffness_p(crit_params) @ N)
        for i in ti.static(range(6)):
            R[i] = R_sig[i]
        R[6] = phi
        R[7] = (one - f) * S * da - lam * psi
        R[8] = f - f0 - growth - strain - stress - shear
        if not (zero < S):
            admissible = 0
        return self.eval_type(
            R=R,
            S=S,
            S_alpha=S_alpha,
            S_r=S_r,
            p=p,
            Phi=phi,
            psi=psi,
            tau=tau,
            growth=growth,
            strain=strain,
            stress=stress,
            shear=shear,
            D=d_load,
            B=b_val,
            admissible=admissible,
            apex=apex,
            shear_cut=shear_cut,
        )


__all__ = ["GeneralizedGTNExplicit"]
