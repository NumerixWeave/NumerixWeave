"""Exact material-frame consistent tangent for the generalized GTN return.

``GeneralizedGTNTangentReturn`` composes sensitivities from each committed
piece's converged factors; it never replays a return. Voigt order is
(xx, yy, zz, xy, xz, yz); orientation belongs to the consumer.
"""

import taichi as ti

from .generalized_stress_return import (
    STATUS_ELASTIC,
    STATUS_PLASTIC,
    GeneralizedGTNReturn,
    lu9_factor,
    lu9_solve,
)


@ti.data_oriented
class GeneralizedGTNTangentReturn(GeneralizedGTNReturn):
    """Stress return plus exact implicit tangent ``Cep`` (zero when ``tangent_ok == 0``).

    A singular required factor rejects the whole update; other semismooth flags
    keep the converged update and defer to :meth:`material_tangent`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.want_tangent = True

    @ti.func
    def compose_piece_tangent(
        self,
        pc,
        history,
        beta,
        delta_eps,
        dt,
        landing,
        alpha0,
        temperature,
        yield_scale,
        crit_params,
    ):
        """Advance the sensitivity rows [sigma(6), alpha, f, chi, consumed fraction].

        Columns differentiate the whole-step strain increment; fractions are
        relative to ``beta``, which is fixed per localization probe. ``crit_params``
        supplies the elastic matrix (see :meth:`stiffness_p`).
        """
        zero = self._c(0.0)
        C = self.stiffness_p(crit_params)
        Cdeps = C @ (beta * delta_eps)
        out = ti.Matrix.zero(self.float_ti, 10, 6)
        valid = 1
        if pc.elastic == 1:
            slope = pc.S_alpha  # selected static-strength slope from the trial gate
            for j in ti.static(range(6)):
                for i in ti.static(range(6)):
                    out[i, j] = history[i, j] + pc.fraction * beta * C[i, j]
                    out[i, j] -= Cdeps[i] * history[9, j]
                out[6, j] = history[6, j]
                out[7, j] = history[7, j]
                out[8, j] = slope * out[6, j]
                for i in ti.static(range(3)):
                    out[8, j] += out[i, j] / self._c(3.0)
        else:
            # Explicit time/fraction derivative, with Delta_alpha held fixed.
            S_w = -pc.S_r * pc.z[7] / (pc.dt * pc.dt) * (beta * dt)
            R_w = pc.dR_dS * S_w
            for i in ti.static(range(6)):
                R_w[i] -= Cdeps[i]
            lu = pc.lu
            perm = pc.perm
            rs = pc.row_scale
            cs = pc.col_scale
            valid = pc.lu_ok
            if landing == 1:
                Jhat = pc.J
                for i in ti.static(range(9)):
                    Jhat[i, 7] = R_w[i]
                lu, perm, rs, cs, valid_hat, _pivot = lu9_factor(
                    Jhat, self._c(16.0 * self.eps), self.native_lu9
                )
                valid = valid and valid_hat
            if valid == 1:
                # One runtime loop over the six strain columns keeps a single inlined
                # lu9_solve. Columns move in and out of the local matrices with static
                # indices only: dynamic indexing of a local matrix hits a Taichi CFG
                # hazard, see lesson L126.
                ti.loop_config(serialize=True)
                for j in range(6):
                    h = ti.Vector.zero(self.float_ti, 10)
                    c = ti.Vector.zero(self.float_ti, 6)
                    for jj in ti.static(range(6)):
                        if j == jj:
                            for i in ti.static(range(10)):
                                h[i] = history[i, jj]
                            for i in ti.static(range(6)):
                                c[i] = C[i, jj]
                    rhs = -pc.dR_dalpha0 * h[6] + R_w * h[9]
                    for i in ti.static(range(6)):
                        rhs[i] += h[i] + pc.fraction * beta * c[i]
                    rhs[8] += h[7] - pc.dR_dchi0 * h[8]
                    if landing == 1:
                        for i in ti.static(range(9)):
                            rhs[i] += pc.J[i, 7] * h[6]
                    dz = lu9_solve(lu, perm, rs, cs, rhs, self.native_lu9)
                    da = dz[7]
                    dw = zero
                    if landing == 1:
                        da = -h[6]
                        dw = dz[7]
                    col = ti.Vector.zero(self.float_ti, 10)
                    for i in ti.static(range(6)):
                        col[i] = dz[i]
                    col[6] = h[6] + da
                    col[7] = dz[8]
                    # A landing pins alpha exactly at a fixed coefficient knot.
                    if landing == 1:
                        col[6] = zero
                    col[9] = dw
                    col[8] = pc.S_alpha * col[6]
                    col[8] += (pc.S_r / pc.dt) * (da - (pc.z[7] / pc.fraction) * (dw - h[9]))
                    for i in ti.static(range(3)):
                        col[8] += dz[i] / self._c(3.0)
                    for jj in ti.static(range(6)):
                        if j == jj:
                            for i in ti.static(range(10)):
                                out[i, jj] = col[i]
        for i, j in ti.static(ti.ndrange(10, 6)):
            valid = valid and self._finite(out[i, j])
        return out, valid

    @ti.func
    def material_tangent(self, result, crit_params):
        """Consumer tangent: ``Cep``, elastic stiffness if ``tangent_ok == 0``, zero on failure.

        The caller must keep ``result.tangent_ok`` per material point; ``crit_params`` is
        the parameter argument of the return (the payload in payload mode).
        """
        tangent = ti.Matrix.zero(self.float_ti, 6, 6)
        if result.converged == 1 and (
            result.status == STATUS_ELASTIC or result.status == STATUS_PLASTIC
        ):
            tangent = result.Cep
            if result.tangent_ok == 0:
                tangent = self.stiffness_p(crit_params)
        return tangent


__all__ = ["GeneralizedGTNTangentReturn"]
