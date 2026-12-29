"""GTN cosh porous-potential hook (``GursonTvergaardNeedleman``) with an injected f* sub-hook.

``Phi = (q/sigbar)^2 + 2 q1 f* cosh(arg) - (1 + q1^2 f*^2)``, ``arg = 3 q2 p / (2 sigbar)``,
with ``q`` von Mises, ``p = sigma_kk/3``, ``sigbar`` the matrix flow stress and
``f*`` from ``fstar.value(f)``; ``dPhi/df`` is taken w.r.t. the TRUE porosity ``f``.
"""

import math

import numpy as np
import taichi as ti

# |arg| clamp before exp so high triaxiality cannot overflow; inactive in the
# physical range and must match the oracle constant.
_COSH_ARG_MAX: float = 200.0
# The clamp is also at most this share of the logarithm of the largest number of the precision.
# Below one half, so that the product of two cosh terms (the residual norm and the determinant of
# the return, the denominator of the rate tangent) is finite too and not only cosh itself.
_COSH_ARG_LOG_SHARE: float = 0.45


def cosh_argument_limit(ti_type) -> float:
    """Clamp of the cosh argument for ``ti_type``: 200 in f64, 39.9 in f32."""
    largest = float(np.finfo(np.float32 if ti_type == ti.f32 else np.float64).max)
    return min(_COSH_ARG_MAX, _COSH_ARG_LOG_SHARE * math.log(largest))


@ti.data_oriented
class GursonTvergaardNeedleman:
    """GTN cosh porous-potential hook.

    Args:
        fstar: effective-porosity hook exposing ``@ti.func value(f)`` / ``deriv(f)``
            (and ``value_p`` / ``deriv_p`` for the palette path).
        ti_type: must match the dtype of ``fstar`` and of the call-site values.
    """

    def __init__(self, fstar, q1: float, q2: float, ti_type=ti.f64):
        self.float_ti = ti_type
        self.fstar = fstar
        self.q1 = float(q1)
        self.q2 = float(q2)
        self.cosh_arg_max = cosh_argument_limit(ti_type)

    @ti.func
    def _cosh_arg(self, p, sigbar):
        """Cosh argument ``3 q2 p / (2 sigbar)`` clamped to ``[-cosh_arg_max, cosh_arg_max]``."""
        q2 = ti.cast(self.q2, self.float_ti)
        c3 = ti.cast(3.0, self.float_ti)
        c2 = ti.cast(2.0, self.float_ti)
        bound = ti.cast(self.cosh_arg_max, self.float_ti)
        arg = c3 * q2 * p / (c2 * sigbar)
        return ti.max(-bound, ti.min(bound, arg))

    @ti.func
    def _cosh_arg_p(self, p, sigbar, q2):
        """Palette-parameterised clamped cosh argument (per-element ``q2``)."""
        c3 = ti.cast(3.0, self.float_ti)
        c2 = ti.cast(2.0, self.float_ti)
        bound = ti.cast(self.cosh_arg_max, self.float_ti)
        arg = c3 * q2 * p / (c2 * sigbar)
        return ti.max(-bound, ti.min(bound, arg))

    @ti.func
    def Phi(self, q, p, sigbar, f):
        """Yield potential ``Phi(q, p, sigbar, f)`` at true porosity ``f``."""
        fst = self.fstar.value(f)
        q1 = ti.cast(self.q1, self.float_ti)
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)

        arg = self._cosh_arg(p, sigbar)
        # cosh from ti.exp; arg is already clamped so exp(arg) is finite.
        e_pos = ti.exp(arg)
        e_neg = ti.exp(-arg)
        cosh_arg = (e_pos + e_neg) / two
        q_over_sb = q / sigbar
        return q_over_sb * q_over_sb + two * q1 * fst * cosh_arg - (one + q1 * q1 * fst * fst)

    @ti.func
    def dPhi(self, q, p, sigbar, f):
        """``(dPhi/dq, dPhi/dp, dPhi/dsigbar, dPhi/df)``; ``dPhi/df`` chains through ``fstar.deriv``.

        Uses the same clamped ``arg`` as :meth:`Phi` with the raw (unclamped)
        chain-rule factors ``d arg/dp``, ``d arg/dsigbar``, matching the oracle.
        """
        fst = self.fstar.value(f)
        dfst_df = self.fstar.deriv(f)
        q1 = ti.cast(self.q1, self.float_ti)
        q2 = ti.cast(self.q2, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        c3 = ti.cast(3.0, self.float_ti)

        arg = self._cosh_arg(p, sigbar)
        # cosh/sinh from ti.exp; arg is already clamped so exp(arg) is finite.
        e_pos = ti.exp(arg)
        e_neg = ti.exp(-arg)
        cosh_arg = (e_pos + e_neg) / two
        sinh_arg = (e_pos - e_neg) / two

        sb2 = sigbar * sigbar
        sb3 = sb2 * sigbar

        dPhi_dq = two * q / sb2

        darg_dp = c3 * q2 / (two * sigbar)
        darg_dsigbar = -c3 * q2 * p / (two * sb2)

        dPhi_dp = two * q1 * fst * sinh_arg * darg_dp

        dPhi_dsigbar = -two * q * q / sb3 + two * q1 * fst * sinh_arg * darg_dsigbar

        dPhi_dfstar = two * q1 * cosh_arg - two * q1 * q1 * fst
        dPhi_df = dPhi_dfstar * dfst_df

        return dPhi_dq, dPhi_dp, dPhi_dsigbar, dPhi_df

    # Palette variants: per-element (q1, q2, fc, xk) gathered by the caller.
    @ti.func
    def Phi_p(self, q, p, sigbar, f, q1, q2, fc, xk):  # type: ignore[override]
        """Palette ``Phi(q, p, sigbar, f)`` with per-element (q1, q2, fc, xk)."""
        fst = self.fstar.value_p(f, fc, xk)
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)

        arg = self._cosh_arg_p(p, sigbar, q2)
        e_pos = ti.exp(arg)
        e_neg = ti.exp(-arg)
        cosh_arg = (e_pos + e_neg) / two
        q_over_sb = q / sigbar
        return q_over_sb * q_over_sb + two * q1 * fst * cosh_arg - (one + q1 * q1 * fst * fst)

    @ti.func
    def dPhi_p(self, q, p, sigbar, f, q1, q2, fc, xk):  # type: ignore[override]
        """Palette partials of ``Phi`` with per-element (q1, q2, fc, xk)."""
        fst = self.fstar.value_p(f, fc, xk)
        dfst_df = self.fstar.deriv_p(f, fc, xk)
        two = ti.cast(2.0, self.float_ti)
        c3 = ti.cast(3.0, self.float_ti)

        arg = self._cosh_arg_p(p, sigbar, q2)
        e_pos = ti.exp(arg)
        e_neg = ti.exp(-arg)
        cosh_arg = (e_pos + e_neg) / two
        sinh_arg = (e_pos - e_neg) / two

        sb2 = sigbar * sigbar
        sb3 = sb2 * sigbar

        dPhi_dq = two * q / sb2

        darg_dp = c3 * q2 / (two * sigbar)
        darg_dsigbar = -c3 * q2 * p / (two * sb2)

        dPhi_dp = two * q1 * fst * sinh_arg * darg_dp
        dPhi_dsigbar = -two * q * q / sb3 + two * q1 * fst * sinh_arg * darg_dsigbar

        dPhi_dfstar = two * q1 * cosh_arg - two * q1 * q1 * fst
        dPhi_df = dPhi_dfstar * dfst_df

        return dPhi_dq, dPhi_dp, dPhi_dsigbar, dPhi_df
