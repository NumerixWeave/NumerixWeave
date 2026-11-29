"""Single-material-point ``GTN_Uni`` building blocks shared by the unit and integration GTN tests.

Matrix hardening stubs matching the GTN oracle's ``matrix_flow_stress``, a minimal stress-model
stand-in, Voigt helpers (tensorial storage, metric ``G = diag(1,1,1,2,2,2)``) and a factory that
wires the Tvergaard / Gurson / Chu-Needleman hooks into ``GTN_Uni.constitutive_model``.
Call the builders after ``ti.init``.
"""

from __future__ import annotations

import numpy as np
import taichi as ti

IV = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
# Tensorial-Voigt metric (engineering shear): G·Cep is symmetric for a symmetric tangent.
G = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
G_METRIC = G


def sym_metric(M):
    """Metric-symmetric part of a 6x6 operator: G^-1 sym(G M)."""
    GK = G @ M
    return np.linalg.solve(G, 0.5 * (GK + GK.T))


def metric_asymmetry(cep):
    """``‖G·Cep − (G·Cep)ᵀ‖_F / ‖G·Cep‖_F`` — zero iff ``cep`` is metric-symmetric."""
    gk = G @ cep
    return float(np.linalg.norm(gk - gk.T) / max(np.linalg.norm(gk), 1e-30))


def stage(q_tr, p_tr):
    """Voigt-6 stress with von Mises ``q_tr`` and mean stress ``p_tr``."""
    s11 = q_tr / 1.5
    return np.array([s11, -0.5 * s11, -0.5 * s11, 0.0, 0.0, 0.0]) + p_tr * IV


def trial_stress(p_tr, q_tr):
    """``stage`` with the (mean stress, von Mises) argument order."""
    return stage(q_tr, p_tr)


def oracle_elastic_constants(prm):
    """(E, nu) reproducing the oracle's bulk and shear moduli."""
    E = 9.0 * prm.K * prm.mu / (3.0 * prm.K + prm.mu)
    nu = (3.0 * prm.K - 2.0 * prm.mu) / (2.0 * (3.0 * prm.K + prm.mu))
    return E, nu


def oracle_elastic(prm, rho=7800.0):
    """Isotropic elasticity with the oracle's bulk and shear moduli."""
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    E, nu = oracle_elastic_constants(prm)
    return ElasticIsotropic({"E": E, "nu": nu, "rho": rho}, ti_type=ti.f64)


@ti.data_oriented
class LinearHardening:
    """``sigbar = R·rate``: ``R = sig_y0 + H·peeq``, ``rate = 1 + rate_coeff·edot``, thermal = 1."""

    def __init__(self, sig_y0, H, rate_coeff=0.0, ti_type=ti.f64):
        self.float_ti = ti_type
        self.sig_y0 = float(sig_y0)
        self.H = float(H)
        self.rate_coeff = float(rate_coeff)

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale=1.0):
        sy0 = ti.cast(self.sig_y0, self.float_ti)
        h = ti.cast(self.H, self.float_ti)
        a = ti.cast(self.rate_coeff, self.float_ti)
        one = ti.cast(1.0, self.float_ti)
        zero = ti.cast(0.0, self.float_ti)
        return yield_scale * (sy0 + h * peeq), one + a * edot, one, yield_scale * h, a, zero


@ti.data_oriented
class RateLinearHardening:
    """Rate-dependent matrix law sigbar = R(peeq) H(edot), H = (1 + edot/e0)^m."""

    def __init__(self, sig_y0, H, m=0.02, edot0=1.0, ti_type=ti.f64):
        self.float_ti = ti_type
        self.sig_y0 = float(sig_y0)
        self.H = float(H)
        self.m = float(m)
        self.edot0 = float(edot0)

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale=1.0):
        sy0 = ti.cast(self.sig_y0, self.float_ti)
        h = ti.cast(self.H, self.float_ti)
        m = ti.cast(self.m, self.float_ti)
        e0 = ti.cast(self.edot0, self.float_ti)
        one = ti.cast(1.0, self.float_ti)
        zero = ti.cast(0.0, self.float_ti)
        edp = ti.max(edot, zero)
        rate = (one + edp / e0) ** m
        drate = m * (one + edp / e0) ** (m - one) / e0
        return yield_scale * (sy0 + h * peeq), rate, one, yield_scale * h, drate, zero


class StressModelStub:
    """The stress-model surface ``GTN_Uni`` reads: elastic law + matrix hardening."""

    def __init__(self, elastic, plastic, pf_model=None, thermal=None):
        self.elastic = elastic
        self.plastic = plastic
        self.eval_components = plastic.eval_components
        self.PF_model = pf_model
        self.EOS = None
        self.thermal = thermal


def build_gtn_uni(
    elastic,
    law,
    nucleation,
    *,
    q1,
    q2,
    fc,
    ff,
    flag="Rate_Tangent",
    thermal=None,
    do_rate=0,
    **extra,
):
    """``GTN_Uni.constitutive_model`` with Tvergaard f*, GTN potential and Gurson growth."""
    from ticonstit import GTN_Uni
    from ticonstit.GTN import FStarTvergaard, GursonGrowth, GursonTvergaardNeedleman

    fstar = FStarTvergaard(q1, fc, ff, ti_type=ti.f64)
    return GTN_Uni.constitutive_model(
        StressModelStub(elastic, law, thermal=thermal),
        is_eng=2,
        GTN_Update_Flag=flag,
        Use_Is=False,
        do_rate=do_rate,
        ti_type=ti.f64,
        fstar=fstar,
        nucleation=nucleation,
        porous_potential=GursonTvergaardNeedleman(fstar, q1, q2, ti_type=ti.f64),
        void_growth=GursonGrowth(ti_type=ti.f64),
        q1=q1,
        q2=q2,
        fc=fc,
        ff=ff,
        **extra,
    )
