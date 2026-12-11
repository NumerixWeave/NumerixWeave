"""GTN_Uni with a rate-dependent Johnson-Cook matrix below the reference rate.

GTN_Uni multiplies the matrix flow stress by the carrier's rate factor without a clamp. The
Johnson-Cook factor is ``H = 1 + C ln(1 + edot/edot0)``: 1 at ``edot = 0`` and never below
it, so the matrix flow stress at zero rate is the static ``R(p) Q(T)``. The classical
``1 + C ln(edot/edot0)`` with a 1e-12 floor on the ratio gave ``1 + C ln(1e-12)`` at zero rate:
below 1 for every ``C > 0`` and negative for ``C > 0.036``, so the trial yield check of a
point loaded well below its yield stress saw a negative flow stress.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_oracle import gtn_oracle as o
from _helpers.gtn_uni_material_point import StressModelStub, oracle_elastic_constants, stage

_T = 300.0  # K, equal to T_ref: Q = 1.
_JC = {
    "A": 0.1e9,
    "B": 1.072e9,
    "n": 0.34,
    "C": 0.05,
    "edot0": 1.0,
    "m": 1.0,
    "T_ref": _T,
    "T_melt": 1700.0,
}
_EPS_M0 = 0.01
_F0 = 1e-3
_DT = 1e-6
_FLAGS = ("Implicit", "Rate_Tangent")


def _R(p):
    return _JC["A"] + _JC["B"] * (p + 1e-12) ** _JC["n"]


@pytest.fixture(scope="module")
def env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import GTN_Uni
    from ticonstit.GTN import FStarTvergaard, GursonGrowth, GursonTvergaardNeedleman
    from ticonstit.GTN.nucleation_models import NucleationBundle
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import JohnsonCook

    prm = o.GTNParams()
    E, nu = oracle_elastic_constants(prm)
    elastic = ElasticIsotropic({"E": E, "nu": nu, "rho": 7800.0}, ti_type=ti.f64)
    stub = StressModelStub(elastic, JohnsonCook(_JC, ti_type=ti.f64))
    fstar = FStarTvergaard(prm.q1, prm.fc, prm.ff, ti_type=ti.f64)
    models = {
        flag: GTN_Uni.constitutive_model(
            stub,
            is_eng=2,
            GTN_Update_Flag=flag,
            Use_Is=False,
            do_rate=1,
            ti_type=ti.f64,
            fstar=fstar,
            porous_potential=GursonTvergaardNeedleman(fstar, prm.q1, prm.q2, ti_type=ti.f64),
            nucleation=NucleationBundle.strain_only(0.0, prm.sN, prm.eN, ti_type=ti.f64),
            void_growth=GursonGrowth(ti_type=ti.f64),
            q1=prm.q1,
            q2=prm.q2,
            fc=prm.fc,
            ff=prm.ff,
        )
        for flag in _FLAGS
    }
    inp_stress = ti.Vector.field(6, ti.f64, shape=())
    out = ti.field(ti.f64, shape=(4,))

    def _kernel(model):
        @ti.kernel
        def run(dt: ti.f64):
            D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            inp = model._make_input(D, inp_stress[None], _EPS_M0, _F0, _T, dt)
            res = model.Stress_Update(inp)
            out[0] = ti.cast(res.converged, ti.f64)
            out[1] = res.peeq
            out[2] = res.VM
            out[3] = res.f

        return run

    flow = ti.field(ti.f64, shape=(2,))

    @ti.kernel
    def matrix_flow(edot: ti.f64):
        sb, _dsb = models["Implicit"]._matrix_flow_stress(_EPS_M0, edot, _T, 1.0, 0)
        flow[0] = sb
        flow[1] = models["Implicit"]._matrix_rate_deriv(_EPS_M0, edot, _T, 1.0, 0)

    yield {
        "kernels": {flag: _kernel(m) for flag, m in models.items()},
        "inp_stress": inp_stress,
        "out": out,
        "matrix_flow": matrix_flow,
        "flow": flow,
    }
    gc.collect()
    ti.reset()


def _step(env, flag, q_tr, dt=_DT):
    env["inp_stress"][None] = ti.Vector(stage(q_tr, 0.0).tolist())
    env["kernels"][flag](dt)
    return env["out"].to_numpy()


@pytest.mark.parametrize("edot", [0.0, 1e-3, 1.0, 1e4])
def test_matrix_flow_stress_is_static_yield_times_smooth_factor(env, edot):
    env["matrix_flow"](edot)
    sb, dsb = env["flow"].to_numpy()
    x = edot / _JC["edot0"]
    R = _R(_EPS_M0)
    assert sb == pytest.approx(R * (1.0 + _JC["C"] * np.log1p(x)), rel=1e-13)
    assert dsb == pytest.approx(R * _JC["C"] / (_JC["edot0"] * (1.0 + x)), rel=1e-13)


@pytest.mark.parametrize("flag", _FLAGS)
def test_point_below_yield_stays_elastic(env, flag):
    q_tr = 0.5 * _R(_EPS_M0)
    converged, peeq, vm, f = _step(env, flag, q_tr)
    assert converged == 1.0
    assert peeq == _EPS_M0
    assert f == _F0
    assert vm == pytest.approx(q_tr, rel=1e-12)


@pytest.mark.parametrize(
    ("flag", "dt"),
    [("Rate_Tangent", 1e-6), ("Rate_Tangent", 1.0), ("Implicit", 1e-4), ("Implicit", 1e-6)],
)
def test_point_above_yield_returns_above_static_yield(env, flag, dt):
    """A 5 % overstress flows, and the porous return keeps ``q`` between the static matrix
    yield reduced by the porosity and the trial stress."""
    q_tr = 1.05 * _R(_EPS_M0)
    converged, peeq, vm, _f = _step(env, flag, q_tr, dt)
    assert converged == 1.0
    assert peeq > _EPS_M0
    assert 0.9 * _R(_EPS_M0) < vm < q_tr
