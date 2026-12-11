"""Rate laws are smooth below their reference rate, and the EVP_Uni returns converge there.

With ``x = edot/edot0`` the logarithmic law uses ``H = 1 + C ln(1 + x)`` and the power laws
``H = (1 + x)^m``: ``H(0) = 1``, ``H >= 1``, smooth for ``x >= 0``. The classical
``1 + C ln x`` or ``x^m`` floored at 1 by ``EVP_Uni._rate_factor`` has a kink at
``dlambda = edot0 dt``. At a point that has already flowed, the radial return's first Newton
step from a zero increment took the slope left of the kink, landed hundreds of times past the
root, where the rate term raises the flow stress by 10-20 %, and six line-search halvings could
not come back: the return reported the trial overstress as unconverged at every explicit time
step up to about 1e-6 s. The cut-plane return, plain Newton without a line search, failed the
same way up to 1e-5 s.

Checked here, for every rate law with a reference rate: ``H`` and ``dH/dedot`` against their
closed forms; the flow-stress slope of the return map against a finite difference; and both
EVP_Uni returns over an overstress sweep at points that already flowed and explicit time steps,
in f64 and f32, with the default six halvings: every point converges and the returned stress
does not fall as the overstress grows.
"""

import gc
import math

import numpy as np
import pytest
import taichi as ti

_ELASTIC = {"E": 183.04e9, "nu": 0.28, "rho": 7900.0}
_THERMAL = {
    "thermal_expansion": 0.0,
    "specific_heat": 400.0,
    "QT_factor": 0.9,
    "conductivity": 400.0,
}
_MU = _ELASTIC["E"] / (2.0 * (1.0 + _ELASTIC["nu"]))
_T = 300.0  # K, the reference temperature of every card: Q = 1.

# (registry or PlasticityModels name, parameters, rate kind, rate coefficient C or m, edot0)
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
LAWS = {
    "JohnsonCook": ("JohnsonCook", _JC, "log", 0.05, 1.0),
    "JohnsonCookGenerated": (
        "JohnsonCookGenerated",
        {
            "A": _JC["A"],
            "B": _JC["B"],
            "n_JC": _JC["n"],
            "C_JC": _JC["C"],
            "m_JC": _JC["m"],
            "T_ref": _JC["T_ref"],
            "T_melt": _JC["T_melt"],
            "edot_ref": _JC["edot0"],
        },
        "log",
        0.05,
        1.0,
    ),
    "PowerLawModel": (
        "PowerLawModel",
        {"sigma0": 350e6, "eps0": 1e-3, "n": 0.3, "edot0": 1.0, "m": 0.05, "k": 0.0, "T_melt": 0.0},
        "pow",
        0.05,
        1.0,
    ),
    "VoceHardeningModel": (
        "VoceHardeningModel",
        {
            "sigma0": 350e6,
            "Q_inf": 200e6,
            "b": 16.9,
            "edot0": 1.0,
            "m": 0.05,
            "alpha": 0.0,
            "T_ref": _T,
        },
        "pow",
        0.05,
        1.0,
    ),
    "SwiftVoce": (
        "SwiftVoce",
        {"sigma0": 300e6, "Q_inf": 150e6, "b": 12.0, "K": 400e6, "n": 0.4, "edot0": 1.0, "m": 0.05},
        "pow",
        0.05,
        1.0,
    ),
}
_X = (0.0, 1e-3, 1.0, 10.0, 1e4)
_PEEQ = (1e-4, 1e-2, 0.3)
_DT = (5e-9, 1.26e-8, 1e-7, 1e-6)
_UPDATES = ("Closest_Point_Projection", "Cut_Plane_Visco")


def _closed_form(kind, coeff, edot0, x):
    if kind == "log":
        return 1.0 + coeff * math.log1p(x), coeff / (edot0 * (1.0 + x))
    return (1.0 + x) ** coeff, coeff * (1.0 + x) ** (coeff - 1.0) / edot0


@pytest.fixture(scope="module", params=["f64", "f32"])
def precision(request):
    ti_type = ti.f64 if request.param == "f64" else ti.f32
    gc.collect()
    ti.init(default_fp=ti_type, arch=ti.cpu)
    yield ti_type
    gc.collect()
    ti.reset()


def _plastic_cls(name):
    from ticonstit import registry
    from ticonstit.Stress_models import PlasticityModels

    if hasattr(PlasticityModels, name):
        return getattr(PlasticityModels, name)
    return registry.get("plasticity", name).cls


def _model(law, ti_type, update="Closest_Point_Projection"):
    from ticonstit.EVP_Uni import constitutive_model
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.SM_factory import StressModel
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    name, params, *_ = LAWS[law]
    cls = _plastic_cls(name)
    material = {
        "id": law,
        "type": cls.__name__,
        "Elastic": _ELASTIC,
        "Thermal": _THERMAL,
        "Plastic": params,
    }
    sm = StressModel(material, ElasticIsotropic, ThermalIsotropic, cls, ti_type=ti_type)
    return constitutive_model(sm, ti_type=ti_type, Stress_Update_Flag=update)


@pytest.mark.parametrize("law", list(LAWS))
def test_rate_factor_and_slope_match_closed_form(precision, law):
    if precision != ti.f64:
        pytest.skip("closed forms are checked in f64")
    _name, _params, kind, coeff, edot0 = LAWS[law]
    model = _model(law, precision)
    n = len(_X)
    edot = ti.field(ti.f64, shape=n)
    out = ti.field(ti.f64, shape=(n, 2))

    @ti.kernel
    def run():
        for i in range(n):
            _R, rate, _Q, _dR, drate, _dQ = model.StressModel.eval_components(
                0.01, edot[i], _T, 1.0
            )
            out[i, 0] = rate
            out[i, 1] = drate

    edot.from_numpy(np.array(_X) * edot0)
    run()
    got = out.to_numpy()
    for i, x in enumerate(_X):
        H, dH = _closed_form(kind, coeff, edot0, x)
        assert got[i, 0] == pytest.approx(H, rel=1e-14, abs=0.0), (x, got[i, 0], H)
        assert got[i, 1] == pytest.approx(dH, rel=1e-14, abs=0.0), (x, got[i, 1], dH)
        assert got[i, 0] >= 1.0


@pytest.mark.parametrize("law", list(LAWS))
def test_flow_stress_slope_matches_finite_difference(precision, law):
    """The return map's slope in ``dlambda`` (rate term included) is the derivative of its
    flow stress, at ``x = 0`` (one-sided) and above."""
    if precision != ti.f64:
        pytest.skip("finite differences are checked in f64")
    *_, edot0 = LAWS[law]
    model = _model(law, precision)
    dt = 1e-6
    peeq = 0.01
    n = len(_X)
    dl = ti.field(ti.f64, shape=n)
    h = ti.field(ti.f64, shape=n)
    out = ti.field(ti.f64, shape=(n, 3))

    @ti.kernel
    def run():
        for i in range(n):
            lo = ti.max(dl[i] - h[i], 0.0)
            hi = dl[i] + h[i]
            _f, slope = model._flow_stress_and_slope(peeq, dl[i], _T, dt, 1.0)
            f_hi, _s1 = model._flow_stress_and_slope(peeq, hi, _T, dt, 1.0)
            f_lo, _s2 = model._flow_stress_and_slope(peeq, lo, _T, dt, 1.0)
            out[i, 0] = slope
            out[i, 1] = (f_hi - f_lo) / (hi - lo)
            out[i, 2] = hi - lo

    dls = np.array(_X) * edot0 * dt
    dl.from_numpy(dls)
    h.from_numpy(np.maximum(dls, edot0 * dt) * 1e-6)
    run()
    got = out.to_numpy()
    for i, x in enumerate(_X):
        assert got[i, 0] == pytest.approx(got[i, 1], rel=2e-6), (x, got[i])


@pytest.mark.parametrize("update", _UPDATES)
@pytest.mark.parametrize("law", list(LAWS))
def test_flowed_point_converges_at_explicit_time_steps(precision, law, update):
    model = _model(law, precision, update)
    np_type = np.float64 if precision == ti.f64 else np.float32
    over = np.logspace(-6, 0, 601)
    n = len(over)
    a = ti.field(precision, shape=n)
    out = ti.field(precision, shape=(n, 2))
    flow0 = ti.field(precision, shape=())

    @ti.kernel
    def threshold(peeq: precision, step: precision):
        flow, _slope = model._flow_stress_and_slope(peeq, 0.0, _T, step, 1.0)
        flow0[None] = flow

    @ti.kernel
    def run(peeq: precision, step: precision):
        for i in range(n):
            D = ti.Vector([1.0, -0.5, -0.5, 0.0, 0.0, 0.0], precision) * a[i]
            inp = model._make_input(D, ti.Vector.zero(precision, 6), peeq, _T, step)
            res = model.Stress_Update(inp)
            out[i, 0] = ti.cast(res.converged, precision)
            out[i, 1] = res.VM

    eps = float(np.finfo(np_type).eps)
    for peeq in _PEEQ:
        for dt in _DT:
            threshold(peeq, dt)
            f0 = float(flow0[None])
            a.from_numpy((f0 * (1.0 + over) / (3.0 * _MU * dt)).astype(np_type))
            model.reset_failed_flag()
            run(peeq, dt)
            got = out.to_numpy().astype(np.float64)
            unconverged = over[got[:, 0] == 0.0]
            assert unconverged.size == 0, (peeq, dt, unconverged.size, unconverged.min())
            assert int(model.simulation_failed_flag[None]) == 0, (peeq, dt)
            assert np.diff(got[:, 1]).min() >= -4.0 * eps * f0, (peeq, dt)
