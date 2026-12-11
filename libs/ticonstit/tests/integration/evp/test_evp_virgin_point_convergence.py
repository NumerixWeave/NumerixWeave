"""The EVP_Uni radial return converges from a virgin point for every overstress.

A point with no plastic strain yet is the first-yield case of every Gauss point. The
Johnson-Cook hardening ``B p^n`` (n < 1) has an infinite slope at ``p = 0``; with a floor
``max(p, 1e-12)`` the flow stress was flat below the floor while its slope stayed
``B n 1e-12^(n-1)`` (about 5e15 Pa), so Newton steps from ``p = 0`` barely moved the flow
stress and the line search stalled: in f64 every overstress between 1e-6 and 1.4e-5 of the
flow stress (19 % of a log sweep from 1e-8 to 1e-2) came back not converged and set
``simulation_failed_flag``. The carrier now evaluates a smooth shifted pair, ``R`` and its
exact derivative, and every carrier must converge from ``p = 0`` across the whole range.
"""

import gc

import numpy as np
import pytest
import taichi as ti

_ELASTIC = {"E": 210.0e9, "nu": 0.3, "rho": 7800.0}
_THERMAL = {
    "thermal_expansion": 12e-6,
    "specific_heat": 460.0,
    "QT_factor": 0.9,
    "conductivity": 45.0,
}
_MU = _ELASTIC["E"] / (2.0 * (1.0 + _ELASTIC["nu"]))
_PLASTIC = {
    "JohnsonCook": {
        "A": 350e6,
        "B": 275e6,
        "n": 0.36,
        "C": 0.022,
        "edot0": 1.0,
        "m": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
    "PowerLawModel": {
        "sigma0": 350e6,
        "eps0": 1e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 1.0,
        "T_melt": 1793.0,
    },
    "PowerLawSimp": {"sigma0": 350e6, "K": 500e6, "n": 0.25},
    "VoceHardeningModel": {
        "sigma0": 350e6,
        "Q_inf": 200e6,
        "b": 16.9,
        "edot0": 1.0,
        "m": 0.012,
        "alpha": 0.001,
        "T_ref": 293.0,
    },
}
# (T [K], dt [s]): room and demo-05 temperature, and a step short enough that the rate
# factor is active (dlambda / dt > edot0) from small overstress on.
_STATES = ((293.0, 2.5e-3), (800.0, 2.5e-3), (293.0, 1.0e-5))


@pytest.fixture(scope="module", params=["f64", "f32"])
def precision(request):
    ti_type = ti.f64 if request.param == "f64" else ti.f32
    gc.collect()
    ti.init(default_fp=ti_type, arch=ti.cpu)
    yield ti_type
    gc.collect()
    ti.reset()


def _model(law, ti_type):
    from ticonstit.EVP_Uni import constitutive_model
    from ticonstit.Stress_models import PlasticityModels
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.SM_factory import StressModel
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    material = {
        "id": law,
        "type": law,
        "Elastic": _ELASTIC,
        "Thermal": _THERMAL,
        "Plastic": _PLASTIC[law],
    }
    sm = StressModel(
        material,
        ElasticIsotropic,
        ThermalIsotropic,
        getattr(PlasticityModels, law),
        ti_type=ti_type,
    )
    return constitutive_model(sm, ti_type=ti_type)


@pytest.mark.parametrize("law", list(_PLASTIC))
def test_virgin_point_converges_for_every_overstress(precision, law):
    model = _model(law, precision)
    np_type = np.float64 if precision == ti.f64 else np.float32
    over = np.logspace(-8, -2, 6001)
    n = len(over)
    a = ti.field(precision, shape=n)
    out = ti.field(precision, shape=(n, 3))
    flow0 = ti.field(precision, shape=())

    @ti.kernel
    def threshold(temp: precision, step: precision):
        flow, _slope = model._flow_stress_and_slope(0.0, 0.0, temp, step, 1.0)
        flow0[None] = flow

    @ti.kernel
    def run(temp: precision, step: precision):
        for i in range(n):
            D = ti.Vector([1.0, -0.5, -0.5, 0.0, 0.0, 0.0], precision) * a[i]
            inp = model._make_input(D, ti.Vector.zero(precision, 6), 0.0, temp, step)
            res = model.Stress_Update(inp)
            out[i, 0] = ti.cast(res.converged, precision)
            out[i, 1] = res.VM
            out[i, 2] = res.peeq

    for T, dt in _STATES:
        threshold(T, dt)
        rates = flow0[None] * (1.0 + over) / (3.0 * _MU * dt)
        a.from_numpy(rates.astype(np_type))
        model.reset_failed_flag()
        run(T, dt)
        got = out.to_numpy().astype(np.float64)
        unconverged = over[got[:, 0] == 0.0]
        assert unconverged.size == 0, (T, dt, unconverged.min(), unconverged.max())
        assert int(model.simulation_failed_flag[None]) == 0, (T, dt)
        # Points the working precision resolves above yield are plastic, and the returned
        # stress rises with the overstress.
        eps = float(np.finfo(np_type).eps)
        assert np.all(got[over > 8.0 * eps, 2] > 0.0), (T, dt)
        assert np.diff(got[:, 1]).min() >= -4.0 * eps * flow0[None], (T, dt)
