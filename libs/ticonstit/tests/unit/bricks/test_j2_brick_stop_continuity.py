"""The small-strain J2 brick return has no stress step where its stop switches, in f64 and f32.

``J2RadialReturnBehaviour`` decides elastic/plastic by the sign of ``sigma_eq_tr - R Q`` and
takes one more Newton update after its stop, so the returned stress is continuous to
round-off across onset and across changes of the local iteration count. Its stop is
``max(tol, rel_floor * sigma_eq_tr)``: the absolute ``tol`` (1e-4 Pa) is below the f32
round-off of the residual (a few epsilons of ``sigma_eq_tr``, about 30 Pa here), so without
the f32 floor of 1e-5 no plastic f32 point converged.

The laws are rate independent here: with a rate factor the brick's flow stress at
``H(edot) < 1`` lies below its yield gate ``R Q``, a step of the law itself, not of the stop.
The bound is ``8 eps flow``: the von Mises stress is recomputed from the returned tensor in
the working precision, which adds a few roundings to the return's own.
"""

import gc

import numpy as np
import pytest
import taichi as ti

_E = 210.0e9
_NU = 0.3
_MU = _E / (2.0 * (1.0 + _NU))
_LAM = _E * _NU / ((1.0 + _NU) * (1.0 - 2.0 * _NU))
_T = 800.0  # [K]
_THERMAL = {
    "thermal_expansion": 12e-6,
    "specific_heat": 460.0,
    "QT_factor": 0.9,
    "conductivity": 45.0,
}
_CASES = {
    "JohnsonCook": (
        {
            "A": 350e6,
            "B": 275e6,
            "n": 0.36,
            "C": 0.0,
            "edot0": 1.0,
            "m": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
        2.0e-3,
    ),
    "JohnsonCook_virgin": (None, 0.0),
    "PowerLawModel": (
        {
            "sigma0": 350e6,
            "eps0": 1e-3,
            "n": 0.3,
            "edot0": 1.0,
            "m": 0.0,
            "k": 1.0,
            "T_melt": 1793.0,
        },
        0.0,
    ),
    "VoceHardeningModel": (
        {
            "sigma0": 350e6,
            "Q_inf": 200e6,
            "b": 16.9,
            "edot0": 1.0,
            "m": 0.0,
            "alpha": 0.001,
            "T_ref": 293.0,
        },
        1.0e-2,
    ),
}


@pytest.fixture(scope="module", params=["f64", "f32"])
def precision(request):
    ti_type = ti.f64 if request.param == "f64" else ti.f32
    gc.collect()
    ti.init(default_fp=ti_type, arch=ti.cpu)
    yield ti_type
    gc.collect()
    ti.reset()


def _behaviour(law, params, ti_type):
    from ticonstit.bricks.j2_behaviour import J2RadialReturnBehaviour
    from ticonstit.Stress_models import PlasticityModels
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.SM_factory import StressModel
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    material = {
        "id": law,
        "type": law,
        "Elastic": {"E": _E, "nu": _NU, "rho": 7800.0},
        "Thermal": _THERMAL,
        "Plastic": params,
    }
    sm = StressModel(
        material,
        ElasticIsotropic,
        ThermalIsotropic,
        getattr(PlasticityModels, law),
        ti_type=ti_type,
    )
    return J2RadialReturnBehaviour(sm, ti_type=ti_type), sm


@pytest.mark.parametrize("case", list(_CASES))
def test_brick_return_has_no_step_at_onset_or_iteration_switches(precision, case):
    params, peeq = _CASES[case]
    law = case.removesuffix("_virgin")
    if params is None:
        params = _CASES[law][0]
    behaviour, sm = _behaviour(law, params, precision)
    np_type = np.float64 if precision == ti.f64 else np.float32
    eps = float(np.finfo(np_type).eps)

    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = _LAM
    stiffness[range(3), range(3)] += 2.0 * _MU
    stiffness[range(3, 6), range(3, 6)] = 2.0 * _MU  # tensorial shear
    C = ti.Matrix.field(6, 6, precision, shape=())
    C.from_numpy(stiffness.astype(np_type))

    threshold = ti.field(precision, shape=())

    @ti.kernel
    def flow0():
        R, _rate, thermal, _dR, _drate, _dth = sm.eval_components(peeq, 0.0, _T, 1.0)
        threshold[None] = R * thermal

    flow0()
    flow = float(threshold[None])
    # Onset at a resolution well below the f32 stop band, then the first 5 % of flow.
    trials = np.concatenate(
        [
            flow * np.linspace(1.0 - 2e-5, 1.0 + 4e-5, 6001),
            flow * np.linspace(1.0 + 4e-5, 1.05, 200001),
        ]
    )
    # Uniaxial-deviatoric strain e [1, -1/2, -1/2]: sigma_eq_tr = 3 mu e.
    mags = (trials / (3.0 * _MU)).astype(np_type)
    n = len(mags)
    a = ti.field(precision, shape=n)
    out = ti.field(precision, shape=(n, 3))
    a.from_numpy(mags)

    @ti.kernel
    def run():
        for i in range(n):
            de = ti.Vector([1.0, -0.5, -0.5, 0.0, 0.0, 0.0], precision) * a[i]
            _dl, sig, pq, ok = behaviour.update(
                ti.Vector.zero(precision, 6), de, peeq, 1.0, _T, 1.0, C[None], _MU
            )
            h = (sig[0] + sig[1] + sig[2]) / 3.0
            s = sig - h * ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], precision)
            ss = s[0] ** 2 + s[1] ** 2 + s[2] ** 2 + 2.0 * (s[3] ** 2 + s[4] ** 2 + s[5] ** 2)
            out[i, 0] = ti.sqrt(1.5 * ss)
            out[i, 1] = ti.cast(ok, precision)
            out[i, 2] = pq

    run()
    got = out.to_numpy().astype(np.float64)
    assert np.all(got[:, 1] == 1.0)
    peeq_n = float(np_type(peeq))
    assert np.any(got[:, 2] > peeq_n) and np.any(got[:, 2] == peeq_n)
    largest_drop = float(max(0.0, -np.diff(got[:, 0]).min()))
    assert largest_drop <= 8.0 * eps * flow, f"returned VM drops by {largest_drop:.3e} Pa"
