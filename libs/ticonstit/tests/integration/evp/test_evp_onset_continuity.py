"""EVP_Uni return maps are continuous at plastic onset and across the reference rate.

A strain increment swept through first yield must move the returned von Mises stress by no
more than the trial stress moves (``3 mu`` times the deviatoric increment), with every point
converged to the relative residual. Before the overstress rate factor, the elastic check
used ``R Q`` while the plastic branch used ``R Q H(edot)`` with ``H < 1`` at small rates, so
the stress dropped ~4.6 % at onset for the demo-11 power law (dt = 2 ms). see lesson
L20261108-mxnw
"""

import gc

import numpy as np
import pytest
import taichi as ti

_THERMAL = {
    "thermal_expansion": 12e-6,
    "specific_heat": 460.0,
    "QT_factor": 0.9,
    "conductivity": 45.0,
}
_ELASTIC = {"E": 200.0e9, "nu": 0.3, "rho": 7850.0}
_PLASTIC = {
    # examples/fem/demos/11_impdyn_tl_evp_thermorad
    "PowerLawModel": {
        "sigma0": 350.0e6,
        "eps0": 1.0e-3,
        "n": 0.30,
        "edot0": 1.0,
        "m": 0.02,
        "k": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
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
_T = 293.15  # [K]
_DT = 2.0e-3  # [s], demo 11
_MU = _ELASTIC["E"] / (2.0 * (1.0 + _ELASTIC["nu"]))
_N = 1201


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


def _model(law, flag="Closest_Point_Projection"):
    from ticonstit.EVP_Uni import constitutive_model
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import (
        JohnsonCook,
        PowerLawModel,
        VoceHardeningModel,
    )
    from ticonstit.Stress_models.SM_factory import StressModel
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    carrier = {
        "PowerLawModel": PowerLawModel,
        "JohnsonCook": JohnsonCook,
        "VoceHardeningModel": VoceHardeningModel,
    }[law]
    material = {
        "id": law,
        "type": law,
        "Elastic": _ELASTIC,
        "Thermal": _THERMAL,
        "Plastic": _PLASTIC[law],
    }
    sm = StressModel(material, ElasticIsotropic, ThermalIsotropic, carrier, ti_type=ti.f64)
    return constitutive_model(sm, Stress_Update_Flag=flag, ti_type=ti.f64)


def _sweep(model, rates):
    """Uniaxial-deviatoric rate ``a [1, -1/2, -1/2, 0, 0, 0]`` from rest for each ``a``;
    returns ``(VM, converged, flow stress at the returned state)``."""
    n = len(rates)
    a = ti.field(ti.f64, shape=n)
    out = ti.field(ti.f64, shape=(n, 3))
    a.from_numpy(np.asarray(rates, dtype=np.float64))

    @ti.kernel
    def run():
        for i in range(n):
            D = ti.Vector([1.0, -0.5, -0.5, 0.0, 0.0, 0.0], ti.f64) * a[i]
            s0 = ti.Vector.zero(ti.f64, 6)
            inp = model._make_input(D, s0, 0.0, _T, _DT)
            res = model.Stress_Update(inp)
            out[i, 0] = res.VM
            out[i, 1] = ti.cast(res.converged, ti.f64)
            out[i, 2] = model.effective_flow_stress(res.peeq, res.edot, _T, 1.0)

    run()
    got = out.to_numpy()
    return got[:, 0], got[:, 1], got[:, 2]


@pytest.mark.parametrize(
    ("law", "flag"),
    [
        ("PowerLawModel", "Closest_Point_Projection"),
        ("JohnsonCook", "Closest_Point_Projection"),
        ("VoceHardeningModel", "Closest_Point_Projection"),
        ("PowerLawModel", "Cut_Plane_Visco"),
    ],
)
def test_return_map_is_lipschitz_across_onset_and_reference_rate(law, flag):
    model = _model(law, flag)
    # Trial VM = 3 mu a dt; a_y puts it at the static threshold R(0) Q(T).
    sigma0 = _PLASTIC[law].get("sigma0", _PLASTIC[law].get("A"))
    a_y = sigma0 / (3.0 * _MU * _DT)
    # 0.5 a_y .. 6 a_y: elastic, onset, sub-reference flow and edot_p > edot0 = 1 /s.
    rates = np.linspace(0.5 * a_y, 6.0 * a_y, _N)
    vm, conv, flow = _sweep(model, rates)

    assert np.all(conv == 1.0)
    trial_step = 3.0 * _MU * _DT * (rates[1] - rates[0])
    jumps = np.diff(vm)
    # Monotone and never faster than the trial stress: a 4 % drop would be ~10^2 trial steps.
    assert jumps.min() >= -1e-9 * vm.max(), jumps.min() / trial_step
    assert jumps.max() <= trial_step * (1.0 + 1e-6), jumps.max() / trial_step

    yielded = vm < 3.0 * _MU * _DT * rates * (1.0 - 1e-9)
    assert yielded.any() and (~yielded).any()
    # Converged to the relative residual: VM = flow stress at the returned state.
    np.testing.assert_allclose(vm[yielded], flow[yielded], rtol=1e-5)


def test_onset_threshold_is_the_static_flow_stress():
    """Just below ``R(0) Q(T)`` the update is elastic, just above it plastic, and the stress
    there equals ``R Q`` to the trial resolution (no rate drop for edot_p < edot0)."""
    model = _model("PowerLawModel")
    p = _PLASTIC["PowerLawModel"]
    static = p["sigma0"] * (1.0 - _T / p["T_melt"])
    a_y = static / (3.0 * _MU * _DT)
    vm, conv, _flow = _sweep(model, [a_y * (1.0 - 1e-6), a_y * (1.0 + 1e-6), a_y * 1.01])
    assert np.all(conv == 1.0)
    np.testing.assert_allclose(vm[:2], static, rtol=2e-6)
    assert static < vm[2] < static * 1.01
