"""The EVP_Uni radial return has no stress step where its stopping test switches.

The local Newton solve stops at ``|g| <= tol_res * flow`` (1e-6 in f64, 1e-5 in f32). A stop
that returned the multiplier at the test moved the returned von Mises stress by up to
``tol_res * flow`` wherever the iteration count changed, at plastic onset included (zero to
one iteration): about 250 Pa for the demo-05 Johnson-Cook card at 800 K. In a structure that
step is a discontinuity of the nodal residual (about 1e-5 N on the 32^3 demo-05 mesh, against
a global Newton target of about 4e-7 N there), so the global line search fails at any time
step. The return now decides elastic/plastic by the sign of ``VM_trial - flow(0)`` and takes
one more Newton update after the stop, so the remaining step is second order in ``tol_res``,
below round-off in both precisions.

The sweeps run a deviatoric trial stress through first yield and through the first 5 % of
plastic flow (where the iteration count changes) at a resolution well below ``tol_res *
flow``. A continuous return is monotone in the trial stress and never rises faster than it,
so every downward step and every rise beyond the trial step is round-off. The bound is
``4 eps flow`` with ``eps`` the machine epsilon of the working precision (2e-15 and 5e-7 of
the flow stress).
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
    # examples/fem/demos/05_quench_block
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

# (law, update flag, peeq_n, T [K], dt [s], rate-dependent above the clamp). At dt = 1e-5 s
# the plastic rate dlambda / dt exceeds edot0 = 1 /s over the whole sweep, so the rate factor
# is active (above its floor of 1) and carries a 1/dt slope.
_CASES = {
    "jc_demo05": ("JohnsonCook", "Closest_Point_Projection", 2.0e-3, 800.0, 2.5e-3, False),
    "jc_virgin": ("JohnsonCook", "Closest_Point_Projection", 0.0, 800.0, 2.5e-3, False),
    "powerlaw_demo11": ("PowerLawModel", "Closest_Point_Projection", 0.0, 293.15, 2.0e-3, False),
    "voce": ("VoceHardeningModel", "Closest_Point_Projection", 1.0e-2, 293.15, 2.0e-3, False),
    "jc_rate": ("JohnsonCook", "Closest_Point_Projection", 2.0e-3, 293.0, 1.0e-5, True),
    "powerlaw_rate": ("PowerLawModel", "Closest_Point_Projection", 1.0e-3, 293.15, 1.0e-5, True),
    "powerlaw_cut_plane": ("PowerLawModel", "Cut_Plane_Visco", 0.0, 293.15, 2.0e-3, False),
}


@pytest.fixture(scope="module", params=["f64", "f32"])
def precision(request):
    """Run the module once per working precision, Taichi's default float included."""
    ti_type = ti.f64 if request.param == "f64" else ti.f32
    gc.collect()
    ti.init(default_fp=ti_type, arch=ti.cpu)
    yield ti_type
    gc.collect()
    ti.reset()


def _model(law, flag, ti_type):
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
        "JohnsonCook": JohnsonCook,
        "PowerLawModel": PowerLawModel,
        "VoceHardeningModel": VoceHardeningModel,
    }[law]
    material = {
        "id": law,
        "type": law,
        "Elastic": _ELASTIC,
        "Thermal": _THERMAL,
        "Plastic": _PLASTIC[law],
    }
    sm = StressModel(material, ElasticIsotropic, ThermalIsotropic, carrier, ti_type=ti_type)
    return constitutive_model(sm, Stress_Update_Flag=flag, ti_type=ti_type)


def _static_flow(law, peeq, T):
    """``R(peeq) Q(T)``: the flow stress at zero plastic increment (the onset threshold)."""
    p = _PLASTIC[law]
    if law == "JohnsonCook":
        theta = (T - p["T_ref"]) / (p["T_melt"] - p["T_ref"])
        # JohnsonCook.P0 shifts the hardening term so it has a finite slope at p = 0.
        return (p["A"] + p["B"] * (peeq + 1e-12) ** p["n"]) * (1.0 - theta ** p["m"])
    if law == "PowerLawModel":
        return (
            p["sigma0"] * (1.0 + peeq / p["eps0"]) ** p["n"] * (1.0 - (T / p["T_melt"]) ** p["k"])
        )
    return (p["sigma0"] + p["Q_inf"] * (1.0 - np.exp(-p["b"] * peeq))) * np.exp(
        -p["alpha"] * (T - p["T_ref"])
    )


def _returned_vm(model, ti_type, vm_trials, peeq, T, dt):
    """Returned von Mises stress, converged flag and trial von Mises stress (from rest)."""
    np_type = np.float64 if ti_type == ti.f64 else np.float32
    rates = (np.asarray(vm_trials, dtype=np.float64) / (3.0 * _MU * dt)).astype(np_type)
    n = len(rates)
    a = ti.field(ti_type, shape=n)
    out = ti.field(ti_type, shape=(n, 2))
    a.from_numpy(rates)

    @ti.kernel
    def run(peeq_n: ti_type, temp: ti_type, step: ti_type):
        for i in range(n):
            D = ti.Vector([1.0, -0.5, -0.5, 0.0, 0.0, 0.0], ti_type) * a[i]
            inp = model._make_input(D, ti.Vector.zero(ti_type, 6), peeq_n, temp, step)
            res = model.Stress_Update(inp)
            out[i, 0] = res.VM
            out[i, 1] = ti.cast(res.converged, ti_type)

    run(peeq, T, dt)
    got = out.to_numpy().astype(np.float64)
    return got[:, 0], got[:, 1], 3.0 * _MU * dt * rates.astype(np.float64)


@pytest.mark.parametrize("case", list(_CASES))
def test_returned_stress_has_no_step_at_onset_or_iteration_switches(precision, case):
    law, flag, peeq, T, dt, rate_active = _CASES[case]
    model = _model(law, flag, precision)
    flow0 = _static_flow(law, peeq, T)
    eps = float(np.finfo(np.float64 if precision == ti.f64 else np.float32).eps)
    tol = model._tol_res_default
    if rate_active:
        # Plastic throughout: dlambda / dt > edot0 already at 2 % overstress.
        trials = flow0 * np.linspace(1.02, 1.06, 200001)
    else:
        # Onset at a resolution of tol / 1000 across the old elastic band [0, tol], then
        # the first 5 % of plastic flow, where the iteration count changes.
        trials = np.concatenate(
            [
                flow0 * np.linspace(1.0 - 2.0 * tol, 1.0 + 4.0 * tol, 6001),
                flow0 * np.linspace(1.0 + 4.0 * tol, 1.05, 200001),
            ]
        )
    vm, converged, vm_trial = _returned_vm(model, precision, trials, peeq, T, dt)

    assert np.all(converged == 1.0)
    assert int(model.simulation_failed_flag[None]) == 0
    yielded = vm < vm_trial - 8.0 * eps * flow0
    assert yielded.any()
    if not rate_active:
        assert (~yielded).any()

    bound = 4.0 * eps * flow0
    steps = np.diff(vm)
    largest_drop = float(max(0.0, -steps.min()))
    assert largest_drop <= bound, f"returned VM drops by {largest_drop:.3e} Pa"
    excess_rise = float((steps - np.diff(vm_trial)).max())
    assert excess_rise <= bound, f"returned VM rises {excess_rise:.3e} Pa beyond the trial"


def test_onset_is_the_sign_of_the_trial_yield_function(precision):
    """Just below ``R Q`` the update is elastic (stress = trial); just above it, within the
    old ``tol_res`` band, it is plastic and returns a multiplier of the size the overstress
    sets, not zero."""
    law, flag, peeq, T, dt, _ = _CASES["jc_demo05"]
    model = _model(law, flag, precision)
    flow0 = _static_flow(law, peeq, T)
    eps = float(np.finfo(np.float64 if precision == ti.f64 else np.float32).eps)
    over = 0.5 * model._tol_res_default
    vm, converged, vm_trial = _returned_vm(
        model, precision, [flow0 * (1.0 - over), flow0 * (1.0 + over)], peeq, T, dt
    )
    assert np.all(converged == 1.0)
    np.testing.assert_allclose(vm[0], vm_trial[0], rtol=4.0 * eps)
    # Plastic: the stress returns below the trial by about 3 mu / (3 mu + H) of the overstress.
    assert vm[1] < vm_trial[1] - 0.5 * (vm_trial[1] - flow0)
    np.testing.assert_allclose(vm[1], flow0, rtol=8.0 * eps + 0.1 * over)
