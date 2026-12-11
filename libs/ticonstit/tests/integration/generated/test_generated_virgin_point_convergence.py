"""Generated power-type hardening carriers converge from a virgin point.

``B p^n`` (n < 1) and ``C2 sqrt(p)`` have an infinite slope at ``p = 0``. A floor
``max(p, 1e-12)`` applied to ``R`` and to ``dR`` separately leaves ``R`` flat below the floor
while ``dR`` stays at its floor value, and the EVP_Uni radial return from ``p = 0`` stalls on
that pair for small overstress. The carriers shift the base instead,
``max(p + c, 0) + 1e-12``, and ``get_dR`` is the exact derivative of ``get_R``.

Each law runs through ``EVP_Uni`` from a virgin point over a log sweep of overstress
1e-8..1e-2 of the flow stress, in f64 and f32: every point must converge, and the returned
von Mises stress must not fall as the overstress grows by more than 4 machine epsilons of
the flow stress. That is the resolution of the stress itself: the returned stress is a
difference of quantities of size ``flow`` computed in working precision, so neighbouring
points can differ by a few ulp of ``flow`` in either direction. One case has a larger,
known step from the return map itself (``_ONSET_DROP``). ``get_dR`` is checked
against a finite difference of ``get_R`` near ``p = 0``, and the generated Johnson-Cook
against the hand-written ``JohnsonCook``.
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

# The generated Johnson-Cook carries the hand-written law's parameters under its own keys.
_JC_HAND = {
    "A": 350e6,
    "B": 275e6,
    "n": 0.36,
    "C": 0.022,
    "edot0": 1.0,
    "m": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}
_JC_GENERATED = {
    "A": _JC_HAND["A"],
    "B": _JC_HAND["B"],
    "n_JC": _JC_HAND["n"],
    "C_JC": _JC_HAND["C"],
    "m_JC": _JC_HAND["m"],
    "T_ref": _JC_HAND["T_ref"],
    "T_melt": _JC_HAND["T_melt"],
    "edot_ref": _JC_HAND["edot0"],
}
# C4 = 0: a nonzero C4 folds a rate coupling into R that dR does not carry, and the card
# route refuses it (``plasticity_cards.RATE_COUPLED_GENERATED_PARAMETERS``).
_ZA = {
    "C0": 50.0e6,
    "C1": 300.0e6,
    "C2": 600.0e6,
    "C3": 3.0e-3,
    "C4": 0.0,
    "C5": 250.0e6,
    "n": 0.45,
}
_SWIFT_VOCE = {"sigma0": 300.0e6, "Q_inf": 150.0e6, "b": 12.0, "K": 400.0e6, "n": 0.4}
CASES = {
    "JohnsonCookGenerated": ("JohnsonCookGenerated", _JC_GENERATED),
    "ZerilliArmstrong-BCC": ("ZerilliArmstrong", _ZA),
    "ZerilliArmstrong-FCC": ("ZerilliArmstrong", {**_ZA, "variant": "FCC"}),
    # p0 = 0 puts the Swift base (p + p0) at the singular point.
    "SwiftVoce-p0=0": ("SwiftVoce", {**_SWIFT_VOCE, "p0": 0.0}),
    "SwiftVoce-p0=1e-4": ("SwiftVoce", {**_SWIFT_VOCE, "p0": 1.0e-4}),
}
# (T [K], dt [s]): room and demo-05 temperature, and a short step.
_STATES = ((293.0, 2.5e-3), (800.0, 2.5e-3), (293.0, 1.0e-5))
# Known downward step of the returned stress, relative to the flow stress, that is not
# round-off: EVP_Uni stops its local Newton solve at |g| <= tol_res * flow and takes one more
# update, whose error is second order with a constant ~ 1 / (k sqrt(p)) for R = C0 + k sqrt(p).
# For ZA FCC at 800 K, k = C2 exp(-C3 T) is only 54 MPa and p ~ 1e-12 at onset, so the
# returned stress is 0.2 Pa above the exact solution just below overstress tol_res and
# 0.01 Pa above it just after, where the iteration count goes from zero to one: a 1.4e-9
# drop in f64. It belongs to the return map, not to the carrier (the floored carrier gave
# 5e-9 here), and is held at its measured size so that it cannot grow unnoticed.
_ONSET_DROP = {("ZerilliArmstrong-FCC", 800.0): 2e-9}
# Plastic strains at which get_dR is compared with a finite difference of get_R [-].
_FD_PEEQ = (0.0, 1e-15, 1e-12, 1e-9, 1e-3)


@pytest.fixture(scope="module", params=["f64", "f32"])
def precision(request):
    ti_type = ti.f64 if request.param == "f64" else ti.f32
    gc.collect()
    ti.init(default_fp=ti_type, arch=ti.cpu)
    yield ti_type
    gc.collect()
    ti.reset()


def _carrier(case, ti_type):
    from ticonstit import registry

    law, params = CASES[case]
    return registry.get("plasticity", law).cls, params


def _model(plastic_cls, plastic_params, ti_type):
    from ticonstit.EVP_Uni import constitutive_model
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.SM_factory import StressModel
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    material = {
        "id": "virgin",
        "type": plastic_cls.__name__,
        "Elastic": _ELASTIC,
        "Thermal": _THERMAL,
        "Plastic": plastic_params,
    }
    sm = StressModel(material, ElasticIsotropic, ThermalIsotropic, plastic_cls, ti_type=ti_type)
    return constitutive_model(sm, ti_type=ti_type)


@pytest.mark.parametrize("case", list(CASES))
def test_virgin_point_converges_for_every_overstress(precision, case):
    model = _model(*_carrier(case, precision), precision)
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
        assert unconverged.size == 0, (
            T,
            dt,
            unconverged.size,
            unconverged.min(),
            unconverged.max(),
        )
        assert int(model.simulation_failed_flag[None]) == 0, (T, dt)
        # Points the working precision resolves above yield are plastic, and the returned
        # stress rises with the overstress to within the stress resolution.
        eps = float(np.finfo(np_type).eps)
        assert np.all(got[over > 8.0 * eps, 2] > 0.0), (T, dt)
        drop = max(4.0 * eps, _ONSET_DROP.get((case, T), 0.0))
        assert np.diff(got[:, 1]).min() >= -drop * flow0[None], (T, dt)


@pytest.mark.parametrize("case", list(CASES))
def test_dR_is_the_derivative_of_R_near_zero(precision, case):
    """``get_dR`` matches a second-order one-sided difference of ``get_R`` (f64 only).

    The step is ``1e-3`` of the shifted base ``p + p0 + 1e-12`` (``p0 = 0`` except for
    SwiftVoce), the length over which the slope changes, so truncation is about 1e-6
    relative and round-off about 1e-8. In f32 the round-off of ``R`` (~1e-7 of ``flow``)
    over such steps exceeds the slope, so only f64 is checked.
    """
    if precision != ti.f64:
        pytest.skip("finite differences at a 1e-15 step need f64")
    cls, params = _carrier(case, precision)
    law = cls(params, precision)
    peeq = np.asarray(_FD_PEEQ, dtype=np.float64)
    h = 1e-3 * (peeq + params.get("p0", 0.0) + 1e-12)
    points = np.concatenate([peeq, peeq + h, peeq + 2.0 * h])
    pts = ti.field(ti.f64, shape=points.size)
    out = ti.field(ti.f64, shape=(points.size, 2))
    pts.from_numpy(points)

    @ti.kernel
    def evaluate():
        for i in range(points.size):
            comp = law.eval_components(pts[i], 1.0, 293.0, 1.0)
            out[i, 0] = comp[0]
            out[i, 1] = comp[3]

    evaluate()
    got = out.to_numpy()
    k = peeq.size
    R0, R1, R2 = got[:k, 0], got[k : 2 * k, 0], got[2 * k :, 0]
    fd = (-3.0 * R0 + 4.0 * R1 - R2) / (2.0 * h)
    np.testing.assert_allclose(got[:k, 1], fd, rtol=1e-5, atol=0.0, err_msg=case)


def test_generated_johnson_cook_equals_hand_written(precision):
    """``eval_components`` of the two Johnson-Cook carriers agree to round-off, p = 0 included."""
    from ticonstit import registry
    from ticonstit.Stress_models.PlasticityModels import JohnsonCook as HandJohnsonCook

    generated = registry.get("plasticity", "JohnsonCookGenerated").cls(_JC_GENERATED, precision)
    hand = HandJohnsonCook(_JC_HAND, ti_type=precision)
    peeq = np.concatenate([[0.0, 1e-15, 1e-12, 1e-10], np.logspace(-8, 0.5, 40)])
    edot = np.array([0.0, 1e-3, 1.0, 50.0, 3.0e3])
    temp = np.array([200.0, 293.0, 800.0, 1500.0, 1900.0])
    grid = np.array(np.meshgrid(peeq, edot, temp, indexing="ij")).reshape(3, -1).T
    np_type = np.float64 if precision == ti.f64 else np.float32
    pts = ti.field(precision, shape=(grid.shape[0], 3))
    out = ti.field(precision, shape=(2, grid.shape[0], 6))
    pts.from_numpy(grid.astype(np_type))

    @ti.kernel
    def evaluate():
        for i in range(grid.shape[0]):
            p, e, t = pts[i, 0], pts[i, 1], pts[i, 2]
            g = generated.eval_components(p, e, t, 1.3)
            h = hand.eval_components(p, e, t, 1.3)
            for k in ti.static(range(6)):
                out[0, i, k] = g[k]
                out[1, i, k] = h[k]

    evaluate()
    got = out.to_numpy().astype(np.float64)
    eps = float(np.finfo(np_type).eps)
    # R, H, Q, dR, dH, dQ, element by element.
    np.testing.assert_allclose(got[0], got[1], rtol=16.0 * eps, atol=0.0)
