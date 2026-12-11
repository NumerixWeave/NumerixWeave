"""Taylor-Quinney heating of material cards that name a generated plasticity law.

One HEX8 cube pulled along z (``_helpers.generated_law_cube``), no thermal PDE: the plastic work
heats each Gauss point adiabatically and the temperature-dependent laws soften.
JohnsonCookGenerated softens through ``Q(T) = 1 - T*^m`` (and on the explicit run its rate factor
``max(H, 1)`` is active); ZerilliArmstrong (BCC, ``C4 = 0``) through ``C1 exp(-C3 T)``.

Reference: ``adiabatic_radial_return``, an independent NumPy radial return that solves each step
at the start-of-step temperature and then raises it by ``QT dp q_final / (rho cp)``, which is the
update ``EVP_Uni`` applies. Stress, PEEQ and temperature match within ``RETURN_MAP_RTOL``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers import generated_law_cube as cube

from tifem.Sim_managers.config.predicates import ROOM_TEMPERATURE_K

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

CP = 4.6  # [J/(kg K)], small so the heating reaches ~100 K at 1 % strain
TAYLOR_QUINNEY = 0.9
HEAT_PER_WORK = TAYLOR_QUINNEY / (cube.RHO * CP)  # [K m^3 / J]

JOHNSON_COOK = {
    "A": 300.0e6,
    "B": 400.0e6,
    "n_JC": 0.5,
    "C_JC": 0.02,
    "m_JC": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
    "edot_ref": 1.0,
}
ZERILLI_ARMSTRONG = {
    "C0": 50.0e6,
    "C1": 900.0e6,
    "C2": 0.0,
    "C3": 3.0e-3,
    "C4": 0.0,
    "C5": 1.0e9,
    "n": 1.0,
}


def _johnson_cook_flow(p, edot, temperature):
    c = JOHNSON_COOK
    resistance = c["A"] + c["B"] * max(p, 1.0e-12) ** c["n_JC"]
    rate = 1.0 + c["C_JC"] * math.log1p(max(edot, 0.0) / c["edot_ref"])
    theta = min(max((temperature - c["T_ref"]) / (c["T_melt"] - c["T_ref"]), 0.0), 1.0)
    return resistance * min(max(rate, 1.0), 1.0e8) * (1.0 - theta ** c["m_JC"])


def _zerilli_armstrong_flow(p, _edot, temperature):
    c = ZERILLI_ARMSTRONG
    return c["C0"] + c["C1"] * math.exp(-c["C3"] * temperature) + c["C5"] * max(p, 1.0e-12)


LAWS = {
    "JohnsonCookGenerated": (JOHNSON_COOK, _johnson_cook_flow),
    "ZerilliArmstrong": (ZERILLI_ARMSTRONG, _zerilli_armstrong_flow),
}


def _check(history, flow, dt):
    stress_ref, peeq_ref, temperature_ref = cube.adiabatic_radial_return(
        history["strain"],
        flow,
        dt=dt,
        initial_temperature=ROOM_TEMPERATURE_K,
        heat_per_work=HEAT_PER_WORK,
    )
    heating = temperature_ref[-1] - ROOM_TEMPERATURE_K
    assert heating > 50.0  # the heating is large enough to soften the flow stress visibly
    stress = history["stress"]
    scale = np.abs(stress_ref).max()
    np.testing.assert_allclose(
        stress[..., :3],
        np.broadcast_to(stress_ref[:, None, :], stress[..., :3].shape),
        rtol=0.0,
        atol=cube.RETURN_MAP_RTOL * scale,
    )
    np.testing.assert_allclose(
        history["peeq"],
        np.broadcast_to(peeq_ref[:, None], history["peeq"].shape),
        rtol=0.0,
        atol=cube.RETURN_MAP_RTOL * peeq_ref.max(),
    )
    np.testing.assert_allclose(
        history["temperature"] - ROOM_TEMPERATURE_K,
        np.broadcast_to((temperature_ref - ROOM_TEMPERATURE_K)[:, None], stress.shape[:2]),
        rtol=0.0,
        atol=cube.RETURN_MAP_RTOL * heating,
    )
    # Without the heating the same path would end at a measurably higher stress.
    cold, _peeq, _temperature = cube.adiabatic_radial_return(
        history["strain"], flow, dt=dt, initial_temperature=ROOM_TEMPERATURE_K
    )
    assert np.abs(cold[-1] - stress_ref[-1]).max() > 1.0e-2 * scale


@pytest.mark.parametrize("law", list(LAWS))
def test_quasi_static_heating_matches_adiabatic_reference(tmp_path, law):
    plastic, flow = LAWS[law]
    steps = 10
    raw = cube.quasi_static_config(
        tmp_path,
        cube.card(law, plastic, cp=CP, taylor_quinney=TAYLOR_QUINNEY),
        formulation="small_strain",
        top_strain=0.012,
        steps=steps,
    )
    history = cube.run(cube.build_manager(raw), steps)
    # The quasi-static strategy evaluates the constitutive rate with dt = 1 s, whatever the
    # step's time, so the reference does too: the rate factor sees edot = dp per step.
    _check(history, flow, dt=1.0)


@pytest.mark.parametrize("law", list(LAWS))
def test_explicit_heating_matches_adiabatic_reference(tmp_path, law):
    plastic, flow = LAWS[law]
    steps, dt = 40, 2.0e-8
    raw = cube.explicit_config(
        tmp_path,
        cube.card(law, plastic, cp=CP, taylor_quinney=TAYLOR_QUINNEY),
        formulation="small_strain",
        velocity=25.0,
        dt=dt,
        steps=steps,
    )
    history = cube.run(cube.build_manager(raw), steps)
    _check(history, flow, dt=dt)
