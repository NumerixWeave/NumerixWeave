"""Explicit-dynamics runs of material cards that name a generated plasticity law.

Each card goes YAML-shaped dict -> ``SimConfig`` -> ``UnifiedSimManager`` and drives the top
face of one HEX8 cube along z at a constant velocity (``_helpers.generated_law_cube``). The
lateral inertia makes the stress state triaxial, but it stays homogeneous.

- Small strain: the Gauss-point stress and PEEQ history equal an independent NumPy J2 radial
  return fed with the strain read from the nodal displacements, for SwiftVoce and
  ZerilliArmstrong (BCC, thermal-activation term at the retained Gauss-point temperature).
  Budget: ``RETURN_MAP_RTOL`` (the return map's relative residual tolerance).
- Total Lagrangian: the ZerilliArmstrong card runs the same history as the typed
  ``PowerLawSimp`` card with the same flow stress (``n = 1``, rate independent), to rtol 1e-10.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers import generated_law_cube as cube

from tifem.Sim_managers.config.predicates import ROOM_TEMPERATURE_K

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

DT = 2.0e-8  # [s], below the HEX8 P-wave limit EDGE / c ~ 1.7e-7 s
STEPS = 40
VELOCITY = 20.0  # [m/s]; 1.6 % axial strain after STEPS

SWIFT_VOCE = {"sigma0": 300.0e6, "Q_inf": 150.0e6, "b": 12.0, "K": 400.0e6, "n": 0.4, "p0": 2.0e-3}
ZERILLI_ARMSTRONG = {
    "C0": 50.0e6,
    "C1": 900.0e6,
    "C2": 0.0,
    "C3": 3.0e-3,
    "C4": 0.0,
    "C5": 1.0e9,
    "n": 1.0,
}


def _swift_voce_flow(p):
    c = SWIFT_VOCE
    return (
        c["sigma0"]
        + c["Q_inf"] * (1.0 - math.exp(-c["b"] * p))
        + c["K"] * ((p + c["p0"]) ** c["n"] - c["p0"] ** c["n"])
    )


def _zerilli_armstrong_static(temperature):
    c = ZERILLI_ARMSTRONG
    return c["C0"] + c["C1"] * math.exp(-c["C3"] * temperature)


def _zerilli_armstrong_flow(p):
    c = ZERILLI_ARMSTRONG
    return _zerilli_armstrong_static(ROOM_TEMPERATURE_K) + c["C5"] * max(p, 1.0e-12) ** c["n"]


def _run(tmp_path, law, plastic, formulation):
    raw = cube.explicit_config(
        tmp_path,
        cube.card(law, plastic),
        formulation=formulation,
        velocity=VELOCITY,
        dt=DT,
        steps=STEPS,
    )
    return cube.run(cube.build_manager(raw), STEPS)


@pytest.mark.parametrize(
    ("law", "plastic", "flow"),
    [
        ("SwiftVoce", SWIFT_VOCE, _swift_voce_flow),
        ("ZerilliArmstrong", ZERILLI_ARMSTRONG, _zerilli_armstrong_flow),
    ],
    ids=["SwiftVoce", "ZerilliArmstrong"],
)
def test_small_strain_history_equals_numpy_radial_return(tmp_path, law, plastic, flow):
    history = _run(tmp_path, law, plastic, "small_strain")
    np.testing.assert_array_equal(history["temperature"], ROOM_TEMPERATURE_K)
    np.testing.assert_allclose(
        history["strain"][:, 2], VELOCITY * DT * np.arange(1, STEPS + 1) / cube.EDGE, rtol=1e-12
    )

    stress_ref, peeq_ref = cube.radial_return(history["strain"], flow)
    assert peeq_ref[-1] > 5.0e-3

    stress = history["stress"]
    scale = np.abs(stress_ref).max()
    np.testing.assert_allclose(
        stress[..., :3],
        np.broadcast_to(stress_ref[:, None, :], stress[..., :3].shape),
        rtol=0.0,
        atol=cube.RETURN_MAP_RTOL * scale,
    )
    np.testing.assert_allclose(stress[..., 3:], 0.0, rtol=0.0, atol=cube.RETURN_MAP_RTOL * scale)
    np.testing.assert_allclose(
        history["peeq"],
        np.broadcast_to(peeq_ref[:, None], history["peeq"].shape),
        rtol=0.0,
        atol=cube.RETURN_MAP_RTOL * peeq_ref.max(),
    )


def test_total_lagrangian_zerilli_armstrong_runs_like_typed_power_law(tmp_path):
    power_law = {
        "sigma0": _zerilli_armstrong_static(ROOM_TEMPERATURE_K),
        "K": ZERILLI_ARMSTRONG["C5"],
        "n": 1.0,
    }
    generated = _run(tmp_path, "ZerilliArmstrong", ZERILLI_ARMSTRONG, "total_lagrangian")
    typed = _run(tmp_path, "PowerLawSimp", power_law, "total_lagrangian")
    assert typed["peeq"][-1].min() > 5.0e-3
    for key in ("strain", "stress", "peeq"):
        scale = np.abs(typed[key]).max()
        np.testing.assert_allclose(generated[key], typed[key], rtol=1e-10, atol=1e-12 * scale)
