"""Implicit-dynamics runs (Newmark average acceleration) of generated-law material cards.

One HEX8 cube pulled along z (``_helpers.generated_law_cube``); the motion stays homogeneous
with the consistent mass too, because the mass matrix couples no displacement components.

- Small strain: the SwiftVoce stress and PEEQ history equal an independent NumPy J2 radial
  return fed with the strain read from the nodal displacements (``RETURN_MAP_RTOL``).
- Total Lagrangian: the ZerilliArmstrong card (BCC, ``C4 = 0``) runs the same history as the
  typed PowerLawSimp card with the same flow stress at the retained temperature (rtol 1e-10).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers import generated_law_cube as cube

from tifem.Sim_managers.config.predicates import ROOM_TEMPERATURE_K

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

STEPS = 10
TOTAL = 2.0e-5  # [s]; about 120 P-wave transits of the cube
TOP_STRAIN = 0.01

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


def _run(tmp_path, law, plastic, formulation):
    raw = cube.quasi_static_config(
        tmp_path,
        cube.card(law, plastic),
        formulation=formulation,
        top_strain=TOP_STRAIN,
        steps=STEPS,
        analysis="implicit_dynamic",
        total=TOTAL,
    )
    return cube.run(cube.build_manager(raw), STEPS)


def test_small_strain_swift_voce_matches_numpy_radial_return(tmp_path):
    c = SWIFT_VOCE

    def flow(p):
        return (
            c["sigma0"]
            + c["Q_inf"] * (1.0 - math.exp(-c["b"] * p))
            + c["K"] * ((p + c["p0"]) ** c["n"] - c["p0"] ** c["n"])
        )

    history = _run(tmp_path, "SwiftVoce", SWIFT_VOCE, "small_strain")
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
    np.testing.assert_allclose(
        history["peeq"],
        np.broadcast_to(peeq_ref[:, None], history["peeq"].shape),
        rtol=0.0,
        atol=cube.RETURN_MAP_RTOL * peeq_ref.max(),
    )


def test_total_lagrangian_zerilli_armstrong_runs_like_typed_power_law(tmp_path):
    c = ZERILLI_ARMSTRONG
    power_law = {
        "sigma0": c["C0"] + c["C1"] * math.exp(-c["C3"] * ROOM_TEMPERATURE_K),
        "K": c["C5"],
        "n": 1.0,
    }
    generated = _run(tmp_path, "ZerilliArmstrong", ZERILLI_ARMSTRONG, "total_lagrangian")
    typed = _run(tmp_path, "PowerLawSimp", power_law, "total_lagrangian")
    assert typed["peeq"][-1].min() > 5.0e-3
    for key in ("strain", "stress", "peeq"):
        scale = np.abs(typed[key]).max()
        np.testing.assert_allclose(generated[key], typed[key], rtol=1e-10, atol=1e-12 * scale)
