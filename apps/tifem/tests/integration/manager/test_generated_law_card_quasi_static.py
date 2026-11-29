"""Quasi-static runs of material cards that name a generated plasticity law.

Each card goes YAML-shaped dict -> ``SimConfig`` -> ``UnifiedSimManager`` and pulls one
HEX8 cube along z (``_helpers.generated_law_cube``).

- Small strain: the Gauss-point stress and PEEQ history equal an independent NumPy J2 radial
  return fed with the strain read from the nodal displacements, for SwiftVoce (Voce plus
  Swift terms) and ZerilliArmstrong (BCC, with the thermal-activation term at the retained
  Gauss-point temperature). The lateral faces are free, so the axial stress also equals the
  1-D uniaxial-stress solution ``E (eps - p) = R(p)``. Budget: ``RETURN_MAP_RTOL`` (the
  return map's relative residual tolerance).
- Total Lagrangian: a SwiftVoce card without the Swift term runs the same history as the
  typed ``VoceHardening`` card with the same flow stress, to rtol 1e-10.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers import generated_law_cube as cube
from scipy.optimize import brentq

from tifem.Sim_managers.config.predicates import ROOM_TEMPERATURE_K

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

TOP_STRAIN = 0.01
STEPS = 10

SWIFT_VOCE = {"sigma0": 300.0e6, "Q_inf": 150.0e6, "b": 12.0, "K": 400.0e6, "n": 0.4, "p0": 2.0e-3}
# BCC; C4 = 0 removes the rate coupling, so the flow stress is rate independent.
ZERILLI_ARMSTRONG = {
    "C0": 50.0e6,
    "C1": 900.0e6,
    "C2": 0.0,
    "C3": 3.0e-3,
    "C4": 0.0,
    "C5": 1.0e9,
    "n": 1.0,
}


def _swift_voce_flow(c):
    def flow(p):
        return (
            c["sigma0"]
            + c["Q_inf"] * (1.0 - math.exp(-c["b"] * p))
            + c["K"] * ((p + c["p0"]) ** c["n"] - c["p0"] ** c["n"])
        )

    return flow


def _zerilli_armstrong_flow(c, temperature):
    def flow(p):
        activation = math.exp(-c["C3"] * temperature)
        return c["C0"] + c["C1"] * activation + c["C5"] * max(p, 1.0e-12) ** c["n"]

    return flow


def _uniaxial_stress(strain_zz, flow):
    """Axial stress of the 1-D uniaxial-stress problem ``E (eps - p) = R(p)``, p >= 0."""
    out = []
    for eps in strain_zz:
        if cube.E_YOUNG * eps <= flow(0.0):
            out.append(cube.E_YOUNG * eps)
            continue
        p = brentq(lambda x, e=eps: cube.E_YOUNG * (e - x) - flow(x), 0.0, eps, xtol=1e-22)
        out.append(flow(p))
    return np.asarray(out)


def _run_small_strain(tmp_path, law, plastic):
    raw = cube.quasi_static_config(
        tmp_path,
        cube.card(law, plastic),
        formulation="small_strain",
        top_strain=TOP_STRAIN,
        steps=STEPS,
    )
    manager = cube.build_manager(raw)
    return cube.run(manager, STEPS)


@pytest.mark.parametrize(
    ("law", "plastic", "flow"),
    [
        ("SwiftVoce", SWIFT_VOCE, _swift_voce_flow(SWIFT_VOCE)),
        (
            "ZerilliArmstrong",
            ZERILLI_ARMSTRONG,
            _zerilli_armstrong_flow(ZERILLI_ARMSTRONG, ROOM_TEMPERATURE_K),
        ),
    ],
    ids=["SwiftVoce", "ZerilliArmstrong"],
)
def test_small_strain_history_equals_numpy_radial_return(tmp_path, law, plastic, flow):
    history = _run_small_strain(tmp_path, law, plastic)
    np.testing.assert_array_equal(history["temperature"], ROOM_TEMPERATURE_K)

    stress_ref, peeq_ref = cube.radial_return(history["strain"], flow)
    assert peeq_ref[0] == 0.0 and peeq_ref[-1] > 5.0e-3  # elastic first step, then plastic

    stress = history["stress"]  # (steps, nGP, 6)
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

    axial = _uniaxial_stress(history["strain"][:, 2], flow)
    np.testing.assert_allclose(
        stress[..., 2],
        np.broadcast_to(axial[:, None], stress[..., 2].shape),
        rtol=0.0,
        atol=cube.RETURN_MAP_RTOL * scale,
    )


def test_total_lagrangian_swift_voce_runs_like_typed_voce(tmp_path):
    voce = {k: SWIFT_VOCE[k] for k in ("sigma0", "Q_inf", "b")}
    histories = {}
    for law, plastic in (
        ("SwiftVoce", voce),
        ("VoceHardening", {**voce, "m": 0.0, "edot0": 1.0, "alpha": 0.0, "T_ref": 293.0}),
    ):
        raw = cube.quasi_static_config(
            tmp_path,
            cube.card(law, plastic),
            formulation="total_lagrangian",
            top_strain=TOP_STRAIN,
            steps=STEPS,
        )
        histories[law] = cube.run(cube.build_manager(raw), STEPS)

    generated, typed = histories["SwiftVoce"], histories["VoceHardening"]
    assert typed["peeq"][-1].min() > 5.0e-3
    for key in ("strain", "stress", "peeq"):
        scale = np.abs(typed[key]).max()
        np.testing.assert_allclose(generated[key], typed[key], rtol=1e-10, atol=1e-12 * scale)
