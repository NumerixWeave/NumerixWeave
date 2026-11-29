"""Generated-law cards on the staggered thermo-mechanical route (thermal PDE on).

One HEX8 cube pulled along z (``_helpers.generated_law_cube``) with Taylor-Quinney heating, a
conductivity and the staggered Fourier solve. Each generated card runs the same history as the
typed card whose law has the same formula, so temperature-dependent softening and the rate
factor are exercised through the thermal PDE:

- explicit dynamics: JohnsonCookGenerated against the typed JohnsonCook card;
- quasi-static (iterated stagger): SwiftVoce without the Swift term, with its rate and thermal
  factors, against the typed VoceHardening card.

Stress, PEEQ and the Gauss-point temperature agree to rtol 1e-10.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import generated_law_cube as cube

from tifem.Sim_managers.config.predicates import ROOM_TEMPERATURE_K

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

CP = 4.6  # [J/(kg K)], small so the heating is tens of kelvin
_THERMAL_SOLVER = {
    "type": "implicit",
    "linear_solver": "cg",
    "preconditioner": "diagonal",
    "rtol": 1e-13,
    "maxiter": 2000,
}

JOHNSON_COOK_GENERATED = {
    "A": 300.0e6,
    "B": 400.0e6,
    "n_JC": 0.5,
    "C_JC": 0.02,
    "m_JC": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
    "edot_ref": 1.0,
}
JOHNSON_COOK = {
    "A": 300.0e6,
    "B": 400.0e6,
    "n": 0.5,
    "C": 0.02,
    "m": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
    "edot0": 1.0,
}
SWIFT_VOCE = {
    "sigma0": 300.0e6,
    "Q_inf": 150.0e6,
    "b": 12.0,
    "edot0": 1.0,
    "m": 0.02,
    "alpha": 1.0e-3,
    "T_ref": 293.0,
}
VOCE = dict(SWIFT_VOCE)


def _with_thermal_pde(raw):
    raw["physics"]["thermal"] = {
        "enabled": True,
        "coupling": "staggered",
        "initial_temperature": ROOM_TEMPERATURE_K,
    }
    raw["solver"]["thermal"] = dict(_THERMAL_SOLVER)
    raw["materials"][0]["Thermal"] = {"conductivity": 45.0}
    return raw


def _card(law, plastic):
    return cube.card(law, plastic, cp=CP, taylor_quinney=0.9)


def _compare(generated, typed):
    heating = typed["temperature"][-1].min() - ROOM_TEMPERATURE_K
    assert typed["peeq"][-1].min() > 5.0e-3 and heating > 10.0
    for key in ("strain", "stress", "peeq", "temperature"):
        scale = np.abs(typed[key]).max()
        np.testing.assert_allclose(
            generated[key], typed[key], rtol=1e-10, atol=1e-12 * scale, err_msg=key
        )


def test_explicit_johnson_cook_generated_runs_like_typed_johnson_cook(tmp_path):
    steps = 40
    histories = {}
    for law, plastic in (
        ("JohnsonCookGenerated", JOHNSON_COOK_GENERATED),
        ("JohnsonCook", JOHNSON_COOK),
    ):
        raw = cube.explicit_config(
            tmp_path / law,
            _card(law, plastic),
            formulation="small_strain",
            velocity=25.0,
            dt=2.0e-8,
            steps=steps,
        )
        manager = cube.build_manager(_with_thermal_pde(raw))
        assert type(manager.strategy).__name__ == "StaggeredMultiPhysicsStrategy"
        histories[law] = cube.run(manager, steps)
    _compare(histories["JohnsonCookGenerated"], histories["JohnsonCook"])


def test_quasi_static_swift_voce_runs_like_typed_voce(tmp_path):
    steps = 10
    histories = {}
    for law, plastic in (("SwiftVoce", SWIFT_VOCE), ("VoceHardening", VOCE)):
        raw = cube.quasi_static_config(
            tmp_path / law,
            _card(law, plastic),
            formulation="small_strain",
            top_strain=0.012,
            steps=steps,
        )
        manager = cube.build_manager(_with_thermal_pde(raw))
        assert type(manager.strategy).__name__ == "StaggeredMultiPhysicsStrategy"
        histories[law] = cube.run(manager, steps)
    _compare(histories["SwiftVoce"], histories["VoceHardening"])
