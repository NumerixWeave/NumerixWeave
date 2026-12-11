"""A Dirichlet entry must be one a solver of the configured run applies.

The boundary factory builds a constraint for every entry, so an entry no solver reads would
be dropped without notice: ``SimConfig`` refuses it. ``displacement`` needs mechanics,
``velocity`` a dynamic analysis, ``temperature`` the thermal PDE; ``phase_field`` is never
applied (every phase-field solve has natural boundaries).
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig

_BASE: dict[str, Any] = {
    "name": "dirichlet_fields",
    "mesh": {"file": "unused.inp", "element_type": "hex8"},
    "physics": {"mechanics": {"analysis_type": "quasi_static"}},
    "materials": [
        {
            "id": 0,
            "regions": [0],
            "type": "Elastic",
            "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": 7850.0},
            "Thermal": {"specific_heat": 460.0, "conductivity": 45.0},
        }
    ],
    "boundary_conditions": {
        "dirichlet": [
            {"field": "displacement", "region": "bottom", "value": 0.0},
        ]
    },
    "solver": {
        "time": {"total": 1.0e-6, "dt": 1.0e-8},
        "mechanical": {"type": "newton_krylov"},
    },
}

_THERMAL = {"enabled": True, "coupling": "staggered", "initial_temperature": 293.15}
_THERMAL_SOLVER = {"type": "implicit", "linear_solver": "cg", "preconditioner": "diagonal"}


def _config(entry=None, *, analysis="quasi_static", thermal=False, mechanics=True):
    raw = copy.deepcopy(_BASE)
    raw["physics"]["mechanics"]["analysis_type"] = analysis
    if analysis == "explicit_dynamic":
        raw["solver"]["mechanical"] = {"type": "explicit_central_diff"}
    if not mechanics:
        raw["physics"]["mechanics"]["enabled"] = False
        raw["boundary_conditions"]["dirichlet"] = []
    if thermal:
        raw["physics"]["thermal"] = dict(_THERMAL)
        raw["solver"]["thermal"] = dict(_THERMAL_SOLVER)
    if entry is not None:
        raw["boundary_conditions"]["dirichlet"].append(entry)
    return raw


_VELOCITY = {"field": "velocity", "region": "top", "components": ["z"], "value": 1.0}
_TEMPERATURE = {"field": "temperature", "region": "top", "value": 400.0}
_PHASE = {"field": "phase_field", "region": "top", "value": 1.0}
_DISPLACEMENT = {"field": "displacement", "region": "top", "components": ["z"], "value": 1e-3}


@pytest.mark.parametrize(
    ("entry", "options"),
    [
        (_DISPLACEMENT, {}),
        (_VELOCITY, {"analysis": "explicit_dynamic"}),
        (_VELOCITY, {"analysis": "implicit_dynamic"}),
        (_TEMPERATURE, {"thermal": True}),
        (_TEMPERATURE, {"thermal": True, "mechanics": False}),
    ],
    ids=[
        "displacement",
        "velocity_explicit",
        "velocity_implicit",
        "temperature_thermal",
        "temperature_thermal_only",
    ],
)
def test_applied_dirichlet_fields_validate(entry, options):
    SimConfig.model_validate(_config(entry, **options))


@pytest.mark.parametrize(
    ("entry", "options", "reason"),
    [
        (_VELOCITY, {}, "a quasi-static solve has no velocity; prescribe the displacement"),
        (_TEMPERATURE, {}, "it is applied by the thermal solve only"),
        (_TEMPERATURE, {"analysis": "explicit_dynamic"}, "applied by the thermal solve only"),
        (_PHASE, {}, "it is applied by the phase-field solve only"),
        (_PHASE, {"analysis": "explicit_dynamic"}, "applied by the phase-field solve only"),
        (_DISPLACEMENT, {"thermal": True, "mechanics": False}, "physics.mechanics is disabled"),
        (_VELOCITY, {"thermal": True, "mechanics": False}, "physics.mechanics is disabled"),
    ],
    ids=[
        "velocity_quasi_static",
        "temperature_without_thermal",
        "temperature_explicit_without_thermal",
        "phase_field",
        "phase_field_explicit",
        "displacement_without_mechanics",
        "velocity_without_mechanics",
    ],
)
def test_unapplied_dirichlet_field_is_refused(entry, options, reason):
    raw = _config(entry, **options)
    index = len(raw["boundary_conditions"]["dirichlet"]) - 1
    with pytest.raises(ValidationError, match=reason) as err:
        SimConfig.model_validate(raw)
    assert f"dirichlet[{index}] (field '{entry['field']}', region 'top') would be ignored" in str(
        err.value
    )


def _phase_damage(raw, pf_type="spall"):
    raw["physics"]["damage"] = {
        "enabled": True,
        "model": "phase_field",
        "solver_approach": "history",
        "pf_type": pf_type,
    }
    params = {
        "Gc": 1.0,
        "ell": 1.0e-3,
        "a1": 1.0,
        "a2": 0.0,
        "kappa": 1.0e-8,
        "xi": 1,
        "eta_d": 1.0e-6,
    }
    if pf_type == "coupled":
        params = {"asb": params, "spall": params}
    raw["materials"][0]["PF_model"] = {"pf_type": pf_type, "params": params}
    # the canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
    raw["allow_pfczm_nonconvex_onset"] = True
    return raw


def test_phase_field_entry_validates_with_phase_field_damage():
    """The phase solve of a single-driver phase-field run applies the entry."""
    ramp = {"type": "ramp", "start": 0.0, "end": 1.0, "t_start": 0.0, "t_end": 1.0e-6}
    for value in (0.0, 1.0, ramp):
        SimConfig.model_validate(_phase_damage(_config({**_PHASE, "value": value})))


@pytest.mark.parametrize("field", ["phase_field", "phase_field_shear"])
def test_phase_entries_validate_on_both_coupled_fields(field):
    """``phase_field`` names the spall field of a coupled run, ``phase_field_shear`` its shear field."""
    SimConfig.model_validate(_phase_damage(_config({**_PHASE, "field": field}), "coupled"))


@pytest.mark.parametrize(
    ("entry", "pf_type", "reason"),
    [
        ({**_PHASE, "value": 1.2}, "spall", r"its values must lie in \[0, 1\]"),
        (
            {**_PHASE, "value": {"type": "cyclic", "frequency": 1.0, "amplitude": 0.5}},
            "spall",
            r"its values must lie in \[0, 1\]",
        ),
        (
            {**_PHASE, "field": "phase_field_shear"},
            "spall",
            "only pf_type='coupled' has a shear phase field",
        ),
        (
            {**_PHASE, "field": "phase_field_shear", "value": -0.1},
            "coupled",
            r"its values must lie in \[0, 1\]",
        ),
    ],
    ids=["above_one", "unbounded_history", "shear_single_driver", "shear_below_zero"],
)
def test_phase_field_entry_refusals_with_phase_field_damage(entry, pf_type, reason):
    with pytest.raises(ValidationError, match=reason):
        SimConfig.model_validate(_phase_damage(_config(entry), pf_type))


def test_velocity_entry_is_refused_with_zero_newmark_gamma():
    raw = _config(_VELOCITY, analysis="implicit_dynamic")
    raw["solver"]["newmark"] = {"beta": 0.25, "gamma": 0.0}
    with pytest.raises(ValidationError, match=r"solver\.newmark\.gamma = 0"):
        SimConfig.model_validate(raw)
