"""The kinked-velocity warning of undamped implicit dynamics.

A velocity Dirichlet value whose rate jumps inside the run (a linear velocity ramp that then
holds, a delayed ramp, a tabular corner) makes the average-acceleration step swing the
acceleration of those DOFs to either side of the new rate every step. The warning fires for
gamma = 1/2 only; a cosine ramp, a ramp that ends at or after the run end, a constant value,
gamma > 1/2 and explicit dynamics stay silent. A displacement history whose rate jumps inside
the run (its velocity has a kink) warns the same way: the Newmark velocity of those DOFs
alternates and their acceleration grows. A displacement already moving at t = 0 is left to the
inconsistent-start warning.
"""

import copy
import warnings

import pytest

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.bc_factory import TimeDependentBC
from tifem.Sim_managers.strategies._initial_state import (
    PrescribedVelocityKinkWarning,
    _velocity_rate_kinks,
    warn_velocity_kinks_implicit,
)

_TOTAL = 1.0

_BASE = {
    "name": "velocity_kink",
    "mesh": {"file": "unused.inp", "element_type": "hex8"},
    "physics": {"mechanics": {"analysis_type": "implicit_dynamic"}},
    "materials": [
        {
            "id": 0,
            "regions": [0],
            "type": "Elastic",
            "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": 7850.0},
        }
    ],
    "boundary_conditions": {
        "dirichlet": [{"field": "displacement", "region": "bottom", "value": 0.0}],
    },
    "solver": {"time": {"total": _TOTAL, "dt": 0.01}, "mechanical": {"type": "newton_krylov"}},
}


def _config(value, *, analysis="implicit_dynamic", gamma=0.5, field="velocity"):
    raw = copy.deepcopy(_BASE)
    raw["physics"]["mechanics"]["analysis_type"] = analysis
    if analysis == "explicit_dynamic":
        raw["solver"]["mechanical"] = {"type": "explicit_central_diff"}
    raw["solver"]["newmark"] = {"beta": (gamma + 0.5) ** 2 / 4.0, "gamma": gamma}
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": field, "region": "top", "components": ["z"], "value": value}
    )
    return SimConfig.model_validate(raw)


def _ramp(t_start, t_end, kind="ramp"):
    return {"type": kind, "start": 0.0, "end": 2.0, "t_start": t_start, "t_end": t_end}


@pytest.mark.parametrize(
    ("value", "kinks"),
    [
        (_ramp(0.0, 0.5), [0.5]),
        (_ramp(0.2, 0.5), [0.2, 0.5]),
        (_ramp(0.0, 1.0), []),
        (_ramp(0.0, 0.5, "cosine_ramp"), []),
        (
            {"type": "tabular", "table": [[0.0, 0.0], [0.3, 1.0], [0.6, 3.0], [2.0, 3.0]]},
            [0.3, 0.6],
        ),
        ({"type": "tabular", "table": [[0.0, 0.0], [0.3, 1.0], [0.6, 2.0]]}, [0.6]),
    ],
    ids=[
        "ramp_then_hold",
        "delayed_ramp",
        "ramp_to_run_end",
        "cosine_ramp",
        "tabular_corners",
        "tabular_straight_then_hold",
    ],
)
def test_velocity_rate_kinks(value, kinks):
    tbc = TimeDependentBC.from_config(_config(value).boundary_conditions.dirichlet[1].value)
    assert _velocity_rate_kinks(tbc, _TOTAL) == pytest.approx(kinks)


def test_linear_velocity_ramp_then_hold_warns_once():
    with pytest.warns(PrescribedVelocityKinkWarning, match="'top' whose rate jumps") as record:
        assert warn_velocity_kinks_implicit(_config(_ramp(0.0, 0.5)))
    assert len(record) == 1


@pytest.mark.parametrize(
    "options",
    [
        {"value": _ramp(0.0, 0.5, "cosine_ramp")},
        {"value": _ramp(0.0, 1.0)},
        {"value": 3.0},
        {"value": _ramp(0.0, 0.5), "gamma": 0.6},
        {"value": _ramp(0.0, 0.5), "analysis": "explicit_dynamic"},
        {"value": _ramp(0.0, 0.5, "cosine_ramp"), "field": "displacement"},
        {"value": _ramp(0.0, 1.0), "field": "displacement"},
    ],
    ids=[
        "cosine_ramp",
        "ramp_to_run_end",
        "constant",
        "dissipative",
        "explicit",
        "displacement_cosine_ramp",
        "displacement_ramp_to_run_end",
    ],
)
def test_smooth_or_damped_velocity_does_not_warn(options):
    value = options.pop("value")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PrescribedVelocityKinkWarning)
        assert not warn_velocity_kinks_implicit(_config(value, **options))


@pytest.mark.parametrize(
    "value",
    [_ramp(0.0, 0.5), _ramp(0.2, 0.5)],
    ids=["ramp_then_hold", "delayed_ramp"],
)
def test_kinked_displacement_history_warns_once(value):
    with pytest.warns(
        PrescribedVelocityKinkWarning, match="a displacement on 'top' whose rate"
    ) as record:
        assert warn_velocity_kinks_implicit(_config(value, field="displacement"))
    assert len(record) == 1
    assert "acceleration grows every step" in str(record[0].message)


def test_kinked_velocity_and_displacement_share_one_warning():
    raw = _config(_ramp(0.0, 0.5)).model_dump()
    raw["boundary_conditions"]["dirichlet"].append(
        {
            "field": "displacement",
            "region": "bottom_x",
            "components": ["x"],
            "value": _ramp(0.0, 0.4),
        }
    )
    with pytest.warns(PrescribedVelocityKinkWarning) as record:
        assert warn_velocity_kinks_implicit(SimConfig.model_validate(raw))
    assert len(record) == 1
    message = str(record[0].message)
    assert "a velocity on 'top'" in message and "a displacement on 'bottom_x'" in message
