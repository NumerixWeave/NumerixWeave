"""Forward-Euler damage subcycling: config gate, step sizing, sub-sweep count, increment cap.

The host-side controller of ``ExplicitForwardEulerPFFStrategy`` with
``solver.time.damage_subcycling`` on, exercised without a Taichi program: the step is the
smallest of the mechanical limit, ``max_substeps`` times the stable damage step and the
damage-increment cap; a step that raised the damage by more than ``max_damage_increment``
shortens the next one in proportion, and the cap relaxes by at most a factor of 2 per step.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import DamageSubcyclingConfig, SimConfig
from tifem.Sim_managers.strategies._pf_helper import SHEAR, SPALL
from tifem.Sim_managers.strategies.checkpoint import CheckpointManager
from tifem.Sim_managers.strategies.explicit_forward_euler_pff import (
    ExplicitForwardEulerPFFStrategy,
    _ReactionDriver,
)


def _config(approach: str = "explicit", subcycling: dict | None = None) -> dict:
    return {
        "name": "subcycling",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "solver_approach": approach,
                "pf_viscosity": 1e-6,
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "b", "components": ["z"], "value": 0.0}
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": "auto", "damage_subcycling": subcycling or {}},
            "mechanical": {"type": "explicit_central_diff"},
        },
    }


def test_subcycling_is_off_by_default():
    block = SimConfig.model_validate(_config()).solver.time.damage_subcycling
    assert block == DamageSubcyclingConfig()
    assert block.enabled is False


def test_subcycling_validates_on_the_forward_euler_route():
    block = SimConfig.model_validate(
        _config(subcycling={"enabled": True, "max_substeps": 8, "max_damage_increment": 0.1})
    ).solver.time.damage_subcycling
    assert (block.enabled, block.max_substeps, block.max_damage_increment) == (True, 8, 0.1)


def test_subcycling_is_refused_off_the_forward_euler_route():
    with pytest.raises(ValidationError, match="damage_subcycling"):
        SimConfig.model_validate(_config("history", {"enabled": True}))


@pytest.mark.parametrize(
    "block", [{"max_substeps": 0}, {"max_damage_increment": 0.0}, {"max_damage_increment": 1.5}]
)
def test_subcycling_keys_are_bounded(block):
    with pytest.raises(ValidationError):
        DamageSubcyclingConfig(**block)


def _strategy(*, dt_base=1.0e-9, max_substeps=4, limit=0.05, drivers=()):
    strategy = ExplicitForwardEulerPFFStrategy.__new__(ExplicitForwardEulerPFFStrategy)
    strategy._subcycling = SimpleNamespace(
        enabled=True, max_substeps=max_substeps, max_damage_increment=limit
    )
    strategy._dt_base = dt_base
    strategy._cfl_factor = 0.5
    strategy._step_count = 0
    strategy._reaction_drivers = tuple(drivers)
    return strategy


def _driver(k2, *, scale=1.0, dt_diff=None, tag=SPALL):
    return _ReactionDriver([k2], scale, 0.0, dt_diff, tag)


def test_step_is_the_mechanical_limit_when_the_damage_allows_it():
    # Damage step 1e-9 / 4 x 4 sub-sweeps reaches the mechanical limit.
    strategy = _strategy(drivers=[_driver(0.0, dt_diff=0.5e-9)])
    assert strategy._subcycled_dt() == 1.0e-9
    assert strategy._last_subcycle[1] == "mechanical limit"
    assert strategy._subcycle_dt_damage == 0.5e-9
    assert strategy._substep_count(1.0e-9, strategy._subcycle_dt_damage) == 2


def test_step_is_capped_at_max_substeps_damage_steps():
    # lambda_reac = 1e10 1/s, dt_diff = 1e-10, 2 cfl = 1: bound = 1e-10 / (1 + 1) = 5e-11.
    strategy = _strategy(drivers=[_driver(1.0e10, dt_diff=1.0e-10), _driver(0.0, tag=SHEAR)])
    dt = strategy._subcycled_dt()
    assert dt == pytest.approx(4 * 5.0e-11, rel=1e-14)
    assert strategy._last_subcycle[1].startswith("max_substeps x damage step")
    assert strategy._substep_count(dt, strategy._subcycle_dt_damage) == 4
    assert [bound[2] for bound in strategy._last_dt_bounds[1]] == pytest.approx([5e-11, math.inf])


def test_step_respects_the_damage_increment_cap():
    strategy = _strategy(drivers=[_driver(0.0, dt_diff=0.5e-9)])
    strategy._subcycle_dt_cap = 3.0e-10
    assert strategy._subcycled_dt() == 3.0e-10
    assert strategy._last_subcycle[1] == "damage-increment cap"


def test_dt_floor_reads_max_substeps_damage_steps():
    """A sub-step below the floor is fine while max_substeps of them clear it."""
    from tifem.Sim_managers.strategies.base import ExplicitDtCollapse

    # bound = 5e-11 (as above); floor = 1e-2 x 1e-9 = 1e-11.
    strategy = _strategy(max_substeps=4, drivers=[_driver(1.0e10, dt_diff=1.0e-10)])
    strategy._time = 0.0
    strategy._min_dt_ratio, strategy._dt_initial = 1.0e-2, 1.0e-9
    strategy._dt_floor = 1.0e-11
    assert strategy._subcycled_dt() == pytest.approx(2.0e-10, rel=1e-14)
    # floor 3e-10 > 4 x 5e-11: the run stops, naming the bound and the sub-step.
    strategy._dt_floor = 3.0e-10
    with pytest.raises(ExplicitDtCollapse) as err:
        strategy._subcycled_dt()
    message = str(err.value)
    assert "(governing bound: Phi reaction (K2 = 1.000e+10)) fell to 2.000e-10 s" in message
    assert "max_substeps = 4 times the damage sub-step 5.000e-11 s" in message


def test_sub_sweep_count_keeps_each_sub_step_stable():
    strategy = _strategy()
    assert strategy._substep_count(1.0, math.inf) == 1
    assert strategy._substep_count(1.0, 1.0) == 1
    assert strategy._substep_count(1.0, 0.3) == 4
    # An event-absorbed step a hair above N stable sub-steps keeps N.
    assert strategy._substep_count(3.0 * (1.0 + 1e-9), 1.0) == 3
    assert strategy._substep_count(3.01, 1.0) == 4


def test_increment_cap_stays_off_below_the_limit():
    strategy = _strategy()
    for increase in (0.0, 0.01, 0.05):
        strategy._update_increment_cap(1.0e-9, increase)
        assert strategy._subcycle_dt_cap is None


def test_increment_cap_shortens_the_next_step_in_proportion_then_relaxes():
    strategy = _strategy(limit=0.05)
    strategy._update_increment_cap(1.0e-9, 0.2)
    assert strategy._subcycle_dt_cap == pytest.approx(0.25e-9, rel=1e-14)
    # Below the limit: proportional prediction, growth at most 2 per step.
    strategy._update_increment_cap(0.25e-9, 0.04)
    assert strategy._subcycle_dt_cap == pytest.approx(0.3125e-9, rel=1e-14)
    strategy._update_increment_cap(0.3125e-9, 0.001)
    assert strategy._subcycle_dt_cap == pytest.approx(0.625e-9, rel=1e-14)
    # Dropped once it reaches the mechanical limit.
    strategy._update_increment_cap(0.625e-9, 0.0)
    assert strategy._subcycle_dt_cap is None


def test_owned_grouped_route_is_refused():
    strategy = _strategy()
    strategy._owned_pf_op = object()
    with pytest.raises(ValueError, match="grouped per-material"):
        strategy._check_subcycling_route()


def test_subcycling_checkpoint_controls_accept_null_and_zero_tangents():
    controls = {
        "_dt_base": 1.0e-9,
        "_subcycle_dt_cap": None,
        "_subcycle_k2_spall": None,
        "_subcycle_k2_shear": None,
    }
    saved = {
        "controls": {
            "_dt_base": 1.0e-9,
            "_subcycle_dt_cap": None,
            "_subcycle_k2_spall": 0.0,
            "_subcycle_k2_shear": 2.5e9,
        }
    }
    assert CheckpointManager._validate_controls(saved, 2, controls) == saved["controls"]
    saved["controls"]["_subcycle_k2_spall"] = -1.0
    with pytest.raises(ValueError, match="_subcycle_k2_spall"):
        CheckpointManager._validate_controls(saved, 2, controls)
    saved["controls"]["_subcycle_k2_spall"] = 0.0
    saved["controls"]["_subcycle_dt_cap"] = 0.0
    with pytest.raises(ValueError, match="_subcycle_dt_cap"):
        CheckpointManager._validate_controls(saved, 2, controls)
