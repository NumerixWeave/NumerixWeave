"""SolveStrategyOrchestrator.create maps (analysis type, damage model, thermal, PF
solver approach) to a strategy class and rejects unsupported combinations."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tifem.Sim_managers import strategies
from tifem.Sim_managers.strategies import (
    ExplicitDynamicGTNStrategy,
    ExplicitDynamicPFFStrategy,
    ExplicitDynamicStrategy,
    ExplicitForwardEulerPFFStrategy,
    QuasiStaticStrategy,
    SolveStrategyOrchestrator,
    StaggeredMultiPhysicsStrategy,
)
from tifem.Sim_managers.strategies.single_physics import SinglePhysicsStrategy


def _make_config(
    *,
    analysis_type: str = "quasi_static",
    damage_model: str | None = None,
    damage_enabled: bool = False,
    thermal_enabled: bool = False,
    solver_approach: str | None = None,
) -> SimpleNamespace:
    damage = None
    if damage_enabled and damage_model:
        damage = SimpleNamespace(enabled=True, model=damage_model)
        if solver_approach is not None:
            damage.solver_approach = solver_approach

    return SimpleNamespace(
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(analysis_type=analysis_type),
            damage=damage,
            thermal=SimpleNamespace(enabled=True) if thermal_enabled else None,
        ),
        solver=SimpleNamespace(
            time=SimpleNamespace(total=1.0, dt=0.1, n_steps=10, cfl_factor=0.8, adaptive=False),
            mechanical=SimpleNamespace(type="newton_krylov", maxiter=50, rtol=1e-8, atol=1e-10),
            damage=None,
            thermal=None,
        ),
        output=SimpleNamespace(
            directory="/tmp/test_orch", frequency=100, fields=["displacement"], format="npy"
        ),
    )


def _make_components() -> SimpleNamespace:
    return SimpleNamespace(
        fe_operators={},
        time_bcs=[],
        solvers=SimpleNamespace(linear=None, nonlinear=None, damage=None, thermal=None),
        materials={},
    )


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        pytest.param({}, QuasiStaticStrategy, id="qs"),
        pytest.param(
            {"damage_model": "phase_field", "damage_enabled": True},
            QuasiStaticStrategy,
            id="qs-phase_field",
        ),
        pytest.param({"analysis_type": "explicit_dynamic"}, ExplicitDynamicStrategy, id="explicit"),
        pytest.param(
            {"analysis_type": "explicit_dynamic", "damage_model": "gtn", "damage_enabled": True},
            ExplicitDynamicGTNStrategy,
            id="explicit-gtn",
        ),
        pytest.param(
            {
                "analysis_type": "explicit_dynamic",
                "damage_model": "phase_field",
                "damage_enabled": False,
            },
            ExplicitDynamicStrategy,
            id="explicit-damage-disabled",
        ),
        pytest.param({"thermal_enabled": True}, StaggeredMultiPhysicsStrategy, id="qs-thermal"),
        pytest.param(
            {"analysis_type": "explicit_dynamic", "thermal_enabled": True},
            StaggeredMultiPhysicsStrategy,
            id="explicit-thermal",
        ),
        pytest.param(
            {
                "analysis_type": "explicit_dynamic",
                "damage_model": "phase_field",
                "damage_enabled": True,
                "thermal_enabled": True,
            },
            StaggeredMultiPhysicsStrategy,
            id="explicit-phase_field-thermal",
        ),
    ],
)
def test_strategy_selection(kwargs, expected):
    result = SolveStrategyOrchestrator.create(_make_config(**kwargs), _make_components())
    assert type(result) is expected


@pytest.mark.parametrize(
    "solver_approach, expected",
    [
        (None, ExplicitDynamicPFFStrategy),
        ("explicit", ExplicitForwardEulerPFFStrategy),
        ("history", ExplicitDynamicPFFStrategy),
        ("damage_solver", ExplicitDynamicPFFStrategy),
    ],
)
def test_explicit_phase_field_dispatches_on_solver_approach(solver_approach, expected):
    config = _make_config(
        analysis_type="explicit_dynamic",
        damage_model="phase_field",
        damage_enabled=True,
        solver_approach=solver_approach,
    )
    assert type(SolveStrategyOrchestrator.create(config, _make_components())) is expected


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param(
            {
                "analysis_type": "implicit_dynamic",
                "damage_model": "phase_field",
                "damage_enabled": True,
            },
            "Unsupported physics combination",
            id="implicit-phase_field",
        ),
        pytest.param(
            {"damage_model": "cohesive", "damage_enabled": True},
            "Unsupported physics",
            id="unknown-damage-model",
        ),
        pytest.param({"analysis_type": "unknown_type"}, "Supported", id="lists-supported"),
    ],
)
def test_unsupported_combination_raises(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SolveStrategyOrchestrator.create(_make_config(**kwargs), _make_components())


def test_supported_combinations_match_the_strategy_map():
    combos = SolveStrategyOrchestrator.supported_combinations()
    expected = sorted(
        SolveStrategyOrchestrator._STRATEGY_MAP.keys(), key=lambda x: (x[0], x[1] or "")
    )
    assert combos == expected
    assert ("quasi_static", None) in combos
    assert ("explicit_dynamic", "phase_field") in combos
    assert ("explicit_dynamic", "gtn") in combos


def test_quasi_static_routes_never_reach_single_physics_strategy():
    for (analysis_type, _damage), cls in SolveStrategyOrchestrator._STRATEGY_MAP.items():
        assert cls is not SinglePhysicsStrategy
        if analysis_type == "quasi_static":
            assert issubclass(cls, QuasiStaticStrategy)
    assert "SinglePhysicsStrategy" not in strategies.__all__
