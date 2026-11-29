"""``SolveStrategyBase`` abstractness and ``_emit``, and ``SolveStrategyOrchestrator`` dispatch."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy

import pytest

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.strategies import (
    MacroStrainStrategy,
    SolveStrategyBase,
    SolveStrategyOrchestrator,
    StepResult,
)


class _FakeOutputManager:
    def __init__(self, *, dump: bool) -> None:
        self._dump = dump
        self.dumps: list[tuple[int, dict]] = []

    def should_dump(self, step: int, time: float | None = None) -> bool:
        return self._dump

    def dump(self, step: int, fields: dict, grid=None, time: float = 0.0) -> None:
        self.dumps.append((step, fields))


class _SmokeStrategy(SolveStrategyBase):
    def execute(self) -> Iterator[StepResult]:
        yield StepResult(step=0, time=0.0, fields={"stress": 1.0})


def test_strategy_base_cannot_be_instantiated_without_execute() -> None:
    with pytest.raises(TypeError, match="execute"):
        SolveStrategyBase()  # type: ignore[abstract]


def test_emit_passes_the_step_to_the_output_manager() -> None:
    mgr = _FakeOutputManager(dump=True)
    strat = _SmokeStrategy(output_manager=mgr)
    for result in strat.execute():
        strat._emit(result)
    assert mgr.dumps == [(0, {"stress": 1.0})]


def test_emit_honours_the_output_frequency_filter() -> None:
    mgr = _FakeOutputManager(dump=False)
    strat = _SmokeStrategy(output_manager=mgr)
    for result in strat.execute():
        strat._emit(result)
    assert mgr.dumps == []


def test_emit_is_a_no_op_without_an_output_manager() -> None:
    strat = _SmokeStrategy(output_manager=None)
    for result in strat.execute():
        strat._emit(result)  # must not raise


_BASE_CONFIG: dict = {
    "version": "1.0",
    "name": "test_sim",
    "grid": {"dims": (8, 8, 8), "spacing": 0.125},
    "materials": [
        {
            "id": 0,
            "type": "Elastic",
            "Elastic": {"E": 200e9, "nu": 0.3, "rho": 7800.0},
        }
    ],
    "microstructure": {
        "type": "random_spheres",
        "params": {
            "nphases": 2,
            "volume_fraction": 0.10,
            "r_min": 1.0,
            "r_max": 2.0,
            "seed": 7,
        },
    },
    "loading": {
        "control": "strain",
        "components": [
            {"field": "eps_xx", "value": 0.0},
            {"field": "eps_yy", "value": 0.0},
            {"field": "eps_zz", "value": 0.0},
            {"field": "eps_xy", "value": 0.0},
            {"field": "eps_yz", "value": 0.0},
            {"field": "eps_zx", "value": 0.0},
        ],
    },
    "solver": {
        "time": {"total": 1.0, "n_steps": 10, "dt": 0.1},
        "fft": {"backend": "pytorch"},
        "mechanical": {"linear_solver": "cg"},
    },
}


def _build(control: str, *, damage_model: str = "none") -> SimConfig:
    cfg = deepcopy(_BASE_CONFIG)
    cfg["loading"]["control"] = control
    cfg["physics"] = {"damage": {"enabled": damage_model != "none", "model": damage_model}}
    if damage_model != "none":
        cfg["solver"]["damage"] = {"phi_solver": {"type": "fista"}}
    return SimConfig.model_validate(cfg)


@pytest.mark.parametrize("damage_model", ["none", "phase_field"])
def test_strain_control_dispatches_to_macro_strain(damage_model: str) -> None:
    strat = SolveStrategyOrchestrator.build(_build("strain", damage_model=damage_model))
    assert isinstance(strat, MacroStrainStrategy)
    assert strat.analysis_type == "quasi_static"
    assert strat.damage_model == damage_model
    assert strat.damage_enabled is (damage_model != "none")


@pytest.mark.parametrize("control", ["stress", "mixed", "displacement"])
def test_stub_controls_raise_not_implemented(control: str) -> None:
    with pytest.raises(NotImplementedError, match=r"is not implemented"):
        SolveStrategyOrchestrator.build(_build(control))
