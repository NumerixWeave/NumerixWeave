"""The tipf config carries the run-level ``allow_experimental`` opt-in.

The wiring is checked on a ``SimConfig`` subclass that adds one marked field; the subclass
inherits the root validator unchanged. The run warning and ``run_metadata.json`` are checked on
a manager whose strategy is stubbed, so no Taichi kernel is compiled.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import Field, ValidationError

from nw_capabilities.experimental import (
    ExperimentalOptionWarning,
    experimental_field,
    experimental_options_in_use,
)
from tipf.Sim_managers.config.schema import SimConfig
from tisolvers.block_fallback import BlockFallback

DEMO = Path(__file__).resolve().parents[5] / (
    "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml"
)
#: A model with a concentration field.
KKS_DEMO = DEMO.parents[1] / "01a_three_phase_liquid_layer_gb_2d/config.yaml"


class _ConfigWithMarkedOption(SimConfig):
    trial_knob: bool = Field(default=False, json_schema_extra=experimental_field())


def _raw(**extra: Any) -> dict[str, Any]:
    raw = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    raw.update(extra)
    return raw


def test_shipped_config_has_no_experimental_options_and_needs_no_flag() -> None:
    cfg = SimConfig.model_validate(_raw())
    assert cfg.allow_experimental is False
    assert experimental_options_in_use(cfg) == ()


def test_marked_option_without_opt_in_fails_naming_the_path() -> None:
    with pytest.raises(ValidationError) as caught:
        _ConfigWithMarkedOption.model_validate(_raw(trial_knob=True))
    message = str(caught.value)
    assert "trial_knob" in message
    assert "allow_experimental: true" in message


def test_marked_option_with_opt_in_validates() -> None:
    cfg = _ConfigWithMarkedOption.model_validate(_raw(trial_knob=True, allow_experimental=True))
    assert experimental_options_in_use(cfg) == ("trial_knob",)


def test_opt_in_with_nothing_experimental_is_accepted_silently() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalOptionWarning)
        cfg = SimConfig.model_validate(_raw(allow_experimental=True))
    assert experimental_options_in_use(cfg) == ()


def _run(cfg: SimConfig, directory: Path) -> list:
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    manager = object.__new__(UnifiedSimManager)
    manager.cfg = cfg
    manager._output_dir = directory
    manager._strategy = SimpleNamespace(step=lambda step: None)
    manager._viz_output_manager = SimpleNamespace(prepare=lambda: None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # The stub strategy returns no StepResult, so run() stops at the handoff step;
        # the experimental options are recorded before the first step.
        with pytest.raises(TypeError, match="StepResult"):
            manager.run()
    return [w for w in caught if issubclass(w.category, ExperimentalOptionWarning)]


def test_run_with_experimental_options_warns_once_and_writes_metadata(tmp_path: Path) -> None:
    cfg = _ConfigWithMarkedOption.model_validate(_raw(trial_knob=True, allow_experimental=True))
    caught = _run(cfg, tmp_path)
    assert len(caught) == 1
    assert "trial_knob" in str(caught[0].message)
    metadata = json.loads((tmp_path / "run_metadata.json").read_text())
    assert metadata["experimental_options"] == ["trial_knob"]


def test_run_without_experimental_options_neither_warns_nor_writes(tmp_path: Path) -> None:
    assert _run(SimConfig.model_validate(_raw()), tmp_path) == []
    assert not (tmp_path / "run_metadata.json").exists()


def _implicit(concentration_update: str, demo: Path = KKS_DEMO, **extra: Any) -> dict[str, Any]:
    raw = yaml.safe_load(demo.read_text(encoding="utf-8"))
    implicit = {"concentration_update": concentration_update}
    raw.update(solver={"kind": "implicit_fd", "implicit": implicit}, **extra)
    return raw


@pytest.mark.parametrize("value", ["subcycled", "linearly_implicit"])
def test_concentration_updates_need_a_model_with_a_concentration(value: str) -> None:
    with pytest.raises(ValidationError, match="needs a model with a concentration field"):
        SimConfig.model_validate(_implicit(value, DEMO, allow_experimental=True))
    SimConfig.model_validate(_implicit("explicit", DEMO))


def test_linearly_implicit_concentration_update_needs_the_opt_in() -> None:
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(_implicit("linearly_implicit"))
    message = str(caught.value)
    assert "solver.implicit.concentration_update='linearly_implicit'" in message
    assert "allow_experimental: true" in message
    cfg = SimConfig.model_validate(_implicit("linearly_implicit", allow_experimental=True))
    assert experimental_options_in_use(cfg) == (
        "solver.implicit.concentration_update='linearly_implicit'",
    )


def test_the_staggered_fallback_is_refused_by_name() -> None:
    raw = _implicit("explicit", allow_experimental=True)
    raw["solver"]["implicit"]["fallback"] = {"kind": "none"}
    fallback = SimConfig.model_validate(raw).solver.implicit.fallback
    assert fallback.settings() == BlockFallback()

    raw["solver"]["implicit"]["fallback"] = {"kind": "staggered"}
    with pytest.raises(ValidationError, match="the concentration follows after it") as caught:
        SimConfig.model_validate(raw)
    assert caught.value.errors()[0]["loc"] == ("solver", "implicit", "fallback")

    raw["solver"]["implicit"]["fallback"] = {"resume": 1.0}
    with pytest.raises(ValidationError, match=r"resume must be in \[0, 1\)"):
        SimConfig.model_validate(raw)


def test_the_default_fallback_needs_no_opt_in() -> None:
    raw = _implicit("explicit")
    raw["solver"]["implicit"]["fallback"] = {"kind": "none"}
    assert experimental_options_in_use(SimConfig.model_validate(raw)) == ()


@pytest.mark.parametrize("value", ["explicit", "subcycled"])
def test_stable_concentration_updates_need_no_opt_in(value: str) -> None:
    cfg = SimConfig.model_validate(_implicit(value))
    assert experimental_options_in_use(cfg) == ()
