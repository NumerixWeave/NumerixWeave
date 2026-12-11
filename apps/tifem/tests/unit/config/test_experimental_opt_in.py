"""Experimental tifem options need the run-level ``allow_experimental`` opt-in.

The run warning and ``run_metadata.json`` are checked on a manager whose strategy is stubbed,
so no Taichi kernel is compiled.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from _helpers.explicit_pf_bar import config as _config
from pydantic import ValidationError

from nw_capabilities.experimental import ExperimentalOptionWarning, experimental_options_in_use
from tifem.Sim_managers.config.schema import SimConfig

CRACK_NORMAL = "materials[0].PF_model.deviatoric_spall_closure='crack_normal'"


def test_marked_value_without_opt_in_fails_naming_the_path() -> None:
    with pytest.raises(ValidationError) as caught:
        SimConfig(**_config("crack_normal"))
    message = str(caught.value)
    assert CRACK_NORMAL in message
    assert "allow_experimental: true" in message


def test_marked_value_with_opt_in_validates_and_lists_the_path() -> None:
    cfg = SimConfig(**_config("crack_normal", opt_in=True))
    assert experimental_options_in_use(cfg) == (CRACK_NORMAL,)


def test_stable_values_of_the_same_field_need_no_flag() -> None:
    for closure in ("none", "mean_stress_unilateral"):
        cfg = SimConfig(**_config(closure))
        assert cfg.allow_experimental is False
        assert experimental_options_in_use(cfg) == ()


def test_opt_in_with_nothing_experimental_is_accepted_silently() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalOptionWarning)
        cfg = SimConfig(**_config(opt_in=True))
    assert experimental_options_in_use(cfg) == ()


def _run(cfg: SimConfig) -> list:
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    manager = object.__new__(UnifiedSimManager)
    manager.config = cfg
    manager.strategy = SimpleNamespace(execute=lambda: None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manager.run()
    return [w for w in caught if issubclass(w.category, ExperimentalOptionWarning)]


def test_run_with_experimental_options_warns_once_and_writes_metadata(tmp_path: Path) -> None:
    raw = _config("crack_normal", opt_in=True)
    raw["output"]["directory"] = str(tmp_path)
    caught = _run(SimConfig(**raw))
    assert len(caught) == 1
    assert CRACK_NORMAL in str(caught[0].message)
    metadata = json.loads((tmp_path / "run_metadata.json").read_text())
    assert metadata["experimental_options"] == [CRACK_NORMAL]
    assert metadata["config_name"] == "experimental_opt_in"


def test_run_without_experimental_options_neither_warns_nor_writes(tmp_path: Path) -> None:
    raw = _config()
    raw["output"]["directory"] = str(tmp_path)
    # the override would also be recorded in run_metadata.json: use an admissible law instead
    del raw["allow_pfczm_nonconvex_onset"]
    raw["materials"][0]["PF_model"]["params"].update({"a1": 2.0, "a2": -0.5})
    assert _run(SimConfig(**raw)) == []
    assert not (tmp_path / "run_metadata.json").exists()
