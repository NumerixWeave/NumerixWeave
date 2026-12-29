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


@pytest.mark.parametrize("counters_fail", [False, True])
def test_a_failed_run_keeps_its_error_and_records_its_counters(
    tmp_path: Path, counters_fail: bool
) -> None:
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    def execute() -> None:
        raise ArithmeticError("the run failed")

    def run_counters() -> dict:
        if counters_fail:
            raise KeyError("no counters")
        return {"steps": 3}

    raw = _config("crack_normal", opt_in=True)
    raw["output"]["directory"] = str(tmp_path)
    manager = object.__new__(UnifiedSimManager)
    manager.config = SimConfig(**raw)
    manager.strategy = SimpleNamespace(execute=execute, run_counters=run_counters, _step_count=4)
    with (
        pytest.warns(ExperimentalOptionWarning),
        pytest.raises(ArithmeticError, match="the run failed"),
    ):
        manager.run()
    metadata = json.loads((tmp_path / "run_metadata.json").read_text())
    assert metadata["experimental_options"] == [CRACK_NORMAL]
    assert metadata.get("steps") == (None if counters_fail else 3)
    assert metadata["failure"] == {"step": 4, "error": "ArithmeticError: the run failed"}

    # A later run in the same directory that ends well has no failure.
    manager.strategy = SimpleNamespace(execute=lambda: None, run_counters=lambda: {"steps": 5})
    with pytest.warns(ExperimentalOptionWarning):
        manager.run()
    metadata = json.loads((tmp_path / "run_metadata.json").read_text())
    assert metadata["steps"] == 5 and "failure" not in metadata


def test_an_error_without_a_text_is_not_replaced(tmp_path: Path) -> None:
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    class Unprintable(Exception):
        def __str__(self) -> str:
            raise ValueError("no text")

    def execute() -> None:
        raise Unprintable

    raw = _config("crack_normal", opt_in=True)
    raw["output"]["directory"] = str(tmp_path)
    manager = object.__new__(UnifiedSimManager)
    manager.config = SimConfig(**raw)
    manager.strategy = SimpleNamespace(execute=execute, _step_count=4)
    with pytest.warns(ExperimentalOptionWarning), pytest.raises(Unprintable):
        manager.run()


def test_a_failed_run_without_a_metadata_file_writes_none(tmp_path: Path) -> None:
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    def execute() -> None:
        raise ArithmeticError("the run failed")

    raw = _config()
    raw["output"]["directory"] = str(tmp_path)
    del raw["allow_pfczm_nonconvex_onset"]
    raw["materials"][0]["PF_model"]["params"].update({"a1": 2.0, "a2": -0.5})
    manager = object.__new__(UnifiedSimManager)
    manager.config = SimConfig(**raw)
    manager.strategy = SimpleNamespace(execute=execute)
    with pytest.raises(ArithmeticError, match="the run failed"):
        manager.run()
    assert not (tmp_path / "run_metadata.json").exists()


def test_a_write_that_fails_leaves_the_old_metadata(tmp_path: Path, monkeypatch) -> None:
    from tifem.parallel import local_mesh
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    path = tmp_path / "run_metadata.json"
    UnifiedSimManager._write_run_metadata(path, {"steps": 1})

    def broken(_source, _target) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(local_mesh.os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        UnifiedSimManager._write_run_metadata(path, {"steps": 2})
    assert json.loads(path.read_text()) == {"steps": 1}
    assert [entry.name for entry in tmp_path.iterdir()] == ["run_metadata.json"]


def test_run_without_experimental_options_neither_warns_nor_writes(tmp_path: Path) -> None:
    raw = _config()
    raw["output"]["directory"] = str(tmp_path)
    # the override would also be recorded in run_metadata.json: use an admissible law instead
    del raw["allow_pfczm_nonconvex_onset"]
    raw["materials"][0]["PF_model"]["params"].update({"a1": 2.0, "a2": -0.5})
    assert _run(SimConfig(**raw)) == []
    assert not (tmp_path / "run_metadata.json").exists()
