"""Experimental tifft options need the run-level ``allow_experimental`` opt-in.

The run warning and the manifest list are checked on a manager whose strategy and output
are stubbed, so no Taichi kernel is compiled.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from tifft_reference_deck import reference_deck

from nw_capabilities.experimental import ExperimentalOptionWarning, experimental_options_in_use
from tifft.Sim_managers.config.schema import SimConfig

MODAL = "materials[1].PF_model.pf_type='modal_amor'"
MODAL_SPLIT = "materials[1].PF_model.mechanical_degradation='modal_amor'"


def _modal_deck(*, opt_in: bool | None) -> dict:
    deck = reference_deck()
    pf = deck["materials"][1]["PF_model"]
    pf["pf_type"] = "modal_amor"
    pf["mechanical_degradation"] = "modal_amor"
    if opt_in is not None:
        deck["allow_experimental"] = opt_in
    return deck


def test_marked_option_without_opt_in_fails_naming_each_path() -> None:
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(_modal_deck(opt_in=None))
    message = str(caught.value)
    assert MODAL in message
    assert MODAL_SPLIT in message
    assert "allow_experimental: true" in message


def test_marked_option_with_opt_in_validates_and_lists_the_paths() -> None:
    cfg = SimConfig.model_validate(_modal_deck(opt_in=True))
    assert experimental_options_in_use(cfg) == (MODAL, MODAL_SPLIT)


def test_split_mismatch_escape_hatch_is_itself_experimental() -> None:
    deck = _modal_deck(opt_in=True)
    pf = deck["materials"][1]["PF_model"]
    pf["mechanical_degradation"] = "isotropic"
    pf["allow_split_mismatch"] = True
    cfg = SimConfig.model_validate(deck)
    assert experimental_options_in_use(cfg) == (MODAL, "materials[1].PF_model.allow_split_mismatch")


def test_config_without_experimental_options_needs_no_flag() -> None:
    cfg = SimConfig.model_validate(reference_deck())
    assert cfg.allow_experimental is False
    assert experimental_options_in_use(cfg) == ()


def test_opt_in_with_nothing_experimental_is_accepted_silently() -> None:
    deck = reference_deck()
    deck["allow_experimental"] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalOptionWarning)
        cfg = SimConfig.model_validate(deck)
    assert experimental_options_in_use(cfg) == ()


def _stub_manager(cfg: SimConfig, directory: Path):
    import taichi as ti

    from tifft.Sim_managers.unified_manager import UnifiedSimManager, _select_fft

    manager = object.__new__(UnifiedSimManager)
    step = SimpleNamespace(step=0, time=0.1, diagnostics={"mech": {"converged": True}})
    manager.config = cfg
    manager.strategy = SimpleNamespace(print_solver_diagnostics=False, execute=lambda: iter([step]))
    manager.debug = SimpleNamespace(
        print_solver_diagnostics=False, check_nan_inf=False, nan_inf_raise=True
    )
    manager._bridge = None
    # This fixture bypasses __init__; mirror the legacy FFT lifecycle state set there.
    manager._resolved_fft, manager._fft_selection, manager._fft_reason = _select_fft(
        cfg, ti.cpu, "cpu", overrides=True
    )
    manager._field_fft = False
    manager._energy_field_fft = False
    manager._phase_field_fft = False
    manager._jfft_field_fft = False
    manager._unresolved_layers = ()
    manager.jfft_subsolver = None
    manager.damage_frozen = False
    manager.fft_backend = SimpleNamespace(backend_name="pytorch")
    manager.grid = SimpleNamespace(dims=(4, 4, 4))
    manager.output_manager = SimpleNamespace(directory=directory)
    return manager


def _run(cfg: SimConfig, directory: Path) -> tuple[list, dict]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _stub_manager(cfg, directory).run()
    manifest = json.loads((directory / "manifest.json").read_text())
    return [w for w in caught if issubclass(w.category, ExperimentalOptionWarning)], manifest


def test_run_with_experimental_options_warns_once_and_records_them(tmp_path: Path) -> None:
    caught, manifest = _run(SimConfig.model_validate(_modal_deck(opt_in=True)), tmp_path)
    assert len(caught) == 1
    assert MODAL in str(caught[0].message) and MODAL_SPLIT in str(caught[0].message)
    assert manifest["experimental_options"] == [MODAL, MODAL_SPLIT]


def test_run_without_experimental_options_does_not_warn(tmp_path: Path) -> None:
    caught, manifest = _run(SimConfig.model_validate(reference_deck()), tmp_path)
    assert caught == []
    assert manifest["experimental_options"] == []
