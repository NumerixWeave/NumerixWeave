"""``UnifiedSimManager(SimConfig).run()`` on the minimal KKS fixture.

The run keeps the Gibbs simplex without opening a GUI, the precision invariant
rejects an off-dtype field, and ``physics.initial_condition`` / ``temperature``
reach the model's initial state.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import taichi as ti

# see lesson L045
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.migrate_tipf_case import migrate

from tipf.Sim_managers.config.schema import SimConfig
from tipf.Sim_managers.precision import PrecisionInvariantError
from tipf.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = [pytest.mark.integration, pytest.mark.taichi]

_FACES_2D = ("x_min", "x_max", "y_min", "y_max")
_PREFIX = "tipf.Sim_managers.unified_manager.UnifiedSimManager."


def _build_sim_config(legacy_dict: dict[str, Any], *, tmp_path: Path) -> SimConfig:
    nested = migrate(legacy_dict, verbose=False)
    nested["name"] = "manager_smoke"
    nested.setdefault("output", {})
    nested["output"]["directory"] = str(tmp_path)
    return SimConfig.model_validate(nested)


def _kks_config(tmp_path: Path, *, name: str, physics: dict[str, Any]) -> SimConfig:
    """Tiny 13x7 KKS config with homogeneous Neumann on phis and c."""
    neumann = {face: {"kind": "neumann"} for face in _FACES_2D}
    pair = {"interface_energy": 1.0, "mobility": 1.0e-12}
    species = {"diffusion": 1.0e-12, "slope": -10000.0}
    return SimConfig.model_validate(
        {
            "version": "2.0",
            "name": name,
            "grid": {
                "dims": 2,
                "physical_domain": [12.0e-9, 6.0e-9],
                "space_step": 1.0e-9,
                "n_cells_interface": 4,
            },
            "bc": {"fields": {"phis": neumann, "c": neumann}},
            "materials": {
                "n_phases": 3,
                "n_species": 1,
                "molar_volume": 1.0e-5,
                "solvent_melting_temp": 1000.0,
                "interactions": {"12": pair, "13": pair, "23": pair},
                "phase_species": {"1_1": species, "2_1": species, "3_1": species},
            },
            "time": {"dt": 1.0e-9, "n_steps": 1},
            "physics": {"model": "multiphase_kks", **physics},
            "output": {"directory": str(tmp_path), "format": "npz", "fields": ["phis"]},
        }
    )


def test_allocated_fields_are_namespaced_under_the_manager(
    minimal_config_dict: dict[str, Any], tmp_path: Path, taichi_initialized: Any
) -> None:
    registry = UnifiedSimManager(
        _build_sim_config(minimal_config_dict, tmp_path=tmp_path)
    )._allocated_fields
    for name in ("phis", "c", "T"):
        assert f"{_PREFIX}{name}" in registry
    for name in registry:
        assert name.startswith(_PREFIX), name


def test_precision_invariant_raises_on_planted_mismatch(
    minimal_config_dict: dict[str, Any],
    tmp_path: Path,
    taichi_initialized: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _build_sim_config(minimal_config_dict, tmp_path=tmp_path)
    rogue_name = f"{_PREFIX}rogue_field"
    original_collect = UnifiedSimManager._collect_allocated_fields

    def _patched_collect(self: UnifiedSimManager) -> dict[str, ti.Field]:
        fields = original_collect(self)
        fields[rogue_name] = ti.field(dtype=ti.f32, shape=())
        return fields

    monkeypatch.setattr(UnifiedSimManager, "_collect_allocated_fields", _patched_collect)
    with pytest.raises(PrecisionInvariantError, match="rogue_field"):
        UnifiedSimManager(cfg)


def test_run_keeps_gibbs_simplex_without_opening_a_gui(
    minimal_config_dict: dict[str, Any],
    tmp_path: Path,
    taichi_initialized: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbidden_gui(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("UnifiedSimManager instantiated ti.GUI")

    monkeypatch.setattr(ti, "GUI", _forbidden_gui)
    cfg = _build_sim_config(minimal_config_dict, tmp_path=tmp_path)
    manager = UnifiedSimManager(cfg)
    manager.run()

    phis = manager._legacy_model.phis.to_numpy()
    assert phis.ndim == 3
    assert phis.shape[-1] == cfg.materials.n_phases
    np.testing.assert_allclose(phis.sum(axis=-1), 1.0, rtol=1.0e-6, atol=1.0e-6)
    assert phis.max() > 0.0


def test_case_5_and_case_2_produce_different_initial_phis(
    tmp_path: Path, taichi_initialized: Any
) -> None:
    case_2 = UnifiedSimManager(
        _kks_config(tmp_path, name="ic_case_2", physics={"initial_condition": "CASE_2"})
    )
    case_5 = UnifiedSimManager(
        _kks_config(tmp_path, name="ic_case_5", physics={"initial_condition": "CASE_5"})
    )
    phis_2 = case_2._legacy_model.phis.to_numpy()
    phis_5 = case_5._legacy_model.phis.to_numpy()

    assert case_5._legacy_model.Initialization_case == "CASE_5"
    np.testing.assert_allclose(phis_2.sum(axis=-1), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(phis_5.sum(axis=-1), 1.0, atol=1.0e-12)
    assert np.max(np.abs(phis_5 - phis_2)) > 1.0e-3


def test_temperature_seeds_the_kks_temperature_field(
    tmp_path: Path, taichi_initialized: Any
) -> None:
    hot = UnifiedSimManager(_kks_config(tmp_path, name="t_hot", physics={"temperature": 950.0}))
    np.testing.assert_array_equal(hot._legacy_model.T.to_numpy(), 950.0)
