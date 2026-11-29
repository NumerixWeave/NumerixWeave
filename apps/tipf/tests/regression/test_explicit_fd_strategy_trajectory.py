"""``UnifiedSimManager`` -> ``ExplicitFDStrategy`` reproduces the frozen KKS golden at rtol=1e-12.

``fixtures/explicit_fd_trajectory_golden.npz`` was captured once from the
former ``KKSModel.Execute()`` loop on the ``minimal_config_dict`` fixture
(CPU, f64, 10 steps); its producer no longer exists, so a deliberate physics
change must be re-captured from the strategy path with written evidence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# Make ``tools`` importable for the legacy → SimConfig migrator.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.migrate_tipf_case import migrate

from tipf.Sim_managers.config.schema import SimConfig
from tipf.Sim_managers.unified_manager import UnifiedSimManager

GOLDEN_PATH = Path(__file__).resolve().parent / "fixtures" / "explicit_fd_trajectory_golden.npz"
GOLDEN_PRODUCER = "KKSModel.Execute legacy loop"
GOLDEN_FIELDS = ("phis", "c", "c_i", "energy_density")


def _build_sim_config(legacy_dict: dict[str, Any], *, tmp_path: Path, name: str) -> SimConfig:
    """Lift the minimal legacy-shape dict into a validated SimConfig."""
    nested = migrate(legacy_dict, verbose=False)
    nested["name"] = name
    nested.setdefault("output", {})
    nested["output"]["directory"] = str(tmp_path)
    return SimConfig.model_validate(nested)


def _load_golden() -> dict[str, Any]:
    """Load the frozen golden; return arrays + decoded provenance strings."""
    if not GOLDEN_PATH.is_file():
        pytest.fail(
            f"missing golden {GOLDEN_PATH}; it is a one-shot capture of the deleted "
            "KKSModel.Execute() loop and cannot be regenerated -- restore it from git."
        )
    with np.load(GOLDEN_PATH) as npz:
        golden = {k: npz[k].copy() for k in GOLDEN_FIELDS}
        for key in ("source_commit", "generated", "config", "producer", "n_steps"):
            golden[key] = str(npz[key])
    return golden


def _jsonable(d: dict[str, Any]) -> dict[str, Any]:
    """Tuples -> lists so the fixture dict compares equal to its JSON form."""
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


class TestExplicitFDStrategyTrajectory:
    """Bit-identical trajectory pins for the explicit-FD strategy path."""

    def test_golden_config_matches_fixture(self, minimal_config_dict: dict[str, Any]) -> None:
        """Every key recorded in the golden config keeps its value in ``minimal_config_dict``."""
        golden = _load_golden()
        assert golden["producer"] == GOLDEN_PRODUCER
        recorded = json.loads(golden["config"])
        current = _jsonable(minimal_config_dict)
        drift = {
            k: (v, current.get(k, "<missing>"))
            for k, v in recorded.items()
            if current.get(k, "<missing>") != v
        }
        assert not drift, (
            "minimal_config_dict drifted from the golden's recorded config "
            f"(golden -> fixture): {drift}. The golden was frozen from the deleted "
            "KKSModel.Execute() loop and cannot be re-captured from it."
        )
        assert int(golden["n_steps"]) == int(minimal_config_dict["number_of_steps"])

    def test_bit_identical_trajectory_vs_legacy_execute_golden(
        self,
        minimal_config_dict: dict[str, Any],
        tmp_path: Path,
        taichi_initialized: Any,
    ) -> None:
        """Final phis / c / c_i / energy_density match the golden at rtol=1e-12."""
        if taichi_initialized is None:
            pytest.skip("taichi not installed")

        golden = _load_golden()

        cfg = _build_sim_config(
            minimal_config_dict, tmp_path=tmp_path / "new", name="explicit_fd_trajectory_pin"
        )
        manager = UnifiedSimManager(cfg)
        manager.run()
        model = manager._legacy_model
        new = {
            "phis": model.phis.to_numpy().copy(),
            "c": model.c.to_numpy().copy(),
            "c_i": model.c_i.to_numpy().copy(),
            "energy_density": model.energy_density.to_numpy().copy(),
        }

        rtol = 1.0e-12
        for name in GOLDEN_FIELDS:
            assert new[name].shape == golden[name].shape, (
                f"{name}: shape {new[name].shape} != golden {golden[name].shape}"
            )
            np.testing.assert_allclose(
                new[name],
                golden[name],
                rtol=rtol,
                err_msg=(
                    f"{name} trajectory diverged between ExplicitFDStrategy and the "
                    f"frozen KKSModel.Execute() golden (commit {golden['source_commit'][:12]})."
                ),
            )
