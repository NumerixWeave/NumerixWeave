"""``solver.damage.coupled_correction`` through ``UnifiedSimManager`` on the fiber-rupture deck.

The phase solver is bounded FISTA (KKT certificate, bounds irreversibility), the only route the
corrections are qualified on. The config builds the driver, the strategy calls it after
unconverged passes, each attempt is recorded in the step diagnostics, and the manifest counts
attempts and acceptances. Validation refuses the combinations the corrections do not support.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fiber_channel_deck import fiber_configs
from pydantic import ValidationError
from yarn_cohesive_deck import phases as yarn_phases

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager
from tifft.Sim_managers.wiring.coupled_corrections import CoupledCorrectionDriver

_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")


def _deck(tmp_path: Path, correction: dict[str, Any] | None) -> dict[str, Any]:
    np.savez(tmp_path / "phases.npz", phase=yarn_phases())
    damage: dict[str, Any] = {
        "max_stagger": 6,
        "kkt_tol": 1e-4,
        "irreversibility": "bounds",
        "cohesive_phase_mass": "frozen",
        "snapback_fence": "warn",
        "phi_solver": {
            "type": "fista",
            "lipschitz_mode": "analytic",
            "maxiter": 1500,
            "rtol": 1e-10,
            "stop_units": "gradient",
            "atol_state": 1e-5,
            "atol_state_units": "a0",
        },
    }
    if correction is not None:
        damage["coupled_correction"] = correction
    return {
        "name": "coupled_corrections",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "allow_experimental": True,
        "grid": {"dims": (4, 4, 4), "spacing": [1.0, 0.5, 2.0]},
        "physics": {"damage": {"enabled": True, "model": "phase_field"}},
        "materials": [m.model_dump(mode="json", exclude_none=True) for m in fiber_configs()],
        "microstructure": {"type": "voxel_file", "params": {"path": str(tmp_path / "phases.npz")}},
        "loading": {
            "control": "strain",
            "components": [{"field": f, "value": 1e-4 if f == "eps_yy" else 0.0} for f in _VOIGT],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "mechanical": {"linear_solver": "cg", "rtol": 1e-9},
            "damage": damage,
        },
        "output": {"directory": str(tmp_path / "out"), "format": "npz", "fields": ["stress"]},
    }


def test_corrections_run_after_unconverged_passes_and_are_recorded(tmp_path: Path) -> None:
    correction = {"reduced_cohesive": {"yarn_material_ids": [1, 2]}, "reduced_fiber": {}}
    manager = UnifiedSimManager(config=SimConfig.model_validate(_deck(tmp_path, correction)))
    driver = manager.coupled_corrections
    assert isinstance(driver, CoupledCorrectionDriver)
    assert manager.strategy.coupled_correction_fn is driver
    assert sorted(c.channel.name for c in driver.fibers) == sorted(
        c.name for c in manager._bridge.fiber_channels
    )
    results = manager.run()

    pff = results[0].diagnostics["pff"]
    passes = int(pff["stagger_iterations"])
    records = pff.get("coupled_corrections", [])
    # Called after every unconverged pass that leaves budget for another: passes - 1 times.
    assert passes >= 2
    assert len(records) == passes - 1
    for record in records:
        scopes = [a["scope"] for a in record["attempts"]]
        assert scopes[0] == "fixed_strain_cohesive_primary"
        assert scopes[1:] == ["fixed_strain_fiber_family"] * len(driver.fibers)
        assert all(isinstance(a.get("accepted"), bool) for a in record["attempts"])
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    summary = manifest["coupled_corrections"]
    assert summary == driver.summary()
    attempted = sum(v["attempted"] for v in summary.values())
    assert attempted == sum(len(r["attempts"]) for r in records)
    assert all(v["accepted"] <= v["attempted"] for v in summary.values())
    assert "solver.damage.coupled_correction" in manifest["experimental_options"]


def test_without_the_block_no_driver_is_built(tmp_path: Path) -> None:
    manager = UnifiedSimManager(config=SimConfig.model_validate(_deck(tmp_path, None)))
    assert manager.coupled_corrections is None
    assert manager.strategy.coupled_correction_fn is None


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda d: d.update(anderson={"enabled": True}), "anderson is enabled"),
        (lambda d: d.pop("kkt_tol"), "kkt_tol is not set"),
        (lambda d: d.update(cohesive_phase_mass="reduced"), "cohesive_phase_mass"),
        (lambda d: d.update(viscosity={"tau": 1.0}), "viscosity is set"),
        (
            lambda d: d.update(
                phi_solver={"type": "pdas_cg", "stop_units": "gradient", "atol_state": 1e-5}
            ),
            "not 'fista'",
        ),
    ],
    ids=["anderson", "no_kkt", "reduced_mass", "viscosity", "pdas"],
)
def test_unsupported_routes_are_refused(tmp_path: Path, edit, match) -> None:
    deck = _deck(tmp_path, {"reduced_cohesive": {"yarn_material_ids": [1]}})
    edit(deck["solver"]["damage"])
    with pytest.raises(ValidationError, match=match):
        SimConfig.model_validate(deck)


def test_deck_level_requirements_are_checked(tmp_path: Path) -> None:
    deck = _deck(tmp_path, {"reduced_cohesive": {"yarn_material_ids": [0]}})
    with pytest.raises(ValidationError, match=r"carry no yarn_cohesive block"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path, {"reduced_cohesive": {"yarn_material_ids": [1]}})
    deck["solver"]["damage"]["coupled_correction"]["reduced_cohesive"]["include_composites"] = True
    with pytest.raises(ValidationError, match="include_composites"):
        SimConfig.model_validate(deck)
    bad = copy.deepcopy(_deck(tmp_path, {"reduced_fiber": {"channels": ["nope"]}}))
    with pytest.raises(ValueError, match="unknown or empty"):
        UnifiedSimManager(config=SimConfig.model_validate(bad))
    with pytest.raises(ValidationError, match="opt"):
        no_opt_in = _deck(tmp_path, {"reduced_fiber": {}})
        no_opt_in.pop("allow_experimental")
        SimConfig.model_validate(no_opt_in)
