"""The ``restart`` config block, and which settings a checkpoint's identity depends on."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from nw_capabilities.experimental import experimental_options_in_use
from tipf.Sim_managers.config.schema import SimConfig

DEMOS = Path(__file__).resolve().parents[5] / "examples/pf/demos"
BINARY = DEMOS / "05_binary_allen_cahn_mixed_bc_3d/config.yaml"
KKS = DEMOS / "01a_three_phase_liquid_layer_gb_2d/config.yaml"


def _raw(**blocks: dict[str, Any]) -> dict[str, Any]:
    raw = yaml.safe_load(BINARY.read_text(encoding="utf-8"))
    raw["allow_experimental"] = True
    for name, values in blocks.items():
        raw[name] = {**(raw.get(name) or {}), **values}
    return raw


def test_unset_block_is_off_and_not_experimental() -> None:
    cfg = SimConfig.model_validate(_raw())
    assert cfg.restart.checkpoint_frequency == 0 and cfg.restart.restart_from is None
    assert experimental_options_in_use(cfg) == ()


@pytest.mark.parametrize("values", [{"checkpoint_frequency": 5}, {"restart_from": "checkpoints"}])
def test_both_uses_need_the_opt_in(values: dict[str, Any]) -> None:
    raw = _raw(restart=values)
    label = f"restart.{next(iter(values))}"
    assert experimental_options_in_use(SimConfig.model_validate(raw)) == (label,)
    del raw["allow_experimental"]
    with pytest.raises(ValidationError, match=label.replace(".", r"\.")):
        SimConfig.model_validate(raw)


def test_restart_step_needs_a_folder() -> None:
    with pytest.raises(ValidationError, match="restart_step needs restart"):
        SimConfig.model_validate(_raw(restart={"restart_step": 5}))


def test_mechanical_coupling_is_refused_by_name() -> None:
    coupling = {"mechanical_coupling": {"enabled": True}}
    raw = _raw(physics=coupling, restart={"checkpoint_frequency": 5})
    with pytest.raises(ValidationError, match=r"restart does not support physics\.mechanical"):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize("key", ["checkpoint_directory", "restart_from"])
@pytest.mark.parametrize("inside", ["shards", "shards/checkpoints", "other/../shards/a"])
def test_a_folder_among_the_output_shards_is_refused(
    key: str, inside: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _raw(output={"directory": str(tmp_path / "results")})
    run_folder = tmp_path / "results" / raw["name"]
    raw["restart"] = {key: str(run_folder / inside)}
    with pytest.raises(ValidationError, match=rf"restart\.{key}=.* is inside .*shards"):
        SimConfig.model_validate(raw)
    # The same folder, written relative to the working directory.
    monkeypatch.chdir(tmp_path)
    raw["output"]["directory"] = "results"
    with pytest.raises(ValidationError, match=rf"restart\.{key}="):
        SimConfig.model_validate(raw)
    raw["restart"] = {key: str(run_folder / "checkpoints")}
    SimConfig.model_validate(raw)


def test_two_spellings_of_one_material_entry_are_refused() -> None:
    raw = yaml.safe_load(KKS.read_text(encoding="utf-8"))
    SimConfig.model_validate(raw)
    materials = raw["materials"]
    pair = next(iter(materials["interactions"]))
    phase, species = next(iter(materials["phase_species"])).split("_")
    for block, key, again in (
        ("interactions", pair, pair[::-1]),
        ("phase_species", f"{phase}_{species}", f"{phase}_0{species}"),
    ):
        entries = {**materials[block], again: materials[block][key]}
        changed = {**raw, "materials": {**materials, block: entries}}
        with pytest.raises(ValidationError, match=f"'{key}' and '{again}' are the same entry"):
            SimConfig.model_validate(changed)


def test_identity_names_the_block_that_changed() -> None:
    from tipf.Sim_managers.restart import config_identity

    cfg = SimConfig.model_validate(_raw())
    base = config_identity(cfg)
    same = _raw(
        output={"frequency": 7},
        restart={"checkpoint_frequency": 5},
        time={"n_steps": cfg.time.n_steps + 1},
    )
    assert config_identity(SimConfig.model_validate(same)) == base
    other = config_identity(SimConfig.model_validate(_raw(time={"dt": cfg.time.dt * 0.5})))
    assert {key for key in base if base[key] != other[key]} == {"config.time"}


def test_identity_does_not_see_defaults() -> None:
    from tipf.Sim_managers.restart import config_identity

    cfg = SimConfig.model_validate(_raw())
    written_out = cfg.model_dump(mode="json")
    assert config_identity(SimConfig.model_validate(written_out)) == config_identity(cfg)
