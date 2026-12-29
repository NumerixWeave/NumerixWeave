"""The ``restart`` config block: what it admits, and what the identity of a run depends on."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifft_restart_programs as restart_programs
import tifft_slab_run_programs as prog
from pydantic import ValidationError

from nw_capabilities.experimental import experimental_options_in_use
from tifft.Sim_managers.config.restart import checkpoint_folder, restart_in_use, restart_refusals
from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.restart import run_identity

DIMS = (7, 6, 5)
WRITE = {"checkpoint_frequency": 2}


def _raw(folder: Path, restart: dict[str, Any] | None = None, **changes: Any) -> dict[str, Any]:
    raw = prog.deck(folder, "out", DIMS, ranks=False, **changes)
    raw["allow_experimental"] = True
    if restart is not None:
        raw["restart"] = restart
    return raw


def _set(raw: Any, path: str, value: Any) -> None:
    *parents, key = path.split(".")
    for name in parents:
        raw = raw[int(name)] if isinstance(raw, list) else raw.setdefault(name, {})
    raw[key] = value


def test_the_default_is_off_and_not_experimental(tmp_path: Path) -> None:
    config = SimConfig.model_validate(_raw(tmp_path))
    assert not restart_in_use(config)
    assert experimental_options_in_use(config) == ()


@pytest.mark.parametrize("values", [WRITE, {"restart_from": "saved"}])
def test_both_uses_need_the_opt_in(tmp_path: Path, values: dict[str, Any]) -> None:
    raw = _raw(tmp_path, values)
    label = f"restart.{next(iter(values))}"
    assert experimental_options_in_use(SimConfig.model_validate(raw)) == (label,)
    del raw["allow_experimental"]
    with pytest.raises(ValidationError, match=label.replace(".", r"\.")):
        SimConfig.model_validate(raw)


def test_restart_step_needs_a_folder(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="restart_step needs restart"):
        SimConfig.model_validate(_raw(tmp_path, {"restart_step": 2}))


def test_the_default_folder_lies_beside_the_output(tmp_path: Path) -> None:
    config = SimConfig.model_validate(_raw(tmp_path, WRITE))
    assert checkpoint_folder(config) == (tmp_path / "out_checkpoints").resolve()


@pytest.mark.parametrize("key", ["checkpoint_directory", "restart_from"])
def test_a_folder_that_the_run_empties_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    for inside in ("out", "out/checkpoints", "other/../out/a"):
        raw = _raw(tmp_path, {key: str(tmp_path / inside)})
        with pytest.raises(ValidationError, match=rf"restart\.{key}=.* is inside output"):
            SimConfig.model_validate(raw)
    # The same folder, written relative to the working directory.
    monkeypatch.chdir(tmp_path)
    raw = _raw(tmp_path, {key: "out/checkpoints"})
    with pytest.raises(ValidationError, match=rf"restart\.{key}="):
        SimConfig.model_validate(raw)
    SimConfig.model_validate(_raw(tmp_path, {key: "outside"}))


FAMILY = {
    "elastic": {},
    "reference": {"mechanical": {"preconditioner": "reference_green"}},
    "damage": {"damage": "het"},
    **{law: {"law": law} for law in prog.LAWS},
}


@pytest.mark.parametrize("name", FAMILY)
@pytest.mark.parametrize("ranks", [False, True], ids=["serial", "x_slab"])
def test_what_runs_on_slabs_can_be_checkpointed(tmp_path: Path, name: str, ranks: bool) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, ranks=ranks, **FAMILY[name])
    raw.update(allow_experimental=True, restart=WRITE)
    config = SimConfig.model_validate(raw)
    assert restart_in_use(config) and restart_refusals(config) == ()


def test_hill_plasticity_with_an_orientation_can_be_checkpointed(tmp_path: Path) -> None:
    raw = prog.hill_deck(tmp_path, "out")
    raw["restart"] = WRITE
    assert restart_refusals(SimConfig.model_validate(raw)) == ()


SEED = "physics.damage.initial_damage"


def test_no_seed_and_analytic_at2_seeds_can_be_checkpointed(tmp_path: Path) -> None:
    for seeds in ([], [restart_programs.SEED], [restart_programs.SEED] * 2):
        raw = _raw(tmp_path, WRITE, damage="het")
        _set(raw, SEED, seeds)
        assert restart_refusals(SimConfig.model_validate(raw)) == ()


@pytest.mark.parametrize("family", ["at1", "pfczm"])
def test_a_seed_of_another_family_is_refused(tmp_path: Path, family: str) -> None:
    raw = _raw(tmp_path, WRITE, damage="het")
    _set(raw, SEED, [restart_programs.SEED, {**restart_programs.SEED, "family": family}])
    with pytest.raises(ValidationError, match=r"initial_damage: checkpoints work with seeds of"):
        SimConfig.model_validate(raw)


REFUSED = {
    "solver.mechanical.nonlinear_mode": "anderson_fixed_point",
    "solver.mechanical.formulation": "displacement_jfft",
    "output.format": "fastdump",
}
REFUSED_DAMAGE = {
    "physics.damage.initial_damage": [{"type": "voxel", "path": "seed.npz"}],
    "solver.damage.phi_solver.type": "fista",
    "solver.damage.irreversibility": "hybrid_history",
    "solver.damage.relinearise_coefficients": True,
    "solver.damage.enable_energy_diagnostics": True,
    "solver.damage.viscosity": {"tau": 1.0},
    "solver.damage.tangent_floor_over_a0": 1.0,
}


@pytest.mark.parametrize("path", [*REFUSED, *REFUSED_DAMAGE])
@pytest.mark.parametrize("restart", [WRITE, {"restart_from": "saved"}], ids=["write", "read"])
def test_every_other_route_is_refused_by_name(
    tmp_path: Path, path: str, restart: dict[str, Any]
) -> None:
    values = {**REFUSED, **REFUSED_DAMAGE}
    changes = {"damage": "het"} if path in REFUSED_DAMAGE else {}
    raw = _raw(tmp_path, **changes)
    _set(raw, path, values[path])
    raw["restart"] = restart
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    message = str(caught.value)
    assert "restart cannot be used with this configuration" in message
    assert path in message


def test_a_law_without_a_tested_restart_is_refused(tmp_path: Path) -> None:
    raw = _raw(tmp_path, WRITE, law="j2")
    raw["materials"][0]["type"] = "VoceHardeningModel"
    with pytest.raises(ValidationError, match="materials id 0: type='VoceHardeningModel'"):
        SimConfig.model_validate(raw)


def _identity(raw: dict[str, Any], phases: np.ndarray | None = None) -> dict[str, str]:
    config = SimConfig.model_validate(raw)
    return run_identity(config, np.zeros(DIMS, dtype=np.int32) if phases is None else phases)


def test_the_identity_names_what_changed(tmp_path: Path) -> None:
    base = _identity(_raw(tmp_path))
    changes = {
        "grid.spacing": ([0.5, 0.4, 0.2], "config.grid"),
        "materials.0.Elastic.G": (4.5, "config.materials"),
        "loading.components.5.value": (1e-4, "config.loading"),
        "solver.mechanical.rtol": (1e-9, "config.solver"),
        "optimization.ti_type": ("f32", "precision"),
    }
    for path, (value, key) in changes.items():
        raw = _raw(tmp_path)
        _set(raw, path, value)
        other = _identity(raw)
        assert {name for name in base if base[name] != other[name]} == {key}, path
    other = _identity(_raw(tmp_path), np.ones(DIMS, dtype=np.int32))
    assert {name for name in base if base[name] != other[name]} == {"phases"}


def test_the_identity_allows_what_a_restart_may_change(tmp_path: Path) -> None:
    base = _identity(_raw(tmp_path))
    raw = _raw(tmp_path, WRITE, output={"frequency": 7}, debug={"check_nan_inf": True})
    raw["solver"]["time"].update(n_steps=9, total=9.0)
    assert _identity(raw) == base
    # Defaults written out are the same run, so a new optional key changes no identity.
    config = SimConfig.model_validate(_raw(tmp_path))
    assert _identity(config.model_dump(mode="json")) == base
