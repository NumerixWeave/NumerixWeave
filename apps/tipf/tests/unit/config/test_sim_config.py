"""SimConfig validation: schema version, capability- and dimension-aware boundary
policies, and the model-level initial-condition/temperature knobs."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from tipf.Models import KKS_INITIAL_CONDITIONS
from tipf.Models.registry import capabilities_of, isothermal_names
from tipf.Sim_managers.config.schema import (
    DEFAULT_TEMPERATURE_K,
    SimConfig,
    resolve_initial_condition,
    resolve_temperature,
)


def _config(*, model: str = "multiphase_kks", dims: int = 2) -> dict:
    kks = model == "multiphase_kks"
    return {
        "version": "2.0",
        "name": "boundary_validation_test",
        "grid": {
            "dims": dims,
            "physical_domain": (1.0,) * dims,
            "space_step": 0.1,
            "n_cells_interface": 4,
        },
        "bc": {"fields": {}},
        "materials": {
            "n_phases": 3 if kks else 1,
            "n_species": 1 if kks else 0,
            "molar_volume": 1.0e-5,
            "solvent_melting_temp": 1000.0,
        },
        "time": {"dt": 1.0e-9, "n_steps": 1},
        "physics": {"model": model},
    }


def _uniform(kind: str, dims: int, value: list[float] | None = None) -> dict:
    names = ("x_min", "x_max", "y_min", "y_max")
    if dims == 3:
        names += ("z_min", "z_max")
    face = {"kind": kind}
    if value is not None:
        face["value"] = value
    return {name: copy.deepcopy(face) for name in names}


def _kks_fields(dims: int) -> dict:
    return {
        "phis": _uniform("neumann", dims),
        "c": _uniform("neumann", dims),
    }


@pytest.mark.parametrize(
    ("model", "fields", "match"),
    [
        ("multiphase_kks", {"phis": _uniform("neumann", 2)}, "missing=.*c"),
        (
            "multiphase_kks",
            {**_kks_fields(2), "temperature": _uniform("neumann", 2)},
            "extra=.*temperature",
        ),
        (
            "binary_allen_cahn",
            {"phis": _uniform("neumann", 2), "c": _uniform("neumann", 2)},
            "extra=.*c",
        ),
    ],
)
def test_model_requires_exact_declared_field_set(model: str, fields: dict, match: str) -> None:
    payload = _config(model=model)
    payload["bc"]["fields"] = fields
    with pytest.raises(ValidationError, match=match):
        SimConfig.model_validate(payload)


def test_active_faces_are_dimension_aware_and_complete() -> None:
    two_dimensional = _config()
    fields_2d = _kks_fields(2)
    fields_2d["phis"].update({"z_min": {"kind": "neumann"}, "z_max": {"kind": "neumann"}})
    two_dimensional["bc"]["fields"] = fields_2d
    with pytest.raises(ValidationError, match=r"z_min.*invalid.*2D"):
        SimConfig.model_validate(two_dimensional)

    three_dimensional = _config(dims=3)
    fields_3d = _kks_fields(3)
    del fields_3d["c"]["z_min"]
    three_dimensional["bc"]["fields"] = fields_3d
    with pytest.raises(ValidationError, match=r"missing.*z_min"):
        SimConfig.model_validate(three_dimensional)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ([1.0, 0.0], "requires 3"),
        ([1.1, -0.1, 0.0], r"\[0, 1\]"),
        ([0.2, 0.2, 0.2], "sum to one"),
    ],
)
def test_dirichlet_arity_and_domains_follow_metadata(value: list[float], match: str) -> None:
    payload = _config()
    fields = _kks_fields(2)
    fields["phis"]["x_min"] = {"kind": "dirichlet", "value": value}
    payload["bc"]["fields"] = fields
    with pytest.raises(ValidationError, match=match):
        SimConfig.model_validate(payload)


def test_dirichlet_requires_three_grid_points_on_its_axis() -> None:
    payload = _config()
    payload["grid"]["physical_domain"] = (0.1, 1.0)
    fields = _kks_fields(2)
    fields["phis"]["x_min"] = {
        "kind": "dirichlet",
        "value": [1.0, 0.0, 0.0],
    }
    payload["bc"]["fields"] = fields
    with pytest.raises(ValidationError, match=r"axis 0 has 2 point.*at least 3"):
        SimConfig.model_validate(payload)


def test_intersecting_dirichlet_values_must_agree_but_neumann_may_intersect() -> None:
    payload = _config()
    fields = _kks_fields(2)
    fields["phis"]["x_min"] = {
        "kind": "dirichlet",
        "value": [1.0, 0.0, 0.0],
    }
    fields["phis"]["y_min"] = {
        "kind": "dirichlet",
        "value": [0.0, 1.0, 0.0],
    }
    payload["bc"]["fields"] = fields
    with pytest.raises(ValidationError, match="intersecting faces x_min and y_min"):
        SimConfig.model_validate(payload)

    fields["phis"]["y_min"] = {"kind": "neumann"}
    accepted = SimConfig.model_validate(payload)
    assert accepted.bc.fields["phis"].y_min.kind == "neumann"


def test_simplex_and_corner_tolerances_follow_configured_scalar_type() -> None:
    simplex_payload = _config()
    simplex_fields = _kks_fields(2)
    simplex_fields["phis"]["x_min"] = {
        "kind": "dirichlet",
        "value": [0.33333334, 0.33333334, 0.33333334],
    }
    simplex_payload["bc"]["fields"] = simplex_fields
    simplex_payload["optimization"] = {"ti_type": "f32"}
    assert SimConfig.model_validate(simplex_payload).optimization.ti_type == "f32"

    simplex_payload["optimization"] = {"ti_type": "f64"}
    with pytest.raises(ValidationError, match="sum to one"):
        SimConfig.model_validate(simplex_payload)

    corner_payload = _config()
    corner_fields = _kks_fields(2)
    corner_fields["phis"]["x_min"] = {
        "kind": "dirichlet",
        "value": [1.0 / 3.0] * 3,
    }
    corner_fields["phis"]["y_min"] = {
        "kind": "dirichlet",
        "value": [0.3333334, 0.3333333, 0.3333333],
    }
    corner_payload["bc"]["fields"] = corner_fields
    corner_payload["optimization"] = {"ti_type": "f32"}
    assert SimConfig.model_validate(corner_payload).optimization.ti_type == "f32"

    corner_payload["optimization"] = {"ti_type": "f64"}
    with pytest.raises(ValidationError, match="intersecting faces"):
        SimConfig.model_validate(corner_payload)


@pytest.mark.parametrize(
    ("model", "dims", "expected_fields"),
    [
        ("binary_allen_cahn", 2, {"phis"}),
        ("multiphase_kks", 3, {"phis", "c"}),
    ],
)
def test_empty_mapping_expands_to_declared_all_periodic_policy(
    model: str,
    dims: int,
    expected_fields: set[str],
) -> None:
    cfg = SimConfig.model_validate(_config(model=model, dims=dims))
    assert set(cfg.bc.fields) == expected_fields
    active_faces = ("x_min", "x_max", "y_min", "y_max")
    if dims == 3:
        active_faces += ("z_min", "z_max")
    for field in cfg.bc.fields.values():
        assert all(getattr(field, face).kind == "periodic" for face in active_faces)


def test_public_exports_and_validation_remain_taichi_free() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    payload = json.dumps(_config(dims=3))
    script = f"""
import json
import sys
from tipf.bcs import BCConfig, FaceBCConfig, FieldBCConfig
from tipf.Models import BoundaryFieldSpec, ModelCapabilities
from tipf.Sim_managers.config import SimConfig
cfg = SimConfig.model_validate(json.loads({payload!r}))
assert set(cfg.bc.fields) == {{'phis', 'c'}}
assert BCConfig and FaceBCConfig and FieldBCConfig
assert BoundaryFieldSpec and ModelCapabilities
assert 'taichi' not in sys.modules
assert 'tipf.Models.kks' not in sys.modules
assert 'tipf.Models.binary_ac' not in sys.modules
"""
    env = os.environ.copy()
    source_paths = [repo_root / "apps" / "tipf" / "src", repo_root / "libs" / "tiprpo" / "src"]
    env["PYTHONPATH"] = os.pathsep.join(
        [*(str(path) for path in source_paths), env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_version_one_and_legacy_flat_bc_are_rejected() -> None:
    with pytest.raises(ValidationError, match=r"2\.0"):
        SimConfig.model_validate({**_config(), "version": "1.0"})

    legacy = _config()
    legacy["bc"] = {"x_min": "periodic", "x_max": "periodic"}
    with pytest.raises(ValidationError, match=r"x_min|x_max"):
        SimConfig.model_validate(legacy)


def test_initial_condition_and_temperature_resolve_to_model_defaults() -> None:
    kks = SimConfig.model_validate(_config())
    binary = SimConfig.model_validate(_config(model="binary_allen_cahn"))
    assert kks.physics.initial_condition is None
    assert resolve_initial_condition(kks.physics) == "CASE_2"
    assert resolve_temperature(kks.physics) == DEFAULT_TEMPERATURE_K == 900.0
    assert resolve_initial_condition(binary.physics) == "tanh_front"

    payload = _config()
    payload["physics"].update({"initial_condition": "CASE_5", "temperature": 950.0})
    cfg = SimConfig.model_validate(payload)
    assert resolve_initial_condition(cfg.physics) == "CASE_5"
    assert resolve_temperature(cfg.physics) == 950.0


def test_unknown_kks_case_names_the_available_ones() -> None:
    payload = _config()
    payload["physics"]["initial_condition"] = "CASE_42"
    with pytest.raises(ValidationError, match=r"CASE_42.*accepts: CASE_1, CASE_2"):
        SimConfig.model_validate(payload)


def test_binary_rejects_kks_case_and_temperature() -> None:
    payload = _config(model="binary_allen_cahn")
    payload["physics"]["initial_condition"] = "CASE_2"
    with pytest.raises(ValidationError, match="accepts: tanh_front"):
        SimConfig.model_validate(payload)

    payload = _config(model="binary_allen_cahn")
    payload["physics"]["temperature"] = 900.0
    with pytest.raises(ValidationError, match="carries no temperature field"):
        SimConfig.model_validate(payload)


def test_temperature_must_be_positive() -> None:
    payload = _config()
    payload["physics"]["temperature"] = 0.0
    with pytest.raises(ValidationError, match="greater than 0"):
        SimConfig.model_validate(payload)


@pytest.mark.parametrize(
    ("block", "key", "value"),
    [
        (None, "microstructure", {"type": "voxel_file", "params": {"path": "x.npz"}}),
        ("time", "show_frame_frequency", 10),
        ("output", "handoff_voxel_file", "handoff.npz"),
        ("optimization", "kernel_profiler", True),
    ],
)
def test_removed_knobs_are_rejected_not_ignored(block: str | None, key: str, value) -> None:
    payload = _config()
    if block is None:
        payload[key] = value
    else:
        payload.setdefault(block, {})[key] = value
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SimConfig.model_validate(payload)


@pytest.mark.parametrize("scheme", [5, "compact"])
def test_stencil_scheme_is_narrowed_to_three(scheme) -> None:
    payload = _config()
    payload["grid"]["stencil_scheme"] = scheme
    with pytest.raises(ValidationError, match="stencil_scheme"):
        SimConfig.model_validate(payload)


def test_initial_state_vocabulary_lives_on_model_capabilities() -> None:
    kks = capabilities_of("multiphase_kks")
    binary = capabilities_of("binary_allen_cahn")
    assert kks.initial_conditions == KKS_INITIAL_CONDITIONS
    assert (kks.default_initial_condition, kks.isothermal) == ("CASE_2", True)
    assert binary.initial_conditions == ("tanh_front",)
    assert (binary.default_initial_condition, binary.isothermal) == ("tanh_front", False)
    assert "multiphase_kks" in isothermal_names()
    assert "binary_allen_cahn" not in isothermal_names()


@pytest.mark.taichi
def test_kks_vocabulary_matches_initial_condition_registry(skip_if_no_taichi) -> None:
    from tipf.initialization.cases import InitialConditionRegistry

    registry_cases = tuple(
        sorted(
            (name for name in dir(InitialConditionRegistry) if name.startswith("CASE_")),
            key=lambda name: int(name.split("_")[1]),
        )
    )
    assert registry_cases == KKS_INITIAL_CONDITIONS


@pytest.mark.taichi
def test_manager_legacy_dict_carries_initial_condition_and_temperature(
    skip_if_no_taichi,
) -> None:
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    payload = _config()
    payload["physics"].update({"initial_condition": "CASE_5", "temperature": 1234.0})
    legacy = UnifiedSimManager._build_legacy_dict(SimConfig.model_validate(payload))
    assert legacy["Initialization_case"] == "CASE_5"
    assert legacy["temperature"] == 1234.0
    assert legacy["stencil"] == 3
    assert "showFrameFrequency" not in legacy

    default = UnifiedSimManager._build_legacy_dict(SimConfig.model_validate(_config()))
    assert default["Initialization_case"] == "CASE_2"
    assert default["temperature"] == 900.0
