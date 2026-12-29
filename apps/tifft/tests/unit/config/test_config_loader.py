"""``load_config`` / ``ConfigLoader``: YAML round trip, loading-control validation, error paths.

Schema violations raise ``pydantic.ValidationError``; YAML syntax errors and
unsupported versions raise ``ConfigError`` before schema validation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from tifft_reference_deck import reference_deck

from tifft.Sim_managers.config import ConfigError, LoadingConfig, SimConfig, load_config
from tifft.Sim_managers.config.loader import ConfigLoader
from tifft.Sim_managers.config.schema import OptimizationConfig, OutputConfig, TimeVaryingValue
from tifft.Sim_managers.factories import MicrostructureFactory
from tifft.Sim_managers.unified_manager import is_composite_boxel_deck

_VOIGT_FIELDS = ["eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx"]
_RAMP = {"type": "ramp", "start": 0.0, "end": 1e-3, "t_start": 0.0, "t_end": 1.0}
_FOUR_PHASE_EXAMPLE = (
    Path(__file__).resolve().parents[5]
    / "examples"
    / "fft"
    / "composite_boxel_4phase"
    / "config.yaml"
)


def _strain_components(fields=None):
    return [{"field": f, "value": _RAMP} for f in (fields or _VOIGT_FIELDS)]


def _write(tmp_path, payload) -> Path:
    path = tmp_path / "deck.yaml"
    path.write_text(payload if isinstance(payload, str) else yaml.safe_dump(payload))
    return path


def test_load_config_round_trip(tmp_path) -> None:
    cfg = load_config(_write(tmp_path, reference_deck()))
    assert isinstance(cfg, SimConfig)
    cfg2 = SimConfig.model_validate(cfg.model_dump())
    assert cfg.name == cfg2.name
    assert cfg.grid.dims == cfg2.grid.dims
    assert cfg.grid.spacing == cfg2.grid.spacing
    assert cfg.solver.fft.backend == cfg2.solver.fft.backend
    assert len(cfg.materials) == len(cfg2.materials)


def test_schema_violation_raises_validation_error(tmp_path) -> None:
    deck = reference_deck()
    del deck["name"]
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, deck))


def test_unsupported_version_raises_config_error(tmp_path) -> None:
    deck = reference_deck()
    deck["version"] = "999.999.999"
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, deck))


def test_yaml_parse_failure_raises_config_error(tmp_path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "key: [unclosed"))


def test_four_phase_example_yaml_is_a_composite_boxel_deck() -> None:
    cfg = ConfigLoader.load(_FOUR_PHASE_EXAMPLE)
    assert is_composite_boxel_deck(cfg)
    assert cfg.physics.mechanics.formulation == "small_strain"
    assert cfg.grid.dims == (4, 3, 2)
    assert [m.id for m in cfg.materials] == [0, 1, 2, 3]
    bundle = MicrostructureFactory.build_bundle(
        cfg.microstructure, config_dir=_FOUR_PHASE_EXAMPLE.parent
    )
    assert tuple(int(s) for s in bundle.coarse_shape_xyz) == (4, 3, 2)
    present = {int(v) for v in np.unique(bundle.runtime_material_id)}
    assert present <= set(range(11))
    assert 0 in present and 4 in present


class TestLoadingConfig:
    def test_strain_control_takes_exactly_the_six_voigt_fields(self) -> None:
        cfg = LoadingConfig(control="strain", components=_strain_components())
        assert {entry.field for entry in cfg.components} == set(_VOIGT_FIELDS)
        assert all(isinstance(entry.value, TimeVaryingValue) for entry in cfg.components)

    @pytest.mark.parametrize(
        "fields",
        [
            _VOIGT_FIELDS[:-1],
            [*_VOIGT_FIELDS, "eps_extra"],
            ["eps_11", *_VOIGT_FIELDS[1:]],
            ["EPS_XX", *_VOIGT_FIELDS[1:]],
            ["eps_xx", "eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz"],
        ],
        ids=["missing", "extra", "alias", "case", "duplicate"],
    )
    def test_strain_control_rejects_malformed_components(self, fields) -> None:
        with pytest.raises(ValidationError):
            LoadingConfig(control="strain", components=_strain_components(fields))

    def test_strain_control_rejects_empty_components(self) -> None:
        with pytest.raises(ValidationError):
            LoadingConfig(control="strain", components=[])

    @pytest.mark.parametrize("mode", ["stress", "mixed", "displacement"])
    def test_stub_control_modes_parse_at_the_schema_layer(self, mode) -> None:
        assert LoadingConfig(control=mode, components=[]).control == mode
        arbitrary = [{"field": "sigma_xx", "value": 1.0}]
        assert LoadingConfig(control=mode, components=arbitrary).control == mode


def test_output_config_accepts_a_tifem_style_fragment() -> None:
    cfg = OutputConfig.model_validate(
        {
            "directory": "results/sim01",
            "frequency": 5,
            "format": "vtu",
            "fields": ["stress", "strain", "damage"],
        }
    )
    assert cfg.directory == Path("results/sim01")
    assert cfg.frequency == 5
    assert cfg.format == "vtu"
    assert cfg.fields == ["stress", "strain", "damage"]


def test_optimization_config_ti_type_is_f32_or_f64() -> None:
    assert OptimizationConfig.model_validate({"ti_type": "f64"}).ti_type == "f64"
    with pytest.raises(ValidationError):
        OptimizationConfig.model_validate({"ti_type": "f128"})


def test_a_repeated_key_is_a_config_error(tmp_path) -> None:
    text = yaml.safe_dump(reference_deck()) + "name: a_second_name\n"
    with pytest.raises(ConfigError, match="/name is given more than once"):
        load_config(_write(tmp_path, text))


@pytest.mark.parametrize("spacing", [0.0, -1.0, float("nan"), float("inf"), [1.0, 0.0, 1.0]])
def test_grid_spacing_must_be_positive_and_finite(spacing) -> None:
    deck = reference_deck()
    deck["grid"]["spacing"] = spacing
    with pytest.raises(ValidationError, match="spacing must be positive and finite") as raised:
        SimConfig.model_validate(deck)
    assert raised.value.errors()[0]["loc"] == ("grid", "spacing")


def test_grid_dims_must_be_positive() -> None:
    deck = reference_deck()
    deck["grid"]["dims"] = [8, 0, 8]
    with pytest.raises(ValidationError):
        SimConfig.model_validate(deck)
