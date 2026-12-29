"""ConfigLoader.load / from_dict parse YAML or a mapping into a validated SimConfig and
raise ConfigError (or FileNotFoundError) with the failing cause; shipped demo configs load."""

from pathlib import Path

import pytest

from tifem.Sim_managers.config.loader import ConfigError, ConfigLoader
from tifem.Sim_managers.config.schema import SimConfig


@pytest.fixture
def valid_yaml_content():
    return """\
version: "1.0"
name: test_simulation
mesh:
  file: mesh.inp
  element_type: hex8
physics:
  mechanics:
    enabled: true
    analysis_type: quasi_static
materials:
  - id: 0
    regions: [1]
    type: Elastic
    Elastic:
      E: 210000.0
      nu: 0.3
      rho: 7850.0
boundary_conditions:
  dirichlet:
    - field: displacement
      region: bottom
      components: [x, y, z]
      value: 0.0
solver:
  time:
    total: 1.0
    dt: 0.001
"""


@pytest.fixture
def valid_yaml_file(tmp_path, valid_yaml_content):
    path = tmp_path / "sim.yaml"
    path.write_text(valid_yaml_content)
    return path


@pytest.fixture
def valid_dict():
    return {
        "name": "test",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {"mechanics": {"analysis_type": "quasi_static"}},
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000, "nu": 0.3, "rho": 7850},
            }
        ],
        "boundary_conditions": {"dirichlet": [], "loads": []},
        "solver": {"time": {"total": 1.0, "dt": 0.001}},
    }


class TestConfigLoaderLoad:
    def test_load_valid_yaml(self, valid_yaml_file):
        config = ConfigLoader.load(valid_yaml_file)
        assert isinstance(config, SimConfig)
        assert config.name == "test_simulation"
        assert config.mesh.element_type == "hex8"

    def test_load_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            ConfigLoader.load(tmp_path / "nonexistent.yaml")

    def test_load_invalid_yaml_syntax(self, tmp_path):
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("{ invalid: yaml: : :")
        with pytest.raises(ConfigError, match="Failed to parse YAML"):
            ConfigLoader.load(bad_yaml)

    def test_load_empty_yaml(self, tmp_path):
        empty = tmp_path / "empty.yaml"
        empty.write_text("")
        with pytest.raises(ConfigError, match="Empty YAML"):
            ConfigLoader.load(empty)

    def test_load_non_mapping_yaml(self, tmp_path):
        list_yaml = tmp_path / "list.yaml"
        list_yaml.write_text("- item1\n- item2\n")
        with pytest.raises(ConfigError, match="Expected YAML mapping"):
            ConfigLoader.load(list_yaml)


class TestConfigLoaderFromDict:
    def test_from_dict_version_mismatch(self, valid_dict):
        valid_dict["version"] = "2.0"
        with pytest.raises(ConfigError, match="Unsupported config version"):
            ConfigLoader.from_dict(valid_dict)

    def test_from_dict_validation_error(self):
        bad = {"name": "test"}  # missing required fields
        with pytest.raises(ConfigError, match="Configuration validation failed"):
            ConfigLoader.from_dict(bad)

    def test_from_dict_error_includes_field_path(self):
        bad = {
            "name": "test",
            "mesh": {"file": "mesh.inp", "element_type": "hex27"},  # invalid
            "physics": {},
            "materials": [{"id": 0, "regions": [1], "type": "Elastic"}],
            "boundary_conditions": {},
            "solver": {"time": {"total": 1.0, "dt": 0.001}},
        }
        with pytest.raises(ConfigError, match="element_type"):
            ConfigLoader.from_dict(bad)

    def test_from_dict_default_version(self, valid_dict):
        valid_dict.pop("version", None)
        config = ConfigLoader.from_dict(valid_dict)
        assert isinstance(config, SimConfig)
        assert config.name == "test"
        assert config.version == "1.0"


DEMOS = Path(__file__).resolve().parents[5] / "examples" / "fem" / "demos"


class TestDemoConfigs:
    def test_demo_12_hex8_full_variant_loads(self):
        path = (
            DEMOS
            / "12_expdyn_tl_jc_coupled_pff/variants/elastic_front_probe/config_full_integration.yaml"
        )
        config = ConfigLoader.load(path)
        assert config.mesh.element_type == "hex8"
        assert config.mesh.integration == "full"

    def test_elastic_smoke_demo_uses_native_elastic_type(self):
        config = ConfigLoader.load(DEMOS / "00_elastic_smoke" / "config.yaml")
        elastic = [m for m in config.materials if m.type == "Elastic"]
        assert elastic
        assert all(m.Plastic is None for m in elastic)


def test_a_repeated_key_is_a_config_error(tmp_path, valid_yaml_content):
    path = tmp_path / "sim.yaml"
    path.write_text(valid_yaml_content.replace("      nu: 0.3\n", "      nu: 0.3\n      nu: 0.4\n"))
    with pytest.raises(ConfigError, match="/materials/0/Elastic/nu is given more than once"):
        ConfigLoader.load(path)
