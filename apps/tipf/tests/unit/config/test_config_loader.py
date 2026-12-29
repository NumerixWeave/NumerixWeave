"""ConfigLoader: legacy inputs name the migration command; an empty v2 BC block stays all-periodic."""

from __future__ import annotations

import pytest

from tipf.Sim_managers.config.loader import ConfigError, ConfigLoader

_COMMAND = "python tools/migrate_tipf_case.py INPUT OUTPUT"


def _minimal_v2_payload() -> dict:
    return {
        "version": "2.0",
        "name": "loader_v2_test",
        "grid": {
            "dims": 2,
            "physical_domain": (1.0, 1.0),
            "space_step": 0.1,
            "n_cells_interface": 4,
        },
        "materials": {
            "n_phases": 3,
            "n_species": 1,
            "molar_volume": 1.0e-5,
            "solvent_melting_temp": 1000.0,
        },
        "time": {"dt": 1.0e-9, "n_steps": 1},
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    "payload",
    [
        {"version": "1.0"},
        {"name": "missing_version"},
        {"version": "2.0", "bc": {"x_min": "periodic", "x_max": "periodic"}},
    ],
)
def test_legacy_loader_errors_name_exact_migration_command(payload: dict) -> None:
    """Version-1, missing-version, and flat-BC inputs share one command."""
    with pytest.raises(ConfigError) as exc_info:
        ConfigLoader.from_dict(payload, source="legacy.yaml")

    assert _COMMAND in str(exc_info.value)


@pytest.mark.unit
def test_empty_v2_boundary_block_keeps_all_periodic_default() -> None:
    """An explicit empty v2 BC block is not mistaken for flat schema v1."""
    payload = {**_minimal_v2_payload(), "bc": {}}

    config = ConfigLoader.from_dict(payload)

    assert set(config.bc.fields) == {"phis", "c"}
    for policy in config.bc.fields.values():
        assert {getattr(policy, face).kind for face in ("x_min", "x_max", "y_min", "y_max")} == {
            "periodic"
        }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("case.yaml", 'version: "2.0"\nname: first\nname: second\n'),
        ("case.json", '{"version": "2.0", "name": "first", "name": "second"}'),
    ],
)
def test_a_repeated_key_is_a_config_error(tmp_path, name: str, text: str) -> None:
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(ConfigError, match=r"'name'.* is given more than once"):
        ConfigLoader.load(path)
