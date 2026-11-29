"""``ElementDumpConfig`` validation and the SimConfig guard limiting element dumps to TL plastic runs."""

from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import ElementDumpConfig, OutputConfig, SimConfig

_DUMP = {"enabled": True, "steps": [3, 10], "quantities": ["F", "PK2", "C_PK2"]}


@pytest.fixture
def plastic_tl_config_dict() -> dict:
    """Minimal TL quasi-static config with one plastic material."""
    return {
        "name": "test_element_dump",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {
                "formulation": "total_lagrangian",
                "analysis_type": "quasi_static",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "PowerLawSimp",
                "Physical": {"cp": 460.0},
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
                "Plastic": {"sigma0": 250.0, "K": 800.0, "n": 0.2},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                }
            ]
        },
        "solver": {"time": {"total": 1.0, "dt": 0.001}},
    }


@pytest.fixture
def elastic_tl_config_dict(plastic_tl_config_dict: dict) -> dict:
    """Same TL config but elastic-only (no Plastic block)."""
    d = copy.deepcopy(plastic_tl_config_dict)
    d["materials"][0].pop("Plastic")
    d["materials"][0]["type"] = "Elastic"
    return d


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": [3, 10, 33, 47]},
        {"steps": [0]},
        {"steps": [1], "quantities": ["F"]},
        {"steps": [1], "quantities": ["PK2", "C_PK2"]},
        {"every": 50},
        {"steps": [3, 7], "every": 100},
        {"every": 1},
        {"every": 10, "tangent_kind": "continuum"},
        {"steps": [1], "tangent_kind": "algorithmic"},
    ],
)
def test_enabled_config_accepted(kwargs):
    cfg = ElementDumpConfig(enabled=True, **kwargs)
    for key, value in kwargs.items():
        assert getattr(cfg, key) == value


def test_disabled_config_skips_validation():
    cfg = ElementDumpConfig(enabled=False, steps=[], quantities=[], every=0)
    assert cfg.enabled is False


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"steps": []}, "at least one of 'steps' or 'every'"),
        ({"steps": [1], "quantities": []}, "quantities must be non-empty"),
        ({"steps": [3, 10, 3]}, "must be unique"),
        ({"steps": [3, -1]}, "must all be ≥ 0"),
        ({"steps": [1], "quantities": ["PK1"]}, None),
        ({"steps": [1], "quantities": ["C_PK1"]}, None),
        ({"steps": [1], "quantities": ["sigma"]}, None),
        ({"steps": [1], "stpes": [1]}, None),
        ({"every": 0}, "every must be a positive integer"),
        ({"every": -5}, "every must be a positive integer"),
        ({"steps": [1], "tangent_kind": "exact"}, None),
    ],
)
def test_enabled_config_rejected(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        ElementDumpConfig(enabled=True, **kwargs)


def test_output_config_nests_element_dump():
    out = OutputConfig(element_dump=_DUMP)
    assert out.element_dump.enabled is True
    assert out.element_dump.steps == [3, 10]
    assert OutputConfig().element_dump is None


def test_plastic_tl_config_accepts_element_dump(plastic_tl_config_dict):
    plastic_tl_config_dict["output"] = {"element_dump": _DUMP}
    cfg = SimConfig.model_validate(plastic_tl_config_dict)
    assert cfg.output.element_dump.enabled is True


def test_disabled_element_dump_allowed_without_plastic(elastic_tl_config_dict):
    elastic_tl_config_dict["output"] = {
        "element_dump": {"enabled": False, "steps": [], "quantities": []}
    }
    cfg = SimConfig.model_validate(elastic_tl_config_dict)
    assert cfg.output.element_dump.enabled is False


def test_element_dump_without_plastic_material_rejected(elastic_tl_config_dict):
    elastic_tl_config_dict["output"] = {"element_dump": _DUMP}
    with pytest.raises(
        ValidationError, match="requires at least one material with a Plastic block"
    ):
        SimConfig.model_validate(elastic_tl_config_dict)


@pytest.mark.parametrize("formulation", ["small_strain", "updated_lagrangian"])
def test_element_dump_outside_total_lagrangian_rejected(plastic_tl_config_dict, formulation):
    mech = plastic_tl_config_dict["physics"]["mechanics"]
    mech["formulation"] = formulation
    if formulation == "small_strain":
        mech["geometric_stiffness"] = False
    plastic_tl_config_dict["output"] = {"element_dump": _DUMP}
    with pytest.raises(ValidationError, match=r"requires .*formulation='total_lagrangian'"):
        SimConfig.model_validate(plastic_tl_config_dict)
