"""DamageConfig explicit phase-field validation: solver_approach, viscosities, pf_coupling."""

from __future__ import annotations

import warnings
from copy import deepcopy

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import DamageConfig, PFModelParams, SimConfig


@pytest.fixture
def base_config():
    """Minimal quasi-static elastic SimConfig dict without damage."""
    return {
        "name": "test_sim",
        # the spall card some tests add is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {"mechanics": {"analysis_type": "quasi_static"}},
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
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
def explicit_config(base_config):
    """Explicit-dynamic phase-field config with pf_viscosity > 0."""
    base_config["physics"]["mechanics"]["analysis_type"] = "explicit_dynamic"
    base_config["physics"]["damage"] = {
        "enabled": True,
        "model": "phase_field",
        "solver_approach": "explicit",
        "pf_viscosity": 1e-6,
    }
    base_config["solver"]["mechanical"] = {"type": "explicit_central_diff"}
    return base_config


def test_explicit_validates_without_solver_damage_and_with_defaults(explicit_config):
    config = SimConfig.model_validate(explicit_config)
    dmg = config.physics.damage
    assert dmg.solver_approach == "explicit"
    assert dmg.pf_viscosity_asb == 0.0
    assert dmg.pf_coupling == "decoupled"
    assert config.solver.damage is None


def test_explicit_rejects_zero_pf_viscosity(explicit_config):
    explicit_config["physics"]["damage"]["pf_viscosity"] = 0.0
    with pytest.raises(ValidationError, match="pf_viscosity"):
        SimConfig.model_validate(explicit_config)


def test_explicit_requires_explicit_dynamic_analysis(explicit_config):
    explicit_config["physics"]["mechanics"]["analysis_type"] = "quasi_static"
    explicit_config["solver"].pop("mechanical", None)
    with pytest.raises(ValidationError, match="explicit_dynamic"):
        SimConfig.model_validate(explicit_config)


def test_explicit_requires_phase_field_model(explicit_config):
    explicit_config["physics"]["damage"]["model"] = "gtn"
    with pytest.raises(ValidationError, match="phase_field"):
        SimConfig.model_validate(explicit_config)


def test_explicit_warns_that_solver_damage_is_ignored(explicit_config):
    explicit_config["solver"]["damage"] = {
        "type": "staggered_iteration",
        "stagger_tol": 1e-4,
        "max_stagger": 5,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SimConfig.model_validate(explicit_config)
    assert any(
        issubclass(w.category, UserWarning) and "solver_approach='explicit'" in str(w.message)
        for w in caught
    )


def test_damage_solver_approach_requires_solver_damage(base_config):
    base_config["physics"]["damage"] = {
        "enabled": True,
        "model": "phase_field",
        "solver_approach": "damage_solver",
    }
    with pytest.raises(ValidationError, match="solver_approach='damage_solver'"):
        SimConfig.model_validate(base_config)


def test_history_approach_validates_without_solver_damage(base_config):
    base_config["physics"]["damage"] = {
        "enabled": True,
        "model": "phase_field",
        "solver_approach": "history",
    }
    config = SimConfig.model_validate(base_config)
    assert config.physics.damage.solver_approach == "history"
    assert config.solver.damage is None


def test_unknown_solver_approach_rejected():
    with pytest.raises(ValidationError, match="solver_approach"):
        DamageConfig(solver_approach="forward_euler")


def test_coupled_explicit_with_both_viscosities_validates(explicit_config):
    explicit_config["physics"]["damage"].update(pf_type="coupled", pf_viscosity_asb=5e-7)
    dmg = SimConfig.model_validate(explicit_config).physics.damage
    assert dmg.pf_type == "coupled"
    assert dmg.pf_viscosity_asb == pytest.approx(5e-7)


def test_coupled_explicit_requires_asb_viscosity(explicit_config):
    explicit_config["physics"]["damage"]["pf_type"] = "coupled"
    with pytest.raises(ValidationError, match=r"pf_viscosity_asb"):
        SimConfig.model_validate(explicit_config)


def test_spall_explicit_with_coupled_mode_needs_no_asb_viscosity(explicit_config):
    explicit_config["physics"]["damage"].update(pf_type="spall", pf_coupling="coupled")
    dmg = SimConfig.model_validate(explicit_config).physics.damage
    assert dmg.pf_type == "spall"
    assert dmg.pf_coupling == "coupled"
    assert dmg.pf_viscosity_asb == 0.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"pf_coupling": "full"}, "pf_coupling"), ({"pf_viscosity_asb": -1e-8}, "pf_viscosity_asb")],
)
def test_damage_config_field_constraints(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        DamageConfig(**kwargs)


def test_owner_time_viscosity_null_uses_existing_serialized_default():
    raw = {"pf_type": "spall"}
    omitted = PFModelParams.model_validate(raw)
    explicit_null = PFModelParams.model_validate({**raw, "explicit_time_viscosity": None})
    assert omitted.model_dump_json() == explicit_null.model_dump_json()
    assert "explicit_time_viscosity" not in omitted.model_dump()
    authored = PFModelParams.model_validate({**raw, "explicit_time_viscosity": 2.5e-8})
    assert authored.model_dump(mode="json")["explicit_time_viscosity"] == 2.5e-8


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), True, "1e-8"])
def test_owner_time_viscosity_requires_finite_positive_number(value):
    with pytest.raises(ValidationError, match="explicit_time_viscosity"):
        PFModelParams.model_validate({"pf_type": "spall", "explicit_time_viscosity": value})


def _owner_viscosity_config(explicit_config):
    explicit_config["physics"]["damage"]["pf_type"] = "spall"
    explicit_config["physics"]["mechanics"]["formulation"] = "total_lagrangian"
    card = explicit_config["materials"][0]
    card["type"] = "JohnsonCook"
    card["Physical"] = {"cp": 500.0, "taylor_quinney": 0.0}
    card["Plastic"] = {
        "A": 300e6,
        "B": 0.0,
        "n": 1.0,
        "C": 0.0,
        "m": 1.0,
        "edot0": 1.0,
        "T_ref": 293.15,
        "T_melt": 1000.0,
    }
    card["PF_model"] = {
        "pf_type": "spall",
        "params": {"model": "zhang_spall_pfczm", "Gf": 1000.0, "ft": 2e9, "b": 1e-5},
    }
    second = deepcopy(card)
    second["id"], second["regions"] = 101, [101]
    second["Plastic"]["A"] = 450e6
    explicit_config["materials"].append(second)
    card["PF_model"]["explicit_time_viscosity"] = 2.5e-8
    return explicit_config


def test_owner_time_viscosity_allows_an_owner_to_inherit(explicit_config):
    config = SimConfig.model_validate(_owner_viscosity_config(explicit_config))
    assert config.materials[0].PF_model.explicit_time_viscosity == 2.5e-8
    assert config.materials[1].PF_model.explicit_time_viscosity is None
    assert config.physics.damage.pf_viscosity == 1e-6


@pytest.mark.parametrize("composition", ["singleton", "history", "eos", "erosion", "partial"])
def test_owner_time_viscosity_refuses_unsupported_compositions(explicit_config, composition):
    raw = _owner_viscosity_config(explicit_config)
    damage = raw["physics"]["damage"]
    if composition == "singleton":
        raw["materials"].pop()
    elif composition == "history":
        damage["solver_approach"] = "history"
    elif composition == "eos":
        raw["materials"][1]["EOS"] = {"C0": 4570, "S1": 1.49, "gamma0": 1.67}
    elif composition == "erosion":
        damage["erosion"] = {"enabled": True}
    else:
        damage["model"] = "auto"
        raw["materials"][1].pop("PF_model")
    with pytest.raises(ValidationError, match="explicit_time_viscosity"):
        SimConfig.model_validate(raw)
