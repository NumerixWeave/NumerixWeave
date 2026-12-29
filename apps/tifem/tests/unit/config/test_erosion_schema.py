"""``damage.erosion``: defaults (off), bounds, and the refusals outside the explicit TL PF route."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import DamageConfig, ErosionConfig, SimConfig

_BASE: dict[str, Any] = {
    "name": "erosion_schema",
    # the demo spall card (b = 5e-4) is above the PF-CZM onset-convexity limit for its l_ch
    "allow_pfczm_nonconvex_onset": True,
    "mesh": {"file": "unused.inp", "element_type": "hex8"},
    "physics": {
        "mechanics": {
            "enabled": True,
            "formulation": "total_lagrangian",
            "analysis_type": "explicit_dynamic",
        },
        "damage": {
            "enabled": True,
            "model": "phase_field",
            "pf_type": "spall",
            "solver_approach": "explicit",
            "pf_viscosity": 1.0e-8,
            "erosion": {"enabled": True},
        },
    },
    "materials": [
        {
            "id": 0,
            "regions": [0],
            "type": "JohnsonCook",
            "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.9},
            "Elastic": {"E": 210.0e9, "nu": 0.3},
            "Plastic": {
                "A": 792.0e6,
                "B": 510.0e6,
                "n": 0.26,
                "C": 0.014,
                "m": 1.03,
                "edot0": 1.0,
                "T_ref": 293.0,
                "T_melt": 1793.0,
            },
            "PF_model": {
                "pf_type": "spall",
                "params": {"model": "zhang_spall_pfczm", "Gf": 2.7e3, "ft": 0.85e9, "b": 5e-4},
            },
        }
    ],
    "boundary_conditions": {"dirichlet": []},
    "solver": {
        "time": {"total": 1.0e-6, "dt": 1.0e-9, "integrator": {"type": "central_difference"}},
        "mechanical": {"type": "explicit_central_diff"},
    },
    "output": {"directory": "unused", "mode": "step_count", "frequency": 1000},
    "optimization": {"ti_type": "f64"},
}


def _raw(**damage: Any) -> dict[str, Any]:
    raw = copy.deepcopy(_BASE)
    raw["physics"]["damage"].update(damage)
    return raw


def test_erosion_is_off_by_default_and_round_trips():
    cfg = DamageConfig()
    assert cfg.erosion == ErosionConfig()
    assert cfg.erosion.enabled is False
    assert cfg.erosion.phi_threshold == 0.99
    assert cfg.erosion.field == "combined"
    assert cfg.erosion.require == "all_gp"
    assert cfg.erosion.min_jacobian is None
    assert cfg.erosion.mode == "delete"
    assert cfg.erosion.delete_jacobian == 0.1
    for mode in ("python", "json"):
        assert DamageConfig.model_validate(cfg.model_dump(mode=mode)) == cfg


@pytest.mark.parametrize(
    "bad",
    [
        {"phi_threshold": 0.0},
        {"phi_threshold": 1.01},
        {"field": "mean"},
        {"require": "any_gp"},
        {"min_jacobian": 0.0},
        {"min_jacobian": 1.0},
        {"log_interval": 0},
        {"typo": 1},
        {"mode": "pressure"},
        {"mode": "compression_only", "delete_jacobian": 0.0},
        {"mode": "compression_only", "delete_jacobian": 1.0},
    ],
)
def test_erosion_bounds(bad):
    with pytest.raises(ValidationError):
        ErosionConfig(**bad)


def test_explicit_tl_phase_field_route_accepts_erosion():
    cfg = SimConfig(**_raw(erosion={"enabled": True, "phi_threshold": 0.95, "min_jacobian": 0.1}))
    assert cfg.physics.damage.erosion.enabled
    assert cfg.physics.damage.erosion.min_jacobian == 0.1


def test_implicit_is_refused():
    raw = _raw(solver_approach="history")
    raw["physics"]["mechanics"]["analysis_type"] = "implicit_dynamic"
    raw["solver"]["mechanical"] = {"type": "newton_krylov"}
    with pytest.raises(ValidationError, match=r"damage\.erosion requires analysis_type='explicit"):
        SimConfig(**raw)


def test_gtn_and_disabled_damage_are_refused():
    with pytest.raises(ValidationError, match="erodes phase-field elements"):
        SimConfig(**_raw(enabled=False, solver_approach="history"))


def test_small_strain_is_refused():
    raw = _raw()
    raw["physics"]["mechanics"]["formulation"] = "small_strain"
    with pytest.raises(ValidationError, match="total_lagrangian"):
        SimConfig(**raw)


def test_shear_field_needs_the_coupled_phase_field():
    with pytest.raises(ValidationError, match="pf_type='coupled'"):
        SimConfig(**_raw(erosion={"enabled": True, "field": "shear"}))


def _two_cards() -> dict[str, Any]:
    raw = _raw()
    raw["materials"].append({**copy.deepcopy(raw["materials"][0]), "id": 1, "regions": [1]})
    return raw


def test_erosion_checkpoints_can_be_written_with_one_card():
    raw = _raw()
    raw["restart"] = {"checkpoint_frequency": 5}
    SimConfig(**raw)


def test_one_card_with_erosion_is_refused_a_restart():
    # The erosion state is in the checkpoints of the grouped two-card route only.
    raw = _raw()
    raw["restart"] = {"restart_from": "ckpt"}
    with pytest.raises(ValidationError) as caught:
        SimConfig(**raw)
    (error,) = caught.value.errors()
    assert error["loc"] == ("restart", "restart_from")
    assert "erosion latch" in error["msg"]
    raw["physics"]["damage"]["erosion"] = {"enabled": False}
    SimConfig(**raw)


def test_a_restart_with_two_cards_is_left_to_the_checkpoint_layout():
    # The mesh decides whether both cards own elements, so CheckpointManager checks the route.
    raw = _two_cards()
    raw["restart"] = {"restart_from": "ckpt"}
    SimConfig(**raw)


def test_eos_energy_flag_defaults_to_plastic_work():
    raw = _raw()
    raw["materials"][0]["EOS"] = {"C0": 4570.0, "S1": 1.48, "gamma0": 1.75}
    cfg = SimConfig(**raw)
    assert cfg.materials[0].EOS.energy == "plastic_work"
    raw["materials"][0]["EOS"]["energy"] = "full"
    assert SimConfig(**raw).materials[0].EOS.energy == "full"
    raw["materials"][0]["EOS"]["energy"] = "pdv"
    with pytest.raises(ValidationError):
        SimConfig(**raw)


def test_compression_only_mode_and_its_inversion_guard():
    cfg = ErosionConfig(mode="compression_only", delete_jacobian=0.2)
    assert (cfg.mode, cfg.delete_jacobian) == ("compression_only", 0.2)
    assert ErosionConfig.model_validate(cfg.model_dump(mode="json")) == cfg
    assert ErosionConfig(mode="compression_only").delete_jacobian == 0.1
    # The guard belongs to compression_only: setting it under delete is a misconfiguration.
    with pytest.raises(ValidationError, match="compression_only"):
        ErosionConfig(delete_jacobian=0.2)
    sim = SimConfig(**_raw(erosion={"enabled": True, "mode": "compression_only"}))
    assert sim.physics.damage.erosion.mode == "compression_only"


@pytest.mark.parametrize(
    "erosion",
    [
        {"enabled": True, "phi_threshold": None, "min_cfl_ratio": 0.1},
        {"enabled": True, "phi_threshold": None, "min_jacobian": 0.2},
        {"enabled": True, "phi_threshold": None, "min_jacobian": 0.2, "mode": "compression_only"},
        {"enabled": False, "phi_threshold": None},
    ],
)
def test_null_phi_threshold_turns_the_damage_trigger_off(erosion):
    cfg = SimConfig(**_raw(erosion=erosion)).physics.damage.erosion
    assert cfg.phi_threshold is None
    assert ErosionConfig.model_validate(cfg.model_dump(mode="json")) == cfg


def test_enabled_erosion_without_any_trigger_is_refused():
    with pytest.raises(ValidationError, match=r"phi_threshold.*min_jacobian.*min_cfl_ratio"):
        SimConfig(**_raw(erosion={"enabled": True, "phi_threshold": None}))


def test_compression_only_without_damage_trigger_needs_min_jacobian():
    # A collapsed element is deleted under either mode: compression_only would change nothing.
    with pytest.raises(ValidationError, match=r"compression_only.*min_jacobian"):
        ErosionConfig(enabled=True, phi_threshold=None, min_cfl_ratio=0.1, mode="compression_only")


def test_omitted_phi_threshold_keeps_the_damage_default():
    for erosion in ({"enabled": True}, {"enabled": True, "min_cfl_ratio": 0.1}):
        cfg = SimConfig(**_raw(erosion=erosion)).physics.damage.erosion
        assert cfg.phi_threshold == 0.99
