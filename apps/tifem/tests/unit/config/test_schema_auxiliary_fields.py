"""Validation of mesh dim/scale_factor, solver skip counts and damage element-deletion keys."""

from __future__ import annotations

import warnings

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import (
    BCConfig,
    DamageConfig,
    ElasticParams,
    MaterialConfig,
    MeshConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
)


def _minimal_sim(**overrides) -> SimConfig:
    defaults: dict = {
        "name": "test",
        "mesh": MeshConfig(file="test.inp", element_type="hex8"),
        "physics": PhysicsConfig(),
        "materials": [
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210e9, nu=0.3, rho=7850),
            )
        ],
        "boundary_conditions": BCConfig(),
        "solver": SolverConfig(time=TimeConfig(total=1.0, dt=0.01)),
    }
    defaults.update(overrides)
    return SimConfig(**defaults)


def test_explicit_mesh_and_skip_fields_reach_sim_config():
    cfg = _minimal_sim(
        mesh=MeshConfig(file="test.inp", element_type="hex8", dim=2, scale_factor=1e-3),
        solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01), n_phi_skip=5, n_T_skip=10),
    )
    assert cfg.mesh.dim == 2
    assert cfg.mesh.scale_factor == 1e-3
    assert cfg.solver.n_phi_skip == 5
    assert cfg.solver.n_T_skip == 10


@pytest.mark.parametrize("dim", [4, 2.5])
def test_mesh_dim_outside_2_or_3_rejected(dim):
    with pytest.raises(ValidationError):
        MeshConfig(file="f.inp", element_type="hex8", dim=dim)


def test_mesh_zero_scale_factor_rejected():
    with pytest.raises(ValidationError):
        MeshConfig(file="f.inp", element_type="hex8", scale_factor=0.0)


@pytest.mark.parametrize("field", ["n_phi_skip", "n_T_skip"])
def test_solver_zero_skip_count_rejected(field):
    with pytest.raises(ValidationError):
        SolverConfig(time=TimeConfig(total=1.0, dt=0.01), **{field: 0})


@pytest.mark.parametrize("value", [0, 1, 3])
def test_retired_gp_failure_threshold_is_rejected_with_its_replacements(value):
    with pytest.raises(ValidationError, match=r"gp_failure_fraction.*damage\.erosion"):
        DamageConfig(gp_failure_threshold=value)


def test_element_deletion_keys_accept_custom_values():
    cfg = DamageConfig(gp_failure_fraction=0.5, ramp_window=25)
    assert cfg.gp_failure_fraction == 0.5
    assert cfg.ramp_window == 25


def test_element_deletion_keys_bounds():
    with pytest.raises(ValidationError):
        DamageConfig(gp_failure_fraction=0.0)
    with pytest.raises(ValidationError):
        DamageConfig(gp_failure_fraction=1.5)
    with pytest.raises(ValidationError):
        DamageConfig(ramp_window=0)


@pytest.mark.parametrize("mode", ["python", "json"])
def test_damage_dump_has_no_retired_key_and_re_parses_silently(mode):
    cfg = DamageConfig(gp_failure_fraction=0.45)
    dumped = cfg.model_dump(mode=mode)
    assert "gp_failure_threshold" not in dumped
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = DamageConfig.model_validate(dumped)
    assert again == cfg
    assert again.model_dump(mode=mode) == dumped
