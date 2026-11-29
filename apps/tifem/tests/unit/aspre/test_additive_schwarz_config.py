"""Additive-Schwarz solver options and preconditioner rebuild cadence validate."""

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import (
    MechanicalSolverConfig,
    PhiSolverConfig,
    ThermalSolverConfig,
)


def test_mechanical_cg_accepts_weighted_additive_schwarz():
    cfg = MechanicalSolverConfig(
        linear_solver="cg",
        preconditioner="additive_schwarz",
        additive_schwarz={"mode": "weighted", "local_solver": "block_diagonal"},
    )
    assert cfg.additive_schwarz.local_solver == "block_diagonal"


def test_mechanical_cg_rejects_restricted_additive_schwarz():
    with pytest.raises(ValidationError, match="CG requires a symmetric weighted AS mode"):
        MechanicalSolverConfig(
            linear_solver="cg",
            preconditioner="additive_schwarz",
            additive_schwarz={"mode": "restricted", "local_solver": "diagonal"},
        )


def test_mechanical_gmres_accepts_restricted_additive_schwarz():
    cfg = MechanicalSolverConfig(
        linear_solver="gmres",
        preconditioner="additive_schwarz",
        additive_schwarz={"mode": "restricted", "local_solver": "diagonal"},
    )
    assert cfg.additive_schwarz.mode == "restricted"


def test_phi_cg_accepts_weighted_additive_schwarz():
    cfg = PhiSolverConfig(
        type="cg",
        preconditioner="additive_schwarz",
        additive_schwarz={"mode": "weighted", "local_solver": "symmetric_jacobi"},
    )
    assert cfg.additive_schwarz.local_solver == "symmetric_jacobi"


def test_phi_cg_rejects_restricted_additive_schwarz():
    with pytest.raises(ValidationError, match="CG requires a symmetric weighted AS mode"):
        PhiSolverConfig(
            type="cg",
            preconditioner="additive_schwarz",
            additive_schwarz={"mode": "restricted", "local_solver": "diagonal"},
        )


def test_thermal_cg_accepts_weighted_additive_schwarz():
    cfg = ThermalSolverConfig(
        linear_solver="cg",
        preconditioner="additive_schwarz",
        additive_schwarz={"mode": "weighted", "local_solver": "jacobi"},
    )
    assert cfg.additive_schwarz.local_solver == "jacobi"


def test_preconditioner_rebuild_every_n_iters_accepted():
    cfg = MechanicalSolverConfig(
        tangent_update_freq="every_N_iters:2",
        preconditioner_update_freq="every_N_iters:4",
    )
    assert cfg.preconditioner_update_freq == "every_N_iters:4"


def test_preconditioner_rebuild_finer_than_tangent_update_rejected():
    with pytest.raises(ValidationError, match="preconditioner_update_freq"):
        MechanicalSolverConfig(
            tangent_update_freq="every_N_iters:4",
            preconditioner_update_freq="every_N_iters:2",
        )
