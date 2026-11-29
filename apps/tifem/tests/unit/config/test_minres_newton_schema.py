"""MINRES under Newton needs a preconditioner with a metric action; the schema refuses the rest."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import MechanicalSolverConfig

_NEWTON_TYPES = ["newton_krylov", "newton_raphson"]


@pytest.mark.parametrize("solver_type", _NEWTON_TYPES)
@pytest.mark.parametrize("preconditioner", ["none", "diagonal"])
def test_minres_accepts_metric_preconditioners(solver_type, preconditioner):
    cfg = MechanicalSolverConfig(
        type=solver_type, linear_solver="minres", preconditioner=preconditioner
    )
    assert cfg.preconditioner == preconditioner


@pytest.mark.parametrize("solver_type", _NEWTON_TYPES)
def test_minres_with_hp_multigrid_refused(solver_type):
    with pytest.raises(ValidationError, match="requires CG or flexible FGMRES"):
        MechanicalSolverConfig(
            type=solver_type,
            linear_solver="minres",
            preconditioner="hp_multigrid",
            hp_multigrid={},
        )


@pytest.mark.parametrize("solver_type", _NEWTON_TYPES)
def test_minres_with_additive_schwarz_refused(solver_type):
    with pytest.raises(ValidationError, match=r"minres.*metric"):
        MechanicalSolverConfig(
            type=solver_type,
            linear_solver="minres",
            preconditioner="additive_schwarz",
            additive_schwarz={"mode": "weighted"},
        )


@pytest.mark.parametrize("solver_type", _NEWTON_TYPES)
def test_minres_with_block_jacobi_refused(solver_type):
    with pytest.raises(ValidationError, match=r"minres.*metric"):
        MechanicalSolverConfig(
            type=solver_type, linear_solver="minres", preconditioner="block_jacobi"
        )


def test_cg_with_block_jacobi_still_accepted():
    cfg = MechanicalSolverConfig(linear_solver="cg", preconditioner="block_jacobi")
    assert cfg.preconditioner == "block_jacobi"
