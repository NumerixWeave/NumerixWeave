"""Arguments and failure text of the linear solves of the quasi-static thermal stagger."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tifem.Sim_managers.config.schema import MechanicalSolverConfig, ThermalSolverConfig
from tifem.Sim_managers.strategies.staggered import (
    _krylov_failure_detail,
    _krylov_solve_kwargs,
    _projected_preconditioner,
)
from tifem.Sim_managers.strategies.sub_solvers.thermal import implicit_solve_kwargs
from tisolvers.linear import IdentityPreconditioner


def test_unset_limits_leave_the_solver_defaults():
    """The schema defaults (100 iterations, 1e-10) are Newton's and are not passed."""
    cfg = MechanicalSolverConfig()
    assert (cfg.nk_krylov_maxiter, cfg.atol) == (100, 1e-10)
    assert _krylov_solve_kwargs(cfg, None) == {}


def test_limits_of_the_deck_are_passed():
    cfg = MechanicalSolverConfig(nk_krylov_maxiter=100, atol=1e-6, rtol=1e-3)
    precond = object()
    assert _krylov_solve_kwargs(cfg, precond) == {
        "maxiter": 100,
        "atol": 1e-6,
        "precond": precond,
    }


def test_block_jacobi_is_projected_and_refreshed():
    calls = []

    class _Inner(IdentityPreconditioner):
        def assemble(self):
            calls.append("assemble")

        def apply(self, z, r):
            calls.append(("apply", z, r))

    constraints = SimpleNamespace(project_free=lambda src, dst: calls.append(("free", src, dst)))
    solvers = SimpleNamespace(preconditioner=_Inner())
    block = MechanicalSolverConfig(preconditioner="block_jacobi")

    projected = _projected_preconditioner(solvers, block, constraints)
    projected.assemble()
    projected.apply("z", "r")
    assert calls == ["assemble", ("apply", "z", "r"), ("free", "z", "z")]

    assert _projected_preconditioner(solvers, block, None) is solvers.preconditioner
    diagonal = MechanicalSolverConfig()
    assert _projected_preconditioner(solvers, diagonal, constraints) is solvers.preconditioner
    assert _projected_preconditioner(SimpleNamespace(), diagonal, constraints) is None


@pytest.mark.parametrize(
    ("limits", "cap", "tolerance"),
    [({}, 500, "2.000e-06"), ({"nk_krylov_maxiter": 40, "atol": 1e-3}, 40, "1.000e-03")],
)
def test_a_solve_out_of_iterations_names_the_key_to_raise(limits, cap, tolerance):
    cfg = MechanicalSolverConfig(preconditioner="block_jacobi", **limits)
    text = _krylov_failure_detail(cfg, _krylov_solve_kwargs(cfg, None), (1, cap, 0.5), 200.0)
    assert f"cg with preconditioner block_jacobi: info=1 after {cap} iterations" in text
    assert f"residual 5.000e-01 against {tolerance}" in text
    assert f"raise solver.mechanical.nk_krylov_maxiter (now {cap})" in text


def test_a_breakdown_does_not_ask_for_more_iterations():
    text = _krylov_failure_detail(MechanicalSolverConfig(), {}, (2, 7, float("nan")), 1.0)
    assert "broke down" in text and "solver.mechanical.linear_solver" in text
    assert "nk_krylov_maxiter" not in text


def test_the_thermal_solve_takes_its_own_settings():
    jacobi = object()
    operator = SimpleNamespace(diagonal_preconditioner=lambda: jacobi)
    cfg = ThermalSolverConfig(rtol=1e-11, maxiter=900)
    assert implicit_solve_kwargs(cfg, None, operator) == {
        "rtol": 1e-11,
        "maxiter": 900,
        "precond": jacobi,
    }
    plain = ThermalSolverConfig(preconditioner="none")
    assert implicit_solve_kwargs(plain, None, operator) == {"rtol": 1e-8, "maxiter": 500}
