"""Phase-field solve paths: PFFSubSolver damage-solver step and the linear-history PF solve."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from tifem.Sim_managers.strategies._pf_helper import _linear_history_pf_solve
from tifem.Sim_managers.strategies.sub_solvers import SubSolveResult
from tifem.Sim_managers.strategies.sub_solvers.phase_field import PFFSubSolver


def _make_field(shape, fill: float = 0.0):
    """Create a numpy-backed mock field compatible with the sub-solver."""
    data = np.full(shape, fill, dtype=np.float64)

    def to_numpy():
        return data.copy()

    def from_numpy(arr):
        data[:] = np.asarray(arr).reshape(data.shape)

    def fill_val(v):
        data[:] = v

    return SimpleNamespace(
        to_numpy=to_numpy,
        from_numpy=from_numpy,
        fill=fill_val,
        _data=data,
    )


def _make_mock_sim(nnodes: int = 10):
    """Minimal sim with the scalar fields touched by _damage_solver_step."""
    return SimpleNamespace(
        Phi=_make_field((nnodes,)),
        Phi0=_make_field((nnodes,)),
        dPhi=_make_field((nnodes,)),
        Force_phi=_make_field((nnodes,)),
        History=_make_field((nnodes,)),
    )


def _make_mock_operator():
    """Minimal FE operator exposing the calls used by the PFF sub-solver."""

    def _assemble_residual(u_field, sim=None, out_field=None):
        shape = u_field.to_numpy().shape if hasattr(u_field, "to_numpy") else (10,)
        result = np.zeros(shape)
        if out_field is not None:
            out_field.from_numpy(result)
        return result

    def _apply_A(v_field, sim=None, out_field=None):
        result = v_field.to_numpy().copy() if hasattr(v_field, "to_numpy") else v_field.copy()
        if out_field is not None:
            out_field.from_numpy(result)
        return result

    return SimpleNamespace(
        assemble_residual=_assemble_residual,
        apply_A=_apply_A,
        update_history=lambda: None,
    )


def _make_constrained_api_mock_solver():
    """Mock damage solver implementing the constrained ``solve(d, d_old)`` API."""
    state: dict[str, Any] = {"operator": None, "rhs": None, "calls": []}

    def set_operator(fn):
        state["operator"] = fn

    def set_rhs(rhs):
        state["rhs"] = rhs

    def solve(*args, **kwargs):
        state["calls"].append({"args": args, "kwargs": kwargs})
        return {"converged": True, "iterations": 0, "residual_norm": 0.0}

    return SimpleNamespace(
        set_operator=set_operator,
        set_rhs=set_rhs,
        solve=solve,
        _state=state,
    )


def _make_pff_solver_set():
    """SolverSet-shaped namespace with a constrained-API damage solver."""
    return SimpleNamespace(
        linear=_make_constrained_api_mock_solver(),
        nonlinear=None,
        damage=_make_constrained_api_mock_solver(),
        thermal=None,
        preconditioner=None,
        layouts={},
    )


def _make_pff_config_for_damage_solver():
    """Validated SimConfig wired for the damage_solver approach."""
    from tifem.Sim_managers.config.schema import SimConfig

    return SimConfig.model_validate(
        {
            "name": "pff_damage_solver",
            "mesh": {"file": "mesh.inp", "element_type": "hex8"},
            "physics": {
                "mechanics": {"enabled": True, "analysis_type": "explicit_dynamic"},
                "damage": {
                    "enabled": True,
                    "model": "phase_field",
                    "solver_approach": "damage_solver",
                },
            },
            "materials": [
                {
                    "id": 0,
                    "regions": [1],
                    "type": "Elastic",
                    "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
                }
            ],
            "boundary_conditions": {},
            "solver": {
                "time": {"total": 1.0, "dt": "auto"},
                "mechanical": {"type": "explicit_central_diff"},
                "damage": {"type": "staggered_iteration"},
            },
        }
    )


def test_damage_solver_step_wires_constrained_api():
    config = _make_pff_config_for_damage_solver()
    sim = _make_mock_sim()
    op = _make_mock_operator()
    solvers = _make_pff_solver_set()

    sub = PFFSubSolver(op, solvers, config, sim)
    result = sub._damage_solver_step(t=0.0, dt=1e-5)

    assert isinstance(result, SubSolveResult)
    assert result.converged is True
    calls = solvers.damage._state
    assert calls["operator"] is not None, "set_operator was never called"
    # The solver receives -Force_phi staged in dPhi; Force_phi itself is untouched.
    assert calls["rhs"] is sim.dPhi
    np.testing.assert_array_equal(sim.dPhi.to_numpy(), -sim.Force_phi.to_numpy())
    assert len(calls["calls"]) == 1, "solve() was not invoked exactly once"


class _Field:
    def __init__(self, value=0.0):
        self.value = float(value)

    def fill(self, value):
        self.value = float(value)

    def to_numpy(self):
        return np.asarray([self.value], dtype=float)

    def from_numpy(self, arr):
        self.value = float(arr[0])


class _LinearSolver:
    def __init__(self, accepts_precond=True):
        self.accepts_precond = accepts_precond
        self.calls = []

    def set_operator(self, op):
        self.op = op

    def solve(self, b, x, **kwargs):
        if "precond" in kwargs and not self.accepts_precond:
            raise TypeError("no precond")
        self.calls.append(kwargs)
        x.fill(-b.to_numpy()[0])

    def axpy(self, y, alpha, x):
        y.fill(y.to_numpy()[0] + alpha * x.to_numpy()[0])


def _pf_sim():
    return SimpleNamespace(Phi=_Field(1.0), dPhi=_Field(0.0), Force_phi=_Field(2.0))


def test_linear_history_pf_solve_passes_preconditioner_and_restores_force():
    sim = _pf_sim()
    solver = _LinearSolver(accepts_precond=True)
    precond = object()
    _linear_history_pf_solve(sim, solver, lambda out, vec: None, preconditioner=precond)
    assert solver.calls[0]["precond"] is precond
    assert sim.Force_phi.to_numpy()[0] == 2.0


def test_linear_history_pf_solve_preserves_old_signature_fallback():
    solver = _LinearSolver(accepts_precond=False)
    _linear_history_pf_solve(_pf_sim(), solver, lambda out, vec: None, preconditioner=object())
    assert solver.calls[0] == {}


def test_damage_solver_step_passes_the_phi_solver_keywords():
    config = _make_pff_config_for_damage_solver()
    solvers = _make_pff_solver_set()
    solvers.damage_solve_kwargs = {"rtol": 1e-5, "max_iter": 300}
    PFFSubSolver(_make_mock_operator(), solvers, config, _make_mock_sim())._damage_solver_step(
        t=0.0, dt=1e-5
    )
    assert solvers.damage._state["calls"][0]["kwargs"] == {
        "verbose": 0,
        "rtol": 1e-5,
        "max_iter": 300,
    }


def test_history_cg_keywords_come_from_phi_solver():
    """``phi_solver.rtol`` / ``maxiter`` reach the linear history CG (not DamageSolverConfig)."""
    config = _make_pff_config_for_damage_solver()
    config.solver.damage.phi_solver.rtol = 1e-6
    config.solver.damage.phi_solver.maxiter = 77
    sub = PFFSubSolver(_make_mock_operator(), _make_pff_solver_set(), config, _make_mock_sim())
    assert sub._linear_solve_kwargs() == {"rtol": 1e-6, "atol": 1e-12, "maxiter": 77}
