"""Additive-Schwarz preconditioners resolve from operator hooks and rebuild per solve."""

from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import AdditiveSchwarzOptions
from tifem.Sim_managers.factories.component_factory import (
    _build_additive_schwarz_from_operator,
    _wire_additive_schwarz_preconditioners,
)
from tifem.Sim_managers.factories.solver_factory import _create_preconditioner
from tifem.Sim_managers.strategies._pf_helper import _linear_history_pf_solve
from tifem.Sim_managers.strategies.sub_solvers.thermal import ThermalSubSolver


class _HookOperator:
    def __init__(self, token):
        self.token = token
        self.calls = []

    def build_additive_schwarz_preconditioner(self, **kwargs):
        self.calls.append(kwargs)
        return self.token


class _Field:
    def __init__(self, value=0.0):
        self.value = float(value)

    def fill(self, value):
        self.value = float(value)

    def to_numpy(self):
        return np.asarray([self.value], dtype=float)

    def from_numpy(self, arr):
        self.value = float(arr[0])


class _Preconditioner:
    def __init__(self):
        self.assemble_count = 0

    def assemble(self):
        self.assemble_count += 1


class _LinearSolver:
    def set_operator(self, op):
        self.op = op

    def solve(self, b, x, **kwargs):
        x.fill(-b.to_numpy()[0])

    def axpy(self, y, alpha, x):
        y.fill(y.to_numpy()[0] + alpha * x.to_numpy()[0])


def _config():
    opts = AdditiveSchwarzOptions(mode="weighted", local_solver="diagonal")
    return SimpleNamespace(
        solver=SimpleNamespace(
            mechanical=SimpleNamespace(additive_schwarz=opts),
            damage=SimpleNamespace(phi_solver=SimpleNamespace(additive_schwarz=opts)),
            thermal=SimpleNamespace(additive_schwarz=opts),
        )
    )


def test_solver_factory_defers_additive_schwarz_to_component_factory():
    cfg = SimpleNamespace(preconditioner="additive_schwarz")
    assert _create_preconditioner(cfg, layout=object()) == "additive_schwarz_pending"


@pytest.mark.parametrize(
    ("operator_key", "slot", "layout_key"),
    [
        ("mechanical", "preconditioner", "mechanical"),
        ("thermal", "thermal_preconditioner", "thermal"),
        ("phase_field", "damage_preconditioner", "damage"),
    ],
)
def test_pending_additive_schwarz_resolves_from_operator_hook(operator_key, slot, layout_key):
    op = _HookOperator(token=object())
    solvers = SimpleNamespace(
        preconditioner=None,
        nonlinear=SimpleNamespace(preconditioner=None),
        damage_preconditioner=None,
        thermal_preconditioner=None,
        layouts={layout_key: object()},
    )
    setattr(solvers, slot, "additive_schwarz_pending")
    _wire_additive_schwarz_preconditioners(
        config=_config(),
        sim=object(),
        mesh=object(),
        solvers=solvers,
        fe_operators={operator_key: op},
    )
    assert getattr(solvers, slot) is op.token
    if operator_key == "mechanical":
        assert solvers.nonlinear.preconditioner is op.token
    assert op.calls[0]["field"] == operator_key


def test_missing_operator_hook_raises():
    with pytest.raises(RuntimeError, match="build_additive_schwarz_preconditioner"):
        _build_additive_schwarz_from_operator(
            op=object(),
            sim=object(),
            mesh=object(),
            opts=object(),
            layout=object(),
            field="mechanical",
        )


def test_phase_field_history_solve_rebuilds_preconditioner():
    precond = _Preconditioner()
    sim = SimpleNamespace(Phi=_Field(1.0), dPhi=_Field(0.0), Force_phi=_Field(2.0))
    _linear_history_pf_solve(sim, _LinearSolver(), lambda out, vec: None, preconditioner=precond)
    assert precond.assemble_count == 1


def test_thermal_linear_solve_rebuilds_preconditioner():
    precond = _Preconditioner()
    cfg = SimpleNamespace(
        physics=SimpleNamespace(thermal=SimpleNamespace(enabled=True)),
        solver=SimpleNamespace(
            thermal=SimpleNamespace(type="implicit", rtol=1e-8, atol=1e-12, maxiter=5),
            time=SimpleNamespace(cfl_factor=0.8),
        ),
    )
    solver = SimpleNamespace(solve=lambda *args, **kwargs: None)
    sub = ThermalSubSolver(
        operator=SimpleNamespace(),
        solver_set=SimpleNamespace(thermal=solver, thermal_preconditioner=precond),
        config=cfg,
        sim=SimpleNamespace(),
    )
    sub._invoke_linear_solve(solver, object(), object(), preconditioner=precond)
    assert precond.assemble_count == 1
