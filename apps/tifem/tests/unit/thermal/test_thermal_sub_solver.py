"""ThermalSubSolver: preconditioner hand-off and the implicit MCV step sequence."""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifem.Sim_managers.strategies.sub_solvers.thermal import ThermalSubSolver
from tifem.utils.field_ops import negate_field


class _Solver:
    def __init__(self, accepts_precond=True):
        self.accepts_precond = accepts_precond
        self.calls = []

    def solve(self, *args, **kwargs):
        if "precond" in kwargs and not self.accepts_precond:
            raise TypeError("no precond")
        self.calls.append((args, kwargs))


def _sub(solver, preconditioner):
    cfg = SimpleNamespace(
        physics=SimpleNamespace(thermal=SimpleNamespace(enabled=True)),
        solver=SimpleNamespace(
            thermal=SimpleNamespace(type="implicit", rtol=1e-8, atol=1e-12, maxiter=7),
            time=SimpleNamespace(cfl_factor=0.8),
        ),
    )
    return ThermalSubSolver(
        operator=SimpleNamespace(),
        solver_set=SimpleNamespace(thermal=solver, thermal_preconditioner=preconditioner),
        config=cfg,
        sim=SimpleNamespace(),
    )


def test_thermal_invoke_linear_solve_passes_preconditioner_and_b_x_by_identity():
    solver = _Solver(accepts_precond=True)
    precond, b, x = object(), object(), object()
    _sub(solver, precond)._invoke_linear_solve(solver, b, x, preconditioner=precond)
    assert solver.calls[0][1]["precond"] is precond
    assert solver.calls[0][0][0] is b
    assert solver.calls[0][0][1] is x


def test_thermal_invoke_linear_solve_falls_back_for_mock_solver():
    solver = _Solver(accepts_precond=False)
    _sub(solver, object())._invoke_linear_solve(solver, object(), object(), preconditioner=object())
    assert solver.calls[0][1] == {}


def _mcv_subsolver(include_dsource_dt: bool = False):
    calls: list = []

    class RecIntegrator:
        def __getattr__(self, name):
            def rec(*args):
                calls.append((name, args))

            return rec

    nnodes = 3
    sim = SimpleNamespace()
    for name in (
        "Temperature",
        "Temperature_dot",
        "Temperature_ddot",
        "Temperature_pred",
        "Temperature_dot_pred",
        "Thermal_mcv_tmp",
        "Residual_T",
    ):
        setattr(sim, name, ti.field(ti.f64, shape=(nnodes,)))

    operator = SimpleNamespace(integrator=RecIntegrator(), bc_context=None)

    def solve(b, x, *a, **k):
        calls.append(("solve", (b, x)))

    solver = SimpleNamespace(
        set_operator=lambda fn: calls.append(("set_operator", ())),
        solve=solve,
        iters=7,
    )
    solver_set = SimpleNamespace(thermal=solver, thermal_preconditioner=None)

    config = SimpleNamespace(
        physics=SimpleNamespace(thermal=SimpleNamespace(coupling="sequential")),
        solver=SimpleNamespace(
            thermal=SimpleNamespace(
                type="implicit_mcv",
                rtol=1e-8,
                maxiter=100,
                mcv_beta=0.25,
                mcv_gamma=0.5,
                include_dsource_dt=include_dsource_dt,
            ),
            time=SimpleNamespace(cfl_factor=0.8),
        ),
    )
    return ThermalSubSolver(operator, solver_set, config, sim), calls


def test_mcv_step_call_sequence_and_newmark_coefficients():
    solver, calls = _mcv_subsolver()
    result = solver.step(0.0, 1e-3)
    names = [c[0] for c in calls]
    for expected in (
        "assemble_capacity_matrix",
        "assemble_capacity_matrix_tau",
        "assemble_conductivity_matrix",
        "mcv_predict",
        "assemble_thermal_source",
        "apply_K_thermal",
        "apply_M_thermal",
        "set_operator",
        "solve",
        "mcv_correct",
    ):
        assert expected in names, f"{expected} not called; got {names}"
    assert dict(calls)["mcv_predict"] == (1e-3, 0.25, 0.5)
    assert names.index("mcv_predict") < names.index("solve") < names.index("mcv_correct")
    assert result.converged
    assert result.metadata["analysis_type"] == "thermal_implicit_mcv"


def test_mcv_rhs_subtracts_stiffness_and_capacity_matvecs():
    solver, calls = _mcv_subsolver()
    solver.step(0.0, 1e-3)
    names = [c[0] for c in calls]
    # b = F - K T_pred - M_c dT_pred
    axpy_calls = [c for c in calls if c[0] == "mcv_axpy"]
    assert len(axpy_calls) == 2
    assert all(c[1][-1] == -1.0 for c in axpy_calls)
    assert names.index("assemble_thermal_source") < names.index("mcv_axpy")


def test_mcv_include_dsource_dt_not_implemented():
    solver, _ = _mcv_subsolver(include_dsource_dt=True)
    with pytest.raises(NotImplementedError, match="include_dsource_dt"):
        solver.step(0.0, 1e-3)


def test_negate_field_is_exact_sign_flip():
    probe = np.random.default_rng(seed=42).normal(scale=1e6, size=17)
    field = ti.field(dtype=ti.f64, shape=(17,))
    field.from_numpy(probe)

    negate_field(field)
    assert np.array_equal(field.to_numpy(), -probe)
    negate_field(field)
    assert np.array_equal(field.to_numpy(), probe)
