"""Time integrators: forward-Euler accuracy and order, IMEX solves under bound boundary plans."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from dense_boundary_reference import assemble_dense_helmholtz, face_names


@pytest.mark.unit
def test_time_integrator_is_abstract():
    from tipf.integrators import TimeIntegrator

    with pytest.raises(TypeError):
        TimeIntegrator()  # type: ignore[abstract]


@pytest.mark.unit
@pytest.mark.parametrize("state", [2.0, np.array([1.0, 2.0, 3.0])], ids=["scalar", "array"])
def test_forward_euler_step_is_state_plus_dt_rhs_with_one_rhs_call(state):
    from tipf.integrators import ForwardEulerIntegrator

    calls = []

    def rhs(s):
        calls.append(1)
        return -2.0 * s

    result = ForwardEulerIntegrator().step(state, rhs, 0.05)
    np.testing.assert_allclose(result, state + 0.05 * (-2.0 * state))
    assert len(calls) == 1


def _run_linear_ode(k: float, y0: float, T: float, dt: float) -> float:
    """Forward-Euler solution of ``dy/dt = -k y`` at time ``T``."""
    from tipf.integrators import ForwardEulerIntegrator

    fe = ForwardEulerIntegrator()
    y = y0
    for _ in range(round(T / dt)):
        y = fe.step(y, lambda s: -k * s, dt)
    return y


@pytest.mark.unit
def test_forward_euler_linear_ode_accuracy():
    """``dy/dt = -y`` to T=0.5 at dt=1e-4 is within 1e-3 of ``exp(-T)`` (observed ~5e-5)."""
    err = abs(_run_linear_ode(1.0, 1.0, 0.5, 1e-4) - math.exp(-0.5))
    assert err < 1e-3


@pytest.mark.unit
def test_forward_euler_linear_ode_first_order_convergence():
    """Halving dt halves the error (ratio within 20 % of 2)."""
    y_exact = math.exp(-0.5)
    err_coarse = abs(_run_linear_ode(1.0, 1.0, 0.5, 1e-3) - y_exact)
    err_fine = abs(_run_linear_ode(1.0, 1.0, 0.5, 5e-4) - y_exact)
    ratio = err_coarse / err_fine
    assert 1.7 <= ratio <= 2.3, f"ratio {ratio:.3f}"


def _bound_scalar_plan(ti: Any, dtype: Any):
    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig, FieldBCConfig
    from tipf.grid import grid_2D
    from tipf.Models.registry import BoundaryFieldSpec

    grid = grid_2D(
        {
            "space_step": 1.0,
            "length_factor": 1.0,
            "physical_domain": (5.0, 4.0),
            "stencil": 3,
        }
    )
    policy = FieldBCConfig.model_validate(
        {
            "x_min": {"kind": "dirichlet", "value": [1.25]},
            "x_max": {"kind": "neumann"},
            "y_min": {"kind": "neumann"},
            "y_max": {"kind": "dirichlet", "value": [-0.5]},
        }
    )
    compiled = BoundaryPlan.compile(
        BCConfig(fields={"phis": policy}),
        (BoundaryFieldSpec("phis", 1),),
        grid,
        dtype,
    )
    state = ti.field(dtype=dtype, shape=grid.d_size)
    return compiled.bind({"phis": state}), state


@pytest.mark.unit
@pytest.mark.taichi
def test_nonzero_dirichlet_lifting_recovers_exact_imex_state(
    skip_if_no_taichi, taichi_initialized
) -> None:
    """Free voxels take the explicit update; Dirichlet voxels hold their prescribed values."""
    from tipf.integrators import IMEXIntegrator

    ti = taichi_initialized
    bound, state = _bound_scalar_plan(ti, ti.f64)
    initial = np.arange(np.prod(state.shape), dtype=np.float64).reshape(state.shape) / 11.0
    state.from_numpy(initial)
    rate = ti.field(dtype=ti.f64, shape=state.shape)
    rate.fill(0.4)
    integrator = IMEXIntegrator(
        state.shape,
        1.0,
        stiff_coeff=0.0,
        boundary_plan=bound,
        rtol=1.0e-11,
    )

    returned = integrator.step(state, lambda _: rate, 0.15)

    actual = state.to_numpy()
    mask = bound.free_mask("phis").to_numpy()
    prescribed = bound.prescribed_field("phis").to_numpy()
    assert returned is state
    assert integrator.last_result.converged
    np.testing.assert_array_equal(actual[mask == 0], prescribed[mask == 0])
    np.testing.assert_allclose(actual[mask == 1], initial[mask == 1] + 0.15 * 0.4)


@pytest.mark.unit
@pytest.mark.taichi
def test_helmholtz_lifting_cache_refreshes_only_when_coefficient_changes(
    skip_if_no_taichi, taichi_initialized
) -> None:
    """H(g) is recomputed only when the Helmholtz coefficient changes."""
    from tipf.integrators import IMEXIntegrator

    ti = taichi_initialized
    bound, state = _bound_scalar_plan(ti, ti.f64)
    state.fill(0.2)
    integrator = IMEXIntegrator(
        state.shape,
        1.0,
        stiff_coeff=0.3,
        boundary_plan=bound,
        rtol=1.0e-11,
    )
    scratch_snapshot = tuple(integrator.floating_fields().values())

    integrator.step(state, None, 0.1)
    assert integrator._lift_cache_refreshes == 1
    cached_hg = bound.lift_scratch("phis").to_numpy().copy()

    integrator.step(state, None, 0.1)
    assert integrator._lift_cache_refreshes == 1
    np.testing.assert_array_equal(bound.lift_scratch("phis").to_numpy(), cached_hg)

    integrator.step(state, None, 0.2)
    assert integrator._lift_cache_refreshes == 2
    assert tuple(integrator.floating_fields().values()) == scratch_snapshot


@pytest.mark.unit
@pytest.mark.taichi
@pytest.mark.parametrize("kind", ["periodic", "neumann"])
def test_no_dirichlet_plan_takes_bare_helmholtz_path(
    skip_if_no_taichi, taichi_initialized, bound_scalar_plan, kind: str
) -> None:
    """A uniform periodic/Neumann plan injects no lifting and solves exactly H φ = φⁿ."""
    from tipf.integrators import IMEXIntegrator

    dims = (5, 4)
    values = np.arange(np.prod(dims), dtype=np.float64).reshape(dims) / 13.0
    values[:, -1] += 3.0  # opposite edges differ: periodic and Neumann discriminate
    bound, state = bound_scalar_plan(dims, kind)
    state.from_numpy(values)

    integrator = IMEXIntegrator(dims, 1.0, stiff_coeff=0.15, boundary_plan=bound, rtol=1.0e-12)
    integrator.step(state, None, 0.1)

    assert integrator.bc == kind
    assert integrator._operator is integrator._helmholtz
    assert integrator._shifted_rhs is None
    matrix = assemble_dense_helmholtz(dims, 1.0, 0.1 * 0.15, dict.fromkeys(face_names(2), kind))
    expected = np.linalg.solve(matrix, values.ravel()).reshape(dims)
    np.testing.assert_allclose(state.to_numpy(), expected, rtol=1.0e-10, atol=1.0e-12)


@pytest.mark.unit
@pytest.mark.taichi
def test_imex_requires_bound_plan_and_rejects_bc_strings(
    skip_if_no_taichi, taichi_initialized
) -> None:
    """No string/``FieldBCConfig`` path: a ``BoundBoundaryPlan`` is mandatory."""
    from tipf.bcs.schema import FieldBCConfig
    from tipf.integrators import IMEXIntegrator

    with pytest.raises(TypeError, match="requires boundary_plan"):
        IMEXIntegrator((5, 4), 1.0, stiff_coeff=0.2, boundary_plan=None)
    with pytest.raises(TypeError, match="requires boundary_plan"):
        IMEXIntegrator(
            (5, 4), 1.0, stiff_coeff=0.2, boundary_plan=FieldBCConfig.uniform("neumann", 2)
        )
    with pytest.raises(TypeError):
        IMEXIntegrator((5, 4), 1.0, stiff_coeff=0.2, bc="neumann")


@pytest.mark.unit
@pytest.mark.taichi
@pytest.mark.parametrize("dtype_name", ["f32", "f64"])
def test_lifted_imex_scratch_respects_configured_precision(
    skip_if_no_taichi, taichi_initialized, dtype_name: str
) -> None:
    """Every floating lifting scratch field must use the configured dtype."""
    from tipf.integrators import IMEXIntegrator

    ti = taichi_initialized
    dtype = getattr(ti, dtype_name)
    bound, state = _bound_scalar_plan(ti, dtype)
    integrator = IMEXIntegrator(
        state.shape,
        1.0,
        stiff_coeff=0.0,
        boundary_plan=bound,
        dtype=dtype,
        rtol=1.0e-5 if dtype == ti.f32 else 1.0e-11,
    )
    floating = integrator.floating_fields()
    state.fill(0.3)
    integrator.step(state, None, 0.1)

    assert integrator._shifted_rhs is not None
    assert bound.lift_scratch("phis") in floating.values()
    assert integrator._helmholtz._scratch in floating.values()
    assert integrator._operator._x_free in floating.values()
    assert integrator._operator._base_output in floating.values()
    assert all(field.dtype == dtype for field in floating.values())
    assert integrator.last_result.converged
    mask = bound.free_mask("phis").to_numpy()
    prescribed = bound.prescribed_field("phis").to_numpy()
    np.testing.assert_array_equal(state.to_numpy()[mask == 0], prescribed[mask == 0])
