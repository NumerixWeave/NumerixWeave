"""The shared IMEX step: non-convergence policy, ``dt`` entry checks and the RHS norm.

The serial integrator commits an unconverged solution when it does not raise, raises before
writing anything when it does, and takes ``on_nonconvergence`` as an override. Its ``dt``
check refuses ``dt <= 0`` only, so a NaN ``dt`` passes the entry check (the slab adapter
refuses it; see the x-slab IMEX tests). A solver without a stopping-rule norm (GMRES) gets
``‖b'‖`` from an injected space when one is given, from its own ``norm2`` otherwise. Bad
constructor arguments are refused before anything is allocated.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

DIMS = (6, 5)


def _state(bound_scalar_plan, kind: str = "neumann"):
    bound, state = bound_scalar_plan(DIMS, kind)
    values = np.arange(math.prod(DIMS), dtype=np.float64).reshape(DIMS) / 7.0
    values[:, -1] += 3.0
    state.from_numpy(values)
    return bound, state, values


def _integrator(bound, **kwargs):
    from tipf.integrators import IMEXIntegrator

    return IMEXIntegrator(DIMS, 1.0, stiff_coeff=0.5, boundary_plan=bound, **kwargs)


def _unconverged(**kwargs):
    # Two MINRES iterations cannot reach 1e-14 on this system.
    return {"rtol": 1.0e-14, "atol": 0.0, "maxiter": 2, **kwargs}


@pytest.mark.unit
@pytest.mark.taichi
def test_serial_default_commits_an_unconverged_solution(
    skip_if_no_taichi, bound_scalar_plan
) -> None:
    bound, state, before = _state(bound_scalar_plan)
    integrator = _integrator(bound, **_unconverged(raise_on_nonconvergence=False))
    integrator.step(state, None, 0.5)
    assert integrator.last_result.linear_status == 1
    after = state.to_numpy()
    np.testing.assert_array_equal(after, integrator._x.to_numpy())
    assert np.max(np.abs(after - before)) > 1.0e-3


@pytest.mark.unit
@pytest.mark.taichi
def test_keep_policy_leaves_the_state_at_u_n(skip_if_no_taichi, bound_scalar_plan) -> None:
    bound, state, before = _state(bound_scalar_plan)
    integrator = _integrator(
        bound, **_unconverged(raise_on_nonconvergence=False, on_nonconvergence="keep")
    )
    integrator.step(state, None, 0.5)
    assert integrator.last_result.linear_status == 1
    np.testing.assert_array_equal(state.to_numpy(), before)


@pytest.mark.unit
@pytest.mark.taichi
@pytest.mark.parametrize("policy", [None, "commit", "keep"])
def test_raising_reports_and_raises_before_any_write(
    skip_if_no_taichi, bound_scalar_plan, policy
) -> None:
    bound, state, before = _state(bound_scalar_plan)
    integrator = _integrator(bound, **_unconverged(on_nonconvergence=policy))
    with pytest.raises(RuntimeError, match="status=1, iters=2"):
        integrator.step(state, None, 0.5)
    assert integrator.last_result.linear_status == 1
    np.testing.assert_array_equal(state.to_numpy(), before)


@pytest.mark.unit
@pytest.mark.taichi
def test_unknown_policy_is_refused(skip_if_no_taichi, bound_scalar_plan) -> None:
    bound, _, _ = _state(bound_scalar_plan)
    with pytest.raises(ValueError, match="on_nonconvergence"):
        _integrator(bound, on_nonconvergence="retry")


@pytest.mark.unit
@pytest.mark.taichi
def test_serial_dt_entry_check(skip_if_no_taichi, bound_scalar_plan) -> None:
    bound, state, _ = _state(bound_scalar_plan)
    integrator = _integrator(bound, raise_on_nonconvergence=False)
    for dt in (0.0, -0.1):
        with pytest.raises(ValueError, match="requires dt > 0"):
            integrator.step(state, None, dt)
    # NaN is not refused at entry; the step runs on a NaN coefficient and does not converge.
    integrator.step(state, None, math.nan)
    assert math.isnan(integrator.last_result.dt)
    assert not integrator.last_result.converged


class _RecordingSpace:
    def __init__(self, value: float) -> None:
        self.value = value
        self.calls = 0

    def norm(self, x, kind: str = "l2") -> float:
        self.calls += 1
        return self.value


@pytest.mark.unit
@pytest.mark.taichi
def test_gmres_rhs_norm_comes_from_the_space_or_the_solver(
    skip_if_no_taichi, bound_scalar_plan
) -> None:
    bound, state, before = _state(bound_scalar_plan)
    own = _integrator(bound, solver="gmres", rtol=1.0e-12)
    own.step(state, None, 0.1)
    # No Dirichlet face and no rate: b' = uⁿ.
    np.testing.assert_allclose(own.last_result.rhs_norm, np.linalg.norm(before), rtol=1e-12)

    state.from_numpy(before)
    space = _RecordingSpace(123.0)
    injected = _integrator(bound, solver="gmres", rtol=1.0e-12, space=space)
    injected.step(state, None, 0.1)
    assert space.calls == 1
    assert injected.last_result.rhs_norm == 123.0

    # MINRES reports the norm of its stopping rule; the space is not asked.
    state.from_numpy(before)
    minres = _integrator(bound, rtol=1.0e-12, space=space)
    minres.step(state, None, 0.1)
    assert space.calls == 1
    np.testing.assert_allclose(minres.last_result.rhs_norm, np.linalg.norm(before), rtol=1e-12)


@pytest.mark.unit
@pytest.mark.taichi
@pytest.mark.parametrize(
    ("arguments", "needle"),
    [
        ({"stiff_coeff": -1.0}, "stiff_coeff"),
        ({"stiff_coeff": math.nan}, "stiff_coeff"),
        ({"solver": "cg"}, "solver must be one of"),
    ],
    ids=["negative_coeff", "nan_coeff", "unknown_solver"],
)
def test_bad_arguments_fail_before_any_allocation(
    skip_if_no_taichi, bound_scalar_plan, arguments, needle
) -> None:
    from tipf_imex_validation_programs import AllocationCounter

    from tipf.integrators import IMEXIntegrator

    bound, _, _ = _state(bound_scalar_plan)
    kwargs = {"stiff_coeff": 0.5, "boundary_plan": bound, **arguments}
    with AllocationCounter() as counter, pytest.raises(ValueError, match=needle):
        IMEXIntegrator(DIMS, 1.0, **kwargs)
    assert counter.calls == 0
    # The counter sees a valid integrator's allocations.
    with AllocationCounter() as counter:
        _integrator(bound)
    assert counter.calls > 0
