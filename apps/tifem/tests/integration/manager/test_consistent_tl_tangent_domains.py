"""``tl_tangent='consistent'`` across material domains, storage layouts and a rejected attempt.

The assembled tangent stays the derivative of the internal force when elements are Morton
sorted, material ids are sparse and listed out of order, the cards differ in density and the
accepted temperature varies between Gauss points. Compact storage of a plastic state that
every element owns is refused under total-Lagrangian mechanics. A step whose first attempt
is rejected after the solve has run must end where a run with a clean rejection ends, to
round-off.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_SIZES = (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
_N_STEPS, _FAIL_STEP = 4, 2


@pytest.fixture(scope="module", autouse=True)
def _release_taichi():
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _plastic_step(step, temperature=hw.T0):
    """Rotated, prestressed accepted state and a rotating plastic trial; returns the trial."""
    rng = np.random.default_rng(7)
    points = step.points
    F_n = hw.rotation([0.2, -0.1, 0.3]) @ (np.eye(3) + 0.02 * rng.standard_normal((3, 3)))
    F = hw.rotation([0.05, -0.1, 0.075]) @ (F_n + 6.0e-3 * rng.standard_normal((3, 3)))
    u0 = hw.affine_displacement(points, F_n) + 2.0e-5 * rng.standard_normal(points.shape)
    u = (
        u0
        + hw.affine_displacement(points, F)
        - hw.affine_displacement(points, F_n)
        + 1.0e-5 * rng.standard_normal(points.shape)
    )
    stress0 = np.array([3.0e8, -1.0e8, 0.5e8, 1.2e8, -0.8e8, 0.6e8])
    step.set_start(u0, stress0, 0.0, 1.0e-3, temperature)
    return u, rng.standard_normal(points.shape)


def test_morton_sorted_sparse_ids_and_heterogeneous_cards(tmp_path):
    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 3, material_ids=(7, 101))
    light = hw.power_law_card(101, sigma0=600.0e6, rate_exponent=0.05)
    light["Elastic"]["rho"] = 2700.0
    raw = hw.raw_config(
        mesh, tmp_path, tl_tangent="consistent", materials=[light, hw.power_law_card(7)]
    )
    raw["optimization"]["enable_morton_sort"] = True
    step = hw.build(raw, local_tolerance=1e-13)
    assert len(step.integrators) == 2
    shape = step.sim.El_Temp0.shape
    temperature = 300.0 + 200.0 * np.random.default_rng(3).random(shape)
    u, direction = _plastic_step(step, temperature)
    errors = hw.directional_errors(step, u, direction, _SIZES)
    assert errors.min() < 5e-9, errors
    peeq = step.sim.PEEQ.to_numpy()
    assert all(peeq[integrator._group_elem_host].min() > 0.0 for integrator in step.integrators)
    assert not step.failed()
    del step


def test_compact_plastic_storage_is_not_reachable(tmp_path):
    """When every element owns plastic state, compact Gauss-point storage is a small-strain
    layout, so the total-Lagrangian consistent tangent never runs on mapped plastic state:
    the build is refused. (Beside Elastic cards the plastic state is stored on the plastic
    elements only, a layout the consistent tangent reads by row.)"""
    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 2, material_ids=(7, 101))
    raw = hw.raw_config(
        mesh,
        tmp_path,
        tl_tangent="consistent",
        materials=[hw.power_law_card(7), hw.power_law_card(101, sigma0=600.0e6)],
    )
    raw["optimization"]["field_allocation"] = "compact"
    with pytest.raises((NotImplementedError, RuntimeError), match="compact"):
        hw.build(raw)


def _ramp(end):
    return {"type": "ramp", "start": 0.0, "end": end, "t_start": 0.0, "t_end": float(_N_STEPS)}


def _run_with_rejected_attempt(tmp_path, monkeypatch, mode):
    """Shear ramp whose step ``_FAIL_STEP`` is rejected once: before (``clean``) or after
    (``corrupt``) the Newton solve has run. Returns the final state and the attempt count."""
    from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy

    out = tmp_path / mode
    out.mkdir()
    mesh = hw.write_hex8_cube(out / "cube.inp", 2, material_ids=(7, 101))
    dirichlet = [
        {"field": "displacement", "region": "bottom", "components": ["x", "y", "z"], "value": 0.0},
        {"field": "displacement", "region": "top", "components": ["x"], "value": _ramp(1.6e-3)},
        {"field": "displacement", "region": "top", "components": ["y", "z"], "value": 0.0},
    ]
    raw = hw.raw_config(
        mesh,
        out,
        tl_tangent="consistent",
        materials=[hw.power_law_card(101, sigma0=600.0e6), hw.power_law_card(7)],
        dirichlet=dirichlet,
        time={"total": float(_N_STEPS), "n_steps": _N_STEPS, "dt": 1.0},
    )
    step = hw.build(raw)
    strategy = step.manager.strategy
    attempts = []
    real_newton = QuasiStaticStrategy._newton_solve

    def newton(self, r_ref=None):
        fail = strategy._step_count == _FAIL_STEP and _FAIL_STEP not in attempts
        attempts.append(strategy._step_count)
        if fail and mode == "clean":
            return False, 0, 1.0
        converged, iterations, r_norm = real_newton(self, r_ref=r_ref)
        return (False if fail else converged), iterations, r_norm

    with monkeypatch.context() as patch:
        patch.setattr(QuasiStaticStrategy, "_newton_solve", newton)
        step.manager.run()
    names = ("Displacement", "Stress", "PEEQ", "El_Temp", "Stress0", "PEEQ0")
    state = {name: getattr(step.sim, name).to_numpy().copy() for name in names}
    del step
    return state, attempts


def test_rejected_attempt_leaves_no_trace_in_the_retried_step(tmp_path, monkeypatch):
    clean, clean_attempts = _run_with_rejected_attempt(tmp_path, monkeypatch, "clean")
    corrupt, corrupt_attempts = _run_with_rejected_attempt(tmp_path, monkeypatch, "corrupt")
    assert clean_attempts.count(_FAIL_STEP) > 1
    assert corrupt_attempts == clean_attempts
    assert clean["PEEQ"].max() > 1.0e-3
    # Both runs retry from the same rolled-back state with the same solver, so they agree to
    # the round-off of their atomic scatter-adds, whose order is not fixed on CUDA. A trace
    # of the rejected attempt left in the archives or the plastic state changes the result
    # well beyond this bound.
    for name, value in clean.items():
        np.testing.assert_allclose(
            corrupt[name], value, rtol=1.0e-12, atol=1.0e-12 * np.abs(value).max(), err_msg=name
        )
