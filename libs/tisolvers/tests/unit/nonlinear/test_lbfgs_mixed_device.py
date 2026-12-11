"""Mixed history with nonuniform voxel weights and a mechanical projection."""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.lbfgs import require_device_history

from tisolvers.nonlinear.lbfgs_mixed_box import (
    MixedLBFGSHistory,
    MixedLBFGSSettings,
    MixedObjectiveEvaluation,
    MixedProjectedLBFGS,
)
from tisolvers.utils import EnergyVectorSpace
from tisolvers.utils.energy_block_ti import TaichiEnergyBlockVector


@ti.kernel
def project(out: ti.template(), source: ti.template()):
    for I in ti.grouped(source):
        out[I] = 0.5 * (source[I] + source[I].transpose())


class Quadratic:
    objective_id = "weighted quadratic"
    anchor_id = "initial"

    def __init__(self, dtype):
        self.dtype = dtype
        self.n = 12
        self.weights = ti.field(dtype, shape=self.n)
        self.weights.from_numpy(np.linspace(1, 2, self.n))
        self.target = np.linspace(-0.2, 0.8, self.n)
        self.diag = np.geomspace(1, 40, self.n)
        self.lower = ti.field(dtype, shape=self.n)
        self.upper = ti.field(dtype, shape=self.n)
        self.upper.fill(1)
        self.mask = ti.field(ti.i32, shape=self.n)
        self.space = EnergyVectorSpace("grid", "weighted", "linear", "symmetric_tensor_3x3", 1, 1)

    def vector_factory(self):
        return TaichiEnergyBlockVector(
            ti.Matrix.field(3, 3, self.dtype, shape=self.n),
            ti.field(self.dtype, shape=self.n),
            self.weights,
            space=self.space,
            projector=project,
        )

    def project(self, out, candidate):
        if out is not candidate:
            out.copy_from(candidate)
        out.project_mechanics()
        out.project_damage(self.lower, self.upper)

    def evaluate(self, state):
        d = state.damage.to_numpy().astype(float) - self.target
        return MixedObjectiveEvaluation(
            float(np.average(0.5 * self.diag * d * d, weights=self.weights.to_numpy())),
            "quadratic",
            d,
        )

    def copy_gradient(self, out, evaluation):
        out.damage.from_numpy(self.diag * evaluation.payload)

    def energy_change(self, base, trial):
        return float(
            np.average(
                0.5 * self.diag * (trial.payload - base.payload) * (trial.payload + base.payload),
                weights=self.weights.to_numpy(),
            )
        )

    def energy_resolution(self, base, trial):
        return 0.0

    def free_damage_selector(self, state, gradient):
        x, g = state.damage.to_numpy(), gradient.damage.to_numpy()
        self.mask.from_numpy((((x > 0) | (g < 0)) & ((x < 1) | (g > 0))).astype(np.int32))
        return self.mask

    def certificate_gradient_evaluation_cost(self):
        return 0

    def certificate_evaluation_cost(self):
        return 0

    def certify(self, evaluation):
        error = abs(evaluation.payload + self.target - np.clip(self.target, 0, 1)).max()
        return SimpleNamespace(
            passed=error < 1e-5,
            status="checked",
            diagnostics={},
            objective_evaluations=0,
            gradient_evaluations=0,
        )


@pytest.mark.parametrize("fast_math,dtype", [(True, ti.f64), (False, ti.f64), (True, ti.f32)])
def test_mixed_device_solve(taichi_suite_init, fast_math, dtype):
    taichi_suite_init(fast_math=fast_math, default_fp=dtype)
    require_device_history()
    problem = Quadratic(dtype)
    results = []
    tol = 2e-6 if dtype == ti.f32 else 1e-8
    for backend in ("host", "device"):
        state = problem.vector_factory()
        settings = MixedLBFGSSettings(
            history_backend=backend,
            history_size=4,
            rms_tolerance=tol,
            mechanical_tolerance=tol,
            damage_tolerance=tol,
        )
        result = MixedProjectedLBFGS(problem, settings).solve(state)
        assert result.accepted and result.iterations > 10
        results.append((result, state.damage.to_numpy()))
    (host, x), (device, y) = results
    assert abs(host.iterations - device.iterations) <= (3 if dtype == ti.f32 else 1)
    rtol, atol = (1e-4, 1e-5) if dtype == ti.f32 else (1e-10, 1e-12)
    np.testing.assert_allclose(x, y, rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        [host.objective, host.projected_rms],
        [device.objective, device.projected_rms],
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize("fast_math", [False, True])
def test_mixed_device_breakdowns(taichi_suite_init, fast_math):
    taichi_suite_init(fast_math=fast_math)
    require_device_history()
    problem = Quadratic(ti.f64)
    history = MixedLBFGSHistory(problem.vector_factory, capacity=1, history_backend="device")
    ring = history._device
    s, y, out = [problem.vector_factory() for _ in range(3)]
    problem.mask.fill(1)
    s.damage.fill(1)

    def update():
        return history.update(s, y, accepted=True, branch_continuous=True)

    def apply():
        return history.apply_inverse(out, s, problem.mask)

    for invalid in (0.0, np.nan):
        y.damage.fill(2)
        assert update()
        y.damage.fill(-2)
        assert not update()
        assert apply()
        np.testing.assert_allclose(out.damage.to_numpy(), 0.5)
        ring.rho[0] = invalid
        with pytest.raises(RuntimeError, match="reciprocal"):
            apply()
        assert history.size == 0
    y.damage.fill(2)
    assert update()
    s.damage.fill(np.nan)
    with pytest.raises(FloatingPointError, match="gradient"):
        apply()
    s.damage.fill(1)
    ring.s_dmg.fill(np.nan)
    with pytest.raises(FloatingPointError, match="backward"):
        apply()
    ring.s_dmg.fill(1)
    ring.y_dmg.fill(np.nan)
    with pytest.raises(FloatingPointError, match="forward"):
        apply()
    ring.s_dmg.fill(1e298)
    ring.y_dmg.fill(1e-5)
    ring.rho[0] = 1e10
    ring.scale[None] = 1
    with pytest.raises(ValueError, match="axpy coefficient"):
        apply()
    ring.s_dmg.fill(1)
    ring.rho[0] = 0.5
    s.damage.fill(0)
    ring.y_dmg.fill(2)
    assert not apply() and history.size == 0
    s.damage.fill(1)
    assert update()
    assert not history.update(s, y, accepted=True, branch_continuous=False)
    assert history.size == 0


def test_weighted_secant_on_mechanical_and_damage_fields():
    require_device_history()
    problem = Quadratic(ti.f64)
    history = MixedLBFGSHistory(problem.vector_factory, history_backend="device")
    s, y, out = [problem.vector_factory() for _ in range(3)]
    rng = np.random.default_rng(407)
    raw = rng.normal(size=(problem.n, 3, 3))
    sym = 0.5 * (raw + raw.transpose(0, 2, 1))
    damage = rng.normal(size=problem.n)
    problem.mask.fill(1)
    s.mechanical.from_numpy(raw)
    s.damage.from_numpy(damage)
    y.mechanical.from_numpy(raw * problem.diag[:, None, None])
    y.damage.from_numpy(damage * problem.diag)
    assert history.update(s, y, accepted=True, branch_continuous=True)
    assert history.apply_inverse(out, y, problem.mask)
    np.testing.assert_allclose(out.mechanical.to_numpy(), sym, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(out.damage.to_numpy(), damage, atol=1e-12, rtol=1e-10)


def test_mixed_device_transfer_sections():
    from tisolvers.utils.transfer_guard import TransferGuard

    require_device_history()
    problem = Quadratic(ti.f64)
    solver = MixedProjectedLBFGS(
        problem, MixedLBFGSSettings(history_backend="device", max_iterations=3)
    )
    state = problem.vector_factory()
    records = []
    with TransferGuard(on_record=records.append):
        result = solver.solve(state)
    rows = [row for row in records if row["type"] == "iteration"]
    assert len(rows) == result.iterations == 3
    for row in rows:
        for section in ("two_loop", "history_update"):
            metrics = row["sections"][section]
            assert metrics["kernel_return"]["count"] == 1
            assert all(
                metrics[kind]["count"] == 0 for kind in ("scalar_read", "indexed_read", "to_numpy")
            )


@pytest.mark.parametrize("fast_math", [True, False])
def test_mixed_invalid_candidate_and_action(taichi_suite_init, fast_math):
    taichi_suite_init(fast_math=fast_math)
    require_device_history()
    problem = Quadratic(ti.f64)
    history = MixedLBFGSHistory(problem.vector_factory, capacity=1, history_backend="device")
    s, y, out = [problem.vector_factory() for _ in range(3)]
    problem.mask.fill(1)
    s.damage.fill(1.0)
    y.damage.fill(2.0)
    assert history.update(s, y, accepted=True, branch_continuous=True)
    y.mechanical[0] = np.full((3, 3), np.nan)
    assert not history.update(s, y, accepted=True, branch_continuous=True)
    assert history.size == 1 and history.inverse_scale == 0.5
    history.reset()
    history._device.scale[None] = -1.0
    assert not history.apply_inverse(out, s, problem.mask)
    assert history.inverse_scale == 1.0
    np.testing.assert_array_equal(out.damage.to_numpy(), np.ones(problem.n))
    history._device.scale[None] = np.nan
    with pytest.raises(ValueError, match="scale coefficient"):
        history.apply_inverse(out, s, problem.mask)


@pytest.mark.parametrize("failure", ["trial", "projection", "gradient", "restart"])
def test_mixed_nonfinite_trial_and_recovery(failure):
    require_device_history()
    problem = Quadratic(ti.f64)
    solver = MixedProjectedLBFGS(
        problem, MixedLBFGSSettings(history_backend="device", max_iterations=4)
    )
    project_trial = problem.project
    copy_gradient = problem.copy_gradient
    apply_mask = solver._direction.apply_damage_mask
    injected = []

    def project_state(out, candidate):
        if failure == "trial":
            assert out is not solver._trial
        project_trial(out, candidate)
        if (
            out is solver._trial
            and not injected
            and (failure == "projection" or (failure == "restart" and solver.history.size))
        ):
            out.damage.fill(np.nan)
            injected.append(True)

    def gradient(out, evaluation):
        copy_gradient(out, evaluation)
        if failure == "gradient" and out is solver._new_gradient:
            out.damage.fill(np.nan)
            injected.append(True)

    def mask_direction(mask):
        apply_mask(mask)
        if failure == "trial":
            solver._direction.damage.fill(np.nan)
            injected.append(True)

    problem.project = project_state
    problem.copy_gradient = gradient
    solver._direction.apply_damage_mask = mask_direction
    state = problem.vector_factory()
    result = solver.solve(state)
    assert injected and result.work.invalid_trial_evaluations == 1
    if failure == "restart":
        assert result.work.projected_gradient_restarts == 1 and result.work.accepted_steps >= 2
    else:
        assert result.status == "nonfinite" and result.work.accepted_steps == 0
        np.testing.assert_array_equal(state.damage.to_numpy(), np.zeros(problem.n))
