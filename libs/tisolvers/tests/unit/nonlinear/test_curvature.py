"""Curvature handling: ``select_curvature_escape`` on symmetric saddles and fail-closed boxes,
and the resident feasible-probe workspace that reuses storage and rejects aliased blocks.
"""

import gc
import os
from dataclasses import replace

import numpy as np
import pytest

from tisolvers.nonlinear.constrained_curvature import (
    FeasibleProbeWorkspace,
    bounded_feasible_probes,
)
from tisolvers.nonlinear.curvature_escape import CurvatureEscapeSettings, select_curvature_escape

from .test_bound_trust_region import Quadratic
from .test_lbfgs_mixed_box import _block

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


def _saddle():
    problem = Quadratic(np.diag([-2.0, 1.0, 1.0, 1.0]), [0.0] * 4)
    state = _block([0.0] * 4)
    evaluation = problem.evaluate(state)
    report = problem.curvature_diagnostic(state, evaluation, problem.H, 3)
    assert report.status == "stationary_unstable"
    return problem, state, evaluation, report


def test_symmetric_saddle_tests_both_signs_from_identical_base():
    problem, state, evaluation, report = _saddle()
    history = state.values().copy()
    result = select_curvature_escape(
        problem,
        state,
        evaluation,
        report,
        settings=CurvatureEscapeSettings(amplitudes=(0.1,), max_objective_evaluations=2),
    )
    assert result.status == "seed_selected"
    assert result.objective_evaluations == 2
    assert [trial["sign"] for trial in result.trials] == [1, -1]
    assert all(trial["status"] == "decreased" for trial in result.trials)
    assert all(abs(trial["energy_change"] + 0.01) < 1e-14 for trial in result.trials)
    np.testing.assert_array_equal(state.values(), history)
    assert result.seed is not state
    assert result.seed.values()[0] == 0.1
    assert len(report.mode_coordinates) == 1
    assert report.near_degenerate_rayleigh == (-2.0,)


def test_box_and_energy_resolution_fail_closed_without_changing_history():
    problem, state, evaluation, report = _saddle()
    problem.lower[0] = 0.0
    problem.upper[0] = 0.05
    result = select_curvature_escape(
        problem,
        state,
        evaluation,
        report,
        settings=CurvatureEscapeSettings(amplitudes=(0.1, 0.01), max_objective_evaluations=4),
    )
    assert result.status == "seed_selected"
    assert result.objective_evaluations == 1
    assert result.selected_amplitude == 0.01
    assert result.seed.values()[0] == 0.01
    np.testing.assert_array_equal(state.values(), 0)

    problem.energy_resolution = lambda base, trial: 1.0
    unresolved = select_curvature_escape(
        problem,
        state,
        evaluation,
        report,
        settings=CurvatureEscapeSettings(amplitudes=(0.01,), max_objective_evaluations=2),
    )
    assert unresolved.status == "stationary_unstable"
    assert unresolved.seed is None
    assert unresolved.trials[0]["status"] == "unresolved"


def test_local_branch_change_is_rejected():
    problem, state, evaluation, report = _saddle()
    original_evaluate = problem.evaluate

    def evaluate(candidate):
        result = original_evaluate(candidate)
        if candidate.values()[0] > 0:
            return replace(result, branch_signature="other")
        return result

    problem.evaluate = evaluate
    result = select_curvature_escape(
        problem,
        state,
        evaluation,
        report,
        settings=CurvatureEscapeSettings(amplitudes=(0.01,), max_objective_evaluations=2),
    )
    assert [trial["status"] for trial in result.trials] == ["branch_change", "decreased"]
    assert result.selected_sign == -1


@pytest.mark.parametrize("curvature", [-2.0, 2.0])
def test_repeated_probe_and_energy_confirmation_do_not_allocate(curvature, monkeypatch):
    problem = Quadratic(np.diag([curvature, 1.0, 4.0, 3.0]), np.zeros(4))
    state, direction = _block([0.0, 0.0, 0.0, 0.0]), _block([1.0, 0.0, 0.0, 0.0])
    evaluation = problem.evaluate(state)
    workspace = FeasibleProbeWorkspace.allocate(problem.vector_factory)
    monkeypatch.setattr(problem, "vector_factory", lambda: pytest.fail("probe allocated a vector"))
    for _ in range(3):
        result = bounded_feasible_probes(
            problem,
            state,
            evaluation,
            problem.H,
            directions=(direction,),
            budget=6,
            workspace=workspace,
        )
        assert result.hvps == 1
        assert result.status == (
            "stationary_unstable" if curvature < 0 else "no_negative_curvature_detected"
        )
        assert result.objective_evaluations == (1 if curvature < 0 else 0)


@pytest.mark.parametrize("block", ["mechanical", "damage"])
@pytest.mark.parametrize("target", ["state", "workspace"])
@pytest.mark.parametrize("cross_block", [False, True])
def test_probe_rejects_numpy_storage_alias_before_mutation(block, target, cross_block, monkeypatch):
    problem = Quadratic(np.eye(4), np.zeros(4))
    state = _block([1.0, 2.0, 3.0, 4.0])
    workspace = FeasibleProbeWorkspace.allocate(problem.vector_factory)
    owner = state if target == "state" else workspace.direction
    source_name = {"mechanical": "damage", "damage": "mechanical"}[block] if cross_block else block
    # Distinct ndarray and vector wrappers, same underlying writable bytes.
    setattr(workspace.gradient, block, getattr(owner, source_name).view())
    before = (state.mechanical.copy(), state.damage.copy())
    monkeypatch.setattr(problem, "copy_gradient", lambda *a: pytest.fail("mutation began"))
    with pytest.raises(ValueError, match="disjoint writable storage"):
        bounded_feasible_probes(
            problem, state, None, None, directions=(), budget=1, workspace=workspace
        )
    np.testing.assert_array_equal(state.mechanical, before[0])
    np.testing.assert_array_equal(state.damage, before[1])


def test_probe_independent_numpy_blocks_may_share_readonly_weights():
    problem = Quadratic(np.eye(4), np.zeros(4))
    state = _block([0.0] * 4)
    workspace = FeasibleProbeWorkspace.allocate(problem.vector_factory)
    weights = np.ones(2)
    weights.setflags(write=False)
    for vector in (
        state,
        workspace.direction,
        workspace.action,
        workspace.gradient,
        workspace.trial,
        workspace.signed,
    ):
        vector.weights = weights
    report = bounded_feasible_probes(
        problem,
        state,
        problem.evaluate(state),
        problem.H,
        directions=(),
        budget=1,
        workspace=workspace,
    )
    assert report.status == "curvature_inconclusive"


def test_probe_taichi_storage_identity_and_shared_weights(monkeypatch):
    import copy
    from types import SimpleNamespace

    import taichi as ti
    from taichi.lang.field import ScalarField
    from taichi.lang.matrix import MatrixField

    from tisolvers.utils import EnergyVectorSpace, TaichiEnergyBlockVector

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=False, **_TI_CACHE)
    weights = ti.field(ti.f64, shape=(2,))
    weights.fill(1.0)
    space = EnergyVectorSpace("alias-test", "rms", "shared", "symmetric_tensor_3x3", 1.0, 1.0)

    def factory():
        return TaichiEnergyBlockVector(
            ti.Matrix.field(3, 3, ti.f64, shape=(2,)),
            ti.field(ti.f64, shape=(2,)),
            weights,
            space=space,
            projector=lambda out, source: out.copy_from(source),
        )

    state = factory()
    state.mechanical.fill(2.0)
    state.damage.fill(0.25)
    workspace = FeasibleProbeWorkspace.allocate(factory)
    before = (state.mechanical.to_numpy(), state.damage.to_numpy())
    for owner in (state, workspace.direction):
        for block in ("mechanical", "damage"):
            aliased = copy.copy(workspace)
            aliased.gradient = copy.copy(workspace.gradient)
            field = getattr(owner, block)
            # New Python Field wrapper around the same scalar SNode members.
            wrapper = (
                MatrixField(field.vars, 3, 3)
                if block == "mechanical"
                else ScalarField(field.vars[0])
            )
            assert wrapper is not field
            setattr(aliased.gradient, block, wrapper)
            problem = SimpleNamespace(copy_gradient=lambda *a: pytest.fail("mutation began"))
            with monkeypatch.context() as guard:
                for cls in {type(state.mechanical), type(state.damage)}:
                    guard.setattr(cls, "to_numpy", lambda *a, **kw: pytest.fail("field download"))
                with pytest.raises(ValueError, match="disjoint writable storage"):
                    bounded_feasible_probes(
                        problem, state, None, None, directions=(), budget=1, workspace=aliased
                    )
    # Cross-block alias: scalar damage shares a matrix component's storage.
    aliased = copy.copy(workspace)
    aliased.gradient = copy.copy(workspace.gradient)
    aliased.gradient.damage = state.mechanical.get_scalar_field(1, 2)
    with pytest.raises(ValueError, match="disjoint writable storage"):
        bounded_feasible_probes(
            problem, state, None, None, directions=(), budget=1, workspace=aliased
        )
    np.testing.assert_array_equal(state.mechanical.to_numpy(), before[0])
    np.testing.assert_array_equal(state.damage.to_numpy(), before[1])
    # Distinct writable fields sharing the immutable metric field remain valid.
    problem = SimpleNamespace(copy_gradient=lambda out, evaluation: out.copy_from(state))
    report = bounded_feasible_probes(
        problem, state, None, None, directions=(), budget=1, workspace=workspace
    )
    assert report.status == "curvature_inconclusive"
