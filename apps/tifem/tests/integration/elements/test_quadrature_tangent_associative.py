"""``physics.mechanics.element_tangent: quadrature`` with ``log_strain_associative`` cards.

The registered finite-strain behaviour with its J2, Hill and Yld criteria. Action, diagonal and
nodal 3x3 blocks equal those of the stored element tangents on a distorted mesh with turned
elements, for one card and for two cards side by side. A failed return map voids the tangent of
its card as in the stored form, and a run cuts its step back after one. Whole loading, unloading
and reloading runs take the same Newton iterations.
"""

from unittest.mock import patch

import numpy as np
import pytest
from _helpers.quadrature_tangent import (
    STATES,
    TANGENTS,
    action,
    build_model,
    direction,
    excess,
    linearised,
    load_cycle,
    mirrored,
    run_cycle,
    set_log_strain_start,
)

pytestmark = [
    pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test"),
    pytest.mark.small_models,
]

FINITE = "total_lagrangian"
J2, HILL, RATE = ("associative_j2",), ("associative_hill48",), ("associative_rate",)
YLD2004, YLD2011 = ("associative_yld2004",), ("associative_yld2011",)
HILL_PAIR = ("associative_hill48_straight", "associative_hill48_turned")
"""Two cards with one law, each with an orientation of its own; they run as one card."""
CARDS = ("associative_soft", "associative_hard")
"""Two cards run with full HEX8, and share the start and the observation of a trial."""


def _build(directory, family, laws, tangent, edit=None):
    def change(raw):
        # Two cards run without a predictor only.
        raw["solver"]["mechanical"]["load_predictor"] = "none"
        if edit is not None:
            edit(raw)

    return build_model(directory, family, FINITE, laws, tangent=tangent, edit=change)


def _compare(stored, model):
    """The three operators of both forms at every state; returns those of the stored form at the
    last one and the displacement there."""
    points = model.local.points
    v = direction(points)
    products = {}
    for state, share_hard in STATES.items():
        results = []
        for m in (stored, model):
            u = set_log_strain_start(m.sim, points, share_hard)
            results.append(linearised(m.op, m.sim, u, v))
        flowing = np.mean(model.sim.ep_t.to_numpy() > model.sim.ep_t0.to_numpy())
        assert flowing == pytest.approx(1.0 - share_hard), state
        for name, reference in results[0].items():
            assert excess(results[1][name], reference) <= 1.0, (state, name)
        products[state] = results[0]
    loaded = products["loaded"]["action"]
    assert excess(loaded, products["unloaded"]["action"]) > 1.0e6
    assert excess(loaded, products["yielding"]["action"]) > 1.0e6
    return products["yielding"], u


@pytest.mark.parametrize(
    ("family", "laws"),
    [
        pytest.param("hex8", HILL, id="hex8-hill48"),
        pytest.param("hex20", J2, id="hex20-j2"),
        pytest.param("tet4", YLD2004, id="tet4-yld2004"),
        pytest.param("tet10", YLD2011, id="tet10-yld2011"),
        pytest.param("tet4", HILL_PAIR, id="tet4-two-hill48-cards"),
    ],
)
def test_action_diagonal_and_blocks_equal_the_stored_tangent(tmp_path, family, laws):
    stored, model = (_build(tmp_path / tangent, family, laws, tangent) for tangent in TANGENTS)
    if len(laws) > 1:
        # The orientation of its own card, before ``_compare`` sets the same by hand.
        turned = np.arange(model.sim.NELM) % 2
        np.testing.assert_array_equal(model.sim.orient_id.to_numpy(), turned)
    last, u = _compare(stored, model)

    # The tangent stays that of the last update: neither a residual at another displacement, as
    # in a line search, nor a change of anything the law reads moves it.
    v = direction(model.local.points)
    model.sim.Displacement.from_numpy(u + 1.0e-3 * v)
    model.op.assemble_residual(None, None, None)
    for name in ("Displacement", "Displacement0", "be_t0", "ep_t0", "Stress"):
        getattr(model.sim, name).fill(0.0)
    assert excess(action(model.op, v), last["action"]) <= 1.0


def test_two_cards_and_a_failed_return_map_of_one_of_them(tmp_path):
    """With two cards the solve reads a failure with the residual norm, so nothing raises here:
    the failed card adds nothing to the tangent, and the other card keeps its part."""
    stored, model = (_build(tmp_path / tangent, "hex8", CARDS, tangent) for tangent in TANGENTS)
    good, u = _compare(stored, model)
    v = direction(model.local.points)
    failed = []
    for m in (stored, model):
        op, sim = m.op, m.sim
        flags = list(op.trial_state_fields().values())
        assert [int(flag[None]) for flag in flags] == [0, 0]
        # No admissible start for the second card: its elastic strain has no logarithm.
        be = sim.be_t0.to_numpy()
        broken = be.copy()
        broken[op.group_operators[1].integrator._group_elem_host, :, 0] = -1.0
        sim.be_t0.from_numpy(broken)
        failed.append(linearised(op, sim, u, v))
        assert int(flags[0][None]) == 0 and int(flags[1][None]) > 0

        sim.be_t0.from_numpy(be)
        for flag in flags:
            flag[None] = 0
        again = linearised(op, sim, u, v)
        for name, reference in good.items():
            assert excess(again[name], reference) <= 1.0, name
    for name in ("action", "diagonal"):
        assert excess(failed[1][name], failed[0][name]) <= 1.0, name
    assert excess(failed[1]["action"], good["action"]) > 1.0e6


def test_only_the_stress_scratch_is_allocated_and_the_law_runs_once_per_update(tmp_path):
    model = _build(tmp_path, "hex8", CARDS, "quadrature")
    op, sim = model.op, model.sim
    sim.dt = 0.1
    assert getattr(sim, "Ktangent", None) is None
    scratch = sim._execution_storage._tl_scratch
    assert scratch.cmat is None
    assert scratch.payload_bytes == sim.NELM * sim.element.nGP * 9 * 8
    integrators = [group.integrator for group in op.group_operators]
    for integrator in integrators:
        assert integrator._tl_Cmat is None and integrator._tl_Spk2 is scratch.spk2
        assert integrator._qt_points.shape == (sim.NELM // 2, sim.element.nGP)
        assert integrator._qt_points.n == 42
        assert integrator._qt_displacement is integrators[0]._qt_displacement

    # One launch of the law per card and update, none per application.
    first = integrators[0]
    with patch.object(first, "_fs_store_kernel", wraps=first._fs_store_kernel) as launch:
        op.update_operator(None, {"force": True})
        assert [call.args for call in launch.call_args_list] == [(False,)]
        action(op, direction(sim.position.to_numpy()))
        assert launch.call_count == 1


@pytest.mark.parametrize("laws", [HILL, HILL_PAIR], ids=["one-card", "two-cards-of-one-law"])
def test_a_failed_return_map_of_one_law_raises_and_leaves_the_history(tmp_path, laws):
    model = _build(tmp_path, "tet4", laws, "quadrature")
    op, sim, points = model.op, model.sim, model.local.points
    v = direction(points)
    u = set_log_strain_start(sim, points, 0.5)
    before = linearised(op, sim, u, v)
    history = sim.be_t.to_numpy(), sim.ep_t.to_numpy()
    sim.Displacement.from_numpy(mirrored(points))
    with pytest.raises(RuntimeError, match="constitutive update FAILED"):
        op.update_operator(None, {"force": True})
    np.testing.assert_array_equal(sim.be_t.to_numpy(), history[0])
    np.testing.assert_array_equal(sim.ep_t.to_numpy(), history[1])
    after = linearised(op, sim, u, v)
    for name in before:
        assert excess(after[name], before[name]) <= 1.0, name

    # A failed residual leaves the tangent of the last update in use.
    sim.Displacement.from_numpy(mirrored(points))
    with pytest.raises(RuntimeError, match="constitutive update FAILED"):
        op.assemble_residual(None, None, None)
    np.testing.assert_array_equal(action(op, v), after["action"])


def test_an_unarmed_integrator_is_refused():
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import FiniteStrainMechanicalIntegrator

    integrator = object.__new__(FiniteStrainMechanicalIntegrator)
    integrator._formulation, integrator._finite_strain_state_hist = "small_strain", False
    with pytest.raises(NotImplementedError, match="registered total-Lagrangian route only"):
        integrator._qt_point_form()


@pytest.mark.parametrize(
    ("family", "laws", "analysis"),
    [
        ("hex8", CARDS, "quasi_static"),
        ("tet4", RATE, "quasi_static"),
        ("hex8", RATE, "implicit_dynamic"),
    ],
    ids=["two-cards", "hill48", "dynamic-hill48"],
)
def test_a_load_cycle_takes_the_same_newton_iterations(tmp_path, family, laws, analysis):
    """The cards are rate dependent. Without rate dependence every flowing point starts a step on
    its yield surface, where round-off decides between the elastic and the plastic tangent of the
    first iterate.
    """
    runs = []
    for tangent in TANGENTS:
        model = _build(tmp_path / tangent, family, laws, tangent, load_cycle(analysis))
        runs.append(run_cycle(model, "Displacement", "ep_t"))
    strain = [state["ep_t"].max() for _, state in runs[0]]
    assert strain[1] > 5.0e-3 and strain[-1] > strain[1]
    assert [count for count, _ in runs[1]] == [count for count, _ in runs[0]]
    for (_, stored), (_, quadrature) in zip(*runs, strict=True):
        assert excess(quadrature["Displacement"], stored["Displacement"], rtol=1.0e-7) <= 1.0
        assert excess(quadrature["ep_t"], stored["ep_t"], rtol=1.0e-6) <= 1.0


def test_a_step_with_a_failed_return_map_is_cut_back(tmp_path):
    """The end is pushed through the last elements in one step: the first trial turns them
    inside out, and the return map of their points fails. Twenty smaller steps go through.

    With ten smaller steps, a change of the load by 1e-13 decides whether the first of them
    fails as well, and the end of the run depends on the cuts it took.
    """

    def push(raw):
        load_cycle(pull=-1.2)(raw)
        cutback = {"enabled": True, "factor": 0.05, "max_cuts": 2, "grow_after": 100}
        raw["solver"]["time"] = {"total": 0.5, "dt": 0.5, "n_steps": 1, "cutback": cutback}

    runs = []
    for tangent in TANGENTS:
        model = _build(tmp_path / tangent, "hex8", CARDS, tangent, push)
        strategy = model.manager.strategy
        strategy.initialize()
        # Asked only where the flag of a card voided the residual of the trial.
        failure = strategy._material_trial_failure
        with patch.object(strategy, "_material_trial_failure", wraps=failure) as failures:
            result = strategy._advance_execution_step(0)
        assert result.converged and failures.call_count == 1
        cutback = result.metadata["cutback"]
        assert (cutback["cuts"], cutback["substeps"]) == (1, 20)
        runs.append((model.sim.Displacement.to_numpy(), model.sim.ep_t.to_numpy()))
    assert runs[0][1].max() > 0.1
    for reference, value in zip(*runs, strict=True):
        assert excess(value, reference, rtol=1.0e-6) <= 1.0
