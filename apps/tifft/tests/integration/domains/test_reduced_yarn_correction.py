"""``ReducedCohesiveCorrection`` on the warp yarn of the fiber-rupture deck.

The reduced operator is the derivative of the refreshed production force, the
opening reference survives the guard re-baseline, and the axial fiber branch is
refused.
"""

from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
import yarn_cohesive_deck as yarn
from fiber_channel_deck import build_fiber_bridge, damage_cfg, fiber_configs

from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.strategies.sub_solvers import PFFSubSolver
from tifft.Sim_managers.wiring.reduced_cohesive_correction import ReducedCohesiveCorrection
from tisolvers.utils.layout import Layout


def _bridge_and_pff(configs=None):
    """Fiber deck with bounds irreversibility and a primary PFF sub-solver wired to it."""
    with patch.object(
        yarn,
        "SimDataBridge",
        partial(
            yarn.SimDataBridge,
            irreversibility_mode="bounds",
            snapback_fence="warn",
            cohesive_phase_mass="frozen",
        ),
    ):
        bridge = build_fiber_bridge(configs)
    sd = bridge.sim_data
    cfg = damage_cfg(kkt_tol=1e-4)
    bundle = SolverFactory.build_damage(
        cfg.phi_solver, Layout(ndim=3, dims=tuple(sd.dims), kind="scalar"), dtype=sd.default_fp
    )
    bundle.solver.finalize()
    pff = PFFSubSolver(bundle, cfg)
    pff.set_operator_builder(bridge.pff_operator_builder)
    pff.set_rhs_builder(bridge.pff_rhs_builder)
    pff.set_residual_scale_provider(bridge.pff_residual_scale_provider)
    return bridge, pff


def test_opening_reference_survives_the_guard_rebaseline():
    """The guard re-take after the first refresh must not move the opening reference.

    see lesson L292
    """
    bridge, pff = _bridge_and_pff()
    sd = bridge.sim_data
    yarn.set_uniform_strain(sd, np.diag([0.0, 0.002, 0.0]))
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()
    bridge._damage_full.fill(6e-5)
    bridge.gather_damage_from_full()
    bridge.update_history_for_domain()
    c = ReducedCohesiveCorrection(bridge, pff, yarn_material_ids=(1,), include_composites=False)

    # The two buffer sets must be physically distinct, or the re-take aliases them again.
    guards = {id(snap) for _, snap, _ in c.coefficient_snapshots}
    assert guards.isdisjoint({id(snap) for _, snap, _ in c.opening_snapshots})
    assert c.opening_snapshots, "no opening reference registered"

    bridge.allocate_candidate_checkpoint()
    bridge.begin_candidate_checkpoint()
    try:
        c.step, c.evaluations = 0, 0
        c.pack()
        entry = {d.mat_id: d.yarn_cohesive.a1.to_numpy().copy() for d in c.yarn_domains}
        # The SAME methods `attempt` calls, so a regression there fails here. The
        # refresh's effect on a1 is written directly rather than driven physically:
        # this fixture's a1 does not evolve under a refresh, and the contract under
        # test is the ORDER of the copies, not the constitutive law.
        c.take_candidate_snapshots()
        refreshed = {}
        for d in c.yarn_domains:  # stand in for evaluate(guard=False)
            moved = entry[d.mat_id] + 0.25
            d.yarn_cohesive.a1.from_numpy(moved)
            refreshed[d.mat_id] = moved
        c.rebaseline_guard()

        # The opening reference must still be the candidate-entry a1...
        for mat_id, snap in c.yarn_opening_a1.items():
            np.testing.assert_array_equal(snap.to_numpy(), entry[mat_id])
            assert np.any(refreshed[mat_id] != entry[mat_id]), "no discrimination"
        # ...while the guard baseline did follow the refresh.
        for slot, name in enumerate(c.coefficient_names):
            if name.startswith("yarn.") and name.endswith(".a1"):
                mat_id = int(name.split(".")[1])
                np.testing.assert_array_equal(
                    c.coefficient_snapshots[slot][1].to_numpy(), refreshed[mat_id]
                )
    finally:
        bridge.abandon_candidate_checkpoint()
        bridge.rollback_load_step_transaction()


@pytest.mark.parametrize("accepted_seed", [False, True])
def test_warp_reduced_operator_matches_refreshed_force(accepted_seed):
    bridge, pff = _bridge_and_pff()
    sd = bridge.sim_data
    yarn.set_uniform_strain(sd, np.diag([0.0, 0.002, 0.0]))
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()
    bridge._damage_full.fill(6e-5)
    bridge.gather_damage_from_full()
    bridge.update_history_for_domain()
    if accepted_seed:
        # Exercise the accepted-latch branch as well as live initiation.
        bridge.commit_load_step_transaction()
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        bridge._damage_full.fill(8e-5)
        bridge.gather_damage_from_full()
        bridge.update_history_for_domain()
    c = ReducedCohesiveCorrection(bridge, pff, yarn_material_ids=(1,), include_composites=False)
    bridge.allocate_candidate_checkpoint()
    bridge.begin_candidate_checkpoint()
    accepted = [
        (live, live.to_numpy()) for _, live, _ in bridge._candidate_checkpoint_buffers["fields"]
    ]
    try:
        c.step, c.evaluations = 0, 0
        c.pack()
        # The candidate-entry copies `attempt` takes, in the same order: the opening
        # reference is the PRE-refresh a1 and must not move afterwards.
        c.take_candidate_snapshots()
        c.evaluate()
        c.assemble()
        assert np.any(c.mass_delta.to_numpy() != 0)
        x0 = c.x.to_numpy()
        mask = c.mask.to_numpy().astype(bool)
        assert np.array_equal(mask, yarn.phases() == 1)
        rng = np.random.default_rng(13)
        direction = rng.normal(size=x0.shape) * mask
        direction /= np.linalg.norm(direction)
        physical_direction = direction / c.scale.to_numpy()
        c.input.from_numpy(physical_direction)
        c.apply(c.output, c.input)
        exact = c.output.to_numpy() + c.mass_delta.to_numpy() * physical_direction

        def force(x):
            c.x.from_numpy(x)
            c.evaluate()
            c.apply(c.output, c.phi)
            rhs = bridge.pff_rhs_builder(None, None, c.phi)
            return c.output.to_numpy() - rhs.to_numpy()

        errors = []
        for h in (1e-3, 1e-4, 1e-5):
            fd = (force(x0 + h * direction) - force(x0 - h * direction)) / (2 * h)
            errors.append(np.linalg.norm((fd - exact)[mask]) / np.linalg.norm(exact[mask]))
        assert min(errors) < 1e-4, errors
        c.x.from_numpy(x0)
        c.evaluate()
        before = np.linalg.norm(c.F.to_numpy())
        result = c.solver.solve(c.x, c.F, max_iters=3, tol=0.1, collect_history=True)
        c.evaluate()
        after = np.linalg.norm(c.F.to_numpy())
        assert after < before, (before, after, result)
        assert np.max(np.abs(c.x.to_numpy() - x0)) > 0
    finally:
        bridge.abandon_candidate_checkpoint()
        for live, old in accepted:
            np.testing.assert_array_equal(live.to_numpy(), old)
        bridge.rollback_load_step_transaction()


# Mixed-mode transverse load on yarn 1 (crack normal y, in-plane tangent x): with
# shear on the plane a1 depends on damage, so a refresh can move it (pure mode I
# keeps B == 0 and a1 constant).
MIXED_STRAIN = np.array([[0.0, 1.0e-3, 0.0], [1.0e-3, 2.0e-3, 0.0], [0.0, 0.0, 0.0]])
# Damage the incoming coefficients were built at, and the damage the bounded
# pass left before the correction is invoked (the gap makes the entry a1 stale).
REFRESH_DAMAGE, ENTRY_DAMAGE = 1.0e-4, 5.0e-2


def test_jvp_matches_the_refreshed_force_when_the_refresh_moves_a1():
    """Mixed-mode load with stale incoming coefficients: the refresh moves a1 and the
    JVP still converges second order to the production residual derivative."""
    bridge, pff = _bridge_and_pff()
    sd = bridge.sim_data
    yarn.set_uniform_strain(sd, MIXED_STRAIN)
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()  # lower bound 0: every step below is feasible
    bridge._damage_full.fill(REFRESH_DAMAGE)
    bridge.gather_damage_from_full()
    bridge.update_history_for_domain()
    bridge._damage_full.fill(ENTRY_DAMAGE)
    bridge.gather_damage_from_full()  # no refresh: a1 enters the candidate stale

    c = ReducedCohesiveCorrection(bridge, pff, yarn_material_ids=(1,), include_composites=False)
    assert c.coefficient_scopes[c.coefficient_names.index("yarn.1.a1")] == "dynamic_a1", (
        "a1 must be a differentiated input, not a frozen coefficient, or the chain "
        "term this test exercises is compiled out"
    )
    bridge.allocate_candidate_checkpoint()
    bridge.begin_candidate_checkpoint()
    accepted = [
        (live, live.to_numpy()) for _, live, _ in bridge._candidate_checkpoint_buffers["fields"]
    ]
    try:
        c.step, c.evaluations = 0, 0
        c.pack()
        entry_a1 = {d.mat_id: d.yarn_cohesive.a1.to_numpy().copy() for d in c.yarn_domains}
        # `attempt`'s prologue verbatim: candidate-entry copies, one unguarded refresh,
        # then the guard baseline re-take. The opening reference must NOT move with it.
        c.take_candidate_snapshots()
        c.evaluate(guard=False)
        c.rebaseline_guard()
        refreshed_a1 = {d.mat_id: d.yarn_cohesive.a1.to_numpy().copy() for d in c.yarn_domains}

        movement = {}
        for mat_id, a_in in entry_a1.items():
            a_out = refreshed_a1[mat_id]
            movement[mat_id] = float(np.min(np.abs(a_out - a_in) / np.abs(a_in)))
            assert movement[mat_id] > 1e-2, (
                f"the refresh left a1 of yarn {mat_id} where it was (min relative move "
                f"{movement[mat_id]:.3e}); the test would not discriminate the two references"
            )

        c.evaluate()
        c.assemble()
        assert np.any(c.mass_delta.to_numpy() != 0)
        x0 = c.x.to_numpy()
        mask = c.mask.to_numpy().astype(bool)
        assert np.array_equal(mask, yarn.phases() == 1)
        base = {
            "phi": c.phi.to_numpy(),
            "F": c.F.to_numpy(),
            "mass_delta": c.mass_delta.to_numpy(),
            "install_free": c.install_free.to_numpy(),
            "natural_free": c.natural_free.to_numpy(),
        }
        contact = {d.mat_id: d.yarn_cohesive.contact_state.to_numpy() for d in c.yarn_domains}
        lower = c.lower.to_numpy()

        rng = np.random.default_rng(13)
        direction = rng.normal(size=x0.shape) * mask
        direction /= np.linalg.norm(direction)
        physical_direction = direction / c.scale.to_numpy()
        c.input.from_numpy(physical_direction)
        c.apply(c.output, c.input)
        exact = c.output.to_numpy() + c.mass_delta.to_numpy() * physical_direction

        def force(x):
            """The production residual at `x`, with every branch pinned to the base."""
            c.x.from_numpy(x)
            c.evaluate()  # guarded: a coefficient or contact drift raises here
            phi = c.phi.to_numpy()
            assert np.all(phi[mask] > lower[mask]) and np.all(phi[mask] < 1.0)
            for d in c.yarn_domains:
                np.testing.assert_array_equal(
                    d.yarn_cohesive.contact_state.to_numpy(), contact[d.mat_id]
                )
            np.testing.assert_array_equal(c.install_free.to_numpy(), base["install_free"])
            np.testing.assert_array_equal(c.natural_free.to_numpy(), base["natural_free"])
            c.apply(c.output, c.phi)
            rhs = bridge.pff_rhs_builder(None, None, c.phi)
            return c.output.to_numpy() - rhs.to_numpy()

        # Steps in PACKED units; `scale` is a1_accepted, so the largest moves damage by
        # ~4.5e-3 and the smallest by ~4.5e-6 -- all strictly inside [lower, 1].
        errors = []
        for h in (1e2, 1e1, 1e0, 1e-1):
            fd = (force(x0 + h * direction) - force(x0 - h * direction)) / (2 * h)
            errors.append(float(np.linalg.norm((fd - exact)[mask]) / np.linalg.norm(exact[mask])))
        # Second order: each tenfold step reduction must cut the error ~100x. A tangent
        # linearised at the wrong a1 plateaus instead, at whatever that error is worth.
        ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
        assert all(r > 25.0 for r in ratios), (errors, ratios)
        assert errors[-1] < 1e-7, errors

        # Exact restoration: re-evaluating at the base point reproduces it bit-for-bit.
        c.x.from_numpy(x0)
        c.evaluate()
        c.assemble()
        for name, old in base.items():
            np.testing.assert_array_equal(getattr(c, name).to_numpy(), old, err_msg=name)
        for mat_id, a_out in refreshed_a1.items():
            live = next(d for d in c.yarn_domains if d.mat_id == mat_id).yarn_cohesive
            np.testing.assert_array_equal(live.a1.to_numpy(), a_out)
            # ... and the reference the tangent above was built on is still a_in.
            np.testing.assert_array_equal(c.yarn_opening_a1[mat_id].to_numpy(), entry_a1[mat_id])
    finally:
        bridge.abandon_candidate_checkpoint()
        for live, old in accepted:
            np.testing.assert_array_equal(live.to_numpy(), old)
        bridge.rollback_load_step_transaction()


def test_axial_fiber_branch_is_rejected() -> None:
    knobs = {"formulation": "wu_nguyen_axial", "ell": 0.065}
    bridge, pff = _bridge_and_pff(fiber_configs(knobs, knobs))
    with pytest.raises(ValueError, match=r"does not linearize.*axial"):
        ReducedCohesiveCorrection(bridge, pff, yarn_material_ids=(1,), include_composites=False)
