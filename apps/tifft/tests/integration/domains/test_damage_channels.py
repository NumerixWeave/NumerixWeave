"""Damage channels: the primary phase field plus one fiber channel per tow.

A deck without fiber blocks lists only the primary channel; a fiber deck
attaches, outputs, transacts, checkpoints and solves each fiber channel
independently of the primary one, including under anisotropic ``ell``.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import yarn_cohesive_deck as yarn
from fiber_channel_deck import build_fiber_bridge, damage_cfg

from tifft.Sim_managers.wiring.damage_channels import FiberDamageChannel, PrimaryDamageChannel

GOLDEN = Path(__file__).with_name("golden") / "yarn_fiber_pure_e3.npz"

# Computed damage fields come out of iterative solves whose reductions (and, on CUDA, whose
# multiply-add contraction) depend on the backend and launch order, so two solves agree to
# round-off, not bit for bit. A coupling or leaked state moves them by far more than this.
_SOLVE_RTOL = 1e-12
_DAMAGE_ATOL = 1e-12  # damage lies in [0, 1]


def _assert_golden(actual, desired, name):
    """``actual`` matches the CPU-captured ``desired`` to round-off.

    Integer arrays (flags, contact states) and all-zero arrays must match exactly; float
    arrays use ``rtol=1e-12`` with ``atol`` scaled to the array's largest magnitude.
    """
    desired = np.asarray(desired)
    if desired.dtype.kind in "iub" or not np.any(desired):
        np.testing.assert_array_equal(actual, desired, err_msg=name)
        return
    atol = 1e-12 * float(np.abs(desired).max())
    np.testing.assert_allclose(actual, desired, rtol=1e-12, atol=atol, err_msg=name)


# ---------------------------------------------------------------------------
# One-channel deck
# ---------------------------------------------------------------------------
class TestSingleChannelDeck:
    def test_registry_lists_exactly_the_primary_channel(self):
        bridge = yarn.build_bridge()
        channels = bridge.damage_channels
        assert len(channels) == 1 and isinstance(channels[0], PrimaryDamageChannel)
        assert channels[0].gradient_operator == "spectral"
        assert channels[0].output_field == "damage_full"
        assert not bridge.has_secondary_damage_channels
        assert bridge.solve_secondary_damage_channels(0) == {
            "max_abs": 0.0,
            "relative_l2": 0.0,
            "converged": True,
            "channels": {},
            "pair_domains_refreshed": 0,
        }
        # no fiber-channel names in the output table
        fields = bridge.field_provider(0)
        assert not any(name.startswith("damage_fiber_") for name in fields)


# ---------------------------------------------------------------------------
# Fiber deck: attach, registry, output, transaction
# ---------------------------------------------------------------------------
class TestFiberChannelInfrastructure:
    def test_reduced_phase_mass_policy_reaches_yarn_and_fiber_records(self):
        bridge = build_fiber_bridge(cohesive_phase_mass="reduced")
        yarn_records = [
            domain.yarn_cohesive
            for domain in bridge._dm.domains
            if getattr(domain, "yarn_cohesive", None) is not None
        ]
        assert yarn_records and all(record.phase_mass_reduced for record in yarn_records)
        assert len(bridge._dm.fiber_families) == 2
        assert all(state.phase_mass_reduced for state in bridge._dm.fiber_families.values())

    def test_attach_registry_coverage_and_output_names(self):
        bridge = build_fiber_bridge()
        channels = bridge.damage_channels
        assert isinstance(channels[0], PrimaryDamageChannel)
        fibers = [c for c in channels if isinstance(c, FiberDamageChannel)]
        assert [c.name for c in fibers] == ["fiber_m1", "fiber_m2"]
        assert bridge.has_secondary_damage_channels
        for ch in fibers:
            rec = ch.record
            dom = ch.participants[0]
            # compact dof order == record order k
            np.testing.assert_array_equal(
                ch.grad.dof_to_flat.to_numpy(), dom.voxel_indices.to_numpy()
            )
            cov = ch.coverage
            assert cov["n_active"] == dom.n_voxels == ch.ndof
            assert cov["n_isolated"] == 0 and cov["n_active_stencils"] > 0
            assert ch.gradient_operator == "compact_fd_neumann"
            assert ch.output_field == f"damage_{ch.name}_full"
            # fiber default crack density: single surface -> gc_scale == 1
            assert rec.params["crack_density"] == "single_surface"
            np.testing.assert_allclose(rec.gc_scale.to_numpy(), 1.0, rtol=1e-12)
            # a1 seeded at the mode-I calibration 4 K_n G_Ic / X_t^2
            assert rec.a1.to_numpy()[0] == pytest.approx(
                4.0 * rec.K_n_ref * rec.G_Ic / rec.X_t**2, rel=1e-12
            )
            # fixed-frame plane operators: A_TF is n·C·a of the yarn stiffness
            assert abs(float(rec.axis_unit @ dom.yarn_cohesive.normal_unit)) < 1e-12
            assert rec.kappa_Gamma == pytest.approx(yarn.YARN_PF["kappa"] / rec.beta)
        # the provider returns only the requested names: ask for the fiber carriers
        bridge._output_field_names = [
            *bridge._output_field_names,
            *(c.output_field for c in fibers),
        ]
        fields = bridge.field_provider(0)
        for ch in fibers:
            full = fields[ch.output_field].to_numpy()
            assert full.shape == tuple(bridge._sim_data.dims)
            mask = yarn.voxel_mask(bridge._sim_data, [ch.participants[0]])
            assert np.all(full[~mask] == 0.0)

    def test_transaction_rollback_commit_and_prev_snapshot(self):
        bridge = build_fiber_bridge()
        sd = bridge._sim_data
        ch = bridge.damage_channels[1]
        rec = ch.record
        a = rec.axis_unit
        before = {name: f.to_numpy().copy() for name, f in rec.transaction_fields}
        # every fiber field is inside the yarn record's transaction enumeration
        names = [name for name, _ in ch.participants[0].yarn_cohesive.transaction_fields]
        assert all(f"fiber.{n}" in names for n, _ in rec.transaction_fields)
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        # axial tension well above X_t initiates the fiber plane
        yarn.set_uniform_strain(sd, 5.0e-2 * np.outer(a, a))
        bridge.update_history_for_domain()
        assert np.all(rec.H_env_new.to_numpy() > 0.0) and np.all(rec.a1_locked.to_numpy() == 1)
        assert np.all(rec.history.to_numpy() > 0.0)
        np.testing.assert_array_equal(rec.H_env.to_numpy(), before["H_env"])  # committed untouched
        rec.damage.from_numpy(np.full(rec.n_voxels, 0.4))
        bridge.rollback_load_step_transaction()
        for name, f in rec.transaction_fields:
            np.testing.assert_array_equal(f.to_numpy(), before[name], err_msg=name)
        # commit promotes the trial pair and the prev snapshot pins the bound
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        yarn.set_uniform_strain(sd, 5.0e-2 * np.outer(a, a))  # rollback restored the strain too
        rec.damage.from_numpy(np.full(rec.n_voxels, 0.25))  # pretend a solve moved phi_F
        bridge.update_history_for_domain()
        bridge.commit_load_step_transaction()
        np.testing.assert_array_equal(rec.B_hist.to_numpy(), rec.B_hist_new.to_numpy())
        np.testing.assert_array_equal(rec.H_env.to_numpy(), rec.H_env_new.to_numpy())
        assert np.all(rec.H_env.to_numpy() > 0.0)
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        np.testing.assert_array_equal(rec.damage_prev.to_numpy(), np.full(rec.n_voxels, 0.25))
        np.testing.assert_array_equal(rec.history_prev.to_numpy(), rec.history.to_numpy())
        bridge.rollback_load_step_transaction()

    def test_pure_yarn_fiber_golden_is_reproduced_to_round_off(self):
        """The pure-yarn fiber deck replays the captured golden to round-off.

        The golden was captured on the CPU backend; CUDA contracts multiply-adds and orders
        reductions differently, so computed floats are compared with ``_assert_golden``.
        Integer flags, the seeded damage input and all-zero fields stay exact.
        """
        gold = np.load(GOLDEN)
        bridge = build_fiber_bridge()
        sd = bridge._sim_data
        fibers = [c for c in bridge.damage_channels if getattr(c, "kind", "") == "fiber"]
        rec1 = fibers[0].record
        a = rec1.axis_unit
        n = fibers[0].participants[0].yarn_cohesive.normal_unit
        rng = np.random.default_rng(7)
        loads = [
            2.0e-3 * np.outer(a, a),
            2.0e-3 * np.outer(a, a) + 6.0e-4 * (np.outer(a, n) + np.outer(n, a)),
            -1.0e-3 * np.outer(a, a) + 8.0e-4 * np.outer(n, n),
        ]
        for s, eps in enumerate(loads):
            bridge.begin_load_step_transaction()
            bridge.snapshot_damage_prev_for_load_step()
            yarn.set_uniform_strain(sd, eps)
            dmg = np.clip(0.2 * rng.random(sd.damage.shape[0]), 0.0, 0.9)
            np.testing.assert_array_equal(dmg, gold[f"step{s}/damage"])
            sd.damage.from_numpy(dmg)
            bridge.update_history_for_domain()
            sec = bridge.solve_secondary_damage_channels(s)
            sd.Calc_Stress(sd.res1, sd.res2)
            _assert_golden(yarn.as_numpy(sd.res1), gold[f"step{s}/stress"], "stress")
            _assert_golden(sd.History.to_numpy(), gold[f"step{s}/History"], "History")
            assert float(sec["max_abs"]) == pytest.approx(
                float(gold[f"step{s}/max_abs"]), rel=1e-12, abs=0.0
            )
            for ch in fibers:
                for name, f in ch.record.transaction_fields:
                    _assert_golden(f.to_numpy(), gold[f"step{s}/{ch.name}/{name}"], name)
                ch.scatter_to_full()
                _assert_golden(
                    ch.record.damage_full.to_numpy(),
                    gold[f"step{s}/{ch.name}/damage_full"],
                    "damage_full",
                )
            for dom in yarn.yarn_domains(bridge):
                for name, f in dom.yarn_cohesive.transaction_fields:
                    if not name.startswith("fiber."):
                        _assert_golden(f.to_numpy(), gold[f"step{s}/yarn{dom.mat_id}/{name}"], name)
            bridge.commit_load_step_transaction()

    def test_solve_order_permutation_primary_first_equals_fiber_first(self):
        """At fixed mechanics and history (primary, fiber) and (fiber, primary) agree."""
        from tifft.Sim_managers.factories.solver_factory import SolverFactory
        from tifft.Sim_managers.strategies.sub_solvers import PFFSubSolver
        from tisolvers.utils.layout import Layout

        def run(order):
            bridge = build_fiber_bridge()
            sd = bridge._sim_data
            cfg = damage_cfg()
            bundle = SolverFactory.build_damage(
                cfg.phi_solver, Layout(ndim=3, dims=tuple(sd.dims), kind="scalar"), dtype=ti.f64
            )
            bundle.solver.finalize()
            primary = PFFSubSolver(bundle, cfg)
            primary.set_operator_builder(bridge.pff_operator_builder)
            primary.set_rhs_builder(bridge.pff_rhs_builder)
            primary.set_lipschitz_provider(bridge.pff_lipschitz_provider)
            # atol_state_units='a0' needs the residual-scale provider, wired as
            # UnifiedSimManager wires it.
            primary.set_residual_scale_provider(bridge.pff_residual_scale_provider)
            fib = bridge.damage_channels[1].record
            a, n = fib.axis_unit, fib.participants[0].yarn_cohesive.normal_unit
            bridge.begin_load_step_transaction()
            bridge.snapshot_damage_prev_for_load_step()
            # a strain that drives BOTH channels: axial rupture and transverse opening
            yarn.set_uniform_strain(sd, 5.0e-3 * np.outer(a, a) + 2.0e-3 * np.outer(n, n))
            bridge.update_history_for_domain()
            for which in order:
                if which == "primary":
                    primary.solve(**bridge.pff_state_provider(0))
                    bridge.gather_damage_from_full()
                else:
                    bridge.solve_secondary_damage_channels(0)
            out = (sd.damage.to_numpy().copy(), fib.damage.to_numpy().copy())
            assert out[0].max() > 1e-3 and out[1].max() > 1e-3  # both channels moved
            bridge.rollback_load_step_transaction()
            return out

        d_pf, d_fib = run(("primary", "fiber"))
        d_pf2, d_fib2 = run(("fiber", "primary"))
        np.testing.assert_allclose(d_pf, d_pf2, rtol=_SOLVE_RTOL, atol=_DAMAGE_ATOL)
        np.testing.assert_allclose(d_fib, d_fib2, rtol=_SOLVE_RTOL, atol=_DAMAGE_ATOL)

    def test_channel_solve_is_bounded_monotone_and_order_invariant(self):
        # The "second stagger does not move" claim is the CHANNEL fixed point,
        # reached by the certified inner loop (the tangent mass is frozen at the
        # build, so one Picard QP per stagger is not it).
        # no atol_state: under kkt_tol it is an uncertified exit, so the inner QPs
        # must reach the certificate. see lesson L304
        phi_solver = {
            "type": "fista",
            "lipschitz_mode": "analytic",
            "lipschitz_safety": 1.05,
            "maxiter": 1500,
            "rtol": 1e-10,
            "stop_units": "gradient",
        }
        bridge = build_fiber_bridge(
            cfg=damage_cfg(
                phi_solver=phi_solver, pff_lhs_mode="newton", newton_inner_maxiter=60, kkt_tol=1e-4
            )
        )
        sd = bridge._sim_data
        ch = bridge.damage_channels[1]
        rec = ch.record
        a = rec.axis_unit
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        yarn.set_uniform_strain(sd, 5.0e-2 * np.outer(a, a))
        bridge.update_history_for_domain()
        # fiber first vs primary first at the same frozen mechanics/history
        state = bridge.pff_state_provider(0)
        phi0 = state["phi"].to_numpy().copy()
        sec_a = bridge.solve_secondary_damage_channels(0)
        phiF_a = rec.damage.to_numpy().copy()
        assert sec_a["converged"] and sec_a["channels"]["fiber_m1"]["iterations"] > 0
        assert np.all(phiF_a >= 0.0) and np.all(phiF_a <= 1.0) and phiF_a.max() > 1e-3
        # reset fiber phi, run again from the same state -> the same answer (no leaked state)
        rec.damage.fill(0.0)
        bridge.solve_secondary_damage_channels(0)
        np.testing.assert_allclose(
            rec.damage.to_numpy(), phiF_a, rtol=_SOLVE_RTOL, atol=_DAMAGE_ATOL
        )
        # the primary channel's carrier is untouched by the secondary solve
        np.testing.assert_array_equal(state["phi"].to_numpy(), phi0)
        # a second stagger at the same state does not move (fixed point, bounded below by prev)
        sec_b = bridge.solve_secondary_damage_channels(0)
        assert sec_b["max_abs"] < 1e-8
        assert np.all(rec.damage.to_numpy() >= rec.damage_prev.to_numpy())
        bridge.rollback_load_step_transaction()
        np.testing.assert_array_equal(rec.damage.to_numpy(), np.zeros(rec.n_voxels))


# ---------------------------------------------------------------------------
# Coupled-state consistency counter and mechanical certificate
# ---------------------------------------------------------------------------
def test_counter_tracks_the_history_update_and_is_idempotent_at_a_fixed_state():
    bridge = build_fiber_bridge()
    sd = bridge._sim_data
    ch = bridge.damage_channels[1]
    a = ch.record.axis_unit
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()
    bridge.mark_coupled_state()
    zero = bridge.coupled_state_changes()
    assert zero["consistent"] is True and zero["n_records"] > 0
    assert zero["contact_flips"] == zero["a1_changes"] == zero["gc_scale_changes"] == 0
    # a strong axial load initiates the fiber plane: coefficients (and possibly
    # contacts) move in the update -> inconsistent with the marked state
    yarn.set_uniform_strain(sd, 5.0e-2 * np.outer(a, a))
    bridge.update_history_for_domain()
    first = bridge.coupled_state_changes()
    assert first["consistent"] is False
    assert first["a1_changes"] + first["gc_scale_changes"] + first["contact_flips"] > 0
    assert np.any(ch.record.H_env_new.to_numpy() > 0.0)  # initiated
    # the same update at the same (u, d): nothing changes — the gate is reachable
    bridge.update_history_for_domain()
    second = bridge.coupled_state_changes()
    assert second["consistent"] is True
    assert second["contact_flips"] == second["a1_changes"] == second["gc_scale_changes"] == 0
    # damage moved by the channel solve -> the next update may rewrite a1 (latch grows)
    bridge.solve_secondary_damage_channels(0)
    bridge.update_history_for_domain()
    third = bridge.coupled_state_changes()
    assert third["n_records"] == first["n_records"]
    bridge.rollback_load_step_transaction()
    # after the rollback the records are back at the step-start state: a fresh
    # mark followed by a compare is consistent again
    bridge.mark_coupled_state()
    assert bridge.coupled_state_changes()["consistent"] is True


def test_mechanical_certificate_is_observational_and_uses_original_threshold():
    bridge = build_fiber_bridge()
    sd, manager = bridge.sim_data, bridge.sim_manager
    yarn.set_uniform_strain(sd, np.eye(3) * 0.003)
    bridge.update_history_for_domain()
    manager._last_residual_threshold = 1e-12
    manager._last_initial_true_residual = 1.0
    manager._last_residual_reference_scale = 321.0
    manager._last_residual_reference_source = "stress_l2"
    before = [(field, field.to_numpy().copy()) for _, field in bridge._load_step_state_fields()]
    real, imag = sd.res1.clone(), sd.res2.clone()
    certificate = bridge.mechanical_certificate()
    assert certificate["evaluated"]
    assert certificate["residual_threshold"] == 1e-12
    assert certificate["residual_reference_scale"] == 321.0
    assert certificate["residual_reference_source"] == "stress_l2"
    assert certificate["converged"] == (certificate["final_true_residual"] <= 1e-12)
    for field, values in before:
        np.testing.assert_array_equal(field.to_numpy(), values)
    assert sd.res1.equal(real) and sd.res2.equal(imag)
    assert bridge.mechanical_certificate() == certificate


def test_packed_coefficients_report_magnitudes_and_poison_nonfinite():
    bridge = build_fiber_bridge()
    bridge.mark_coupled_state()
    rec = bridge.damage_channels[1].record
    values = rec.a1.to_numpy()
    values[0] += 0.25
    rec.a1.from_numpy(values)
    changes = bridge.coupled_state_changes()
    assert changes["a1_changes"] >= 1
    assert max(x["a1_max_abs"] for x in changes["families"]) == 0.25
    values[0] = np.nan
    rec.a1.from_numpy(values)
    changes = bridge.coupled_state_changes()
    assert changes["nonfinite_count"] > 0 and not changes["consistent"]


# ---------------------------------------------------------------------------
# Candidate and named checkpoints
# ---------------------------------------------------------------------------
def _copy_named(fields):
    return {name: np.asarray(field.to_numpy()).copy() for name, field in fields}


class TestAndersonCandidateCheckpoint:
    def test_restore_leaves_load_transaction_and_lower_bounds(self):
        bridge = build_fiber_bridge()
        rec = bridge.damage_channels[1].record
        sd = bridge._sim_data

        pre = {
            "damage": sd.damage.to_numpy().copy(),
            "damage_prev": bridge._damage_prev.to_numpy().copy(),
            "fiber_damage": rec.damage.to_numpy().copy(),
            "fiber_prev": rec.damage_prev.to_numpy().copy(),
            "history": rec.history.to_numpy().copy(),
            "contact": rec.contact_state.to_numpy().copy(),
            "a1_locked": rec.a1_locked.to_numpy().copy(),
            "H_env": rec.H_env.to_numpy().copy(),
        }

        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        lower = rec.damage_prev.to_numpy().copy()
        compact_lower = bridge._damage_prev.to_numpy().copy()
        assert bridge._load_step_transaction_snapshot is not None

        rec.damage.from_numpy(np.full(rec.n_voxels, 0.25))
        rec.history.from_numpy(np.full(rec.n_voxels, 0.1))
        pk = _copy_named(rec.transaction_fields)
        pk["sim.damage"] = sd.damage.to_numpy().copy()

        report = bridge.allocate_candidate_checkpoint()
        assert report["device_field_bytes"] > 0
        assert report["total_bytes"] >= report["device_field_bytes"]
        bridge.begin_candidate_checkpoint()
        assert bridge._load_step_transaction_snapshot is not None

        rec.damage.from_numpy(np.full(rec.n_voxels, 0.8))
        rec.history.from_numpy(np.full(rec.n_voxels, 0.7))
        rec.a1_locked.from_numpy(np.ones(rec.n_voxels, dtype=np.int32))
        rec.contact_state.from_numpy(np.ones(rec.n_voxels, dtype=np.int32))
        rec.H_env_new.from_numpy(np.full(rec.n_voxels, 0.5))
        if getattr(rec, "C_eff_p2", None) is None:
            fiber_stiff = getattr(
                bridge.damage_channels[1].participants[0], "composite_fiber", None
            )
            if fiber_stiff is not None and fiber_stiff.data.C_eff_p2 is not None:
                fiber_stiff.data.C_eff_p2.from_numpy(
                    np.asarray(fiber_stiff.data.C_eff_p2.to_numpy()) + 1.0
                )
        bridge.refresh_composite_fiber_stiffness()

        bridge.restore_candidate_checkpoint()
        for name, field in rec.transaction_fields:
            np.testing.assert_array_equal(field.to_numpy(), pk[name], err_msg=name)
        np.testing.assert_array_equal(rec.damage_prev.to_numpy(), lower)
        np.testing.assert_array_equal(bridge._damage_prev.to_numpy(), compact_lower)
        assert bridge._load_step_transaction_snapshot is not None
        assert bridge._candidate_checkpoint_snapshot is None

        bridge.rollback_load_step_transaction()
        np.testing.assert_array_equal(sd.damage.to_numpy(), pre["damage"])
        np.testing.assert_array_equal(bridge._damage_prev.to_numpy(), pre["damage_prev"])
        np.testing.assert_array_equal(rec.damage.to_numpy(), pre["fiber_damage"])
        np.testing.assert_array_equal(rec.damage_prev.to_numpy(), pre["fiber_prev"])
        np.testing.assert_array_equal(rec.history.to_numpy(), pre["history"])
        np.testing.assert_array_equal(rec.contact_state.to_numpy(), pre["contact"])
        np.testing.assert_array_equal(rec.a1_locked.to_numpy(), pre["a1_locked"])
        np.testing.assert_array_equal(rec.H_env.to_numpy(), pre["H_env"])

    def test_candidate_checkpoint_does_not_replace_L(self):
        bridge = build_fiber_bridge()
        rec = bridge.damage_channels[1].record
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        L = rec.damage_prev.to_numpy().copy()
        rec.damage.from_numpy(np.clip(L + 0.2, 0.0, 1.0))
        bridge.begin_candidate_checkpoint()
        rec.damage_prev.from_numpy(np.full(rec.n_voxels, 0.9))
        bridge.restore_candidate_checkpoint()
        np.testing.assert_array_equal(rec.damage_prev.to_numpy(), L)
        bridge.rollback_load_step_transaction()


class TestNamedCandidateCheckpointSlots:
    def test_two_slots_independently_live_and_exact(self):
        bridge = build_fiber_bridge()
        rec = bridge.damage_channels[1].record
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()

        rec.damage.from_numpy(np.full(rec.n_voxels, 0.11))
        seed_snapshot = rec.damage.to_numpy().copy()
        bridge.begin_named_checkpoint("evaluation_seed")

        rec.damage.from_numpy(np.full(rec.n_voxels, 0.22))
        p_snapshot = rec.damage.to_numpy().copy()
        bridge.begin_named_checkpoint("p_checkpoint")

        # A third mutation, standing in for an AA trial's own mechanics.
        rec.damage.from_numpy(np.full(rec.n_voxels, 0.99))

        # Restoring "p_checkpoint" recovers P's state, not the seed's --
        # proves the two slots do not alias each other's buffers.
        bridge.restore_named_checkpoint("p_checkpoint")
        np.testing.assert_array_equal(rec.damage.to_numpy(), p_snapshot)

        # Mutate again, then restore "evaluation_seed": still exact, proving
        # it survived the p_checkpoint capture/restore above untouched.
        rec.damage.from_numpy(np.full(rec.n_voxels, 0.55))
        bridge.restore_named_checkpoint("evaluation_seed")
        np.testing.assert_array_equal(rec.damage.to_numpy(), seed_snapshot)

        bridge.rollback_load_step_transaction()

    def test_named_slot_does_not_alias_the_default_single_slot(self):
        bridge = build_fiber_bridge()
        rec = bridge.damage_channels[1].record
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()

        rec.damage.from_numpy(np.full(rec.n_voxels, 0.30))
        default_snapshot = rec.damage.to_numpy().copy()
        bridge.begin_candidate_checkpoint()  # the pre-existing default slot

        rec.damage.from_numpy(np.full(rec.n_voxels, 0.70))
        named_snapshot = rec.damage.to_numpy().copy()
        bridge.begin_named_checkpoint("scratch")

        rec.damage.from_numpy(np.full(rec.n_voxels, 0.05))
        bridge.restore_named_checkpoint("scratch")
        np.testing.assert_array_equal(rec.damage.to_numpy(), named_snapshot)

        rec.damage.from_numpy(np.full(rec.n_voxels, 0.05))
        bridge.restore_candidate_checkpoint()
        np.testing.assert_array_equal(rec.damage.to_numpy(), default_snapshot)
        # Unchanged default-slot bookkeeping: cleared after restore, exactly
        # as it was before named slots existed.
        assert bridge._candidate_checkpoint_snapshot is None

        bridge.rollback_load_step_transaction()

    @pytest.mark.parametrize("method", ["discard_named_checkpoint", "restore_named_checkpoint"])
    def test_named_checkpoint_without_begin_raises(self, method):
        bridge = build_fiber_bridge()
        with pytest.raises(RuntimeError):
            getattr(bridge, method)("never-begun")

    def test_named_checkpoint_memory_report_matches_default_slot_shape(self):
        bridge = build_fiber_bridge()
        report = bridge.allocate_named_checkpoint("memcheck")
        assert report["device_field_bytes"] > 0
        assert report["total_bytes"] >= report["device_field_bytes"]
        # Idempotent: a second allocate call for the SAME slot reuses the
        # buffers and reports the identical byte counts.
        assert bridge.allocate_named_checkpoint("memcheck") == report


def test_evaluate_at_damage_rebuilds_and_keeps_mechanical_threshold():
    bridge = build_fiber_bridge()
    rec = bridge.damage_channels[1].record
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()
    bridge.mark_coupled_state()
    rec.damage.from_numpy(np.full(rec.n_voxels, 0.05))
    ev = bridge.evaluate_at_damage(
        0,
        1.0,
        apply_load=True,
        applied_strain=np.zeros((3, 3)),
        pff_subsolver=None,
    )
    assert "mechanical" in ev
    cert = ev["mechanical"]
    # Probe reuses the last solve's physical L2 threshold; it does not
    # renormalize against the newly measured residual.
    assert cert.get("residual_threshold") == pytest.approx(
        float(bridge.sim_manager._last_residual_threshold)
    )
    assert ev["mechanical_residual_threshold"] == cert.get("residual_threshold")
    assert ev["bounds_ok"] is True
    for _name, diag in ev["channels"].items():
        assert diag.get("bounded_solves", 0) == 0
        assert "kkt_over_a0" in diag or "kkt_start_over_a0" in diag
    rec.damage.from_numpy(np.full(rec.n_voxels, -0.1))
    # the History refresh resets the trial latch from its accepted anchor
    rec.a1_locked_accepted.from_numpy(np.ones(rec.n_voxels, dtype=np.int32))
    bad = bridge.evaluate_at_damage(
        0,
        1.0,
        apply_load=False,
        pff_subsolver=None,
    )
    assert bad["bounds_ok"] is False
    assert int(bad["initiation_locked"]) == int(rec.n_voxels)
    bridge.rollback_load_step_transaction()


# ---------------------------------------------------------------------------
# Nonuniform frozen lengths (anisotropic ell)
# ---------------------------------------------------------------------------
def test_nonuniform_cohesive_primary_energy_gradient_symmetry_and_rollback():
    bridge = build_fiber_bridge()
    sd = bridge.sim_data
    ell = float(bridge._materials[0].PF_Spall.Params.ell)
    sd.enable_anisotropic_pf_ell(ell_axes=(ell, ell, 2 * ell), ell_ref=ell)
    phi = bridge._damage_full
    rng = np.random.default_rng(719)
    d = 0.1 + 0.3 * rng.random(tuple(sd.dims))
    phi.from_numpy(d)
    bridge.gather_damage_from_full()
    yarn.set_uniform_strain(sd, np.eye(3) * 0.003)
    bridge.update_history_for_domain()
    ratio = 1.1 + rng.random(tuple(sd.dims))
    sd.set_pf_ell_ratio(ratio)
    out = ti.field(ti.f64)
    scratch = ti.FieldsBuilder()
    scratch.dense(ti.i, 1).place(out)
    scratch.finalize()
    direction = rng.normal(size=d.shape)

    def action(x):
        phi.from_numpy(x)
        sd.PF_LHS_Het(phi)
        return sd.Ap_pf.to_numpy().copy()

    def energy(x):
        Ax = action(x)
        out.fill(0)
        bridge.pff_local_energy_provider(None, None, phi, out, 0)
        return out.to_numpy()[0] + 0.5 * np.sum(x * Ax)

    phi.from_numpy(d)
    rhs = bridge.pff_rhs_builder(None, None, phi).to_numpy().copy()
    gradient = action(d) - rhs
    h = 1e-6
    fd = (energy(d + h * direction) - energy(d - h * direction)) / (2 * h)
    assert fd == pytest.approx(np.sum(gradient * direction), rel=2e-6, abs=1e-7)
    other = rng.normal(size=d.shape)
    assert np.sum(other * action(direction)) == pytest.approx(
        np.sum(direction * action(other)), rel=1e-12, abs=1e-7
    )
    phi.from_numpy(d)
    bridge.begin_load_step_transaction()
    sd.set_pf_ell_ratio(np.full(d.shape, 2.0))
    for channel in bridge.damage_channels[1:]:
        channel.record.ell_ratio.fill(1.7)
    bridge.rollback_load_step_transaction()
    np.testing.assert_array_equal(sd.pf_ell_ratio.to_numpy(), ratio)
    for channel in bridge.damage_channels[1:]:
        np.testing.assert_array_equal(channel.record.ell_ratio.to_numpy(), 1.0)


def test_fiber_closure_and_energy_gradient_use_the_fiber_field():
    bridge = build_fiber_bridge()
    sd = bridge.sim_data
    ell = float(bridge._materials[0].PF_Spall.Params.ell)
    sd.enable_anisotropic_pf_ell(ell_axes=(ell, ell, 2 * ell), ell_ref=ell)
    channel = bridge.damage_channels[1]
    rec = channel.record
    coords = np.unravel_index(rec.active_flat, rec.shape)
    d = 0.1 + 0.05 * np.asarray(coords[2], dtype=float)
    rec.damage.from_numpy(d)
    rec.history.fill(0.1)
    rec.refresh_ell_ratio()
    np.testing.assert_allclose(rec.ell_ratio.to_numpy(), 2 * ell / rec.ell, rtol=1e-12)
    base_a1 = rec.a1.to_numpy().copy()
    channel._refresh_k0()
    loss = ti.field(ti.f64)
    grad = ti.field(ti.f64)
    scratch = ti.FieldsBuilder()
    scratch.place(loss)
    scratch.dense(ti.i, rec.n_dof).place(grad)
    scratch.finalize()
    rng = np.random.default_rng(198)
    v = rng.normal(size=d.shape)

    def energy(x):
        rec.damage.from_numpy(x)
        rec.grad.apply(grad, rec.damage)
        loss.fill(0)
        channel._energy_reduce(loss, grad)
        return float(loss[None])

    rec.grad.apply(grad, rec.damage)
    channel._gradient_local_add(grad)
    expected = np.dot(grad.to_numpy(), v)
    h = 1e-6
    assert (energy(d + h * v) - energy(d - h * v)) / (2 * h) == pytest.approx(
        expected, rel=2e-6, abs=1e-7
    )
    np.testing.assert_array_equal(rec.a1.to_numpy(), base_a1)


def test_fiber_closure_f32_preserves_z_length_and_nan_signal():
    from tifft.domains.fiber_channel_state import FiberFamilyState

    rec = FiberFamilyState(
        mat_id=1,
        axis_unit=np.array([0.0, 0.0, 1.0]),
        eta_F=1.0,
        beta=100.0,
        K_n_ref=1000.0,
        K_s_ref=500.0,
        acoustic_ref=np.eye(3),
        kappa_Gamma=1e-6,
        X_t=100.0,
        G_Ic=1.0,
        ell=0.065,
        c_alpha=np.pi,
        pf=None,
        params={},
        active_flat=np.arange(64),
        shape=(4, 4, 4),
        spacing=(0.025390625, 0.025390625, 0.088984375),
        isolated_voxels="reject",
        ti_type=ti.f32,
    )
    rec.ell_axes = (0.065, 0.065, 0.17796875)
    d = (0.1 + 0.05 * np.indices((4, 4, 4))[2]).astype(np.float32).ravel()
    rec.damage.from_numpy(d)
    rec.refresh_ell_ratio()
    np.testing.assert_allclose(rec.ell_ratio.to_numpy(), rec.ell_axes[2] / rec.ell, rtol=2e-6)
    rec.damage.fill(0.0)
    rec.refresh_ell_ratio()
    np.testing.assert_array_equal(rec.ell_ratio.to_numpy(), 1.0)
    d[0] = np.nan
    rec.damage.from_numpy(d)
    rec.refresh_ell_ratio()
    assert np.any(~np.isfinite(rec.ell_ratio.to_numpy()))
