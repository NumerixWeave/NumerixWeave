"""Activation-aware update of the cohesive coefficient ``a1``.

Before initiation ``a1`` tracks the live candidate ``a1*(B)`` (``live``) or its
running max (``monotone``); after initiation or a seed it only grows. Checked on
the yarn transverse plane and the composite pair plane.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

import math
from typing import ClassVar

import numpy as np
import pytest
import smeared_cohesive_deck as combo
import taichi as ti
import yarn_cohesive_deck as yarn
from fiber_channel_deck import damage_cfg

from ticonstit.CompositeCohesive import (
    cohesive_a1,
    cohesive_boxel_response,
    effective_penalty_stiffness,
    interface_secant_stiffness,
    interface_traction_split,
    latched_cohesive_a1,
    mixed_mode_fracture_energy,
    mixed_mode_strength,
)
from ticonstit.PFF.UniPF_Frac import omega_host

# Wu PF-CZM linear-softening constants used only to evaluate omega(phi; a1)
# on the host; d omega / d a1 < 0 holds for every admissible (m, a2, a3).
WU_M, WU_A2, WU_A3 = 2.0, -0.5, 0.0
PHI_FIXED = 0.3


def _omega(a1_values) -> np.ndarray:
    """omega(PHI_FIXED; a1) per entry (the host twin takes scalars)."""
    return np.array([omega_host(PHI_FIXED, WU_M, float(a), WU_A2, WU_A3) for a in a1_values])


def a1_star(B, K_n, K_s, sigma_n, sigma_s, G_Ic, G_IIc, bk_eta):
    f_t = mixed_mode_strength(B, sigma_n, sigma_s)
    G_c = mixed_mode_fracture_energy(B, G_Ic, G_IIc, bk_eta)
    return cohesive_a1(effective_penalty_stiffness(B, K_n, K_s), G_c, f_t)


# ---------------------------------------------------------------------------
# The ticonstit rule itself
# ---------------------------------------------------------------------------
class TestLatchRule:
    def test_unlocked_tracks_candidate_both_ways(self):
        assert latched_cohesive_a1(5.0, 0, 3.0) == 3.0
        assert latched_cohesive_a1(3.0, 0, 5.0) == 5.0

    def test_locked_is_a_running_max(self):
        assert latched_cohesive_a1(5.0, 1, 3.0) == 5.0
        assert latched_cohesive_a1(3.0, 1, 5.0) == 5.0

    def test_lower_a1_restiffens_at_fixed_phi(self):
        # the reason the latch exists: omega increases when a1 decreases
        hi = omega_host(PHI_FIXED, WU_M, 5.0, WU_A2, WU_A3)
        lo = omega_host(PHI_FIXED, WU_M, 3.0, WU_A2, WU_A3)
        assert lo > hi


# ---------------------------------------------------------------------------
# Transverse yarn plane (WARP: fibers x, normal y, shear direction x)
# ---------------------------------------------------------------------------
def _yarn_plane(bridge):
    d = next(x for x in yarn.yarn_domains(bridge) if x.mat_id == 1)
    coh = d.yarn_cohesive
    ops, eta, K_n, K_s = yarn.host_ref(bridge, d)
    p = coh.params
    law = (K_n, K_s, p["sigma_n"], p["sigma_s"], p["G_Ic"], p["G_IIc"], p["bk_eta"])
    return d, coh, ops, eta, law


def _shear_strain_for_traction(ops, eta, K_n, K_s, t_s_target):
    """Pure fiber-parallel shear strain whose OPEN-state shear traction is ``t_s_target``."""
    n = ops.normal
    t = np.array([1.0, 0.0, 0.0])
    eps1 = 0.5 * (np.outer(n, t) + np.outer(t, n))
    K_open = interface_secant_stiffness(n, K_n, K_s, 1.0, False)
    _s, delta, _t = cohesive_boxel_response(ops, eta_Gamma=eta, K_Gamma=K_open, strain=eps1)
    _tn, t_s1, _psi = interface_traction_split(delta, n, K_n, K_s, 1.0, False)
    assert t_s1 > 0.0
    return (t_s_target / t_s1) * eps1


def _normal_strain_for_traction(ops, eta, K_n, K_s, t_n_target):
    n = ops.normal
    eps1 = np.outer(n, n)
    K_open = interface_secant_stiffness(n, K_n, K_s, 1.0, False)
    _s, delta, _t = cohesive_boxel_response(ops, eta_Gamma=eta, K_Gamma=K_open, strain=eps1)
    t_n1, _ts, _psi = interface_traction_split(delta, n, K_n, K_s, 1.0, False)
    assert t_n1 > 0.0
    return (t_n_target / t_n1) * eps1


def _stagger(bridge, sd, eps):
    yarn.set_uniform_strain(sd, eps)
    sd.History.fill(0.0)
    bridge.update_history_for_domain()


class TestYarnPlaneLatch:
    SIGMA_S_RATIO = 2.0  # non-neutral plane: a1*(B) moves with the mixity

    def _bridge(self, **knobs):
        return yarn.build_bridge(
            yarn.yarn_configs({"sigma_s": self.SIGMA_S_RATIO * yarn.SIGMA_N, **knobs})
        )

    def test_a1_tracks_live_candidate_before_initiation(self):
        bridge = self._bridge()
        sd = bridge._sim_data
        _d, coh, ops, eta, law = _yarn_plane(bridge)
        K_n, K_s, sigma_n, *_ = law
        assert K_s < K_n  # a1*(B) falls with B on this plane
        # sub-threshold tension: B_live = 0, a1 = a1*(0)
        _stagger(bridge, sd, _normal_strain_for_traction(ops, eta, K_n, K_s, 0.5 * sigma_n))
        assert np.all(coh.H_env_new.to_numpy() == 0.0)
        assert np.all(coh.a1_locked.to_numpy() == 0)
        a1_tension = coh.a1.to_numpy().copy()
        np.testing.assert_allclose(a1_tension, a1_star(0.0, *law), rtol=1e-12)
        # sub-threshold pure shear: B_live = 1, a1 = a1*(1) < a1*(0) -- it must FALL
        _stagger(bridge, sd, _shear_strain_for_traction(ops, eta, K_n, K_s, 0.5 * sigma_n))
        assert np.all(coh.H_env_new.to_numpy() == 0.0)
        assert np.all(coh.a1_locked.to_numpy() == 0)
        B_live = coh.B_hist_new.to_numpy()
        np.testing.assert_allclose(B_live, 1.0, atol=1e-12)
        a1_shear = coh.a1.to_numpy()
        np.testing.assert_allclose(a1_shear, a1_star(1.0, *law), rtol=1e-12)
        assert np.all(a1_shear < a1_tension)

    def test_transverse_pure_shear_initiates_at_sigma_s(self):
        """Onset at |t_s| = sigma_s, NOT at sigma_n sqrt(K_s/K_n) (frozen mode-I a1)."""
        bridge = self._bridge()
        sd = bridge._sim_data
        _d, coh, ops, eta, law = _yarn_plane(bridge)
        K_n, K_s, sigma_n, sigma_s, *_ = law
        wrong_onset = sigma_n * math.sqrt(K_s / K_n)
        assert wrong_onset < 0.75 * sigma_s  # the two predictions are separated
        for t_s, expect in (
            (max(1.2 * wrong_onset, 0.5 * sigma_s), False),
            (0.97 * sigma_s, False),
            (1.03 * sigma_s, True),
        ):
            _stagger(bridge, sd, _shear_strain_for_traction(ops, eta, K_n, K_s, t_s))
            initiated = bool(np.all(coh.H_env_new.to_numpy() > 0.0))
            assert initiated is expect, (t_s / sigma_s, expect)
            assert bool(np.all(coh.a1_locked.to_numpy() == 1)) is expect

    def test_tension_then_shear_never_restiffens_at_fixed_phi(self):
        bridge = self._bridge()
        sd = bridge._sim_data
        _d, coh, ops, eta, law = _yarn_plane(bridge)
        K_n, K_s, sigma_n, *_ = law

        def accepted(eps):
            bridge.begin_load_step_transaction()
            bridge.snapshot_damage_prev_for_load_step()
            _stagger(bridge, sd, eps)
            bridge.commit_load_step_transaction()

        # step 1: mode-I initiation -> lock at a1*(0)
        accepted(_normal_strain_for_traction(ops, eta, K_n, K_s, 1.5 * sigma_n))
        assert np.all(coh.H_env.to_numpy() > 0.0)
        assert np.all(coh.a1_locked.to_numpy() == 1)
        a1_after_tension = coh.a1.to_numpy().copy()
        np.testing.assert_allclose(a1_after_tension, a1_star(0.0, *law), rtol=1e-12)
        # step 2: shear-heavy at a higher drive -> B_hist ratchets up, a1*(B) falls
        n = ops.normal
        t = np.array([1.0, 0.0, 0.0])
        mixed = 8.0e-2 * (np.outer(n, n) + 3.0 * 0.5 * (np.outer(n, t) + np.outer(t, n)))
        accepted(mixed)
        B = coh.B_hist.to_numpy()
        assert np.all(B > 0.0)
        cand = np.array([a1_star(b, *law) for b in B])
        assert np.all(cand < a1_after_tension)  # the naive recompute would drop a1
        a1_after_shear = coh.a1.to_numpy()
        np.testing.assert_array_equal(a1_after_shear, a1_after_tension)  # running max
        # ... and the degradation at a fixed phi never increased
        w_before = _omega(a1_after_tension)
        w_after = _omega(a1_after_shear)
        w_naive = _omega(cand)
        assert np.all(w_after <= w_before)
        assert np.all(w_naive > w_before)  # what the shipped rule used to do
        # step 3: a still larger mixity raising a1*(B) above the lock re-tracks upward
        # (G_IIc >> G_Ic makes G_c(B) grow with B)
        bridge2 = self._bridge(G_IIc=50.0 * yarn.YARN_PF["Gc"])
        sd2 = bridge2._sim_data
        _d2, coh2, ops2, eta2, law2 = _yarn_plane(bridge2)
        accepted2 = lambda eps: (  # noqa: E731
            bridge2.begin_load_step_transaction(),
            bridge2.snapshot_damage_prev_for_load_step(),
            _stagger(bridge2, sd2, eps),
            bridge2.commit_load_step_transaction(),
        )
        accepted2(_normal_strain_for_traction(ops2, eta2, law2[0], law2[1], 1.5 * sigma_n))
        a1_lock = coh2.a1.to_numpy().copy()
        accepted2(mixed)
        B2 = coh2.B_hist.to_numpy()
        cand2 = np.array([a1_star(b, *law2) for b in B2])
        assert np.all(cand2 > a1_lock)
        np.testing.assert_allclose(coh2.a1.to_numpy(), cand2, rtol=1e-12)

    def test_rollback_restores_a1_and_its_latch(self):
        bridge = self._bridge()
        sd = bridge._sim_data
        _d, coh, ops, eta, law = _yarn_plane(bridge)
        K_n, K_s, sigma_n, *_ = law
        a1_0 = coh.a1.to_numpy().copy()
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        _stagger(bridge, sd, _normal_strain_for_traction(ops, eta, K_n, K_s, 1.5 * sigma_n))
        assert np.all(coh.a1_locked.to_numpy() == 1)
        _stagger(bridge, sd, _shear_strain_for_traction(ops, eta, K_n, K_s, 3.0 * sigma_n))
        bridge.rollback_load_step_transaction()
        assert np.all(coh.a1_locked.to_numpy() == 0)
        np.testing.assert_array_equal(coh.a1.to_numpy(), a1_0)
        # and the un-initiated plane tracks the candidate again after the rollback
        _stagger(bridge, sd, _shear_strain_for_traction(ops, eta, K_n, K_s, 0.5 * sigma_n))
        np.testing.assert_allclose(coh.a1.to_numpy(), a1_star(1.0, *law), rtol=1e-12)

    def test_physical_seed_locks_only_the_seeded_plane(self):
        bridge = self._bridge()
        sd = bridge._sim_data
        d, coh, ops, eta, law = _yarn_plane(bridge)
        K_n, K_s, sigma_n, *_ = law
        other = next(x for x in yarn.yarn_domains(bridge) if x.mat_id == 2).yarn_cohesive
        # a configured (physical) seed on voxel k = 0 of the WARP plane
        v2d = sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy().reshape(-1)
        flat0 = int(d.voxel_indices.to_numpy()[0])
        dof0 = int(v2d[flat0])
        assert dof0 >= 0
        dmg = sd.damage.to_numpy()
        dmg[dof0] = 0.3
        sd.damage.from_numpy(dmg)
        assert bridge.lock_cohesive_a1_where_damaged() == 2  # both yarn records visited
        locked = coh.a1_locked.to_numpy()
        assert locked[0] == 1 and np.all(locked[1:] == 0)
        assert np.all(other.a1_locked.to_numpy() == 0)
        # the numerical FISTA floor is NOT a seed: it never locks anything
        bridge.seed_phi_for_first_stagger(1e-6)
        assert np.all(other.a1_locked.to_numpy() == 0)
        np.testing.assert_array_equal(coh.a1_locked.to_numpy(), locked)
        # sub-threshold shear: the seeded plane keeps its seed calibration, the
        # rest of the same material tracks the live (lower) candidate
        _stagger(bridge, sd, _shear_strain_for_traction(ops, eta, K_n, K_s, 0.5 * sigma_n))
        a1 = coh.a1.to_numpy()
        assert a1[0] == pytest.approx(a1_star(0.0, *law), rel=1e-12)
        np.testing.assert_allclose(a1[1:], a1_star(1.0, *law), rtol=1e-12)
        assert np.all(a1[1:] < a1[0])

    @pytest.mark.bit_identity
    def test_pure_mode_i_path_is_byte_identical_to_the_candidate(self):
        """B_hist = 0 throughout -> a1 == a1*(0) at every stagger (the latch is inert)."""
        bridge = yarn.build_bridge()  # neutral default
        sd = bridge._sim_data
        _d, coh, ops, eta, law = _yarn_plane(bridge)
        K_n, K_s, sigma_n, *_ = law
        a1_ref = a1_star(0.0, *law)
        for t_n in (0.5, 1.5, 0.8, 3.0):
            _stagger(bridge, sd, _normal_strain_for_traction(ops, eta, K_n, K_s, t_n * sigma_n))
            np.testing.assert_array_equal(coh.a1.to_numpy(), np.full(coh.a1.shape, a1_ref))
        assert np.all(coh.a1_locked.to_numpy() == 1)


# ---------------------------------------------------------------------------
# Composite pair plane
# ---------------------------------------------------------------------------
def _smeared_non_neutral() -> dict:
    return {**combo.COMBO_SMEARED, "sigma_s": 2.0 * combo.COMBO_SMEARED["sigma_n"]}


class TestCompositePairLatch:
    @staticmethod
    def _law(coh, k):
        p = coh.params
        K_n = float(coh.K_n.to_numpy()[k])
        K_s = float(coh.K_s.to_numpy()[k])
        return (K_n, K_s, p["sigma_n"], p["sigma_s"], p["G_Ic"], p["G_IIc"], p["bk_eta"])

    @staticmethod
    def _loads(bridge, bundle, pairs):
        """Unit mode-I and oblique strains of pair boxel 0."""
        return (
            combo.mixed_mode_strain(bridge, bundle, pairs, False, 1.0),
            combo.mixed_mode_strain(bridge, bundle, pairs, True, 1.0),
        )

    def test_tracks_then_locks_then_never_falls(self):
        bridge, bundle = combo.build_bridge(_smeared_non_neutral())
        sd = bridge._sim_data
        _pure, pairs, _multi = combo.split_domains(bridge)
        coh = pairs[0].composite_cohesive
        law = self._law(coh, 0)
        K_n, K_s = law[0], law[1]
        assert K_s < K_n
        eps_n, eps_mix = self._loads(bridge, bundle, pairs)

        def stagger(eps):
            combo.set_uniform_strain(sd, sd.dims, eps)
            sd.History.fill(0.0)
            bridge.update_history_for_domain()

        def accepted(eps):
            bridge.begin_load_step_transaction()
            bridge.snapshot_damage_prev_for_load_step()
            stagger(eps)
            bridge.commit_load_step_transaction()

        # sub-threshold: tension then oblique -> a1 tracks a1*(B_live), falls, no lock
        stagger(1.0e-6 * eps_n)
        assert coh.H_env_new.to_numpy()[0] == 0.0 and coh.a1_locked.to_numpy()[0] == 0
        a1_t = float(coh.a1.to_numpy()[0])
        assert a1_t == pytest.approx(a1_star(0.0, *law), rel=1e-12)
        stagger(1.0e-6 * eps_mix)
        assert coh.H_env_new.to_numpy()[0] == 0.0 and coh.a1_locked.to_numpy()[0] == 0
        B_live = float(coh.B_hist_new.to_numpy()[0])
        assert 0.0 < B_live < 1.0
        a1_m = float(coh.a1.to_numpy()[0])
        assert a1_m == pytest.approx(a1_star(B_live, *law), rel=1e-12) and a1_m < a1_t
        # initiation in mode I locks; a later shear-heavy step may not lower a1
        accepted(5.0e-2 * eps_n)
        assert coh.H_env.to_numpy()[0] > 0.0 and coh.a1_locked.to_numpy()[0] == 1
        a1_lock = float(coh.a1.to_numpy()[0])
        accepted(8.0e-2 * eps_mix)
        B = float(coh.B_hist.to_numpy()[0])
        assert B > 0.0
        assert a1_star(B, *law) < a1_lock
        assert float(coh.a1.to_numpy()[0]) == a1_lock

    def test_rollback_restores_the_latch(self):
        bridge, bundle = combo.build_bridge(_smeared_non_neutral())
        sd = bridge._sim_data
        _pure, pairs, _multi = combo.split_domains(bridge)
        coh = pairs[0].composite_cohesive
        eps_n, _eps_mix = self._loads(bridge, bundle, pairs)
        before = coh.a1.to_numpy().copy()
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        combo.set_uniform_strain(sd, sd.dims, 5.0e-2 * eps_n)
        bridge.update_history_for_domain()
        assert np.any(coh.a1_locked.to_numpy() == 1)
        bridge.rollback_load_step_transaction()
        assert np.all(coh.a1_locked.to_numpy() == 0)
        np.testing.assert_array_equal(coh.a1.to_numpy(), before)


# ---------------------------------------------------------------------------
# The opt-in ``monotone`` latch mode
# ---------------------------------------------------------------------------
class TestYarnPlaneMonotoneLatch:
    """``a1_latch='monotone'`` on the yarn plane: un-initiated a1 is a running max, the gate is unchanged."""

    SIGMA_S_RATIO = TestYarnPlaneLatch.SIGMA_S_RATIO

    def _bridge(self, latch, **knobs):
        return yarn.build_bridge(
            yarn.yarn_configs({"sigma_s": self.SIGMA_S_RATIO * yarn.SIGMA_N, **knobs}),
            a1_latch=latch,
        )

    def test_the_mode_reaches_every_plane_record(self):
        bridge = self._bridge("monotone")
        for d in yarn.yarn_domains(bridge):
            assert d.yarn_cohesive.a1_latch == "monotone"
            assert d.yarn_cohesive.a1_latch_mode == 1
        default = yarn.build_bridge(yarn.yarn_configs())
        for d in yarn.yarn_domains(default):
            assert d.yarn_cohesive.a1_latch == "live"
            assert d.yarn_cohesive.a1_latch_mode == 0

    def test_unlocked_a1_no_longer_falls_with_the_mixity(self):
        """The whole point: tension then sub-threshold shear keeps the larger a1."""
        bridge = self._bridge("monotone")
        sd = bridge._sim_data
        _d, coh, ops, eta, law = _yarn_plane(bridge)
        K_n, K_s, sigma_n, *_ = law
        assert K_s < K_n  # a1*(B) falls with B on this plane
        _stagger(bridge, sd, _normal_strain_for_traction(ops, eta, K_n, K_s, 0.5 * sigma_n))
        a1_tension = coh.a1.to_numpy().copy()
        np.testing.assert_allclose(a1_tension, a1_star(0.0, *law), rtol=1e-12)
        _stagger(bridge, sd, _shear_strain_for_traction(ops, eta, K_n, K_s, 0.5 * sigma_n))
        assert np.all(coh.H_env_new.to_numpy() == 0.0)  # still un-initiated
        assert np.all(coh.a1_locked.to_numpy() == 0)
        np.testing.assert_allclose(coh.B_hist_new.to_numpy(), 1.0, atol=1e-12)
        a1_shear = coh.a1.to_numpy()
        # the live candidate WOULD fall (that is what the 'live' mode does) ...
        assert a1_star(1.0, *law) < a1_tension[0]
        # ... and the monotone rule holds it at the accepted-anchor max instead.
        np.testing.assert_array_equal(a1_shear, a1_tension)

    def test_the_initiation_gate_is_identical_under_both_modes(self):
        """The H_env HISTORY LOCK is H_live >= H_th(B_live); no a1 appears in it.

        Read this narrowly. It says the history lock does not move with the
        mode -- NOT that phase-field initiation does not move. Those are two
        different equations: the lock reads ``H``, the PF residual at
        ``phi = 0`` reads ``2 eta_Gamma G_c - a1 H``. Because ``a1`` is exactly
        what the mode changes, the solved damage field DOES move while this
        assertion keeps passing; that is measured in
        :class:`TestMonotoneMovesTheSolvedShearOnset`.
        """
        for t_s, expect in ((0.97, False), (1.03, True)):
            observed = []
            for latch in ("live", "monotone"):
                bridge = self._bridge(latch)
                sd = bridge._sim_data
                _d, coh, ops, eta, law = _yarn_plane(bridge)
                K_n, K_s, _sigma_n, sigma_s, *_ = law
                _stagger(bridge, sd, _shear_strain_for_traction(ops, eta, K_n, K_s, t_s * sigma_s))
                observed.append(
                    (
                        bool(np.all(coh.H_env_new.to_numpy() > 0.0)),
                        bool(np.all(coh.a1_locked.to_numpy() == 1)),
                    )
                )
            assert observed[0] == observed[1] == (expect, expect)

    @pytest.mark.bit_identity
    def test_after_initiation_the_two_modes_agree_exactly(self):
        """Irreversibility is untouched: the locked branch is the same running max."""
        n = _yarn_plane(self._bridge("live"))[2].normal
        t = np.array([1.0, 0.0, 0.0])
        mixed = 8.0e-2 * (np.outer(n, n) + 3.0 * 0.5 * (np.outer(n, t) + np.outer(t, n)))
        recorded = {}
        for latch in ("live", "monotone"):
            bridge = self._bridge(latch)
            sd = bridge._sim_data
            _d, coh, ops, eta, law = _yarn_plane(bridge)
            K_n, K_s, sigma_n, *_ = law

            def accepted(eps, bridge=bridge, sd=sd):
                bridge.begin_load_step_transaction()
                bridge.snapshot_damage_prev_for_load_step()
                _stagger(bridge, sd, eps)
                bridge.commit_load_step_transaction()

            accepted(_normal_strain_for_traction(ops, eta, K_n, K_s, 1.5 * sigma_n))
            assert np.all(coh.a1_locked.to_numpy() == 1)
            accepted(mixed)
            recorded[latch] = (
                coh.a1.to_numpy().copy(),
                coh.B_hist.to_numpy().copy(),
                coh.H_env.to_numpy().copy(),
            )
        for live, mono in zip(recorded["live"], recorded["monotone"], strict=True):
            np.testing.assert_array_equal(live, mono)

    def test_rollback_restores_the_un_initiated_anchor_under_monotone(self):
        """The accepted-substep contract: no rejected trial survives a rollback."""
        bridge = self._bridge("monotone")
        sd = bridge._sim_data
        _d, coh, ops, eta, law = _yarn_plane(bridge)
        K_n, K_s, sigma_n, *_ = law
        a1_0 = coh.a1.to_numpy().copy()
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        _stagger(bridge, sd, _normal_strain_for_traction(ops, eta, K_n, K_s, 1.5 * sigma_n))
        assert np.all(coh.a1_locked.to_numpy() == 1)
        bridge.rollback_load_step_transaction()
        assert np.all(coh.a1_locked.to_numpy() == 0)
        np.testing.assert_array_equal(coh.a1.to_numpy(), a1_0)


class TestCompositePairMonotoneLatch:
    """``a1_latch='monotone'`` on the composite pair plane: same contract as the yarn plane."""

    _law = staticmethod(TestCompositePairLatch._law)
    _loads = staticmethod(TestCompositePairLatch._loads)

    def test_the_mode_reaches_every_pair_record(self):
        bridge, _bundle = combo.build_bridge(_smeared_non_neutral(), a1_latch="monotone")
        _pure, pairs, _multi = combo.split_domains(bridge)
        assert pairs
        for d in pairs:
            assert d.composite_cohesive.a1_latch_mode == 1
        default, _bundle2 = combo.build_bridge(_smeared_non_neutral())
        _p2, pairs2, _m2 = combo.split_domains(default)
        for d in pairs2:
            assert d.composite_cohesive.a1_latch_mode == 0

    def test_unlocked_a1_holds_instead_of_tracking_the_mixity_down(self):
        bridge, bundle = combo.build_bridge(_smeared_non_neutral(), a1_latch="monotone")
        sd = bridge._sim_data
        _pure, pairs, _multi = combo.split_domains(bridge)
        coh = pairs[0].composite_cohesive
        law = self._law(coh, 0)
        assert law[1] < law[0]  # K_s < K_n, so a1*(B) falls with B
        eps_n, eps_mix = self._loads(bridge, bundle, pairs)

        def stagger(eps):
            combo.set_uniform_strain(sd, sd.dims, eps)
            sd.History.fill(0.0)
            bridge.update_history_for_domain()

        stagger(1.0e-6 * eps_n)
        assert coh.H_env_new.to_numpy()[0] == 0.0 and coh.a1_locked.to_numpy()[0] == 0
        a1_t = float(coh.a1.to_numpy()[0])
        assert a1_t == pytest.approx(a1_star(0.0, *law), rel=1e-12)
        stagger(1.0e-6 * eps_mix)
        assert coh.H_env_new.to_numpy()[0] == 0.0 and coh.a1_locked.to_numpy()[0] == 0
        B_live = float(coh.B_hist_new.to_numpy()[0])
        assert 0.0 < B_live < 1.0
        # 'live' WOULD drop to a1*(B_live) here (TestCompositePairLatch asserts it does)
        assert a1_star(B_live, *law) < a1_t
        assert float(coh.a1.to_numpy()[0]) == a1_t

    @pytest.mark.bit_identity
    def test_the_locked_branch_and_the_initiation_gate_are_unchanged(self):
        recorded = {}
        for latch in ("live", "monotone"):
            bridge, bundle = combo.build_bridge(_smeared_non_neutral(), a1_latch=latch)
            sd = bridge._sim_data
            _pure, pairs, _multi = combo.split_domains(bridge)
            coh = pairs[0].composite_cohesive
            eps_n, eps_mix = self._loads(bridge, bundle, pairs)

            def accepted(eps, bridge=bridge, sd=sd):
                bridge.begin_load_step_transaction()
                bridge.snapshot_damage_prev_for_load_step()
                combo.set_uniform_strain(sd, sd.dims, eps)
                sd.History.fill(0.0)
                bridge.update_history_for_domain()
                bridge.commit_load_step_transaction()

            accepted(5.0e-2 * eps_n)
            assert coh.H_env.to_numpy()[0] > 0.0 and coh.a1_locked.to_numpy()[0] == 1
            accepted(8.0e-2 * eps_mix)
            recorded[latch] = (
                coh.a1.to_numpy().copy(),
                coh.a1_locked.to_numpy().copy(),
                coh.B_hist.to_numpy().copy(),
                coh.H_env.to_numpy().copy(),
            )
        for live, mono in zip(recorded["live"], recorded["monotone"], strict=True):
            np.testing.assert_array_equal(live, mono)


# ---------------------------------------------------------------------------
# The onset measured through the production damage solve
# ---------------------------------------------------------------------------
class TestMonotoneMovesTheSolvedShearOnset:
    """``monotone`` lowers the solved pure-shear onset to ``sigma_n sqrt(K_s/K_n)``.

    Under ``live`` the un-initiated ``a1`` is ``a1*(B)`` and the PF residual at
    ``phi = 0`` vanishes at ``|t| = f_t(B)``; under ``monotone`` it stays at the
    mode-I seed, so a virgin plane loses its shear strength. Read from the
    solved ``phi`` of the production ``PFFSubSolver`` over a load ramp.
    """

    SIGMA_S_RATIO = TestYarnPlaneLatch.SIGMA_S_RATIO

    #: Shear traction / sigma_s at each rung of the ramp. The live onset is at
    #: 1.00 and the monotone onset at sqrt(K_s/K_n) * sigma_n/sigma_s = 0.376,
    #: so 0.34 brackets it from below and 0.42 from above.
    RUNGS = (0.34, 0.42, 0.90, 1.05)
    EXPECT_DAMAGE: ClassVar[dict[str, tuple[bool, ...]]] = {
        "live": (False, False, False, True),
        "monotone": (False, True, True, True),
    }

    def _ramp(self, latch):
        """Run the shear ramp under one latch; return per-rung (dmax, H_env, a1)."""
        from tifft.Sim_managers.factories.solver_factory import SolverFactory
        from tifft.Sim_managers.strategies.sub_solvers import PFFSubSolver
        from tisolvers.utils.layout import Layout

        cfg = damage_cfg()
        bridge = yarn.build_bridge(
            yarn.yarn_configs({"sigma_s": self.SIGMA_S_RATIO * yarn.SIGMA_N}),
            a1_latch=latch,
        )
        bridge.configure_secondary_damage_solvers(cfg)
        sd = bridge._sim_data
        d, coh, ops, eta, law = _yarn_plane(bridge)
        K_n, K_s, _sigma_n, sigma_s, *_ = law

        # the primary channel wired exactly as UnifiedSimManager wires it
        bundle = SolverFactory.build_damage(
            cfg.phi_solver, Layout(ndim=3, dims=tuple(sd.dims), kind="scalar"), dtype=ti.f64
        )
        bundle.solver.finalize()
        primary = PFFSubSolver(bundle, cfg)
        primary.set_operator_builder(bridge.pff_operator_builder)
        primary.set_rhs_builder(bridge.pff_rhs_builder)
        primary.set_lipschitz_provider(bridge.pff_lipschitz_provider)
        primary.set_residual_scale_provider(bridge.pff_residual_scale_provider)

        v2d = sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy().reshape(-1)
        dofs = np.array([int(v2d[int(f)]) for f in d.voxel_indices.to_numpy()])
        assert np.all(dofs >= 0)

        out = []
        for step, rung in enumerate(self.RUNGS):
            eps = _shear_strain_for_traction(ops, eta, K_n, K_s, rung * sigma_s)
            bridge.begin_load_step_transaction()
            bridge.snapshot_damage_prev_for_load_step()
            yarn.set_uniform_strain(sd, eps)
            bridge.update_history_for_domain()
            primary.solve(**bridge.pff_state_provider(step))
            bridge.gather_damage_from_full()
            out.append(
                (
                    float(sd.damage.to_numpy()[dofs].max()),
                    float(coh.H_env_new.to_numpy().max()),
                    float(coh.a1.to_numpy()[0]),
                )
            )
            bridge.commit_load_step_transaction()
        return law, out

    def test_the_solved_damage_field_moves_where_the_history_flag_does_not(self):
        law, live = self._ramp("live")
        _law2, mono = self._ramp("monotone")
        K_n, K_s, sigma_n, sigma_s, G_Ic, G_IIc, _bk = law
        assert G_IIc == G_Ic  # neutral toughness: the onset ratio is sqrt(K_s/K_n)

        for latch, rows in (("live", live), ("monotone", mono)):
            got = tuple(dmax > 0.0 for dmax, _h, _a in rows)
            assert got == self.EXPECT_DAMAGE[latch], (latch, rows)

        # rung 1 (0.42 sigma_s) is the whole point: monotone damages, live does not,
        # and NEITHER has tripped the H_env history lock -- so every existing
        # H_env-based initiation test is blind to this difference.
        assert live[1][0] == 0.0 and mono[1][0] > 0.0
        assert live[1][1] == 0.0 and mono[1][1] == 0.0

        # ... because a1 is clamped at the mode-I anchor instead of tracking to a1*(1)
        assert mono[1][2] == pytest.approx(a1_star(0.0, *law), rel=1e-12)
        assert live[1][2] == pytest.approx(a1_star(1.0, *law), rel=1e-12)
        assert mono[1][2] > live[1][2]

        # the onset ratio itself, against the closed form
        predicted = sigma_n * math.sqrt(K_s / K_n) * math.sqrt(G_IIc / G_Ic)
        assert self.RUNGS[0] * sigma_s < predicted < self.RUNGS[1] * sigma_s
        assert predicted / sigma_s == pytest.approx(0.3763, abs=5e-4)
