"""Fiber damage-channel phase solve: frozen operator, KKT certificate, solvers, viscosity.

The channel operator is frozen at each coefficient build; the certified inner
loop, Armijo search and L-BFGS-B reach the same natural-map fixed point, and the
Duvaut-Lions viscosity enters the operator, RHS and Lipschitz bound exactly.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from fiber_channel_deck import build_fiber_bridge, damage_cfg
from yarn_cohesive_deck import set_uniform_strain

from ticonstit.PFF.UniPF_Frac import (
    K_MASS_FLOOR,
    domega_host,
    local_energy_density_host,
)
from tifft.Sim_managers.wiring.damage_channels import FiberDamageChannel

DISABLED_DIAG_KEYS = {
    "channel",
    "converged",
    "iterations",
    "stop_reason",
    "max_abs",
    "relative_l2",
    "phi_max",
    "n_active",
}
VISCOUS_DIAG_KEYS = {
    "visc_mu",
    "tau",
    "tau_auto",
    "anchor",
    "k_mass_raw_min_over_a0",
    "floor_hits",
}
TAU = 3.0


class ViscousCfg:
    """``DamageSolverConfig`` plus the ``viscosity`` block (attribute-forwarding proxy)."""

    def __init__(self, base, tau: float) -> None:
        self._base = base
        self.viscosity = SimpleNamespace(
            tau=float(tau),
            time_scale="path_arclength",
            relax_to_stationary=False,
            max_relax_cycles=5,
        )

    def __getattr__(self, name: str):
        return getattr(self._base, name)


@ti.data_oriented
class RawCoefficients:
    """Per-dof ``(K_raw, a0, k0, s0)`` of the family's own ``UniPF_Frac`` (device, exact)."""

    def __init__(self, rec) -> None:
        self.rec = rec
        self.n = int(rec.n_dof)
        self.K_raw = ti.field(ti.f64)
        self.a0 = ti.field(ti.f64)
        self.k0 = ti.field(ti.f64)
        self.s0 = ti.field(ti.f64)
        fb = ti.FieldsBuilder()
        fb.dense(ti.i, self.n).place(self.K_raw, self.a0, self.k0, self.s0)
        fb.finalize()

    @ti.kernel
    def _run(self):
        rec = self.rec
        for k in range(self.n):
            K_raw = 0.0
            a0 = 0.0
            k0 = 0.0
            s0 = 0.0
            if ti.static(rec.phase_mass_reduced):
                K_raw, a0, k0, s0 = rec.pf.phase_tangent_coeffs_local_reduced_raw(
                    rec.damage[k],
                    rec.history[k],
                    rec.gc_scale[k],
                    rec.a1[k],
                    rec.kappa_Gamma,
                    rec.drive_derivative[k],
                    rec.phase_ell_ratio_at(k),
                )
            else:
                K_raw, a0, k0, s0 = rec.pf.phase_tangent_coeffs_local_raw(
                    rec.damage[k],
                    rec.history[k],
                    rec.gc_scale[k],
                    rec.a1[k],
                    rec.kappa_Gamma,
                    rec.phase_ell_ratio_at(k),
                )
            self.K_raw[k] = K_raw
            self.a0[k] = a0
            self.k0[k] = k0
            self.s0[k] = s0

    def __call__(self):
        self._run()
        return (
            self.K_raw.to_numpy(),
            self.a0.to_numpy(),
            self.k0.to_numpy(),
            self.s0.to_numpy(),
        )


def _scratch(n: int, count: int):
    fields = [ti.field(ti.f64) for _ in range(count)]
    fb = ti.FieldsBuilder()
    fb.dense(ti.i, n).place(*fields)
    fb.finalize()
    return fields


def fiber_channel(cfg=None):
    bridge = build_fiber_bridge(cfg=cfg)
    ch = bridge.damage_channels[1]
    assert isinstance(ch, FiberDamageChannel) and ch.name == "fiber_m1"
    return bridge, ch


def drive_state(bridge, ch, seed: int = 20260906):
    """Axial tension initiates the plane, then the per-dof fields are set directly.

    Half the dofs keep the physical drive, the other half get ``H = 0`` so the
    ξ=2 geometric term ``α'' = −2`` alone makes ``K_raw = −2 gc_scale a0 < 0``
    there; ``damage ≥ damage_prev`` is the box the bounded solve works in.
    """
    rec = ch.record
    sd = bridge._sim_data
    a = rec.axis_unit
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()
    set_uniform_strain(sd, 5.0e-2 * np.outer(a, a))
    bridge.update_history_for_domain()
    assert np.all(rec.history.to_numpy() > 0.0)
    rng = np.random.default_rng(seed)
    n = rec.n_dof
    H = rec.history.to_numpy()
    H[::2] = 0.0
    d_prev = 0.3 * rng.random(n)
    d = d_prev + 0.3 * rng.random(n)
    rec.history.from_numpy(H)
    rec.damage_prev.from_numpy(d_prev)
    rec.damage.from_numpy(d)
    return rng


def reference_action(ch, x, y_grad, K_mass_host):
    """``diag(K_mass) x + K_grad x`` with the gradient half taken from the compact operator."""
    y_grad.fill(0.0)
    ch.grad.apply_add(y_grad, x)
    return K_mass_host * x.to_numpy() + y_grad.to_numpy()


# above the inner atol_state (1e-5 a0) of ``damage_cfg``: a certificate tighter
# than the bounded solve's own stop can never be reached on an interior state
KKT_TOL = 1e-4
NEWTON = {"pff_lhs_mode": "newton", "newton_inner_maxiter": 60, "kkt_tol": KKT_TOL}


def _channel(**over):
    bridge = build_fiber_bridge(
        cfg=damage_cfg(**over),
        cohesive_phase_mass=over.get("cohesive_phase_mass", "frozen"),
    )
    ch = bridge.damage_channels[1]
    assert ch.name == "fiber_m1"
    return bridge, ch


def _natural_map_numpy(ch, y_grad) -> float:
    """``max |d - proj_[d_prev, 1](d - R/a0)|`` with ``R = a0(d) + s0(d) + K_grad d`` (NumPy)."""
    rec = ch.record
    _K_raw, a0_k, _k0, s0 = RawCoefficients(rec)()
    d = rec.damage.to_numpy()
    y_grad.fill(0.0)
    ch.grad.apply_add(y_grad, rec.damage)
    R = a0_k + s0 + y_grad.to_numpy()
    n = d - np.clip(d - R / ch.residual_scale, rec.damage_prev.to_numpy(), 1.0)
    return float(np.max(np.abs(n)))


def _energy_numpy(ch, y_grad) -> float:
    """Reduced local model plus ``1/2 <d, K_grad d>`` (host twins)."""
    rec = ch.record
    P = rec.pf.Params
    d = rec.damage.to_numpy()
    e_loc = local_energy_density_host(
        d,
        rec.history.to_numpy(),
        rec.gc_scale.to_numpy(),
        rec.a1.to_numpy(),
        rec.kappa_Gamma,
        P.Gc,
        P.ell,
        P.c_alpha,
        P.xi,
        P.m,
        P.a2,
        P.a3,
    )
    if rec.phase_mass_reduced:
        ell_ratio = rec.ell_ratio.to_numpy()
        local_a1 = rec.a1.to_numpy() / np.where(P.xi == 2.0, ell_ratio, 1.0)
        anchor = rec.phase_mass_anchor.to_numpy()
        domega = np.asarray(
            [domega_host(di, P.m, ai, P.a2, P.a3) for di, ai in zip(anchor, local_a1, strict=True)]
        )
        feedback = domega * rec.drive_derivative.to_numpy()
        delta = d - anchor
        e_loc = e_loc + 0.5 * feedback * delta * delta
    y_grad.fill(0.0)
    ch.grad.apply_add(y_grad, rec.damage)
    return float(np.sum(e_loc) + 0.5 * np.dot(d, y_grad.to_numpy()))


LBFGSB = {
    "phi_solver": {"type": "lbfgs_b", "maxiter": 400, "dtol": 1e-12},
    "kkt_tol": KKT_TOL,
}


def _energy_host(ch, yg) -> float:
    rec = ch.record
    P = rec.pf.Params
    d = rec.damage.to_numpy()
    e_loc = local_energy_density_host(
        d,
        rec.history.to_numpy(),
        rec.gc_scale.to_numpy(),
        rec.a1.to_numpy(),
        rec.kappa_Gamma,
        P.Gc,
        P.ell,
        P.c_alpha,
        P.xi,
        P.m,
        P.a2,
        P.a3,
    )
    ch._refresh_k0()
    yg.fill(0.0)
    ch.grad.apply_add(yg, rec.damage)
    return float(np.sum(e_loc) + 0.5 * np.dot(d, yg.to_numpy()))


def _residual_host(ch, yg) -> np.ndarray:
    rec = ch.record
    _K, a0_k, _k0, s0 = RawCoefficients(rec)()
    ch._refresh_k0()
    yg.fill(0.0)
    ch.grad.apply_add(yg, rec.damage)
    return a0_k + s0 + yg.to_numpy()


# ---------------------------------------------------------------------------
class TestFrozenOperator:
    def test_action_does_not_follow_the_live_damage_between_builds(self):
        # frozen phase mass: the reduced mass may sit at its floor across the
        # perturbation, which would hide the re-freeze below
        bridge, ch = _channel(cohesive_phase_mass="frozen")
        rng = drive_state(bridge, ch)
        n = ch.ndof
        x, y1, y2, y3, yg = _scratch(n, 5)
        x.from_numpy(rng.random(n))
        op = ch._operator_builder(None, None, None)
        d_build = ch.record.damage.to_numpy().copy()
        K_raw, _a0, _k0, _s0 = RawCoefficients(ch.record)()
        op(y1, x)
        # FISTA moves the live field in place; the operator must not notice
        ch.record.damage.from_numpy(np.clip(d_build + 0.3 * rng.random(n), 0.0, 1.0))
        op(y2, x)
        np.testing.assert_array_equal(y1.to_numpy(), y2.to_numpy())
        np.testing.assert_allclose(
            y1.to_numpy(),
            reference_action(ch, x, yg, np.maximum(K_raw, K_MASS_FLOOR)),
            rtol=1e-12,
            atol=1e-300,
        )
        # ... until the next build, which re-freezes at the new state
        op = ch._operator_builder(None, None, None)
        op(y3, x)
        assert np.max(np.abs(y3.to_numpy() - y1.to_numpy())) > 0.0
        bridge.rollback_load_step_transaction()


# ---------------------------------------------------------------------------
class TestCertificateAndEnergy:
    def test_kkt_residual_is_the_natural_map_of_the_unregularised_residual(self):
        bridge, ch = _channel(kkt_tol=KKT_TOL)
        drive_state(bridge, ch)
        (yg,) = _scratch(ch.ndof, 1)
        expected_start = _natural_map_numpy(ch, yg)
        out = ch.solve(0)
        assert out["kkt_start_over_a0"] == pytest.approx(expected_start, rel=1e-10)
        assert out["kkt_converged_at_start"] is False and expected_start > 1e-3
        assert out["relinearisations"] == 1 and out["bounded_solves"] == 1
        assert "kkt_unreg_start_over_a0" in out and out["kkt_unreg_start_over_a0"] is None
        bridge.rollback_load_step_transaction()

    def test_local_energy_provider_matches_the_host_twins(self):
        bridge, ch = _channel(kkt_tol=KKT_TOL)
        drive_state(bridge, ch)
        ch._operator_builder(None, None, None)  # freezes K_mass
        (yg,) = _scratch(ch.ndof, 1)
        d = ch.record.damage.to_numpy()
        K_raw, _a0, _k0, _s0 = RawCoefficients(ch.record)()
        K_mass = np.maximum(K_raw, K_MASS_FLOOR)
        (slot,) = _scratch(3, 1)
        slot.fill(0.0)
        ch._local_energy_provider(None, None, ch.record.damage, slot, 0)
        local = float(slot[0])
        expected = (
            _energy_numpy(ch, yg) - 0.5 * np.dot(d, yg.to_numpy()) - 0.5 * np.sum(K_mass * d * d)
        )
        assert local == pytest.approx(expected, rel=1e-11)
        bridge.rollback_load_step_transaction()


# ---------------------------------------------------------------------------
class TestInnerLoop:
    def test_one_picard_qp_is_not_the_fixed_point_but_the_certified_inner_loop_is(self):
        bridge_p, ch_p = _channel(kkt_tol=KKT_TOL)
        # no atol_state: under kkt_tol it is an uncertified exit, so the inner QPs
        # must reach the certificate. see lesson L304
        phi_solver = {
            k: v
            for k, v in damage_cfg().phi_solver.model_dump(exclude_unset=True).items()
            if k not in ("atol_state", "atol_state_units")
        }
        bridge_n, ch_n = _channel(**NEWTON, phi_solver=phi_solver)
        drive_state(bridge_p, ch_p)
        drive_state(bridge_n, ch_n)
        # Picard: the solved state is NOT stationary for the next build
        ch_p.solve(0)
        second = ch_p.solve(0)
        assert second["kkt_start_over_a0"] > 1e-2 and second["iterations"] > 0
        # inner loop: certified fixed point; the next stagger skips the solve
        first = ch_n.solve(0)
        assert first["kkt_converged"] is True and first["kkt_end_over_a0"] < KKT_TOL
        assert first["relinearisations"] >= 2 and first["bounded_solves"] >= 1
        assert first["converged"] is True
        (yg,) = _scratch(ch_n.ndof, 1)
        assert _natural_map_numpy(ch_n, yg) == pytest.approx(first["kkt_end_over_a0"], abs=1e-14)
        skipped = ch_n.solve(0)
        assert skipped["iterations"] == 0 and skipped["stop_reason"] == "kkt_converged"
        assert skipped["kkt_converged_at_start"] is True and skipped["max_abs"] == 0.0
        d = ch_n.record.damage.to_numpy()
        assert np.all(d >= ch_n.record.damage_prev.to_numpy()) and np.all(d <= 1.0)
        bridge_p.rollback_load_step_transaction()
        bridge_n.rollback_load_step_transaction()

    def test_armijo_never_increases_the_energy_and_reaches_the_same_fixed_point(self):
        bridge_a, ch_a = _channel(**NEWTON, line_search="armijo")
        bridge_n, ch_n = _channel(**NEWTON)
        drive_state(bridge_a, ch_a)
        drive_state(bridge_n, ch_n)
        (yg,) = _scratch(ch_a.ndof, 1)
        e_start = _energy_numpy(ch_a, yg)
        out = ch_a.solve(0)
        hist = ch_a._subsolver.diagnostics["line_search_history"]
        assert hist and all(e["accepted"] for e in hist)
        assert out["line_search_failures"] == 0
        energies = [hist[0]["energy_before"]] + [e["energy_after"] for e in hist]
        assert all(b <= a + 1e-12 * abs(a) for a, b in pairwise(energies))
        assert energies[0] == pytest.approx(e_start, rel=1e-10)
        assert _energy_numpy(ch_a, yg) == pytest.approx(energies[-1], rel=1e-10)
        assert out["kkt_converged"] is True
        ch_n.solve(0)
        np.testing.assert_allclose(
            ch_a.record.damage.to_numpy(), ch_n.record.damage.to_numpy(), atol=2e-3
        )
        bridge_a.rollback_load_step_transaction()
        bridge_n.rollback_load_step_transaction()

    def test_iterate_anchored_viscosity_reaches_the_rate_independent_fixed_point(self):
        bridge_n, ch_n = _channel(**NEWTON)
        bridge_v, ch_v = _channel(
            **NEWTON,
            viscosity={"tau": "auto", "anchor": "previous_iterate", "time_scale": "unit_step"},
        )
        drive_state(bridge_n, ch_n)
        drive_state(bridge_v, ch_v)
        ch_v.set_viscous_dt(1.0, 1.0)
        ch_n.solve(0)
        out = ch_v.solve(0)
        assert out["kkt_converged"] is True
        # current-state auto tau: the floor never fires on any build
        assert out["floor_hits"] == 0 and out["tau"] > 0.5
        assert out["kkt_unreg_start_over_a0"] is None  # the term vanishes at every build
        np.testing.assert_allclose(
            ch_v.record.damage.to_numpy(), ch_n.record.damage.to_numpy(), atol=2e-3
        )
        bridge_n.rollback_load_step_transaction()
        bridge_v.rollback_load_step_transaction()

    def test_step_anchored_viscosity_reports_the_unregularised_residual_alongside(self):
        bridge, ch = _channel(
            **NEWTON, viscosity={"tau": 3.0, "anchor": "step_start", "time_scale": "unit_step"}
        )
        drive_state(bridge, ch)
        ch.set_viscous_dt(1.0, 1.0)
        out = ch.solve(0)
        assert out["kkt_converged"] is True  # of the VISCOUS problem
        assert out["kkt_unreg_start_over_a0"] is not None
        # at the converged viscous state the unregularised residual is the bias
        # mu |d - d_n| / a0 on the free set: nonzero here (damage moved)
        skipped = ch.solve(0)
        assert skipped["iterations"] == 0
        assert skipped["kkt_unreg_start_over_a0"] > skipped["kkt_start_over_a0"]
        bridge.rollback_load_step_transaction()


class TestFrozenProbe:
    def test_probe_restores_the_iterate_and_leaves_history_untouched(self):
        bridge, ch = _channel(**NEWTON, line_search="armijo")
        drive_state(bridge, ch)
        rec = ch.record
        before = rec.damage.to_numpy().copy()
        prev_before = rec.damage_prev.to_numpy().copy()
        history_before = rec.history.to_numpy().copy()
        ch._subsolver.frozen_probe(
            phi=rec.damage, phi_prev=rec.damage_prev, relin_maxiter=8, label="unit"
        )
        # bit-for-bit: the probe is a measurement, not a step
        np.testing.assert_array_equal(rec.damage.to_numpy(), before)
        np.testing.assert_array_equal(rec.damage_prev.to_numpy(), prev_before)
        np.testing.assert_array_equal(rec.history.to_numpy(), history_before)
        bridge.rollback_load_step_transaction()

    def test_probe_records_the_relinearisation_trace_and_armijo_slopes(self):
        bridge, ch = _channel(**NEWTON, line_search="armijo")
        drive_state(bridge, ch)
        rec = ch.record
        report = ch._subsolver.frozen_probe(
            phi=rec.damage, phi_prev=rec.damage_prev, relin_maxiter=60, label="unit"
        )
        # a single frozen QP is not the channel fixed point on a driven state
        assert report["kkt_at_entry"]["kkt_over_a0"] > KKT_TOL
        p2 = report["probe2_relinearisation"]
        trace = [h["kkt_over_a0"] for h in p2["kkt_history"]]
        assert len(trace) >= 2
        # the certified inner loop drives the fresh certificate down
        assert trace[-1] < trace[0]
        if p2["certified_at"] is not None:
            assert trace[-1] < KKT_TOL
        for entry in report["probe3_line_search"]:
            assert "directional_derivative" in entry
            assert "theta" in entry and "accepted" in entry
            if entry["accepted"]:
                assert entry["theta"] > 0.0
        bridge.rollback_load_step_transaction()


# ---------------------------------------------------------------------------
class TestTangentFloor:
    def test_floor_lands_in_the_frozen_mass_and_keeps_the_fixed_point(self):
        bridge_d, ch_d = _channel(**NEWTON)
        bridge_f, ch_f = _channel(**NEWTON, tangent_floor_over_a0=0.5)
        floors = bridge_f.configure_tangent_floor(damage_cfg(**NEWTON, tangent_floor_over_a0=0.5))
        assert floors["fiber_m1"] == pytest.approx(0.5 * ch_f.residual_scale)
        assert bridge_d.configure_tangent_floor(damage_cfg(**NEWTON)) == {}
        drive_state(bridge_d, ch_d)
        drive_state(bridge_f, ch_f)
        ch_d._operator_builder(None, None, None)
        ch_f._operator_builder(None, None, None)
        km_d = ch_d._kmass.to_numpy()
        km_f = ch_f._kmass.to_numpy()
        neg = km_d < 1e-9  # the undriven half: K_raw = -2 gc a0, floored
        assert np.any(neg)
        np.testing.assert_allclose(km_f[neg], 0.5 * ch_f.residual_scale, rtol=1e-12)
        np.testing.assert_array_equal(km_f[~neg], km_d[~neg])
        out_d = ch_d.solve(0)
        out_f = ch_f.solve(0)
        assert out_d["kkt_converged"] and out_f["kkt_converged"]
        np.testing.assert_allclose(
            ch_f.record.damage.to_numpy(), ch_d.record.damage.to_numpy(), atol=2e-3
        )
        bridge_d.rollback_load_step_transaction()
        bridge_f.rollback_load_step_transaction()


class TestLbfgsBClosures:
    def test_work_snapshot_counts_energy_and_gradient_operator_applications(self):
        bridge, ch = _channel(**LBFGSB)
        drive_state(bridge, ch)
        start = bridge.anderson_work_snapshot()["phase_operator_applications"]

        ch._minimiser_energy()
        after_energy = bridge.anderson_work_snapshot()["phase_operator_applications"]
        ch._minimiser_gradient()
        after_gradient = bridge.anderson_work_snapshot()["phase_operator_applications"]

        assert after_energy == start + 1
        assert after_gradient == start + 2
        bridge.rollback_load_step_transaction()

    def test_energy_and_gradient_are_the_physical_pair(self):
        bridge, ch = _channel(**LBFGSB)
        rng = drive_state(bridge, ch)
        rec = ch.record
        (yg,) = _scratch(ch.ndof, 1)
        ch._min_loss[None] = 0.0
        ch._minimiser_energy()
        assert float(ch._min_loss[None]) == pytest.approx(_energy_host(ch, yg), rel=1e-11)
        ch._minimiser_gradient()
        np.testing.assert_allclose(ch._min_g.to_numpy(), _residual_host(ch, yg), rtol=1e-11)
        # directional derivative along a feasible direction (central differences)
        d0 = rec.damage.to_numpy().copy()
        s = rng.uniform(-1.0, 1.0, ch.ndof) * 1e-2
        h = 1e-5
        rec.damage.from_numpy(d0 + h * s)
        e_plus = _energy_host(ch, yg)
        rec.damage.from_numpy(d0 - h * s)
        e_minus = _energy_host(ch, yg)
        rec.damage.from_numpy(d0)
        assert (e_plus - e_minus) / (2.0 * h) == pytest.approx(
            float(np.dot(_residual_host(ch, yg), s)), rel=1e-6
        )
        bridge.rollback_load_step_transaction()


class TestLbfgsBMinimiser:
    def test_reaches_the_certificate_and_the_picard_loops_fixed_point_cheaper(self):
        bridge_l, ch_l = _channel(**LBFGSB)
        bridge_n, ch_n = _channel(**NEWTON)
        drive_state(bridge_l, ch_l)
        drive_state(bridge_n, ch_n)
        (yg,) = _scratch(ch_l.ndof, 1)
        e_start = _energy_host(ch_l, yg)
        out_l = ch_l.solve(0)
        out_n = ch_n.solve(0)
        assert out_l["converged"] and out_l["stop_reason"] == "converged"
        assert out_l["kkt_converged"] and out_l["kkt_end_over_a0"] < KKT_TOL
        assert out_l["kkt_converged_at_start"] is False and out_l["kkt_start_over_a0"] > 1e-2
        assert out_l["bounded_solves"] == 1 and out_l["relinearisations"] == out_l["iterations"]
        # independent certificate at the returned state
        r = _residual_host(ch_l, yg)
        d = ch_l.record.damage.to_numpy()
        nm = np.max(
            np.abs(
                d - np.clip(d - r / ch_l.residual_scale, ch_l.record.damage_prev.to_numpy(), 1.0)
            )
        )
        assert nm < KKT_TOL and nm == pytest.approx(out_l["kkt_end_over_a0"], abs=1e-12)
        assert _energy_host(ch_l, yg) < e_start
        assert out_n["kkt_converged"]
        np.testing.assert_allclose(d, ch_n.record.damage.to_numpy(), atol=2e-3)
        # cheaper than the certified loop's FISTA iterations
        fista_its = sum(x["iterations"] for x in ch_n._subsolver.diagnostics["solver_diagnostics"])
        assert out_l["energy_evals"] < fista_its
        assert np.all(d >= ch_l.record.damage_prev.to_numpy() - 1e-15) and np.all(d <= 1.0)
        assert out_l["skipped_pairs"] > 0  # the undriven half is concave: the pair rule fires
        # the next solve at the same frozen state is certified at entry
        skipped = ch_l.solve(0)
        assert skipped["iterations"] == 0 and skipped["stop_reason"] == "kkt_converged"
        assert skipped["kkt_converged_at_start"] is True and skipped["max_abs"] == 0.0
        bridge_l.rollback_load_step_transaction()
        bridge_n.rollback_load_step_transaction()


class TestLbfgsBFrozenStateDump:
    def test_dump_carries_the_frozen_subproblem(self, tmp_path):
        """The NPZ the frozen probe writes carries every array and scalar of the subproblem."""
        bridge, ch = _channel(**LBFGSB)
        drive_state(bridge, ch)
        path = tmp_path / "state.npz"
        ch.dump_frozen_state(path)
        z = np.load(path)
        for key in (
            "damage",
            "damage_prev",
            "history",
            "a1",
            "gc_scale",
            "dof_to_flat",
            "shape",
            "spacing",
            "periodic",
            "Gc",
            "ell",
            "c_alpha",
            "residual_scale",
        ):
            assert key in z
        assert z["damage"].shape == (ch.ndof,) and int(np.prod(z["shape"])) >= ch.ndof
        bridge.rollback_load_step_transaction()


# ---------------------------------------------------------------------------
# Duvaut-Lions viscosity
# ---------------------------------------------------------------------------
class TestViscosityDisabled:
    def test_viscosity_off_is_the_existing_channel_even_with_mu_written(self):
        bridge_a, ch_a = fiber_channel()
        bridge_b, ch_b = fiber_channel()
        for ch in (ch_a, ch_b):
            assert ch.viscosity_enabled is False
            assert ch.viscosity_diagnostics is None
            assert ch.viscous_mu == 0.0
        drive_state(bridge_a, ch_a)
        drive_state(bridge_b, ch_b)
        a0 = ch_b.residual_scale
        assert a0 == ch_b._residual_scale_provider(None, None, None) > 0.0
        # the mu slot is written on B only; the disabled kernels never read it
        ch_b.set_viscous_mu(0.0)
        ch_b.set_viscous_mu(7.0 * a0)
        assert ch_b.viscous_mu == 7.0 * a0 and ch_b.viscosity_enabled is False
        n = ch_a.ndof
        x, ya, yb, yf, yg = _scratch(n, 5)
        rng = np.random.default_rng(11)
        x.from_numpy(rng.random(n))
        op_a = ch_a._operator_builder(None, None, None)
        op_b = ch_b._operator_builder(None, None, None)
        ch_a.apply_A(ya, x)
        ch_b.apply_A(yb, x)
        op_b(yf, x)
        np.testing.assert_array_equal(ya.to_numpy(), yb.to_numpy())
        np.testing.assert_array_equal(ya.to_numpy(), yf.to_numpy())
        op_a(yf, x)
        np.testing.assert_array_equal(ya.to_numpy(), yf.to_numpy())
        np.testing.assert_array_equal(ch_a._rhs.to_numpy(), ch_b._rhs.to_numpy())
        assert ch_a._lipschitz_provider(None, None, None) == ch_b._lipschitz_provider(
            None, None, None
        )
        # ... and both are the floored rate-independent tangent (no ``mu`` anywhere)
        K_raw, a0_k, _k0, s0 = RawCoefficients(ch_a.record)()
        K_mass = np.maximum(K_raw, K_MASS_FLOOR)
        np.testing.assert_allclose(
            ya.to_numpy(), reference_action(ch_a, x, yg, K_mass), rtol=1e-12, atol=1e-300
        )
        d = ch_a.record.damage.to_numpy()
        np.testing.assert_allclose(
            ch_a._rhs.to_numpy(), K_mass * d - (a0_k + s0), rtol=1e-12, atol=1e-300
        )
        # the bounded solve: same keys as before, same answer on both channels
        out_a = ch_a.solve(0)
        out_b = ch_b.solve(0)
        assert set(out_a) == DISABLED_DIAG_KEYS and set(out_b) == DISABLED_DIAG_KEYS
        assert out_a["converged"] and out_b["converged"]
        # Two iterative solves: reductions may order differently on CUDA, so round-off agreement.
        np.testing.assert_allclose(
            ch_a.record.damage.to_numpy(), ch_b.record.damage.to_numpy(), rtol=1e-12, atol=1e-12
        )
        bridge_a.rollback_load_step_transaction()
        bridge_b.rollback_load_step_transaction()


# ---------------------------------------------------------------------------
class TestViscosityEnabled:
    def test_operator_rhs_diagnostics_and_solve(self):
        bridge, ch = fiber_channel(cfg=ViscousCfg(damage_cfg(), TAU))
        assert ch.viscosity_enabled is True
        rec = ch.record
        assert float(rec.pf.Params.xi) == 2.0  # PF-CZM family: alpha'' = -2 on every dof
        drive_state(bridge, ch)
        a0 = ch.residual_scale
        assert a0 == ch._residual_scale_provider(None, None, None) > 0.0
        mu = 2.5 * a0
        ch.set_viscous_mu(mu)
        assert ch.viscous_mu == mu
        n = ch.ndof
        x, y, y2, y3, yg = _scratch(n, 5)
        rng = np.random.default_rng(13)
        x.from_numpy(rng.random(n))
        op = ch._operator_builder(None, None, None)  # refresh (k0, RHS, reductions) + fused op
        K_raw, a0_k, _k0, s0 = RawCoefficients(rec)()
        assert K_raw.min() < 0.0 and K_raw.max() > K_MASS_FLOOR
        assert np.all(K_raw + mu >= K_MASS_FLOOR)  # tau = 2.5 >= tau_conv on this state
        K_visc = np.maximum(K_raw + mu, K_MASS_FLOOR)
        # (a) operator: floored (K_raw + mu) mass + the compact gradient
        op(y, x)
        ch.apply_A(y2, x)
        ch._apply_mass(y3, x)
        np.testing.assert_array_equal(y.to_numpy(), y2.to_numpy())  # fused == two-launch
        np.testing.assert_allclose(y3.to_numpy(), K_visc * x.to_numpy(), rtol=1e-12, atol=1e-300)
        np.testing.assert_allclose(
            y.to_numpy(), reference_action(ch, x, yg, K_visc), rtol=1e-12, atol=1e-300
        )
        # (b) RHS anchored on d_n = damage_prev
        d = rec.damage.to_numpy()
        d_prev = rec.damage_prev.to_numpy()
        np.testing.assert_allclose(
            ch._rhs.to_numpy(),
            K_visc * d - (a0_k + s0) - mu * (d - d_prev),
            rtol=1e-12,
            atol=1e-300,
        )
        # (c) diagnostics of the last refresh
        diag = ch.viscosity_diagnostics
        assert set(diag) == VISCOUS_DIAG_KEYS
        assert diag["visc_mu"] == mu and diag["tau"] == TAU
        assert diag["floor_hits"] == 0
        assert diag["k_mass_raw_min_over_a0"] < 0.0
        assert diag["k_mass_raw_min_over_a0"] == pytest.approx(K_raw.min() / a0, rel=1e-12)
        # a0 == a0_k on a single-surface family (gc_scale == 1): -2 exactly on the H = 0 dofs
        assert diag["k_mass_raw_min_over_a0"] == pytest.approx(-2.0, rel=1e-12)
        # the max of the VISCOUS mass feeds the analytic Lipschitz bound
        assert float(ch._mass_max[0]) == pytest.approx(K_visc.max(), rel=1e-12)
        # the bounded solve merges the viscous keys and stays a bounded, convergent step
        out = ch.solve(0)
        assert set(out) == DISABLED_DIAG_KEYS | VISCOUS_DIAG_KEYS
        assert out["converged"] and out["floor_hits"] == 0 and out["visc_mu"] == mu
        d_new = rec.damage.to_numpy()
        assert np.all(d_new >= d_prev - 1e-15) and np.all(d_new <= 1.0)
        bridge.rollback_load_step_transaction()

    def test_lipschitz_grows_by_mu_and_floor_hits_count(self):
        bridge_off, ch_off = fiber_channel()
        bridge_on, ch_on = fiber_channel(cfg=ViscousCfg(damage_cfg(), TAU))
        drive_state(bridge_off, ch_off)
        drive_state(bridge_on, ch_on)
        a0 = ch_on.residual_scale
        mu = 2.5 * a0
        ch_on.set_viscous_mu(mu)
        ch_off._operator_builder(None, None, None)
        ch_on._operator_builder(None, None, None)
        K_raw = RawCoefficients(ch_off.record)()[0]
        assert K_raw.max() > K_MASS_FLOOR  # so max K_mass^visc = max K_raw + mu exactly
        L_off = ch_off._lipschitz_provider(None, None, None)
        L_on = ch_on._lipschitz_provider(None, None, None)
        safety = float(damage_cfg().phi_solver.lipschitz_safety)
        assert L_on - L_off >= mu
        assert L_on - L_off == pytest.approx(safety * mu, rel=1e-12)
        # a viscosity below tau_conv = 2 leaves the H = 0 dofs under the floor: counted
        ch_on.set_viscous_mu(1.0 * a0)
        ch_on._operator_builder(None, None, None)
        expected_hits = int(np.count_nonzero(K_raw + 1.0 * a0 < K_MASS_FLOOR))
        assert expected_hits > 0
        assert ch_on.viscosity_diagnostics["floor_hits"] == expected_hits
        bridge_off.rollback_load_step_transaction()
        bridge_on.rollback_load_step_transaction()

    def test_relaxation_increment_matches_numpy(self):
        bridge, ch = fiber_channel(cfg=ViscousCfg(damage_cfg(), TAU))
        rec = ch.record
        rng = drive_state(bridge, ch)
        d = rec.damage.to_numpy()
        d_prev = rec.damage_prev.to_numpy()
        max_abs, sum_sq, sum_d2 = ch.relaxation_increment()
        dl = d - d_prev
        assert max_abs == float(np.max(np.abs(dl)))
        assert sum_sq == pytest.approx(float(np.sum(dl * dl)), rel=1e-12)
        assert sum_d2 == pytest.approx(float(np.sum(d * d)), rel=1e-12)
        # re-anchoring zeroes the increment; a fresh move re-populates it
        rec.damage_prev.copy_from(rec.damage)
        assert ch.relaxation_increment()[:2] == (0.0, 0.0)
        bump = 0.1 * rng.random(rec.n_dof)
        rec.damage.from_numpy(d + bump)
        max_abs2, sum_sq2, _ = ch.relaxation_increment()
        assert max_abs2 == float(np.max(bump))
        assert sum_sq2 == pytest.approx(float(np.sum(bump * bump)), rel=1e-12)
        bridge.rollback_load_step_transaction()


# For ANY iterate d:  A d - b == R_full(d) + mu (d - d_n),  R_full = a0 + s0 + K_grad d


def test_linearisation_identity_pins_the_viscous_fixed_point():
    bridge, ch = fiber_channel(cfg=ViscousCfg(damage_cfg(), TAU))
    drive_state(bridge, ch)
    a0 = ch.residual_scale
    mu = 2.5 * a0
    ch.set_viscous_mu(mu)
    n = ch.ndof
    dfield, y, yg, _u, _v = _scratch(n, 5)
    op = ch._operator_builder(None, None, None)
    d = ch.record.damage.to_numpy()
    d_prev = ch.record.damage_prev.to_numpy()
    dfield.from_numpy(d)
    op(y, dfield)
    lhs_minus_rhs = y.to_numpy() - ch._rhs.to_numpy()
    _K_raw, a0_k, _k0, s0 = RawCoefficients(ch.record)()
    yg.fill(0.0)
    ch.grad.apply_add(yg, dfield)
    residual_full = a0_k + s0 + yg.to_numpy()
    np.testing.assert_allclose(
        lhs_minus_rhs, residual_full + mu * (d - d_prev), rtol=1e-11, atol=1e-11 * a0
    )
    bridge.rollback_load_step_transaction()


# ---------------------------------------------------------------------------
# Iterate anchor, automatic tau
# ---------------------------------------------------------------------------


class FollowupCfg(ViscousCfg):
    """The viscosity block with the anchor and tau-auto-margin knobs."""

    def __init__(self, base, tau, *, anchor="step_start", margin=0.5):
        super().__init__(base, tau if not isinstance(tau, str) else 1.0)
        self.viscosity.tau = tau
        self.viscosity.anchor = anchor
        self.viscosity.tau_auto_margin = margin


class TestViscosityAnchorAndAutoTau:
    def test_iterate_anchor_rhs_uses_the_current_iterate(self):
        bridge, ch = fiber_channel(cfg=FollowupCfg(damage_cfg(), TAU, anchor="previous_iterate"))
        assert ch.viscosity_enabled is True and ch._anchor_iterate is True
        drive_state(bridge, ch)
        a0 = ch.residual_scale
        mu = 2.5 * a0
        ch.set_viscous_mu(mu)
        ch._operator_builder(None, None, None)
        K_raw, a0_k, _k0, s0 = RawCoefficients(ch.record)()
        K_mass = np.maximum(K_raw + mu, K_MASS_FLOOR)
        d = ch.record.damage.to_numpy()
        # anchor = d itself (the RHS is built at the iterate): the proximal term
        # -mu (d - anchor) vanishes exactly, leaving the plain viscous-mass RHS,
        # so the step is (A + mu) delta = -R(d^k) (Levenberg–Marquardt Picard)
        np.testing.assert_allclose(
            ch._rhs.to_numpy(), K_mass * d - (a0_k + s0), rtol=1e-12, atol=1e-300
        )
        assert ch.viscosity_diagnostics["anchor"] == "previous_iterate"
        out = ch.solve(0)
        assert out["converged"]
        bridge.rollback_load_step_transaction()

    def test_auto_tau_starts_at_the_geometric_part_then_tracks_the_measured_minimum(self):
        margin = 0.25
        bridge, ch = fiber_channel(cfg=FollowupCfg(damage_cfg(), "auto", margin=margin))
        assert ch.viscosity_enabled is True and ch._tau_auto is True
        assert float(ch.record.pf.Params.xi) == 2.0
        assert ch._tau_geo == pytest.approx(2.0)
        drive_state(bridge, ch)
        a0 = ch.residual_scale
        # a substep at h = 1/2 of a step whose nominal pseudo-time is 0.1:
        # mu = tau a0 dt_ref / dt = 2 tau a0
        dt, dt_ref = 0.05, 0.1
        ch.set_viscous_dt(dt, dt_ref)
        # before any coefficient build: the exact geometric part + margin
        assert ch.viscous_tau == pytest.approx(2.0 + margin)
        assert ch.viscous_mu == pytest.approx((2.0 + margin) * a0 * dt_ref / dt, rel=1e-14)
        # first build: reduces min K_raw (at mu of the geometric guess)
        ch._operator_builder(None, None, None)
        K_raw, _a0, _k0, _s0 = RawCoefficients(ch.record)()
        measured = -float(np.min(K_raw)) / a0
        # second build: tau follows the measured threshold (lag of one build)
        ch._operator_builder(None, None, None)
        assert ch.viscous_tau == pytest.approx(max(2.0, measured) + margin, rel=1e-12)
        assert ch.viscous_mu == pytest.approx(ch.viscous_tau * a0 * dt_ref / dt, rel=1e-14)
        # the reference step itself: tau IS mu / a0 (the units tau_conv is measured in)
        ch.set_viscous_dt(dt_ref, dt_ref)
        assert ch.viscous_mu == pytest.approx(ch.viscous_tau * a0, rel=1e-14)
        with pytest.raises(ValueError, match="dt_ref"):
            ch.set_viscous_dt(0.1, 0.0)
        diag = ch.viscosity_diagnostics
        assert diag["tau_auto"] is True and diag["tau"] == pytest.approx(ch.viscous_tau)
        # with the margin on top of the measured threshold the floor never fires
        assert diag["floor_hits"] == 0
        bridge.rollback_load_step_transaction()

    @pytest.mark.bit_identity
    def test_auto_tau_is_bit_exact_when_the_measured_threshold_dominates(self):
        """With ``tau_geo = 0`` the measured threshold sets ``tau`` and ``mu`` bit for bit."""
        margin = 0.25
        bridge, ch = fiber_channel(cfg=FollowupCfg(damage_cfg(), "auto", margin=margin))
        drive_state(bridge, ch)
        a0 = ch.residual_scale
        dt, dt_ref = 0.05, 0.1
        ch._tau_geo = 0.0  # the measured threshold alone
        ch.set_viscous_dt(dt, dt_ref)
        ch._operator_builder(None, None, None)
        K_raw, _a0, _k0, _s0 = RawCoefficients(ch.record)()
        k_raw_min = float(np.min(K_raw))
        assert k_raw_min < 0.0  # the measured branch is the live one here
        expected_tau = max(0.0, -k_raw_min / a0) + margin
        expected_mu = expected_tau * a0 * dt_ref / dt
        assert expected_tau > 0.0
        assert ch.viscous_tau == expected_tau
        assert ch.viscous_mu == expected_mu
        diag = ch.viscosity_diagnostics
        assert diag["tau"] == expected_tau
        assert diag["visc_mu"] == expected_mu
        assert diag["k_mass_raw_min_over_a0"] == k_raw_min / a0
        assert diag["floor_hits"] == 0
        bridge.rollback_load_step_transaction()
