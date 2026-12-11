"""Duvaut–Lions viscosity on channel 0: SimData LHS, bridge RHS, pseudo-time (ADR §1.3–1.4).

With the block on and ``mu = 2.5 a0`` the bridge RHS must be
``max(K_raw + mu, floor) d - (a0 + s0) + mu d_n`` and the FISTA operator
``max(K_raw + mu, floor) x + k0 (-lap x)`` on the homogeneous path (ADR eq. 1.3 /
1.3a), with ``d_n`` the pinned load-step-start damage. The oracle is the REAL
``UniPF_Frac.phase_tangent_coeffs_raw`` evaluated in a one-shot kernel (as
``test_pf_lipschitz_bound.py`` does) — no hand-copied coefficient formula.
Off, and at ``mu = 0`` with the kernels bound (ADR §4.1), every output is
bit-identical to a bridge built without the block.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF.UniPF_Frac import K_MASS_FLOOR
from tifft.Sim_managers.config.schema import (
    DamageSolverConfig,
    PhiSolverConfig,
    ViscosityConfig,
)


@pytest.fixture(scope="module", autouse=True)
def _taichi_module_init() -> None:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


DIMS = (4, 4, 4)


def _damage_cfg(viscosity: ViscosityConfig | None) -> DamageSolverConfig:
    return DamageSolverConfig(phi_solver=PhiSolverConfig(), viscosity=viscosity)


def _seed(bridge, seed: int = 7):
    """Seed ``(d_n, d, H)`` on the compact dofs, pin ``d_n``, scatter to the full lattice."""
    sd = bridge.sim_data
    n = sd.damage.shape[0]
    rng = np.random.default_rng(seed)
    d_prev = rng.uniform(0.0, 0.3, n)
    d = d_prev + rng.uniform(0.0, 0.3, n)
    H = rng.uniform(0.1, 2.0, n)
    sd.History.from_numpy(H)
    sd.damage.from_numpy(d_prev)
    bridge.snapshot_damage_prev_for_load_step()  # pins damage_prev = d_prev
    sd.damage.from_numpy(d)
    state = bridge.pff_state_provider(0)  # scatters damage / damage_prev to the full lattice
    return d, d_prev, H, state["phi"]


def _raw_oracle(bridge) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(K_raw, a0, k0, s0)`` per compact dof from the real ticonstit function."""
    sd = bridge.sim_data
    pff = bridge._materials[0].PF_Spall
    n = sd.damage.shape[0]
    out = ti.field(ti.f64, shape=(n, 4))

    @ti.kernel
    def evaluate():
        for i in range(n):
            K_raw, a0, k0, s0 = pff.phase_tangent_coeffs_raw(sd.damage[i], sd.History[i])
            out[i, 0] = K_raw
            out[i, 1] = a0
            out[i, 2] = k0
            out[i, 3] = s0

    evaluate()
    arr = out.to_numpy()
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def _voxel_to_dof(bridge) -> np.ndarray:
    return bridge.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()


def _rhs(bridge, phi) -> np.ndarray:
    return bridge.pff_rhs_builder(None, None, phi).to_numpy().copy()


def _apply(bridge, phi, x_np: np.ndarray) -> np.ndarray:
    x = ti.field(ti.f64, shape=DIMS)
    y = ti.field(ti.f64, shape=DIMS)
    x.from_numpy(x_np)
    bridge.pff_operator_builder(None, None, phi)(y, x)
    return y.to_numpy().copy()


# ---------------------------------------------------------------------------
# (c) kernels
# ---------------------------------------------------------------------------


def test_rhs_and_operator_carry_the_viscous_term_at_mu_2p5_a0(make_single_pff_bridge):
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS)
    sd = bridge.sim_data
    bridge.configure_viscosity(_damage_cfg(ViscosityConfig(tau=2.5, time_scale="unit_step")))
    d, d_prev, _H, phi = _seed(bridge)
    v2d = _voxel_to_dof(bridge)
    assert (v2d >= 0).all()

    info = bridge.set_viscous_load_step(np.eye(3) * 1e-3)
    a0_scale = float(sd.compute_pf_residual_scale())
    mu = 2.5 * a0_scale
    assert info["dt"] == pytest.approx(1.0)
    assert info["mu_primary"] == pytest.approx(mu, rel=1e-15)
    assert sd.pf_viscosity == (True, pytest.approx(mu, rel=1e-15))

    K_raw, a0, _k0, s0 = _raw_oracle(bridge)
    K_visc = np.maximum(K_raw + mu, K_MASS_FLOOR)
    expected_compact = K_visc * d - (a0 + s0) - mu * (d - d_prev)
    b = _rhs(bridge, phi)
    np.testing.assert_allclose(b, expected_compact[v2d], rtol=1e-12, atol=1e-12 * a0_scale)

    diag = bridge.pff_viscosity_diagnostics()
    assert diag["dt"] == pytest.approx(1.0)
    assert diag["primary"]["visc_mu"] == pytest.approx(mu, rel=1e-15)
    assert diag["primary"]["tau"] == pytest.approx(2.5)
    assert diag["primary"]["k_mass_raw_min_over_a0"] == pytest.approx(
        float(K_raw.min()) / a0_scale, rel=1e-12
    )
    # AT1 with H up to 2 has omega'' H < -2.5 a0 on some dofs here (tau_conv >
    # 2.5 on this seed): the reported count must match the oracle, and the
    # floor-after-adding-mu order (1.3a) is what makes K_visc >= floor above.
    assert diag["primary"]["floor_hits"] == int(np.sum(K_raw + mu < K_MASS_FLOOR))
    assert diag["primary"]["k_mass_raw_min_over_a0"] < -2.5

    # Operator: y_on - y_off = (max(K_raw + mu, f) - max(K_raw, f)) x exactly,
    # the gradient part being common — i.e. y_on = K_visc x + k0 (-lap x).
    rng = np.random.default_rng(11)
    x_np = rng.standard_normal(DIMS)
    y_on = _apply(bridge, phi, x_np)
    sd.set_pf_viscosity(False, 0.0)
    y_off = _apply(bridge, phi, x_np)
    K_off = np.maximum(K_raw, K_MASS_FLOOR)
    expected_delta = (K_visc - K_off)[v2d] * x_np
    scale = float(np.max(np.abs(y_on)))
    np.testing.assert_allclose(y_on - y_off, expected_delta, rtol=1e-12, atol=1e-12 * scale)
    # and the viscous operator's mass part is K_visc x
    lap_part = y_off - K_off[v2d] * x_np
    np.testing.assert_allclose(y_on, K_visc[v2d] * x_np + lap_part, rtol=1e-12, atol=1e-12 * scale)

    # Analytic Lipschitz bound grows by mu (ADR §1.6).
    sd.set_pf_viscosity(True, mu)
    bound_on = bridge.pff_lipschitz_provider(None, None, None)
    comps_on = dict(sd._last_pf_lipschitz_components)
    sd.set_pf_viscosity(False, 0.0)
    bound_off = bridge.pff_lipschitz_provider(None, None, None)
    comps_off = dict(sd._last_pf_lipschitz_components)
    assert "visc_mu" not in comps_off
    assert comps_on["visc_mu"] == pytest.approx(mu, rel=1e-15)
    assert comps_on["base_bound"] == pytest.approx(comps_off["base_bound"] + mu, rel=1e-13)
    assert bound_on == pytest.approx(bound_off + comps_on["safety"] * mu, rel=1e-13)


@pytest.mark.bit_identity
def test_off_and_mu_zero_are_bit_identical_to_a_bridge_without_the_block(
    make_single_pff_bridge,
):
    plain = make_single_pff_bridge(damage_enabled=True, dims=DIMS, sim_name="visc_plain")
    bound = make_single_pff_bridge(damage_enabled=True, dims=DIMS, sim_name="visc_bound")
    bound.configure_viscosity(_damage_cfg(ViscosityConfig(tau=2.5, time_scale="unit_step")))
    d, _d_prev, H, phi_plain = _seed(plain)
    d_b, _d_prev_b, H_b, phi_bound = _seed(bound)
    np.testing.assert_array_equal(d, d_b)
    np.testing.assert_array_equal(H, H_b)

    rng = np.random.default_rng(3)
    x_np = rng.standard_normal(DIMS)
    b_plain = _rhs(plain, phi_plain)
    y_plain = _apply(plain, phi_plain, x_np)
    assert plain.pff_viscosity_diagnostics() is None
    assert plain.set_viscous_load_step(np.eye(3)) == {}

    # (i) the block configured but the kernels unbound
    bound.sim_data.set_pf_viscosity(False, 0.0)
    np.testing.assert_array_equal(_rhs(bound, phi_bound), b_plain)
    np.testing.assert_array_equal(_apply(bound, phi_bound, x_np), y_plain)

    # (ii) the viscous kernels bound at mu = 0 (ADR §4.1: NOT the neutral path,
    # but bit-identical by ``x + 0.0 == x``)
    bound.sim_data.set_pf_viscosity(True, 0.0)
    np.testing.assert_array_equal(_rhs(bound, phi_bound), b_plain)
    np.testing.assert_array_equal(_apply(bound, phi_bound, x_np), y_plain)
    # the unregularised RHS is what the pre-change build computed
    K_raw, a0, _k0, s0 = _raw_oracle(plain)
    expected = (np.maximum(K_raw, K_MASS_FLOOR) * d - (a0 + s0))[_voxel_to_dof(plain)]
    np.testing.assert_allclose(b_plain, expected, rtol=1e-12, atol=1e-14)


def test_relaxation_increment_reduces_channel_0_against_the_pinned_anchor(
    make_single_pff_bridge,
):
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS, sim_name="visc_relax")
    d, d_prev, _H, _phi = _seed(bridge)
    max_abs, rel_l2, kkt = bridge.relaxation_increment()
    delta = d - d_prev
    assert max_abs == pytest.approx(float(np.max(np.abs(delta))), rel=1e-15)
    assert rel_l2 == pytest.approx(
        float(np.sqrt(np.sum(delta * delta)) / np.sqrt(np.sum(d * d))), rel=1e-12
    )
    # no load step has set mu yet: the certificate is 0
    assert kkt == 0.0
    # with mu = tau a0 set, the stationarity certificate is the rate-independent
    # KKT residual at a converged viscous stagger, mu |d - d_n| / a0 = tau max_abs
    # (ADR §2.3) — NOT the increment itself
    bridge.configure_viscosity(_damage_cfg(ViscosityConfig(tau=2.5, time_scale="unit_step")))
    bridge.set_viscous_load_step(np.eye(3) * 1e-3)
    _m, _r, kkt_on = bridge.relaxation_increment()
    assert kkt_on == pytest.approx(2.5 * max_abs, rel=1e-14)
    # re-anchoring makes the increment and the certificate vanish
    bridge.snapshot_damage_prev_for_load_step()
    assert bridge.relaxation_increment() == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# (d) pseudo-time arithmetic (ADR eq. 1.5)
# ---------------------------------------------------------------------------


def test_set_viscous_load_step_path_arclength_and_substep_scaling(make_single_pff_bridge):
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS, sim_name="visc_dt")
    sd = bridge.sim_data
    _seed(bridge)
    tau = 3.0
    bridge.configure_viscosity(_damage_cfg(ViscosityConfig(tau=tau)))
    inc = np.diag([4e-3, 0.0, 0.0])
    with pytest.raises(RuntimeError, match="path_arclength"):
        bridge.set_viscous_load_step(inc)
    with pytest.raises(RuntimeError, match="unit_step"):
        bridge.set_viscous_load_step(inc)

    L = 0.04  # a 10-step uniform path of |dE| = 4e-3
    bridge.set_viscosity_path_arclength(L)
    a0 = float(sd.compute_pf_residual_scale())
    info = bridge.set_viscous_load_step(inc)
    assert info["dt"] == pytest.approx(0.1, rel=1e-15)
    # tau IS mu / a0 at the (unsubstepped) load step: the reference step is the
    # step itself, so dt_ref == dt and the arc-length fraction drops out (ADR
    # §2.3; the pre-fix tau a0 / dt gave 10 tau a0 here and 160 tau a0 on the
    # campaign deck, lesson L238).
    assert info["dt_ref"] == pytest.approx(info["dt"], rel=1e-15)
    assert info["mu_primary"] == pytest.approx(tau * a0, rel=1e-15)
    assert sd.pf_viscosity[1] == pytest.approx(info["mu_primary"], rel=1e-15)

    # a 30-step refinement of the same path at fixed tau keeps mu = tau a0
    # (the per-step penalty is the invariant unless a reference is named)
    info30 = bridge.set_viscous_load_step(inc / 3.0)
    assert info30["dt"] == pytest.approx(0.1 / 3.0, rel=1e-15)
    assert info30["dt_ref"] == pytest.approx(info30["dt"], rel=1e-15)
    assert info30["mu_primary"] == pytest.approx(info["mu_primary"], rel=1e-14)

    # a substep at h = 1/2: the strategy hands the ACTUAL sub-increment
    # (h * nominal), whose norm already carries h, so dt halves while the
    # reference stays the nominal step (recovered through the fraction the
    # driver set) and mu doubles — the retried step is MORE regularised.
    bridge.set_viscous_substep_fraction(0.5)
    info_h = bridge.set_viscous_load_step(inc * 0.5)
    assert info_h["dt"] == pytest.approx(0.5 * 0.1, rel=1e-15)
    assert info_h["dt_ref"] == pytest.approx(0.1, rel=1e-15)
    assert info_h["mu_primary"] == pytest.approx(2.0 * info["mu_primary"], rel=1e-14)
    diag = bridge.pff_viscosity_diagnostics()
    assert diag["dt"] == pytest.approx(info_h["dt"])
    assert diag["dt_ref"] == pytest.approx(info_h["dt_ref"])

    # Frobenius norm of a shear increment
    bridge.set_viscous_substep_fraction(1.0)
    shear = np.array([[0.0, 1e-3, 0.0], [1e-3, 0.0, 0.0], [0.0, 0.0, 0.0]])
    info_s = bridge.set_viscous_load_step(shear)
    assert info_s["dt"] == pytest.approx(np.sqrt(2.0) * 1e-3 / L, rel=1e-15)
    assert info_s["mu_primary"] == pytest.approx(tau * a0, rel=1e-15)

    with pytest.raises(RuntimeError, match="dt"):
        bridge.set_viscous_load_step(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="L must"):
        bridge.set_viscosity_path_arclength(0.0)
    with pytest.raises(ValueError, match="h must"):
        bridge.set_viscous_substep_fraction(-1.0)


def test_reference_increment_fixes_eta_across_refinements(make_single_pff_bridge):
    """``reference_increment`` = the coarse path's step: mu scales with 1 / |dE| (ADR eq. 1.5)."""
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS, sim_name="visc_ref")
    sd = bridge.sim_data
    _seed(bridge)
    tau = 3.0
    inc = np.diag([4e-3, 0.0, 0.0])
    bridge.configure_viscosity(
        _damage_cfg(ViscosityConfig(tau=tau, reference_increment=float(np.linalg.norm(inc))))
    )
    bridge.set_viscosity_path_arclength(0.04)
    a0 = float(sd.compute_pf_residual_scale())
    # at the reference increment itself tau = mu / a0 exactly
    info = bridge.set_viscous_load_step(inc)
    assert info["dt_ref"] == pytest.approx(0.1, rel=1e-15)
    assert info["mu_primary"] == pytest.approx(tau * a0, rel=1e-15)
    # the 30-step refinement of the same path: 3x the mu at fixed tau (eta fixed)
    info30 = bridge.set_viscous_load_step(inc / 3.0)
    assert info30["dt_ref"] == pytest.approx(0.1, rel=1e-15)
    assert info30["mu_primary"] == pytest.approx(3.0 * tau * a0, rel=1e-14)
    # a coarser step than the reference is LESS regularised
    info_c = bridge.set_viscous_load_step(inc * 2.0)
    assert info_c["mu_primary"] == pytest.approx(0.5 * tau * a0, rel=1e-14)
    # the substep fraction is irrelevant with an explicit reference: the
    # actual increment alone sets mu
    bridge.set_viscous_substep_fraction(0.5)
    info_h = bridge.set_viscous_load_step(inc * 0.5)
    assert info_h["dt_ref"] == pytest.approx(0.1, rel=1e-15)
    assert info_h["mu_primary"] == pytest.approx(2.0 * tau * a0, rel=1e-14)


def test_set_viscous_load_step_unit_step_uses_the_substep_fraction(make_single_pff_bridge):
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS, sim_name="visc_unit")
    sd = bridge.sim_data
    _seed(bridge)
    bridge.configure_viscosity(_damage_cfg(ViscosityConfig(tau=0.3, time_scale="unit_step")))
    a0 = float(sd.compute_pf_residual_scale())
    info = bridge.set_viscous_load_step(np.eye(3) * 123.0)  # the increment is irrelevant
    assert info == {
        "dt": pytest.approx(1.0),
        "dt_ref": pytest.approx(1.0),
        "mu_primary": pytest.approx(0.3 * a0),
    }
    bridge.set_viscous_substep_fraction(0.25)
    info_h = bridge.set_viscous_load_step(np.eye(3) * 123.0)
    assert info_h["dt"] == pytest.approx(0.25)
    assert info_h["dt_ref"] == pytest.approx(1.0)
    assert info_h["mu_primary"] == pytest.approx(0.3 * a0 / 0.25, rel=1e-15)


# ---------------------------------------------------------------------------
# exact linearisation identity on channel 0 (2026-09-06 hotfix):
#   A phi − b == R_full(phi) + mu (phi − phi_n)   for the current iterate
# where R_full is recovered from the UNregularised bridge on the same state.
# ---------------------------------------------------------------------------


def test_linearisation_identity_pins_the_viscous_fixed_point_on_channel_0(
    make_single_pff_bridge,
):
    on = make_single_pff_bridge(damage_enabled=True, dims=DIMS, sim_name="visc_ident_on")
    off = make_single_pff_bridge(damage_enabled=True, dims=DIMS, sim_name="visc_ident_off")
    on.configure_viscosity(_damage_cfg(ViscosityConfig(tau=2.5, time_scale="unit_step")))
    d, d_prev, _H, phi_on = _seed(on)
    _seed(off)  # same seed -> same (d, d_prev, H)
    phi_off = off.pff_state_provider(0)["phi"]
    on.set_viscous_load_step(np.eye(3) * 1e-3)
    a0 = float(on.sim_data.compute_pf_residual_scale())
    mu = 2.5 * a0
    phi_np = phi_on.to_numpy()
    # A d - b on the viscous bridge
    y_on = _apply(on, phi_on, phi_np)
    b_on = _rhs(on, phi_on)
    # R_full(d) = A_off d - b_off on the unregularised bridge (its identity has mu = 0)
    y_off = _apply(off, phi_off, phi_off.to_numpy())
    b_off = _rhs(off, phi_off)
    v2d = _voxel_to_dof(on)
    residual_full = y_off - b_off
    expected = residual_full + mu * (d - d_prev)[v2d]
    np.testing.assert_allclose(y_on - b_on, expected, rtol=1e-11, atol=1e-11 * a0)


# ---------------------------------------------------------------------------
# follow-ups (ADR §2.2): iterate anchor, automatic tau on channel 0
# ---------------------------------------------------------------------------


def test_iterate_anchor_hands_phi_itself_to_the_rhs_kernels(make_single_pff_bridge):
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS, sim_name="visc_anchor")
    sd = bridge.sim_data
    bridge.configure_viscosity(
        _damage_cfg(ViscosityConfig(tau=2.5, time_scale="unit_step", anchor="previous_iterate"))
    )
    d, _d_prev, _H, phi = _seed(bridge)
    bridge.set_viscous_load_step(np.eye(3) * 1e-3)
    a0 = float(sd.compute_pf_residual_scale())
    mu = 2.5 * a0
    assert sd.pf_viscosity == (True, pytest.approx(mu, rel=1e-15))
    bridge.pff_operator_builder(None, None, phi)
    rhs = _rhs(bridge, phi)
    K_raw, a0_k, _k0, s0 = _raw_oracle(bridge)
    K_mass = np.maximum(K_raw + mu, K_MASS_FLOOR)
    # anchor = the iterate: -mu (d - d) vanishes, leaving the plain viscous-mass RHS
    expected = K_mass * d - (a0_k + s0)
    v2d = _voxel_to_dof(bridge)
    assert (v2d >= 0).all()
    np.testing.assert_allclose(rhs, expected[v2d], rtol=1e-12, atol=1e-12 * a0)
    assert bridge.pff_viscosity_diagnostics()["primary"]["anchor"] == "previous_iterate"


def test_auto_tau_on_channel_0_tracks_the_lagged_minimum(make_single_pff_bridge):
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS, sim_name="visc_auto")
    sd = bridge.sim_data
    margin = 0.25
    bridge.configure_viscosity(
        _damage_cfg(ViscosityConfig(tau="auto", tau_auto_margin=margin, time_scale="unit_step"))
    )
    _d, _d_prev, _H, phi = _seed(bridge)
    xi = float(bridge._materials[0].PF_Spall.Params.xi)
    geo = max(0.0, 2.0 * (xi - 1.0))
    info = bridge.set_viscous_load_step(np.eye(3) * 1e-3)
    a0 = float(sd.compute_pf_residual_scale())
    # before any RHS build: geometric part + margin
    assert bridge.pff_viscosity_diagnostics()["primary"]["tau"] == pytest.approx(geo + margin)
    assert info["mu_primary"] == pytest.approx((geo + margin) * a0, rel=1e-14)
    # first stagger: operator build (refresh, still no data) then RHS build (reduces min K_raw)
    bridge.pff_operator_builder(None, None, phi)
    _rhs(bridge, phi)
    K_raw, _a0, _k0, _s0 = _raw_oracle(bridge)
    measured = -float(np.min(K_raw)) / a0
    # second stagger: the operator build picks the measured threshold up
    bridge.pff_operator_builder(None, None, phi)
    diag = bridge.pff_viscosity_diagnostics()["primary"]
    assert diag["tau_auto"] is True
    assert diag["tau"] == pytest.approx(max(geo, measured) + margin, rel=1e-12)
    assert sd.pf_viscosity[1] == pytest.approx(diag["tau"] * a0, rel=1e-14)
    # the LHS dispatch sees the refreshed mu: operator == max(K_raw + mu, floor) x + grad part
    _rhs(bridge, phi)
    assert bridge.pff_viscosity_diagnostics()["primary"]["floor_hits"] == 0
