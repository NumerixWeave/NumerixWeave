"""Smeared mixed-mode cohesive condensation, mode-mix helpers, history rule and ``a1`` latch.

Limits, the penalty scaling law, the 1-D mode-I closed form and the irreversible
mode-mix history are asserted numerically on the host and in Taichi scope.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels below.

import gc
import itertools
import math
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.CompositeBoxel import (
    linear_laminate_operators,
    linear_laminate_operators_batch,
    pure_voxel_operators,
)
from ticonstit.CompositeCohesive import (
    A1_LATCH_LIVE,
    A1_LATCH_MODES,
    A1_LATCH_MONOTONE,
    a1_latch_mode_code,
    acoustic_tensor_from_apply_C_ti,
    cohesive_a1,
    cohesive_boxel_jump,
    cohesive_boxel_jump_ti,
    cohesive_boxel_response,
    cohesive_penalty_stiffness,
    cohesive_penalty_stiffness_batch,
    cohesive_penalty_stiffness_ti,
    condense_cohesive_boxel,
    condense_cohesive_boxel_batch,
    decide_contact_and_jump,
    decide_contact_and_jump_ti,
    effective_penalty_stiffness,
    gc_scale,
    interface_residual_stiffness,
    interface_secant_stiffness,
    interface_traction_split,
    interface_traction_split_ti,
    latched_cohesive_a1,
    mixed_mode_fracture_energy,
    mixed_mode_strength,
    mode_i_traction_separation,
    mode_mix_energy_from_split,
    mode_mix_from_split,
    nucleation_drive,
    snapback_fence,
    snapback_margin,
    update_mode_mix_history,
    update_mode_mix_history_host,
)
from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic
from ticonstit.utils.elastic_tensor import (
    isotropic_C4,
    isotropic_C4_from_Ev,
    lame_from_Ev,
    mandel_to_tensor4,
    tensor4_to_mandel,
    tensor4_to_voigt_pattern1,
    validate_spd_mandel,
    voigt_pattern1_to_tensor4,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

RTOL = 1e-10
ATOL = 1e-12

# mm-MPa: SiC-like laminate, eta_Gamma ~ 11 /mm.
E_SIC, NU_SIC = 410000.0, 0.17
ETA = 11.0
BETA = 100.0
SIGMA_N = 299.81
G_IC = 0.019


def _rng():
    return np.random.default_rng(20260903)


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _iso_pair():
    return (
        isotropic_C4(*lame_from_Ev(E_SIC, NU_SIC)),
        isotropic_C4(*lame_from_Ev(0.5 * E_SIC, 0.25)),
    )


def _random_aniso(rng, scale=1.0):
    raw = rng.normal(size=(6, 6))
    mandel = raw @ raw.T + np.diag([20.0, 12.0, 8.0, 4.5, 3.5, 2.5]) * scale
    return mandel_to_tensor4(mandel)


def _sym(rng):
    a = rng.normal(size=(3, 3))
    return 0.5 * (a + a.T)


def _ops(C_plus, C_minus, c_plus, n):
    return linear_laminate_operators(C_plus, C_minus, c_plus, n)


def _K_Gamma(ops, w, contact, beta=BETA, eta=ETA):
    K_n, K_s = cohesive_penalty_stiffness(ops.acoustic_eff, ops.normal, eta, beta)
    return interface_secant_stiffness(ops.normal, K_n, K_s, w, contact)


# ---------------------------------------------------------------------------
# Limits of the condensed stiffness
# ---------------------------------------------------------------------------
def test_perfect_bond_default_is_bit_identical_C_eff():
    C_plus, C_minus = _iso_pair()
    ops = _ops(C_plus, C_minus, 0.4, _unit([1.0, 1.0, 0.5]))
    res = condense_cohesive_boxel(ops, eta_Gamma=ETA)
    np.testing.assert_array_equal(res.C_box_tensor, ops.C_eff_tensor)
    np.testing.assert_array_equal(res.C_box_pattern2, ops.C_eff_pattern2)
    assert res.J is None
    np.testing.assert_array_equal(res.traction_operator, ops.H)
    assert not np.any(res.jump_operator)


def test_beta_to_infinity_recovers_C_L_at_roundoff():
    rng = _rng()
    ops = _ops(_random_aniso(rng), _random_aniso(rng, 0.4), 0.3, _unit(rng.normal(size=3)))
    scale = float(np.abs(ops.C_eff_tensor).max())
    errors = []
    for beta in (1e2, 1e4, 1e6, 1e10):
        res = condense_cohesive_boxel(ops, eta_Gamma=ETA, K_Gamma=_K_Gamma(ops, 1.0, False, beta))
        errors.append(float(np.abs(res.C_box_tensor - ops.C_eff_tensor).max()) / scale)
    # monotone convergence to C_L, ending at roundoff
    assert errors[0] > errors[1] > errors[2] > errors[3]
    assert errors[3] < 1e-9
    # the added compliance is beta^-1 of the bulk's: relative error ~ 1/beta
    assert 0.1 / 1e2 < errors[0] < 10.0 / 1e2


def test_phi_one_tension_zeroes_traction_block_and_keeps_inplane():
    rng = _rng()
    n = _unit([0.2, -0.3, 0.9])
    ops = _ops(_random_aniso(rng), _random_aniso(rng, 0.5), 0.45, n)
    res = condense_cohesive_boxel(ops, eta_Gamma=ETA, K_Gamma=_K_Gamma(ops, 0.0, False))
    scale = float(np.abs(ops.C_eff_tensor).max())
    # n · C_box = 0 elementwise (free surface)
    traction_block = np.einsum("j,ijkl->ikl", n, res.C_box_tensor)
    np.testing.assert_allclose(traction_block, 0.0, atol=1e-11 * scale)
    # in-plane block survives: plane-stress-reduced laminate, non-zero
    t1 = _unit(np.cross(n, [1.0, 0.0, 0.0]))
    t2 = np.cross(n, t1)
    X = np.einsum("ijml,l->ijm", ops.C_eff_tensor, n)
    A_inv = np.linalg.inv(ops.acoustic_eff)
    C_ps = ops.C_eff_tensor - np.einsum("ijm,mr,klr->ijkl", X, A_inv, X)
    np.testing.assert_allclose(res.C_box_tensor, C_ps, rtol=1e-9, atol=1e-10 * scale)
    for e in (np.outer(t1, t1), np.outer(t2, t2), 0.5 * (np.outer(t1, t2) + np.outer(t2, t1))):
        energy = np.einsum("ij,ijkl,kl->", e, res.C_box_tensor, e)
        assert energy > 1e-3 * scale
    # NOT kappa * C_L: the in-plane energy is O(1) of the undamaged one
    e = np.outer(t1, t1)
    ratio = np.einsum("ij,ijkl,kl->", e, res.C_box_tensor, e) / np.einsum(
        "ij,ijkl,kl->", e, ops.C_eff_tensor, e
    )
    assert 0.3 < ratio < 1.0


def test_phi_one_with_residual_keeps_kappa_scaled_traction_block():
    C_plus, C_minus = _iso_pair()
    n = np.array([0.0, 0.0, 1.0])
    ops = _ops(C_plus, C_minus, 0.4, n)
    kappa_G = interface_residual_stiffness(1e-4, BETA)
    res = condense_cohesive_boxel(ops, eta_Gamma=ETA, K_Gamma=_K_Gamma(ops, kappa_G, False))
    e = np.outer(n, n)
    t_box = np.einsum("j,ijkl,kl->i", n, res.C_box_tensor, e) @ n
    t_L = np.einsum("j,ijkl,kl->i", n, ops.C_eff_tensor, e) @ n
    # kappa/(1+kappa) of the undamaged normal series stiffness
    assert t_box / t_L == pytest.approx(1e-4 / (1.0 + 1e-4), rel=1e-6)
    validate_spd_mandel(res.C_box_tensor)


def test_compression_keeps_normal_stiffness_while_shear_softens():
    C_plus, C_minus = _iso_pair()
    n = np.array([0.0, 0.0, 1.0])
    ops = _ops(C_plus, C_minus, 0.4, n)
    intact = condense_cohesive_boxel(ops, eta_Gamma=ETA, K_Gamma=_K_Gamma(ops, 1.0, False))
    w = 1e-3
    contact = condense_cohesive_boxel(ops, eta_Gamma=ETA, K_Gamma=_K_Gamma(ops, w, True))
    open_ = condense_cohesive_boxel(ops, eta_Gamma=ETA, K_Gamma=_K_Gamma(ops, w, False))
    e_n = np.outer(n, n)
    e_s = 0.5 * (np.outer(n, [1.0, 0.0, 0.0]) + np.outer([1.0, 0.0, 0.0], n))

    def tn(res):
        return float(np.einsum("j,ijkl,kl->i", n, res.C_box_tensor, e_n) @ n)

    def ts(res):
        return float(np.einsum("j,ijkl,kl->i", n, res.C_box_tensor, e_s)[0])

    # Isotropic layers along n: t_L is parallel to n (resp. the shear axis), so
    # the series factor is exactly K*/(K* + eta A) = beta w/(1 + beta w) with
    # K* = beta eta A w -- the closed form the assertions pin.
    C33 = ops.C_eff_tensor[2, 2, 2, 2]
    C44 = ops.C_eff_tensor[0, 2, 0, 2]

    def series(wv):
        return BETA * wv / (1.0 + BETA * wv)

    # normal: contact == intact exactly (K_n undegraded); open carries w
    assert tn(intact) == pytest.approx(C33 * series(1.0), rel=1e-9)
    assert tn(contact) == pytest.approx(tn(intact), rel=1e-12)
    assert tn(open_) == pytest.approx(C33 * series(w), rel=1e-9)
    assert tn(open_) < 0.1 * tn(intact)
    # shear: degraded in BOTH states, identically (no friction)
    assert ts(intact) == pytest.approx(C44 * series(1.0), rel=1e-9)
    assert ts(contact) == pytest.approx(ts(open_), rel=1e-12)
    assert ts(contact) == pytest.approx(C44 * series(w), rel=1e-9)


def test_symmetry_spd_and_bounded_by_C_L_on_random_constituents():
    rng = _rng()
    for trial in range(6):
        ops = _ops(
            _random_aniso(rng),
            _random_aniso(rng, 0.3 + 0.1 * trial),
            0.1 + 0.15 * trial,
            _unit(rng.normal(size=3)),
        )
        w = float(rng.uniform(1e-4, 1.0))
        contact = bool(trial % 2)
        res = condense_cohesive_boxel(ops, eta_Gamma=ETA, K_Gamma=_K_Gamma(ops, w, contact))
        C = res.C_box_tensor
        np.testing.assert_allclose(C, np.transpose(C, (1, 0, 2, 3)), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(C, np.transpose(C, (0, 1, 3, 2)), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(C, np.transpose(C, (2, 3, 0, 1)), rtol=RTOL, atol=ATOL)
        validate_spd_mandel(C)
        gap = np.linalg.eigvalsh(tensor4_to_mandel(ops.C_eff_tensor - C))
        assert gap.min() > -1e-9 * np.abs(ops.C_eff_tensor).max()


# ---------------------------------------------------------------------------
# Penalty scaling law and the response route
# ---------------------------------------------------------------------------
def test_penalty_scaling_law_is_pinned_per_boxel():
    rng = _rng()
    n = _unit(rng.normal(size=3))
    ops = _ops(_random_aniso(rng), _random_aniso(rng, 0.4), 0.35, n)
    A = ops.acoustic_eff
    K_n, K_s = cohesive_penalty_stiffness(A, n, ETA, BETA)
    P = np.eye(3) - np.outer(n, n)
    assert K_n == pytest.approx(BETA * ETA * float(n @ A @ n), rel=1e-14)
    assert K_s == pytest.approx(BETA * ETA * 0.5 * np.trace(P @ A @ P), rel=1e-14)
    K_n2, _ = cohesive_penalty_stiffness(A, n, ETA, 2.0 * BETA)
    assert K_n2 == pytest.approx(2.0 * K_n, rel=1e-14)
    # isotropic SiC laminate, eta ~ 11/mm, beta 100 -> K_n ~ 5e8
    C_plus, _C_minus = _iso_pair()
    iso = _ops(C_plus, C_plus, 0.5, [0.0, 0.0, 1.0])
    K_n_iso, _ = cohesive_penalty_stiffness(iso.acoustic_eff, iso.normal, ETA, BETA)
    lam, mu = lame_from_Ev(E_SIC, NU_SIC)
    assert K_n_iso == pytest.approx(BETA * ETA * (lam + 2.0 * mu), rel=1e-12)
    assert 3e8 < K_n_iso < 6e8


def test_condensed_stress_equals_regular_strain_route_and_interface_equilibrium():
    rng = _rng()
    ops = _ops(_random_aniso(rng), _random_aniso(rng, 0.4), 0.55, _unit(rng.normal(size=3)))
    K = _K_Gamma(ops, 0.3, False)
    eps = _sym(rng)
    res = condense_cohesive_boxel(ops, eta_Gamma=ETA, K_Gamma=K)
    sigma, delta, t_Gamma = cohesive_boxel_response(ops, eta_Gamma=ETA, K_Gamma=K, strain=eps)
    scale = float(np.abs(sigma).max())
    np.testing.assert_allclose(
        np.einsum("ijkl,kl->ij", res.C_box_tensor, eps), sigma, rtol=1e-9, atol=1e-10 * scale
    )
    np.testing.assert_allclose(np.einsum("ikl,kl->i", res.jump_operator, eps), delta, rtol=1e-9)
    np.testing.assert_allclose(
        np.einsum("ikl,kl->i", res.traction_operator, eps), t_Gamma, rtol=1e-9
    )
    # interface equilibrium t_b = t_Gamma: H:(eps - eta D delta) == K delta
    ds = 0.5 * (np.outer(delta, ops.normal) + np.outer(ops.normal, delta))
    t_b = np.einsum("ikl,kl->i", ops.H, eps - ETA * ds)
    np.testing.assert_allclose(t_b, K @ delta, rtol=1e-9, atol=1e-10 * np.abs(t_b).max())
    # and sigma . n == the interface traction (traction continuity survives)
    np.testing.assert_allclose(sigma @ ops.normal, t_Gamma, rtol=1e-9, atol=1e-10 * scale)


def test_batch_penalty_and_condensation_match_scalar():
    rng = _rng()
    C_plus, C_minus = _random_aniso(rng), _random_aniso(rng, 0.5)
    c_plus = np.array([0.2, 0.5, 0.8, 0.33])
    normals = np.stack([_unit(rng.normal(size=3)) for _ in range(4)])
    eta = np.array([8.0, 11.0, 14.0, 9.5])
    batch = linear_laminate_operators_batch(C_plus, C_minus, c_plus, normals)
    K_n_b, K_s_b = cohesive_penalty_stiffness_batch(batch.acoustic_eff, batch.normal, eta, BETA)
    ws = [0.9, 0.1, 1e-3, 0.5]
    contacts = [False, True, False, True]
    K_G = np.stack(
        [
            interface_secant_stiffness(batch.normal[b], K_n_b[b], K_s_b[b], ws[b], contacts[b])
            for b in range(4)
        ]
    )
    C_box, C_p2, J = condense_cohesive_boxel_batch(batch, eta_Gamma=eta, K_Gamma=K_G)
    for b in range(4):
        ops = _ops(C_plus, C_minus, float(c_plus[b]), normals[b])
        K_n, K_s = cohesive_penalty_stiffness(ops.acoustic_eff, ops.normal, float(eta[b]), BETA)
        assert K_n_b[b] == pytest.approx(K_n, rel=1e-12)
        assert K_s_b[b] == pytest.approx(K_s, rel=1e-12)
        ref = condense_cohesive_boxel(ops, eta_Gamma=float(eta[b]), K_Gamma=K_G[b])
        np.testing.assert_allclose(C_box[b], ref.C_box_tensor, rtol=1e-10, atol=ATOL)
        np.testing.assert_allclose(C_p2[b], ref.C_box_pattern2, rtol=1e-10, atol=ATOL)
        np.testing.assert_allclose(J[b], ref.J, rtol=1e-12)


def test_bad_inputs_raise():
    C_plus, C_minus = _iso_pair()
    ops = _ops(C_plus, C_minus, 0.4, [0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="eta_Gamma"):
        condense_cohesive_boxel(ops, eta_Gamma=0.0)
    with pytest.raises(ValueError, match="symmetric"):
        condense_cohesive_boxel(
            ops, eta_Gamma=ETA, K_Gamma=np.array([[1.0, 2.0, 0], [0, 1, 0], [0, 0, 1]])
        )
    with pytest.raises(ValueError, match="beta"):
        cohesive_penalty_stiffness(ops.acoustic_eff, ops.normal, ETA, 0.0)
    with pytest.raises(ValueError, match="kappa"):
        interface_residual_stiffness(1.0, BETA)


def test_degenerate_branches_raise_instead_of_returning_garbage():
    """Batch symmetry, indefinite J, non-SPD A_L and non-unit normals all raise."""
    rng = _rng()
    C_plus, C_minus = _random_aniso(rng), _random_aniso(rng, 0.5)
    c_plus = np.array([0.3, 0.6])
    normals = np.stack([_unit(rng.normal(size=3)) for _ in range(2)])
    batch = linear_laminate_operators_batch(C_plus, C_minus, c_plus, normals)
    K_n_b, K_s_b = cohesive_penalty_stiffness_batch(
        batch.acoustic_eff, batch.normal, [ETA, ETA], BETA
    )
    K_G = np.stack(
        [
            interface_secant_stiffness(batch.normal[b], K_n_b[b], K_s_b[b], 0.5, False)
            for b in range(2)
        ]
    )
    # (M1) an asymmetric K_Gamma in the BATCH path raises, naming the boxel
    K_bad = K_G.copy()
    K_bad[1, 0, 1] += 1e-3 * np.abs(K_bad).max()
    with pytest.raises(ValueError, match=r"symmetric.*boxel 1"):
        condense_cohesive_boxel_batch(batch, eta_Gamma=[ETA, ETA], K_Gamma=K_bad)
    # (M2) a negative-definite K_Gamma (well-conditioned J) raises, scalar and batch
    ops = _ops(C_plus, C_minus, 0.3, normals[0])
    with pytest.raises(ValueError, match="positive semi-definite"):
        condense_cohesive_boxel(ops, eta_Gamma=ETA, K_Gamma=-K_G[0])
    with pytest.raises(ValueError, match="positive semi-definite"):
        condense_cohesive_boxel_batch(batch, eta_Gamma=[ETA, ETA], K_Gamma=-K_G)
    # (M2) the SPD solve itself refuses an indefinite J even if K passes as PSD-ish
    from ticonstit.CompositeCohesive import _solve_J

    with pytest.raises(ValueError, match="positive definite"):
        _solve_J(np.diag([1.0, -1.0, 1.0]), np.ones(3))
    # (M2) an acoustic tensor with ONE negative tangential eigenvalue is rejected
    # although every projected scalar (E_n, G_s) stays positive
    n = np.array([0.0, 0.0, 1.0])
    A_bad = np.diag([5.0, -1.0, 10.0])
    assert float(n @ A_bad @ n) > 0.0 and 0.5 * (5.0 - 1.0) > 0.0
    with pytest.raises(ValueError, match="positive definite"):
        cohesive_penalty_stiffness(A_bad, n, ETA, BETA)
    with pytest.raises(ValueError, match="positive definite"):
        cohesive_penalty_stiffness_batch(A_bad[None], n[None], [ETA], BETA)
    # (m3) non-unit normals are refused by the host entry points
    with pytest.raises(ValueError, match="unit"):
        cohesive_penalty_stiffness(ops.acoustic_eff, 2.0 * ops.normal, ETA, BETA)
    with pytest.raises(ValueError, match="unit"):
        interface_secant_stiffness(0.5 * ops.normal, 1.0, 1.0, 1.0, False)


def test_snapback_margin_and_its_fence():
    lam, mu = lame_from_Ev(E_SIC, NU_SIC)
    C = isotropic_C4(lam, mu)
    ops = _ops(C, C, 0.5, [0.0, 0.0, 1.0])
    m = snapback_margin(ops.acoustic_eff, ops.normal, ETA, G_IC, SIGMA_N)
    # eta E_n / (sigma_n^2 / (2 G_c)): ~2.0 at these numbers
    assert m == pytest.approx(ETA * (lam + 2.0 * mu) * 2.0 * G_IC / SIGMA_N**2, rel=1e-14)
    assert 1.8 < m < 2.3
    # the fence is crossed at half the interface density
    assert snapback_margin(ops.acoustic_eff, ops.normal, ETA / 2.5, G_IC, SIGMA_N) < 1.0


def test_two_mode_fence_uses_the_laminate_series_moduli_and_reports_limits():
    n = np.array([0.0, 0.0, 1.0])
    C_plus = isotropic_C4(*lame_from_Ev(410_000.0, 0.17))
    C_minus = isotropic_C4(*lame_from_Ev(80_000.0, 0.22))
    c_plus = 0.35
    ops = _ops(C_plus, C_minus, c_plus, n)
    E_plus = float(n @ np.einsum("q,pqrs,s->pr", n, C_plus, n) @ n)
    E_minus = float(n @ np.einsum("q,pqrs,s->pr", n, C_minus, n) @ n)
    E_series = 1.0 / (c_plus / E_plus + (1.0 - c_plus) / E_minus)
    assert float(n @ ops.acoustic_eff @ n) == pytest.approx(E_series, rel=1e-12)

    fence = snapback_fence(
        ops.acoustic_eff,
        ops.normal,
        ETA,
        G_IC,
        SIGMA_N,
        2.0 * G_IC,
        SIGMA_N,
    )
    assert fence.margin_mode_i == pytest.approx(2.0 * ETA * E_series * G_IC / SIGMA_N**2, rel=1e-12)
    assert fence.strength_max_mode_i**2 == pytest.approx(2.0 * ETA * E_series * G_IC)
    assert fence.toughness_min_mode_i == pytest.approx(SIGMA_N**2 / (2.0 * ETA * E_series))
    assert fence.margin_mode_ii > 0.0


# ---------------------------------------------------------------------------
# Taichi twin of the per-boxel jump solve and traction split
# ---------------------------------------------------------------------------
def test_taichi_jump_and_split_match_host():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    rng = _rng()
    n_cases = 8
    cases = []
    for k in range(n_cases):
        ops = _ops(
            _random_aniso(rng), _random_aniso(rng, 0.4), 0.2 + 0.1 * k, _unit(rng.normal(size=3))
        )
        K_n, K_s = cohesive_penalty_stiffness(ops.acoustic_eff, ops.normal, ETA, BETA)
        w = float(rng.uniform(1e-4, 1.0))
        contact = k % 3 == 0
        eps = _sym(rng) * 1e-3
        t_L = np.einsum("ikl,kl->i", ops.H, eps)
        cases.append((ops, K_n, K_s, w, contact, t_L))

    n_f = ti.Vector.field(3, ti.f64, shape=n_cases)
    A_f = ti.Matrix.field(3, 3, ti.f64, shape=n_cases)
    t_f = ti.Vector.field(3, ti.f64, shape=n_cases)
    K_n_f = ti.field(ti.f64, shape=n_cases)
    K_s_f = ti.field(ti.f64, shape=n_cases)
    w_f = ti.field(ti.f64, shape=n_cases)
    contact_f = ti.field(ti.i32, shape=n_cases)
    delta_f = ti.Vector.field(3, ti.f64, shape=n_cases)
    split_f = ti.Vector.field(3, ti.f64, shape=n_cases)
    for k, (ops, K_n, K_s, w, contact, t_L) in enumerate(cases):
        n_f[k] = ops.normal
        A_f[k] = ops.acoustic_eff
        t_f[k] = t_L
        K_n_f[k] = K_n
        K_s_f[k] = K_s
        w_f[k] = w
        contact_f[k] = 1 if contact else 0

    @ti.kernel
    def run():
        for k in range(n_cases):
            delta = cohesive_boxel_jump_ti(
                n_f[k], A_f[k], ETA, K_n_f[k], K_s_f[k], w_f[k], contact_f[k], t_f[k]
            )
            delta_f[k] = delta
            t_n_pos, t_s, psi0 = interface_traction_split_ti(
                delta, n_f[k], K_n_f[k], K_s_f[k], w_f[k], contact_f[k]
            )
            split_f[k] = ti.Vector([t_n_pos, t_s, psi0])

    run()
    d_np = delta_f.to_numpy()
    s_np = split_f.to_numpy()
    for k, (ops, K_n, K_s, w, contact, t_L) in enumerate(cases):
        delta_ref = cohesive_boxel_jump(
            ops.normal, ops.acoustic_eff, ETA, K_n, K_s, w, contact, t_L
        )
        np.testing.assert_allclose(
            d_np[k], delta_ref, rtol=1e-10, atol=1e-14 * np.abs(delta_ref).max()
        )
        split_ref = interface_traction_split(delta_ref, ops.normal, K_n, K_s, w, contact)
        np.testing.assert_allclose(s_np[k], split_ref, rtol=1e-9, atol=1e-12 * max(split_ref))
        # the host response route agrees too
        K = interface_secant_stiffness(ops.normal, K_n, K_s, w, contact)
        _sig, delta_route, _t = cohesive_boxel_response(
            ops, eta_Gamma=ETA, K_Gamma=K, strain=_strain_for_traction(ops, t_L)
        )
        np.testing.assert_allclose(delta_route, delta_ref, rtol=1e-9)
    gc.collect()
    ti.reset()


def _strain_for_traction(ops, t_L):
    """Any symmetric strain whose perfect-bond traction is ``t_L`` (least squares)."""
    VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    eps6 = np.linalg.lstsq(ops.H_pattern2, t_L, rcond=None)[0]
    eps = np.zeros((3, 3))
    for b, (i, j) in enumerate(VOIGT):
        eps[i, j] = eps6[b]
        eps[j, i] = eps6[b]
    return eps


# ---------------------------------------------------------------------------
# Mixed-mode helpers
# ---------------------------------------------------------------------------
def test_pure_mode_limits_and_neutral_triple_inertness():
    sigma_s, G_IIc, eta_bk = 450.0, 0.06, 1.8
    assert mixed_mode_strength(0.0, SIGMA_N, sigma_s) == pytest.approx(SIGMA_N, rel=1e-14)
    assert mixed_mode_strength(1.0, SIGMA_N, sigma_s) == pytest.approx(sigma_s, rel=1e-14)
    assert mixed_mode_fracture_energy(0.0, G_IC, G_IIc, eta_bk) == pytest.approx(G_IC, rel=1e-14)
    assert mixed_mode_fracture_energy(1.0, G_IC, G_IIc, eta_bk) == pytest.approx(G_IIc, rel=1e-14)
    # BK is Cohesive.py's formula verbatim
    B = 0.37
    assert mixed_mode_fracture_energy(B, G_IC, G_IIc, eta_bk) == G_IC + (G_IIc - G_IC) * B**eta_bk
    # neutral triple: every blend is a constant
    for B in np.linspace(0.0, 1.0, 11):
        assert mixed_mode_strength(B, SIGMA_N, SIGMA_N) == pytest.approx(SIGMA_N, rel=1e-14)
        assert mixed_mode_fracture_energy(B, G_IC, G_IC, eta_bk) == G_IC
        assert effective_penalty_stiffness(B, 5.0, 5.0) == pytest.approx(5.0, rel=1e-14)
    # quadratic criterion: |t| = f_t(B) <=> (t_n/sigma_n)^2 + (t_s/sigma_s)^2 = 1
    ft = mixed_mode_strength(B, SIGMA_N, sigma_s)
    t_n, t_s = ft * math.sqrt(1.0 - B), ft * math.sqrt(B)
    assert (t_n / SIGMA_N) ** 2 + (t_s / sigma_s) ** 2 == pytest.approx(1.0, rel=1e-14)


def test_mode_mix_split_is_continuous_at_zero_normal_traction():
    t_s = 12.0
    assert mode_mix_from_split(0.0, t_s) == pytest.approx(1.0, rel=1e-14)
    assert mode_mix_from_split(1e-6, t_s) == pytest.approx(1.0, rel=1e-12)
    assert mode_mix_from_split(t_s, 0.0) == 0.0
    assert mode_mix_from_split(0.0, 0.0) == 0.0
    assert mode_mix_from_split(3.0, 4.0) == pytest.approx(16.0 / 25.0, rel=1e-14)
    # monotone in the shear share
    vals = [mode_mix_from_split(1.0, s) for s in np.linspace(0.0, 5.0, 20)]
    assert np.all(np.diff(vals) >= 0.0)


def test_a1_and_nucleation_drive_are_consistent():
    K_n, K_s = 4.6e8, 1.9e8
    for B in (0.0, 0.25, 1.0):
        f_t = mixed_mode_strength(B, SIGMA_N, 400.0)
        G_c = mixed_mode_fracture_energy(B, G_IC, 0.04, 1.3)
        K_eff = effective_penalty_stiffness(B, K_n, K_s)
        a1 = cohesive_a1(K_eff, G_c, f_t)
        H_th = nucleation_drive(ETA, K_eff, f_t)
        # a1 * H_th == 2 eta G_c  <=>  the PF residual vanishes at |t| = f_t
        assert a1 * H_th == pytest.approx(2.0 * ETA * G_c, rel=1e-13)
    assert cohesive_a1(K_n, G_IC, SIGMA_N) == pytest.approx(
        4.0 * K_n * G_IC / SIGMA_N**2, rel=1e-14
    )
    assert effective_penalty_stiffness(1.0, K_n, K_s) == pytest.approx(K_s, rel=1e-14)
    # gc_scale: the local coefficient a0 = gc_scale * Gc alpha'/(c_alpha ell) has NO ell
    for ell in (0.065, 0.0325, 0.13):
        rho = gc_scale(ETA, ell, math.pi, 0.03, G_IC)
        assert rho * G_IC / (math.pi * ell) == pytest.approx(ETA * 0.03, rel=1e-13)


# ---------------------------------------------------------------------------
# Irreversible mode-mix history
# ---------------------------------------------------------------------------
def test_history_tracks_live_ratio_before_initiation_then_locks_to_the_laws_B():
    H_th = 1.0
    B, H_env = update_mode_mix_history(0.0, 0.0, 0.7, 0.4, H_th)
    assert (B, H_env) == (0.7, 0.0)  # tracks, not initiated
    B, H_env = update_mode_mix_history(B, H_env, 0.2, 0.9, H_th)
    assert (B, H_env) == (0.2, 0.0)  # may decrease before initiation
    B, H_env = update_mode_mix_history(B, H_env, 0.35, 1.0, H_th)
    assert (B, H_env) == (0.35, 1.0)  # initiation: B_hist == B_live (the law's B)


def test_history_is_monotone_on_the_envelope_and_frozen_below_it():
    B, H_env = 0.35, 1.0
    # loading further with a more mode-II ratio: ratchets up
    B, H_env = update_mode_mix_history(B, H_env, 0.6, 1.5, 0.0)
    assert (B, H_env) == (0.6, 1.5)
    # loading further with a more mode-I ratio: does NOT decrease
    B, H_env = update_mode_mix_history(B, H_env, 0.1, 2.0, 0.0)
    assert (B, H_env) == (0.6, 2.0)
    # cyclic unload/reload below the envelope with any mix: frozen
    for B_live, H_live in ((0.0, 0.5), (1.0, 1.9), (0.9, 0.0), (0.4, 2.0)):
        B2, H2 = update_mode_mix_history(B, H_env, B_live, H_live, 0.0)
        assert (B2, H2) == (0.6, 2.0)


def test_trial_to_trial_history_is_monotone_within_a_step():
    seq = [(0.1, 1.2), (0.5, 1.4), (0.9, 1.6), (0.3, 1.8)]
    B_committed, H_committed = 0.2, 1.0
    ours, from_committed = [], []
    B_trial, H_trial = B_committed, H_committed
    for B_live, H_live in seq:
        B_trial, H_trial = update_mode_mix_history(B_trial, H_trial, B_live, H_live, 0.0)
        ours.append(B_trial)
        B_fc, _ = update_mode_mix_history(B_committed, H_committed, B_live, H_live, 0.0)
        from_committed.append(B_fc)
    # recomputing from the committed pair would chase the iterate down within the step
    assert from_committed == [0.2, 0.5, 0.9, 0.3]
    # trial -> trial accumulation updates every stagger and never falls
    assert ours == [0.2, 0.5, 0.9, 0.9]
    assert (B_trial, H_trial) == (0.9, 1.8)
    # the initiation flag cannot flip off within a step
    B_t, H_t = update_mode_mix_history(0.0, 0.0, 0.4, 2.0, 1.0)
    B_t, H_t = update_mode_mix_history(B_t, H_t, 0.1, 0.5, 1.0)
    assert H_t == 2.0 and B_t == 0.4


def test_host_twin_matches_the_scalar_rule_on_random_states():
    rng = _rng()
    n = 500
    B_hist = rng.uniform(0.0, 1.0, n)
    H_env = np.where(rng.uniform(size=n) < 0.5, 0.0, rng.uniform(0.0, 2.0, n))
    B_live = rng.uniform(0.0, 1.0, n)
    H_live = rng.uniform(0.0, 3.0, n)
    H_th = rng.uniform(0.1, 2.0, n)
    # include exact ties on the envelope
    H_live[:20] = H_env[:20]
    B_host, H_host = update_mode_mix_history_host(B_hist, H_env, B_live, H_live, H_th)
    for i in range(n):
        b, h = update_mode_mix_history(
            float(B_hist[i]), float(H_env[i]), float(B_live[i]), float(H_live[i]), float(H_th[i])
        )
        assert (B_host[i], H_host[i]) == (b, h)


def test_history_rule_is_identical_in_taichi_scope():
    """Field-loaded (runtime) values inside a parallel loop, host twin as reference."""
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    rng = _rng()
    n = 256
    B_hist = rng.uniform(0.0, 1.0, n)
    H_env = np.where(rng.uniform(size=n) < 0.5, 0.0, rng.uniform(0.0, 2.0, n))
    B_live = rng.uniform(0.0, 1.0, n)
    H_live = rng.uniform(0.0, 3.0, n)
    H_th = rng.uniform(0.1, 2.0, n)
    H_live[:16] = H_env[:16]  # ties -> frozen branch
    fields = {}
    for name, arr in (
        ("B_hist", B_hist),
        ("H_env", H_env),
        ("B_live", B_live),
        ("H_live", H_live),
        ("H_th", H_th),
    ):
        fields[name] = ti.field(ti.f64, shape=n)
        fields[name].from_numpy(arr)
    out = ti.Vector.field(2, ti.f64, shape=n)

    @ti.kernel
    def run():
        for i in range(n):
            b, h = update_mode_mix_history(
                fields["B_hist"][i],
                fields["H_env"][i],
                fields["B_live"][i],
                fields["H_live"][i],
                fields["H_th"][i],
            )
            out[i] = ti.Vector([b, h])

    run()
    B_ref, H_ref = update_mode_mix_history_host(B_hist, H_env, B_live, H_live, H_th)
    got = out.to_numpy()
    np.testing.assert_array_equal(got[:, 0], B_ref)
    np.testing.assert_array_equal(got[:, 1], H_ref)
    gc.collect()
    ti.reset()


def test_contact_decision_is_symmetric_and_matches_host():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    C_plus, C_minus = _iso_pair()
    n = np.array([0.0, 0.0, 1.0])
    ops = _ops(C_plus, C_minus, 0.4, n)
    K_n, K_s = cohesive_penalty_stiffness(ops.acoustic_eff, ops.normal, ETA, BETA)
    cases = []
    for sign in (+1.0, -1.0, +1.0):  # open -> contact -> reopen
        eps = sign * 1e-3 * np.outer(n, n) + 0.3e-3 * (
            np.outer(n, [1.0, 0, 0]) + np.outer([1.0, 0, 0], n)
        )
        t_L = np.einsum("ikl,kl->i", ops.H, eps)
        cases.append((sign, t_L))
    n_f = ti.Vector.field(3, ti.f64, shape=())
    A_f = ti.Matrix.field(3, 3, ti.f64, shape=())
    t_f = ti.Vector.field(3, ti.f64, shape=3)
    c_f = ti.field(ti.i32, shape=3)
    d_f = ti.Vector.field(3, ti.f64, shape=3)
    n_f[None] = ops.normal
    A_f[None] = ops.acoustic_eff
    for k, (_s, t_L) in enumerate(cases):
        t_f[k] = t_L

    w_f = ti.field(ti.f64, shape=())
    w_f[None] = 0.3

    @ti.kernel
    def run():
        for k in range(3):
            c, d = decide_contact_and_jump_ti(
                n_f[None], A_f[None], ETA, K_n, K_s, w_f[None], t_f[k]
            )
            c_f[k] = c
            d_f[k] = d

    run()
    for k, (sign, t_L) in enumerate(cases):
        c_ref, d_ref = decide_contact_and_jump(
            ops.normal, ops.acoustic_eff, ETA, K_n, K_s, 0.3, t_L
        )
        assert int(c_f[k]) == c_ref == (1 if sign < 0 else 0)
        np.testing.assert_allclose(d_f.to_numpy()[k], d_ref, rtol=1e-10)
    # release is symmetric: the third case reopens even though the second was in contact
    assert list(c_f.to_numpy()) == [0, 1, 0]
    gc.collect()
    ti.reset()


def test_energy_mixity_differs_from_traction_mixity_when_K_n_is_not_K_s():
    """BK is defined on the energy ratio, not the traction or displacement ratio."""
    K_n, K_s = 4.8e8, 1.9e8
    d_n, d_s = 1e-6, 1e-6
    psi_n, psi_s = 0.5 * K_n * d_n**2, 0.5 * K_s * d_s**2
    B_e = mode_mix_energy_from_split(psi_n, psi_s)
    B_t = mode_mix_from_split(K_n * d_n, K_s * d_s)
    B_d = d_s**2 / (d_n**2 + d_s**2)  # Cohesive.py's displacement proxy
    assert B_e == pytest.approx(psi_s / (psi_n + psi_s), rel=1e-14)
    assert B_t < B_e < B_d
    assert mode_mix_energy_from_split(0.0, 0.0) == 0.0
    # they coincide at K_n == K_s
    assert mode_mix_energy_from_split(0.5 * K_n * d_n**2, 0.5 * K_n * d_s**2) == pytest.approx(
        mode_mix_from_split(K_n * d_n, K_n * d_s), rel=1e-14
    )


# ---------------------------------------------------------------------------
# One-dimensional mode-I closed form
# ---------------------------------------------------------------------------
def _curve(beta, kappa=1e-4, E_n=None):
    lam, mu = lame_from_Ev(E_SIC, NU_SIC)
    E_n = (lam + 2.0 * mu) if E_n is None else E_n
    K_n = beta * ETA * E_n
    kappa_G = interface_residual_stiffness(kappa, beta)
    phi = 1.0 - np.geomspace(1e-9, 1.0 - 1e-9, 200_001)[::-1]
    phi = np.clip(phi, 1e-12, 1.0 - 1e-12)
    delta, t = mode_i_traction_separation(
        phi, K_n=K_n, G_c=G_IC, sigma_n=SIGMA_N, kappa_Gamma=kappa_G
    )
    order = np.argsort(delta)
    delta, t = delta[order], t[order]
    # prepend the elastic rise from the origin
    delta = np.concatenate([[0.0], delta])
    t = np.concatenate([[0.0], t])
    work = float(np.trapezoid(t, delta))
    return delta, t, work


def test_mode_i_closed_form_reproduces_the_bilinear_envelope():
    delta, t, work = _curve(BETA)
    # peak traction is sigma_n (to O(kappa_Gamma)), reached at delta_0 = sigma_n/K_n
    assert t.max() == pytest.approx(SIGMA_N, rel=1e-5)
    lam, mu = lame_from_Ev(E_SIC, NU_SIC)
    assert delta[np.argmax(t)] == pytest.approx(SIGMA_N / (BETA * ETA * (lam + 2.0 * mu)), rel=1e-3)
    # final opening is the bilinear law's 2 G_c / sigma_n
    assert delta.max() == pytest.approx(2.0 * G_IC / SIGMA_N, rel=1e-4)
    # traction has decayed to (almost) nothing there and the curve softens monotonically
    assert t[-1] < 1e-2 * SIGMA_N
    assert np.all(np.diff(t[np.argmax(t) :]) <= 1e-9 * SIGMA_N)
    # dissipation == G_Ic (the parked residual is ~2e-4 of it)
    assert work == pytest.approx(G_IC, rel=1e-3)


def test_mode_i_closed_form_is_beta_insensitive():
    _d1, t1, w1 = _curve(BETA)
    _d2, t2, w2 = _curve(2.0 * BETA)
    assert abs(t2.max() - t1.max()) / t1.max() < 5e-3
    assert abs(w2 - w1) / w1 < 5e-3
    # and it is E_n / eta agnostic in the same sense (only K_n = beta eta E_n enters)
    _d3, t3, w3 = _curve(BETA, E_n=0.5 * (E_SIC))
    assert abs(t3.max() - t1.max()) / t1.max() < 5e-3
    assert abs(w3 - w1) / w1 < 5e-3


def _parked_fraction_from_curve(beta, kappa_Gamma):
    """Elastic energy still stored at the END of the closed-form curve, over G_c.

    Measured from the curve's tail (``½ K_n w(phi) delta(phi)^2`` at
    ``phi -> 1``), NOT from the closed-form formula, so the kappa vs
    kappa/beta choice is discriminated by the response, not by arithmetic.
    """
    lam, mu = lame_from_Ev(E_SIC, NU_SIC)
    K_n = beta * ETA * (lam + 2.0 * mu)
    phi = np.array([1.0 - 1e-9])
    delta, t = mode_i_traction_separation(
        phi, K_n=K_n, G_c=G_IC, sigma_n=SIGMA_N, kappa_Gamma=kappa_Gamma
    )
    # t = K_n w delta  ->  stored energy = ½ t delta
    return float(0.5 * t[0] * delta[0] / G_IC)


def test_residual_parked_energy_is_beta_independent_by_the_kappa_over_beta_rule():
    """kappa_Gamma = kappa/beta (not kappa) makes the parked residual energy beta-independent."""
    kappa = 1e-4
    with_rule = [
        _parked_fraction_from_curve(b, interface_residual_stiffness(kappa, b))
        for b in (50.0, 100.0, 400.0)
    ]
    without_rule = [_parked_fraction_from_curve(b, kappa) for b in (50.0, 100.0, 400.0)]
    # with kappa/beta: constant across beta (to the O(kappa_Gamma) tail effects
    # of the closed form) and small
    assert with_rule[0] == pytest.approx(with_rule[1], rel=1e-4)
    assert with_rule[1] == pytest.approx(with_rule[2], rel=1e-4)
    lam, mu = lame_from_Ev(E_SIC, NU_SIC)
    assert with_rule[1] == pytest.approx(
        2.0 * kappa * ETA * (lam + 2.0 * mu) * G_IC / SIGMA_N**2, rel=1e-4
    )
    assert with_rule[1] < 1e-3
    # with a bare kappa the parked fraction GROWS with beta (~kappa a1/2 = 2% at beta=100)
    assert without_rule[2] > 2.0 * without_rule[0]
    assert without_rule[1] > 1e-2


# ---------------------------------------------------------------------------
# Device twins of the plane operators
# ---------------------------------------------------------------------------
@pytest.fixture
def _ti_f64():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()


def _random_spd_c4(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(6, 6))
    return voigt_pattern1_to_tensor4(A @ A.T + 6.0 * np.eye(6))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_device_acoustic_and_penalty_match_the_host(_ti_f64, seed):
    C4 = _random_spd_c4(seed)
    rng = np.random.default_rng(seed + 10)
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    eta, beta = 2.5, 100.0
    law = ElasticAnisotropic(params={"C_voigt": tensor4_to_voigt_pattern1(C4), "rho": 1.0})
    A_out = ti.Matrix.field(3, 3, ti.f64, shape=())
    K_out = ti.Vector.field(2, ti.f64, shape=())

    @ti.kernel
    def run(nx: ti.f64, ny: ti.f64, nz: ti.f64):
        nv = ti.Vector([nx, ny, nz])
        A = acoustic_tensor_from_apply_C_ti(law.apply_C, nv)
        K_n, K_s = cohesive_penalty_stiffness_ti(A, nv, eta, beta)
        A_out[None] = A
        K_out[None] = ti.Vector([K_n, K_s])

    run(float(n[0]), float(n[1]), float(n[2]))
    ops = pure_voxel_operators(C4, n)
    K_n, K_s = cohesive_penalty_stiffness(ops.acoustic_eff, ops.normal, eta, beta)
    np.testing.assert_allclose(A_out[None].to_numpy(), ops.acoustic_eff, rtol=1e-13, atol=0)
    got = K_out[None].to_numpy()
    assert got[0] == pytest.approx(K_n, rel=1e-13) and got[1] == pytest.approx(K_s, rel=1e-13)


def test_isotropic_apply_C_gives_lambda_plus_two_mu_along_the_normal(_ti_f64):
    E, nu = 7.0e4, 0.3
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    C4 = isotropic_C4_from_Ev(E, nu)
    law = ElasticAnisotropic(params={"C_voigt": tensor4_to_voigt_pattern1(C4), "rho": 1.0})
    out = ti.Matrix.field(3, 3, ti.f64, shape=())

    @ti.kernel
    def run():
        out[None] = acoustic_tensor_from_apply_C_ti(law.apply_C, ti.Vector([0.0, 1.0, 0.0]))

    run()
    A = out[None].to_numpy()
    assert A[1, 1] == pytest.approx(lam + 2 * mu, rel=1e-13)
    assert A[0, 0] == pytest.approx(mu, rel=1e-13) and A[2, 2] == pytest.approx(mu, rel=1e-13)


# ---------------------------------------------------------------------------
# ``latched_cohesive_a1``: ``live`` (default) and ``monotone`` modes
# ---------------------------------------------------------------------------
def _live_rule(a1_prev, a1_locked, a1_candidate):
    """The ``live`` rule in host arithmetic: running max only once the plane is locked."""
    out = a1_candidate
    if a1_locked != 0:
        out = max(a1_prev, a1_candidate)
    return out


# Rise, fall, exact tie, zero, and the magnitude range of a1 = 4 K_eff Gc/f_t^2.
_A1_VALUES = (0.0, 1e-12, 0.5, 1.0, 3.0, 5.0, 1.0e3, 1701.0, 1.0e6)
_A1_CASES = tuple(
    (prev, locked, cand)
    for prev, cand in itertools.product(_A1_VALUES, _A1_VALUES)
    for locked in (0, 1)
)


def test_latch_mode_codes_and_names_are_stable():
    """The codes are part of the kernel ABI: 0 must remain the default."""
    assert A1_LATCH_LIVE == 0
    assert A1_LATCH_MONOTONE == 1
    assert A1_LATCH_MODES == {"live": A1_LATCH_LIVE, "monotone": A1_LATCH_MONOTONE}
    assert a1_latch_mode_code("live") == A1_LATCH_LIVE
    assert a1_latch_mode_code("monotone") == A1_LATCH_MONOTONE
    assert a1_latch_mode_code(A1_LATCH_MONOTONE) == A1_LATCH_MONOTONE


@pytest.mark.parametrize("bad", ["Live", "monotonic", 2, True, None])
def test_unknown_latch_mode_names_fail_closed(bad):
    with pytest.raises(ValueError):
        a1_latch_mode_code(bad)


def test_live_latch_is_the_locked_running_max_and_the_default():
    for prev, locked, cand in _A1_CASES:
        expected = _live_rule(prev, locked, cand)
        assert latched_cohesive_a1(prev, locked, cand, A1_LATCH_LIVE) == expected
        assert latched_cohesive_a1(prev, locked, cand) == expected


def test_monotone_latch_is_the_running_max_whether_locked_or_not():
    for prev, locked, cand in _A1_CASES:
        assert latched_cohesive_a1(prev, locked, cand, A1_LATCH_MONOTONE) == max(prev, cand)


def test_latch_modes_differ_only_on_a_falling_unlocked_candidate():
    differing = {
        (prev, locked, cand)
        for prev, locked, cand in _A1_CASES
        if latched_cohesive_a1(prev, locked, cand, A1_LATCH_LIVE)
        != latched_cohesive_a1(prev, locked, cand, A1_LATCH_MONOTONE)
    }
    assert differing == {
        (prev, locked, cand) for prev, locked, cand in _A1_CASES if locked == 0 and cand < prev
    }
    assert differing


def test_latch_device_twin_matches_the_host_for_both_modes(_ti_f64):
    """The mode reaches the kernel as a compile-time int; omitting it selects ``live``."""
    n = len(_A1_CASES)
    prev = ti.field(ti.f64, shape=n)
    cand = ti.field(ti.f64, shape=n)
    locked = ti.field(ti.i32, shape=n)
    out = ti.field(ti.f64, shape=n)
    for i, (p, lk, c) in enumerate(_A1_CASES):
        prev[i], locked[i], cand[i] = p, lk, c

    @ti.kernel
    def evaluate(mode: ti.template()):
        for i in range(n):
            out[i] = latched_cohesive_a1(prev[i], locked[i], cand[i], mode)

    @ti.kernel
    def evaluate_default():
        for i in range(n):
            out[i] = latched_cohesive_a1(prev[i], locked[i], cand[i])

    evaluate_default()
    device_default = out.to_numpy().copy()
    for mode in (A1_LATCH_LIVE, A1_LATCH_MONOTONE):
        evaluate(mode)
        device = out.to_numpy()
        for i, (p, lk, c) in enumerate(_A1_CASES):
            assert device[i] == latched_cohesive_a1(p, lk, c, mode)
        if mode == A1_LATCH_LIVE:
            assert (device_default == device).all()
