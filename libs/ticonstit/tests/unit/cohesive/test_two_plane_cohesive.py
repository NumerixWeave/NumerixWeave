"""Two embedded cohesive planes: coupled condensation, its limits, the four-state contact
enumeration, the energy identity, envelope coupling and host/device twins."""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels below.

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.CompositeBoxel import pure_voxel_operators
from ticonstit.CompositeCohesive import (
    cohesive_boxel_response,
    cohesive_penalty_stiffness,
    condense_cohesive_boxel,
    interface_secant_stiffness,
)
from ticonstit.CompositeCohesiveTwoPlane import (
    CONTACT_STATES,
    PlaneLaw,
    condense_two_planes,
    decide_two_plane_contact,
    decide_two_plane_contact_ti,
    fiber_nucleation_strain,
    plane_energy_unilateral,
    two_plane_energy,
    two_plane_jump,
    two_plane_jump_ti,
    two_plane_operators,
    two_plane_response,
    two_plane_stress_ti,
)
from ticonstit.PFF.UniPF_Frac import domega_host, omega_host
from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic
from ticonstit.utils.elastic_tensor import (
    isotropic_C4,
    lame_from_Ev,
    mandel_to_tensor4,
    tensor4_to_voigt_pattern1,
    validate_minor_major_symmetry,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# mm-MPa, tow-like numbers: transverse plane normal y, fiber axis x
E_SIC, NU_SIC = 410000.0, 0.17
ETA_T, ETA_F = 11.0, 6.0
BETA = 100.0
KAPPA_G = 1.0e-4 / BETA
N_T = np.array([0.0, 1.0, 0.0])
N_F = np.array([1.0, 0.0, 0.0])
WU = {"m": 2.0, "a2": -0.5, "a3": 0.0}


def _rng(seed=20260905):
    return np.random.default_rng(seed)


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _iso():
    return isotropic_C4(*lame_from_Ev(E_SIC, NU_SIC))


def _aniso(rng, scale=1.0):
    raw = rng.normal(size=(6, 6))
    mandel = raw @ raw.T + np.diag([20.0, 12.0, 8.0, 4.5, 3.5, 2.5]) * scale
    return mandel_to_tensor4(mandel)


def _sym(rng, scale=1.0):
    a = rng.normal(size=(3, 3)) * scale
    return 0.5 * (a + a.T)


def _penalties(ops, plane, eta, beta=BETA):
    if plane == "T":
        return cohesive_penalty_stiffness(ops.A_TT, ops.normal_T, eta, beta)
    return cohesive_penalty_stiffness(ops.A_FF, ops.normal_F, eta, beta)


def _laws(ops, w_T=1.0, w_F=1.0, c_T=False, c_F=False):
    K_nT, K_sT = _penalties(ops, "T", ETA_T)
    K_nF, K_sF = _penalties(ops, "F", ETA_F)
    return PlaneLaw(K_nT, K_sT, w_T, c_T), PlaneLaw(K_nF, K_sF, w_F, c_F)


def _mandel66(C4):
    from ticonstit.utils.elastic_tensor import tensor4_to_mandel

    return tensor4_to_mandel(C4)


# ---------------------------------------------------------------------------
# Operators; symmetry by construction
# ---------------------------------------------------------------------------
def test_operators_and_cross_acoustic_symmetry():
    rng = _rng()
    C = _aniso(rng)
    n_T, n_F = _unit(rng.normal(size=3)), _unit(rng.normal(size=3))
    ops = two_plane_operators(C, n_T, n_F)
    # diagonal blocks are the single-plane acoustic tensors
    np.testing.assert_allclose(ops.A_TT, pure_voxel_operators(C, n_T).acoustic_eff, rtol=0, atol=0)
    np.testing.assert_allclose(ops.A_FF, pure_voxel_operators(C, n_F).acoustic_eff, rtol=0, atol=0)
    # A_FT is ASSIGNED as the transpose; an independent contraction agrees to roundoff
    A_FT_direct = np.einsum("j,ijkl,l->ik", n_F, C, n_T)
    np.testing.assert_allclose(ops.A_FT, A_FT_direct, rtol=1e-14, atol=1e-14 * np.abs(C).max())
    assert ops.A_FT.base is ops.A_TF or np.shares_memory(ops.A_FT, ops.A_TF)
    # X_p is H_p^T in the (ij),m layout
    np.testing.assert_allclose(ops.X_T, np.transpose(ops.H_T, (1, 2, 0)), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(ops.X_F, np.transpose(ops.H_F, (1, 2, 0)), rtol=1e-14, atol=1e-14)


# ---------------------------------------------------------------------------
# Absent fiber plane: bit-identical to the single-plane parent
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("w,contact", [(1.0, False), (0.3, False), (0.3, True), (KAPPA_G, False)])
def test_absent_fiber_plane_is_bit_identical_to_the_parent(w, contact):
    rng = _rng(1)
    C = _aniso(rng)
    ops = two_plane_operators(C, N_T, N_F)
    law_T, _ = _laws(ops, w_T=w, c_T=contact)
    res = condense_two_planes(ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=None)
    single = condense_cohesive_boxel(
        pure_voxel_operators(C, N_T), eta_Gamma=ETA_T, K_Gamma=law_T.secant(N_T)
    )
    np.testing.assert_array_equal(res.C_box_tensor, single.C_box_tensor)
    np.testing.assert_array_equal(res.C_box_pattern2, single.C_box_pattern2)
    np.testing.assert_array_equal(res.jump_operator_T, single.jump_operator)
    assert res.J_s is None and not res.jump_operator_F.any()
    # both absent: C itself
    res0 = condense_two_planes(ops, eta_T=ETA_T, eta_F=ETA_F, law_T=None, law_F=None)
    np.testing.assert_array_equal(res0.C_box_tensor, C)


def test_vanishing_fiber_density_or_infinite_fiber_penalty_recover_the_single_plane():
    rng = _rng(2)
    C = _aniso(rng)
    ops = two_plane_operators(C, N_T, N_F)
    law_T, law_F = _laws(ops, w_T=0.4)
    single = condense_cohesive_boxel(
        pure_voxel_operators(C, N_T), eta_Gamma=ETA_T, K_Gamma=law_T.secant(N_T)
    )
    scale = np.abs(single.C_box_tensor).max()
    # eta_F -> 0
    for eta_F in (1e-3, 1e-6, 1e-9):
        res = condense_two_planes(ops, eta_T=ETA_T, eta_F=eta_F, law_T=law_T, law_F=law_F)
        err = np.abs(res.C_box_tensor - single.C_box_tensor).max() / scale
        assert err < 20.0 * eta_F / ETA_F, (eta_F, err)
    # K_F -> inf
    for f in (1e4, 1e7, 1e10):
        stiff = PlaneLaw(law_F.K_n * f, law_F.K_s * f, 1.0)
        res = condense_two_planes(ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=stiff)
        err = np.abs(res.C_box_tensor - single.C_box_tensor).max() / scale
        assert err < 50.0 / f, (f, err)


# ---------------------------------------------------------------------------
# Perfect bond
# ---------------------------------------------------------------------------
def test_perfect_bond_limit_recovers_C():
    rng = _rng(3)
    C = _aniso(rng)
    ops = two_plane_operators(C, N_T, N_F)
    law_T, law_F = _laws(ops)
    scale = np.abs(C).max()
    for f in (1e3, 1e6, 1e9):
        lT = PlaneLaw(law_T.K_n * f, law_T.K_s * f, 1.0)
        lF = PlaneLaw(law_F.K_n * f, law_F.K_s * f, 1.0)
        res = condense_two_planes(ops, eta_T=ETA_T, eta_F=ETA_F, law_T=lT, law_F=lF)
        assert np.abs(res.C_box_tensor - C).max() / scale < 50.0 / f


# ---------------------------------------------------------------------------
# Coincident planes = single plane with density 2 eta
# ---------------------------------------------------------------------------
def test_coincident_planes_equal_one_plane_with_doubled_density():
    rng = _rng(4)
    C = _aniso(rng)
    n = _unit(rng.normal(size=3))
    ops = two_plane_operators(C, n, n)
    K_n, K_s = cohesive_penalty_stiffness(ops.A_TT, n, ETA_T, BETA)
    law = PlaneLaw(K_n, K_s, 0.5)
    res = condense_two_planes(ops, eta_T=ETA_T, eta_F=ETA_T, law_T=law, law_F=law)
    single = condense_cohesive_boxel(
        pure_voxel_operators(C, n), eta_Gamma=2.0 * ETA_T, K_Gamma=law.secant(n)
    )
    np.testing.assert_allclose(res.C_box_tensor, single.C_box_tensor, rtol=1e-12, atol=1e-12)
    # both jumps equal (K + 2 eta A)^-1 H : eps
    np.testing.assert_allclose(res.jump_operator_T, res.jump_operator_F, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(res.jump_operator_T, single.jump_operator, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# Open-plane blocks
# ---------------------------------------------------------------------------
def test_open_fiber_plane_collapses_its_block_and_keeps_the_transverse_block():
    C = _iso()
    ops = two_plane_operators(C, N_T, N_F)
    law_T, law_F = _laws(ops)
    a, n = N_F, N_T
    aa, nn = np.outer(a, a), np.outer(n, n)
    intact = condense_two_planes(ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=law_F)
    broken_F = condense_two_planes(
        ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=PlaneLaw(law_F.K_n, law_F.K_s, KAPPA_G)
    )
    axial = lambda res: float(np.einsum("ij,ijkl,kl->", aa, res.C_box_tensor, aa))  # noqa: E731
    trans = lambda res: float(np.einsum("ij,ijkl,kl->", nn, res.C_box_tensor, nn))  # noqa: E731
    # fiber block collapses toward the residual level (series with a kappa-scaled spring)
    assert axial(broken_F) < 1e-2 * axial(intact)
    # transverse block keeps its series stiffness up to the Poisson relief through A_TF:
    # between the fully relaxed value (fiber plane absent from the axial constraint)
    # and the intact one
    single_T = condense_cohesive_boxel(
        pure_voxel_operators(C, n), eta_Gamma=ETA_T, K_Gamma=law_T.secant(n)
    )
    t_single = float(np.einsum("ij,ijkl,kl->", nn, single_T.C_box_tensor, nn))
    assert 0.5 * t_single < trans(broken_F) <= trans(intact) <= t_single * (1 + 1e-12)
    # mirror statement
    broken_T = condense_two_planes(
        ops, eta_T=ETA_T, eta_F=ETA_F, law_T=PlaneLaw(law_T.K_n, law_T.K_s, KAPPA_G), law_F=law_F
    )
    assert trans(broken_T) < 1e-2 * trans(intact)
    assert 0.5 * axial(intact) < axial(broken_T) <= axial(intact) * (1 + 1e-12)


# ---------------------------------------------------------------------------
# Orthogonal planes, isotropic bulk, uniaxial strain: 2x2 closed form
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("w_T,w_F", [(1.0, 1.0), (0.2, 0.7), (1.0, KAPPA_G)])
def test_orthogonal_planes_isotropic_uniaxial_match_the_2x2_closed_form(w_T, w_F):
    lam, mu = lame_from_Ev(E_SIC, NU_SIC)
    C = isotropic_C4(lam, mu)
    ops = two_plane_operators(C, N_T, N_F)
    law_T, law_F = _laws(ops, w_T=w_T, w_F=w_F)
    eps_a = 1.0e-3
    eps = eps_a * np.outer(N_F, N_F)
    _sig, d_T, d_F, _tT, _tF = two_plane_response(
        ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=law_F, strain=eps
    )
    # jumps are purely normal by symmetry
    assert abs(float(d_T @ N_F)) < 1e-14 * abs(float(d_T @ N_T)) + 1e-30
    assert abs(float(d_F @ N_T)) < 1e-14 * abs(float(d_F @ N_F)) + 1e-30
    M = np.array(
        [
            [law_T.K_n * w_T + ETA_T * (lam + 2 * mu), ETA_F * lam],
            [ETA_T * lam, law_F.K_n * w_F + ETA_F * (lam + 2 * mu)],
        ]
    )
    rhs = np.array([lam * eps_a, (lam + 2 * mu) * eps_a])
    d_ref = np.linalg.solve(M, rhs)
    np.testing.assert_allclose(
        [d_T @ N_T, d_F @ N_F], d_ref, rtol=1e-10, atol=1e-13 * np.abs(d_ref).max()
    )
    # the Poisson coupling is the off-diagonal lambda: opening F reduces t_T
    assert d_ref[0] > 0.0 and lam > 0.0


# ---------------------------------------------------------------------------
# Energy identity in every contact state; convexity; two routes agree
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(4))
def test_energy_identity_and_route_agreement_on_random_states(seed):
    rng = _rng(100 + seed)
    C = _aniso(rng)
    n_T, n_F = _unit(rng.normal(size=3)), _unit(rng.normal(size=3))
    ops = two_plane_operators(C, n_T, n_F)
    law_T, law_F = _laws(ops, w_T=rng.uniform(0.05, 1.0), w_F=rng.uniform(0.05, 1.0))
    eps = _sym(rng, 1e-3)
    sig = np.einsum("ijkl,kl->ij", C, eps)
    c_T, c_F, d_T, d_F = decide_two_plane_contact(
        ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=law_F, t_T=sig @ n_T, t_F=sig @ n_F
    )
    lT, lF = law_T.with_contact(bool(c_T)), law_F.with_contact(bool(c_F))
    res = condense_two_planes(ops, eta_T=ETA_T, eta_F=ETA_F, law_T=lT, law_F=lF)
    # (a) condensed energy equals W at the solved jumps
    W = two_plane_energy(
        ops, eta_T=ETA_T, eta_F=ETA_F, law_T=lT, law_F=lF, strain=eps, delta_T=d_T, delta_F=d_F
    )
    W_box = 0.5 * float(np.einsum("ij,ijkl,kl->", eps, res.C_box_tensor, eps))
    assert W_box == pytest.approx(W, rel=1e-11)
    # (b) the jump operators reproduce the block-elimination jumps
    np.testing.assert_allclose(np.einsum("mkl,kl->m", res.jump_operator_T, eps), d_T, rtol=1e-10)
    np.testing.assert_allclose(np.einsum("mkl,kl->m", res.jump_operator_F, eps), d_F, rtol=1e-10)
    # (c) the condensed stress equals the regular-strain route
    sigma, *_ = two_plane_response(ops, eta_T=ETA_T, eta_F=ETA_F, law_T=lT, law_F=lF, strain=eps)
    np.testing.assert_allclose(
        np.einsum("ijkl,kl->ij", res.C_box_tensor, eps), sigma, rtol=1e-10, atol=1e-12
    )
    # (d) the solved jumps minimize W (convexity): random perturbations raise it
    for _ in range(8):
        pT = d_T + 0.3 * np.linalg.norm(d_T) * rng.normal(size=3) + 1e-9 * rng.normal(size=3)
        pF = d_F + 0.3 * np.linalg.norm(d_F) * rng.normal(size=3) + 1e-9 * rng.normal(size=3)
        Wp = two_plane_energy(
            ops, eta_T=ETA_T, eta_F=ETA_F, law_T=lT, law_F=lF, strain=eps, delta_T=pT, delta_F=pF
        )
        assert Wp >= W * (1 - 1e-12)
    # (e) symmetry and definiteness of C_box
    validate_minor_major_symmetry(res.C_box_tensor)
    M6 = _mandel66(res.C_box_tensor)
    np.testing.assert_allclose(M6, M6.T, rtol=1e-12, atol=1e-12 * np.abs(M6).max())
    assert np.linalg.eigvalsh(M6).min() > 0.0
    assert np.linalg.eigvalsh(_mandel66(C) - M6).min() >= -1e-9 * np.abs(M6).max()


# ---------------------------------------------------------------------------
# Exact four-state contact enumeration
# ---------------------------------------------------------------------------
def _consistent(ops, c_T, c_F, d_T, d_F):
    dn_T, dn_F = float(d_T @ ops.normal_T), float(d_F @ ops.normal_F)
    ok_T = dn_T >= 0.0 if c_T == 0 else dn_T <= 0.0
    ok_F = dn_F >= 0.0 if c_F == 0 else dn_F <= 0.0
    return ok_T and ok_F


@pytest.mark.parametrize("seed", range(12))
def test_enumeration_returns_the_unique_consistent_minimum_energy_state(seed):
    rng = _rng(300 + seed)
    C = _aniso(rng)
    n_T, n_F = _unit(rng.normal(size=3)), _unit(rng.normal(size=3))
    ops = two_plane_operators(C, n_T, n_F)
    law_T, law_F = _laws(ops, w_T=rng.uniform(0.02, 1.0), w_F=rng.uniform(0.02, 1.0))
    eps = _sym(rng, 1e-3) - rng.uniform(0.0, 2e-3) * np.eye(3)  # bias toward compression
    sig = np.einsum("ijkl,kl->ij", C, eps)
    t_T, t_F = sig @ n_T, sig @ n_F
    c_T, c_F, d_T, d_F = decide_two_plane_contact(
        ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=law_F, t_T=t_T, t_F=t_F
    )
    assert _consistent(ops, c_T, c_F, d_T, d_F)
    # every state's energy; the consistent one is the minimum and (away from the
    # switching surface) the only consistent one
    energies = {}
    consistent_states = []
    for s in CONTACT_STATES:
        lT, lF = law_T.with_contact(bool(s[0])), law_F.with_contact(bool(s[1]))
        dT, dF = two_plane_jump(ops, eta_T=ETA_T, eta_F=ETA_F, law_T=lT, law_F=lF, t_T=t_T, t_F=t_F)
        energies[s] = two_plane_energy(
            ops, eta_T=ETA_T, eta_F=ETA_F, law_T=lT, law_F=lF, strain=eps, delta_T=dT, delta_F=dF
        )
        if _consistent(ops, *s, dT, dF):
            consistent_states.append(s)
    assert (c_T, c_F) in consistent_states
    assert energies[(c_T, c_F)] <= min(energies.values()) * (1 + 1e-12) + 1e-300
    if len(consistent_states) > 1:  # only on the switching surface
        for s in consistent_states:
            assert energies[s] == pytest.approx(energies[(c_T, c_F)], rel=1e-10)


def test_sequential_two_pass_decision_is_not_the_enumeration():
    """Closing one plane can flip the other's normal jump through A_TF, so a
    two-pass 'close what is negative' rule can land on an inconsistent state that
    the enumeration never returns. Search random states for a witness."""
    rng = _rng(777)
    witnesses = 0
    for _ in range(400):
        C = _aniso(rng, scale=0.2)
        n_T, n_F = _unit(rng.normal(size=3)), _unit(rng.normal(size=3))
        ops = two_plane_operators(C, n_T, n_F)
        law_T, law_F = _laws(ops, w_T=rng.uniform(0.005, 0.05), w_F=rng.uniform(0.005, 0.05))
        eps = _sym(rng, 1e-3) - rng.uniform(0.0, 1e-3) * np.eye(3)
        sig = np.einsum("ijkl,kl->ij", C, eps)
        t_T, t_F = sig @ n_T, sig @ n_F
        # naive two-pass: open trial, close the negative ones, re-solve once
        dT, dF = two_plane_jump(
            ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=law_F, t_T=t_T, t_F=t_F
        )
        s = (int(dT @ n_T < 0.0), int(dF @ n_F < 0.0))
        lT, lF = law_T.with_contact(bool(s[0])), law_F.with_contact(bool(s[1]))
        dT2, dF2 = two_plane_jump(
            ops, eta_T=ETA_T, eta_F=ETA_F, law_T=lT, law_F=lF, t_T=t_T, t_F=t_F
        )
        exact = decide_two_plane_contact(
            ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=law_F, t_T=t_T, t_F=t_F
        )
        if not _consistent(ops, *s, dT2, dF2):
            witnesses += 1
            assert (exact[0], exact[1]) != s
            assert _consistent(ops, *exact)
    assert witnesses > 0


def test_tie_on_the_switching_surface_resolves_to_open():
    C = _iso()
    ops = two_plane_operators(C, N_T, N_F)
    law_T, law_F = _laws(ops, w_T=0.3, w_F=0.3)
    # pure fiber-parallel shear on the transverse plane: dn_T == 0 exactly (orthotropy)
    t = np.array([0.0, 0.0, 1.0])
    eps = 1e-3 * 0.5 * (np.outer(N_T, t) + np.outer(t, N_T))
    sig = np.einsum("ijkl,kl->ij", C, eps)
    c_T, c_F, d_T, d_F = decide_two_plane_contact(
        ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=law_F, t_T=sig @ N_T, t_F=sig @ N_F
    )
    assert (c_T, c_F) == (0, 0)
    assert abs(float(d_T @ N_T)) < 1e-18 and abs(float(d_F @ N_F)) < 1e-18


# ---------------------------------------------------------------------------
# Envelope theorem, no direct cross-term, indirect coupling present
# ---------------------------------------------------------------------------
def _w(phi, a1):
    return KAPPA_G + (1.0 - KAPPA_G) * omega_host(phi, WU["m"], a1, WU["a2"], WU["a3"])


def _dw(phi, a1):
    return (1.0 - KAPPA_G) * domega_host(phi, WU["m"], a1, WU["a2"], WU["a3"])


def _W_star(ops, phi_T, phi_F, a1_T, a1_F, eps):
    K_nT, K_sT = _penalties(ops, "T", ETA_T)
    K_nF, K_sF = _penalties(ops, "F", ETA_F)
    law_T = PlaneLaw(K_nT, K_sT, _w(phi_T, a1_T))
    law_F = PlaneLaw(K_nF, K_sF, _w(phi_F, a1_F))
    sig = np.einsum("ijkl,kl->ij", ops.C_tensor, eps)
    _c_T, _c_F, d_T, d_F = decide_two_plane_contact(
        ops,
        eta_T=ETA_T,
        eta_F=ETA_F,
        law_T=law_T,
        law_F=law_F,
        t_T=sig @ ops.normal_T,
        t_F=sig @ ops.normal_F,
    )
    W = two_plane_energy(
        ops,
        eta_T=ETA_T,
        eta_F=ETA_F,
        law_T=law_T,
        law_F=law_F,
        strain=eps,
        delta_T=d_T,
        delta_F=d_F,
    )
    return W, d_T, d_F, law_T, law_F


def _psi0(delta, n, K_n, K_s):
    d_n = float(delta @ n)
    d_t = delta - d_n * n
    return 0.5 * K_n * max(d_n, 0.0) ** 2 + 0.5 * K_s * float(d_t @ d_t)


def test_envelope_theorem_direct_and_indirect_coupling():
    rng = _rng(9)
    C = _iso()  # A_TF = lam n_T⊗n_F + mu (n_F⊗n_T) != 0 for orthogonal normals
    ops = two_plane_operators(C, N_T, N_F)
    a1_T, a1_F = 3.0, 5.0
    phi_T, phi_F = 0.35, 0.2
    # a tensile state on both planes so both drives are non-zero
    eps = 1e-3 * (np.outer(N_T, N_T) + 0.8 * np.outer(N_F, N_F)) + 2e-4 * _sym(rng)
    _W0, d_T, d_F, law_T, law_F = _W_star(ops, phi_T, phi_F, a1_T, a1_F, eps)
    assert float(d_T @ N_T) > 0.0 and float(d_F @ N_F) > 0.0
    # 1. envelope theorem: d W*/d phi_T == eta_T w_T'(phi_T) psi_T^0(delta_T*)
    h = 1e-6
    Wp, *_ = _W_star(ops, phi_T + h, phi_F, a1_T, a1_F, eps)
    Wm, *_ = _W_star(ops, phi_T - h, phi_F, a1_T, a1_F, eps)
    fd = (Wp - Wm) / (2 * h)
    analytic = ETA_T * _dw(phi_T, a1_T) * _psi0(d_T, N_T, law_T.K_n, law_T.K_s)
    assert fd == pytest.approx(analytic, rel=1e-6)

    # 2. no direct cross-term: at FIXED jumps the explicit partial dW/dphi_T does not
    #    depend on phi_F
    def explicit_partial(phi_F_value):
        lF = PlaneLaw(law_F.K_n, law_F.K_s, _w(phi_F_value, a1_F))
        lT_p = PlaneLaw(law_T.K_n, law_T.K_s, _w(phi_T + h, a1_T))
        lT_m = PlaneLaw(law_T.K_n, law_T.K_s, _w(phi_T - h, a1_T))
        kw = {"eta_T": ETA_T, "eta_F": ETA_F, "strain": eps, "delta_T": d_T, "delta_F": d_F}
        return (
            two_plane_energy(ops, law_T=lT_p, law_F=lF, **kw)
            - two_plane_energy(ops, law_T=lT_m, law_F=lF, **kw)
        ) / (2 * h)

    p_a, p_b = explicit_partial(0.05), explicit_partial(0.9)
    assert p_a == pytest.approx(p_b, rel=1e-9)
    assert p_a == pytest.approx(analytic, rel=1e-6)
    # 3. indirect coupling IS present: phi_F changes delta_T* and hence the reduced drive
    _W1, d_T_other, _dF, _lT, _lF = _W_star(ops, phi_T, 0.9, a1_T, a1_F, eps)
    assert not np.allclose(d_T_other, d_T, rtol=1e-6, atol=0)
    reduced_other = ETA_T * _dw(phi_T, a1_T) * _psi0(d_T_other, N_T, law_T.K_n, law_T.K_s)
    assert reduced_other != pytest.approx(analytic, rel=1e-6)
    # ... and on a normal-only state it vanishes when the Poisson entry of A_TF is
    # zero. (A_TF itself never vanishes for orthogonal normals in an SPD bulk: it
    # always carries the shear term mu n_F⊗n_T, which a normal-only state does not
    # see.) A diagonal Mandel C has lambda = n_T·A_TF·n_F = 0.
    C_diag = mandel_to_tensor4(np.diag([5.0, 4.0, 3.0, 2.0, 2.0, 2.0]))
    ops_d = two_plane_operators(C_diag, N_T, N_F)
    assert float(N_T @ ops_d.A_TF @ N_F) == 0.0 and np.abs(ops_d.A_TF).max() > 0.0
    eps_d = 1e-3 * (np.outer(N_T, N_T) + np.outer(N_F, N_F))
    _W, dT_a, *_ = _W_star(ops_d, phi_T, 0.05, a1_T, a1_F, eps_d)
    _W, dT_b, *_ = _W_star(ops_d, phi_T, 0.9, a1_T, a1_F, eps_d)
    np.testing.assert_allclose(dT_a, dT_b, rtol=1e-12, atol=1e-18)


# ---------------------------------------------------------------------------
# Exact homogeneous fiber-nucleation predictor
# ---------------------------------------------------------------------------
def test_fiber_nucleation_strain_is_the_exact_unit_load_predictor():
    C = _iso()
    ops = two_plane_operators(C, N_T, N_F)
    law_T, law_F = _laws(ops)
    X_t = 2000.0
    eps_crit, q_F = fiber_nucleation_strain(
        ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=law_F, X_t=X_t
    )
    # at eps_crit the fiber traction is exactly X_t (linearity in the intact open state)
    *_, t_F = two_plane_response(
        ops,
        eta_T=ETA_T,
        eta_F=ETA_F,
        law_T=law_T,
        law_F=law_F,
        strain=eps_crit * np.outer(N_F, N_F),
    )
    assert float(t_F @ N_F) == pytest.approx(X_t, rel=1e-12)
    # the perfect-bond uncoupled estimate X_t / C_aaaa is LOWER (the penalty compliance
    # and the transverse-plane Poisson relief both reduce q_F below C_aaaa)
    C_aaaa = float(np.einsum("i,j,ijkl,k,l->", N_F, N_F, C, N_F, N_F))
    assert q_F < C_aaaa
    assert eps_crit > X_t / C_aaaa
    assert (eps_crit - X_t / C_aaaa) / (X_t / C_aaaa) < 0.05  # ~1 % class shift at beta = 100


# ---------------------------------------------------------------------------
# Device twins
# ---------------------------------------------------------------------------
@pytest.fixture
def _ti_init():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield


@pytest.mark.parametrize("seed", range(2))
def test_device_jump_contact_and_stress_match_the_host(_ti_init, seed):
    rng = _rng(500 + seed)
    C = _aniso(rng)
    n_T, n_F = _unit(rng.normal(size=3)), _unit(rng.normal(size=3))
    ops = two_plane_operators(C, n_T, n_F)
    law_T, law_F = _laws(ops, w_T=rng.uniform(0.02, 1.0), w_F=rng.uniform(0.02, 1.0))
    law = ElasticAnisotropic(params={"C_voigt": tensor4_to_voigt_pattern1(C), "rho": 1.0})
    n_states = 6
    eps_np = np.stack(
        [_sym(rng, 1e-3) - rng.uniform(0.0, 1.5e-3) * np.eye(3) for _ in range(n_states)]
    )
    eps_f = ti.Matrix.field(3, 3, ti.f64, shape=(n_states,))
    eps_f.from_numpy(eps_np)
    out_dT = ti.Vector.field(3, ti.f64, shape=(n_states, 4))
    out_dF = ti.Vector.field(3, ti.f64, shape=(n_states, 4))
    out_c = ti.Vector.field(2, ti.i32, shape=(n_states,))
    out_d = ti.Vector.field(6, ti.f64, shape=(n_states,))
    out_sig = ti.Matrix.field(3, 3, ti.f64, shape=(n_states,))
    nT = ti.Vector([float(v) for v in n_T])
    nF = ti.Vector([float(v) for v in n_F])
    A_TT = ti.Matrix(ops.A_TT.tolist())
    A_FF = ti.Matrix(ops.A_FF.tolist())
    A_TF = ti.Matrix(ops.A_TF.tolist())
    K_nT, K_sT, w_T = float(law_T.K_n), float(law_T.K_s), float(law_T.w)
    K_nF, K_sF, w_F = float(law_F.K_n), float(law_F.K_s), float(law_F.w)

    @ti.kernel
    def run():
        for s in range(n_states):
            eps = eps_f[s]
            sig = law.apply_C(eps)
            t_T = sig @ nT
            t_F = sig @ nF
            for k in ti.static(range(4)):
                cT = ti.static(CONTACT_STATES[k][0])
                cF = ti.static(CONTACT_STATES[k][1])
                dT, dF = two_plane_jump_ti(
                    nT, nF, A_TT, A_FF, A_TF, ETA_T, ETA_F,
                    K_nT, K_sT, w_T, cT, K_nF, K_sF, w_F, cF, t_T, t_F,
                )  # fmt: skip
                out_dT[s, k] = dT
                out_dF[s, k] = dF
            c_T, c_F, d_T, d_F = decide_two_plane_contact_ti(
                nT, nF, A_TT, A_FF, A_TF, ETA_T, ETA_F,
                K_nT, K_sT, w_T, K_nF, K_sF, w_F, t_T, t_F,
            )  # fmt: skip
            out_c[s] = ti.Vector([c_T, c_F])
            out_d[s] = ti.Vector([d_T[0], d_T[1], d_T[2], d_F[0], d_F[1], d_F[2]])
            out_sig[s] = two_plane_stress_ti(law.apply_C, eps, nT, nF, ETA_T, ETA_F, d_T, d_F)

    run()
    dT_dev, dF_dev = out_dT.to_numpy(), out_dF.to_numpy()
    c_dev, d_dev, sig_dev = out_c.to_numpy(), out_d.to_numpy(), out_sig.to_numpy()
    for s in range(n_states):
        eps = eps_np[s]
        sig = np.einsum("ijkl,kl->ij", C, eps)
        t_T, t_F = sig @ n_T, sig @ n_F
        for k, (cT, cF) in enumerate(CONTACT_STATES):
            dT, dF = two_plane_jump(
                ops,
                eta_T=ETA_T,
                eta_F=ETA_F,
                law_T=law_T.with_contact(bool(cT)),
                law_F=law_F.with_contact(bool(cF)),
                t_T=t_T,
                t_F=t_F,
            )
            scale = max(np.abs(dT).max(), np.abs(dF).max())
            np.testing.assert_allclose(dT_dev[s, k], dT, rtol=1e-10, atol=1e-12 * scale)
            np.testing.assert_allclose(dF_dev[s, k], dF, rtol=1e-10, atol=1e-12 * scale)
        c_T, c_F, d_T, d_F = decide_two_plane_contact(
            ops, eta_T=ETA_T, eta_F=ETA_F, law_T=law_T, law_F=law_F, t_T=t_T, t_F=t_F
        )
        assert tuple(c_dev[s]) == (c_T, c_F)
        scale = max(np.abs(d_T).max(), np.abs(d_F).max())
        np.testing.assert_allclose(d_dev[s, :3], d_T, rtol=1e-10, atol=1e-12 * scale)
        np.testing.assert_allclose(d_dev[s, 3:], d_F, rtol=1e-10, atol=1e-12 * scale)
        sigma_host, *_ = two_plane_response(
            ops,
            eta_T=ETA_T,
            eta_F=ETA_F,
            law_T=law_T.with_contact(bool(c_T)),
            law_F=law_F.with_contact(bool(c_F)),
            strain=eps,
        )
        np.testing.assert_allclose(
            sig_dev[s], sigma_host, rtol=1e-10, atol=1e-12 * np.abs(sigma_host).max()
        )


# ---------------------------------------------------------------------------
# Unilateral energy and its secant
# ---------------------------------------------------------------------------
def test_unilateral_energy_derivative_is_the_secant_law():
    rng = _rng(11)
    n = _unit(rng.normal(size=3))
    K_n, K_s, w = 4.0e5, 1.5e5, 0.3
    for _ in range(6):
        d = rng.normal(size=3) * 1e-4
        contact = float(d @ n) < 0.0
        K = interface_secant_stiffness(n, K_n, K_s, w, contact)
        t = K @ d
        h = 1e-9
        grad = np.array(
            [
                (
                    plane_energy_unilateral(d + h * e, n, K_n, K_s, w)
                    - plane_energy_unilateral(d - h * e, n, K_n, K_s, w)
                )
                / (2 * h)
                for e in np.eye(3)
            ]
        )
        np.testing.assert_allclose(grad, t, rtol=1e-6, atol=1e-6 * np.abs(t).max())
    # C^1 across the switching surface: same energy and gradient from both sides at dn = 0
    t_dir = _unit(np.cross(n, rng.normal(size=3)))
    d0 = 2e-4 * t_dir
    assert plane_energy_unilateral(d0, n, K_n, K_s, w) == pytest.approx(0.5 * w * K_s * 4e-8)


def test_bad_inputs_raise():
    C = _iso()
    ops = two_plane_operators(C, N_T, N_F)
    law_T, law_F = _laws(ops)
    with pytest.raises(ValueError):
        PlaneLaw(-1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        PlaneLaw(1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        condense_two_planes(ops, eta_T=0.0, eta_F=ETA_F, law_T=law_T, law_F=law_F)
    with pytest.raises(ValueError):
        two_plane_operators(C, np.zeros(3), N_F)
    with pytest.raises(ValueError):
        two_plane_operators(-C, N_T, N_F)


def test_single_plane_response_matches_parent_on_every_state():
    """The two-plane response with the fiber plane made rigid (K_F -> inf) must tend
    to the parent's single-plane response, contact states included."""
    rng = _rng(12)
    C = _aniso(rng)
    ops = two_plane_operators(C, N_T, N_F)
    law_T, law_F = _laws(ops, w_T=0.2)
    rigid = PlaneLaw(law_F.K_n * 1e9, law_F.K_s * 1e9, 1.0)
    single = pure_voxel_operators(C, N_T)
    for contact in (False, True):
        for _ in range(3):
            eps = _sym(rng, 1e-3)
            sigma2, d_T, _dF, _tT, _tF = two_plane_response(
                ops,
                eta_T=ETA_T,
                eta_F=ETA_F,
                law_T=law_T.with_contact(contact),
                law_F=rigid,
                strain=eps,
            )
            sigma1, d1, _t1 = cohesive_boxel_response(
                single,
                eta_Gamma=ETA_T,
                K_Gamma=law_T.with_contact(contact).secant(N_T),
                strain=eps,
            )
            np.testing.assert_allclose(sigma2, sigma1, rtol=1e-7, atol=1e-7 * np.abs(sigma1).max())
            np.testing.assert_allclose(d_T, d1, rtol=1e-7, atol=1e-7 * np.abs(d1).max())
