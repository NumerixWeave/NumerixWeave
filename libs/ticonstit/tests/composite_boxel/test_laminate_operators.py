"""Laminate operators: traction localization ``H``, the laminate acoustic tensor, and the pure-voxel limit.

``H`` is ``n·C_eff`` (traction continuity); it is checked against the explicit
constituent route — recover the two-phase strain state and evaluate ``n·σ±``.
``pure_voxel_operators`` is the ``c⁺ → 1`` record that feeds the same cohesive
condensation helpers.
"""

from __future__ import annotations

import numpy as np
import pytest

from ticonstit.CompositeBoxel import (
    linear_composite_boxel,
    linear_laminate_operators,
    linear_laminate_operators_batch,
    pure_voxel_operators,
    pure_voxel_operators_batch,
    recover_linear_pair_fields,
)
from ticonstit.CompositeCohesive import (
    cohesive_penalty_stiffness,
    condense_cohesive_boxel,
    interface_residual_stiffness,
    interface_secant_stiffness,
)
from ticonstit.utils.elastic_tensor import (
    isotropic_C4,
    isotropic_C4_from_Ev,
    lame_from_Ev,
    mandel_to_tensor4,
    validate_spd_mandel,
)

from ._helpers import (
    ATOL,
    RTOL,
    backus_isotropic_normal_z,
    isotropic_pair,
    random_aniso_c4,
    random_sym33,
    unit,
)

VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _sym_ds(n: np.ndarray) -> np.ndarray:
    """``D_n[k, l, m] = ½ (δ_km n_l + n_k δ_lm)``."""
    eye = np.eye(3)
    return 0.5 * (np.einsum("km,l->klm", eye, n) + np.einsum("k,lm->klm", n, eye))


@pytest.mark.parametrize("c_plus", [0.2, 0.83])
def test_H_matches_explicit_constituent_traction_and_continuity(rng, c_plus):
    C_plus = random_aniso_c4(rng, scale=1.0)
    C_minus = random_aniso_c4(rng, scale=0.4)
    n = unit(rng.normal(size=3))
    eps = random_sym33(rng)

    ops = linear_laminate_operators(C_plus, C_minus, c_plus, n)
    fields = recover_linear_pair_fields(C_plus, C_minus, c_plus, n, eps)
    t_plus = fields.stress_plus @ n
    t_minus = fields.stress_minus @ n
    t_H = np.einsum("ikl,kl->i", ops.H, eps)

    scale = float(np.abs(t_plus).max())
    np.testing.assert_allclose(t_plus, t_minus, rtol=RTOL, atol=ATOL * scale)
    np.testing.assert_allclose(t_H, t_plus, rtol=RTOL, atol=ATOL * scale)
    np.testing.assert_allclose(t_H, t_minus, rtol=RTOL, atol=ATOL * scale)
    # and it is the normal projection of the average stress
    np.testing.assert_allclose(t_H, fields.stress_bar @ n, rtol=RTOL, atol=ATOL * scale)


def test_H_pattern2_is_the_tensor_shear_voigt_form(rng):
    C_plus, C_minus = isotropic_pair()
    n = unit([0.3, -0.4, 0.85])
    ops = linear_laminate_operators(C_plus, C_minus, 0.37, n)
    eps = random_sym33(rng)
    eps6 = np.array([eps[i, j] for i, j in VOIGT])
    np.testing.assert_allclose(
        ops.H_pattern2 @ eps6, np.einsum("ikl,kl->i", ops.H, eps), rtol=RTOL, atol=ATOL
    )
    assert ops.H_pattern2.shape == (3, 6)


def test_isotropic_layers_normal_z_closed_form(rng):
    lam_p, mu_p = lame_from_Ev(210.0, 0.30)
    lam_m, mu_m = lame_from_Ev(70.0, 0.22)
    c_plus = 0.35
    ops = linear_laminate_operators(
        isotropic_C4(lam_p, mu_p), isotropic_C4(lam_m, mu_m), c_plus, [0.0, 0.0, 1.0]
    )
    C_ref = backus_isotropic_normal_z(lam_p, mu_p, lam_m, mu_m, c_plus)
    n = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(ops.H, np.einsum("j,ijkl->ikl", n, C_ref), rtol=RTOL, atol=ATOL)
    # traction under a generic strain: (C13 (e_xx + e_yy) + C33 e_zz, 2 C44 e_xz, 2 C44 e_yz)
    eps = random_sym33(rng)
    t = np.einsum("ikl,kl->i", ops.H, eps)
    c13, c33, c44 = C_ref[0, 0, 2, 2], C_ref[2, 2, 2, 2], C_ref[0, 2, 0, 2]
    expected = np.array(
        [
            2.0 * c44 * eps[0, 2],
            2.0 * c44 * eps[1, 2],
            c13 * (eps[0, 0] + eps[1, 1]) + c33 * eps[2, 2],
        ]
    )
    np.testing.assert_allclose(t, expected, rtol=RTOL, atol=ATOL)


def test_acoustic_eff_equals_H_contracted_with_D_n(rng):
    C_plus = random_aniso_c4(rng, scale=1.0)
    C_minus = random_aniso_c4(rng, scale=0.6)
    n = unit(rng.normal(size=3))
    ops = linear_laminate_operators(C_plus, C_minus, 0.61, n)
    A_from_H = np.einsum("ikl,klm->im", ops.H, _sym_ds(n))
    A_direct = np.einsum("j,ijkl,l->ik", n, ops.C_eff_tensor, n)
    np.testing.assert_allclose(A_from_H, A_direct, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(ops.acoustic_eff, A_direct, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(ops.acoustic_eff, ops.acoustic_eff.T, rtol=RTOL, atol=ATOL)
    assert np.all(np.linalg.eigvalsh(ops.acoustic_eff) > 0.0)


def test_wrap_is_byte_stable_on_the_shipped_result():
    C_plus, C_minus = isotropic_pair()
    n = unit([1.0, 2.0, -1.0])
    base = linear_composite_boxel(C_plus, C_minus, 0.44, n)
    ops = linear_laminate_operators(C_plus, C_minus, 0.44, n)
    np.testing.assert_array_equal(ops.C_eff_tensor, base.C_eff_tensor)
    np.testing.assert_array_equal(ops.C_eff_pattern2, base.C_eff_pattern2)
    np.testing.assert_array_equal(ops.K_lam, base.K_lam)
    np.testing.assert_allclose(ops.normal, n, rtol=RTOL, atol=ATOL)


def test_exact_limit_is_the_surviving_constituent():
    C_plus, C_minus = isotropic_pair()
    n = unit([0.0, 1.0, 0.0])
    ops = linear_laminate_operators(C_plus, C_minus, 1.0, n)
    np.testing.assert_allclose(ops.H, np.einsum("j,ijkl->ikl", n, C_plus), rtol=RTOL, atol=ATOL)
    ops = linear_laminate_operators(C_plus, C_minus, 0.0, n)
    np.testing.assert_allclose(ops.H, np.einsum("j,ijkl->ikl", n, C_minus), rtol=RTOL, atol=ATOL)


def test_batch_matches_scalar_loop(rng):
    C_plus = random_aniso_c4(rng, scale=1.0)
    C_minus = random_aniso_c4(rng, scale=0.3)
    c_plus = np.array([0.0, 0.15, 0.5, 0.9, 1.0])
    normals = np.stack([rng.normal(size=3) * 3.0 for _ in range(5)])  # un-normalized on purpose
    batch = linear_laminate_operators_batch(C_plus, C_minus, c_plus, normals, chunk_size=2)
    for b, (c, n) in enumerate(zip(c_plus, normals, strict=True)):
        ref = linear_laminate_operators(C_plus, C_minus, float(c), n)
        np.testing.assert_allclose(batch.C_eff_tensor[b], ref.C_eff_tensor, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(batch.H[b], ref.H, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(batch.H_pattern2[b], ref.H_pattern2, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(batch.acoustic_eff[b], ref.acoustic_eff, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(batch.normal[b], ref.normal, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(batch.K_lam[b], ref.K_lam, rtol=RTOL, atol=ATOL)


def test_batch_empty_is_well_formed():
    C_plus, C_minus = isotropic_pair()
    batch = linear_laminate_operators_batch(C_plus, C_minus, np.empty(0), np.empty((0, 3)))
    assert batch.H.shape == (0, 3, 3, 3)
    assert batch.H_pattern2.shape == (0, 3, 6)
    assert batch.acoustic_eff.shape == (0, 3, 3)


# ---------------------------------------------------------------------------
# Pure voxel (c⁺ → 1) with an embedded crack plane
# ---------------------------------------------------------------------------

I3 = np.eye(3)


def transversely_isotropic_C4(
    a: np.ndarray, *, E_L: float, E_T: float, nu_LT: float, nu_TT: float, G_LT: float
) -> np.ndarray:
    """SPD transversely isotropic stiffness with fiber axis ``a`` (engineering constants)."""
    a = np.asarray(a, dtype=np.float64)
    a = a / np.linalg.norm(a)
    G_TT = E_T / (2.0 * (1.0 + nu_TT))
    S = np.zeros((6, 6))
    S[0, 0] = 1.0 / E_L
    S[1, 1] = S[2, 2] = 1.0 / E_T
    S[0, 1] = S[0, 2] = S[1, 0] = S[2, 0] = -nu_LT / E_L
    S[1, 2] = S[2, 1] = -nu_TT / E_T
    S[3, 3] = 1.0 / G_LT  # xy (L-T)
    S[4, 4] = 1.0 / G_LT  # xz (L-T)
    S[5, 5] = 1.0 / G_TT  # yz (T-T)
    # Voigt compliance -> Mandel compliance: shear rows/cols scale by 2 (gamma = 2 eps)
    scale = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
    S_mandel = S * np.outer(scale, scale) * 2.0
    S_mandel[:3, :3] = S[:3, :3]
    C_mat = mandel_to_tensor4(np.linalg.inv(S_mandel))
    # rotation taking e_x -> a (Rodrigues); frame axes are (a, e2, e3)
    e_x = np.array([1.0, 0.0, 0.0])
    v = np.cross(e_x, a)
    s = np.linalg.norm(v)
    c = float(e_x @ a)
    if s < 1e-14:
        R = I3 if c > 0 else np.diag([-1.0, -1.0, 1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = I3 + vx + vx @ vx * ((1.0 - c) / s**2)
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, C_mat)


YARN = {"E_L": 230e3, "E_T": 15e3, "nu_LT": 0.2, "nu_TT": 0.4, "G_LT": 15e3}  # MPa, carbon-like
ETA = 1.0 / 0.02  # one crack plane per 20 um voxel along n (1/mm)
BETA = 100.0


@pytest.fixture
def yarn_warp_x() -> np.ndarray:
    """Fibers along x; transverse crack-plane normal along y."""
    C = transversely_isotropic_C4(np.array([1.0, 0.0, 0.0]), **YARN)
    validate_spd_mandel(C)
    return C


def _degraded(ops, *, w, contact):
    K_n, K_s = cohesive_penalty_stiffness(ops.acoustic_eff, ops.normal, ETA, BETA)
    K = interface_secant_stiffness(ops.normal, K_n, K_s, w, contact)
    return condense_cohesive_boxel(ops, eta_Gamma=ETA, K_Gamma=K)


def test_pure_voxel_is_bit_identical_to_the_exact_limit_laminate(yarn_warp_x):
    other = isotropic_C4_from_Ev(70e3, 0.3)
    n = np.array([0.3, 0.9, 0.2])
    pure = pure_voxel_operators(yarn_warp_x, n)
    lam = linear_laminate_operators(yarn_warp_x, other, 1.0, n)
    for member in ("C_eff_tensor", "C_eff_pattern2", "H", "H_pattern2", "acoustic_eff", "K_lam"):
        assert np.array_equal(getattr(pure, member), getattr(lam, member)), member
    assert np.array_equal(pure.normal, lam.normal)


def test_perfect_bond_default_is_the_exact_anisotropic_stiffness(yarn_warp_x):
    ops = pure_voxel_operators(yarn_warp_x, [0.0, 1.0, 0.0])
    res = condense_cohesive_boxel(ops, eta_Gamma=ETA)
    assert np.array_equal(res.C_box_tensor, yarn_warp_x)


def test_open_crack_kills_the_transverse_traction_block_and_keeps_the_fiber_modulus(yarn_warp_x):
    n = np.array([0.0, 1.0, 0.0])
    ops = pure_voxel_operators(yarn_warp_x, n)
    w = interface_residual_stiffness(1e-4, BETA)  # g(phi=1) ~ kappa_Gamma
    C_box = _degraded(ops, w=w, contact=False).C_box_tensor
    # crack-normal traction stiffness collapses to the residual level, shear too (no friction)
    A_box = np.einsum("q,pqrs,s->pr", n, C_box, n)
    A_L = ops.acoustic_eff
    assert A_box[1, 1] / A_L[1, 1] < 5e-3
    assert A_box[0, 0] / A_L[0, 0] < 5e-3
    # a crack plane containing the fiber axis cannot relieve an in-plane fiber strain:
    # the axial stress keeps the plane-stress (n-free) reduction, not zero
    a = np.array([1.0, 0.0, 0.0])
    eps_a = np.outer(a, a)
    sig_L = np.einsum("ijkl,kl->ij", yarn_warp_x, eps_a)
    sig_box = np.einsum("ijkl,kl->ij", C_box, eps_a)
    assert sig_box[0, 0] > 0.9 * sig_L[0, 0] * (
        1.0 - YARN["nu_LT"] ** 2 * YARN["E_T"] / YARN["E_L"]
    )
    np.testing.assert_allclose(C_box, np.transpose(C_box, (2, 3, 0, 1)), rtol=0, atol=1e-6)
    validate_spd_mandel(C_box)


def test_contact_keeps_the_normal_stiffness_and_only_softens_shear(yarn_warp_x):
    n = np.array([0.0, 1.0, 0.0])
    ops = pure_voxel_operators(yarn_warp_x, n)
    open_ = _degraded(ops, w=1e-6, contact=False)
    closed = _degraded(ops, w=1e-6, contact=True)
    A_open = np.einsum("q,pqrs,s->pr", n, open_.C_box_tensor, n)
    A_closed = np.einsum("q,pqrs,s->pr", n, closed.C_box_tensor, n)
    A_L = ops.acoustic_eff
    # normal-normal: contact ~ penalty-series value (beta/(1+beta) of bulk), open ~ 0
    assert A_closed[1, 1] / A_L[1, 1] > BETA / (1.0 + BETA) * 0.999
    assert A_open[1, 1] / A_L[1, 1] < 1e-3
    np.testing.assert_allclose(A_closed[0, 0], A_open[0, 0], rtol=1e-9)


def test_crack_plane_orientation_selects_the_degraded_direction(yarn_warp_x):
    by_y = _degraded(pure_voxel_operators(yarn_warp_x, [0.0, 1.0, 0.0]), w=1e-6, contact=False)
    by_z = _degraded(pure_voxel_operators(yarn_warp_x, [0.0, 0.0, 1.0]), w=1e-6, contact=False)
    C_y, C_z = by_y.C_box_tensor, by_z.C_box_tensor
    assert C_y[1, 1, 1, 1] / yarn_warp_x[1, 1, 1, 1] < 1e-3
    assert C_y[2, 2, 2, 2] / yarn_warp_x[2, 2, 2, 2] > 0.5
    assert C_z[2, 2, 2, 2] / yarn_warp_x[2, 2, 2, 2] < 1e-3
    assert C_z[1, 1, 1, 1] / yarn_warp_x[1, 1, 1, 1] > 0.5


def test_pure_voxel_batch_matches_scalar_and_the_laminate_batch(yarn_warp_x):
    other = isotropic_C4_from_Ev(70e3, 0.3)
    normals = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.9, 0.3]])
    shared = pure_voxel_operators_batch(yarn_warp_x, normals)
    stack = pure_voxel_operators_batch(np.stack([yarn_warp_x, other, yarn_warp_x]), normals)
    for b, C in enumerate((yarn_warp_x, other, yarn_warp_x)):
        single = pure_voxel_operators(C, normals[b])
        for member in ("C_eff_tensor", "C_eff_pattern2", "H", "H_pattern2", "acoustic_eff"):
            assert np.array_equal(getattr(stack, member)[b], getattr(single, member)), member
        if C is yarn_warp_x:
            assert np.array_equal(shared.H[b], single.H)
            assert np.array_equal(shared.K_lam[b], single.K_lam)
            assert np.array_equal(shared.normal[b], single.normal)
    lam = linear_laminate_operators_batch(yarn_warp_x, other, np.ones(3), normals)
    np.testing.assert_allclose(shared.C_eff_tensor, lam.C_eff_tensor, rtol=1e-13, atol=0)
    np.testing.assert_allclose(shared.acoustic_eff, lam.acoustic_eff, rtol=1e-13, atol=0)
    np.testing.assert_allclose(shared.H, lam.H, rtol=1e-13, atol=0)
    empty = pure_voxel_operators_batch(yarn_warp_x, np.empty((0, 3)))
    assert empty.C_eff_tensor.shape == (0, 3, 3, 3, 3) and empty.H.shape == (0, 3, 3, 3)


def test_pure_voxel_rejects_bad_inputs(yarn_warp_x):
    with pytest.raises(ValueError):
        pure_voxel_operators(-isotropic_C4_from_Ev(1.0, 0.3), [0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="non-zero"):
        pure_voxel_operators(yarn_warp_x, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-zero"):
        pure_voxel_operators_batch(yarn_warp_x, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="shape"):
        pure_voxel_operators_batch(np.stack([yarn_warp_x] * 3), np.tile([0.0, 1.0, 0.0], (2, 1)))
    with pytest.raises(ValueError, match="shape"):
        pure_voxel_operators_batch(yarn_warp_x, np.array([0.0, 1.0, 0.0]))
