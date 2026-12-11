"""Host tests for ``ticonstit.utils.elastic_tensor``.

Pattern-2 is checked only as a projection (column scaling). Symmetry and SPD
are asserted on the 4-tensor / Mandel matrix.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.energy_oracles import strain_energy

from ticonstit.HyperElastic import _tensor4_to_voigt
from ticonstit.Stress_models.ElasticAnisotropic import (
    _tensor_to_voigt,
    _voigt6_pattern1_to_pattern2,
    _voigt_to_tensor,
)
from ticonstit.utils.elastic_tensor import (
    VOIGT_INDICES,
    bulk_modulus_from_tensor4,
    bulk_modulus_from_voigt_pattern2,
    bulk_modulus_from_voigt_pattern2_batch,
    isotropic_C4,
    isotropic_C4_from_Ev,
    isotropic_C4_from_KG,
    lame_from_Ev,
    lame_from_KG,
    mandel_to_tensor4,
    tensor4_to_mandel,
    tensor4_to_voigt_pattern1,
    tensor4_to_voigt_pattern2,
    validate_minor_major_symmetry,
    validate_spd_mandel,
    voigt_mixture_C4,
    voigt_pattern1_to_tensor4,
)

_RTOL = 1e-10
_ATOL = 1e-12


def _anisotropic_spd_c4() -> np.ndarray:
    # Off-diagonal normal/shear coupling so Pattern-2 is non-symmetric.
    C6 = np.diag([12.0, 9.0, 7.0, 3.0, 2.5, 2.0])
    C6[0, 1] = C6[1, 0] = 4.0
    C6[0, 2] = C6[2, 0] = 3.0
    C6[1, 2] = C6[2, 1] = 2.0
    C6[0, 3] = C6[3, 0] = 1.2
    C6[1, 4] = C6[4, 1] = 0.8
    return voigt_pattern1_to_tensor4(C6)


def test_isotropic_C4_matches_lame_formula():
    lam, mu = 115.38461538461539, 76.92307692307692
    C4 = isotropic_C4(lam, mu)
    eye = np.eye(3)
    expected = lam * np.einsum("ij,kl->ijkl", eye, eye) + mu * (
        np.einsum("ik,jl->ijkl", eye, eye) + np.einsum("il,jk->ijkl", eye, eye)
    )
    np.testing.assert_allclose(C4, expected, rtol=_RTOL, atol=_ATOL)
    assert C4[0, 0, 0, 0] == pytest.approx(lam + 2.0 * mu, rel=_RTOL)
    assert C4[0, 0, 1, 1] == pytest.approx(lam, rel=_RTOL)
    assert C4[0, 1, 0, 1] == pytest.approx(mu, rel=_RTOL)


def test_isotropic_helpers_kg_and_ev_agree():
    E, nu = 200.0, 0.3
    lam, mu = lame_from_Ev(E, nu)
    K = E / (3.0 * (1.0 - 2.0 * nu))
    G = E / (2.0 * (1.0 + nu))
    lam_kg, mu_kg = lame_from_KG(K, G)
    assert lam == pytest.approx(lam_kg, rel=_RTOL)
    assert mu == pytest.approx(mu_kg, rel=_RTOL)
    np.testing.assert_allclose(
        isotropic_C4_from_Ev(E, nu),
        isotropic_C4_from_KG(K, G),
        rtol=_RTOL,
        atol=_ATOL,
    )


def test_pattern1_roundtrip():
    C4 = _anisotropic_spd_c4()
    C6 = tensor4_to_voigt_pattern1(C4)
    C4_back = voigt_pattern1_to_tensor4(C6)
    np.testing.assert_allclose(C4_back, C4, rtol=_RTOL, atol=_ATOL)
    C6_back = tensor4_to_voigt_pattern1(C4_back)
    np.testing.assert_allclose(C6_back, C6, rtol=_RTOL, atol=_ATOL)


def test_pattern2_is_shear_column_scaling_of_pattern1():
    C4 = _anisotropic_spd_c4()
    p1 = tensor4_to_voigt_pattern1(C4)
    p2 = tensor4_to_voigt_pattern2(C4)
    for b, (k, l) in enumerate(VOIGT_INDICES):
        weight = 2.0 if k != l else 1.0
        np.testing.assert_allclose(p2[:, b], weight * p1[:, b], rtol=_RTOL, atol=_ATOL)
    # Pattern-2 is not a symmetric 6×6 for this anisotropic C4.
    assert not np.allclose(p2, p2.T, atol=1e-12)


def test_wrappers_match_shared_utilities():
    C4 = _anisotropic_spd_c4()
    C6_p1 = tensor4_to_voigt_pattern1(C4)
    np.testing.assert_allclose(_voigt_to_tensor(C6_p1), C4, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(_tensor_to_voigt(C4), C6_p1, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(
        _tensor4_to_voigt(C4),
        tensor4_to_voigt_pattern2(C4),
        rtol=_RTOL,
        atol=_ATOL,
    )
    np.testing.assert_allclose(
        _voigt6_pattern1_to_pattern2(C6_p1),
        tensor4_to_voigt_pattern2(C4),
        rtol=_RTOL,
        atol=_ATOL,
    )


def test_mandel_roundtrip_and_spd_accepts_isotropic():
    C4 = isotropic_C4(*lame_from_Ev(200.0, 0.3))
    validate_minor_major_symmetry(C4)
    validate_spd_mandel(C4)
    C_m = tensor4_to_mandel(C4)
    np.testing.assert_allclose(C_m, C_m.T, atol=_ATOL)
    np.testing.assert_allclose(mandel_to_tensor4(C_m), C4, rtol=_RTOL, atol=_ATOL)
    evals = np.linalg.eigvalsh(C_m)
    assert np.all(evals > 0.0)


def test_validate_spd_mandel_rejects_non_spd():
    C4 = -isotropic_C4(1.0, 1.0)
    with pytest.raises(ValueError, match="Mandel-SPD"):
        validate_spd_mandel(C4)


def test_validate_symmetry_rejects_broken_minor():
    C4 = isotropic_C4(1.0, 1.0)
    C4[0, 1, 0, 0] += 0.5
    with pytest.raises(ValueError, match="minor symmetry"):
        validate_minor_major_symmetry(C4)


def test_spd_is_not_checked_on_pattern2():
    """Pattern-2 is a σ_6 = C_P2 @ ε_6 map, not an energy inner product."""
    C4 = _anisotropic_spd_c4()
    validate_spd_mandel(C4)
    p2 = tensor4_to_voigt_pattern2(C4)
    assert not np.allclose(p2, p2.T, atol=1e-12)

    rng = np.random.default_rng(0)
    raw = rng.normal(size=(3, 3))
    eps = 0.5 * (raw + raw.T)
    energy = strain_energy(C4, eps)
    mandel_eps = np.array(
        [
            eps[0, 0],
            eps[1, 1],
            eps[2, 2],
            np.sqrt(2.0) * eps[0, 1],
            np.sqrt(2.0) * eps[0, 2],
            np.sqrt(2.0) * eps[1, 2],
        ]
    )
    energy_mandel = float(mandel_eps @ tensor4_to_mandel(C4) @ mandel_eps)
    assert energy_mandel == pytest.approx(energy, rel=_RTOL, abs=_ATOL)

    tensorial_eps = np.array([eps[0, 0], eps[1, 1], eps[2, 2], eps[0, 1], eps[0, 2], eps[1, 2]])
    naive_p2_quadratic = float(tensorial_eps @ p2 @ tensorial_eps)
    assert naive_p2_quadratic != pytest.approx(energy, rel=1e-3, abs=1e-3)


def test_voigt_mixture_two_and_four_phases():
    C0 = isotropic_C4(1.0, 1.0)
    C1 = isotropic_C4(3.0, 2.0)
    C2 = isotropic_C4(5.0, 0.5)
    C3 = isotropic_C4(2.0, 4.0)
    mix2 = voigt_mixture_C4((C0, C1), (0.25, 0.75))
    np.testing.assert_allclose(mix2, 0.25 * C0 + 0.75 * C1, rtol=_RTOL, atol=_ATOL)
    fracs = np.array([0.1, 0.2, 0.3, 0.4])
    mix4 = voigt_mixture_C4((C0, C1, C2, C3), fracs)
    expected = 0.1 * C0 + 0.2 * C1 + 0.3 * C2 + 0.4 * C3
    np.testing.assert_allclose(mix4, expected, rtol=_RTOL, atol=_ATOL)


# ---------------------------------------------------------------------------
# K_eff = (1/9) I : C : I
# ---------------------------------------------------------------------------
def test_bulk_modulus_is_exact_on_the_isotropic_family():
    """``(1/9) I : C : I == K`` identically, so the isotropic caller is unmoved."""
    for K, G in ((1.0, 0.3), (170.0, 78.0), (1.0e-3, 4.0e-4), (9.5, 0.0)):
        C4 = isotropic_C4_from_KG(K, G)
        assert bulk_modulus_from_tensor4(C4) == pytest.approx(K, rel=_RTOL)
        p1 = tensor4_to_voigt_pattern1(C4)
        p2 = tensor4_to_voigt_pattern2(C4)
        # Pattern-1 and Pattern-2 agree on the normal-normal block that is read.
        assert bulk_modulus_from_voigt_pattern2(p2) == pytest.approx(K, rel=_RTOL)
        assert bulk_modulus_from_voigt_pattern2(p1) == pytest.approx(K, rel=_RTOL)


def test_bulk_modulus_voigt_and_tensor4_agree_on_an_anisotropic_C():
    """The 6x6 accessor is the 4-tensor formula, not a re-derivation."""
    C4 = _anisotropic_spd_c4()
    want = bulk_modulus_from_tensor4(C4)
    got = bulk_modulus_from_voigt_pattern2(tensor4_to_voigt_pattern2(C4))
    assert got == pytest.approx(want, rel=_RTOL, abs=_ATOL)
    # Hand-checked: the sum of the normal-normal block of the Pattern-1 6x6.
    C6 = tensor4_to_voigt_pattern1(C4)
    assert want == pytest.approx(float(C6[:3, :3].sum()) / 9.0, rel=_RTOL)


def test_bulk_modulus_ignores_the_shear_block_entirely():
    """Only the volumetric response enters — shear may be arbitrarily large."""
    C4 = _anisotropic_spd_c4()
    base = bulk_modulus_from_tensor4(C4)
    C6 = tensor4_to_voigt_pattern1(C4)
    C6[3:, 3:] *= 1000.0
    inflated = voigt_pattern1_to_tensor4(C6)
    assert bulk_modulus_from_tensor4(inflated) == pytest.approx(base, rel=_RTOL)


def test_bulk_modulus_is_invariant_under_rotation_of_C():
    """``I : C : I`` is a double contraction with an isotropic tensor."""
    C4 = _anisotropic_spd_c4()
    theta = 0.7
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    C_rot = np.einsum("ai,bj,ck,dl,ijkl->abcd", R, R, R, R, C4)
    assert bulk_modulus_from_tensor4(C_rot) == pytest.approx(
        bulk_modulus_from_tensor4(C4), rel=_RTOL, abs=_ATOL
    )


def test_bulk_modulus_is_linear_in_a_voigt_mixture():
    """``K_eff`` of a Voigt average is the fraction-weighted average of K."""
    C0 = isotropic_C4_from_KG(50.0, 20.0)
    C1 = isotropic_C4_from_KG(200.0, 90.0)
    mix = voigt_mixture_C4((C0, C1), (0.3, 0.7))
    assert bulk_modulus_from_tensor4(mix) == pytest.approx(0.3 * 50.0 + 0.7 * 200.0, rel=_RTOL)


def test_bulk_modulus_batch_matches_the_scalar_accessor():
    mats = [
        tensor4_to_voigt_pattern2(isotropic_C4_from_KG(120.0, 45.0)),
        tensor4_to_voigt_pattern2(isotropic_C4_from_Ev(70.0, 0.33)),
        tensor4_to_voigt_pattern2(_anisotropic_spd_c4()),
    ]
    batch = bulk_modulus_from_voigt_pattern2_batch(np.stack(mats))
    assert batch.shape == (3,)
    np.testing.assert_allclose(
        batch,
        [bulk_modulus_from_voigt_pattern2(m) for m in mats],
        rtol=_RTOL,
        atol=_ATOL,
    )


def test_bulk_modulus_rejects_bad_shapes_and_non_finite_input():
    with pytest.raises(ValueError, match=r"\(6, 6\)"):
        bulk_modulus_from_voigt_pattern2(np.zeros((3, 3)))
    with pytest.raises(ValueError, match=r"\(3, 3, 3, 3\)"):
        bulk_modulus_from_tensor4(np.zeros((6, 6)))
    with pytest.raises(ValueError, match=r"\(n, 6, 6\)"):
        bulk_modulus_from_voigt_pattern2_batch(np.zeros((6, 6)))
    bad = np.zeros((1, 6, 6))
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        bulk_modulus_from_voigt_pattern2_batch(bad)


def test_contract_voigt_pattern2_matches_contract_C4():
    """The Pattern-2 matvec is the same map as the rank-4 contraction."""
    from ticonstit.utils.elastic_tensor import (
        contract_C4,
        contract_voigt_pattern2,
        tensor4_to_voigt_pattern2,
    )

    rng = np.random.default_rng(20260821)
    # anisotropic but minor/major-symmetric C4
    A = rng.normal(size=(6, 6))
    C6_sym = 0.5 * (A + A.T) + 6.0 * np.eye(6)  # SPD-ish Pattern-1
    from ticonstit.utils.elastic_tensor import voigt_pattern1_to_tensor4

    C4 = voigt_pattern1_to_tensor4(C6_sym)
    C6_p2 = tensor4_to_voigt_pattern2(C4)
    for _ in range(5):
        eps = rng.normal(size=(3, 3))
        eps = 0.5 * (eps + eps.T)
        np.testing.assert_allclose(
            contract_voigt_pattern2(C6_p2, eps),
            contract_C4(C4, eps),
            rtol=1e-13,
            atol=1e-13,
        )


def test_contract_voigt_pattern2_symmetrizes_and_validates():
    from ticonstit.utils.elastic_tensor import (
        contract_voigt_pattern2,
        isotropic_C4_from_KG,
        tensor4_to_voigt_pattern2,
    )

    C6_p2 = tensor4_to_voigt_pattern2(isotropic_C4_from_KG(3.0, 1.5))
    rng = np.random.default_rng(7)
    eps = rng.normal(size=(3, 3))  # non-symmetric input
    sig = contract_voigt_pattern2(C6_p2, eps)
    np.testing.assert_allclose(sig, sig.T, rtol=0, atol=0)  # exactly symmetric
    with pytest.raises(ValueError):
        contract_voigt_pattern2(C6_p2, np.zeros((3, 2)))
