"""Strain/stress encoding algebra: explicit encodings, work equivalence, symmetry defects."""

from __future__ import annotations

import numpy as np
import pytest

from tifft.Operators.DisplacementElastic import (
    isotropic_pattern2,
    pattern1_to_pattern2,
    pattern2_to_mandel,
)
from tifft.Operators.mechanical_kinematics import (
    Encoding,
    Kinematics,
    apply_mandel,
    apply_pattern2,
    apply_tensor4,
    compatible_gradient_from_displacement,
    convert,
    encode,
    mandel_symmetry_defect,
    mandel_to_pattern2,
    naive_unweighted_voigt_work,
    pattern2_physical_symmetry_defect,
    pattern2_to_tensor4,
    pattern2_transpose_defect,
    symmetrize_carrier,
    tensorial_voigt_from_sym_tensor,
    work,
    work_mandel,
    work_tensorial_voigt,
)

RTOL = 1.0e-11


def _spd_mandel() -> np.ndarray:
    rng = np.random.default_rng(1729)
    a = rng.normal(size=(6, 6))
    return a.T @ a + np.eye(6)


def test_work_equivalence_random_and_pure_shear() -> None:
    """Work is independent of named encoding."""
    rng = np.random.default_rng(1729)
    a = rng.normal(size=(3, 3))
    b = rng.normal(size=(3, 3))
    eps = 0.5 * (a + a.T)
    sigma = 0.5 * (b + b.T)
    e_t = tensorial_voigt_from_sym_tensor(eps)
    s_t = tensorial_voigt_from_sym_tensor(sigma)
    e_m = convert(encode(e_t, Encoding.TENSORIAL_VOIGT, measure="strain"), Encoding.MANDEL).values
    s_m = convert(encode(s_t, Encoding.TENSORIAL_VOIGT, measure="stress"), Encoding.MANDEL).values
    expected = work(
        encode(sigma, Encoding.FULL_TENSOR, measure="stress"),
        encode(eps, Encoding.FULL_TENSOR, measure="strain"),
    )
    scale = max(abs(expected), 1.0e-30)
    assert abs(work_tensorial_voigt(s_t, e_t) - expected) / scale <= RTOL
    assert abs(work_mandel(s_m, e_m) - expected) / scale <= RTOL

    eps_s = np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    sigma_s = np.array([[0.0, 1.3, 0.0], [1.3, 0.0, 0.0], [0.0, 0.0, 0.0]])
    e_ts = tensorial_voigt_from_sym_tensor(eps_s)
    s_ts = tensorial_voigt_from_sym_tensor(sigma_s)
    expected_s = 2.0 * 1.3 * 0.5
    assert abs(work_tensorial_voigt(s_ts, e_ts) - expected_s) <= RTOL * max(abs(expected_s), 1.0)


def test_wrong_factor_of_two_conversion_fails_pure_shear() -> None:
    """Treating engineering shear as tensorial must not match work."""
    eps = np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    sigma = np.array([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    e_t = tensorial_voigt_from_sym_tensor(eps)
    s_t = tensorial_voigt_from_sym_tensor(sigma)
    correct = work_tensorial_voigt(s_t, e_t)
    wrong = naive_unweighted_voigt_work(s_t, e_t)
    assert abs(e_t[3] - 0.5) <= RTOL
    assert abs(correct - 2.0) <= RTOL * 2.0
    assert abs(wrong - 1.0) <= RTOL
    assert abs(correct - wrong) / abs(correct) > 0.1


def test_tangent_action_anisotropic_encodings() -> None:
    """Pattern-2, Mandel, and C4 produce the same stress."""
    C_m = _spd_mandel()
    C_2 = mandel_to_pattern2(C_m)
    C_4 = pattern2_to_tensor4(C_2)
    rng = np.random.default_rng(1729)
    a = rng.normal(size=(3, 3))
    eps = 0.5 * (a + a.T)
    e_t = tensorial_voigt_from_sym_tensor(eps)
    e_m = convert(encode(e_t, Encoding.TENSORIAL_VOIGT, measure="strain"), Encoding.MANDEL).values
    sigma = apply_tensor4(C_4, eps)
    s_t = tensorial_voigt_from_sym_tensor(sigma)
    scale = max(float(np.linalg.norm(s_t)), 1.0e-30)
    np.testing.assert_allclose(apply_pattern2(C_2, e_t), s_t, rtol=RTOL, atol=0.0)
    s_m = apply_mandel(C_m, e_m)
    s_m_t = convert(encode(s_m, Encoding.MANDEL, measure="stress"), Encoding.TENSORIAL_VOIGT).values
    np.testing.assert_allclose(s_m_t, s_t, rtol=RTOL, atol=0.0)
    assert float(np.linalg.norm(s_t)) / scale == pytest.approx(1.0)


def test_physical_symmetry_is_mandel_not_pattern2_transpose() -> None:
    """Physical symmetry is C_M = C_M^T, not C_2 = C_2^T."""
    C_m = _spd_mandel()
    C_2 = mandel_to_pattern2(C_m)
    assert mandel_symmetry_defect(C_m) <= RTOL
    assert pattern2_physical_symmetry_defect(C_2) <= RTOL
    assert pattern2_transpose_defect(C_2) > RTOL
    C_alg = C_m.copy()
    C_alg[0, 1] += 0.2
    assert mandel_symmetry_defect(C_alg) > RTOL


def test_encoding_is_explicit_and_rejects_shape_inference() -> None:
    """Shape does not select a convention."""
    with pytest.raises(TypeError, match="encoding is explicit"):
        encode(np.zeros(6), "tensorial_voigt")  # type: ignore[arg-type]


def test_small_strain_rejects_full_F_and_pk1() -> None:
    """Small-strain path cannot silently become finite strain."""
    with pytest.raises(ValueError, match="full-F / PK1"):
        encode(np.eye(3), Encoding.FULL_TENSOR, kinematics=Kinematics.SMALL_STRAIN, measure="F")
    with pytest.raises(ValueError, match="full-F / PK1"):
        encode(np.eye(3), Encoding.FULL_TENSOR, kinematics=Kinematics.SMALL_STRAIN, measure="PK1")


def test_nonsymmetric_carrier_requires_named_symmetrization() -> None:
    """Skew is not dropped without a named conversion."""
    raw = np.array([[1.0, 2.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.0]])
    carrier = encode(raw, Encoding.FULL_TENSOR, measure="gradient")
    with pytest.raises(ValueError, match="symmetrize_carrier"):
        work(encode(np.eye(3), Encoding.FULL_TENSOR, measure="stress"), carrier)
    named = symmetrize_carrier(carrier)
    np.testing.assert_allclose(named.values, 0.5 * (raw + raw.T), rtol=RTOL, atol=0.0)
    voigt = tensorial_voigt_from_sym_tensor(named.values)
    assert voigt.shape == (6,)
    assert voigt[3] == pytest.approx(1.15)


def test_displacement_three_is_metadata_not_strain() -> None:
    """Three displacement amplitudes are not a 6-vector strain."""
    u = encode(np.array([1.0, 0.0, 0.0]), Encoding.DISPLACEMENT_THREE, measure="displacement")
    with pytest.raises(ValueError, match="displacement-three"):
        convert(u, Encoding.TENSORIAL_VOIGT)
    h = compatible_gradient_from_displacement(u, np.array([1.0, 2.0, 0.0]))
    np.testing.assert_allclose(
        h.values, np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), rtol=RTOL, atol=0.0
    )


def test_displacement_elastic_reexports_pattern_helpers() -> None:
    """DisplacementElastic public helpers keep working after the extract."""
    C = isotropic_pattern2(7.0, 3.0)
    C_m = pattern2_to_mandel(C)
    assert mandel_symmetry_defect(C_m) <= RTOL
    np.testing.assert_allclose(
        pattern1_to_pattern2(np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])),
        np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]),
    )
