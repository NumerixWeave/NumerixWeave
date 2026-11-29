"""``ticonstit.orientation``: rotation builders match the SymPy oracle, degenerate
and overflowing inputs are rejected or normalised, and ``OrientationPalette``
validates and resolves ``orient_id`` (pure numpy)."""

import numpy as np
import pytest
from _helpers.aniso_sym_ref import R_from_axis_angle as ref_axis_angle
from _helpers.aniso_sym_ref import R_from_euler_xyz as ref_euler_xyz
from _helpers.aniso_sym_ref import R_from_quaternion as ref_quaternion
from _helpers.aniso_sym_ref import R_from_two_vectors as ref_two_vectors
from _helpers.aniso_sym_ref import is_rotation

from ticonstit.orientation import (
    OrientationPalette,
    R_from_axis_angle,
    R_from_euler_xyz,
    R_from_explicit,
    R_from_quaternion,
    R_from_two_vectors,
    quat_normalize_and_canonicalize,
)

_TOL = 1e-12


# ---------------------------------------------------------------------------
# Builder parity vs oracle
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "axis,angle",
    [([1.0, -2.0, 0.5], 0.7), ([1.0, 1.0, 1.0], np.pi / 2)],
)
def test_axis_angle_matches_oracle(axis, angle):
    R = R_from_axis_angle(axis, angle)
    np.testing.assert_allclose(R, ref_axis_angle(axis, angle), atol=_TOL)
    assert is_rotation(R)


@pytest.mark.parametrize(
    "q",
    [(0.5, 0.5, 0.5, 0.5), (2.0, -1.0, 3.0, 0.5)],  # unit, non-unit
)
def test_quaternion_matches_oracle(q):
    R = R_from_quaternion(q)
    np.testing.assert_allclose(R, ref_quaternion(q), atol=_TOL)
    assert is_rotation(R)


@pytest.mark.parametrize("ax,ay,az", [(0.3, -0.4, 1.1), (np.pi / 6, np.pi / 4, np.pi / 3)])
def test_euler_xyz_matches_oracle(ax, ay, az):
    R = R_from_euler_xyz(ax, ay, az)
    np.testing.assert_allclose(R, ref_euler_xyz(ax, ay, az), atol=_TOL)
    assert is_rotation(R)


@pytest.mark.parametrize(
    "e1,e2",
    [([1.0, 1.0, 0.0], [0.0, 1.0, 1.0]), ([1.0, -2.0, 0.5], [3.0, 1.0, -1.0])],
)
def test_two_vectors_matches_oracle(e1, e2):
    R = R_from_two_vectors(e1, e2)
    np.testing.assert_allclose(R, ref_two_vectors(e1, e2), atol=_TOL)
    assert is_rotation(R)


# ---------------------------------------------------------------------------
# Degenerate input
# ---------------------------------------------------------------------------
def test_axis_angle_rejects_zero_axis():
    with pytest.raises(ValueError, match="non-zero"):
        R_from_axis_angle([0.0, 0.0, 0.0], 1.0)


def test_quaternion_rejects_zero_norm():
    with pytest.raises(ValueError, match="non-zero"):
        R_from_quaternion((0.0, 0.0, 0.0, 0.0))


def test_explicit_rejects_non_orthonormal():
    with pytest.raises(ValueError, match="orthonormal"):
        R_from_explicit(np.diag([2.0, 1.0, 1.0]))


def test_explicit_rejects_improper_rotation():
    with pytest.raises(ValueError, match="det"):
        R_from_explicit(np.diag([-1.0, 1.0, 1.0]))


def test_explicit_rotation_tolerance_is_tight():
    """An R ~6e-6 off orthonormal is rejected."""
    with pytest.raises(ValueError):
        R_from_explicit(np.diag([1.0 + 3e-6, 1.0, 1.0]))


def test_two_vectors_rejects_collinear_and_zero():
    with pytest.raises(ValueError, match="collinear"):
        R_from_two_vectors([1.0, 0.0, 0.0], [2.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-zero"):
        R_from_two_vectors([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])


def test_axis_angle_large_magnitude_axis_is_normalised_not_identity():
    R_big = R_from_axis_angle([1e308, 1e308, 0.0], np.pi / 3)
    np.testing.assert_allclose(R_big, R_from_axis_angle([1.0, 1.0, 0.0], np.pi / 3), atol=_TOL)
    assert not np.allclose(R_big, np.eye(3))
    with pytest.raises(ValueError):
        R_from_axis_angle([np.inf, 0.0, 0.0], 1.0)


# ---------------------------------------------------------------------------
# Dense quaternion normalise + canonicalise
# ---------------------------------------------------------------------------
def test_quat_normalize_and_canonicalize():
    q_out = quat_normalize_and_canonicalize(np.array([-3.0, 0.0, 0.0, 0.0]))
    assert abs(np.linalg.norm(q_out) - 1.0) < 1e-14
    assert q_out[0] >= 0.0

    q_a = np.array([0.2, 0.3, -0.5, 0.8])
    np.testing.assert_allclose(
        quat_normalize_and_canonicalize(q_a), quat_normalize_and_canonicalize(-q_a), atol=1e-15
    )
    # w == 0: antipodal pairs still canonicalise identically (x, y, z tiebreak)
    for q_w0 in ([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]):
        arr = np.array(q_w0)
        np.testing.assert_allclose(
            quat_normalize_and_canonicalize(arr),
            quat_normalize_and_canonicalize(-arr),
            atol=1e-15,
        )
    with pytest.raises(ValueError):
        quat_normalize_and_canonicalize((0.0, 0.0, 0.0, 0.0))


def test_canonical_quaternion_gives_the_same_rotation():
    q_raw = np.array([-2.0, 1.0, 3.0, -1.0])
    np.testing.assert_allclose(
        R_from_quaternion(q_raw),
        R_from_quaternion(quat_normalize_and_canonicalize(q_raw)),
        atol=_TOL,
    )


def test_quaternion_overflow_does_not_silently_zero():
    big = quat_normalize_and_canonicalize([1e308, 1e308, 0.0, 0.0])
    assert np.all(np.isfinite(big)) and abs(np.linalg.norm(big) - 1.0) < 1e-14
    np.testing.assert_allclose(
        big, quat_normalize_and_canonicalize([1.0, 1.0, 0.0, 0.0]), atol=1e-14
    )
    R_big = R_from_quaternion([1e308, 1e308, 0.0, 0.0])
    assert is_rotation(R_big) and not np.allclose(R_big, np.eye(3))
    for bad in ([np.inf, 0.0, 0.0, 0.0], [np.nan, 1.0, 0.0, 0.0]):
        with pytest.raises(ValueError):
            quat_normalize_and_canonicalize(bad)
        with pytest.raises(ValueError):
            R_from_quaternion(bad)


# ---------------------------------------------------------------------------
# OrientationPalette
# ---------------------------------------------------------------------------
def _rots():
    return [
        R_from_axis_angle([0, 0, 1], 0.0),
        R_from_axis_angle([0, 0, 1], 1.0),
        R_from_euler_xyz(0.3, -0.4, 1.1),
    ]


def test_palette_resolves_per_location_orient_ids():
    rots = _rots()
    ids = [0, 2, 1, 0, 2]
    pal = OrientationPalette(rots, orient_ids=ids)
    assert list(pal.orient_ids) == ids
    for oid in ids:
        np.testing.assert_allclose(pal.resolve(oid), rots[oid], atol=_TOL)


def test_palette_rejects_invalid_rotation():
    R_bad = np.diag([2.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        OrientationPalette([R_from_axis_angle([0, 0, 1], 0.5), R_bad])


def test_palette_rejects_out_of_range_orient_id():
    with pytest.raises(ValueError, match="range"):
        OrientationPalette(_rots(), orient_ids=[0, 1, 3])
    # raw-bounds check before the int32 cast: 2**32 must not wrap to 0
    with pytest.raises(ValueError):
        OrientationPalette(_rots(), orient_ids=[2**32])


def test_palette_rejects_fractional_orient_ids():
    R0 = R_from_axis_angle([0.0, 0.0, 1.0], 0.3)
    R1 = R_from_axis_angle([0.0, 1.0, 0.0], 0.5)
    with pytest.raises(ValueError):
        OrientationPalette([R0, R1], orient_ids=[0.9, 1.2])
    pal = OrientationPalette([R0, R1], orient_ids=[0.0, 1.0])  # integer-valued floats
    np.testing.assert_allclose(pal.resolve(pal.orient_ids[1]), R1, atol=_TOL)
