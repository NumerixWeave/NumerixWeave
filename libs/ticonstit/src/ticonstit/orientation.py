"""Rotation builders, quaternion canonicalization and ``OrientationPalette``.

``R`` maps material -> global (columns = material basis in global coordinates):
pull-back ``M = R^T X R``, push-forward ``X = R M R^T``. Quaternions are Hamilton
``(w, x, y, z)``; Euler is extrinsic x-y-z (``R = Rz Ry Rx``). Every builder validates
its result and raises ``ValueError`` on degenerate input, because the in-kernel
``quat_to_R`` is unguarded.
"""

from __future__ import annotations

import numpy as np

from ticonstit.Stress_models.ElasticAnisotropic import _validate_rotation

__all__ = [
    "OrientationPalette",
    "R_from_axis_angle",
    "R_from_euler_xyz",
    "R_from_explicit",
    "R_from_quaternion",
    "R_from_two_vectors",
    "quat_normalize_and_canonicalize",
]


def _skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric (cross-product) matrix of a 3-vector."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float)


def R_from_axis_angle(axis, angle: float) -> np.ndarray:
    """Rotation by ``angle`` (radians) about ``axis`` (need not be unit) via Rodrigues."""
    n = np.asarray(axis, dtype=float).ravel()
    if n.size != 3:
        raise ValueError("axis must be a 3-vector")
    if not np.all(np.isfinite(n)):
        raise ValueError("axis must be finite")
    # Scale before the norm (overflow/underflow); see lesson L040.
    scale = np.max(np.abs(n))
    if scale == 0.0:
        raise ValueError("axis must be non-zero")
    n = n / scale
    n = n / np.linalg.norm(n)
    K = _skew(n)
    R = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
    _validate_rotation(R)
    return R


def R_from_quaternion(q) -> np.ndarray:
    """Rotation matrix from a Hamilton quaternion ``(w, x, y, z)``; normalized internally."""
    arr = np.asarray(q, dtype=float).ravel()
    if arr.size != 4:
        raise ValueError("quaternion must be a 4-vector (w, x, y, z)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("quaternion must be finite")
    # Scale before the norm (overflow/underflow); see lesson L040.
    scale = np.max(np.abs(arr))
    if scale == 0.0:
        raise ValueError("quaternion must be non-zero")
    arr = arr / scale
    w, x, y, z = arr / np.linalg.norm(arr)
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )
    _validate_rotation(R)
    return R


def R_from_euler_xyz(ax: float, ay: float, az: float) -> np.ndarray:
    """Rotation ``R = Rz @ Ry @ Rx`` from extrinsic x-y-z Euler angles (radians); gimbal-prone."""
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    R = Rz @ Ry @ Rx
    _validate_rotation(R)
    return R


def R_from_two_vectors(e1, e2) -> np.ndarray:
    """Orthonormal frame ``[e1, e2_perp, e1 x e2_perp]`` from primary ``e1`` and in-plane ``e2``.

    Only for orthonormal symmetry axes, not non-orthogonal fibre families.
    """
    a = np.asarray(e1, dtype=float).ravel()
    na = np.linalg.norm(a)
    if na < 1e-14:
        raise ValueError("e1 must be non-zero")
    a = a / na
    b = np.asarray(e2, dtype=float).ravel()
    b = b - (b @ a) * a
    nb = np.linalg.norm(b)
    if nb < 1e-14:
        raise ValueError("e1 and e2 are collinear")
    b = b / nb
    c = np.cross(a, b)
    R = np.column_stack([a, b, c])
    _validate_rotation(R)
    return R


def R_from_explicit(R) -> np.ndarray:
    """Validate an explicit proper 3x3 rotation matrix and return a copy."""
    R = np.asarray(R, dtype=float)
    _validate_rotation(R)
    return R.copy()


def quat_normalize_and_canonicalize(q) -> np.ndarray:
    """Unit Hamilton quaternion with canonical sign, safe for the in-kernel ``quat_to_R``.

    Raises:
        ValueError: zero-norm or non-finite input.
    """
    arr = np.asarray(q, dtype=float).ravel()
    if arr.size != 4:
        raise ValueError("quaternion must be a 4-vector (w, x, y, z)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("quaternion must be finite")
    # Scale before the norm (overflow/underflow); see lesson L040.
    scale = np.max(np.abs(arr))
    if scale == 0.0:
        raise ValueError("quaternion must be non-zero (cannot normalize)")
    arr = arr / scale
    arr = arr / np.linalg.norm(arr)
    # Flip iff the first non-zero component is negative, so q and -q map to the
    # same result also on the w == 0 boundary (a bare w >= 0 rule would not).
    for c in arr:
        if c > 0.0:
            break
        if c < 0.0:
            arr = -arr
            break
    return arr


class OrientationPalette:
    """Validated rotation matrices ``R_palette`` ``(n_orient, 3, 3)`` plus per-location ``orient_ids``."""

    def __init__(
        self,
        rotations,
        orient_ids=None,
    ):
        """Validate ``rotations`` and the optional integer ``orient_ids`` (each in ``[0, n_orient)``)."""
        rots = [np.asarray(r, dtype=float) for r in rotations]
        for i, r in enumerate(rots):
            try:
                _validate_rotation(r)
            except ValueError as exc:
                raise ValueError(f"rotation at index {i} is invalid: {exc}") from exc

        self._palette = np.stack(rots, axis=0)

        if orient_ids is not None:
            raw = np.asarray(orient_ids)
            # Reject non-integer values rather than truncating them.
            if not np.issubdtype(raw.dtype, np.integer):
                if not (np.all(np.isfinite(raw)) and np.all(raw == np.floor(raw))):
                    raise ValueError("orient_ids must be integer-valued")
            n = self.n_orient
            # Bounds-check before the int32 cast so large ids cannot wrap past it.
            lo, hi = raw.min(), raw.max()
            if lo < 0 or hi >= n:
                raise ValueError(f"orient_ids must be in [0, {n}); got range [{lo}, {hi}]")
            ids = raw.astype(np.int32, copy=False)
            self._orient_ids: np.ndarray | None = ids
        else:
            self._orient_ids = None

    @property
    def n_orient(self) -> int:
        """Number of distinct orientations in the palette."""
        return self._palette.shape[0]

    @property
    def R_palette(self) -> np.ndarray:
        """``(n_orient, 3, 3)`` array of validated rotation matrices."""
        return self._palette

    @property
    def orient_ids(self) -> np.ndarray | None:
        """Per-location orientation index array, or ``None`` if not set."""
        return self._orient_ids

    def resolve(self, orient_id: int) -> np.ndarray:
        """``(3, 3)`` rotation for ``orient_id`` (a view); raises ``IndexError`` if out of range."""
        if orient_id < 0 or orient_id >= self.n_orient:
            raise IndexError(f"orient_id {orient_id} out of range [0, {self.n_orient})")
        return self._palette[orient_id]

    def __repr__(self) -> str:
        ids_shape = None if self._orient_ids is None else self._orient_ids.shape
        return f"OrientationPalette(n_orient={self.n_orient}, orient_ids_shape={ids_shape})"
