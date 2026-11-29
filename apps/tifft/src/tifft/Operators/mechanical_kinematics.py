"""Named small-strain strain/stress encodings; conversions happen only at named boundaries.

Shape never decides meaning: ``(6,)`` may be tensorial-Voigt, engineering or Mandel. Use
Mandel for reference-matrix algebra and tensorial-Voigt at constitutive kernel boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

# Voigt order xx, yy, zz, xy, xz, yz.
VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
VOIGT_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")
SHEAR_SLICE = slice(3, 6)
_VOIGT_PAIRS = VOIGT_PAIRS
_SHEAR_SLICE = SHEAR_SLICE

W6 = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
T6 = np.diag([1.0, 1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0), math.sqrt(2.0)])
T6_INV = np.diag([1.0, 1.0, 1.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)])

_FINITE_MEASURES = frozenset({"F", "PK1", "P", "deformation_gradient", "first_piola"})


class Encoding(str, Enum):
    TENSORIAL_VOIGT = "tensorial_voigt"
    ENGINEERING_STRAIN = "engineering_strain"
    MANDEL = "mandel"
    FULL_TENSOR = "full_tensor_3x3"
    DISPLACEMENT_THREE = "displacement_three"


class Kinematics(str, Enum):
    SMALL_STRAIN = "small_strain"
    FINITE_STRAIN = "finite_strain"


# Invariants: s_t^T W_6 e_t = s_M^T e_M = sigma:eps; Pattern-2 symmetry is W_6 C_2 = C_2^T W_6,
# not C_2 = C_2^T; encodings are never inferred from shape; strain = sym(H), skew kept.
INVARIANTS = (
    "work_equivalence",
    "tangent_action_equivalence",
    "physical_symmetry_oracle",
    "encoding_is_explicit",
    "small_strain_rejects_F_PK1",
    "nonsymmetric_carrier_named_sym",
    "displacement_three_is_metadata",
)


@dataclass(frozen=True)
class EncodedArray:
    """Array plus the encoding that interprets it. Shape does not decide meaning."""

    values: np.ndarray
    encoding: Encoding
    kinematics: Kinematics = Kinematics.SMALL_STRAIN
    measure: str = "unspecified"

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", np.asarray(self.values))
        if not isinstance(self.encoding, Encoding):
            raise TypeError("encoding must be an Encoding enum, not inferred from shape")
        _check_shape(self.values, self.encoding)
        _reject_finite_on_small_strain(self)


def _check_shape(values: np.ndarray, encoding: Encoding) -> None:
    if encoding is Encoding.FULL_TENSOR:
        if values.shape != (3, 3):
            raise ValueError(f"FULL_TENSOR requires shape (3, 3), got {values.shape}")
        return
    if encoding is Encoding.DISPLACEMENT_THREE:
        if values.shape != (3,):
            raise ValueError(f"DISPLACEMENT_THREE requires shape (3,), got {values.shape}")
        return
    if values.shape != (6,):
        raise ValueError(f"{encoding.value} requires shape (6,), got {values.shape}")


def _reject_finite_on_small_strain(arr: EncodedArray) -> None:
    if arr.kinematics is Kinematics.SMALL_STRAIN and arr.measure in _FINITE_MEASURES:
        raise ValueError(
            "small-strain path rejects full-F / PK1 conversion; "
            f"got measure={arr.measure!r} with kinematics=small_strain"
        )


def encode(
    values: Any,
    encoding: Encoding,
    *,
    kinematics: Kinematics = Kinematics.SMALL_STRAIN,
    measure: str = "unspecified",
) -> EncodedArray:
    """Wrap values with an explicit encoding. Callers must name the convention."""
    if not isinstance(encoding, Encoding):
        raise TypeError("encoding is explicit; pass Encoding.*, never infer from array shape")
    return EncodedArray(
        values=np.asarray(values),
        encoding=encoding,
        kinematics=kinematics,
        measure=measure,
    )


def symmetrize_carrier(carrier: EncodedArray) -> EncodedArray:
    """Named conversion: constitutive strain is sym(H) of a 9-entry carrier."""
    if carrier.encoding is not Encoding.FULL_TENSOR:
        raise ValueError("symmetrize_carrier expects a FULL_TENSOR 9-entry carrier")
    if carrier.kinematics is Kinematics.SMALL_STRAIN and carrier.measure in _FINITE_MEASURES:
        raise ValueError("small-strain path rejects full-F / PK1 conversion")
    h = np.asarray(carrier.values, dtype=np.float64)
    return encode(
        0.5 * (h + h.T),
        Encoding.FULL_TENSOR,
        kinematics=carrier.kinematics,
        measure="strain",
    )


def compatible_gradient_from_displacement(u: EncodedArray, xi: np.ndarray) -> EncodedArray:
    """H_ij = u_i xi_j (metadata of the displacement unknown, no allocation)."""
    if u.encoding is not Encoding.DISPLACEMENT_THREE:
        raise ValueError("compatible_gradient_from_displacement requires DISPLACEMENT_THREE")
    xi_c = np.asarray(xi, dtype=np.float64).reshape(3)
    h = np.outer(np.asarray(u.values, dtype=np.float64).reshape(3), xi_c)
    return encode(h, Encoding.FULL_TENSOR, kinematics=u.kinematics, measure="gradient")


def tensorial_voigt_from_sym_tensor(tensor: np.ndarray) -> np.ndarray:
    t = np.asarray(tensor, dtype=np.float64).reshape(3, 3)
    return np.array([t[0, 0], t[1, 1], t[2, 2], t[0, 1], t[0, 2], t[1, 2]], dtype=np.float64)


def sym_tensor_from_tensorial_voigt(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(6)
    return np.array(
        [[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]],
        dtype=np.float64,
    )


def convert(src: EncodedArray, dst: Encoding) -> EncodedArray:
    """Convert at a named boundary. Does not infer conventions from shape."""
    _reject_finite_on_small_strain(src)
    if src.encoding is dst:
        return src
    if src.encoding is Encoding.DISPLACEMENT_THREE or dst is Encoding.DISPLACEMENT_THREE:
        raise ValueError(
            "displacement-three is metadata of the future unknown; convert through "
            "compatible_gradient_from_displacement, do not treat shape (3,) as strain"
        )
    if src.kinematics is Kinematics.SMALL_STRAIN and dst is Encoding.FULL_TENSOR:
        if src.measure in _FINITE_MEASURES:
            raise ValueError("small-strain path rejects full-F / PK1 conversion")

    tensor = _as_sym_tensor(src)
    if dst is Encoding.FULL_TENSOR:
        return encode(tensor, dst, kinematics=src.kinematics, measure=src.measure)
    voigt = tensorial_voigt_from_sym_tensor(tensor)
    if dst is Encoding.TENSORIAL_VOIGT:
        values = voigt
    elif dst is Encoding.ENGINEERING_STRAIN:
        values = W6 @ voigt
    elif dst is Encoding.MANDEL:
        values = T6 @ voigt
    else:
        raise ValueError(f"unsupported destination encoding {dst!r}")
    return encode(values, dst, kinematics=src.kinematics, measure=src.measure)


def _as_sym_tensor(arr: EncodedArray) -> np.ndarray:
    _reject_finite_on_small_strain(arr)
    if arr.encoding is Encoding.FULL_TENSOR:
        t = np.asarray(arr.values, dtype=np.float64)
        if arr.measure in {"gradient", "raw_gradient", "carrier"}:
            raise ValueError(
                "nonsymmetric raw gradient is not constitutive strain; "
                "call symmetrize_carrier(...) with conversion='sym'"
            )
        skew = float(np.linalg.norm(t - t.T))
        scale = max(float(np.linalg.norm(t)), 1.0e-30)
        if arr.measure == "unspecified" and skew > 1.0e-14 * scale:
            raise ValueError(
                "nonsymmetric raw gradient is not constitutive strain; "
                "call symmetrize_carrier(...) with conversion='sym'"
            )
        return 0.5 * (t + t.T)
    v = np.asarray(arr.values, dtype=np.float64).reshape(6)
    if arr.encoding is Encoding.TENSORIAL_VOIGT:
        return sym_tensor_from_tensorial_voigt(v)
    if arr.encoding is Encoding.ENGINEERING_STRAIN:
        if arr.measure == "stress":
            raise ValueError("engineering encoding is for strain; dual stress is tensorial-Voigt")
        e_t = v.copy()
        e_t[3:] *= 0.5
        return sym_tensor_from_tensorial_voigt(e_t)
    if arr.encoding is Encoding.MANDEL:
        return sym_tensor_from_tensorial_voigt(T6_INV @ v)
    raise ValueError(f"cannot form a strain tensor from {arr.encoding}")


def frobenius_contract(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.tensordot(np.asarray(a), np.asarray(b), axes=2))


def work(stress: EncodedArray, strain: EncodedArray) -> float:
    """σ:ε independent of encoding. Dual of engineering strain is physical stress."""
    sigma = _as_sym_tensor(stress)
    eps = _as_sym_tensor(strain)
    return frobenius_contract(sigma, eps)


def work_tensorial_voigt(s_t: np.ndarray, e_t: np.ndarray) -> float:
    return float(np.asarray(s_t) @ (W6 @ np.asarray(e_t)))


def work_mandel(s_m: np.ndarray, e_m: np.ndarray) -> float:
    return float(np.asarray(s_m) @ np.asarray(e_m))


def naive_unweighted_voigt_work(s_t: np.ndarray, e_t: np.ndarray) -> float:
    """Deliberately wrong contraction (tensorial shear unweighted), for tests."""
    return float(np.asarray(s_t) @ np.asarray(e_t))


def pattern1_to_pattern2(C_pattern1: np.ndarray) -> np.ndarray:
    """Pattern-1 C6 -> Pattern-2: input shear columns x2 so ``sigma_v = C_p2 @ eps_v`` (tensorial shear)."""
    C = np.asarray(C_pattern1, dtype=np.float64)
    if C.shape != (6, 6):
        raise ValueError(f"expected a 6x6 stiffness, got {C.shape}")
    out = np.array(C, copy=True)
    out[:, _SHEAR_SLICE] *= 2.0
    return out


def pattern2_to_pattern1(C_pattern2: np.ndarray) -> np.ndarray:
    C = np.asarray(C_pattern2, dtype=np.float64)
    if C.shape != (6, 6):
        raise ValueError(f"expected a 6x6 stiffness, got {C.shape}")
    out = np.array(C, copy=True)
    out[:, _SHEAR_SLICE] *= 0.5
    return out


def isotropic_pattern2(Lame: float, mu: float) -> np.ndarray:
    """Pattern-2 C6 for isotropic small-strain elasticity."""
    lam = float(Lame)
    shear = float(mu)
    C = np.zeros((6, 6), dtype=np.float64)
    C[:3, :3] = lam
    np.fill_diagonal(C[:3, :3], lam + 2.0 * shear)
    C[3, 3] = 2.0 * shear
    C[4, 4] = 2.0 * shear
    C[5, 5] = 2.0 * shear
    return C


def pattern2_to_tensor4(C_pattern2: np.ndarray) -> np.ndarray:
    """Expand a Pattern-2 6x6 stiffness to ``C_ijkl`` (both minor symmetries)."""
    C = np.asarray(C_pattern2, dtype=np.float64)
    if C.shape != (6, 6):
        raise ValueError(f"expected a 6x6 stiffness, got {C.shape}")
    C4 = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for a, (i, j) in enumerate(_VOIGT_PAIRS):
        for b, (k, l) in enumerate(_VOIGT_PAIRS):
            value = C[a, b] / (2.0 if k != l else 1.0)
            C4[i, j, k, l] = value
            C4[j, i, k, l] = value
            C4[i, j, l, k] = value
            C4[j, i, l, k] = value
    return C4


def pattern2_to_mandel(C_pattern2: np.ndarray) -> np.ndarray:
    """Convert Pattern-2 to a symmetric Mandel matrix for SPD checks."""
    C = np.asarray(C_pattern2, dtype=np.float64)
    if C.shape != (6, 6):
        raise ValueError(f"expected a 6x6 stiffness, got {C.shape}")
    root2 = math.sqrt(2.0)
    S = np.diag([1.0, 1.0, 1.0, root2, root2, root2])
    S_inv = np.diag([1.0, 1.0, 1.0, 1.0 / root2, 1.0 / root2, 1.0 / root2])
    return S @ C @ S_inv


def mandel_to_pattern2(C_mandel: np.ndarray) -> np.ndarray:
    """Inverse of ``pattern2_to_mandel``: C_2 = T_6^{-1} C_M T_6."""
    C = np.asarray(C_mandel, dtype=np.float64)
    if C.shape != (6, 6):
        raise ValueError(f"expected a 6x6 stiffness, got {C.shape}")
    return T6_INV @ C @ T6


def apply_pattern2(C_pattern2: np.ndarray, e_t: np.ndarray) -> np.ndarray:
    return np.asarray(C_pattern2, dtype=np.float64) @ np.asarray(e_t, dtype=np.float64)


def apply_mandel(C_mandel: np.ndarray, e_m: np.ndarray) -> np.ndarray:
    return np.asarray(C_mandel, dtype=np.float64) @ np.asarray(e_m, dtype=np.float64)


def apply_tensor4(C4: np.ndarray, eps: np.ndarray) -> np.ndarray:
    return np.einsum(
        "ijkl,kl->ij", np.asarray(C4, dtype=np.float64), np.asarray(eps, dtype=np.float64)
    )


def mandel_symmetry_defect(C_mandel: np.ndarray) -> float:
    C = np.asarray(C_mandel, dtype=np.float64)
    scale = float(np.linalg.norm(C))
    if scale == 0.0:
        raise ValueError("declared scale must be nonzero")
    return float(np.linalg.norm(C - C.T) / scale)


def pattern2_transpose_defect(C_pattern2: np.ndarray) -> float:
    """Ordinary transpose defect of C_2. Not a physical-symmetry oracle."""
    C = np.asarray(C_pattern2, dtype=np.float64)
    scale = float(np.linalg.norm(C))
    if scale == 0.0:
        raise ValueError("declared scale must be nonzero")
    return float(np.linalg.norm(C - C.T) / scale)


def pattern2_physical_symmetry_defect(C_pattern2: np.ndarray) -> float:
    """Physical symmetry in the W_6 metric: ||W_6 C_2 - C_2^T W_6|| / ||W_6 C_2||."""
    C = np.asarray(C_pattern2, dtype=np.float64)
    left = W6 @ C
    right = C.T @ W6
    scale = float(np.linalg.norm(left))
    if scale == 0.0:
        raise ValueError("declared scale must be nonzero")
    return float(np.linalg.norm(left - right) / scale)
