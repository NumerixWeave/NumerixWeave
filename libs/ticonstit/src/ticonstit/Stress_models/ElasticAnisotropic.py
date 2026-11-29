"""Constant anisotropic (orthotropic) elasticity with small- and finite-strain (StVK) entry points.

``ElasticAnisotropic`` stores the 6x6 Voigt stiffness in the tensorial (Pattern-1)
convention; ``eval_pk2`` returns Pattern-2 (shear columns x2), ``eval_pk1`` an ``R4``
tangent ``ijkl = dP_ij/dF_kl``. Laws stay in the material frame; callers rotate.
"""

import math

import numpy as np
import taichi as ti

from ..utils.elastic_tensor import (
    tensor4_to_voigt_pattern1,
    tensor4_to_voigt_pattern2,
    voigt_pattern1_to_tensor4,
)
from ..utils.math_utils import R4


def _shear_scale(is_eng: int) -> float:
    if is_eng == 2:
        return 1.0
    if is_eng == 1:
        return 1.0 / math.sqrt(2.0)
    raise ValueError("is_eng must be 1 (engineering) or 2 (tensorial)")


def convert_voigt_matrix(C: np.ndarray, is_eng_from: int, is_eng_to: int) -> np.ndarray:
    """Convert a 6x6 Voigt stiffness matrix between is_eng conventions."""
    if is_eng_from == is_eng_to:
        return C
    scale_from = _shear_scale(is_eng_from)
    scale_to = _shear_scale(is_eng_to)
    ratio = scale_to / scale_from
    T = np.diag([1.0, 1.0, 1.0, ratio, ratio, ratio])
    return T @ C @ T


def _validate_rotation(R, tol: float = 1e-8) -> None:
    """Raise ``ValueError`` unless ``R`` is a proper 3x3 rotation (orthonormal, det +1).

    Any array-like (nested list, tuple, ndarray) is accepted; it is read as float.
    """
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError("Orientation matrix R must be a 3x3 matrix.")
    should_be_I = R.T @ R
    # rtol=0.0: numpy's default rtol=1e-5 would loosen atol=1e-8 by 1000x near 1.0.
    if not np.allclose(should_be_I, np.eye(3), atol=tol, rtol=0.0):
        raise ValueError("Orientation matrix R must be orthonormal.")
    det_R = np.linalg.det(R)
    if not np.isclose(det_R, 1.0, atol=tol, rtol=0.0):
        raise ValueError("Orientation matrix R must have det(R) = 1.")


def _validate_C(C: np.ndarray, tol: float = 1e-10) -> None:
    if C.shape != (6, 6):
        raise ValueError("C_voigt must be a 6x6 matrix.")
    if not np.allclose(C, C.T, atol=tol):
        raise ValueError("C_voigt must be symmetric.")
    try:
        np.linalg.cholesky(C)
    except np.linalg.LinAlgError as exc:
        raise ValueError("C_voigt must be symmetric positive definite.") from exc


def _voigt_to_tensor(C: np.ndarray) -> np.ndarray:
    return voigt_pattern1_to_tensor4(C)


def _tensor_to_voigt(C: np.ndarray) -> np.ndarray:
    return tensor4_to_voigt_pattern1(C)


def _voigt6_pattern1_to_pattern2(C6_p1: np.ndarray) -> np.ndarray:
    """Pattern-1 6x6 Voigt stiffness -> Pattern-2 (shear columns x2, so ``S_v = C @ E_v`` for tensorial ``E_v``)."""
    return tensor4_to_voigt_pattern2(voigt_pattern1_to_tensor4(C6_p1))


def rotate_voigt_stiffness(C: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a 6x6 Voigt stiffness (tensorial shear convention)."""
    C_tensor = _voigt_to_tensor(C)
    C_rot = np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, C_tensor)
    return _tensor_to_voigt(C_rot)


@ti.data_oriented
class ElasticAnisotropic:
    # Linear (constant dS/dE) and stateless: ``OrientedModel._detect_linear_elastic``
    # keys on ``is_linear_elastic`` to pre-rotate C once.
    requires_history = False
    is_linear_elastic = True

    def __init__(self, params: dict, ti_type=ti.f64, stress_measure: str = "pk2"):
        self.float_ti = ti_type
        self.rho = float(params["rho"]) if "rho" in params else 0.0
        if "C_voigt" not in params:
            raise ValueError("ElasticAnisotropic requires 'C_voigt' in params.")

        C_input = np.array(params["C_voigt"], dtype=float)
        _validate_C(C_input)

        R = np.array(params.get("R", np.eye(3)), dtype=float)
        _validate_rotation(R)

        C_tensor = C_input
        if not np.allclose(R, np.eye(3)):
            C_tensor = rotate_voigt_stiffness(C_tensor, R)
            _validate_C(C_tensor)

        self.C_tensor_np = C_tensor
        self.C_eng_np = convert_voigt_matrix(self.C_tensor_np, 2, 1)

        self.C_tensor = ti.Matrix(self.C_tensor_np.tolist(), self.float_ti)
        self.C_eng = ti.Matrix(self.C_eng_np.tolist(), self.float_ti)
        # Precomputed here: ti.Matrix subtraction with a runtime scalar fails inside @ti.func (Taichi 1.7.4).
        self.C_eng_minus_tensor = ti.Matrix(
            (self.C_eng_np - self.C_tensor_np).tolist(), self.float_ti
        )

        # Pattern-2 stiffness, same convention as ``HyperElastic.eval_pk2``.
        self.C_pattern2_np = _voigt6_pattern1_to_pattern2(self.C_tensor_np)
        self.C_pattern2 = ti.Matrix(self.C_pattern2_np.tolist(), self.float_ti)

        self.C4_tensor_np = _voigt_to_tensor(self.C_tensor_np)  # (3,3,3,3)
        # C4_99[i*3+j, k*3+l] = C4_ijkl as a 9x9 ti.Matrix: compile-time indexable in a
        # @ti.func, unlike a Python-scope R4 81-vector. Same packing as tifft's K4_cache.
        _c4_99 = np.zeros((9, 9), dtype=float)
        for _i in range(3):
            for _j in range(3):
                for _k in range(3):
                    for _l in range(3):
                        _c4_99[_i * 3 + _j, _k * 3 + _l] = self.C4_tensor_np[_i, _j, _k, _l]
        self._C4_99_np = _c4_99
        self._C4_99 = ti.Matrix(_c4_99.tolist(), self.float_ti)

        # ``eval(F)`` returns PK1 or PK2 per ``stress_measure`` (static branch).
        if stress_measure not in ("pk1", "pk2"):
            raise ValueError("stress_measure must be 'pk1' or 'pk2'.")
        self.stress_measure = stress_measure
        self.is_pk1 = stress_measure == "pk1"

    @ti.func
    def get_Lmat(self, is_eng):
        # ``is_eng`` is runtime (from the FE integrator), so no ti.static; blend picks
        # C_eng (is_eng=1) or C_tensor (is_eng=2).
        # Pattern-1 shear (NOT x2, unlike ElasticIsotropic): small-strain/UL use would
        # under-count shear ~2x, so SimConfig rejects anisotropic elastic outside TL.
        blend = ti.cast(2 - is_eng, self.float_ti)
        return self.C_tensor + blend * self.C_eng_minus_tensor

    @ti.func
    def apply_C(self, t):
        """Anisotropic small-strain stiffness on a 3x3 tensor: ``C : sym(t)`` (duck-typed with ``ElasticIsotropic.apply_C``)."""
        s = 0.5 * (t + t.transpose())
        out = ti.Matrix.zero(self.float_ti, 3, 3)
        for i, j, k, l in ti.static(ti.ndrange(3, 3, 3, 3)):
            out[i, j] += self._C4_99[i * 3 + j, k * 3 + l] * s[k, l]
        return out

    @ti.func
    def eval_pk2(self, F):
        """PK2 response ``S = C4 : E``, ``E = (F^T F - I)/2``; returns ``(S, dS/dE)`` as Pattern-2 6x6."""
        I = ti.Matrix.identity(self.float_ti, 3)
        E = 0.5 * (F.transpose() @ F - I)
        # Tensorial Voigt strain (no shear doubling) for the Pattern-2 stiffness.
        E_v = ti.Vector([E[0, 0], E[1, 1], E[2, 2], E[0, 1], E[0, 2], E[1, 2]], self.float_ti)
        S_v = self.C_pattern2 @ E_v
        S = ti.Matrix(
            [
                [S_v[0], S_v[3], S_v[4]],
                [S_v[3], S_v[1], S_v[5]],
                [S_v[4], S_v[5], S_v[2]],
            ],
            self.float_ti,
        )
        return S, self.C_pattern2

    def stress(self, F: np.ndarray) -> np.ndarray:
        """PK2 stress ``S = C4 : E`` (NumPy)."""
        F = np.asarray(F, dtype=float)
        E = 0.5 * (F.T @ F - np.eye(3))
        return np.einsum("ijkl,kl->ij", self.C4_tensor_np, E)

    def P(self, F: np.ndarray) -> np.ndarray:
        """PK1 stress ``P = F S`` (NumPy)."""
        F = np.asarray(F, dtype=float)
        return F @ self.stress(F)

    def dP_dF(self, F: np.ndarray) -> np.ndarray:
        """NumPy ``dP_ij/dF_kl = delta_ik S_lj + F_im C4_mjln F_kn`` as a (3,3,3,3) array."""
        F = np.asarray(F, dtype=float)
        S = self.stress(F)
        C4 = self.C4_tensor_np
        I = np.eye(3)
        A = np.zeros((3, 3, 3, 3), dtype=float)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        geom = I[i, k] * S[l, j]
                        mat = 0.0
                        for m in range(3):
                            for n in range(3):
                                mat += F[i, m] * C4[m, j, l, n] * F[k, n]
                        A[i, j, k, l] = geom + mat
        return A

    @ti.func
    def _C4_ti(self):
        """Return ``_C4_99`` as a kernel-local flat ``R4`` (runtime-indexable, unlike a ti.Matrix constant)."""
        C4 = R4(0.0)
        for i, j, k, l in ti.static(ti.ndrange(3, 3, 3, 3)):
            C4[i * 27 + j * 9 + k * 3 + l] = self._C4_99[i * 3 + j, k * 3 + l]
        return C4

    @ti.func
    def stress_ti(self, F):
        """PK2 stress ``S = C4 : E`` (Taichi)."""
        I = ti.Matrix.identity(self.float_ti, 3)
        E = 0.5 * (F.transpose() @ F - I)
        C4 = self._C4_ti()
        S = ti.Matrix.zero(self.float_ti, 3, 3)
        for i, j in ti.static(ti.ndrange(3, 3)):
            acc = 0.0
            for k, l in ti.static(ti.ndrange(3, 3)):
                acc += C4[i * 27 + j * 9 + k * 3 + l] * E[k, l]
            S[i, j] = acc
        return S

    @ti.func
    def eval_pk1(self, F):
        """PK1 response: ``(P, dP/dF)`` with ``dP_ij/dF_kl = delta_ik S_lj + F_im C4_mjln F_kn`` (R4, ijkl)."""
        S = self.stress_ti(F)
        P = F @ S
        C4 = self._C4_ti()

        dP_dF = R4(0.0)
        for i, j, k, l in ti.ndrange(3, 3, 3, 3):
            val = float(i == k) * S[l, j]
            for m, n in ti.ndrange(3, 3):
                val += F[i, m] * C4[m * 27 + j * 9 + l * 3 + n] * F[k, n]
            dP_dF[i * 27 + j * 9 + k * 3 + l] = val
        return P, dP_dF

    @ti.func
    def eval(self, F):
        """Return PK1 or PK2 per ``stress_measure``; the branch must be static (tangent shapes differ)."""
        if ti.static(self.is_pk1):
            return self.eval_pk1(F)
        else:
            return self.eval_pk2(F)
