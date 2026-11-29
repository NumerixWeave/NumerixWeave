"""``OrientedModel``: rotate-in / rotate-out material orientation for any finite-strain law.

``R`` maps material -> global and is constant under Total Lagrangian. PK1 tangents are
flat R4 with index ``i*27 + j*9 + k*3 + l`` = ``dP_ij/dF_kl``; PK2 tangents are Pattern-2
6x6 (shear columns x2). Tangents are always rotated as 4-tensors, never as 6x6 matrices.
"""

from __future__ import annotations

import numpy as np
import taichi as ti

from .Stress_models.ElasticAnisotropic import _validate_rotation, rotate_voigt_stiffness
from .utils.math_utils import R2, R4_rotate
from .utils.tensor_spectral import r4_to_voigt6, voigt6_to_r4

__all__ = ["OrientedModel"]


@ti.data_oriented
class OrientedModel:
    """Rotate-in / rotate-out decorator for a stateless material-frame model.

    Args:
        base: model exposing ``@ti.func eval_pk1(F) -> (P, R4)`` and
            ``eval_pk2(F) -> (S, 6x6 Pattern-2)``, called unmodified in its own frame.
        R: proper rotation (material -> global); identity by default.

    Raises:
        NotImplementedError: ``base.requires_history`` is true.
    """

    def __init__(self, base, R=None, ti_type=ti.f64):
        self.base = base
        self.float_ti = ti_type

        R_np = np.eye(3) if R is None else np.asarray(R, dtype=float)
        _validate_rotation(R_np)
        self.R_np = R_np
        self.R = R2(R_np.tolist())

        # Only F is threaded through, so a history-dependent base would get stale state.
        if getattr(base, "requires_history", False):
            raise NotImplementedError(
                "OrientedModel wraps only the stateless finite-strain interface "
                "(eval_pk1/eval_pk2).  History-dependent bases (e.g. finite-strain "
                "Hill) need history-aware rotate-in/out — not yet implemented."
            )
        self.requires_history = False
        self.stress_measure = getattr(base, "stress_measure", "pk1")
        self.is_pk1 = getattr(base, "is_pk1", self.stress_measure == "pk1")

        self.is_linear_elastic = _detect_linear_elastic(base)

    def rotated_stiffness_voigt(self, C_voigt_material: np.ndarray) -> np.ndarray:
        """Rotate a constant material-frame Pattern-1 (tensorial) 6x6 stiffness to the global frame.

        Equivalent to the per-call rotation for a linear-elastic base, done once on the host.
        """
        return rotate_voigt_stiffness(np.asarray(C_voigt_material, dtype=float), self.R_np)

    @ti.func
    def eval_pk1(self, F):
        """Global ``(P, dP/dF as R4)``: ``P = R P_mat R^T`` with ``P_mat`` at ``F_mat = R^T F R``."""
        F_mat = self.R.transpose() @ F @ self.R
        P_mat, A_mat = self.base.eval_pk1(F_mat)
        P = self.R @ P_mat @ self.R.transpose()
        A = R4_rotate(A_mat, self.R)
        return P, A

    @ti.func
    def eval_pk2(self, F):
        """Global ``(S, dS/dE as Pattern-2 6x6)``; the tangent is lifted to R4, rotated, re-projected."""
        F_mat = self.R.transpose() @ F @ self.R
        S_mat, C6_mat = self.base.eval_pk2(F_mat)
        S = self.R @ S_mat @ self.R.transpose()
        C_mat_r4 = voigt6_to_r4(C6_mat)
        C_r4 = R4_rotate(C_mat_r4, self.R)
        C6 = r4_to_voigt6(C_r4)
        return S, C6

    @ti.func
    def eval(self, F):
        """PK1 or PK2 per the base's ``is_pk1``; the branch must be static (tangent shapes differ)."""
        if ti.static(self.is_pk1):
            return self.eval_pk1(F)
        else:
            return self.eval_pk2(F)


def _detect_linear_elastic(base) -> bool:
    """True when ``base`` has a constant PK2 tangent ``dS/dE`` (flag or known class name).

    Says nothing about PK1: St. Venant-Kirchhoff's ``dP/dF`` is not constant.
    """
    explicit = getattr(base, "is_linear_elastic", None)
    if explicit is not None:
        return bool(explicit)
    return type(base).__name__ in ("StVenantKirchhoff", "ElasticAnisotropic")
