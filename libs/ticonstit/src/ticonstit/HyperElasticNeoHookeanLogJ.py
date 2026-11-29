"""Compressible Neo-Hookean with a log-``J`` volumetric term (``HyperElasticNeoHookeanLogJ``).

``W = (λ/2)(ln J)² − μ ln J + (μ/2)(F:F − 3)``, ``P = μF + (λ ln J − μ)F⁻ᵀ``; a different
material from the isochoric/volumetric ``HyperElasticNeoHookean``. Stateless, PK1 only;
``A_flat81[i·27 + j·9 + k·3 + l] = ∂P_iJ/∂F_kL`` (no minor symmetry). No
``from __future__ import annotations``: it breaks ``ti.template()`` kernels.
"""

from typing import Literal

import numpy as np
import taichi as ti

from .utils.elastic_tensor import lame_from_Ev
from .utils.math_utils import R4

MODEL_NAME = "neo_hookean_logj"


@ti.data_oriented
class HyperElasticNeoHookeanLogJ:
    """Compressible Neo-Hookean with the log-``J`` volumetric term.

    Args:
        lam, mu: Lamé parameters (Pa); ``mu > 0`` and ``lam + 2 mu > 0``.
        ti_type: accepted for builder uniformity; the law is f64-only.
    """

    requires_history = False

    model_name = MODEL_NAME

    def __init__(
        self,
        lam: float,
        mu: float,
        ti_type=ti.f64,
        stress_measure: Literal["pk1"] = "pk1",
    ):
        lam_f = float(lam)
        mu_f = float(mu)
        if not np.isfinite(lam_f) or not np.isfinite(mu_f):
            raise ValueError(f"lam and mu must be finite; got lam={lam}, mu={mu}.")
        if mu_f <= 0.0:
            raise ValueError(f"mu must be positive; got {mu}.")
        # λ + 2μ is the P-wave modulus and the local solver's stress scale.
        if lam_f + 2.0 * mu_f <= 0.0:
            raise ValueError(
                f"lam + 2*mu must be positive (P-wave modulus); got lam={lam}, mu={mu}."
            )
        if stress_measure != "pk1":
            raise ValueError(
                "HyperElasticNeoHookeanLogJ defines the PK1 measure only; "
                f"got stress_measure={stress_measure!r}."
            )
        self.lam = lam_f
        self.mu = mu_f
        self.float_ti = ti_type
        self.stress_measure = stress_measure
        # For ``ti.static(self.is_pk1)`` dispatch shared with the other finite-strain laws.
        self.is_pk1 = True

    @classmethod
    def from_E_nu(
        cls,
        E: float,
        nu: float,
        ti_type=ti.f64,
        stress_measure: Literal["pk1"] = "pk1",
    ) -> "HyperElasticNeoHookeanLogJ":
        """Build from ``(E, ν)`` via ``lame_from_Ev``."""
        lam, mu = lame_from_Ev(E, nu)
        return cls(lam=lam, mu=mu, ti_type=ti_type, stress_measure=stress_measure)

    def reference_stress_scale(self) -> float:
        """``σ₀ = λ + 2μ``, the per-law reference stress scale."""
        return self.lam + 2.0 * self.mu

    @staticmethod
    def _kinematics(F: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """``(F, ln J, F⁻ᵀ)``; raises on non-finite F or ``det F <= 0`` (the Taichi twin yields NaN)."""
        F_arr = np.asarray(F, dtype=np.float64).reshape(3, 3)
        if not np.all(np.isfinite(F_arr)):
            raise ValueError("F must be finite.")
        J = float(np.linalg.det(F_arr))
        if J <= 0.0:
            raise ValueError(f"det F must be positive; got {J!r}.")
        return F_arr, float(np.log(J)), np.linalg.inv(F_arr).T

    def energy(self, F: np.ndarray) -> float:
        """``W = (λ/2)(ln J)² − μ ln J + (μ/2)(F : F − 3)`` ."""
        F_arr, ln_J, _ = self._kinematics(F)
        return float(
            0.5 * self.lam * ln_J * ln_J
            - self.mu * ln_J
            + 0.5 * self.mu * (float(np.tensordot(F_arr, F_arr, axes=2)) - 3.0)
        )

    def stress_pk1(self, F: np.ndarray) -> np.ndarray:
        """``P = μ F + (λ ln J − μ) F⁻ᵀ`` , as a 3×3 array."""
        F_arr, ln_J, F_invT = self._kinematics(F)
        return self.mu * F_arr + (self.lam * ln_J - self.mu) * F_invT

    def tangent_pk1(self, F: np.ndarray) -> np.ndarray:
        """``A_iJkL = ∂P_iJ/∂F_kL`` , as a dense 3×3×3×3 array."""
        _, ln_J, F_invT = self._kinematics(F)
        coeff = self.lam * ln_J - self.mu
        eye = np.eye(3)
        return (
            self.mu * np.einsum("ik,jl->ijkl", eye, eye)
            + self.lam * np.einsum("ij,kl->ijkl", F_invT, F_invT)
            - coeff * np.einsum("il,kj->ijkl", F_invT, F_invT)
        )

    def tangent_pk1_flat81(self, F: np.ndarray) -> np.ndarray:
        """:meth:`tangent_pk1` flattened as ``i·27 + j·9 + k·3 + l``."""
        return np.ascontiguousarray(self.tangent_pk1(F)).reshape(81)

    @ti.func
    def _kinematics_ti(self, F):
        """``(ln J, F⁻ᵀ)``. No validation — see :meth:`_kinematics`."""
        J = F.determinant()
        return ti.log(J), F.inverse().transpose()

    @ti.func
    def stress_pk1_ti(self, F):
        """``P = μ F + (λ ln J − μ) F⁻ᵀ``."""
        ln_J, F_invT = self._kinematics_ti(F)
        return self.mu * F + (self.lam * ln_J - self.mu) * F_invT

    @ti.func
    def eval_pk1(self, F):
        """``(P, A_flat81)``; ``R4_contract_R2(A, δF)`` gives ``δP``."""
        ln_J, F_invT = self._kinematics_ti(F)
        coeff = self.lam * ln_J - self.mu
        P = self.mu * F + coeff * F_invT

        A = R4(0.0)
        for i, j, k, l in ti.ndrange(3, 3, 3, 3):
            A[i * 27 + j * 9 + k * 3 + l] = (
                self.mu * float(i == k) * float(j == l)
                + self.lam * F_invT[i, j] * F_invT[k, l]
                - coeff * F_invT[i, l] * F_invT[k, j]
            )
        return P, A

    @ti.func
    def eval(self, F):
        """Primary finite-strain entry point — PK1 only for this law."""
        return self.eval_pk1(F)
