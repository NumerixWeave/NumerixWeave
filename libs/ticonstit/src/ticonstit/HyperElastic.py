"""Stateless finite-strain hyperelastic laws: ``HyperElasticNeoHookean``, ``HyperElasticHGO``, ``StVenantKirchhoff``.

Each exposes ``eval_pk1(F) -> (P, A)`` with flat ``A[i*27 + j*9 + k*3 + l] = ∂P_ij/∂F_kl``,
``eval_pk2(F) -> (S, 6×6 Voigt ∂S/∂E)`` with shear columns ×2 (Pattern 2, ``is_eng=2``),
and ``eval(F)`` selecting one at compile time via ``ti.static(self.is_pk1)``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import taichi as ti

from .utils.elastic_tensor import tensor4_to_voigt_pattern2
from .utils.math_utils import R4, R4_contract_R2
from .utils.tensor_spectral import II, I4s, r4_to_voigt6

_VOIGT_INDICES = (
    (0, 0),
    (1, 1),
    (2, 2),
    (0, 1),
    (0, 2),
    (1, 2),
)


def _to_voigt_sym(mat: np.ndarray) -> np.ndarray:
    return np.array(
        [
            mat[0, 0],
            mat[1, 1],
            mat[2, 2],
            mat[0, 1],
            mat[0, 2],
            mat[1, 2],
        ],
        dtype=float,
    )


def _tensor4_to_voigt(C: np.ndarray) -> np.ndarray:
    """6×6 Voigt of a minor-symmetric 4-tensor, shear columns ×2 (multiplies tensorial Voigt strain)."""
    return tensor4_to_voigt_pattern2(C)


@ti.data_oriented
class HyperElasticNeoHookean:
    """Total Lagrangian compressible Neo-Hookean model (isochoric + volumetric split)."""

    # Elastic laws take only F; history-carrying laws (LogStrainJ2) set this True.
    requires_history = False

    def __init__(
        self,
        mu: float,
        kappa: float,
        ti_type=ti.f64,
        stress_measure: Literal["pk1", "pk2"] = "pk1",
    ):
        if mu <= 0.0:
            raise ValueError("mu must be positive.")
        if kappa <= 0.0:
            raise ValueError("kappa must be positive.")
        if stress_measure not in ("pk1", "pk2"):
            raise ValueError("stress_measure must be 'pk1' or 'pk2'.")
        self.mu = float(mu)
        self.kappa = float(kappa)
        self.float_ti = ti_type
        self.stress_measure = stress_measure
        self.is_pk1 = stress_measure == "pk1"

    def energy(self, F: np.ndarray) -> float:
        return self._energy_from_C(F.T @ F)

    def stress(self, F: np.ndarray) -> np.ndarray:
        return self._stress_from_C(F.T @ F)

    def tangent(self, F: np.ndarray) -> np.ndarray:
        return self._tangent_from_C(F.T @ F)

    def stress_voigt(self, F: np.ndarray) -> np.ndarray:
        return _to_voigt_sym(self.stress(F))

    def tangent_voigt(self, F: np.ndarray) -> np.ndarray:
        """6×6 Pattern-2 Voigt of ∂S/∂E."""
        return _tensor4_to_voigt(self.tangent(F))

    def _energy_from_C(self, C: np.ndarray) -> float:
        J = np.sqrt(np.linalg.det(C))
        if J <= 0.0:
            raise ValueError("Jacobian J must be positive.")
        I1 = np.trace(C)
        Jm23 = J ** (-2.0 / 3.0)
        W_iso = 0.5 * self.mu * (Jm23 * I1 - 3.0)
        W_vol = 0.5 * self.kappa * (J - 1.0) ** 2
        return W_iso + W_vol

    def _stress_from_C(self, C: np.ndarray) -> np.ndarray:
        J = np.sqrt(np.linalg.det(C))
        if J <= 0.0:
            raise ValueError("Jacobian J must be positive.")
        C_inv = np.linalg.inv(C)
        I1 = np.trace(C)
        Jm23 = J ** (-2.0 / 3.0)
        I = np.eye(3)
        S_iso = self.mu * Jm23 * (I - (I1 / 3.0) * C_inv)
        S_vol = self.kappa * (J - 1.0) * J * C_inv
        return S_iso + S_vol

    def _tangent_from_C(self, C: np.ndarray) -> np.ndarray:
        J = np.sqrt(np.linalg.det(C))
        if J <= 0.0:
            raise ValueError("Jacobian J must be positive.")
        C_inv = np.linalg.inv(C)
        I1 = np.trace(C)
        I = np.eye(3)
        Jm23 = J ** (-2.0 / 3.0)
        A1 = I1 / 3.0

        dS_dC = np.zeros((3, 3, 3, 3), dtype=float)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        # ∂C⁻¹_ij/∂C_kl, minor-symmetrized for symmetric C
                        dCinv_dC = -0.5 * (C_inv[i, k] * C_inv[l, j] + C_inv[i, l] * C_inv[k, j])
                        term1 = -self.mu * (1.0 / 3.0) * Jm23 * C_inv[k, l] * I[i, j]
                        term2 = self.mu * (1.0 / 3.0) * Jm23 * C_inv[k, l] * A1 * C_inv[i, j]
                        term3 = -self.mu * Jm23 * (1.0 / 3.0) * I[k, l] * C_inv[i, j]
                        term4 = -self.mu * Jm23 * A1 * dCinv_dC
                        B = self.kappa * J * (J - 1.0)
                        term5 = 0.5 * self.kappa * J * (2.0 * J - 1.0) * C_inv[k, l] * C_inv[i, j]
                        term6 = B * dCinv_dC
                        dS_dC[i, j, k, l] = term1 + term2 + term3 + term4 + term5 + term6
        return 2.0 * dS_dC

    @ti.func
    def _kinematics_ti(self, F):
        """``(J, C⁻¹, I1)`` of ``C = FᵀF``."""
        C = F.transpose() @ F
        J = ti.sqrt(C.determinant())
        C_inv = C.inverse()
        I1 = C.trace()
        return J, C_inv, I1

    @ti.func
    def stress_ti(self, F):
        J, C_inv, I1 = self._kinematics_ti(F)
        Jm23 = J ** (-2.0 / 3.0)
        I = ti.Matrix.identity(self.float_ti, 3)
        S_iso = self.mu * Jm23 * (I - (I1 / 3.0) * C_inv)
        S_vol = self.kappa * (J - 1.0) * J * C_inv
        return S_iso + S_vol

    @ti.func
    def tangent_voigt_ti(self, F):
        """6×6 Pattern-2 Voigt of ∂S/∂E (not symmetric as a matrix)."""
        J, C_inv, I1 = self._kinematics_ti(F)
        I = ti.Matrix.identity(self.float_ti, 3)
        Jm23 = J ** (-2.0 / 3.0)
        A1 = I1 / 3.0

        C_voigt = ti.Matrix.zero(self.float_ti, 6, 6)
        # Static for cannot destructure tuples, so (i, j)/(k, l) come from _VOIGT_INDICES.
        for a in ti.static(range(6)):
            i, j = ti.static(_VOIGT_INDICES[a])
            for b in ti.static(range(6)):
                k, l = ti.static(_VOIGT_INDICES[b])
                # ∂C⁻¹_ij/∂C_kl, minor-symmetrized for symmetric C
                dCinv_dC = -0.5 * (C_inv[i, k] * C_inv[l, j] + C_inv[i, l] * C_inv[k, j])
                term1 = -self.mu * (1.0 / 3.0) * Jm23 * C_inv[k, l] * I[i, j]
                term2 = self.mu * (1.0 / 3.0) * Jm23 * C_inv[k, l] * A1 * C_inv[i, j]
                term3 = -self.mu * Jm23 * (1.0 / 3.0) * I[k, l] * C_inv[i, j]
                term4 = -self.mu * Jm23 * A1 * dCinv_dC
                B = self.kappa * J * (J - 1.0)
                term5 = 0.5 * self.kappa * J * (2.0 * J - 1.0) * C_inv[k, l] * C_inv[i, j]
                term6 = B * dCinv_dC
                # Pattern 2: shear columns absorb the (k, l) double-counting factor 2.
                col_weight = 1.0 if ti.static(k == l) else 2.0
                C_voigt[a, b] = col_weight * 2.0 * (term1 + term2 + term3 + term4 + term5 + term6)
        return C_voigt

    def dP_dF(self, F: np.ndarray) -> np.ndarray:
        """NumPy ∂P/∂F, dense ``[i, j, k, l] = ∂P_ij/∂F_kl``: ``δ_ik S_jl + F_im ∂S_mj/∂E_pq ∂E_pq/∂F_kl``."""
        S = self.stress(F)
        dS_dE = self.tangent(F)  # already ∂S/∂E = 2 ∂S/∂C
        I = np.eye(3)
        A = np.zeros((3, 3, 3, 3), dtype=float)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        geom = I[i, k] * S[j, l]
                        mat = 0.0
                        for m in range(3):
                            for p in range(3):
                                for q in range(3):
                                    dE_dF = 0.5 * ((l == p) * F[k, q] + (l == q) * F[k, p])
                                    mat += F[i, m] * dS_dE[m, j, p, q] * dE_dF
                        A[i, j, k, l] = geom + mat
        return A

    @ti.func
    def _dS_dC_ti(self, F):
        """∂S/∂C as a flat R4 (``∂S/∂E = 2 ∂S/∂C``)."""
        J, C_inv, I1 = self._kinematics_ti(F)
        I = ti.Matrix.identity(self.float_ti, 3)
        Jm23 = J ** (-2.0 / 3.0)
        A1 = I1 / 3.0

        dS_dC = R4(0.0)
        for i, j, k, l in ti.ndrange(3, 3, 3, 3):
            dCinv_dC = -0.5 * (C_inv[i, k] * C_inv[l, j] + C_inv[i, l] * C_inv[k, j])
            term1 = -self.mu * (1.0 / 3.0) * Jm23 * C_inv[k, l] * I[i, j]
            term2 = self.mu * (1.0 / 3.0) * Jm23 * C_inv[k, l] * A1 * C_inv[i, j]
            term3 = -self.mu * Jm23 * (1.0 / 3.0) * I[k, l] * C_inv[i, j]
            term4 = -self.mu * Jm23 * A1 * dCinv_dC
            B = self.kappa * J * (J - 1.0)
            term5 = 0.5 * self.kappa * J * (2.0 * J - 1.0) * C_inv[k, l] * C_inv[i, j]
            term6 = B * dCinv_dC
            dS_dC[i * 27 + j * 9 + k * 3 + l] = term1 + term2 + term3 + term4 + term5 + term6
        return dS_dC

    @ti.func
    def eval_pk1(self, F):
        """``(P, ∂P/∂F as R4)`` with ``P = F · S``."""
        S = self.stress_ti(F)
        P = F @ S
        dS_dC = self._dS_dC_ti(F)

        dP_dF = R4(0.0)
        for i, j, k, l in ti.ndrange(3, 3, 3, 3):
            # Geometric term δ_ik S_jl + material term F_im (2 ∂S/∂C)_mjpq ½(δ_lp F_kq + δ_lq F_kp).
            val = float(i == k) * S[j, l]
            for m, p, q in ti.ndrange(3, 3, 3):
                dSmj_dEpq = 2.0 * dS_dC[m * 27 + j * 9 + p * 3 + q]
                dE_dF = 0.5 * (float(l == p) * F[k, q] + float(l == q) * F[k, p])
                val += F[i, m] * dSmj_dEpq * dE_dF
            dP_dF[i * 27 + j * 9 + k * 3 + l] = val
        return P, dP_dF

    @ti.func
    def eval_pk2(self, F):
        """``(S, ∂S/∂E as 6×6 Pattern-2 Voigt)``; the path tifem assembly uses."""
        return self.stress_ti(F), self.tangent_voigt_ti(F)

    @ti.func
    def eval(self, F):
        """PK1 or PK2 pair per ``stress_measure``; the branch must be static (tangent shapes differ)."""
        if ti.static(self.is_pk1):
            return self.eval_pk1(F)
        else:
            return self.eval_pk2(F)


@ti.data_oriented
class HyperElasticHGO:
    """Holzapfel–Gasser–Ogden fibre-reinforced law: Neo-Hookean matrix plus tension-only fibres.

    ``W = W_NH(C) + Σ_i k1_i/(2 k2_i) (exp(k2_i ⟨I4_i − 1⟩₊²) − 1)``, ``I4_i = a_i·C·a_i``.
    Fibres are inert for ``I4 ≤ 1``; the bracket is C¹ not C², so the tangent kinks at
    ``I4 = 1``. Families may be non-orthogonal. Orient either by global-frame ``a0`` or
    by wrapping in ``OrientedModel`` (equivalent).

    Args:
        fibers: one ``{"a0": (3,), "k1": >0, "k2": >0}`` per family; ``a0`` is
            normalised and must be non-zero; at least one family.
    """

    requires_history = False

    def __init__(
        self,
        mu: float,
        kappa: float,
        fibers,
        ti_type=ti.f64,
        stress_measure: Literal["pk1", "pk2"] = "pk1",
    ):
        if mu <= 0.0:
            raise ValueError("mu must be positive.")
        if kappa <= 0.0:
            raise ValueError("kappa must be positive.")
        if stress_measure not in ("pk1", "pk2"):
            raise ValueError("stress_measure must be 'pk1' or 'pk2'.")
        fibers = list(fibers)
        if len(fibers) == 0:
            raise ValueError("HGO requires at least one fibre family.")
        self.mu = float(mu)
        self.kappa = float(kappa)
        self.float_ti = ti_type
        self.stress_measure = stress_measure
        self.is_pk1 = stress_measure == "pk1"

        a0_unit = []
        k1_list = []
        k2_list = []
        for fam in fibers:
            a0 = np.asarray(fam["a0"], dtype=float).reshape(3)
            na = np.linalg.norm(a0)
            if na < 1e-14:
                raise ValueError("fibre direction a0 must be non-zero.")
            k1 = float(fam["k1"])
            k2 = float(fam["k2"])
            if k1 <= 0.0:
                raise ValueError("fibre k1 must be positive.")
            if k2 <= 0.0:
                raise ValueError("fibre k2 must be positive.")
            a0_unit.append(a0 / na)
            k1_list.append(k1)
            k2_list.append(k2)

        self.n_fibers = len(fibers)
        self.a0_np = np.array(a0_unit, dtype=float)  # (N, 3) unit directions
        self.k1_np = np.array(k1_list, dtype=float)
        self.k2_np = np.array(k2_list, dtype=float)
        self._nh_model = HyperElasticNeoHookean(mu=self.mu, kappa=self.kappa, ti_type=ti_type)
        # Structural tensors A_i = a_i ⊗ a_i as compile-time ti.Matrix constants.
        self._A_ti = [ti.Matrix(np.outer(a, a).tolist(), ti_type) for a in self.a0_np]
        self._k1_ti = tuple(k1_list)
        self._k2_ti = tuple(k2_list)

    @staticmethod
    def _fiber_phi_dphi(I4: float, k1: float, k2: float):
        """``(φ, φ') = (∂W_fib/∂I4, ∂²W_fib/∂I4²)``; both exactly zero for ``I4 ≤ 1``."""
        E4 = I4 - 1.0
        if E4 <= 0.0:
            return 0.0, 0.0
        e = np.exp(k2 * E4 * E4)
        phi = k1 * E4 * e
        dphi = k1 * e * (1.0 + 2.0 * k2 * E4 * E4)
        return phi, dphi

    def stress(self, F: np.ndarray) -> np.ndarray:
        """Second Piola–Kirchhoff stress ``S = S_NH + Σ_i 2 φ_i A_i`` (numpy)."""
        F = np.asarray(F, dtype=float)
        C = F.T @ F
        S = self._nh_model.stress(F)
        for a, k1, k2 in zip(self.a0_np, self.k1_np, self.k2_np):
            I4 = float(a @ C @ a)
            phi, _ = self._fiber_phi_dphi(I4, k1, k2)
            if phi != 0.0:
                S = S + 2.0 * phi * np.outer(a, a)
        return S

    def tangent(self, F: np.ndarray) -> np.ndarray:
        """Dense ``∂S/∂E = (∂S/∂E)_NH + Σ_i 4 φ'_i A_i ⊗ A_i`` (numpy)."""
        F = np.asarray(F, dtype=float)
        C = F.T @ F
        dS_dE = self._nh_model.tangent(F)
        for a, k1, k2 in zip(self.a0_np, self.k1_np, self.k2_np):
            I4 = float(a @ C @ a)
            _, dphi = self._fiber_phi_dphi(I4, k1, k2)
            if dphi != 0.0:
                A = np.outer(a, a)
                dS_dE = dS_dE + 4.0 * dphi * np.einsum("ij,kl->ijkl", A, A)
        return dS_dE

    def stress_voigt(self, F: np.ndarray) -> np.ndarray:
        return _to_voigt_sym(self.stress(F))

    def tangent_voigt(self, F: np.ndarray) -> np.ndarray:
        """6×6 Pattern-2 Voigt of ∂S/∂E."""
        return _tensor4_to_voigt(self.tangent(F))

    def dP_dF(self, F: np.ndarray) -> np.ndarray:
        """NumPy ∂P/∂F, same push-forward as :meth:`HyperElasticNeoHookean.dP_dF`."""
        F = np.asarray(F, dtype=float)
        S = self.stress(F)
        dS_dE = self.tangent(F)
        I = np.eye(3)
        A = np.zeros((3, 3, 3, 3), dtype=float)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        geom = I[i, k] * S[j, l]
                        mat = 0.0
                        for m in range(3):
                            for p in range(3):
                                for q in range(3):
                                    dE_dF = 0.5 * ((l == p) * F[k, q] + (l == q) * F[k, p])
                                    mat += F[i, m] * dS_dE[m, j, p, q] * dE_dF
                        A[i, j, k, l] = geom + mat
        return A

    @ti.func
    def _fiber_SC_ti(self, C):
        """Fibre ``(S_fib, ∂S_fib/∂C as R4)`` summed over families: ``2 φ A`` and ``2 φ' A ⊗ A``."""
        S_fib = ti.Matrix.zero(self.float_ti, 3, 3)
        dSdC_fib = R4(0.0)
        for fi in ti.static(range(self.n_fibers)):
            # ``fi`` is a compile-time constant: plain list lookups, no ti.static needed.
            A = self._A_ti[fi]
            k1 = self._k1_ti[fi]
            k2 = self._k2_ti[fi]
            I4 = (A * C).sum()  # = a·C·a
            E4 = I4 - 1.0
            if E4 > 0.0:  # tension only
                e = ti.exp(k2 * E4 * E4)
                phi = k1 * E4 * e
                dphi = k1 * e * (1.0 + 2.0 * k2 * E4 * E4)
                S_fib += 2.0 * phi * A
                for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                    dSdC_fib[i * 27 + j * 9 + k * 3 + l] += 2.0 * dphi * A[i, j] * A[k, l]
        return S_fib, dSdC_fib

    @ti.func
    def stress_ti(self, F):
        """Second Piola–Kirchhoff stress ``S = S_NH + Σ_i 2 φ_i A_i`` (Taichi)."""
        C = F.transpose() @ F
        S = self._nh_model.stress_ti(F)
        S_fib, _ = self._fiber_SC_ti(C)
        return S + S_fib

    @ti.func
    def _dS_dC_ti(self, F):
        """∂S/∂C as a flat R4, Neo-Hookean plus fibre parts."""
        C = F.transpose() @ F
        dS_dC = self._nh_model._dS_dC_ti(F)
        _, dSdC_fib = self._fiber_SC_ti(C)
        return dS_dC + dSdC_fib

    @ti.func
    def tangent_voigt_ti(self, F):
        """6×6 Pattern-2 Voigt of ``∂S/∂E = 2 ∂S/∂C``."""
        dS_dC = self._dS_dC_ti(F)
        return r4_to_voigt6(2.0 * dS_dC)

    @ti.func
    def eval_pk1(self, F):
        """``(P, ∂P/∂F as R4)`` with ``P = F · S``."""
        S = self.stress_ti(F)
        P = F @ S
        dS_dC = self._dS_dC_ti(F)

        dP_dF = R4(0.0)
        for i, j, k, l in ti.ndrange(3, 3, 3, 3):
            val = float(i == k) * S[j, l]
            for m, p, q in ti.ndrange(3, 3, 3):
                dSmj_dEpq = 2.0 * dS_dC[m * 27 + j * 9 + p * 3 + q]
                dE_dF = 0.5 * (float(l == p) * F[k, q] + float(l == q) * F[k, p])
                val += F[i, m] * dSmj_dEpq * dE_dF
            dP_dF[i * 27 + j * 9 + k * 3 + l] = val
        return P, dP_dF

    @ti.func
    def eval_pk2(self, F):
        """``(S, ∂S/∂E as 6×6 Pattern-2 Voigt)``."""
        return self.stress_ti(F), self.tangent_voigt_ti(F)

    @ti.func
    def eval(self, F):
        """PK1 or PK2 pair per ``stress_measure`` (static branch)."""
        if ti.static(self.is_pk1):
            return self.eval_pk1(F)
        else:
            return self.eval_pk2(F)


@ti.data_oriented
class StVenantKirchhoff:
    """St.-Venant–Kirchhoff: ``S = C4 : E``, ``C4 = K II + 2μ (I4s − II/3)``, ``E = ½(FᵀF − I)``.

    Transcribed from GooseFFT ``finite-strain/hyper-elasticity.py`` for golden parity;
    takes bulk ``K`` and shear ``mu`` directly.
    """

    requires_history = False

    def __init__(
        self,
        K: float,
        mu: float,
        ti_type=ti.f64,
        stress_measure: Literal["pk1", "pk2"] = "pk1",
    ):
        if K <= 0.0:
            raise ValueError("K must be positive.")
        if mu <= 0.0:
            raise ValueError("mu must be positive.")
        if stress_measure not in ("pk1", "pk2"):
            raise ValueError("stress_measure must be 'pk1' or 'pk2'.")
        self.K = float(K)
        self.mu = float(mu)
        self.float_ti = ti_type
        self.stress_measure = stress_measure
        self.is_pk1 = stress_measure == "pk1"

    def _C4_numpy(self) -> np.ndarray:
        """Dense constant ``C4`` (numpy)."""
        i = np.eye(3)
        I4 = np.einsum("il,jk->ijkl", i, i)
        I4rt = np.einsum("ik,jl->ijkl", i, i)
        I4s = 0.5 * (I4 + I4rt)
        II = np.einsum("ij,kl->ijkl", i, i)
        return self.K * II + 2.0 * self.mu * (I4s - (1.0 / 3.0) * II)

    def stress(self, F: np.ndarray) -> np.ndarray:
        """Second Piola–Kirchhoff stress ``S = C4 : E`` (numpy)."""
        F = np.asarray(F, dtype=float)
        E = 0.5 * (F.T @ F - np.eye(3))
        C4 = self._C4_numpy()
        return np.einsum("ijkl,kl->ij", C4, E)

    def P(self, F: np.ndarray) -> np.ndarray:
        """First Piola–Kirchhoff stress ``P = F · S`` (numpy)."""
        F = np.asarray(F, dtype=float)
        return F @ self.stress(F)

    def dP_dF(self, F: np.ndarray) -> np.ndarray:
        """NumPy ∂P/∂F: ``δ_ik S_lj + F_im C4_mjln F_kn`` (= GooseFFT ``K4[j, i, k, l]``)."""
        F = np.asarray(F, dtype=float)
        S = self.stress(F)
        C4 = self._C4_numpy()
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
        """Constant ``C4`` as a flat R4."""
        return self.K * II() + 2.0 * self.mu * (I4s() - (1.0 / 3.0) * II())

    @ti.func
    def stress_ti(self, F):
        """``S = C4 : E`` (Taichi)."""
        I = ti.Matrix.identity(self.float_ti, 3)
        E = 0.5 * (F.transpose() @ F - I)
        return R4_contract_R2(self._C4_ti(), E)

    @ti.func
    def eval_pk1(self, F):
        """``(P, ∂P/∂F as R4)``: ``∂P_ij/∂F_kl = δ_ik S_lj + F_im C4_mjln F_kn``."""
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
    def eval_pk2(self, F):
        """``(S, C4 as 6×6 Pattern-2 Voigt)``."""
        return self.stress_ti(F), r4_to_voigt6(self._C4_ti())

    @ti.func
    def eval(self, F):
        """PK1 or PK2 pair per ``stress_measure`` (static branch)."""
        if ti.static(self.is_pk1):
            return self.eval_pk1(F)
        else:
            return self.eval_pk2(F)
