"""Finite-strain Hill (1948) plasticity in log-strain / Hencky form (``LogStrainHill``).

The return map is delegated to the registered ``HenckyAssociativePlasticity`` brick
with a material-frame ``Hill48Criterion``; the Hill metric acts on the Kirchhoff
stress τ in raw tensorial Voigt ``(xx, yy, zz, xy, xz, yz)`` with ``N → xy``,
``M → xz``, ``L → yz``. The wrapper carries the orientation ``R`` by rotating the
kinematics in and the response out. Coefficients ``(½,½,½,³⁄₂,³⁄₂,³⁄₂)`` reduce exactly to ``LogStrainJ2``.
"""

from types import SimpleNamespace
from typing import Literal

import numpy as np
import taichi as ti

from .bricks.behaviour_factory import build_finite_strain_behaviour
from .bricks.hencky_anisotropic import (
    HenckyAssociativePlasticityBlock,  # noqa: F401 (import side effect: registers the brick)
)
from .criteria import Hill48Criterion

# Same hardening carrier as LogStrainJ2, so the J2 limit agrees bit-for-bit.
from .LogStrainJ2 import _LinearIsotropicHardening
from .Stress_models.HillPlasticity import hill_P_tensor_np
from .utils.elastic_tensor import VOIGT_INDICES
from .utils.math_utils import R4_rotate
from .utils.tensor_spectral import pk2_pullback

_FINITE_STRAIN_BEHAVIOUR_NAME = "HenckyAssociativePlasticity"

# Tight local-Newton controls, needed to hold 1e-9 parity with the Hencky Hill oracle.
_LOCAL_MAX_ITER = 60
_LOCAL_REL_TOL = 1.0e-12
_LOCAL_ABS_TOL = 1.0e-12


@ti.data_oriented
class LogStrainHill:
    """Log-strain (Hencky) Hill elasto-plasticity; the caller owns the per-point ``be``/``ep`` history.

    Args:
        H: linear hardening modulus, ``R(p) = tauy0 + H p``.
        tauy0: initial yield stress in the Kirchhoff measure.
        coeffs: Hill ``(F, G, H, L, M, N)`` in the material frame.
        R: material→global proper rotation (default identity).
    """

    # eval* take (F, F_t, be_t, ep_t) and return (stress, tangent, be_new, ep_new).
    requires_history = True

    def __init__(
        self,
        K: float,
        mu: float,
        H: float,
        tauy0: float,
        coeffs,
        R=None,
        ti_type=ti.f64,
        stress_measure: Literal["pk1", "pk2"] = "pk1",
    ):
        if K <= 0.0:
            raise ValueError("K must be positive.")
        if mu <= 0.0:
            raise ValueError("mu must be positive.")
        if H < 0.0:
            raise ValueError("H must be non-negative.")
        if tauy0 <= 0.0:
            raise ValueError("tauy0 must be positive.")
        if stress_measure not in ("pk1", "pk2"):
            raise ValueError("stress_measure must be 'pk1' or 'pk2'.")
        self.K = float(K)
        self.mu = float(mu)
        self.H = float(H)
        self.tauy0 = float(tauy0)
        self.coeffs = tuple(float(c) for c in coeffs)
        self.float_ti = ti_type
        self.stress_measure = stress_measure
        self.is_pk1 = stress_measure == "pk1"

        # Global-frame Hill metric, used by ``constitutive_numpy`` and exposed as ``P6``.
        if R is None:
            Rmat = np.eye(3)
        else:
            Rmat = np.asarray(R, dtype=float)
            from .Stress_models.ElasticAnisotropic import _validate_rotation

            _validate_rotation(Rmat)  # proper rotation: RᵀR=I, det=+1
            Rmat = Rmat.copy()
        self.R = Rmat
        P_mat = hill_P_tensor_np(*self.coeffs)
        P_glob = np.einsum("im,jn,ko,lp,mnop->ijkl", Rmat, Rmat, Rmat, Rmat, P_mat)
        self._P_np = P_glob

        # Raw 6×6 component matrix P6[a, b] = P_ijkl (no shear doubling); not used by the Taichi path.
        P6_np = np.zeros((6, 6), dtype=float)
        for a, (i, j) in enumerate(VOIGT_INDICES):
            for b, (k, l) in enumerate(VOIGT_INDICES):
                P6_np[a, b] = P_glob[i, j, k, l]
        mat6 = ti.types.matrix(6, 6, self.float_ti)
        self.P6 = mat6(P6_np)
        self.mat6 = mat6

        matrix3 = ti.types.matrix(3, 3, self.float_ti)
        self._R_ti = matrix3(Rmat)

        # Always PK1: the wrapper does its own PK2 pull-back.
        self._behaviour = build_finite_strain_behaviour(
            {
                "model": _FINITE_STRAIN_BEHAVIOUR_NAME,
                "K": self.K,
                "mu": self.mu,
                "stress_measure": "pk1",
                "max_iter": _LOCAL_MAX_ITER,
                "rel_tol": _LOCAL_REL_TOL,
                "abs_tol": _LOCAL_ABS_TOL,
            },
            criterion=Hill48Criterion(self.coeffs, ti_type),
            hardening=_LinearIsotropicHardening(self.tauy0, self.H, ti_type),
            context=SimpleNamespace(ti_type=ti_type),
        )

    def constitutive_numpy(self, F, F_t, be_t, ep_t):
        """Taichi-free reference update ``(P, dPdF, be, ep)``, ``dPdF[i, j, k, l] = ∂P_ij/∂F_kl``."""
        i = np.eye(3)
        I4rt_np = np.einsum("ik,jl->ijkl", i, i)
        I4_np = np.einsum("il,jk->ijkl", i, i)
        I4s_np = 0.5 * (I4rt_np + I4_np)
        II_np = np.einsum("ij,kl->ijkl", i, i)
        K, mu, H, tauy0 = self.K, self.mu, self.H, self.tauy0
        P_hill = self._P_np
        F = np.asarray(F, dtype=float)
        F_t = np.asarray(F_t, dtype=float)
        be_t = np.asarray(be_t, dtype=float)
        ep_t = float(ep_t)
        sym = VOIGT_INDICES

        def spec(A):
            # eigh, not eig: eig's eigenbasis is not orthonormal on repeated
            # eigenvalues. see lesson L127
            return np.linalg.eigh(0.5 * (A + A.T))

        def ln2(A):
            vals, vecs = spec(A)
            return sum(np.log(vals[k]) * np.outer(vecs[:, k], vecs[:, k]) for k in range(3))

        def exp2(A):
            vals, vecs = spec(A)
            return sum(np.exp(vals[k]) * np.outer(vecs[:, k], vecs[:, k]) for k in range(3))

        def dln2_d2(A):
            vals, vecs = spec(A)
            K4 = np.zeros((3, 3, 3, 3))
            for m in range(3):
                for n in range(3):
                    lm, ln_ = vals[m], vals[n]
                    if abs(ln_ - lm) < 1e-6 * max(abs(lm), abs(ln_)):
                        gc = 1.0 / (0.5 * (lm + ln_))
                    else:
                        gc = (np.log(ln_) - np.log(lm)) / (ln_ - lm)
                    vmn = np.outer(vecs[:, m], vecs[:, n])
                    K4 = K4 + gc * np.einsum("ij,kl->ijkl", vmn, vmn)
            return K4

        def t2v(T):
            return np.array([T[a, b] for (a, b) in sym])

        def v2t(v):
            T = np.zeros((3, 3))
            for a, (p, q) in enumerate(sym):
                T[p, q] = v[a]
                T[q, p] = v[a]
            return T

        def t4_to_m6raw(C4):
            M = np.zeros((6, 6))
            for a, (p, q) in enumerate(sym):
                for b, (k, l) in enumerate(sym):
                    M[a, b] = C4[p, q, k, l]
            return M

        C4e = K * II_np + 2.0 * mu * (I4s_np - II_np / 3.0)
        Cbar = 0.5 * C4e
        W = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

        def seq_of(tau):
            return float(np.sqrt(max(np.einsum("ij,ijkl,kl->", tau, P_hill, tau), 1e-300)))

        Finv = np.linalg.inv(F)
        Fdelta = F @ np.linalg.inv(F_t)
        be_s = Fdelta @ be_t @ Fdelta.T
        lnbe_s = ln2(be_s)
        tau_s = np.einsum("ijkl,kl->ij", Cbar, lnbe_s)
        seq_tr = seq_of(tau_s)
        R0 = tauy0 + H * ep_t
        f_tr = seq_tr - R0

        Cbar6 = t4_to_m6raw(Cbar)
        P6 = t4_to_m6raw(P_hill)
        I4s_comp = t4_to_m6raw(I4s_np)  # 0.5 on the shear diagonal

        tau = tau_s.copy()
        dgamma = 0.0
        plastic = 0
        if f_tr > 1e-12 * max(R0, 1.0):
            plastic = 1
            for _ in range(50):
                seq = seq_of(tau)
                Ptau = np.einsum("ijkl,kl->ij", P_hill, tau)
                r = Ptau / seq
                Rp = tauy0 + H * (ep_t + dgamma)
                Cbar_r = np.einsum("ijkl,kl->ij", Cbar, r)
                Rtau = tau - tau_s + 2.0 * dgamma * Cbar_r
                fres = seq - Rp
                r_v = t2v(r)
                Wr = W @ r_v  # ∂σ_eq/∂τ covector
                dr6 = (P6 - np.outer(r_v, r_v)) / seq  # ∂r/∂τ components
                # ∂Rτ/∂τ as a raw operator: component(I4s + 2Δγ Cbar:∂r/∂τ) · W.
                A = (I4s_comp + 2.0 * dgamma * (Cbar6 @ W @ dr6)) @ W
                b = 2.0 * t2v(Cbar_r)  # ∂Rτ/∂Δγ
                c = Wr
                Kmat = np.zeros((7, 7))
                Kmat[:6, :6] = A
                Kmat[:6, 6] = b
                Kmat[6, :6] = c
                Kmat[6, 6] = -H
                rhs = np.concatenate([-t2v(Rtau), [-fres]])
                sol = np.linalg.solve(Kmat, rhs)
                tau = tau + v2t(sol[:6])
                dgamma = dgamma + sol[6]
                if (
                    np.linalg.norm(v2t(sol[:6])) <= 1e-12 * max(seq_tr, 1.0)
                    and abs(sol[6]) <= 1e-12
                ):
                    break

        ep = ep_t + dgamma
        r_final = (
            np.einsum("ijkl,kl->ij", P_hill, tau) / seq_of(tau) if plastic else np.zeros((3, 3))
        )
        lnbe = lnbe_s - 2.0 * dgamma * r_final
        be = exp2(lnbe)
        P = tau @ Finv.T

        # C4ep = ∂τ/∂lnbe_s column-by-column from the full 7×7 Jacobian with RHS
        # [Cbar6[:, j]; 0]; not a Schur elimination, which would divide by H (H = 0 allowed).
        if plastic:
            seq = seq_of(tau)
            Ptau = np.einsum("ijkl,kl->ij", P_hill, tau)
            r = Ptau / seq
            r_v = t2v(r)
            dr6 = (P6 - np.outer(r_v, r_v)) / seq
            Wr = W @ r_v
            A = (I4s_comp + 2.0 * dgamma * (Cbar6 @ W @ dr6)) @ W
            b = 2.0 * t2v(np.einsum("ijkl,kl->ij", Cbar, r))
            Kmat = np.zeros((7, 7))
            Kmat[:6, :6] = A
            Kmat[:6, 6] = b
            Kmat[6, :6] = Wr
            Kmat[6, 6] = -H
            Cep6 = np.zeros((6, 6))
            for jcol in range(6):
                rhs = np.zeros(7)
                rhs[:6] = Cbar6[:, jcol]
                sol = np.linalg.solve(Kmat, rhs)
                Cep6[:, jcol] = sol[:6]
            C4ep = np.zeros((3, 3, 3, 3))
            for a, (p, q) in enumerate(sym):
                for bb, (k, l) in enumerate(sym):
                    v = Cep6[a, bb]
                    C4ep[p, q, k, l] = v
                    C4ep[q, p, k, l] = v
                    C4ep[p, q, l, k] = v
                    C4ep[q, p, l, k] = v
        else:
            C4ep = Cbar

        dlnbe4_s = dln2_d2(be_s)
        dbe4_s = 2.0 * np.einsum("ijkl,lm->ijkm", I4s_np, be_s)
        K4 = np.einsum("ijkl,lkmn->ijmn", C4ep, np.einsum("ijkl,lkmn->ijmn", dlnbe4_s, dbe4_s))
        K4 = np.einsum("ijkl,lm->ijkm", -I4rt_np, tau) + K4
        K4 = np.einsum("ij,jkmn->ikmn", Finv, K4)
        K4 = np.einsum("ijkl,lm->ijkm", K4, Finv.T)
        dPdF = np.einsum("jikl->ijkl", K4)
        return P, dPdF, be, ep

    @ti.func
    def _eval_pk1_global(self, F, F_t, be_t, ep_t):
        """Global-frame ``(P, ∂P/∂F as R4, be_new, ep_new)``: rotate ``X_mat = Rᵀ X R``, call the brick, rotate back."""
        R = self._R_ti
        Rt = R.transpose()
        F_m = Rt @ F @ R
        Ft_m = Rt @ F_t @ R
        bet_m = Rt @ be_t @ R
        P_m, dPdF_m, be_m, ep_new = self._behaviour.eval_pk1(
            F_m, Ft_m, bet_m, ep_t, self._behaviour.criterion_params[None]
        )
        P = R @ P_m @ Rt
        be_new = R @ be_m @ Rt
        dPdF = R4_rotate(dPdF_m, R)
        return P, dPdF, be_new, ep_new

    @ti.func
    def eval_pk1(self, F, F_t, be_t, ep_t):
        """``(P, ∂P/∂F as R4, be_new, ep_new)``; flat ``[i*27 + j*9 + k*3 + l] = ∂P_ij/∂F_kl``."""
        return self._eval_pk1_global(F, F_t, be_t, ep_t)

    @ti.func
    def eval_pk1_converged(self, F, F_t, be_t, ep_t):
        """``eval_pk1`` plus the brick's ``converged`` (1: admissible kinematics, converged local
        return, finite result); the same values as ``eval_pk1``."""
        R = self._R_ti
        Rt = R.transpose()
        (
            P_m,
            dPdF_m,
            be_m,
            ep_new,
            _tau_m,
            _dgamma,
            _iterations,
            converged,
            _plastic,
        ) = self._behaviour.eval_pk1_state_diagnostics(
            self._behaviour._default_state(Rt @ F @ R, Rt @ F_t @ R, Rt @ be_t @ R, ep_t),
            self._behaviour.criterion_params[None],
        )
        return R @ P_m @ Rt, R4_rotate(dPdF_m, R), R @ be_m @ Rt, ep_new, converged

    @ti.func
    def eval_pk2(self, F, F_t, be_t, ep_t):
        """``(S, ∂S/∂E as 6×6 Voigt, be_new, ep_new)``, pulled back from the PK1 tangent.

        Inverts ``𝔸_ijkl = δ_ik S_lj + F_iM F_kQ ℂ_MjlQ`` for ``ℂ = ∂S/∂E``.
        """
        P, dPdF, be_new, ep_new = self._eval_pk1_global(F, F_t, be_t, ep_t)
        S, Cv = pk2_pullback(P, dPdF, F)
        return S, Cv, be_new, ep_new

    # Each entry below rotates exactly once, as in _eval_pk1_global; S = F⁻¹ P is
    # formed in the global frame after the push-back.
    @ti.func
    def _eval_pk1_stress_global(self, F, F_t, be_t, ep_t):
        """Global-frame ``(P, be, ep, τ, Δγ, iterations, converged, plastic)`` and the material-frame
        trial vector; builds no tangent."""

        R = self._R_ti
        Rt = R.transpose()
        F_m = Rt @ F @ R
        Ft_m = Rt @ F_t @ R
        bet_m = Rt @ be_t @ R
        (
            P_m,
            be_m,
            ep_new,
            tau_m,
            dgamma,
            iterations,
            converged,
            plastic,
            trial,
        ) = self._behaviour.eval_pk1_stress_diagnostics(
            F_m, Ft_m, bet_m, ep_t, self._behaviour.criterion_params[None], True
        )
        P = R @ P_m @ Rt
        be_new = R @ be_m @ Rt
        tau = R @ tau_m @ Rt
        return P, be_new, ep_new, tau, dgamma, iterations, converged, plastic, trial

    @ti.func
    def eval_pk1_stress(self, F, F_t, be_t, ep_t):
        """Tangent-free ``(P, be_new, ep_new)``; cannot report failure — production uses the diagnostics entry."""

        P, be_new, ep_new, _tau, _dg, _it, _cv, _pl, _trial = self._eval_pk1_stress_global(
            F, F_t, be_t, ep_t
        )
        return P, be_new, ep_new

    @ti.func
    def eval_pk1_stress_diagnostics(self, F, F_t, be_t, ep_t):
        """Tangent-free ``(P, be_new, ep_new, τ, Δγ, iterations, converged, plastic)``."""

        P, be_new, ep_new, tau, dgamma, iterations, converged, plastic, _trial = (
            self._eval_pk1_stress_global(F, F_t, be_t, ep_t)
        )
        return P, be_new, ep_new, tau, dgamma, iterations, converged, plastic

    @ti.func
    def eval_pk2_stress_diagnostics(self, F, F_t, be_t, ep_t, with_trial: ti.template() = False):
        """Tangent-free ``(S, be, ep, converged, plastic)`` for explicit residual assembly.

        ``S`` is formed only when converged, and a non-finite ``S`` clears ``converged``.
        ``with_trial`` appends the trial vector that :meth:`certify_returned_pk2_stress` takes.
        """

        P, be_new, ep_new, _tau, _dg, _it, converged, plastic, trial = self._eval_pk1_stress_global(
            F, F_t, be_t, ep_t
        )
        S = ti.Matrix.zero(self.float_ti, 3, 3)
        reported = converged
        if converged == 1:
            S = F.inverse() @ P
            if self._behaviour._finite_output_matrix(S) == 0:
                reported = ti.cast(0, ti.i32)
        if ti.static(with_trial):
            return S, be_new, ep_new, reported, plastic, trial
        else:
            return S, be_new, ep_new, reported, plastic

    @ti.func
    def eval_pk2_diagnostics(self, F, F_t, be_t, ep_t, with_trial: ti.template() = False):
        """``(S, ∂S/∂E as 6×6 Voigt, be, ep, converged, plastic)``; the stiffness-assembly entry.

        ``with_trial`` appends the trial vector that :meth:`certify_returned_pk2_stress` takes.
        """

        R = self._R_ti
        Rt = R.transpose()
        F_m = Rt @ F @ R
        Ft_m = Rt @ F_t @ R
        bet_m = Rt @ be_t @ R
        (
            P_m,
            dPdF_m,
            be_m,
            ep_new,
            _tau_m,
            _dgamma,
            _iterations,
            converged,
            plastic,
            trial,
        ) = self._behaviour.eval_pk1_state_diagnostics(
            self._behaviour._default_state(F_m, Ft_m, bet_m, ep_t),
            self._behaviour.criterion_params[None],
            True,
        )
        P = R @ P_m @ Rt
        be_new = R @ be_m @ Rt
        dPdF = R4_rotate(dPdF_m, R)
        S, Cv = pk2_pullback(P, dPdF, F)
        if ti.static(with_trial):
            return S, Cv, be_new, ep_new, converged, plastic, trial
        else:
            return S, Cv, be_new, ep_new, converged, plastic

    @ti.func
    def eval_pk1_diagnostics(self, F, F_t, be_t, ep_t, with_trial: ti.template() = False):
        """``(S, ∂P/∂F as R4, be, ep, converged, plastic)``; the stiffness entry of the PK1 tangent path.

        One return map: ``S = F⁻¹ P`` feeds the internal force and the unsymmetric PK1
        tangent feeds ``grad(N)ᵀ 𝔸 grad(N)`` (tifem ``tl_tangent='exact'``), with no Voigt
        pull-back. Same verdict as :meth:`eval_pk2_diagnostics`.
        ``with_trial`` appends the trial vector that :meth:`certify_returned_pk2_stress` takes.
        """

        R = self._R_ti
        Rt = R.transpose()
        F_m = Rt @ F @ R
        Ft_m = Rt @ F_t @ R
        bet_m = Rt @ be_t @ R
        (
            P_m,
            dPdF_m,
            be_m,
            ep_new,
            _tau_m,
            _dgamma,
            _iterations,
            converged,
            plastic,
            trial,
        ) = self._behaviour.eval_pk1_state_diagnostics(
            self._behaviour._default_state(F_m, Ft_m, bet_m, ep_t),
            self._behaviour.criterion_params[None],
            True,
        )
        P = R @ P_m @ Rt
        be_new = R @ be_m @ Rt
        dPdF = R4_rotate(dPdF_m, R)
        S = F.inverse() @ P
        if ti.static(with_trial):
            return S, dPdF, be_new, ep_new, converged, plastic, trial
        else:
            return S, dPdF, be_new, ep_new, converged, plastic

    @ti.func
    def certify_pk2_stress_diagnostics(
        self, F, F_t, be_t, ep_t, S_candidate, be_candidate, ep_candidate
    ):
        """Certify a global-frame PK2 candidate without Newton iterations.

        Returns ``(accepted, plastic, reason, metrics)``: ``reason`` is the ``CERT_*``
        bitmask, ``metrics`` indexed by ``CERT_METRIC_NAMES``. ``P = F S`` is formed
        in the global frame, then rotated to the material frame.
        """

        R = self._R_ti
        Rt = R.transpose()
        F_m = Rt @ F @ R
        Ft_m = Rt @ F_t @ R
        bet_m = Rt @ be_t @ R
        P_candidate = F @ S_candidate
        Pm_candidate = Rt @ P_candidate @ R
        bem_candidate = Rt @ be_candidate @ R
        return self._behaviour.certify_pk1_stress(
            F_m,
            Ft_m,
            bet_m,
            ep_t,
            Pm_candidate,
            bem_candidate,
            ep_candidate,
            self._behaviour.criterion_params[None],
        )

    @ti.func
    def certify_returned_pk2_stress(
        self, F, F_t, be_t, ep_t, trial, S_candidate, be_candidate, ep_candidate
    ):
        """:meth:`certify_pk2_stress_diagnostics` for a state returned with its ``trial`` vector.

        Reuses the solver's trial state, so its allowance for round-off is much smaller.
        """

        R = self._R_ti
        Rt = R.transpose()
        return self._behaviour.certify_returned_pk1_stress(
            Rt @ F @ R,
            Rt @ F_t @ R,
            Rt @ be_t @ R,
            ep_t,
            trial,
            Rt @ (F @ S_candidate) @ R,
            Rt @ be_candidate @ R,
            ep_candidate,
            self._behaviour.criterion_params[None],
        )

    @ti.func
    def eval(self, F, F_t, be_t, ep_t):
        """PK1 or PK2 four-tuple per ``stress_measure`` (static branch: tangent shapes differ)."""
        if ti.static(self.is_pk1):
            return self.eval_pk1(F, F_t, be_t, ep_t)
        else:
            return self.eval_pk2(F, F_t, be_t, ep_t)
