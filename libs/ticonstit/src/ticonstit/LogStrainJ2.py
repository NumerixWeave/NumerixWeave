"""Finite-strain log-strain (Hencky) J2 plasticity with linear hardening (``LogStrainJ2``).

The return map is delegated to the registered ``HenckyAssociativePlasticity`` brick
with ``J2Criterion``; ``constitutive_numpy`` is a Taichi-free GooseFFT-parity twin.
The law is isotropic and carries no orientation.
"""

from types import SimpleNamespace
from typing import Literal

import numpy as np
import taichi as ti

from .bricks.behaviour_factory import build_finite_strain_behaviour
from .bricks.hencky_anisotropic import (
    HenckyAssociativePlasticityBlock,  # noqa: F401 (import side effect: registers the brick)
)
from .criteria import J2Criterion
from .utils.tensor_spectral import pk2_pullback

_FINITE_STRAIN_BEHAVIOUR_NAME = "HenckyAssociativePlasticity"

# Tight local-Newton controls: the J2 return converges in 1-2 steps to ~1e-14 of
# the GooseFFT closed form (1e-10 parity required).
_LOCAL_MAX_ITER = 60
_LOCAL_REL_TOL = 1.0e-12
_LOCAL_ABS_TOL = 1.0e-12


@ti.data_oriented
class _LinearIsotropicHardening:
    """Linear isotropic hardening ``σ_y(p) = τy0 + H p`` for the Hencky brick (INV-IMP-4).

    Implements the device hardening contract (``eval_components``, ``static_yield``,
    ``get_dR/get_dH/get_dQ``); rate and temperature factors are identically 1.
    """

    def __init__(self, tauy0, H, ti_type=ti.f64):
        self.sigma0 = float(tauy0)
        self.modulus = float(H)
        self.float_ti = ti_type

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        value = yield_scale * (self.sigma0 + self.modulus * peeq)
        slope = yield_scale * self.modulus
        zero = peeq - peeq
        one = zero + 1.0
        return value, one, one, slope, zero, zero

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            yield_scale * (self.sigma0 + self.modulus * peeq),
            yield_scale * self.modulus,
        )

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus

    @ti.func
    def get_dH(self, edot):
        return edot - edot

    @ti.func
    def get_dQ(self, temperature):
        return temperature - temperature

    def runtime_twin(self):
        """Field-backed twin so ``(tauy0, H)`` can be re-carded without recompiling."""

        return _RuntimeLinearIsotropicHardening(self.sigma0, self.modulus, self.float_ti)


@ti.data_oriented
class _RuntimeLinearIsotropicHardening:
    """:class:`_LinearIsotropicHardening` with ``(tauy0, H)`` in 0-D fields.

    One compiled kernel serves every card; :meth:`set_constants` is a field write.
    ``sigma0``/``modulus`` mirror the device values; ``ti.reset()`` invalidates it.
    """

    def __init__(self, tauy0, H, ti_type=ti.f64):
        self.float_ti = ti_type
        self._sigma0_field = ti.field(ti_type, shape=())
        self._modulus_field = ti.field(ti_type, shape=())
        self.sigma0 = None
        self.modulus = None
        self.set_constants(tauy0=tauy0, H=H)

    def set_constants(self, *, tauy0=None, H=None):
        """Write new ``tauy0``/``H`` values; an omitted value is unchanged."""

        for name, value in (("tauy0", tauy0), ("H", H)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
                raise TypeError(f"Linear hardening {name!r} must be a real number.")
            if not np.isfinite(float(value)):
                raise ValueError(f"Linear hardening {name!r} must be finite.")
        if tauy0 is not None:
            self.sigma0 = float(tauy0)
            self._sigma0_field[None] = self.sigma0
        if H is not None:
            self.modulus = float(H)
            self._modulus_field[None] = self.modulus

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        value = yield_scale * (self._sigma0_field[None] + self._modulus_field[None] * peeq)
        slope = yield_scale * self._modulus_field[None]
        zero = peeq - peeq
        one = zero + 1.0
        return value, one, one, slope, zero, zero

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            yield_scale * (self._sigma0_field[None] + self._modulus_field[None] * peeq),
            yield_scale * self._modulus_field[None],
        )

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self._modulus_field[None]

    @ti.func
    def get_dH(self, edot):
        return edot - edot

    @ti.func
    def get_dQ(self, temperature):
        return temperature - temperature


@ti.data_oriented
class LogStrainJ2:
    """Log-strain (Hencky) J2 elasto-plasticity; the caller owns the per-point ``be``/``ep`` history.

    Radial return: ``τ_s = ½ C4e : log(be_s)``, ``be_s = ΔF be_t ΔFᵀ``;
    ``dγ = ⟨τ_eq − (τy0 + H ep_t)⟩ / (H + 3μ)``, ``τ = τ_s − 2 dγ μ N_s``,
    ``ln be = ln be_s − 2 dγ N_s`` with ``N_s = 3/2 τ_dev / τ_eq``; ``P = τ F⁻ᵀ``.

    Args:
        H: linear hardening modulus (>= 0).
        tauy0: initial yield stress in the Kirchhoff measure.
    """

    # eval* take (F, F_t, be_t, ep_t) and return (stress, tangent, be_new, ep_new).
    requires_history = True

    def __init__(
        self,
        K: float,
        mu: float,
        H: float,
        tauy0: float,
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
        self.float_ti = ti_type
        self.stress_measure = stress_measure
        self.is_pk1 = stress_measure == "pk1"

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
            criterion=J2Criterion(),
            hardening=_LinearIsotropicHardening(self.tauy0, self.H, ti_type),
            context=SimpleNamespace(ti_type=ti_type),
        )

    @staticmethod
    def _np_identity_tensors():
        i = np.eye(3)
        I4 = np.einsum("il,jk->ijkl", i, i)
        I4rt = np.einsum("ik,jl->ijkl", i, i)
        I4s = 0.5 * (I4 + I4rt)
        II = np.einsum("ij,kl->ijkl", i, i)
        return i, I4rt, I4s, II

    def constitutive_numpy(self, F, F_t, be_t, ep_t):
        """Taichi-free reference update ``(P, dPdF, be, ep)``, ``dPdF[i, j, k, l] = ∂P_ij/∂F_kl``.

        Used as an independent oracle by tifft finite-strain tests.
        """
        i, I4rt, I4s, II = self._np_identity_tensors()
        K, mu, H, tauy0 = self.K, self.mu, self.H, self.tauy0
        F = np.asarray(F, dtype=float)
        F_t = np.asarray(F_t, dtype=float)
        be_t = np.asarray(be_t, dtype=float)
        ep_t = float(ep_t)

        def spec(A):
            # eigh, not eig: eig's eigenbasis is not orthonormal on repeated
            # eigenvalues. see lesson L127
            return np.linalg.eigh(0.5 * (A + A.T))

        def ln2(A):
            vals, vecs = spec(A)
            return sum(
                np.log(vals[k]) * np.einsum("a,b->ab", vecs[:, k], vecs[:, k]) for k in range(3)
            )

        def exp2(A):
            vals, vecs = spec(A)
            return sum(
                np.exp(vals[k]) * np.einsum("a,b->ab", vecs[:, k], vecs[:, k]) for k in range(3)
            )

        def dln2_d2(A):
            vals, vecs = spec(A)
            K4 = np.zeros((3, 3, 3, 3))
            lam_max = np.max(np.abs(vals))
            for m in range(3):
                for n in range(3):
                    if abs(vals[n] - vals[m]) < 1e-6 * lam_max:
                        gc = 1.0 / (0.5 * (vals[m] + vals[n]))
                    else:
                        gc = (np.log(vals[n]) - np.log(vals[m])) / (vals[n] - vals[m])
                    vmn = np.einsum("a,b->ab", vecs[:, m], vecs[:, n])
                    K4 = K4 + gc * np.einsum("ij,kl->ijkl", vmn, vmn)
            return K4

        C4e = K * II + 2.0 * mu * (I4s - 1.0 / 3.0 * II)
        Fdelta = F @ np.linalg.inv(F_t)
        be_s = Fdelta @ be_t @ Fdelta.T
        lnbe_s = ln2(be_s)
        tau_s = np.einsum("ijkl,lk->ij", C4e, lnbe_s) / 2.0
        taum_s = np.einsum("ij,ji->", tau_s, i) / 3.0
        taud_s = tau_s - taum_s * i
        taueq_s = np.sqrt(3.0 / 2.0 * np.einsum("ij,ji->", taud_s, taud_s))
        N_s = np.zeros((3, 3)) if taueq_s == 0.0 else 3.0 / 2.0 * taud_s / taueq_s
        phi_s = taueq_s - (tauy0 + H * ep_t)
        phi_s = 0.5 * (phi_s + abs(phi_s))

        dgamma = phi_s / (H + 3.0 * mu)
        ep = ep_t + dgamma
        tau = tau_s - 2.0 * dgamma * N_s * mu
        lnbe = lnbe_s - 2.0 * dgamma * N_s
        be = exp2(lnbe)
        Finv = np.linalg.inv(F)
        P = tau @ Finv.T

        a0 = 0.0 if taueq_s == 0.0 else dgamma * mu / taueq_s
        a1 = mu / (H + 3.0 * mu)
        C4ep = (
            ((K - 2.0 / 3.0 * mu) / 2.0 + a0 * mu) * II
            + (1.0 - 3.0 * a0) * mu * I4s
            + 2.0 * mu * (a0 - a1) * np.einsum("ij,kl->ijkl", N_s, N_s)
        )
        dlnbe4_s = dln2_d2(be_s)
        dbe4_s = 2.0 * np.einsum("ijkl,lm->ijkm", I4s, be_s)
        K4 = (C4e / 2.0) if phi_s <= 0.0 else C4ep
        # GooseFFT ddot44: A_ijkl B_lkmn -> ijmn
        K4 = np.einsum("ijkl,lkmn->ijmn", K4, np.einsum("ijkl,lkmn->ijmn", dlnbe4_s, dbe4_s))
        K4 = np.einsum("ijkl,lm->ijkm", -I4rt, tau) + K4
        K4 = np.einsum("ij,jkmn->ikmn", Finv, K4)
        K4 = np.einsum("ijkl,lm->ijkm", K4, Finv.T)
        # ∂P_ij/∂F_kl == GooseFFT K4[j, i, k, l].
        dPdF = np.einsum("jikl->ijkl", K4)
        return P, dPdF, be, ep

    @ti.func
    def eval_pk1(self, F, F_t, be_t, ep_t):
        """``(P, ∂P/∂F as R4, be_new, ep_new)``; flat ``[i*27 + j*9 + k*3 + l] = ∂P_ij/∂F_kl``."""
        return self._behaviour.eval_pk1(F, F_t, be_t, ep_t)

    @ti.func
    def eval_pk1_converged(self, F, F_t, be_t, ep_t):
        """``eval_pk1`` plus the brick's ``converged`` (1: admissible kinematics, converged local
        return, finite result); the same values as ``eval_pk1``."""
        (
            P,
            dPdF,
            be_new,
            ep_new,
            _tau,
            _dgamma,
            _iterations,
            converged,
            _plastic,
        ) = self._behaviour.eval_pk1_state_diagnostics(
            self._behaviour._default_state(F, F_t, be_t, ep_t), 0.0
        )
        return P, dPdF, be_new, ep_new, converged

    @ti.func
    def eval_pk2(self, F, F_t, be_t, ep_t):
        """``(S, ∂S/∂E as 6×6 Pattern-2 Voigt, be_new, ep_new)`` pulled back from the PK1 tangent.

        ``ℂ_MjlQ = Σ_ik F⁻¹_Mi F⁻¹_Qk (𝔸_ijkl − δ_ik S_lj)`` with ``𝔸 = ∂P/∂F``, ``S = F⁻¹ P``.
        """
        P, dPdF, be_new, ep_new = self._behaviour.eval_pk1(F, F_t, be_t, ep_t)
        S, Cv = pk2_pullback(P, dPdF, F)
        return S, Cv, be_new, ep_new

    # Transaction surface. No rotation here: orientation is applied by the integrator.
    @ti.func
    def eval_pk1_stress(self, F, F_t, be_t, ep_t):
        """Tangent-free ``(P, be_new, ep_new)``; cannot report failure — production uses the diagnostics entry."""

        return self._behaviour.eval_pk1_stress(F, F_t, be_t, ep_t)

    @ti.func
    def eval_pk1_stress_diagnostics(self, F, F_t, be_t, ep_t):
        """Tangent-free ``(P, be_new, ep_new, τ, Δγ, iterations, converged, plastic)``."""

        return self._behaviour.eval_pk1_stress_diagnostics(F, F_t, be_t, ep_t)

    @ti.func
    def eval_pk2_stress_diagnostics(self, F, F_t, be_t, ep_t, with_trial: ti.template() = False):
        """Tangent-free ``(S, be, ep, converged, plastic)`` for explicit residual assembly.

        ``S`` is formed only when converged, and a non-finite ``S`` clears ``converged``.
        ``with_trial`` appends the trial vector that :meth:`certify_returned_pk2_stress` takes.
        """

        P, be_new, ep_new, _tau, _dg, _it, converged, plastic, trial = (
            self._behaviour.eval_pk1_stress_diagnostics(F, F_t, be_t, ep_t, 0.0, True)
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

        (
            P,
            dPdF,
            be_new,
            ep_new,
            _tau,
            _dgamma,
            _iterations,
            converged,
            plastic,
            trial,
        ) = self._behaviour.eval_pk1_state_diagnostics(
            self._behaviour._default_state(F, F_t, be_t, ep_t), 0.0, True
        )
        S, Cv = pk2_pullback(P, dPdF, F)
        if ti.static(with_trial):
            return S, Cv, be_new, ep_new, converged, plastic, trial
        else:
            return S, Cv, be_new, ep_new, converged, plastic

    @ti.func
    def eval_pk1_diagnostics(self, F, F_t, be_t, ep_t, with_trial: ti.template() = False):
        """``(S, ∂P/∂F as R4, be, ep, converged, plastic)``; the stiffness entry of the PK1 tangent path.

        One return map: ``S = F⁻¹ P`` for the internal force, the PK1 tangent for
        ``grad(N)ᵀ 𝔸 grad(N)`` (tifem ``tl_tangent='exact'``). Same verdict as
        :meth:`eval_pk2_diagnostics`.
        ``with_trial`` appends the trial vector that :meth:`certify_returned_pk2_stress` takes.
        """

        (
            P,
            dPdF,
            be_new,
            ep_new,
            _tau,
            _dgamma,
            _iterations,
            converged,
            plastic,
            trial,
        ) = self._behaviour.eval_pk1_state_diagnostics(
            self._behaviour._default_state(F, F_t, be_t, ep_t), 0.0, True
        )
        S = F.inverse() @ P
        if ti.static(with_trial):
            return S, dPdF, be_new, ep_new, converged, plastic, trial
        else:
            return S, dPdF, be_new, ep_new, converged, plastic

    @ti.func
    def certify_pk2_stress_diagnostics(
        self, F, F_t, be_t, ep_t, S_candidate, be_candidate, ep_candidate
    ):
        """Certify a PK2 candidate (via ``P = F S``) without Newton iterations.

        Returns ``(accepted, plastic, reason, metrics)``: ``reason`` is the ``CERT_*``
        bitmask, ``metrics`` indexed by ``CERT_METRIC_NAMES``.
        """

        P_candidate = F @ S_candidate
        return self._behaviour.certify_pk1_stress(
            F,
            F_t,
            be_t,
            ep_t,
            P_candidate,
            be_candidate,
            ep_candidate,
        )

    @ti.func
    def certify_returned_pk2_stress(
        self, F, F_t, be_t, ep_t, trial, S_candidate, be_candidate, ep_candidate
    ):
        """:meth:`certify_pk2_stress_diagnostics` for a state returned with its ``trial`` vector.

        Reuses the solver's trial state, so its allowance for round-off is much smaller.
        """

        return self._behaviour.certify_returned_pk1_stress(
            F, F_t, be_t, ep_t, trial, F @ S_candidate, be_candidate, ep_candidate
        )

    @ti.func
    def eval(self, F, F_t, be_t, ep_t):
        """PK1 or PK2 four-tuple per ``stress_measure`` (static branch: tangent shapes differ)."""
        if ti.static(self.is_pk1):
            return self.eval_pk1(F, F_t, be_t, ep_t)
        else:
            return self.eval_pk2(F, F_t, be_t, ep_t)
