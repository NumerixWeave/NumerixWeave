"""Small-strain single-crystal viscoplasticity (Meric-Cailletaud), host NumPy material-point model.

``SlipSystem``, ``resolved_shear`` (``tau_s = sigma : (m_s n_s)``), ``FCC_SLIP_SYSTEMS`` and the
implicit 12-DOF ``CrystalPlasticityBrick`` (dense NumPy Newton; the Taichi ``implicit_local``
solvers stop at N <= 4). Voigt order (xx, yy, zz, xy, xz, yz) with TENSORIAL shears. No
``from __future__ import annotations`` (breaks Taichi annotations); no tifem/tifft imports.
"""

from dataclasses import dataclass

import numpy as np

# (row, col) of each Voigt slot (xx, yy, zz, xy, xz, yz); shear slots fill both off-diagonals.
_VOIGT_INDEX = (
    (0, 0),
    (1, 1),
    (2, 2),
    (0, 1),
    (0, 2),
    (1, 2),
)


def _voigt_to_matrix(sigma_voigt) -> np.ndarray:
    """Rebuild the symmetric 3x3 stress from a tensorial Voigt 6-vector (as ``math_utils.from_voigt``)."""
    v = np.asarray(sigma_voigt, dtype=np.float64)
    if v.shape != (6,):
        raise ValueError(
            f"sigma_voigt must be a length-6 Voigt vector (xx,yy,zz,xy,xz,yz); got shape {v.shape}"
        )
    sigma = np.empty((3, 3), dtype=np.float64)
    for slot, (i, j) in enumerate(_VOIGT_INDEX):
        sigma[i, j] = v[slot]
        sigma[j, i] = v[slot]
    return sigma


@dataclass
class SlipSystem:
    """One slip system: unit direction ``m``, unit plane normal ``n`` (``m . n = 0``), CRSS ``g0``.

    Vectors are stored as given (not re-normalized) so the invariants stay testable.
    """

    m: np.ndarray
    n: np.ndarray
    g0: float

    @property
    def schmid(self) -> np.ndarray:
        """Schmid tensor ``m n^T`` (3x3, non-symmetric)."""
        return np.outer(np.asarray(self.m, dtype=np.float64), np.asarray(self.n, dtype=np.float64))


def resolved_shear(sigma_voigt, slip_sys: SlipSystem) -> float:
    """Resolved shear stress ``tau_s = m_s^T sigma n_s`` for a tensorial Voigt Cauchy stress.

    The sign follows ``m_s``; slip activity is judged on ``|tau_s - x_s|``.
    """
    sigma = _voigt_to_matrix(sigma_voigt)
    return float(np.tensordot(slip_sys.schmid, sigma, axes=2))


# Nominal CRSS of every FCC system (geometry placeholder; override per system).
FCC_DEFAULT_CRSS = 1.0

# (plane {111} normal, direction <110>) integer pairs, 4 planes x 3 directions; bar = minus.
_FCC_INTEGER_SYSTEMS = (
    # plane (1 1 1)
    ((1, 1, 1), (0, -1, 1)),  # (111)[01̄1]  — primary system for [001] loading
    ((1, 1, 1), (1, 0, -1)),  # (111)[101̄]
    ((1, 1, 1), (1, -1, 0)),  # (111)[11̄0]
    # plane (-1 1 1)
    ((-1, 1, 1), (0, 1, -1)),  # (1̄11)[011̄]
    ((-1, 1, 1), (1, 0, 1)),  # (1̄11)[101]
    ((-1, 1, 1), (1, 1, 0)),  # (1̄11)[110]
    # plane (1 -1 1)
    ((1, -1, 1), (0, 1, 1)),  # (11̄1)[011]
    ((1, -1, 1), (1, 0, -1)),  # (11̄1)[101̄]
    ((1, -1, 1), (1, 1, 0)),  # (11̄1)[110]
    # plane (1 1 -1)
    ((1, 1, -1), (0, 1, 1)),  # (111̄)[011]
    ((1, 1, -1), (1, 0, 1)),  # (111̄)[101]
    ((1, 1, -1), (1, -1, 0)),  # (111̄)[11̄0]
)


def _unit(vec) -> np.ndarray:
    """Normalize a 3-vector; raise on a (near-)zero vector instead of producing NaN."""
    v = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValueError(
            f"cannot normalize a (near-)zero slip vector {tuple(v)}: norm {norm:g} < 1e-12"
        )
    return v / norm


def _build_fcc_slip_systems(g0: float = FCC_DEFAULT_CRSS) -> list[SlipSystem]:
    """Construct the 12 normalized FCC {111}⟨110⟩ slip systems with CRSS ``g0``."""
    return [
        SlipSystem(m=_unit(direction), n=_unit(plane), g0=g0)
        for plane, direction in _FCC_INTEGER_SYSTEMS
    ]


# 12 FCC {111}<110> systems; max |Schmid factor| under <100> loading is 1/sqrt(6)
# (system 0 resolves tau = +sigma_0/sqrt(6) for sigma along [001]).
FCC_SLIP_SYSTEMS: list[SlipSystem] = _build_fcc_slip_systems()


# Voigt double-contraction weights: each tensorial shear slot stands for two components.
_VOIGT_WEIGHTS = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], dtype=np.float64)

# |tau_s| below which a system has no rate sensitivity (D_s = 0): avoids 0^(n-1).
_TAU_FLOOR = 1.0e-12

# Default isotropic interaction matrix (self = latent = 1) for the 12 FCC systems.
H_DEFAULT: np.ndarray = np.ones((12, 12), dtype=np.float64)


def _isotropic_stiffness_voigt(E: float, nu: float) -> np.ndarray:
    """Isotropic tensorial-Voigt stiffness: ``lam tr(eps) I + 2 mu eps`` (shear diagonal 2 mu)."""
    E = float(E)
    nu = float(nu)
    if E <= 0.0:
        raise ValueError(f"Young's modulus E must be positive; got {E!r}.")
    if not (-1.0 < nu < 0.5):
        raise ValueError(
            f"Poisson ratio nu must lie in (-1, 0.5) for a positive-definite "
            f"isotropic stiffness; got {nu!r}."
        )
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    C = np.zeros((6, 6), dtype=np.float64)
    C[:3, :3] = lam
    C[0, 0] = C[1, 1] = C[2, 2] = lam + 2.0 * mu
    C[3, 3] = C[4, 4] = C[5, 5] = 2.0 * mu
    return C


def _schmid_voigt(m: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Symmetric Schmid tensor ``(m n^T + n m^T)/2`` as a tensorial Voigt 6-vector."""
    m = np.asarray(m, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    P = 0.5 * (np.outer(m, n) + np.outer(n, m))
    return np.array([P[0, 0], P[1, 1], P[2, 2], P[0, 1], P[0, 2], P[1, 2]], dtype=np.float64)


def _condensed_tangent(
    sigma_eps: np.ndarray,
    sigma_Y: np.ndarray,
    F_Y_inv: np.ndarray,
    F_eps: np.ndarray,
) -> np.ndarray:
    """Static condensation ``Cep = sigma_eps - sigma_Y F_Y^-1 F_eps`` (NumPy ``condensed_tangent``)."""
    return sigma_eps - sigma_Y @ F_Y_inv @ F_eps


@dataclass
class CrystalParams:
    """Parameters of ``CrystalPlasticityBrick``.

    ``gdot0`` [1/time] and ``n`` (>= 1) define ``gdot_s = gdot0 |tau_s/g_s|^n sign(tau_s)``;
    ``H_mat`` is the ``nsys x nsys`` interaction matrix (``None`` = ``H_DEFAULT``, 12 systems
    only); ``g_floor`` keeps ``g_s`` positive. Backstress is not modelled (``x_s = 0``).
    """

    E: float
    nu: float
    gdot0: float
    n: float
    H_mat: np.ndarray | None = None
    g_floor: float = 1.0e-12

    def __post_init__(self) -> None:
        # n < 1 makes D_s ~ |tau_s|^(n-1) infinite at tau_s = 0; ``not (n >= 1)`` also rejects NaN.
        if not (self.n >= 1.0):
            raise ValueError(
                f"rate-sensitivity exponent n must be >= 1 (physically ≥1, "
                f"usually ≫1); got n={self.n!r}. n < 1 makes the Jacobian's "
                f"D_s = Δt·γ̇_0·n·|τ_s|^(n-1)/g_s^n diverge (0^negative = inf) at "
                f"zero resolved shear."
            )


class CrystalPlasticityBrick:
    """Small-strain single-crystal viscoplastic point model (implicit), harness duck-typed.

    State: ``sigma`` (Voigt), ``g`` (CRSS), ``gamma_acc`` (sum |dgamma_s|); ``integrate`` also
    stamps Newton diagnostics. Residual ``F_s = dgamma_s - dt gdot0 (|tau_s|/g_s)^n sign(tau_s)``
    with ``tau_s = tau_s^tr - A_sr dgamma_r``, ``A_sr = P_s:C:P_r``, ``g_s = g_s^0 + h_sr |dgamma_r|``;
    ``J_sr = delta_sr + D_s A_sr + n phi_s/g_s h_sr sign(dgamma_r)`` (the ``D_s A_sr`` term keeps
    Newton contractive). ``R`` rotates every ``m``, ``n`` at construction.
    """

    # Newton controls; Armijo backtracking as in ``implicit_local.newton_system``.
    newton_max_iter: int = 30
    newton_tol: float = 1.0e-10
    ls_max_iter: int = 12
    ls_alpha: float = 1.0e-4

    internal_variables = ("g", "gamma_acc")

    def __init__(
        self,
        slip_systems: list[SlipSystem],
        params: CrystalParams,
        R: np.ndarray | None = None,
    ) -> None:
        systems = list(slip_systems)
        if not systems:
            raise ValueError("slip_systems must be a non-empty sequence.")
        self.nsys = len(systems)

        if R is not None:
            R = np.asarray(R, dtype=np.float64)
            if R.shape != (3, 3):
                raise ValueError(f"R must be a (3, 3) rotation matrix; got {R.shape}.")
            systems = [
                SlipSystem(m=R @ np.asarray(s.m), n=R @ np.asarray(s.n), g0=s.g0) for s in systems
            ]
        self.slip_systems = systems
        self.params = params

        if params.H_mat is None:
            if self.nsys != H_DEFAULT.shape[0]:
                raise ValueError(
                    f"no H_mat supplied and the default {H_DEFAULT.shape[0]}×"
                    f"{H_DEFAULT.shape[0]} interaction matrix does not match "
                    f"nsys={self.nsys}; pass CrystalParams.H_mat explicitly."
                )
            H = np.array(H_DEFAULT, dtype=np.float64)
        else:
            H = np.asarray(params.H_mat, dtype=np.float64)
        if H.shape != (self.nsys, self.nsys):
            raise ValueError(
                f"H_mat must be ({self.nsys}, {self.nsys}) for nsys={self.nsys}; got {H.shape}."
            )
        self.H = H

        # P symmetric Schmid (nsys x 6), Pw weighted P, B = C P^T, A_sr = P_s:C:P_r, T rows C:P_s.
        self.C = _isotropic_stiffness_voigt(params.E, params.nu)
        self.P = np.array([_schmid_voigt(s.m, s.n) for s in systems], dtype=np.float64)
        self.Pw = self.P * _VOIGT_WEIGHTS[None, :]
        self.B = self.C @ self.P.T
        self.A = self.Pw @ self.B
        self.T = self.Pw @ self.C
        self.g0_default = np.array([float(s.g0) for s in systems], dtype=np.float64)

    def initial_state(self) -> dict:
        """Fresh material-point state: zero stress, per-system initial CRSS ``g0``."""
        return {
            "sigma": np.zeros(6, dtype=np.float64),
            "g": self.g0_default.copy(),
            "gamma_acc": np.zeros(self.nsys, dtype=np.float64),
        }

    def integrate(self, state: dict, delta_eps, dt: float, *, tangent: bool = False, **kwargs):
        """One implicit step: ``(sigma, new_state)`` or, with ``tangent=True``, ``(..., Cep)``; isothermal."""
        sigma_new, dgamma, g_new, C_alg, info = self._solve(state, delta_eps, dt)
        gamma_acc = np.asarray(state["gamma_acc"], dtype=np.float64).reshape(self.nsys)
        new_state = {
            "sigma": sigma_new,
            "g": g_new,
            "gamma_acc": gamma_acc + np.abs(dgamma),
            "newton_iters": info["iters"],
            "newton_converged": info["converged"],
            "newton_res_norm": info["res_norm"],
        }
        if tangent:
            return sigma_new, new_state, C_alg
        return sigma_new, new_state

    def consistent_tangent(self, state: dict, delta_eps, dt: float, **kwargs):
        """Algorithmic tangent ``dsigma/d(delta_eps)`` (6x6) by re-running the solve."""
        _, _, _, C_alg, _ = self._solve(state, delta_eps, dt)
        return C_alg

    def _flow(self, dgamma, tau_tr, g0_sys, dt):
        """Return ``(F, tau, g, |tau|/g, phi)`` at ``dgamma``."""
        p = self.params
        g = np.maximum(g0_sys + self.H @ np.abs(dgamma), p.g_floor)
        tau = tau_tr - self.A @ dgamma
        ratio = np.abs(tau) / g
        phi = (dt * p.gdot0) * np.power(ratio, p.n) * np.sign(tau)
        return dgamma - phi, tau, g, ratio, phi

    def _jacobian(self, dgamma, tau, g, ratio, phi, dt):
        """Analytical Jacobian ``dF_s/d(dgamma_r)`` and ``D_s = dphi_s/dtau_s``."""
        p = self.params
        # Base masked to 1 where tau_s ~ 0 before the power, so 0^(n-1) never appears; D_s = 0 there.
        active = np.abs(tau) >= _TAU_FLOOR
        safe_ratio = np.where(active, ratio, 1.0)
        D = (dt * p.gdot0 * p.n) * np.power(safe_ratio, p.n - 1.0) / g
        D = np.where(active, D, 0.0)
        J = np.eye(self.nsys, dtype=np.float64)
        J += D[:, None] * self.A
        # sign(0) = 0 keeps the hardening term kink-safe.
        J += (p.n * phi / g)[:, None] * (self.H * np.sign(dgamma)[None, :])
        return J, D

    def _solve(self, state: dict, delta_eps, dt: float):
        """Bounded dense Newton for ``dgamma`` (Armijo, no-raise singular bail), then stress and tangent."""
        dt = float(dt)
        sigma_n = np.asarray(state["sigma"], dtype=np.float64).reshape(6)
        g0_sys = np.asarray(state["g"], dtype=np.float64).reshape(self.nsys)
        delta_eps = np.asarray(delta_eps, dtype=np.float64).reshape(6)

        sigma_tr = sigma_n + self.C @ delta_eps
        tau_tr = self.Pw @ sigma_tr

        dgamma = np.zeros(self.nsys, dtype=np.float64)
        F, tau, g, ratio, phi = self._flow(dgamma, tau_tr, g0_sys, dt)
        res_norm = float(np.linalg.norm(F))
        converged = res_norm < self.newton_tol
        iters = 0

        if not converged:
            for _it in range(self.newton_max_iter):
                iters += 1
                J, _D = self._jacobian(dgamma, tau, g, ratio, phi, dt)
                try:
                    dx = np.linalg.solve(J, -F)
                except np.linalg.LinAlgError:
                    break
                if not np.all(np.isfinite(dx)):
                    break

                alpha = 1.0
                for _a in range(self.ls_max_iter):
                    F_try = self._flow(dgamma + alpha * dx, tau_tr, g0_sys, dt)[0]
                    if np.linalg.norm(F_try) <= res_norm * (1.0 - self.ls_alpha * alpha):
                        break
                    alpha *= 0.5

                dgamma = dgamma + alpha * dx
                F, tau, g, ratio, phi = self._flow(dgamma, tau_tr, g0_sys, dt)
                res_norm = float(np.linalg.norm(F))
                if res_norm < self.newton_tol:
                    converged = True
                    break

        # Raise on non-convergence: the harness never checks newton_converged.
        if not converged:
            raise RuntimeError(
                "CrystalPlasticityBrick slip-increment Newton did not converge: "
                f"residual norm ‖F‖={res_norm:.6e} after {iters} iteration(s) "
                f"(newton_tol={self.newton_tol:g}, "
                f"newton_max_iter={self.newton_max_iter}). Refusing to return a "
                "non-converged stress/tangent."
            )

        sigma_new = sigma_tr - self.B @ dgamma
        g_new = np.maximum(g0_sys + self.H @ np.abs(dgamma), self.params.g_floor)

        J_conv, D = self._jacobian(dgamma, tau, g, ratio, phi, dt)
        F_eps = -(D[:, None] * self.T)
        try:
            J_inv = np.linalg.inv(J_conv)
            C_alg = _condensed_tangent(self.C, -self.B, J_inv, F_eps)
        except np.linalg.LinAlgError:
            C_alg = self.C.copy()

        info = {"iters": iters, "converged": bool(converged), "res_norm": res_norm}
        return sigma_new, dgamma, g_new, C_alg, info
