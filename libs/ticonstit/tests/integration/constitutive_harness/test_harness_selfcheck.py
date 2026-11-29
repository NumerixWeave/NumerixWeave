"""Material-point harness end to end on the small-strain J2 bricks with SwiftVoce hardening.

``J2SwiftVoceLaw`` wraps ``elastic_predictor -> j2_newton_return -> j2_consistent_tangent``
in one kernel behind the harness ``integrate`` contract. The oracle is an independent NumPy
radial return solved by bisection with the same ``C``/``mu`` (the driver imposes uniaxial
STRAIN, a triaxial stress state, so ``sigma_11 = sigma_y(p)`` would be wrong). The law is
rate-independent and isothermal, so ``rate = thermal = 1``.
"""

from typing import ClassVar

import numpy as np
import pytest
import taichi as ti
from constitutive_harness.harness import MaterialPointDriver, check_tangent

from ticonstit.bricks.j2_small_strain import (
    elastic_predictor,
    j2_consistent_tangent,
    j2_newton_return,
)
from ticonstit.generated.plasticity.swift_voce import SwiftVoce
from ticonstit.MechBase import MechBase

# ---------------------------------------------------------------------------
# Elastic constants (steel-like) + solver knobs
# ---------------------------------------------------------------------------
_E = 210.0e9  # Young's modulus [Pa]
_NU = 0.3  # Poisson ratio [-]

# One shared MechBase (tensorial Voigt, is_eng=2) — the canonical source of the
# elastic stiffness the brick consumes. The @ti.data_oriented ctor is import-safe
# (its kernels need a live program, which the conftest ti.init fixture provides).
_MECH = MechBase(is_eng=2, ti_type=ti.f64)

# Scalar-Newton / Armijo knobs.
_MAX_ITER = 50
_TOL = 1.0e-4  # |g| convergence tolerance [Pa]; << the ~250 MPa yield scale
_ARMIJO_MAX_ITER = 10
_ARMIJO_ALPHA = 0.1

# Swift-Voce hardening: Voce saturation (Q_inf, b) + an ACTIVE Swift power-law
# term (K > 0, n < 1) so the oracle exercises the full R(p), not just the Voce
# core. Rate params (edot0/m) and thermal params (alpha/T_ref) are intentionally
# ABSENT → rate = thermal = 1 (see module docstring).
_SWIFT_PARAMS = {
    "sigma0": 250.0e6,  # initial yield stress [Pa]
    "Q_inf": 150.0e6,  # Voce saturation magnitude [Pa]
    "b": 12.0,  # Voce saturation rate [-]
    "K": 300.0e6,  # Swift modulus [Pa]
    "n": 0.3,  # Swift exponent [-]
    "p0": 1.0e-4,  # Swift plastic-strain offset [-]
}

# Uniaxial-strain tension path: 10 equal Δε_11 increments to ε_11 = 0.05.
_N_STEPS = 10
_EPS_MAX = 0.05

_STIFFNESS_CACHE: dict = {}


def _stiffness_and_mu():
    """``MechBase.Lmat_E_nu`` stiffness (6x6) and shear modulus, shared by brick and oracle.

    Built lazily: ``Lmat_E_nu`` creates a ``ti.Matrix`` and must run after ``ti.init``.
    """
    if "C" not in _STIFFNESS_CACHE:
        Lmat, _K, shear, _lame = _MECH.Lmat_E_nu(float(_E), float(_NU))
        _STIFFNESS_CACHE["C"] = Lmat.to_numpy().reshape(6, 6)
        _STIFFNESS_CACHE["mu"] = float(shear)
    return _STIFFNESS_CACHE["C"], _STIFFNESS_CACHE["mu"]


# ===========================================================================
# Adapter: the J2 @ti.func bricks behind the harness law contract
# ===========================================================================
# One module-scope kernel (traced/compiled once, cached — no per-call re-trace)
# runs predictor → Newton → tangent for a single strain increment. History
# (σ_n, p_n) enters by value, so perturbing Δε for the FD tangent never mutates
# stored state (the history-fixed contract check_tangent relies on).


@ti.kernel
def _j2_step_kernel(
    C: ti.template(),
    law: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),  # updated stress σ_{n+1} (Voigt 6)
    cep_out: ti.template(),  # analytic consistent tangent Cep (6×6)
    scal_out: ti.template(),  # [Δλ, peeq_upd, converged]
    mu: ti.f64,
    peeq_n: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    yield_scale: ti.f64,
    max_iter: ti.i32,
    tol: ti.f64,
    armijo_max_iter: ti.i32,
    armijo_alpha: ti.f64,
):
    sigma_tr, sigma_eq_tr, s_tr = elastic_predictor(sig_n[None], C[None], d_eps[None])
    dl, sig_upd, peeq_upd, converged = j2_newton_return(
        sigma_tr,
        sigma_eq_tr,
        s_tr,
        C[None],
        mu,
        peeq_n,
        Dt,
        T,
        yield_scale,
        law,
        max_iter,
        tol,
        armijo_max_iter,
        armijo_alpha,
    )
    cep = j2_consistent_tangent(
        s_tr,
        sigma_eq_tr,
        C[None],
        mu,
        dl,
        peeq_n,
        Dt,
        T,
        yield_scale,
        law,
    )
    sig_out[None] = sig_upd
    cep_out[None] = cep
    scal_out[0] = dl
    scal_out[1] = peeq_upd
    scal_out[2] = 1.0 if converged else 0.0


# Reusable ti fields, allocated LAZILY on first use (never at module import:
# ti.init runs in a conftest fixture, so module-scope SNode placement would raise
# "forgot to call ti.init()"). Cached so SNodes are placed exactly once — the
# reset-between-tests / PFF-segfault lesson.
_FIELDS: dict = {}


def _fields() -> dict:
    if not _FIELDS:
        _FIELDS["C"] = ti.Matrix.field(6, 6, ti.f64, shape=())
        _FIELDS["sig_n"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["d_eps"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["sig_out"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["cep_out"] = ti.Matrix.field(6, 6, ti.f64, shape=())
        _FIELDS["scal_out"] = ti.field(ti.f64, shape=3)
    return _FIELDS


class J2SwiftVoceLaw:
    """Harness-contract adapter over the small-strain J2 bricks.

    State ``dict`` carries ``"sigma"`` (carried Voigt-6 stress the incremental
    predictor needs) and ``"peeq"`` (accumulated equivalent plastic strain — the
    single recorded internal variable). ``integrate`` returns
    ``(sigma, new_state)`` and, when ``tangent=True``, ``(sigma, new_state,
    Cep)``. The input ``state`` is never mutated (a fresh ``new_state`` is built),
    so :func:`check_tangent` can integrate the same ``state_n`` many times on
    fresh copies without cross-contamination.
    """

    # Only ``peeq`` is recorded into ``StepOutput.iv_history`` (``sigma`` is
    # carried state, not an IV we assert monotonicity on).
    internal_variables: ClassVar[list] = ["peeq"]

    def __init__(
        self,
        law,
        C_np,
        mu,
        *,
        T=300.0,
        yield_scale=1.0,
        max_iter=_MAX_ITER,
        tol=_TOL,
        armijo_max_iter=_ARMIJO_MAX_ITER,
        armijo_alpha=_ARMIJO_ALPHA,
    ):
        self.law = law
        self._C_np = np.ascontiguousarray(C_np, dtype=np.float64).reshape(6, 6)
        self.mu = float(mu)
        self.T = float(T)
        self.yield_scale = float(yield_scale)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.armijo_max_iter = int(armijo_max_iter)
        self.armijo_alpha = float(armijo_alpha)

    def initial_state(self) -> dict:
        """Stress-free, virgin material point."""
        return {"sigma": np.zeros(6, dtype=np.float64), "peeq": 0.0}

    def integrate(self, state, delta_eps, dt, *, tangent=False, T=None, **_ignored):
        """One material-point step through the J2 bricks (single Gauss point)."""
        sigma_n = np.ascontiguousarray(state["sigma"], dtype=np.float64).reshape(6)
        peeq_n = float(state["peeq"])
        d_eps = np.ascontiguousarray(delta_eps, dtype=np.float64).reshape(6)
        T_use = self.T if T is None else float(T)

        f = _fields()
        f["C"].from_numpy(self._C_np)
        f["sig_n"].from_numpy(sigma_n)
        f["d_eps"].from_numpy(d_eps)
        _j2_step_kernel(
            f["C"],
            self.law,
            f["sig_n"],
            f["d_eps"],
            f["sig_out"],
            f["cep_out"],
            f["scal_out"],
            self.mu,
            peeq_n,
            float(dt),
            T_use,
            self.yield_scale,
            self.max_iter,
            self.tol,
            self.armijo_max_iter,
            self.armijo_alpha,
        )
        scal = f["scal_out"].to_numpy()
        # Fail loud on a non-converged return map (converged flag = scal[2]).
        # Otherwise a non-converged sigma would propagate silently into the
        # history/oracle comparison — and check_tangent's +/-h probes could
        # each swallow a bad solve. Surface it here (the project's fail-loud
        # discipline), not indirectly via an eventual tolerance mismatch.
        if scal[2] != 1.0:
            raise RuntimeError(
                "J2 return map did not converge for this step "
                f"(delta_lambda={scal[0]!r}, peeq={scal[1]!r}, max_iter="
                f"{self.max_iter})."
            )
        sigma_np1 = f["sig_out"].to_numpy().reshape(6)
        new_state = {"sigma": sigma_np1, "peeq": float(scal[1])}

        if tangent:
            cep = f["cep_out"].to_numpy().reshape(6, 6)
            return sigma_np1, new_state, cep
        return sigma_np1, new_state


# ===========================================================================
# Independent NumPy radial-return oracle (rate-independent, isothermal)
# ===========================================================================
# Re-implements R(p) straight from the Swift-Voce formula and the isotropic-J2
# radial return in pure NumPy, sharing NO structure with the brick's Taichi
# Newton (the multiplier is found by bisection). Uses the SAME C_np / μ the brick
# is driven with, so any disagreement is a genuine implementation defect.

_I_VOIGT = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _swiftvoce_R(peeq: float) -> float:
    """Swift-Voce flow stress R(p) = σ0 + Qsat(1−e^{−b p}) + K[(p+p0)^n − p0^n].

    Independent re-derivation of ``SwiftVoce.get_R`` (rate/thermal factors are 1
    here), including the same ``max(·, 1e-12)`` pow-base floor so the oracle is
    faithful at the (physically irrelevant) p ≲ −p0 boundary.
    """
    s0 = _SWIFT_PARAMS["sigma0"]
    Q = _SWIFT_PARAMS["Q_inf"]
    b = _SWIFT_PARAMS["b"]
    K = _SWIFT_PARAMS["K"]
    n = _SWIFT_PARAMS["n"]
    p0 = _SWIFT_PARAMS["p0"]
    base = max(peeq + p0, 1e-12)
    p0_base = max(p0, 1e-12)
    return s0 + Q * (1.0 - np.exp(-b * peeq)) + K * (base**n - p0_base**n)


def _sigma_eq_voigt(s: np.ndarray) -> float:
    """von Mises equivalent σeq = sqrt(3/2 · s:s) with the tensorial-Voigt metric.

    ``s:s = Σ_i s_i² + Σ_shear s_i²`` (== ``mult_voigt(s, s)``), i.e. the three
    shear slots enter with weight 2. Matches ``MechBase.get_mises`` /
    ``elastic_predictor`` exactly.
    """
    ss = float(s @ s + s[3:] @ s[3:])
    return float(np.sqrt(1.5 * max(ss, 1e-20)))


def _oracle_step(sigma_n: np.ndarray, delta_eps: np.ndarray, peeq_n: float):
    """One independent radial-return step → (sigma_{n+1}, peeq_{n+1}, Δλ)."""
    C_np, mu = _stiffness_and_mu()
    sigma_tr = sigma_n + C_np @ delta_eps
    hydro = (sigma_tr[0] + sigma_tr[1] + sigma_tr[2]) / 3.0
    s_tr = sigma_tr - hydro * _I_VOIGT
    sigma_eq_tr = _sigma_eq_voigt(s_tr)

    # Yield gate (rate/thermal = 1): elastic if the trial stress is inside R(p_n).
    if sigma_eq_tr - _swiftvoce_R(peeq_n) <= 0.0:
        return sigma_tr.copy(), peeq_n, 0.0

    # g(Δλ) = σeq_tr − 3μΔλ − R(p_n+Δλ) is strictly decreasing in Δλ; the shrink
    # term alone exhausts the overstress at Δλ = σeq_tr/(3μ), so [0, that] brackets
    # the unique root. Bisection (independent of the brick's Newton) to ~machine ε.
    def g(dl: float) -> float:
        return sigma_eq_tr - 3.0 * mu * dl - _swiftvoce_R(peeq_n + dl)

    lo, hi = 0.0, sigma_eq_tr / (3.0 * mu)
    assert g(hi) < 0.0, "oracle bracket must straddle the root (g(hi) < 0)"
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    dl = 0.5 * (lo + hi)

    # Radial return keeps the flow direction fixed at the trial normal
    # n̂ = 1.5·s_tr/σeq_tr; σ_{n+1} = σ_tr − Δλ·(C @ n̂).
    normal = 1.5 * s_tr / max(sigma_eq_tr, 1e-30)
    sigma_np1 = sigma_tr - dl * (C_np @ normal)
    return sigma_np1, peeq_n + dl, dl


def _oracle_history(strain_path: np.ndarray):
    """Drive the oracle over the whole path → (sigma_history (N,6), peeq (N,))."""
    sigma = np.zeros(6, dtype=np.float64)
    peeq = 0.0
    sig_hist = np.zeros((strain_path.shape[0], 6), dtype=np.float64)
    peeq_hist = np.zeros(strain_path.shape[0], dtype=np.float64)
    for k in range(strain_path.shape[0]):
        sigma, peeq, _dl = _oracle_step(sigma, strain_path[k], peeq)
        sig_hist[k] = sigma
        peeq_hist[k] = peeq
    return sig_hist, peeq_hist


def _uniaxial_strain_ramp() -> np.ndarray:
    """10 equal Δε_11 increments summing to ε_11 = 0.05 (uniaxial strain)."""
    path = np.zeros((_N_STEPS, 6), dtype=np.float64)
    path[:, 0] = _EPS_MAX / _N_STEPS
    return path


# ===========================================================================
# Tests (Tier B: @pytest.mark.integration — full harness end-to-end)
# ===========================================================================


class TestHarnessSelfCheck:
    """Material-point harness on the J2 bricks + SwiftVoce vs a NumPy oracle."""

    def test_uniaxial_tension_stress_oracle(self, skip_if_no_taichi):
        """Stress and peeq histories match the NumPy radial-return oracle at rtol=1e-5."""
        law = SwiftVoce(_SWIFT_PARAMS)
        C_np, mu = _stiffness_and_mu()
        adapter = J2SwiftVoceLaw(law, C_np, mu)
        driver = MaterialPointDriver(adapter, dt=1.0)
        strain_path = _uniaxial_strain_ramp()

        out = driver.run(strain_path)
        sig_oracle, peeq_oracle = _oracle_history(strain_path)

        # Sanity: the path must actually yield (otherwise the check is vacuous).
        assert peeq_oracle[-1] > 0.0, "self-check path must accumulate plastic strain"
        assert out.sigma_history.shape == (_N_STEPS, 6)

        # σ-history vs the independent oracle (1 Pa atol on ~1e8-1e9 Pa stresses
        # absorbs the sub-tol elastic-gate window; rtol=1e-5 is the assertion).
        np.testing.assert_allclose(
            out.sigma_history,
            sig_oracle,
            rtol=1e-5,
            atol=1.0,
            err_msg="brick stress history disagrees with the NumPy radial-return oracle",
        )
        # peeq-history vs the oracle multiplier accumulation (same tolerance).
        np.testing.assert_allclose(
            out.iv_history["peeq"],
            peeq_oracle,
            rtol=1e-5,
            atol=1e-12,
            err_msg="brick peeq history disagrees with the NumPy oracle",
        )

    def test_nonconverged_return_map_raises(self, skip_if_no_taichi):
        """A starved inner Newton makes ``integrate`` raise instead of returning a wrong stress."""
        law = SwiftVoce(_SWIFT_PARAMS)
        C_np, mu = _stiffness_and_mu()
        adapter = J2SwiftVoceLaw(law, C_np, mu, max_iter=1)
        driver = MaterialPointDriver(adapter, dt=1.0)
        big_step = np.zeros((1, 6), dtype=np.float64)
        big_step[0, 0] = 2.0 * _EPS_MAX  # 10% axial strain in one starved step
        with pytest.raises(RuntimeError, match="did not converge"):
            driver.run(big_step)

    def test_tangent_fd_midstep(self, skip_if_no_taichi):
        """``check_tangent`` passes at a firmly plastic mid-step (step 6).

        Yield onset (step 1) is avoided: a +/-h FD there straddles the elastic/plastic kink.
        """
        law = SwiftVoce(_SWIFT_PARAMS)
        C_np, mu = _stiffness_and_mu()
        adapter = J2SwiftVoceLaw(law, C_np, mu)
        driver = MaterialPointDriver(adapter, dt=1.0)
        strain_path = _uniaxial_strain_ramp()

        out = driver.run(strain_path)

        # State entering step 6 == recorded state after 5 completed steps (index 4).
        mid = 4
        state_n = {
            "sigma": out.sigma_history[mid].copy(),
            "peeq": float(out.iv_history["peeq"][mid]),
        }
        assert state_n["peeq"] > 0.0, "mid-step must be firmly plastic (peeq_n > 0)"
        deps_base = strain_path[mid + 1]  # the next (6th) uniform increment

        # h bumped to 1e-8 (from the 1e-7 default): the tangent is stiff (~1e11 Pa)
        # against ~1e9 Pa stresses, so a slightly larger central-FD step trades a
        # touch of truncation error for far less catastrophic cancellation.
        result = check_tangent(driver, state_n, deps_base, h=1e-8)

        assert result["passed"], (
            "consistent-tangent FD check failed at the plastic mid-step: "
            f"max_rel_err={result['max_rel_err']:.3e} at component {result['component']}"
        )
