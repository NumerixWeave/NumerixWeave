"""``check_tangent`` (analytical consistent tangent vs central-FD Jacobian) on NumPy stub bricks."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from constitutive_harness import MaterialPointDriver, check_tangent
from constitutive_harness.harness import _VOIGT_DIM

# ---------------------------------------------------------------------------
# Stub bricks conforming to the expected law/brick interface
# ---------------------------------------------------------------------------


def _isotropic_voigt_stiffness(E: float, nu: float) -> np.ndarray:
    """Isotropic elastic Voigt 6x6 stiffness (tensorial shear, order xx,yy,zz,xy,xz,yz).

    Shear rows carry ``2*mu`` because the shear strains are tensorial, matching
    the ticonstit ``MechBase.Lmat_E_nu`` convention.
    """
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    c = np.zeros((_VOIGT_DIM, _VOIGT_DIM), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            c[i, j] = lam
        c[i, i] = lam + 2.0 * mu
    for k in range(3, 6):
        c[k, k] = 2.0 * mu
    return c


_C_STEEL = _isotropic_voigt_stiffness(200e9, 0.3)


class ElasticStubBrick:
    """Linear-elastic brick whose ``integrate`` returns the exact tangent.

    For this law σ = σ_n + C·Δε, so the analytical tangent is C exactly and the
    central-difference Jacobian recovers C to ~machine precision.
    """

    internal_variables: ClassVar[list] = ["eps_p_eq"]

    def __init__(self, c: np.ndarray | None = None) -> None:
        self.c = _C_STEEL if c is None else np.asarray(c, dtype=np.float64)

    def initial_state(self) -> dict:
        return {"sigma": np.zeros(_VOIGT_DIM, dtype=np.float64), "eps_p_eq": 0.0}

    def integrate(self, state, delta_eps, dt, T=None, tangent=False):
        sigma = np.asarray(state["sigma"], dtype=np.float64) + self.c @ np.asarray(
            delta_eps, dtype=np.float64
        )
        new_state = {"sigma": sigma, "eps_p_eq": state["eps_p_eq"]}
        if tangent:
            return sigma, new_state, self.c.copy()
        return sigma, new_state


def _elastic_state(sigma: np.ndarray | None = None) -> dict:
    s = np.zeros(_VOIGT_DIM) if sigma is None else np.asarray(sigma, dtype=np.float64)
    return {"sigma": s.copy(), "eps_p_eq": 0.0}


def _uniaxial_deps(de: float = 1e-4) -> np.ndarray:
    d = np.zeros(_VOIGT_DIM, dtype=np.float64)
    d[0] = de
    return d


def _mixed_deps() -> np.ndarray:
    """A base increment that exercises every Voigt slot (normal + shear)."""
    return np.array([1e-4, -0.5e-4, 0.3e-4, 0.7e-4, -0.2e-4, 0.4e-4], dtype=np.float64)


# ---------------------------------------------------------------------------
# Linear-elastic brick: analytical C == FD C
# ---------------------------------------------------------------------------


class TestLinearElasticPasses:
    def test_linear_elastic_passes_via_driver(self):
        driver = MaterialPointDriver(ElasticStubBrick(), dt=1.0)
        result = check_tangent(driver, _elastic_state(), _uniaxial_deps())
        assert result["passed"] is True
        assert result["max_rel_err"] < 1e-5
        assert np.isfinite(result["max_rel_err"])

    def test_passes_on_mixed_increment_and_prior_stress(self):
        """Every Voigt column is exercised and a nonzero carried stress cancels."""
        state = _elastic_state(np.array([2e7, -1e7, 5e6, 3e6, -2e6, 1e6]))
        result = check_tangent(ElasticStubBrick(), state, _mixed_deps())
        assert result["passed"] is True
        assert result["max_rel_err"] < 1e-5

    def test_check_tangent_does_not_mutate_state(self):
        """state_n is integrated on copies; the caller's dict is untouched."""
        state = _elastic_state(np.array([2e7, -1e7, 5e6, 3e6, -2e6, 1e6]))
        sigma_before = state["sigma"].copy()
        check_tangent(ElasticStubBrick(), state, _uniaxial_deps())
        np.testing.assert_array_equal(state["sigma"], sigma_before)
        assert state["eps_p_eq"] == 0.0


# ---------------------------------------------------------------------------
# Deliberately wrong tangents fail
# ---------------------------------------------------------------------------


class TestWrongTangentFails:
    def test_identity_tangent_when_true_is_elastic(self):

        class WrongTangentBrick(ElasticStubBrick):
            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                sigma, new_state = super().integrate(state, delta_eps, dt)
                if tangent:
                    # σ actually follows the elastic law, but we lie and claim a
                    # (physically wrong) identity consistent tangent.
                    return sigma, new_state, np.eye(_VOIGT_DIM)
                return sigma, new_state

        result = check_tangent(WrongTangentBrick(), _elastic_state(), _uniaxial_deps())
        assert result["passed"] is False
        assert result["max_rel_err"] > 0.0
        assert np.isfinite(result["max_rel_err"])
        # The identity tangent is most wrong across the normal-stiffness block.
        i, j = result["component"]
        assert i < 3 and j < 3

    def test_scaled_tangent_off_by_factor_two_fails(self):
        """A tangent off by a constant factor (2·C) also fails the rtol gate."""

        class HalfTangentBrick(ElasticStubBrick):
            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                sigma, new_state = super().integrate(state, delta_eps, dt)
                if tangent:
                    return sigma, new_state, 2.0 * self.c
                return sigma, new_state

        result = check_tangent(HalfTangentBrick(), _elastic_state(), _uniaxial_deps())
        assert result["passed"] is False
        # 2C vs C -> |ΔC| == |C| everywhere, so viol == |C|/(atol+rtol|C|) ≈ 1/rtol
        # and max_rel_err == rtol·max(viol) ≈ 1.0 (just under, from the atol floor).
        assert result["max_rel_err"] == pytest.approx(1.0, abs=1e-6)

    def test_component_points_at_tolerance_violator_not_stiff_noise(self):
        """`component` flags the entry that trips `passed`, not the stiffest |ΔC|.

        Diagonal law with wildly separated scales, C = diag(1e12, 1e12, 1e12,
        1, 1, 1). The analytical tangent injects two errors:

        - (0,0): +100 on a 1e12 entry — large ABSOLUTE, but relative 1e-10, so it
          PASSES the rtol gate;
        - (3,3): +0.01 on a unit entry — small absolute, but relative 1e-2, so it
          VIOLATES the rtol gate.

        A plain abs-argmax would finger (0,0) (largest |ΔC|); the tolerance-scaled
        argmax must finger (3,3), the entry that actually fails allclose.
        """
        diag = np.array([1e12, 1e12, 1e12, 1.0, 1.0, 1.0])

        class ScaledDiagBrick:
            internal_variables: ClassVar[list] = ["eps_p_eq"]

            def initial_state(self):
                return {"sigma": np.zeros(_VOIGT_DIM), "eps_p_eq": 0.0}

            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                c_true = np.diag(diag)
                sigma = np.asarray(state["sigma"]) + c_true @ np.asarray(delta_eps)
                new_state = {"sigma": sigma, "eps_p_eq": state["eps_p_eq"]}
                if tangent:
                    c_ana = c_true.copy()
                    c_ana[0, 0] += 100.0  # big |ΔC|, passes rtol (rel 1e-10)
                    c_ana[3, 3] += 0.01  # small |ΔC|, violates rtol (rel 1e-2)
                    return sigma, new_state, c_ana
                return sigma, new_state

        result = check_tangent(ScaledDiagBrick(), _elastic_state(), _mixed_deps())
        assert result["passed"] is False
        # The tolerance-violating (3,3) entry is reported, NOT the stiff (0,0)
        # entry whose 100-unit discrepancy is relatively negligible.
        assert result["component"] == (3, 3)


# ---------------------------------------------------------------------------
# FD step range
# ---------------------------------------------------------------------------


class TestNumericalStability:
    @pytest.mark.parametrize("h", [1e-6, 1e-7, 1e-8])
    def test_stable_across_reasonable_h(self, h):
        """The linear-elastic tangent is recovered across a range of steps."""
        result = check_tangent(ElasticStubBrick(), _elastic_state(), _uniaxial_deps(), h)
        assert result["passed"] is True
        assert result["max_rel_err"] < 1e-5


# ---------------------------------------------------------------------------
# Fail-loud finiteness guard
# ---------------------------------------------------------------------------


class TestNonFiniteFailsLoud:
    def test_nan_analytical_tangent_fails_loud(self):
        """A NaN in the analytical tangent -> passed=False, max_rel_err=inf."""

        class NanTangentBrick(ElasticStubBrick):
            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                sigma, new_state = super().integrate(state, delta_eps, dt)
                if tangent:
                    bad = self.c.copy()
                    bad[2, 2] = np.nan  # finite σ, poisoned tangent
                    return sigma, new_state, bad
                return sigma, new_state

        result = check_tangent(NanTangentBrick(), _elastic_state(), _uniaxial_deps())
        assert result["passed"] is False
        assert result["max_rel_err"] == float("inf")
        # component pinpoints the poisoned entry (argmax treats NaN as max).
        assert result["component"] == (2, 2)

    def test_inf_analytical_tangent_fails_loud(self):
        """A ±Inf in the analytical tangent -> passed=False, max_rel_err=inf."""

        class InfTangentBrick(ElasticStubBrick):
            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                sigma, new_state = super().integrate(state, delta_eps, dt)
                if tangent:
                    bad = self.c.copy()
                    bad[4, 4] = np.inf
                    return sigma, new_state, bad
                return sigma, new_state

        result = check_tangent(InfTangentBrick(), _elastic_state(), _uniaxial_deps())
        assert result["passed"] is False
        assert result["max_rel_err"] == float("inf")

    def test_nan_fd_tangent_fails_loud(self):
        """A NaN produced only on the perturbed (FD) stress path fails loud too.

        The analytical tangent is finite; the brick emits a NaN stress whenever
        the increment magnitude in ε_11 exceeds the base value, i.e. only for
        the FD ``+h`` perturbation. This isolates the FD-side finiteness guard.
        """
        base = _uniaxial_deps(1e-4)

        class FdNanBrick(ElasticStubBrick):
            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                sigma, new_state = super().integrate(state, delta_eps, dt)
                if not tangent and float(delta_eps[0]) > 1e-4:
                    sigma = sigma.copy()
                    sigma[0] = np.nan
                    new_state = {**new_state, "sigma": sigma}
                if tangent:
                    return sigma, new_state, self.c.copy()
                return sigma, new_state

        result = check_tangent(FdNanBrick(), _elastic_state(), base)
        assert result["passed"] is False
        assert result["max_rel_err"] == float("inf")


# ---------------------------------------------------------------------------
# consistent_tangent method is preferred over the integrate-derived tangent
# ---------------------------------------------------------------------------


class TestConsistentTangentMethod:
    def test_consistent_tangent_method_used_when_present(self):
        """A brick exposing consistent_tangent has it consumed and passes."""

        class CTBrick(ElasticStubBrick):
            def consistent_tangent(self, state, delta_eps, dt):
                return self.c.copy()

        result = check_tangent(CTBrick(), _elastic_state(), _uniaxial_deps())
        assert result["passed"] is True
        assert result["max_rel_err"] < 1e-5

    def test_consistent_tangent_is_preferred_over_integrate_return(self):
        """consistent_tangent (wrong) wins over integrate's (correct) tangent.

        Discriminating: integrate returns the *correct* elastic tangent, but the
        dedicated consistent_tangent method returns identity. If the checker
        preferred consistent_tangent (as documented) it must FAIL; if it fell
        back to the integrate tangent it would wrongly pass.
        """

        class DivergentBrick(ElasticStubBrick):
            def consistent_tangent(self, state, delta_eps, dt):
                return np.eye(_VOIGT_DIM)

        result = check_tangent(DivergentBrick(), _elastic_state(), _uniaxial_deps())
        assert result["passed"] is False
        assert result["max_rel_err"] > 0.0

    def test_consistent_tangent_receives_forwarded_kwarg(self):
        """**integrate_kwargs (e.g. T=) must reach consistent_tangent too.

        Thermo-ish stub: the stiffness softens with temperature, so C(T) matches
        the FD Jacobian only when BOTH integrate (the FD path) and
        consistent_tangent (the analytical path) see the same forwarded T. If T
        were dropped on the consistent_tangent call it would fall back to its
        default (300 K) while the FD path used 350 K, and the ~0.5% stiffness
        mismatch would trip passed=False. Passing here proves the forward.
        """
        seen = {"ct_T": None}

        class ThermoCTBrick:
            internal_variables: ClassVar[list] = ["eps_p_eq"]
            base_c = _C_STEEL

            def initial_state(self):
                return {"sigma": np.zeros(_VOIGT_DIM), "eps_p_eq": 0.0}

            def _c_at(self, T):
                # Stiffness softens 1e-4 per K above the 300 K reference.
                return self.base_c * (1.0 - 1e-4 * (T - 300.0))

            def integrate(self, state, delta_eps, dt, T=300.0, tangent=False):
                c = self._c_at(T)
                sigma = np.asarray(state["sigma"]) + c @ np.asarray(delta_eps)
                new_state = {"sigma": sigma, "eps_p_eq": state["eps_p_eq"]}
                if tangent:
                    return sigma, new_state, c
                return sigma, new_state

            def consistent_tangent(self, state, delta_eps, dt, T=300.0):
                seen["ct_T"] = T
                return self._c_at(T)

        result = check_tangent(ThermoCTBrick(), _elastic_state(), _uniaxial_deps(), T=350.0)
        assert seen["ct_T"] == 350.0, "consistent_tangent must receive forwarded T"
        assert result["passed"] is True
        assert result["max_rel_err"] < 1e-5


# ---------------------------------------------------------------------------
# Robustness: an in-place-mutating brick must not corrupt the FD columns
# ---------------------------------------------------------------------------


class TestMutatingBrick:
    def test_mutating_brick_does_not_corrupt_fd(self):
        """Each ±h perturbation starts from a fresh copy of state_n.

        The brick mutates its input state's carried stress in place. If
        check_tangent reused a single state object across perturbations, the
        FD columns would compound and the elastic tangent would not be
        recovered. Fresh copies keep every column independent -> passes.
        """

        class MutatingElasticBrick(ElasticStubBrick):
            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                # Adversarial: mutate the incoming state in place.
                state["sigma"] += self.c @ np.asarray(delta_eps, dtype=np.float64)
                sigma = np.asarray(state["sigma"], dtype=np.float64).copy()
                new_state = {"sigma": sigma, "eps_p_eq": state["eps_p_eq"]}
                if tangent:
                    return sigma, new_state, self.c.copy()
                return sigma, new_state

        result = check_tangent(MutatingElasticBrick(), _elastic_state(), _mixed_deps())
        assert result["passed"] is True
        assert result["max_rel_err"] < 1e-5


# ---------------------------------------------------------------------------
# Structural misuse -> raises (distinct from numerical disagreement)
# ---------------------------------------------------------------------------


class TestMisuseRaises:
    def test_not_a_law_raises(self):
        class NotALaw:
            pass

        with pytest.raises(TypeError, match="integrate"):
            check_tangent(NotALaw(), _elastic_state(), _uniaxial_deps())

    def test_law_without_tangent_return_raises(self):
        """A brick that ignores tangent=True (2-tuple) cannot supply an analytical
        tangent -> structural ValueError, not a silent pass."""

        class NoTangentBrick(ElasticStubBrick):
            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                # Always returns a 2-tuple, ignoring the tangent request.
                sigma = np.asarray(state["sigma"]) + self.c @ np.asarray(delta_eps)
                return sigma, {"sigma": sigma, "eps_p_eq": 0.0}

        with pytest.raises(ValueError, match="analytical tangent"):
            check_tangent(NoTangentBrick(), _elastic_state(), _uniaxial_deps())

    def test_mis_shaped_tangent_raises(self):
        class BadShapeBrick(ElasticStubBrick):
            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                sigma, new_state = super().integrate(state, delta_eps, dt)
                if tangent:
                    return sigma, new_state, np.zeros((3, 3))
                return sigma, new_state

        with pytest.raises(ValueError, match=r"\(6, 6\)"):
            check_tangent(BadShapeBrick(), _elastic_state(), _uniaxial_deps())

    @pytest.mark.parametrize("bad", [np.zeros(5), np.zeros((2, 6))])
    def test_wrong_deps_shape_raises(self, bad):
        # A (6, 1) column is deliberately *accepted* (reshape(-1) -> Voigt-6),
        # matching the driver's lenient stress handling; only wrong element
        # counts are rejected.
        with pytest.raises(ValueError, match="Voigt-6"):
            check_tangent(ElasticStubBrick(), _elastic_state(), bad)

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf])
    def test_non_finite_deps_raises(self, bad_val):
        bad = _uniaxial_deps()
        bad[1] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            check_tangent(ElasticStubBrick(), _elastic_state(), bad)

    @pytest.mark.parametrize("bad_h", [0.0, np.nan])
    def test_bad_h_raises(self, bad_h):
        with pytest.raises(ValueError, match="h must be"):
            check_tangent(ElasticStubBrick(), _elastic_state(), _uniaxial_deps(), bad_h)
