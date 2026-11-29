"""``MaterialPointDriver`` on a NumPy linear-elastic stub brick: histories, threading, input checks."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from constitutive_harness import MaterialPointDriver, StepOutput
from constitutive_harness.harness import _VOIGT_DIM

# ---------------------------------------------------------------------------
# Elastic stub brick conforming to the expected law/brick interface
# ---------------------------------------------------------------------------


def _isotropic_voigt_stiffness(E: float, nu: float) -> np.ndarray:
    """Isotropic elastic Voigt 6x6 stiffness (tensorial shear, order xx,yy,zz,xy,xz,yz).

    Shear rows carry 2*mu because the shear strains are tensorial (not
    engineering), matching the ticonstit ``MechBase.Lmat_E_nu`` convention.
    """
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    C = np.zeros((_VOIGT_DIM, _VOIGT_DIM), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            C[i, j] = lam
        C[i, i] = lam + 2.0 * mu
    for k in range(3, 6):
        C[k, k] = 2.0 * mu
    return C


class ElasticStubBrick:
    """Linear-elastic material-point stub for driver tests.

    Declares two internal variables to exercise both scalar and Voigt-6 IV
    recording:

    - ``eps_p_eq`` (scalar): accumulated equivalent plastic strain (stays 0).
    - ``eps_p`` (Voigt-6): plastic strain tensor (stays 0).

    The carried stress lives in ``state['sigma']`` (needed by the incremental
    predictor) but is *not* an internal variable, so it goes to
    ``sigma_history`` and not to ``iv_history``.
    """

    internal_variables: ClassVar[list] = ["eps_p_eq", "eps_p"]

    def __init__(self, E: float = 200e9, nu: float = 0.3) -> None:
        self.C = _isotropic_voigt_stiffness(E, nu)

    def initial_state(self) -> dict:
        return {
            "sigma": np.zeros(_VOIGT_DIM, dtype=np.float64),
            "eps_p_eq": 0.0,
            "eps_p": np.zeros(_VOIGT_DIM, dtype=np.float64),
        }

    def integrate(self, state, delta_eps, dt, T=None, tangent=False):
        sigma = np.asarray(state["sigma"], dtype=np.float64) + self.C @ np.asarray(
            delta_eps, dtype=np.float64
        )
        new_state = {
            "sigma": sigma,
            "eps_p_eq": state["eps_p_eq"],
            "eps_p": np.array(state["eps_p"], dtype=np.float64),
        }
        if tangent:
            return sigma, new_state, self.C.copy()
        return sigma, new_state


def _uniaxial_strain_ramp(n_steps: int = 10, de: float = 1e-4) -> np.ndarray:
    """(N, 6) constant xx strain-increment path (uniaxial strain, not stress)."""
    path = np.zeros((n_steps, _VOIGT_DIM), dtype=np.float64)
    path[:, 0] = de
    return path


# ---------------------------------------------------------------------------
# Driver cases
# ---------------------------------------------------------------------------


class TestUniaxialRamp:
    def test_stress_accumulates_elastically(self):
        """sigma_xx after k steps == k * (lam + 2mu) * de; shear stays exactly zero."""
        E, nu, de = 200e9, 0.3, 1e-4
        brick = ElasticStubBrick(E, nu)
        driver = MaterialPointDriver(brick)
        out = driver.run(_uniaxial_strain_ramp(10, de))
        assert isinstance(out, StepOutput)
        assert out.sigma_history.shape == (10, 6)
        c00 = brick.C[0, 0]
        expected_xx = np.arange(1, 11) * c00 * de
        np.testing.assert_allclose(out.sigma_history[:, 0], expected_xx, rtol=1e-12)
        # Shear slots (indices 3,4,5) never activate for a pure-xx path.
        np.testing.assert_array_equal(out.sigma_history[:, 3:], 0.0)
        # Monotonic increase in axial stress.
        assert np.all(np.diff(out.sigma_history[:, 0]) > 0)

    def test_iv_history_keys_match_brick_declared_variables(self):
        """iv_history keys == brick.internal_variables, with correct shapes."""
        brick = ElasticStubBrick()
        driver = MaterialPointDriver(brick)
        out = driver.run(_uniaxial_strain_ramp(10))
        assert set(out.iv_history.keys()) == set(brick.internal_variables)
        # Scalar IV -> (N,), Voigt-6 IV -> (N, 6).
        assert out.iv_history["eps_p_eq"].shape == (10,)
        assert out.iv_history["eps_p"].shape == (10, 6)
        # Elastic path: both IVs stay zero.
        np.testing.assert_array_equal(out.iv_history["eps_p_eq"], 0.0)
        np.testing.assert_array_equal(out.iv_history["eps_p"], 0.0)

    def test_iv_defaults_to_state_keys_when_not_declared(self):
        """Without internal_variables, every state key is recorded."""

        class UndeclaredBrick(ElasticStubBrick):
            internal_variables = None  # explicitly hide the declaration

        brick = UndeclaredBrick()
        # Ensure getattr(...) returns None -> falls back to state keys.
        driver = MaterialPointDriver(brick)
        out = driver.run(_uniaxial_strain_ramp(5))
        assert set(out.iv_history.keys()) == {"sigma", "eps_p_eq", "eps_p"}


class TestTangentHistory:
    def test_tangent_history_shape_and_value(self):
        """tangent=True -> (N, 6, 6) history equal to the elastic stiffness."""
        brick = ElasticStubBrick()
        driver = MaterialPointDriver(brick)
        out = driver.run(_uniaxial_strain_ramp(4), tangent=True)
        assert out.tangent_history is not None
        assert out.tangent_history.shape == (4, 6, 6)
        for step in range(4):
            np.testing.assert_allclose(out.tangent_history[step], brick.C, rtol=1e-12)


class TestTemperaturePath:
    def test_T_path_threaded_to_law(self):
        """T_path is passed per-step as T=...; recorded by a probing brick."""
        seen_T: list = []

        class ThermalProbeBrick(ElasticStubBrick):
            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                seen_T.append(T)
                return super().integrate(state, delta_eps, dt, T=T, tangent=tangent)

        driver = MaterialPointDriver(ThermalProbeBrick())
        T_path = np.array([300.0, 310.0, 320.0])
        driver.run(_uniaxial_strain_ramp(3), T_path=T_path)
        assert seen_T == [300.0, 310.0, 320.0]

    def test_no_T_kwarg_when_T_path_none(self):
        """When T_path is None the law is called without a T kwarg."""

        class NoTBrick:
            internal_variables: ClassVar[list] = ["eps_p_eq"]

            def __init__(self):
                self.C = _isotropic_voigt_stiffness(200e9, 0.3)

            def initial_state(self):
                return {"sigma": np.zeros(6), "eps_p_eq": 0.0}

            def integrate(self, state, delta_eps, dt):  # no T kwarg at all
                sigma = np.asarray(state["sigma"]) + self.C @ np.asarray(delta_eps)
                return sigma, {"sigma": sigma, "eps_p_eq": 0.0}

        out = MaterialPointDriver(NoTBrick()).run(_uniaxial_strain_ramp(3))
        assert out.sigma_history.shape == (3, 6)


# ---------------------------------------------------------------------------
# Failure-route / degenerate-input coverage
# ---------------------------------------------------------------------------


class TestFailureRoutes:
    def test_empty_path_yields_empty_histories(self):
        out = MaterialPointDriver(ElasticStubBrick()).run([])
        assert out.sigma_history.shape == (0, 6)
        assert set(out.iv_history.keys()) == {"eps_p_eq", "eps_p"}
        for arr in out.iv_history.values():
            assert arr.shape == (0,)
        assert out.tangent_history is None

    def test_wrong_voigt_width_raises(self):
        with pytest.raises(ValueError, match=r"\(N, 6\)"):
            MaterialPointDriver(ElasticStubBrick()).run(np.zeros((4, 5)))

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf])
    def test_non_finite_strain_raises(self, bad_val):
        bad = _uniaxial_strain_ramp(3)
        bad[1, 0] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            MaterialPointDriver(ElasticStubBrick()).run(bad)

    def test_T_path_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="does not match"):
            MaterialPointDriver(ElasticStubBrick()).run(
                _uniaxial_strain_ramp(5), T_path=np.array([300.0, 310.0])
            )

    @pytest.mark.parametrize("bad_dt", [0.0, np.nan])
    def test_nonpositive_or_nonfinite_dt_raises(self, bad_dt):
        with pytest.raises(ValueError, match="dt must be"):
            MaterialPointDriver(ElasticStubBrick(), dt=bad_dt)

    def test_law_without_integrate_raises(self):
        class NotALaw:
            pass

        with pytest.raises(TypeError, match="integrate"):
            MaterialPointDriver(NotALaw())

    def test_declared_iv_missing_from_initial_state_raises(self):
        class BadDeclBrick(ElasticStubBrick):
            internal_variables: ClassVar[list] = ["eps_p_eq", "does_not_exist"]

        with pytest.raises(ValueError, match="absent from the"):
            MaterialPointDriver(BadDeclBrick()).run(_uniaxial_strain_ramp(2))

    def test_missing_state0_and_no_initial_state_raises(self):
        class NoInitBrick:
            internal_variables: ClassVar[list] = ["x"]

            def integrate(self, state, delta_eps, dt):
                return np.zeros(6), dict(state)

        with pytest.raises(ValueError, match="No initial state"):
            MaterialPointDriver(NoInitBrick()).run(_uniaxial_strain_ramp(2))

    def test_explicit_state0_overrides_initial_state(self):
        """A caller-supplied state0 seeds a nonzero prior stress."""
        brick = ElasticStubBrick()
        seed = {
            "sigma": np.array([1e6, 0, 0, 0, 0, 0], dtype=np.float64),
            "eps_p_eq": 0.0,
            "eps_p": np.zeros(6),
        }
        result = MaterialPointDriver(brick).run(_uniaxial_strain_ramp(1), state0=seed)
        np.testing.assert_allclose(
            result.sigma_history[0, 0], 1e6 + brick.C[0, 0] * 1e-4, rtol=1e-12
        )

    def test_tangent_requested_but_law_returns_2_tuple_raises(self):
        class NoTangentBrick(ElasticStubBrick):
            def integrate(self, state, delta_eps, dt, T=None, tangent=False):
                sigma = np.asarray(state["sigma"]) + self.C @ np.asarray(delta_eps)
                return sigma, {
                    "sigma": sigma,
                    "eps_p_eq": 0.0,
                    "eps_p": np.zeros(6),
                }  # ignores tangent flag

        with pytest.raises(ValueError, match="tangent"):
            MaterialPointDriver(NoTangentBrick()).run(_uniaxial_strain_ramp(2), tangent=True)

    def test_history_not_aliased_across_steps(self):
        """A brick reusing a mutated buffer must not corrupt recorded history."""

        class MutatingBrick:
            internal_variables: ClassVar[list] = ["eps_p"]

            def __init__(self):
                self.C = _isotropic_voigt_stiffness(200e9, 0.3)
                self._buf = np.zeros(6)  # single reused buffer (adversarial)

            def initial_state(self):
                return {"sigma": np.zeros(6), "eps_p": self._buf}

            def integrate(self, state, delta_eps, dt):
                sigma = np.asarray(state["sigma"]) + self.C @ np.asarray(delta_eps)
                self._buf += delta_eps  # mutate the shared buffer in place
                return sigma, {"sigma": sigma, "eps_p": self._buf}

        out = MaterialPointDriver(MutatingBrick()).run(_uniaxial_strain_ramp(3, 1e-4))
        # If history aliased the shared buffer, all three rows would be identical
        # (the final mutated value). Correct behavior: strictly increasing xx.
        expected = np.array([1e-4, 2e-4, 3e-4])
        np.testing.assert_allclose(out.iv_history["eps_p"][:, 0], expected, rtol=1e-12)
