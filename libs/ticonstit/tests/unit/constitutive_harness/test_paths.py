"""Harness path builders (``uniaxial_cyclic``, ``temperature_ramp``) and history assertions
(``assert_monotonic_iv``, ``assert_bounded``)."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from constitutive_harness import (
    MaterialPointDriver,
    StepOutput,
    assert_bounded,
    assert_monotonic_iv,
    temperature_ramp,
    uniaxial_cyclic,
)
from constitutive_harness.harness import _VOIGT_DIM

# ---------------------------------------------------------------------------
# uniaxial_cyclic
# ---------------------------------------------------------------------------


class TestUniaxialCyclic:
    def test_cumsum_reproduces_triangular_waveform(self):
        """The cumulative sum of the increments traces the triangular eps_11 wave."""
        amplitude = 0.01
        steps_per_half = 10
        n_cycles = 2
        path = uniaxial_cyclic(amplitude, n_cycles, steps_per_half)
        assert path.shape == (4 * steps_per_half, _VOIGT_DIM)
        assert path.dtype == np.float64
        np.testing.assert_array_equal(path[:, 1:], 0.0)  # only eps_11 carries the wave
        cum = np.cumsum(path[:, 0])

        # Half-cycle 1 (rows 0..9): ramps 0 -> +amplitude.
        np.testing.assert_allclose(cum[steps_per_half - 1], amplitude, rtol=1e-12, atol=0)
        # Half-cycle 2 (rows 10..19): ramps +amplitude -> -amplitude, so it
        # must cross back through (near) zero at its midpoint...
        mid_h2 = steps_per_half + steps_per_half // 2 - 1
        assert abs(cum[mid_h2]) < amplitude / 2.0, (
            "descending half-cycle should pass back through the vicinity of "
            "zero, not stay pinned near a peak"
        )
        # ...and land exactly on the trough at its end.
        np.testing.assert_allclose(cum[2 * steps_per_half - 1], -amplitude, rtol=1e-12, atol=0)
        # Half-cycle 3 (rows 20..29): -amplitude -> +amplitude (full range).
        np.testing.assert_allclose(cum[3 * steps_per_half - 1], amplitude, rtol=1e-12, atol=0)
        # Half-cycle 4 (rows 30..39): +amplitude -> -amplitude (full range);
        # final trough.
        np.testing.assert_allclose(cum[4 * steps_per_half - 1], -amplitude, rtol=1e-12, atol=0)

        # Bounded within [-amplitude, +amplitude] everywhere (small float
        # slack for the running sum).
        assert np.all(cum <= amplitude + 1e-12)
        assert np.all(cum >= -amplitude - 1e-12)

    @pytest.mark.parametrize(
        "amplitude,n_cycles,steps_per_half,match",
        [
            (0.01, 0, 10, "n_cycles"),
            (0.01, 2, 0, "steps_per_half"),
            (float("nan"), 2, 10, "amplitude"),
            (0.01, 2.5, 10, "n_cycles"),
            (0.01, 2, 10.5, "steps_per_half"),
            # Non-finite integer args raise ValueError, not OverflowError from int(inf).
            (0.01, float("inf"), 10, "n_cycles"),
            (0.01, 2, float("nan"), "steps_per_half"),
        ],
    )
    def test_invalid_arguments_raise(self, amplitude, n_cycles, steps_per_half, match):
        with pytest.raises(ValueError, match=match):
            uniaxial_cyclic(amplitude, n_cycles, steps_per_half)


# ---------------------------------------------------------------------------
# temperature_ramp
# ---------------------------------------------------------------------------


class TestTemperatureRamp:
    def test_endpoints_and_length(self):
        T = temperature_ramp(T_start=300.0, T_end=500.0, n_steps=21)
        assert T.shape == (21,)
        assert T[0] == pytest.approx(300.0)
        assert T[-1] == pytest.approx(500.0)
        assert np.all(np.diff(T) > 0)  # ascending ramp here -> monotone increasing

    def test_descending_ramp(self):
        T = temperature_ramp(T_start=800.0, T_end=300.0, n_steps=6)
        assert T[0] == pytest.approx(800.0)
        assert T[-1] == pytest.approx(300.0)
        assert np.all(np.diff(T) < 0)

    def test_constant_ramp_when_start_equals_end(self):
        T = temperature_ramp(T_start=300.0, T_end=300.0, n_steps=5)
        np.testing.assert_array_equal(T, 300.0)

    def test_n_steps_less_than_two_raises(self):
        with pytest.raises(ValueError, match="n_steps"):
            temperature_ramp(300.0, 500.0, n_steps=1)

    def test_non_finite_temperature_raises(self):
        with pytest.raises(ValueError, match="finite"):
            temperature_ramp(float("nan"), 500.0, n_steps=5)

    def test_non_integer_n_steps_raises(self):
        with pytest.raises(ValueError, match="n_steps"):
            temperature_ramp(300.0, 500.0, n_steps=5.5)

    def test_non_finite_n_steps_raises(self):
        with pytest.raises(ValueError, match="n_steps"):
            temperature_ramp(300.0, 500.0, n_steps=float("inf"))

    def test_driver_accepts_temperature_ramp_without_error(self):
        """The ramp threads through the driver to a law that requires ``T``."""
        n_steps = 8
        strain_path = np.zeros((n_steps, _VOIGT_DIM), dtype=np.float64)
        strain_path[:, 0] = 1e-4
        T_path = temperature_ramp(T_start=300.0, T_end=650.0, n_steps=n_steps)

        driver = MaterialPointDriver(_ThermalProbeStub())
        out = driver.run(strain_path, T_path=T_path)

        assert out.sigma_history.shape == (n_steps, _VOIGT_DIM)
        np.testing.assert_allclose(out.iv_history["last_T"], T_path, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# assert_monotonic_iv
# ---------------------------------------------------------------------------


class TestAssertMonotonicIv:
    def test_passes_on_monotone_increasing(self):
        """A plateau (equal consecutive values) is not a decrease."""
        history = {"peeq": np.array([0.0, 0.001, 0.001, 0.003, 0.01])}
        assert_monotonic_iv(history, "peeq")  # must not raise

    def test_raises_on_decreasing_sequence(self):
        history = {"peeq": np.array([0.0, 0.002, 0.001, 0.003])}
        with pytest.raises(AssertionError, match="peeq"):
            assert_monotonic_iv(history, "peeq")

    def test_accepts_step_output(self):
        out = StepOutput(
            sigma_history=np.zeros((3, 6)),
            iv_history={"peeq": np.array([0.0, 0.1, 0.2])},
        )
        assert_monotonic_iv(out, "peeq")

    def test_missing_key_raises_keyerror(self):
        with pytest.raises(KeyError):
            assert_monotonic_iv({"peeq": np.array([0.0, 0.1])}, "damage")

    def test_non_scalar_iv_raises_valueerror(self):
        history = {"eps_p": np.zeros((5, 6))}
        with pytest.raises(ValueError, match="scalar"):
            assert_monotonic_iv(history, "eps_p")

    def test_trivial_short_history_does_not_raise(self):
        assert_monotonic_iv({"peeq": np.array([0.0])}, "peeq")
        assert_monotonic_iv({"peeq": np.array([])}, "peeq")

    def test_nan_in_history_raises_assertionerror(self):
        """NaN defeats every ``<``/``>`` comparison, so it must fail loud explicitly."""
        history = {"peeq": np.array([0.0, 0.1, np.nan, 0.05])}
        with pytest.raises(AssertionError, match="non-finite"):
            assert_monotonic_iv(history, "peeq")


# ---------------------------------------------------------------------------
# assert_bounded
# ---------------------------------------------------------------------------


class TestAssertBounded:
    def test_passes_when_in_range(self):
        history = {"damage": np.array([0.0, 0.2, 0.5, 0.9, 1.0])}
        assert_bounded(history, "damage", 0.0, 1.0)  # must not raise

    def test_raises_when_out_of_range(self):
        history = {"damage": np.array([0.0, 0.2, 1.5, 0.9])}
        with pytest.raises(AssertionError, match="damage"):
            assert_bounded(history, "damage", 0.0, 1.0)

    def test_raises_on_below_lower_bound(self):
        history = {"damage": np.array([-0.1, 0.2, 0.5])}
        with pytest.raises(AssertionError):
            assert_bounded(history, "damage", 0.0, 1.0)

    def test_accepts_step_output(self):
        out = StepOutput(
            sigma_history=np.zeros((3, 6)),
            iv_history={"damage": np.array([0.0, 0.5, 1.0])},
        )
        assert_bounded(out, "damage", 0.0, 1.0)

    def test_lo_greater_than_hi_raises_valueerror(self):
        with pytest.raises(ValueError, match="lo"):
            assert_bounded({"damage": np.array([0.5])}, "damage", 1.0, 0.0)

    def test_nan_in_history_raises_assertionerror(self):
        """A NaN is neither below ``lo`` nor above ``hi``; it must fail loud explicitly."""
        history = {"damage": np.array([0.0, 0.5, np.nan, 0.9])}
        with pytest.raises(AssertionError, match="non-finite"):
            assert_bounded(history, "damage", 0.0, 1.0)

    def test_works_elementwise_on_voigt_iv(self):
        """Non-scalar IVs (e.g. a Voigt-6 plastic strain) are checked
        elementwise, not just per-step."""
        eps_p = np.zeros((4, 6))
        eps_p[2, 3] = 2.0  # one out-of-range shear component at step 2
        history = {"eps_p": eps_p}
        with pytest.raises(AssertionError, match="step 2"):
            assert_bounded(history, "eps_p", -1.0, 1.0)


# ---------------------------------------------------------------------------
# Local stub bricks (kept independent of test_driver.py's ElasticStubBrick)
# ---------------------------------------------------------------------------


def _isotropic_voigt_stiffness(E: float, nu: float) -> np.ndarray:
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


class _ElasticStub:
    """Minimal linear-elastic law/brick used to drive real paths end-to-end."""

    internal_variables: ClassVar[list] = ["eps_p_eq"]

    def __init__(self, E: float = 200e9, nu: float = 0.3) -> None:
        self.C = _isotropic_voigt_stiffness(E, nu)

    def initial_state(self) -> dict:
        return {"sigma": np.zeros(_VOIGT_DIM), "eps_p_eq": 0.0}

    def integrate(self, state, delta_eps, dt, T=None, tangent=False):
        sigma = np.asarray(state["sigma"]) + self.C @ np.asarray(delta_eps)
        new_state = {"sigma": sigma, "eps_p_eq": state["eps_p_eq"]}
        if tangent:
            return sigma, new_state, self.C.copy()
        return sigma, new_state


class _ThermalProbeStub(_ElasticStub):
    """Elastic stub that records the T kwarg it was called with as an IV, so
    a test can assert the temperature path was actually threaded through to
    the law at every step (not just that the driver accepted the array)."""

    internal_variables: ClassVar[list] = ["eps_p_eq", "last_T"]

    def initial_state(self) -> dict:
        state = super().initial_state()
        state["last_T"] = float("nan")
        return state

    def integrate(self, state, delta_eps, dt, T=None, tangent=False):
        sigma, new_state = super().integrate(state, delta_eps, dt, T=T, tangent=False)
        new_state["last_T"] = float(T) if T is not None else float("nan")
        if tangent:
            return sigma, new_state, self.C.copy()
        return sigma, new_state
