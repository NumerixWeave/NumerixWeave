"""Independent small-strain HEX8 kinematics and isotropic J2 point reference."""

from itertools import product

import numpy as np
from scipy.optimize import brentq

# The CPP acceptance tolerance sets elastic onset. Constitutive comparisons use
# the independent explicit fixture budgets, while strain uses its assembly budget.
CPP_RELATIVE_RESIDUAL = 1e-6
CONSTITUTIVE_RTOL = 2e-6
HEATING_RTOL = 3e-6
KINEMATIC_RTOL = 1e-10
SCALED_ATOL = 1e-12
_VOIGT_ONE = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
_VOIGT_METRIC = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def hex8_gradients(position, connectivity):
    """Evaluate shape gradients on the fixture's rectangular unit bricks."""
    c = 1 / np.sqrt(3)
    points = tuple(product((-c, c), repeat=3))
    gradients = np.empty((len(connectivity), len(points), 8, 3))
    for element, nodes in enumerate(connectivity):
        x = position[nodes]
        corners = np.sign(x - x.mean(axis=0))
        for gp, point in enumerate(points):
            factors = 1.0 + corners * point
            d_natural = np.column_stack(
                [
                    corners[:, axis] * np.prod(np.delete(factors, axis, axis=1), axis=1) / 8
                    for axis in range(3)
                ]
            )
            gradients[element, gp] = d_natural @ np.linalg.inv(x.T @ d_natural)
    return gradients


def small_strain(displacement, connectivity, gradients):
    """Reconstruct tensorial Voigt strain from the nodal kinematic path."""
    grad_u = np.einsum("eni,egnj->egij", displacement[connectivity], gradients)
    strain = 0.5 * (grad_u + grad_u.swapaxes(-1, -2))
    return np.stack([strain[..., i, j] for i, j in _VOIGT], axis=-1)


def initial_state(peeq, temperature):
    """Start from the prescribed stress-free geometry and authored material seeds."""
    return {
        "Strain": np.zeros((*peeq.shape, 6)),
        "Stress": np.zeros((*peeq.shape, 6)),
        "PEEQ": peeq.copy(),
        "El_Temp": temperature.copy(),
    }


def rate_factor(rate, plastic):
    """Return the authored PowerLaw rate factor with its lower and upper caps."""
    return np.clip((1.0 + np.maximum(rate, 0.0) / plastic.edot0) ** plastic.m, 1.0, 1e8)


def _consistency(dp, q_trial, shear, peeq, plastic, thermal_factor, dt):
    rate = rate_factor(dp / dt, plastic)
    flow = plastic.sigma0 * (1 + (peeq + dp) / plastic.eps0) ** plastic.n
    return q_trial - 3 * shear * dp - flow * thermal_factor * rate


def advance_powerlaw(previous, strain, dt, cards, owners):
    """Solve the scalar consistency equation and advance the oracle's own state."""
    trial = {
        "Strain": strain,
        "Stress": np.empty_like(strain),
        "PEEQ": np.empty_like(previous["PEEQ"]),
        "EPrate": np.empty_like(previous["PEEQ"]),
        "El_Temp": np.empty_like(previous["El_Temp"]),
    }
    delta_strain = strain - previous["Strain"]
    for element, owner in enumerate(owners):
        card = cards[owner]
        elastic, plastic, thermal = card.Elastic, card.Plastic, card.Thermal
        shear = elastic.E / (2 * (1 + elastic.nu))
        bulk = elastic.E / (3 * (1 - 2 * elastic.nu))
        lame = bulk - 2 * shear / 3
        heating = thermal.QT_factor / (elastic.rho * thermal.specific_heat)
        for gp, dstrain in enumerate(delta_strain[element]):
            peeq = previous["PEEQ"][element, gp]
            temperature = previous["El_Temp"][element, gp]
            stress_trial = (
                previous["Stress"][element, gp]
                + 2 * shear * dstrain
                + lame * dstrain[:3].sum() * _VOIGT_ONE
            )
            mean_trial = stress_trial[:3].mean()
            deviator_trial = stress_trial - mean_trial * _VOIGT_ONE
            q_trial = np.sqrt(1.5 * np.dot(_VOIGT_METRIC * deviator_trial, deviator_trial))
            thermal_factor = (
                1.0
                if plastic.k == 0.0
                else 1 - np.clip(temperature / plastic.T_melt, 0.0, 1.0) ** plastic.k
            )
            onset = plastic.sigma0 * (1 + peeq / plastic.eps0) ** plastic.n * thermal_factor
            increment = 0.0
            stress = stress_trial
            if q_trial > (1 + CPP_RELATIVE_RESIDUAL) * onset:
                increment = brentq(
                    _consistency,
                    0.0,
                    q_trial / (3 * shear),
                    args=(q_trial, shear, peeq, plastic, thermal_factor, dt),
                    xtol=1e-15,
                )
                stress = (
                    mean_trial * _VOIGT_ONE + (1 - 3 * shear * increment / q_trial) * deviator_trial
                )
            q_returned = q_trial - 3 * shear * increment
            trial["Stress"][element, gp] = stress
            trial["PEEQ"][element, gp] = peeq + increment
            trial["EPrate"][element, gp] = increment / dt
            trial["El_Temp"][element, gp] = temperature + heating * increment * q_returned
    return trial


def compare_history(actual, reference, initial, young, dt, *, stress_component_bound=None):
    """Check observed accepted state against the independent trajectory."""
    expected = {
        "Strain": (reference["Strain"], 1.0, KINEMATIC_RTOL, 0.0),
        "Stress": (reference["Stress"], young, CONSTITUTIVE_RTOL, 0.0),
        "PEEQ": (reference["PEEQ"], 1.0, CONSTITUTIVE_RTOL, initial["PEEQ"]),
        "EPrate": (reference["EPrate"], 1.0 / dt, CONSTITUTIVE_RTOL, 0.0),
        "El_Temp": (reference["El_Temp"], 300.0, HEATING_RTOL, initial["El_Temp"]),
    }
    errors = {}
    for name, (target, scale, rtol, initial_value) in expected.items():
        observed = actual[name] - initial_value
        prediction = target - initial_value
        assert np.isfinite(observed).all(), name
        if name == "Stress" and stress_component_bound is not None:
            budget = np.maximum(
                rtol * np.abs(prediction) + SCALED_ATOL * scale, stress_component_bound
            )
            np.testing.assert_array_less(
                np.abs(observed - prediction), np.nextafter(budget, np.inf), err_msg=name
            )
        else:
            np.testing.assert_allclose(
                observed / scale, prediction / scale, rtol=rtol, atol=SCALED_ATOL, err_msg=name
            )
        errors[name] = float(np.max(np.abs(observed - prediction)))
    return errors
