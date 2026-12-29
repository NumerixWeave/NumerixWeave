"""Independent Aravas return of the classical GTN law at a point under uniaxial strain.

``reference`` advances one step of a column element whose lateral strain is held: the mean
and von Mises stress follow the elastic predictor of the axial strain increment and return
to the Gurson–Tvergaard–Needleman surface along the normal, solved as one scalar root. With
``finite`` the increment is the midpoint rate of the axial stretch (total-Lagrangian
corotational update, no rotation on this path) and the reported strain is Green–Lagrange;
without it the increment is the small-strain difference and the strain is the axial strain.
Linear hardening in the matrix strain, taken at the end of the step, no nucleation, below
coalescence.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def seed(card):
    """State of an unloaded point of ``card``."""
    return {
        "Hydro": 0.0,
        "q": 0.0,
        "PEEQ": 0.0,
        "VolFrc": card.GTN.initial_void_fraction,
        "El_Temp": 293.15,
        "SNUMX": 0.0,
    }


def reference(card, previous, old_axial, axial, dt, *, finite=True):
    """Independent Aravas root below coalescence under axial tension."""
    elastic, plastic, gtn, thermal = card.Elastic, card.Plastic, card.GTN, card.Thermal
    shear = elastic.E / (2 * (1 + elastic.nu))
    bulk = elastic.E / (3 * (1 - 2 * elastic.nu))
    strain = axial - old_axial
    if finite:
        strain /= 1 + 0.5 * (axial + old_axial)
    p_trial = previous["Hydro"] + bulk * strain
    q_trial = previous["q"] + 2 * shear * strain
    f0, peeq0 = previous["VolFrc"], previous["PEEQ"]
    hardening = plastic.sigma0 / plastic.eps0
    start = plastic.sigma0 + hardening * peeq0

    def matrix_increment(work):
        """Root ``x`` of ``(1 - f0) x (start + hardening x) = work``."""
        w = work / (1 - f0)
        return 2 * w / (start + np.sqrt(start**2 + 4 * hardening * w))

    def yield_value(p, q, f, strength):
        a = 1.5 * gtn.q2 * p / strength
        return (q / strength) ** 2 + 2 * gtn.q1 * f * np.cosh(a) - 1 - (gtn.q1 * f) ** 2

    def state(volume):
        p = p_trial - bulk * volume
        f = f0 + (1 - f0) * volume

        def mises(strength):
            a = 1.5 * gtn.q2 * p / strength
            dphi_dp = 3 * gtn.q1 * gtn.q2 * f * np.sinh(a) / strength
            # Normality eliminates the deviatoric increment for positive mean stress.
            return q_trial * dphi_dp / (dphi_dp + 6 * shear * volume / strength**2)

        def work(q):
            return p * volume + q * (q_trial - q) / (3 * shear)

        # The flow stress is that of the matrix strain at the end of the step.
        def mismatch(strength):
            return strength - start - hardening * matrix_increment(work(mises(strength)))

        largest = start + hardening * matrix_increment(p * volume + q_trial**2 / (12 * shear))
        # Widened on both sides: without plastic work the root is at ``start`` up to round-off.
        strength = brentq(
            mismatch,
            start * (1 - 1e-9),
            largest * (1 + 1e-9),
            xtol=1e-14 * start,
            rtol=1e-15,
            maxiter=200,
        )
        return p, mises(strength), f, strength

    def residual(volume):
        return yield_value(*state(volume))

    volume = deviator = 0.0
    p, q, f = p_trial, q_trial, f0
    if yield_value(p_trial, q_trial, f0, start) > 1e-6:
        assert p_trial > 0 and q_trial > 0
        assert 0 < f0 < f0 + (1 - f0) * p_trial / bulk < gtn.fc
        volume = brentq(residual, 0.0, p_trial / bulk, xtol=1e-15)
        p, q, f, _strength = state(volume)
        deviator = (q_trial - q) / (3 * shear)
        assert 0 < f < gtn.fc and q > 0 and volume >= 0 and deviator >= 0
    work = p * volume + q * deviator
    peeq = peeq0 + matrix_increment(work)
    peak = plastic.sigma0 * (1 + peeq / plastic.eps0) + p
    return {
        "Stress": [p - q / 3, p - q / 3, p + 2 * q / 3, 0.0, 0.0, 0.0],
        "Strain": [0.0, 0.0, 0.5 * ((1 + axial) ** 2 - 1) if finite else axial, 0.0, 0.0, 0.0],
        "PEEQ": peeq,
        "EPrate": (peeq - peeq0) / dt,
        "VolFrc": f,
        "Fstar": f,
        # Macroscopic work over the porous heat capacity (1 - f0) rho cp: the matrix work.
        "El_Temp": previous["El_Temp"]
        + thermal.QT_factor * work / ((1 - f0) * elastic.rho * thermal.specific_heat),
        "Hydro": p,
        "q": q,
        "SNUMX": max(peak, previous["SNUMX"]),
        "IsNuc": int(peak > previous["SNUMX"]),
    }
