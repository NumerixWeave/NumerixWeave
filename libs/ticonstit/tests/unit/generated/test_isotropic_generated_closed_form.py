"""The isotropic generated laws' ``eval_components`` equal closed-form NumPy formulas.

The references are written here from the law specs in ``laws/plasticity/*.yaml`` (plus the
optional SwiftVoce rate and thermal factors its carrier documents), independently of the
carriers. Values are checked at rtol 1e-12 and the analytic derivatives at rtol 1e-10; the
NumPy derivatives are themselves checked against central finite differences of the NumPy
values, so a wrong reference derivative cannot pass. Probe points stay inside every floor and
clamp (p, edot >= 1e-3, T_ref < T < T_melt), where the carriers' guards are inactive. The
fractional powers of the plastic strain are the exception: the carriers shift their base by
``_SHIFT`` everywhere (``(p + p0 + 1e-12)^n``, so that ``R`` and ``dR`` stay an exact pair at
``p = 0``), which moves ``R`` by up to 9e-11 and ``dR`` by up to 7e-10 relative at these
points, so the references carry the same shift.

These are the laws a tifem material card may name; the card route reads nothing else from a
law than ``__init__(params, ti_type)`` and ``eval_components``.
"""

import itertools

import numpy as np
import pytest
import taichi as ti

from ticonstit import registry

pytestmark = pytest.mark.usefixtures("skip_if_no_taichi")

_RTOL_VALUE = 1e-12
_RTOL_DERIVATIVE = 1e-10
_YIELD_SCALE = 1.3

_PEEQ = (1.0e-3, 0.02, 0.15, 0.6)  # [-]
_EDOT = (1.0e-3, 0.7, 50.0, 3.0e3)  # [1/s]
_TEMPERATURE = (300.0, 450.0, 900.0)  # [K]
# Shift of the strain base of every fractional power of p in the carriers [-].
_SHIFT = 1e-12
_POINTS = np.array(list(itertools.product(_PEEQ, _EDOT, _TEMPERATURE)), dtype=np.float64)


@ti.kernel
def _evaluate(
    model: ti.template(), points: ti.types.ndarray(), out: ti.types.ndarray(), scale: ti.f64
):
    for i in range(points.shape[0]):
        R, H, Q, dR, dH, dQ = model.eval_components(points[i, 0], points[i, 1], points[i, 2], scale)
        out[i, 0] = R
        out[i, 1] = H
        out[i, 2] = Q
        out[i, 3] = dR
        out[i, 4] = dH
        out[i, 5] = dQ


def _device(law: str, params: dict) -> np.ndarray:
    model = registry.get("plasticity", law).cls(params, ti_type=ti.f64)
    out = np.zeros((_POINTS.shape[0], 6), dtype=np.float64)
    _evaluate(model, _POINTS, out, _YIELD_SCALE)
    return out


# --- references ---------------------------------------------------------------------------


def _swift_voce(p, edot, T, c):
    R = (
        c["sigma0"]
        + c["Q_inf"] * (1.0 - np.exp(-c["b"] * p))
        + c["K"] * ((p + c["p0"] + _SHIFT) ** c["n"] - c["p0"] ** c["n"])
    )
    H = (1.0 + edot / c["edot0"]) ** c["m"]
    Q = np.exp(-c["alpha"] * (T - c["T_ref"]))
    dR = c["Q_inf"] * c["b"] * np.exp(-c["b"] * p) + c["K"] * c["n"] * (p + c["p0"] + _SHIFT) ** (
        c["n"] - 1.0
    )
    dH = c["m"] * (1.0 + edot / c["edot0"]) ** (c["m"] - 1.0) / c["edot0"]
    dQ = -c["alpha"] * Q
    return R, H, Q, dR, dH, dQ


def _johnson_cook(p, edot, T, c):
    theta = (T - c["T_ref"]) / (c["T_melt"] - c["T_ref"])
    R = c["A"] + c["B"] * (p + _SHIFT) ** c["n_JC"]
    H = 1.0 + c["C_JC"] * np.log1p(edot / c["edot_ref"])
    Q = 1.0 - theta ** c["m_JC"]
    dR = c["B"] * c["n_JC"] * (p + _SHIFT) ** (c["n_JC"] - 1.0)
    dH = c["C_JC"] / (c["edot_ref"] + edot)
    dQ = -c["m_JC"] * theta ** (c["m_JC"] - 1.0) / (c["T_melt"] - c["T_ref"])
    return R, H, Q, dR, dH, dQ


def _zerilli_armstrong(variant):
    def law(p, edot, T, c):
        activation = np.exp((-c["C3"] + c["C4"] * np.log(edot)) * T)
        if variant == "BCC":
            R = c["C0"] + c["C1"] * activation + c["C5"] * (p + _SHIFT) ** c["n"]
            dR = c["C5"] * c["n"] * (p + _SHIFT) ** (c["n"] - 1.0)
        else:
            R = c["C0"] + c["C2"] * np.sqrt(p + _SHIFT) * activation
            dR = 0.5 * c["C2"] * activation / np.sqrt(p + _SHIFT)
        one, zero = np.ones_like(p), np.zeros_like(p)
        return R, one, one, dR, zero, zero

    return law


_SWIFT_VOCE = {
    "sigma0": 300.0e6,
    "Q_inf": 150.0e6,
    "b": 12.0,
    "K": 400.0e6,
    "n": 0.4,
    "p0": 2.0e-3,
    "edot0": 1.0,
    "m": 0.03,
    "alpha": 1.5e-3,
    "T_ref": 293.0,
}
_JOHNSON_COOK = {
    "A": 90.0e6,
    "B": 292.0e6,
    "n_JC": 0.31,
    "C_JC": 0.025,
    "m_JC": 1.09,
    "T_ref": 298.0,
    "T_melt": 1356.0,
    "edot_ref": 1.0,
}
_ZERILLI_ARMSTRONG = {
    "C0": 50.0e6,
    "C1": 900.0e6,
    "C2": 600.0e6,
    "C3": 3.0e-3,
    "C4": 1.5e-4,
    "C5": 250.0e6,
    "n": 0.45,
}

CASES = {
    "SwiftVoce": ("SwiftVoce", _SWIFT_VOCE, _swift_voce),
    "JohnsonCookGenerated": ("JohnsonCookGenerated", _JOHNSON_COOK, _johnson_cook),
    "ZerilliArmstrong-BCC": ("ZerilliArmstrong", _ZERILLI_ARMSTRONG, _zerilli_armstrong("BCC")),
    "ZerilliArmstrong-FCC": (
        "ZerilliArmstrong",
        {**_ZERILLI_ARMSTRONG, "variant": "FCC"},
        _zerilli_armstrong("FCC"),
    ),
}


def _reference(formula, params):
    p, edot, T = _POINTS.T
    R, H, Q, dR, dH, dQ = (np.broadcast_to(v, p.shape) for v in formula(p, edot, T, params))
    return np.stack([_YIELD_SCALE * R, H, Q, _YIELD_SCALE * dR, dH, dQ], axis=1)


@pytest.mark.parametrize("case", list(CASES))
def test_eval_components_equals_closed_form(case):
    law, params, formula = CASES[case]
    device = _device(law, params)
    expected = _reference(formula, params)
    np.testing.assert_allclose(device[:, :3], expected[:, :3], rtol=_RTOL_VALUE, atol=0.0)
    np.testing.assert_allclose(device[:, 3:], expected[:, 3:], rtol=_RTOL_DERIVATIVE, atol=1e-300)


@pytest.mark.parametrize("case", list(CASES))
def test_reference_derivatives_match_finite_differences(case):
    """Each NumPy derivative is the central difference of its NumPy value (rel. step 1e-6)."""
    _law, params, formula = CASES[case]
    p, edot, T = _POINTS.T
    analytic = formula(p, edot, T, params)
    for value_index, derivative_index, axis in ((0, 3, 0), (1, 4, 1), (2, 5, 2)):
        h = 1.0e-6 * _POINTS[:, axis]
        plus, minus = _POINTS.copy(), _POINTS.copy()
        plus[:, axis] += h
        minus[:, axis] -= h
        fd = (
            np.broadcast_to(formula(*plus.T, params)[value_index], p.shape)
            - np.broadcast_to(formula(*minus.T, params)[value_index], p.shape)
        ) / (2.0 * h)
        scale = np.maximum(np.abs(np.broadcast_to(analytic[value_index], p.shape)), 1.0)
        np.testing.assert_allclose(
            np.broadcast_to(analytic[derivative_index], p.shape) * _POINTS[:, axis] / scale,
            fd * _POINTS[:, axis] / scale,
            rtol=0.0,
            atol=1e-7,
        )
