"""NixonRateHardening: components, derivatives and floors against the NumPy oracle.

Also covers f32 underflow, pre-init subnormal rejection, card validation, the
zero-exponent limit, and the clamped rate law inside the associative J2 block.
"""

import gc
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.oracles import nixon_reference as _ORACLE

from ticonstit import registry
from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
    _flow_rate_sensitivity,
    _flow_resistance,
)
from ticonstit.criteria import J2Criterion
from ticonstit.Stress_models import NixonRateHardening

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_SIGMA0, _EPS0, _N, _M, _EDOT0 = (float(value) for value in _ORACLE.MATERIAL["hardening"])
_CARD = {
    "sigma0": _SIGMA0,
    "eps0": _EPS0,
    "n": _N,
    "m": _M,
    "edot0": _EDOT0,
}
_HARDENING_F64 = NixonRateHardening(_CARD, ti.f64)
_HARDENING_F32 = NixonRateHardening(_CARD, ti.f32)
_F32_TINY = float(np.finfo(np.float32).tiny)
_DR_UNDERFLOW_F32 = NixonRateHardening(
    {**_CARD, "sigma0": 10.0 * _F32_TINY, "eps0": 0.0, "n": 1.0e-15}, ti.f32
)
_DH_UNDERFLOW_F32 = NixonRateHardening({**_CARD, "m": _F32_TINY, "edot0": 1.0e30}, ti.f32)
_R_RUNTIME_UNDERFLOW_F32 = NixonRateHardening(
    {**_CARD, "sigma0": 1.0e-30, "eps0": 0.0, "n": 0.5}, ti.f32
)
_DR_RUNTIME_UNDERFLOW_F32 = NixonRateHardening(
    {**_CARD, "sigma0": 1.0e-20, "eps0": 0.0, "n": 0.5}, ti.f32
)
_ZERO_DERIVATIVES_F32 = NixonRateHardening({**_CARD, "n": 0.0, "m": 0.0}, ti.f32)


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


@ti.kernel
def _evaluate_f64(
    hardening: ti.template(), peeq: ti.f64, edot: ti.f64, temperature: ti.f64, scale: ti.f64
) -> ti.types.vector(8, ti.f64):
    R, rate, thermal, dR, drate, dthermal = hardening.eval_components(
        peeq, edot, temperature, scale
    )
    static_flow, static_slope = hardening.static_yield(peeq, temperature, scale)
    return ti.Vector([R, rate, thermal, dR, drate, dthermal, static_flow, static_slope])


@ti.kernel
def _evaluate_f32(
    hardening: ti.template(), peeq: ti.f32, edot: ti.f32, temperature: ti.f32, scale: ti.f32
) -> ti.types.vector(8, ti.f32):
    R, rate, thermal, dR, drate, dthermal = hardening.eval_components(
        peeq, edot, temperature, scale
    )
    static_flow, static_slope = hardening.static_yield(peeq, temperature, scale)
    return ti.Vector([R, rate, thermal, dR, drate, dthermal, static_flow, static_slope])


@ti.kernel
def _evaluate_direct_f32(
    hardening: ti.template(), peeq: ti.f32, edot: ti.f32, scale: ti.f32
) -> ti.types.vector(4, ti.f32):
    return ti.Vector(
        [
            hardening.get_R(peeq, scale),
            hardening.get_dR(peeq, scale),
            hardening.get_H(edot),
            hardening.get_dH(edot),
        ]
    )


@ti.kernel
def _evaluate_flow_resistance_f32(
    hardening: ti.template(), peeq: ti.f32, dlam: ti.f32, scale: ti.f32
) -> ti.types.vector(2, ti.f32):
    flow, dflow = _flow_resistance(hardening, peeq, dlam, 1.0, 300.0, scale)
    return ti.Vector([flow, dflow])


def _expected_components(peeq: float, edot: float, scale: float = 1.0) -> np.ndarray:
    flow = _ORACLE.hardening(peeq, edot)
    dflow_dpeeq, dflow_dedot = _ORACLE.hardening_derivatives(peeq, edot)
    rate = max(edot, _ORACLE.EPS_RATE_MIN)
    rate_factor = (rate / _EDOT0) ** _M
    resistance = flow / rate_factor
    resistance_slope = dflow_dpeeq / rate_factor
    return np.array(
        [
            scale * resistance,
            rate_factor,
            1.0,
            scale * resistance_slope,
            dflow_dedot / resistance if edot >= _ORACLE.EPS_RATE_MIN else 0.0,
            0.0,
            scale * resistance * (_ORACLE.EPS_RATE_MIN / _EDOT0) ** _M,
            scale * resistance_slope * (_ORACLE.EPS_RATE_MIN / _EDOT0) ** _M,
        ]
    )


def test_nixon_hardening_value_derivatives_and_floors_match_oracle():
    """Certify both dtypes, source strain convention, and the clamped rate derivative."""

    probes = (
        (-0.1, -2.0),
        (0.0, 0.0),
        (_ORACLE.EPS_P_MIN, _ORACLE.EPS_RATE_MIN),
        (0.035, 0.01),
        (0.3, 12.0),
    )
    worst_error = 0.0
    for peeq, edot in probes:
        expected = _expected_components(peeq, edot, scale=0.7)
        result_f64 = _evaluate_f64(_HARDENING_F64, peeq, edot, 315.0, 0.7).to_numpy()
        result_f32 = _evaluate_f32(_HARDENING_F32, peeq, edot, 315.0, 0.7).to_numpy()
        np.testing.assert_allclose(result_f64, expected, rtol=2.0e-14, atol=2.0e-12)
        np.testing.assert_allclose(result_f32, expected, rtol=2.0e-6, atol=2.0e-4)
        worst_error = max(worst_error, float(np.max(np.abs(result_f64 - expected))))

    # Strain retains the source convention; rate is clamped with a right
    # derivative at the floor and a zero derivative strictly below it.
    below = _evaluate_f64(_HARDENING_F64, -0.1, -2.0, 315.0, 1.0).to_numpy()
    at_floor = _evaluate_f64(
        _HARDENING_F64,
        _ORACLE.EPS_P_MIN,
        _ORACLE.EPS_RATE_MIN,
        315.0,
        1.0,
    ).to_numpy()
    np.testing.assert_array_equal(np.delete(below, 4), np.delete(at_floor, 4))
    assert below[3] > 0.0
    assert below[4] == 0.0
    assert at_floor[4] > 0.0

    # Active-branch derivatives are checked independently by centered differences.
    peeq, edot, h_p, h_r = 0.08, 0.25, 1.0e-7, 1.0e-5
    direct = _evaluate_f64(_HARDENING_F64, peeq, edot, 315.0, 1.0).to_numpy()
    flow_p_plus = np.prod(
        _evaluate_f64(_HARDENING_F64, peeq + h_p, edot, 315.0, 1.0).to_numpy()[:3]
    )
    flow_p_minus = np.prod(
        _evaluate_f64(_HARDENING_F64, peeq - h_p, edot, 315.0, 1.0).to_numpy()[:3]
    )
    flow_r_plus = np.prod(
        _evaluate_f64(_HARDENING_F64, peeq, edot + h_r, 315.0, 1.0).to_numpy()[:3]
    )
    flow_r_minus = np.prod(
        _evaluate_f64(_HARDENING_F64, peeq, edot - h_r, 315.0, 1.0).to_numpy()[:3]
    )
    assert direct[3] * direct[1] == pytest.approx(
        (flow_p_plus - flow_p_minus) / (2.0 * h_p), rel=2.0e-9
    )
    assert direct[0] * direct[4] == pytest.approx(
        (flow_r_plus - flow_r_minus) / (2.0 * h_r), rel=2.0e-9
    )
    assert worst_error <= 3.0e-11


def test_nixon_hardening_preserves_representable_f32_derivatives():
    """Reject the algebraically wrong zero from underflowed intermediates."""

    strain_result = _evaluate_f32(_DR_UNDERFLOW_F32, 0.0, 0.0, 300.0, 1.0).to_numpy()
    rate_result = _evaluate_f32(
        _DH_UNDERFLOW_F32, 0.0, _DH_UNDERFLOW_F32.peeq_rate_floor, 300.0, 1.0
    ).to_numpy()

    expected_dR = np.float32(_DR_UNDERFLOW_F32.sigma0)
    expected_dH = np.float32(np.float32(_F32_TINY) / np.float32(_DH_UNDERFLOW_F32.peeq_rate_floor))
    assert strain_result[0] == expected_dR
    assert strain_result[3] == pytest.approx(expected_dR, rel=1.0e-5, abs=0.0)
    expected_gate_slope = expected_dR * np.float32((_ORACLE.EPS_RATE_MIN / _EDOT0) ** _M)
    assert strain_result[7] == pytest.approx(expected_gate_slope, rel=1.0e-5, abs=0.0)
    assert strain_result[3] != 0.0
    assert rate_result[1] == np.float32(1.0)
    assert rate_result[4] == expected_dH
    assert rate_result[4] != 0.0


def test_nixon_hardening_poisons_runtime_f32_underflow():
    """Fail loudly at components and the shared adapter without poisoning true zeros."""

    response = _evaluate_direct_f32(_R_RUNTIME_UNDERFLOW_F32, 0.0, 0.0, 0.25).to_numpy()
    response_eval = _evaluate_f32(_R_RUNTIME_UNDERFLOW_F32, 0.0, 0.0, 300.0, 0.25).to_numpy()
    adapter = _evaluate_flow_resistance_f32(_R_RUNTIME_UNDERFLOW_F32, 0.0, 0.0, 0.25).to_numpy()
    derivative_R = _evaluate_direct_f32(_DR_RUNTIME_UNDERFLOW_F32, 1.0e38, 0.0, 1.0).to_numpy()
    derivative_H = _evaluate_direct_f32(_DH_UNDERFLOW_F32, 0.0, 1.0e10, 1.0).to_numpy()
    zero_scale = _evaluate_direct_f32(_R_RUNTIME_UNDERFLOW_F32, 0.0, 0.0, 0.0).to_numpy()
    zero_exponents = _evaluate_direct_f32(_ZERO_DERIVATIVES_F32, 0.0, 0.0, 1.0).to_numpy()

    assert np.isnan(response[0])
    assert np.isnan(response[1])
    assert np.isnan(response_eval).all()
    assert np.isnan(adapter).all()

    assert np.isfinite(derivative_R[0]) and derivative_R[0] > 0.0
    assert np.isnan(derivative_R[1])
    assert np.isfinite(derivative_H[2]) and derivative_H[2] > 0.0
    assert np.isnan(derivative_H[3])

    assert zero_scale[0] == 0.0
    assert zero_scale[1] == 0.0
    assert zero_exponents[1] == 0.0
    assert zero_exponents[3] == 0.0


def test_nixon_hardening_matches_preinit_f32_operand_rounding():
    """Mirror device operand rounding at the smallest-normal boundary.

    Exactly-normal floor components are admitted in f32.
    """

    script = (
        "import numpy as np\n"
        "import taichi as ti\n"
        "from ticonstit.Stress_models import NixonRateHardening\n"
        f"card = {_CARD!r}\n"
        "lower = 8.507058667974874e30\n"
        "equal = 8.507059272437784e30\n"
        "boundary = 8.507059574686268e30\n"
        "tiny = np.finfo(np.float32).tiny\n"
        "floor = np.float32(1.0e-7)\n"
        "with np.errstate(under='ignore'):\n"
        "    lower_ratio = np.float32(floor / np.float32(lower))\n"
        "    equal_ratio = np.float32(floor / np.float32(equal))\n"
        "    boundary_ratio = np.float32(floor / np.float32(boundary))\n"
        "assert lower_ratio > tiny\n"
        "assert equal_ratio == tiny\n"
        "assert 0.0 < boundary_ratio < tiny\n"
        "NixonRateHardening({**card, 'edot0': lower}, ti.f32)\n"
        "NixonRateHardening({**card, 'edot0': equal}, ti.f32)\n"
        "NixonRateHardening({**card, 'edot0': boundary}, ti.f64)\n"
        "NixonRateHardening({**card, 'sigma0': float(tiny), 'eps0': 0.0, 'n': 0.0}, ti.f32)\n"
        "NixonRateHardening({**card, 'm': 1.0, 'edot0': equal}, ti.f32)\n"
        "try:\n"
        "    NixonRateHardening({**card, 'edot0': boundary}, ti.f32)\n"
        "except ValueError as exc:\n"
        "    assert 'smallest normal' in str(exc)\n"
        "else:\n"
        "    raise AssertionError('operand-rounded f32 subnormal was admitted')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("parameter_name", ("sigma0", "eps0", "n", "m", "edot0"))
def test_nixon_hardening_rejects_preinit_subnormal_baked_constants(parameter_name):
    """Require every nonzero device-captured constant to remain normal."""

    script = (
        "import numpy as np\n"
        "import taichi as ti\n"
        "from ticonstit.Stress_models import NixonRateHardening\n"
        f"card = {_CARD!r}\n"
        f"parameter_name = {parameter_name!r}\n"
        "subnormal = 1.0e-40\n"
        "smallest_normal = float(np.finfo(np.float32).tiny)\n"
        "selected_subnormal = np.float32(subnormal)\n"
        "assert 0.0 < selected_subnormal < np.finfo(np.float32).tiny\n"
        "normal_card = {**card, parameter_name: smallest_normal}\n"
        "if parameter_name == 'sigma0':\n"
        "    normal_card['n'] = 0.0\n"
        "NixonRateHardening(normal_card, ti.f32)\n"
        "NixonRateHardening({**card, parameter_name: subnormal}, ti.f64)\n"
        "if parameter_name in {'eps0', 'n', 'm'}:\n"
        "    NixonRateHardening({**card, parameter_name: 0.0}, ti.f32)\n"
        "try:\n"
        "    NixonRateHardening({**card, parameter_name: subnormal}, ti.f32)\n"
        "except ValueError as exc:\n"
        "    assert 'normal' in str(exc)\n"
        "else:\n"
        "    raise AssertionError(f'subnormal f32 {parameter_name} was admitted')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_nixon_hardening_rejects_bad_inputs_and_detects_wrong_variants():
    """Reject invalid cards/runtime values and prove common wrong laws differ."""

    invalid_cards = (
        ({key: value for key, value in _CARD.items() if key != "edot0"}, KeyError),
        ({**_CARD, "sigma0": 0.0}, ValueError),
        ({**_CARD, "eps0": -1.0e-3}, ValueError),
        ({**_CARD, "n": -0.1}, ValueError),
        ({**_CARD, "m": -0.1}, ValueError),
        ({**_CARD, "edot0": 0.0}, ValueError),
        ({**_CARD, "sigma0": np.inf}, ValueError),
        ({**_CARD, "eps0": np.nan}, ValueError),
        ({**_CARD, "n": True}, TypeError),
        ({**_CARD, "m": "0.025"}, TypeError),
    )
    for card, error in invalid_cards:
        with pytest.raises(error, match="Nixon"):
            NixonRateHardening(card)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="selected Taichi dtype"):
        NixonRateHardening({**_CARD, "sigma0": 1.0e100}, ti.f32)
    with pytest.raises(TypeError, match="mapping"):
        NixonRateHardening(object())
    with pytest.raises(TypeError, match=r"ti\.f32 or ti\.f64"):
        NixonRateHardening(_CARD, ti.i32)

    for peeq, edot, temperature, scale, static_is_invalid in (
        (np.nan, 0.1, 300.0, 1.0, True),
        (0.1, np.inf, 300.0, 1.0, False),
        (0.1, 0.1, np.nan, 1.0, True),
        (0.1, 0.1, 300.0, np.inf, True),
        (0.1, 0.1, 300.0, -1.0, True),
    ):
        result = _evaluate_f64(_HARDENING_F64, peeq, edot, temperature, scale).to_numpy()
        assert np.isnan(result[:6]).all()
        assert bool(np.isnan(result[6:]).all()) is static_is_invalid

    peeq, edot = -3.0e-3, 0.0
    expected = _ORACLE.hardening(peeq, edot)
    without_peeq_floor = _SIGMA0 * (_EPS0 + peeq) ** _N * (_ORACLE.EPS_RATE_MIN / _EDOT0) ** _M
    without_rate_floor = 0.0
    swapped_exponents = (
        _SIGMA0 * (_EPS0 + _ORACLE.EPS_P_MIN) ** _M * (_ORACLE.EPS_RATE_MIN / _EDOT0) ** _N
    )
    assert abs(expected - without_peeq_floor) > 10.0
    assert abs(expected - without_rate_floor) > 100.0
    assert abs(expected - swapped_exponents) > 100.0
    result = _evaluate_f64(_HARDENING_F64, peeq, edot, 300.0, 1.0).to_numpy()
    assert result[3] * result[1] > 0.0
    assert result[0] * result[4] == 0.0


def test_nixon_hardening_is_registered_with_its_card_keys():
    """The plasticity registry resolves NixonRateHardening with its required card keys."""

    spec = registry.get("plasticity", "NixonRateHardening")
    assert spec.cls is NixonRateHardening
    assert spec.required == ("sigma0", "eps0", "n", "m", "edot0")


# Card of the block-level checks below; the zero-exponent variant sets m = 0.
_RATE_CARD = {"sigma0": 790.0, "eps0": 0.012, "n": 0.19, "m": 0.025, "edot0": 0.001}
_ZERO_EXPONENT_CARD = {**_RATE_CARD, "m": 0.0}
_EXTREME_RATES = [(ti.f32, 1.0e32), (ti.f32, 3.0e38), (ti.f64, 1.0e308)]


@ti.kernel
def _zero_exponent_components(hardening: ti.template(), edot: ti.f64) -> ti.types.vector(8, ti.f64):
    rate = ti.cast(edot, hardening.float_ti)
    peeq = ti.cast(0.049, hardening.float_ti)
    temperature = ti.cast(300.0, hardening.float_ti)
    scale = ti.cast(1.0, hardening.float_ti)
    R, H, Q, dR, dH, dQ = hardening.eval_components(peeq, rate, temperature, scale)
    return ti.Vector([R, H, Q, dR, dH, dQ, hardening.get_H(rate), hardening.get_dH(rate)])


@pytest.mark.parametrize("dtype,edot0", _EXTREME_RATES)
def test_zero_exponent_admits_unused_underflowing_ratio(dtype, edot0):
    selected = np.float32 if dtype == ti.f32 else np.float64
    with np.errstate(under="ignore"):
        ratio = selected(selected(1.0e-7) / selected(edot0))
    assert ratio < np.finfo(selected).tiny
    hardening = NixonRateHardening({**_ZERO_EXPONENT_CARD, "edot0": edot0}, dtype)
    assert hardening.m == 0.0
    assert hardening.edot0 == edot0


@pytest.mark.parametrize("dtype,edot0", _EXTREME_RATES)
def test_zero_exponent_has_exact_device_values_and_derivatives(dtype, edot0):
    hardening = NixonRateHardening({**_ZERO_EXPONENT_CARD, "edot0": edot0}, dtype)
    ordinary = NixonRateHardening(_ZERO_EXPONENT_CARD, dtype)
    for rate in (-1.0, 0.0, 1.0e-7, 0.2, 1.0e30):
        actual = _zero_exponent_components(hardening, rate).to_numpy()
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual[[1, 4, 6, 7]], [1.0, 0.0, 1.0, 0.0])
        np.testing.assert_array_equal(actual, _zero_exponent_components(ordinary, rate).to_numpy())
    for rate in (np.nan, np.inf, -np.inf):
        assert np.isnan(_zero_exponent_components(hardening, rate).to_numpy()).all()


@pytest.mark.parametrize("dtype,edot0", _EXTREME_RATES)
def test_positive_exponent_still_rejects_underflowing_ratio(dtype, edot0):
    with pytest.raises(ValueError, match="rate-floor ratio"):
        NixonRateHardening({**_RATE_CARD, "edot0": edot0}, dtype)


@pytest.mark.parametrize("dtype,edot0", [(ti.f32, 1.0e13), (ti.f64, 1.0e200)])
def test_positive_exponent_still_rejects_underflowing_rate_factor(dtype, edot0):
    with pytest.raises(ValueError, match="minimum source component H"):
        NixonRateHardening({**_RATE_CARD, "m": 2.0, "edot0": edot0}, dtype)


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("edot0", [0.0, -1.0, np.inf, np.nan])
def test_zero_exponent_keeps_invalid_reference_rate_guard(dtype, edot0):
    with pytest.raises(ValueError):
        NixonRateHardening({**_ZERO_EXPONENT_CARD, "edot0": edot0}, dtype)


def test_zero_exponent_keeps_constant_and_resistance_normality_before_runtime():
    # Taichi can enable host flush-to-zero; inspect subnormals before ti.init.
    script = """
import numpy as np
import taichi as ti
from ticonstit.Stress_models import NixonRateHardening
card = dict(sigma0=790., eps0=.012, n=.19, m=0., edot0=.001)
for dtype, selected in ((ti.f32, np.float32), (ti.f64, np.float64)):
    for change, expected in (
        ({'edot0': float(np.finfo(selected).tiny / 2)}, "nonzero parameter 'edot0'"),
        ({'eps0': 0., 'n': 100.}, "minimum source component R"),
    ):
        try:
            NixonRateHardening({**card, **change}, dtype)
        except ValueError as exc:
            assert expected in str(exc), str(exc)
        else:
            raise AssertionError(f'invalid card admitted: {change}')
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


_SHEAR = 70000.0 / (2.0 * 1.31)
_C = np.zeros((6, 6))
_C[:3, :3] = 70000.0 * 0.31 / (1.31 * 0.38)
_C[range(3), range(3)] += 2.0 * _SHEAR
_C[3:, 3:] = np.eye(3) * 2.0 * _SHEAR


@ti.kernel
def _sample(law: ti.template(), rate: ti.f64) -> ti.types.vector(4, ti.f64):
    r = ti.cast(rate, law.float_ti)
    gate, slope = law.static_yield(ti.cast(0.049, law.float_ti), 300.0, 1.0)
    return ti.Vector([law.get_H(r), law.get_dH(r), gate, slope])


@ti.kernel
def _flow(law: ti.template(), dl: ti.f64, time: ti.f64) -> ti.types.vector(3, ti.f64):
    dlam = ti.cast(dl, law.float_ti)
    dt = ti.cast(time, law.float_ti)
    p = ti.cast(0.049, law.float_ti) + dlam
    flow, derivative = _flow_resistance(law, p, dlam, dt, 300.0, 1.0)
    sensitivity = _flow_rate_sensitivity(law, p, dlam / dt, 300.0, 1.0)
    return ti.Vector([flow, derivative, sensitivity])


@ti.kernel
def _update(
    block: ti.template(),
    deps: ti.types.ndarray(dtype=ti.f64, ndim=1),
    dt: ti.f64,
    output: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    increment = ti.Vector.zero(block.float_ti, 6)
    for i in ti.static(range(6)):
        increment[i] = ti.cast(deps[i], block.float_ti)
    stress, p, rate, q, _vm, dl, _work, it, steps, ok, tangent = block.update_with_tangent(
        ti.Vector.zero(block.float_ti, 6),
        increment,
        ti.cast(0.049, block.float_ti),
        ti.cast(dt, block.float_ti),
        ti.cast(300.0, block.float_ti),
        ti.cast(1.0, block.float_ti),
        ti.cast(0.0, block.float_ti),
    )
    for i in ti.static(range(6)):
        output[i] = stress[i]
    output[6], output[7], output[8] = p, dl, rate
    output[9], output[10], output[11], output[12] = it, steps, ok, q
    for i, j in ti.static(ti.ndrange(6, 6)):
        output[13 + 6 * i + j] = tangent[i, j]


def _run(block, q, dt, perturb=None):
    deps = np.array([q / (3.0 * _SHEAR), -q / (6.0 * _SHEAR), -q / (6.0 * _SHEAR), 0.0, 0.0, 0.0])
    if perturb is not None:
        deps += perturb
    output = np.zeros(49)
    _update(block, deps, dt, output)
    assert output[11] == 1.0, output[:13]
    assert np.isfinite(output).all()
    return output


@pytest.fixture(scope="class")
def blocks():
    result = {}
    for dtype in (ti.f32, ti.f64):
        for edot0 in (0.001, 1e-11):
            law = NixonRateHardening({**_RATE_CARD, "edot0": edot0}, dtype)
            model = SimpleNamespace(
                elastic=SimpleNamespace(raw_voigt_matrix=lambda: _C), plastic=law
            )
            result[dtype, edot0] = AssociativeAnisotropicPlasticityBlock(
                model, J2Criterion(), ti_type=dtype
            )
    return result


class TestRateLawInAssociativeBlock:
    """Rate branches of NixonRateHardening and their use in the associative J2 block."""

    @pytest.fixture(scope="class", autouse=True)
    def _runtime_without_advanced_optimization(self):
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, advanced_optimization=False)
        yield
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)

    @pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
    @pytest.mark.parametrize("edot0", [0.001, 1e-11])
    def test_rate_derivative_matches_each_smooth_branch_and_right_tie(self, dtype, edot0):
        law = NixonRateHardening({**_RATE_CARD, "edot0": edot0}, dtype)
        selected = np.float32 if dtype == ti.f32 else np.float64
        floor = float(selected(law.peeq_rate_floor))
        rel_step = 0.02 if dtype == ti.f32 else 1e-4
        derivative_tol = 0.002 if dtype == ti.f32 else 1e-8
        for rate in (-floor, 0.5 * floor, 5.0 * floor, 0.2):
            H, dH, _gate, _slope = _sample(law, rate).to_numpy()
            h = max(abs(rate), floor) * rel_step
            fd = (_sample(law, rate + h)[0] - _sample(law, rate - h)[0]) / (2.0 * h)
            expected = 0.0 if rate < floor else law.m * H / selected(rate)
            assert dH == pytest.approx(expected, rel=2e-6 if dtype == ti.f32 else 2e-14, abs=0.0)
            assert fd == pytest.approx(dH, rel=derivative_tol, abs=0.0)
        at = _sample(law, floor).to_numpy()
        h = floor * rel_step
        left = (at[0] - _sample(law, floor - h)[0]) / h
        right = (_sample(law, floor + h)[0] - at[0]) / h
        assert left == 0.0
        assert at[1] > 0.0
        assert right == pytest.approx(at[1], rel=0.012 if dtype == ti.f32 else 6e-5)

    @pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
    @pytest.mark.parametrize("edot0", [0.001, 1e-11])
    def test_gate_equals_zero_increment_flow_and_zero_rate_sensitivity(self, dtype, edot0):
        law = NixonRateHardening({**_RATE_CARD, "edot0": edot0}, dtype)
        sample = _sample(law, 0.0).to_numpy()
        flow = _flow(law, 0.0, 1.0).to_numpy()
        assert sample[1] == flow[2] == 0.0
        # Two kernels evaluate the same gate and slope: identical on x64, one ulp apart in
        # f32 on CUDA (different fusion of the same expression,
        # fast-math off included). Three ulps of the selected dtype, no absolute slack.
        selected = np.float32 if dtype == ti.f32 else np.float64
        np.testing.assert_allclose(
            sample[2:], flow[:2], rtol=3.0 * np.finfo(selected).eps, atol=0.0
        )
        assert (sample[0] < 1.0) == (edot0 > law.peeq_rate_floor)

    @pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
    @pytest.mark.parametrize("dl", [0.05, 0.2])
    def test_residual_chain_derivative_matches_finite_difference(self, dtype, dl):
        law = NixonRateHardening(_RATE_CARD, dtype)
        dt = 1e6  # floor at dlam=.1, so the probes are on different smooth branches.
        h = dl * (0.01 if dtype == ti.f32 else 1e-5)
        base = _flow(law, dl, dt).to_numpy()
        fd = (_flow(law, dl + h, dt)[0] - _flow(law, dl - h, dt)[0]) / (2.0 * h)
        assert base[1] == pytest.approx(fd, rel=5e-4 if dtype == ti.f32 else 2e-9)
        hdt = dt * (0.01 if dtype == ti.f32 else 1e-5)
        time_fd = (_flow(law, dl, dt + hdt)[0] - _flow(law, dl, dt - hdt)[0]) / (2.0 * hdt)
        assert -base[2] * dl / dt**2 == pytest.approx(
            time_fd, rel=8e-4 if dtype == ti.f32 else 2e-9, abs=0.0
        )

    @pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
    @pytest.mark.parametrize("edot0", [0.001, 1e-11])
    def test_actual_block_classification_and_continuous_first_yield(self, blocks, dtype, edot0):
        block = blocks[dtype, edot0]
        gate = _sample(block.hardening, 0.0)[2]
        delta = 1e-4 if dtype == ti.f32 else 1e-7
        below = _run(block, gate * (1.0 - delta), 1e6)
        above = _run(block, gate * (1.0 + delta), 1e6)
        farther = _run(block, gate * (1.0 + 10.0 * delta), 1e6)
        assert below[7] == 0.0
        assert 0.0 < above[7] < farther[7]
        assert above[7] < 2.0 * gate * delta / (3.0 * _SHEAR)
        assert above[8] < block.hardening.peeq_rate_floor

    @pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
    @pytest.mark.parametrize("dt", [1e6, 0.001])
    def test_actual_block_newton_and_tangent_on_floor_and_rate_branches(self, blocks, dtype, dt):
        block = blocks[dtype, 0.001]
        gate = _sample(block.hardening, 0.0)[2]
        q = 1.3 * gate
        base = _run(block, q, dt)
        assert base[7] > 0.0
        assert (base[8] < block.hardening.peeq_rate_floor) == (dt == 1e6)
        direction = np.array([1.0, -0.4, -0.6, 0.2, -0.1, 0.15])
        h = 1e-5 if dtype == ti.f32 else 1e-8
        plus, minus = _run(block, q, dt, h * direction), _run(block, q, dt, -h * direction)
        fd = (plus[:6] - minus[:6]) / (2.0 * h)
        expected = base[13:].reshape(6, 6) @ direction
        error = np.max(np.abs(expected - fd)) / np.max(np.abs(fd))
        assert error < (5e-3 if dtype == ti.f32 else 1e-5)

    @pytest.mark.parametrize("dtype,extreme", [(ti.f32, 3e38), (ti.f64, 1e308)])
    def test_zero_exponent_gate_and_block_are_reference_rate_independent(self, dtype, extreme):
        outputs = []
        for edot0 in (0.001, extreme):
            law = NixonRateHardening({**_RATE_CARD, "m": 0.0, "edot0": edot0}, dtype)
            sample = _sample(law, 0.0).to_numpy()
            assert sample[0] == 1.0 and sample[1] == 0.0
            model = SimpleNamespace(
                elastic=SimpleNamespace(raw_voigt_matrix=lambda: _C), plastic=law
            )
            block = AssociativeAnisotropicPlasticityBlock(model, J2Criterion(), ti_type=dtype)
            outputs.append(_run(block, 1.3 * sample[2], 1.0))
        np.testing.assert_array_equal(outputs[0], outputs[1])

    @pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
    def test_actual_block_reaches_increment_hidden_by_old_trial_gate(self, blocks, dtype):
        # Scalar consistency root of this load, solved independently.
        w = 0.39983531777205517
        block = blocks[dtype, 0.001]
        out = _run(block, 1000.0 * w, w)
        assert out[7] == pytest.approx(1e-6, rel=5e-3 if dtype == ti.f32 else 1e-8)
        assert out[12] < 464.3439163236749  # old gate would have kept this elastic
