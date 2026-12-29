"""GTN hooks (f*, porous potential, void growth, nucleation) against the NumPy/SymPy
reference, plus the reference's own derivative and trajectory checks."""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_oracle import gtn_oracle as o

from ticonstit.GTN import (
    FStarTvergaard,
    GursonGrowth,
    GursonTvergaardNeedleman,
    NucleationBundle,
    StrainNucleationGaussian,
    StressNucleationGaussian,
)

_PRM = o.GTNParams()
_Q1, _Q2, _FC, _FF = _PRM.q1, _PRM.q2, _PRM.fc, _PRM.ff
_FN, _SN, _EN, _SIGN = _PRM.fN, _PRM.sN, _PRM.eN, _PRM.sigN
_F_U = 1.0 / _Q1
_XK = (_F_U - _FC) / (_FF - _FC)
_SIGBAR = 2.5e8  # matrix flow stress [Pa]

_X = None  # scalar kernel inputs
_Y = None  # scalar kernel outputs
_S = None  # Voigt deviatoric stress input
_DEV = None  # Voigt deviatoric plastic-strain increment input


@pytest.fixture(scope="module", autouse=True)
def _taichi_fields():
    global _X, _Y, _S, _DEV
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    _X = ti.field(ti.f64, shape=4)
    _Y = ti.field(ti.f64, shape=5)
    _S = ti.field(ti.f64, shape=6)
    _DEV = ti.field(ti.f64, shape=6)
    yield
    gc.collect()
    ti.reset()


def _run(kernel, *inputs):
    for i, value in enumerate(inputs):
        _X[i] = value
    kernel()
    return [float(_Y[i]) for i in range(5)]


def _fstar_kernel(hook):
    @ti.kernel
    def k():
        _Y[0] = hook.value(_X[0])
        _Y[1] = hook.deriv(_X[0])

    return k


def _potential_kernel(hook):
    @ti.kernel
    def k():
        _Y[0] = hook.Phi(_X[0], _X[1], _X[2], _X[3])
        dq, dp, dsb, df = hook.dPhi(_X[0], _X[1], _X[2], _X[3])
        _Y[1] = dq
        _Y[2] = dp
        _Y[3] = dsb
        _Y[4] = df

    return k


def _strain_nucleation_kernel(hook):
    @ti.kernel
    def k():
        a, da = hook.strain_rate(_X[0])
        _Y[0] = a
        _Y[1] = da

    return k


def _stress_nucleation_kernel(hook):
    @ti.kernel
    def k():
        b, db = hook.stress_rate(_X[0], _X[1], _X[2])
        _Y[0] = b
        _Y[1] = db

    return k


def _growth_kernel(hook):
    @ti.kernel
    def k():
        s = ti.Vector([_S[i] for i in ti.static(range(6))])
        dev = ti.Vector([_DEV[i] for i in ti.static(range(6))])
        _Y[0] = hook.void_growth(_X[0], _X[1], s, _X[2], dev)

    return k


def _fstar_hook():
    return FStarTvergaard(q1=_Q1, fc=_FC, ff=_FF, ti_type=ti.f64)


def _potential_hook():
    return GursonTvergaardNeedleman(fstar=_fstar_hook(), q1=_Q1, q2=_Q2, ti_type=ti.f64)


# --------------------------------------------------------------------------- f*


def test_fstar_value_and_slope_on_both_branches():
    k = _fstar_kernel(_fstar_hook())
    for f in (0.0, 0.01, 0.05, 0.10, _FC - 1e-9, _FC - 1e-6):
        val, der = _run(k, f)[:2]
        np.testing.assert_allclose(val, o.fstar(f, _FC, _FF, _Q1), rtol=1e-10, atol=1e-300)
        np.testing.assert_allclose(der, o.dfstar_df(f, _FC, _FF, _Q1), rtol=1e-10)
        assert val == pytest.approx(f, rel=1e-12, abs=1e-12)
        assert der == pytest.approx(1.0, rel=1e-12)
    for f in (_FC + 1e-9, _FC + 1e-6, 0.18, 0.20, 0.22, _FF):
        val, der = _run(k, f)[:2]
        np.testing.assert_allclose(val, o.fstar(f, _FC, _FF, _Q1), rtol=1e-10)
        np.testing.assert_allclose(der, o.dfstar_df(f, _FC, _FF, _Q1), rtol=1e-10)
        assert der == pytest.approx(_XK, rel=1e-12)
    np.testing.assert_allclose(_run(k, _FF)[0], _F_U, rtol=1e-10)


def test_fstar_is_continuous_at_fc_with_a_slope_jump():
    k = _fstar_kernel(_fstar_hook())
    val_fc, der_fc = _run(k, _FC)[:2]
    assert val_fc == pytest.approx(_FC, rel=1e-14)
    assert der_fc == pytest.approx(1.0, rel=1e-14)
    eps = 1e-9
    left_val, left_der = _run(k, _FC - eps)[:2]
    right_val, right_der = _run(k, _FC + eps)[:2]
    np.testing.assert_allclose(left_val, right_val, atol=2e-8)
    assert left_der == pytest.approx(1.0, rel=1e-12)
    assert right_der == pytest.approx(_XK, rel=1e-12)


# ------------------------------------------------------------ porous potential

_PHYSICAL_STATES = [
    # (q, p, sigbar, f): triaxiality -1/2..6, porosity on both sides of fc
    (2.5e8, 0.0, _SIGBAR, 0.01),
    (2.5e8, 8.0e7, _SIGBAR, 0.05),
    (2.0e8, 2.0e8, _SIGBAR, 0.10),
    (2.0e8, 2.0e8, _SIGBAR, _FC),
    (1.5e8, 4.5e8, _SIGBAR, 0.18),
    (1.0e8, 6.0e8, _SIGBAR, 0.22),
    (3.0e8, -1.5e8, _SIGBAR, 0.02),
    (2.5e8, 1.25e8, _SIGBAR, 0.12),
]


def test_porous_potential_and_partials_match_reference():
    k = _potential_kernel(_potential_hook())
    for q, p, sigbar, f in _PHYSICAL_STATES:
        phi, dq, dp, dsb, df = _run(k, q, p, sigbar, f)
        fst = o.fstar(f, _FC, _FF, _Q1)
        ref = (
            o.Phi(q, p, sigbar, fst, _Q1, _Q2),
            o.dPhi_dq(q, p, sigbar, fst, _Q1, _Q2),
            o.dPhi_dp(q, p, sigbar, fst, _Q1, _Q2),
            o.dPhi_dsigbar(q, p, sigbar, fst, _Q1, _Q2),
            o.dPhi_df(q, p, sigbar, f, _Q1, _Q2, _FC, _FF),
        )
        np.testing.assert_allclose(
            (phi, dq, dp, dsb, df), ref, rtol=1e-10, atol=1e-300, err_msg=f"state {q, p, f}"
        )


def test_cosh_clamp_is_inactive_in_physical_range_and_saturates_beyond():
    k = _potential_kernel(_potential_hook())
    f = 0.05
    fst = o.fstar(f, _FC, _FF, _Q1)
    q = _SIGBAR
    for triax in np.linspace(-3.0, 3.0, 25):
        p = float(triax * q)
        arg = 1.5 * _Q2 * p / _SIGBAR
        assert abs(arg) < o.COSH_ARG_MAX
        phi = _run(k, q, p, _SIGBAR, f)[0]
        unclamped = (q / _SIGBAR) ** 2 + 2.0 * _Q1 * fst * math.cosh(arg) - (1.0 + _Q1**2 * fst**2)
        np.testing.assert_allclose(phi, unclamped, rtol=1e-10, err_msg=f"triax={triax}")

    p_500 = (500.0 / (1.5 * _Q2)) * _SIGBAR  # raw cosh argument 500 > COSH_ARG_MAX
    p_900 = (900.0 / (1.5 * _Q2)) * _SIGBAR
    phi_500, _, dp_500, _, _ = _run(k, q, p_500, _SIGBAR, f)
    phi_900 = _run(k, q, p_900, _SIGBAR, f)[0]
    assert math.isfinite(phi_500) and math.isfinite(phi_900) and math.isfinite(dp_500)
    np.testing.assert_allclose(phi_500, phi_900, rtol=1e-12)
    np.testing.assert_allclose(phi_500, o.Phi(q, p_500, _SIGBAR, fst, _Q1, _Q2), rtol=1e-12)
    np.testing.assert_allclose(dp_500, o.dPhi_dp(q, p_500, _SIGBAR, fst, _Q1, _Q2), rtol=1e-12)


def test_cosh_clamp_keeps_single_precision_finite():
    """At f = 0 the pressure drops out of Phi, also where cosh of its argument overflows f32."""
    assert _potential_hook().cosh_arg_max == o.COSH_ARG_MAX
    fstar = FStarTvergaard(q1=_Q1, fc=_FC, ff=_FF, ti_type=ti.f32)
    hook = GursonTvergaardNeedleman(fstar=fstar, q1=_Q1, q2=_Q2, ti_type=ti.f32)
    assert 39.0 < hook.cosh_arg_max < 41.0
    assert np.isfinite(np.cosh(np.float32(hook.cosh_arg_max)) ** 2)

    @ti.kernel
    def k():
        x = ti.Vector([ti.cast(_X[i], ti.f32) for i in ti.static(range(4))])
        _Y[0] = hook.Phi(x[0], x[1], x[2], x[3])

    for argument in (-105.0, -45.0, 45.0, 105.0):
        p = argument / (1.5 * _Q2) * _SIGBAR
        assert _run(k, 2.0 * _SIGBAR, p, _SIGBAR, 0.0)[0] == pytest.approx(3.0, rel=1e-6)


# ------------------------------------------------------------------ void growth


def _growth(k, f, dEp, s, q, dev):
    for i in range(6):
        _S[i] = s[i]
        _DEV[i] = dev[i]
    return _run(k, f, dEp, q)[0]


def test_gurson_growth_is_one_minus_f_times_dEp_and_ignores_shear_arguments():
    k = _growth_kernel(GursonGrowth(ti_type=ti.f64))
    s0 = [1.0e8, -5.0e7, -5.0e7, 0.0, 0.0, 0.0]
    dev0 = [8.0e-4, -4.0e-4, -4.0e-4, 0.0, 0.0, 0.0]
    for f, dEp in (
        (0.01, 5.0e-4),
        (0.10, 1.0e-3),
        (0.001, 1.0e-6),
        (0.50, 3.0e-4),
        (0.01, -5.0e-4),
        (0.99, 1.0e-4),
        (0.0, 1.0e-3),
    ):
        got = _growth(k, f, dEp, s0, 1.0e8, dev0)
        np.testing.assert_allclose(got, (1.0 - f) * dEp, rtol=1e-10, atol=1e-300)

    f, dEp = 0.05, 8.0e-4
    shear_states = [
        ([0.0, 0.0, 0.0, 5.0e7, 0.0, 0.0], 8.66e7, [0.0, 0.0, 0.0, 1.2e-3, 0.0, 0.0]),
        (
            [2.0e8, -1.0e8, -1.0e8, 3.0e7, 2.0e7, 1.0e7],
            3.5e8,
            [6.4e-4, -3.2e-4, -3.2e-4, 8.0e-5, 5.6e-5, 3.2e-5],
        ),
        ([0.0] * 6, 1.0e-6, [0.0] * 6),
    ]
    for s, q, dev in shear_states:
        np.testing.assert_allclose(_growth(k, f, dEp, s, q, dev), (1.0 - f) * dEp, rtol=1e-10)


# ------------------------------------------------------------------ nucleation


def test_strain_nucleation_matches_reference_and_its_clamp_is_inactive():
    k = _strain_nucleation_kernel(
        StrainNucleationGaussian(f_N=_FN, s_N=_SN, eps_N=_EN, ti_type=ti.f64)
    )
    prefactor = _FN / (_SN * math.sqrt(2.0 * math.pi))
    for peeq in np.linspace(_EN - 5 * _SN, _EN + 5 * _SN, 21):
        a, da = _run(k, float(peeq))[:2]
        z = -0.5 * ((peeq - _EN) / _SN) ** 2
        assert z > o.EXP_ARG_MIN
        np.testing.assert_allclose(a, prefactor * math.exp(z), rtol=1e-10)
        np.testing.assert_allclose(a, o.A(peeq, _FN, _SN, _EN), rtol=1e-10, atol=1e-300)
        np.testing.assert_allclose(da, o.dA_dpeeq(peeq, _FN, _SN, _EN), rtol=1e-10, atol=1e-300)


def test_stress_nucleation_matches_reference_and_isnuc_gates_it():
    k = _stress_nucleation_kernel(
        StressNucleationGaussian(f_N=_FN, s_N=_SN, sig_N=_SIGN, ti_type=ti.f64)
    )
    for sigbar, p in ((5.0e8, 5.0e8), (8.0e8, 2.0e8), (5.0e8, 4.0e8), (2.5e8, 2.5e8)):
        b, db = _run(k, sigbar, p, 1.0)[:2]
        np.testing.assert_allclose(b, o.B(sigbar, p, _FN, _SN, _SIGN, 1), rtol=1e-10, atol=1e-300)
        np.testing.assert_allclose(
            db, o.dB_dp(sigbar, p, _FN, _SN, _SIGN, 1), rtol=1e-10, atol=1e-300
        )
    prefactor = _FN / (_SN * math.sqrt(2.0 * math.pi))
    for shift in np.linspace(-5 * _SN, 5 * _SN, 21):
        sigbar = p = float(_SIGN / 2.0 + shift / 2.0)
        z = -0.5 * ((sigbar + p - _SIGN) / _SN) ** 2
        assert z > o.EXP_ARG_MIN
        np.testing.assert_allclose(_run(k, sigbar, p, 1.0)[0], prefactor * math.exp(z), rtol=1e-10)

    b_off, db_off = _run(k, 5.0e8, 5.0e8, 0.0)[:2]
    assert b_off == 0.0 and db_off == 0.0
    assert _run(k, 5.0e8, 5.0e8, 1.0)[0] > 0.0


@pytest.mark.parametrize("which", ["both", "strain_only", "stress_only"])
def test_nucleation_bundle_routes_only_the_enabled_channels(which):
    if which == "both":
        bundle = NucleationBundle.both(
            f_N=_FN, s_N=_SN, eps_N=_EN, sig_N=_SIGN, ti_type=ti.f64, f_N_stress=_FN, s_N_stress=_SN
        )
    elif which == "strain_only":
        bundle = NucleationBundle.strain_only(f_N=_FN, s_N=_SN, eps_N=_EN, ti_type=ti.f64)
    else:
        bundle = NucleationBundle.stress_only(f_N=_FN, s_N=_SN, sig_N=_SIGN, ti_type=ti.f64)
    a, da = _run(_strain_nucleation_kernel(bundle), _EN)[:2]
    b, db = _run(_stress_nucleation_kernel(bundle), 5.0e8, 5.0e8, 1.0)[:2]

    if which == "stress_only":
        assert a == 0.0 and da == 0.0
    else:
        np.testing.assert_allclose(a, o.A(_EN, _FN, _SN, _EN), rtol=1e-10)
        np.testing.assert_allclose(da, o.dA_dpeeq(_EN, _FN, _SN, _EN), rtol=1e-10, atol=1e-300)
    if which == "strain_only":
        assert b == 0.0 and db == 0.0
    else:
        np.testing.assert_allclose(b, o.B(5.0e8, 5.0e8, _FN, _SN, _SIGN, 1), rtol=1e-10)
        np.testing.assert_allclose(
            db, o.dB_dp(5.0e8, 5.0e8, _FN, _SN, _SIGN, 1), rtol=1e-10, atol=1e-300
        )


# ------------------------------------------------------------ reference oracle

_PHI_STATES = [
    # (q, p, sigbar, fstar, q1, q2)
    (3.0e8, 1.0e8, 2.6e8, 0.05, 1.5, 1.0),
    (2.5e8, -8.0e7, 2.5e8, 0.02, 1.5, 1.0),
    (4.0e8, 5.0e8, 3.0e8, 0.12, 1.5, 1.2),
    (1.0e8, 2.0e8, 2.0e8, 0.15, 1.25, 0.95),
    (3.5e8, 0.0, 2.8e8, 0.001, 2.0, 1.0),
]


def test_reference_potential_partials_match_sympy():
    for state in _PHI_STATES:
        np.testing.assert_allclose(o.Phi(*state), o.Phi_sympy(*state), rtol=1e-12)
        for ana, sym in (
            (o.dPhi_dq, o.dPhi_dq_sympy),
            (o.dPhi_dp, o.dPhi_dp_sympy),
            (o.dPhi_dsigbar, o.dPhi_dsigbar_sympy),
            (o.dPhi_dfstar, o.dPhi_dfstar_sympy),
        ):
            np.testing.assert_allclose(
                ana(*state), sym(*state), rtol=1e-10, atol=1e-300, err_msg=ana.__name__
            )


def test_reference_porosity_derivative_chain_rules_through_fstar():
    for f in (0.01, 0.10, _FC, 0.18, 0.22):
        fst = o.fstar(f, _FC, _FF, _Q1)
        expect = o.dPhi_dfstar(3.0e8, 1.0e8, 2.6e8, fst, _Q1, _Q2) * o.dfstar_df(f, _FC, _FF, _Q1)
        got = o.dPhi_df(3.0e8, 1.0e8, 2.6e8, f, _Q1, _Q2, _FC, _FF)
        np.testing.assert_allclose(got, expect, rtol=1e-12)


def test_reference_nucleation_derivatives_match_central_differences():
    fN, sN, eN, sigN = 0.04, 0.1, 0.3, 1.0e9
    h = 1e-6
    for peeq in (0.0, 0.15, 0.3, 0.45):
        fd = (o.A(peeq + h, fN, sN, eN) - o.A(peeq - h, fN, sN, eN)) / (2 * h)
        np.testing.assert_allclose(o.dA_dpeeq(peeq, fN, sN, eN), fd, rtol=1e-6)
    for sigbar, p in ((5.0e8, 5.0e8), (1.0e9, 0.0), (8.0e8, 2.0e8)):
        fd = (o.B(sigbar, p + 1.0, fN, sN, sigN, 1) - o.B(sigbar, p - 1.0, fN, sN, sigN, 1)) / 2.0
        np.testing.assert_allclose(o.dB_dp(sigbar, p, fN, sN, sigN, 1), fd, rtol=1e-6)


def test_reference_aravas_jacobian_matches_central_differences():
    states = [
        o.AravasState(p_tr=8.0e7, q_tr=2.7e8, eps_M0=0.02, f0=0.03, prm=_PRM),
        o.AravasState(p_tr=5.0e8, q_tr=2.6e8, eps_M0=0.05, f0=0.10, prm=_PRM),
        o.AravasState(p_tr=2.5e8, q_tr=2.6e8, eps_M0=0.01, f0=0.18, prm=_PRM),
    ]
    for st in states:
        for dEp, dEq in ((3.0e-4, 5.0e-4), (1.0e-6, 2.0e-4), (1.0e-3, 1.0e-3)):
            jf = o.jacobian_fd(dEp, dEq, st)
            np.testing.assert_allclose(
                o.jacobian(dEp, dEq, st), jf, rtol=1e-6, atol=1e-12 * np.max(np.abs(jf))
            )


def test_reference_golden_trajectories_are_reproducible_and_physical():
    t1 = o.golden_trajectories()
    t2 = o.golden_trajectories()
    assert set(t1) == {"T=1/3", "T=1", "T=3", "shear"}
    for key, tr in t1.items():
        for fld in ("dEp", "dEq", "p", "q", "f", "sigbar", "eps_M", "Phi"):
            assert np.array_equal(getattr(tr, fld), getattr(t2[key], fld)), f"{key}.{fld}"
        assert len(tr.f) > 0
        assert np.all(np.diff(tr.f) >= -1e-12)
        assert np.all(tr.eps_M > 0) and np.all(np.diff(tr.eps_M) > 0)
        assert np.max(np.abs(tr.Phi)) < 1e-8
    for key, target in (("T=1/3", 1.0 / 3.0), ("T=1", 1.0), ("T=3", 3.0)):
        np.testing.assert_allclose(t1[key].p / t1[key].q, target, rtol=1e-5, atol=1e-6)
    growth = {k: t1[k].f[-1] - t1[k].f[0] for k in ("T=1/3", "T=1", "T=3")}
    assert growth["T=3"] > growth["T=1"] > growth["T=1/3"]
    np.testing.assert_allclose(t1["shear"].p, 0.0, atol=1e-3)
    assert np.allclose(t1["shear"].dEp, 0.0, atol=1e-12)
