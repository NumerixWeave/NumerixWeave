"""Chu-Needleman nucleation routing of the classical ``GTN_Uni`` law.

Strain nucleation (``f_N``, ``s_N``, ``eps_N``; driven by the matrix plastic strain) is the
default. Stress nucleation (on ``sigma_bar + p``) runs only when ``sig_N`` is given, with its
own fraction ``f_N_stress`` and width ``s_N_stress`` in stress units. Units here are Pa.
"""

import gc
import math

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_uni_material_point import LinearHardening, build_gtn_uni, stage

_Q = {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25}
_FN, _SN, _EN = 0.04, 0.1, 0.3  # strain law (s_N dimensionless)
_FN_S, _SN_S, _SIGN_S = 0.02, 5.0e7, 8.0e8  # stress law (s_N_stress, sig_N in Pa)
_OLD_CENTRE = 1.0e9  # former default sig_N
_SIG_Y0, _HARD = 2.5e8, 1.0e9
_GROUP = {**_Q, "f_N": _FN, "s_N": _SN, "eps_N": _EN}
_N_PEEQ = 4001


def _gauss(x, f, s, m):
    return f / (s * math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * ((x - m) / s) ** 2)


@pytest.fixture(scope="module")
def env(taichi_initialized, bit_identity_init_kwargs):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **bit_identity_init_kwargs)
    from ticonstit.GTN import NucleationBundle
    from ticonstit.GTN_Uni import GTNParamPalette
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": 2.0e11, "nu": 0.3, "rho": 7800.0}, ti_type=ti.f64)

    def build(nucleation=None, **extra):
        return build_gtn_uni(
            elastic,
            LinearHardening(_SIG_Y0, _HARD),
            nucleation,
            flag="Implicit",
            f_N=_FN,
            s_N=_SN,
            eps_N=_EN,
            **_Q,
            **extra,
        )

    stress_kw = {"sig_N": _SIGN_S, "f_N_stress": _FN_S, "s_N_stress": _SN_S}
    stress_group = {**_GROUP, "f_N_stress": _FN_S, "s_N_stress": _SN_S, "sig_N": _SIGN_S}
    models = {
        "default": build(),
        "default_palette": build(param_palette=GTNParamPalette([_GROUP], group_ids=[0])),
        "explicit_strain_only": build(NucleationBundle.strain_only(_FN, _SN, _EN, ti_type=ti.f64)),
        "stress": build(**stress_kw),
        "stress_palette": build(
            param_palette=GTNParamPalette([stress_group], group_ids=[0]), **stress_kw
        ),
    }

    x = ti.field(ti.f64, shape=3)  # sigma_bar, p, peeq
    y = ti.field(ti.f64, shape=4)  # A, dA, B, dB
    peeq = ti.field(ti.f64, shape=_N_PEEQ)
    a_out = ti.field(ti.f64, shape=_N_PEEQ)

    def rate_kernels(model):
        palette = model._has_param_palette

        @ti.func
        def gp_of():
            gp = model._gtn_params_scalar()
            if ti.static(palette):
                gp = model._gtn_params_gather(0)
            return gp

        @ti.kernel
        def k_rates():
            gp = gp_of()
            A, dA = model._eval_nuc_strain(x[2], gp, 0.0)
            B, dB = model._eval_nuc_stress(x[0], x[1], 1, gp, 0.0)
            y[0] = A
            y[1] = dA
            y[2] = B
            y[3] = dB

        @ti.kernel
        def k_strain_sweep():
            gp = gp_of()
            for i in range(_N_PEEQ):
                A, _dA = model._eval_nuc_strain(peeq[i], gp, 0.0)
                a_out[i] = A

        def rates(sigbar, p, eps=0.0):
            x[0], x[1], x[2] = sigbar, p, eps
            k_rates()
            return [float(y[i]) for i in range(4)]

        def strain_sweep(values):
            peeq.from_numpy(values)
            k_strain_sweep()
            return a_out.to_numpy()

        return rates, strain_sweep

    kernels = {name: rate_kernels(m) for name, m in models.items()}

    d_in = ti.Vector.field(6, ti.f64, shape=())
    s_in = ti.Vector.field(6, ti.f64, shape=())
    s_out = ti.Vector.field(6, ti.f64, shape=())
    scal = ti.field(ti.f64, shape=6)

    def step_kernel(model):
        @ti.kernel
        def k():
            inp = model._make_input(d_in[None], s_in[None], 0.28, 0.05, 300.0, 1.0e-3)
            inp.isnuc = 1
            res = model.Stress_Update(inp)
            s_out[None] = res.stress
            scal[0] = res.f
            scal[1] = res.peeq
            scal[2] = res.dEp
            scal[3] = res.dEq
            scal[4] = res.p
            scal[5] = ti.cast(res.converged, ti.f64)

        def run(sigma, D):
            s_in[None] = ti.Vector(sigma.tolist())
            d_in[None] = ti.Vector(D.tolist())
            k()
            return s_out[None].to_numpy(), scal.to_numpy()

        return run

    steps = {n: step_kernel(models[n]) for n in ("default", "explicit_strain_only")}
    yield {"models": models, "kernels": kernels, "steps": steps}
    gc.collect()
    ti.reset()


@pytest.mark.parametrize("name", ["default", "default_palette"])
def test_strain_only_construction_has_no_stress_nucleation(env, name):
    """At sigma_bar + p on the former default centre the stress rate is exactly zero."""
    rates, _ = env["kernels"][name]
    for sigbar, p in ((5.0e8, _OLD_CENTRE - 5.0e8), (6.0e8, _OLD_CENTRE - 6.0e8 + 0.05)):
        _a, _da, b, db = rates(sigbar, p)
        assert b == 0.0 and db == 0.0
    assert env["models"][name].stress_nucleation is False


@pytest.mark.parametrize("name", ["default", "default_palette", "stress"])
def test_strain_law_integrates_to_f_N(env, name):
    """Over a monotonic matrix-strain history spanning the Gaussian, int A d eps_M = f_N."""
    _, sweep = env["kernels"][name]
    eps = np.linspace(_EN - 10.0 * _SN, _EN + 10.0 * _SN, _N_PEEQ)
    a = sweep(eps)
    np.testing.assert_allclose(np.trapezoid(a, eps), _FN, rtol=1e-10)
    i_peak = int(np.argmin(np.abs(eps - _EN)))
    np.testing.assert_allclose(a[i_peak], _gauss(_EN, _FN, _SN, _EN), rtol=1e-12)


@pytest.mark.parametrize("name", ["stress", "stress_palette"])
def test_requested_stress_nucleation_uses_its_own_width(env, name):
    """B and dB/dp match the stress-unit Gaussian with f_N_stress, s_N_stress and sig_N."""
    rates, _ = env["kernels"][name]
    for shift in (-2.0, -0.5, 0.0, 0.7, 3.0):
        u = _SIGN_S + shift * _SN_S
        sigbar = 4.0e8
        _a, _da, b, db = rates(sigbar, u - sigbar)
        ref = _gauss(u, _FN_S, _SN_S, _SIGN_S)
        np.testing.assert_allclose(b, ref, rtol=1e-12)
        np.testing.assert_allclose(db, -(u - _SIGN_S) / _SN_S**2 * ref, rtol=1e-12, atol=1e-300)
    # The strain law keeps its own parameters.
    a, _da, _b, _db = rates(4.0e8, 4.0e8, _EN)
    np.testing.assert_allclose(a, _gauss(_EN, _FN, _SN, _EN), rtol=1e-12)


def test_default_equals_explicit_strain_only_bundle(env):
    """A plastic step with active strain nucleation is bitwise equal on both constructions."""
    sigma = stage(4.2e8, 3.0e8)
    D = np.array([2.0, -0.5, -0.5, 0.0, 0.0, 0.0])
    s_def, sc_def = env["steps"]["default"](sigma, D)
    s_exp, sc_exp = env["steps"]["explicit_strain_only"](sigma, D)
    assert sc_def[5] == 1.0
    assert sc_def[2] > 0.0  # plastic
    np.testing.assert_array_equal(s_def, s_exp)
    np.testing.assert_array_equal(sc_def, sc_exp)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"sig_N": 8.0e8}, "needs its own f_N_stress and s_N_stress"),
        ({"sig_N": 8.0e8, "f_N_stress": 0.02}, "needs its own f_N_stress and s_N_stress"),
        ({"sig_N": 8.0e8, "f_N_stress": 0.02, "s_N_stress": 0.0}, "s_N_stress must be > 0"),
        ({"f_N_stress": 0.02, "s_N_stress": 5.0e7}, "without sig_N"),
        ({"per_gp_f_N_stress": True}, "per_gp_f_N_stress=True needs stress nucleation"),
    ],
)
def test_stress_nucleation_arguments_are_validated(env, kwargs, match):
    from ticonstit.GTN_Uni import constitutive_model

    with pytest.raises(ValueError, match=match):
        constitutive_model._resolve_stress_nucleation(
            kwargs.get("sig_N"),
            kwargs.get("f_N_stress"),
            kwargs.get("s_N_stress"),
            kwargs.get("per_gp_f_N_stress", False),
        )


def test_palette_stress_group_needs_width_and_mean(env):
    from ticonstit.GTN_Uni import GTNParamPalette

    with pytest.raises(ValueError, match="f_N_stress > 0 needs s_N_stress and sig_N"):
        GTNParamPalette([{**_GROUP, "f_N_stress": 0.02, "sig_N": 8.0e8}], group_ids=[0])
    assert not GTNParamPalette([{**_GROUP, "sig_N": 8.0e8}], group_ids=[0]).has_stress_nucleation


def test_palette_stress_group_needs_model_stress_nucleation(env):
    from ticonstit.GTN_Uni import GTNParamPalette
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    group = {**_GROUP, "f_N_stress": _FN_S, "s_N_stress": _SN_S, "sig_N": _SIGN_S}
    elastic = ElasticIsotropic({"E": 2.0e11, "nu": 0.3, "rho": 7800.0}, ti_type=ti.f64)
    with pytest.raises(ValueError, match="stress nucleation is off"):
        build_gtn_uni(
            elastic,
            LinearHardening(_SIG_Y0, _HARD),
            None,
            flag="Implicit",
            param_palette=GTNParamPalette([group], group_ids=[0]),
            **_Q,
        )


def test_both_bundle_requires_stress_amplitude_and_width(env):
    from ticonstit.GTN import NucleationBundle

    with pytest.raises(TypeError, match="s_N_stress"):
        NucleationBundle.both(_FN, _SN, _EN, _SIGN_S, ti_type=ti.f64, f_N_stress=_FN_S)
