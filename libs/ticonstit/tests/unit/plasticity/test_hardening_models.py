"""Flow-resistance factors R(peeq) H(edot) Q(T) of the PlasticityModels hardening laws.

Each law matches its closed form (including the strain/rate/temperature clamps),
``eval_components`` matches the individual getters, and the analytic derivatives
match central differences.
"""

import gc

import numpy as np
import pytest
import taichi as ti

_JC = {  # OFHC copper
    "A": 90e6,
    "B": 292e6,
    "n": 0.31,
    "C": 0.025,
    "edot0": 1.0,
    "m": 1.09,
    "T_ref": 298.0,
    "T_melt": 1356.0,
}
_PL = {
    "sigma0": 100e6,
    "eps0": 0.01,
    "n": 0.2,
    "edot0": 1.0,
    "m": 0.1,
    "k": 1.0,
    "T_melt": 1500.0,
}
_PLS = {"sigma0": 200e6, "K": 500e6, "n": 0.3}
_VOCE = {
    "sigma0": 150e6,
    "Q_inf": 100e6,
    "b": 10.0,
    "edot0": 1.0,
    "m": 0.05,
    "alpha": 0.001,
    "T_ref": 298.0,
}


def _jc_ref(p, e, T):
    c = _JC
    theta = np.clip((T - c["T_ref"]) / (c["T_melt"] - c["T_ref"]), 0.0, 1.0)
    return (
        # Shifted hardening term B (p + P0)^n, P0 = 1e-12: finite slope at p = 0.
        c["A"] + c["B"] * (max(p, 0.0) + 1e-12) ** c["n"],
        1.0 + c["C"] * np.log1p(e / c["edot0"]),
        1.0 - theta ** c["m"],
    )


def _pl_ref(p, e, T):
    c = _PL
    return (
        c["sigma0"] * (1.0 + p / c["eps0"]) ** c["n"],
        (1.0 + e / c["edot0"]) ** c["m"],
        1.0 - np.clip(T / c["T_melt"], 0.0, 1.0) ** c["k"],
    )


def _pls_ref(p, e, T):
    c, p0 = _PLS, 1e-4
    return c["sigma0"] + c["K"] * ((p + p0) ** c["n"] - p0 ** c["n"]), 1.0, 1.0


def _voce_ref(p, e, T):
    c = _VOCE
    return (
        c["sigma0"] + c["Q_inf"] * (1.0 - np.exp(-c["b"] * p)),
        (1.0 + e / c["edot0"]) ** c["m"],
        np.exp(-c["alpha"] * (T - c["T_ref"])),
    )


_LAWS = {
    "JohnsonCook": (_JC, _jc_ref),
    "PowerLawModel": (_PL, _pl_ref),
    "PowerLawSimp": (_PLS, _pls_ref),
    "VoceHardeningModel": (_VOCE, _voce_ref),
}

# (peeq, edot, T) probes, including the JC strain floor, T below T_ref and above T_melt.
_PROBES = [
    (0.0, 1.0, 298.0),
    (1e-15, 1e6, 100.0),
    (0.05, 10.0, 500.0),
    (0.2, 0.1, 800.0),
    (10.0, 100.0, 1356.0),
    (0.3, 1000.0, 2000.0),
]


@pytest.fixture(scope="module")
def probes():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.Stress_models import PlasticityModels

    out = {}
    for name, (params, _ref) in _LAWS.items():
        law = getattr(PlasticityModels, name)(params)

        @ti.kernel
        def probe(p: ti.f64, e: ti.f64, T: ti.f64, law: ti.template()) -> ti.types.vector(
            12, ti.f64
        ):
            R, H, Q, dR, dH, dQ = law.eval_components(p, e, T)
            return ti.Vector(
                [
                    law.get_R(p),
                    law.get_H(e),
                    law.get_Q(T),
                    law.get_dR(p),
                    law.get_dH(e),
                    law.get_dQ(T),
                    R,
                    H,
                    Q,
                    dR,
                    dH,
                    dQ,
                ]
            )

        out[name] = lambda p, e, T, law=law, probe=probe: probe(p, e, T, law).to_numpy()
    yield out
    gc.collect()
    ti.reset()


@pytest.mark.parametrize("name", list(_LAWS))
def test_factors_match_closed_form_and_eval_components(probes, name):
    _params, ref = _LAWS[name]
    for p, e, T in _PROBES:
        got = probes[name](p, e, T)
        assert np.all(np.isfinite(got))
        np.testing.assert_allclose(got[:3], ref(p, e, T), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(got[6:], got[:6], rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("name", list(_LAWS))
def test_derivatives_match_central_differences(probes, name):
    probe = probes[name]
    h = 1e-6
    # Interior points: away from the strain floor and the temperature clamps.
    for p, e, T in [(0.05, 0.1, 400.0), (0.2, 1.0, 700.0), (0.5, 10.0, 1000.0)]:
        got = probe(p, e, T)
        fd = [
            (probe(p + h, e, T)[0] - probe(p - h, e, T)[0]) / (2 * h),
            (probe(p, e + h, T)[1] - probe(p, e - h, T)[1]) / (2 * h),
            (probe(p, e, T + 1e-3)[2] - probe(p, e, T - 1e-3)[2]) / 2e-3,
        ]
        np.testing.assert_allclose(got[3:6], fd, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("name", ["JohnsonCook", "PowerLawModel", "VoceHardeningModel"])
def test_rate_and_temperature_sensitive_laws_harden_and_soften(probes, name):
    low, high = probes[name](0.1, 0.1, 300.0), probes[name](0.1, 100.0, 800.0)
    assert low[3] > 0.0
    assert high[1] > low[1]
    assert high[2] < low[2]
