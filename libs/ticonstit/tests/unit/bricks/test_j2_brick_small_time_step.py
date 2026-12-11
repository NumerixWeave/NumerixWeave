"""The J2 brick return with a rate-active law at the physical time step, f64 and f32.

``j2_newton_return`` receives the physical ``Dt`` (tifft passes its constitutive step, the
substepper ``Dt / n``). With ``edot = dlambda / Dt`` the residual slope is
``-3 mu - (dR H + R H'(edot) / Dt) Q``; the rate term reaches ``R H'(0) / Dt`` and exceeds
``3 mu`` by orders of magnitude at explicit steps, so Newton converges only with the ``1 / Dt``
in its slope. The points have already flowed (``peeq_n > 0``) and range from just past yield
to several times the flow stress; the reference is a bracketed bisection of the scalar
consistency equation.
"""

import gc

import numpy as np
import pytest
import taichi as ti

_E = 183.04e9
_NU = 0.28
_MU = _E / (2.0 * (1.0 + _NU))
_T = 300.0  # K, the reference temperature of every card: Q = 1.
_CARDS = {
    "JohnsonCook": {
        "A": 0.1e9,
        "B": 1.072e9,
        "n": 0.34,
        "C": 0.05,
        "edot0": 1.0,
        "m": 1.0,
        "T_ref": _T,
        "T_melt": 1700.0,
    },
    "PowerLawModel": {
        "sigma0": 300e6,
        "eps0": 0.002,
        "n": 0.2,
        "edot0": 1e-3,
        "m": 0.02,
        "k": 0.0,
        "T_melt": 1700.0,
    },
    "VoceHardeningModel": {
        "sigma0": 300e6,
        "Q_inf": 200e6,
        "b": 20.0,
        "edot0": 1e-3,
        "m": 0.05,
        "alpha": 0.0,
        "T_ref": _T,
    },
}
# Most flowing points failed at every one of these steps when the slope lacked the 1/Dt.
_DTS = (1e-9, 5e-9, 1e-7, 1e-6, 1e-4, 1e-2)
_PEEQ = (1e-4, 1e-2, 0.3)
_OVERSTRESS = np.logspace(-6, 0.5, 27)


def _flow(law, p, edot):
    """``(R(p), H(edot))`` of the card, in f64."""
    c = _CARDS[law]
    e = max(edot, 0.0)
    if law == "JohnsonCook":
        return c["A"] + c["B"] * (p + 1e-12) ** c["n"], 1.0 + c["C"] * np.log1p(e / c["edot0"])
    rate = (1.0 + e / c["edot0"]) ** c["m"]
    if law == "PowerLawModel":
        return c["sigma0"] * (1.0 + p / c["eps0"]) ** c["n"], rate
    return c["sigma0"] + c["Q_inf"] * (1.0 - np.exp(-c["b"] * p)), rate


def _reference_dlambda(law, sigma_eq_tr, peeq, dt):
    def g(x):
        R, H = _flow(law, peeq + x, x / dt)
        return sigma_eq_tr - 3.0 * _MU * x - R * H

    lo, hi = 0.0, (sigma_eq_tr - _flow(law, peeq, 0.0)[0]) / (3.0 * _MU)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        lo, hi = (mid, hi) if g(mid) > 0.0 else (lo, mid)
    return 0.5 * (lo + hi)


@pytest.fixture(scope="module", params=["f64", "f32"])
def precision(request):
    ti_type = ti.f64 if request.param == "f64" else ti.f32
    gc.collect()
    ti.init(default_fp=ti_type, arch=ti.cpu)
    yield ti_type
    gc.collect()
    ti.reset()


@pytest.mark.parametrize("law", list(_CARDS))
def test_flowed_points_converge_to_the_reference_at_explicit_steps(precision, law):
    from ticonstit.bricks.j2_small_strain import j2_newton_return
    from ticonstit.Stress_models import PlasticityModels

    carrier = getattr(PlasticityModels, law)(_CARDS[law], ti_type=precision)
    np_type = np.float64 if precision == ti.f64 else np.float32
    rel_floor = 0.0 if precision == ti.f64 else 1e-5
    rows = [(dt, p, ov) for dt in _DTS for p in _PEEQ for ov in _OVERSTRESS]
    vm_np = np.array([_flow(law, p, 0.0)[0] * (1.0 + ov) for _dt, p, ov in rows]).astype(np_type)
    n = len(rows)
    vm = ti.field(precision, shape=n)
    peeq = ti.field(precision, shape=n)
    dts = ti.field(precision, shape=n)
    out = ti.field(precision, shape=(n, 2))
    vm.from_numpy(vm_np)
    peeq.from_numpy(np.array([p for _dt, p, _ov in rows], dtype=np_type))
    dts.from_numpy(np.array([dt for dt, _p, _ov in rows], dtype=np_type))

    @ti.kernel
    def run():
        for i in range(n):
            s11 = vm[i] / 1.5
            s = ti.Vector([s11, -0.5 * s11, -0.5 * s11, 0.0, 0.0, 0.0], precision)
            C = ti.Matrix.identity(precision, 6) * (2.0 * _MU)
            dl, _sig, _p, ok = j2_newton_return(
                s, vm[i], s, C, _MU, peeq[i], dts[i], _T, 1.0, carrier, 50, 1e-4, 10, 0.1, rel_floor
            )
            out[i, 0] = ti.cast(ok, precision)
            out[i, 1] = dl

    run()
    got = out.to_numpy().astype(np.float64)
    failed = [rows[i] for i in np.nonzero(got[:, 0] != 1.0)[0]]
    assert not failed, f"{len(failed)} of {n} unconverged, e.g. {failed[:3]}"
    # Stress error 3 mu |dlambda - ref| relative to the flow stress: round-off in f64; in f32 the
    # stop floor (1e-5 sigma_eq_tr, then one more Newton update) and the f32 trial stress.
    bound = 1e-12 if precision == ti.f64 else 2e-6
    for i, (dt, p, _ov) in enumerate(rows):
        ref = _reference_dlambda(law, float(vm_np[i]), float(np_type(p)), float(np_type(dt)))
        err = 3.0 * _MU * abs(got[i, 1] - ref) / _flow(law, p, 0.0)[0]
        assert err <= bound, (rows[i], err)


@pytest.mark.parametrize("dt", [5e-9, 1e-6, 1.0])
def test_consistent_tangent_matches_finite_differences(precision, dt):
    if precision != ti.f64:
        pytest.skip("finite differences of the return need f64")
    from ticonstit.bricks.j2_small_strain import (
        elastic_predictor,
        j2_consistent_tangent,
        j2_newton_return,
    )
    from ticonstit.Stress_models.PlasticityModels import JohnsonCook

    law = JohnsonCook(_CARDS["JohnsonCook"], ti_type=ti.f64)
    lam = _E * _NU / ((1.0 + _NU) * (1.0 - 2.0 * _NU))
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = lam
    stiffness[range(3), range(3)] += 2.0 * _MU
    stiffness[range(3, 6), range(3, 6)] = 2.0 * _MU  # tensorial shear
    C = ti.Matrix.field(6, 6, ti.f64, shape=())
    C.from_numpy(stiffness)
    deps = ti.Vector.field(6, ti.f64, shape=())
    sig = ti.Vector.field(6, ti.f64, shape=())
    cep = ti.Matrix.field(6, 6, ti.f64, shape=())
    peeq_n = 0.01
    sigma_n = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)

    @ti.kernel
    def run():
        s_tr, q_tr, dev_tr = elastic_predictor(sigma_n, C[None], deps[None])
        dl, s, _p, _ok = j2_newton_return(
            s_tr, q_tr, dev_tr, C[None], _MU, peeq_n, dt, _T, 1.0, law, 50, 1e-9, 10, 0.1
        )
        sig[None] = s
        cep[None] = j2_consistent_tangent(dev_tr, q_tr, C[None], _MU, dl, peeq_n, dt, _T, 1.0, law)

    direction = np.array([1.0, -0.3, -0.2, 0.4, 0.1, -0.2])
    base = (
        direction
        * (1.1 * _flow("JohnsonCook", peeq_n, 0.0)[0] / (2.0 * _MU))
        / np.linalg.norm(direction)
    )
    deps.from_numpy(base)
    run()
    tangent = cep.to_numpy()
    h = 1e-9
    fd = np.zeros((6, 6))
    for j in range(6):
        for sign in (1.0, -1.0):
            d = base.copy()
            d[j] += sign * h
            deps.from_numpy(d)
            run()
            fd[:, j] += sign * sig.to_numpy() / (2.0 * h)
    assert np.linalg.norm(tangent - fd) <= 1e-7 * np.linalg.norm(fd)
