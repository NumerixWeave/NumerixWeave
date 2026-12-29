"""Implicit GTN return with a rate-dependent matrix at explicit time steps.

The matrix flow stress ``sigma_bar = R(eps_M0 + d eps_M) H(d eps_M / dt)`` makes the closure
``(1 - f0) d eps_M sigma_bar = p dEp + q dEq`` stiff in ``d eps_M`` over a layer of width
``edot0 dt``: ``d sigma_bar / d(d eps_M)`` reaches ``R H'(0) / dt``. The return solves that
closure at every iterate and uses its exact Jacobian, so it converges at any step size, and
its consistent tangent is the derivative of the stress it returns.

In pure shear (``p = 0``) the return has ``dEp = 0`` and, without nucleation, ``f = f0``, so
the reference is a scalar: ``q = sigma_bar (1 - q1 f0)`` with ``q = q_tr - 3 mu dEq``, solved
by nested bisection.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_oracle import gtn_oracle as o
from _helpers.gtn_uni_material_point import StressModelStub, oracle_elastic_constants, stage

_T = 300.0  # K, the reference temperature of every card: Q = 1.
_EPS_M0 = 0.01
_F0 = 0.02
_CARDS = {
    "jc": (
        "JohnsonCook",
        {
            "A": 0.1e9,
            "B": 1.072e9,
            "n": 0.34,
            "C": 0.05,
            "edot0": 1.0,
            "m": 1.0,
            "T_ref": _T,
            "T_melt": 1700.0,
        },
    ),
    "jc_weak": (
        "JohnsonCook",
        {
            "A": 0.1e9,
            "B": 1.072e9,
            "n": 0.34,
            "C": 1e-3,
            "edot0": 1.0,
            "m": 1.0,
            "T_ref": _T,
            "T_melt": 1700.0,
        },
    ),
    "power": (
        "PowerLawModel",
        {
            "sigma0": 300e6,
            "eps0": 0.002,
            "n": 0.2,
            "edot0": 1e-3,
            "m": 0.02,
            "k": 0.0,
            "T_melt": 1700.0,
        },
    ),
}
# Every step size here failed before the closure was solved at each iterate.
_DTS = (1e-9, 5e-9, 1e-7, 1e-6)
_OVERSTRESS = (1e-4, 1e-2, 0.2, 1.0)
_PRM = o.GTNParams()


def _R_H(card, edot, x=0.0):
    """Hardening after the matrix strain increment ``x``, and the rate factor."""
    name, c = _CARDS[card]
    eps_M = _EPS_M0 + x
    if name == "JohnsonCook":
        return c["A"] + c["B"] * (eps_M + 1e-12) ** c["n"], 1.0 + c["C"] * np.log1p(
            edot / c["edot0"]
        )
    return c["sigma0"] * (1.0 + eps_M / c["eps0"]) ** c["n"], (1.0 + edot / c["edot0"]) ** c["m"]


def _shear_reference_q(card, q_tr, dt, mu):
    """``q`` of the pure-shear return by nested bisection (inner: sigma_bar at given dEq)."""
    R, _ = _R_H(card, 0.0)
    k = 1.0 - _PRM.q1 * _F0

    def sigma_bar(dEq):
        # sigma_bar falls with the trial value ``mid`` through x = w / mid: one crossing.
        w = (q_tr - 3.0 * mu * dEq) * dEq / (1.0 - _F0)

        def at(stress):
            r, h = _R_H(card, w / (stress * dt), w / stress)
            return r * h

        lo, hi = R, at(R)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid - at(mid) > 0.0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    lo, hi = 0.0, (q_tr - R * k) / (3.0 * mu)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (q_tr - 3.0 * mu * mid) - sigma_bar(mid) * k > 0.0:
            lo = mid
        else:
            hi = mid
    return q_tr - 3.0 * mu * 0.5 * (lo + hi)


@pytest.fixture(scope="module")
def env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import GTN_Uni
    from ticonstit.GTN import FStarTvergaard, GursonGrowth, GursonTvergaardNeedleman
    from ticonstit.GTN.nucleation_models import NucleationBundle
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import JohnsonCook, PowerLawModel

    laws = {"JohnsonCook": JohnsonCook, "PowerLawModel": PowerLawModel}
    E, nu = oracle_elastic_constants(_PRM)
    elastic = ElasticIsotropic({"E": E, "nu": nu, "rho": 7800.0}, ti_type=ti.f64)

    def build(card, **tol):
        name, params = _CARDS[card]
        fstar = FStarTvergaard(_PRM.q1, _PRM.fc, _PRM.ff, ti_type=ti.f64)
        return GTN_Uni.constitutive_model(
            StressModelStub(elastic, laws[name](params, ti_type=ti.f64)),
            is_eng=2,
            GTN_Update_Flag="Implicit",
            Use_Is=False,
            do_rate=1,
            ti_type=ti.f64,
            fstar=fstar,
            porous_potential=GursonTvergaardNeedleman(fstar, _PRM.q1, _PRM.q2, ti_type=ti.f64),
            nucleation=NucleationBundle.strain_only(0.0, _PRM.sN, _PRM.eN, ti_type=ti.f64),
            void_growth=GursonGrowth(ti_type=ti.f64),
            q1=_PRM.q1,
            q2=_PRM.q2,
            fc=_PRM.fc,
            ff=_PRM.ff,
            **tol,
        )

    n = len(_DTS) * len(_OVERSTRESS) * 2
    stress = ti.Vector.field(6, ti.f64, shape=n)
    dts = ti.field(ti.f64, shape=n)
    out = ti.field(ti.f64, shape=(n, 2))

    def batch_kernel(model):
        @ti.kernel
        def run():
            for i in range(n):
                D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                res = model.Stress_Update(model._make_input(D, stress[i], _EPS_M0, _F0, _T, dts[i]))
                out[i, 0] = ti.cast(res.converged, ti.f64)
                out[i, 1] = res.VM

        return run

    # Tight tolerances for the finite-difference check: the stop error over the FD step must
    # stay below the tangent's own accuracy.
    tight = build("jc", tol_res=1e-13, tol_inc=1e-17)
    s_n = ti.Vector.field(6, ti.f64, shape=())
    D_f = ti.Vector.field(6, ti.f64, shape=())
    sig = ti.Vector.field(6, ti.f64, shape=())
    cep = ti.Matrix.field(6, 6, ti.f64, shape=())
    conv = ti.field(ti.i32, shape=())

    @ti.kernel
    def tight_update(dt: ti.f64):
        res = tight.Stress_Update(tight._make_input(D_f[None], s_n[None], _EPS_M0, _F0, _T, dt))
        sig[None] = res.stress
        conv[None] = res.converged

    @ti.kernel
    def tight_tangent(dt: ti.f64):
        cep[None] = tight.get_Cep_implicit(
            D_f[None], s_n[None], _EPS_M0, _F0, _T, dt, symmetrize=False
        )

    yield {
        "batch": {card: batch_kernel(build(card)) for card in _CARDS},
        "stress": stress,
        "dts": dts,
        "out": out,
        "mu": E / (2.0 * (1.0 + nu)),
        "s_n": s_n,
        "D": D_f,
        "sig": sig,
        "cep": cep,
        "conv": conv,
        "tight_update": tight_update,
        "tight_tangent": tight_tangent,
    }
    gc.collect()
    ti.reset()


def _yield_q(R, tri):
    """Von Mises stress on the static porous surface at ``p = tri q`` (bisection)."""
    lo, hi = 0.0, R
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if o.Phi(mid, tri * mid, R, _F0, _PRM.q1, _PRM.q2) > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("card", list(_CARDS))
def test_return_converges_to_the_reference_at_explicit_steps(env, card):
    R, _ = _R_H(card, 0.0)
    rows = [(dt, tri, ov) for dt in _DTS for tri in (0.0, 1.0) for ov in _OVERSTRESS]
    q_tr = np.array([_yield_q(R, tri) * (1.0 + ov) for _dt, tri, ov in rows])
    env["stress"].from_numpy(
        np.array([stage(q, tri * q) for q, (_dt, tri, _ov) in zip(q_tr, rows, strict=True)])
    )
    env["dts"].from_numpy(np.array([dt for dt, _tri, _ov in rows]))
    env["batch"][card]()
    out = env["out"].to_numpy()
    assert np.all(out[:, 0] == 1.0), [rows[i] for i in np.nonzero(out[:, 0] != 1.0)[0]]
    for i, (dt, tri, _ov) in enumerate(rows):
        assert out[i, 1] < q_tr[i]
        if tri == 0.0:
            # |Phi| < 1e-6 bounds the error of q by about 0.5e-6 sigma_bar.
            q_ref = _shear_reference_q(card, q_tr[i], dt, env["mu"])
            assert out[i, 1] == pytest.approx(q_ref, rel=2e-6), rows[i]


@pytest.mark.parametrize("dt", [1e-9, 1e-6, 1.0])
@pytest.mark.parametrize("tri", [0.0, 0.6])
def test_consistent_tangent_matches_finite_differences(env, dt, tri):
    R, _ = _R_H("jc", 0.0)
    env["s_n"][None] = stage(0.97 * _yield_q(R, tri), tri * R).tolist()
    direction = np.array([1.0, -0.3, -0.2, 0.4, 0.1, -0.2])
    deps = direction * (0.08 * R / (2.0 * env["mu"])) / np.linalg.norm(direction)
    env["D"][None] = (deps / dt).tolist()
    env["tight_update"](dt)
    assert env["conv"][None] == 1
    env["tight_tangent"](dt)
    cep = env["cep"].to_numpy()
    h = 1e-9
    fd = np.zeros((6, 6))
    for j in range(6):
        for sign in (1.0, -1.0):
            d = deps.copy()
            d[j] += sign * h
            env["D"][None] = (d / dt).tolist()
            env["tight_update"](dt)
            assert env["conv"][None] == 1
            fd[:, j] += sign * env["sig"].to_numpy() / (2.0 * h)
    assert np.linalg.norm(cep - fd) <= 1e-8 * np.linalg.norm(fd)
