"""Registered generalized-GTN explicit brick against the independent NumPy oracle over
several plastic steps, one card per hardening law: Voce (Hill48), PowerLawModel
(Yld2004-18p), PowerLawSimp (Yld2011-27p) and Johnson-Cook (Hill48), each with its own
elastic moduli, rate sensitivity, adiabatic heating and, on two cards, strain nucleation.

The oracle's hardening is the closed form of ``_helpers/hardening_laws.py``; its criteria
are the oracle's Hill48 form and the independent Yld2004/Yld2011 transcriptions.
"""

import gc
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers import hardening_laws as laws
from _helpers.oracles import yld2004_reference as y04
from _helpers.oracles import yld2011_reference as y11

from ticonstit.Mat_Obj_builder import build_material

pytestmark = pytest.mark.slow

_ROOT = Path(__file__).resolve().parents[5]
_spec = importlib.util.spec_from_file_location(
    "_hardening_law_oracle",
    _ROOT / "libs/ticonstit/tests/unit/gtn/test_generalized_gtn_spec_oracle.py",
)
orc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = orc
_spec.loader.exec_module(orc)

HILL = dict(zip(("F", "G", "H", "L", "M", "N"), (0.4, 0.55, 0.5, 1.4, 1.6, 1.5), strict=True))
# MPa, kelvin; rho cp in MPa/K, so QT/(rho cp) is the temperature rise per MPa of work.
RHO, CP, QT = 7.8e-9, 4.5e7, 0.9
DT = 0.01
STEPS = 4
DEPS = np.array([4.0e-3, -1.0e-3, 1.5e-3, 1.2e-3, 0.6e-3, -0.8e-3])
T0 = 293.0
ERRORS = {}

CARDS = {
    "voce_hill48": {
        "type": "VoceHardening",
        "Elastic": {"E": 200e3, "nu": 0.3},
        "Plastic": {
            "sigma0": 300.0,
            "Q_inf": 180.0,
            "b": 9.0,
            "edot0": 1e-3,
            "m": 0.03,
            "alpha": 1.5e-3,
            "T_ref": 293.0,
        },
        "GTN": {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.04, "s_N": 0.01},
        "nucleation": True,
        "Criterion": {"model": "hill48", "params": HILL},
    },
    "powerlaw_yld2004": {
        "type": "PowerLawModel",
        "Elastic": {"E": 70e3, "nu": 0.33},
        "Plastic": {
            "sigma0": 120.0,
            "eps0": 0.01,
            "n": 0.18,
            "edot0": 2e-3,
            "m": 0.02,
            "k": 1.2,
            "T_melt": 930.0,
        },
        "GTN": {"q1": 1.4, "q2": 1.1, "fc": 0.12, "ff": 0.3, "f_N": 0.03, "s_N": 0.01},
        "nucleation": True,
        "Criterion": {
            "model": "yld2004_18p",
            "params": {
                "exponent": y04.EXPONENT,
                "coefficients": tuple(y04.SOURCE_COEFFICIENTS.flat),
            },
        },
    },
    "powerlawsimp_yld2011": {
        "type": "PowerLawSimp",
        "Elastic": {"E": 110e3, "nu": 0.34},
        "Plastic": {"sigma0": 250.0, "K": 260.0, "n": 0.45, "p0": 0.01},
        "GTN": {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.0},
        "nucleation": False,
        "Criterion": {
            "model": "yld2011_27p",
            "params": {
                "exponent": y11.EXPONENT,
                "coefficients": tuple(y11.SOURCE_COEFFICIENTS.flat),
            },
        },
    },
    "johnsoncook_hill48": {
        "type": "JohnsonCook",
        "Elastic": {"E": 205e3, "nu": 0.29},
        "Plastic": {
            "A": 310.0,
            "B": 240.0,
            "n": 0.35,
            "C": 0.025,
            "edot0": 1e-3,
            "m": 1.05,
            "T_ref": 293.0,
            "T_melt": 1750.0,
        },
        "GTN": {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.0},
        "nucleation": False,
        "Criterion": {"model": "hill48", "params": HILL},
    },
}
EPS_N = 0.01  # nucleation strain mean; with s_N = 0.01 the Gaussian peaks inside the run
F0 = 0.02


def _config(card):
    gtn = dict(card["GTN"])
    if card["nucleation"]:
        gtn["eps_N"] = EPS_N
    return {
        "id": "porous",
        "type": card["type"],
        "Elastic": {**card["Elastic"], "rho": RHO},
        "Thermal": {"QT_factor": QT, "specific_heat": CP},
        "Plastic": dict(card["Plastic"]),
        "GTN": gtn,
        "Behaviour": {
            "model": "GeneralizedAnisotropicGTN",
            "options": {"mode": "explicit", "max_iter": 60, "rel_tol": 1e-12, "abs_tol": 1e-12},
        },
        "Criterion": card["Criterion"],
    }


def _criterion(card):
    model = card["Criterion"]["model"]
    if model == "hill48":
        P = orc.hill_matrix(*HILL.values())
        return {"P0": P, "P1": np.zeros((6, 6)), "b": np.zeros(6), "ksd": 0.0}
    ref = y04 if model == "yld2004_18p" else y11

    def fn(sig, _alpha):
        q = ref.equivalent_stress(sig)
        return q, ref.analytical_gradient(sig), ref.analytical_hessian(sig), 0.0, np.zeros(6)

    return {"fn": fn, "ksd": 0.0}


def _oracle_material(card, floor, heat):
    E, nu = card["Elastic"]["E"], card["Elastic"]["nu"]
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    C = np.diag([2 * mu] * 6)
    C[:3, :3] += lam
    gtn = card["GTN"]
    return orc.base_material(
        C=C,
        crit=_criterion(card),
        hardening=laws.from_card(card["type"], card["Plastic"]),
        floor=floor,
        ws=1.0,
        q1=gtn["q1"],
        q2=gtn["q2"],
        fc=gtn["fc"],
        ff=gtn["ff"],
        fNe=gtn["f_N"],
        sNe=gtn.get("s_N", 0.1),
        epsN=EPS_N if card["nucleation"] else 0.3,
        fNs=0.0,
        kw=0.0,
        heat=heat,
    )


@pytest.fixture(scope="module", autouse=True)
def runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        offline_cache=False,
        cfg_optimization=False,
        advanced_optimization=False,
    )
    yield
    print("\ngeneralized GTN hardening-law relative errors:", ERRORS)
    gc.collect()
    ti.reset()


@ti.kernel
def brick_step(
    behaviour: ti.template(),
    sigma_n: ti.types.ndarray(dtype=ti.f64, ndim=1),
    deps: ti.types.ndarray(dtype=ti.f64, ndim=1),
    states: ti.types.ndarray(dtype=ti.f64, ndim=1),
    dt: ti.f64,
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    flags: ti.types.ndarray(dtype=ti.i32, ndim=1),
):
    state = behaviour.state_type(
        alpha=states[0],
        f=states[1],
        alphadot=states[2],
        T=states[3],
        W=states[4],
        chi_max=states[5],
        isnuc=ti.cast(states[6], ti.i32),
        material_failed=ti.cast(states[7], ti.i32),
    )
    row, payload = behaviour.gather()
    result = behaviour.update(
        ti.Vector([sigma_n[k] for k in range(6)]),
        ti.Vector([deps[k] for k in range(6)]),
        state,
        dt,
        0.0,
        0.0,
        1.0,
        payload,
        row,
        ti.Matrix.identity(ti.f64, 3),
    )
    mech = result.mechanical
    for k in ti.static(range(6)):
        out[k] = result.sigma_pre[k]
    out[6], out[7], out[8], out[9] = mech.alpha, mech.f, mech.alphadot, mech.T
    out[10], out[11] = mech.W, mech.chi_max
    out[12], out[13] = ti.cast(mech.isnuc, ti.f64), ti.cast(mech.material_failed, ti.f64)
    flags[0], flags[1] = mech.converged, mech.status


_STATE = ("alpha", "f", "alphadot", "T", "W", "chi_max", "isnuc", "material_failed")


@pytest.mark.parametrize("name", CARDS)
def test_hardening_law_card_multistep_against_independent_oracle(name):
    card = CARDS[name]
    built = build_material(_config(card))
    heat = QT / (RHO * CP)
    assert built.heat_factor == pytest.approx(heat, rel=1e-15)
    floor = built.hardening.rate_floor
    if card["type"] == "JohnsonCook":
        assert floor == card["Plastic"]["edot0"]
    mat = _oracle_material(card, floor, heat)
    cold_mat = dict(mat, heat=0.0)
    s0 = orc.static_yield(0.0, dict(mat, T=T0))
    hist = orc.make_hist(alpha=0.0, f=F0, alphadot=0.0, chi_max=s0, isnuc=0)
    cold = dict(hist)
    sigma, state = np.zeros(6), np.array([hist[k] for k in _STATE], dtype=float)
    # The f64 reference tolerance; measured agreement is ~1e-15 for every card.
    tol = 1e-10
    errors = []
    for step in range(STEPS):
        out, flags = np.zeros(14), np.zeros(2, np.int32)
        brick_step(built, sigma, DEPS, state, DT, out, flags)
        hist, info = orc.integrate_step(mat, hist, DEPS, DT, newton_tol=1e-12)
        cold, _ = orc.integrate_step(cold_mat, cold, DEPS, DT, newton_tol=1e-12)
        assert info["status"] == "plastic" and (flags[0], flags[1]) == (1, 1), (step, flags)
        expected = np.array([hist[k] for k in _STATE], dtype=float)
        scale = np.max(np.abs(hist["sig"]))
        errors.append(float(np.max(np.abs(out[:6] - hist["sig"])) / scale))
        assert errors[-1] < tol, (step, errors)
        np.testing.assert_allclose(out[6:14], expected, rtol=tol, atol=1e-11, err_msg=str(step))
        sigma, state = out[:6].copy(), out[6:14].copy()
    ERRORS[name] = max(errors)
    # Every law heats, the softening laws visibly: an isothermal oracle misses by far more
    # than the tolerance. PowerLawSimp has no thermal factor, so only T moves.
    assert state[3] - T0 > 1.0
    miss = float(np.max(np.abs(sigma - cold["sig"])) / np.max(np.abs(cold["sig"])))
    ERRORS[name + "_isothermal_miss"] = miss
    if card["type"] == "PowerLawSimp":
        assert miss < tol
    else:
        assert miss > 100 * tol
    if card["nucleation"]:
        assert state[1] - F0 > 0.0
