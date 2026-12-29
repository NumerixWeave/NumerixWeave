"""Material-point cross-validation of the generalized GTN return against `GTN_Uni`.

The `GTN_Uni` implicit model and the independent oracle are the references. Both returns
take the hardening at the end of the step. Exact equality holds on the J2 closed-form
subset; elsewhere (`GTN_Uni` takes the porosity of the matrix work and of the void growth
at the start of the step) both converge under time refinement, and NH shear and strength-differential witnesses show those terms are active.
"""

import gc
import importlib.util
import os
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from ticonstit import GTN_Uni
from ticonstit.GTN import FStarTvergaard, GursonGrowth, GursonTvergaardNeedleman
from ticonstit.GTN.generalized_anisotropic import GeneralizedAnisotropicGTNPotential
from ticonstit.GTN.generalized_stress_return import (
    STATUS_ELASTIC,
    STATUS_PLASTIC,
)
from ticonstit.GTN.generalized_tangent import GeneralizedGTNTangentReturn
from ticonstit.GTN.nucleation_models import NucleationBundle, ZeroNucleation
from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

pytestmark = pytest.mark.slow

_PATH = Path(__file__).parents[2] / "unit/gtn/test_generalized_stress_return.py"
_SPEC = importlib.util.spec_from_file_location("_gtn_uni_crosscheck_support", _PATH)
support = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = support
_SPEC.loader.exec_module(support)
orc = support.orc
OBJ = {}
ERRORS = {}


class OptimizedStressModel:
    """Only compose existing elasticity with the shared test-only matrix law."""

    def __init__(self, carrier):
        self.elastic = ElasticIsotropic({"E": 200000.0, "nu": 0.3, "rho": 7800.0}, ti_type=ti.f64)
        self.plastic = carrier
        self.eval_components = carrier.eval_components
        self.PF_model = self.EOS = self.thermal = None


@pytest.fixture(scope="module", autouse=True)
def runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        cfg_optimization=False,
        advanced_optimization=False,
    )
    mat = orc.base_material()
    crit = support.KnottedHillSDCriterion()
    car = support.LinearRateCarrier()
    crit.configure(mat["crit"])
    car.configure(mat)
    pot = GeneralizedAnisotropicGTNPotential(crit, support.card(mat), ti.f64)
    OBJ.update(
        crit=crit,
        car=car,
        aniso=GeneralizedGTNTangentReturn(pot, car, orc.C_RAW, max_iter=60),
        iso=GeneralizedGTNTangentReturn(pot, car, support.C_ISO, max_iter=60),
    )
    sm = OptimizedStressModel(car)
    zero = ZeroNucleation(ti_type=ti.f64)
    nuc = NucleationBundle(zero, zero, ti_type=ti.f64)
    for q2 in (0.0, 1.0):
        fs = FStarTvergaard(1.5, 0.15, 0.25, ti_type=ti.f64)
        OBJ["optimized" + str(q2)] = GTN_Uni.constitutive_model(
            sm,
            is_eng=2,
            GTN_Update_Flag="Implicit",
            Use_Is=False,
            do_rate=0,
            ti_type=ti.f64,
            fstar=fs,
            nucleation=nuc,
            porous_potential=GursonTvergaardNeedleman(fs, 1.5, q2, ti_type=ti.f64),
            void_growth=GursonGrowth(ti_type=ti.f64),
            q1=1.5,
            q2=q2,
            fc=0.15,
            ff=0.25,
        )
    yield
    print("\ngeneralized vs GTN_Uni metrics:", ERRORS)
    OBJ.clear()


def rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - b)) / max(np.max(np.abs(b)), 1e-300))


def run(mat, hist, deps, dt=1.0, **kw):
    OBJ["crit"].configure(mat["crit"])
    OBJ["car"].configure(mat)
    core = OBJ["iso"] if np.array_equal(mat["C"], support.C_ISO) else OBJ["aniso"]
    return core.integrate_step_host(
        hist["sig"],
        deps,
        support.state_of(hist),
        dt,
        params=support.card(mat),
        yield_scale=mat["ws"],
        **kw,
    )


@ti.kernel
def optimized_kernel(
    model: ti.template(),
    data: ti.types.ndarray(dtype=ti.f64, ndim=1),
    output: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    stress = ti.Vector([data[i] for i in range(6)])
    rate = ti.Vector([data[6 + i] / data[14] for i in range(6)])
    inp = model._make_input(rate, stress, data[12], data[13], 293.0, data[14])
    inp.yield_scale = data[15]
    inp.tol_res = 1e-13
    inp.tol_inc = 1e-16
    inp.max_iter = 100
    inp.line_iter_max = 30
    out = model.Stress_Update(inp)
    for i in ti.static(range(6)):
        output[i] = out.stress[i]
    output[6] = out.peeq
    output[7] = out.f
    output[8] = out.converged
    output[9] = out.p * out.dEp + out.VM * out.dEq


def optimized(mat, hist, deps, dt):
    OBJ["car"].configure(mat)
    data = np.r_[hist["sig"], deps, hist["alpha"], hist["f"], dt, mat["ws"]]
    out = np.zeros(10)
    optimized_kernel(OBJ["optimized" + str(mat["q2"])], data, out)
    assert out[8] == 1
    return out


@pytest.mark.parametrize("f,q2", [(0.0, 1.0), (0.04, 0.0)])
def test_unchanged_optimized_j2_exact_discrete_subset(f, q2):
    mat = orc.base_material(
        C=support.C_ISO, crit=orc.CRIT_VM, h=0.0, m=0.0, kw=0.0, fNe=0.0, fNs=0.0, q2=q2
    )
    hist = orc.make_hist(f=f, isnuc=0)
    deps = np.array([0.003, -0.0006, 0.0004, 0.0008, -0.0005, 0.0003])
    result = run(mat, hist, deps, tol=1e-13)
    old = optimized(mat, hist, deps, 1.0)
    new, ref = orc.integrate_step(mat, hist, deps, 1.0)
    assert result["status"] == STATUS_PLASTIC and ref["status"] == "plastic"
    # Closed-form radial return independent of either implementation.
    trial = support.C_ISO @ deps
    p = np.mean(trial[:3])
    dev = trial - p * orc.DELTA
    qtr = np.sqrt(1.5 * (dev @ orc.G @ dev))
    strength = mat["ws"] * mat["S0"]
    qend = strength * (1.0 - mat["q1"] * f)
    sigma = p * orc.DELTA + qend / qtr * dev
    deq = (qtr - qend) / (3.0 * 200000.0 / 2.6)
    alpha = hist["alpha"] + qend * deq / ((1.0 - f) * strength)
    for label, value in (("generalized", result["sigma"]), ("optimized", old[:6])):
        ERRORS[f"exact f={f} {label} stress"] = rel(value, sigma)
        np.testing.assert_allclose(value, sigma, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose([result["alpha"], old[6]], alpha, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose([result["f"], old[7]], f, atol=1e-14)
    np.testing.assert_allclose(result["W"], old[9], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result["sigma"], new["sig"], rtol=1e-10, atol=1e-10)
    assert rel(trial, sigma) > 1e-2  # elastic/no-return mutation


def test_nonexact_j2_hardening_growth_time_refinement():
    mat = orc.base_material(
        C=support.C_ISO, crit=orc.CRIT_VM, m=0.0, h=1000.0, kw=0.0, fNe=0.0, fNs=0.0
    )
    total = np.array([0.004, -0.0002, 0.0008, 0.0007, 0.0003, -0.0004])
    # Begin on the independently constructed yield surface so every refinement
    # sees plastic loading, rather than a changing count of elastic startup steps.
    strength = mat["ws"] * (mat["S0"] + mat["h"] * 0.25)
    pressure, f0 = 90.0, 0.04
    q0 = strength * np.sqrt(
        1 + (mat["q1"] * f0) ** 2 - 2 * mat["q1"] * f0 * np.cosh(1.5 * pressure / strength)
    )
    initial = pressure * orc.DELTA + q0 * np.array([2 / 3, -1 / 3, -1 / 3, 0, 0, 0])
    errors, alpha_errors, f_errors = [], [], []
    for n in (1, 2, 4, 8, 16):
        gen = orc.make_hist(sig=initial, f=0.04, isnuc=0)
        opt = orc.make_hist(sig=initial, f=0.04, isnuc=0)
        oracle = orc.make_hist(sig=initial, f=0.04, isnuc=0)
        for _ in range(n):
            g = run(mat, gen, total / n, 1.0 / n, tol=1e-13)
            o = optimized(mat, opt, total / n, 1.0 / n)
            oracle, _ref = orc.integrate_step(mat, oracle, total / n, 1.0 / n)
            assert g["status"] in (STATUS_ELASTIC, STATUS_PLASTIC)
            np.testing.assert_allclose(g["sigma"], oracle["sig"], rtol=1e-10, atol=1e-10)
            gen = dict(gen, sig=g["sigma"], **{k: g[k] for k in support.STATE_FIELDS})
            opt = dict(opt, sig=o[:6], alpha=o[6], f=o[7])
        errors.append(rel(opt["sig"], gen["sig"]))
        alpha_errors.append(abs(opt["alpha"] - gen["alpha"]))
        f_errors.append(abs(opt["f"] - gen["f"]))
    ERRORS["dt refinement optimized/generalized stress"] = errors
    ERRORS["dt refinement alpha absolute"] = alpha_errors
    ERRORS["dt refinement f absolute"] = f_errors
    assert errors[0] > 1e-6  # finite-step equality would be a false expectation
    assert all(b < a for a, b in pairwise(errors))
    assert errors[-1] < 0.15 * errors[0]
    assert alpha_errors[-1] < 0.15 * alpha_errors[0]
    assert f_errors[-1] < 0.15 * f_errors[0]


@pytest.mark.parametrize("loading", ["shear", "mixed"])
def test_nh_shear_sensitive_loading_and_omitted_nh_witness(loading):
    mat = orc.base_material(fNe=0.0, fNs=0.0, kw=3.0)
    hist = orc.make_hist(isnuc=0)
    deps = np.array([0.0, 0.0, 0.0, 0.004, 0.001, -0.0008]) if loading == "shear" else orc.DEPS_REF
    r = run(mat, hist, deps, tol=1e-13)
    new, ref = orc.integrate_step(mat, hist, deps, 1.0)
    wrong, _ = orc.integrate_step(dict(mat, kw=0.0), hist, deps, 1.0)
    assert r["status"] == STATUS_PLASTIC
    for key in ("alpha", "f", "W"):
        np.testing.assert_allclose(r[key], new[key], rtol=1e-10, atol=1e-12)
    ERRORS[loading + " NH stress oracle"] = rel(r["sigma"], new["sig"])
    assert ERRORS[loading + " NH stress oracle"] < 1e-10
    ERRORS[loading + " omitted NH porosity witness"] = abs(wrong["f"] - new["f"]) / new["f"]
    assert ERRORS[loading + " omitted NH porosity witness"] > 1e-6
    terms = ref["aux"]["terms"]
    assert terms["shear"] > 0.0
    assert r["f"] - hist["f"] == pytest.approx(sum(terms.values()), rel=1e-10, abs=1e-13)


def test_strength_differential_tension_compression_and_radial_witness():
    mat = orc.base_material(m=0.0, fNe=0.0, fNs=0.0, kw=0.0)
    hist = orc.make_hist(isnuc=0)
    results = []
    for sign in (1, -1):
        deps = sign * orc.DEPS_REF
        r = run(mat, hist, deps, tol=1e-13)
        new, _ = orc.integrate_step(mat, hist, deps, 1.0)
        wrong, _ = orc.integrate_step(mat, hist, deps, 1.0, mut=frozenset({"j2_replacement"}))
        assert r["status"] == STATUS_PLASTIC
        assert rel(r["sigma"], new["sig"]) < 1e-10
        ERRORS[f"sign {sign} radial stress witness"] = rel(wrong["sig"], new["sig"])
        assert ERRORS[f"sign {sign} radial stress witness"] > 1e-6
        without_sd, _ = orc.integrate_step(
            mat, hist, deps, 1.0, mut=frozenset({"removed_strength_differential"})
        )
        ERRORS[f"sign {sign} removed SD stress witness"] = rel(without_sd["sig"], new["sig"])
        assert ERRORS[f"sign {sign} removed SD stress witness"] > 1e-6
        results.append(r)
    assert results[0]["f"] > hist["f"] > results[1]["f"]
    assert rel(results[0]["sigma"], -results[1]["sigma"]) > 1e-3
