"""Tangent-free `GeneralizedGTNExplicit` integration against the independent NumPy oracle.

Instrumented criterion gradient/Hessian counters show that Newton work needs no
final linearization, and a forbidden tangent hook makes any hidden tangent request
fail compilation. Covers the field-card host kernel (f64/f32) and the
baked-parameter device entry.
"""

import gc
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from ticonstit.GTN.generalized_anisotropic import GeneralizedAnisotropicGTNPotential
from ticonstit.GTN.generalized_explicit import GeneralizedGTNExplicit
from ticonstit.GTN.generalized_stress_return import (
    STATE_FIELDS,
    STATUS_ALREADY_FAILED,
    STATUS_ELASTIC,
    STATUS_INADMISSIBLE_INPUT,
    STATUS_NUMERICAL_FAILURE,
    STATUS_PHYSICAL_FAILURE,
    STATUS_PLASTIC,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

pytestmark = pytest.mark.slow

_HELPER = Path(__file__).parents[2] / "unit/gtn/test_generalized_stress_return.py"
_spec = importlib.util.spec_from_file_location("_explicit_return_support", _HELPER)
base = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = base
_spec.loader.exec_module(base)
orc = base.orc
OBJ = {}
ERRORS = {}


@ti.data_oriented
class CountedCriterion(base.KnottedHillSDCriterion):
    """Separate gradient implementation, plus executed Hessian-entry counters."""

    def __init__(self, dtype):
        super().__init__(dtype)
        self.calls = ti.field(ti.i32, shape=2)

    @ti.func
    def _gradient(self, sigma, peeq, active):
        k1, k2 = self._coef[1], self._coef[2]
        s0, s1, s2 = self._coef[3], self._coef[4], self._coef[5]
        kappa, slope = s0 * peeq, s0
        if active > k2:
            kappa = s0 * k1 + s1 * (k2 - k1) + s2 * (peeq - k2)
            slope = s2
        elif active > k1:
            kappa = s0 * k1 + s1 * (peeq - k1)
            slope = s1
        pm = self._p0[None] + kappa * self._p1[None]
        ps = pm @ sigma
        r = ti.sqrt(ti.max(sigma.dot(ps), ti.cast(0.0, self.float_ti)))
        q = r + self._coef[0] * self._b[None].dot(sigma)
        n = ti.Vector.zero(self.float_ti, 6)
        qa = ti.cast(0.0, self.float_ti)
        if r > ti.cast(0.0, self.float_ti):
            n = ps / r + self._coef[0] * self._b[None]
            qa = slope * sigma.dot(self._p1[None] @ sigma) / (ti.cast(2.0, self.float_ti) * r)
        for i in ti.static(range(3, 6)):
            n[i] *= ti.cast(0.5, self.float_ti)
        return q, n, qa

    @ti.func
    def value_frozen_segment(self, sigma, peeq, active_peeq, params):
        q, _n, _qa = self._gradient(sigma, peeq, active_peeq)
        return q

    @ti.func
    def value(self, sigma, peeq, params):
        return self.value_frozen_segment(sigma, peeq, peeq, params)

    @ti.func
    def value_grad_frozen_segment(self, sigma, peeq, active_peeq, params):
        ti.atomic_add(self.calls[0], 1)
        return self._gradient(sigma, peeq, active_peeq)

    @ti.func
    def value_grad(self, sigma, peeq, params):
        return self.value_grad_frozen_segment(sigma, peeq, peeq, params)

    @ti.func
    def value_grad_hess_frozen_segment(self, sigma, peeq, active_peeq, params):
        ti.atomic_add(self.calls[1], 1)
        return self._eval(sigma, peeq, active_peeq)

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        return self.value_grad_hess_frozen_segment(sigma, peeq, peeq, params)


@ti.data_oriented
class NoTangentExplicit(GeneralizedGTNExplicit):
    """A forbidden tangent hook makes hidden tangent work fail compilation."""

    def compose_piece_tangent(self, *args):
        raise AssertionError("Explicit-global integration requested a material tangent")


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
    OBJ.clear()
    yield
    print("\nexplicit-return worst independent errors:", ERRORS)
    OBJ.clear()


def objects(dtype=ti.f64):
    if dtype not in OBJ:
        crit = CountedCriterion(dtype)
        crit.configure(orc.CRIT_HILL)
        car = base.LinearRateCarrier(dtype)
        car.configure(orc.base_material())
        pot = GeneralizedAnisotropicGTNPotential(crit, base.card(orc.base_material()), dtype)
        ret = NoTangentExplicit(pot, car, orc.C_RAW, ti_type=dtype, max_iter=60)
        OBJ[dtype] = (crit, car, ret)
    return OBJ[dtype]


def run(mat, hist, deps, dt, *, dtype=ti.f64, knots=None, gate_factor=1.0, **kwargs):
    crit, car, ret = objects(dtype)
    if knots is None:
        crit.configure(mat["crit"])
    else:
        crit.configure(mat["crit"], knots=knots[0], slopes=knots[1])
    crit.calls.fill(0)
    car.configure(mat, gate_factor=gate_factor)
    result = ret.integrate_step_host(
        hist["sig"],
        deps,
        base.state_of(hist),
        dt,
        yield_scale=mat["ws"],
        params=base.card(mat),
        **kwargs,
    )
    assert result["tangent_ok"] == 0
    assert np.array_equal(result["Cep"], np.zeros((6, 6)))
    return result, crit.calls.to_numpy()


def compare(res, expected, bound=1e-9):
    for key in ("sigma", "alpha", "f", "alphadot", "W", "chi_max"):
        refkey = "sig" if key == "sigma" else key
        err = float(np.max(np.abs(np.asarray(res[key]) - expected[refkey])))
        err /= max(float(np.max(np.abs(expected[refkey]))), 1e-12)
        tag = ("f32." if bound > 1e-9 else "f64.") + key
        ERRORS[tag] = max(ERRORS.get(tag, 0.0), err)
        assert err <= bound, (key, err)
    for key in ("T", "isnuc", "material_failed"):
        assert res[key] == expected[key]


@pytest.mark.parametrize("case", ["growth", "strain_nucleation", "coupled", "coupled_post_fc"])
def test_plastic_state_matches_independent_oracle_without_final_hessian(case):
    mat, hist, expected, info = orc.reference(case)
    res, counts = run(mat, hist, base.DEPS, 1.0, tol=base.TOL_TIGHT)
    assert res["status"] == STATUS_PLASTIC and res["converged"] == 1
    compare(res, expected)
    assert res["last.attempt"] == 0
    # Each accepted unconverged Newton point needs ONE Hessian. Final residual
    # and rejected line-search candidates need NONE; a tangent replay fails.
    assert counts[1] == res["iterations"] > 0
    assert counts[0] == res["newton_evaluations"] > counts[1]
    assert not np.any(res["last.J"]) and res["last.lu_ok"] == 0
    assert not np.any(res["last.lu"])
    assert base._rel(res["last.z"], info["z"]) < 1e-9


def test_elastic_and_already_failed_execute_no_hessian_or_local_return():
    mat = orc.base_material()
    hist = orc.make_hist()
    deps = 0.01 * base.DEPS
    expected, _ = orc.integrate_step(mat, hist, deps, 1.0)
    res, counts = run(mat, hist, deps, 1.0)
    assert res["status"] == STATUS_ELASTIC
    compare(res, expected)
    assert np.array_equal(counts, [0, 0])
    hist["material_failed"] = 1
    res, counts = run(mat, hist, base.DEPS, 1.0)
    assert res["status"] == STATUS_ALREADY_FAILED and res["converged"] == 1
    assert np.array_equal(res["sigma"], hist["sig"])
    for key in STATE_FIELDS:
        assert res[key] == hist[key]
    assert np.array_equal(counts, [0, 0])


def test_atomic_numerical_and_inadmissible_failures():
    mat = orc.base_material()
    hist = orc.make_hist(isnuc=1, chi_max=123.0, alphadot=7e-4)
    hist.update(W=4.5, sig=np.array([10.0, -5.0, 3.0, 2.0, -1.0, 0.5]))
    for dt, status, kwargs in (
        (1.0, STATUS_NUMERICAL_FAILURE, {"max_iter": 1}),
        (0.0, STATUS_INADMISSIBLE_INPUT, {}),
    ):
        res, _ = run(mat, hist, base.DEPS, dt, **kwargs)
        assert res["status"] == status and res["converged"] == 0
        assert np.array_equal(res["sigma"], hist["sig"])
        for key in STATE_FIELDS:
            assert res[key] == hist[key]
        assert res["lam"] == res["dalpha"] == 0.0


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_physical_failure_matches_independent_localized_state(scale):
    mat = orc.base_material(**orc.FAIL_MAT_OVER)
    hist = orc.make_hist(**base.FAIL_HIST)
    hist["W"] = 7.0
    expected, info = orc.step_with_failure(
        mat, hist, scale * orc.FAIL_DEPS, scale, probe_max_iter=60
    )
    res, _ = run(mat, hist, scale * orc.FAIL_DEPS, scale)
    assert res["status"] == STATUS_PHYSICAL_FAILURE and res["converged"] == 1
    compare(res, expected)
    assert res["beta"] == info["beta"]
    assert res["localization_bisections"] == info["info"]["bisections"]
    assert res["full_converged"] == int(scale == 1.0)


def test_knot_search_retains_necessary_slope_and_independent_split_state():
    mat = orc.base_material()
    hist = orc.make_hist(alpha=0.258, isnuc=1)
    sigma, _cep, info = orc.knot_split_step(base.DEPS, hist)
    knots = ((orc.KNOT_ALPHA, 1e30), (*orc.KNOT_SLOPES, 0.0))
    res, counts = run(mat, hist, base.DEPS, 1.0, knots=knots, tol=base.TOL_TIGHT)
    assert res["converged"] == 1 and res["knot_landings"] == 1 and res["knot_skips"] == 0
    assert base._rel(res["sigma"], sigma) < 1e-9
    assert res["dalpha"] == pytest.approx(info["dalpha"], rel=1e-9)
    assert counts[1] > res["iterations"]  # extra converged knot-probe slopes are required
    assert not np.any(res["last.J"])  # final no-crossing piece needs no final Hessian
    ERRORS["knot_sigma"] = base._rel(res["sigma"], sigma)


def test_knot_skip_diagnostics_are_preserved():
    mat = orc.base_material(m=0.0)
    hist = orc.make_hist(alpha=0.258, isnuc=1)
    knots, slopes = (0.258 + 2e-5, 1e30), (0.5, -0.8, 0.0)
    res, _ = run(
        mat, hist, base.DEPS, 1.0, knots=(knots, slopes), gate_factor=1.05, tol=base.TOL_TIGHT
    )
    assert res["converged"] == 1 and res["knot_skips"] == 1 and res["knot_landings"] == 0
    m1 = dict(mat, crit=base._segment_crit(knots, slopes, 1))
    chi = orc.committed_old_strength(hist["alpha"], hist["alphadot"], mat)
    piece = orc._piece(m1, hist["sig"], hist["alpha"], hist["f"], chi, 1, base.DEPS, 1.0)
    z, _jac, _it, ok = orc.newton(m1, piece)
    assert ok and base._rel(res["sigma"], z[:6]) < 1e-9


def test_f32_local_return_against_f64_independent_state():
    mat, hist, expected, _ = orc.reference("coupled")
    res, counts = run(mat, hist, base.DEPS, 1.0, dtype=ti.f32)
    assert res["status"] == STATUS_PLASTIC and res["converged"] == 1
    compare(res, expected, bound=3e-4)
    assert counts[1] == res["iterations"] < counts[0]


def test_independent_oracles_detect_radial_and_raw_shear_mutations():
    mat, hist, expected, _ = orc.reference("coupled")
    res, _ = run(mat, hist, base.DEPS, 1.0, tol=base.TOL_TIGHT)
    wrong_mat = dict(mat, crit=orc.CRIT_VM)
    wrong, _ = orc.integrate_step(wrong_mat, hist, base.DEPS, 1.0)
    assert base._rel(wrong["sig"], expected["sig"]) > 1e-3
    shear_c = mat["C"].copy()
    shear_c[:, 3:] *= 0.5
    wrong, _ = orc.integrate_step(dict(mat, C=shear_c), hist, base.DEPS, 1.0)
    assert base._rel(wrong["sig"], expected["sig"]) > 1e-3
    assert base._rel(res["sigma"], expected["sig"]) < 1e-9


def test_strong_rate_root_from_the_first_seed():
    """The strong-rate card converges from Delta_alpha = 0: (1 + x)^m has a finite slope there."""
    mat, hist, deps = base._strong_card()
    dt = 1.0
    res, counts = run(mat, hist, deps, dt, tol=base.TOL_TIGHT)
    piece = base.piece_of(mat, hist, deps, dt)
    z = base._numpy_floor_seed_root(mat, piece, base.TOL_TIGHT)
    assert res["converged"] == 1 and res["last.attempt"] == 0
    assert base._rel(res["last.z"], z) < 1e-9
    assert counts[0] == res["newton_evaluations"] and counts[1] < counts[0]


def test_baked_device_entry_returns_zero_tangent_and_local_state():
    crit, car, ret = objects()
    mat = orc.base_material()
    crit.configure(mat["crit"])
    car.configure(mat)
    hist = orc.make_hist()
    expected, _ = orc.integrate_step(mat, hist, base.DEPS, 1.0)
    out = ti.field(ti.f64, shape=45)
    state_type = ret.state_type

    @ti.kernel
    def baked():
        sigma = ti.Vector([0.0 for _ in range(6)])
        deps = ti.Vector([float(x) for x in base.DEPS])
        state = state_type(
            alpha=hist["alpha"],
            f=hist["f"],
            alphadot=hist["alphadot"],
            T=hist["T"],
            W=hist["W"],
            chi_max=hist["chi_max"],
            isnuc=hist["isnuc"],
            material_failed=hist["material_failed"],
        )
        res = ret.integrate_step(sigma, deps, state, 1.0, mat["ws"], 0.0)
        for i in ti.static(range(6)):
            out[i] = res.sigma[i]
        out[6], out[7], out[8] = res.converged, res.tangent_ok, res.alpha
        for i, j in ti.static(ti.ndrange(6, 6)):
            out[9 + 6 * i + j] = res.Cep[i, j]

    baked()
    values = out.to_numpy()
    assert values[6] == 1 and values[7] == 0
    assert not np.any(values[9:])
    assert base._rel(values[:6], expected["sig"]) < 1e-7
    assert values[8] == pytest.approx(expected["alpha"], rel=1e-7)
