"""``GeneralizedGTNReturn`` full stress-space return against the NumPy spec oracle
(``test_generalized_gtn_spec_oracle.py``): roots, identities, knot landing, localization
and failure states, with each spec mutation shown to exceed the device-oracle agreement.

The device runs the oracle's own criterion and carrier as field-backed Taichi components,
so one compiled kernel serves every card; ``Hill48Criterion`` runs in f64 and f32.
Bounded compile lane (``cfg_optimization=False``), see lesson L126.
"""

import gc
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from ticonstit.criteria import CRITERION_DEVICE_CONTRACT, Hill48Criterion
from ticonstit.criteria.base import validate_parameter_mapping
from ticonstit.GTN.generalized_anisotropic import (
    GeneralizedAnisotropicGTNPotential,
    GeneralizedGTNParams,
)
from ticonstit.GTN.generalized_stress_return import (
    STATE_FIELDS,
    STATUS_ALREADY_FAILED,
    STATUS_ELASTIC,
    STATUS_INADMISSIBLE_INPUT,
    STATUS_NUMERICAL_FAILURE,
    STATUS_PHYSICAL_FAILURE,
    STATUS_PLASTIC,
    GeneralizedGTNReturn,
    lu9_factor,
    lu9_solve,
    residual_tolerance,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# ---------------------------------------------------------------------------
# Oracle (read-only import by path)
# ---------------------------------------------------------------------------
_ORACLE_PATH = Path(__file__).with_name("test_generalized_gtn_spec_oracle.py")
_spec = importlib.util.spec_from_file_location("_generalized_gtn_spec_oracle", _ORACLE_PATH)
orc = importlib.util.module_from_spec(_spec)
sys.modules["_generalized_gtn_spec_oracle"] = orc
_spec.loader.exec_module(orc)

DEPS = orc.DEPS_REF
TOL_TIGHT = 1.0e-13  # the oracle's TOL_ORACLE for the reference roots
HILL_COEFFS = (0.40, 0.55, 0.50, 1.40, 1.60, 1.50)  # = orc.HILL_P0 coefficients
CRIT_HILL48 = {
    "P0": orc.hill_matrix(*HILL_COEFFS),
    "P1": np.zeros((6, 6)),
    "b": np.zeros(6),
    "ksd": 0.0,
}
REPORT: dict = {}


def _report(key, value):
    REPORT[key] = max(REPORT.get(key, 0.0), float(value))


def _rel(a, b, floor=0.0):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), floor, 1e-300))


# ---------------------------------------------------------------------------
# Test-only Taichi components (coefficients in fields: one compile per dtype)
# ---------------------------------------------------------------------------
@ti.data_oriented
class KnottedHillSDCriterion:
    """Taichi port of the oracle criterion with up to two coefficient knots.

    ``P(alpha) = P0 + kappa(alpha) P1`` with a continuous piecewise-linear
    ``kappa`` of slopes ``(s0, s1, s2)`` on ``(-inf, K1], (K1, K2], (K2, inf)``
    (one knot: the oracle's ``_segment_material``; no knot reachable and
    ``s0 = 1``: the oracle's plain ``CRIT_HILL``), and
    ``q = sqrt(sigma^T P sigma) + ksd b^T sigma``. The segment is frozen by
    ``active_peeq`` (``<= K`` selects the left segment), the forward ceiling is
    the smallest knot strictly above ``peeq`` (Nixon semantics).
    """

    name = "oracle_hill_sd_knotted"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = True
    asymmetric = True
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT
    piecewise_peeq = True
    peeq_segment_count = 3

    def __init__(self, ti_type=ti.f64):
        self.float_ti = ti_type
        self._p0 = ti.Matrix.field(6, 6, ti_type, shape=())
        self._p1 = ti.Matrix.field(6, 6, ti_type, shape=())
        self._b = ti.Vector.field(6, ti_type, shape=())
        # ksd, K1, K2, s0, s1, s2, apex_nan_radius
        self._coef = ti.field(ti_type, shape=7)
        self.knots = (1.0e30, 2.0e30)

    def configure(self, crit, knots=(1.0e30, 2.0e30), slopes=(1.0, 1.0, 1.0), apex_nan=0.0):
        """``apex_nan > 0``: return ``q_alpha = n_alpha = 0/0`` when ``sqrt(s.P.s) <= apex_nan``."""
        assert knots[0] < knots[1]
        self._p0[None] = np.asarray(crit["P0"]).tolist()
        self._p1[None] = np.asarray(crit["P1"]).tolist()
        self._b[None] = np.asarray(crit["b"]).tolist()
        for k, value in enumerate((crit["ksd"], *knots, *slopes, apex_nan)):
            self._coef[k] = float(value)
        self.knots = tuple(float(k) for k in knots)

    def validate_params(self, params):
        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        return ti_type

    def next_peeq_knot(self, peeq):
        for knot in self.knots:
            if peeq < knot:
                return knot, True
        return self.knots[1] + max(1.0, abs(self.knots[1])), False

    @ti.func
    def peeq_segment_ceiling(self, peeq):
        k1 = self._coef[1]
        k2 = self._coef[2]
        ceiling = k2 + ti.max(ti.cast(1.0, self.float_ti), ti.abs(k2))
        has_ceiling = 0
        if peeq < k2:
            ceiling = k2
            has_ceiling = 1
        if peeq < k1:
            ceiling = k1
        return ceiling, has_ceiling

    @ti.func
    def _eval(self, sigma, peeq, active):
        two = ti.cast(2.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        k1 = self._coef[1]
        k2 = self._coef[2]
        s0 = self._coef[3]
        s1 = self._coef[4]
        s2 = self._coef[5]
        kappa = s0 * peeq
        dkappa = s0
        if active > k2:
            kappa = s0 * k1 + s1 * (k2 - k1) + s2 * (peeq - k2)
            dkappa = s2
        elif active > k1:
            kappa = s0 * k1 + s1 * (peeq - k1)
            dkappa = s1
        p1 = self._p1[None]
        pm = self._p0[None] + kappa * p1
        b = self._b[None]
        ps = pm @ sigma
        r = ti.sqrt(ti.max(sigma.dot(ps), ti.cast(0.0, self.float_ti)))
        r3 = r * r * r
        q = r + self._coef[0] * b.dot(sigma)
        p1s = p1 @ sigma
        s1q = sigma.dot(p1s)
        n = ps / r + self._coef[0] * b
        hn = pm / r - ps.outer_product(ps) / r3
        n_a = dkappa * (p1s / r - ps * s1q / (two * r3))
        for i in ti.static(range(3, 6)):
            n[i] *= half
            n_a[i] *= half
            for j in ti.static(range(6)):
                hn[i, j] *= half
        q_a = dkappa * s1q / (two * r)
        if r <= self._coef[6]:
            nan = (r - r) / (r - r)  # deliberate 0/0 at the apex (NaN-prone evolving criterion)
            q_a = nan
            n_a = n_a * nan
        return q, n, hn, q_a, n_a

    @ti.func
    def value_frozen_segment(self, sigma, peeq, active_peeq, params):
        q, _n, _hn, _qa, _na = self._eval(sigma, peeq, active_peeq)
        return q

    @ti.func
    def value_grad_frozen_segment(self, sigma, peeq, active_peeq, params):
        q, n, _hn, qa, _na = self._eval(sigma, peeq, active_peeq)
        return q, n, qa

    @ti.func
    def value_grad_hess_frozen_segment(self, sigma, peeq, active_peeq, params):
        return self._eval(sigma, peeq, active_peeq)

    @ti.func
    def value(self, sigma, peeq, params):
        return self.value_frozen_segment(sigma, peeq, peeq, params)

    @ti.func
    def value_grad(self, sigma, peeq, params):
        return self.value_grad_frozen_segment(sigma, peeq, peeq, params)

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        return self._eval(sigma, peeq, peeq)


@ti.data_oriented
class LinearRateCarrier:
    """The oracle carrier ``R = w_s (S0 + h alpha)``, ``H = (1 + max(rate, floor)/edot0)^m``,
    ``Q = 1``."""

    def __init__(self, ti_type=ti.f64, floor=0.0):
        self.float_ti = ti_type
        self.peeq_rate_floor = floor
        self._prm = ti.field(ti_type, shape=9)
        self._prm[4] = floor
        self._prm[5] = 1.0

    def set_floor(self, floor):
        """Change the rate floor (a test that needs a one-sided floor boundary)."""
        self.peeq_rate_floor = floor
        self._prm[4] = floor

    def configure(self, mat, gate_factor=1.0, thermal=0.0, poison=(0.0, 0.0)):
        """Test-only knobs (all inert by default).

        ``gate_factor != 1`` scales ``static_yield`` only (a gate jump, § 8 note);
        ``thermal = c`` gives ``Q(T) = 1 + c (T - 293)``, ``Q_T = c``;
        ``poison = (lo, hi)`` makes ``eval_components`` return NaN for
        ``lo < alphadot < hi`` (forces one specific return to fail).
        """
        assert mat["floor"] == self.peeq_rate_floor
        for k, key in enumerate(("S0", "h", "m", "edot0")):
            self._prm[k] = float(mat[key])
        self._prm[5] = float(gate_factor)
        self._prm[6] = float(thermal)
        self._prm[7] = float(poison[0])
        self._prm[8] = float(poison[1])

    @ti.func
    def _thermal(self, temperature):
        c = self._prm[6]
        return ti.cast(1.0, self.float_ti) + c * (temperature - ti.cast(293.0, self.float_ti)), c

    @ti.func
    def _rate(self, edot):
        m = self._prm[2]
        floor = self._prm[4]
        h = ti.cast(1.0, self.float_ti)
        dh = ti.cast(0.0, self.float_ti)
        if m != ti.cast(0.0, self.float_ti):
            base = ti.cast(1.0, self.float_ti) + ti.max(edot, floor) / self._prm[3]
            h = ti.pow(base, m)
            if edot >= floor:
                dh = m * h / (base * self._prm[3])
        return h, dh

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        resistance = yield_scale * (self._prm[0] + self._prm[1] * peeq)
        h, dh = self._rate(edot)
        q, dq = self._thermal(temperature)
        if edot > self._prm[7] and edot < self._prm[8]:
            resistance = (edot - edot) / (edot - edot)
        return resistance, h, q, yield_scale * self._prm[1], dh, dq

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        resistance = yield_scale * (self._prm[0] + self._prm[1] * peeq)
        h0, _dh = self._rate(ti.cast(0.0, self.float_ti))
        q, _dq = self._thermal(temperature)
        gate = self._prm[5]
        return ((resistance * h0) * q) * gate, ((yield_scale * self._prm[1] * h0) * q) * gate


# ---------------------------------------------------------------------------
# Runtime and objects
# ---------------------------------------------------------------------------
_OBJ: dict = {}
_OBJ_FLOOR: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _taichi_runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        cfg_optimization=False,
        advanced_optimization=False,
    )
    _OBJ.clear()
    REPORT.clear()
    yield
    if REPORT:
        print("\ngeneralized GTN return worst errors:")
        for key in sorted(REPORT):
            print(f"  {key}: {REPORT[key]:.3e}")
    _OBJ.clear()


def card(mat):
    """GeneralizedGTNParams for an oracle material dict."""
    return GeneralizedGTNParams(
        q1=mat["q1"],
        q2=mat["q2"],
        fc=mat["fc"],
        ff=mat["ff"],
        fstar_fail=orc.fstar_fail_of(mat),
        f_N_strain=mat["fNe"],
        s_N_strain=mat["sNe"],
        eps_N=mat["epsN"],
        f_N_stress=mat["fNs"],
        s_N_stress=mat["sNs"],
        sig_N=mat["sigN"],
        k_w=mat["kw"],
    )


def objects():
    if "ret" not in _OBJ:
        crit = KnottedHillSDCriterion(ti.f64)
        crit.configure(orc.CRIT_HILL)
        car = LinearRateCarrier(ti.f64)
        car.configure(orc.base_material())
        pot = GeneralizedAnisotropicGTNPotential(crit, card(orc.base_material()), ti.f64)
        _OBJ.update(crit=crit, car=car, ret=GeneralizedGTNReturn(pot, car, orc.C_RAW, max_iter=60))
    return _OBJ


def state_of(hist):
    return {k: hist[k] for k in STATE_FIELDS}


def objects_with_floor(floor):
    """A second return whose carrier and rate floor are ``floor`` (default objects: zero)."""
    if floor not in _OBJ_FLOOR:
        crit = KnottedHillSDCriterion(ti.f64)
        crit.configure(orc.CRIT_HILL)
        car = LinearRateCarrier(ti.f64, floor=floor)
        car.configure(orc.base_material(floor=floor))
        pot = GeneralizedAnisotropicGTNPotential(crit, card(orc.base_material()), ti.f64)
        ret = GeneralizedGTNReturn(pot, car, orc.C_RAW, max_iter=60)
        _OBJ_FLOOR[floor] = {"crit": crit, "car": car, "ret": ret}
    return _OBJ_FLOOR[floor]


def run(
    mat,
    hist,
    deps,
    dt,
    *,
    knots=None,
    gate_factor=1.0,
    thermal=0.0,
    poison=(0.0, 0.0),
    floor=None,
    **kw,
):
    """One device step for oracle inputs (criterion/carrier fields configured per call).

    ``knots = ((K1, K2), (s0, s1, s2))`` selects the knotted coefficient path; ``floor`` a
    return built with that rate floor.
    """
    obj = objects() if floor is None else objects_with_floor(floor)
    if knots is None:
        obj["crit"].configure(mat["crit"])
    else:
        obj["crit"].configure(mat["crit"], knots=knots[0], slopes=knots[1])
    obj["car"].configure(mat, gate_factor, thermal, poison)
    return obj["ret"].integrate_step_host(
        hist["sig"], deps, state_of(hist), dt, yield_scale=mat["ws"], params=card(mat), **kw
    )


def run_batch(mat, hists, deps_rows, dt, **kw):
    obj = objects()
    obj["crit"].configure(mat["crit"])
    obj["car"].configure(mat)
    return obj["ret"].integrate_steps_host(
        np.array([h["sig"] for h in hists]),
        np.asarray(deps_rows),
        [state_of(h) for h in hists],
        dt,
        yield_scale=mat["ws"],
        params=card(mat),
        **kw,
    )


def piece_of(mat, hist, deps, dt):
    """The oracle piece dictionary of an unsplit step (for independent residual checks)."""
    sig_tr = hist["sig"] + mat["C"] @ deps
    s_trial = orc.static_yield(hist["alpha"], mat)
    s_n = orc.committed_old_strength(hist["alpha"], hist["alphadot"], mat)
    return {
        "sig_trial": sig_tr,
        "alpha0": hist["alpha"],
        "f0": hist["f"],
        "chi0": s_n + float(orc.M_VEC @ hist["sig"]),
        "dt": dt,
        "isnuc": hist["isnuc"],
        "sig_ref": max(np.abs(sig_tr).max(), s_trial),
        "deps_norm": float(np.abs(deps).max()),
    }


def assert_matches_oracle(res, new, tag, rtol=1.0e-9, extra=()):
    sig_ref = max(np.abs(new["sig"]).max(), 1.0)
    err = {
        "sigma": np.abs(res["sigma"] - new["sig"]).max() / sig_ref,
        "alpha": abs(res["alpha"] - new["alpha"]) / max(abs(new["alpha"]), 1e-300),
        "f": abs(res["f"] - new["f"]) / max(abs(new["f"]), 1e-12),
        "W": abs(res["W"] - new["W"]) / max(abs(new["W"]), 1e-12),
        "alphadot": abs(res["alphadot"] - new["alphadot"]) / max(abs(new["alphadot"]), 1e-300),
        "chi_max": abs(res["chi_max"] - new["chi_max"]) / max(abs(new["chi_max"]), 1.0),
    }
    for name, value in err.items():
        _report(f"{tag}: {name} rel", value)
        assert value <= rtol, (tag, name, value)
    assert res["isnuc"] == new["isnuc"]
    assert res["T"] == new["T"]
    return err


# ===========================================================================
# 1. Reference cases against the oracle roots
# ===========================================================================
@pytest.mark.parametrize("case", ["growth", "strain_nucleation", "coupled", "coupled_post_fc"])
def test_reference_plastic_cases_reproduce_oracle_roots_and_identities(case):
    mat, hist, new, out = orc.reference(case)
    res = run(mat, hist, DEPS, 1.0, tol=TOL_TIGHT)
    assert res["status"] == STATUS_PLASTIC and res["converged"] == 1 and res["plastic"] == 1
    assert res["full_converged"] == 1 and res["material_failed"] == 0
    assert res["knot_landings"] == 0 and res["knot_skips"] == 0 and res["knot_probes"] == 1
    assert_matches_oracle(res, new, case)
    z, z_ref = res["last.z"], out["z"]
    for k, name in enumerate(["lambda", "Delta_alpha", "f"], start=6):
        e = abs(z[k] - z_ref[k]) / abs(z_ref[k])
        _report(f"{case}: {name} rel", e)
        assert e <= 1.0e-9
    assert res["iterations"] <= out["iters"] + 1  # same reference globalization
    _report(f"{case}: Newton iterations (device)", res["iterations"])
    # KKT at the plastic commit (§ 5.3): lambda > 0, Delta_alpha > 0, Phi within tol.
    lam, da, f = z[6], z[7], z[8]
    assert lam > 0.0 and da > 0.0 and res["lam"] == lam and res["dalpha"] == da
    assert abs(res["last.Phi"]) <= TOL_TIGHT
    # Independent residual of the device root (oracle transcription).
    piece = piece_of(mat, hist, DEPS, 1.0)
    r_or = orc.scaled_residual(orc.gtn_eval(z, mat, piece)[0], z, piece)
    _report(f"{case}: oracle scaled residual at device root", r_or.max())
    assert r_or.max() <= 1.0e-12
    # Work identity (§ 4.4) and dissipation from the committed state.
    s_val = res["last.S"]
    dw = res["W"] - hist["W"]
    assert dw == pytest.approx((1.0 - res["f"]) * s_val * da, rel=1.0e-14)
    assert dw == pytest.approx(lam * res["last.psi"], rel=1.0e-11)
    q = orc.criterion(z[:6], hist["alpha"] + da, mat["crit"])[0]
    ph = orc.phi_partials(q, float(orc.M_VEC @ z[:6]), s_val, f, mat)
    psi_identity = ph["q"] * q + ph["p"] * float(orc.M_VEC @ z[:6])
    assert res["last.psi"] == pytest.approx(psi_identity, rel=1.0e-12)
    assert res["last.tau"] == pytest.approx(ph["p"], rel=1.0e-10, abs=1.0e-15)
    # Hardening / rate closure: S = R H(alphadot) Q at the committed rate.
    s_expected = orc.strength(res["alpha"], res["alphadot"], mat)[0]
    assert s_val == pytest.approx(s_expected, rel=1.0e-14)
    assert res["chi"] == pytest.approx(s_val + float(orc.M_VEC @ res["sigma"]), rel=1.0e-14)
    # Term-by-term porosity balance from the committed state.
    terms = {k: res["last." + k] for k in ("growth", "strain", "stress", "shear")}
    balance = abs(res["f"] - hist["f"] - sum(terms.values()))
    _report(f"{case}: porosity balance abs", balance)
    assert balance <= TOL_TIGHT  # |R_f| at the converged root
    for key, value in terms.items():
        ref = out["aux"]["terms"][key]
        if ref == 0.0:
            assert value == 0.0, key
        else:
            e = abs(value - ref) / abs(ref)
            _report(f"{case}: porosity term {key} rel", e)
            assert e <= 1.0e-9, key


def test_elastic_reference_kkt_and_zero_rate_gate_invariant():
    mat = orc.base_material(m=0.05)  # H(0) = 0.631 < 1: the consistency-viscoplastic class
    hist = orc.make_hist(alpha=0.1, alphadot=5.0e-4, chi_max=-1e30, isnuc=0)
    deps = 0.05 * DEPS
    new, out = orc.integrate_step(mat, hist, deps, 1.0)
    res = run(mat, hist, deps, 1.0)
    assert out["status"] == "elastic"
    assert res["status"] == STATUS_ELASTIC and res["converged"] == 1 and res["plastic"] == 0
    np.testing.assert_allclose(res["sigma"], orc.C_RAW @ deps, rtol=1e-14)
    assert res["alpha"] == hist["alpha"] and res["f"] == hist["f"] and res["W"] == hist["W"]
    assert res["alphadot"] == 0.0 and res["lam"] == 0.0 and res["dalpha"] == 0.0
    assert res["phi_trial"] <= 0.0 and res["phi_trial"] == pytest.approx(
        out["phi_trial"], rel=1e-12
    )
    # § 4.3: S_trial = static_yield, and chi_(n+1) = S_trial + p_trial equals the
    # S_n + p_n the next step reconstructs (eval_components path, alphadot = 0).
    assert res["S_trial"] == pytest.approx(orc.static_yield(hist["alpha"], mat), rel=1e-15)
    recon = orc.strength(res["alpha"], res["alphadot"], mat)[0]
    p_new = float(orc.M_VEC @ res["sigma"])
    assert res["chi"] == pytest.approx(recon + p_new, rel=1e-15)
    assert res["chi_max"] == res["chi"] and res["isnuc"] == 1
    assert_matches_oracle(res, new, "elastic", rtol=1e-14)
    # Mutation omitted KKT (plastic solve of an elastic trial): the oracle commits
    # lambda < 0 while the device reports lambda = 0 (complementarity detected).
    _, mut = orc.integrate_step(mat, hist, deps, 1.0, mut=frozenset({"omitted_kkt"}))
    assert mut["lam"] < -1e-9 and res["lam"] == 0.0


def test_negative_stress_nucleation_driver_is_cut_at_zero():
    mat, start, deps = orc._unloading_case()
    new, _out = orc.integrate_step(mat, start, deps, 1.0)
    res = run(mat, start, deps, 1.0, tol=TOL_TIGHT)
    assert res["status"] == STATUS_PLASTIC
    assert res["last.D"] < -100.0 and res["last.B"] > 1e-6
    assert res["last.stress"] == 0.0  # B max(D, 0) with D < 0
    assert res["last.B"] * abs(res["last.D"]) > 1e-4  # a signed term would be visible
    assert 0.0 <= res["f"] <= orc.porosity_band(0.0)
    assert res["stress_kink"] == 0
    sig_ref = np.abs(new["sig"]).max()
    e = np.abs(res["sigma"] - new["sig"]).max() / sig_ref
    _report("unloading D<0: sigma rel", e)
    assert e <= 1e-9 and abs(res["alpha"] - new["alpha"]) <= 1e-12 * new["alpha"]
    # Signed driver (mutation): the oracle drives f to B D < -1e-4 -> numerical failure.
    _, out_m = orc.integrate_step(
        mat, start, deps, 1.0, mut=frozenset({"signed_stress_nucleation"})
    )
    assert out_m["converged"] == 0 and res["converged"] == 1


def test_stress_nucleation_gate_is_lagged_one_step():
    mat = orc.base_material(fNe=0.0, kw=0.0)
    hist = orc.make_hist(isnuc=0, chi_max=0.0)
    new, out = orc.integrate_step(mat, hist, DEPS, 1.0)
    res = run(mat, hist, DEPS, 1.0, tol=TOL_TIGHT)
    assert res["last.stress"] == 0.0  # gate from history (isnuc_n = 0)
    assert res["isnuc"] == 1 and res["chi_max"] == res["chi"]
    assert_matches_oracle(res, new, "gate step 1")
    # Same-step peak gate (mutation) adds a stress term > 1e-6 and moves f.
    _, out_m = orc.integrate_step(mat, hist, DEPS, 1.0, mut=frozenset({"same_step_peak_gate"}))
    d_mut = abs(out_m["z"][8] - out["z"][8])
    d_dev = abs(res["f"] - new["f"])
    assert out_m["aux"]["terms"]["stress"] > 1e-6 and d_mut > 1e3 * max(d_dev, 1e-15)
    # Next step from the device's committed state: stress nucleation now active.
    nxt = dict(new, sig=res["sigma"], alpha=res["alpha"], f=res["f"], alphadot=res["alphadot"])
    nxt.update(W=res["W"], chi_max=res["chi_max"], isnuc=res["isnuc"])
    new2, out2 = orc.integrate_step(mat, nxt, 0.5 * DEPS, 1.0)
    res2 = run(mat, nxt, 0.5 * DEPS, 1.0, tol=TOL_TIGHT)
    assert res2["status"] == STATUS_PLASTIC and res2["last.stress"] != 0.0
    assert res2["last.stress"] == pytest.approx(out2["aux"]["terms"]["stress"], rel=1e-9)
    assert_matches_oracle(res2, new2, "gate step 2")


# ===========================================================================
# 2. Coefficient-knot landing on the synthetic knotted criterion (§ 8)
# ===========================================================================
def test_knot_landing_reproduces_oracle_two_piece_split():
    hist = orc.make_hist(alpha=0.258, isnuc=1)
    sig_ref, _cep, info = orc.knot_split_step(DEPS, hist)
    mat = orc.base_material()
    knot = ((orc.KNOT_ALPHA, 1.0e30), (*orc.KNOT_SLOPES, 0.0))
    for tol, tag in ((TOL_TIGHT, "tight"), (None, "default")):
        kw = {} if tol is None else {"tol": tol}
        res = run(mat, hist, DEPS, 1.0, knots=knot, **kw)
        assert res["status"] == STATUS_PLASTIC and res["converged"] == 1
        assert res["knot_landings"] == 1 and res["knot_skips"] == 0
        e_sig = np.abs(res["sigma"] - sig_ref).max() / np.abs(sig_ref).max()
        e_da = abs(res["dalpha"] - info["dalpha"]) / info["dalpha"]
        e_w = abs((1.0 - res["last.fraction"]) - info["w1"])
        _report(f"knot ({tag}): sigma rel", e_sig)
        _report(f"knot ({tag}): Delta_alpha rel", e_da)
        _report(f"knot ({tag}): landing fraction abs", e_w)
        _report(f"knot ({tag}): knot_probes", res["knot_probes"])
        bound = 1e-9 if tol else 1e-7
        assert e_sig <= bound and e_da <= bound and e_w <= bound
        assert res["alpha"] == pytest.approx(hist["alpha"] + info["dalpha"], rel=bound)
        assert res["alphadot"] == pytest.approx(res["dalpha"] / 1.0, rel=1e-15)
        assert res["last.dt"] == pytest.approx(res["last.fraction"] * 1.0, rel=1e-15)
    # Skipped landing (mutation): the unsplit step differs by > 1e-5.
    sig_skip, _ = orc.knot_split_step(DEPS, hist, skip_landing=True)
    assert orc._rel_err(sig_skip, sig_ref) > 1e-5
    # Below the knot the same criterion is unsplit (forward ceiling not reached).
    res0 = run(mat, orc.make_hist(alpha=0.2, isnuc=1), 0.3 * DEPS, 1.0, knots=knot)
    assert res0["knot_landings"] == 0 and res0["alpha"] < orc.KNOT_ALPHA


def _segment_crit(knots, slopes, seg):
    k1, k2 = knots
    s0, s1, s2 = slopes

    def kappa(alpha):
        if seg == 0:
            return s0 * alpha, s0
        if seg == 1:
            return s0 * k1 + s1 * (alpha - k1), s1
        return s0 * k1 + s1 * (k2 - k1) + s2 * (alpha - k2), s2

    return {**orc.CRIT_HILL, "kappa": kappa}


def numpy_knot_chain(mat, hist, deps, dt, knots, slopes):
    """Independent multi-piece NumPy reference of § 8 (oracle residual and Newton).

    Each landing fraction is found by Illinois regula falsi on ``w`` (no slope),
    to ``|Delta_alpha(w) - target| <= 1e-14 target``; every probe is a full
    oracle return on the frozen segment (an elastic trial probe has
    ``Delta_alpha = 0``). Returns the committed state and the cumulative
    landing fractions.
    """
    sig, alpha, f = hist["sig"].copy(), hist["alpha"], hist["f"]
    chi = orc.committed_old_strength(alpha, hist["alphadot"], mat) + float(orc.M_VEC @ sig)
    seg = sum(1 for k in knots if k <= alpha)
    consumed, dalpha, landings = 0.0, 0.0, []

    def probe(m_seg, w):
        pc = orc._piece(m_seg, sig, alpha, f, chi, hist["isnuc"], w * deps, w * dt)
        q_tr = orc.criterion(pc["sig_trial"], alpha, m_seg["crit"])[0]
        s_tr = orc.static_yield(alpha, m_seg)
        p_tr = float(orc.M_VEC @ pc["sig_trial"])
        if orc.phi_partials(q_tr, p_tr, s_tr, f, m_seg)["Phi"] <= 1e-10:
            return None, pc
        z, _jac, _it, ok = orc.newton(m_seg, pc)
        assert ok
        return z, pc

    for _ in range(4):
        m_seg = dict(mat, crit=_segment_crit(knots, slopes, seg))
        ceiling = knots[seg] if seg < len(knots) else math.inf
        rem = 1.0 - consumed
        z, _pc = probe(m_seg, rem)
        if alpha + z[7] <= ceiling:
            dalpha += z[7]
            return z[:6], alpha + z[7], z[8], dalpha, landings
        target = ceiling - alpha
        lo, glo, hi, ghi = 0.0, -target, rem, z[7] - target
        side = 0
        for _it in range(200):
            w = (lo * ghi - hi * glo) / (ghi - glo)
            zw, pcw = probe(m_seg, w)
            g = (0.0 if zw is None else zw[7]) - target
            if zw is not None and abs(g) <= 1e-14 * target:
                break
            if g < 0.0:
                lo, glo = w, g
                if side == -1:
                    ghi *= 0.5
                side = -1
            else:
                hi, ghi = w, g
                if side == 1:
                    glo *= 0.5
                side = 1
        else:
            raise AssertionError("Illinois landing did not converge")
        aux = orc.gtn_eval(zw, m_seg, pcw)[2]
        sig, f, chi = zw[:6].copy(), zw[8], aux["S"] + aux["p"]
        alpha, consumed, dalpha = ceiling, consumed + w, dalpha + target
        landings.append(consumed)
        seg += 1
    raise AssertionError("too many pieces")


def test_two_landing_split_matches_independent_numpy_chain():
    mat = orc.base_material()
    hist = orc.make_hist(alpha=0.2555, isnuc=1)
    knots, slopes = (0.2565, 0.2575), (0.5, -0.8, 0.6)
    sig_np, alpha_np, f_np, da_np, landings = numpy_knot_chain(mat, hist, DEPS, 1.0, knots, slopes)
    assert len(landings) == 2
    res = run(mat, hist, DEPS, 1.0, knots=(knots, slopes), tol=TOL_TIGHT)
    assert res["status"] == STATUS_PLASTIC and res["knot_landings"] == 2
    assert res["knot_skips"] == 0
    e_sig = np.abs(res["sigma"] - sig_np).max() / np.abs(sig_np).max()
    e_da = abs(res["dalpha"] - da_np) / da_np
    e_w = abs((1.0 - res["last.fraction"]) - landings[-1])
    _report("two landings: sigma rel", e_sig)
    _report("two landings: Delta_alpha rel", e_da)
    _report("two landings: last landing fraction abs", e_w)
    _report("two landings: knot_probes", res["knot_probes"])
    assert e_sig <= 1e-9 and e_da <= 1e-9 and e_w <= 1e-9
    assert abs(res["f"] - f_np) <= 1e-12 and res["alpha"] == pytest.approx(alpha_np, rel=1e-12)
    assert res["alpha"] > knots[1]


def test_first_yield_jump_skip_is_detected_and_reported():
    """A gate above the plastic branch (test-only ``gate_factor``) makes ``Delta_alpha(w)`` jump.

    The knot closer than the jump has no landing fraction: the device detects
    the no-root bracket, commits no landing, reports ``knot_skips = 1`` and
    integrates the whole step on the post-jump segment (the § 8 accepted
    deviation); the reference is the oracle return on that segment.
    """
    mat = orc.base_material(m=0.0)
    hist = orc.make_hist(alpha=0.258, isnuc=1)
    knots, slopes = (0.258 + 2.0e-5, 1.0e30), (0.5, -0.8, 0.0)
    res = run(mat, hist, DEPS, 1.0, knots=(knots, slopes), gate_factor=1.05, tol=TOL_TIGHT)
    assert res["status"] == STATUS_PLASTIC and res["converged"] == 1
    assert res["knot_skips"] == 1 and res["knot_landings"] == 0
    assert res["knot_probes"] >= 3
    m1 = dict(mat, crit=_segment_crit(knots, slopes, 1))
    chi = orc.committed_old_strength(hist["alpha"], hist["alphadot"], mat)
    pc = orc._piece(m1, hist["sig"], hist["alpha"], hist["f"], chi, 1, DEPS, 1.0)
    z, _jac, _it, ok = orc.newton(m1, pc)
    assert ok
    e = np.abs(res["sigma"] - z[:6]).max() / np.abs(z[:6]).max()
    _report("first-yield skip: sigma rel vs segment-1 oracle return", e)
    assert e <= 1e-9 and res["dalpha"] == pytest.approx(z[7], rel=1e-9)
    # The jump really exceeds the knot target (no root exists): the smallest
    # plastic increment the gate allows is above K - alpha_n.
    assert res["dalpha"] > knots[0] - hist["alpha"]


# ===========================================================================
# 3. Physical failure localization (§ 10.5) incl. deviation F
# ===========================================================================
FAIL_HIST = {"f": 0.19, "isnuc": 0, "chi_max": 500.0, "alphadot": 2e-3}


@pytest.mark.parametrize("scale", [1.0, 2.0], ids=["converged_full_step", "deviation_F"])
def test_physical_failure_localization_matches_oracle(scale):
    mat = orc.base_material(**orc.FAIL_MAT_OVER)
    hist = orc.make_hist(**FAIL_HIST)
    hist["W"] = 7.0
    deps, dt = scale * orc.FAIL_DEPS, scale * 1.0
    new, out = orc.step_with_failure(mat, hist, deps, dt, probe_max_iter=60)
    res = run(mat, hist, deps, dt)
    assert out["status"] == "physical_failure"
    assert res["status"] == STATUS_PHYSICAL_FAILURE and res["converged"] == 1
    assert res["material_failed"] == 1 and res["tangent_ok"] == 0
    assert res["full_converged"] == (0 if scale == 2.0 else 1) == (0 if out["full_failed"] else 1)
    info = out["info"]
    assert res["beta"] == out["beta"]  # same deterministic midpoints and decisions
    assert res["localization_bisections"] == info["bisections"]
    assert res["localization_probes"] == len(info["log"])
    lo, hi = info["cell"]
    assert lo <= res["beta"] <= hi < 1.0 + 1e-15
    fsf = orc.fstar_fail_of(mat)
    tol_f = info["tol_f"]
    assert abs(res["fstar"] - fsf) <= tol_f
    assert res["fstar"] == pytest.approx(orc.fstar_of(res["f"], mat)[0], rel=1e-15)
    sig_ref = np.abs(new["sig"]).max()
    e = {
        "sigma": np.abs(res["sigma"] - new["sig"]).max() / sig_ref,
        "f": abs(res["f"] - new["f"]),
        "alpha": abs(res["alpha"] - new["alpha"]) / new["alpha"],
        "W": abs(res["W"] - new["W"]) / new["W"],
        "alphadot": abs(res["alphadot"] - new["alphadot"]) / new["alphadot"],
    }
    tag = "failure " + ("(i)" if scale == 1.0 else "(ii) deviation F")
    for name, value in e.items():
        _report(f"{tag}: {name}", value)
        assert value <= 1e-9, (name, value)
    # Commit clause: frozen detector history, unchanged T, finite boundary stress.
    assert res["chi_max"] == hist["chi_max"] and res["isnuc"] == hist["isnuc"]
    assert res["T"] == hist["T"] and np.abs(res["sigma"]).max() > 1.0
    assert res["alphadot"] == pytest.approx(res["dalpha"] / (res["beta"] * dt), rel=1e-14)


def test_undeclared_failure_threshold_and_entry_check():
    mat = orc.base_material(**orc.FAIL_MAT_OVER)
    fsf = orc.fstar_fail_of(mat)
    hist = orc.make_hist(f=0.19, isnuc=0)
    deps = 0.4 * orc.FAIL_DEPS
    new, _out = orc.step_with_failure(mat, hist, deps, 0.4, probe_max_iter=60)
    res = run(mat, hist, deps, 0.4)
    fs_end = orc.fstar_of(res["f"], mat)[0]
    assert res["status"] == STATUS_PLASTIC and res["material_failed"] == 0
    assert 0.9 * fsf <= fs_end < fsf
    assert abs(res["f"] - new["f"]) <= 1e-9
    # Undeclared 0.9 fstar_fail threshold (mutation) fires early: detected by the flag.
    new_m, out_m = orc.step_with_failure(mat, hist, deps, 0.4, threshold=0.9 * fsf)
    assert out_m["material_failed"] == 1 and res["material_failed"] == 0
    assert fs_end - orc.fstar_of(new_m["f"], mat)[0] > 0.01 * fsf
    # Entry check (§ 10.5): an unfailed state at/above fstar_fail is inadmissible input.
    f_at = mat["fc"] + (fsf - mat["fc"]) / orc.xk_of(mat)
    bad = orc.make_hist(f=f_at + 1e-6)
    res_bad = run(mat, bad, orc.FAIL_DEPS, 1.0)
    assert res_bad["status"] == STATUS_INADMISSIBLE_INPUT and res_bad["converged"] == 0
    assert res_bad["f"] == bad["f"] and np.array_equal(res_bad["sigma"], bad["sig"])
    # Already failed state (§ 10.4): no return, committed state, converged.
    failed = dict(bad, material_failed=1, W=3.0)
    res_f = run(mat, failed, orc.FAIL_DEPS, 1.0)
    assert res_f["status"] == STATUS_ALREADY_FAILED and res_f["converged"] == 1
    assert res_f["material_failed"] == 1 and res_f["tangent_ok"] == 0
    for key in ("alpha", "f", "alphadot", "W", "chi_max"):
        assert res_f[key] == failed[key]
    assert res_f["newton_evaluations"] == 0


# ===========================================================================
# 4. Strong-rate globalization card (converges here; strict xfail in the oracle)
# ===========================================================================
def _strong_card(overstress=1.1):
    mat = orc.base_material(m=0.05, fNe=0.0, fNs=0.0, kw=0.0)
    hist = orc.make_hist(alpha=0.1, f=0.02)
    s_zero = orc.static_yield(hist["alpha"], mat)
    q_dir = orc.criterion(orc.C_RAW @ DEPS, hist["alpha"], orc.CRIT_HILL)[0]
    return mat, hist, DEPS * overstress * s_zero / q_dir


def _numpy_floor_seed_root(mat, piece, tol):
    """Independent NumPy root: oracle residual/Jacobian, Newton from Delta_alpha = floor dt
    (zero for the default floor)."""
    z = np.r_[piece["sig_trial"], 0.0, mat["floor"] * piece["dt"], piece["f0"]]
    for _ in range(60):
        res, jac, _ = orc.gtn_eval(z, mat, piece)
        if orc.scaled_residual(res, z, piece).max() <= tol:
            return z
        z = z + np.linalg.solve(jac, -res)
    raise AssertionError("NumPy floor-seed Newton did not converge")


def test_strong_rate_card_converges_from_the_zero_seed():
    """The rate factor (1 + x)^m has a finite slope at zero rate, so the strong-rate card
    converges from Delta_alpha = 0, in the reference globalization and in production."""
    mat, hist, deps = _strong_card()
    _, ref = orc.integrate_step(mat, hist, deps, 1.0)
    assert ref["converged"] == 1
    for tol in (None, TOL_TIGHT):
        kw = {} if tol is None else {"tol": tol}
        res = run(mat, hist, deps, 1.0, **kw)
        assert res["status"] == STATUS_PLASTIC and res["converged"] == 1
        assert res["last.attempt"] == 0  # accepted on the first seed
        _report(f"strong-rate card: Newton iterations (tol={tol})", res["iterations"])
        _report(f"strong-rate card: total evaluations (tol={tol})", res["newton_evaluations"])
        assert res["iterations"] <= 12
        z = res["last.z"]
        assert z[6] > 0.0 and z[7] > mat["floor"] * 1.0  # rate above the floor
        piece = piece_of(mat, hist, deps, 1.0)
        r_or = orc.scaled_residual(orc.gtn_eval(z, mat, piece)[0], z, piece)
        assert r_or.max() <= (TOL_TIGHT if tol else 1e-10) * 10
        _report(f"strong-rate card: oracle scaled residual (tol={tol})", r_or.max())
    z_np = _numpy_floor_seed_root(mat, piece, TOL_TIGHT)
    e = np.abs(z - z_np) / np.maximum(np.abs(z_np), 1e-300)
    e[:6] = np.abs(z[:6] - z_np[:6]) / np.abs(z_np[:6]).max()
    _report("strong-rate card: z rel vs NumPy root", e.max())
    assert e.max() <= 1e-9


# ===========================================================================
# 5. KKT and the elastic gate over a batch of random directions
# ===========================================================================
def test_kkt_over_random_directions_against_oracle():
    mat = orc.base_material()
    rng = np.random.default_rng(20261007)
    hists, rows = [], []
    for k in range(24):
        direction = rng.normal(size=6)
        direction /= np.abs(direction).max()
        hists.append(orc.make_hist(isnuc=k % 2, f=0.01 + 0.005 * (k % 4)))
        rows.append(direction * 10.0 ** rng.uniform(-3.7, -2.2))
    results = run_batch(mat, hists, rows, 1.0, tol=TOL_TIGHT)
    n_plastic = n_elastic = n_compared = 0
    for hist, deps, res in zip(hists, rows, results):
        assert res["converged"] == 1
        if res["status"] == STATUS_ELASTIC:
            n_elastic += 1
            assert res["phi_trial"] <= 1e-10 and res["lam"] == 0.0
            # elastic commit inside the zero-rate surface
            q = orc.criterion(res["sigma"], hist["alpha"], mat["crit"])[0]
            phi = orc.phi_partials(
                q, float(orc.M_VEC @ res["sigma"]), res["S_trial"], hist["f"], mat
            )["Phi"]
            assert phi <= 1e-10
        else:
            n_plastic += 1
            assert res["status"] == STATUS_PLASTIC
            assert res["lam"] > 0.0 and res["dalpha"] > 0.0
            assert abs(res["last.Phi"]) <= TOL_TIGHT and res["phi_trial"] > 1e-10
        new, out = orc.integrate_step(mat, hist, deps, 1.0)
        if out["converged"] == 1:
            n_compared += 1
            assert_matches_oracle(res, new, "random-direction batch")
    _report("random-direction batch: plastic / elastic / compared of 24", n_compared)
    assert n_plastic >= 8 and n_elastic >= 3 and n_compared == len(hists) == 24


def test_reference_rate_gate_mutation_is_red():
    """The gate uses the zero-rate strength ``R H(0) Q``. With a rate floor at ``edot0``,
    ``H(0) = 2^m > 1``, so a trial between the reference-rate surface ``R Q`` and the zero-rate
    surface is elastic; the mutated gate ``R Q`` would yield it."""
    floor = orc.base_material()["edot0"]
    mat = orc.base_material(m=0.05, floor=floor, fNe=0.0, fNs=0.0, kw=0.0)
    hist = orc.make_hist(alpha=0.1, f=0.02)
    s_zero = orc.static_yield(hist["alpha"], mat)
    s_ref = orc.static_yield(hist["alpha"], mat, reference_rate=True)
    assert s_zero > 1.03 * s_ref
    sig_dir = orc.C_RAW @ DEPS

    def phi(scale, strength):
        sig = hist["sig"] + scale * sig_dir
        q = orc.criterion(sig, hist["alpha"], orc.CRIT_HILL)[0]
        return orc.phi_partials(q, float(orc.M_VEC @ sig), strength, hist["f"], mat)["Phi"]

    lo, hi = 0.0, 1.0
    while phi(hi, s_ref) < 0.0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if phi(mid, s_ref) < 0.0 else (lo, mid)
    # Phi is a function of sigma / S along this direction, so 1.5 % above the reference-rate
    # surface is inside the zero-rate one (3.5 % above it).
    deps = DEPS * 1.015 * hi
    assert phi(1.015 * hi, s_ref) > 0.0 > phi(1.015 * hi, s_zero)
    new, out = orc.integrate_step(mat, hist, deps, 1.0)
    assert out["status"] == "elastic"
    res = run(mat, hist, deps, 1.0, floor=floor, tol=TOL_TIGHT)
    assert res["status"] == STATUS_ELASTIC
    np.testing.assert_allclose(res["sigma"], new["sig"], rtol=1e-14)
    _new_m, out_m = orc.integrate_step(mat, hist, deps, 1.0, mut=frozenset({"reference_rate_gate"}))
    assert out_m["status"] != "elastic"  # the mutated gate yields inside the zero-rate surface


# ===========================================================================
# 6. Atomic numerical failure, porosity band, degenerate limit
# ===========================================================================
def test_numerical_failure_returns_exact_old_state():
    mat = orc.base_material()
    hist = orc.make_hist(isnuc=1, chi_max=123.0, alphadot=7e-4)
    hist["W"] = 4.5
    hist["sig"] = np.array([10.0, -5.0, 3.0, 2.0, -1.0, 0.5])
    res = run(mat, hist, DEPS, 1.0, max_iter=1)
    assert res["status"] == STATUS_NUMERICAL_FAILURE and res["converged"] == 0
    assert np.array_equal(res["sigma"], hist["sig"])
    for key in STATE_FIELDS:
        assert res[key] == hist[key], key
    assert res["lam"] == 0.0 and res["dalpha"] == 0.0 and res["tangent_ok"] == 0
    assert not np.any(res["last.J"]) and not np.any(res["last.lu"])
    # Last-iterate commit (mutation): its residual is > 1e3 tol_R and it moves sigma.
    _, out_m = orc.integrate_step(
        mat, hist, DEPS, 1.0, max_iter=1, mut=frozenset({"last_iterate_commit"})
    )
    r = orc.gtn_eval(out_m["z"], mat, out_m["piece"])[0]
    assert orc.scaled_residual(r, out_m["z"], out_m["piece"]).max() > 1e3 * orc.TOL_R
    assert np.abs(out_m["z"][:6] - hist["sig"]).max() > 1.0


def test_porosity_band_projection_is_reported_and_zero_porosity_limit():
    mat = orc.base_material(fNe=0.0, fNs=0.0, kw=0.0)
    hist = orc.make_hist(f=0.0)
    scales = np.linspace(0.8, 1.6, 41)
    results = run_batch(mat, [hist] * len(scales), [s * DEPS for s in scales], 1.0)
    band = orc.porosity_band(0.0)
    projected = 0
    for res in results:
        assert res["status"] == STATUS_PLASTIC
        z8 = res["last.z"][8]
        assert abs(z8) <= band and res["f"] >= 0.0
        if z8 < 0.0:
            projected += 1
            assert res["porosity_projected"] == 1 and res["f"] == 0.0
        else:
            assert res["porosity_projected"] == 0 and res["f"] == z8
        da = res["dalpha"]
        assert res["W"] == pytest.approx((1.0 - res["f"]) * res["last.S"] * da, rel=1e-14)
        # § 11: f = 0, no nucleation -> lambda = S Delta_alpha / 2 (q = S).
        assert res["lam"] == pytest.approx(res["last.S"] * da / 2.0, rel=1e-9)
    assert projected >= 1  # a real in-band negative root was exercised
    _report("band projection: projected points of 41", projected)
    # Silent clamp (mutation) reports no projection: structural detection.
    k = next(i for i, r in enumerate(results) if r["last.z"][8] < 0.0)
    _, out_c = orc.integrate_step(
        mat, hist, scales[k] * DEPS, 1.0, mut=frozenset({"silent_porosity_clamp"})
    )
    assert out_c["porosity_projected"] == 0 and results[k]["porosity_projected"] == 1
    assert orc.commit_porosity(-5.0e-11, 0.0)[2] is False  # outside the band: failure
    # Ordinary associative return (independent 7-unknown NumPy solve).
    x = orc.ordinary_associative_return(mat, hist, DEPS, 1.0)
    res1 = run(mat, hist, DEPS, 1.0, tol=TOL_TIGHT)
    e = np.abs(res1["sigma"] - x[:6]).max() / np.abs(x[:6]).max()
    _report("f = 0 limit vs ordinary associative return: sigma rel", e)
    assert e <= 1e-9 and res1["dalpha"] == pytest.approx(x[6], rel=1e-9)


def test_channel_limits_and_frozen_gaussian_floor():
    """§ 11 ``q2 = 0, k_w = 0``: no growth, ``f = f_0`` exactly; § 5.4 ``-350`` exponent floor."""
    hist = orc.make_hist(isnuc=1)
    mat0 = orc.base_material(q2=0.0, fNe=0.0, fNs=0.0, kw=0.0)
    res0 = run(mat0, hist, DEPS, 1.0)
    assert res0["status"] == STATUS_PLASTIC and res0["f"] == hist["f"]
    # tau = delta^T N is contracted, not substituted by Phi_p = 0: delta^T n = 0
    # holds to round-off only, so tau and the growth term are O(eps), not 0.
    assert abs(res0["last.tau"]) <= 1e-15 and abs(res0["last.growth"]) <= 1e-15
    # Strain-nucleation mean far from alpha: the exponent is clamped at -350,
    # so A = f_N / (s_N sqrt(2 pi)) exp(-350) > 0 (never an underflowed 0).
    mat_far = orc.base_material(fNs=0.0, kw=0.0, epsN=50.0)
    res = run(mat_far, hist, DEPS, 1.0)
    assert res["status"] == STATUS_PLASTIC
    prefactor = mat_far["fNe"] / (mat_far["sNe"] * math.sqrt(2.0 * math.pi))
    expected = prefactor * math.exp(-350.0) * res["dalpha"]
    assert expected > 0.0 and res["last.strain"] == pytest.approx(expected, rel=1e-12)
    unclamped = mat_far["fNe"] * math.exp(-0.5 * ((0.25 - 50.0) / mat_far["sNe"]) ** 2)
    assert unclamped == 0.0  # the clamp is observable


C_ISO = orc._isotropic_pattern1() @ orc.G
TOL_PHI_EXPLICIT = 1.0e-6


def ret_vm():
    """Second return: isotropic ``C``, the VM-configured test criterion, explicit ``tol_phi``."""
    if "ret_vm" not in _OBJ:
        crit = KnottedHillSDCriterion(ti.f64)
        crit.configure(orc.CRIT_VM)
        pot = GeneralizedAnisotropicGTNPotential(crit, card(orc.base_material()), ti.f64)
        ret = GeneralizedGTNReturn(
            pot, objects()["car"], C_ISO, max_iter=60, tol_phi=TOL_PHI_EXPLICIT
        )
        _OBJ["ret_vm"] = (crit, ret)
    return _OBJ["ret_vm"]


def test_j2_isotropic_full_return_is_radial():
    """§ 11: J2 criterion and isotropic C -> the full return keeps ``s`` parallel to ``s_trial``."""
    crit, ret = ret_vm()
    c_iso = orc._isotropic_pattern1() @ orc.G
    mat = orc.base_material(C=c_iso, crit=orc.CRIT_VM)
    hist = orc.make_hist()
    crit.configure(orc.CRIT_VM)
    objects()["car"].configure(mat)
    res = ret.integrate_step_host(
        hist["sig"],
        DEPS,
        state_of(hist),
        1.0,
        yield_scale=mat["ws"],
        params=card(mat),
        tol=TOL_TIGHT,
    )
    new, _ = orc.integrate_step(mat, hist, DEPS, 1.0)
    assert res["status"] == STATUS_PLASTIC
    s_new, s_tr = orc.P_DEV @ res["sigma"], orc.P_DEV @ (c_iso @ DEPS)
    cosang = orc.contract(s_new, s_tr) / math.sqrt(
        orc.contract(s_new, s_new) * orc.contract(s_tr, s_tr)
    )
    _report("J2 isotropic: 1 - cos(s, s_trial)", abs(1.0 - cosang))
    assert cosang == pytest.approx(1.0, abs=1e-13)
    assert_matches_oracle(res, new, "J2 isotropic")


# ===========================================================================
# 7. Mutation margins (the device agreement vs the mutated answer)
# ===========================================================================
@pytest.mark.parametrize("mutation", ["lagged_S", "lagged_B", "lagged_strain_nucleation"])
def test_lagged_end_state_mutations_exceed_device_agreement(mutation):
    mat, hist, new, _out = orc.reference("coupled")
    res = run(mat, hist, DEPS, 1.0, tol=TOL_TIGHT)
    new_m, _ = orc.integrate_step(mat, hist, DEPS, 1.0, mut=frozenset({mutation}))
    sig_ref = np.abs(new["sig"]).max()
    dev = max(np.abs(res["sigma"] - new["sig"]).max() / sig_ref, abs(res["f"] - new["f"]))
    mut = max(np.abs(new_m["sig"] - new["sig"]).max() / sig_ref, abs(new_m["f"] - new["f"]))
    _report(f"mutation {mutation}: margin ratio^-1", dev / mut)
    assert mut > 1e-6 and mut > 1e3 * max(dev, 1e-16)


def test_half_shear_elastic_contraction_is_rejected():
    """Pattern-1 ``C_voigt`` used as the raw operator (half shear) is refused at construction."""
    obj = objects()
    pot = obj["ret"].potential
    with pytest.raises(ValueError, match="symmetric in the Voigt metric"):
        GeneralizedGTNReturn(pot, obj["car"], orc.C_VOIGT)
    # Numeric margin of the same mutation on the coupled reference step.
    mat, hist, new, _ = orc.reference("coupled")
    new_m, _ = orc.integrate_step(dict(mat, C=orc.C_VOIGT), hist, DEPS, 1.0)
    assert orc._rel_err(new_m["sig"], new["sig"]) > 1e-3


# ===========================================================================
# 8. Constructor contract and dtype
# ===========================================================================
def test_constructor_contract():
    obj = objects()
    ret = obj["ret"]
    pot, car = ret.potential, obj["car"]
    assert ret.tol_R == residual_tolerance(ti.f64) == 1e-10
    assert residual_tolerance(ti.f32) == 1e-5
    assert residual_tolerance(ti.f64, 1e-20) == pytest.approx(64 * np.finfo(np.float64).eps)
    assert ret.piecewise and ret.rate_floor == 0.0 and ret.failure_K == 8
    assert ret.failure_residual_tol == pytest.approx(10 * ret.tol_R)
    np.testing.assert_array_equal(ret.C_raw_host, orc.C_RAW)
    with pytest.raises(TypeError, match="GeneralizedAnisotropicGTNPotential"):
        GeneralizedGTNReturn(object(), car, orc.C_RAW)
    with pytest.raises(ValueError, match="dtype"):
        GeneralizedGTNReturn(pot, car, orc.C_RAW, ti_type=ti.f32)
    other = GeneralizedGTNParams(q1=1.5, q2=1.0, fc=0.15, ff=0.3)
    with pytest.raises(ValueError, match="own parameter card"):
        GeneralizedGTNReturn(pot, car, orc.C_RAW, params=other)

    class NoStatic:
        float_ti = ti.f64

        def eval_components(self, a, b, c, d):
            return None

    with pytest.raises(TypeError, match="static_yield"):
        GeneralizedGTNReturn(pot, NoStatic(), orc.C_RAW)
    with pytest.raises(ValueError, match="6x6"):
        GeneralizedGTNReturn(pot, car, np.eye(5))
    with pytest.raises(ValueError, match="max_iter"):
        GeneralizedGTNReturn(pot, car, orc.C_RAW, max_iter=129)
    with pytest.raises(ValueError, match="failure_partition_K"):
        GeneralizedGTNReturn(pot, car, orc.C_RAW, failure_partition_K=0)
    with pytest.raises(ValueError, match="rate_floor"):
        GeneralizedGTNReturn(pot, car, orc.C_RAW, rate_floor=-1.0)
    with pytest.raises(ValueError, match="max_iter"):
        ret.integrate_step_host(np.zeros(6), DEPS, state_of(orc.make_hist()), 1.0, max_iter=61)


def _hill48_return(dtype, carrier):
    crit = Hill48Criterion(HILL_COEFFS, dtype)
    pot = GeneralizedAnisotropicGTNPotential(crit, card(orc.base_material()), dtype)
    return GeneralizedGTNReturn(pot, carrier, orc.C_RAW, ti_type=dtype, max_iter=60)


def test_hill48_f64_matches_oracle_and_f32_step_within_1e5():
    mat = dict(orc.base_material(), crit=CRIT_HILL48)
    hist = orc.make_hist(isnuc=1)
    new, out = orc.integrate_step(mat, hist, DEPS, 1.0)
    assert out["status"] == "plastic"
    car64 = objects()["car"]
    car64.configure(mat)
    ret64 = _hill48_return(ti.f64, car64)
    assert not ret64.piecewise
    res64 = ret64.integrate_step_host(
        hist["sig"], DEPS, state_of(hist), 1.0, yield_scale=mat["ws"], tol=TOL_TIGHT
    )
    assert res64["status"] == STATUS_PLASTIC
    assert_matches_oracle(res64, new, "Hill48 f64")
    car32 = LinearRateCarrier(ti.f32)
    car32.configure(mat)
    ret32 = _hill48_return(ti.f32, car32)
    assert ret32.tol_R == pytest.approx(1e-5)
    res32 = ret32.integrate_step_host(hist["sig"], DEPS, state_of(hist), 1.0, yield_scale=mat["ws"])
    assert res32["status"] == STATUS_PLASTIC and res32["converged"] == 1
    e = {
        "sigma": np.abs(res32["sigma"] - res64["sigma"]).max() / np.abs(res64["sigma"]).max(),
        "f": abs(res32["f"] - res64["f"]) / res64["f"],
        "alpha": abs(res32["alpha"] - res64["alpha"]) / res64["alpha"],
        "W": abs(res32["W"] - res64["W"]) / res64["W"],
    }
    for name, value in e.items():
        _report(f"f32 vs f64 Hill48: {name} rel", value)
        assert value <= 1e-5, (name, value)


# ===========================================================================
# 9. Apex, Jacobian/partials/LU9, temperature, tol_Phi, palette seam,
#    production-side localization
# ===========================================================================
def _eval_kernel(ret):
    ft = ret.float_ti

    @ti.kernel
    def run_eval(
        z_in: ti.types.ndarray(dtype=ft, ndim=2),
        pd: ti.types.ndarray(dtype=ft, ndim=2),
        isn: ti.types.ndarray(dtype=ti.i32, ndim=1),
        row_in: ti.types.ndarray(dtype=ft, ndim=1),
        out_r: ti.types.ndarray(dtype=ft, ndim=2),
        out_j: ti.types.ndarray(dtype=ft, ndim=2),
        out_s: ti.types.ndarray(dtype=ft, ndim=2),
        out_a: ti.types.ndarray(dtype=ft, ndim=2),
        out_c: ti.types.ndarray(dtype=ft, ndim=2),
    ):
        for i in range(z_in.shape[0]):
            z = ti.Vector.zero(ft, 9)
            for k in ti.static(range(9)):
                z[k] = z_in[i, k]
            sig_tr = ti.Vector.zero(ft, 6)
            for k in ti.static(range(6)):
                sig_tr[k] = pd[i, k]
            row = ti.Vector.zero(ft, 14)
            for k in ti.static(range(14)):
                row[k] = row_in[k]
            ev = ret._eval_system(
                z,
                sig_tr,
                pd[i, 6],
                pd[i, 7],
                pd[i, 8],
                pd[i, 9],
                isn[i],
                ti.cast(1.0e29, ft),
                ti.cast(293.0, ft),
                pd[i, 10],
                ti.cast(0.0, ft),
                row,
            )
            for k in ti.static(range(9)):
                out_r[i, k] = ev.R[k]
                out_s[i, k] = ev.dR_dS[k]
                out_a[i, k] = ev.dR_dalpha0[k]
                for j in ti.static(range(9)):
                    out_j[i, 9 * k + j] = ev.J[k, j]
            out_c[i, 0] = ev.dR_dchi0
            out_c[i, 1] = ev.S
            out_c[i, 2] = ev.S_r
            out_c[i, 3] = ev.D
            out_c[i, 4] = ti.cast(ev.apex, ft)
            out_c[i, 5] = ti.cast(ev.shear_cut, ft)

    return run_eval


def dev_eval(mat, pieces, zs, ys=None, crit=None, apex_nan=0.0, ret=None, crit_obj=None):
    """Device ``_eval_system`` at the given points (one row per (piece, z))."""
    obj = objects()
    ret = obj["ret"] if ret is None else ret
    crit_obj = obj["crit"] if crit_obj is None else crit_obj
    crit_obj.configure(mat["crit"] if crit is None else crit, apex_nan=apex_nan)
    obj["car"].configure(mat)
    key = ("eval", id(ret))
    if key not in _OBJ:
        _OBJ[key] = _eval_kernel(ret)
    n = len(zs)
    pd = np.zeros((n, 11))
    isn = np.zeros(n, dtype=np.int32)
    for k, (pc, _z) in enumerate(zip(pieces, zs)):
        pd[k, :6] = pc["sig_trial"]
        pd[k, 6:10] = (pc["alpha0"], pc["f0"], pc["chi0"], pc["dt"])
        pd[k, 10] = mat["ws"] if ys is None else ys[k]
        isn[k] = pc["isnuc"]
    out = [np.zeros((n, 9)), np.zeros((n, 81)), np.zeros((n, 9)), np.zeros((n, 9))]
    out_c = np.zeros((n, 6))
    row = np.asarray(card(mat).row(), dtype=float)
    _OBJ[key](np.asarray(zs, dtype=float), pd, isn, row, *out, out_c)
    return out[0], out[1].reshape(n, 9, 9), out[2], out[3], out_c


def _offroot_states():
    """Off-root (5 % perturbed) states: both fstar branches, D > 0 and D < 0, shear on/off."""
    sets = []
    for case, seed in (("coupled", 7), ("coupled_post_fc", 11), ("growth", 13)):
        mat, piece, states = orc._perturbed_states(case, count=2, seed=seed)
        sets.append((case, mat, piece, states))
    mat_u, start, deps = orc._unloading_case()
    _, out_u = orc.integrate_step(mat_u, start, deps, 1.0)
    pc_u = out_u["piece"]
    sets.append(("unloading D<0", mat_u, pc_u, [out_u["z"] * (1.0 + 1e-3 * np.arange(1, 10))]))
    return sets


ROW_SCALE_CACHE: dict = {}


def test_device_jacobian_and_piece_partials_against_sympy_and_finite_differences():
    """H2: every block of the device J and dR/dS, dR/dalpha0, dR/dchi0 at off-root states."""
    seen = {"D>0": 0, "D<0": 0, "post_fc": 0, "pre_fc": 0, "shear": 0, "no_shear": 0}
    for case, mat, piece, states in _offroot_states():
        zs = np.array(states)
        n = len(zs)
        R, J, dRS, dRa0, cc = dev_eval(mat, [piece] * n, zs)
        for k, z in enumerate(zs):
            seen["D>0" if cc[k, 3] > 0 else "D<0"] += 1
            assert abs(cc[k, 3]) > 10.0  # away from the D = 0 kink
            seen["post_fc" if z[8] > mat["fc"] else "pre_fc"] += 1
            seen["shear" if mat["kw"] > 0 else "no_shear"] += 1
            # (1) against the oracle's SymPy residual/Jacobian (N = symbolic gradient of Phi)
            r_sym, j_sym = orc.sym_eval(z, mat, piece)
            scale_r = np.array([*([piece["sig_ref"]] * 6), 1.0, piece["sig_ref"] * 1e-3, 1.0])
            e_r = np.max(np.abs(R[k] - r_sym) / scale_r)
            row_scale = np.max(np.abs(j_sym), axis=1, keepdims=True)
            e_j = np.max(np.abs(J[k] - j_sym) / row_scale)
            _report(f"J vs SymPy ({case}): row-scaled", e_j)
            _report(f"R vs SymPy ({case}): scaled", e_r)
            assert e_r <= 1e-10 and e_j <= 1e-10, (case, e_r, e_j)
            # (2) against central differences of the DEVICE residual, every column
            steps = orc._z_steps(z)
            zp = np.array([z + h * e for h, e in zip(steps, np.eye(9))])
            zm = np.array([z - h * e for h, e in zip(steps, np.eye(9))])
            Rp = dev_eval(mat, [piece] * 9, zp)[0]
            Rm = dev_eval(mat, [piece] * 9, zm)[0]
            j_fd = ((Rp - Rm) / (2.0 * steps[:, None])).T
            fd_scale = np.max(np.abs(j_fd), axis=1, keepdims=True)
            e_fd = np.abs(J[k] - j_fd) / fd_scale
            _report(f"J vs device FD ({case}): row-scaled", e_fd.max())
            assert e_fd.max() <= 1e-6, (case, np.unravel_index(e_fd.argmax(), e_fd.shape))
            # (3) § 6.3 partials: FD of the device residual in the piece data
            s_val, s_r = cc[k, 1], cc[k, 2]
            checks = {
                "alpha0": (dRa0[k], 1e-6),
                "dt": (dRS[k] * (-s_r * z[7] / piece["dt"] ** 2), 1e-6),
                # R is affine in chi0 while D keeps its sign (|D| >= 132 MPa here),
                # so a 1 MPa step has no truncation error and less round-off.
                "chi0": (np.r_[np.zeros(8), cc[k, 0]], 1.0),
                "f0": (np.r_[np.zeros(8), -1.0], 1e-6),
            }
            for key, (analytic, h) in checks.items():
                pp = dict(piece, **{key: piece[key] + h})
                pm = dict(piece, **{key: piece[key] - h})
                num = (dev_eval(mat, [pp], [z])[0][0] - dev_eval(mat, [pm], [z])[0][0]) / (2 * h)
                err = np.max(np.abs(analytic - num) / scale_r) / max(
                    np.max(np.abs(num) / scale_r), 1e-30
                )
                _report(f"dR/d{key} vs device FD", err)
                assert err <= 1e-6, (case, key, err)
            # dR/dS directly: S is linear in the yield scale w_s, so dR/dw_s = dR/dS S/w_s
            hw = 1e-6 * mat["ws"]
            rp = dev_eval(mat, [piece], [z], ys=[mat["ws"] + hw])[0][0]
            rm = dev_eval(mat, [piece], [z], ys=[mat["ws"] - hw])[0][0]
            num = (rp - rm) / (2 * hw)
            analytic = dRS[k] * s_val / mat["ws"]
            err = np.max(np.abs(analytic - num) / scale_r) / np.max(np.abs(num) / scale_r)
            _report("dR/dS vs device FD (via w_s)", err)
            assert err <= 1e-6, (case, err)
            # (4) transcription consistency with the oracle's tabulated partials
            _, _, aux = orc.gtn_eval(z, mat, piece)
            e_s = np.max(np.abs(dRS[k] - aux["dR_dS"]) / scale_r) / np.max(
                np.abs(aux["dR_dS"]) / scale_r
            )
            e_a = np.max(np.abs(dRa0[k] - aux["dR_dalpha0"]) / scale_r) / np.max(
                np.abs(aux["dR_dalpha0"]) / scale_r
            )
            e_c = abs(cc[k, 0] - aux["dR_dchi0"]) / max(abs(aux["dR_dchi0"]), 1e-30)
            for name, e in (("dR_dS", e_s), ("dR_dalpha0", e_a), ("dR_dchi0", e_c)):
                _report(f"{name} vs oracle tabulation", e)
                assert e <= 1e-10, (case, name, e)
    assert all(v > 0 for v in seen.values()), seen


def _lu_kernel():
    @ti.kernel
    def run_lu(
        a: ti.types.ndarray(dtype=ti.f64, ndim=2),
        b: ti.types.ndarray(dtype=ti.f64, ndim=2),
        x: ti.types.ndarray(dtype=ti.f64, ndim=2),
        ok: ti.types.ndarray(dtype=ti.i32, ndim=1),
        piv: ti.types.ndarray(dtype=ti.f64, ndim=1),
        fin: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        for i in range(a.shape[0]):
            J = ti.Matrix.zero(ti.f64, 9, 9)
            rhs = ti.Vector.zero(ti.f64, 9)
            for r in ti.static(range(9)):
                rhs[r] = b[i, r]
                for c in ti.static(range(9)):
                    J[r, c] = a[i, 9 * r + c]
            lu, perm, rs, cs, success, min_pivot = lu9_factor(
                J, ti.cast(16.0 * 2.220446049250313e-16, ti.f64)
            )
            ok[i] = success
            piv[i] = min_pivot
            finite = 1
            for r in ti.static(range(9)):
                finite = finite & ti.cast(rs[r] == rs[r] and cs[r] == cs[r], ti.i32)
                for c in ti.static(range(9)):
                    finite = finite & ti.cast(
                        lu[r, c] == lu[r, c] and ti.abs(lu[r, c]) < 1e300, ti.i32
                    )
            fin[i] = finite
            if success == 1:
                sol = lu9_solve(lu, perm, rs, cs, rhs)
                for r in ti.static(range(9)):
                    x[i, r] = sol[r]

    return run_lu


def test_lu9_against_numpy_with_row_exchanges_and_singular_report():
    """H2: lu9_factor/lu9_solve vs numpy.linalg.solve; pivoting; singular -> lu_ok = 0, no NaN."""
    if "lu" not in _OBJ:
        _OBJ["lu"] = _lu_kernel()
    rng = np.random.default_rng(99)
    mats = []
    a = rng.normal(size=(9, 9))
    a[0, 0] = 0.0  # first pivot zero: a row exchange is mandatory
    mats.append(("zero first pivot", a))
    perm = rng.permutation(9)
    mats.append(("permuted diagonal-dominant", (np.eye(9) * 10 + rng.normal(size=(9, 9)))[perm]))
    mats.append(
        ("antidiagonal", np.fliplr(np.diag(rng.uniform(1, 2, 9))) + 1e-3 * rng.normal(size=(9, 9)))
    )
    mat, piece, states = orc._perturbed_states("coupled", count=1, seed=3)
    _, j_dev, _, _, _ = dev_eval(mat, [piece], states)
    mats.append(("device GTN J (mixed units)", j_dev[0]))
    sing = rng.normal(size=(9, 9))
    sing[5] = sing[2]  # duplicate row
    mats.append(("singular (duplicate row)", sing))
    zero_col = rng.normal(size=(9, 9))
    zero_col[:, 0] = 0.0
    mats.append(("singular (zero column)", zero_col))
    n = len(mats)
    A = np.array([m.reshape(81) for _, m in mats])
    B = rng.normal(size=(n, 9))
    X = np.zeros((n, 9))
    ok = np.zeros(n, dtype=np.int32)
    piv = np.zeros(n)
    fin = np.zeros(n, dtype=np.int32)
    _OBJ["lu"](A, B, X, ok, piv, fin)
    for k, (name, m) in enumerate(mats):
        assert fin[k] == 1 and np.isfinite(piv[k]), name
        if name.startswith("singular"):
            assert ok[k] == 0 and piv[k] <= 16 * np.finfo(float).eps, (name, piv[k])
        else:
            assert ok[k] == 1, name
            ref = np.linalg.solve(m, B[k])
            e = np.max(np.abs(X[k] - ref)) / np.max(np.abs(ref)) / np.linalg.cond(m)
            _report(f"LU9 vs numpy ({name}): err / cond", e)
            assert e <= 1e-14, (name, e)
            res = np.max(np.abs(m @ X[k] - B[k])) / (np.max(np.abs(m)) * np.max(np.abs(X[k])))
            _report(f"LU9 relative residual ({name})", res)
            assert res <= 1e-14, (name, res)


def test_hydrostatic_porous_return_at_apex_with_nan_prone_criterion():
    """H1: q = 0 apex; the criterion returns q_alpha = n_alpha = 0/0 there (NaN-prone)."""
    crit, ret = ret_vm()
    e = 1.5e-3
    deps = np.array([e, e, e, 0.0, 0.0, 0.0])
    mat = orc.base_material(C=C_ISO, crit=orc.CRIT_VM, fNe=0.0, fNs=0.0, kw=1.5)
    hist = orc.make_hist(f=0.05, isnuc=0)
    crit.configure(orc.CRIT_VM, apex_nan=1e-6)
    objects()["car"].configure(mat)
    # Negative control: the criterion really returns q_alpha = NaN there, so an
    # unguarded Phi_q * q_alpha (Phi_q = 2 q / S^2 = 0) would be 0 * NaN = NaN.
    if "crit_probe" not in _OBJ:

        @ti.kernel
        def crit_probe(
            sig_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
            out: ti.types.ndarray(dtype=ti.f64, ndim=1),
        ):
            sig = ti.Vector.zero(ti.f64, 6)
            for k in ti.static(range(6)):
                sig[k] = sig_in[k]
            q, _n, _hn, q_a, _na = crit.value_grad_hess(sig, ti.cast(0.25, ti.f64), 0.0)
            out[0] = q
            out[1] = q_a

        _OBJ["crit_probe"] = crit_probe
    probe = np.zeros(2)
    _OBJ["crit_probe"](np.ascontiguousarray(C_ISO @ deps), probe)
    assert probe[0] == 0.0 and np.isnan(probe[1]) and np.isnan(0.0 * probe[1])
    z0 = np.r_[C_ISO @ deps, 0.0, 1e-4, hist["f"]]
    piece = piece_of(mat, hist, deps, 1.0)
    R, J, _, _, cc = dev_eval(mat, [piece], [z0], ret=ret, crit_obj=crit, apex_nan=1e-6)
    assert cc[0, 4] == 1.0 and np.all(np.isfinite(J)) and np.all(np.isfinite(R))
    res = ret.integrate_step_host(
        hist["sig"], deps, state_of(hist), 1.0, yield_scale=mat["ws"], params=card(mat)
    )
    crit.configure(orc.CRIT_VM)
    assert res["status"] == STATUS_PLASTIC and res["converged"] == 1
    assert res["apex"] == 1 and res["shear_cut"] == 1 and res["last.lu_ok"] == 1
    assert np.all(np.isfinite(res["last.J"])) and np.all(np.isfinite(res["last.lu"]))
    sig = res["sigma"]
    p = float(orc.M_VEC @ sig)
    assert np.abs(sig - p * orc.DELTA).max() <= 1e-12 * abs(p)  # stays hydrostatic
    # Independent scalar hydrostatic GTN equations at the device root.
    lam, da, f = res["last.z"][6], res["last.z"][7], res["last.z"][8]
    s_val = orc.strength(hist["alpha"] + da, da / 1.0, mat)[0]
    ph = orc.phi_partials(0.0, p, s_val, f, mat)
    k_bulk = float(orc.DELTA @ C_ISO @ orc.DELTA) / 9.0
    p_tr = float(orc.M_VEC @ (C_ISO @ deps))
    eqs = np.array(
        [
            (p - p_tr + lam * k_bulk * ph["p"]) / p_tr,
            ph["Phi"],
            ((1 - f) * s_val * da - lam * ph["p"] * p) / (s_val * da),
            f - hist["f"] - (1 - f) * lam * ph["p"],
        ]
    )
    _report("apex hydrostatic: independent scalar residuals", np.abs(eqs).max())
    assert np.abs(eqs).max() <= 1e-9 and lam > 0 and da > 0 and f > hist["f"]


def test_carrier_is_evaluated_at_state_temperature():
    """M1: Q(T) = 1 + c (T - 293) != 1 at T = 350; equivalent to scaling w_s by Q(350)."""
    mat, hist, _new, _ = orc.reference("coupled")
    c = -1.0e-3
    hot = dict(hist, T=350.0)
    res = run(mat, hot, DEPS, 1.0, thermal=c, tol=TOL_TIGHT)
    q_t = 1.0 + c * (350.0 - 293.0)
    new_q, _ = orc.integrate_step(dict(mat, ws=mat["ws"] * q_t), hot, DEPS, 1.0)
    assert res["status"] == STATUS_PLASTIC and res["T"] == 350.0
    e = np.abs(res["sigma"] - new_q["sig"]).max() / np.abs(new_q["sig"]).max()
    _report("temperature Q(T): sigma rel vs oracle with w_s Q(T)", e)
    assert e <= 1e-9 and abs(res["dalpha"] - (new_q["alpha"] - hist["alpha"])) <= 1e-12
    cold = run(mat, hist, DEPS, 1.0, thermal=c, tol=TOL_TIGHT)  # T = 293: Q = 1
    assert np.abs(cold["sigma"] - res["sigma"]).max() / np.abs(cold["sigma"]).max() > 1e-3


def _scale_for_phi_trial(mat, c_raw, hist, target):
    """Host bisection on s so that Phi_trial(s DEPS) = target (oracle formulas)."""
    s_trial = orc.static_yield(hist["alpha"], mat)

    def phi(s):
        sig = hist["sig"] + c_raw @ (s * DEPS)
        q = orc.criterion(sig, hist["alpha"], mat["crit"])[0]
        return orc.phi_partials(q, float(orc.M_VEC @ sig), s_trial, hist["f"], mat)["Phi"]

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if phi(mid) < target else (lo, mid)
    return hi, phi(hi)


def test_elastic_gate_follows_effective_tolerance_unless_configured():
    """M2: tol_Phi = effective tol_R by default; a configured tol_phi is a floor."""
    mat = orc.base_material()
    hist = orc.make_hist()
    s, phi_t = _scale_for_phi_trial(mat, orc.C_RAW, hist, 5e-7)
    assert 4e-7 < phi_t < 6e-7
    res = run(mat, hist, s * DEPS, 1.0)
    assert res["status"] == STATUS_PLASTIC and res["lam"] > 0.0  # gate 1e-10
    res_o = run(mat, hist, s * DEPS, 1.0, tol=1e-6)
    assert res_o["status"] == STATUS_ELASTIC and res_o["lam"] == 0.0  # gate follows 1e-6
    # Explicit tol_phi = 1e-6 on the second return: elastic at the default tol_R and
    # still elastic with a tighter override (gate = max(tol_phi, tol_eff)).
    crit, ret = ret_vm()
    mat_v = orc.base_material(C=C_ISO, crit=orc.CRIT_VM)
    s_v, phi_v = _scale_for_phi_trial(mat_v, C_ISO, hist, 5e-7)
    crit.configure(orc.CRIT_VM)
    objects()["car"].configure(mat_v)
    for tol in (None, 1e-12):
        kw = {} if tol is None else {"tol": tol}
        r = ret.integrate_step_host(
            hist["sig"], s_v * DEPS, state_of(hist), 1.0, yield_scale=mat_v["ws"], **kw
        )
        assert r["status"] == STATUS_ELASTIC and r["phi_trial"] == pytest.approx(phi_v, rel=1e-9)
    obj = objects()
    with pytest.raises(ValueError, match="tol_phi must not be below tol_R"):
        GeneralizedGTNReturn(obj["ret"].potential, obj["car"], orc.C_RAW, tol_phi=1e-12)


def test_palette_seam_accepts_only_validated_card_rows():
    """M3: the host wrapper builds the device row only from GeneralizedGTNParams.row()."""
    ret = objects()["ret"]
    mat = orc.base_material()
    hist = orc.make_hist()
    for bad in (card(mat).row(), np.asarray(card(mat).row()), {"q1": 1.5}):
        with pytest.raises(TypeError, match="GeneralizedGTNParams"):
            ret.integrate_step_host(hist["sig"], DEPS, state_of(hist), 1.0, params=bad)


def _relaxed(mat):
    """Same card with fstar_fail moved to 0.66 (< 1/q1): ordinary commits only, for g(beta)."""
    return dict(mat, fstar_fail=0.66)


def _device_g(mat, hist, deps, dt, betas):
    """Production-side g(beta) from independent ordinary device steps (relaxed fstar_fail)."""
    relaxed = _relaxed(mat)
    out = []
    for b in betas:
        r = run(relaxed, hist, b * deps, b * dt)
        if r["status"] == STATUS_PHYSICAL_FAILURE:
            # fstar reached 0.66 inside this step, so g(beta) >= 0.66 - 0.6 > 0
            out.append((relaxed["fstar_fail"] - orc.fstar_fail_of(mat), r))
            continue
        assert r["status"] == STATUS_PLASTIC and r["material_failed"] == 0
        out.append((orc.fstar_of(r["f"], mat)[0] - orc.fstar_fail_of(mat), r))
    return out


def test_localization_stops_at_the_first_crossing_cell_production_side():
    """M4(a): the march stops at the first crossing cell; later cells are never probed."""
    mat = orc.base_material(**orc.FAIL_MAT_OVER)
    hist = orc.make_hist(**FAIL_HIST)
    k_cells = 8
    betas = [i / k_cells for i in range(1, k_cells + 1)]
    g = _device_g(mat, hist, orc.FAIL_DEPS, 1.0, betas)
    first = next(i for i, (gi, _) in enumerate(g) if gi >= 0.0) + 1
    later_crossing = [b for b, (gi, _) in zip(betas[first:], g[first:]) if gi >= 0.0]
    assert 1 <= first < k_cells - 2 and len(later_crossing) >= 2
    res = run(mat, hist, orc.FAIL_DEPS, 1.0)
    assert res["status"] == STATUS_PHYSICAL_FAILURE
    lo, hi = (first - 1) / k_cells, first / k_cells
    assert lo < res["beta"] <= hi
    # probes = march probes up to the first crossing + bisections: nothing beyond hi
    assert res["localization_probes"] == first + res["localization_bisections"]
    # the committed boundary equals an ordinary device step at beta_best (same equations)
    ref = run(_relaxed(mat), hist, res["beta"] * orc.FAIL_DEPS, res["beta"])
    assert np.array_equal(res["sigma"], ref["sigma"]) and res["f"] == ref["f"]
    assert res["W"] == ref["W"] and res["alpha"] == ref["alpha"]


def test_failed_interior_bisection_probe_is_atomic_numerical_failure():
    """M4(b): the first bisection probe (beta = 9/16) is forced to fail -> exact old state."""
    mat = orc.base_material(**orc.FAIL_MAT_OVER)
    hist = orc.make_hist(**FAIL_HIST)
    hist["W"] = 7.0
    beta_mid = 0.5 + 0.5 * (0.625 - 0.5)
    [(_, ref)] = _device_g(mat, hist, orc.FAIL_DEPS, 1.0, [beta_mid])
    rate = ref["dalpha"] / beta_mid
    poison = (rate * (1 - 1e-9), rate * (1 + 1e-9))
    res = run(mat, hist, orc.FAIL_DEPS, 1.0, poison=poison)
    assert res["status"] == STATUS_NUMERICAL_FAILURE and res["converged"] == 0
    assert res["localization_probes"] == 5 + 1 and res["localization_bisections"] == 0
    assert np.array_equal(res["sigma"], hist["sig"])
    for key in STATE_FIELDS:
        assert res[key] == hist[key], key
    assert res["lam"] == 0.0 and res["dalpha"] == 0.0 and not np.any(res["last.J"])
    # control: the same card without the poison localizes (test_physical_failure_...)
    assert run(mat, hist, orc.FAIL_DEPS, 1.0)["status"] == STATUS_PHYSICAL_FAILURE


def test_last_cell_crossing_reuses_the_full_step_result():
    """M4(c): crossing in [7/8, 1]: the full step is beta_K = 1 -> K-1 march probes only."""
    mat = orc.base_material(**orc.FAIL_MAT_OVER)
    hist = orc.make_hist(**FAIL_HIST)
    res = run(mat, hist, 0.6 * orc.FAIL_DEPS, 0.6)
    assert res["status"] == STATUS_PHYSICAL_FAILURE and res["full_converged"] == 1
    assert 7 / 8 < res["beta"] < 1.0
    assert res["localization_probes"] == 7 + res["localization_bisections"]
    _report("last-cell localization probes (K-1 + bisections)", res["localization_probes"])


@pytest.mark.parametrize("dtype,np_dtype", [(ti.f32, np.float32), (ti.f64, np.float64)])
def test_device_finite_classification(dtype, np_dtype):
    ret = _hill48_return(dtype, LinearRateCarrier(dtype))

    @ti.kernel
    def classify(x: dtype) -> ti.i32:
        return ret._finite(x)

    values = (np.nan, np.inf, -np.inf, 0.0, np.finfo(np_dtype).max)
    assert [bool(classify(x)) for x in values] == [False, False, False, True, True]


def test_nan_trial_potential_skips_newton(monkeypatch):
    ret = objects()["ret"]
    trial = ti.field(ti.f64, shape=())

    @ti.func
    def trial_potential(q, p, S, f, q1, q2, fc, xk):
        return trial[None]

    monkeypatch.setattr(ret.potential, "phi_p", trial_potential)

    @ti.kernel
    def solve_piece() -> ti.types.vector(3, ti.i32):
        zeros = ti.Vector.zero(ti.f64, 6)
        piece = ret._piece_solve(
            zeros,
            0.0,
            0.01,
            0.0,
            0,
            zeros,
            1.0,
            1.0,
            0.0,
            293.0,
            1.0,
            0.0,
            ret.baked_row(),
            1,
            1e-9,
            1e-9,
            False,
            False,
            zeros,
            1.0,
        )
        return ti.Vector([piece.valid, piece.converged, piece.evaluations])

    trial[None] = np.nan
    np.testing.assert_array_equal(np.array(solve_piece()), [1, 0, 0])
    trial[None] = np.inf
    assert solve_piece()[2] > 0
