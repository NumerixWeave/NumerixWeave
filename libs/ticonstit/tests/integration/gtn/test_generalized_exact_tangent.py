"""Exact consistent tangent of `GeneralizedGTNTangentReturn` against independent oracles.

The device tangent is checked against the independent NumPy oracle, device and
oracle finite differences, and multi-knot reintegration, plus the specified
tangents (elastic, named elastic fallback, zero) on elastic, kink, apex, skip and
failure paths.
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
from ticonstit.GTN.generalized_stress_return import (
    STATUS_ALREADY_FAILED,
    STATUS_ELASTIC,
    STATUS_NUMERICAL_FAILURE,
    STATUS_PHYSICAL_FAILURE,
    STATUS_PLASTIC,
    GeneralizedGTNReturn,
)
from ticonstit.GTN.generalized_tangent import GeneralizedGTNTangentReturn

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

pytestmark = pytest.mark.slow

_PATH = Path(__file__).parents[2] / "unit/gtn/test_generalized_stress_return.py"
_SPEC = importlib.util.spec_from_file_location("_exact_tangent_return_support", _PATH)
support = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = support
_SPEC.loader.exec_module(support)
orc = support.orc
OBJ = {}
ERRORS = {}


@ti.data_oriented
class SingularFinalFactors(GeneralizedGTNTangentReturn):
    """Adversarial final LU refusal, after a genuinely converged stress solve."""

    @ti.func
    def compose_piece_tangent(
        self, pc, history, beta, delta_eps, dt, landing, alpha0, temperature, yield_scale, params
    ):
        # Duplicate rows guarantee singularity, not a tiny-pivot tolerance trick.
        bad = pc.J
        for j in ti.static(range(9)):
            bad[8, j] = bad[7, j]
        lu, perm, rs, cs, ok, pivot = support.lu9_factor(bad, self._c(16.0 * self.eps))
        pc.lu = lu
        pc.perm = perm
        pc.row_scale = rs
        pc.col_scale = cs
        pc.lu_ok = ok
        pc.min_pivot = pivot
        return GeneralizedGTNTangentReturn.compose_piece_tangent(
            self,
            pc,
            history,
            beta,
            delta_eps,
            dt,
            landing,
            alpha0,
            temperature,
            yield_scale,
            params,
        )


@ti.data_oriented
class CountedTangent(GeneralizedGTNTangentReturn):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.executed_returns = ti.field(ti.i32, shape=())

    @ti.func
    def _piece_solve(
        self,
        sigma_c,
        alpha_c,
        f_c,
        chi_c,
        isnuc,
        deps_piece,
        dt_k,
        fraction,
        active,
        temperature,
        yield_scale,
        crit_params,
        row,
        max_iter,
        tol,
        tol_phi,
        knot_search,
        has_ceiling,
        c_deps,
        dt_beta,
    ):
        ti.atomic_add(self.executed_returns[None], 1)
        return GeneralizedGTNReturn._piece_solve(
            self,
            sigma_c,
            alpha_c,
            f_c,
            chi_c,
            isnuc,
            deps_piece,
            dt_k,
            fraction,
            active,
            temperature,
            yield_scale,
            crit_params,
            row,
            max_iter,
            tol,
            tol_phi,
            knot_search,
            has_ceiling,
            c_deps,
            dt_beta,
        )


@ti.data_oriented
class SingularLanding(GeneralizedGTNTangentReturn):
    @ti.func
    def compose_piece_tangent(
        self, pc, history, beta, delta_eps, dt, landing, alpha0, temperature, yield_scale, params
    ):
        if landing == 1:
            # Keep converged original LU valid; only the landing system is bad.
            for j in ti.static(range(9)):
                pc.J[8, j] = pc.J[7, j]
            pc.dR_dS[8] = pc.dR_dS[7]
            # Equal non-stress row fraction partials preserve the duplicate.
        return GeneralizedGTNTangentReturn.compose_piece_tangent(
            self,
            pc,
            history,
            beta,
            delta_eps,
            dt,
            landing,
            alpha0,
            temperature,
            yield_scale,
            params,
        )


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
    crit.configure(mat["crit"])
    car = support.LinearRateCarrier()
    car.configure(mat)
    pot = GeneralizedAnisotropicGTNPotential(crit, support.card(mat), ti.f64)
    OBJ.update(
        crit=crit,
        car=car,
        ret=CountedTangent(pot, car, orc.C_RAW, max_iter=60),
        base=GeneralizedGTNReturn(pot, car, orc.C_RAW, max_iter=60),
        singular=SingularFinalFactors(pot, car, orc.C_RAW, max_iter=60),
        singular_landing=SingularLanding(pot, car, orc.C_RAW, max_iter=60),
    )
    car32 = support.LinearRateCarrier(ti.f32)
    car32.configure(mat)
    crit32 = support.KnottedHillSDCriterion(ti.f32)
    crit32.configure(mat["crit"])
    pot32 = GeneralizedAnisotropicGTNPotential(crit32, support.card(mat), ti.f32)
    OBJ["vm"] = GeneralizedGTNTangentReturn(pot, car, support.C_ISO, max_iter=60)
    OBJ.update(
        crit32=crit32,
        car32=car32,
        ret32=GeneralizedGTNTangentReturn(pot32, car32, orc.C_RAW, ti_type=ti.f32, max_iter=60),
    )
    yield
    print("\nexact-tangent observed relative errors:", ERRORS)
    OBJ.clear()


def run(mat, hist, deps=None, dt=1.0, *, knots=None, ret="ret", gate_factor=1.0, **kw):
    suffix = "32" if ret == "ret32" else ""
    crit, car = OBJ["crit" + suffix], OBJ["car" + suffix]
    if knots is None:
        crit.configure(mat["crit"])
    else:
        crit.configure(mat["crit"], knots=knots[0], slopes=knots[1])
    car.configure(mat, gate_factor=gate_factor)
    if deps is None:
        deps = orc.DEPS_REF
    return OBJ[ret].integrate_step_host(
        hist["sig"],
        deps,
        support.state_of(hist),
        dt,
        yield_scale=mat["ws"],
        params=support.card(mat),
        **kw,
    )


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def fd_step(mat, hist, deps, dt, *, knots=None, independent=False):
    h = 1.0e-7
    fd = np.zeros((6, 6))
    for j in range(6):
        e = np.eye(6)[j] * h
        if independent:
            p = support.numpy_knot_chain(mat, hist, deps + e, dt, *knots)[0]
            m = support.numpy_knot_chain(mat, hist, deps - e, dt, *knots)[0]
        else:
            p = run(mat, hist, deps + e, dt, knots=knots, tol=1e-13)
            m = run(mat, hist, deps - e, dt, knots=knots, tol=1e-13)
            assert p["status"] == m["status"] == STATUS_PLASTIC
            p, m = p["sigma"], m["sigma"]
        fd[:, j] = (p - m) / (2 * h)
    return fd


@pytest.mark.parametrize("case", ["growth", "strain_nucleation", "coupled", "coupled_post_fc"])
def test_unsplit_exact_tangent_against_independent_oracle_and_device_fd(case):
    mat, hist, _, ref = orc.reference(case)
    res = run(mat, hist, tol=1e-13)
    assert res["status"] == STATUS_PLASTIC and res["tangent_ok"] == 1
    assert res["knot_landings"] == 0
    error = rel(res["Cep"], ref["Cep"])
    ERRORS[case + " implicit oracle"] = error
    assert error < 1e-10
    fd = fd_step(mat, hist, orc.DEPS_REF, 1.0)
    error = rel(res["Cep"], fd)
    ERRORS[case + " device FD"] = error
    assert error < 1e-6
    # Wrong raw shear factors and a continuum stiffness cannot pass this oracle.
    wrong = res["Cep"].copy()
    wrong[:, 3:] *= 0.5
    assert rel(wrong, fd) > 1e-2
    assert rel(orc.C_RAW, fd) > 1e-2


def test_exact_tangent_preserves_unsymmetry_and_does_not_replay_returns():
    mat, hist, _, _ = orc.reference("coupled")
    OBJ["ret"].executed_returns[None] = 0
    exact = run(mat, hist, tol=1e-13)
    assert OBJ["ret"].executed_returns[None] == 1
    base = run(mat, hist, tol=1e-13, ret="base")
    ERRORS["exact vs base stress"] = rel(exact["sigma"], base["sigma"])
    np.testing.assert_allclose(exact["sigma"], base["sigma"], rtol=1e-14, atol=1e-14)
    for key in ("newton_evaluations", "iterations", "knot_probes", "localization_probes"):
        assert exact[key] == base[key]
    assert base["tangent_ok"] == 0 and not np.any(base["Cep"])
    metric = orc.G @ exact["Cep"]
    assert rel(metric, metric.T) > 1e-4
    sym = np.linalg.solve(orc.G, (metric + metric.T) / 2)
    assert rel(sym, exact["Cep"]) > 1e-4


def test_one_landing_matches_independent_composed_oracle_and_fd():
    mat = orc.base_material()
    hist = orc.make_hist(alpha=0.258, isnuc=1)
    knots = ((orc.KNOT_ALPHA, 1e30), (*orc.KNOT_SLOPES, 0.0))
    sig, cep, info = orc.knot_split_step(orc.DEPS_REF, hist)
    res = run(mat, hist, knots=knots, tol=1e-13)
    assert res["knot_landings"] == 1 and res["tangent_ok"] == 1
    assert rel(res["sigma"], sig) < 1e-9
    ERRORS["one landing implicit oracle"] = rel(res["Cep"], cep)
    assert ERRORS["one landing implicit oracle"] < 1e-9
    fd = fd_step(mat, hist, orc.DEPS_REF, 1.0, knots=knots)
    ERRORS["one landing device FD"] = rel(res["Cep"], fd)
    assert ERRORS["one landing device FD"] < 1e-6
    assert rel(info["last_local"], fd) > 1e-4


def test_two_landings_match_independent_numpy_reintegration():
    mat = orc.base_material()
    hist = orc.make_hist(alpha=0.2555, isnuc=1)
    knots = ((0.2565, 0.2575), (0.5, -0.8, 0.6))
    res = run(mat, hist, knots=knots, tol=1e-13)
    ref = support.numpy_knot_chain(mat, hist, orc.DEPS_REF, 1.0, *knots)
    assert res["knot_landings"] == len(ref[-1]) == 2 and res["tangent_ok"] == 1
    assert rel(res["sigma"], ref[0]) < 1e-9
    fd = fd_step(mat, hist, orc.DEPS_REF, 1.0, knots=knots, independent=True)
    ERRORS["two landings independent FD"] = rel(res["Cep"], fd)
    assert ERRORS["two landings independent FD"] < 1e-6
    last = np.linalg.solve(res["last.J"], np.vstack((orc.C_RAW, np.zeros((3, 6)))))[:6]
    assert rel(last, fd) > 1e-4


def test_elastic_and_failure_paths_have_specified_tangents():
    mat = orc.base_material()
    hist = orc.make_hist()
    elastic = run(mat, hist, 0.05 * orc.DEPS_REF)
    assert elastic["status"] == STATUS_ELASTIC and elastic["tangent_ok"] == 1
    np.testing.assert_array_equal(elastic["Cep"], orc.C_RAW)
    failed = run(mat, dict(orc.make_hist(), material_failed=1))
    assert failed["status"] == STATUS_ALREADY_FAILED and not np.any(failed["Cep"])
    numerical = run(mat, hist, max_iter=0)
    assert numerical["status"] == STATUS_NUMERICAL_FAILURE and not np.any(numerical["Cep"])
    fm = orc.base_material(**orc.FAIL_MAT_OVER)
    fh = orc.make_hist(**support.FAIL_HIST)
    physical = run(fm, fh, orc.FAIL_DEPS)
    assert physical["status"] == STATUS_PHYSICAL_FAILURE and not np.any(physical["Cep"])
    assert physical["tangent_ok"] == 0
    for failure in (failed, numerical, physical):
        np.testing.assert_array_equal(_consumer_tangent(OBJ["ret"], failure), np.zeros((6, 6)))


def test_singular_final_jacobian_rejects_whole_step_atomically():
    mat = orc.base_material()
    hist = orc.make_hist(chi_max=1000.0, alphadot=0.002, isnuc=1)
    hist["W"] = 7.0
    res = run(mat, hist, ret="singular")
    assert res["status"] == STATUS_NUMERICAL_FAILURE and res["converged"] == 0
    assert res["localization_probes"] == 0  # tangent singularity is never localization
    np.testing.assert_array_equal(res["sigma"], hist["sig"])
    for key in support.STATE_FIELDS:
        assert res[key] == hist[key]
    assert not np.any(res["Cep"]) and not np.any(res["last.J"])
    assert res["tangent_ok"] == res["lam"] == res["dalpha"] == 0


def test_knot_skip_disables_exact_tangent_without_discarding_stress():
    mat = orc.base_material(m=0.0)
    hist = orc.make_hist(alpha=0.258, isnuc=1)
    knots = ((0.25802, 1e30), (0.5, -0.8, 0.0))
    res = run(mat, hist, knots=knots, gate_factor=1.05, tol=1e-13)
    assert res["status"] == STATUS_PLASTIC and res["converged"] == 1
    assert res["knot_skips"] == 1 and res["tangent_ok"] == 0
    assert not np.any(res["Cep"])


def test_f32_unsplit_tangent_matches_independent_f64_oracle():
    mat, hist, _, ref = orc.reference("coupled")
    res = run(mat, hist, ret="ret32")
    assert res["status"] == STATUS_PLASTIC and res["tangent_ok"] == 1
    ERRORS["f32 implicit oracle"] = rel(res["Cep"], ref["Cep"])
    assert ERRORS["f32 implicit oracle"] < 1e-5


@pytest.mark.parametrize("boundary", ["fc", "rate_floor"])
def test_one_sided_boundary_system_tangent_against_independent_residual(boundary):
    # Independent roots chosen to lie on the active boundary exactly; no
    # numerical return-root roundoff decides the fc branch in this test.
    mat, hist, _, ref = orc.reference("coupled")
    deps, dt = orc.DEPS_REF, 1.0
    z = ref["z"].copy()
    if boundary == "fc":
        mat = dict(mat, fc=z[8])
    else:
        # The default floor is zero; a positive floor gives the one-sided boundary.
        mat = dict(mat, floor=1.0e-7)
        hist = dict(hist, alphadot=0.0)  # both old strengths now reconstruct at H(0)
        factor = (1.0 + mat["floor"] / mat["edot0"]) ** mat["m"]
        frozen = dict(mat, m=0.0, S0=mat["S0"] * factor, h=mat["h"] * factor)
        _, floor_ref = orc.integrate_step(frozen, hist, deps, 1.0)
        z = floor_ref["z"].copy()
        dt = z[7] / mat["floor"]
        while z[7] / dt < mat["floor"]:
            dt = np.nextafter(dt, 0.0)
    piece = support.piece_of(mat, hist, deps, dt)
    r_ref, j_ref, _aux = orc.gtn_eval(z, mat, piece)
    assert np.max(orc.scaled_residual(r_ref, z, piece)) < 1e-11
    ret = OBJ["ret"]
    OBJ["crit"].configure(mat["crit"])
    OBJ["car"].set_floor(mat["floor"])
    OBJ["car"].configure(mat)
    z_in = np.asarray(z, dtype=np.float64)
    p_in = np.r_[
        piece["sig_trial"],
        piece["alpha0"],
        piece["f0"],
        piece["chi0"],
        dt,
        hist["isnuc"],
        1e30,
        hist["T"],
        mat["ws"],
    ].astype(np.float64)
    row = np.asarray(support.card(mat).row(), dtype=np.float64)
    out_r, out_j, out_c, out_s = np.zeros(9), np.zeros((9, 9)), np.zeros((6, 6)), np.zeros(1)

    @ti.kernel
    def evaluate(
        zv: ti.types.ndarray(dtype=ti.f64, ndim=1),
        pd: ti.types.ndarray(dtype=ti.f64, ndim=1),
        rr: ti.types.ndarray(dtype=ti.f64, ndim=1),
        ro: ti.types.ndarray(dtype=ti.f64, ndim=1),
        jo: ti.types.ndarray(dtype=ti.f64, ndim=2),
        co: ti.types.ndarray(dtype=ti.f64, ndim=2),
        so: ti.types.ndarray(dtype=ti.f64, ndim=1),
    ):
        zz = ti.Vector([zv[i] for i in range(9)])
        trial = ti.Vector([pd[i] for i in range(6)])
        card_row = ti.Vector([rr[i] for i in range(14)])
        ev = ret._eval_system(
            zz,
            trial,
            pd[6],
            pd[7],
            pd[8],
            pd[9],
            ti.cast(pd[10], ti.i32),
            pd[11],
            pd[12],
            pd[13],
            0.0,
            card_row,
        )
        pc = ret.piece_type()
        pc.z = zz
        pc.J = ev.J
        pc.dR_dS = ev.dR_dS
        pc.dR_dalpha0 = ev.dR_dalpha0
        pc.dR_dchi0 = ev.dR_dchi0
        pc.S_alpha = ev.S_alpha
        pc.S_r = ev.S_r
        pc.dt = pd[9]
        pc.fraction = 1.0
        pc.lu, pc.perm, pc.row_scale, pc.col_scale, pc.lu_ok, pc.min_pivot = support.lu9_factor(
            ev.J, 16.0 * ret.eps
        )
        hist_sens = ti.Matrix.zero(ti.f64, 10, 6)
        increment = ti.Vector([orc.DEPS_REF[i] for i in range(6)])
        sens, _ok = ret.compose_piece_tangent(
            pc, hist_sens, 1.0, increment, pd[9], 0, pd[6], pd[12], pd[13], 0.0
        )
        for i in ti.static(range(9)):
            ro[i] = ev.R[i]
        for i, j in ti.static(ti.ndrange(9, 9)):
            jo[i, j] = ev.J[i, j]
        for i, j in ti.static(ti.ndrange(6, 6)):
            co[i, j] = sens[i, j]
        so[0] = ev.S_r

    try:
        evaluate(z_in, p_in, row, out_r, out_j, out_c, out_s)
    finally:
        OBJ["car"].set_floor(0.0)
    reference_cep = np.linalg.solve(j_ref, np.vstack((orc.C_RAW, np.zeros((3, 6)))))[:6]
    ERRORS[boundary + " implicit boundary"] = rel(out_c, reference_cep)
    assert ERRORS[boundary + " implicit boundary"] < 1e-10
    np.testing.assert_allclose(out_j, j_ref, rtol=1e-10, atol=1e-10)
    if boundary == "rate_floor":
        assert out_s[0] > 0.0
        # Dropping the right derivative is observable in the resulting Cep. The slope of
        # (1 + x)^m at the floor is about m / edot0, so the effect is 3.3e-6 relative here,
        # far above the 1e-10 agreement checked above.
        left_mat = dict(mat, floor=mat["floor"] * (1 + 1e-9))
        j_left = orc.gtn_eval(z, left_mat, piece)[1]
        c_left = np.linalg.solve(j_left, np.vstack((orc.C_RAW, np.zeros((3, 6)))))[:6]
        assert rel(c_left, reference_cep) > 1e-6
    else:
        # fc branch is strict >: a slightly lowered fc uses the right branch.
        right_mat = dict(mat, fc=mat["fc"] - 1e-10)
        j_right = orc.gtn_eval(z, right_mat, piece)[1]
        c_right = np.linalg.solve(j_right, np.vstack((orc.C_RAW, np.zeros((3, 6)))))[:6]
        assert rel(c_right, reference_cep) > 1e-4


def _consumer_tangent(ret, result):
    @ti.kernel
    def extract(out: ti.types.ndarray(dtype=ti.f64, ndim=2)):
        res = ret.result_type(
            Cep=ti.Matrix(result["Cep"].tolist()),
            converged=result["converged"],
            status=result["status"],
            tangent_ok=result["tangent_ok"],
        )
        tangent = ret.material_tangent(res, 0.0)
        for i, j in ti.static(ti.ndrange(6, 6)):
            out[i, j] = tangent[i, j]

    out = np.zeros((6, 6))
    extract(out)
    return out


def test_apex_and_shear_cut_keep_stress_with_named_elastic_fallback():
    mat = orc.base_material(C=support.C_ISO, crit=orc.CRIT_VM)
    hist = orc.make_hist(f=0.05, isnuc=0)
    OBJ["crit"].configure(mat["crit"], apex_nan=1e-6)
    OBJ["car"].configure(mat)
    ret = OBJ["vm"]
    res = ret.integrate_step_host(
        hist["sig"],
        np.r_[np.full(3, 1.5e-3), np.zeros(3)],
        support.state_of(hist),
        1.0,
        yield_scale=mat["ws"],
        params=support.card(mat),
    )
    assert res["status"] == STATUS_PLASTIC and res["converged"] == 1
    assert res["apex"] == res["shear_cut"] == 1
    assert res["tangent_ok"] == 0 and not np.any(res["Cep"])
    np.testing.assert_array_equal(_consumer_tangent(ret, res), support.C_ISO)


def test_stress_nucleation_kink_uses_named_fallback_at_actual_return():
    from scipy.optimize import brentq

    mat = orc.base_material(m=0.0, h=0.0)
    hist = orc.make_hist(isnuc=1)

    def pressure(t):
        deps = orc.DEPS_REF + np.r_[np.full(3, t), np.zeros(3)]
        new, out = orc.integrate_step(mat, hist, deps, 1.0)
        assert out["status"] == "plastic"
        return float(orc.M_VEC @ new["sig"])

    t = brentq(pressure, -2e-3, -1e-3, xtol=1e-16)
    deps = orc.DEPS_REF + np.r_[np.full(3, t), np.zeros(3)]
    res = run(mat, hist, deps, tol=1e-13)
    assert res["status"] == STATUS_PLASTIC and res["stress_kink"] == 1
    assert abs(res["last.D"]) <= 1e-13 * res["last.sigma_ref"]
    assert res["tangent_ok"] == 0 and not np.any(res["Cep"])
    np.testing.assert_array_equal(_consumer_tangent(OBJ["ret"], res), orc.C_RAW)


def test_singular_landing_system_rejects_whole_step_with_valid_original_lu():
    mat = orc.base_material()
    hist = orc.make_hist(alpha=0.2555, isnuc=1)
    knots = ((0.2565, 0.2575), (0.5, -0.8, 0.6))
    res = run(mat, hist, knots=knots, ret="singular_landing", tol=1e-13)
    assert res["status"] == STATUS_NUMERICAL_FAILURE and res["converged"] == 0
    assert res["knot_landings"] == 0
    assert res["localization_probes"] == 0 and not np.any(res["Cep"])
    np.testing.assert_array_equal(res["sigma"], hist["sig"])
    for key in support.STATE_FIELDS:
        assert res[key] == hist[key]
