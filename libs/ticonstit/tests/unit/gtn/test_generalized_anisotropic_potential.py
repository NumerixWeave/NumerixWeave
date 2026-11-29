"""``GeneralizedGTNParams`` / ``GeneralizedAnisotropicGTNPotential`` against SymPy
(the oracle's potential partials and a stress-space construction with ``N = dPhi/dsigma``)
and central differences, including the apex, bounds and potential-level limits; each
spec mutation is detected with a margin."""

import functools
import gc
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
import taichi as ti

from ticonstit.criteria import CRITERION_DEVICE_CONTRACT, Hill48Criterion, J2Criterion
from ticonstit.criteria.base import validate_parameter_mapping
from ticonstit.GTN import (
    FStarTvergaard,
    GeneralizedAnisotropicGTNPotential,
    GeneralizedGTNParams,
    GursonTvergaardNeedleman,
)
from ticonstit.GTN.generalized_anisotropic import (
    GENERALIZED_GTN_PARAM_NAMES,
    PHI_PARTIAL_NAMES,
    apex_threshold_factor,
    cosh_argument_bound,
)

# ---------------------------------------------------------------------------
# Oracle helpers (read-only import; the oracle never imports production code)
# ---------------------------------------------------------------------------
_ORACLE_PATH = Path(__file__).with_name("test_generalized_gtn_spec_oracle.py")
_spec = importlib.util.spec_from_file_location("_generalized_gtn_spec_oracle", _ORACLE_PATH)
orc = importlib.util.module_from_spec(_spec)
sys.modules["_generalized_gtn_spec_oracle"] = orc
_spec.loader.exec_module(orc)

G_DIAG = orc.G_DIAG
M_VEC = orc.M_VEC
DELTA = orc.DELTA
MAT = orc.base_material()  # q1 = 1.5, q2 = 1.0, fc = 0.15, ff = 0.25
XK = orc.xk_of(MAT)
CARD = {"q1": MAT["q1"], "q2": MAT["q2"], "fc": MAT["fc"], "ff": MAT["ff"]}
PRM_ROW = np.array([MAT["q1"], MAT["q2"], MAT["fc"], XK])
_NP = {ti.f64: np.float64, ti.f32: np.float32}
_RTOL = {ti.f64: 1.0e-10, ti.f32: 1.0e-5}
_PALETTE_ULP = {ti.f64: 1.0e-14, ti.f32: 1.0e-6}
_N_PARTIALS = len(PHI_PARTIAL_NAMES)
_SYM_KEYS = ("Phi", "q", "p", "S", "f", "qq", "qp", "qS", "qf", "pp", "pS", "pf", "SS", "Sf", "ff")

HILL_COEFFS = tuple(
    float(c)
    for c in np.random.default_rng(20261006).uniform(
        [0.3, 0.3, 0.3, 1.2, 1.2, 1.2], [0.7] * 3 + [1.8] * 3
    )
)
VM_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)


# ---------------------------------------------------------------------------
# Taichi runtime: one CPU f64 runtime for the module; kernels cached per object
# ---------------------------------------------------------------------------
_KERNELS: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _taichi_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    _KERNELS.clear()
    yield
    _KERNELS.clear()


def _cached(kind, obj, factory):
    key = (kind, id(obj))
    if key not in _KERNELS:
        _KERNELS[key] = (obj, factory())
    return _KERNELS[key][1]


# ---------------------------------------------------------------------------
# Test-only criterion: the oracle's alpha-dependent Hill + linear SD criterion
# ---------------------------------------------------------------------------
class OracleHillSDCriterion:
    """Taichi port of the oracle ``criterion`` (Hill P0 + alpha P1, deviatoric SD term).

    Supplies non-zero ``q_alpha``/``n_alpha`` and an asymmetric (signed) ``q`` so
    ``N_alpha`` and strength differential are exercised. Same device contract
    as the shipped criteria.
    """

    name = "oracle_hill_sd"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = True
    asymmetric = True
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def __init__(self, crit, ti_type=ti.f64):
        self.float_ti = ti_type
        self.ksd = float(crit["ksd"])
        self._p0 = ti.Matrix(np.asarray(crit["P0"]).tolist(), ti_type)
        self._p1 = ti.Matrix(np.asarray(crit["P1"]).tolist(), ti_type)
        self._b = ti.Vector(np.asarray(crit["b"]).tolist(), ti_type)

    def validate_params(self, params):
        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        return ti_type

    @ti.func
    def _eval(self, sigma, peeq):
        two = ti.cast(2.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        ksd = ti.cast(self.ksd, self.float_ti)
        pm = self._p0 + peeq * self._p1
        ps = pm @ sigma
        r = ti.sqrt(sigma.dot(ps))
        r3 = r * r * r
        q = r + ksd * self._b.dot(sigma)
        p1s = self._p1 @ sigma
        s1 = sigma.dot(p1s)
        n = ps / r + ksd * self._b
        hn = pm / r - ps.outer_product(ps) / r3
        n_a = p1s / r - ps * s1 / (two * r3)
        for i in ti.static(range(3, 6)):
            n[i] *= half
            n_a[i] *= half
            for j in ti.static(range(6)):
                hn[i, j] *= half
        return q, n, hn, s1 / (two * r), n_a

    @ti.func
    def value(self, sigma, peeq, params):
        q, _n, _hn, _qa, _na = self._eval(sigma, peeq)
        return q

    @ti.func
    def value_grad(self, sigma, peeq, params):
        q, n, _hn, qa, _na = self._eval(sigma, peeq)
        return q, n, qa

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        return self._eval(sigma, peeq)


# ---------------------------------------------------------------------------
# Device mutants (subclasses overriding exactly one @ti.func)
# ---------------------------------------------------------------------------
@ti.data_oriented
class PartialMinusMeanPotential(GeneralizedAnisotropicGTNPotential):
    """Mutation ``partial_p_minus_mean``: ``p = -mean`` while ``dp/dsigma`` stays ``m``."""

    @ti.func
    def pressure(self, sigma):
        return -(sigma[0] + sigma[1] + sigma[2]) / ti.cast(3.0, self.float_ti)


@ti.data_oriented
class UncastLiteralPotential(GeneralizedAnisotropicGTNPotential):
    """Mutation: a Python float literal in device code (promotes f32 to default_fp)."""

    @ti.func
    def pressure(self, sigma):
        return (sigma[0] + sigma[1] + sigma[2]) / 3.0


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
def _partials_kernel(pot):
    dt = pot.float_ti

    @ti.kernel
    def run(
        x: ti.types.ndarray(dtype=dt, ndim=2),
        prm: ti.types.ndarray(dtype=dt, ndim=1),
        out: ti.types.ndarray(dtype=dt, ndim=2),
        out_p: ti.types.ndarray(dtype=dt, ndim=2),
        extra: ti.types.ndarray(dtype=dt, ndim=2),
    ):
        for i in range(x.shape[0]):
            res = pot.phi_partials(x[i, 0], x[i, 1], x[i, 2], x[i, 3])
            res_p = pot.phi_partials_p(
                x[i, 0], x[i, 1], x[i, 2], x[i, 3], prm[0], prm[1], prm[2], prm[3]
            )
            for k in ti.static(range(_N_PARTIALS)):
                out[i, k] = ti.cast(res[k], dt)
                out_p[i, k] = ti.cast(res_p[k], dt)
            fs, dfs = pot.fstar(x[i, 3])
            fs_p, dfs_p = pot.fstar_p(x[i, 3], prm[2], prm[3])
            extra[i, 0] = fs
            extra[i, 1] = dfs
            extra[i, 2] = pot.phi(x[i, 0], x[i, 1], x[i, 2], x[i, 3])
            extra[i, 3] = fs_p
            extra[i, 4] = dfs_p
            extra[i, 5] = pot.phi_p(
                x[i, 0], x[i, 1], x[i, 2], x[i, 3], prm[0], prm[1], prm[2], prm[3]
            )

    return run


def crit_param_factory(pot):
    """Device function returning the criterion parameter the potential forwards.

    Hill48 reads a six-coefficient row; the J2 and oracle criteria ignore it.
    """
    dt = pot.float_ti
    if isinstance(pot.criterion, Hill48Criterion):
        row = pot.criterion.encode_palette_row(HILL_COEFFS)

        @ti.func
        def make():
            v = ti.Vector.zero(dt, 6)
            for k in ti.static(range(6)):
                v[k] = ti.cast(row[k], dt)
            return v

    else:

        @ti.func
        def make():
            return ti.cast(0.0, dt)

    return make


def eval_partials(pot, x, prm=None):
    """Device ``phi_partials`` (baked and palette), ``fstar`` and ``phi`` at rows ``(q, p, S, f)``."""
    npdt = _NP[pot.float_ti]
    x = np.ascontiguousarray(np.atleast_2d(x), dtype=npdt)
    prm = PRM_ROW if prm is None else np.asarray(prm, dtype=float)
    out = np.zeros((len(x), _N_PARTIALS), dtype=npdt)
    out_p = np.zeros_like(out)
    extra = np.zeros((len(x), 6), dtype=npdt)
    _cached("partials", pot, lambda: _partials_kernel(pot))(x, prm.astype(npdt), out, out_p, extra)
    return out.astype(float), out_p.astype(float), extra.astype(float)


def _flow_kernel(pot):
    dt = pot.float_ti
    make_cp = crit_param_factory(pot)

    @ti.kernel
    def run(
        sig: ti.types.ndarray(dtype=dt, ndim=2),
        state: ti.types.ndarray(dtype=dt, ndim=2),
        prm: ti.types.ndarray(dtype=dt, ndim=1),
        mode: ti.i32,
        scal: ti.types.ndarray(dtype=dt, ndim=2),
        vec: ti.types.ndarray(dtype=dt, ndim=3),
        mat: ti.types.ndarray(dtype=dt, ndim=4),
        flags: ti.types.ndarray(dtype=ti.i32, ndim=2),
    ):
        for i in range(sig.shape[0]):
            s = ti.Vector.zero(dt, 6)
            for k in ti.static(range(6)):
                s[k] = sig[i, k]
            al = state[i, 0]
            sv = state[i, 1]
            fv = state[i, 2]
            cp = make_cp()
            phi, q, nv, hn, qa, na, p, adm = pot.value(s, al, sv, fv, cp)
            fl, fls, fla, fl_s, fl_f, apex, adm2 = pot.flow_derivatives(s, al, sv, fv, cp)
            fd, apex3, adm3 = pot.flow_direction(s, al, sv, fv, cp)
            if mode == 1:
                q1, q2, fc, xk = prm[0], prm[1], prm[2], prm[3]
                phi, q, nv, hn, qa, na, p, adm = pot.value_p(s, al, sv, fv, cp, q1, q2, fc, xk)
                fl, fls, fla, fl_s, fl_f, apex, adm2 = pot.flow_derivatives_p(
                    s, al, sv, fv, cp, q1, q2, fc, xk
                )
                fd, apex3, adm3 = pot.flow_direction_p(s, al, sv, fv, cp, q1, q2, fc, xk)
            scal[i, 0] = phi
            scal[i, 1] = q
            scal[i, 2] = p
            scal[i, 3] = qa
            for k in ti.static(range(6)):
                vec[i, 0, k] = nv[k]
                vec[i, 1, k] = na[k]
                vec[i, 2, k] = fl[k]
                vec[i, 3, k] = fla[k]
                vec[i, 4, k] = fl_s[k]
                vec[i, 5, k] = fl_f[k]
                vec[i, 6, k] = fd[k]
                for j in ti.static(range(6)):
                    mat[i, 0, k, j] = hn[k, j]
                    mat[i, 1, k, j] = fls[k, j]
            flags[i, 0] = adm
            flags[i, 1] = apex
            flags[i, 2] = adm2
            flags[i, 3] = apex3
            flags[i, 4] = adm3

    return run


_VEC_NAMES = ("n", "n_alpha", "N", "N_alpha", "N_S", "N_f", "N_dir")


def eval_flow(pot, sig, alpha, S, f, prm=None):
    """Device ``value`` / ``flow_derivatives`` / ``flow_direction`` (palette when ``prm``)."""
    npdt = _NP[pot.float_ti]
    sig = np.ascontiguousarray(np.atleast_2d(sig), dtype=npdt)
    n = len(sig)
    state = np.ascontiguousarray(
        np.column_stack([np.resize(alpha, n), np.resize(S, n), np.resize(f, n)]), dtype=npdt
    )
    mode = 0 if prm is None else 1
    prm_arr = (PRM_ROW if prm is None else np.asarray(prm, dtype=float)).astype(npdt)
    scal = np.zeros((n, 4), dtype=npdt)
    vec = np.zeros((n, 7, 6), dtype=npdt)
    mat = np.zeros((n, 2, 6, 6), dtype=npdt)
    flags = np.zeros((n, 5), dtype=np.int32)
    _cached("flow", pot, lambda: _flow_kernel(pot))(
        sig, state, prm_arr, mode, scal, vec, mat, flags
    )
    out = {
        "Phi": scal[:, 0].astype(float),
        "q": scal[:, 1].astype(float),
        "p": scal[:, 2].astype(float),
        "q_alpha": scal[:, 3].astype(float),
        "Hn": mat[:, 0].astype(float),
        "N_sigma": mat[:, 1].astype(float),
        "adm_value": flags[:, 0],
        "apex": flags[:, 1],
        "adm_flow": flags[:, 2],
        "apex_dir": flags[:, 3],
        "adm_dir": flags[:, 4],
    }
    for k, name in enumerate(_VEC_NAMES):
        out[name] = vec[:, k].astype(float)
    out["state"] = state.astype(float)
    out["sig"] = sig.astype(float)
    return out


def _gtn_kernel(gtn):
    @ti.kernel
    def run(x: ti.types.ndarray(dtype=ti.f64, ndim=2), out: ti.types.ndarray(dtype=ti.f64, ndim=1)):
        for i in range(x.shape[0]):
            out[i] = gtn.Phi(x[i, 0], x[i, 1], x[i, 2], x[i, 3])

    return run


# ---------------------------------------------------------------------------
# Object factories
# ---------------------------------------------------------------------------
@functools.cache
def potential(kind, dtype_name="f64", q2=None):
    dt = ti.f64 if dtype_name == "f64" else ti.f32
    card = dict(CARD) if q2 is None else {**CARD, "q2": q2}
    params = GeneralizedGTNParams(**card)
    if kind == "hill":
        crit = Hill48Criterion(HILL_COEFFS, dt)
    elif kind == "j2":
        crit = J2Criterion()
    elif kind == "sd":
        crit = OracleHillSDCriterion(orc.CRIT_HILL, dt)
    else:
        raise ValueError(kind)
    return GeneralizedAnisotropicGTNPotential(crit, params, dt)


@functools.cache
def mutant(name, dtype_name="f64"):
    dt = ti.f64 if dtype_name == "f64" else ti.f32
    cls = {"minus_mean": PartialMinusMeanPotential, "uncast": UncastLiteralPotential}[name]
    return cls(Hill48Criterion(HILL_COEFFS, dt), GeneralizedGTNParams(**CARD), dt)


# ---------------------------------------------------------------------------
# SymPy stress-space reference: N is the symbolic tensor gradient of Phi(sigma)
# ---------------------------------------------------------------------------
_CRIT_CARDS = {
    "hill": (orc.hill_matrix(*HILL_COEFFS), np.zeros((6, 6)), np.zeros(6), 0.0),
    "j2": (orc.VM_P, np.zeros((6, 6)), np.zeros(6), 0.0),
    "sd": (orc.CRIT_HILL["P0"], orc.CRIT_HILL["P1"], orc.CRIT_HILL["b"], orc.CRIT_HILL["ksd"]),
}


@functools.cache
def sympy_flow(kind):
    p0, p1, b, ksd = _CRIT_CARDS[kind]
    sig = sp.symbols("s0:6", real=True)
    al, s_sym, f_sym, q1, q2, c0, c1 = sp.symbols("alpha S f q1 q2 c0 c1", real=True)
    sv = sp.Matrix(sig)
    pm = sp.Matrix(p0.tolist()) + al * sp.Matrix(p1.tolist())
    q = sp.sqrt((sv.T * pm * sv)[0]) + ksd * (sp.Matrix(list(b)).T * sv)[0]
    p = (sig[0] + sig[1] + sig[2]) / 3
    fs = c0 + c1 * f_sym  # fstar on one branch: (0, 1) or (fc (1 - Xk), Xk)
    a = sp.Rational(3, 2) * q2 * p / s_sym
    phi = (q / s_sym) ** 2 + 2 * q1 * fs * sp.cosh(a) - (1 + q1**2 * fs**2)
    flow = [sp.diff(phi, sig[i]) / int(G_DIAG[i]) for i in range(6)]
    flow_sigma = [[sp.diff(flow[i], sig[j]) for j in range(6)] for i in range(6)]
    flow_alpha = [sp.diff(flow[i], al) for i in range(6)]
    flow_s = [sp.diff(flow[i], s_sym) for i in range(6)]
    flow_f = [sp.diff(flow[i], f_sym) for i in range(6)]
    fn = sp.lambdify(
        (*sig, al, s_sym, f_sym, q1, q2, c0, c1),
        [phi, flow, flow_sigma, flow_alpha, flow_s, flow_f],
        modules="numpy",
        cse=True,
    )
    return fn


def card_xk(card):
    return (1.0 / card["q1"] - card["fc"]) / (card["ff"] - card["fc"])


def card_row(card):
    """Palette ``(q1, q2, fc, xk)`` of a card."""
    return np.array([card["q1"], card["q2"], card["fc"], card_xk(card)])


def sympy_flow_at(kind, sig, alpha, S, f, q2=None, dtype=ti.f64, card=None):
    """SymPy reference; the branch uses the device-dtype ``fc`` (strict ``f > fc``)."""
    card = CARD if card is None else card
    q2 = card["q2"] if q2 is None else q2
    xk = card_xk(card)
    fc_device = float(_NP[dtype](card["fc"]))
    c0, c1 = (card["fc"] * (1.0 - xk), xk) if f > fc_device else (0.0, 1.0)
    phi, flow, fsig, fal, fs_, ff_ = sympy_flow(kind)(*sig, alpha, S, f, card["q1"], q2, c0, c1)
    return {
        "Phi": float(phi),
        "N": np.array(flow, dtype=float),
        "N_sigma": np.array(fsig, dtype=float),
        "N_alpha": np.array(fal, dtype=float),
        "N_S": np.array(fs_, dtype=float),
        "N_f": np.array(ff_, dtype=float),
    }


def _norm_err(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(np.max(np.abs(b)), 1e-300))


def _assert_within_ulps(observed, expected, ulps=3, dtype=np.float64):
    """Two code paths for one quantity agree to ``ulps`` ulps (of ``dtype``) of their largest entry.

    ``assert_array_equal`` held under the default optimizer, but with
    TI_ADVANCED_OPTIMIZATION=0 / TI_CFG_OPTIMIZATION=0 each inlined copy keeps its own
    FMA contraction and operation order (x64 and CUDA): the class-D budget of L499.
    ``dtype`` is the kernel's precision, not the float64 the host arrays were cast to. The
    scale skips non-finite entries (a partial may be inf at fstar = 0), which must still match.
    """
    observed = np.asarray(observed, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    both = np.abs(np.concatenate([observed.ravel(), expected.ravel()]))
    scale = max(float(np.max(both[np.isfinite(both)], initial=0.0)), 1.0e-300)
    np.testing.assert_allclose(
        observed, expected, rtol=0.0, atol=ulps * float(np.finfo(dtype).eps) * scale
    )


F_VALUES = (0.02, 0.09, 0.15, 0.16, 0.21, 0.27)  # both branches, f = fc, a live candidate > ff


def flow_states(seed, count=6):
    rng = np.random.default_rng(seed)
    sig = rng.normal(size=(count, 6)) * 180.0
    sig[:, :3] += rng.uniform(-250.0, 250.0, size=(count, 1))
    alpha = rng.uniform(0.1, 0.3, count)
    S = rng.uniform(300.0, 450.0, count)
    f = np.resize(np.array(F_VALUES), count)
    return sig, alpha, S, f


def scalar_states(seed, count=20):
    """``(q, p, S, f)`` rows on both fstar branches, |a| up to ~2."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(20.0, 600.0, count)
    p = rng.uniform(-500.0, 500.0, count)
    S = rng.uniform(250.0, 450.0, count)
    f = np.concatenate(
        [rng.uniform(0.0, 0.15, count // 2), rng.uniform(0.1501, 0.29, count - count // 2)]
    )
    return np.column_stack([q, p, S, f])


def sympy_partials(row, card=None, dtype=ti.f64):
    card = CARD if card is None else card
    q, p, S, f = row
    branch = "post" if f > float(_NP[dtype](card["fc"])) else "pre"
    sym = orc._symbolic_potential()[branch]
    args = (q, p, S, f, card["q1"], card["q2"], card["fc"], card_xk(card))
    return np.array([float(sym[k](*args)) for k in _SYM_KEYS])


#: Relative floor for identically-zero partials (Phi_qp, Phi_qf): a partial
#: whose SymPy value is 0 is compared against this fraction of the largest
#: |partial| at that state; every other partial is compared relative to itself.
_ZERO_FLOOR = 1.0e-12


def partial_relative_errors(device, ref):
    """Per-partial relative error ``|dev - ref| / max(|ref|, 1e-12 max_k |ref_k|)``."""
    scale = np.maximum(np.abs(ref), _ZERO_FLOOR * np.max(np.abs(ref)))
    return np.abs(device - ref) / scale


CARD_2 = {"q1": 1.3, "q2": 0.8, "fc": 0.1, "ff": 0.3}  # q1, q2, fc and xk all differ


# ===========================================================================
# (1) Phi and every partial vs the oracle's SymPy lambdas
# ===========================================================================
@pytest.mark.parametrize("dtype_name", ["f64", "f32"])
def test_phi_and_all_partials_match_oracle_sympy_on_both_fstar_branches(dtype_name):
    pot = potential("hill", dtype_name)
    dt = pot.float_ti
    x = scalar_states(101)
    x_used = x.astype(_NP[dt]).astype(float)  # SymPy at the inputs the device actually saw
    out, out_p, extra = eval_partials(pot, x)
    rtol = _RTOL[dt]
    worst = np.zeros(15)
    for i, row in enumerate(x_used):
        ref = sympy_partials(row, dtype=dt)
        err = partial_relative_errors(out[i, :15], ref)
        worst = np.maximum(worst, err)
        fs, dfs = orc.fstar_of(row[3], MAT)
        assert extra[i, 0] == pytest.approx(fs, rel=rtol)
        assert extra[i, 1] == pytest.approx(dfs, rel=rtol)
        assert out[i, 15] == pytest.approx(1.5 * MAT["q2"] * row[1] / row[2], rel=rtol)
        assert out[i, 16] == 1.0
    report = dict(zip(PHI_PARTIAL_NAMES, (f"{e:.2e}" for e in worst), strict=False))
    print(f"[GTN potential] partials vs SymPy worst RELATIVE error ({dtype_name}): {report}")
    assert np.all(worst <= rtol), report
    # both branches were exercised
    assert np.any(x[:, 3] <= MAT["fc"]) and np.any(x[:, 3] > MAT["fc"])
    # phi() equals the Phi entry of phi_partials() to three ulps of max|Phi|: two inlined
    # evaluations whose shared terms (fs*ch, q/S) have different uses, so they contract
    # differently once the optimizer flags are off (one ulp, both dtypes).
    # Palette variants equal the baked ones to a few ulp (baked parameters are
    # compile-time constants that LLVM may fold).
    _assert_within_ulps(extra[:, 2], out[:, 0], dtype=_NP[dt])
    ulp = _PALETTE_ULP[dt]
    np.testing.assert_allclose(out_p, out, rtol=ulp, atol=ulp * np.max(np.abs(out)))
    np.testing.assert_allclose(
        extra[:, 3:6], extra[:, 0:3], rtol=ulp, atol=ulp * np.max(np.abs(extra))
    )


def test_palette_card_with_different_q1_fc_xk_matches_sympy():
    """m2: a palette card whose q1, q2, fc and xk all differ from the baked card."""
    pot = potential("hill")
    prm = card_row(CARD_2)
    assert np.all(np.abs(prm - PRM_ROW) > 1e-2)
    x = scalar_states(202)
    x[:, 3] = np.linspace(0.0, 0.33, len(x))  # both branches of CARD_2 and beyond its ff
    _out, out_p, extra = eval_partials(pot, x, prm=prm)
    worst = 0.0
    for i, row in enumerate(x):
        ref = sympy_partials(row, card=CARD_2)
        worst = max(worst, float(partial_relative_errors(out_p[i, :15], ref).max()))
        fs, dfs = orc.fstar_of(row[3], {**MAT, **CARD_2})
        assert extra[i, 3] == pytest.approx(fs, rel=1e-14)
        assert extra[i, 4] == pytest.approx(dfs, rel=1e-14)
    assert worst <= 1e-10, worst
    sig, alpha, S, _f = flow_states(203)
    f = np.array([0.05, 0.1, 0.12, 0.2, 0.29, 0.31])
    dev = eval_flow(pot, sig, alpha, S, f, prm=prm)
    worst_flow = 0.0
    for i in range(len(sig)):
        ref = sympy_flow_at("hill", sig[i], alpha[i], S[i], f[i], card=CARD_2)
        for key in ("N", "N_sigma", "N_S", "N_f"):
            worst_flow = max(worst_flow, _norm_err(dev[key][i], ref[key]))
    assert worst_flow <= 1e-10, worst_flow
    print(f"[GTN potential] palette card 2 vs SymPy: partials {worst:.3e}, flow {worst_flow:.3e}")


# ===========================================================================
# (2) N and N_sigma vs a SymPy tensor gradient of Phi(sigma)
# ===========================================================================
@pytest.mark.parametrize(
    "kind, dtype_name",
    [("hill", "f64"), ("j2", "f64"), ("sd", "f64"), ("hill", "f32")],
)
def test_flow_direction_and_raw_column_jacobian_match_sympy(kind, dtype_name):
    pot = potential(kind, dtype_name)
    rtol = _RTOL[pot.float_ti]
    sig, alpha, S, f = flow_states(7 + len(kind))
    dev = eval_flow(pot, sig, alpha, S, f)
    worst = dict.fromkeys(("Phi", "N", "N_sigma", "N_alpha", "N_S", "N_f"), 0.0)
    min_hn_asym = min_nsig_asym = np.inf
    for i in range(len(sig)):
        al_i, s_i, f_i = dev["state"][i]
        ref = sympy_flow_at(kind, dev["sig"][i], al_i, s_i, f_i, dtype=pot.float_ti)
        assert dev["apex"][i] == 0 and dev["adm_flow"][i] == 1
        scale_phi = (dev["q"][i] / s_i) ** 2 + 3.0
        worst["Phi"] = max(worst["Phi"], abs(dev["Phi"][i] - ref["Phi"]) / scale_phi)
        for key in ("N", "N_sigma", "N_S", "N_f"):
            worst[key] = max(worst[key], _norm_err(dev[key][i], ref[key]))
        if kind == "sd":
            worst["N_alpha"] = max(worst["N_alpha"], _norm_err(dev["N_alpha"][i], ref["N_alpha"]))
        else:
            assert np.all(dev["N_alpha"][i] == 0.0) and np.all(ref["N_alpha"] == 0.0)
        # flow_direction and flow_derivatives agree on N
        np.testing.assert_allclose(dev["N_dir"][i], dev["N"][i], rtol=10 * rtol, atol=0.0)
        # Raw-column convention: Hn is unsymmetric (G Hn is symmetric) and is used
        # as returned. N_sigma = G^-1 Hess_raw(Phi): G N_sigma is symmetric, and its
        # antisymmetric part must equal SymPy's (it is reproduced, never removed).
        # For a quadratic criterion (Hill48, J2) the Hn asymmetry cancels exactly
        # against Phi_qq n n^T G; for the non-quadratic SD criterion it does not.
        hn, nsig = dev["Hn"][i], dev["N_sigma"][i]
        hn_asym = float(np.max(np.abs(hn - hn.T)) / np.max(np.abs(hn)))
        min_hn_asym = min(min_hn_asym, hn_asym)
        assert hn_asym > 1.0e-2
        for mat_ in (np.diag(G_DIAG) @ hn, np.diag(G_DIAG) @ nsig):
            assert np.max(np.abs(mat_ - mat_.T)) <= 50 * rtol * np.max(np.abs(mat_))
        ref_asym = ref["N_sigma"] - ref["N_sigma"].T
        assert np.max(np.abs((nsig - nsig.T) - ref_asym)) <= 10 * rtol * np.max(np.abs(nsig))
        nsig_asym = float(np.max(np.abs(nsig - nsig.T)) / np.max(np.abs(nsig)))
        min_nsig_asym = min(min_nsig_asym, nsig_asym)
        if kind == "sd":
            assert nsig_asym > 1.0e-3
    for key, value in worst.items():
        assert value <= rtol, (key, value)
    if pot.float_ti == ti.f64:
        # the palette path equals the baked path to a few ulp
        pal = eval_flow(pot, sig, alpha, S, f, prm=PRM_ROW)
        for key in ("Phi", "q", "p", "N", "N_sigma", "N_alpha", "N_S", "N_f", "N_dir"):
            assert _norm_err(pal[key], dev[key]) <= _PALETTE_ULP[ti.f64], key
    print(
        f"[GTN potential] flow vs SymPy worst errors ({kind}, {dtype_name}): {worst}; "
        f"min rel asymmetry Hn={min_hn_asym:.3e}, N_sigma={min_nsig_asym:.3e}"
    )


# ===========================================================================
# (3) Central differences of the device N
# ===========================================================================
def _fd_columns(pot, sig, alpha, S, f):
    """Central differences of device N in sigma (raw), alpha, S and f."""
    h_sig = 1.0e-4 * np.max(np.abs(sig))
    h_al, h_s, h_f = 1.0e-6, 1.0e-4 * S, 1.0e-7
    rows, states = [], []
    for j in range(6):
        for sgn in (1.0, -1.0):
            e = np.zeros(6)
            e[j] = sgn * h_sig
            rows.append(sig + e)
            states.append((alpha, S, f))
    for d_al, d_s, d_f in ((h_al, 0, 0), (0, h_s, 0), (0, 0, h_f)):
        for sgn in (1.0, -1.0):
            rows.append(sig)
            states.append((alpha + sgn * d_al, S + sgn * d_s, f + sgn * d_f))
    states = np.array(states)
    out = eval_flow(pot, np.array(rows), states[:, 0], states[:, 1], states[:, 2])["N"]
    cols = [(out[2 * j] - out[2 * j + 1]) / (2 * h_sig) for j in range(6)]
    fd_sigma = np.column_stack(cols)
    fd_alpha = (out[12] - out[13]) / (2 * h_al)
    fd_s = (out[14] - out[15]) / (2 * h_s)
    fd_f = (out[16] - out[17]) / (2 * h_f)
    return fd_sigma, fd_alpha, fd_s, fd_f


@pytest.mark.parametrize("kind", ["hill", "sd"])
def test_flow_derivatives_match_central_differences(kind):
    pot = potential(kind)
    sig, alpha, S, f = flow_states(31, count=4)
    f = np.array([0.05, 0.11, 0.18, 0.23])  # every point at least 0.03 away from fc
    dev = eval_flow(pot, sig, alpha, S, f)
    worst = {"N_sigma": 0.0, "N_alpha": 0.0, "N_S": 0.0, "N_f": 0.0}
    for i in range(len(sig)):
        fd_sigma, fd_alpha, fd_s, fd_f = _fd_columns(pot, sig[i], alpha[i], S[i], f[i])
        worst["N_sigma"] = max(worst["N_sigma"], _norm_err(dev["N_sigma"][i], fd_sigma))
        worst["N_S"] = max(worst["N_S"], _norm_err(dev["N_S"][i], fd_s))
        worst["N_f"] = max(worst["N_f"], _norm_err(dev["N_f"][i], fd_f))
        if kind == "sd":
            worst["N_alpha"] = max(worst["N_alpha"], _norm_err(dev["N_alpha"][i], fd_alpha))
        else:
            assert np.max(np.abs(fd_alpha)) == 0.0
    for key, value in worst.items():
        assert value <= 1.0e-6, (key, value)
    print(f"[GTN potential] flow derivatives vs central differences ({kind}): {worst}")


# ===========================================================================
# (4) J2 criterion: equality with the existing GursonTvergaardNeedleman hook
# ===========================================================================
def test_j2_phi_equals_existing_gtn_hook_and_live_candidate_difference():
    pot = potential("j2")
    gtn = GursonTvergaardNeedleman(
        FStarTvergaard(MAT["q1"], MAT["fc"], MAT["ff"]), MAT["q1"], MAT["q2"]
    )
    rng = np.random.default_rng(404)
    sig = rng.normal(size=(9, 6)) * 200.0
    sig[:, :3] += rng.uniform(-300.0, 300.0, size=(9, 1))
    S = rng.uniform(300.0, 420.0, 9)
    f = np.array([0.0, 0.04, 0.12, 0.15, 0.151, 0.19, 0.24, 0.25, 0.26])
    dev = eval_flow(pot, sig, 0.0, S, f)
    # J2 criterion q is the von Mises stress, p is the tension-positive mean stress
    for i in range(len(sig)):
        s_dev = orc.P_DEV @ sig[i]
        assert dev["q"][i] == pytest.approx(math.sqrt(1.5 * orc.contract(s_dev, s_dev)), rel=1e-13)
        assert dev["p"][i] == pytest.approx(float(DELTA @ sig[i]) / 3.0, rel=1e-14, abs=1e-12)
    x = np.column_stack([dev["q"], dev["p"], S, f])
    phi_gtn = np.zeros(len(x))
    _cached("gtn", gtn, lambda: _gtn_kernel(gtn))(np.ascontiguousarray(x), phi_gtn)
    diff = np.abs(dev["Phi"] - phi_gtn)
    # f <= fc, the Xk branch below ff, and (potential level) above ff: identical expressions
    assert np.all(diff <= 1.0e-14), diff
    # the scalar phi() path agrees with the stress path at the same (q, p, S, f)
    _out, _out_p, extra = eval_partials(pot, x)
    assert np.all(np.abs(extra[:, 2] - phi_gtn) <= 1.0e-14)
    # Documented difference: the existing hook clamps |a| at 200; the generalized
    # potential is unclamped and admissible up to 0.9 ln(max_float) (~638.8 in f64).
    s_val, a_val = 350.0, 250.0
    row = np.array([[300.0, a_val * 2.0 * s_val / (3.0 * MAT["q2"]), s_val, 0.1]])
    out, _, _ = eval_partials(pot, row)
    clamped = np.zeros(1)
    _cached("gtn", gtn, lambda: _gtn_kernel(gtn))(np.ascontiguousarray(row), clamped)
    ref = sympy_partials(row[0])
    assert out[0, 16] == 1.0
    assert out[0, 0] == pytest.approx(ref[0], rel=1e-12)
    assert abs(clamped[0] - out[0, 0]) > 1.0e-3 * abs(out[0, 0])
    print(f"[GTN potential] J2 vs GursonTvergaardNeedleman max |dPhi| = {diff.max():.3e}")


# ===========================================================================
# (5) Degenerate limits expressible at potential level (spec § 11, § 7.4)
# ===========================================================================
def test_zero_porosity_gives_matrix_potential_and_associative_flow():
    pot = potential("hill")
    rows = np.array(
        [[300.0, 120.0, 310.0, 0.0], [450.0, -400.0, 380.0, 0.0], [380.0, 0.0, 380.0, 0.0]]
    )
    out, _, _ = eval_partials(pot, rows)
    for i, (q, _p, S, _f) in enumerate(rows):
        assert abs(out[i, 0] - ((q / S) * (q / S) - 1.0)) <= 2.0 * np.finfo(float).eps
        for name in ("Phi_p", "Phi_pp", "Phi_pS"):
            assert out[i, PHI_PARTIAL_NAMES.index(name)] == 0.0
    assert out[2, 0] == pytest.approx(0.0, abs=1e-15)  # q = S on the surface
    sig, alpha, S, _ = flow_states(55, count=3)
    dev = eval_flow(pot, sig, alpha, S, 0.0)
    for i in range(3):
        expected = 2.0 * dev["q"][i] / S[i] ** 2 * dev["n"][i]
        np.testing.assert_allclose(dev["N"][i], expected, rtol=1e-14, atol=0.0)
        assert abs(float(DELTA @ dev["N"][i])) <= 1e-14 * np.max(np.abs(dev["N"][i]))


def test_cosh_guard_is_a_dtype_aware_admissibility_flag_not_a_clamp():
    assert cosh_argument_bound(ti.f64) == pytest.approx(0.9 * math.log(np.finfo(np.float64).max))
    assert cosh_argument_bound(ti.f32) == pytest.approx(0.9 * math.log(np.finfo(np.float32).max))
    assert 638.0 < cosh_argument_bound(ti.f64) < 639.0 and 79.0 < cosh_argument_bound(ti.f32) < 80.0
    s_val = 300.0

    def row(a, f, q=200.0):
        return [q, a * 2.0 * s_val / (3.0 * MAT["q2"]), s_val, f]

    pot = potential("hill")
    rows = np.array(
        [row(600.0, 0.1), row(650.0, 0.1), row(-650.0, 0.1), row(5000.0, 0.0), row(600.0, 0.0)]
    )
    out, _, _ = eval_partials(pot, rows)
    assert list(out[:, 16]) == [1.0, 0.0, 0.0, 1.0, 1.0]
    assert np.all(np.isfinite(out[0, :15]))
    # fstar = 0: cosh term exactly zero and check skipped, even where cosh overflows
    for i in (3, 4):
        q, _p, s, _f = rows[i]
        assert out[i, 0] == pytest.approx((q / s) ** 2 - 1.0, rel=1e-15)
        for name in ("Phi_p", "Phi_S", "Phi_pp", "Phi_pS", "Phi_SS"):
            assert np.isfinite(out[i, PHI_PARTIAL_NAMES.index(name)])
    # not a clamp: within the band the value is the unclamped SymPy value
    ref = sympy_partials(rows[0])
    assert out[0, 0] == pytest.approx(ref[0], rel=1e-12)
    pot32 = potential("hill", "f32")
    out32, _, _ = eval_partials(pot32, np.array([row(79.0, 0.1), row(81.0, 0.1), row(81.0, 0.0)]))
    assert list(out32[:, 16]) == [1.0, 0.0, 1.0]


def test_q2_zero_removes_hydrostatic_flow():
    pot = potential("hill")
    prm = np.array([MAT["q1"], 0.0, MAT["fc"], XK])
    sig, alpha, S, f = flow_states(66, count=4)
    dev = eval_flow(pot, sig, alpha, S, f, prm=prm)
    rows = np.column_stack([dev["q"], dev["p"], S, f])
    _, out_p, _ = eval_partials(pot, rows, prm=prm)
    for name in ("Phi_p", "Phi_pp", "Phi_pS", "Phi_pf"):
        assert np.all(out_p[:, PHI_PARTIAL_NAMES.index(name)] == 0.0)
    for i in range(4):
        assert abs(float(DELTA @ dev["N"][i])) <= 1e-14 * np.max(np.abs(dev["N"][i]))
        np.testing.assert_array_equal(dev["N_f"][i], np.zeros(6))
        ref = sympy_flow_at("hill", sig[i], alpha[i], S[i], f[i], q2=0.0)
        assert _norm_err(dev["N_sigma"][i], ref["N_sigma"]) <= 1e-10
    # the q2 = 0 card through the baked constructor gives the same flow
    baked = eval_flow(potential("hill", "f64", q2=0.0), sig, alpha, S, f)
    assert _norm_err(baked["N"], dev["N"]) <= _PALETTE_ULP[ti.f64]


@pytest.mark.parametrize("kind", ["hill", "j2"])
def test_apex_uses_the_n_free_rule(kind):
    pot = potential(kind)
    sig = np.array([[200.0, 200.0, 200.0, 0, 0, 0], [-150.0, -150.0, -150.0, 0, 0, 0]])
    S = np.array([320.0, 330.0])
    f = np.array([0.08, 0.2])
    dev = eval_flow(pot, sig, 0.2, S, f)
    assert list(dev["apex"]) == [1, 1] and list(dev["apex_dir"]) == [1, 1]
    for i in range(2):
        assert dev["q"][i] <= apex_threshold_factor(ti.f64) * S[i]
        ph = orc.phi_partials(0.0, float(dev["p"][i]), S[i], f[i], MAT)
        np.testing.assert_allclose(dev["N"][i], ph["p"] * M_VEC, rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(dev["N_dir"][i], ph["p"] * M_VEC, rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(dev["N_sigma"][i], ph["pp"] * np.outer(M_VEC, M_VEC), rtol=1e-13)
        np.testing.assert_allclose(dev["N_S"][i], ph["pS"] * M_VEC, rtol=1e-13)
        np.testing.assert_allclose(dev["N_f"][i], ph["pf"] * M_VEC, rtol=1e-13)
        np.testing.assert_array_equal(dev["N_alpha"][i], np.zeros(6))
    # just off the apex the criterion normal is used again
    near = np.array([[200.0, 200.0, 200.0, 1.0e-3, 0, 0]])
    off = eval_flow(pot, near, 0.2, 320.0, 0.08)
    assert off["apex"][0] == 0 and off["q"][0] > apex_threshold_factor(ti.f64) * 320.0


@pytest.mark.parametrize("kind", ["hill", "j2"])
def test_apex_rule_is_active_for_nonzero_q_below_threshold(kind):
    """M1: q > 0 but q <= 32 eps S, so the criterion n and Hn are real and must be dropped."""
    pot = potential(kind)
    s_val, f = 3.0e8, 0.08
    sig = np.array(
        [[1.0e8, 1.0e8, 1.0e8, 1.0e-7, 0.0, 0.0], [1.0e8, 1.0e8, 1.0e8, 0.0, -6.0e-8, 5.0e-8]]
    )
    dev = eval_flow(pot, sig, 0.2, s_val, f)
    threshold = apex_threshold_factor(ti.f64) * s_val
    margins = []
    for i in range(2):
        q, p = dev["q"][i], dev["p"][i]
        assert 0.0 < q <= threshold and dev["apex"][i] == 1 and dev["apex_dir"][i] == 1
        n, hn = dev["n"][i], dev["Hn"][i]
        assert np.max(np.abs(n)) > 0.1  # a genuine (non-zero) criterion normal is discarded
        ph = orc.phi_partials(q, p, s_val, f, MAT)
        apex_sigma = ph["pp"] * np.outer(M_VEC, M_VEC)
        unguarded = ph["q"] * hn + ph["qq"] * np.outer(n, G_DIAG * n) + apex_sigma
        np.testing.assert_allclose(dev["N_sigma"][i], apex_sigma, rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(dev["N"][i], ph["p"] * M_VEC, rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(dev["N_dir"][i], ph["p"] * M_VEC, rtol=1e-13, atol=0.0)
        np.testing.assert_array_equal(dev["N_alpha"][i], np.zeros(6))
        margins.append(_norm_err(unguarded, apex_sigma))
        assert margins[-1] > 1.0e-2
    print(
        f"[GTN potential] non-vacuous apex ({kind}): unguarded N_sigma differs by >= {min(margins):.3e}"
    )


def test_fstar_zero_beyond_exp_range_gives_nan_free_flow():
    """m1: at fstar = 0 and |a| beyond exp range, N_f = Phi_pf m carries inf, never NaN."""
    pot = potential("hill")
    s_val = 300.0
    rng = np.random.default_rng(909)
    sig = rng.normal(size=(2, 6)) * 100.0
    sig[0, :3] += 1.0e6  # a = 5000
    sig[1, :3] -= 1.0e6  # a = -5000
    dev = eval_flow(pot, sig, 0.2, s_val, 0.0)
    assert list(dev["adm_flow"]) == [1, 1] and list(dev["adm_value"]) == [1, 1]
    for i, sign in enumerate((1.0, -1.0)):
        for key in ("Phi", "N", "N_sigma", "N_alpha", "N_S", "N_dir"):
            assert np.all(np.isfinite(dev[key][i])), key
        n_f = dev["N_f"][i]
        assert not np.any(np.isnan(n_f))
        np.testing.assert_array_equal(n_f[3:], np.zeros(3))
        assert np.all(n_f[:3] == sign * np.inf)
        np.testing.assert_allclose(
            dev["N"][i], 2.0 * dev["q"][i] / s_val**2 * dev["n"][i], rtol=1e-14
        )
    rows = np.column_stack([dev["q"], dev["p"], [s_val, s_val], [0.0, 0.0]])
    out, _, _ = eval_partials(pot, rows)
    for name in (
        "Phi_f",
        "Phi_pf",
        "Phi_Sf",
    ):  # documented: the stress return must check finiteness
        col = out[:, PHI_PARTIAL_NAMES.index(name)]
        assert np.all(np.isinf(col)) and not np.any(np.isnan(col)), name
    finite = [k for k in PHI_PARTIAL_NAMES if k not in ("Phi_f", "Phi_pf", "Phi_Sf")]
    assert np.all(np.isfinite(out[:, [PHI_PARTIAL_NAMES.index(k) for k in finite]]))


def _api_kernel(pot):
    dt = pot.float_ti
    make_cp = crit_param_factory(pot)

    @ti.kernel
    def run(
        sig: ti.types.ndarray(dtype=dt, ndim=2),
        state: ti.types.ndarray(dtype=dt, ndim=2),
        vec: ti.types.ndarray(dtype=dt, ndim=3),
        parts: ti.types.ndarray(dtype=dt, ndim=3),
        flags: ti.types.ndarray(dtype=ti.i32, ndim=2),
    ):
        for i in range(sig.shape[0]):
            s = ti.Vector.zero(dt, 6)
            for k in ti.static(range(6)):
                s[k] = sig[i, k]
            al, sv, fv = state[i, 0], state[i, 1], state[i, 2]
            cp = make_cp()
            q, n, hn, qa, na = pot.criterion.value_grad_hess(s, al, cp)
            p = pot.pressure(s)
            fl, _fls, _fla, _fl_s, _fl_f, apex, adm, partials = pot.flow_terms(
                q, n, hn, qa, na, p, sv, fv
            )
            direct = pot.phi_partials(q, p, sv, fv)
            fd, apex2, adm2 = pot.flow_direction_terms(q, n, p, sv, fv)
            for k in ti.static(range(6)):
                vec[i, 0, k] = fl[k]
                vec[i, 1, k] = fd[k]
            for k in ti.static(range(_N_PARTIALS)):
                parts[i, 0, k] = ti.cast(partials[k], dt)
                parts[i, 1, k] = ti.cast(direct[k], dt)
            flags[i, 0] = apex
            flags[i, 1] = adm
            flags[i, 2] = apex2
            flags[i, 3] = adm2

    return run


def test_flow_terms_returns_its_partials_and_n_only_accessor_matches():
    """flow_terms exposes its partials; flow_direction_terms needs only (q, n, p)."""
    pot = potential("hill")
    sig, alpha, S, f = flow_states(515, count=4)
    sig[3] = [150.0, 150.0, 150.0, 0.0, 0.0, 0.0]  # one apex state
    dev = eval_flow(pot, sig, alpha, S, f)
    n = len(sig)
    vec = np.zeros((n, 2, 6))
    parts = np.zeros((n, 2, _N_PARTIALS))
    flags = np.zeros((n, 4), dtype=np.int32)
    _cached("api", pot, lambda: _api_kernel(pot))(
        np.ascontiguousarray(sig), np.ascontiguousarray(dev["state"]), vec, parts, flags
    )
    # flow_terms() returns phi_partials() of the same (q, p, S, f), but the two inlined
    # copies keep different live outputs (flow_terms drops Phi_s, Phi_ss, ...), so their
    # FMA contraction differs with the optimizer flags off (CUDA: one ulp of
    # Phi_p). Three ulps per partial: the partials carry different units and scales.
    for k in range(_N_PARTIALS):
        _assert_within_ulps(parts[:, 0, k], parts[:, 1, k])
    assert _norm_err(vec[:, 0], dev["N"]) <= 1e-15
    assert _norm_err(vec[:, 1], dev["N_dir"]) <= 1e-15
    assert list(flags[:, 0]) == list(dev["apex"]) == list(flags[:, 2]) == [0, 0, 0, 1]
    assert list(flags[:, 1]) == list(flags[:, 3]) == [1, 1, 1, 1]


def test_pressure_pairing_and_fstar_branch_slopes():
    pot = potential("hill")
    q, s_val, f = 250.0, 340.0, 0.1
    rows = np.array([[q, 180.0, s_val, f], [q, -180.0, s_val, f], [q, 0.0, s_val, f]])
    out, _, _ = eval_partials(pot, rows)
    i_p = PHI_PARTIAL_NAMES.index("Phi_p")
    assert out[0, 0] == out[1, 0]  # Phi(+p) = Phi(-p)
    assert out[0, i_p] == -out[1, i_p] and out[0, i_p] > 0.0  # tau = Phi_p follows the sign of p
    assert out[2, i_p] == 0.0
    fc = MAT["fc"]
    fr = np.array([[q, 10.0, s_val, fc], [q, 10.0, s_val, fc - 1e-9], [q, 10.0, s_val, fc + 1e-9]])
    _, _, extra = eval_partials(pot, fr)
    assert (extra[0, 0], extra[0, 1]) == (fc, 1.0)  # strict f > fc: f = fc is the left branch
    assert extra[1, 1] == 1.0 and extra[2, 1] == pytest.approx(XK, rel=1e-15)
    assert abs(extra[2, 0] - extra[1, 0]) < 1e-9 * (1.0 + XK) * 1.01


# ===========================================================================
# (6) Deliberate mutations are detected with margins
# ===========================================================================
def _mutant_flow(dev, i, mutation):
    """Host reconstruction of N / N_sigma from device outputs under one mutation."""
    q, p = dev["q"][i], dev["p"][i]
    _al, s_val, f = dev["state"][i]
    ph = orc.phi_partials(q, p, s_val, f, MAT)
    n, hn = dev["n"][i], dev["Hn"][i]
    metric = np.diag(G_DIAG)
    if mutation == "half_shear":
        n, hn = n / G_DIAG, hn / G_DIAG[:, None]
    elif mutation == "double_shear":
        n, hn = n * G_DIAG, hn * G_DIAG[:, None]
    elif mutation == "hessian_symmetrization":
        hn = 0.5 * (hn + hn.T)
    elif mutation == "omitted_G":
        metric = np.eye(6)
    flow = ph["q"] * n + ph["p"] * M_VEC
    flow_sigma = (
        ph["q"] * hn + ph["qq"] * np.outer(n, metric @ n) + ph["pp"] * np.outer(M_VEC, M_VEC)
    )
    return flow, flow_sigma


@pytest.mark.parametrize(
    "mutation", ["half_shear", "double_shear", "omitted_G", "hessian_symmetrization"]
)
def test_metric_shear_and_hessian_mutations_are_detected(mutation):
    pot = potential("hill")
    sig, alpha, S, f = flow_states(77, count=3)
    dev = eval_flow(pot, sig, alpha, S, f)
    margins = []
    for i in range(3):
        fd_sigma = _fd_columns(pot, sig[i], alpha[i], S[i], f[i])[0]
        ref = sympy_flow_at("hill", sig[i], alpha[i], S[i], f[i])
        _good_n, good_sig = _mutant_flow(dev, i, "none")
        # the host reconstruction of the unmutated formula reproduces the device
        assert _norm_err(good_sig, dev["N_sigma"][i]) <= 1e-13
        bad_n, bad_sig = _mutant_flow(dev, i, mutation)
        e_sig_good = _norm_err(dev["N_sigma"][i], fd_sigma)
        e_sig_bad = _norm_err(bad_sig, fd_sigma)
        assert e_sig_bad > 1.0e-2 and e_sig_bad > 1.0e4 * e_sig_good, (e_sig_bad, e_sig_good)
        margins.append((e_sig_bad, e_sig_good))
        assert _norm_err(bad_sig, ref["N_sigma"]) > 1.0e4 * _norm_err(
            dev["N_sigma"][i], ref["N_sigma"]
        )
        if mutation in ("half_shear", "double_shear"):
            e_n_good = _norm_err(dev["N"][i], ref["N"])
            assert (
                _norm_err(bad_n, ref["N"]) > 1.0e-2
                and _norm_err(bad_n, ref["N"]) > 1.0e4 * e_n_good
            )
    print(
        f"[GTN potential] mutation {mutation}: N_sigma vs FD mutant >= "
        f"{min(m[0] for m in margins):.3e}, exact <= {max(m[1] for m in margins):.3e}"
    )


def test_partial_minus_mean_pressure_mutation_is_detected():
    sig, alpha, S, f = flow_states(88, count=4)
    sig[:, :3] += 150.0  # clear hydrostatic part so that Phi_p is significant
    good = eval_flow(potential("hill"), sig, alpha, S, f)
    bad = eval_flow(mutant("minus_mean"), sig, alpha, S, f)
    errs = []
    for i in range(4):
        ref = sympy_flow_at("hill", sig[i], alpha[i], S[i], f[i])
        errs.append((_norm_err(bad["N"][i], ref["N"]), _norm_err(good["N"][i], ref["N"])))
        assert errs[-1][1] <= 1e-10
        assert errs[-1][0] > 1e-6
    print(
        f"[GTN potential] mutation partial_p_minus_mean: N mutant >= {min(e[0] for e in errs):.3e}, "
        f"exact <= {max(e[1] for e in errs):.3e}"
    )


def test_live_candidate_fstar_is_not_capped():
    pot = potential("hill")
    f_live = MAT["ff"] + 0.01
    row = np.array([[280.0, 90.0, 330.0, f_live]])
    out, _, extra = eval_partials(pot, row)
    uncapped = MAT["fc"] + XK * (f_live - MAT["fc"])
    assert extra[0, 0] == pytest.approx(uncapped, rel=1e-15) and extra[0, 0] > 1.0 / MAT["q1"]
    assert extra[0, 1] == pytest.approx(XK, rel=1e-15)
    capped = min(uncapped, 1.0 / MAT["q1"])  # mutation: cap at fstar_u, slope 0
    assert extra[0, 0] - capped > 0.5 * XK * 0.01
    ref = sympy_partials(row[0])
    assert out[0, 0] == pytest.approx(ref[0], rel=1e-12)
    q, p, s_val, _ = row[0]
    phi_capped = orc.phi_value(q, p, s_val, capped, MAT["q1"], MAT["q2"], MAT["q1"] ** 2)
    assert abs(phi_capped - out[0, 0]) > 1.0e-3
    assert out[0, PHI_PARTIAL_NAMES.index("Phi_f")] == pytest.approx(ref[4], rel=1e-12)
    assert abs(ref[4]) > 1e-2  # a capped slope (0) would be detected


def test_q3_rule_endpoint_and_inconsistent_q3_rejected():
    pot = potential("hill")
    out, _, _ = eval_partials(pot, np.array([[0.0, 0.0, 300.0, MAT["ff"]]]))
    assert abs(out[0, 0]) <= 1e-14  # Phi(0, 0, S, fstar_u) = -(1 - q1 fstar_u)^2 = 0
    q1 = MAT["q1"]
    mutated = orc.phi_value(0.0, 0.0, 300.0, 1.0 / q1, q1, MAT["q2"], 1.2 * q1**2)
    assert abs(mutated) > 1.0e-2  # consuming q3 != q1^2 moves the endpoint
    with pytest.raises(ValueError, match=r"explicit q3 must equal q1\^2"):
        GeneralizedGTNParams(**CARD, q3=1.2 * q1**2)
    accepted = GeneralizedGTNParams(**CARD, q3=q1**2 * (1.0 + 4.0e-13))
    assert accepted.q3 == q1 * q1  # the configured value is never consumed


# ===========================================================================
# (7) Parameter validation
# ===========================================================================
@pytest.mark.parametrize(
    "override, message",
    [
        ({"q1": 0.0}, r"q1 > 0 and q2 >= 0 required"),
        ({"q1": -1.0}, r"q1 > 0 and q2 >= 0 required"),
        ({"q2": -0.1}, r"q1 > 0 and q2 >= 0 required"),
        ({"fc": -0.01}, r"0 <= fc < ff < 1 required"),
        ({"fc": 0.25}, r"0 <= fc < ff < 1 required"),
        ({"ff": 1.0}, r"0 <= fc < ff < 1 required"),
        ({"q1": 5.0, "fc": 0.21, "ff": 0.3}, r"1/q1 > fc required \(Xk > 0\)"),
        ({"q3": 1.2 * 2.25}, r"explicit q3 must equal q1\^2"),
        ({"q3": 2.25 * (1.0 + 2.0e-12)}, r"explicit q3 must equal q1\^2"),
        ({"fstar_fail": 1.0 / 1.5}, r"fstar\(fc\) < fstar_fail < 1/q1 required"),
        ({"fstar_fail": 0.15}, r"fstar\(fc\) < fstar_fail < 1/q1 required"),
        ({"q1": 5.0, "fc": 0.19, "ff": 0.3}, r"fstar_fail must be configured explicitly"),
        ({"f_N_strain": -1.0e-3}, r"nucleation amplitudes must be nonnegative"),
        ({"f_N_stress": -1.0e-3}, r"nucleation amplitudes must be nonnegative"),
        ({"f_N_strain": 0.04, "eps_N": 0.3}, r"s_N_strain > 0 required when f_N_strain > 0"),
        ({"f_N_strain": 0.04, "s_N_strain": 0.0, "eps_N": 0.3}, r"s_N_strain > 0 required"),
        ({"f_N_stress": 4e-3, "s_N_stress": -80.0, "sig_N": 950.0}, r"s_N_stress > 0 required"),
        ({"s_N_strain": 0.0}, r"s_N_strain > 0 required for a configured width, also when"),
        ({"s_N_stress": -1.0}, r"s_N_stress > 0 required for a configured width, also when"),
        ({"f_N_strain": 0.04, "s_N_strain": 0.1}, r"eps_N must be configured"),
        ({"f_N_stress": 4e-3, "s_N_stress": 80.0}, r"sig_N must be configured"),
        ({"k_w": -0.5}, r"k_w >= 0 required"),
        ({"q1": float("nan")}, r"q1 must be a finite real number"),
        ({"sig_N": float("inf")}, r"sig_N must be a finite real number"),
        ({"q2": True}, r"q2 must be a finite real number"),
    ],
)
def test_parameter_bounds_rejected_with_named_message(override, message):
    with pytest.raises(ValueError, match=message):
        GeneralizedGTNParams(**{**CARD, **override})


def test_parameter_defaults_row_and_accepted_cards():
    prm = GeneralizedGTNParams(
        **CARD,
        f_N_strain=0.04,
        s_N_strain=0.1,
        eps_N=0.3,
        f_N_stress=0.004,
        s_N_stress=80.0,
        sig_N=950.0,
        k_w=1.5,
    )
    assert prm.fstar_fail == pytest.approx(0.9 / 1.5, rel=1e-15) and prm.q3 == 2.25
    assert prm.xk == pytest.approx(XK, rel=1e-15)
    row = dict(zip(GENERALIZED_GTN_PARAM_NAMES, prm.row(), strict=True))
    assert row == {
        "q1": 1.5,
        "q2": 1.0,
        "q3": 2.25,
        "fc": 0.15,
        "ff": 0.25,
        "xk": prm.xk,
        "fstar_fail": prm.fstar_fail,
        "f_N_strain": 0.04,
        "s_N_strain": 0.1,
        "eps_N": 0.3,
        "f_N_stress": 0.004,
        "s_N_stress": 80.0,
        "sig_N": 950.0,
        "k_w": 1.5,
    }
    # default 0.9/q1 <= fc is rejected, an explicit valid fstar_fail is accepted
    assert (
        GeneralizedGTNParams(q1=5.0, q2=1.0, fc=0.19, ff=0.3, fstar_fail=0.195).fstar_fail == 0.195
    )
    # disabled channels carry inert placeholders
    plain = GeneralizedGTNParams(**CARD)
    assert (plain.s_N_strain, plain.eps_N, plain.s_N_stress, plain.sig_N) == (1.0, 0.0, 1.0, 0.0)
    assert GeneralizedGTNParams.from_mapping(CARD) == plain
    with pytest.raises(ValueError, match="unknown keys"):
        GeneralizedGTNParams.from_mapping({**CARD, "xk": 5.0})


def test_potential_constructor_contract():
    params = GeneralizedGTNParams(**CARD)
    with pytest.raises(TypeError, match="GeneralizedGTNParams"):
        GeneralizedAnisotropicGTNPotential(Hill48Criterion(HILL_COEFFS), CARD)
    with pytest.raises(TypeError, match=r"ti\.f32 or ti\.f64"):
        GeneralizedAnisotropicGTNPotential(Hill48Criterion(HILL_COEFFS), params, ti.i32)
    with pytest.raises(ValueError, match="does not match potential dtype"):
        GeneralizedAnisotropicGTNPotential(Hill48Criterion(HILL_COEFFS, ti.f32), params, ti.f64)
    with pytest.raises(ValueError, match="requires a criterion"):
        GeneralizedAnisotropicGTNPotential(None, params)
    # DECISION 8: a criterion without float_ti (bare-literal device code) is f64-only
    with pytest.raises(ValueError, match="declares no float_ti"):
        GeneralizedAnisotropicGTNPotential(J2Criterion(), params, ti.f32)
    assert GeneralizedAnisotropicGTNPotential(J2Criterion(), params, ti.f64).float_ti == ti.f64

    class SquaredHill(Hill48Criterion):
        squared_form = True

    with pytest.raises(NotImplementedError, match="squared_form"):
        GeneralizedAnisotropicGTNPotential(SquaredHill(HILL_COEFFS), params)
    pot = GeneralizedAnisotropicGTNPotential(Hill48Criterion(HILL_COEFFS), params)
    assert pot.squared_form is False and pot.params is params
    assert pot.cosh_arg_max == cosh_argument_bound(ti.f64)


# ===========================================================================
# (8) Dtype-generic device code
# ===========================================================================
_PROBE_TAGS = (
    "fstar",
    "phi_partials",
    "phi_partials_p",
    "value",
    "flow_direction",
    "flow_derivatives",
    "flow_derivatives_p",
    "flow_terms",
    "flow_terms.partials",
    "flow_direction_terms",
)


def _type_probe_kernel(pot, seen):
    dt = pot.float_ti
    make_cp = crit_param_factory(pot)

    def rec(tag, k, value):
        name = tag if k is None else f"{tag}[{k}]"
        seen.append((name, str(value.ptr.get_rvalue_type())))

    @ti.kernel
    def run(x: ti.types.ndarray(dtype=dt, ndim=1)):
        s = ti.Vector.zero(dt, 6)
        for k in ti.static(range(6)):
            s[k] = x[k]
        al, sv, fv = x[6], x[7], x[8]
        cp = make_cp()
        q1, q2, fc, xk = x[9], x[10], x[11], x[12]
        r0 = pot.fstar(fv)
        r1 = pot.phi_partials(x[0], x[1], sv, fv)
        r2 = pot.phi_partials_p(x[0], x[1], sv, fv, q1, q2, fc, xk)
        r3 = pot.value(s, al, sv, fv, cp)
        r4 = pot.flow_direction(s, al, sv, fv, cp)
        r5 = pot.flow_derivatives(s, al, sv, fv, cp)
        r6 = pot.flow_derivatives_p(s, al, sv, fv, cp, q1, q2, fc, xk)
        q, n, hn, qa, na = pot.criterion.value_grad_hess(s, al, cp)
        p = pot.pressure(s)
        r7 = pot.flow_terms(q, n, hn, qa, na, p, sv, fv)
        r8 = r7[7]
        r9 = pot.flow_direction_terms(q, n, p, sv, fv)
        r7_flow = (r7[0], r7[1], r7[2], r7[3], r7[4], r7[5], r7[6])
        results = (r0, r1, r2, r3, r4, r5, r6, r7_flow, r8, r9)
        for tag, res in ti.static(zip(_PROBE_TAGS, results)):
            for k in ti.static(range(len(res))):
                ti.static(rec(tag, k, res[k]))
        ti.static(rec("phi", None, pot.phi(x[0], x[1], sv, fv)))
        ti.static(rec("pressure", None, pot.pressure(s)))
        ti.static(rec("mean_direction", None, pot.mean_direction()))

    return run


def _probe_types(pot):
    seen = []
    x = np.array(
        [120.0, -30.0, 10.0, 15.0, -8.0, 4.0, 0.2, 320.0, 0.1, *PRM_ROW], dtype=_NP[pot.float_ti]
    )
    _type_probe_kernel(pot, seen)(x)
    return seen


def test_f32_device_code_never_promotes_and_uncast_literal_is_caught():
    seen = _probe_types(potential("hill", "f32"))
    assert len(seen) > 60
    floats = [t for t in seen if "i32" not in t[1]]
    assert floats and all("f32" in t and "f64" not in t for _tag, t in floats), floats
    flags = [tag for tag, t in seen if "i32" in t]
    assert set(flags) >= {
        "phi_partials[16]",
        "value[7]",
        "flow_derivatives[5]",
        "flow_derivatives[6]",
    }
    # mutation: a bare Python literal in one device function promotes to default_fp (f64).
    # (Vector outputs assembled by element assignment are cast back to f32, so the
    # promotion is observed on the scalar outputs that carry it.)
    bad = _probe_types(mutant("uncast", "f32"))
    promoted = {tag for tag, t in bad if "f64" in t}
    assert {"pressure", "value[0]", "value[6]", "flow_terms.partials[0]"} <= promoted, promoted


def test_j2_criterion_potential_is_f64_throughout():
    """M3: the bare-literal J2 criterion is accepted only at f64, where every output is f64."""
    seen = _probe_types(potential("j2"))
    floats = [t for _tag, t in seen if "i32" not in t]
    assert len(floats) > 60 and all("f64" in t and "f32" not in t for t in floats), floats
    with pytest.raises(ValueError, match="declares no float_ti"):
        GeneralizedAnisotropicGTNPotential(J2Criterion(), GeneralizedGTNParams(**CARD), ti.f32)
