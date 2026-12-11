"""Local nonlinear solvers: ``newton_scalar``/``newton_system``, ``condensed_tangent``
and the ``local_solve`` dispatch (analytic/numerical Newton, Powell dogleg).

Every check is against an independent NumPy reference (closed-form or bisection
roots, hand-derived Jacobians), never "ran without error".
"""

import math

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.implicit_local import (
    _fd_jacobian,
    condensed_tangent,
    newton_scalar,
    newton_system,
)
from ticonstit.bricks.local_solvers import (
    BROYDEN,
    LEVENBERG_MARQUARDT,
    NEWTON_ANALYTIC,
    NEWTON_NUMERICAL,
    POWELL_DOGLEG,
    local_solve,
)

_TOL = 1.0e-14  # tight tolerance so the smooth cases show several Newton steps
_MAX_ITER = 50
_LS_MAX_ITER = 10
_LS_ALPHA = 1.0e-4  # Armijo sufficient-decrease constant

# Quadratic (digit-doubling) threshold.
_DIGIT_RATIO_MIN = 1.6


def _max_digit_ratio(res, scale, floor_rel=1.0e-14):
    """Largest single-step gain in correct digits over the strictly-decreasing,
    above-floor tail: ``max_k d_{k+1}/d_k`` with ``d_k = −log10(r_k/scale)``.
    Quadratic ⇒ some step ≳ 2 (digits double); linear ⇒ every step ≈ 1."""
    floor = floor_rel * scale
    d = [-math.log10(v / scale) for v in res if floor < v < scale]
    best = 0.0
    for k in range(len(d) - 1):
        if d[k] > 0.0 and d[k + 1] > d[k]:
            best = max(best, d[k + 1] / d[k])
    return best


# ===========================================================================
# Residual / Jacobian @ti.func callables (ti.template()) for the parity cases.
# ===========================================================================
@ti.func
def _res_2x2(x):
    # Smooth 2x2 system F=[x0²+x1−1, x0+x1²−1]; symmetric root ((√5−1)/2, ·).
    return ti.Vector([x[0] * x[0] + x[1] - 1.0, x[0] + x[1] * x[1] - 1.0], dt=ti.f64)


@ti.func
def _jac_2x2(x):
    return ti.Matrix([[2.0 * x[0], 1.0], [1.0, 2.0 * x[1]]], dt=ti.f64)


@ti.func
def _res_softsign(x):
    # F(x) = x / sqrt(1 + x²)  — a saturating "soft-sign", root at x=0. From a
    # seed like x0=1.5 the FULL Newton step overshoots to the far side and
    # INCREASES ‖F‖, so newton_system's backtracking line search halves α at
    # least once (this is the residual that exercises ls_max_iter / ls_alpha —
    # see test_newton_analytic_matches_newton_system's line-search-live check).
    return ti.Vector([x[0] / ti.sqrt(1.0 + x[0] * x[0])], dt=ti.f64)


@ti.func
def _jac_softsign(x):
    # d/dx [x/√(1+x²)] = (1+x²)^{-3/2}.
    s = 1.0 + x[0] * x[0]
    return ti.Matrix([[1.0 / (s * ti.sqrt(s))]], dt=ti.f64)


@ti.func
def _res_cube(x):
    # F(x) = x³, degenerate (triple) root at x=0 → Newton converges only
    # LINEARLY (x ← (2/3)x), so from x0=1 reaching tol needs ~23 iters. With a
    # deliberately tight max_iter this residual makes max_iter BINDING (the
    # solve stops at the cap, converged=False) — the regime that catches a
    # max_iter / ls_max_iter mis-forward.
    return ti.Vector([x[0] * x[0] * x[0]], dt=ti.f64)


@ti.func
def _jac_cube(x):
    return ti.Matrix([[3.0 * x[0] * x[0]]], dt=ti.f64)


@ti.func
def _res_rosen(x):
    # Stiff Rosenbrock system F=[1000·(x1−x0²), 1−x0], unique root (1,1),
    # cond(J(1,1)) ≈ 5e3. From the classic seed x0=(−1.2, 1) the first
    # Gauss-Newton step overshoots the trust region while the Cauchy step is
    # short (‖p_U‖ < Δ < ‖p_B‖), so the dogleg INTERPOLATION branch is
    # exercised — the curved Rosenbrock valley is the canonical dogleg workout.
    return ti.Vector([1.0e3 * (x[1] - x[0] * x[0]), 1.0 - x[0]], dt=ti.f64)


@ti.func
def _jac_rosen(x):
    return ti.Matrix([[-2.0e3 * x[0], 1.0e3], [-1.0, 0.0]], dt=ti.f64)


@ti.func
def _res_sing(x):
    # F=[(x0−1)² − x1, x1], unique root (1, 0). J=[[2(x0−1), −1],[0, 1]] is
    # exactly SINGULAR at x0=1: from the seed (1, 0.5) newton_system hits its
    # Hadamard guard and bails (converged=False), whereas dogleg's Cauchy
    # fallback (its raison d'être on a singular Jacobian) still reaches the root.
    return ti.Vector([(x[0] - 1.0) * (x[0] - 1.0) - x[1], x[1]], dt=ti.f64)


@ti.func
def _jac_sing(x):
    return ti.Matrix([[2.0 * (x[0] - 1.0), -1.0], [0.0, 1.0]], dt=ti.f64)


@ti.func
def _res_poison(x):
    # NaN-landmine residual for the silent-NaN backstop test. F=[√x0 + 1,
    # x1]: finite at a seed just inside the domain x0 ≥ 0, but the Gauss-Newton
    # step OVERSHOOTS x0 < 0 where ti.sqrt(neg) = NaN — so each early dogleg
    # trial x0+p is poisoned while x0 itself is finite. The residual also FLOORS
    # at 1 (√x0 + 1 ≥ 1), so the solve can never reach tol → converged must stay
    # False. The finiteness backstop must turn the poisoned trial into a finite
    # ρ = −1 (reject + SHRINK Δ) so the trust region contracts past the overshoot
    # and recovers a finite in-domain step, rather than propagating the NaN.
    return ti.Vector([ti.sqrt(x[0]) + 1.0, x[1]], dt=ti.f64)


@ti.func
def _jac_poison(x):
    return ti.Matrix([[0.5 / ti.sqrt(x[0]), 0.0], [0.0, 1.0]], dt=ti.f64)


def _oracle_2x2_root():
    """Independently-derived symmetric root of F=[x²+y−1, x+y²−1].

    At the symmetric root x=y=s, both equations reduce to s²+s−1=0, so
    s=(√5−1)/2. Self-validated by the caller checking ‖F(root)‖≈0.
    """
    s = 0.5 * (math.sqrt(5.0) - 1.0)
    return np.array([s, s])


@ti.func
def _res_sqrt2(x):  # F(x) = x^2 - 2   (smooth, convex; roots ±√2)
    return x * x - 2.0


@ti.func
def _jac_sqrt2(x):  # F'(x) = 2x
    return 2.0 * x


@ti.func
def _res_shift(x):  # F(x) = x + 1   (root at x = -1 — negative on purpose)
    return x + 1.0


@ti.func
def _jac_shift(x):  # F'(x) = 1
    return 1.0


@ti.kernel
def _drive_scalar(
    res_fn: ti.template(),
    jac_fn: ti.template(),
    out: ti.template(),
    x0: ti.f64,
    tol: ti.f64,
    max_iter: ti.i32,
    clamp: ti.template(),
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    x, r, converged, iters = newton_scalar(
        x0, res_fn, jac_fn, tol, max_iter, clamp, ls_max_iter, ls_alpha
    )
    out[0] = x
    out[1] = r
    out[2] = 1.0 if converged else 0.0
    out[3] = ti.cast(iters, ti.f64)


def _run_scalar(
    res_fn,
    jac_fn,
    x0,
    *,
    clamp,
    tol=_TOL,
    max_iter=_MAX_ITER,
    ls_max_iter=_LS_MAX_ITER,
    ls_alpha=_LS_ALPHA,
):
    """Drive newton_scalar once; return (x, residual, converged, iters)."""
    out = ti.field(ti.f64, shape=4)
    _drive_scalar(
        res_fn,
        jac_fn,
        out,
        float(x0),
        float(tol),
        int(max_iter),
        bool(clamp),
        int(ls_max_iter),
        float(ls_alpha),
    )
    vals = out.to_numpy()
    return float(vals[0]), float(vals[1]), bool(vals[2] > 0.5), round(vals[3])


# ===========================================================================
# Driving kernels. Each PARITY kernel runs local_solve AND newton_system on the
# SAME problem/seed/knobs inside ONE kernel and writes both result tuples, so
# the two can be compared with exact == (identical inlined IR ⇒ bit-identical).
# ===========================================================================
@ti.kernel
def _parity2(
    res_fn: ti.template(),
    jac_fn: ti.template(),
    out: ti.template(),
    s0: ti.f64,
    s1: ti.f64,
    algo_flag: ti.template(),
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    x0 = ti.Vector([s0, s1], dt=ti.f64)
    xa, ra, ca, ia = local_solve(
        x0, res_fn, jac_fn, algo_flag, tol, max_iter, ls_max_iter, ls_alpha
    )
    xb, rb, cb, ib = newton_system(x0, res_fn, jac_fn, tol, max_iter, ls_max_iter, ls_alpha)
    out[0], out[1], out[2] = xa[0], xa[1], ra
    out[3], out[4] = 1.0 if ca else 0.0, ti.cast(ia, ti.f64)
    out[5], out[6], out[7] = xb[0], xb[1], rb
    out[8], out[9] = 1.0 if cb else 0.0, ti.cast(ib, ti.f64)


@ti.kernel
def _parity1(
    res_fn: ti.template(),
    jac_fn: ti.template(),
    out: ti.template(),
    s0: ti.f64,
    algo_flag: ti.template(),
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    x0 = ti.Vector([s0], dt=ti.f64)
    xa, ra, ca, ia = local_solve(
        x0, res_fn, jac_fn, algo_flag, tol, max_iter, ls_max_iter, ls_alpha
    )
    xb, rb, cb, ib = newton_system(x0, res_fn, jac_fn, tol, max_iter, ls_max_iter, ls_alpha)
    out[0], out[1] = xa[0], ra
    out[2], out[3] = 1.0 if ca else 0.0, ti.cast(ia, ti.f64)
    out[4], out[5] = xb[0], rb
    out[6], out[7] = 1.0 if cb else 0.0, ti.cast(ib, ti.f64)


@ti.kernel
def _direct1(
    res_fn: ti.template(),
    jac_fn: ti.template(),
    out: ti.template(),
    s0: ti.f64,
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    x0 = ti.Vector([s0], dt=ti.f64)
    x, r, c, it = newton_system(x0, res_fn, jac_fn, tol, max_iter, ls_max_iter, ls_alpha)
    out[0], out[1] = x[0], r
    out[2], out[3] = 1.0 if c else 0.0, ti.cast(it, ti.f64)


def _run_parity2(res_fn, jac_fn, seed, algo_flag, *, tol, max_iter, ls_max_iter, ls_alpha):
    """Run local_solve + newton_system on the same 2-unknown problem.

    Returns ``(local5, direct5)`` numpy arrays ``[x0, x1, res_norm, conv, iters]``.
    """
    out = ti.field(ti.f64, shape=10)
    _parity2(
        res_fn,
        jac_fn,
        out,
        float(seed[0]),
        float(seed[1]),
        algo_flag,
        float(tol),
        int(max_iter),
        int(ls_max_iter),
        float(ls_alpha),
    )
    v = out.to_numpy()
    return v[0:5], v[5:10]


def _run_parity1(res_fn, jac_fn, seed, algo_flag, *, tol, max_iter, ls_max_iter, ls_alpha):
    """Run local_solve + newton_system on the same 1-unknown problem.

    Returns ``(local4, direct4)`` numpy arrays ``[x0, res_norm, conv, iters]``.
    """
    out = ti.field(ti.f64, shape=8)
    _parity1(
        res_fn,
        jac_fn,
        out,
        float(seed[0]),
        algo_flag,
        float(tol),
        int(max_iter),
        int(ls_max_iter),
        float(ls_alpha),
    )
    v = out.to_numpy()
    return v[0:4], v[4:8]


def _run_direct1(res_fn, jac_fn, seed, *, tol, max_iter, ls_max_iter, ls_alpha):
    """Run newton_system alone on a 1-unknown problem → (x, res_norm, conv, iters)."""
    out = ti.field(ti.f64, shape=4)
    _direct1(
        res_fn,
        jac_fn,
        out,
        float(seed[0]),
        float(tol),
        int(max_iter),
        int(ls_max_iter),
        float(ls_alpha),
    )
    v = out.to_numpy()
    return float(v[0]), float(v[1]), bool(v[2] > 0.5), round(v[3])


# ===========================================================================
# Driving kernels: run local_solve(algo_flag) on a 2-unknown problem, and
# a kernel exposing the SHARED _fd_jacobian @ti.func directly so the FD Jacobian
# unit test hits byte-for-byte the code newton_numerical uses.
# ===========================================================================
@ti.kernel
def _solve2(
    res_fn: ti.template(),
    jac_fn: ti.template(),
    out: ti.template(),
    s0: ti.f64,
    s1: ti.f64,
    algo_flag: ti.template(),
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    x0 = ti.Vector([s0, s1], dt=ti.f64)
    x, r, c, it = local_solve(x0, res_fn, jac_fn, algo_flag, tol, max_iter, ls_max_iter, ls_alpha)
    out[0], out[1], out[2] = x[0], x[1], r
    out[3], out[4] = 1.0 if c else 0.0, ti.cast(it, ti.f64)


@ti.kernel
def _direct2(
    res_fn: ti.template(),
    jac_fn: ti.template(),
    out: ti.template(),
    s0: ti.f64,
    s1: ti.f64,
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    x0 = ti.Vector([s0, s1], dt=ti.f64)
    x, r, c, it = newton_system(x0, res_fn, jac_fn, tol, max_iter, ls_max_iter, ls_alpha)
    out[0], out[1], out[2] = x[0], x[1], r
    out[3], out[4] = 1.0 if c else 0.0, ti.cast(it, ti.f64)


def _run_solve2(res_fn, jac_fn, seed, algo_flag, *, tol, max_iter, ls_max_iter, ls_alpha):
    """Run local_solve(algo_flag) on a 2-unknown problem → [x0, x1, res, conv, iters]."""
    out = ti.field(ti.f64, shape=5)
    _solve2(
        res_fn,
        jac_fn,
        out,
        float(seed[0]),
        float(seed[1]),
        algo_flag,
        float(tol),
        int(max_iter),
        int(ls_max_iter),
        float(ls_alpha),
    )
    return out.to_numpy()


def _run_direct2(res_fn, jac_fn, seed, *, tol, max_iter, ls_max_iter, ls_alpha):
    """Run newton_system alone on a 2-unknown problem → [x0, x1, res, conv, iters]."""
    out = ti.field(ti.f64, shape=5)
    _direct2(
        res_fn,
        jac_fn,
        out,
        float(seed[0]),
        float(seed[1]),
        float(tol),
        int(max_iter),
        int(ls_max_iter),
        float(ls_alpha),
    )
    return out.to_numpy()


# ---------------------------------------------------------------------------
# Coupled implicit return F(Y, eps) = 0 with stress sigma(Y, eps), driving an
# outer Newton on sigma(eps) = sigma* with the condensed tangent as Jacobian.
#
#   F0 = Y0 + a*Y0^3 + b*Y1 - eps0,  F1 = Y1 + c*Y1^3 + e*Y0 - eps1   (F_,eps = -I)
#   sigma0 = 2.0*Y0 + 0.5*Y1 + 3.2*eps0,  sigma1 = 0.3*Y0 + 1.5*Y1 + 1.6*eps1
#
# The condensation correction -sigma_,Y F_,Y^-1 F_,eps is ~34% of Cep, so the
# un-condensed sigma_,eps is a genuinely wrong Jacobian (linear convergence only).
# ---------------------------------------------------------------------------
_CT_A, _CT_B, _CT_C, _CT_E = 0.4, 0.25, 0.4, 0.25  # inner nonlinearity/coupling
_CT_SIG_Y = ti.Matrix([[2.0, 0.5], [0.3, 1.5]], dt=ti.f64)  # σ_,Y
_CT_SIG_EPS = ti.Matrix([[3.2, 0.0], [0.0, 1.6]], dt=ti.f64)  # σ_,ε (= diag(0.4,0.2)·8)
_CT_F_EPS = ti.Matrix([[-1.0, 0.0], [0.0, -1.0]], dt=ti.f64)  # F_,ε = −I
_CT_SIG_EPS_NP = np.diag([3.2, 1.6])  # σ_,ε as NumPy (the frozen/uncondensed Jacobian)

_CT_EPS = None  # ti.Vector.field(2,), assigned by _ensure_ct_eps() after ti.init
_CT_FIELDS: dict = {}  # cached output SNodes (placed once, not per outer-Newton step)


def _ensure_ct_eps():
    """Create the module-level strain field + cached CT output SNodes once."""
    global _CT_EPS
    if _CT_EPS is None:
        _CT_EPS = ti.Vector.field(2, ti.f64, shape=())
        _CT_FIELDS["sig"] = ti.Vector.field(2, ti.f64, shape=())
        _CT_FIELDS["cep"] = ti.Matrix.field(2, 2, ti.f64, shape=())
        _CT_FIELDS["flag"] = ti.field(ti.f64, shape=())
    return _CT_EPS


@ti.func
def _res_ct(Y):
    e = _CT_EPS[None]
    return ti.Vector(
        [
            Y[0] + _CT_A * Y[0] * Y[0] * Y[0] + _CT_B * Y[1] - e[0],
            Y[1] + _CT_C * Y[1] * Y[1] * Y[1] + _CT_E * Y[0] - e[1],
        ],
        dt=ti.f64,
    )


@ti.func
def _jac_ct(Y):  # F_,Y = [[1 + 3a·Y0^2, b], [e, 1 + 3c·Y1^2]]
    return ti.Matrix(
        [
            [1.0 + 3.0 * _CT_A * Y[0] * Y[0], _CT_B],
            [_CT_E, 1.0 + 3.0 * _CT_C * Y[1] * Y[1]],
        ],
        dt=ti.f64,
    )


@ti.kernel
def _ct_sigma_kernel(out_sig: ti.template(), out_flag: ti.template()):
    """Solve F(Y, ε)=0 for the current _CT_EPS and write σ(Y*, ε) + the flag."""
    Y0 = ti.Vector([0.0, 0.0], dt=ti.f64)
    Ystar, _rn, conv, _it = newton_system(Y0, _res_ct, _jac_ct, 1e-14, 100, 10, 1e-4)
    e = _CT_EPS[None]
    out_sig[None] = ti.Vector(
        [
            2.0 * Ystar[0] + 0.5 * Ystar[1] + 3.2 * e[0],
            0.3 * Ystar[0] + 1.5 * Ystar[1] + 1.6 * e[1],
        ],
        dt=ti.f64,
    )
    out_flag[None] = 1.0 if conv else 0.0


@ti.kernel
def _ct_cep_kernel(out_cep: ti.template(), out_flag: ti.template()):
    """Solve F(Y, ε)=0 then assemble Cep = σ_,ε − σ_,Y·F_,Y⁻¹·F_,ε at Y*."""
    Y0 = ti.Vector([0.0, 0.0], dt=ti.f64)
    Ystar, _rn, conv, _it = newton_system(Y0, _res_ct, _jac_ct, 1e-14, 100, 10, 1e-4)
    F_Y_inv = _jac_ct(Ystar).inverse()  # N≤4 closed-form inverse at the call site
    out_cep[None] = condensed_tangent(_CT_SIG_EPS, _CT_SIG_Y, F_Y_inv, _CT_F_EPS)
    out_flag[None] = 1.0 if conv else 0.0


def _ct_sigma(eps):
    """σ(Y*(ε), ε) through the implicit solve — returns (σ np(2), inner-converged)."""
    _CT_EPS[None] = [float(eps[0]), float(eps[1])]
    _ct_sigma_kernel(_CT_FIELDS["sig"], _CT_FIELDS["flag"])
    return _CT_FIELDS["sig"].to_numpy(), bool(_CT_FIELDS["flag"].to_numpy() > 0.5)


def _ct_cep(eps):
    """Condensed tangent Cep(ε) at Y*(ε) — returns (Cep np(2,2), inner-converged)."""
    _CT_EPS[None] = [float(eps[0]), float(eps[1])]
    _ct_cep_kernel(_CT_FIELDS["cep"], _CT_FIELDS["flag"])
    return _CT_FIELDS["cep"].to_numpy(), bool(_CT_FIELDS["flag"].to_numpy() > 0.5)


def _outer_newton_residuals(eps0, sig_star, *, frozen_uncondensed, max_it):
    """Outer Newton solving σ(ε)=σ* — a pure-NumPy VERIFICATION HARNESS.

    ``ε ← ε − J⁻¹·(σ(ε) − σ*)`` with the Jacobian ``J = dσ/dε`` either the exact
    condensed tangent ``Cep(ε)`` (re-evaluated each iterate) or the constant,
    UN-condensed ``σ_,ε`` (``frozen_uncondensed=True``, the modified-Newton /
    elastic-predictor analogue). Returns the residual-norm list ``‖σ(ε_k) − σ*‖``
    (what a real Newton–Krylov solver monitors) and the normalisation ``scale``.

    This dense Newton is a convergence-order test harness, not a production solver.
    """
    scale = float(np.linalg.norm(sig_star)) + 1.0
    x = np.asarray(eps0, dtype=np.float64).copy()
    res = []
    for _ in range(max_it):
        sig, conv_in = _ct_sigma(x)
        assert conv_in, "inner local return failed to converge along the outer path"
        r = sig - sig_star
        nr = float(np.linalg.norm(r))
        res.append(nr)
        if nr <= 1e-10 * scale:
            break
        if frozen_uncondensed:
            J = _CT_SIG_EPS_NP
        else:
            J, conv_in = _ct_cep(x)
            assert conv_in, "inner return failed to converge for the tangent eval"
        x = x + np.linalg.solve(J, -r)
    return res, scale


@ti.func
def _res_powell(x):
    # Powell badly-scaled: F = [1e4·x0·x1 − 1, e^{−x0} + e^{−x1} − 1.0001], the
    # canonical More-Garbow-Hillstrom #3 problem. Unique root ≈ (1.098e-5, 9.106).
    # cond(J) ~1e10 near the root, yet |det J| is O(1e3 .. 10) ALONG the whole
    # solve path (never near-singular to the scale-free Hadamard guard), so
    # line-search Newton's failure here is a genuine max_iter EXHAUSTION — not a
    # singular-Jacobian bail (that is _res_sing, a different mechanism).
    return ti.Vector(
        [1.0e4 * x[0] * x[1] - 1.0, ti.exp(-x[0]) + ti.exp(-x[1]) - 1.0001],
        dt=ti.f64,
    )


@ti.func
def _jac_powell(x):
    return ti.Matrix(
        [[1.0e4 * x[1], 1.0e4 * x[0]], [-ti.exp(-x[0]), -ti.exp(-x[1])]],
        dt=ti.f64,
    )


@ti.func
def _res_3x3(x):
    # Smooth 3x3, one linear self-term + one QUADRATIC cross term per row:
    # F = [x0 + 0.5·x1², x1 + 0.4·x2², x2 + 0.3·x0²]. Analytic Jacobian
    # J = [[1, x1, 0], [0, 1, 0.8·x2], [0.6·x0, 0, 1]] (see _jac_3x3_np). The
    # structurally-zero entries are recovered EXACTLY by forward differencing
    # (0/h = 0), the quadratic-derived entries carry the expected O(√eps) forward
    # bias — nonzero but far under rtol 1e-6. An "in between" residual: not linear-and-vacuous (a pure-linear F would make the FD ==
    # analytic trivially), not high-curvature-and-failing (a stiff quadratic
    # could exceed rtol 1e-6 spuriously).
    return ti.Vector(
        [
            x[0] + 0.5 * x[1] * x[1],
            x[1] + 0.4 * x[2] * x[2],
            x[2] + 0.3 * x[0] * x[0],
        ],
        dt=ti.f64,
    )


def _jac_3x3_np(x):
    """Independent NumPy analytic Jacobian of :func:`_res_3x3` (the FD reference).

    Hand-derived ∂F/∂x of ``F = [x0 + 0.5·x1², x1 + 0.4·x2², x2 + 0.3·x0²]``:
    ``J = [[1, x1, 0], [0, 1, 0.8·x2], [0.6·x0, 0, 1]]``. Kept in NumPy (not the
    Taichi ``@ti.func``) so the FD-vs-analytic comparison is against an
    independent reference, never the code under test.
    """
    return np.array([[1.0, x[1], 0.0], [0.0, 1.0, 0.8 * x[2]], [0.6 * x[0], 0.0, 1.0]])


def _oracle_powell_root():
    """Independent oracle root of Powell badly-scaled via BISECTION (not Newton).

    Eliminate ``x1 = 1e-4/x0`` from eq 1 (``1e4·x0·x1 = 1``) and bisect the scalar
    ``g(x0) = e^{−x0} + e^{−1e-4/x0} − 1.0001`` on the sign-change bracket
    ``[1e-8, 1e-3]``. Bisection is a genuinely independent root finder (no Newton,
    no dogleg — so it cannot "agree by construction" with the solver under test),
    which is exactly why it is a fair oracle here. The returned pair satisfies eq 1
    exactly (by the substitution) and eq 2 to bisection precision; the caller
    self-validates ``‖F(root)‖ < 1e-12``.
    """

    def g(u):
        return math.exp(-u) + math.exp(-1.0e-4 / u) - 1.0001

    lo, hi = 1.0e-8, 1.0e-3
    assert g(lo) * g(hi) < 0.0, "Powell oracle bracket does not straddle a root"
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(lo) * g(mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    x0 = 0.5 * (lo + hi)
    return np.array([x0, 1.0e-4 / x0])


@ti.kernel
def _fd_jac3(res_fn: ti.template(), out: ti.template(), s0: ti.f64, s1: ti.f64, s2: ti.f64):
    x = ti.Vector([s0, s1, s2], dt=ti.f64)
    F0 = res_fn(x)
    J = _fd_jacobian(res_fn, x, F0)
    for _i in ti.static(range(3)):
        for _j in ti.static(range(3)):
            out[_i * 3 + _j] = J[_i, _j]


def _run_fd_jac3(res_fn, seed):
    """Evaluate the shared ``_fd_jacobian`` ``@ti.func`` on a 3-vector → 3×3 array.

    Hits byte-for-byte the same ``_fd_jacobian`` code ``newton_numerical`` uses,
    just at ``N = 3`` (``_run_fd_jac2`` covers ``N = 2``).
    """
    out = ti.field(ti.f64, shape=9)
    _fd_jac3(res_fn, out, float(seed[0]), float(seed[1]), float(seed[2]))
    return out.to_numpy().reshape(3, 3)


class TestImplicitLocalBrick:
    """``newton_scalar``, ``newton_system`` and ``condensed_tangent``."""

    def test_scalar_quadratic_convergence(self, skip_if_no_taichi):
        """``x^2 - 2`` from 1.0: bounded ``|r_{k+1}| <= C |r_k|^2`` and the root sqrt(2)."""
        residuals = []
        for k in range(1, 5):
            _x, r, _conv, iters = _run_scalar(_res_sqrt2, _jac_sqrt2, 1.0, clamp=False, max_iter=k)
            residuals.append(abs(r))
            assert iters == k
        assert all(residuals[i + 1] < residuals[i] for i in range(len(residuals) - 1))
        # True ratio r_{k+1}/r_k^2 is ~0.354; a linear method would diverge toward 1/r_k.
        for i in range(len(residuals) - 1):
            assert residuals[i + 1] <= 1.0 * residuals[i] ** 2
        assert _max_digit_ratio(residuals, scale=residuals[0]) >= _DIGIT_RATIO_MIN

        x, r, converged, iters = _run_scalar(_res_sqrt2, _jac_sqrt2, 1.0, clamp=False)
        assert converged is True
        assert abs(r) < _TOL
        assert abs(x - math.sqrt(2.0)) < 1e-10
        assert 0 < iters <= 7

    def test_system_2x2_quadratic_convergence(self, skip_if_no_taichi):
        """The smooth 2x2 converges quadratically to the symmetric root ((sqrt5-1)/2, .)."""
        seed = [0.8, 0.5]
        root = _oracle_2x2_root()
        f_root = np.array([root[0] ** 2 + root[1] - 1.0, root[0] + root[1] ** 2 - 1.0])
        assert np.linalg.norm(f_root) < 1e-14

        knobs = {"tol": _TOL, "ls_max_iter": _LS_MAX_ITER, "ls_alpha": _LS_ALPHA}
        residuals = []
        for k in range(1, 5):
            v = _run_direct2(_res_2x2, _jac_2x2, seed, max_iter=k, **knobs)
            residuals.append(float(v[2]))
            assert round(v[4]) == k
        assert all(residuals[i + 1] < residuals[i] for i in range(len(residuals) - 1))
        for i in range(len(residuals) - 1):
            assert residuals[i + 1] / residuals[i] ** 2 <= 5.0
        assert _max_digit_ratio(residuals, scale=residuals[0]) >= _DIGIT_RATIO_MIN

        v = _run_direct2(_res_2x2, _jac_2x2, seed, max_iter=_MAX_ITER, **knobs)
        assert bool(v[3] > 0.5)
        assert float(v[2]) < _TOL
        assert np.allclose(v[0:2], root, atol=1e-10)
        assert 0 < round(v[4]) <= 8

    def test_positivity_clamp_bounds_iterate(self, skip_if_no_taichi):
        """With the clamp ``x + 1`` stalls at x = 0; without it Newton reaches -1."""
        x_c, _r_c, conv_c, _it_c = _run_scalar(
            _res_shift, _jac_shift, -0.5, clamp=True, tol=1e-12, max_iter=20
        )
        assert x_c == pytest.approx(0.0, abs=1e-12)
        assert x_c >= 0.0
        assert conv_c is False

        x_u, _r_u, conv_u, _it_u = _run_scalar(
            _res_shift, _jac_shift, -0.5, clamp=False, tol=1e-12, max_iter=20
        )
        assert conv_u is True
        assert x_u == pytest.approx(-1.0, abs=1e-10)

    def test_consistent_tangent_digit_doubling(self, skip_if_no_taichi):
        """The condensed tangent as outer Jacobian converges quadratically; the un-condensed one linearly."""
        _ensure_ct_eps()
        eps_star = np.array([0.9, 0.6])

        sig_star, conv_star = _ct_sigma(eps_star)
        assert conv_star

        cep_star, _ = _ct_cep(eps_star)
        corr_frac = np.linalg.norm(cep_star - _CT_SIG_EPS_NP) / np.linalg.norm(cep_star)
        assert corr_frac > 0.1, "condensation correction too small for a meaningful contrast"

        eps0 = 0.9 * eps_star

        res_c, scale = _outer_newton_residuals(eps0, sig_star, frozen_uncondensed=False, max_it=12)
        assert all(res_c[i + 1] < res_c[i] for i in range(len(res_c) - 1))
        n_c = next((i for i, v in enumerate(res_c) if v <= 1e-10 * scale), None)
        assert n_c is not None and n_c <= 6
        assert _max_digit_ratio(res_c, scale) >= _DIGIT_RATIO_MIN

        res_f, scale_f = _outer_newton_residuals(eps0, sig_star, frozen_uncondensed=True, max_it=25)
        assert next((i for i, v in enumerate(res_f) if v <= 1e-10 * scale_f), None) is None
        assert _max_digit_ratio(res_f, scale_f) < _DIGIT_RATIO_MIN


class TestLocalSolveDispatch:
    """``local_solve`` routes each algorithm flag to a distinct, correct solver."""

    @pytest.mark.usefixtures("bit_identity_cpu")
    def test_newton_analytic_matches_newton_system(self, skip_if_no_taichi):
        """NEWTON_ANALYTIC equals ``newton_system`` bit-for-bit under three knob regimes.

        Smooth 2x2 (converges), soft-sign overshoot (line search live) and the
        cube (``max_iter`` binding) use distinct knobs, so a mis-ordered forward of
        ``tol``/``max_iter``/``ls_max_iter``/``ls_alpha`` breaks equality.
        """
        locA, dirA = _run_parity2(
            _res_2x2,
            _jac_2x2,
            [0.8, 0.5],
            NEWTON_ANALYTIC,
            tol=1e-12,
            max_iter=25,
            ls_max_iter=8,
            ls_alpha=1e-3,
        )
        assert bool(dirA[3] > 0.5)
        assert np.array_equal(locA, dirA)

        locB, dirB = _run_parity1(
            _res_softsign,
            _jac_softsign,
            [1.5],
            NEWTON_ANALYTIC,
            tol=1e-12,
            max_iter=30,
            ls_max_iter=10,
            ls_alpha=1e-4,
        )
        assert np.array_equal(locB, dirB)
        knobs = {"tol": 1e-12, "max_iter": 30, "ls_alpha": 1e-4}
        with_ls = _run_direct1(_res_softsign, _jac_softsign, [1.5], ls_max_iter=10, **knobs)
        no_ls = _run_direct1(_res_softsign, _jac_softsign, [1.5], ls_max_iter=0, **knobs)
        assert with_ls != no_ls, "line search never engaged on the overshoot residual"

        locC, dirC = _run_parity1(
            _res_cube,
            _jac_cube,
            [1.0],
            NEWTON_ANALYTIC,
            tol=1e-12,
            max_iter=15,
            ls_max_iter=8,
            ls_alpha=1e-3,
        )
        assert not bool(dirC[2] > 0.5)
        assert round(dirC[3]) == 15
        assert np.array_equal(locC, dirC)

    def test_dispatch_selects_algorithm(self, skip_if_no_taichi):
        """All live flags reach the Rosenbrock root (1, 1) by distinct paths; stubs raise."""
        seed = [-1.2, 1.0]
        root = np.array([1.0, 1.0])
        knobs = {"tol": 1e-8, "max_iter": 200, "ls_max_iter": 10, "ls_alpha": 1e-4}

        iters = {}
        for flag, name in (
            (NEWTON_ANALYTIC, "analytic"),
            (NEWTON_NUMERICAL, "numerical"),
            (POWELL_DOGLEG, "dogleg"),
        ):
            r = _run_solve2(_res_rosen, _jac_rosen, seed, flag, **knobs)
            assert bool(r[3] > 0.5), f"{name} failed to converge on Rosenbrock: {r}"
            assert np.allclose(r[0:2], root, atol=1e-6)
            iters[name] = round(r[4])

        # Same Newton path for both Jacobian sources; the trust-region path is distinct.
        assert abs(iters["numerical"] - iters["analytic"]) <= 3
        assert iters["dogleg"] > iters["analytic"] + 20

        for stub_flag in (BROYDEN, LEVENBERG_MARQUARDT):
            with pytest.raises(Exception):  # noqa: B017 (the contract is that it raises rather than returning a bogus converged result; the type is not part of it)
                _run_solve2(_res_rosen, _jac_rosen, seed, stub_flag, **knobs)

    def test_numerical_vs_analytic_jacobian(self, skip_if_no_taichi):
        """The forward-difference ``_fd_jacobian`` matches the analytic 3x3 Jacobian."""
        for seed in ([0.8, 0.5, 1.2], [1.5, 0.7, 0.3], [0.3, 1.1, 0.9]):
            fd = _run_fd_jac3(_res_3x3, seed)
            assert np.allclose(fd, _jac_3x3_np(seed), rtol=1e-6, atol=1e-8)

        fd = _run_fd_jac3(_res_3x3, [0.8, 0.5, 1.2])
        # Structural zeros are exact; a quadratic entry carries the O(sqrt(eps)) forward bias.
        assert fd[0, 2] == 0.0 and fd[1, 0] == 0.0 and fd[2, 1] == 0.0
        assert 1e-10 < abs(fd[0, 1] - 0.5) < 1e-6


class TestPowellDogleg:
    """Trust-region dogleg against cases where Newton fails."""

    def test_dogleg_vs_newton_stiff(self, skip_if_no_taichi):
        """On Powell's badly scaled function both Newton variants exhaust ``max_iter``; dogleg converges."""
        seed = [-2.0, 3.0]
        knobs = {"tol": 1e-10, "max_iter": 28, "ls_max_iter": 15, "ls_alpha": 1e-4}

        root = _oracle_powell_root()
        f_root = np.array(
            [
                1.0e4 * root[0] * root[1] - 1.0,
                math.exp(-root[0]) + math.exp(-root[1]) - 1.0001,
            ]
        )
        assert np.linalg.norm(f_root) < 1e-12

        na = _run_solve2(_res_powell, _jac_powell, seed, NEWTON_ANALYTIC, **knobs)
        assert not bool(na[3] > 0.5)
        assert float(na[2]) > knobs["tol"]
        # Full budget used: exhaustion, not a singular-Jacobian bail.
        assert round(na[4]) == knobs["max_iter"]

        dl = _run_solve2(_res_powell, _jac_powell, seed, POWELL_DOGLEG, **knobs)
        assert bool(dl[3] > 0.5)
        assert float(dl[2]) < knobs["tol"]
        assert np.allclose(dl[0:2], root, rtol=1e-8)
        assert round(dl[4]) < knobs["max_iter"]

        nn = _run_solve2(_res_powell, _jac_powell, seed, NEWTON_NUMERICAL, **knobs)
        assert not bool(nn[3] > 0.5)

    def test_powell_dogleg_singular_fallback_beats_newton(self, skip_if_no_taichi):
        """At a singular-Jacobian seed Newton bails; the Cauchy fallback reaches (1, 0)."""
        seed = [1.0, 0.5]
        nwt = _run_direct2(
            _res_sing, _jac_sing, seed, tol=1e-10, max_iter=50, ls_max_iter=10, ls_alpha=1e-4
        )
        assert not bool(nwt[3] > 0.5)

        dl = _run_solve2(
            _res_sing,
            _jac_sing,
            seed,
            POWELL_DOGLEG,
            tol=1e-10,
            max_iter=50,
            ls_max_iter=0,
            ls_alpha=0.0,
        )
        assert bool(dl[3] > 0.5)
        assert np.allclose(dl[0:2], np.array([1.0, 0.0]), atol=1e-9)

    def test_dogleg_nan_injection_rejects(self, skip_if_no_taichi):
        """A NaN trial residual is rejected and shrinks the radius instead of stalling.

        ``[sqrt(x0) + 1, x1]`` overshoots into ``x0 < 0`` and floors at 1, so the
        solve cannot converge; a NaN ``rho`` would freeze the radius at the seed.
        """
        seed = [0.01, 0.0]
        res = _run_solve2(
            _res_poison,
            _jac_poison,
            seed,
            POWELL_DOGLEG,
            tol=1e-8,
            max_iter=50,
            ls_max_iter=0,
            ls_alpha=0.0,
        )
        x = res[0:2]
        res_norm = float(res[2])
        assert bool(res[3] > 0.5) is False
        assert np.all(np.abs(x) < 1e300)
        assert abs(res_norm) < 1e300
        assert x[0] < 0.5 * seed[0]
        assert res_norm < 1.099
