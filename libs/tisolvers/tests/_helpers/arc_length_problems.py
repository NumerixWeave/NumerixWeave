"""One-unknown equilibrium paths with closed forms, shared by the arc-length tests.

Each builder returns a namespace with the solver, the unknown ``u``, the residual
``R``, a constraint weight field ``c`` filled with ones (so ``c . Du`` is the
increment of ``u``) and ``before_residual``, an optional host callable run before
every residual evaluation. The monitor is ``u``.
"""

from types import SimpleNamespace

import numpy as np
import taichi as ti

from tisolvers.nonlinear import ArcLengthSolver, NonlinLayout

# Softening spring T(u) = K0 u exp(-u / U0) in series with an elastic spring K_SPRING.
# K_SPRING < K0 exp(-2) makes the path snap back.
K0 = 1.0
U0 = 1.0
K_SPRING = 0.05


def spring_lam(u):
    """Exact path of :func:`softening_spring`: ``lam(u) = u + T(u) / k``."""
    return u + K0 * u * np.exp(-u / U0) / K_SPRING


def spring_tangent(u):
    """``dR/du = T'(u) + k`` of :func:`softening_spring`; zero at the two folds of ``lam(u)``."""
    return K0 * np.exp(-u / U0) * (1.0 - u / U0) + K_SPRING


def spring_first_fold() -> float:
    """The smaller root of :func:`spring_tangent` (the load peak), by bisection."""
    lo, hi = 1.0 * U0, 1.5 * U0
    assert spring_tangent(lo) > 0.0 > spring_tangent(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if spring_tangent(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _fields(solver):
    u = solver.build_field("u")
    R = solver.build_field("R")
    c = solver.build_field("c")
    solver.place_fields(u, R, c)
    solver.finalize()
    u.fill(0.0)
    c.fill(1.0)
    return u, R, c


def softening_spring(**kw):
    """``R(u, lam) = T(u) - k (lam - u)``: end displacement ``lam`` on two springs in series.

    The load factor rises to the first fold (``u`` about 1.16), falls to the second
    (``u`` about 4.14) and rises again. Starts at ``u = 0``, ``lam = 0``.
    """
    solver = ArcLengthSolver(NonlinLayout(ndim=1, dims=(1,), kind="scalar"), **kw)
    u, R, c = _fields(solver)
    lam = solver.lam
    prob = SimpleNamespace(solver=solver, u=u, R=R, c=c, before_residual=None)

    @ti.kernel
    def residual_kernel():
        for i in u:
            R[i] = K0 * u[i] * ti.exp(-u[i] / U0) - K_SPRING * (lam[None] - u[i])

    def residual():
        if prob.before_residual is not None:
            prob.before_residual()
        residual_kernel()

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in u:
            out[i] = (K0 * ti.exp(-u[i] / U0) * (1.0 - u[i] / U0) + K_SPRING) * v[i]

    @ti.kernel
    def dR_dlam(out: ti.template()):
        for i in out:
            out[i] = -K_SPRING

    @ti.kernel
    def monitor(out: ti.template()):
        out[None] = u[0]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    solver.set_load_derivative(dR_dlam)
    solver.set_monitor(monitor)
    return prob


def cubic_truss(**kw):
    """``R(u, lam) = 3u - u^3 - lam``; the fold ``u = 1``, ``lam = 2`` is exact in floating point.

    There ``dR/du = 3 - 3 u^2`` is exactly zero, which no state of the
    exponential spring can guarantee.
    """
    solver = ArcLengthSolver(NonlinLayout(ndim=1, dims=(1,), kind="scalar"), **kw)
    u, R, c = _fields(solver)
    lam = solver.lam
    prob = SimpleNamespace(solver=solver, u=u, R=R, c=c, before_residual=None)

    @ti.kernel
    def residual_kernel():
        for i in u:
            R[i] = 3.0 * u[i] - u[i] ** 3 - lam[None]

    def residual():
        if prob.before_residual is not None:
            prob.before_residual()
        residual_kernel()

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in u:
            out[i] = (3.0 - 3.0 * u[i] ** 2) * v[i]

    @ti.kernel
    def dR_dlam(out: ti.template()):
        for i in out:
            out[i] = -1.0

    @ti.kernel
    def monitor(out: ti.template()):
        out[None] = u[0]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    solver.set_load_derivative(dR_dlam)
    solver.set_monitor(monitor)
    return prob


def set_state(prob, u_value: float, lam_value: float) -> None:
    """Place the problem at ``(u, lam)``; the caller picks a point on the path."""
    prob.u.fill(u_value)
    prob.solver.lam[None] = lam_value


def state(prob) -> tuple[float, float]:
    """Current ``(u, lam)`` as host floats."""
    return float(prob.u[0]), float(prob.solver.lam[None])


# Two-branch problem of the acceptance guards (see :func:`two_branch`).
TB_V = 0.006  # the detached branch v = TB_V
TB_A = 0.005  # height of the primary branch's step in v
TB_DELTA = 0.005  # width of that step
TB_U = 2.0  # where it is


def two_branch_phi(u, A=TB_A, delta=TB_DELTA, u_step=TB_U):
    """Primary branch ``v = phi(u)`` of :func:`two_branch`: a smooth step of height ``A`` at ``u_step``."""
    return 0.5 * A * (1.0 + np.tanh((np.asarray(u) - u_step) / delta))


def two_branch(c_lam: float = 1e-4, V=TB_V, A=TB_A, delta=TB_DELTA, u_step=TB_U, **kw):
    """Two unknowns ``(u, v)`` with two equilibrium branches, controlled by ``c . Du + c_lam Dlambda``.

    ``R_u = u - lam (1 - v / V)``, ``R_v = (v - V)(v - phi(u))``. The primary branch is
    ``v = phi(u)``, ``lam = u / (1 - phi(u) / V)``: a spring loaded through a link whose
    state ``v`` steps from 0 to ``A < V`` near ``u = u_step``. The detached branch ``v = V``,
    ``u = 0`` carries no load at any ``lam``, so the constraint ``Du + c_lam Dlambda = ds``
    (``c = (1, 0)``) always has a solution on it, at ``lam = (u_prev + c_lam lam_prev +
    ds) / c_lam``: the slip measure undone and the load factor absorbing the arc length,
    as in a corrector that converges on the wrong branch. Through the step of ``phi`` a
    long tangent predictor overshoots ``v`` past the midpoint of the two roots of ``R_v``.
    ``v`` stays small, so ``|Du|`` on the primary branch is about ``ds``.
    Starts at ``u = v = lam = 0``; ``prob.x`` holds ``(u, v)``.
    """
    solver = ArcLengthSolver(NonlinLayout(ndim=1, dims=(2,), kind="scalar"), **kw)
    x = solver.build_field("x")
    R = solver.build_field("R")
    c = solver.build_field("c")
    solver.place_fields(x, R, c)
    solver.finalize()
    x.fill(0.0)
    c[0] = 1.0
    c[1] = 0.0
    lam = solver.lam
    V, A, delta, u_step = float(V), float(A), float(delta), float(u_step)

    @ti.kernel
    def residual():
        u = x[0]
        v = x[1]
        phi = 0.5 * A * (1.0 + ti.tanh((u - u_step) / delta))
        R[0] = u - lam[None] * (1.0 - v / V)
        R[1] = (v - V) * (v - phi)

    @ti.kernel
    def jvp(out: ti.template(), d: ti.template()):
        u = x[0]
        v = x[1]
        t = ti.tanh((u - u_step) / delta)
        phi = 0.5 * A * (1.0 + t)
        dphi = 0.5 * A * (1.0 - t * t) / delta
        out[0] = d[0] + lam[None] / V * d[1]
        out[1] = -(v - V) * dphi * d[0] + (2.0 * v - V - phi) * d[1]

    @ti.kernel
    def dR_dlam(out: ti.template()):
        out[0] = -(1.0 - x[1] / V)
        out[1] = 0.0

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    solver.set_load_derivative(dR_dlam)
    solver.set_linear_constraint(c, c_lam)
    return SimpleNamespace(
        solver=solver, x=x, R=R, c=c, c_lam=c_lam, V=V, A=A, delta=delta, u_step=u_step
    )


# A soft spring KB beside a unilateral element: open below STOP_A (no stiffness), engaged
# from STOP_A with the stiff penalty STOP_K, softening with slope -STOP_H beyond STOP_B.
# The response is soft, stiff, soft again: under the indirect control c = 1, c_lam = 0.2 from
# (u, lam) = (0.5, 0.5) with ds = 1 the solution lies on the stiff piece, and the full Newton
# corrector jumps between the other two (see stop_beside_softening).
STOP_KB = 1.0
STOP_K = 100.0
STOP_A = 1.0
STOP_B = 1.05
STOP_H = 3.0


def stop_force(u):
    """Internal force of :func:`stop_beside_softening` (host, for the closed form)."""
    if u < STOP_A:
        return STOP_KB * u
    if u <= STOP_B:
        return STOP_KB * u + STOP_K * (u - STOP_A)
    return STOP_KB * u + STOP_K * (STOP_B - STOP_A) - STOP_H * (u - STOP_B)


def stop_solution(u_base, lam_base, c_lam, ds):
    """The solution of ``R = 0``, ``(u - u_base) + c_lam (lam - lam_base) = ds`` on the stiff
    piece: ``(KB + K + 1/c_lam) u = lam_base + (ds + u_base)/c_lam + K a``."""
    u = (lam_base + (ds + u_base) / c_lam + STOP_K * STOP_A) / (STOP_KB + STOP_K + 1.0 / c_lam)
    assert STOP_A <= u <= STOP_B
    return u, lam_base + (ds - (u - u_base)) / c_lam


def stop_beside_softening(**kw):
    """``R(u, lam) = f(u) - lam`` with the piecewise-linear :func:`stop_force`.

    Under ``c . Du + c_lam Dlam = ds`` the iterates of the full Newton corrector stay on the
    constraint line (it is linear and the closure solves it exactly), where ``R`` becomes
    ``phi(u) = f(u) + u / c_lam - const`` with slopes ``KB + w``, ``KB + K + w``,
    ``KB - H + w`` (``w = 1 / c_lam``) on the open, stiff and softening pieces. With the
    defaults, base (0.5, 0.5), ``c_lam = 0.2`` and ``ds = 1``: ``phi`` is ``6u - 8`` on the open
    piece, whose root ``4/3`` is on the softening piece, and ``3u + 0.15`` there, whose root
    ``-0.05`` is on the open piece. The tangent predictor from the base (open piece) lands on
    ``4/3``, so the corrector alternates ``4/3, -0.05, 4/3, ...`` with residuals 4.15 and 8.3
    and never visits the stiff piece that holds the solution ``u = 108/106``.
    """
    solver = ArcLengthSolver(NonlinLayout(ndim=1, dims=(1,), kind="scalar"), **kw)
    u, R, c = _fields(solver)
    lam = solver.lam
    prob = SimpleNamespace(solver=solver, u=u, R=R, c=c, before_residual=None)

    @ti.func
    def slope(x):
        s = STOP_KB
        if x >= STOP_A and x <= STOP_B:
            s = STOP_KB + STOP_K
        elif x > STOP_B:
            s = STOP_KB - STOP_H
        return s

    @ti.kernel
    def residual_kernel():
        for i in u:
            x = u[i]
            f = STOP_KB * x
            if x >= STOP_A and x <= STOP_B:
                f += STOP_K * (x - STOP_A)
            elif x > STOP_B:
                f += STOP_K * (STOP_B - STOP_A) - STOP_H * (x - STOP_B)
            R[i] = f - lam[None]

    def residual():
        if prob.before_residual is not None:
            prob.before_residual()
        residual_kernel()

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in u:
            out[i] = slope(u[i]) * v[i]

    @ti.kernel
    def dR_dlam(out: ti.template()):
        for i in out:
            out[i] = -1.0

    @ti.kernel
    def monitor(out: ti.template()):
        out[None] = u[0]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    solver.set_load_derivative(dR_dlam)
    solver.set_monitor(monitor)
    return prob
