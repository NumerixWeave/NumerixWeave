"""Laws of kind ``local_residual/1``: the device class of a package states the equations of
one step, :class:`LocalResidualLaw` solves them and forms the consistent tangent.

The device class has the methods ``trial``, ``guess``, ``bounds``, ``residual``,
``jacobian``, ``finish`` and ``tangent_parts`` of the contract (``numerixweave-target/1``,
section 6), each taking ``(x,) sn, de, dt, s, el, row``. One step is:

1. ``trial`` gives a stress and ``active``. With ``active == 0`` the step is elastic: the
   result is that stress, the old state and the elastic tangent, and nothing else is called.
2. Otherwise ``r(x) = 0`` is solved by Newton from ``guess``, inside the open box of
   ``bounds``, until the Euclidean norm of ``r`` is at most :data:`RESIDUAL_TOL`.
3. ``J`` is factored at the solution; a singular ``J`` there fails the step.
4. ``finish`` gives stress, state and plastic outputs. ``tangent_parts`` give
   ``C = s_eps - s_x J^-1 r_eps`` with the factor of step 3.

The Newton iteration, for ``k = 0, 1, ...`` from ``x_0 = guess``: stop with success when
``||r_k|| <= tol``, with failure after ``max_iter`` iterations; factor ``J_k`` (rows
scaled to a largest entry of 1, partial pivoting, a pivot of at most 16 machine epsilons is
singular); ``p = -J_k^-1 r_k``; halve the step until ``x_k + a p`` is finite and strictly
inside the box (at most 60 halvings); then halve it further until
``||r(x_k + a p)|| <= (1 - 1e-4 a) ||r_k||`` (at most 10 halvings). The factor of the
returned solution is that of its last pass, so the tangent uses the Jacobian at that point.

NW_Engine's ``ti.nw.solvers.local_newton`` with ``polish=False`` follows the same scheme but
is not the same iteration, so the two paths can stop at different iterates within the
tolerance and can fail differently near the limits: the engine admits trial points on a
bound during the iteration, where this loop requires them strictly inside (both require the
guess strictly inside); its LU scales rows and columns and tests each pivot against its
column, where this loop scales rows and tests against an absolute 16 machine epsilons; and it
counts one more iteration on a failed line search or a singular factor.

Status of a step: 3 for a nonfinite input, residual, Jacobian, result or tangent; 1 for
the iteration limit, a guess outside the box, a step that no halving keeps inside it or that
does not decrease the residual, and a singular Jacobian; 2 or 3 from ``finish`` pass
through. On any nonzero status the stress is ``sigma_n``, the state the input state, the
plastic outputs are zero and the tangent is the elastic one; nonfinite values are replaced by
zero. No result of a failed step is ever returned as converged.

Native path: ``ti.nw.solvers.local_newton(..., return_factor=True, polish=False)`` and
``ti.nw.solvers.condense_tangent``, chosen by ``ticonstit._nw_engine`` from NW_Engine
capabilities version 25 on. From capabilities version 80 the native path calls
``ti.nw.solvers.local_newton_tangent`` instead, which returns the solution and the tangent
from one elimination per Jacobian, and ``local_newton(..., linear_solve="row_scaled")`` for
an update without tangent; that form returns no factor, so a Jacobian that is singular only
at the converged point is not detected there. The native path is the default for two or more
unknowns from capabilities version 80 on; one unknown, and any older engine, take the
reference loop of this module. ``_nw_engine.set_path_override`` forces either.

Import this module after ``ti.init()``.
"""

import taichi as ti

from .. import _nw_engine
from .contract import STATUS_CONVERGED, STATUS_DOMAIN_ERROR, STATUS_NONFINITE, STATUS_RETRY
from .device import LawResult, UserLaw, vec6
from .ops import ddot, iso_tangent, mat6

__all__ = ["MAX_UNKNOWNS", "RESIDUAL_TOL", "LocalResidualLaw", "solver_path"]

#: Largest number of unknowns; the order of the engine's local LU.
MAX_UNKNOWNS = 9
#: The solve ends at ``||r|| <= RESIDUAL_TOL`` (Euclidean norm of the scaled residual).
RESIDUAL_TOL = 1.0e-12
_MAX_ITER = 50
_MAX_BACKTRACKS = 10
_MAX_BOUND_HALVINGS = 60
_DECREASE = 1.0e-4  # sufficient-decrease constant of the backtracking
_EPS = 2.220446049250313e-16
_PIVOT_TOL = 16.0 * _EPS  # pivot of a row scaled to a largest entry of 1
# Finite screen: |v| <= bound is false for NaN and Inf. Never v != v (lesson L094).
_FINITE_BOUND = 1.0e300

_NEWTON_OPERATION = "solvers.local_newton"
_CONDENSE_OPERATION = "solvers.condense_tangent"
# (operation, dtype, backend) triples that take the native path by default, for laws of at
# least _NATIVE_MIN_UNKNOWNS unknowns on an engine from _FUSED_MIN_CAPABILITIES_VERSION on.
# With seven unknowns the engine compiles in two thirds of the time and a step without
# tangent takes about half as long on an A100. With one unknown both run equally fast and
# the reference compiles sooner.
_QUALIFIED = frozenset(
    (operation, "f64", arch)
    for operation in (_NEWTON_OPERATION, _CONDENSE_OPERATION)
    for arch in ("x64", "arm64", "cuda")
)
_NATIVE_MIN_UNKNOWNS = 2
_MIN_CAPABILITIES_VERSION = 25
# From this version the engine has local_newton_tangent and the row-scaled solve; the
# native path then takes them, since the older calls keep their slower route.
_FUSED_MIN_CAPABILITIES_VERSION = 80


def _fused_native() -> bool:
    """True when the engine offers ``local_newton_tangent``; call it while compiling."""
    nw = _nw_engine.engine()
    return (
        nw is not None
        and _FUSED_MIN_CAPABILITIES_VERSION <= nw.CAPABILITIES_VERSION
        and hasattr(ti.nw.solvers, "local_newton_tangent")
    )


def solver_path(n_unknowns: int) -> str:
    """``"native"`` or ``"reference"`` for the local solve of ``n_unknowns`` equations and its
    tangent; call it while a kernel is compiled. Both engine operations must be available for
    the native path. Forcing the native path on an engine older than capabilities version 25
    raises ``RuntimeError``."""
    by_default = n_unknowns >= _NATIVE_MIN_UNKNOWNS and _fused_native()
    if _nw_engine.path_override() is None and not by_default:
        return _nw_engine.REFERENCE
    nw = _nw_engine.engine()
    ready = nw is not None and _MIN_CAPABILITIES_VERSION <= nw.CAPABILITIES_VERSION
    query = {
        "dtype": "f64",
        "arch": _nw_engine.current_arch_name(),
        "differentiated": _nw_engine.compiling_differentiated_kernel(),
    }
    paths = {
        _nw_engine.select_path(operation, _QUALIFIED if by_default else frozenset(), **query)
        for operation in (_NEWTON_OPERATION, _CONDENSE_OPERATION)
    }
    if _nw_engine.NATIVE in paths and not ready:
        raise RuntimeError(
            "the native local solve was requested but needs NW_Engine capabilities version "
            f">= {_MIN_CAPABILITIES_VERSION}"
        )
    return _nw_engine.NATIVE if paths == {_nw_engine.NATIVE} else _nw_engine.REFERENCE


@ti.func
def _finite(v):
    return ti.abs(v) <= ti.f64(_FINITE_BOUND)


@ti.func
def _finite_vector(v, n: ti.template()):
    ok = True
    for k in ti.static(range(n)):
        ok = ok and _finite(v[k])
    return ok


@ti.func
def _finite_matrix(M, rows: ti.template(), cols: ti.template()):
    ok = True
    for i in ti.static(range(rows)):
        for j in ti.static(range(cols)):
            ok = ok and _finite(M[i, j])
    return ok


@ti.func
def _clean6(v):
    out = vec6(ti.f64(0.0))
    for k in ti.static(range(6)):
        if _finite(v[k]):
            out[k] = v[k]
    return out


@ti.func
def _norm(r, n: ti.template()):
    """Euclidean norm, on components scaled by their largest magnitude."""
    amax = ti.f64(0.0)
    for k in ti.static(range(n)):
        amax = ti.max(amax, ti.abs(r[k]))
    unit = ti.select(amax > ti.f64(0.0), amax, ti.f64(1.0))
    total = ti.f64(0.0)
    for k in ti.static(range(n)):
        w = r[k] / unit
        total += w * w
    return amax * ti.sqrt(total)


@ti.func
def _inside(x, lo, hi, n: ti.template()):
    """``lo < x < hi`` componentwise, with ``x`` finite."""
    ok = True
    for k in ti.static(range(n)):
        ok = ok and _finite(x[k]) and lo[k] < x[k] and x[k] < hi[k]
    return ok


@ti.func
def _gauss(J, B, n: ti.template(), m: ti.template()):
    """``(J^-1 B, ok)`` for an ``n x n`` matrix ``J`` and an ``n x m`` matrix ``B``.

    Rows of ``[J | B]`` are scaled to a largest entry of 1 in ``J``, then eliminated with
    partial pivoting. ``ok`` is false for a zero row or a pivot of at most 16 machine
    epsilons; the result is then meaningless. Selects instead of branches keep the
    unrolled code small, which matters for the compile time."""
    A = J
    X = B
    ok = True
    for i in ti.static(range(n)):
        big = ti.f64(0.0)
        for j in ti.static(range(n)):
            big = ti.max(big, ti.abs(A[i, j]))
        ok = ok and big > ti.f64(0.0)
        scale = ti.select(big > ti.f64(0.0), ti.f64(1.0) / big, ti.f64(0.0))
        for j in ti.static(range(n)):
            A[i, j] *= scale
        for c in ti.static(range(m)):
            X[i, c] *= scale
    for k in ti.static(range(n)):
        pivot_row = k
        big = ti.abs(A[k, k])
        for i in ti.static(range(k + 1, n)):
            take = ti.abs(A[i, k]) > big
            big = ti.select(take, ti.abs(A[i, k]), big)
            pivot_row = ti.select(take, i, pivot_row)
        ok = ok and big > ti.f64(_PIVOT_TOL)
        for i in ti.static(range(k + 1, n)):
            swap = pivot_row == i
            for j in ti.static(range(k, n)):
                upper = A[k, j]
                lower = A[i, j]
                A[k, j] = ti.select(swap, lower, upper)
                A[i, j] = ti.select(swap, upper, lower)
            for c in ti.static(range(m)):
                upper = X[k, c]
                lower = X[i, c]
                X[k, c] = ti.select(swap, lower, upper)
                X[i, c] = ti.select(swap, upper, lower)
        inverse = ti.f64(1.0) / ti.select(ok, A[k, k], ti.f64(1.0))
        for i in ti.static(range(k + 1, n)):
            factor = A[i, k] * inverse
            for j in ti.static(range(k + 1, n)):
                A[i, j] -= factor * A[k, j]
            for c in ti.static(range(m)):
                X[i, c] -= factor * X[k, c]
    for i in ti.static(range(n - 1, -1, -1)):
        inverse = ti.f64(1.0) / ti.select(ok, A[i, i], ti.f64(1.0))
        for c in ti.static(range(m)):
            for j in ti.static(range(i + 1, n)):
                X[i, c] -= A[i, j] * X[j, c]
            X[i, c] *= inverse
    return X, ok


@ti.func
def _engine_status(code):
    """Status of this contract for a status of the engine's local algorithms."""
    status = ti.i32(STATUS_CONVERGED)
    if code == ti.nw.solvers.STATUS_NONFINITE:
        status = ti.i32(STATUS_NONFINITE)
    elif code != ti.nw.solvers.STATUS_OK:
        status = ti.i32(STATUS_RETRY)
    return status


# The methods of a local_residual/1 device class, all of them required.
DEVICE_METHODS = ("trial", "guess", "bounds", "residual", "jacobian", "finish", "tangent_parts")


@ti.data_oriented
class LocalResidualLaw(UserLaw):
    """Device law of a ``local_residual/1`` item: the generated object ``device`` with
    ``n_unknowns`` unknowns, ``state_size`` state values and ``law_row_size`` parameters.

    ``update`` returns ``(LawResult, state)`` and ``update_with_tangent``
    ``(LawResult, state, C_alg)``, as for every law of ``UserLaw_v1``. ``solve_point`` gives
    the solution itself, for the check of a package. ``max_iter`` bounds the Newton
    iterations.
    """

    def __init__(
        self, device, n_unknowns: int, state_size: int, law_row_size: int, max_iter=_MAX_ITER
    ) -> None:
        if not isinstance(n_unknowns, int) or not 1 <= n_unknowns <= MAX_UNKNOWNS:
            raise ValueError(f"n_unknowns must be 1 to {MAX_UNKNOWNS}; got {n_unknowns!r}")
        if not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError(f"max_iter must be a positive int; got {max_iter!r}")
        for method in DEVICE_METHODS:
            if not callable(getattr(device, method, None)):
                raise ValueError(f"the device object has no method {method}")
        super().__init__(state_size=state_size, law_row_size=law_row_size)
        self.device = device
        self.n = n_unknowns
        self.max_iter = max_iter

    # Solves

    @ti.func
    def _solve_reference(self, x0, lo, hi, sn, de, dt, s, el, row, with_tangent: ti.template()):
        """The iteration of the module docstring, written so that ``residual``, ``jacobian``
        and the elimination each appear once in the compiled code: every pass of the loop
        evaluates ``r`` at one trial point, and the factor at the solution is the one of the
        last pass, solved for ``-r`` and, with ``with_tangent``, for ``r_eps`` together."""
        n = ti.static(self.n)
        m = ti.static(7 if with_tangent else 1)
        x = x0
        step = ti.Vector.zero(ti.f64, n)
        a = ti.f64(0.0)  # the first trial point is the guess itself
        rho = ti.f64(0.0)
        status = ti.i32(STATUS_CONVERGED)
        iterations = ti.i32(0)
        rejected = 0
        seeded = False
        converged = False
        s_x = ti.Matrix.zero(ti.f64, 6, n)
        s_eps = mat6(ti.f64(0.0))
        Z = ti.Matrix.zero(ti.f64, n, m)
        if not _inside(x0, lo, hi, n):
            status = ti.i32(STATUS_RETRY)
        if status == STATUS_CONVERGED:
            for _pass in range(self.max_iter * (_MAX_BACKTRACKS + 1) + 1):
                y = x + a * step
                t = self.device.residual(y, sn, de, dt, s, el, row)
                accepted = False
                if not seeded:
                    if not _finite_vector(t, n):
                        status = ti.i32(STATUS_NONFINITE)
                        break
                    accepted = True
                elif _finite_vector(t, n):
                    accepted = _norm(t, n) <= (ti.f64(1.0) - ti.f64(_DECREASE) * a) * rho
                if not accepted:
                    rejected += 1
                    if rejected > _MAX_BACKTRACKS:
                        status = ti.i32(STATUS_RETRY)
                        break
                    a *= ti.f64(0.5)
                else:
                    if seeded:
                        iterations += 1
                    seeded = True
                    rejected = 0
                    x = y
                    rho = _norm(t, n)
                    converged = rho <= ti.f64(RESIDUAL_TOL)
                    if not converged and iterations == self.max_iter:
                        status = ti.i32(STATUS_RETRY)
                        break
                    J = self.device.jacobian(x, sn, de, dt, s, el, row)
                    if not _finite_matrix(J, n, n):
                        status = ti.i32(STATUS_NONFINITE)
                        break
                    B = ti.Matrix.zero(ti.f64, n, m)
                    for i in ti.static(range(n)):
                        B[i, 0] = -t[i]
                    if ti.static(with_tangent):
                        if converged:
                            r_eps, s_x_c, s_eps_c = self.device.tangent_parts(
                                x, sn, de, dt, s, el, row
                            )
                            s_x = s_x_c
                            s_eps = s_eps_c
                            for i in ti.static(range(n)):
                                for b in ti.static(range(6)):
                                    B[i, 1 + b] = r_eps[i, b]
                    solved, ok = _gauss(J, B, n, m)
                    if not ok:
                        status = ti.i32(STATUS_RETRY)
                        break
                    Z = solved
                    if converged:
                        break
                    for i in ti.static(range(n)):
                        step[i] = solved[i, 0]
                    a = ti.f64(1.0)
                    admitted = False
                    for _halving in range(_MAX_BOUND_HALVINGS + 1):
                        if _inside(x + a * step, lo, hi, n):
                            admitted = True
                            break
                        a *= ti.f64(0.5)
                    if not admitted:
                        status = ti.i32(STATUS_RETRY)
                        break
        if status == STATUS_CONVERGED and not converged:
            status = ti.i32(STATUS_RETRY)
        C = mat6(ti.f64(0.0))
        if ti.static(with_tangent):
            # C = s_eps - s_x J^-1 r_eps, written out: a matrix product of this size takes
            # Taichi far longer to compile.
            for r in ti.static(range(6)):
                for c in ti.static(range(6)):
                    total = s_eps[r, c]
                    for k in ti.static(range(n)):
                        total -= s_x[r, k] * Z[k, 1 + c]
                    C[r, c] = total
        return x, rho, status, iterations, C

    @ti.func
    def _native_residual(self, x, params: ti.template()):
        return self.device.residual(
            x, params[0], params[1], params[2], params[3], params[4], params[5]
        )

    @ti.func
    def _native_jacobian(self, x, params: ti.template()):
        return self.device.jacobian(
            x, params[0], params[1], params[2], params[3], params[4], params[5]
        )

    @ti.func
    def _native_tangent(self, x, params: ti.template()):
        """``(A, B, D) = (s_eps, s_x, r_eps)`` of ``condense_tangent`` at ``x``."""
        r_eps, s_x, s_eps = self.device.tangent_parts(
            x, params[0], params[1], params[2], params[3], params[4], params[5]
        )
        return s_eps, s_x, r_eps

    @ti.func
    def _solve_fused(self, x0, lo, hi, sn, de, dt, s, el, row, with_tangent: ti.template()):
        """Native solve with ``local_newton_tangent`` (engine capabilities 80 and later)."""
        n = ti.static(self.n)
        params = (sn, de, dt, s, el, row)
        x = x0
        rho = ti.f64(0.0)
        status = ti.i32(STATUS_CONVERGED)
        iterations = ti.i32(0)
        C = mat6(ti.f64(0.0))
        if ti.static(with_tangent):
            x_t, rho_t, code, its, C_t, tangent_code = ti.nw.solvers.local_newton_tangent(
                x0,
                params,
                self._native_residual,
                self._native_jacobian,
                self._native_tangent,
                tol=RESIDUAL_TOL,
                max_iter=self.max_iter,
                c=_DECREASE,
                max_backtracks=_MAX_BACKTRACKS,
                lower=lo,
                upper=hi,
                max_bound_halvings=_MAX_BOUND_HALVINGS,
                polish=False,
                tangent_shape=(6, 6),
            )
            x = x_t
            rho = rho_t
            iterations = its
            status = _engine_status(code)
            if status == STATUS_CONVERGED:
                status = _engine_status(tangent_code)
            C = C_t
        else:
            x_u, rho_u, code, its = ti.nw.solvers.local_newton(
                x0,
                params,
                self._native_residual,
                self._native_jacobian,
                tol=RESIDUAL_TOL,
                max_iter=self.max_iter,
                c=_DECREASE,
                max_backtracks=_MAX_BACKTRACKS,
                lower=lo,
                upper=hi,
                max_bound_halvings=_MAX_BOUND_HALVINGS,
                polish=False,
                linear_solve="row_scaled",
            )
            x = x_u
            rho = rho_u
            iterations = its
            status = _engine_status(code)
        # The engine admits a seed on the bound; the contract asks for one strictly inside.
        if not _inside(x0, lo, hi, n):
            status = ti.i32(STATUS_RETRY)
        return x, rho, status, iterations, C

    @ti.func
    def _solve_native(self, x0, lo, hi, sn, de, dt, s, el, row, with_tangent: ti.template()):
        n = ti.static(self.n)
        params = (sn, de, dt, s, el, row)
        x, rho, code, iterations, factor = ti.nw.solvers.local_newton(
            x0,
            params,
            self._native_residual,
            self._native_jacobian,
            tol=RESIDUAL_TOL,
            max_iter=self.max_iter,
            c=_DECREASE,
            max_backtracks=_MAX_BACKTRACKS,
            lower=lo,
            upper=hi,
            max_bound_halvings=_MAX_BOUND_HALVINGS,
            return_factor=True,
            polish=False,
        )
        status = _engine_status(code)
        # The engine admits a seed on the bound; the contract asks for one strictly inside.
        if not _inside(x0, lo, hi, n):
            status = ti.i32(STATUS_RETRY)
        if status == STATUS_CONVERGED:
            status = _engine_status(factor.status)  # a nonfinite J is 3, any other failure 1
        C = mat6(ti.f64(0.0))
        if ti.static(with_tangent):
            r_eps, s_x, s_eps = self.device.tangent_parts(x, sn, de, dt, s, el, row)
            condensed, condensed_status = ti.nw.solvers.condense_tangent(s_eps, s_x, factor, r_eps)
            if status == STATUS_CONVERGED:
                status = _engine_status(condensed_status)
            C = condensed
        return x, rho, status, iterations, C

    @ti.func
    def _solve(self, x0, lo, hi, sn, de, dt, s, el, row, with_tangent: ti.template()):
        """``(x, ||r||, status, iterations, C)``; ``C`` is zero without ``with_tangent``."""
        native = ti.static(solver_path(self.n) == _nw_engine.NATIVE)
        out = ti.static(
            (self._solve_fused if _fused_native() else self._solve_native)
            if native
            else self._solve_reference
        )
        return out(x0, lo, hi, sn, de, dt, s, el, row, with_tangent)

    # Steps

    @ti.func
    def _inputs_finite(self, sn, de, dt, s, el, row):
        return (
            _finite_vector(sn, 6)
            and _finite_vector(de, 6)
            and _finite(dt)
            and _finite_vector(s, self.state_size)
            and _finite_vector(el, 2)
            and _finite_vector(row, self.law_row_size)
        )

    @ti.func
    def _step(self, sn, de, dt, s, el, row, with_tangent: ti.template()):
        """``(LawResult, state, C_alg)`` of one step (see the module docstring)."""
        S = ti.static(self.state_size)
        status = ti.i32(STATUS_CONVERGED)
        iterations = ti.i32(0)
        rho = ti.f64(0.0)
        sigma = sn
        state = s
        delta_p = ti.f64(0.0)
        d_eps_p = vec6(ti.f64(0.0))
        C_alg = iso_tangent(el)
        if not self._inputs_finite(sn, de, dt, s, el, row):
            status = ti.i32(STATUS_NONFINITE)
        else:
            sigma_tr, active = self.device.trial(sn, de, dt, s, el, row)
            if active == 0:
                sigma = sigma_tr
                if not _finite_vector(sigma, 6):
                    status = ti.i32(STATUS_NONFINITE)
            else:
                x0 = self.device.guess(sn, de, dt, s, el, row)
                lo, hi = self.device.bounds(sn, de, dt, s, el, row)
                x, rho_x, solve_status, solve_iterations, C_x = self._solve(
                    x0, lo, hi, sn, de, dt, s, el, row, with_tangent
                )
                status = solve_status
                iterations = solve_iterations
                rho = rho_x
                if status == STATUS_CONVERGED:
                    sigma_f, state_f, dp_f, dep_f, finish_status = self.device.finish(
                        x, sn, de, dt, s, el, row
                    )
                    if finish_status == STATUS_DOMAIN_ERROR or finish_status == STATUS_NONFINITE:  # noqa: SIM109 (device code has no `in`)
                        status = finish_status
                    elif finish_status != STATUS_CONVERGED:
                        status = ti.i32(STATUS_RETRY)
                    elif not (
                        _finite_vector(sigma_f, 6)
                        and _finite_vector(state_f, S)
                        and _finite(dp_f)
                        and _finite_vector(dep_f, 6)
                    ):
                        status = ti.i32(STATUS_NONFINITE)
                    else:
                        sigma = sigma_f
                        state = state_f
                        delta_p = dp_f
                        d_eps_p = dep_f
                    if ti.static(with_tangent):
                        if status == STATUS_CONVERGED:
                            if _finite_matrix(C_x, 6, 6):
                                C_alg = C_x
                            else:
                                status = ti.i32(STATUS_NONFINITE)
        if status != STATUS_CONVERGED:
            sigma = _clean6(sn)
            state = s
            delta_p = ti.f64(0.0)
            d_eps_p = vec6(ti.f64(0.0))
            C_alg = iso_tangent(el)
            for r in ti.static(range(6)):
                for c in ti.static(range(6)):
                    if not _finite(C_alg[r, c]):
                        C_alg[r, c] = ti.f64(0.0)
        result = LawResult(
            sigma=sigma,
            status=status,
            iterations=iterations,
            residual=rho,
            delta_p=delta_p,
            d_eps_p=d_eps_p,
            plastic_work=ddot(sigma, d_eps_p),
        )
        return result, state, C_alg

    @ti.func
    def update(self, inp, state_n, elastic_row, law_row):
        """One step from ``sigma_n`` and ``state_n``: ``(LawResult, state)``."""
        result, state, _C = self._step(
            inp.sigma_n, inp.d_eps, inp.dt, state_n, elastic_row, law_row, False
        )
        return result, state

    @ti.func
    def update_with_tangent(self, inp, state_n, elastic_row, law_row):
        """:meth:`update` and ``C_alg = d sigma / d(d_eps)`` at fixed ``sigma_n``, ``state_n``,
        ``dt`` and rows, in raw tensorial Voigt components (the elastic shear entry is
        ``2 G``). It is the elastic stiffness on an elastic step and on a failure."""
        return self._step(inp.sigma_n, inp.d_eps, inp.dt, state_n, elastic_row, law_row, True)

    @ti.func
    def solve_point(self, sn, de, dt, s, el, row):
        """``(x, status, active)``: the solution of the step, its status and the ``active``
        flag of ``trial``; ``x`` is the guess when the step is elastic."""
        status = ti.i32(STATUS_CONVERGED)
        _sigma, active = self.device.trial(sn, de, dt, s, el, row)
        x = self.device.guess(sn, de, dt, s, el, row)
        if active != 0:
            lo, hi = self.device.bounds(sn, de, dt, s, el, row)
            x_s, _rho, solve_status, _its, _C = self._solve(
                x, lo, hi, sn, de, dt, s, el, row, False
            )
            x = x_s
            status = solve_status
        return x, status, active
