"""Rate-independent J2 return map with zero to four Armstrong-Frederick backstresses.

Backward Euler, reduced to one scalar equation in ``x = delta_p``. With
``a_i = 1/(1 + gamma_i x)``, ``xi = s_tr - sum a_i X_i^n``, ``q = sqrt(3/2 xi:xi)``,
``N = 3 xi / (2 q)`` and ``Y = sum gamma_i a_i^2 X_i^n``::

    f(x) = q - 3 G x - x sum(C_i a_i) - R(p_n + x) = 0
    D    = 3 G + sum(C_i a_i^2) + R' - N:Y           (f' = -D)
    X_i  = a_i (X_i^n + 2/3 C_i x N),   sigma = sigma_tr - 2 G x N

Consistent tangent at fixed incoming state, for a trial-stress perturbation ``T``::

    v  = dev(T)
    dx = N:v / D
    dN = (1/q) (3/2 w - N (N:w)),   w = v + Y dx
    d sigma = T - 2 G (N dx + x dN)

``A = d sigma / d sigma_trial`` collects this for the six components; ``update`` has
``C_alg = A C``. ``Y dx`` is the change of ``xi`` through the factors ``a_i``; it makes
``M C_alg`` non-symmetric when the backstresses are not parallel to ``N``. ``3/2 w`` is
the derivative of ``N = 3 xi / (2 q)`` itself, equal to ``3/2 I_dev : w`` for deviatoric
backstresses.

``R(p)`` comes from a radius object (:mod:`ticonstit.user_law.radius`; Voce by default).
A radius other than Voce is tested at every evaluated point: a nonfinite ``R`` or ``R'``
ends the step with status nonfinite, ``R <= 0``, ``R' < 0``, ``p > p_max`` or a lower ``R``
than at a smaller evaluated ``p`` with a domain error. The radius is never called above
``p_max``.

``f(0) > 0`` on a plastic step and ``f(u) <= 0`` at ``u = (q(s_tr) + sum q(X_i^n)) / (3 G)``,
so ``[0, u]`` brackets a root. Each evaluated point narrows the bracket by the sign of
``f``. Newton runs inside the bracket; the midpoint is taken when the Newton step leaves
it, when the residual did not halve, when ``D <= 0`` or when ``xi`` has no direction.
The step converges when ``|f|`` is below the tolerance or below the round-off bound of
evaluating ``f``. It returns retry when the bracket collapses without that, when the
iterations run out, when the final state has no direction, or when the rebuilt stress
and backstresses miss the yield surface (the correction was lost to cancellation).

Voigt order ``(xx, yy, zz, xy, xz, yz)`` with tensorial shear; contractions use the
metric ``diag(1, 1, 1, 2, 2, 2)``. ``X_i`` is stored as the deviatoric tensor. Norms are
taken on components scaled by their largest magnitude, so stresses near the f64 limits
neither overflow nor underflow.

Rows read at run time: ``elastic_row = (K, G)``, ``law_row = (radius parameters, C_1,
gamma_1, ..., C_n, gamma_n)``. State: ``(p, X_1, ..., X_n)``, ``1 + 6 n`` values. Only the
number of backstresses, the radius object and the dtype are compiled in.
"""

import math

import taichi as ti

from .contract import STATUS_CONVERGED, STATUS_DOMAIN_ERROR, STATUS_NONFINITE, STATUS_RETRY
from .device import LawInput, LawResult, UserLaw, vec6
from .ops import _scaled_q, ddot, dev, iso_stress, iso_tangent, mat6
from .radius import VoceRadius

__all__ = [
    "MAX_BACKSTRESSES",
    "J2KinematicLaw",
    "LawInput",
    "LawResult",
    "ReturnTerms",
    "mat6",
    "vec6",
]

MAX_BACKSTRESSES = 4

vec_back = ti.types.vector(MAX_BACKSTRESSES, ti.f64)

#: What the derivative of a correction needs, kept from the solve. ``plastic`` is 1 only
#: for a converged plastic correction; then ``x = delta_p``, ``q``, ``N``, ``D`` and ``Y``
#: are taken at ``x``, ``a`` holds ``a_i`` (unused entries zero) and ``G`` is the shear
#: modulus of the row. Otherwise every other entry is zero.
ReturnTerms = ti.types.struct(
    plastic=ti.i32, x=ti.f64, q=ti.f64, D=ti.f64, G=ti.f64, N=vec6, Y=vec6, a=vec_back
)

#: The scalar equation at one ``x``: residual, slope ``D = -f'``, ``q``, the round-off
#: bound of ``f``, ``R`` and the status of the radius there (converged, domain error or
#: nonfinite).
ResidualEval = ti.types.struct(
    f=ti.f64, D=ti.f64, q=ti.f64, bound=ti.f64, R=ti.f64, radius_status=ti.i32
)

# Finite screen: |v| <= bound is false for NaN and Inf. Never v != v (lesson L094).
_FINITE_BOUND = 1.0e300
_RESIDUAL_TOL = 1.0e-12  # on |f| / stress scale
_Q_FLOOR = 1.0e-14  # q below this times the stress scale has no direction
_MAX_ITER = 60
# A plastic result is accepted only if the rebuilt stress lies on the yield surface to
# this fraction of the radius. Round-off of the rebuild is about eps * q_trial / R of R,
# so this holds unless the trial stress exceeds the radius by ~1e6 or more.
_YIELD_TOL = 1.0e-8
_EPS = 2.220446049250313e-16  # f64 machine epsilon
# Round-off estimate of f: each of q, 3 G x, x sum C_i a_i and R carries a few ulps (q from
# six products and a sqrt, a_i from a division), hence 64 eps times the sum of their
# magnitudes. It is an estimate: forming xi from large opposing terms can lose more.
_ROUNDOFF_ULPS = 64.0
# p_n + x is rounded to an ulp of p, which moves R by up to about eps p R'. Small, so that it
# covers neighbouring values of p and no more.
_P_ULPS = 4.0
# R at a larger p may lie below R at a smaller one by this fraction: a radius formed from
# large cancelling terms carries more round-off than a few ulps of R. It is the accuracy to
# which a result is held to the yield surface anyway.
_FALL_TOL = _YIELD_TOL


@ti.func
def _finite(v):
    return ti.abs(v) <= ti.f64(_FINITE_BOUND)


@ti.func
def _finite6(v):
    ok = True
    for k in ti.static(range(6)):
        ok = ok and _finite(v[k])
    return ok


@ti.func
def _clean6(v):
    out = vec6(ti.f64(0.0))
    for k in ti.static(range(6)):
        if _finite(v[k]):
            out[k] = v[k]
    return out


@ti.func
def _tangent_matrix(diag, c_P, u, h):
    """``diag I - c_P P + u h^T`` with ``P`` the deviatoric projector (raw components)."""
    out = mat6(ti.f64(0.0))
    for r in ti.static(range(6)):
        for c in ti.static(range(6)):
            out[r, c] = u[r] * h[c]
            if ti.static(r == c):
                out[r, c] += diag
            if ti.static(r < 3 and c < 3):
                out[r, c] -= c_P * ti.f64((1.0 if r == c else 0.0) - 1.0 / 3.0)
            elif ti.static(r == c):
                out[r, c] -= c_P
    return out


@ti.data_oriented
class J2KinematicLaw(UserLaw):
    """Device law: J2 plasticity, radius ``R(p)``, ``n_back`` backstresses (0 to 4), f64.

    ``radius`` is an object as described in :mod:`ticonstit.user_law.radius`, by default
    ``VoceRadius()``; ``n_radius`` is the number of its parameters, by default its
    ``n_params``. They come first in the law row, then ``C_i, gamma_i``. The law checks
    ``C_i`` and ``gamma_i``; the radius parameters are checked by the radius (``row_ok``)
    or by the host.

    ``update`` and ``correct_trial`` return ``(LawResult, state)``. On any failure the
    stress is the input stress (``sigma_n`` for ``update``, the trial stress for
    ``correct_trial``), the state is the input state, the plastic outputs are zero and the
    status is nonzero. Nonfinite values are replaced by zero in every output.
    ``max_iter`` bounds the evaluations of the scalar equation.
    """

    def __init__(
        self,
        n_back: int,
        dtype=ti.f64,
        max_iter: int = _MAX_ITER,
        radius=None,
        n_radius: int | None = None,
    ) -> None:
        if dtype != ti.f64:
            raise ValueError("J2KinematicLaw supports f64 only")
        if not isinstance(n_back, int) or not 0 <= n_back <= MAX_BACKSTRESSES:
            raise ValueError(f"n_back must be 0 to {MAX_BACKSTRESSES}; got {n_back!r}")
        if not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError(f"max_iter must be a positive int; got {max_iter!r}")
        if radius is None:
            radius = VoceRadius()
        if not callable(getattr(radius, "radius", None)):
            raise ValueError(f"radius must have a method radius(p, row); got {radius!r}")
        if n_radius is None:
            n_radius = getattr(radius, "n_params", None)
        if not isinstance(n_radius, int) or n_radius < 1:
            raise ValueError(f"n_radius must be a positive int; got {n_radius!r}")
        p_max = getattr(radius, "p_max", None)
        if p_max is not None and not (math.isfinite(p_max) and p_max > 0.0):
            raise ValueError(f"p_max of the radius must be finite and > 0; got {p_max!r}")
        super().__init__(state_size=1 + 6 * n_back, law_row_size=n_radius + 2 * n_back)
        self.radius = radius
        self.n_radius = n_radius
        self.p_max = p_max
        self._has_row_ok = getattr(radius, "row_ok", None) is not None
        # The shipped Voce radius without p_max meets the conditions whenever its row_ok
        # holds, so the tests are left out: extra code in the solve can change how the
        # compiler contracts multiply-adds, and an overflowing Voce slope is a legal case
        # that is bisected.
        self._has_p_max = p_max is not None
        # A subclass or an instance with its own radius or row_ok gives no such guarantee.
        shipped = type(radius) is VoceRadius and not {"radius", "row_ok"} & vars(radius).keys()
        self._check_radius = self._has_p_max or not shipped
        self.n_back = n_back
        self._n_factors = max(n_back, 1)
        self.dtype = dtype
        self.max_iter = max_iter

    @ti.func
    def _rows_ok(self, elastic_row, law_row):
        ok = elastic_row[0] > ti.f64(0.0) and elastic_row[1] > ti.f64(0.0)
        if ti.static(self._has_row_ok):
            ok = ok and self.radius.row_ok(self._radius_row(law_row))
        for i in ti.static(range(self.n_back)):
            ok = (
                ok
                and law_row[self.n_radius + 2 * i] >= ti.f64(0.0)
                and law_row[self.n_radius + 1 + 2 * i] >= ti.f64(0.0)
            )
        return ok

    @ti.func
    def _radius_row(self, law_row):
        row = ti.Vector.zero(ti.f64, self.n_radius)
        for j in ti.static(range(self.n_radius)):
            row[j] = law_row[j]
        return row

    @ti.func
    def _radius_at(self, p, law_row):
        """``R(p)``, ``R'(p)`` and their status. Above ``p_max`` the radius is evaluated at
        ``p_max``; the status is a domain error unless ``p`` exceeds it by round-off only."""
        status = ti.i32(STATUS_CONVERGED)
        p_in = p
        if ti.static(self._has_p_max):
            p_in = ti.min(p, ti.f64(self.p_max))
        R, dR = self.radius.radius(p_in, self._radius_row(law_row))
        if ti.static(self._check_radius):
            if not (_finite(R) and _finite(dR)):
                status = ti.i32(STATUS_NONFINITE)
            elif not (ti.f64(0.0) < R and ti.f64(0.0) <= dR):
                status = ti.i32(STATUS_DOMAIN_ERROR)
            if ti.static(self._has_p_max):
                if p > ti.f64(self.p_max) * ti.f64(1.0 + 4.0 * _EPS):
                    status = ti.i32(STATUS_DOMAIN_ERROR)
        return R, dR, status

    @ti.func
    def _falls(self, R_low, R_high):
        """Whether ``R`` at the larger ``p`` is below ``R`` at the smaller one."""
        return R_high < R_low * ti.f64(1.0 - _FALL_TOL)

    @ti.func
    def _rows_finite(self, elastic_row, law_row):
        ok = _finite(elastic_row[0]) and _finite(elastic_row[1])
        for j in ti.static(range(self.law_row_size)):
            ok = ok and _finite(law_row[j])
        return ok

    @ti.func
    def _state_finite(self, state):
        ok = True
        for j in ti.static(range(self.state_size)):
            ok = ok and _finite(state[j])
        return ok

    @ti.func
    def _on_surface(self, sigma, state_out, law_row):
        """``q(dev(sigma) - sum X_i) = R(p)`` to ``_YIELD_TOL`` of the radius."""
        eta = dev(sigma)
        for i in ti.static(range(self.n_back)):
            for k in ti.static(range(6)):
                eta[k] -= state_out[1 + 6 * i + k]
        R, _dR, _status = self._radius_at(state_out[0], law_row)
        return ti.abs(_scaled_q(eta) - R) <= ti.f64(_YIELD_TOL) * R

    @ti.func
    def _shifted(self, x, s_tr, state, law_row):
        """``xi(x) = s_tr - sum a_i X_i^n`` and the factors ``a_i``. Without backstresses
        ``a`` keeps one unused zero, since a Taichi vector cannot be empty."""
        a = ti.Vector.zero(ti.f64, self._n_factors)
        xi = s_tr
        for i in ti.static(range(self.n_back)):
            a[i] = ti.f64(1.0) / (ti.f64(1.0) + law_row[self.n_radius + 1 + 2 * i] * x)
            for k in ti.static(range(6)):
                xi[k] -= a[i] * state[1 + 6 * i + k]
        return xi, a

    @ti.func
    def scalar_residual(self, x, s_tr, state, elastic_row, law_row):
        """``f(x)``, ``D(x) = -f'(x)``, ``q(x)`` and the round-off bound of ``f``.

        Where ``q`` is zero, ``N`` is taken as zero; ``f`` is still defined.
        ``radius_status`` is the status of the radius at ``p_n + x``.
        """
        G = elastic_row[1]
        p = state[0] + x
        xi, a = self._shifted(x, s_tr, state, law_row)
        q = _scaled_q(xi)
        N = vec6(ti.f64(0.0))
        if q > ti.f64(0.0):
            # xi / q is bounded by 1, so this cannot overflow even for a subnormal q.
            N = ti.f64(1.5) * (xi / q)
        R, dR, radius_status = self._radius_at(p, law_row)
        back = ti.f64(0.0)
        D = ti.f64(3.0) * G + dR
        Y = vec6(ti.f64(0.0))
        for i in ti.static(range(self.n_back)):
            C_i = law_row[self.n_radius + 2 * i]
            back += C_i * a[i]
            D += C_i * a[i] * a[i]
            for k in ti.static(range(6)):
                Y[k] += law_row[self.n_radius + 1 + 2 * i] * a[i] * a[i] * state[1 + 6 * i + k]
        D -= ddot(N, Y)
        f = q - ti.f64(3.0) * G * x - x * back - R
        bound = ti.f64(_ROUNDOFF_ULPS * _EPS) * (q + ti.f64(3.0) * G * x + x * back + R)
        if ti.static(self._check_radius):
            bound += ti.f64(_P_ULPS * _EPS) * p * dR
        return ResidualEval(f=f, D=D, q=q, bound=bound, R=R, radius_status=radius_status)

    @ti.func
    def _return_map(self, stress_trial, state, dt, elastic_row, law_row):
        """The one return map: ``(LawResult, state, ReturnTerms)``."""
        n = ti.static(self.n_back)
        G = elastic_row[1]
        p_n = state[0]

        status = ti.i32(STATUS_CONVERGED)
        iterations = ti.i32(0)
        residual = ti.f64(0.0)
        x = ti.f64(0.0)
        plastic = False

        if not (
            _finite6(stress_trial)
            and self._state_finite(state)
            and self._rows_finite(elastic_row, law_row)
        ):
            status = ti.i32(STATUS_NONFINITE)
        elif not (self._rows_ok(elastic_row, law_row) and p_n >= ti.f64(0.0)):
            status = ti.i32(STATUS_DOMAIN_ERROR)

        s_tr = dev(stress_trial)
        R_n, _dR_n, radius_status_n = self._radius_at(p_n, law_row)
        xi0, _a0 = self._shifted(ti.f64(0.0), s_tr, state, law_row)
        q0 = _scaled_q(xi0)
        q_back = ti.f64(0.0)
        for i in ti.static(range(n)):
            X_row = vec6(ti.f64(0.0))
            for k in ti.static(range(6)):
                X_row[k] = state[1 + 6 * i + k]
            q_back += _scaled_q(X_row)
        upper = (_scaled_q(s_tr) + q_back) / (ti.f64(3.0) * G)
        scale = ti.max(q0, R_n)
        f0 = q0 - R_n

        # Also on an elastic step, the radius must be usable at the incoming p.
        if ti.static(self._check_radius):
            if status == STATUS_CONVERGED:
                status = radius_status_n

        # Screen every derived quantity before the elastic test.
        if status == STATUS_CONVERGED:
            if not (
                _finite6(s_tr)
                and _finite6(xi0)
                and _finite(q0)
                and _finite(R_n)
                and _finite(upper)
                and _finite(f0)
                and scale > ti.f64(0.0)
            ):
                status = ti.i32(STATUS_NONFINITE)

        if status == STATUS_CONVERGED:
            # Elastic test before any direction is formed.
            if f0 > ti.f64(_RESIDUAL_TOL) * scale:
                plastic = True
            else:
                residual = ti.max(f0, ti.f64(0.0)) / scale

        if plastic:
            lo = ti.f64(0.0)
            hi = upper
            f_prev = ti.f64(0.0)
            converged = False
            # The upper end may lie above p_max although the root does not. The first
            # evaluation is then at p_max: f > 0 there means that the root is beyond it.
            at_limit = False
            # R at the ends of the bracket, once evaluated there. R must lie between them.
            R_lo = R_n
            R_hi = ti.f64(_FINITE_BOUND)
            if ti.static(self._has_p_max):
                x_limit = ti.max(ti.f64(self.p_max) - p_n, ti.f64(0.0))
                if x_limit < hi:
                    hi = x_limit
                    x = x_limit
                    at_limit = True
            for it in range(self.max_iter):
                iterations += 1
                ev = self.scalar_residual(x, s_tr, state, elastic_row, law_row)
                if ti.static(self._check_radius):
                    if ev.radius_status != STATUS_CONVERGED:
                        status = ev.radius_status
                        break
                    if self._falls(R_lo, ev.R) or self._falls(ev.R, R_hi):
                        status = ti.i32(STATUS_DOMAIN_ERROR)
                        break
                # A nonfinite slope only rules out Newton; bisection needs f alone.
                if not (_finite(ev.f) and _finite(ev.bound)):
                    status = ti.i32(STATUS_NONFINITE)
                    break
                residual = ti.abs(ev.f) / scale
                if ti.abs(ev.f) <= ti.max(ti.f64(_RESIDUAL_TOL) * scale, ev.bound):
                    converged = True
                    break
                if ti.static(self._has_p_max):
                    if at_limit and it == 0:
                        if ev.f > ti.f64(0.0):
                            status = ti.i32(STATUS_DOMAIN_ERROR)
                            break
                        R_hi = ev.R
                        x = ti.f64(0.0)
                        continue
                if ev.f > ti.f64(0.0):
                    lo = x
                    R_lo = ev.R
                else:
                    hi = x
                    R_hi = ev.R
                x_next = ti.f64(0.5) * (lo + hi)
                newton_ok = ev.q > ti.f64(_Q_FLOOR) * scale and _finite(ev.D) and ti.f64(0.0) < ev.D
                has_previous = it > 0
                if ti.static(self._has_p_max):
                    has_previous = it > 1 or (it > 0 and not at_limit)
                if has_previous and ti.abs(ev.f) > ti.f64(0.5) * ti.abs(f_prev):
                    newton_ok = False
                if newton_ok:
                    x_newton = x + ev.f / ev.D
                    if x_newton > lo and x_newton < hi:
                        x_next = x_newton
                f_prev = ev.f
                x = x_next
                if hi - lo <= ti.f64(4.0 * _EPS) * hi:
                    # Bracket exhausted: the candidate is accepted only on its own residual,
                    # and only if the budget still allows one evaluation.
                    if iterations >= self.max_iter:
                        break
                    iterations += 1
                    ev_c = self.scalar_residual(x, s_tr, state, elastic_row, law_row)
                    if ti.static(self._check_radius):
                        if ev_c.radius_status != STATUS_CONVERGED:
                            status = ev_c.radius_status
                            break
                        if self._falls(R_lo, ev_c.R) or self._falls(ev_c.R, R_hi):
                            status = ti.i32(STATUS_DOMAIN_ERROR)
                            break
                    if _finite(ev_c.f) and _finite(ev_c.bound):
                        residual = ti.abs(ev_c.f) / scale
                        if ti.abs(ev_c.f) <= ti.max(ti.f64(_RESIDUAL_TOL) * scale, ev_c.bound):
                            converged = True
                    else:
                        status = ti.i32(STATUS_NONFINITE)
                    break
            if not converged and status == STATUS_CONVERGED:
                status = ti.i32(STATUS_RETRY)

        sigma = stress_trial
        state_out = state
        terms = ReturnTerms(
            plastic=0,
            x=ti.f64(0.0),
            q=ti.f64(0.0),
            D=ti.f64(0.0),
            G=ti.f64(0.0),
            N=vec6(ti.f64(0.0)),
            Y=vec6(ti.f64(0.0)),
            a=vec_back(ti.f64(0.0)),
        )
        delta_p = ti.f64(0.0)
        d_eps_p = vec6(ti.f64(0.0))
        work = ti.f64(0.0)
        if plastic and status == STATUS_CONVERGED:
            xi_f, a_f = self._shifted(x, s_tr, state, law_row)
            q_f = _scaled_q(xi_f)
            if q_f > ti.f64(_Q_FLOOR) * scale:
                N_f = ti.f64(1.5) * (xi_f / q_f)
                d_eps_p = x * N_f
                sigma = stress_trial - ti.f64(2.0) * G * d_eps_p
                p_new = p_n + x
                if ti.static(self._has_p_max):
                    # Round-off of p_n + x must not make the next step start above p_max.
                    p_new = ti.min(p_new, ti.f64(self.p_max))
                state_out[0] = p_new
                for i in ti.static(range(n)):
                    for k in ti.static(range(6)):
                        state_out[1 + 6 * i + k] = a_f[i] * (
                            state[1 + 6 * i + k]
                            + ti.f64(2.0 / 3.0) * law_row[self.n_radius + 2 * i] * d_eps_p[k]
                        )
                delta_p = x
                work = ddot(sigma, d_eps_p)
                # Slope and Y at the returned x, from the same a_i and N.
                Y_f = vec6(ti.f64(0.0))
                _R_f, dR_f, _status_f = self._radius_at(p_n + x, law_row)
                D_f = ti.f64(3.0) * G + dR_f
                for i in ti.static(range(n)):
                    D_f += law_row[self.n_radius + 2 * i] * a_f[i] * a_f[i]
                    for k in ti.static(range(6)):
                        Y_f[k] += (
                            law_row[self.n_radius + 1 + 2 * i]
                            * a_f[i]
                            * a_f[i]
                            * state[1 + 6 * i + k]
                        )
                    terms.a[i] = a_f[i]
                D_f -= ddot(N_f, Y_f)
                terms.x = x
                terms.q = q_f
                terms.D = D_f
                terms.G = G
                terms.N = N_f
                terms.Y = Y_f
                if not (
                    _finite6(sigma)
                    and self._state_finite(state_out)
                    and _finite(work)
                    and _finite(residual)
                ):
                    status = ti.i32(STATUS_NONFINITE)
                elif not self._on_surface(sigma, state_out, law_row):
                    # The scalar equation converged but the stress and backstresses built
                    # from it are not on the yield surface: the correction was lost to
                    # cancellation against a much larger trial stress.
                    status = ti.i32(STATUS_RETRY)
            else:
                status = ti.i32(STATUS_RETRY)

        if status != STATUS_CONVERGED:
            sigma = _clean6(stress_trial)
            for j in ti.static(range(self.state_size)):
                state_out[j] = ti.select(_finite(state[j]), state[j], ti.f64(0.0))
            delta_p = ti.f64(0.0)
            d_eps_p = vec6(ti.f64(0.0))
            work = ti.f64(0.0)
            if not _finite(residual):
                residual = ti.f64(0.0)
        elif plastic:
            terms.plastic = 1

        result = LawResult(
            sigma=sigma,
            status=status,
            iterations=iterations,
            residual=residual,
            delta_p=delta_p,
            d_eps_p=d_eps_p,
            plastic_work=work,
        )
        return result, state_out, terms

    @ti.func
    def correct_trial(self, stress_trial, state, dt, elastic_row, law_row):
        """Return-map a trial stress. ``state`` is ``(p, X_1..X_n)`` in the trial frame."""
        result, state_out, _terms = self._return_map(stress_trial, state, dt, elastic_row, law_row)
        return result, state_out

    @ti.func
    def correct_trial_terms(self, stress_trial, state, dt, elastic_row, law_row):
        """:meth:`correct_trial` plus the :data:`ReturnTerms` of the correction, for
        :meth:`trial_tangent` and :meth:`trial_derivative` without a second solve.

        A converged step whose terms cannot be differentiated (``D <= 0``, or a term or a
        tangent part not finite) is returned as retry, with the trial stress, the input
        state and terms marked not plastic. :meth:`correct_trial` keeps such a step.
        """
        result, state_out, terms = self._return_map(stress_trial, state, dt, elastic_row, law_row)
        result, state_out, terms, _c_N, _u, _h = self._guard_tangent(
            result, state_out, state, stress_trial, terms
        )
        return result, state_out, terms

    @ti.func
    def trial_derivative(self, terms, dT, dZ):
        """``d sigma`` for a trial-stress change ``dT`` and a change ``dZ = sum a_i dX_i^n``
        of the incoming backstresses, at the solution in ``terms``. Returns ``dT`` when the
        correction was not plastic. ``terms`` must come from :meth:`correct_trial_terms`,
        which marks terms with ``D <= 0`` as not plastic."""
        out = dT
        if terms.plastic == 1:
            v = dev(dT) - dZ
            dx = ddot(terms.N, v) / terms.D
            w = v + terms.Y * dx
            # dN scaled by q: 3/2 w - N (N:w).
            dNq = ti.f64(1.5) * w - terms.N * ddot(terms.N, w)
            G2 = ti.f64(2.0) * terms.G
            out = dT - (G2 * dx) * terms.N - ((G2 * terms.x) / terms.q) * dNq
        return out

    @ti.func
    def _tangent_parts(self, terms):
        """``(c_N, u, h)`` with ``A = I - 3/2 c_N P + u h^T``; zeros when not plastic.

        From the derivative above with ``T = e_j``: ``h = P^T M N`` (so ``N:dev(T) = h.T``),
        ``y = Y / D``, ``c_x = 2 G / D``, ``c_N = 2 G x / q`` and
        ``u = (c_N (1 + N:y) - c_x) N - 3/2 c_N y``. ``P`` is the deviatoric projector.
        """
        c_N = ti.f64(0.0)
        u = vec6(ti.f64(0.0))
        h = vec6(ti.f64(0.0))
        if terms.plastic == 1:
            N = terms.N
            MN = vec6(N[0], N[1], N[2], ti.f64(2.0) * N[3], ti.f64(2.0) * N[4], ti.f64(2.0) * N[5])
            h = dev(MN)
            y = terms.Y / terms.D
            G2 = ti.f64(2.0) * terms.G
            c_x = G2 / terms.D
            c_N = (G2 * terms.x) / terms.q
            u = (c_N * (ti.f64(1.0) + ddot(N, y)) - c_x) * N - (ti.f64(1.5) * c_N) * y
        return c_N, u, h

    @ti.func
    def _guard_tangent(self, result, state_out, state, stress_trial, terms):
        """Checked terms and tangent parts. On a converged plastic step with ``D <= 0`` or a
        nonfinite term or part, the derivative does not exist or cannot be formed: the step
        becomes retry with the trial stress and the input state, the terms are marked not
        plastic and the parts are zero (so the tangent is the identity, ``C_alg = C``)."""
        ok = True
        if result.status == STATUS_CONVERGED and terms.plastic == 1:
            ok = (
                _finite(terms.D)
                and ti.f64(0.0) < terms.D
                and _finite(terms.q)
                and ti.f64(0.0) < terms.q
                and _finite(terms.x)
                and _finite6(terms.N)
                and _finite6(terms.Y)
            )
        # The parts divide by D and q: formed only from terms that passed the check.
        c_N = ti.f64(0.0)
        u = vec6(ti.f64(0.0))
        h = vec6(ti.f64(0.0))
        if ok:
            c_N_ok, u_ok, h_ok = self._tangent_parts(terms)
            c_N = c_N_ok
            u = u_ok
            h = h_ok
        if ok and result.status == STATUS_CONVERGED:
            ok = _finite(c_N) and _finite6(u) and _finite6(h)
        if not ok:
            result.status = ti.i32(STATUS_RETRY)
            result.sigma = _clean6(stress_trial)
            result.delta_p = ti.f64(0.0)
            result.d_eps_p = vec6(ti.f64(0.0))
            result.plastic_work = ti.f64(0.0)
            state_out = state
            terms.plastic = 0
            c_N = ti.f64(0.0)
            u = vec6(ti.f64(0.0))
            h = vec6(ti.f64(0.0))
        return result, state_out, terms, c_N, u, h

    @ti.func
    def trial_tangent(self, terms):
        """``A = d sigma / d sigma_trial`` (6x6, raw components) at fixed incoming state;
        the identity when the correction was not plastic. Column ``j`` is
        :meth:`trial_derivative` of the unit trial stress ``e_j`` with ``dZ = 0``."""
        c_N, u, h = self._tangent_parts(terms)
        return _tangent_matrix(ti.f64(1.0), ti.f64(1.5) * c_N, u, h)

    @ti.func
    def correct_trial_with_tangent(self, stress_trial, state, dt, elastic_row, law_row):
        """:meth:`correct_trial` and ``A = d sigma / d sigma_trial`` at fixed ``state``.

        ``A`` is the identity on an elastic step, on a step that ends exactly on the yield
        surface (within the elastic test's tolerance) and on a failure. A converged step
        without a derivative (``D <= 0`` or a nonfinite term) becomes retry, as in
        :meth:`correct_trial_terms`.
        """
        result, state_out, terms = self._return_map(stress_trial, state, dt, elastic_row, law_row)
        result, state_out, _terms, c_N, u, h = self._guard_tangent(
            result, state_out, state, stress_trial, terms
        )
        return result, state_out, _tangent_matrix(ti.f64(1.0), ti.f64(1.5) * c_N, u, h)

    @ti.func
    def update(self, inp, state_n, elastic_row, law_row):
        """Small strain: trial stress ``sigma_n + C : d_eps``, then :meth:`correct_trial`."""
        sigma_tr = inp.sigma_n + iso_stress(inp.d_eps, elastic_row)
        result, state = self.correct_trial(sigma_tr, state_n, inp.dt, elastic_row, law_row)
        if result.status != STATUS_CONVERGED:
            result.sigma = _clean6(inp.sigma_n)
        return result, state

    @ti.func
    def update_with_tangent(self, inp, state_n, elastic_row, law_row):
        """:meth:`update` and ``C_alg = d sigma / d(d_eps) = A C`` at fixed ``state_n``,
        formed as ``C - 3 G c_N P + 2 G u h^T`` (see :meth:`_tangent_parts`).

        Raw tensorial Voigt components: column ``j`` is the stress change per unit change
        of strain component ``j`` (a shear column moves both off-diagonal entries), so the
        elastic shear entry is ``2 G``. ``C_alg`` is exactly ``C`` on an elastic step and
        on a failure (with nonfinite entries of ``C`` replaced by zero). A converged step
        without a derivative (``D <= 0`` or a nonfinite term) is returned as retry with
        ``sigma_n``, ``state_n`` and ``C``; :meth:`update` keeps such a step.
        """
        sigma_tr = inp.sigma_n + iso_stress(inp.d_eps, elastic_row)
        result, state, terms = self._return_map(sigma_tr, state_n, inp.dt, elastic_row, law_row)
        result, state, terms, c_N, u, h = self._guard_tangent(
            result, state, state_n, sigma_tr, terms
        )
        C_alg = iso_tangent(elastic_row)
        if result.status != STATUS_CONVERGED:
            result.sigma = _clean6(inp.sigma_n)
            for r in ti.static(range(6)):
                for c in ti.static(range(6)):
                    if not _finite(C_alg[r, c]):
                        C_alg[r, c] = ti.f64(0.0)
        elif terms.plastic == 1:
            # A C with P C = 2 G P and C h = 2 G h (h is deviatoric, C isotropic).
            G = elastic_row[1]
            C_alg += _tangent_matrix(ti.f64(0.0), ti.f64(3.0) * G * c_N, ti.f64(2.0) * G * u, h)
        return result, state, C_alg
