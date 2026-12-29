"""J2 plasticity with backstresses at large strain, on the Hencky route (material point, f64).

:class:`HenckyJ2Kinematic` wraps a built :class:`~ticonstit.user_law.j2_kinematic.J2KinematicLaw`
(``Chaboche``, or a ``hardening/1`` law with its radius from an installed package) and
adds the large-strain kinematics around its return map. One step, from ``F_t``, ``b_e``
and the state at the start to ``F`` at the end::

    F_d       = F F_t^-1
    b_tr      = F_d b_e F_d^T
    tau_tr    = K tr(e) I + 2 G dev(e),        e = ln(b_tr) / 2
    Q         = R R_t^T,                       R = F U^-1,  U^-1 = exp(-ln(F^T F) / 2),
                                               then R <- (R + R^-T) / 2 once
    X_i       = dev(Q X_i Q^T),  p unchanged
    tau, d_eps_p, p, X_i = correct_trial(tau_tr, (p, X_i), ...)
    ln b_e    = ln b_tr - 2 d_eps_p,  b_e = exp(ln b_e)
    P         = tau F^-T

``tau`` is the Kirchhoff stress. The return map is the law's own, unchanged; it sees the
Kirchhoff stress where the small-strain route gives it the Cauchy stress, so the moduli,
the radius, the backstresses and the plastic work are per reference volume.

The backstresses turn with ``Q``, the relative rotation of the polar frames of ``F`` and
``F_t``. ``Q`` keeps the size of every ``X_i`` and composes exactly over steps (the
product of the ``Q`` of successive steps is ``R R_0^T``), so a rigid rotation turns
``b_e``, the ``X_i`` and ``tau`` exactly, whatever the angle and the number of steps. The
rotation of ``F_d`` alone would tend to the Jaumann rate, which reverses the shear stress
of Prager hardening in simple shear.

The flow direction ``N`` of the return map is in general not coaxial with ``b_tr``, so the
update of ``ln b_e`` is an additive correction of the spatial logarithmic elastic strain,
not the update of a particular plastic deformation gradient. For a deviatoric ``N``,
``det b_e = det b_tr = (det F_d)^2 det b_e,n``, so plastic flow keeps the volume.

Round-off control:

- ``b_tr`` and the new ``b_e`` are symmetrised, and the transported backstresses are
  taken from the symmetric part and made deviatoric, so neither the symmetry of ``b_e``
  nor the trace of ``X_i`` drifts over many steps.
- The Newton step of the polar iteration keeps ``R``, hence ``Q``, orthogonal to round-off,
  so the backstresses keep their size over any number of steps.
- With ``F == F_t`` (bit for bit), ``F_d`` and ``Q`` are exactly the identity and no
  transport is done, but ``F`` is still tested, since ``P`` needs its inverse; a step
  without plastic flow keeps ``b_tr`` itself as the new ``b_e`` instead of ``exp(ln
  b_tr)``. A step with ``F == F_t`` and no plastic flow therefore returns ``b_e`` and the
  state bit for bit.
- The log-volume tests (see ``_LOG_VOLUME_TOL``) refuse a step whose eigen-decompositions
  lost the smallest eigenvalue, which happens beyond a ratio of the largest to the
  smallest principal stretch of a few thousand.
- A ``b_e`` rebuilt by the exponential passes the tests of an incoming ``b_e`` and a
  log-volume test: rounding loses its smallest eigenvalue when the elastic strain is huge.

Failures. The status is that of the law's result struct (0 converged, 1 retry, 2 domain
error, 3 nonfinite). NaN or infinity in ``F``, ``F_t``, ``b_e``, state, rows or ``dt``
(read from the exponent bits) gives status nonfinite. ``det F`` or ``det F_t`` outside the
band of the Hencky brick, an entry of ``F``, ``F_t`` or ``b_e`` above its input bound, a
finite state, row or ``dt`` value above ``_SAFE_BOUND``, a ``b_e`` that is not positive
definite, or a failed log-volume test give a domain error; so does a rebuilt ``b_e`` that
is above the input bound, not positive definite or of the wrong volume. A failure of the
return map keeps its status; a nonfinite ``b_e``, ``tau`` or ``P`` after a converged return
map gives status nonfinite. On every failure ``P`` and ``tau`` are zero, the incoming
``b_e`` and state come back bit for bit whatever their size (only NaN and infinity are
replaced, ``b_e`` by the identity and a state entry by zero), the plastic outputs are zero,
and no output is nonfinite.

Limits: isotropic constant elasticity, rate independent, f64, a material point (no
consistent tangent and no finite-element route yet).
"""

import taichi as ti

from ..bricks.hencky_anisotropic import _MAX_ABS_ENTRY, _MAX_DET_F, _MIN_DET_F
from ..utils.tensor_spectral import (
    _EIG_FLOOR,
    spd_exp,
    spd_exp_nw,
    spd_log,
    spd_log_nw,
    sym_eig3,
    use_native_spectral,
)
from .contract import STATUS_CONVERGED, STATUS_DOMAIN_ERROR, STATUS_NONFINITE, UserLawError
from .device import vec6
from .j2_kinematic import J2KinematicLaw, ReturnTerms, vec_back
from .ops import iso_stress

__all__ = ["HENCKY", "HenckyJ2Kinematic", "HenckyTerms", "mat3", "require_hencky"]

#: The name of this route in ``Capabilities.kinematics``.
HENCKY = "hencky"

mat3 = ti.types.matrix(3, 3, ti.f64)

#: What a consistent tangent of this route needs besides the return map's
#: :data:`~ticonstit.user_law.j2_kinematic.ReturnTerms`: the trial ``b_tr``, the relative
#: rotation ``Q`` (the transported backstresses are ``dev(Q X_i Q^T)`` of the incoming
#: ones), the trial Kirchhoff stress and ``F^-1``. All zero after a failure.
HenckyTerms = ti.types.struct(
    b_trial=mat3, Q=mat3, tau_trial=vec6, F_inv=mat3, returned=ReturnTerms
)

# Arithmetic safety bound on the inputs that the brick's band does not bound (state, rows,
# dt): a finite value above it is a domain error, so that nothing below overflows. It is
# not a finiteness test; finiteness is decided by the exponent bits (``_finite``).
_SAFE_BOUND = 1.0e300
_NAN = float("nan")

# Log-volume tests. The eigensolvers resolve an eigenvalue to about eps times the largest
# one, so the smallest eigenvalue of an SPD matrix carries a relative error of about eps
# times its condition number, and the sum of the logarithms of the eigenvalues carries that
# error almost one to one. The sum is compared with the logarithm of the determinant formed
# from the deformation gradients, never from a product of ``F`` with its transpose:
#
# - the trial logarithm: ``|tr ln b_tr - ln det b_tr|`` with ``ln det b_tr = 2 ln det F -
#   2 ln det F_t + ln det b_e``. The error of the trial Kirchhoff stress is then below
#   about 1.5 K times the tolerance (2.5 kPa for steel); a well-conditioned step gives
#   1e-15 to 1e-12 (measured 1e-15 at a stretch ratio of 1, 2e-12 at 100, 1e-9 at 2500,
#   2e-8 at 1e4, 2e-4 at 1e6, with both spectral paths);
# - the polar decomposition: ``|sum ln lambda_k(F^T F) - 2 ln det F|``. Up to this
#   tolerance the one Newton step leaves ``R`` orthogonal to round-off (it squares the
#   error, 1e-8 to 5e-17); the direction of ``R`` is far more accurate than the
#   eigenvalue (measured 3e-11 at 1.5e-8);
# - the rebuilt ``b_e``: ``|ln det b_e - ln det b_tr|``, since plastic flow keeps the volume.
#
# The ratio of the largest to the smallest principal stretch decides (of the step for the
# trial logarithm, of ``F`` and ``F_t`` for the polar decomposition): measured over random
# rotations, every step passes up to a ratio of 4e3; beyond it the outcome depends on the
# rounding (2 % refused at 5e3, 13 % at 6e3 for a uniaxial stretch; a step that passes is
# as accurate as the tolerance says), and from about 3e4 on nearly every step is refused.
_LOG_VOLUME_TOL = 1.0e-8
_POLAR_LOG_VOLUME_TOL = 1.0e-8


def require_hencky(resolved) -> None:
    """Raise :class:`UserLawError` unless ``resolved`` declares the Hencky route."""
    kinematics = resolved.capabilities.kinematics
    if HENCKY not in kinematics:
        raise UserLawError(
            f"Law {resolved.name!r}",
            [
                f"the law declares kinematics {kinematics!r}; the large-strain Hencky route "
                f"needs {HENCKY!r} among them"
            ],
        )


@ti.func
def _finite(v):
    """IEEE exponent test of an f64 value: false for NaN and Inf only. Under fast math a
    comparison with NaN may fold to either answer, so neither ``v == v`` nor a bound."""
    bits = ti.bit_cast(v, ti.u64)
    return (bits & ti.u64(0x7FF0000000000000)) != ti.u64(0x7FF0000000000000)


@ti.func
def _safe(v):
    """``|v| <= _SAFE_BOUND`` for a finite ``v``."""
    return ti.abs(v) <= ti.f64(_SAFE_BOUND)


@ti.func
def _within_entry_bound(v):
    return ti.abs(v) <= ti.f64(_MAX_ABS_ENTRY)


@ti.func
def _sym(A):
    return ti.f64(0.5) * (A + A.transpose())


@ti.func
def _to_voigt(T):
    """Symmetric 3x3 to ``(xx, yy, zz, xy, xz, yz)``, from the symmetric part."""
    return vec6(
        T[0, 0],
        T[1, 1],
        T[2, 2],
        ti.f64(0.5) * (T[0, 1] + T[1, 0]),
        ti.f64(0.5) * (T[0, 2] + T[2, 0]),
        ti.f64(0.5) * (T[1, 2] + T[2, 1]),
    )


@ti.func
def _to_tensor(v):
    return mat3(
        [
            [v[0], v[3], v[4]],
            [v[3], v[1], v[5]],
            [v[4], v[5], v[2]],
        ]
    )


@ti.func
def _spd_log(A):
    # Fixed when the kernel is compiled, as in the Hencky brick.
    if ti.static(use_native_spectral()):
        return spd_log_nw(A)
    else:
        return spd_log(A)


@ti.func
def _spd_exp(A):
    if ti.static(use_native_spectral()):
        return spd_exp_nw(A)
    else:
        return spd_exp(A)


@ti.func
def _sym_eig(A):
    """Ascending eigenvalues and unit eigenvectors (columns) of symmetric ``A``."""
    if ti.static(use_native_spectral()):
        r = ti.nw.spectral.sym_eig3(A)
        values = r.evals
        vectors = r.evecs
        if r.status != 0:
            values = ti.Vector([ti.f64(_NAN), ti.f64(_NAN), ti.f64(_NAN)], ti.f64)
        return values, vectors
    else:
        return sym_eig3(A)


@ti.func
def _polar_rotation(F):
    """``(R, d)``: the rotation of the polar decomposition ``F = R U`` and the log-volume
    error ``d = |sum_k ln lambda_k - 2 ln det F|`` of the eigenvalues of ``F^T F``.

    ``R = F U^-1`` with ``U^-1 = sum_k lambda_k^-1/2 v_k v_k^T`` from one decomposition of
    ``F^T F`` (eigenvalues floored as in ``spd_log``), then one Newton step of the polar
    iteration, ``R <- (R + R^-T) / 2``, which squares its distance from the orthogonal
    group: the error of ``F U^-1`` grows with the condition number of ``F^T F``, the step
    leaves ``R`` orthogonal to round-off, so the backstresses keep their size over any
    number of steps. It does not correct the direction of ``R``; ``d`` measures how much
    of the smallest eigenvalue was lost. ``det F > 0``.
    """
    values, V = _sym_eig(_sym(F.transpose() @ F))
    U_inv = mat3(ti.f64(0.0))
    log_sum = ti.f64(0.0)
    for k in ti.static(range(3)):
        lam = ti.max(values[k], ti.f64(_EIG_FLOOR))
        log_sum += ti.log(lam)
        w = ti.f64(1.0) / ti.sqrt(lam)
        for i, j in ti.static(ti.ndrange(3, 3)):
            U_inv[i, j] += w * V[i, k] * V[j, k]
    R = F @ U_inv
    R = ti.f64(0.5) * (R + R.inverse().transpose())
    return R, ti.abs(log_sum - ti.f64(2.0) * ti.log(F.determinant()))


@ti.func
def _polar_accurate(error):
    return _finite(error) and error <= ti.f64(_POLAR_LOG_VOLUME_TOL)


@ti.func
def _positive_definite(B):
    """Leading principal minors of the symmetric part all positive."""
    S = _sym(B)
    m1 = S[0, 0]
    m2 = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
    return m1 > ti.f64(0.0) and m2 > ti.f64(0.0) and S.determinant() > ti.f64(0.0)


@ti.func
def _rebuilt_usable(b, log_volume):
    """Whether a rebuilt ``b_e`` can start the next step: entries within the input bound,
    positive definite, and ``ln det b`` equal to ``log_volume``."""
    ok = _positive_definite(b)
    for i, j in ti.static(ti.ndrange(3, 3)):
        ok = ok and _within_entry_bound(b[i, j])
    error = ti.abs(ti.log(b.determinant()) - log_volume)
    return ok and _finite(error) and error <= ti.f64(_LOG_VOLUME_TOL)


@ti.func
def _zero_terms():
    return ReturnTerms(
        plastic=0,
        x=ti.f64(0.0),
        q=ti.f64(0.0),
        D=ti.f64(0.0),
        G=ti.f64(0.0),
        N=vec6(ti.f64(0.0)),
        Y=vec6(ti.f64(0.0)),
        a=vec_back(ti.f64(0.0)),
    )


@ti.data_oriented
class HenckyJ2Kinematic:
    """Large-strain step of a built :class:`J2KinematicLaw` (see the module docstring).

    ``law`` is the built device law, for example ``spec.build(resolved, ti.f64)``. Its rows
    and state are those of the small-strain route: ``elastic_row = (K, G)``, ``law_row``
    as the law defines it, state ``(p, X_1..X_n)`` with deviatoric spatial backstresses.
    Only the number of backstresses and the radius are compiled in, as for the law.
    """

    def __init__(self, law) -> None:
        if not isinstance(law, J2KinematicLaw):
            raise TypeError(
                f"the Hencky route needs a law built on J2KinematicLaw; got {type(law).__name__}"
            )
        # A law built from a resolved description carries its declaration; one constructed
        # directly has none to check.
        if law.resolved is not None:
            require_hencky(law.resolved)
        self.law = law
        self.n_back = law.n_back
        self.state_size = law.state_size
        self.law_row_size = law.law_row_size

    @ti.func
    def _inputs_finite(self, F, F_t, b_e, state, dt, elastic_row, law_row):
        ok = _finite(dt) and _finite(elastic_row[0]) and _finite(elastic_row[1])
        for i, j in ti.static(ti.ndrange(3, 3)):
            ok = ok and _finite(F[i, j]) and _finite(F_t[i, j]) and _finite(b_e[i, j])
        for k in ti.static(range(self.state_size)):
            ok = ok and _finite(state[k])
        for k in ti.static(range(self.law_row_size)):
            ok = ok and _finite(law_row[k])
        return ok

    @ti.func
    def finite_or_identity(self, A):
        """``A``, or the identity when an entry is NaN or infinite."""
        ok = True
        for i, j in ti.static(ti.ndrange(3, 3)):
            ok = ok and _finite(A[i, j])
        out = A
        if not ok:
            out = ti.Matrix.identity(ti.f64, 3)
        return out

    @ti.func
    def _inputs_safe(self, state, dt, elastic_row, law_row):
        """The finite inputs that the brick's band does not bound are below ``_SAFE_BOUND``."""
        ok = _safe(dt) and _safe(elastic_row[0]) and _safe(elastic_row[1])
        for k in ti.static(range(self.state_size)):
            ok = ok and _safe(state[k])
        for k in ti.static(range(self.law_row_size)):
            ok = ok and _safe(law_row[k])
        return ok

    @ti.func
    def _admissible(self, F, F_t, b_e):
        """The band of the Hencky brick on ``F`` and ``F_t``, its entry bound on ``F``, ``F_t``
        and ``b_e``, and ``b_e`` positive definite. A NaN determinant fails both tests."""
        ok = True
        for i, j in ti.static(ti.ndrange(3, 3)):
            ok = (
                ok
                and _within_entry_bound(F[i, j])
                and _within_entry_bound(F_t[i, j])
                and _within_entry_bound(b_e[i, j])
            )
        det_F = F.determinant()
        det_F_t = F_t.determinant()
        ok = ok and det_F >= ti.f64(_MIN_DET_F) and det_F <= ti.f64(_MAX_DET_F)
        ok = ok and det_F_t >= ti.f64(_MIN_DET_F) and det_F_t <= ti.f64(_MAX_DET_F)
        return ok and _positive_definite(b_e)

    @ti.func
    def _correct(self, tau_tr, state_tr, dt, elastic_row, law_row, want_terms: ti.template()):
        """The law's return map: ``correct_trial``, or ``correct_trial_terms`` with its terms."""
        if ti.static(want_terms):
            return self.law.correct_trial_terms(tau_tr, state_tr, dt, elastic_row, law_row)
        else:
            result, state_new = self.law.correct_trial(tau_tr, state_tr, dt, elastic_row, law_row)
            return result, state_new, _zero_terms()

    @ti.func
    def _step(self, F, F_t, b_e, state, dt, elastic_row, law_row, want_terms: ti.template()):
        identity = ti.Matrix.identity(ti.f64, 3)
        status = ti.i32(STATUS_CONVERGED)
        if not self._inputs_finite(F, F_t, b_e, state, dt, elastic_row, law_row):
            status = ti.i32(STATUS_NONFINITE)
        elif not (
            self._inputs_safe(state, dt, elastic_row, law_row) and self._admissible(F, F_t, b_e)
        ):
            status = ti.i32(STATUS_DOMAIN_ERROR)

        # A rejected input is replaced by the identity, so that nothing below overflows or
        # meets a NaN; its outputs are discarded.
        F_use = F
        F_t_use = F_t
        b_use = b_e
        state_use = state
        if status != STATUS_CONVERGED:
            F_use = identity
            F_t_use = identity
            b_use = identity
            for k in ti.static(range(self.state_size)):
                state_use[k] = ti.f64(0.0)

        same = True
        for i, j in ti.static(ti.ndrange(3, 3)):
            same = same and F_use[i, j] == F_t_use[i, j]

        F_inv = F_use.inverse()
        F_d = identity
        Q = identity
        state_tr = state_use
        log_volume = ti.log(b_use.determinant())
        # F is tested without transport too: its inverse sets P.
        R, polar_error = _polar_rotation(F_use)
        polar_ok = _polar_accurate(polar_error)
        if not same:
            F_d = F_use @ F_t_use.inverse()
            R_t, polar_error_t = _polar_rotation(F_t_use)
            Q = R @ R_t.transpose()
            polar_ok = polar_ok and _polar_accurate(polar_error_t)
            log_volume += ti.f64(2.0) * (
                ti.log(F_use.determinant()) - ti.log(F_t_use.determinant())
            )
            for i in ti.static(range(self.n_back)):
                X = vec6(ti.f64(0.0))
                for k in ti.static(range(6)):
                    X[k] = state_use[1 + 6 * i + k]
                X_rot = _to_voigt(Q @ _to_tensor(X) @ Q.transpose())
                mean = (X_rot[0] + X_rot[1] + X_rot[2]) / ti.f64(3.0)
                for k in ti.static(range(3)):
                    X_rot[k] -= mean
                for k in ti.static(range(6)):
                    state_tr[1 + 6 * i + k] = X_rot[k]
        if status == STATUS_CONVERGED and not polar_ok:
            status = ti.i32(STATUS_DOMAIN_ERROR)
        b_tr = _sym(F_d @ b_use @ F_d.transpose())
        ln_b_tr = _spd_log(b_tr)
        log_volume_error = ti.abs(ln_b_tr.trace() - log_volume)
        if status == STATUS_CONVERGED and not (
            _finite(log_volume_error) and log_volume_error <= ti.f64(_LOG_VOLUME_TOL)
        ):
            status = ti.i32(STATUS_DOMAIN_ERROR)
        tau_tr = iso_stress(ti.f64(0.5) * _to_voigt(ln_b_tr), elastic_row)

        result, state_new, terms = self._correct(
            tau_tr, state_tr, dt, elastic_row, law_row, want_terms
        )
        if status != STATUS_CONVERGED:
            result.status = status

        b_new = b_tr
        if result.delta_p > ti.f64(0.0):
            b_new = _sym(_spd_exp(ln_b_tr - _to_tensor(ti.f64(2.0) * result.d_eps_p)))
        tau = _to_tensor(result.sigma)
        P = tau @ F_inv.transpose()

        if result.status == STATUS_CONVERGED:
            ok = True
            for i, j in ti.static(ti.ndrange(3, 3)):
                ok = ok and _finite(b_new[i, j]) and _finite(tau[i, j]) and _finite(P[i, j])
            if not ok:
                result.status = ti.i32(STATUS_NONFINITE)
            elif result.delta_p > ti.f64(0.0) and not _rebuilt_usable(b_new, log_volume):
                result.status = ti.i32(STATUS_DOMAIN_ERROR)

        if result.status != STATUS_CONVERGED:
            P = mat3(ti.f64(0.0))
            tau = mat3(ti.f64(0.0))
            b_finite = True
            for i, j in ti.static(ti.ndrange(3, 3)):
                b_finite = b_finite and _finite(b_e[i, j])
            b_new = b_e
            if not b_finite:
                b_new = identity
            for k in ti.static(range(self.state_size)):
                state_new[k] = ti.select(_finite(state[k]), state[k], ti.f64(0.0))
            result.sigma = vec6(ti.f64(0.0))
            result.delta_p = ti.f64(0.0)
            result.d_eps_p = vec6(ti.f64(0.0))
            result.plastic_work = ti.f64(0.0)
            if not _finite(result.residual):
                result.residual = ti.f64(0.0)
            terms = _zero_terms()
            Q = mat3(ti.f64(0.0))
            b_tr = mat3(ti.f64(0.0))
            tau_tr = vec6(ti.f64(0.0))
            F_inv = mat3(ti.f64(0.0))
        hencky_terms = HenckyTerms(b_trial=b_tr, Q=Q, tau_trial=tau_tr, F_inv=F_inv, returned=terms)
        return P, tau, b_new, state_new, result, hencky_terms

    @ti.func
    def step(self, F, F_t, b_e, state, dt, elastic_row, law_row):
        """One step from ``(F_t, b_e, state)`` to ``F``: ``(P, tau, b_e, state, result)``.

        ``P`` is the first Piola stress and ``tau`` the Kirchhoff stress, 3x3 in Pa;
        ``result`` is the law's ``LawResult`` with ``sigma`` the Kirchhoff stress in Voigt
        components and ``d_eps_p`` the increment of the spatial logarithmic plastic strain.
        """
        P, tau, b_new, state_new, result, _terms = self._step(
            F, F_t, b_e, state, dt, elastic_row, law_row, False
        )
        return P, tau, b_new, state_new, result

    @ti.func
    def step_terms(self, F, F_t, b_e, state, dt, elastic_row, law_row):
        """:meth:`step` plus :data:`HenckyTerms`. The return map runs as
        ``correct_trial_terms``, which turns a converged plastic step whose derivative
        does not exist (``D <= 0`` or a nonfinite term) into retry."""
        return self._step(F, F_t, b_e, state, dt, elastic_row, law_row, True)
