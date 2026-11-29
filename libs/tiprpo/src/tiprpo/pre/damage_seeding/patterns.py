from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

Array = np.ndarray


def _normalize(v: Array, eps: float = 1e-15) -> Array:
    v = np.asarray(v, dtype=float).reshape(3)
    n = np.linalg.norm(v)
    if n < eps:
        raise ValueError("Zero-length direction vector.")
    return v / n


def _orthonormal_basis_from_normal(
    n: Array, ref: Array | None = None
) -> tuple[Array, Array, Array]:
    """Build an orthonormal ``(e1, e2, e3)`` with ``e3 = n``; ``e1`` comes from ``ref``."""
    e3 = _normalize(n)
    if ref is None:
        ref = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ref = np.asarray(ref, dtype=float).reshape(3)
    e1 = ref - np.dot(ref, e3) * e3
    e1 = _normalize(e1)
    e2 = np.cross(e3, e1)
    return e1, e2, e3


def _wrap_to_pi(a: Array) -> Array:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


ProfileName = Literal["gaussian", "exp", "tanh"]

# float64 exp underflows near -745.
_EXP_CLAMP = -700.0


def damage_profile(dist: Array, ell0: float, kind: ProfileName = "gaussian") -> Array:
    """Unit-peak band profile: ``profile(0) = 1`` for every kind, so the seeder's ``d0`` is the peak."""
    dist = np.asarray(dist, dtype=float)
    if ell0 <= 0:
        raise ValueError("ell0 must be > 0.")
    x = dist / ell0

    EXP_CLAMP = -700.0

    if kind == "gaussian":
        s = -(x * x)
        s = np.maximum(s, EXP_CLAMP)
        return np.exp(s)
    if kind == "exp":
        s = -np.abs(x)
        s = np.maximum(s, EXP_CLAMP)
        return np.exp(s)
    if kind == "tanh":
        return 1.0 - np.tanh(np.abs(dist) / ell0)

    raise ValueError(f"Unknown profile kind: {kind}")


def _damage_profile_derivative(dist: Array, ell0: float, kind: ProfileName) -> Array:
    """Return ``d(profile)/d(dist)`` for ``dist >= 0`` (``0`` at the ``exp``/``tanh`` kink)."""
    dist = np.asarray(dist, dtype=float)
    if ell0 <= 0:
        raise ValueError("ell0 must be > 0.")
    x = dist / ell0

    if kind == "gaussian":
        s = np.maximum(-(x * x), _EXP_CLAMP)
        return (-2.0 * x / ell0) * np.exp(s)
    if kind == "exp":
        s = np.maximum(-np.abs(x), _EXP_CLAMP)
        return (-np.sign(dist) / ell0) * np.exp(s)
    if kind == "tanh":
        th = np.tanh(np.abs(dist) / ell0)
        return (-1.0 / ell0) * (1.0 - th * th) * np.sign(dist)

    raise ValueError(f"Unknown profile kind: {kind}")


# Below this normalized-radius^n a point is the pore centre (gradient undefined).
_S_FLOOR = 1e-24


def _smooth_max0(x: Array, eps: float) -> Array:
    """Return ``0.5 * (x + sqrt(x^2 + eps^2))``, or ``max(x, 0)`` when ``eps == 0``.

    The ``x < 0`` branch is cancellation-free and its denominator is guarded:
    ``gen_dspread`` runs under ``np.seterr(divide='raise')`` and ``np.where``
    evaluates both branches.
    """
    x = np.asarray(x, dtype=float)
    if eps <= 0.0:
        return np.maximum(x, 0.0)
    root = np.sqrt(x * x + eps * eps)
    denom = root - x
    negative_branch = 0.5 * (eps * eps) / np.where(denom > 0.0, denom, 1.0)
    return np.where(x >= 0.0, 0.5 * (x + root), negative_branch)


def _smooth_max0_prime(x: Array, eps: float) -> Array:
    """Derivative of :func:`_smooth_max0` with respect to ``x``."""
    x = np.asarray(x, dtype=float)
    if eps <= 0.0:
        return np.where(x > 0.0, 1.0, 0.0)
    return 0.5 * (1.0 + x / np.sqrt(x * x + eps * eps))


def _as_points(points: Array, *, what: str) -> Array:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(p)):
        idx = np.where(~np.isfinite(p).all(axis=1))[0][:10]
        raise ValueError(f"Non-finite points passed to {what}. Example idx={idx}, values={p[idx]}")
    return p


def _sphere_sdf(points: Array, *, center: Array, radius: float) -> Array:
    """Exact signed distance to a sphere: ``|p - c| - r`` (negative inside)."""
    p = _as_points(points, what="sphere pattern")
    c = np.asarray(center, dtype=float).reshape(3)
    return np.linalg.norm(p - c[None, :], axis=1) - float(radius)


def _superellipsoid_radius_and_grad(
    points: Array, *, center: Array, semi_axes: Array, exponent: float
) -> tuple[Array, Array, Array]:
    """Return ``(r, grad_r, Hess(r) @ grad_r)`` for ``r = (sum_i (|u_i| / a_i)^n)^(1/n)``.

    With ``t_i = |u_i|/a_i``, ``w_i = t_i**(n-1) sign(u_i)/a_i``, ``alpha = 1/n - 1``:
    ``grad r = S**alpha w``, ``Hess r = (1-n) S**(alpha-1) w w^T
    + diag((n-1) S**alpha t_i**(n-2) / a_i**2)``. Both are zero at the centre.
    """
    p = _as_points(points, what="superellipsoid pattern")
    c = np.asarray(center, dtype=float).reshape(3)
    a = np.asarray(semi_axes, dtype=float).reshape(3)
    n = float(exponent)

    u = p - c[None, :]
    t = np.abs(u) / a[None, :]
    S = np.sum(t**n, axis=1)
    r = S ** (1.0 / n)

    interior = S <= _S_FLOOR
    sign_u = np.sign(u)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = 1.0 / n - 1.0
        pref = S**alpha
        w = (t ** (n - 1.0)) * sign_u / a[None, :]
        grad = pref[:, None] * w
        # t^{n-2}: 0^0 → 1 at n=2 (ellipsoid axes); 0^{n-2} → 0 for n>2.
        t_nm2 = np.where(t > 0.0, t ** (n - 2.0), 1.0 if n == 2.0 else 0.0)
        S_safe = np.where(interior, 1.0, S)
        w_dot_g = np.sum(w * grad, axis=1)
        term_outer = (1.0 - n) * (S_safe ** (alpha - 1.0))[:, None] * w_dot_g[:, None] * w
        term_diag = (n - 1.0) * (S_safe**alpha)[:, None] * (t_nm2 / (a[None, :] ** 2)) * grad
        hess_g = term_outer + term_diag
    grad[interior, :] = 0.0
    hess_g[interior, :] = 0.0
    hess_g = np.where(np.isfinite(hess_g), hess_g, 0.0)
    return r, grad, hess_g


def _superellipsoid_pseudo_and_grad(
    points: Array, *, center: Array, semi_axes: Array, exponent: float = 2.0
) -> tuple[Array, Array]:
    """Return ``(φ, ∇φ)``, ``φ = (r - 1) / |∇r|`` (``-min(a)`` and ``0`` at the centre)."""
    a = np.asarray(semi_axes, dtype=float).reshape(3)
    r, grad_r, hess_g = _superellipsoid_radius_and_grad(
        points, center=center, semi_axes=a, exponent=exponent
    )
    gnorm = np.linalg.norm(grad_r, axis=1)
    sdf = np.full_like(r, -float(np.min(a)))
    grad_sdf = np.zeros_like(grad_r)
    ok = gnorm > 0.0
    F = r - 1.0
    inv = 1.0 / gnorm[ok]
    sdf[ok] = F[ok] * inv
    # ∇φ = ∇F/|∇F| - F (Hess(F) ∇F) / |∇F|³
    grad_sdf[ok] = grad_r[ok] * inv[:, None] - (F[ok] * inv**3)[:, None] * hess_g[ok]
    return sdf, grad_sdf


def _superellipsoid_sdf(
    points: Array, *, center: Array, semi_axes: Array, exponent: float = 2.0
) -> Array:
    """Return the first-order (Taubin) pseudo-distance ``F / |grad F|`` to a superellipsoid."""
    sdf, _ = _superellipsoid_pseudo_and_grad(
        points, center=center, semi_axes=semi_axes, exponent=exponent
    )
    return sdf


@dataclass
class DamagePattern:
    name: str
    eval: Callable[[Array], Array]
    grad: Callable[[Array], Array] | None = None  # optional (N,3)


class DamagePatterns3D:
    """Factory of 3D damage patterns ``d(points)``; ``points`` is ``(N, 3)``.

    Cracks seed a surface (penny, conic-ended cylinder, ring band); pores seed
    an axis-aligned solid body whose interior saturates (sphere, ellipsoid,
    superellipsoid). Damage decays over ``ell0`` via :func:`damage_profile`.
    """

    @staticmethod
    def penny_shaped_crack(
        *,
        center: Array,
        normal: Array,
        radius: float,
        ell0: float,
        profile: ProfileName = "exp",
        fd_grad: bool = False,
        fd_eps: float | None = None,
    ) -> DamagePattern:
        """Penny-shaped crack: a disc of ``radius`` through ``center`` with ``normal``.

        ``dist = sqrt(z^2 + smooth_max0(rho - R)^2)`` with ``z`` the plane offset
        and ``rho`` the in-plane radius; softening width ``0.2 * ell0``.
        """
        c = np.asarray(center, dtype=float).reshape(3)
        e1, e2, e3 = _orthonormal_basis_from_normal(normal)

        if radius <= 0:
            raise ValueError("radius must be > 0.")
        R = float(radius)

        def _eval(points: np.ndarray) -> np.ndarray:
            def smooth_max0(x, eps):
                return 0.5 * (x + np.sqrt(x * x + eps * eps))

            p = np.asarray(points, dtype=np.float64)

            if not np.all(np.isfinite(p)):
                idx = np.where(~np.isfinite(p).all(axis=1))[0][:10]
                raise ValueError(
                    f"Non-finite points passed to penny pattern. Example idx={idx}, values={p[idx]}"
                )

            x = p - c[None, :]

            if not (
                np.all(np.isfinite(e1)) and np.all(np.isfinite(e2)) and np.all(np.isfinite(e3))
            ):
                raise ValueError(f"Non-finite basis vectors: e1={e1}, e2={e2}, e3={e3}")

            u = np.einsum("ij,j->i", x, e1)
            v = np.einsum("ij,j->i", x, e2)
            z = np.einsum("ij,j->i", x, e3)

            rho = np.sqrt(u * u + v * v)
            dr = smooth_max0(rho - R, eps=0.2 * ell0)
            dist = np.sqrt(z * z + dr * dr)
            return damage_profile(dist, ell0, profile)

        grad = None
        if fd_grad:
            grad = DamagePatterns3D._finite_difference_grad(_eval, eps=fd_eps or (0.25 * ell0))

        return DamagePattern(name="penny_shaped_crack", eval=_eval, grad=grad)

    @staticmethod
    def cylindrical_crack_with_conic_faces(
        *,
        center: Array,
        axis: Array,
        radius: float,
        length: float,
        cone_length: float,
        ell0: float,
        profile: ProfileName = "gaussian",
        fd_grad: bool = False,
        fd_eps: float | None = None,
    ) -> DamagePattern:
        """Cylindrical crack surface whose radius tapers to 0 over ``cone_length`` at each end.

        ``dist ~ sqrt((rho - Reff(|s|))^2 + max(|s| - L/2, 0)^2)`` with ``s`` the
        axial coordinate; an approximate seeding distance, not the exact one.
        """
        c = np.asarray(center, dtype=float).reshape(3)
        ax = _normalize(axis)
        if radius <= 0:
            raise ValueError("radius must be > 0.")
        if length <= 0:
            raise ValueError("length must be > 0.")
        if cone_length < 0:
            raise ValueError("cone_length must be >= 0.")
        if cone_length > length / 2:
            raise ValueError("cone_length must be <= length/2.")

        R = float(radius)
        Lh = 0.5 * float(length)
        lc = float(cone_length)

        def _Reff(a: Array) -> Array:
            a = np.asarray(a, dtype=float)
            if lc == 0.0:
                return R * np.ones_like(a)
            core = Lh - lc
            Re = np.empty_like(a)
            Re[a <= core] = R
            mask = (a > core) & (a < Lh)
            Re[mask] = R * (Lh - a[mask]) / lc
            Re[a >= Lh] = 0.0
            return Re

        def _eval(points: Array) -> Array:
            p = np.asarray(points, dtype=float)
            x = p - c[None, :]

            s = x @ ax
            a = np.abs(s)

            x_perp = x - s[:, None] * ax[None, :]
            rho = np.linalg.norm(x_perp, axis=1)

            Reff = _Reff(a)
            overhang = np.maximum(a - Lh, 0.0)

            dist = np.sqrt((rho - Reff) ** 2 + overhang**2)
            return damage_profile(dist, ell0, profile)

        grad = None
        if fd_grad:
            grad = DamagePatterns3D._finite_difference_grad(_eval, eps=fd_eps or (0.25 * ell0))

        return DamagePattern(name="cylindrical_crack_with_conic_faces", eval=_eval, grad=grad)

    @staticmethod
    def curved_band_ring(
        *,
        center: Array,
        normal: Array,
        radius: float,
        tx: float,
        ty: float,
        tz: float,
        ell0: float,
        theta0: float = 0.0,
        ref_dir: Array | None = None,
        profile: ProfileName = "gaussian",
        use_anisotropic_metric: bool = True,
        fd_grad: bool = False,
        fd_eps: float | None = None,
    ) -> DamagePattern:
        """Band around a ring of ``radius`` in the plane with ``normal``.

        ``tx``/``ty``/``tz`` are the radial, arc-length (about ``theta0``) and
        out-of-plane thicknesses. With ``use_anisotropic_metric``,
        ``dist = ell0 * sqrt((dr/(tx/2))^2 + (R dtheta/(ty/2))^2 + (z/(tz/2))^2)``
        (a huge ``ty`` gives a full ring); otherwise ``sqrt(dr^2 + z^2)``, ignoring ``ty``.
        """
        c = np.asarray(center, dtype=float).reshape(3)
        e1, e2, e3 = _orthonormal_basis_from_normal(normal, ref=ref_dir)

        if radius <= 0:
            raise ValueError("radius must be > 0.")
        if tx <= 0 or ty <= 0 or tz <= 0:
            raise ValueError("tx, ty, tz must be > 0.")
        R = float(radius)
        txh, tyh, tzh = 0.5 * float(tx), 0.5 * float(ty), 0.5 * float(tz)

        def _eval(points: Array) -> Array:
            p = np.asarray(points, dtype=float)
            x = p - c[None, :]

            X = np.einsum("ij,j->i", x, e1)
            Y = np.einsum("ij,j->i", x, e2)
            Z = np.einsum("ij,j->i", x, e3)

            rho = np.sqrt(X * X + Y * Y)
            theta = np.arctan2(Y, X)

            dr = rho - R
            if use_anisotropic_metric:
                dtheta = _wrap_to_pi(theta - theta0)
                s_tan = R * dtheta
                q = (dr / txh) ** 2 + (s_tan / tyh) ** 2 + (Z / tzh) ** 2
                dist_eff = np.sqrt(q) * ell0
                return damage_profile(dist_eff, ell0, profile)
            else:
                dist = np.sqrt(dr * dr + Z * Z)
                return damage_profile(dist, ell0, profile)

        grad = None
        if fd_grad:
            grad = DamagePatterns3D._finite_difference_grad(_eval, eps=fd_eps or (0.25 * ell0))

        return DamagePattern(name="curved_band_ring", eval=_eval, grad=grad)

    @staticmethod
    def sphere_shaped_pore(
        *,
        center: Array,
        radius: float,
        ell0: float,
        profile: ProfileName = "exp",
        surface_eps: float | None = None,
        fd_grad: bool = False,
        fd_eps: float | None = None,
    ) -> DamagePattern:
        """Solid spherical pore: ``d = profile(smooth_max0(|p - c| - r, surface_eps), ell0)``.

        ``surface_eps`` defaults to ``0.2 * ell0``; ``0.0`` gives the hard ``max(sdf, 0)``.
        ``grad`` is analytic unless ``fd_grad=True``.
        """
        c = np.asarray(center, dtype=float).reshape(3)
        if radius <= 0:
            raise ValueError("radius must be > 0.")
        if ell0 <= 0:
            raise ValueError("ell0 must be > 0.")
        R = float(radius)
        eps = float(0.2 * ell0 if surface_eps is None else surface_eps)
        if eps < 0:
            raise ValueError("surface_eps must be >= 0.")

        def _eval(points: Array) -> Array:
            sdf = _sphere_sdf(points, center=c, radius=R)
            return damage_profile(_smooth_max0(sdf, eps), ell0, profile)

        def _grad(points: Array) -> Array:
            p = _as_points(points, what="sphere pattern")
            u = p - c[None, :]
            rho = np.linalg.norm(u, axis=1)
            sdf = rho - R
            dist = _smooth_max0(sdf, eps)
            chain = _damage_profile_derivative(dist, ell0, profile) * _smooth_max0_prime(sdf, eps)
            normal = np.zeros_like(u)
            ok = rho > 0.0
            normal[ok, :] = u[ok, :] / rho[ok, None]
            return chain[:, None] * normal

        grad: Callable[[Array], Array] | None = _grad
        if fd_grad:
            grad = DamagePatterns3D._finite_difference_grad(_eval, eps=fd_eps or (0.25 * ell0))

        return DamagePattern(name="sphere_shaped_pore", eval=_eval, grad=grad)

    @staticmethod
    def ellipsoid_pore(
        *,
        center: Array,
        semi_axes: Array,
        ell0: float,
        profile: ProfileName = "exp",
        surface_eps: float | None = None,
        fd_grad: bool = False,
        fd_eps: float | None = None,
    ) -> DamagePattern:
        """Axis-aligned ellipsoidal pore: :meth:`superellipsoid_pore` with ``exponent = 2``."""
        return DamagePatterns3D._build_superellipsoid_pore(
            name="ellipsoid_pore",
            center=center,
            semi_axes=semi_axes,
            exponent=2.0,
            ell0=ell0,
            profile=profile,
            surface_eps=surface_eps,
            fd_grad=fd_grad,
            fd_eps=fd_eps,
        )

    @staticmethod
    def superellipsoid_pore(
        *,
        center: Array,
        semi_axes: Array,
        exponent: float = 2.0,
        ell0: float,
        profile: ProfileName = "exp",
        surface_eps: float | None = None,
        fd_grad: bool = False,
        fd_eps: float | None = None,
    ) -> DamagePattern:
        """Axis-aligned superellipsoid pore ``F = (sum (|u_i|/a_i)^n)^(1/n) - 1``, ``2 <= n <= 20``.

        Distance is the first-order pseudo-distance ``F / |grad F|``: exact on the
        surface, on the axes and for a sphere, a first-order estimate elsewhere
        (the seeder's H-inversion keeps any smooth profile an exact equilibrium).
        ``grad`` is the exact Jacobian of ``eval``, including the curvature term.
        """
        return DamagePatterns3D._build_superellipsoid_pore(
            name="superellipsoid_pore",
            center=center,
            semi_axes=semi_axes,
            exponent=exponent,
            ell0=ell0,
            profile=profile,
            surface_eps=surface_eps,
            fd_grad=fd_grad,
            fd_eps=fd_eps,
        )

    @staticmethod
    def _build_superellipsoid_pore(
        *,
        name: str,
        center: Array,
        semi_axes: Array,
        exponent: float,
        ell0: float,
        profile: ProfileName,
        surface_eps: float | None,
        fd_grad: bool,
        fd_eps: float | None,
    ) -> DamagePattern:
        """Shared body of :meth:`ellipsoid_pore` and :meth:`superellipsoid_pore`."""
        c = np.asarray(center, dtype=float).reshape(3)
        a = np.asarray(semi_axes, dtype=float).reshape(3)
        if not np.all(np.isfinite(a)) or np.any(a <= 0.0):
            raise ValueError(f"semi_axes must be finite and > 0; got {a}.")
        if ell0 <= 0:
            raise ValueError("ell0 must be > 0.")
        n = float(exponent)
        if not (2.0 <= n <= 20.0):
            raise ValueError(f"exponent must satisfy 2 <= n <= 20; got {n}.")
        eps = float(0.2 * ell0 if surface_eps is None else surface_eps)
        if eps < 0:
            raise ValueError("surface_eps must be >= 0.")

        def _pseudo(points: Array) -> tuple[Array, Array]:
            """Return ``(pseudo_sdf, ∇ pseudo_sdf)``."""
            return _superellipsoid_pseudo_and_grad(points, center=c, semi_axes=a, exponent=n)

        def _eval(points: Array) -> Array:
            sdf, _ = _pseudo(points)
            return damage_profile(_smooth_max0(sdf, eps), ell0, profile)

        def _grad(points: Array) -> Array:
            sdf, grad_sdf = _pseudo(points)
            dist = _smooth_max0(sdf, eps)
            chain = _damage_profile_derivative(dist, ell0, profile) * _smooth_max0_prime(sdf, eps)
            return chain[:, None] * grad_sdf

        grad: Callable[[Array], Array] | None = _grad
        if fd_grad:
            grad = DamagePatterns3D._finite_difference_grad(_eval, eps=fd_eps or (0.25 * ell0))

        return DamagePattern(name=name, eval=_eval, grad=grad)

    @staticmethod
    def _finite_difference_grad(
        d_func: Callable[[Array], Array], eps: float
    ) -> Callable[[Array], Array]:
        """Return a central-difference gradient ``(N, 3) -> (N, 3)`` of ``d_func``."""
        if eps <= 0:
            raise ValueError("eps must be > 0.")
        h = float(eps)

        def _grad(points: Array) -> Array:
            p = np.asarray(points, dtype=float)
            N = p.shape[0]
            g = np.zeros((N, 3), dtype=float)

            for i in range(3):
                dp = np.zeros(3, dtype=float)
                dp[i] = h
                f_plus = d_func(p + dp[None, :])
                f_minus = d_func(p - dp[None, :])
                g[:, i] = (f_plus - f_minus) / (2.0 * h)
            return g

        return _grad
