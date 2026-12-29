"""Unified phase-field fracture core ``UniPF_Frac`` (Wu 2017) with NumPy ``*_host`` twins.

``alpha(d) = xi d + (1-xi) d^2`` (xi: 0 AT2, 1 AT1, 2 PF-CZM), ``omega(d) = (1-d)^m /
((1-d)^m + a1 d (1 + a2 d + a3 d^2))``, degradation ``g = kappa + (1-kappa) omega``.
Phase residual ``a0 + s0 - k0 lap d`` with ``s0 = (1-kappa) omega'(d) H``.
"""

import math

import numpy as np
import taichi as ti
import taichi.math as tm

# Positive floor on the Picard tangent mass ``K_mass`` (FISTA needs A positive definite).
K_MASS_FLOOR = 1e-10

# Absolute floor of the drive-ratio clamp when kappa = 0; same 1e-16 as omega's denominator.
DEV_OMEGA_FLOOR = 1e-16


def compute_c_alpha(xi: float, quad_pts: int = 32) -> float:
    r"""Return ``c_alpha = 4 int_0^1 sqrt(alpha(beta)) dbeta`` (fixed 32-point Gauss-Legendre;
    ``quad_pts`` is ignored)."""
    del quad_pts
    xi = float(xi)
    if not math.isfinite(xi):
        raise ValueError(f"compute_c_alpha requires finite xi; got {xi!r}")

    xw = [
        (0.048307665687, 0.096540088515),
        (0.144471961583, 0.095638720079),
        (0.239287362252, 0.093844399081),
        (0.331868602282, 0.091173878696),
        (0.421351276131, 0.087652093004),
        (0.506899908932, 0.083311924227),
        (0.587715757241, 0.078193895788),
        (0.663044266930, 0.072345794109),
        (0.732182118740, 0.065822222776),
        (0.794483795968, 0.058684093479),
        (0.849367613733, 0.050998059263),
        (0.896321155766, 0.042835898022),
        (0.934906075938, 0.034273862913),
        (0.964762255588, 0.025392065309),
        (0.985611511545, 0.016274394715),
        (0.997263861849, 0.007018610009),
    ]
    # Substitute beta = t^2 first: sqrt(alpha) has a branch point at beta = 0 that makes
    # Gauss-Legendre converge only algebraically (~5e-6 off for AT1/Wu); in t the integrand
    # 2 t^2 sqrt(xi + (1-xi) t^2) is analytic (a polynomial for AT1/AT2).
    acc = 0.0
    for abscissa, weight in xw:
        for sign in (-1.0, 1.0):
            t = 0.5 * (sign * abscissa + 1.0)
            mapped_weight = 0.5 * weight
            radicand = xi + (1.0 - xi) * t * t
            if radicand < -1e-14:
                raise ValueError(
                    "compute_c_alpha encountered negative crack geometry "
                    f"alpha={radicand * t * t!r} for xi={xi!r}"
                )
            acc += mapped_weight * 2.0 * t * t * math.sqrt(max(radicand, 0.0))
    return 4.0 * acc


# NumPy twins of the UniPF_Frac @ti.func characteristic functions, same clamps (INV-IMP-4).


def alpha_host(d, xi):
    """NumPy twin of ``UniPF_Frac.alpha``: ``xi d + (1-xi) d^2``."""
    xi = float(xi)
    return xi * d + (1.0 - xi) * d * d


def dalpha_host(d, xi):
    """NumPy twin of ``UniPF_Frac.dalpha``: ``xi + 2(1-xi) d``."""
    xi = float(xi)
    return xi + 2.0 * (1.0 - xi) * np.asarray(d, dtype=np.float64)


def ddalpha_host(d, xi):
    """NumPy twin of ``UniPF_Frac.ddalpha``: ``2(1-xi)``, broadcast to the shape of ``d``."""
    xi = float(xi)
    return np.full_like(np.asarray(d, dtype=np.float64), 2.0 * (1.0 - xi))


def omega_host(d, m, a1, a2, a3):
    """NumPy twin of ``UniPF_Frac.omega``, same clamps."""
    one_minus_d = np.maximum(0.0, 1.0 - d)
    numerator = np.power(one_minus_d, float(m))
    polynomial = 1.0 + float(a2) * d + float(a3) * d * d
    # ``a1`` may be a per-voxel array (smeared-cohesive latch).
    denominator = np.maximum(numerator + np.asarray(a1, dtype=np.float64) * d * polynomial, 1e-16)
    return numerator / denominator


def local_energy_density_host(d, H, gc_scale, a1, kappa, Gc, ell, c_alpha, xi, m, a2, a3):
    """NumPy twin of ``UniPF_Frac.local_energy_density_local``.

    ``gc_scale Gc/(c_alpha ell) alpha(d) + (1-kappa) H omega(d)``; ``kappa`` is the residual
    of the degradation the mechanics applies to this family. see lesson L311
    """
    kappa = float(kappa)
    gc = np.asarray(gc_scale, dtype=np.float64)
    crack = gc * (float(Gc) / (float(c_alpha) * float(ell))) * alpha_host(d, xi)
    return crack + (1.0 - kappa) * np.asarray(H, dtype=np.float64) * omega_host(d, m, a1, a2, a3)


def degradation_host(d, kappa, m, a1, a2, a3):
    """NumPy twin of ``UniPF_Frac.degradation``."""
    kappa = float(kappa)
    return kappa + (1.0 - kappa) * omega_host(d, m, a1, a2, a3)


def domega_host(d, m, a1, a2, a3):
    """NumPy twin of ``UniPF_Frac.domega_a1``, same clamps."""
    m = float(m)
    a1 = float(a1)
    a2 = float(a2)
    a3 = float(a3)
    d = np.asarray(d, dtype=np.float64)
    one_minus_d = np.maximum(0.0, 1.0 - d)
    num = np.power(one_minus_d, m)
    eps = 1e-30
    omd = np.maximum(one_minus_d, eps)
    nump = -m * np.power(omd, m) / omd
    P = 1.0 + a2 * d + a3 * d * d
    Pp = a2 + 2.0 * a3 * d
    den = np.maximum(num + a1 * d * P, 1e-16)
    denp = nump + a1 * (P + d * Pp)
    den2 = np.maximum(den * den, 1e-24)
    return (nump * den - num * denp) / den2


def ddomega_host(d, m, a1, a2, a3):
    """NumPy twin of ``UniPF_Frac.ddomega_a1``, transcribed term by term (same clamps)."""
    m = float(m)
    a1 = float(a1)
    a2 = float(a2)
    a3 = float(a3)
    d = np.asarray(d, dtype=np.float64)
    eps = 1e-30
    one_minus_d = np.maximum(0.0, 1.0 - d)
    omd = np.maximum(one_minus_d, eps)

    num = np.power(omd, m)
    nump = -m * num / omd
    numpp = m * (m - 1.0) * np.power(omd, m - 2.0)

    P = 1.0 + a2 * d + a3 * d * d
    Pp = a2 + 2.0 * a3 * d
    Ppp = 2.0 * a3

    den = np.maximum(num + a1 * d * P, 1e-16)
    denp = nump + a1 * (P + d * Pp)
    denpp = numpp + a1 * (2.0 * Pp + d * Ppp)

    f = nump * den - num * denp
    fp = numpp * den - num * denpp  # cross terms cancel

    den2 = np.maximum(den * den, 1e-24)
    den3 = np.maximum(den2 * den, 1e-36)
    return (fp * den - 2.0 * f * denp) / den3


def omega_dev_host(d, m, a1, a2, a3, dev_degradation_beta):
    """NumPy twin of ``UniPF_Frac.omega_dev``: ``omega(d) ** beta``."""
    return np.power(omega_host(d, m, a1, a2, a3), float(dev_degradation_beta))


def degradation_dev_host(d, kappa, m, a1, a2, a3, dev_degradation_beta):
    """NumPy twin of ``UniPF_Frac.degradation_dev``."""
    kappa = float(kappa)
    return kappa + (1.0 - kappa) * omega_dev_host(d, m, a1, a2, a3, dev_degradation_beta)


def dev_drive_ratio_host(d, kappa, m, a1, a2, a3, dev_degradation_beta):
    """NumPy twin of ``UniPF_Frac.dev_drive_ratio``: ``beta omega^(beta-1)``, omega floored at kappa."""
    beta = float(dev_degradation_beta)
    omega = omega_host(d, m, a1, a2, a3)
    if beta < 1.0:
        omega = np.maximum(omega, max(float(kappa), DEV_OMEGA_FLOOR))
    return beta * np.power(omega, beta - 1.0)


def dev_drive_ratio_max_host(kappa, dev_degradation_beta):
    """Max over d of ``dev_drive_ratio_host``: bound on the traceless inflation of the history."""
    beta = float(dev_degradation_beta)
    if beta >= 1.0:
        return beta
    return beta * max(float(kappa), DEV_OMEGA_FLOOR) ** (beta - 1.0)


def fracture_density_host(phi, grad_phi_norm_sq, Gc, ell, c_alpha, xi):
    """NumPy twin of ``UniPF_Frac.gamma_density``: ``Gc/c_alpha (alpha/ell + ell |grad phi|^2)``.

    ``ell`` may be a per-voxel array; it must be the same field the operator was built from.
    """
    ell = np.asarray(ell, dtype=float)
    return (float(Gc) / float(c_alpha)) * (alpha_host(phi, xi) / ell + ell * grad_phi_norm_sq)


@ti.data_oriented
class UniPF_Frac:
    """Unified phase-field fracture core: characteristic functions and phase coefficients.

    ``params``: Gc, ell, kappa (residual stiffness), xi, m (>= 2), a1 (> 0), a2, a3, c_alpha
    (computed when <= 0), eta_d (stored, not applied by the apps' solvers) and dev_degradation_beta
    (``omega_dev = omega^beta`` for the traceless modes; 1 = off, modal-Amor only).
    """

    def __init__(self, params, decomp_adapter, drive_mode="plus", is_eng=2.0, ti_type=ti.f64):
        self.float_ti = ti_type
        self.Voigt = ti.types.vector(6, self.float_ti)
        self.Ltype = ti.types.matrix(6, 6, self.float_ti)
        self.mat3type = ti.types.matrix(3, 3, self.float_ti)

        self.is_eng = is_eng  # 2 for tensorial and 1 for engineering
        self.decomp = decomp_adapter
        self.PFParams_tmpl = ti.types.argpack(
            Gc=self.float_ti,
            ell=self.float_ti,
            kappa=self.float_ti,
            xi=self.float_ti,
            m=self.float_ti,
            a1=self.float_ti,
            a2=self.float_ti,
            a3=self.float_ti,
            eta_d=self.float_ti,
            c_alpha=self.float_ti,
            dev_degradation_beta=self.float_ti,
        )

        self.Params = self.fill_params(params)
        if self.Params.c_alpha <= 0.0:
            self.compute_c_alpha()
        # Floor of the tangent mass K_mass [energy/volume]. 1e-10 leaves softening dofs with
        # curvature far below the O(1e4 a0) operator norm; ``set_tangent_mass_floor`` raises it
        # to O(a0) (same fixed points). Folded into kernels at first compile: set it before.
        self.k_mass_floor = float(K_MASS_FLOOR)
        # drive_mode: 'vol+' (spall), 'dev' (ASB), 'plus' (vol+ + dev)
        self.drive_mode = drive_mode

        self.psi_drive = self.decomp.psi_drive
        self.psi_drive_instant = self.decomp.psi_drive_instant
        # Undegraded drive for consumers holding only the degraded stress (a degraded stress
        # gives g^2 psi); a Python bool so callers select it with ti.static.
        self.has_effective_drive = callable(
            getattr(self.decomp, "psi_drive_instant_effective", None)
        )
        if self.has_effective_drive:
            self.psi_drive_instant_effective = self.decomp.psi_drive_instant_effective
            self.psi_drive_effective = self.decomp.psi_drive_effective
        # Split-degradation drive: only MODAL_AMOR exposes psi_drive_parts_instant.
        dev_beta = float(self.Params.dev_degradation_beta)
        splits_drive = callable(getattr(self.decomp, "psi_drive_parts_instant", None))
        if dev_beta != 1.0 and not splits_drive:
            # Fail closed: without the split the drive would silently keep one function.
            raise ValueError(
                f"UniPF_Frac: dev_degradation_beta={dev_beta!r} requires a "
                "decomposition adapter that can split the drive into its "
                "traceful and traceless parts (psi_drive_parts_instant); "
                f"{type(self.decomp).__name__} cannot. The split second "
                "degradation function is defined only for the modal-Amor "
                "split -- use pf_type='modal_amor', or leave "
                "dev_degradation_beta at 1.0."
            )
        self.has_dev_degradation = dev_beta != 1.0
        # Only beta < 1 (negative ratio exponent) can diverge, so only it is clamped.
        self.dev_degradation_clamped = dev_beta < 1.0

    def set_tangent_mass_floor(self, floor: float) -> None:
        """Set the positive tangent-mass floor (energy/volume); call before first kernel compile."""
        value = float(floor)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"UniPF_Frac.set_tangent_mass_floor: floor must be > 0, got {floor!r}")
        self.k_mass_floor = value

    def fill_params(self, param_dict):
        dev_beta = float(param_dict.get("dev_degradation_beta", 1.0))
        if not math.isfinite(dev_beta) or dev_beta <= 0.0:
            raise ValueError(
                "UniPF_Frac: dev_degradation_beta must be finite and strictly "
                f"positive (1.0 = identity, no second degradation); got {dev_beta!r}."
            )
        return self.PFParams_tmpl(
            Gc=float(param_dict.get("Gc", 1.0)),
            ell=float(param_dict.get("ell", 0.01)),
            kappa=float(param_dict.get("kappa", 1e-6)),
            xi=float(param_dict.get("xi", 1.0)),
            m=float(param_dict.get("m", 2.0)),
            a1=float(param_dict.get("a1", 1.0)),
            a2=float(param_dict.get("a2", 0.0)),
            a3=float(param_dict.get("a3", 0.0)),
            eta_d=float(param_dict.get("eta_d", 0.0)),
            c_alpha=float(param_dict.get("c_alpha", 0.0)),
            dev_degradation_beta=dev_beta,
        )

    @ti.func
    def alpha(self, d):
        xi = self.Params.xi
        return xi * d + (1.0 - xi) * d * d

    @ti.func
    def dalpha(self, d):
        xi = self.Params.xi
        return xi + 2.0 * (1.0 - xi) * d

    # ``a1`` may vary per voxel (smeared-cohesive calibration): ``*_a1`` variants take it
    # explicitly, ``omega`` / ``domega`` / ``ddomega`` use ``Params.a1``.
    @ti.func
    def omega_a1(self, d, a1):
        m = self.Params.m
        a2 = self.Params.a2
        a3 = self.Params.a3

        one_minus_d = ti.max(0.0, 1.0 - d)

        num = tm.pow(one_minus_d, m)
        P = 1.0 + a2 * d + a3 * d * d
        den = ti.max(num + a1 * d * P, 1e-16)
        return num / den

    @ti.func
    def omega(self, d):
        return self.omega_a1(d, self.Params.a1)

    @ti.func
    def domega_a1(self, d, a1):
        m = self.Params.m
        a2 = self.Params.a2
        a3 = self.Params.a3
        one_minus_d = ti.max(0.0, 1.0 - d)
        num = tm.pow(one_minus_d, m)
        eps = 1e-30
        omd = ti.max(one_minus_d, eps)
        nump = -m * tm.pow(omd, m) / omd
        P = 1.0 + a2 * d + a3 * d * d
        Pp = a2 + 2.0 * a3 * d
        # Same floor as omega: guards the sign flip under d overshoot.
        den = ti.max(num + a1 * d * P, 1e-16)
        denp = nump + a1 * (P + d * Pp)
        den2 = ti.max(den * den, 1e-24)
        return (nump * den - num * denp) / den2

    @ti.func
    def domega(self, d):
        return self.domega_a1(d, self.Params.a1)

    @ti.func
    def ddalpha(self, d):
        return 2.0 * (1.0 - self.Params.xi)

    @ti.func
    def ddomega_a1(self, d, a1):
        # omega'' = (f' den - 2 f den') / den^3, f = num' den - num den', f' = num'' den - num den''.
        m = self.Params.m
        a2 = self.Params.a2
        a3 = self.Params.a3
        eps = 1e-30
        one_minus_d = ti.max(0.0, 1.0 - d)
        omd = ti.max(one_minus_d, eps)

        num = tm.pow(omd, m)
        nump = -m * num / omd
        # Not num / omd^2: omd^2 is 0 in f32 at d = 1, which gives 0 / 0.
        numpp = m * (m - 1.0) * tm.pow(omd, m - 2.0)

        P = 1.0 + a2 * d + a3 * d * d
        Pp = a2 + 2.0 * a3 * d
        Ppp = 2.0 * a3

        den = ti.max(num + a1 * d * P, 1e-16)
        denp = nump + a1 * (P + d * Pp)
        denpp = numpp + a1 * (2.0 * Pp + d * Ppp)

        f = nump * den - num * denp
        fp = numpp * den - num * denpp  # cross terms cancel

        den2 = ti.max(den * den, 1e-24)
        den3 = ti.max(den2 * den, 1e-36)
        return (fp * den - 2.0 * f * denp) / den3

    @ti.func
    def ddomega(self, d):
        return self.ddomega_a1(d, self.Params.a1)

    @ti.func
    def phase_tangent_coeffs(self, d, H, ell_ratio=1.0):
        """Return ``(K_mass, a0, k0, s0)`` for the linearised operator ``K_mass x - k0 lap x``.

        ``K_mass = alpha'' Gc/(c_alpha ell) + omega'' H``, floored positive (AT1 has
        ``omega'' < 0`` near d = 0); RHS ``b = K_mass d - (a0 + s0)``. Bulk specialization.
        """
        return self.phase_tangent_coeffs_local(
            d, H, 1.0, self.Params.a1, self.Params.kappa, ell_ratio
        )

    # Per-voxel variants: ``gc_scale = Gc_pf(x)/Params.Gc`` scales both the local and gradient
    # coefficients; ``a1`` and the residual ``kappa`` (bulk ``Params.kappa`` vs cohesive
    # ``kappa/beta``) are per family, so ``s0 = (1-kappa) omega'(d) H`` takes them explicitly.
    # see lesson L311
    @ti.func
    def phase_coeffs_local(self, d, H, gc_scale, a1, kappa, ell_ratio=1.0):
        """Return ``(a0, k0, s0)`` at length ratio ``r``: crack term / r, gradient * r, Wu a1 / r.

        ``s0 = (1-kappa) omega'(d) H`` with this family's residual ``kappa``.
        """
        Gc = self.Params.Gc
        ell = self.Params.ell * ell_ratio
        c_alpha = self.Params.c_alpha
        a0 = gc_scale * (Gc / (c_alpha * ell)) * self.dalpha(d)
        k0 = gc_scale * ((2.0 * Gc * ell) / c_alpha)
        s0 = (1.0 - kappa) * (
            self.domega_a1(d, a1 / ti.select(self.Params.xi == 2.0, ell_ratio, 1.0)) * H
        )
        return a0, k0, s0

    @ti.func
    def local_energy_density_local(self, d, H, gc_scale, a1, kappa, ell_ratio=1.0):
        """Per-voxel damage potential [energy/volume] at frozen ``H``; its d-derivative is ``a0 + s0``.

        Used by the damage line search, never by the operator kernels.
        """
        Gc = self.Params.Gc
        ell = self.Params.ell * ell_ratio
        c_alpha = self.Params.c_alpha
        return gc_scale * (Gc / (c_alpha * ell)) * self.alpha(d) + (1.0 - kappa) * (
            H * self.omega_a1(d, a1 / ti.select(self.Params.xi == 2.0, ell_ratio, 1.0))
        )

    @ti.func
    def local_energy_density(self, d, H, ell_ratio=1.0):
        """``(gc_scale=1, a1=Params.a1, kappa=Params.kappa)`` specialization."""
        return self.local_energy_density_local(
            d, H, 1.0, self.Params.a1, self.Params.kappa, ell_ratio
        )

    @ti.func
    def phase_tangent_coeffs_local_raw(self, d, H, gc_scale, a1, kappa, ell_ratio=1.0):
        """Unfloored mass ``K_raw = gc alpha'' Gc/(c_alpha ell) + (1-kappa) omega''(d; a1) H``.

        Can be negative (AT1 near d = 0; PF-CZM ``alpha'' = -2``); viscosity is added to it
        before the floor. Dropping ``(1-kappa)`` breaks the Jacobian of the residual.
        """
        a0, k0, s0 = self.phase_coeffs_local(d, H, gc_scale, a1, kappa, ell_ratio)
        K_raw = gc_scale * self.ddalpha(d) * self.Params.Gc / (
            self.Params.c_alpha * self.Params.ell * ell_ratio
        ) + (1.0 - kappa) * (
            self.ddomega_a1(d, a1 / ti.select(self.Params.xi == 2.0, ell_ratio, 1.0)) * H
        )
        return K_raw, a0, k0, s0

    @ti.func
    def phase_tangent_coeffs_local(self, d, H, gc_scale, a1, kappa, ell_ratio=1.0):
        K_raw, a0, k0, s0 = self.phase_tangent_coeffs_local_raw(
            d, H, gc_scale, a1, kappa, ell_ratio
        )
        # Positive floor: FISTA needs A positive definite.
        K_mass = ti.max(K_raw, self.k_mass_floor)
        return K_mass, a0, k0, s0

    @ti.func
    def cohesive_phase_feedback(self, d, a1, kappa, drive_derivative, ell_ratio=1.0):
        """Reduced local curvature ``(1-kappa) omega'(d; a1) dH/dd``; see lesson L310."""
        local_a1 = a1 / ti.select(self.Params.xi == 2.0, ell_ratio, 1.0)
        return (1.0 - kappa) * self.domega_a1(d, local_a1) * drive_derivative

    @ti.func
    def phase_tangent_coeffs_local_reduced_raw(
        self, d, H, gc_scale, a1, kappa, drive_derivative, ell_ratio=1.0
    ):
        """Unfloored frozen curvature plus ``(1-kappa) omega' dH/dd``."""
        K_raw, a0, k0, s0 = self.phase_tangent_coeffs_local_raw(
            d, H, gc_scale, a1, kappa, ell_ratio
        )
        return (
            K_raw + self.cohesive_phase_feedback(d, a1, kappa, drive_derivative, ell_ratio),
            a0,
            k0,
            s0,
        )

    @ti.func
    def phase_tangent_coeffs_local_reduced(
        self, d, H, gc_scale, a1, kappa, drive_derivative, ell_ratio=1.0
    ):
        """Floored reduced curvature for cohesive bounded channel solves."""
        K_raw, a0, k0, s0 = self.phase_tangent_coeffs_local_reduced_raw(
            d, H, gc_scale, a1, kappa, drive_derivative, ell_ratio
        )
        return ti.max(K_raw, self.k_mass_floor), a0, k0, s0

    @ti.func
    def phase_tangent_coeffs_local_reduced_visc(
        self, d, H, gc_scale, a1, kappa, drive_derivative, mu, ell_ratio=1.0
    ):
        """Reduced cohesive curvature with viscosity added before the floor."""
        K_raw, a0, k0, s0 = self.phase_tangent_coeffs_local_reduced_raw(
            d, H, gc_scale, a1, kappa, drive_derivative, ell_ratio
        )
        return ti.max(K_raw + mu, self.k_mass_floor), a0, k0, s0

    # Duvaut-Lions: ``mu = eta/dt`` is added BEFORE the floor, so for ``mu >= -min K_raw`` the
    # operator is the exact Hessian of the proximal model; the RHS partner is
    # ``b -= mu (d - d_n)``. ``mu = 0`` is bit-identical to the floored tangent.
    @ti.func
    def phase_tangent_coeffs_local_visc(self, d, H, gc_scale, a1, kappa, mu, ell_ratio=1.0):
        K_raw, a0, k0, s0 = self.phase_tangent_coeffs_local_raw(
            d, H, gc_scale, a1, kappa, ell_ratio
        )
        K_mass = ti.max(K_raw + mu, self.k_mass_floor)
        return K_mass, a0, k0, s0

    @ti.func
    def phase_tangent_coeffs_visc(self, d, H, mu, ell_ratio=1.0):
        """``(gc_scale=1, a1=Params.a1, kappa=Params.kappa)`` viscous tangent."""
        return self.phase_tangent_coeffs_local_visc(
            d, H, 1.0, self.Params.a1, self.Params.kappa, mu, ell_ratio
        )

    @ti.func
    def phase_tangent_coeffs_raw(self, d, H, ell_ratio=1.0):
        """``(gc_scale=1, a1=Params.a1, kappa=Params.kappa)`` UNFLOORED tangent."""
        return self.phase_tangent_coeffs_local_raw(
            d, H, 1.0, self.Params.a1, self.Params.kappa, ell_ratio
        )

    @ti.func
    def degradation(self, d, ell_ratio=1.0):
        return self.degradation_local(d, self.Params.a1, self.Params.kappa, ell_ratio)

    @ti.func
    def degradation_local(self, d, a1, kappa, ell_ratio=1.0):
        """``kappa + (1-kappa) omega(d; a1)`` with per-voxel ``a1`` and residual ``kappa``."""
        return kappa + (1.0 - kappa) * self.omega_a1(
            d, a1 / ti.select(self.Params.xi == 2.0, ell_ratio, 1.0)
        )

    # Exact slope of ``degradation`` / ``degradation_local`` (same a1 rescaling and xi == 2
    # gate); reading g' off any other expression differentiates a degradation nobody applied.
    @ti.func
    def degradation_slope(self, d, ell_ratio=1.0):
        return self.degradation_slope_local(d, self.Params.a1, self.Params.kappa, ell_ratio)

    @ti.func
    def degradation_slope_local(self, d, a1, kappa, ell_ratio=1.0):
        """``d/dd [ kappa + (1-kappa) omega(d; a1) ] = (1-kappa) omega'(d; a1)``."""
        return (1.0 - kappa) * self.domega_a1(
            d, a1 / ti.select(self.Params.xi == 2.0, ell_ratio, 1.0)
        )

    @ti.func
    def degradation_curvature(self, d, ell_ratio=1.0):
        """Second derivative of :meth:`degradation`: ``(1-kappa) omega''(d; a1)``.

        Times a drive ``H`` it is the part of ``phase_tangent_coeffs_raw`` that depends on ``H``.
        """
        one = ti.cast(ti.f64(1.0), self.float_ti)
        ratio = ti.select(
            self.Params.xi == ti.f64(2.0), ti.cast(ti.f64(ell_ratio), self.float_ti), one
        )
        return (one - self.Params.kappa) * self.ddomega_a1(d, self.Params.a1 / ratio)

    # Second degradation for the traceless modes from the same phi: ``omega_dev = omega^beta``
    # (beta rescales the whole shape, not ``m``); beta > 1 degrades faster, endpoints kept.
    @ti.func
    def omega_dev(self, d):
        # Unclamped: pow(+0, beta) = +0, so g_dev(1) = kappa exactly.
        return tm.pow(self.omega(d), self.Params.dev_degradation_beta)

    @ti.func
    def dev_drive_ratio(self, d):
        r"""``omega_dev'/omega' = beta omega^(beta-1)``, omega floored at ``max(kappa, DEV_OMEGA_FLOOR)``.

        Folds the traceless energy into one history ``H`` (``s0 = omega' H``). Only ``beta < 1``
        is clamped: there the ratio diverges as omega -> 0 and one dead voxel would collapse the
        global FISTA Lipschitz step. The clamp under-drives (never creates damage).
        """
        beta = self.Params.dev_degradation_beta
        omega = self.omega(d)
        if ti.static(self.dev_degradation_clamped):
            omega = ti.max(omega, ti.max(self.Params.kappa, DEV_OMEGA_FLOOR))
        return beta * tm.pow(omega, beta - 1.0)

    @ti.func
    def degradation_dev(self, d):
        """Deviatoric-branch degradation ``g_dev = kappa + (1-kappa) omega^beta``."""
        return self.Params.kappa + (1.0 - self.Params.kappa) * self.omega_dev(d)

    @ti.func
    def psi_drive_instant_dev(self, K, mu, strain, J, d):
        r"""Effective drive ``psi_traceful_open + (omega_dev'/omega') psi_traceless`` for ``H``.

        Depends on ``d`` through the ratio, frozen within a phase sub-solve (one-step lag);
        exact at the converged staggered fixed point.
        """
        traceful_open, traceless = self.decomp.psi_drive_parts_instant(K, mu, strain, J)
        return traceful_open + self.dev_drive_ratio(d) * traceless

    @ti.func
    def gamma_density(self, d, grad_d):
        """Crack surface density ``Gc/c_alpha (alpha/ell + ell |grad d|^2)``."""
        return (self.Params.Gc / self.Params.c_alpha) * (
            self.alpha(d) / self.Params.ell + self.Params.ell * tm.dot(grad_d, grad_d)
        )

    # Weak form: int [(a0 + s0) dd + k0 grad d . grad dd] = 0.
    @ti.func
    def phase_coeffs(self, d, H):
        # Bulk specialization of phase_coeffs_local.
        return self.phase_coeffs_local(d, H, 1.0, self.Params.a1, self.Params.kappa)

    def compute_c_alpha(self, quad_pts=32):
        self.Params.c_alpha = compute_c_alpha(float(self.Params.xi), quad_pts)
