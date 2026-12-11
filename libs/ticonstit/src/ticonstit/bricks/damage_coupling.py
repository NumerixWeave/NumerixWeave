"""Phase-field damage coupling of a material-point update (``PFDamageCoupling``, ``degrade_*``).

Resolves ``(d_s, d_t)`` into ``(ws, wt)``: ``ws`` scales the deviatoric stress/tangent, ``wt``
only the tensile hydrostatic part (``Ht + Hp == 1`` incl. h = 0). Effective-stress plasticity
(Zhang 2023 Eqs. 24/28/32): the update returns the effective stress against the undegraded yield
and the split degrades it ONCE, so the physical flow stress is ``ws sigma_y``; degrading the
yield as well would give ``ws^2 sigma_y``. A deviatoric spall closure (``DEVIATORIC_SPALL_CLOSURES``) then decides how the spall
factor reaches the deviatoric/yield weight at mean stress ``h``. The split commutes with ``J``
scaling and rotations but NOT with the PK2 pull-back: degrade the spatial (Cauchy/Kirchhoff)
stress and tangent before pulling back. Raw tensorial Voigt.
"""

import warnings
from collections.abc import Callable

import taichi as ti


@ti.func
def tension_weight(h, wt):
    """Tension-only volumetric weight ``wt Ht + Hp`` (``Ht = [h >= 0]``, ``Hp = 1 - Ht``)."""
    Ht = ti.select(h >= 0.0, 1.0, 0.0)
    Hp = 1.0 - Ht
    return wt * Ht + Hp


# Deviatoric spall closures ``(ws, wt, h) -> ws_eff``: the weight of the deviatoric stress, yield
# and deviatoric tangent once the spall factor ``wt`` is known at mean stress ``h``. Selected by
# name (or injected as a ``@ti.func``) before the first JIT; ``register_deviatoric_spall_closure``
# adds one. Applied only when the spall factor is not already inside ``ws``.


@ti.func
def spall_closure_none(ws, wt, h):
    """Spall damage never reaches the deviator (``ws`` unchanged; the pre-closure behaviour)."""
    return ws


@ti.func
def spall_closure_mean_stress_unilateral(ws, wt, h):
    """``ws (wt Ht + Hp)``: an open (tensile) spall crack loses its deviator and yield, a closed one keeps them.

    Not the Amor split: under a compressive mean stress the deviator is restored completely
    (Amor keeps it degraded), the switch is the trial mean stress (Amor: ``tr eps``), and the
    spall drive it pairs with has no deviatoric energy.
    """
    return ws * tension_weight(h, wt)


# Former name of ``spall_closure_mean_stress_unilateral``; same function object.
spall_closure_amor_tension = spall_closure_mean_stress_unilateral


@ti.func
def spall_closure_crack_normal(ws, wt, h):
    """Experimental: deviator untouched; the crack-normal split carries the spall factor.

    The caller passes ``d_t = 0`` to the return map, so neither the deviator nor the volume sees
    ``wt``, and degrades its result with ``degrade_stress_crack_normal``.
    """
    return ws


@ti.func
def spall_closure_slope_zero(ws, wt, h):
    """``d ws_eff / d h = 0``: the slope of a closure that is piecewise constant in ``h``."""
    return ws * 0.0


DEVIATORIC_SPALL_CLOSURES: dict[str, Callable] = {
    "none": spall_closure_none,
    "mean_stress_unilateral": spall_closure_mean_stress_unilateral,
    "crack_normal": spall_closure_crack_normal,
}
DEFAULT_DEVIATORIC_SPALL_CLOSURE = "none"
# Deprecated closure names, accepted with a DeprecationWarning and mapped to the current name.
DEPRECATED_DEVIATORIC_SPALL_CLOSURES: dict[str, str] = {
    "amor_tension": "mean_stress_unilateral",
}


def canonical_deviatoric_spall_closure(closure):
    """The current name of a closure name (lowercase), warning on a deprecated alias.

    Callables pass through unchanged.
    """
    if callable(closure):
        return closure
    key = str(closure).lower()
    new = DEPRECATED_DEVIATORIC_SPALL_CLOSURES.get(key)
    if new is not None:
        warnings.warn(
            f"deviatoric spall closure {closure!r} is deprecated; use {new!r} (same behaviour: "
            "it is not the Amor split)",
            DeprecationWarning,
            stacklevel=3,
        )
        return new
    return key


# Slope ``(ws, wt, h) -> d ws_eff / d h`` of each closure in the mean stress, keyed by the
# closure function. Stress-update Jacobians need it; a closure without an entry has no known
# derivative and those Jacobians refuse it. ``mean_stress_unilateral`` jumps at ``h = 0`` and is constant
# on either side, so its slope is zero wherever it has one.
DEVIATORIC_SPALL_CLOSURE_SLOPES: dict[Callable, Callable] = {
    spall_closure_none: spall_closure_slope_zero,
    spall_closure_mean_stress_unilateral: spall_closure_slope_zero,
    spall_closure_crack_normal: spall_closure_slope_zero,
}

# Closures that replace the volumetric split by the crack-normal split. The integrator owns the
# per-point crack normal (``crack_normal_update``), passes ``d_t = 0`` to the return map and
# degrades its result with ``degrade_stress_crack_normal`` / ``degrade_tangent_crack_normal``.
CRACK_NORMAL_SPALL_CLOSURES = frozenset({"crack_normal"})
# Spall damage at which the crack normal freezes (the principal direction before it rotates).
CRACK_NORMAL_FREEZE_DAMAGE = 1.0e-2


def closure_uses_crack_normal(closure) -> bool:
    """True for a closure name in ``CRACK_NORMAL_SPALL_CLOSURES`` (or the crack-normal ``@ti.func``)."""
    if callable(closure):
        return closure is spall_closure_crack_normal
    return canonical_deviatoric_spall_closure(closure) in CRACK_NORMAL_SPALL_CLOSURES


def register_deviatoric_spall_closure(
    name: str, closure: Callable, mean_stress_slope: Callable | None = None
) -> None:
    """Register a ``@ti.func closure(ws, wt, h) -> ws_eff`` under ``name`` (lowercase).

    ``mean_stress_slope`` is the ``@ti.func (ws, wt, h) -> d ws_eff / d h`` of the same
    closure, branches included. Without it the closure still degrades the stress, but the
    stress-update Jacobians (``cpp_update_jacobians_eff``) refuse the model.
    """
    if not callable(closure):
        raise TypeError(f"deviatoric spall closure {name!r} must be a @ti.func")
    DEVIATORIC_SPALL_CLOSURES[str(name).lower()] = closure
    if mean_stress_slope is not None:
        register_deviatoric_spall_closure_slope(closure, mean_stress_slope)


def register_deviatoric_spall_closure_slope(closure: Callable, mean_stress_slope: Callable) -> None:
    """Declare ``mean_stress_slope(ws, wt, h) = d closure / d h`` for a closure ``@ti.func``."""
    if not callable(closure) or not callable(mean_stress_slope):
        raise TypeError("a deviatoric spall closure and its slope must both be @ti.func")
    DEVIATORIC_SPALL_CLOSURE_SLOPES[closure] = mean_stress_slope


def deviatoric_spall_closure_slope(closure) -> Callable | None:
    """The registered mean-stress slope of a closure (name or ``@ti.func``), or None."""
    return DEVIATORIC_SPALL_CLOSURE_SLOPES.get(resolve_deviatoric_spall_closure(closure))


def resolve_deviatoric_spall_closure(closure) -> Callable:
    """Return the closure ``@ti.func`` for a registered name or an injected callable."""
    if callable(closure):
        return closure
    key = canonical_deviatoric_spall_closure(closure)
    if key not in DEVIATORIC_SPALL_CLOSURES:
        raise ValueError(
            f"Unknown deviatoric spall closure {closure!r}; "
            f"registered: {sorted(DEVIATORIC_SPALL_CLOSURES)}"
        )
    return DEVIATORIC_SPALL_CLOSURES[key]


def spall_closure_active(has_asb, has_spall, combined) -> bool:
    """Python bool for ``ti.static``: a spall model whose factor is not already in ``ws``.

    Coupled mode with an ASB model degrades the deviator by ``omega_s(d_comb)`` (Zhang 2023
    Eqs. 22/24), which already carries the spall damage, so the closure stays off there.
    """
    return bool(has_spall) and not (bool(has_asb) and bool(combined))


@ti.func
def degrade_flow_resistance(flow_resistance, ws):
    """Degraded flow resistance ``ws * flow_resistance``: the physical flow stress of an effective update.

    Not an input of the effective-stress return map, whose criterion sees the undegraded yield.
    """
    return ws * flow_resistance


@ti.func
def degrade_stress_voigt(stress_intact, ws, wt):
    """Split-degrade a Voigt stress: ``ws (sigma - h I) + (wt Ht + Hp) h I``, ``h = tr(sigma)/3``.

    Commutes with positive rescaling, so Cauchy or Kirchhoff both work; never after the PK2 pull-back.
    """
    h = (stress_intact[0] + stress_intact[1] + stress_intact[2]) / 3.0
    hydro = tension_weight(h, wt) * h
    out = ws * stress_intact
    # ws * sigma_i = ws (s_dev_i + h): replace ws h by the tension-weighted h.
    for i in ti.static(range(3)):
        out[i] = out[i] - ws * h + hydro
    return out


@ti.func
def degrade_tangent(Cep_dev_eff, K_el, v, tr_sigma, ws, wt):
    """Degraded tangent ``ws Cep_dev_eff + (wt Ht + Hp) K_el v v^T`` (``v = [1,1,1,0,0,0]``).

    Same ``h = tr(sigma)/3`` sign test as the stress split.
    """
    h = tr_sigma / 3.0
    return ws * Cep_dev_eff + tension_weight(h, wt) * K_el * v.outer_product(v)


@ti.func
def bulk_modulus_from_voigt(C_voigt):
    """Bulk modulus ``K = v^T C v / 9`` of a raw Voigt operator (mean volumetric response).

    Accumulated from ``C[0, 0] * 0.0`` instead of a literal ``ti.Vector``, which would be
    ``default_fp``-typed and downcast an f64 operator under ``default_fp=ti.f32``.
    """
    K = C_voigt[0, 0] * 0.0
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            K += C_voigt[i, j]
    return K / 9.0


@ti.func
def volumetric_tangent_block(C_like, K_el):
    """Intact volumetric block ``K_el v v^T`` in the dtype of ``C_like`` (no literal vector)."""
    out = C_like * 0.0
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            out[i, j] = K_el
    return out


@ti.func
def degrade_tangent_full(Cep_intact, K_el, tr_sigma, ws, wt):
    """Split-degrade a FULL intact tangent: ``ws (C - C_vol) + (wt Ht + Hp) C_vol``, ``C_vol = K_el v v^T``.

    Consistent with ``degrade_stress_voigt`` only if ``v^T C = 3 K_el v^T`` (isotropic elasticity
    with any rank-1 plastic correction); anisotropic elasticity would need ``v r^T`` with
    ``r^T = v^T C`` (2.4e-2 relative error for an orthotropic probe). Degrade before
    ``push_spatial_c_to_material_C``.
    """
    C_vol = volumetric_tangent_block(Cep_intact, K_el)
    h = tr_sigma / 3.0
    return ws * (Cep_intact - C_vol) + tension_weight(h, wt) * C_vol


@ti.data_oriented
class PFDegradationMixin:
    """Phase-field degradation shared by ``EVP_Uni`` and ``GTN_Uni`` constitutive models.

    The model provides ``has_asb``, ``has_spall``, ``_pf_coupling_combined`` (Python bools for
    ``ti.static``) and ``PF_ASB`` / ``PF_Spall`` with ``@ti.func degradation(d)``.
    """

    @ti.func
    def _pf_degradation_pair(self, d_s, d_t):
        """Resolve the (ws, wt) mechanical-degradation pair from (d_s, d_t).

        ``ws`` scales the deviatoric/yield part, ``wt`` the tensile-volumetric part.
        Decoupled: ``omega_s(d_s)``, ``omega_t(d_t)``; coupled (``_pf_coupling_combined``):
        both at ``d_comb = 1-(1-d_t)(1-d_s)``.
        """
        ws = 1.0
        wt = 1.0
        d_comb = 1.0 - (1.0 - d_t) * (1.0 - d_s)
        if ti.static(self.has_asb):
            d_eff_s = d_s
            if ti.static(self._pf_coupling_combined):
                d_eff_s = d_comb
            ws = self.PF_ASB.degradation(d_eff_s)
        if ti.static(self.has_spall):
            d_eff_t = d_t
            if ti.static(self._pf_coupling_combined):
                d_eff_t = d_comb
            wt = self.PF_Spall.degradation(d_eff_t)
        return ws, wt

    @ti.func
    def _pf_deviatoric_weight(self, ws, wt, h):
        """Deviatoric/yield weight: ``ws`` after the spall closure at mean stress ``h``.

        Stress and tangent must pass the same mean stress so both see one tension branch.
        """
        ws_eff = ws
        if ti.static(
            spall_closure_active(self.has_asb, self.has_spall, self._pf_coupling_combined)
        ):
            ws_eff = self._dev_spall_closure(ws, wt, h)
        return ws_eff

    def set_deviatoric_spall_closure(self, closure):
        """Select the deviatoric spall closure (registered name or ``@ti.func``) before the first JIT."""
        closure = canonical_deviatoric_spall_closure(closure)
        self._dev_spall_closure = resolve_deviatoric_spall_closure(closure)
        self._dev_spall_closure_slope = deviatoric_spall_closure_slope(closure)
        self.deviatoric_spall_closure = closure


class PFDamageCoupling:
    """Phase-field damage-coupling adapter around already-built PF models.

    ``pf_asb`` gives ``ws``, ``pf_spall`` gives ``wt`` (each ``@ti.func degradation(d)``, ``None``
    when inactive). ``has_asb``/``has_spall`` are Python bools for ``ti.static`` (both False = exact
    no-op). ``combined`` evaluates both at ``d_comb = 1 - (1-d_t)(1-d_s)`` (Zhang 2023 Eq. 11).
    ``deviatoric_spall_closure`` is a registered name or an injected ``@ti.func``.
    """

    def __init__(
        self,
        pf_asb=None,
        pf_spall=None,
        has_asb=False,
        has_spall=False,
        combined=False,
        deviatoric_spall_closure=DEFAULT_DEVIATORIC_SPALL_CLOSURE,
    ):
        self.pf_asb = pf_asb
        self.pf_spall = pf_spall
        # Python bools: ti.static removes the branch, so a None model is never dereferenced.
        self.has_asb = bool(has_asb)
        self.has_spall = bool(has_spall)
        self.combined = bool(combined)
        self.deviatoric_spall_closure = canonical_deviatoric_spall_closure(deviatoric_spall_closure)
        self._dev_spall_closure = resolve_deviatoric_spall_closure(self.deviatoric_spall_closure)

    @classmethod
    def from_constitutive(cls, constit):
        """Adapter sharing the constitutive model's ``PF_ASB`` / ``PF_Spall`` and spall closure.

        A model without a closure attribute applies none internally, so the adapter uses ``none``.
        """
        return cls(
            pf_asb=getattr(constit, "PF_ASB", None),
            pf_spall=getattr(constit, "PF_Spall", None),
            has_asb=bool(getattr(constit, "has_asb", False)),
            has_spall=bool(getattr(constit, "has_spall", False)),
            combined=bool(getattr(constit, "_pf_coupling_combined", False)),
            deviatoric_spall_closure=getattr(constit, "deviatoric_spall_closure", "none"),
        )

    @ti.func
    def deviatoric_weight(self, ws, wt, h):
        """``ws`` after the deviatoric spall closure at mean stress ``h`` (identity when inactive)."""
        ws_eff = ws
        if ti.static(spall_closure_active(self.has_asb, self.has_spall, self.combined)):
            ws_eff = self._dev_spall_closure(ws, wt, h)
        return ws_eff

    @ti.func
    def degradation_pair(self, d_s, d_t):
        """Resolve ``(d_s, d_t)`` into ``(ws, wt)``."""
        ws = 1.0
        wt = 1.0
        d_comb = 1.0 - (1.0 - d_t) * (1.0 - d_s)
        if ti.static(self.has_asb):
            d_eff_s = d_s
            if ti.static(self.combined):
                d_eff_s = d_comb
            ws = self.pf_asb.degradation(d_eff_s)
        if ti.static(self.has_spall):
            d_eff_t = d_t
            if ti.static(self.combined):
                d_eff_t = d_comb
            wt = self.pf_spall.degradation(d_eff_t)
        return ws, wt

    @ti.func
    def deviatoric_factor(self, d_s, d_t, h):
        """The deviator's degradation factor ``ws_eff`` at mean stress ``h`` (closure included).

        The factor ``degrade_stress`` applies to the deviatoric stress of a point with mean
        stress ``h``; for a stiffness that must degrade like the deviator.
        """
        ws, wt = self.degradation_pair(d_s, d_t)
        return self.deviatoric_weight(ws, wt, h)

    @ti.func
    def degrade_stress(self, stress_intact, d_s, d_t):
        """Resolve ``(ws, wt)``, apply the closure at this stress's mean, and split-degrade it."""
        ws, wt = self.degradation_pair(d_s, d_t)
        h = (stress_intact[0] + stress_intact[1] + stress_intact[2]) / 3.0
        return degrade_stress_voigt(stress_intact, self.deviatoric_weight(ws, wt, h), wt)

    @ti.func
    def degrade_tangent_from_damage(self, Cep_dev_eff, K_el, v, tr_sigma, d_s, d_t):
        """Resolve ``(ws, wt)`` and split-degrade the tangent (closure at ``tr_sigma / 3``)."""
        ws, wt = self.degradation_pair(d_s, d_t)
        ws = self.deviatoric_weight(ws, wt, tr_sigma / 3.0)
        return degrade_tangent(Cep_dev_eff, K_el, v, tr_sigma, ws, wt)

    @ti.func
    def degrade_yield_scale(self, yield_scale, d_s, d_t, tr_sigma):
        """Return ``ws_eff * yield_scale``, the physical yield scale of a degraded point.

        For a return map that works in PHYSICAL stress; never combine it with ``degrade_stress``
        on the result, which degrades the deviator a second time (``ws^2 sigma_y``). The
        composition seams return the effective stress at the undegraded yield instead.
        ``tr_sigma`` is the trace whose sign the closure tests.
        """
        ws, wt = self.degradation_pair(d_s, d_t)
        ws = self.deviatoric_weight(ws, wt, tr_sigma / 3.0)
        return degrade_flow_resistance(yield_scale, ws)

    @ti.func
    def spall_weight(self, d_s, d_t):
        """The spall factor ``wt`` of ``degradation_pair`` (the crack-normal split's weight)."""
        _ws, wt = self.degradation_pair(d_s, d_t)
        return wt

    @ti.func
    def degrade_spatial_tangent(self, Cep_intact, C_elastic_voigt, tr_sigma, d_s, d_t):
        """Split-degrade an intact SPATIAL tangent (before push-forward); K from ``C_elastic_voigt``.

        Inherits ``degrade_tangent_full``'s precondition: certified for isotropic elasticity only.
        """
        ws, wt = self.degradation_pair(d_s, d_t)
        ws = self.deviatoric_weight(ws, wt, tr_sigma / 3.0)
        K_el = bulk_modulus_from_voigt(C_elastic_voigt)
        return degrade_tangent_full(Cep_intact, K_el, tr_sigma, ws, wt)


# --- Crack-normal spall split (fixed smeared crack; experimental, opt-in) ---------------------
# An open spall crack of unit normal n loses (1 - wt) of its normal traction s_nn = n.sigma.n
# and keeps every other stiffness. The released stress is that of a crack-opening strain e n(x)n
# with e chosen so that n.sigma.n = wt s_nn:
#   sigma_d = sigma - c s_nn / (lam + 2 mu) (lam I + 2 mu n(x)n),  c = (1 - wt) [s_nn > 0],
# the gradient of psi = psi_0 - c (n.C.eps)^2 / (2 n.C.n) for isotropic C, so the elastic tangent
# stays symmetric. A closed crack (s_nn <= 0) transmits compression and shear in full. The
# normal is FIXED: ``crack_normal_update`` freezes the maximum principal direction of the
# effective stress once d_t reaches ``CRACK_NORMAL_FREEZE_DAMAGE`` (not grad phi, which vanishes
# at the band centre and is mesh-noisy). Isotropic elasticity only (K, mu). Raw tensorial Voigt
# [xx, yy, zz, xy, xz, yz]; spatial stress only, never PK2.


@ti.func
def max_principal_direction(stress_voigt):
    """Unit eigenvector of the largest principal stress (zero vector for a zero stress).

    Repeated squaring of the shifted ``sigma / |sigma| + I`` (eigenvalues in [0, 2]): 2^12 powers
    isolate the top eigenspace; its largest column is the direction. A repeated top eigenvalue
    returns some vector of that eigenspace.
    """
    s = stress_voigt
    M = ti.Matrix([[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]])
    nrm = ti.sqrt((M * M).sum())
    n = ti.Vector([s[0], s[1], s[2]]) * 0.0
    if nrm > 0.0:
        M = M / nrm
        for i in ti.static(range(3)):
            M[i, i] += 1.0
        for _ in ti.static(range(12)):
            M = M @ M
            M = M / ti.max(ti.sqrt((M * M).sum()), 1.0e-300)
        col = ti.Vector([M[0, 0], M[1, 0], M[2, 0]])
        for j in ti.static(range(1, 3)):
            cj = ti.Vector([M[0, j], M[1, j], M[2, j]])
            if cj.norm_sqr() > col.norm_sqr():
                col = cj
        n = col / ti.max(col.norm(), 1.0e-300)
    return n


@ti.func
def crack_normal_update(n_stored, stress_eff, d_t):
    """``(n, n_store)``: the normal to degrade with and the one to store.

    A stored (unit) normal is kept. Otherwise the current maximum principal direction of the
    effective stress is used, and stored (frozen) once ``d_t >= CRACK_NORMAL_FREEZE_DAMAGE``.
    """
    n = n_stored
    n_store = n_stored
    if n_stored.norm_sqr() < 0.25:
        n = max_principal_direction(stress_eff)
        n_store = n * 0.0
        if d_t >= CRACK_NORMAL_FREEZE_DAMAGE:
            n_store = n
    return n, n_store


@ti.func
def _crack_normal_vectors(n, K, mu):
    """``a = lam I + 2 mu n(x)n`` (Voigt), ``r`` with ``r . sigma_voigt = n.sigma.n``, and ``lam + 2 mu``."""
    lam = K - (2.0 / 3.0) * mu
    nn = ti.Vector([n[0] * n[0], n[1] * n[1], n[2] * n[2], n[0] * n[1], n[0] * n[2], n[1] * n[2]])
    a = 2.0 * mu * nn
    for i in ti.static(range(3)):
        a[i] += lam
    r = nn
    for i in ti.static(range(3, 6)):
        r[i] = 2.0 * nn[i]
    return a, r, lam + 2.0 * mu


@ti.func
def crack_normal_traction(stress_voigt, n):
    """Normal traction ``n . sigma . n`` of a tensorial-Voigt stress."""
    s = stress_voigt
    return (
        s[0] * n[0] * n[0]
        + s[1] * n[1] * n[1]
        + s[2] * n[2] * n[2]
        + 2.0 * (s[3] * n[0] * n[1] + s[4] * n[0] * n[2] + s[5] * n[1] * n[2])
    )


@ti.func
def degrade_stress_crack_normal(stress_voigt, n, wt, K, mu):
    """``sigma - c s_nn / (lam + 2 mu) (lam I + 2 mu n(x)n)``, ``c = (1 - wt) [s_nn > 0]``; identity for n = 0."""
    a, _r, m = _crack_normal_vectors(n, K, mu)
    snn = crack_normal_traction(stress_voigt, n)
    c = (1.0 - wt) * ti.select(snn > 0.0, 1.0, 0.0)
    return stress_voigt - (c * snn / m) * a


@ti.func
def degrade_tangent_crack_normal(Cep, stress_voigt, n, wt, K, mu):
    """Consistent tangent of ``degrade_stress_crack_normal`` at fixed n: ``Cep - (c / m) a (r^T Cep)``.

    ``Cep`` maps any strain-rate Voigt to the tensorial stress Voigt; the branch is taken from
    ``stress_voigt`` (the stress being degraded), the Heaviside's derivative is zero a.e.
    """
    a, r, m = _crack_normal_vectors(n, K, mu)
    snn = crack_normal_traction(stress_voigt, n)
    c = (1.0 - wt) * ti.select(snn > 0.0, 1.0, 0.0)
    rC = Cep.transpose() @ r  # (r^T Cep)^T
    return Cep - (c / m) * a.outer_product(rC)
