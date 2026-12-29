"""Bilinear / Benzeggagh-Kenane mixed-mode cohesive traction-separation law.

``CohesiveLaw.update`` is stateless: the caller owns ``damage`` (and the post-processing
output ``delta_max``) and threads them through ``CohesiveInput``/``CohesiveOutput``. Damage
is the irreversible state: the update evaluates the bilinear damage of the current opening at
the current mode mixity and keeps the larger of that and the committed damage, so damage
never decreases and a point below onset at every mixity it has seen is never damaged.
Normal opening is Macaulay (compression is an undamaged penalty), shear is the effective
norm ``sqrt(ds1^2 + ds2^2)``, and the returned tangent is the local 2x2 ``dT/d delta``.
"""

import math
import warnings

import numpy as np
import taichi as ti

# Blend helpers shared with CompositeCohesive (``ti.pyfunc``: host and kernel). CohesiveLaw.update
# writes the same blends inline with constants typed in its own dtype.


@ti.pyfunc
def quadratic_onset_inverse_square(B, x_n, x_s):
    """``1/x_m0^2 = (1-B)/x_n^2 + B/x_s^2``: quadratic onset along a fixed mode mix."""
    return (1.0 - B) / (x_n * x_n) + B / (x_s * x_s)


@ti.pyfunc
def bk_fracture_energy(B, G_Ic, G_IIc, bk_eta):
    """Benzeggagh-Kenane blend ``G_c = G_Ic + (G_IIc - G_Ic) * B**bk_eta``."""
    return G_Ic + (G_IIc - G_Ic) * ti.pow(B, bk_eta)


@ti.pyfunc
def bk_fracture_energy_derivative(B, G_Ic, G_IIc, bk_eta, eps):
    """``dG_c/dB`` of :func:`bk_fracture_energy`; ``eps`` guards ``B = 0``."""
    return (G_IIc - G_Ic) * bk_eta * ti.pow(B + eps, bk_eta - 1.0)


@ti.pyfunc
def linear_blend_fracture_energy(B, G_Ic, G_IIc):
    """The ``law_kind="bilinear"`` energy blend ``(1-B) G_Ic + B G_IIc``."""
    return (1.0 - B) * G_Ic + B * G_IIc


@ti.dataclass
class CohesiveInput:
    """Input of the cohesive update.

    Fields:
        delta_n: Signed normal separation (<0 = contact).
        delta_s: Effective shear separation ``sqrt(ds1^2 + ds2^2)`` (>= 0).
        delta_max_in: Largest effective opening ``sqrt(<dn>+^2 + ds^2)`` seen so far. Not
            read by the damage update; it is carried to ``delta_max_out`` for
            post-processing.
        damage_in: Committed damage, the irreversible state: a lower bound of the returned
            damage, and the start value of the viscous branch.
        dt: Time increment of the update (>= 0, finite), in the time unit of ``eta_visc``;
            read only by the viscous branch.
        eta: Viscosity of this call where it is > 0, else the law's ``eta_visc``; read only
            when the law was built with ``eta_visc > 0``.
    """

    delta_n: ti.f64
    delta_s: ti.f64
    delta_max_in: ti.f64
    damage_in: ti.f64
    dt: ti.f64
    eta: ti.f64


@ti.dataclass
class CohesiveOutput:
    """Output of the cohesive update: tractions, history, local 2x2 ``dT/d delta``."""

    T_n: ti.f64
    T_s: ti.f64
    damage_out: ti.f64
    delta_max_out: ti.f64
    dTn_dn: ti.f64
    dTn_ds: ti.f64
    dTs_dn: ti.f64
    dTs_ds: ti.f64


@ti.dataclass
class CohesiveDissipation:
    """Output of :meth:`CohesiveLaw.dissipation`: the energy per unit area the damage of a trial
    opening dissipates from the committed damage, its derivatives with the trial and the
    step-start openings, and the trial damage (equal to ``CohesiveOutput.damage_out`` of the
    same input).

    Fields:
        m: Incremental dissipation per unit area (>= 0; 0 for frozen damage).
        dm_dn: ``dm / d delta_n`` (0 in contact and wherever the damage is frozen).
        dm_ds: ``dm / d delta_s`` with ``delta_s`` the effective shear opening.
        damage_out: Trial damage.
        dm_dstart_n: ``dm / d start_n`` at fixed trial opening (0 without viscosity).
        dm_dstart_s: ``dm / d start_s`` at fixed trial opening (0 without viscosity).
    """

    m: ti.f64
    dm_dn: ti.f64
    dm_ds: ti.f64
    damage_out: ti.f64
    dm_dstart_n: ti.f64
    dm_dstart_s: ti.f64


@ti.dataclass
class CohesiveWork:
    """Signed work per unit area and its gradient with respect to the trial opening."""

    m: ti.f64
    dm_dn: ti.f64
    dm_ds: ti.f64


@ti.dataclass
class CohesiveDissipationSplit:
    """Total trial result and two contributions to its work and gradient.

    The last two fields are the derivatives of the held work with respect to the
    start opening. The driven work's start derivatives are those of ``total``
    (``dm_dstart_n``, ``dm_dstart_s``) less these.
    """

    total: CohesiveDissipation
    relaxation: CohesiveWork
    driven: CohesiveWork
    drelaxation_dstart_n: ti.f64
    drelaxation_dstart_s: ti.f64


@ti.func
def _held_opening(inp, start_n, start_s):
    return CohesiveInput(
        delta_n=start_n,
        delta_s=start_s,
        delta_max_in=inp.delta_max_in,
        damage_in=inp.damage_in,
        dt=inp.dt,
        eta=inp.eta,
    )


@ti.func
def _split_work(trial, held):
    zero = ti.f64(0.0)
    # The held input has its trial opening at the start, so both derivatives add.
    return CohesiveDissipationSplit(
        total=trial,
        relaxation=CohesiveWork(m=held.m, dm_dn=zero, dm_ds=zero),
        driven=CohesiveWork(m=trial.m - held.m, dm_dn=trial.dm_dn, dm_ds=trial.dm_ds),
        drelaxation_dstart_n=held.dm_dn + held.dm_dstart_n,
        drelaxation_dstart_s=held.dm_ds + held.dm_dstart_s,
    )


#: Cohesive laws that do not provide :meth:`CohesiveLaw.dissipation` yet, by class name.
#: The composite-boxel interface operators (``CompositeCohesive``, ``CompositeCohesiveTwoPlane``)
#: carry a frozen-damage plane (``PlaneLaw``) and no damage evolution of their own.
DISSIPATION_UNSUPPORTED_LAWS = (
    "Chen2021Law",
    "VariationalInterfaceLaw",
    "PlaneLaw",
)


def dissipation_point_problem(law_kind, G_Ic, G_IIc, bk_eta) -> str | None:
    """Why the incremental dissipation of a B-K point with these parameters has no gradient
    at pure mode I, or ``None`` when it has one.

    With ``G_Ic != G_IIc`` the shear slope of the dissipation goes as ``s^(2 bk_eta - 1)`` at
    pure mode I: unbounded below 1/2, and at exactly 1/2 a finite one-sided limit ``c > 0`` in
    every shear direction, so ``m ~ m0 + c |s|`` is a cone at ``s = 0`` with no single
    gradient (a gradient-based constraint would see a zero row where ``m`` changes to first
    order). Both are refused; above 1/2 the slope goes to zero continuously. With equal
    toughnesses the mixity does not enter and any ``bk_eta`` is fine.
    """
    if law_kind != "bk" or float(G_IIc) == float(G_Ic):
        return None
    eta = float(bk_eta)
    if eta < 0.5:
        return (
            f"bk with bk_eta = {eta} < 0.5 and G_Ic != G_IIc: the slope of the dissipation "
            "with the shear opening is unbounded at pure mode I (it goes as s^(2 bk_eta - 1)), "
            "so the incremental dissipation is refused; use bk_eta > 0.5."
        )
    if eta == 0.5:
        return (
            "bk with bk_eta = 0.5 and G_Ic != G_IIc: at pure mode I the dissipation has a "
            "cusp in the shear opening (m ~ m0 + c |s|, no single gradient), so the "
            "incremental dissipation is refused for a gradient-based constraint; use "
            "bk_eta > 0.5."
        )
    return None


def require_incremental_dissipation(law):
    """Return ``law`` if it provides the incremental dissipation, else raise naming it.

    Both viscosity settings of :class:`CohesiveLaw` support dissipation. B-K requires
    ``bk_eta > 0.5`` unless ``G_Ic == G_IIc`` (see :func:`dissipation_point_problem`).
    """
    name = type(law).__name__
    if isinstance(law, CohesiveLaw):
        problem = dissipation_point_problem(law.law_kind, law._G_Ic, law._G_IIc, law._bk_eta)
        if problem:
            raise NotImplementedError(f"CohesiveLaw {problem}")
        return law
    supported = "CohesiveLaw (bilinear / bk with bk_eta > 0.5 or G_Ic == G_IIc)"
    if name in DISSIPATION_UNSUPPORTED_LAWS:
        raise NotImplementedError(
            f"{name}: the incremental dissipation is not implemented for this cohesive law yet; "
            f"supported: {supported}."
        )
    raise TypeError(
        f"{name} is not a cohesive law with an incremental dissipation; supported: {supported}."
    )


#: Coefficients of kappa^(2n - 1), n = 1..10, in 1/kappa - 1/(exp(kappa) - 1) = 1/2 + sum, that
#: is -B_2n / (2n)!. Below kappa = 1 the truncated series is within 0.6 ulp of the function in
#: f64; from 1 on the closed form is within 1.5 ulp.
_THETA_SERIES = (
    -1.0 / 12.0,
    1.0 / 720.0,
    -1.0 / 30240.0,
    1.0 / 1209600.0,
    -1.0 / 47900160.0,
    691.0 / 1307674368000.0,
    -1.0 / 74724249600.0,
    3617.0 / 10670622842880000.0,
    -43867.0 / 5109094217170944000.0,
    174611.0 / 802857662698291200000.0,
)
#: The same, highest order first, for Horner's rule.
_THETA_HORNER = tuple(reversed(_THETA_SERIES))


@ti.data_oriented
class CohesiveLaw:
    """Bilinear / B-K mixed-mode cohesive law; parameters are 0-d fields.

    ``law_kind`` (``"bilinear"`` linear energy blend, ``"bk"`` B-K blend) is resolved
    with ``ti.static``. ``eta_visc > 0`` compiles in Duvaut-Lions regularization (see
    Viscosity below).

    With ``B = ds^2 / (<dn>+^2 + ds^2)`` the mode mixity of the current opening
    ``delta_m = sqrt(<dn>+^2 + ds^2)``:

    - onset ``delta_m0(B)`` from the quadratic stress criterion,
      ``1 / delta_m0^2 = (1-B) / (sigma_n/K_n)^2 + B / (sigma_s/K_s)^2``;
    - final opening ``delta_mf(B) = 2 G_c(B) / (K_eff(B) delta_m0(B))`` with
      ``K_eff = (1-B) K_n + B K_s``, so a proportional path dissipates ``G_c(B)`` where
      ``delta_mf(B) > delta_m0(B)`` (rate-independent law; with viscosity the dissipated
      energy depends on the path and the rate);
    - trial damage ``d_trial = delta_mf (delta_m - delta_m0) / (delta_m (delta_mf - delta_m0))``
      between onset and final opening, 0 below, 1 above;
    - ``d = max(damage_in, d_trial)`` and ``T = (1-d) K delta`` (``K_n delta_n`` in contact).

    ``B`` is the opening-based mixity of Turon et al. (2006). It equals the energy ratio
    ``G_II / G_T`` only for ``K_n = K_s``; with unequal stiffnesses the toughness blend is
    evaluated at the opening ratio.

    The dissipation ``1/2 (K_n <dn>+^2 + K_s ds^2) dd`` is never negative. Along a path of
    changing mixity its total depends on the path and can exceed ``G_c`` of any one mixity.

    Where ``delta_mf(B) <= delta_m0(B)`` (toughness below the elastic energy at onset,
    ``2 G_c K < sigma^2`` in a pure mode: usually a stiffness too low for the strength) the
    law has no softening branch and is brittle at that mixity: elastic up to onset, fully
    damaged past it. A proportional path then dissipates the elastic energy at onset,
    ``1/2 K_eff delta_m0^2``, which is not below ``G_c(B)``. Construction warns when sampled
    mixities show this.

    Domain. Parameters are positive and finite, in units in which the onset openings
    ``sigma / K``, their inverse squares, the onset ratio ``(delta_n0 / delta_s0)^2`` and its
    inverse, ``A / K_eff`` (``A = 1 / delta_m0^2``) and ``K / (R - 1)`` are ordinary numbers
    of the law's dtype, with ``R = delta_mf / delta_m0``. SI (m, Pa, Pa/m, J/m^2) and
    mm-N-MPa interface data satisfy this in f32 and f64. The update has no absolute
    tolerances, so its results do not depend on the unit system; outside this domain nothing
    is guarded and results can be inaccurate or non-finite.

    Precision. Damage is the state, and near the final opening the traction is
    ``(1 - d) K delta`` with ``1 - d`` of order ``1 / R``, so traction and tangent lose
    about ``R`` times the rounding of the dtype, and a damage increment smaller than that
    rounding is not stored (the point then holds on the secant until the opening has grown
    enough). The relative error stays near 1e-3 or below for ``R`` up to about 1e4 in f32
    and 1e12 in f64; at ``R = 2e5`` in f32 (``K`` 1e16 Pa/m, 10 MPa, 1000 J/m^2) it reaches
    several per cent of the current traction. Use an f64 law for stiff, tough interfaces;
    construction warns when a sampled ``R`` is above that limit of the law's dtype.

    Tangent. The returned 2x2 matrix is the derivative of the returned traction at fixed
    ``damage_in`` wherever that derivative exists. On the three switches the traction is
    continuous (except the jump at onset of a brittle mixity) and one side is returned: the
    secant ``(1 - damage_in) K`` where ``d_trial == damage_in``, the contact stiffness
    ``K_n`` at ``delta_n == 0``, and zero opening stiffness from ``delta_mf`` on. At pure
    mode I the slip column is ``(0, (1-d) K_s)``. That is the one-sided derivative for the
    bilinear blend and for ``bk_eta > 0.5``; at ``bk_eta = 0.5`` the true cross term is
    finite and not zero, and below 0.5 it is unbounded, so use ``bk_eta > 0.5`` (fitted
    exponents are above 1) with implicit solvers.

    Viscosity. With ``eta_visc > 0`` the damage follows ``dd/dt = (d_ri - d) / eta``
    (Duvaut-Lions), ``d_ri = max(damage_in, d_trial)`` being the rate-independent damage
    above. One backward-Euler step of length ``dt`` gives

        ``d = (eta d_n + dt d_ri) / (eta + dt) = d_n + w (d_ri - d_n)``, ``w = dt / (eta + dt)``,

    with ``d_n = damage_in``; ``eta`` and ``dt`` are in the same time unit. ``w`` is formed
    from ``eta / dt`` or ``dt / eta``, whichever is at most 1, so it does not overflow for any
    finite ``dt >= 0``. ``dt = 0`` means no evolution, ``d = d_n`` exactly; as ``dt / eta``
    grows the update tends to the rate-independent one (``w -> 1``). A positive ``eta_visc``
    that is not a positive finite number of the law's dtype is refused at construction.

    The returned damage is the state, and with it the irreversibility threshold: new damage
    starts where ``d_trial`` exceeds it, and no separate rate-independent history is kept. With
    ``eta > 0`` the threshold lags the rate-independent one, and the two coincide as
    ``eta -> 0``. For example, from ``d_n = 0`` a step with ``dt = eta`` toward ``d_trial =
    0.8`` stores 0.4; unloading to ``d_trial = 0.3`` then holds 0.4 (a law that kept the peak
    target would relax on toward 0.8), and reloading damages again once ``d_trial`` exceeds 0.4.
    Damage never decreases. See :meth:`dissipation` for the work quadrature.

    The increment ``w (d_ri - d_n)`` is rounded to the dtype of the stored damage: one below
    half its spacing at ``d_n`` (about 3e-8 near 0.5 in f32, 6e-17 in f64) is lost, so in f32
    steps with ``dt / eta`` below about 1e-7 leave the damage unchanged however many there are.

    The tangent is the derivative at fixed ``d_n`` and ``dt`` on the smooth branches:
    ``w`` times the rate-independent tangent plus ``1 - w`` times the secant at ``d_n``, which
    is the committed secant ``(1 - d_n) K`` when unloading, ``(1 - w)(1 - d_n) K`` in opening
    past the final opening, and ``K_n`` in contact. At onset, at the tie ``d_trial ==
    damage_in`` and at the contact switch one side is returned, as for the rate-independent
    tangent above, with the same pure-mode-I restriction on ``bk_eta``. tifem symmetrizes this
    generally non-symmetric local tangent in both of its tangent forms.
    """

    #: Order of the parameters in a point vector of ``update_at`` / ``secant_stiffness_at``.
    POINT_PARAMS = ("sigma_n", "sigma_s", "G_Ic", "G_IIc", "K_n", "K_s", "bk_eta")

    #: Above ``_PRECISION_LIMIT / eps`` of the dtype (about 1e4 in f32, 4e12 in f64) the
    #: softening ratio costs more than three digits of the traction near the final opening.
    _PRECISION_LIMIT = 1.0e-3

    def __init__(self, params=None, law_kind="bilinear", ti_type=ti.f64):
        if law_kind not in ("bilinear", "bk"):
            raise ValueError(f"Unknown law_kind {law_kind!r}; expected 'bilinear' or 'bk'.")
        self.law_kind = law_kind
        self.float_ti = ti_type

        self.sigma_n = ti.field(self.float_ti, shape=())
        self.sigma_s = ti.field(self.float_ti, shape=())
        self.G_Ic = ti.field(self.float_ti, shape=())
        self.G_IIc = ti.field(self.float_ti, shape=())
        self.K_n = ti.field(self.float_ti, shape=())
        self.K_s = ti.field(self.float_ti, shape=())
        self.bk_eta = ti.field(self.float_ti, shape=())
        self.eta_visc = ti.field(self.float_ti, shape=())

        # Host mirror of eta_visc: ti.static() needs a Python constant to gate the viscous branch.
        self._eta_visc_host = 0.0

        if params is not None:
            self.read_params(params)
            self.initialize()

    def read_params(self, params):
        """Stage material parameters on the host; ``initialize()`` copies them to fields."""
        self._sigma_n = float(params["sigma_n"])
        self._sigma_s = float(params["sigma_s"])
        self._G_Ic = float(params["G_Ic"])
        self._G_IIc = float(params["G_IIc"])
        # K_n/K_s are required so the onset displacements sigma/K are unambiguous.
        self._K_n = float(params["K_n"])
        self._K_s = float(params["K_s"])
        self._bk_eta = float(params.get("bk_eta", 1.0))
        self._eta_visc = float(params.get("eta_visc", 0.0))
        self._check_params()

    def _check_params(self):
        """Refuse parameters the update would divide by; warn about brittle mixities and about
        a softening ratio too large for the law's dtype."""
        names = ["sigma_n", "sigma_s", "G_Ic", "G_IIc", "K_n", "K_s"]
        if self.law_kind == "bk":
            names.append("bk_eta")
        for name in names:
            value = getattr(self, "_" + name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"CohesiveLaw: {name} must be positive and finite, got {value!r}.")
        if not (math.isfinite(self._eta_visc) and self._eta_visc >= 0.0):
            raise ValueError(
                f"CohesiveLaw: eta_visc must be non-negative and finite, got {self._eta_visc!r}."
            )
        if self._eta_visc > 0.0 and self.float_ti == ti.f32:
            with np.errstate(over="ignore"):
                stored = float(np.float32(self._eta_visc))
            if not (math.isfinite(stored) and stored > 0.0):
                raise ValueError(
                    f"CohesiveLaw: eta_visc = {self._eta_visc!r} is not a positive finite f32; "
                    f"the f32 law stores it as {stored!r}."
                )

        # A sample, not a proof: a mixity between the samples can still be brittle, and the
        # update is well defined there. Parameters outside the documented domain, whose
        # ratio cannot be formed in host floats, get no warning.
        try:
            ratios = [(self.softening_ratio(i / 100.0), i / 100.0) for i in range(101)]
        except (ZeroDivisionError, OverflowError):
            return
        if not all(math.isfinite(ratio) for ratio, _ in ratios):
            return
        ratio, B = min(ratios)
        if not ratio > 1.0:
            warnings.warn(
                f"CohesiveLaw ({self.law_kind}): no softening branch at mode mixity B = {B:g}, "
                f"where delta_mf / delta_m0 = {ratio:.6g} <= 1; the interface is brittle there "
                f"(full damage at onset). Raise the stiffnesses or the toughnesses, or lower "
                f"the strengths.",
                UserWarning,
                stacklevel=3,
            )
        ratio, B = max(ratios)
        eps = 2.0**-23 if self.float_ti == ti.f32 else 2.0**-52
        if ratio * eps > self._PRECISION_LIMIT:
            dtype = "f32" if self.float_ti == ti.f32 else "f64"
            advice = "Use an f64 law or a lower" if dtype == "f32" else "Use a lower"
            warnings.warn(
                f"CohesiveLaw ({self.law_kind}): delta_mf / delta_m0 = {ratio:.6g} at mode "
                f"mixity B = {B:g} is above {self._PRECISION_LIMIT / eps:.3g}, where an {dtype} "
                f"law loses more than three digits of the traction near the final opening. "
                f"{advice} penalty stiffness.",
                UserWarning,
                stacklevel=3,
            )

    def softening_ratio(self, B):
        """``delta_mf / delta_m0`` of the staged parameters at mixity ``B`` (host float).

        It is ``2 G_c(B) A(B) / K_eff(B)`` with ``A = 1 / delta_m0^2``; the law softens at
        ``B`` where it exceeds 1 and is brittle elsewhere.
        """
        delta_n0 = self._sigma_n / self._K_n
        delta_s0 = self._sigma_s / self._K_s
        A = (1.0 - B) / (delta_n0 * delta_n0) + B / (delta_s0 * delta_s0)
        weight = B**self._bk_eta if self.law_kind == "bk" else B
        G_c = self._G_Ic * (1.0 - weight) + self._G_IIc * weight
        return 2.0 * G_c * A / ((1.0 - B) * self._K_n + B * self._K_s)

    @property
    def host_params(self):
        """The staged parameters as host floats: ``POINT_PARAMS`` and ``eta_visc``."""
        names = (*self.POINT_PARAMS, "eta_visc")
        return {name: float(getattr(self, "_" + name)) for name in names}

    def point_params(self, **changes):
        """Host point vector (``POINT_PARAMS`` order) of the staged parameters with ``changes``.

        ``changes`` maps parameter names of ``POINT_PARAMS`` to values that replace the law's.
        The result is checked like the law's own parameters (``check_point_params``).
        """
        unknown = sorted(set(changes) - set(self.POINT_PARAMS))
        if unknown:
            raise ValueError(
                f"CohesiveLaw.point_params: unknown parameter(s) {unknown}; expected some of "
                f"{list(self.POINT_PARAMS)}."
            )
        values = {name: float(getattr(self, "_" + name)) for name in self.POINT_PARAMS}
        values.update({name: float(value) for name, value in changes.items()})
        self.check_point_params(values)
        return np.array([values[name] for name in self.POINT_PARAMS], dtype=np.float64)

    def check_point_params(self, values):
        """Check a parameter set for ``update_at`` as the constructor checks the law's own.

        ``values`` maps every name of ``POINT_PARAMS`` to a float. Raises ``ValueError`` for a
        parameter the update would divide by and warns about brittle mixities and a softening
        ratio too large for the dtype, with the law kind of this law.
        """
        missing = [name for name in self.POINT_PARAMS if name not in values]
        if missing:
            raise ValueError(f"CohesiveLaw.check_point_params: missing {missing}.")
        shadow = object.__new__(type(self))
        shadow.law_kind = self.law_kind
        shadow.float_ti = self.float_ti
        shadow._eta_visc = self._eta_visc
        for name in self.POINT_PARAMS:
            setattr(shadow, "_" + name, float(values[name]))
        shadow._check_params()

    def initialize(self):
        """Assign staged parameters to the fields and record the host ``eta_visc``."""
        self.sigma_n[None] = self._sigma_n
        self.sigma_s[None] = self._sigma_s
        self.G_Ic[None] = self._G_Ic
        self.G_IIc[None] = self._G_IIc
        self.K_n[None] = self._K_n
        self.K_s[None] = self._K_s
        self.bk_eta[None] = self._bk_eta
        self.eta_visc[None] = self._eta_visc
        self._eta_visc_host = self._eta_visc

    @ti.func
    def secant_stiffness(self, damage, delta_n, floor):
        """Secant (unloading) stiffnesses ``(k_n, k_s)`` at ``damage``, never below ``floor K``.

        ``k_n = K_n`` in contact (``delta_n <= 0``), else ``max(1 - damage, floor) K_n``;
        ``k_s = max(1 - damage, floor) K_s``. Both are positive for ``floor > 0``, so a modulus
        built from them is positive definite where the consistent tangent of a softening point
        is not. It is a stiffness for preconditioners, not the derivative of the traction:
        ``(1 - damage) K delta`` is the traction, so it is the tangent only while the damage
        does not grow. Pass the damage of the current update (``damage_out``).
        """
        return self._secant(damage, delta_n, floor, self.K_n[None], self.K_s[None])

    @ti.func
    def secant_stiffness_at(self, damage, delta_n, floor, point):
        """``secant_stiffness`` with the stiffnesses of ``point`` (see ``update_at``)."""
        return self._secant(
            damage,
            delta_n,
            floor,
            ti.cast(point[4], self.float_ti),
            ti.cast(point[5], self.float_ti),
        )

    @ti.func
    def _secant(self, damage, delta_n, floor, K_n, K_s):
        one = ti.cast(1.0, self.float_ti)
        keep = ti.max(one - ti.cast(damage, self.float_ti), ti.cast(floor, self.float_ti))
        k_n = K_n * ti.select(delta_n > 0.0, keep, one)
        k_s = K_s * keep
        return k_n, k_s

    @ti.func
    def update(self, inp: CohesiveInput) -> CohesiveOutput:
        """Traction-separation update returning tractions, damage and the 2x2 tangent.

        Every temporary and constant of the rate-independent part is in the law's dtype
        (``ti_type``), whatever Taichi's default_fp.
        """
        return self._update(
            inp,
            self.sigma_n[None],
            self.sigma_s[None],
            self.G_Ic[None],
            self.G_IIc[None],
            self.K_n[None],
            self.K_s[None],
            self.bk_eta[None],
        )

    @ti.func
    def update_at(self, inp: CohesiveInput, point) -> CohesiveOutput:
        """``update`` with the parameters of one point instead of the law's own.

        ``point`` is a vector in the order of ``POINT_PARAMS`` (``point_params`` builds one).
        The law kind and the viscosity stay those of the law: they select compiled branches.
        One kernel serves every parameter set, so an interface with many parameter sets
        compiles once.
        """
        return self._update(
            inp,
            ti.cast(point[0], self.float_ti),
            ti.cast(point[1], self.float_ti),
            ti.cast(point[2], self.float_ti),
            ti.cast(point[3], self.float_ti),
            ti.cast(point[4], self.float_ti),
            ti.cast(point[5], self.float_ti),
            ti.cast(point[6], self.float_ti),
        )

    @ti.func
    def _viscous_weight(self, inp):
        zero = ti.cast(0.0, self.float_ti)
        one = ti.cast(1.0, self.float_ti)
        eta_v = ti.cast(self.eta_visc[None], self.float_ti)
        eta_call = ti.cast(inp.eta, self.float_ti)
        if eta_call > zero:
            eta_v = eta_call
        dt = ti.cast(inp.dt, self.float_ti)
        # Backward-Euler weight w = dt / (eta + dt) of the rate-independent damage d, formed
        # from the ratio that is at most 1 so eta + dt cannot overflow: 0 at dt = 0 (no
        # evolution, exactly), 1 as dt / eta -> infinity. eta_v > 0 in the law's dtype.
        # Both operands of the ratio are scaled by 1/4 (exact): the fast f32 division of
        # CUDA returns 0 for a divisor above 2^126.
        quarter = ti.cast(0.25, self.float_ti)
        w = zero
        if dt >= eta_v:
            w = one / (one + (quarter * eta_v) / (quarter * dt))
        else:
            r = (quarter * dt) / (quarter * eta_v)
            w = r / (one + r)
        return w

    @ti.func
    def _damage_state(
        self, inp, dn_pos, ds, damage_in, sigma_n, sigma_s, G_Ic, G_IIc, K_n, K_s, bk_eta
    ):
        """Opening geometry, rate-independent target and stored damage for both outputs."""
        zero = ti.cast(0.0, self.float_ti)
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        # Mode mixity B = ds^2 / (dn_pos^2 + ds^2): 0 = pure mode I, 1 = pure mode II. It is
        # formed from components scaled by their larger one, so it is exact for any nonzero
        # opening, however small. At zero opening B is undefined; B = 0 is a placeholder and
        # the trial damage below is 0 there.
        dm_scale = ti.max(dn_pos, ds)
        a_n = zero
        a_s = zero
        q2 = one
        B = zero
        delta_m = zero
        if dm_scale > zero:
            a_n = dn_pos / dm_scale
            a_s = ds / dm_scale
            q2 = a_n * a_n + a_s * a_s  # in [1, 2]
            B = a_s * a_s / q2
            delta_m = dm_scale * ti.sqrt(q2)

        delta_n0 = sigma_n / K_n
        delta_s0 = sigma_s / K_s
        # A = 1 / delta_m0^2, the quadratic onset along the current mixity.
        A = (one - B) / (delta_n0 * delta_n0) + B / (delta_s0 * delta_s0)
        delta_m0 = one / ti.sqrt(A)

        # G_c(B): 'bk' -> G_Ic (1 - B^eta) + G_IIc B^eta; 'bilinear' -> (1-B) G_Ic + B G_IIc.
        G_c = zero
        if ti.static(self.law_kind == "bk"):
            B_eta = ti.pow(B, bk_eta)
            G_c = G_Ic * (one - B_eta) + G_IIc * B_eta
        else:
            G_c = (one - B) * G_Ic + B * G_IIc

        K_eff = (one - B) * K_n + B * K_s
        # The rest is in ratios to the onset: x_r = delta_m / delta_m0 and
        # r_f = delta_mf / delta_m0 = 2 G_c A / K_eff, so no absolute tolerance is needed.
        r_f = two * G_c * (A / K_eff)
        x_r = delta_m / delta_m0

        # d_trial = rho (1 - 1/x_r) with rho = r_f / (r_f - 1) is the bilinear damage of the
        # current opening at the current mixity. Past onset with x_r >= r_f it is 1, which
        # includes every opening past onset of a mixity without softening branch (r_f <= 1).
        d_trial = zero
        rho = one
        if x_r > one:
            d_trial = one
            if x_r < r_f:
                rho = one / (one - one / r_f)
                d_trial = ti.min(rho * (one - one / x_r), one)

        # Damage is the history: an opening history read at another mixity would damage
        # points that never reached onset. One comparison selects traction and tangent.
        # see lesson L20261215-vq38
        loading = d_trial > damage_in
        d = damage_in
        if loading:
            d = d_trial

        w = one
        d_out = d
        if ti.static(self._eta_visc_host > 0.0):
            w = self._viscous_weight(inp)
            d_out = damage_in + w * (d - damage_in)
        geometry = ti.Struct(
            dm_scale=dm_scale,
            a_n=a_n,
            a_s=a_s,
            q2=q2,
            B=B,
            delta_m=delta_m,
            delta_n0=delta_n0,
            delta_s0=delta_s0,
            A=A,
            delta_m0=delta_m0,
            G_c=G_c,
            K_eff=K_eff,
            r_f=r_f,
            x_r=x_r,
            rho=rho,
        )
        return geometry, d, d_out, w

    @ti.func
    def _damage_gradient(self, g, G_Ic, G_IIc, K_n, K_s, bk_eta, radial_scale, mixity_scale):
        """Return z times the softening damage gradient in the local frame.

        The two scales are z / delta_m0 and z / dm_scale. Scaling first keeps
        the tangent dimensionless even for very small openings. For traction
        z is the vector of openings, for endpoint work it is the scalar Y.
        """
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        a_n, a_s, q2, B = g.a_n, g.a_s, g.q2, g.B
        x_r, r_f, rho = g.x_r, g.r_f, g.rho
        delta_m0 = g.delta_m0
        zero = ti.cast(0.0, self.float_ti)
        dGc_dB = G_IIc - G_Ic
        if ti.static(self.law_kind == "bk"):
            # At B = 0 the mixity gradient vanishes. Guard only that point
            # so the power law also holds for arbitrarily small positive B.
            base = ti.select(zero < B, B, one)
            dGc_dB = (G_IIc - G_Ic) * bk_eta * ti.pow(base, bk_eta - one)
        r = one - one / x_r
        # delta_m0 dd/d delta_m at fixed B.
        c_x = rho / (x_r * x_r)

        # Derivatives of the scaled B (times dm_scale) and of delta_m.
        q2_sq = q2 * q2
        dB_dn = -two * a_n * a_s * a_s / q2_sq
        dB_ds = two * a_s * a_n * a_n / q2_sq
        inv_q = one / ti.sqrt(q2)
        ddm_dn = a_n * inv_q
        ddm_ds = a_s * inv_q

        # g_m0 = (d delta_m0 / dB) / delta_m0 = -(dA/dB) / (2 A); then
        # (d r_f / dB) / r_f = dG_c/G_c - dK_eff/K_eff - 2 g_m0.
        r_s = delta_m0 / g.delta_s0
        r_n = delta_m0 / g.delta_n0
        g_m0 = -half * (r_s * r_s - r_n * r_n)
        dlnrf_dB = dGc_dB / g.G_c - (K_s - K_n) / g.K_eff - two * g_m0
        # dd/dB at fixed delta_m: through x_r (dx_r/dB = -x_r g_m0) and through rho
        # (d rho / dB = -rho dlnrf_dB / (r_f - 1)).
        c_B = -c_x * x_r * g_m0 - r * rho * dlnrf_dB / (r_f - one)

        return (
            c_x * ddm_dn * radial_scale + c_B * mixity_scale * dB_dn,
            c_x * ddm_ds * radial_scale + c_B * mixity_scale * dB_ds,
        )

    @ti.func
    def _update(self, inp, sigma_n, sigma_s, G_Ic, G_IIc, K_n, K_s, bk_eta) -> CohesiveOutput:
        """The update of ``update`` and ``update_at`` for the given parameters."""
        zero = ti.cast(0.0, self.float_ti)
        one = ti.cast(1.0, self.float_ti)

        dn = ti.cast(inp.delta_n, self.float_ti)
        ds = ti.cast(inp.delta_s, self.float_ti)
        damage_in = ti.cast(inp.damage_in, self.float_ti)
        dn_pos = ti.max(dn, zero)  # opening part (drives damage)
        dn_neg = ti.min(dn, zero)  # contact part (pure penalty, no damage)

        g, d, d_v, w = self._damage_state(
            inp, dn_pos, ds, damage_in, sigma_n, sigma_s, G_Ic, G_IIc, K_n, K_s, bk_eta
        )
        T_n = (one - d_v) * K_n * dn_pos + K_n * dn_neg
        T_s = (one - d_v) * K_s * ds

        dTn_dn = K_n * ti.select(dn > zero, one - d, one)
        dTs_ds = (one - d) * K_s
        dTn_ds = zero
        dTs_dn = zero

        # Consistent loading tangent: d_trial depends on the opening through x_r and, by the
        # mixity, through delta_m0(B) and r_f(B); it enters as the rank-1 term
        # -K delta (x) dd/d delta. Elsewhere d is constant and the secant above is exact.
        if d > damage_in and d < one:
            ddn, dds = self._damage_gradient(
                g,
                G_Ic,
                G_IIc,
                K_n,
                K_s,
                bk_eta,
                ti.Vector([dn_pos / g.delta_m0, ds / g.delta_m0]),
                ti.Vector([g.a_n, g.a_s]),
            )
            dTn_dn -= K_n * ddn[0]
            dTn_ds -= K_n * dds[0]
            dTs_dn -= K_s * ddn[1]
            dTs_ds -= K_s * dds[1]

        # Duvaut-Lions branch; it compiles away at eta_visc = 0, which leaves the
        # rate-independent update above bit for bit. see lesson L20261216-9gce
        if ti.static(self._eta_visc_host > 0.0):
            # dd_v/d delta = w dd/d delta, so the tangent is w times the rate-independent one
            # plus (1 - w) times the secant at the committed damage (penalty K_n in contact).
            sec_n = K_n * ti.select(dn > zero, one - damage_in, one)
            sec_s = (one - damage_in) * K_s
            dTn_dn = w * dTn_dn + (one - w) * sec_n
            dTn_ds = w * dTn_ds
            dTs_dn = w * dTs_dn
            dTs_ds = w * dTs_ds + (one - w) * sec_s

        out = CohesiveOutput(
            T_n=T_n,
            T_s=T_s,
            damage_out=d_v,
            delta_max_out=ti.max(ti.cast(inp.delta_max_in, self.float_ti), g.delta_m),
            dTn_dn=dTn_dn,
            dTn_ds=dTn_ds,
            dTs_dn=dTs_dn,
            dTs_ds=dTs_ds,
        )
        return out

    @ti.func
    def dissipation(self, inp: CohesiveInput, start_n, start_s) -> CohesiveDissipation:
        """Energy per unit area dissipated by the damage of the trial opening ``inp`` from the
        committed damage ``inp.damage_in``, with its derivatives with the trial opening and the
        step-start opening ``(start_n, start_s)`` (normal opening and effective shear magnitude
        at the last commit).

        Derivatives are tractions in the local normal and effective shear frame, at
        fixed committed state, dt and viscosity. The trial damage matches :meth:`update`.
        Only callers requesting dissipation pay for the work quadrature. The start opening
        is read only by the viscous branch.

        Rate-independent rule. Damage dissipates ``Y dd`` with ``Y = 1/2 (K_n <dn>+^2 + K_s ds^2) =
        1/2 K_eff delta_m^2``. At fixed mixity on the softening line ``d = rho (1 - delta_m0 /
        delta_m)``, so ``Y dd = 1/2 K_eff rho delta_m0 d delta_m``: linear in the opening. From
        the committed damage ``d_0`` the step therefore dissipates

            ``m_ri(d_0) = 1/2 K_eff rho delta_m0 (min(delta_m, delta_mf) - delta_ma)``,
            ``delta_ma = delta_m0 rho / (rho - d_0)``,

        ``delta_ma`` being the opening at which the trial damage of the current mixity reaches
        ``d_0`` (reloading resumes there) and ``delta_mf`` the final opening. It equals
        ``sqrt(Y_a Y_1) (d_1 - d_0)``, is exact for any step at fixed mixity (onset and
        saturation crossed inside the step included: ``d_0 = 0`` to full separation gives
        ``G_c(B)``), and costs about what the backward-endpoint rule ``Y_1 (d_1 - d_0)`` costs,
        which is first order in the step. Under a mixity that changes within the step every
        endpoint rule is an approximation; this one evaluates the step at the trial mixity. At a
        brittle mixity (``r_f <= 1``) the step to full damage dissipates the elastic energy at
        onset times the damage increment, ``1/2 K_eff delta_m0^2 (1 - d_0)``.

        Viscous rule. With backward-Euler weight w the damage grows by ``w h_1``, ``h_1 =
        d_ri(delta_1) - d_0``. Let ``h_0 = max(d_trial(start), d_0) - d_0`` be the lag of the
        target at the start opening and ``r = min(h_0, h_1)``. The lag ``r`` relaxes during the
        step while Y moves from ``Y_0`` (start) to ``Y_1`` (trial); the rest of the target change
        follows the envelope. Both parts scale with w, so the total increment is ``w h_1``:

            ``m = w [((1 - theta) Y_0 + theta Y_1) r + m_ri(d_0 + r)]``,
            ``theta = 1/kappa - 1/(exp(kappa) - 1)``, ``kappa = dt / eta``.

        ``theta`` is the mean time, over a unit step, of a relaxation decaying like
        ``exp(-kappa t)``: 1/2 for short steps, ``1/kappa`` for long ones.

        Order. On an open interface the endpoint traction trapezoid less the change of stored
        energy over a step is exactly ``1/2 delta_0^T K delta_1 (d_1 - d_0)``; the step's
        balance defect is that less m. It is zero at a held opening (``m = Y (d_1 - d_0)`` for
        any dt) and on a fixed-mixity step from a start on the envelope without lag (``sqrt(Y_0
        Y_1) = 1/2 delta_0^T K delta_1``). Elsewhere it does not telescope exactly. On a smooth
        path, as dt tends to zero at fixed eta, it is ``O(dt^3)`` per step and ``O(dt^2)`` in
        sum: the rule is second order in the discrete work balance of the backward-Euler
        update, where the rule before 0.20 was first order. Against the continuous
        Duvaut-Lions integral of ``Y dd`` the error stays first order, because the
        backward-Euler damage is. A step in which the opening crosses onset or failure is
        booked along the envelope, which is exact only at ``w = 1``; its defect stays first
        order.

        Other properties: ``m >= 0`` and nondecreasing along a loading ray at fixed history and
        dt; with a consistent history (``h_0 = 0``) ``m = w m_ri(d_0)``, which tends to the
        rate-independent value as eta tends to zero and is at most ``G_c(B)`` for a step from
        the undamaged state to full separation. The envelope share is integrated at the trial mixity ``B_1``
        from ``s = d_0 + r``. Its mean driving force lies between ``Y_a(B_1, s)``, the force at
        which that envelope reaches ``s``, and ``Y_1``. When the mixity changes in the step this
        mean can fall below every Y on the straight opening path. Since ``Y_0 <= Y_a(B_0, s)``,
        the shortfall below ``min(Y_0, Y_1)`` is at most ``Y_a(B_0, s) - Y_a(B_1, s)``. That is
        the change of the reloading force across the step's mixity change: zero at fixed
        mixity, and the endpoint-mixity error of the rate-independent rule scaled by w.
        Over a viscous history the sum converges, at first order, to the integral of
        ``Y dd``, i.e. traction work less the change of stored energy ``(1-d) Y`` plus the
        contact penalty; past the failure opening that integral exceeds ``G_c`` while the
        damage still lags.

        Gradient. With the start fixed: for ``h_1 > h_0``, ``w (theta h_0 grad Y_1 +
        grad m_ri(d_0 + h_0))``; otherwise ``w (theta h_1 grad Y_1 + Ybar grad h_1)``, ``Ybar``
        the weighted driving force. In softening, with ``x = delta_m / delta_m0`` and ``R =
        delta_mf / delta_m0``, ``d(d_ri) = (rho/x) d ln x - d_ri d ln R / (R-1)``, both openings
        depending on B through onset, stiffness and toughness. The start derivative is
        ``w (1 - theta) r grad Y_0``, plus ``w (Ybar - Y_a) grad h_0`` for ``h_1 > h_0``, with
        ``Y_a`` the envelope driving force at damage ``d_0 + h_0``.

        Frozen damage gives zero work and gradient. During partial unloading
        the target can still exceed the stored damage and drive relaxation.
        A lagging point dissipates even at the step-start opening. A control
        measuring progress must account for this (see :meth:`dissipation_split`).
        At onset, the tie ``d_trial == d_0``, saturation and ``h_1 == h_0`` the
        derivative uses one side as in :meth:`update`.

        Near pure mode I (``delta_s -> 0`` at ``delta_n > 0``) the B-K term gives
        ``dm/d delta_s ~ delta_s^(2 bk_eta - 1)``. The shear opening is a magnitude, so the value
        at ``delta_s = 0`` is zero for ``bk_eta > 1/2``. At or below 1/2 the
        slope has a cusp or is unbounded for unequal toughnesses, so
        :func:`require_incremental_dissipation` refuses those cases.
        """
        return self._dissipation(
            inp,
            start_n,
            start_s,
            self.sigma_n[None],
            self.sigma_s[None],
            self.G_Ic[None],
            self.G_IIc[None],
            self.K_n[None],
            self.K_s[None],
            self.bk_eta[None],
        )

    @ti.func
    def dissipation_at(self, inp: CohesiveInput, start_n, start_s, point) -> CohesiveDissipation:
        """``dissipation`` with the parameters of one point (``POINT_PARAMS`` order, as for
        ``update_at``); its trial damage is the one of ``update_at`` at the same point."""
        return self._dissipation(
            inp,
            start_n,
            start_s,
            ti.cast(point[0], self.float_ti),
            ti.cast(point[1], self.float_ti),
            ti.cast(point[2], self.float_ti),
            ti.cast(point[3], self.float_ti),
            ti.cast(point[4], self.float_ti),
            ti.cast(point[5], self.float_ti),
            ti.cast(point[6], self.float_ti),
        )

    @ti.func
    def dissipation_split(self, inp: CohesiveInput, start_n, start_s) -> CohesiveDissipationSplit:
        """Split trial work into held-opening relaxation and signed driven work.

        Evaluate the same backward-Euler step twice from the committed damage and the
        same start opening, once at the trial opening and once with the trial opening held
        at the start. Both use the same dt, viscosity and quadrature. Only
        ``total.damage_out`` is the trial state. With the start fixed, relaxation has zero
        trial gradient and the driven gradient is the total gradient. Driven work vanishes
        on a hold and can be negative on unloading. Clipping it would break the sum.
        """
        return _split_work(
            self.dissipation(inp, start_n, start_s),
            self.dissipation(_held_opening(inp, start_n, start_s), start_n, start_s),
        )

    @ti.func
    def dissipation_split_at(
        self, inp: CohesiveInput, start_n, start_s, point
    ) -> CohesiveDissipationSplit:
        """Evaluate :meth:`dissipation_split` with one regional parameter vector."""
        return _split_work(
            self.dissipation_at(inp, start_n, start_s, point),
            self.dissipation_at(_held_opening(inp, start_n, start_s), start_n, start_s, point),
        )

    @ti.func
    def _relaxation_time_weight(self, inp):
        """Mean time in [0, 1/2] of ``exp(-kappa t)`` relaxation over a unit step, ``kappa = dt/eta``."""
        ft = self.float_ti
        zero = ti.cast(ti.f64(0.0), ft)
        one = ti.cast(ti.f64(1.0), ft)
        eta_v = ti.cast(self.eta_visc[None], ft)
        eta_call = ti.cast(inp.eta, ft)
        if eta_call > zero:
            eta_v = eta_call
        quarter = ti.cast(ti.f64(0.25), ft)
        kappa = (quarter * ti.cast(inp.dt, ft)) / (quarter * eta_v)
        # 1/kappa - 1/(exp(kappa) - 1) cancels below kappa = 1, so the series is used there.
        theta = one / ti.max(kappa, one)
        if kappa < one:
            k2 = kappa * kappa
            acc = zero
            for c in ti.static(_THETA_HORNER):
                acc = acc * k2 + ti.cast(ti.f64(c), ft)
            theta = ti.cast(ti.f64(0.5), ft) + kappa * acc
        elif kappa < ti.cast(ti.f64(60.0), ft):
            theta = one / kappa - one / (ti.exp(kappa) - one)
        return theta

    @ti.func
    def _dissipation(
        self, inp, start_n, start_s, sigma_n, sigma_s, G_Ic, G_IIc, K_n, K_s, bk_eta
    ) -> CohesiveDissipation:
        """The dissipation of ``dissipation`` and ``dissipation_at`` for the given parameters."""
        zero = ti.cast(0.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)

        dn = ti.cast(inp.delta_n, self.float_ti)
        ds = ti.cast(inp.delta_s, self.float_ti)
        damage_in = ti.cast(inp.damage_in, self.float_ti)
        dn_pos = ti.max(dn, zero)

        g, d, d_v, w = self._damage_state(
            inp, dn_pos, ds, damage_in, sigma_n, sigma_s, G_Ic, G_IIc, K_n, K_s, bk_eta
        )
        dm_scale, a_n, a_s, q2 = g.dm_scale, g.a_n, g.a_s, g.q2
        delta_m, delta_m0, x_r, r_f = g.delta_m, g.delta_m0, g.x_r, g.r_f
        G_c, K_eff, A = g.G_c, g.K_eff, g.A

        # Damage from which the envelope is integrated: the committed damage, or with
        # viscosity the committed damage plus the start lag that relaxes in the step.
        s_hist = damage_in
        h0 = zero
        h1 = zero
        n0_pos = zero
        s0 = zero
        # Gradient of the start lag h0 with the start opening.
        gh0_n = zero
        gh0_s = zero
        if ti.static(self._eta_visc_host > 0.0):
            n0_pos = ti.max(ti.cast(start_n, self.float_ti), zero)
            s0 = ti.cast(start_s, self.float_ti)
            g0, d0_ri, _, _ = self._damage_state(
                inp, n0_pos, s0, damage_in, sigma_n, sigma_s, G_Ic, G_IIc, K_n, K_s, bk_eta
            )
            h0 = d0_ri - damage_in
            h1 = d - damage_in
            s_hist = damage_in + ti.min(h0, h1)
            if h0 > zero and d0_ri < one and g0.dm_scale > zero:
                gh0_n, gh0_s = self._damage_gradient(
                    g0, G_Ic, G_IIc, K_n, K_s, bk_eta, one / g0.delta_m0, one / g0.dm_scale
                )
        loading = d > s_hist

        m = zero
        # dm/dB at fixed delta_m is linear in dG_c/dB: dm_dB = dm_dGc * dG_c/dB + dm_dB_rest.
        # The two parts are kept apart so that dG_c/d delta is formed without B^(eta - 1).
        dm_dGc = zero
        dm_dB_rest = zero
        dm_ddm = zero  # at fixed B
        # -dm/d s_hist: the envelope driving force where reloading from s_hist starts.
        Y_a = zero
        if loading:
            # d ln delta_m0 / dB and d ln r_f / dB, as in the tangent of update().
            r_s = delta_m0 / g.delta_s0
            r_n = delta_m0 / g.delta_n0
            g_m0 = -half * (r_s * r_s - r_n * r_n)
            dKeff_dB = K_s - K_n
            if r_f > one:
                rho_f = one / (one - one / r_f)
                # d ln r_f / dB = dG_c/dB / G_c + lnrf_rest; each derivative below is
                # (coefficient of dG_c/dB, rest).
                lnrf_rest = -dKeff_dB / K_eff - two * g_m0
                drho_g = -rho_f / (G_c * (r_f - one))
                drho_r = -rho_f * lnrf_rest / (r_f - one)
                # m = E delta_m0 (X - x_a delta_m0): E = K_eff rho / 2, x_a = rho / (rho - s),
                # X = min(delta_m, delta_mf).
                E = half * K_eff * rho_f
                dE_g = half * K_eff * drho_g
                dE_r = half * (dKeff_dB * rho_f + K_eff * drho_r)
                x_a = rho_f / (rho_f - s_hist)
                c_xa = -s_hist / ((rho_f - s_hist) * (rho_f - s_hist))
                dxa_g = c_xa * drho_g
                dxa_r = c_xa * drho_r
                X = delta_m
                dX_g = zero
                dX_r = zero
                dX_ddm = one
                if x_r >= r_f:
                    X = r_f * delta_m0
                    dX_g = X / G_c
                    dX_r = X * (lnrf_rest + g_m0)
                    dX_ddm = zero
                gap = X - x_a * delta_m0
                m = E * delta_m0 * gap
                dm_ddm = E * delta_m0 * dX_ddm
                dm_dGc = dE_g * delta_m0 * gap + E * delta_m0 * (dX_g - dxa_g * delta_m0)
                dm_dB_rest = (dE_r + E * g_m0) * delta_m0 * gap + E * delta_m0 * (
                    dX_r - dxa_r * delta_m0 - x_a * delta_m0 * g_m0
                )
                Y_a = half * K_eff * (x_a * delta_m0) * (x_a * delta_m0)
            else:
                # Brittle mixity: the elastic energy at onset times the damage increment.
                W0 = half * K_eff / A
                dA_dB = one / (g.delta_s0 * g.delta_s0) - one / (g.delta_n0 * g.delta_n0)
                m = W0 * (one - s_hist)
                dm_dB_rest = half * (dKeff_dB / A - K_eff * dA_dB / (A * A)) * (one - s_hist)
                Y_a = W0

        dm_dn = zero
        dm_ds = zero
        if loading and dm_scale > zero:
            q2_sq = q2 * q2
            inv_q = one / ti.sqrt(q2)
            # True dB/d delta (the update's scaled derivatives divided by dm_scale).
            dB_dn = -two * a_n * a_s * a_s / q2_sq / dm_scale
            dB_ds = two * a_s * a_n * a_n / q2_sq / dm_scale
            dGc_dn = (G_IIc - G_Ic) * dB_dn
            dGc_ds = (G_IIc - G_Ic) * dB_ds
            if ti.static(self.law_kind == "bk"):
                # dG_c/dB dB/d delta with B^(eta - 1) = a_s^(2 eta - 2) q2^(1 - eta) folded into
                # the a_s factor of dB/d delta: finite at a_s = 0 for eta >= 1/2, and at
                # eta = 1/2 the s -> 0+ limit (pow(0, 0) = 1). Below 1/2 the shear slope at
                # pure mode I is unbounded, and at 1/2 the limit is a cusp in the shear
                # direction (require_incremental_dissipation refuses both for G_Ic != G_IIc).
                c_bk = (G_IIc - G_Ic) * bk_eta * two * ti.pow(q2, one - bk_eta) / q2_sq / dm_scale
                dGc_dn = -c_bk * a_n * ti.pow(a_s, two * bk_eta)
                dGc_ds = c_bk * a_n * a_n * ti.pow(a_s, two * bk_eta - one)
                # With equal toughnesses G_c does not depend on B: the derivative is exactly
                # zero. Below 1/2 the power above is infinite at zero shear and 0 * inf is NaN,
                # so the zero is set, not computed.
                same = G_IIc == G_Ic
                dGc_dn = ti.select(same, zero, dGc_dn)
                dGc_ds = ti.select(same, zero, dGc_ds)
            dm_dn = dm_ddm * a_n * inv_q + dm_dB_rest * dB_dn + dm_dGc * dGc_dn
            dm_ds = dm_ddm * a_s * inv_q + dm_dB_rest * dB_ds + dm_dGc * dGc_ds

        dm_dstart_n = zero
        dm_dstart_s = zero
        if ti.static(self._eta_visc_host > 0.0):
            # Roundoff in the reloading gap can clamp the integral to zero.
            # Its slopes on that branch are zero too.
            if m <= zero:
                m = zero
                dm_dn = zero
                dm_ds = zero
                Y_a = zero
            theta = self._relaxation_time_weight(inp)
            Y0 = half * (K_n * n0_pos * n0_pos + K_s * s0 * s0)
            Y1 = half * (K_n * dn_pos * dn_pos + K_s * ds * ds)
            Y_bar = (one - theta) * Y0 + theta * Y1
            r = ti.min(h0, h1)
            # Start derivative of the relaxation share's driving force.
            dm_dstart_n = (one - theta) * r * K_n * n0_pos
            dm_dstart_s = (one - theta) * r * K_s * s0
            if h1 > h0:
                # The lag h0 relaxes and the envelope takes the rest: r = h0.
                dm_dn += theta * r * K_n * dn_pos
                dm_ds += theta * r * K_s * ds
                dm_dstart_n += (Y_bar - Y_a) * gh0_n
                dm_dstart_s += (Y_bar - Y_a) * gh0_s
            else:
                # The target fell to or below the start lag: r = h1 relaxes, no envelope.
                m = zero
                dm_dn = theta * r * K_n * dn_pos
                dm_ds = theta * r * K_s * ds
                if h1 > zero and d < one and dm_scale > zero:
                    h_dn, h_ds = self._damage_gradient(
                        g,
                        G_Ic,
                        G_IIc,
                        K_n,
                        K_s,
                        bk_eta,
                        Y_bar / delta_m0,
                        Y_bar / dm_scale,
                    )
                    dm_dn += h_dn
                    dm_ds += h_ds
            m = w * (Y_bar * r + m)
            dm_dn = w * dm_dn
            dm_ds = w * dm_ds
            dm_dstart_n = w * dm_dstart_n
            dm_dstart_s = w * dm_dstart_s

        return CohesiveDissipation(
            m=m,
            dm_dn=dm_dn,
            dm_ds=dm_ds,
            damage_out=d_v,
            dm_dstart_n=dm_dstart_n,
            dm_dstart_s=dm_dstart_s,
        )
