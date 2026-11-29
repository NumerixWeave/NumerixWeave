"""Bilinear / Benzeggagh-Kenane mixed-mode cohesive traction-separation law.

``CohesiveLaw.update`` is stateless: the caller owns ``delta_max``/``damage``
and threads them through ``CohesiveInput``/``CohesiveOutput``. Normal opening is
Macaulay (compression is an undamaged penalty), shear is the effective norm
``sqrt(ds1^2 + ds2^2)``, and the returned tangent is the local 2x2 ``dT/d delta``.
"""

import taichi as ti

# ``ti.pyfunc`` so the same blend serves ``CohesiveLaw.update`` and CompositeCohesive.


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
        delta_max_in: Max mixed-mode opening history (irreversible).
        damage_in: Incoming damage; only read by the viscous branch.
        dt, eta: Used only by the reserved viscous regularization.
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


@ti.data_oriented
class CohesiveLaw:
    """Bilinear / B-K mixed-mode cohesive law; parameters are 0-d fields.

    ``law_kind`` (``"bilinear"`` linear energy blend, ``"bk"`` B-K blend) is resolved
    with ``ti.static``. ``eta_visc > 0`` compiles in Duvaut-Lions regularization.
    """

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
    def update(self, inp: CohesiveInput) -> CohesiveOutput:
        """Traction-separation update returning tractions, history and 2x2 tangent."""
        # f32-representable division guard (1e-300 underflows to 0 on GPU f32).
        eps = 1e-30

        K_n = self.K_n[None]
        K_s = self.K_s[None]
        sigma_n = self.sigma_n[None]
        sigma_s = self.sigma_s[None]

        dn = inp.delta_n
        ds = inp.delta_s
        dn_pos = ti.max(dn, 0.0)  # opening part (drives damage)
        dn_neg = ti.min(dn, 0.0)  # contact part (pure penalty, no damage)

        # Mode mixity B = ds^2/dm2 (equal-K proxy): 0 = pure mode I, 1 = pure mode II.
        dm2 = dn_pos * dn_pos + ds * ds
        delta_m = ti.sqrt(dm2)
        B = (ds * ds) / (dm2 + eps)

        delta_n0 = sigma_n / K_n
        delta_s0 = sigma_s / K_s

        inv_dm0_sq = quadratic_onset_inverse_square(B, delta_n0, delta_s0)
        delta_m0 = ti.sqrt(1.0 / (inv_dm0_sq + eps))

        # G_c(B): 'bk' -> G_Ic + (G_IIc-G_Ic) B^bk_eta; 'bilinear' -> (1-B) G_Ic + B G_IIc.
        G_Ic = self.G_Ic[None]
        G_IIc = self.G_IIc[None]
        G_c = 0.0
        dGc_dB = 0.0
        if ti.static(self.law_kind == "bk"):
            bk_eta = self.bk_eta[None]
            G_c = bk_fracture_energy(B, G_Ic, G_IIc, bk_eta)
            dGc_dB = bk_fracture_energy_derivative(B, G_Ic, G_IIc, bk_eta, eps)
        else:
            G_c = linear_blend_fracture_energy(B, G_Ic, G_IIc)
            dGc_dB = G_IIc - G_Ic

        K_eff = (1.0 - B) * K_n + B * K_s
        delta_mf = 2.0 * G_c / (K_eff * delta_m0 + eps)

        delta_max = ti.max(inp.delta_max_in, delta_m)
        delta_max = ti.max(delta_max, delta_m0)

        # d = delta_mf (delta_max - delta_m0) / (delta_max (delta_mf - delta_m0)), clamped to [0, 1].
        d = 0.0
        if delta_max >= delta_mf:
            d = 1.0
        else:
            num = delta_mf * (delta_max - delta_m0)
            den = delta_max * (delta_mf - delta_m0) + eps
            d = num / den
        d = ti.max(0.0, ti.min(d, 1.0))

        # loading = 1 when the damage front advances, 0 on unloading/reloading (secant only).
        loading = 0.0
        if (delta_m >= delta_max) and (delta_max > delta_m0) and (d < 1.0):
            loading = 1.0

        T_n = (1.0 - d) * K_n * dn_pos + K_n * dn_neg
        T_s = (1.0 - d) * K_s * ds

        dTn_dn = K_n * ti.select(dn > 0.0, 1.0 - d, 1.0)
        dTs_ds = (1.0 - d) * K_s
        dTn_ds = 0.0
        dTs_dn = 0.0

        # Consistent loading tangent: d depends on (dn_pos, ds) via delta_m, delta_m0(B) and
        # delta_mf(B); all three channels are chained into the rank-1 term -K delta (x) dd/d delta.
        if loading > 0.0:
            dmf_m_dm0 = delta_mf - delta_m0 + eps

            dd_ddm = (delta_mf * delta_m0) / (delta_m * delta_m * dmf_m_dm0)
            ratio = 1.0 - delta_m0 / delta_m
            dd_ddm0 = ratio * delta_mf / (dmf_m_dm0 * dmf_m_dm0) - delta_mf / (dmf_m_dm0 * delta_m)
            dd_ddmf = -ratio * delta_m0 / (dmf_m_dm0 * dmf_m_dm0)

            dm2_sq = dm2 * dm2 + eps
            dB_dn = -2.0 * dn_pos * ds * ds / dm2_sq
            dB_ds = 2.0 * ds * dn_pos * dn_pos / dm2_sq

            dinv_dB = 1.0 / (delta_s0 * delta_s0) - 1.0 / (delta_n0 * delta_n0)
            ddm0_dB = -0.5 * delta_m0 * delta_m0 * delta_m0 * dinv_dB
            dKeff_dB = K_s - K_n
            ddmf_dB = delta_mf * (dGc_dB / (G_c + eps) - dKeff_dB / K_eff - ddm0_dB / delta_m0)

            ddm_dn = dn_pos / (delta_m + eps)
            ddm_ds = ds / (delta_m + eps)

            dd_dn = dd_ddm * ddm_dn + (dd_ddm0 * ddm0_dB + dd_ddmf * ddmf_dB) * dB_dn
            dd_ds = dd_ddm * ddm_ds + (dd_ddm0 * ddm0_dB + dd_ddmf * ddmf_dB) * dB_ds

            dTn_dn -= K_n * dn_pos * dd_dn
            dTn_ds -= K_n * dn_pos * dd_ds
            dTs_dn -= K_s * ds * dd_dn
            dTs_ds -= K_s * ds * dd_ds

        # Duvaut-Lions branch compiles away at eta_visc = 0 (bit-for-bit rate-independent).
        if ti.static(self._eta_visc_host > 0.0):
            eta_v = self.eta_visc[None]
            if inp.eta > 0.0:
                eta_v = inp.eta
            tau = eta_v / (inp.dt + eps)
            relax = tau / (1.0 + tau)
            d_visc = (inp.damage_in + tau * d) / (1.0 + tau)
            d_visc = ti.max(0.0, ti.min(d_visc, 1.0))
            T_n = (1.0 - d_visc) * K_n * dn_pos + K_n * dn_neg
            T_s = (1.0 - d_visc) * K_s * ds
            d = d_visc
            dTn_dn = relax * dTn_dn + (1.0 - relax) * K_n
            dTn_ds = relax * dTn_ds
            dTs_dn = relax * dTs_dn
            dTs_ds = relax * dTs_ds + (1.0 - relax) * K_s

        out = CohesiveOutput(
            T_n=T_n,
            T_s=T_s,
            damage_out=d,
            delta_max_out=delta_max,
            dTn_dn=dTn_dn,
            dTn_ds=dTn_ds,
            dTs_dn=dTs_dn,
            dTs_ds=dTs_ds,
        )
        return out
