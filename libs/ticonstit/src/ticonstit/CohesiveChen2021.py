"""Frictionless Chen, Gelebart, Marano and Marrow (2021) interface law (stateless).

The caller owns accepted damage ``z_n``; tractions and the 3x3 tangent are in the
interface basis ``(s_n, s_t1, s_t2)``.
"""

from dataclasses import dataclass

import numpy as np
import taichi as ti

_K_FORMULA = "t0j**2 / (2.0 * (1.0 - eta) * Gcj)"
_S0_FORMULA = "t0j / Kj"
_SC_FORMULA = "2.0 * Gcj / t0j"


@dataclass(frozen=True)
class Chen2021HostParams:
    """Resolved frictionless Chen-2021 interface parameters (host)."""

    t0n: float
    t0t: float
    GIc: float
    GIIc: float
    eta: float
    mu_interface: float
    K_n: float
    K_t: float
    s0n: float
    s0t: float
    scn: float
    sct: float
    formula_K: str = _K_FORMULA
    formula_s0: str = _S0_FORMULA
    formula_sc: str = _SC_FORMULA


def _optional_float(raw, key):
    if key not in raw or raw[key] is None:
        return None
    return float(raw[key])


def _reject_incompatible(name, given, expected):
    if not np.isclose(given, expected, rtol=1e-12, atol=0.0):
        raise ValueError(
            f"overdetermined {name}={given!r} is incompatible with "
            f"{_K_FORMULA} / {_S0_FORMULA} / {_SC_FORMULA} "
            f"(expected {expected})"
        )


def resolve_chen2021_params(raw):
    """Map strengths, works and common ``eta`` to ``K, s0, sc``; rejects friction and viscosity.

    Keys: ``t0n|ft``, ``t0t|sigma_s``, ``GIc|Gc``, ``GIIc|G_IIc``, ``eta|eta_shape``.
    """
    t0n = raw.get("t0n", raw.get("ft"))
    t0t = raw.get("t0t", raw.get("sigma_s"))
    GIc = raw.get("GIc", raw.get("Gc"))
    GIIc = raw.get("GIIc", raw.get("G_IIc"))
    eta = raw.get("eta", raw.get("eta_shape"))
    if t0n is None or t0t is None or GIc is None or GIIc is None or eta is None:
        raise ValueError(
            "Chen-2021 parameters require t0n/ft, t0t/sigma_s, GIc/Gc, "
            "GIIc/G_IIc, and eta/eta_shape"
        )
    t0n = float(t0n)
    t0t = float(t0t)
    GIc = float(GIc)
    GIIc = float(GIIc)
    eta = float(eta)
    mu = float(raw.get("mu_interface", raw.get("mu", 0.0)))
    if mu != 0.0:
        raise ValueError(f"frictionless specialization requires mu_interface=0; got {mu}")
    visc = raw.get("eta_visc", raw.get("viscosity", 0.0))
    if visc not in (0, 0.0, False, None):
        raise ValueError(f"interface viscosity must be off; got {visc!r}")
    if not (0.0 < eta < 1.0):
        raise ValueError(f"eta must lie in (0, 1); got {eta}")
    if min(t0n, t0t, GIc, GIIc) <= 0.0:
        raise ValueError("interface strengths and works must be positive")

    K_n = t0n**2 / (2.0 * (1.0 - eta) * GIc)
    K_t = t0t**2 / (2.0 * (1.0 - eta) * GIIc)
    s0n = t0n / K_n
    s0t = t0t / K_t
    scn = 2.0 * GIc / t0n
    sct = 2.0 * GIIc / t0t

    given_Kn = _optional_float(raw, "K_n")
    given_Kt = _optional_float(raw, "K_t")
    given_s0n = _optional_float(raw, "s0n")
    given_s0t = _optional_float(raw, "s0t")
    given_scn = _optional_float(raw, "scn")
    given_sct = _optional_float(raw, "sct")
    if given_Kn is not None:
        _reject_incompatible("K_n", given_Kn, K_n)
    if given_Kt is not None:
        _reject_incompatible("K_t", given_Kt, K_t)
    if given_s0n is not None:
        _reject_incompatible("s0n", given_s0n, s0n)
    if given_s0t is not None:
        _reject_incompatible("s0t", given_s0t, s0t)
    if given_scn is not None:
        _reject_incompatible("scn", given_scn, scn)
    if given_sct is not None:
        _reject_incompatible("sct", given_sct, sct)

    return Chen2021HostParams(
        t0n=t0n,
        t0t=t0t,
        GIc=GIc,
        GIIc=GIIc,
        eta=eta,
        mu_interface=0.0,
        K_n=K_n,
        K_t=K_t,
        s0n=s0n,
        s0t=s0t,
        scn=scn,
        sct=sct,
    )


@ti.dataclass
class Chen2021Input:
    """Current separation and immutable accepted interface damage."""

    s_n: ti.f64
    s_t1: ti.f64
    s_t2: ti.f64
    z_n: ti.f64


@ti.dataclass
class Chen2021Output:
    """Trial traction, candidate damage, energy and 3x3 algorithmic tangent."""

    t_n: ti.f64
    t_t1: ti.f64
    t_t2: ti.f64
    z: ti.f64
    zhat: ti.f64
    q: ti.f64
    psi: ti.f64
    dtn_dsn: ti.f64
    dtn_dst1: ti.f64
    dtn_dst2: ti.f64
    dtt1_dsn: ti.f64
    dtt1_dst1: ti.f64
    dtt1_dst2: ti.f64
    dtt2_dsn: ti.f64
    dtt2_dst1: ti.f64
    dtt2_dst2: ti.f64


@ti.data_oriented
class Chen2021Law:
    """Frictionless Chen-2021 cohesive update (device); parameters are 0-d fields."""

    def __init__(self, params=None, ti_type=ti.f64):
        self.float_ti = ti_type
        self.K_n = ti.field(self.float_ti, shape=())
        self.K_t = ti.field(self.float_ti, shape=())
        self.s0n = ti.field(self.float_ti, shape=())
        self.s0t = ti.field(self.float_ti, shape=())
        self.eta = ti.field(self.float_ti, shape=())
        self.t0n = ti.field(self.float_ti, shape=())
        self.t0t = ti.field(self.float_ti, shape=())
        self.GIc = ti.field(self.float_ti, shape=())
        self.GIIc = ti.field(self.float_ti, shape=())
        self._t = ti.Vector.field(3, self.float_ti, shape=())
        self._C = ti.Matrix.field(3, 3, self.float_ti, shape=())
        self._z = ti.field(self.float_ti, shape=())
        self._zhat = ti.field(self.float_ti, shape=())
        self._q = ti.field(self.float_ti, shape=())
        self._psi = ti.field(self.float_ti, shape=())
        self._host = None
        if params is not None:
            self.read_params(params)
            self.initialize()

    def read_params(self, params):
        """Stage host parameters. ``initialize()`` copies them onto fields."""
        if isinstance(params, Chen2021HostParams):
            self._host = params
        else:
            self._host = resolve_chen2021_params(params)

    def initialize(self):
        """Assign staged host parameters to the Taichi scalar fields."""
        if self._host is None:
            raise RuntimeError("read_params must be called before initialize")
        p = self._host
        self.K_n[None] = p.K_n
        self.K_t[None] = p.K_t
        self.s0n[None] = p.s0n
        self.s0t[None] = p.s0t
        self.eta[None] = p.eta
        self.t0n[None] = p.t0n
        self.t0t[None] = p.t0t
        self.GIc[None] = p.GIc
        self.GIIc[None] = p.GIIc

    @ti.func
    def update(self, inp: Chen2021Input) -> Chen2021Output:
        """Trial update at frozen accepted ``z_n``. Does not write history."""
        eps = 1e-30
        K_n = self.K_n[None]
        K_t = self.K_t[None]
        s0n = self.s0n[None]
        s0t = self.s0t[None]
        eta = self.eta[None]

        sn = inp.s_n
        st1 = inp.s_t1
        st2 = inp.s_t2
        z_n = inp.z_n

        sn_pos = ti.max(sn, 0.0)
        sn_neg = ti.min(sn, 0.0)
        st2n = st1 * st1 + st2 * st2
        q = ti.sqrt((sn_pos / s0n) * (sn_pos / s0n) + st2n / (s0t * s0t))

        zhat = 0.0
        if q > 1.0:
            zhat = ti.min(1.0, (q - 1.0) / (eta * q))
        z = ti.max(z_n, zhat)

        t_n = K_n * sn_neg + (1.0 - z) * K_n * sn_pos
        t_t1 = (1.0 - z) * K_t * st1
        t_t2 = (1.0 - z) * K_t * st2

        C00 = ti.select(sn > 0.0, (1.0 - z) * K_n, K_n)
        C11 = (1.0 - z) * K_t
        C22 = (1.0 - z) * K_t
        C01 = 0.0
        C02 = 0.0
        C10 = 0.0
        C12 = 0.0
        C20 = 0.0
        C21 = 0.0

        if q > 1.0:
            if zhat < 1.0:
                if zhat >= z_n:
                    inv_eta_q2 = 1.0 / (eta * q * q)
                    dq0 = 0.0
                    if sn > 0.0:
                        dq0 = sn_pos / (q * s0n * s0n + eps)
                    dq1 = st1 / (q * s0t * s0t + eps)
                    dq2 = st2 / (q * s0t * s0t + eps)
                    dz0 = inv_eta_q2 * dq0
                    dz1 = inv_eta_q2 * dq1
                    dz2 = inv_eta_q2 * dq2
                    vn = K_n * sn_pos
                    vt1 = K_t * st1
                    vt2 = K_t * st2
                    C00 -= vn * dz0
                    C01 -= vn * dz1
                    C02 -= vn * dz2
                    C10 -= vt1 * dz0
                    C11 -= vt1 * dz1
                    C12 -= vt1 * dz2
                    C20 -= vt2 * dz0
                    C21 -= vt2 * dz1
                    C22 -= vt2 * dz2

        psi = (
            0.5 * K_n * sn_neg * sn_neg
            + 0.5 * (1.0 - z) * K_n * sn_pos * sn_pos
            + 0.5 * (1.0 - z) * K_t * st2n
        )
        return Chen2021Output(
            t_n=t_n,
            t_t1=t_t1,
            t_t2=t_t2,
            z=z,
            zhat=zhat,
            q=q,
            psi=psi,
            dtn_dsn=C00,
            dtn_dst1=C01,
            dtn_dst2=C02,
            dtt1_dsn=C10,
            dtt1_dst1=C11,
            dtt1_dst2=C12,
            dtt2_dsn=C20,
            dtt2_dst1=C21,
            dtt2_dst2=C22,
        )

    @ti.kernel
    def _eval_kernel(
        self,
        s_n: ti.f64,
        s_t1: ti.f64,
        s_t2: ti.f64,
        z_n: ti.f64,
    ):
        inp = Chen2021Input(s_n=s_n, s_t1=s_t1, s_t2=s_t2, z_n=z_n)
        out = self.update(inp)
        self._t[None] = ti.Vector([out.t_n, out.t_t1, out.t_t2])
        self._C[None] = ti.Matrix(
            [
                [out.dtn_dsn, out.dtn_dst1, out.dtn_dst2],
                [out.dtt1_dsn, out.dtt1_dst1, out.dtt1_dst2],
                [out.dtt2_dsn, out.dtt2_dst1, out.dtt2_dst2],
            ]
        )
        self._z[None] = out.z
        self._zhat[None] = out.zhat
        self._q[None] = out.q
        self._psi[None] = out.psi

    def eval(self, s_n, s_t1, s_t2, z_n):
        """Host wrapper around ``update``. Does not mutate accepted ``z_n``."""
        self._eval_kernel(float(s_n), float(s_t1), float(s_t2), float(z_n))
        return {
            "t": self._t[None].to_numpy().copy(),
            "tangent": self._C[None].to_numpy().copy(),
            "z": float(self._z[None]),
            "zhat": float(self._zhat[None]),
            "q": float(self._q[None]),
            "psi": float(self._psi[None]),
        }
