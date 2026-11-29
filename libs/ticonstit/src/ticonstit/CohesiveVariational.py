"""Equal-toughness frictionless variational interface (V1), independent of Chen-2021."""

import itertools
import math
from dataclasses import dataclass

import numpy as np
import taichi as ti


@dataclass(frozen=True)
class VariationalInterfaceParams:
    t0n: float
    t0t: float
    Gc: float
    eta: float
    K_n: float
    K_t: float
    s0n: float
    s0t: float


def resolve_variational_interface_params(raw) -> VariationalInterfaceParams:
    """Resolve and validate the explicit equal-Gc V1 parameter card."""

    def required(*names):
        for name in names:
            if name in raw and raw[name] is not None:
                return float(raw[name])
        joined = " or ".join(names)
        raise ValueError(f"V1 requires an explicit {joined} parameter")

    t0n = required("t0n", "ft")
    t0t = required("t0t", "sigma_s")
    GIc = required("GIc", "Gc")
    GIIc = required("GIIc", "G_IIc")
    eta = required("eta", "eta_shape")
    values = (t0n, t0t, GIc, GIIc, eta)
    if not np.all(np.isfinite(values)):
        raise ValueError("V1 interface parameters must be finite")
    if min(t0n, t0t, GIc, GIIc) <= 0.0 or not (0.0 < eta < 1.0):
        raise ValueError("V1 strengths/toughness must be positive and eta in (0,1)")
    if not np.isclose(GIc, GIIc, rtol=0.0, atol=0.0):
        raise ValueError("V1 variational interface requires explicit GIc == GIIc")
    if float(raw.get("mu_interface", raw.get("mu", 0.0))) != 0.0:
        raise ValueError("V1 is frictionless and requires mu_interface=0")
    Gc = GIc
    K_n = t0n**2 / (2.0 * (1.0 - eta) * Gc)
    K_t = t0t**2 / (2.0 * (1.0 - eta) * Gc)
    return VariationalInterfaceParams(
        t0n=t0n,
        t0t=t0t,
        Gc=Gc,
        eta=eta,
        K_n=K_n,
        K_t=K_t,
        s0n=t0n / K_n,
        s0t=t0t / K_t,
    )


@dataclass(frozen=True)
class VariationalInterfaceState:
    separation: np.ndarray
    traction: np.ndarray
    tangent: np.ndarray
    z: float
    zhat: float
    q: float
    recoverable_energy: float
    incremental_dissipation: float
    total_energy: float
    z_gradient: float
    z_hessian: float
    branch_signature: str
    derivative_kind: str = "classical"
    contact_side: str = "opening"
    envelope_side: str = "accepted_lower_bound"
    generalized_tangents: tuple[np.ndarray, ...] = ()


def _analytic_z(q: float, z_n: float, eta: float) -> tuple[float, float, str]:
    zhat = 0.0 if q <= 1.0 else min(1.0, (q - 1.0) / (eta * q))
    z = max(z_n, zhat)
    if z >= 1.0:
        return 1.0, zhat, "saturated"
    if z_n >= zhat:
        return z_n, zhat, "accepted_lower_bound"
    return z, zhat, "evolving"


def evaluate_variational_interface(
    separation,
    z_n: float,
    params: VariationalInterfaceParams,
) -> VariationalInterfaceState:
    """Minimize damage; at sn=0 the tangent selects the opening side.

    C1 potential, no classical Hessian at a contact tie; see lesson L354
    """
    s = np.asarray(separation, dtype=np.float64)
    if s.shape != (3,) or not np.all(np.isfinite(s)):
        raise ValueError("separation must be a finite (sn, st1, st2) vector")
    z_n = float(z_n)
    if not np.isfinite(z_n) or not (0.0 <= z_n <= 1.0):
        raise ValueError("accepted interface damage must lie in [0,1]")
    sn, st1, st2 = (float(v) for v in s)
    sn_p = max(sn, 0.0)
    sn_m = min(sn, 0.0)
    q = float(np.sqrt((sn_p / params.s0n) ** 2 + (st1**2 + st2**2) / params.s0t**2))
    z, zhat, branch = _analytic_z(q, z_n, params.eta)
    A = params.K_n * sn_p**2 + params.K_t * (st1**2 + st2**2)
    recoverable = 0.5 * params.K_n * sn_m**2 + 0.5 * (1.0 - z) * A
    denom = (1.0 - params.eta * z) * (1.0 - params.eta * z_n)
    dissipation = params.Gc * (1.0 - params.eta) * (z - z_n) / denom
    Dp = params.Gc * (1.0 - params.eta) / (1.0 - params.eta * z) ** 2
    Dpp = 2.0 * params.eta * params.Gc * (1.0 - params.eta) / (1.0 - params.eta * z) ** 3
    traction = np.array(
        (
            params.K_n * sn_m + (1.0 - z) * params.K_n * sn_p,
            (1.0 - z) * params.K_t * st1,
            (1.0 - z) * params.K_t * st2,
        ),
        dtype=np.float64,
    )
    tangent = np.diag(
        (
            params.K_n if sn < 0.0 else (1.0 - z) * params.K_n,
            (1.0 - z) * params.K_t,
            (1.0 - z) * params.K_t,
        )
    )
    if branch == "evolving" and q > 1.0:
        dq = np.array(
            (
                sn_p / (q * params.s0n**2) if sn > 0.0 else 0.0,
                st1 / (q * params.s0t**2),
                st2 / (q * params.s0t**2),
            )
        )
        dz = dq / (params.eta * q**2)
        elastic_drive = np.array((params.K_n * sn_p, params.K_t * st1, params.K_t * st2))
        tangent -= np.outer(elastic_drive, dz)
    contact_tie = z > 0.0 and abs(sn) / params.s0n <= 1.0e-10
    lower_q = 1.0 / (1.0 - params.eta * z_n)
    envelope_margin = abs(q - lower_q)
    if q > 1.0:
        unconstrained_damage = (q - 1.0) / (params.eta * q)
        envelope_margin = min(
            envelope_margin, abs(unconstrained_damage - z_n), abs(unconstrained_damage - 1.0)
        )
    envelope_tie = z_n < 1.0 and envelope_margin <= 1.0e-10
    side = "compression" if sn < 0.0 else "opening"
    signature = (
        f"{branch}:{'compression' if sn < 0.0 else 'opening' if sn > 0.0 else 'contact_tie'}"
    )
    if contact_tie:
        signature += f":generalized_contact_{side}"
    if envelope_tie:
        signature += f":generalized_envelope_{branch}"
    generalized_tangents = []
    if contact_tie or envelope_tie:
        fixed = np.diag(
            (
                params.K_n if sn < 0.0 else (1 - z) * params.K_n,
                (1 - z) * params.K_t,
                (1 - z) * params.K_t,
            )
        )
        choices = [tangent]
        if envelope_tie:
            dq = np.array(
                (sn_p / (q * params.s0n**2), st1 / (q * params.s0t**2), st2 / (q * params.s0t**2))
            )
            drive = np.array((params.K_n * sn_p, params.K_t * st1, params.K_t * st2))
            choices = [fixed, fixed - np.outer(drive, dq) / (params.eta * q * q)]
        for choice in choices:
            generalized_tangents.append(choice.copy())
            if contact_tie:
                alternate = choice.copy()
                alternate[0, :] = alternate[:, 0] = 0.0
                alternate[0, 0] = (1 - z) * params.K_n if sn < 0.0 else params.K_n
                generalized_tangents.append(alternate)
    derivative_kind = "classical"
    if contact_tie:
        derivative_kind = "generalized_contact"
    if envelope_tie:
        derivative_kind = "generalized_contact_envelope" if contact_tie else "generalized_envelope"
    return VariationalInterfaceState(
        separation=s.copy(),
        traction=traction,
        tangent=tangent,
        z=z,
        zhat=zhat,
        q=q,
        recoverable_energy=float(recoverable),
        incremental_dissipation=float(dissipation),
        total_energy=float(recoverable + dissipation),
        z_gradient=float(-0.5 * A + Dp),
        z_hessian=float(Dpp),
        branch_signature=signature,
        derivative_kind=derivative_kind,
        contact_side=side,
        envelope_side=branch,
        generalized_tangents=tuple(generalized_tangents),
    )


def interface_energy_remainder(base, increment, z_n, params):
    """Exact V1 energy increment minus base traction work.

    see lesson L353
    """
    s = np.asarray(base.separation, dtype=np.float64)
    ds = np.asarray(increment, dtype=np.float64)
    if ds.shape != (3,) or not np.all(np.isfinite(ds)):
        raise ValueError("interface increment must be a finite three-vector")
    sn, dn = float(s[0]), float(ds[0])
    end = sn + dn
    positive_increment = dn if sn >= 0 and end >= 0 else -sn if sn > 0 else max(end, 0.0)
    scales = np.array((params.s0n, params.s0t, params.s0t))
    x = np.array((max(sn, 0.0), s[1], s[2])) / scales
    dx = np.array((positive_increment, ds[1], ds[2])) / scales
    q0 = float(np.linalg.norm(x))
    q1 = float(np.linalg.norm(x + dx))
    dot = float(x @ dx)
    dx2 = float(dx @ dx)
    dq = (2.0 * dot + dx2) / (q0 + q1) if q0 + q1 else 0.0
    a = params.Gc * (1.0 - params.eta)
    lower = 1.0 / (1.0 - params.eta * z_n)
    upper = 1.0 / (1.0 - params.eta)
    slopes = (2.0 * a * (1.0 - z_n), -2.0 * a * (1.0 - params.eta) / params.eta, 0.0)
    radial_derivative = 2.0 * a * (1.0 - base.z) * q0
    cuts = [0.0, dq]
    cuts.extend(t - q0 for t in (lower, upper) if min(0.0, dq) < t - q0 < max(0.0, dq))
    cuts.sort(reverse=dq < 0.0)
    derivative_change = 0.0
    terms = []
    for left, right in itertools.pairwise(cuts):
        length = right - left
        midpoint = 0.5 * (left + right)
        slope = (
            slopes[0]
            if midpoint < lower - q0
            else slopes[1]
            if midpoint < upper - q0
            else slopes[2]
        )
        terms.append(derivative_change * length + 0.5 * slope * length * length)
        derivative_change += slope * length
    if q0:
        terms.append(radial_derivative * (dx2 - dq * dq) / (2.0 * q0))
        terms.append(
            radial_derivative
            * x[0]
            / q0
            / params.s0n
            * (positive_increment - (dn if sn > 0 else 0.0))
        )
    if sn < 0.0:
        contact = 0.5 * dn * dn if end < 0.0 else -sn * (0.5 * sn + dn)
    else:
        contact = 0.5 * min(end, 0.0) ** 2
    terms.append(params.K_n * contact)
    return math.fsum(terms)


@ti.dataclass
class VariationalInterfaceInput:
    s_n: ti.f64
    s_t1: ti.f64
    s_t2: ti.f64
    z_n: ti.f64


@ti.dataclass
class VariationalInterfaceOutput:
    t_n: ti.f64
    t_t1: ti.f64
    t_t2: ti.f64
    dtn_dsn: ti.f64
    dtn_dst1: ti.f64
    dtn_dst2: ti.f64
    dtt1_dsn: ti.f64
    dtt1_dst1: ti.f64
    dtt1_dst2: ti.f64
    dtt2_dsn: ti.f64
    dtt2_dst1: ti.f64
    dtt2_dst2: ti.f64
    z: ti.f64
    zhat: ti.f64
    q: ti.f64
    recoverable: ti.f64
    dissipation: ti.f64
    total: ti.f64


@ti.data_oriented
class VariationalInterfaceLaw:
    """Elementary Taichi twin of :func:`evaluate_variational_interface`."""

    def __init__(self, params: VariationalInterfaceParams, *, ti_type=ti.f64) -> None:
        if ti_type != ti.f64:
            raise ValueError("the elementary V1 device callback is f64-only until T22")
        self.float_ti = ti_type
        self.K_n = float(params.K_n)
        self.K_t = float(params.K_t)
        self.s0n = float(params.s0n)
        self.s0t = float(params.s0t)
        self.Gc = float(params.Gc)
        self.eta = float(params.eta)

    @ti.func
    def energy_remainder(self, separation, increment, z_n):
        """Device twin of ``interface_energy_remainder`` in the interface frame."""
        sn, dn = separation[0], increment[0]
        end = sn + dn
        positive_increment = ti.max(end, 0.0)
        if sn >= 0.0 and end >= 0.0:
            positive_increment = dn
        elif sn > 0.0:
            positive_increment = -sn
        scales = ti.Vector([self.s0n, self.s0t, self.s0t], dt=ti.f64)
        x = ti.Vector([ti.max(sn, 0.0), separation[1], separation[2]]) / scales
        dx = ti.Vector([positive_increment, increment[1], increment[2]]) / scales
        q0, q1 = x.norm(), (x + dx).norm()
        dq = 0.0
        if q0 + q1 > 0.0:
            dq = (2.0 * x.dot(dx) + dx.dot(dx)) / (q0 + q1)
        lower = 1.0 / (1.0 - self.eta * z_n)
        upper = 1.0 / (1.0 - self.eta)
        lo, hi = ti.min(0.0, dq), ti.max(0.0, dq)
        cuts = ti.Vector(
            [0.0, dq, ti.min(hi, ti.max(lo, lower - q0)), ti.min(hi, ti.max(lo, upper - q0))],
            dt=ti.f64,
        )
        for i in ti.static(range(3)):
            for j in ti.static(range(3 - i)):
                if (dq >= 0.0 and cuts[j] > cuts[j + 1]) or (dq < 0.0 and cuts[j] < cuts[j + 1]):
                    swap = cuts[j]
                    cuts[j] = cuts[j + 1]
                    cuts[j + 1] = swap
        a = self.Gc * (1.0 - self.eta)
        derivative_change, remainder = 0.0, 0.0
        for i in ti.static(range(3)):
            length = cuts[i + 1] - cuts[i]
            midpoint = 0.5 * (cuts[i + 1] + cuts[i])
            slope = 0.0
            if midpoint < lower - q0:
                slope = 2.0 * a * (1.0 - z_n)
            elif midpoint < upper - q0:
                slope = -2.0 * a * (1.0 - self.eta) / self.eta
            remainder += derivative_change * length + 0.5 * slope * length * length
            derivative_change += slope * length
        if q0 > 0.0:
            zhat = 0.0
            if q0 > 1.0:
                zhat = ti.min(1.0, (q0 - 1.0) / (self.eta * q0))
            radial = 2.0 * a * (1.0 - ti.max(z_n, zhat)) * q0
            remainder += radial * (dx.dot(dx) - dq * dq) / (2.0 * q0)
            normal_linear = 0.0
            if sn > 0.0:
                normal_linear = dn
            remainder += radial * x[0] / q0 / self.s0n * (positive_increment - normal_linear)
        contact = 0.5 * ti.min(end, 0.0) ** 2
        if sn < 0.0:
            contact = -sn * (0.5 * sn + dn)
            if end < 0.0:
                contact = 0.5 * dn * dn
        return remainder + self.K_n * contact

    @ti.func
    def update(self, inp: VariationalInterfaceInput) -> VariationalInterfaceOutput:
        snp = ti.max(inp.s_n, 0.0)
        snm = ti.min(inp.s_n, 0.0)
        q = ti.sqrt((snp / self.s0n) ** 2 + (inp.s_t1**2 + inp.s_t2**2) / self.s0t**2)
        zhat = 0.0
        if q > 1.0:
            zhat = ti.min(1.0, (q - 1.0) / (self.eta * q))
        z = ti.max(inp.z_n, zhat)
        A = self.K_n * snp**2 + self.K_t * (inp.s_t1**2 + inp.s_t2**2)
        recoverable = 0.5 * self.K_n * snm**2 + 0.5 * (1.0 - z) * A
        dissipation = (
            self.Gc
            * (1.0 - self.eta)
            * (z - inp.z_n)
            / ((1.0 - self.eta * z) * (1.0 - self.eta * inp.z_n))
        )
        traction = ti.Vector(
            [
                self.K_n * snm + (1.0 - z) * self.K_n * snp,
                (1.0 - z) * self.K_t * inp.s_t1,
                (1.0 - z) * self.K_t * inp.s_t2,
            ],
            dt=ti.f64,
        )
        tangent = ti.Matrix.zero(ti.f64, 3, 3)
        tangent[0, 0] = self.K_n if inp.s_n < 0.0 else (1.0 - z) * self.K_n
        tangent[1, 1] = (1.0 - z) * self.K_t
        tangent[2, 2] = (1.0 - z) * self.K_t
        if zhat > inp.z_n and zhat < 1.0 and q > 1.0:
            dq_n = 0.0
            if inp.s_n > 0.0:
                dq_n = snp / (q * self.s0n**2)
            dq = ti.Vector(
                [dq_n, inp.s_t1 / (q * self.s0t**2), inp.s_t2 / (q * self.s0t**2)],
                dt=ti.f64,
            )
            dz = dq / (self.eta * q**2)
            elastic_drive = ti.Vector(
                [self.K_n * snp, self.K_t * inp.s_t1, self.K_t * inp.s_t2],
                dt=ti.f64,
            )
            tangent -= elastic_drive.outer_product(dz)
        return VariationalInterfaceOutput(
            t_n=traction[0],
            t_t1=traction[1],
            t_t2=traction[2],
            dtn_dsn=tangent[0, 0],
            dtn_dst1=tangent[0, 1],
            dtn_dst2=tangent[0, 2],
            dtt1_dsn=tangent[1, 0],
            dtt1_dst1=tangent[1, 1],
            dtt1_dst2=tangent[1, 2],
            dtt2_dsn=tangent[2, 0],
            dtt2_dst1=tangent[2, 1],
            dtt2_dst2=tangent[2, 2],
            z=z,
            zhat=zhat,
            q=q,
            recoverable=recoverable,
            dissipation=dissipation,
            total=recoverable + dissipation,
        )
