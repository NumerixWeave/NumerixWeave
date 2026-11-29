r"""Configurable phase-field driving force ``H = max(H_old, e psi_e + p f W_p)`` (Zhang 2023 §3.2).

Each driver (``"shear"`` = ASB, ``"spall"``) carries a ``drive`` block: ``elastic`` selects the
elastic energy ``psi_e`` (deviatoric ``s':s'/(4 mu)`` of the effective stress for shear; tensile
volumetric for spall), ``plastic`` the accumulated plastic work ``W_p`` (deviatoric
``int s_eff : d eps_p`` for shear, tensile volumetric ``int <sigma_m,eff>+ d eps_p,v`` for spall),
and ``plastic_work`` the fraction ``f`` fed to the drive: ``stored`` = ``1 - chi`` with ``chi`` the
material's Taylor-Quinney factor (0 without one), ``full`` = 1. ``eos_energy`` (spall with an EOS)
picks the closed-form tensile cold branch or Zhang's eq. 19 path integral of the full EOS
pressure (``full``, the default when the material also has plasticity). ``H`` enters the
driver's existing normalization (``UniPF_Frac.phase_coeffs``) unchanged.

``resolve_pf_drive_spec`` is pure Python (config validation); ``PFDrive`` holds the resolved
flags as Python constants for ``ti.static`` plus the energy/work helpers the FE assembly calls.
``W_p`` is per unit REFERENCE volume (Kirchhoff work, ``J sigma_eq,eff d eps_p``); ``psi_e`` keeps
the existing ``J = 1`` convention of the elastic adapters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import taichi as ti

from ..EOS.EOS_functions import cold_tensile_energy

DRIVERS = ("shear", "spall")
_DRIVE_KEYS = frozenset({"elastic", "plastic", "plastic_work", "eos_energy"})
# (elastic, plastic) defaults for a material with plasticity.
_PLASTIC_DEFAULTS = {"shear": (False, True), "spall": (True, False)}


@dataclass(frozen=True)
class PFDriveSpec:
    """Resolved drive flags of one driver; ``eos_energy`` is ``None`` without an EOS (and for shear)."""

    driver: str
    elastic: bool
    plastic: bool
    plastic_work: str = "stored"
    eos_energy: str | None = None


def resolve_pf_drive_spec(
    driver: str,
    raw: dict[str, Any] | None,
    *,
    has_plasticity: bool,
    pressure_dependent_plasticity: bool,
    has_eos: bool,
) -> PFDriveSpec:
    """Apply the defaults and validation rules to one driver's raw ``drive`` block.

    Defaults: shear ``elastic=False, plastic=True``, spall ``elastic=True, plastic=False``.
    Without plasticity both drivers are elastic-only (explicit ``plastic: true`` or
    ``elastic: false`` is an error). The spall plastic term needs pressure-dependent plasticity
    (isochoric flow does no volumetric work), so it is forced off otherwise and an explicit
    ``true`` is an error. ``eos_energy`` is spall-only and needs an EOS; it defaults to
    ``full`` (the eq. 19 path integral of the full EOS pressure) when the material has
    plasticity, else to ``cold``.
    ``cold`` reads the thermal dilatation of plastic heating as tension (see lesson
    L20261107-tkzt); an explicit value always wins. ``full`` needs a mechanics route that
    accumulates the path integral (the consumer checks the route).

    Raises:
        ValueError: unknown driver/key/value, or a rule above violated.
    """
    if driver not in DRIVERS:
        raise ValueError(f"PF drive driver must be one of {DRIVERS}, got {driver!r}")
    raw = dict(raw or {})
    unknown = sorted(set(raw) - _DRIVE_KEYS)
    if unknown:
        raise ValueError(f"{driver} drive: unknown key(s) {unknown}; allowed {sorted(_DRIVE_KEYS)}")
    elastic = raw.get("elastic")
    plastic = raw.get("plastic")
    for name, value in (("elastic", elastic), ("plastic", plastic)):
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{driver} drive: {name} must be a bool, got {value!r}")
    plastic_work = raw.get("plastic_work") or "stored"
    if plastic_work not in ("stored", "full"):
        raise ValueError(
            f"{driver} drive: plastic_work must be 'stored' or 'full', got {plastic_work!r}"
        )
    eos_energy = raw.get("eos_energy")
    if eos_energy is not None:
        if driver != "spall":
            raise ValueError("shear drive: eos_energy applies to the spall driver only")
        if not has_eos:
            raise ValueError("spall drive: eos_energy requires an EOS block on the material")
        if eos_energy not in ("cold", "full"):
            raise ValueError(
                f"spall drive: eos_energy must be 'cold' or 'full', got {eos_energy!r}"
            )
    elif driver == "spall" and has_eos:
        # Plastic heating makes J > 1 at p >= 0, which the cold branch reads as tension
        # (see lesson L20261107-tkzt); without plasticity there is no heating to misread.
        eos_energy = "full" if has_plasticity else "cold"

    if not has_plasticity:
        if plastic is True:
            raise ValueError(
                f"{driver} drive: plastic: true needs a plasticity model; the material has none"
            )
        if elastic is False:
            raise ValueError(
                f"{driver} drive: elastic: false without a plasticity model leaves no drive term"
            )
        elastic, plastic = True, False
    else:
        elastic_default, plastic_default = _PLASTIC_DEFAULTS[driver]
        if driver == "spall" and not pressure_dependent_plasticity:
            if plastic is True:
                raise ValueError(
                    "spall drive: plastic: true needs pressure-dependent plasticity (e.g. GTN); "
                    "the material's plastic flow is isochoric and does no volumetric work"
                )
            plastic = False
        elastic = elastic_default if elastic is None else elastic
        plastic = plastic_default if plastic is None else plastic
    if not (elastic or plastic):
        raise ValueError(f"{driver} drive: elastic and plastic are both false; the drive is zero")
    return PFDriveSpec(driver, elastic, plastic, plastic_work, eos_energy)


@ti.data_oriented
class PFDrive:
    """Resolved drive of one driver: Python flags for ``ti.static`` plus the energy/work helpers.

    ``taylor_quinney`` is the material's ``chi``; ``K_vol`` is the volumetric modulus of the
    spall calibration (``l_ch``), used by the ``cold`` EOS energy; ``eos`` is the material's
    ``EOS_functions`` (``full`` path integral).
    """

    def __init__(self, spec: PFDriveSpec, *, taylor_quinney=0.0, K_vol=None, eos=None):
        self.spec = spec
        self.driver = spec.driver
        self.elastic = bool(spec.elastic)
        self.plastic = bool(spec.plastic)
        self.plastic_work = spec.plastic_work
        self.eos_energy = spec.eos_energy
        self.taylor_quinney = float(taylor_quinney)
        if not 0.0 <= self.taylor_quinney <= 1.0:
            raise ValueError(f"taylor_quinney must lie in [0, 1], got {taylor_quinney!r}")
        self.work_fraction = 1.0 - self.taylor_quinney if spec.plastic_work == "stored" else 1.0
        if spec.eos_energy is not None and eos is None:
            raise ValueError(f"eos_energy={spec.eos_energy!r} needs the material's EOS object")
        if spec.eos_energy == "cold" and K_vol is None:
            raise ValueError("eos_energy='cold' needs the calibration volumetric modulus K_vol")
        self.K_vol = None if K_vol is None else float(K_vol)
        self.eos = eos

    @ti.func
    def combine(self, psi_e, W_p):
        """``e psi_e + p f W_p``; the switched-off terms fold away at JIT."""
        H = 0.0 * psi_e
        if ti.static(self.elastic):
            H += psi_e
        if ti.static(self.plastic):
            H += self.work_fraction * W_p
        return H

    @ti.func
    def eos_cold_energy(self, lnJ):
        """Tensile cold EOS energy ``K_vol (ln J + 1/J - 1)`` with the calibration modulus."""
        return cold_tensile_energy(self.K_vol, lnJ)

    @ti.func
    def eos_full_increment(self, lnJ_n, lnJ_np1, Int_energy):
        """One step of Zhang's path integral with the full EOS pressure."""
        return self.eos.tensile_energy_increment(lnJ_n, lnJ_np1, Int_energy)


@ti.func
def plastic_work_dev_increment(dpeeq, flow_stress_eff, J):
    r"""Deviatoric plastic work ``J sigma_y,eff d eps_p`` per reference volume [J/m^3].

    For radial return ``s_eff : d eps_p = sigma_y,eff d eps_p`` with ``sigma_y,eff`` the UNDEGRADED
    flow stress at the end of the step (e.g. ``EVP_Uni.effective_flow_stress``), so damage never
    throttles its own drive (as for the elastic term) and the work does not depend on how the
    mechanics degrades the returned stress.
    """
    return J * dpeeq * flow_stress_eff


@ti.func
def plastic_work_vol_tensile_increment(sigma_m_degraded, wt, d_eps_p_vol, J):
    r"""Tensile volumetric plastic work ``J <sigma_m,eff>+ d eps_p,v`` per reference volume [J/m^3].

    ``sigma_m`` is the mean stress (tension positive, ``= -p``); in tension the mechanics degrades
    it by ``wt``, which is undone here. Zero for isochoric flow (``d eps_p,v = 0``).
    """
    return J * ti.max(sigma_m_degraded / wt, 0.0) * d_eps_p_vol


@ti.func
def gtn_plastic_work_increments(sigma_m, q, dEp, dEq):
    """GTN split of ``W_p = p dEp + q dEq`` into ``(deviatoric q dEq, tensile <sigma_m>+ dEp)``."""
    return q * dEq, ti.max(sigma_m, 0.0) * dEp
