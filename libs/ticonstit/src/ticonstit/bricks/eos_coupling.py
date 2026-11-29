"""EOS / deviatoric-behaviour hydrostatic composition (``EOSCoupling`` and ``compose_*`` funcs).

For a pressure-insensitive criterion the return map owns the DEVIATORIC response and the EOS
(``StressModel.EOS.get_pressure``, consumed never constructed) owns the HYDROSTATIC one; the
intact hydrostatic part is discarded, not blended. Raw tensorial Voigt (xx, yy, zz, xy, xz, yz).
PF tensile weighting is applied on top by ``damage_coupling`` (INV-IMP-4).
"""

import taichi as ti


@ti.func
def compose_stress_voigt(stress_intact, p_eos):
    """Replace the hydrostatic part of a Voigt stress by ``-p_eos``: ``s - tr(s)/3 I - p_eos I``."""
    h = (stress_intact[0] + stress_intact[1] + stress_intact[2]) / 3.0
    out = stress_intact
    for i in ti.static(range(3)):
        out[i] = out[i] - h - p_eos
    return out


@ti.func
def eos_bulk_tangent(eos: ti.template(), mu_np1, e_np1, v, fd_eps=1e-8):
    """Return the fixed-energy bulk tangent ``(Ceos, Kt_eos)``.

    ``Kt_eos`` differentiates the tensile-positive mean Cauchy stress with respect
    to ``ln J``. Pressure is differenced in ``mu = rho/rho0 - 1`` at fixed internal
    energy. ``Ceos = Kt_eos v v^T`` uses the Voigt one-vector ``v``. The caller
    applies any PF weight. See lesson L20261111-tdtv.
    """
    dmu = fd_eps
    p_plus = eos.get_pressure(mu_np1 + dmu, e_np1)
    p_minus = eos.get_pressure(mu_np1 - dmu, e_np1)
    dp_dmu = 0.5 * (p_plus - p_minus) / dmu
    # Both sigma_hyd = -p and dmu/dlnJ = -(1 + mu) contribute a minus sign.
    Kt_eos = (1.0 + mu_np1) * dp_dmu
    Ceos = Kt_eos * v.outer_product(v)
    return Ceos, Kt_eos


@ti.func
def compose_tangent_voigt(Cep_intact, K_el, v, Ceos):
    """Swap the intact bulk block for the EOS one: ``Cep - K_el v v^T + Ceos``.

    Valid for any pressure-insensitive behaviour, whose local return leaves the bulk block unmodified.
    """
    return Cep_intact - K_el * v.outer_product(v) + Ceos


@ti.data_oriented
class EOSCoupling:
    """Runtime EOS / deviatoric composition adapter around an already-built EOS object.

    ``has_eos`` is a Python bool resolved by ``ti.static``; when False every method is an exact
    identity on the intact stress/tangent.
    """

    def __init__(self, eos=None, has_eos=False):
        self.eos = eos
        self.has_eos = bool(has_eos)

    @classmethod
    def from_constitutive(cls, constit):
        """Adapter from a constitutive model's ``StressModel.EOS`` (no-op when absent)."""
        stress_model = getattr(constit, "StressModel", None)
        eos = getattr(stress_model, "EOS", None) if stress_model is not None else None
        has_eos = bool(getattr(constit, "has_eos", eos is not None))
        return cls(eos=eos, has_eos=has_eos and eos is not None)

    @ti.func
    def compose_stress(self, stress_intact, mu_np1, int_energy_np1):
        """EOS-composed stress, or ``stress_intact`` unchanged without EOS."""
        out = stress_intact
        if ti.static(self.has_eos):
            p_eos = self.eos.get_pressure(mu_np1, int_energy_np1)
            out = compose_stress_voigt(stress_intact, p_eos)
        return out

    @ti.func
    def compose_tangent(self, Cep_intact, K_el, v, mu_np1, e_np1, fd_eps=1e-8):
        """Compose the tangent at fixed EOS energy. With no EOS, return ``Cep_intact``."""
        out = Cep_intact
        if ti.static(self.has_eos):
            Ceos, _Kt_eos = eos_bulk_tangent(self.eos, mu_np1, e_np1, v, fd_eps)
            out = compose_tangent_voigt(Cep_intact, K_el, v, Ceos)
        return out
