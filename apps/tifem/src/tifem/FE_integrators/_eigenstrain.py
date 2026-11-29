"""Eigenstrains on the mechanical integrators: the per-card coupling and the temperature it reads.

The kinematic correction itself lives in ``ticonstit.eig_strain.EigenstrainCoupling``; this module
only builds it from a material card and gives the integrators the driver values at a Gauss point.
Activation is ``physics.mechanics.eigenstrains`` (an explicit list; empty means no eigenstrain,
whatever the cards say). Without it every integrator holds ``EigenstrainCoupling.none()`` and the
``ti.static`` guards compile the correction out.

Temperature seen by the mechanics (driver ``temperature``, K).

* Current value ``x``. With the thermal PDE on: the nodal ``Sim.Temperature`` interpolated to
  the Gauss point with the element shape functions, as it stands when the mechanical pass runs.
  A time-dependent temperature condition only rewrites its constraint value at the start of a
  step; ``Sim.Temperature`` takes the new value in the thermal solve. In the quasi-static
  stagger the mechanics runs before the thermal solve of the same pass, so pass 1 of a step
  sees the previous step's converged field everywhere, prescribed nodes included, and pass
  ``k`` sees the thermal solution of pass ``k - 1``. Under ``implicit_dynamic`` (one pass per
  step) the mechanics of step ``n`` sees the temperature at the end of step ``n - 1``.
  With the thermal PDE off (rate-form plastic routes, and elastic groups that run beside
  them): the adiabatic Gauss-point temperature accepted at the end of the previous step, i.e.
  the plastic-work heating up to then. An elastic element never heats, so it reads its
  initial temperature. The implicit routes read the committed ``El_Temp0``; the current-iterate ``El_Temp``
  is not used there, since it moves with the plastic multiplier inside the return map and
  reading it would couple the eigenstrain to the multiplier within the step. Explicit dynamics
  keeps no ``El_Temp0``: its return map runs once per step on the live state, so the live
  ``El_Temp`` holds the accepted value of the previous step until the same kernel overwrites
  it at that point. The plastic integrator reads it before the return map and records the value
  it read, never the heated one.
* Start value ``x0`` (rate forms only). The per-Gauss-point old-state field ``EigTemp0``: the
  temperature at which the mechanics last evaluated the eigenstrain in an accepted state,
  initialised to the card's ``stress_free_temperature``. Each residual writes the current value
  into ``EigTemp``; step acceptance copies ``EigTemp`` into ``EigTemp0`` with the other
  old-state pairs, so ``EigTemp0`` holds exactly the temperature the accepted stress was
  computed with. A rejected step, a cut-back retry or a further stagger pass commits nothing:
  the increment is always rebuilt from the committed stress and ``EigTemp0``, so the
  increments telescope to ``eps*(T last used) - eps*(T_sf)`` with no per-step loss. Because
  ``EigTemp0`` starts at the stress-free temperature, a body whose initial temperature differs
  from it receives its initial eigenstrain on the first step, through the return map.

Total forms read only ``x``. The old ``Sim.Temperature0`` is not read by any eigenstrain.

Frames. ``Q`` maps the material frame to the frame of the corrected quantity. Small-strain and
Total Lagrangian total forms, and the small-strain rate form, use the element orientation
``R_palette[orient_id[e]]`` (identity without an orientation palette). The corotational rate
form carries a per-Gauss-point material rotation ``Q_n`` (``EigRot0``) like the stress and
expresses an orthotropic increment in the frame of the rate its law receives,
``R_half R_half Q_n`` (see the plastic integrator and ``EigenstrainCoupling``).

Equation of state. On every route that applies an eigenstrain the pressure never comes from a
card's EOS block: the volumetric response is the elastic bulk modulus. So a card with an EOS block
gets the full (``total`` mode) eigenstrain, removed from the kinematics the bulk modulus acts on,
exactly as the same card without the block; the EOS carries no thermal volume change on these
routes. One read of the EOS remains: on the degraded-elastic phase-field route the spall drive with
``eos_energy: cold`` evaluates the tensile cold energy at the mechanical volume strain
(``tr(eps - eps*)`` on small strain, ``ln J - tr eps*`` on TL) with the spall calibration modulus;
it is a damage drive, not a stress. No configuration reaches that read with an eigenstrain today
(an EOS block requires a Plastic block, whose phase-field route refuses eigenstrains). The
library's ``deviatoric`` mode is for a route that really takes the pressure from the EOS; an
integrator that does (``_compose_eos`` or ``_eos_stress`` set) refuses an eigenstrain at binding
until that pairing is designed.

No ``from __future__ import annotations`` here: Taichi reads the ``ti.template()`` annotations of
the ``@ti.func`` methods at parse time.
"""

import math
from typing import Any

import taichi as ti

from ticonstit.eig_strain import (
    ISOTROPIC_ALPHA_KEY,
    PRINCIPAL_ALPHA_KEY,
    STRESS_FREE_TEMPERATURE_KEY,
    EigenstrainCoupling,
    ThermalExpansion,
)

#: Eigenstrain names ``physics.mechanics.eigenstrains`` may list, with their driver.
EIGENSTRAIN_DRIVERS = {"thermal": "temperature"}


def _card_thermal_params(card: Any) -> dict | None:
    """The card's expansion as ``ThermalExpansion.from_material_card`` reads it.

    None when the card has no nonzero coefficient. The principal triple, when set, decides (the
    schema keeps ``thermal_expansion`` at zero beside it); ``stress_free_temperature`` is passed
    when the card has one.
    """
    thermal = getattr(card, "Thermal", None)
    if thermal is None:
        return None
    principal = getattr(thermal, "thermal_expansion_principal", None)
    if principal is not None:
        coeffs = tuple(float(a) for a in principal)
        if not any(coeffs):
            return None
        params: dict[str, Any] = {PRINCIPAL_ALPHA_KEY: coeffs}
    else:
        alpha = float(getattr(thermal, "thermal_expansion", 0.0) or 0.0)
        if alpha == 0.0:
            return None
        params = {ISOTROPIC_ALPHA_KEY: alpha}
    t_sf = getattr(thermal, "stress_free_temperature", None)
    if t_sf is not None:
        params[STRESS_FREE_TEMPERATURE_KEY] = float(t_sf)
    return params


def card_has_thermal_expansion(card: Any) -> bool:
    """Whether the card's ``Thermal`` block has a nonzero expansion coefficient."""
    return _card_thermal_params(card) is not None


def card_eigenstrain_coupling(card: Any, eigenstrains: Any, ti_type: Any) -> EigenstrainCoupling:
    """Coupling for one material card under the configured ``eigenstrains`` list.

    Always the ``total`` mode, also for a card with an EOS block (the binding routes take the
    volume from the elastic bulk modulus, not from the EOS). Empty list, or a card with no
    active contribution: the pass-through coupling.
    """
    names = tuple(eigenstrains or ())
    unknown = [name for name in names if name not in EIGENSTRAIN_DRIVERS]
    if unknown:
        raise ValueError(
            f"unknown eigenstrain(s) {unknown}; tifem knows {sorted(EIGENSTRAIN_DRIVERS)}."
        )
    contributions = []
    params = _card_thermal_params(card) if "thermal" in names else None
    if params is not None:
        # The schema requires the stress-free temperature; from_material_card refuses a card
        # built outside SimConfig without one.
        contributions.append(ThermalExpansion.from_material_card(params, ti_type=ti_type))
    if not contributions:
        return EigenstrainCoupling.none(ti_type)
    return EigenstrainCoupling.from_contributions(contributions, ti_type=ti_type)


def card_eigenstrain_key(card: Any, eigenstrains: Any) -> tuple:
    """Hashable description of the card's eigenstrain (equal keys give identical couplings)."""
    params = _card_thermal_params(card) if "thermal" in tuple(eigenstrains or ()) else None
    if params is None:
        return ()
    coeffs = params.get(PRINCIPAL_ALPHA_KEY) or (params[ISOTROPIC_ALPHA_KEY],) * 3
    return (tuple(coeffs), params.get(STRESS_FREE_TEMPERATURE_KEY, math.nan))


class EigenstrainKinematicsMixin:
    """Holds the bound coupling and reads the temperature at a Gauss point.

    Call ``_eig_init`` in ``__init__`` and ``bind_eigenstrain`` before the first kernel JIT;
    every read is guarded by ``ti.static(self._eig_on)``.
    """

    def _eig_init(self) -> None:
        self._eig = EigenstrainCoupling.none(self.float_ti)
        self._eig_on = False
        self._eig_oriented = False
        self._eig_has_palette = False
        # Corotational rate form with orthotropic expansion (set by the plastic integrator).
        self._eig_rotating = False
        # Thermal PDE off: the adiabatic Gauss-point temperature drives (plastic state allocated),
        # read from El_Temp0, or from the live El_Temp at the start of an explicit step.
        self._eig_adiabatic = False
        self._eig_adiabatic_live = False

    def bind_eigenstrain(
        self,
        coupling: EigenstrainCoupling,
        *,
        rate_form: bool = False,
        adiabatic: bool = False,
        adiabatic_live: bool = False,
    ) -> None:
        """Bind the eigenstrain coupling of this integrator's material before the first JIT.

        ``rate_form``: the route forms increments, so it also reads the committed per-point
        start temperature ``EigTemp0`` and writes the temperature it used into ``EigTemp``.
        ``adiabatic`` (thermal PDE off): the current temperature is the committed adiabatic
        Gauss-point temperature ``El_Temp0`` instead of the nodal ``Temperature``; with
        ``adiabatic_live`` (explicit dynamics, no ``El_Temp0``) the live ``El_Temp``, which a
        rate form must read before its return map overwrites it. A total form takes it only
        where the plastic state is allocated over its elements, i.e. beside rate-form groups.
        """
        if not coupling.has_eigenstrain:
            self._eig = coupling
            self._eig_on = False
            return
        if getattr(self, "_compose_eos", False) or getattr(self, "_eos_stress", False):
            raise NotImplementedError(
                "a thermal eigenstrain on an integrator that takes the pressure from the "
                "equation of state is not designed yet: the total eigenstrain would count the "
                "thermal volume twice and the deviatoric one needs the EOS to carry it."
            )
        if tuple(coupling.drivers) != ("temperature",):
            raise NotImplementedError(
                f"the mechanical integrators read only the temperature driver; got "
                f"{coupling.drivers}."
            )
        sim = self.Sim
        adiabatic_field = "El_Temp" if adiabatic_live else "El_Temp0"
        if adiabatic and not _has_field(sim, adiabatic_field):
            raise RuntimeError(
                "the thermal eigenstrain without the thermal PDE reads the adiabatic Gauss-point "
                f"temperature {adiabatic_field}, which this simulation does not allocate (it "
                "exists on the rate-form plastic routes)."
            )
        if not adiabatic and not _has_field(sim, "Temperature"):
            raise RuntimeError(
                "the thermal eigenstrain reads the nodal temperature, but the simulation has no "
                "Temperature field; it needs physics.thermal.enabled."
            )
        if rate_form:
            missing = [name for name in ("EigTemp", "EigTemp0") if not _has_field(sim, name)]
            if missing:
                raise RuntimeError(
                    f"a rate-form eigenstrain needs the per-point start temperature fields "
                    f"{missing}, which are allocated with physics.mechanics.eigenstrains on a "
                    "rate-form plastic route (quasi-static, implicit-dynamic, or explicit-dynamic "
                    "with the thermal PDE off)."
                )
        self._eig = coupling
        self._eig_on = True
        self._eig_adiabatic = adiabatic
        self._eig_adiabatic_live = bool(adiabatic and adiabatic_live)
        self._eig_oriented = not all(c.is_isotropic for c in coupling.bundle.contributions)
        self._eig_has_palette = hasattr(sim, "R_palette") and hasattr(sim, "orient_id")

    def eigenstrain_reference_temperature(self) -> float:
        """Stress-free temperature [K] of the bound thermal contribution."""
        (contribution,) = self._eig.bundle.contributions
        return float(contribution.reference)

    @ti.func
    def _eig_gp_value(self, element, GPi, field: ti.template()):
        """Nodal scalar ``field`` interpolated to Gauss point ``GPi`` of ``element``."""
        values = ti.Vector(
            [field[self.Sim.ICON[element, i]] for i in ti.static(range(self.nverts))],
            self.float_ti,
        )
        return self.Sim.element.val_at_GP(GPi, values)

    @ti.func
    def _eig_state_row(self, element):
        """Storage row of the Gauss-point plastic state of ``element`` (identity by default)."""
        return element

    @ti.func
    def _eig_x(self, element, GPi):
        """Driver vector at the Gauss point now: ``(T,)``.

        The nodal ``Sim.Temperature`` interpolated to the point, or with ``adiabatic`` the
        adiabatic temperature of the point: the committed ``El_Temp0``, or on explicit dynamics
        the live ``El_Temp`` (the previous step's value only until this step's return map
        writes the point).
        """
        T = ti.cast(0.0, self.float_ti)
        if ti.static(self._eig_adiabatic_live):
            T = self.Sim.El_Temp[self._eig_state_row(element), GPi]
        elif ti.static(self._eig_adiabatic):
            T = self.Sim.El_Temp0[self._eig_state_row(element), GPi]
        else:
            T = self._eig_gp_value(element, GPi, self.Sim.Temperature)
        return ti.Vector([T], self.float_ti)

    @ti.func
    def _eig_x0(self, element, GPi):
        """Committed start value ``(EigTemp0,)``: the temperature of the accepted state."""
        return ti.Vector([self.Sim.EigTemp0[element, GPi]], self.float_ti)

    @ti.func
    def _eig_Q(self, element):
        """Material -> global rotation of the element (identity when isotropic or unoriented)."""
        Q = ti.Matrix.identity(self.float_ti, 3)
        if ti.static(self._eig_oriented and self._eig_has_palette):
            Q = self.Sim.R_palette[self.Sim.orient_id[element]]
        return Q

    @ti.func
    def _eig_svk_pk2(self, element, GPi, F, C_el):
        """St. Venant-Kirchhoff PK2 (Voigt) at ``F_mech``, pulled back to the reference configuration.

        ``C_el`` is the Pattern-2 stiffness; ``S_mech = C_el E(F_mech)`` and
        ``S = det(F*) F*^-1 S_mech F*^-T``. Call only under ``ti.static(self._eig_on)``.
        """
        x = self._eig_x(element, GPi)
        Q = self._eig_Q(element)
        F_m = self._eig.deformation_gradient(F, x, Q)
        S_m = self.Sim.element.from_voigt(C_el @ self.Sim.element.green_strain_from_F(F_m))
        return self.Sim.element.to_voigt(self._eig.pk2_from_mechanical(S_m, x, Q))

    @ti.func
    def _eig_svk_tangent(self, element, GPi, C_el):
        """Reference-configuration dS/dE of the SVK response (``C_el`` without an eigenstrain)."""
        C = C_el
        if ti.static(self._eig_on):
            C = self._eig.pk2_tangent_from_mechanical(
                C_el, self._eig_x(element, GPi), self._eig_Q(element)
            )
        return C


def _has_field(sim: Any, name: str) -> bool:
    return getattr(sim, name, None) is not None
