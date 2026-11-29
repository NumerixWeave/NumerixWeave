"""Taylor-Quinney heat of the plastic return maps as the thermal source: ``PlasticHeatSourceMixin``.

The ticonstit return maps raise the Gauss-point temperature by the adiabatic increment
``dT = chi sigma : d eps_p / (rho c_p)`` (``El_Temp``). With thermal physics on, the integrator
also publishes the same heat as the volumetric power density of the step,

    Q = rho c_p (T_gp,new - T_gp,in) / dt  = chi sigma : d eps_p / dt   [W/m^3],

into ``Sim.Heat_Source`` (per Gauss point, per reference volume). ``ThermalIntegrator``
integrates it as the consistent load ``f_a = sum_gp N_a Q w detJ0``, so an insulated,
uniformly heated block gains exactly the ``El_Temp`` increment at every node (row sums of the
lumped and consistent capacities are both ``int N_a rho c_p dV0``). ``rho c_p`` is the one the
return map divides by (``StressModel.elastic.rho * StressModel.thermal.Cp``), so the power is
the dissipated one even when the thermal block's ``rho c_p`` differs.

The strategy owns the other half of the contract: when it advances the nodal temperature it
resets ``El_Temp`` to the interpolated nodal value at every accepted step, so the return map
starts each step from the global temperature and ``El_Temp - T_in`` is that step's heat only
(``StaggeredMultiPhysicsStrategy._sync_gp_temperature``). Python flags are read by
``ti.static``; without a ``Heat_Source`` field (thermal off) the write compiles away.
"""

import taichi as ti


def volumetric_heat_capacity(constitutive) -> float:
    """``rho c_p`` [J/(m^3 K)] the constitutive return map heats with; 0.0 when it has none."""
    model = getattr(constitutive, "StressModel", None)
    rho = getattr(getattr(model, "elastic", None), "rho", None)
    cp = getattr(getattr(model, "thermal", None), "Cp", None)
    try:
        value = float(rho) * float(cp)
    except (TypeError, ValueError):
        return 0.0
    return value if value > 0.0 else 0.0


class PlasticHeatSourceMixin:
    """``_publish_plastic_heat``: write the step's Taylor-Quinney power density to ``Sim.Heat_Source``.

    see lesson L20261108-5em8
    """

    def _heat_source_constitutive(self):
        """The constitutive block whose return map produced ``El_Temp`` (group block when grouped)."""
        constit = getattr(self, "_constit", None)
        return constit if constit is not None else getattr(self.Sim, "Constit", None)

    def _heat_source_enabled(self) -> bool:
        """Compile-time switch: a ``Heat_Source`` field exists and the return map heats."""
        return hasattr(self.Sim, "Heat_Source") and (
            volumetric_heat_capacity(self._heat_source_constitutive()) > 0.0
        )

    @ti.func
    def _publish_plastic_heat(self, element, GPi, temp_in, temp_new):
        """``Heat_Source[e, g] = rho c_p (temp_new - temp_in) / dt``; no-op when thermal is off."""
        if ti.static(self._heat_source_enabled()):
            rho_cp = ti.static(volumetric_heat_capacity(self._heat_source_constitutive()))
            self.Sim.Heat_Source[element, GPi] = (
                rho_cp * (temp_new - temp_in) / self.Sim.dt_field[None]
            )

    @ti.func
    def _clear_plastic_heat(self, element, GPi):
        """Zero ``Heat_Source[e, g]`` (an element that no longer dissipates, e.g. eroded)."""
        if ti.static(self._heat_source_enabled()):
            self.Sim.Heat_Source[element, GPi] = 0.0
