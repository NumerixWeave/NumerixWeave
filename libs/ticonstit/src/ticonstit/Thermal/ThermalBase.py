"""Per-phase thermal property tables (``ThermalBase``) with ``@ti.func`` getters.

Properties live in ``ti.field(shape=nphases)``; subclasses override getters for
temperature dependence. SI units: k [W/(m K)], rho [kg/m^3], Cp [J/(kg K)], rho*Cp
[J/(m^3 K)], tau [s].
"""

# No ``from __future__ import annotations``: it breaks Taichi type annotations.

import numpy as np
import taichi as ti


@ti.data_oriented
class ThermalBase:
    """Base class for per-phase thermal properties (constant in T unless overridden)."""

    def __init__(self, nphases: int, dtype=ti.f64):
        if nphases <= 0:
            raise ValueError("nphases must be positive")

        self.nphases = nphases
        self.dtype = dtype

        self.conductivity = ti.field(dtype, shape=nphases)  # k [W/(m·K)]
        self.heat_capacity = ti.field(dtype, shape=nphases)  # rho*Cp [J/(m³·K)]
        self.density = ti.field(dtype, shape=nphases)  # rho [kg/m³]
        self.specific_heat = ti.field(dtype, shape=nphases)  # Cp [J/(kg·K)]
        # Maxwell-Cattaneo-Vernotte relaxation time; 0 = Fourier. Read only by implicit_mcv.
        self.tau_relaxation = ti.field(dtype, shape=nphases)  # tau [s]

        self._set_default_properties()

    def _set_default_properties(self):
        """Fill steel-like defaults (k=50, rho=7800, Cp=500, tau=0)."""
        for i in range(self.nphases):
            self.conductivity[i] = 50.0
            self.density[i] = 7800.0
            self.specific_heat[i] = 500.0
            self.heat_capacity[i] = 7800.0 * 500.0
            self.tau_relaxation[i] = 0.0

    def set_properties(self, mat_id: int, k: float, rho: float, Cp: float):
        """Set k, rho, Cp (all > 0) for one phase and recompute rho*Cp."""
        if mat_id < 0 or mat_id >= self.nphases:
            raise IndexError(f"mat_id {mat_id} out of range [0, {self.nphases})")
        if k <= 0 or rho <= 0 or Cp <= 0:
            raise ValueError("All thermal properties must be positive")

        self.conductivity[mat_id] = k
        self.density[mat_id] = rho
        self.specific_heat[mat_id] = Cp
        self.heat_capacity[mat_id] = rho * Cp

    def set_properties_from_dict(self, mat_id: int, props: dict):
        """Set one phase from ``k``/``rho``/``Cp`` (or long names); optional
        ``heat_capacity`` overrides rho*Cp and ``tau_relaxation`` defaults to 0."""
        k = float(props.get("k", props.get("conductivity", 50.0)))
        rho = float(props.get("rho", props.get("density", 7800.0)))
        Cp = float(props.get("Cp", props.get("specific_heat", 500.0)))

        self.set_properties(mat_id, k, rho, Cp)

        if "heat_capacity" in props:
            self.heat_capacity[mat_id] = float(props["heat_capacity"])

        self.tau_relaxation[mat_id] = float(props.get("tau_relaxation", 0.0))

    def set_properties_from_numpy(
        self,
        conductivity: np.ndarray = None,
        density: np.ndarray = None,
        specific_heat: np.ndarray = None,
        heat_capacity: np.ndarray = None,
    ):
        """Set any of the ``(nphases,)`` property arrays; rho*Cp is recomputed unless given."""
        if conductivity is not None:
            if len(conductivity) != self.nphases:
                raise ValueError(f"conductivity must have length {self.nphases}")
            self.conductivity.from_numpy(conductivity.astype(np.float64))

        if density is not None:
            if len(density) != self.nphases:
                raise ValueError(f"density must have length {self.nphases}")
            self.density.from_numpy(density.astype(np.float64))

        if specific_heat is not None:
            if len(specific_heat) != self.nphases:
                raise ValueError(f"specific_heat must have length {self.nphases}")
            self.specific_heat.from_numpy(specific_heat.astype(np.float64))

        if heat_capacity is not None:
            if len(heat_capacity) != self.nphases:
                raise ValueError(f"heat_capacity must have length {self.nphases}")
            self.heat_capacity.from_numpy(heat_capacity.astype(np.float64))
        elif density is not None and specific_heat is not None:
            self._update_heat_capacity()

    @ti.kernel
    def _update_heat_capacity(self):
        """Recompute heat_capacity = rho * Cp for all phases."""
        for i in range(self.nphases):
            self.heat_capacity[i] = self.density[i] * self.specific_heat[i]

    @ti.func
    def get_conductivity(self, mat_id, T):
        """Thermal conductivity k [W/(m K)] of phase ``mat_id`` at T [K]."""
        return self.conductivity[mat_id]

    @ti.func
    def get_heat_capacity(self, mat_id, T):
        """Volumetric heat capacity rho*Cp [J/(m^3 K)] at T [K]."""
        return self.heat_capacity[mat_id]

    @ti.func
    def get_density(self, mat_id, T):
        """Density rho [kg/m^3] at T [K]."""
        return self.density[mat_id]

    @ti.func
    def get_specific_heat(self, mat_id, T):
        """Specific heat Cp [J/(kg K)] at T [K]."""
        return self.specific_heat[mat_id]

    @ti.func
    def get_tau_relaxation(self, mat_id):
        """Maxwell-Cattaneo-Vernotte relaxation time tau [s]; 0 means Fourier."""
        return self.tau_relaxation[mat_id]

    @ti.func
    def get_thermal_diffusivity(self, mat_id, T):
        """Thermal diffusivity k / (rho Cp) [m^2/s]."""
        k = self.get_conductivity(mat_id, T)
        rho_Cp = self.get_heat_capacity(mat_id, T)
        return k / ti.max(rho_Cp, 1e-30)

    def get_properties_numpy(self) -> dict:
        """Return conductivity, density, specific_heat and heat_capacity as NumPy arrays."""
        return {
            "conductivity": self.conductivity.to_numpy(),
            "density": self.density.to_numpy(),
            "specific_heat": self.specific_heat.to_numpy(),
            "heat_capacity": self.heat_capacity.to_numpy(),
        }

    def __repr__(self) -> str:
        return (
            f"ThermalBase(nphases={self.nphases}, dtype={self.dtype})\n"
            f"  conductivity: {self.conductivity.to_numpy()}\n"
            f"  heat_capacity: {self.heat_capacity.to_numpy()}"
        )
