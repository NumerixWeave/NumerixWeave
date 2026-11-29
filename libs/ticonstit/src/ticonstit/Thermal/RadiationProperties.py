"""Per-face Stefan-Boltzmann radiation boundary properties (``RadiationProperties``).

``q = eps sigma F (T^4 - T_inf^4)`` [W/m^2], positive = heat leaving the surface;
the implicit tangent uses ``h_rad = 4 eps sigma F T^3`` [W/(m^2 K)].
"""

# No ``from __future__ import annotations``: it breaks Taichi type annotations.

import numpy as np
import taichi as ti

# [W/(m^2 K^4)]
STEFAN_BOLTZMANN: float = 5.670374419e-8


@ti.data_oriented
class RadiationProperties:
    """Per-face emissivity, ambient temperature [K] and view factor, all ``ti.field(n_faces)``."""

    SIGMA = STEFAN_BOLTZMANN

    def __init__(self, n_faces: int, dtype=ti.f64):
        if n_faces <= 0:
            raise ValueError("n_faces must be positive")

        self.n_faces = n_faces
        self.dtype = dtype

        self.emissivity = ti.field(dtype, shape=n_faces)
        self.T_ambient = ti.field(dtype, shape=n_faces)  # [K]
        self.view_factor = ti.field(dtype, shape=n_faces)

        self._set_defaults()

    def _set_defaults(self):
        """Defaults: emissivity 0.8, T_ambient 293.15 K, view factor 1."""
        self.emissivity.fill(0.8)
        self.T_ambient.fill(293.15)
        self.view_factor.fill(1.0)

    def set_uniform_properties(
        self,
        emissivity: float = 0.8,
        T_ambient: float = 293.15,
        view_factor: float = 1.0,
    ):
        """Set the same properties on every face (emissivity, view factor in [0, 1])."""
        if not 0 <= emissivity <= 1:
            raise ValueError("emissivity must be in [0, 1]")
        if not 0 <= view_factor <= 1:
            raise ValueError("view_factor must be in [0, 1]")
        if T_ambient < 0:
            raise ValueError("T_ambient must be non-negative")

        self.emissivity.fill(emissivity)
        self.T_ambient.fill(T_ambient)
        self.view_factor.fill(view_factor)

    def set_properties_from_numpy(
        self,
        emissivity: np.ndarray = None,
        T_ambient: np.ndarray = None,
        view_factor: np.ndarray = None,
    ):
        """Set any of the ``(n_faces,)`` property arrays."""
        if emissivity is not None:
            if len(emissivity) != self.n_faces:
                raise ValueError(f"emissivity must have length {self.n_faces}")
            self.emissivity.from_numpy(emissivity.astype(np.float64))

        if T_ambient is not None:
            if len(T_ambient) != self.n_faces:
                raise ValueError(f"T_ambient must have length {self.n_faces}")
            self.T_ambient.from_numpy(T_ambient.astype(np.float64))

        if view_factor is not None:
            if len(view_factor) != self.n_faces:
                raise ValueError(f"view_factor must have length {self.n_faces}")
            self.view_factor.from_numpy(view_factor.astype(np.float64))

    @ti.func
    def radiation_flux(self, face_id, T_surf):
        """Radiative flux [W/m^2] at a face, positive when the surface cools."""
        eps = self.emissivity[face_id]
        T_inf = self.T_ambient[face_id]
        F = self.view_factor[face_id]
        sigma = ti.static(STEFAN_BOLTZMANN)

        T_surf4 = T_surf * T_surf * T_surf * T_surf
        T_inf4 = T_inf * T_inf * T_inf * T_inf

        return eps * sigma * F * (T_surf4 - T_inf4)

    @ti.func
    def radiation_linearized_coeff(self, face_id, T_surf):
        """Linearized coefficient ``h_rad = 4 eps sigma F T^3`` [W/(m^2 K)]."""
        eps = self.emissivity[face_id]
        F = self.view_factor[face_id]
        sigma = ti.static(STEFAN_BOLTZMANN)

        T3 = T_surf * T_surf * T_surf

        return 4.0 * eps * sigma * F * T3

    @ti.func
    def radiation_flux_and_deriv(self, face_id, T_surf):
        """Return ``ti.Vector([q_rad, dq_dT])`` for Newton iterations."""
        eps = self.emissivity[face_id]
        T_inf = self.T_ambient[face_id]
        F = self.view_factor[face_id]
        sigma = ti.static(STEFAN_BOLTZMANN)

        T_surf4 = T_surf * T_surf * T_surf * T_surf
        T_inf4 = T_inf * T_inf * T_inf * T_inf
        T_surf3 = T_surf * T_surf * T_surf

        q_rad = eps * sigma * F * (T_surf4 - T_inf4)
        dq_dT = 4.0 * eps * sigma * F * T_surf3

        return ti.Vector([q_rad, dq_dT])

    def get_properties_numpy(self) -> dict:
        """Return emissivity, T_ambient and view_factor as NumPy arrays."""
        return {
            "emissivity": self.emissivity.to_numpy(),
            "T_ambient": self.T_ambient.to_numpy(),
            "view_factor": self.view_factor.to_numpy(),
        }

    def estimate_characteristic_flux(self, T_surface: float = 500.0) -> float:
        """Magnitude [W/m^2] of the face-averaged flux at ``T_surface``, for scaling tolerances."""
        eps_avg = float(np.mean(self.emissivity.to_numpy()))
        T_amb_avg = float(np.mean(self.T_ambient.to_numpy()))
        F_avg = float(np.mean(self.view_factor.to_numpy()))

        q = eps_avg * STEFAN_BOLTZMANN * F_avg * (T_surface**4 - T_amb_avg**4)
        return abs(q)

    def __repr__(self) -> str:
        eps = self.emissivity.to_numpy()
        T_amb = self.T_ambient.to_numpy()
        return (
            f"RadiationProperties(n_faces={self.n_faces})\n"
            f"  emissivity: [{eps.min():.3f}, {eps.max():.3f}]\n"
            f"  T_ambient: [{T_amb.min():.1f}, {T_amb.max():.1f}] K"
        )
