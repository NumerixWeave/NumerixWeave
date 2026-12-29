"""Stefan-Boltzmann radiative boundary condition ``RadiationBC`` for the thermal problem.

``q_rad = eps * sigma * F * (T^4 - T_inf^4)`` per face [W/m^2], with temperatures in K, is the
heat LOST through the face. ``assemble_fext`` returns the external load in the thermal
residual's convention ``R = K T - Q - f_ext`` (``f_ext`` = heat INTO the body, like a nodal
source), so it adds ``-q_rad A``; ``apply_Kext`` adds ``d f_ext / dT = -h_rad A``, which the
operator subtracts (``A = K - K_ext``), giving the positive radiative conductance. The face
temperature is the nodal average (``T_avg^4``, not ``int T^4``) and faces have 8 node slots
(Hex20 quadrilaterals). ``face_area`` defaults to 1 m^2: call :meth:`compute_face_areas` (or
pass ``face_areas``) before use.
"""

import warnings
from typing import Any

import numpy as np
import taichi as ti

from .loads import ExternalLoadBase
from .utils import zero_field

# [W/(m^2 K^4)], CODATA 2018
STEFAN_BOLTZMANN: float = 5.670374419e-8

BLOCK_DIM: int = 256


@ti.data_oriented
class RadiationBC(ExternalLoadBase):
    """Radiative heat-flux load on a set of boundary faces.

    Per-face fields: ``bc_face_nodes`` (``(n_faces, 8)``, -1 = unused slot),
    ``emissivity``, ``T_ambient`` [K], ``view_factor``, ``face_area`` [m^2].
    The tangent uses ``h_rad = 4 eps sigma F T^3`` (diagonal approximation).

    see lesson L20261108-x7dm
    """

    SIGMA = STEFAN_BOLTZMANN

    def __init__(self, n_faces: int = 0, *, name: str = "radiation", dtype=ti.f64):
        super().__init__(name=name)
        self.dtype = dtype
        self.n_faces = n_faces
        self._initialized = False

        if n_faces > 0:
            self._allocate_fields(n_faces)

    def _allocate_fields(self, n_faces: int):
        """Allocate the per-face fields with defaults (eps 0.8, 293.15 K, F 1, area 1)."""
        self.n_faces = n_faces
        self.n_nodes_per_face = 8  # Hex20 quadrilateral faces

        self.bc_face_nodes = ti.field(ti.i32, shape=(n_faces, self.n_nodes_per_face))

        self.emissivity = ti.field(self.dtype, shape=n_faces)
        self.T_ambient = ti.field(self.dtype, shape=n_faces)
        self.view_factor = ti.field(self.dtype, shape=n_faces)
        self.face_area = ti.field(self.dtype, shape=n_faces)

        self.bc_face_nodes.fill(-1)
        self.emissivity.fill(0.8)
        self.T_ambient.fill(293.15)
        self.view_factor.fill(1.0)
        self.face_area.fill(1.0)

        self._initialized = True

    def set_bc_faces(
        self,
        face_nodes: np.ndarray,
        emissivity: np.ndarray = None,
        T_ambient: np.ndarray = None,
        view_factor: np.ndarray = None,
        face_areas: np.ndarray = None,
    ):
        """Set face connectivity (padded to 8 slots with -1) and optional per-face properties.

        Units: ``T_ambient`` [K], ``face_areas`` [m^2]; areas are otherwise
        left for :meth:`compute_face_areas`.
        """
        n_faces = len(face_nodes)

        if not self._initialized or n_faces != self.n_faces:
            self._allocate_fields(n_faces)

        nodes_padded = np.full((n_faces, self.n_nodes_per_face), -1, dtype=np.int32)
        for i, nodes in enumerate(face_nodes):
            n = min(len(nodes), self.n_nodes_per_face)
            nodes_padded[i, :n] = nodes[:n]
        self.bc_face_nodes.from_numpy(nodes_padded)

        if emissivity is not None:
            self.emissivity.from_numpy(np.asarray(emissivity, dtype=np.float64))

        if T_ambient is not None:
            self.T_ambient.from_numpy(np.asarray(T_ambient, dtype=np.float64))

        if view_factor is not None:
            self.view_factor.from_numpy(np.asarray(view_factor, dtype=np.float64))

        if face_areas is not None:
            self.face_area.from_numpy(np.asarray(face_areas, dtype=np.float64))

    def set_bc_from_surface(
        self,
        mesh,
        surface_name: str,
        emissivity: float = 0.8,
        T_ambient: float = 293.15,
        view_factor: float = 1.0,
    ):
        """Set the BC on ``mesh.surfaces[surface_name]`` with uniform properties (``T_ambient`` in K).

        Raises:
            KeyError: the surface does not exist.
            ValueError: the surface holds faces of more than one type (``mesh.mixed_surfaces``).
        """
        mixed = getattr(mesh, "mixed_surfaces", None) or {}
        if surface_name in mixed:
            counts = ", ".join(f"{len(f)} {et}" for et, f in sorted(mixed[surface_name].items()))
            raise ValueError(
                f"Surface '{surface_name}' holds faces of more than one type ({counts}); a "
                "radiation surface takes faces of one type"
            )
        if not hasattr(mesh, "surfaces") or surface_name not in mesh.surfaces:
            raise KeyError(f"Surface '{surface_name}' not found in mesh")

        surface_faces = mesh.surfaces[surface_name]
        n_faces = len(surface_faces)

        self.set_bc_faces(
            face_nodes=surface_faces,
            emissivity=np.full(n_faces, emissivity),
            T_ambient=np.full(n_faces, T_ambient),
            view_factor=np.full(n_faces, view_factor),
        )

    def set_uniform_properties(
        self,
        emissivity: float = 0.8,
        T_ambient: float = 293.15,
        view_factor: float = 1.0,
    ):
        """Set uniform emissivity, ambient temperature [K] and view factor on all faces."""
        self.emissivity.fill(emissivity)
        self.T_ambient.fill(T_ambient)
        self.view_factor.fill(view_factor)

    @ti.kernel
    def compute_face_areas(self, position: ti.template()):
        """Compute face areas from the cross product of the first four nodes' diagonals."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for face_idx in range(self.n_faces):
            p0 = position[self.bc_face_nodes[face_idx, 0]]
            p1 = position[self.bc_face_nodes[face_idx, 1]]
            p2 = position[self.bc_face_nodes[face_idx, 2]]
            p3 = position[self.bc_face_nodes[face_idx, 3]]

            d1 = p2 - p0
            d2 = p3 - p1

            cross = ti.Vector(
                [
                    d1[1] * d2[2] - d1[2] * d2[1],
                    d1[2] * d2[0] - d1[0] * d2[2],
                    d1[0] * d2[1] - d1[1] * d2[0],
                ]
            )

            area = 0.5 * ti.sqrt(cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2)
            self.face_area[face_idx] = area

    @ti.kernel
    def _assemble_radiation_flux(self, T: ti.template(), out_fext: ti.template()):
        """Accumulate the face heat input ``-q_rad A`` (a loss when T > T_inf), split equally over valid face nodes."""
        sigma = ti.static(STEFAN_BOLTZMANN)

        ti.loop_config(block_dim=BLOCK_DIM)
        for face_idx in range(self.n_faces):
            eps = self.emissivity[face_idx]
            T_inf = self.T_ambient[face_idx]
            F = self.view_factor[face_idx]
            area = self.face_area[face_idx]

            T_sum = 0.0
            n_valid = 0
            for i in ti.static(range(self.n_nodes_per_face)):
                node = self.bc_face_nodes[face_idx, i]
                valid = node >= 0
                safe_node = ti.max(node, 0)
                T_sum += ti.select(valid, T[safe_node], 0.0)
                n_valid += ti.cast(valid, ti.i32)

            T_surf = T_sum / ti.max(n_valid, 1)

            T_surf4 = T_surf * T_surf * T_surf * T_surf
            T_inf4 = T_inf * T_inf * T_inf * T_inf
            q_rad = eps * sigma * F * (T_surf4 - T_inf4)

            flux_per_node = q_rad * area / ti.max(n_valid, 1)

            for i in ti.static(range(self.n_nodes_per_face)):
                node = self.bc_face_nodes[face_idx, i]
                if node >= 0:
                    out_fext[node] -= flux_per_node

    @ti.kernel
    def _apply_linearized_tangent(self, T: ti.template(), v: ti.template(), out_y: ti.template()):
        """Accumulate ``out_y += K_ext v = -h_rad A v_avg`` per face (``d f_ext / dT``; the operator subtracts it)."""
        sigma = ti.static(STEFAN_BOLTZMANN)

        ti.loop_config(block_dim=BLOCK_DIM)
        for face_idx in range(self.n_faces):
            eps = self.emissivity[face_idx]
            F = self.view_factor[face_idx]
            area = self.face_area[face_idx]

            T_sum = 0.0
            n_valid = 0
            for i in ti.static(range(self.n_nodes_per_face)):
                node = self.bc_face_nodes[face_idx, i]
                valid = node >= 0
                safe_node = ti.max(node, 0)
                T_sum += ti.select(valid, T[safe_node], 0.0)
                n_valid += ti.cast(valid, ti.i32)

            T_surf = T_sum / ti.max(n_valid, 1)

            T3 = T_surf * T_surf * T_surf
            h_rad = 4.0 * eps * sigma * F * T3

            v_sum = 0.0
            for i in ti.static(range(self.n_nodes_per_face)):
                node = self.bc_face_nodes[face_idx, i]
                valid = node >= 0
                safe_node = ti.max(node, 0)
                v_sum += ti.select(valid, v[safe_node], 0.0)

            v_avg = v_sum / ti.max(n_valid, 1)

            tangent_per_node = h_rad * v_avg * area / ti.max(n_valid, 1)

            for i in ti.static(range(self.n_nodes_per_face)):
                node = self.bc_face_nodes[face_idx, i]
                if node >= 0:
                    out_y[node] -= tangent_per_node

    def build(self, state: Any) -> None:
        """No-op: emissivity and ambient temperature are time-independent."""
        pass

    def assemble_fext(self, state: Any, out_fext, *, add: bool = True) -> None:
        """Accumulate the radiative heat input ``-q_rad A`` from ``state.Temperature`` into ``out_fext``."""
        if not getattr(self, "_warned_approx", False):
            self._warned_approx = True
            warnings.warn(
                "RadiationBC uses a T_avg^4 approximation (average face temperature raised to "
                "the 4th power) instead of integrating T^4 over the face, which introduces "
                "errors for non-uniform temperature distributions. Additionally, the face "
                "connectivity is hardcoded to 8 nodes per face (Hex20 quadrilateral faces) "
                "regardless of element type. A per-element-type implementation is not "
                "available yet.",
                UserWarning,
                stacklevel=2,
            )

        if not add:
            zero_field(out_fext)

        T = state.Temperature

        self._assemble_radiation_flux(T, out_fext)

    def contributes_tangent(self) -> bool:
        """Return ``True``: radiation is nonlinear in T."""
        return True

    def apply_Kext(self, v, state: Any, out_y) -> None:
        """Accumulate the linearized ``out_y += (d f_ext / dT) v = -h_rad A v`` (the operator subtracts it)."""
        T = state.Temperature
        self._apply_linearized_tangent(T, v, out_y)
