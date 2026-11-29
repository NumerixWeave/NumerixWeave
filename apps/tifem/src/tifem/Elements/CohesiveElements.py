"""Deprecated 2-D cohesive zone element (bilinear law, 4 nodes, 2 DOF/node).

Deprecated: use ``ticonstit.Cohesive.CohesiveLaw`` for the law and
``tifem.Elements.CohesiveInterface`` for the 3-D element. Kept only for existing tests.
"""

import numpy as np
import taichi as ti


@ti.data_oriented
class CohesiveElements:
    """Deprecated 2-D cohesive element; use ``CohesiveInterface`` with a ``CohesiveLaw``.

    Nodes 0, 1 are the bottom face and 3, 2 the top face (connectivity order
    [bottom_left, bottom_right, top_right, top_left]); separation = top - bottom, resolved
    in a local (n, t) frame from the current geometry. Units: strengths Pa, fracture
    energies J/m^2, penalty stiffness Pa/m.
    """

    def __init__(self, n_elements, n_gauss_points=2, dtype=ti.f32):
        """Allocate fields for ``n_elements`` elements with a 1- or 2-point Gauss rule."""
        self.n_elements = n_elements
        self.n_gp = n_gauss_points
        self.dtype = dtype

        self.sigma_max_n = ti.field(dtype=self.dtype, shape=())
        self.sigma_max_t = ti.field(dtype=self.dtype, shape=())
        self.G_IC = ti.field(dtype=self.dtype, shape=())
        self.G_IIC = ti.field(dtype=self.dtype, shape=())
        self.K_penalty = ti.field(dtype=self.dtype, shape=())
        self.K_n = ti.field(dtype=self.dtype, shape=())
        self.K_t = ti.field(dtype=self.dtype, shape=())

        # 1-D Gauss rule along the element, as ti.static compile-time constants.
        if n_gauss_points == 2:
            sqrt3_inv = 1.0 / np.sqrt(3.0)
            self.gp_coords = ti.static([-sqrt3_inv, sqrt3_inv])
            self.gp_weights = ti.static([1.0, 1.0])
        elif n_gauss_points == 1:
            self.gp_coords = ti.static([0.0])
            self.gp_weights = ti.static([2.0])
        else:
            raise ValueError(f"Unsupported number of Gauss points: {n_gauss_points}")

        self.damage = ti.field(dtype=self.dtype, shape=(n_elements, n_gauss_points))
        self.max_delta_m = ti.field(dtype=self.dtype, shape=(n_elements, n_gauss_points))

        # Per-element nodal force buffer for the two-pass (atomic-free) assembly.
        self.f_elem = ti.Vector.field(2, dtype=self.dtype, shape=(n_elements, 4))

        self.connectivity = ti.field(dtype=ti.i32, shape=(n_elements, 4))

        self.damage.fill(0.0)
        self.max_delta_m.fill(0.0)
        self.f_elem.fill(0.0)

    def set_material(self, sigma_max_n, sigma_max_t, G_IC, G_IIC, K_penalty):
        """Set the bilinear-law parameters (all must be positive; raises ``ValueError``).

        Final separations are delta_n_f = 2 G_IC / sigma_max_n and delta_t_f = 2 G_IIC / sigma_max_t.
        """
        if sigma_max_n <= 0:
            raise ValueError(f"sigma_max_n must be positive, got {sigma_max_n}")
        if sigma_max_t <= 0:
            raise ValueError(f"sigma_max_t must be positive, got {sigma_max_t}")
        if G_IC <= 0:
            raise ValueError(f"G_IC must be positive, got {G_IC}")
        if G_IIC <= 0:
            raise ValueError(f"G_IIC must be positive, got {G_IIC}")
        if K_penalty <= 0:
            raise ValueError(f"K_penalty must be positive, got {K_penalty}")

        self.sigma_max_n[None] = sigma_max_n
        self.sigma_max_t[None] = sigma_max_t
        self.G_IC[None] = G_IC
        self.G_IIC[None] = G_IIC
        self.K_penalty[None] = K_penalty

        # Host-side reference values only.
        self.delta_n_f = 2.0 * G_IC / sigma_max_n
        self.delta_t_f = 2.0 * G_IIC / sigma_max_t

        # Elastic stiffness: at least sigma_max / (0.25 delta_f), so damage starts at <= 25 % of
        # the final separation (valid bilinear law); a stiffer K_penalty is kept as given.

        shape_parameter = 0.25
        K_n_min = sigma_max_n / (shape_parameter * self.delta_n_f)
        K_t_min = sigma_max_t / (shape_parameter * self.delta_t_f)

        self.K_n[None] = max(K_penalty, K_n_min)
        self.K_t[None] = max(K_penalty, K_t_min)

    def set_connectivity(self, connectivity_array):
        """Load connectivity (n_elements, 4) as [bottom_left, bottom_right, top_right, top_left]."""
        conn = np.asarray(connectivity_array, dtype=np.int32)

        if conn.ndim != 2:
            raise ValueError(
                f"Connectivity array must be 2D with shape "
                f"({self.n_elements}, 4), got ndim={conn.ndim} and shape={conn.shape}."
            )
        if conn.shape[0] != self.n_elements or conn.shape[1] != 4:
            raise ValueError(
                f"Connectivity array has invalid shape {conn.shape}; "
                f"expected ({self.n_elements}, 4)."
            )

        if (conn < 0).any():
            raise ValueError(
                "Connectivity array contains negative node indices, which are invalid."
            )

        self.connectivity.from_numpy(conn)

    @ti.func
    def compute_separation(self, x, u, elem, xi):
        """Return the separation x_top - x_bot (current config) and detJ = L/2 at Gauss coord ``xi``."""
        N1 = 0.5 * (1.0 - xi)
        N2 = 0.5 * (1.0 + xi)

        n0 = self.connectivity[elem, 0]
        n1 = self.connectivity[elem, 1]
        n2 = self.connectivity[elem, 2]
        n3 = self.connectivity[elem, 3]

        x_bot = N1 * (x[n0] + u[n0]) + N2 * (x[n1] + u[n1])

        x_top = N1 * (x[n3] + u[n3]) + N2 * (x[n2] + u[n2])

        delta_vec = x_top - x_bot

        # Current-config length, consistent with the current-config frame (objectivity).
        L = ((x[n1] + u[n1]) - (x[n0] + u[n0])).norm()
        detJ = L / 2.0

        return delta_vec, detJ

    @ti.func
    def traction_separation_law(self, delta_n, delta_t, delta_m_max):
        """Bilinear traction-separation law; returns (T_n, T_t, damage, updated delta_m_max).

        delta_m = sqrt((<delta_n>/delta_n_f)^2 + (delta_t/delta_t_f)^2) (Macaulay bracket on
        delta_n); d = (1/delta_m_max)(delta_m_max - delta_0)/(1 - delta_0) between delta_0 and 1.
        Compression uses the undamaged penalty stiffness.
        """
        eps = 1e-15

        delta_n_f = 2.0 * self.G_IC[None] / self.sigma_max_n[None]
        delta_t_f = 2.0 * self.G_IIC[None] / self.sigma_max_t[None]

        # delta_0 uses the mode-I threshold only.
        delta_n_0 = self.sigma_max_n[None] / self.K_n[None]

        # Macaulay bracket: no damage in compression.
        delta_n_eff = ti.max(delta_n, 0.0)

        delta_m = ti.sqrt(
            (delta_n_eff / (delta_n_f + eps)) ** 2 + (delta_t / (delta_t_f + eps)) ** 2
        )

        # Mode-I delta_0; the mixed-mode norm would inflate it by sqrt(2) for equal properties.
        delta_0 = delta_n_0 / (delta_n_f + eps)
        delta_f = 1.0

        delta_m_max_new = ti.max(delta_m, delta_m_max)

        damage = 0.0
        if delta_m_max_new >= delta_f:
            damage = 1.0
        elif delta_m_max_new > delta_0:
            damage = (
                (delta_f / (delta_m_max_new + eps))
                * (delta_m_max_new - delta_0)
                / (delta_f - delta_0 + eps)
            )

        damage = ti.min(ti.max(damage, 0.0), 1.0)

        T_n = 0.0
        T_t = 0.0

        if delta_n < 0.0:
            T_n = self.K_penalty[None] * delta_n
        else:
            T_n = (1.0 - damage) * self.K_n[None] * delta_n

        T_t = (1.0 - damage) * self.K_t[None] * delta_t

        return T_n, T_t, damage, delta_m_max_new

    @ti.kernel
    def compute_element_forces(self, x: ti.template(), u: ti.template()):
        """Pass 1: per-element nodal forces into ``f_elem`` (no atomics); updates the damage history."""
        for elem in range(self.n_elements):
            for node in ti.static(range(4)):
                self.f_elem[elem, node] = ti.Vector([0.0, 0.0])

            for gp in ti.static(range(self.n_gp)):
                xi = self.gp_coords[gp]
                w = self.gp_weights[gp]

                delta_vec, detJ = self.compute_separation(x, u, elem, xi)

                n0 = self.connectivity[elem, 0]
                n1 = self.connectivity[elem, 1]

                t_vec = (x[n1] + u[n1]) - (x[n0] + u[n0])
                t_norm = t_vec.norm() + 1e-15
                t_hat = t_vec / t_norm

                # Normal = tangent rotated +90 degrees.
                n_hat = ti.Vector([-t_hat[1], t_hat[0]])

                delta_n = delta_vec.dot(n_hat)
                delta_t = delta_vec.dot(t_hat)

                T_n, T_t, damage, delta_m_max_new = self.traction_separation_law(
                    delta_n, delta_t, self.max_delta_m[elem, gp]
                )

                self.damage[elem, gp] = damage
                self.max_delta_m[elem, gp] = delta_m_max_new

                N1 = 0.5 * (1.0 - xi)
                N2 = 0.5 * (1.0 + xi)

                # Local (n, t) traction to global.
                T_global = T_n * n_hat + T_t * t_hat
                force_contrib = T_global * detJ * w

                # Bottom nodes resist the traction, top nodes receive it.
                self.f_elem[elem, 0] -= N1 * force_contrib
                self.f_elem[elem, 1] -= N2 * force_contrib

                self.f_elem[elem, 3] += N1 * force_contrib
                self.f_elem[elem, 2] += N2 * force_contrib

    @ti.kernel
    def scatter_forces(self, f_global: ti.template()):
        """Pass 2: atomic-scatter ``f_elem`` into the global force vector [n_nodes, 2]."""
        for elem in range(self.n_elements):
            for node in ti.static(range(4)):
                global_node = self.connectivity[elem, node]
                for dof in ti.static(range(2)):
                    ti.atomic_add(f_global[global_node][dof], self.f_elem[elem, node][dof])

    def compute_internal_forces(self, x, u, f_global):
        """Two-pass internal force assembly into ``f_global`` (``+=``; the caller zeroes it)."""
        self.compute_element_forces(x, u)

        self.scatter_forces(f_global)

    def get_damage_field(self):
        """Damage per element and Gauss point, as a numpy array."""
        return self.damage.to_numpy()

    def get_max_separation_field(self):
        """Maximum effective separation per element and Gauss point, as a numpy array."""
        return self.max_delta_m.to_numpy()

    def reset_state(self):
        """Reset damage, history and force buffers to zero."""
        self.damage.fill(0.0)
        self.max_delta_m.fill(0.0)
        self.f_elem.fill(0.0)


@ti.data_oriented
class CohesiveElementsOptimized(CohesiveElements):
    """Deprecated colored variant: scatters one color at a time without atomics.

    Elements must be sorted by color with ``set_color_offsets``; no two elements of a color
    share a node.
    """

    def __init__(self, n_elements, n_colors, n_gauss_points=2, dtype=ti.f32):
        """Allocate the base fields plus ``n_colors + 1`` color offsets."""
        super().__init__(n_elements, n_gauss_points, dtype)

        self.n_colors = n_colors
        # Elements color_offsets[i]:color_offsets[i+1] have color i.
        self.color_offsets = ti.field(dtype=ti.i32, shape=(n_colors + 1,))

    def set_color_offsets(self, offsets):
        """Set the color offsets (length n_colors + 1, non-decreasing, last == n_elements)."""
        offsets_arr = np.asarray(offsets, dtype=np.int64)

        if offsets_arr.shape[0] != self.n_colors + 1:
            raise ValueError(
                f"color_offsets must have length n_colors + 1 "
                f"({self.n_colors + 1}), got {offsets_arr.shape[0]}"
            )

        if not np.all(offsets_arr[1:] >= offsets_arr[:-1]):
            raise ValueError("color_offsets must be monotonically non-decreasing")

        if int(offsets_arr[-1]) != self.n_elements:
            raise ValueError(
                f"Last color_offsets entry must equal n_elements "
                f"({self.n_elements}), got {int(offsets_arr[-1])}"
            )

        self.color_offsets.from_numpy(offsets_arr.astype(np.int32))

    @ti.kernel
    def scatter_forces_colored(self, f_global: ti.template(), color: ti.i32):
        """Scatter one color's element forces without atomics (a color shares no nodes)."""
        start = self.color_offsets[color]
        end = self.color_offsets[color + 1]

        for elem in range(start, end):
            for node in ti.static(range(4)):
                global_node = self.connectivity[elem, node]
                f_global[global_node] += self.f_elem[elem, node]

    def compute_internal_forces(self, x, u, f_global):
        """Two-pass assembly with the colored, atomic-free scatter."""
        self.compute_element_forces(x, u)

        for color in range(self.n_colors):
            self.scatter_forces_colored(f_global, color)
