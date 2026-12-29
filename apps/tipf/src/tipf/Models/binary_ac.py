"""Binary Allen-Cahn model: one non-conserved order parameter, an analytic reference.

``F = ∫ [W g(φ) + (κ/2)|∇φ|² + Δf p(φ)] dV`` with ``g = φ²(1-φ)²``, ``p = φ²(3-2φ)`` and
``∂φ/∂t = -L δF/δφ``. Equilibrium profile ``φ = (1 + tanh(x/2δ))/2`` with
``δ = sqrt(κ/2W)``, interface energy ``γ = sqrt(2Wκ)/6`` and, to leading order in Δf,
front velocity ``v = 6 L δ Δf``.
"""

# No `from __future__ import annotations`: the owned-range kernels take typed runtime
# arguments, which Taichi 1.7.4 reads as live annotations.

import os
from functools import partial

import numpy as np
import taichi as ti

from tipf.bcs.runtime import BoundaryPlan
from tipf.grid.slab_grid import is_slab_grid
from tipf.integrators import ForwardEulerIntegrator
from tipf.Models.contracts import ExplicitFDStepPlan, MechanicalDrivingForce
from tipf.stencils.gradient import gradient_3pt_2d, gradient_3pt_3d_component
from tipf.stencils.laplacian import iso_laplacian_19pt_3d, iso_laplacian_compact_karma
from tisolvers.utils.snode_trees import finalize_tree


def _binary_boundary_plan(grid, boundary_plan):
    """Validate that the injected compiled boundary plan belongs to ``grid``."""
    if not isinstance(boundary_plan, BoundaryPlan):
        raise TypeError(
            "BinaryAllenCahn requires boundary_plan=BoundaryPlan.compile(BCConfig(...), "
            f"(BoundaryFieldSpec('phis', 1),), grid, dtype); got "
            f"{type(boundary_plan).__name__}. The pre-release boundary_plan=None "
            "fallback that read dictionary['Boundary_conditions'] was removed."
        )
    if boundary_plan.grid is not grid:
        raise ValueError(
            "BinaryAllenCahn boundary_plan was compiled for a different grid object; "
            "compile it with the exact grid passed to the model constructor."
        )
    return boundary_plan


@ti.data_oriented
class BinaryAllenCahn:
    """Single order-parameter Allen-Cahn phase-field model (``BinaryNonConservedPF``).

    ``W = 3γ/δ`` and ``κ = 6γδ`` follow from ``interface_energy_01`` (γ) and the half-width
    ``δ = n_cells_interface·dx/2``; ``L`` is ``mobility_01``. ``phis`` is a length-1 vector
    field so the component-indexed stencils apply; ``n_phases = 1``, ``n_species = 0``.

    ``W``, ``kappa``, ``L`` and ``delta_f`` are Python floats baked into the kernels at first
    launch, so reassigning them on a live model is a silent no-op; ``dt`` is a 0-D field.
    Legacy-dict keys read: ``dimensions``, ``number_of_cells_in_the_interface``,
    ``time_step`` (upper bound on dt), ``interface_energy_01``, ``mobility_01`` and optional
    ``bulk_driving_force`` (Δf). Geometry comes from ``grid``.

    On a :class:`~tipf.grid.slab_grid.SlabGrid` the fields have the rank's padded storage
    shape, the initial front is evaluated at global x indices, and the step plan runs the
    rate and advance kernels on the owned planes only (the owned range is a runtime kernel
    argument). The rate stage reads ``phis`` at a neighbour, which the plan declares so a
    distributed strategy refreshes the ghost planes first; the advance is pointwise.
    """

    def __init__(
        self,
        dictionary,
        grid,
        folder_path,
        dtype,
        anisotropy=None,
        mechanical_driving_force: MechanicalDrivingForce | None = None,
        *,
        boundary_plan: BoundaryPlan,
    ):
        del anisotropy

        self.dtype = dtype
        self.path = folder_path
        self.dictionary = dictionary

        self.n_phases = 1
        self.n_species = 0

        self.dims = int(dictionary["dimensions"])
        if self.dims not in (2, 3):
            raise ValueError(f"BinaryAllenCahn supports dims=2 or dims=3; got dims={self.dims!r}.")
        if self.dims != len(grid.d_size):
            raise ValueError(
                f"BinaryAllenCahn dims={self.dims} does not match the "
                f"{len(grid.d_size)}-D grid passed to the constructor."
            )
        if int(grid.stencil) != 3:
            raise ValueError(
                "BinaryAllenCahn requires a 3-point neighbor map (grid.stencil == 3): "
                "its dispatched stencils index a 3-wide map with center index 1 and "
                f"would silently misread a wider map; got stencil={grid.stencil!r}."
            )

        # Geometry comes from ``grid``: grid.dx applies length_factor, so recomputing it from
        # the dict would diverge from the geometry the compiled neighbor map was built on.
        self.grid = grid
        self.dx = grid.dx
        # Storage shape: the whole grid serially, the padded slab on a SlabGrid.
        self.grid_size = grid.d_size
        self._slab = grid if is_slab_grid(grid) else None
        self.global_size = grid.global_size if self._slab is not None else grid.d_size
        self.compiled_boundary_plan = _binary_boundary_plan(grid, boundary_plan)
        phis_codes = self.compiled_boundary_plan.face_codes("phis")
        # Metadata only; no kernel branches on this string.
        self.bc = phis_codes[0] if len(set(phis_codes)) == 1 else "mixed"

        gamma = float(dictionary["interface_energy_01"])
        L = float(dictionary["mobility_01"])
        n_cells_interface = float(dictionary["number_of_cells_in_the_interface"])

        self.gamma = gamma
        self.L = L
        self.delta = 0.5 * n_cells_interface * self.dx
        self.W = 3.0 * gamma / self.delta
        self.kappa = 6.0 * gamma * self.delta

        self.delta_f = float(dictionary.get("bulk_driving_force", 0.0))
        self.mechanical_driving_force = mechanical_driving_force
        self.has_mechanical_driving_force = mechanical_driving_force is not None

        self.dt = ti.field(dtype, shape=())
        self.phis = ti.Vector.field(1, dtype, shape=self.grid_size)
        self.phis_rates = ti.Vector.field(1, dtype, shape=self.grid_size)
        self.energy_density = ti.field(dtype, shape=self.grid_size)

        self.boundary = self.compiled_boundary_plan.bind(self.boundary_state_fields())
        self.neighbor_maps = {"phis": self.boundary.neighbor_map("phis")}
        self._phis_map = self.neighbor_maps["phis"].field

        self._integrator = ForwardEulerIntegrator()

        self._np_dtype = np.float64 if self.dtype == ti.f64 else np.float32
        self._eval_ready = False

        os.makedirs(self.path, exist_ok=True)

        self.initialize(dictionary.get("time_step"))
        self.boundary.initial_writeback()

    def initialize(self, user_dt: float | None) -> None:
        """Set a CFL-safe ``dt`` and seed the tanh profile normal to x, centered in the domain.

        ``dt = min(user_dt, dx²/(4·dims·L·κ), 1/(L·(2W + 6·max|Δf|)))``; ``max|Δf|`` includes the
        mechanical provider's ``delta_f(1, 0)``, sampled once here.
        """
        dt_diffusive = self.dx**2 / (4.0 * self.dims * self.L * self.kappa)
        delta_f_max = abs(self.delta_f)
        if self.has_mechanical_driving_force:
            delta_f_max += float(
                np.abs(self.mechanical_driving_force.delta_f(1, 0).to_numpy()).max()
            )
        dt_reaction = 1.0 / (self.L * (2.0 * self.W + 6.0 * delta_f_max))
        dt = min(dt_diffusive, dt_reaction)
        if user_dt is not None:
            dt = min(dt, float(user_dt))
        self.dt[None] = dt

        if self._slab is not None:
            self._seed_owned_front()
            return

        nx = self.grid_size[0]
        x = (np.arange(nx) * self.dx).astype(np.float64)
        x_center = 0.5 * (nx - 1) * self.dx
        phi_1d = 0.5 * (1.0 + np.tanh((x - x_center) / (2.0 * self.delta)))
        expand = (slice(None),) + (np.newaxis,) * (self.dims - 1)
        phi0_np = np.broadcast_to(phi_1d[expand], self.grid_size).astype(self._np_dtype)

        self.phis.from_numpy(phi0_np[..., None])
        self.phis_rates.from_numpy(np.zeros((*self.grid_size, 1), dtype=self._np_dtype))
        self.energy_density.from_numpy(np.zeros(self.grid_size, dtype=self._np_dtype))

    def _seed_owned_front(self) -> None:
        """Seed the tanh front on the owned planes of a slab from global x indices.

        The profile is evaluated in f64 exactly as the serial path does, then cast, so each
        owned cell gets the serial value. Only the owned 1-D profile is staged on the host.
        Ghost planes start at zero and are filled by the first halo exchange.
        """
        grid = self._slab
        x = np.arange(grid.owned_start, grid.owned_stop, dtype=np.float64) * self.dx
        x_center = 0.5 * (self.global_size[0] - 1) * self.dx
        profile = 0.5 * (1.0 + np.tanh((x - x_center) / (2.0 * self.delta)))
        self.phis.fill(0.0)
        self.phis_rates.fill(0.0)
        self.energy_density.fill(0.0)
        self._seed_x_profile(profile.astype(self._np_dtype), grid.owned_storage[0])

    @ti.kernel
    def _seed_x_profile(self, profile: ti.types.ndarray(), x_lo: ti.i32):
        for I in ti.grouped(self.phis):
            if I[0] >= x_lo and I[0] < x_lo + profile.shape[0]:
                self.phis[I][0] = profile[I[0] - x_lo]

    @ti.kernel
    def compute_phi_rate(self):
        """``∂φ/∂t = Lκ∇²φ - L W g'(φ) - L Δf p'(φ)`` and the energy density at every cell.

        2-D uses the Karma-compact 9-point Laplacian, 3-D the isotropic 19-point one.
        """
        for I in ti.grouped(self.phis):
            self._phi_rate_cell(I, False)

    @ti.kernel
    def compute_phi_rate_owned(self, x_lo: ti.i32, x_hi: ti.i32):
        """:meth:`compute_phi_rate` on the storage planes ``[x_lo, x_hi)`` of a slab."""
        if ti.static(self.dims == 2):
            for i, j in ti.ndrange((x_lo, x_hi), self.grid_size[1]):
                self._phi_rate_cell(ti.Vector([i, j]), False)
        else:
            for i, j, k in ti.ndrange((x_lo, x_hi), self.grid_size[1], self.grid_size[2]):
                self._phi_rate_cell(ti.Vector([i, j, k]), False)

    @ti.kernel
    def _compute_phi_rate_only(self, x_lo: ti.i32, x_hi: ti.i32):
        """:meth:`compute_phi_rate` on the planes ``[x_lo, x_hi)`` without the energy density."""
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self.grid_size[1:])):
            self._phi_rate_cell(I, True)

    @ti.func
    def _phi_rate_cell(self, I, rates_only: ti.template()):
        """Rate of cell ``I`` (storage index) and, unless ``rates_only``, its energy density."""
        phi = self.phis[I][0]
        # Hoisted: Taichi scopes names assigned inside a (static) branch.
        lap0 = phi * 0.0
        if ti.static(self.dims == 2):
            lap0 = iso_laplacian_compact_karma(self.phis, I, self._phis_map, self.dx, 0)
        else:
            lap0 = iso_laplacian_19pt_3d(self.phis, I, self._phis_map, self.dx, 0)

        g_prime = 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi)
        p_prime = 6.0 * phi * (1.0 - phi)
        effective_delta_f = self.delta_f
        if ti.static(self.has_mechanical_driving_force):
            effective_delta_f += ti.static(self.mechanical_driving_force.delta_f(1, 0))[I]
        dF_dphi = self.W * g_prime - self.kappa * lap0 + effective_delta_f * p_prime
        self.phis_rates[I][0] = -self.L * dF_dphi

        if ti.static(not rates_only):
            # Neumann boundary cells see an O(dx) one-sided normal gradient through the clamped
            # map, so energy_density is approximate there; the dynamics are unaffected.
            grad_mag_sq = phi * 0.0
            if ti.static(self.dims == 2):
                grad0 = gradient_3pt_2d(self.phis, I, self._phis_map, self.dx, 0)
                grad_mag_sq = grad0[0] ** 2 + grad0[1] ** 2
            else:
                grad0 = gradient_3pt_3d_component(self.phis, I, self._phis_map, self.dx, 0)
                grad_mag_sq = grad0[0] ** 2 + grad0[1] ** 2 + grad0[2] ** 2
            g_val = (phi**2) * (1.0 - phi) ** 2
            p_val = (phi**2) * (3.0 - 2.0 * phi)
            self.energy_density[I] = (
                self.W * g_val + 0.5 * self.kappa * grad_mag_sq + effective_delta_f * p_val
            )

    @ti.kernel
    def advance_phi(self):
        """Forward-Euler advance of φ."""
        for I in ti.grouped(self.phis):
            self.phis[I][0] = self._integrator.apply_inline(
                self.phis[I][0], self.phis_rates[I][0], self.dt[None]
            )

    @ti.kernel
    def advance_phi_owned(self, x_lo: ti.i32, x_hi: ti.i32):
        """:meth:`advance_phi` on the storage planes ``[x_lo, x_hi)`` of a slab."""
        if ti.static(self.dims == 2):
            for i, j in ti.ndrange((x_lo, x_hi), self.grid_size[1]):
                self.phis[i, j][0] = self._integrator.apply_inline(
                    self.phis[i, j][0], self.phis_rates[i, j][0], self.dt[None]
                )
        else:
            for i, j, k in ti.ndrange((x_lo, x_hi), self.grid_size[1], self.grid_size[2]):
                self.phis[i, j, k][0] = self._integrator.apply_inline(
                    self.phis[i, j, k][0], self.phis_rates[i, j, k][0], self.dt[None]
                )

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        """Return the two real Allen-Cahn stages for an explicit step.

        The rate stage reads ``phis`` one plane away (``pre_advance_halos``, ``halo_depths``);
        on a slab both stages run on the owned planes only. The residual stage leaves out the
        energy density, the same kernel serially and on a slab.
        """
        x_range = (0, self.grid_size[0])
        if self._slab is None:
            rate, advance = self.compute_phi_rate, self.advance_phi
        else:
            x_range = self._slab.owned_storage
            rate = partial(self.compute_phi_rate_owned, *x_range)
            advance = partial(self.advance_phi_owned, *x_range)
        return ExplicitFDStepPlan(
            pre_advance=(rate,),
            advance=advance,
            pre_advance_halos=(("phis",),),
            halo_depths={"phis": 1},
            residual_stages=(partial(self._compute_phi_rate_only, *x_range),),
        )

    def boundary_state_fields(self) -> dict[str, object]:
        """Return the physical model fields addressable by boundary plans."""
        return {"phis": self.phis}

    def restart_fields(self) -> dict[str, object]:
        """The state a step starts from; every other field is computed from it in the step."""
        return {"phis": self.phis}

    def _ensure_eval_fields(self) -> None:
        if self._eval_ready:
            return
        dtype = self.dtype
        fb = ti.FieldsBuilder()
        self._eval_phi = ti.field(dtype)
        self._eval_lap = ti.field(dtype)
        self._eval_scalar = ti.field(dtype)
        self._eval_phi_out = ti.field(dtype)
        for _f in (self._eval_phi, self._eval_lap, self._eval_scalar, self._eval_phi_out):
            fb.place(_f)
        self._eval_snode_tree = finalize_tree(fb)
        self._eval_ready = True

    @ti.kernel
    def _drive_free_energy(self):
        phi = self._eval_phi[None]
        g_val = (phi**2) * (1.0 - phi) ** 2
        self._eval_scalar[None] = self.W * g_val

    @ti.kernel
    def _drive_functional_derivative(self):
        phi = self._eval_phi[None]
        g_prime = 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi)
        self._eval_scalar[None] = self.W * g_prime - self.kappa * self._eval_lap[None]

    @ti.kernel
    def _drive_gibbs_project(self):
        phi = self._eval_phi[None]
        self._eval_phi_out[None] = ti.min(ti.max(phi, 0.0), 1.0)

    def free_energy(self, phis, c_i, T):
        """Bulk density ``W·g(φ)`` at a point; ``c_i`` and ``T`` are ignored, no gradient term."""
        del c_i, T
        self._ensure_eval_fields()
        self._eval_phi[None] = float(np.asarray(phis, dtype=self._np_dtype).reshape(-1)[0])
        self._drive_free_energy()
        return float(self._eval_scalar[None])

    def gibbs_simplex_project(self, phis, M):
        """Clip φ to ``[0, 1]``; ``M`` is ignored."""
        del M
        self._ensure_eval_fields()
        self._eval_phi[None] = float(np.asarray(phis, dtype=self._np_dtype).reshape(-1)[0])
        self._drive_gibbs_project()
        return np.array([float(self._eval_phi_out[None])], dtype=self._np_dtype)

    def functional_derivative_F_phi(self, phis, lap_i, phase_idx):
        """``W·g'(φ) - κ·lap`` without the Δf tilt; ``phase_idx`` must be 0."""
        if int(phase_idx) != 0:
            raise ValueError(
                "BinaryAllenCahn is a single order-parameter model "
                f"(n_phases=1); phase_idx must be 0, got {phase_idx!r}."
            )
        self._ensure_eval_fields()
        self._eval_phi[None] = float(np.asarray(phis, dtype=self._np_dtype).reshape(-1)[0])
        self._eval_lap[None] = float(np.asarray(lap_i, dtype=self._np_dtype).reshape(-1)[0])
        self._drive_functional_derivative()
        return float(self._eval_scalar[None])

    def _ensure_imex_fields(self) -> None:
        """Lazily allocate the scalar IMEX state and rate fields in their own SNode tree."""
        if getattr(self, "_imex_ready", False):
            return
        axes = ti.ij if self.dims == 2 else ti.ijk
        fb = ti.FieldsBuilder()
        self._imex_phi = ti.field(self.dtype)
        self._imex_rate = ti.field(self.dtype)
        fb.dense(axes, self.grid_size).place(self._imex_phi, self._imex_rate)
        self._imex_snode_tree = finalize_tree(fb)
        self._imex_ready = True

    def imex_split(self) -> dict:
        """Return the scalar IMEX split consumed by ``ImexFDStrategy``.

        The stiff term ``Lκ∇²φ`` (``stiff_coeff = L·κ``) is implicit; ``rate_callback`` returns
        the explicit forcing ``L(-W g'(φ) - Δf p'(φ))``. ``state`` is re-seeded on device from
        ``phis``; the strategy must call ``state_sync`` after every step, before anything reads
        ``phis``. ``bc`` is metadata only. The IMEX operator uses the 5-point Laplacian, the
        explicit kernel the Karma-compact one; they coincide on fields uniform along one axis.
        """
        self._ensure_imex_fields()
        self._imex_seed_kernel()
        return {
            "state": self._imex_phi,
            "dims": self.grid_size,
            "dx": self.dx,
            "stiff_coeff": self.L * self.kappa,
            "bc": self.bc,
            "rate_callback": self._imex_explicit_rate,
            "state_sync": self.imex_sync_to_phis,
        }

    @ti.kernel
    def _imex_seed_kernel(self):
        """Copy ``phis[I][0]`` into ``_imex_phi[I]`` on device."""
        for I in ti.grouped(self._imex_phi):
            self._imex_phi[I] = self.phis[I][0]

    @ti.kernel
    def _imex_sync_kernel(self):
        """Copy ``_imex_phi[I]`` into ``phis[I][0]`` on device."""
        for I in ti.grouped(self._imex_phi):
            self.phis[I][0] = self._imex_phi[I]

    def imex_sync_to_phis(self) -> None:
        """Copy the IMEX solve state into ``phis[..., 0]`` on device.

        Raises:
            RuntimeError: called before :meth:`imex_split`.
        """
        if not getattr(self, "_imex_ready", False):
            raise RuntimeError(
                "BinaryAllenCahn.imex_sync_to_phis called before the IMEX solve "
                "state exists; call imex_split() first (it allocates and seeds "
                "_imex_phi on device)."
            )
        self._imex_sync_kernel()

    def floating_fields(self) -> dict:
        """Return the IMEX fields for the precision check once allocated, else ``{}``."""
        if not getattr(self, "_imex_ready", False):
            return {}
        prefix = "tipf.Models.binary_ac.BinaryAllenCahn"
        return {
            f"{prefix}._imex_phi": self._imex_phi,
            f"{prefix}._imex_rate": self._imex_rate,
        }

    def _imex_explicit_rate(self, state):
        """Explicit IMEX forcing at φⁿ; ``state`` must be ``self._imex_phi``."""
        if state is not self._imex_phi:
            raise ValueError(
                "BinaryAllenCahn._imex_explicit_rate expects the IMEX integrator to "
                "advance the same scalar field imex_split() returned as 'state' "
                "(self._imex_phi); got a different field."
            )
        self._imex_explicit_rate_kernel()
        return self._imex_rate

    @ti.kernel
    def _imex_explicit_rate_kernel(self):
        """Write ``L(-W g'(φ) - Δf p'(φ))`` into ``_imex_rate``."""
        for I in ti.grouped(self._imex_phi):
            phi = self._imex_phi[I]
            g_prime = 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi)
            p_prime = 6.0 * phi * (1.0 - phi)
            effective_delta_f = self.delta_f
            if ti.static(self.has_mechanical_driving_force):
                effective_delta_f += ti.static(self.mechanical_driving_force.delta_f(1, 0))[I]
            self._imex_rate[I] = self.L * (-self.W * g_prime - effective_delta_f * p_prime)


__all__ = ["BinaryAllenCahn"]
