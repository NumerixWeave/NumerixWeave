"""KKSModel: N-phase KKS Allen-Cahn phase field with species diffusion (``multiphase_kks``).

Four explicit-FD stages (``compute_primary_terms`` -> ``compute_phi_rate`` -> ``advance_phi``
-> ``compute_c``) run by ``ExplicitFDStrategy``, plus single-cell protocol wrappers over
ticonstit's ``KKSCouplingPhysics``. The anti-trapping current is stored in
``antitrapping_current``; ``antitrapping`` is the protocol method.

Every grid kernel loops over the owned cells, whose x storage range is a runtime kernel
argument: the whole grid on a serial grid, the owned planes on an x-slab
(:class:`~tipf.grid.slab_grid.SlabGrid`). Fields have the grid's storage shape; physics and
the initial condition use global indices.
"""

# No `from __future__ import annotations`: the owned-range kernels take typed runtime
# arguments, which Taichi 1.7.4 reads as live annotations.

import functools
import math
import os

import numpy as np
import taichi as ti

from ticonstit.Microstructure.anisotropy import (
    AnisotropyKernel,
    CubicAnisotropy,
    IsotropicAnisotropy,
)
from ticonstit.Microstructure.multiphase.kks_coupling import KKSCouplingPhysics
from tipf.bcs.runtime import BoundaryPlan
from tipf.grid.slab_grid import is_slab_grid
from tipf.initialization.cases import InitialConditionRegistry
from tipf.Models.contracts import ExplicitFDStepPlan, MechanicalDrivingForce
from tipf.stencils.divergence import (
    antitrapping_face_divergence_2d_row,
    antitrapping_face_divergence_3d_row,
)
from tipf.stencils.gradient import (
    gradient_3pt_2d,
    gradient_3pt_2d_one_sided_on_dirichlet,
    gradient_3pt_3d_component,
)
from tipf.stencils.iso_divergence import (
    iso_divergence_on_gradient_19pt_3d,
    iso_divergence_on_gradient_compact_karma,
)
from tipf.stencils.laplacian import iso_laplacian_19pt_3d, iso_laplacian_compact_karma
from tisolvers.utils.snode_trees import finalize_tree


def _kks_boundary_plan(grid, boundary_plan):
    """Validate that the injected compiled boundary plan belongs to ``grid``."""
    if not isinstance(boundary_plan, BoundaryPlan):
        raise TypeError(
            "KKSModel requires boundary_plan=BoundaryPlan.compile(BCConfig(...), "
            "(BoundaryFieldSpec('phis', n_phases), BoundaryFieldSpec('c', n_species)), "
            f"grid, dtype); got {type(boundary_plan).__name__}. The pre-release "
            "boundary_plan=None fallback that read dictionary['Boundary_conditions'] "
            "was removed."
        )
    if boundary_plan.grid is not grid:
        raise ValueError(
            "KKSModel boundary_plan was compiled for a different grid object; "
            "compile it with the exact grid passed to the model constructor."
        )
    return boundary_plan


@ti.data_oriented
class KKSModel:
    """N-phase KKS Allen-Cahn model with phase-resolved species concentrations.

    Implements ``MultiphaseNonConservedPF`` and ``ConcentrationCouplingMixin``. The per-cell
    partition Newton (``KKSCouplingPhysics.Newton``) is a pointwise constitutive-style solve,
    like a return map, and stays in the model; any field-level implicit solve must come from
    tisolvers (INV-IMP-4). Inputs come from the legacy flat dict, nondimensionalized by
    ``time_factor``, ``length_factor`` and ``energy_factor``. ``boundary_plan`` must define
    ``phis`` and ``c`` neighbor maps; anisotropy uses the ticonstit ``AnisotropyKernel`` ABC.
    """

    def __init__(
        self,
        dictionary,
        grid,
        folder_path,
        dtype,
        anisotropy: AnisotropyKernel | None = None,
        mechanical_driving_force: MechanicalDrivingForce | None = None,
        *,
        boundary_plan: BoundaryPlan,
        clamp_dt: tuple[str, ...] = ("phi", "c"),
    ):
        self.dtype = dtype
        self.path = folder_path
        # Which explicit stability limits ``initialize`` applies to ``dt``: "phi" (the two
        # phase-field limits) and "c" (the diffusion limit ``dt_c``). A strategy that owns the
        # stability of a field passes a subset; ``dt_c`` is reported either way (issue #977).
        unknown = set(clamp_dt) - {"phi", "c"}
        if unknown:
            raise ValueError(f"KKSModel clamp_dt accepts 'phi' and 'c'; got {sorted(unknown)}.")
        self.clamp_dt = tuple(clamp_dt)
        self._clamp_phi = "phi" in self.clamp_dt
        self._clamp_c = "c" in self.clamp_dt
        self.dictionary = dictionary
        self.Initialization_case = dictionary["Initialization_case"]
        self.phases = dictionary["number_of_phases"]
        self.n_phases = self.phases
        self.species = dictionary["number_of_species"]
        self.n_species = self.species
        # SimConfig admits only stencil 3, but a hand-built legacy dict can still build a wider grid.
        if int(grid.stencil) != 3:
            raise ValueError(
                "KKSModel requires a 3-point neighbor map (grid.stencil == 3): "
                "its dispatched stencils index a 3-wide map with center index 1 and "
                f"would silently misread a wider map; got stencil={grid.stencil!r}."
            )
        self.compiled_boundary_plan = _kks_boundary_plan(grid, boundary_plan)
        # Phase terms read the phis map, species transport the c map; mixing them changes physics.
        try:
            self._phis_map = self.compiled_boundary_plan.neighbor_map("phis").field
        except KeyError as exc:
            raise ValueError(
                "KKSModel requires a compiled 'phis' boundary neighbor map; the "
                "injected BoundaryPlan does not define one."
            ) from exc
        try:
            self._c_map = self.compiled_boundary_plan.neighbor_map("c").field
        except KeyError as exc:
            raise ValueError(
                "KKSModel species transport requires a compiled 'c' boundary "
                "neighbor map; the injected BoundaryPlan does not define one. "
                "Compile the plan with a 'c' BoundaryFieldSpec so concentration "
                "transport uses its own topology, never the phis map."
            ) from exc

        self.t_f = dictionary["time_factor"]  # [s]
        self.x_f = dictionary["length_factor"]  # [m]
        self.e_f = dictionary["energy_factor"]  # [J/m^3]

        self.dt = ti.field(dtype, shape=())
        # Explicit c-diffusion limit, written by ``initialize`` in the dt field's dtype so
        # a clamped dt compares equal to it.
        self._dt_c = ti.field(dtype, shape=())
        # Numerator of the driving-force limit, ``0.025 dx``, in the working dtype: a 0-D field
        # rather than a kernel argument, since Metal compiles no f64 argument (tipf.backend).
        self._reaction_scale = ti.field(dtype, shape=())
        # Bit k set: the k-th entry of _STATE_FIELDS holds an inadmissible value.
        self._nonfinite_mask = ti.field(ti.i32, shape=())
        self.dx = dictionary["space_step"] / self.x_f  # dimensionless
        self.dims = dictionary["dimensions"]
        if self.dims != len(grid.d_size):
            raise ValueError(
                f"KKSModel dimensions={self.dims} does not match the "
                f"{len(grid.d_size)}-D grid passed to the constructor."
            )
        self.grid = grid
        # Storage shape of every grid field: the whole grid serially, the padded slab on a
        # SlabGrid. ``global_size`` is the whole grid either way; the initial condition reads it.
        self.grid_size = tuple(grid.d_size)
        self._slab = grid if is_slab_grid(grid) else None
        if self._slab is None:
            self.global_size = self.grid_size
            # Owned storage x range [lo, hi) and the global x of storage plane 0.
            self._owned = (0, self.grid_size[0])
            self._x_shift = 0
        else:
            self.global_size = tuple(grid.global_size)
            self._owned = tuple(grid.owned_storage)
            self._x_shift = grid.owned_start - grid.halo
        self._transverse = self.grid_size[1:]
        # Activity gate and phis snapshot frozen at the start of an implicit step (#977 item 6).
        self._phi_gate = ti.field(ti.i32, shape=self.grid_size)
        self._phi_ref = ti.Vector.field(self.phases, dtype, shape=self.grid_size)

        self.eps = (
            (4 / ti.pow(ti.math.pi, 2)) * self.dx * dictionary["number_of_cells_in_the_interface"]
        )
        self.gas_constant = dictionary["gas_constant"]  # [J/(mol K)]
        self.molar_volume = dictionary["molar_volume"]  # [m^3/mol]
        self.Tm_pure = dictionary["solvent_melting_temp"]  # [K]
        # Uniform initial temperature [K]; 900 K when the legacy key is absent.
        self.T0 = float(dictionary.get("temperature", 900.0))
        self.R = self.gas_constant / (self.e_f * ti.pow(self.x_f, 3))
        self.Vm = self.molar_volume / ti.pow(self.x_f, 3)

        self.vector_type_phases = ti.types.vector(self.phases, dtype)
        self.vector_type_species = ti.types.vector(self.species, dtype)
        self.matrix_type = ti.types.matrix(self.phases, self.phases, dtype)
        self.phases_species_matrix_type = ti.types.matrix(self.phases, self.species, self.dtype)
        self.matrix_type_phases_gradient = ti.types.matrix(self.phases, self.dims, self.dtype)
        diffusion_matrix_type = ti.types.matrix(self.species, (self.phases * self.species), dtype)

        # Dimensionless pair matrices: g interface energy, M mobility, k gradient coefficient,
        # omega multi-obstacle barrier.
        self.g_ij = self.matrix_type(0.0)
        self.M_ij = self.matrix_type(0.0)
        self.k_ij = self.matrix_type(0.0)
        self.omega_ij = self.matrix_type(0.0)

        self.D_alpha_ij = diffusion_matrix_type(0.0)
        self.slope_alpha_i = self.phases_species_matrix_type(0.0)

        for alpha in ti.static(range(self.phases)):
            for row in range(self.species):
                for col in range(self.species):
                    diffusion_ij = dictionary[
                        "diffusion_phase_"
                        + str(alpha + 1)
                        + "_species_"
                        + str(row + 1)
                        + str(col + 1)
                    ]  # [m^2/s]
                    self.D_alpha_ij[row, alpha * self.species + col] = diffusion_ij * (
                        self.t_f / ti.pow(self.x_f, 2)
                    )
        for alpha, i in ti.static(ti.ndrange(self.phases, self.species)):
            self.slope_alpha_i[alpha, i] = dictionary[
                "slope_phase_" + str(alpha + 1) + "_specie_" + str(i + 1)
            ]  # [K]

        for i in range(self.phases):
            for j in range(i + 1, self.phases):
                gamma_ij = dictionary["interface_energy_" + str(i + 1) + str(j + 1)]  # [J/m^2]
                mobility_ij = dictionary["mobility_" + str(i + 1) + str(j + 1)]  # [m^4/(J s)]
                self.g_ij[i, j] = gamma_ij / (self.e_f * self.x_f)
                self.g_ij[j, i] = self.g_ij[i, j]
                self.M_ij[i, j] = mobility_ij * (self.e_f * self.t_f / self.x_f)
                self.M_ij[j, i] = self.M_ij[i, j]
                self.k_ij[i, j] = self.eps * self.g_ij[i, j]
                self.k_ij[j, i] = self.k_ij[i, j]
                self.omega_ij[i, j] = (16 / ti.pow(ti.math.pi, 2)) * (self.g_ij[i, j] / self.eps)
                self.omega_ij[j, i] = self.omega_ij[i, j]

        # Diagonal of M_ij holds the row sum.
        for i in range(self.phases):
            self.M_ij[i, i] = self.M_ij[i, :].sum()

        self.iterations = dictionary["Newton_solve_iterations"]
        self.tol_norm = dictionary["Newton_norm_tolarence"]  # sic: legacy key spelling
        self.tol_res = dictionary["Newton_res_tolarence"]

        # Mobility correction: Steinbach, Phase-field models in materials science (2009).
        self.Mobility_correction_phases_ij = self.matrix_type(0.0)
        for i in range(self.phases):
            for j in range(i + 1, self.phases):
                mobility_cor_ij = dictionary[
                    "Mobility_correction_phases_" + str(i + 1) + str(j + 1)
                ]
                self.Mobility_correction_phases_ij[i, j] = mobility_cor_ij
                self.Mobility_correction_phases_ij[j, i] = mobility_cor_ij

        self.Antitrapping_correction_phases_ij = self.matrix_type(0.0)
        for i in range(self.phases):
            for j in range(i + 1, self.phases):
                antitrapping_cor_ij = dictionary[
                    "Antitrapping_correction_phases_" + str(i + 1) + str(j + 1)
                ]
                self.Antitrapping_correction_phases_ij[i, j] = antitrapping_cor_ij
                self.Antitrapping_correction_phases_ij[j, i] = antitrapping_cor_ij

        # Axes with a Dirichlet face of phis; the pair fields need the true gradient there.
        kinds = self.compiled_boundary_plan.face_codes("phis")
        self._phis_x_dirichlet = "dirichlet" in kinds[:2]
        self._phis_y_dirichlet = "dirichlet" in kinds[2:4]
        # Phase gradient/divergence callables for the cubic-anisotropy path; both read the phis map.
        self.multiphase_fun = KKSCouplingPhysics(
            Driving_force_function=None,  # built-in binary-dilute form
            gradient=self._phase_gradient,
            divergence=self._phase_divergence,
            nphases=self.phases,
            n_species=self.species,
            k_ij=self.k_ij,
            omega_ij=self.omega_ij,
            M_ij=self.M_ij,
            D_alpha_ij=self.D_alpha_ij,
            slope_alpha_i=self.slope_alpha_i,
            Tm_pure=self.Tm_pure,
            eps=self.eps,
            Mobility_correction_phases_ij=self.Mobility_correction_phases_ij,
            Antitrapping_correction_phases_ij=self.Antitrapping_correction_phases_ij,
            dims=self.dims,
            dtype=self.dtype,
            R=self.R,
            Vm=self.Vm,
            max_iter=self.iterations,
            tol_norm=self.tol_norm,
            tol_res=self.tol_res,
        )
        self.Newton = self.multiphase_fun.Newton
        self.Driving_force = self.multiphase_fun.Driving_force
        self.Energy_density = self.multiphase_fun.Energy_density

        self.anisotropy = anisotropy if anisotropy is not None else IsotropicAnisotropy()
        self.mechanical_driving_force = mechanical_driving_force
        self.has_mechanical_driving_force = mechanical_driving_force is not None
        self.anisotropy.bind(
            grid_size=self.grid_size,
            dims=self.dims,
            phases=self.phases,
            dtype=self.dtype,
            multiphase_fun=self.multiphase_fun,
        )

        initialize_case = InitialConditionRegistry(self.eps, self.global_size)
        self.initial_case_function = getattr(
            initialize_case, dictionary["Initialization_case"], None
        )

        self.phis = ti.Vector.field(self.phases, dtype, shape=self.grid_size)
        self.phis_rates = ti.Vector.field(self.phases, dtype, shape=self.grid_size)
        self.c = ti.Vector.field(self.species, dtype, shape=self.grid_size)
        self.c_i = ti.Matrix.field(
            self.phases, self.species, dtype, shape=self.grid_size
        )  # [phase, species]
        # Named so that ``antitrapping`` stays free for the protocol method.
        self.antitrapping_current = ti.Matrix.field(
            self.species, self.dims, dtype, shape=self.grid_size
        )  # [species, dim]
        self.T = ti.field(dtype, shape=self.grid_size)
        # Explicit species rate and the linearised effective diffusivity of species 0, used by
        # the linearly implicit concentration update (issue #977).
        self.c_rate = ti.Vector.field(self.species, dtype, shape=self.grid_size)
        self.D_eff = ti.field(dtype, shape=self.grid_size)
        self.D_phi_i = ti.Matrix.field(self.species, self.species, dtype)
        if self.dims == 3:
            self.space_field = ti.root.dense(
                ti.ijk, (self.grid_size[0], self.grid_size[1], self.grid_size[2])
            )
        elif self.dims == 2:
            self.space_field = ti.root.dense(ti.ij, (self.grid_size[0], self.grid_size[1]))
        self.space_field.dense(ti.l, self.phases).place(self.D_phi_i)

        self.energy_density = ti.field(dtype, shape=self.grid_size)
        # Cache the corrected mobility per cell: more memory, less recomputation.
        self.Mob_flag = True
        if ti.static(self.Mob_flag):
            self.M_field = ti.Matrix.field(self.phases, self.phases, dtype, shape=self.grid_size)

        if not os.path.exists(self.path):
            os.makedirs(self.path)

        self._np_dtype = np.float64 if self.dtype == ti.f64 else np.float32
        self._eval_ready = False

        # Captured at compile time; ExplicitFDStrategy overrides it before each step, see
        # lesson L025. Local import avoids a tipf.Models/integrators cycle.
        from tipf.integrators import ForwardEulerIntegrator

        self._integrator = ForwardEulerIntegrator()

        self.boundary = self.compiled_boundary_plan.bind(self.boundary_state_fields())
        self.neighbor_maps = {
            name: self.boundary.neighbor_map(name) for name in self.boundary_state_fields()
        }

        self.initialize()
        self.boundary.initial_writeback()

    # Rank-dispatched phase stencils on the phis map; results are hoisted because Taichi
    # scopes names per static branch.

    @ti.func
    def _phase_gradient(self, input_var: ti.template(), I, i: ti.template()):
        grad = ti.Vector.zero(self.dtype, self.dims)
        if ti.static(self.dims == 2):
            grad = gradient_3pt_2d(input_var, I, self._phis_map, self.dx, i)
        else:
            grad = gradient_3pt_3d_component(input_var, I, self._phis_map, self.dx, i)
        return grad

    @ti.func
    def _pair_field_gradient(self, input_var: ti.template(), I, i: ti.template()):
        """Phase gradient of the pair fields: :meth:`_phase_gradient` except on Dirichlet planes.

        The map reflects past a Dirichlet plane, so the centred normal derivative is 0 on it.
        The rates of that plane are overwritten, but the next plane differentiates its pair
        fields. ``phis`` is uniform along the plane, so the gradient is normal to it: any nonzero
        difference gives the exact ``a_ab``, and the normal part of ``anisotropy_term``, the only
        one read, is 0. A first-order difference is therefore enough and needs no second plane.
        """
        grad = ti.Vector.zero(self.dtype, self.dims)
        if ti.static(self.dims == 2):
            grad = gradient_3pt_2d_one_sided_on_dirichlet(
                input_var,
                I,
                self._phis_map,
                self.dx,
                i,
                self._phis_x_dirichlet,
                self._phis_y_dirichlet,
            )
        else:
            grad = self._phase_gradient(input_var, I, i)
        return grad

    @ti.func
    def _phase_divergence(self, input_var: ti.template(), I, i: ti.template()):
        """Divergence of ``anisotropy_term``, with no flux through a Neumann face of phis.

        The wall is a mirror: the normal component of the flux changes sign across it, and the
        crystal behind it is the mirrored one (angle ``-angle_deg``). ``a_ab`` is even, so the
        clamped map is right for its gradient.
        """
        div = ti.cast(0.0, self.dtype)
        if ti.static(self.dims == 2):
            div = antitrapping_face_divergence_2d_row(input_var, I, self._phis_map, self.dx, i)
        else:
            div = antitrapping_face_divergence_3d_row(input_var, I, self._phis_map, self.dx, i)
        return div

    def initialize(self):
        """Seed the initial state on the owned cells and set ``dt`` and ``dt_c``.

        ``dt`` is the MIN of ``time_step / t_f`` and the enabled limits (``clamp_dt``) over the
        owned cells. On a slab the cells are those of one rank only, so the distributed
        manager takes the MIN over the ranks afterwards (``timestep_fields``). Ghost and
        padding planes keep zero until the first halo exchange.

        The limits that depend on constants only (``time_step / t_f``, the gradient limit
        ``dx**2 / (16 max g M)`` and ``dt_c = dx**2 / (2 dims D_max)``) are evaluated here in
        Python f64 and stored in the working dtype; the driving-force limit
        ``0.025 dx / max(M |df|)`` is reduced per cell in the working dtype, with ``0.025 dx``
        likewise computed in Python f64 and stored in a 0-D field of the working dtype. A
        Python float inside a kernel is a literal of Taichi's ``default_fp``, so evaluating
        them in the kernel would round them to f32 under ``default_fp=f32`` whatever the
        working dtype; an f64 kernel argument would not compile on Metal.
        """
        dx = float(self.dx)
        pairs = [(a, b) for a in range(self.phases) for b in range(a + 1, self.phases)]
        g_times_m_max = max(
            (float(self.g_ij[a, b]) * float(self.M_ij[a, b]) for a, b in pairs), default=0.0
        )
        d_max = float(np.max(self.D_alpha_ij.to_numpy()))
        dt_c = dx**2 / (2 * self.dims * d_max)
        dt = float(self.dictionary["time_step"]) / float(self.t_f)
        if self._clamp_phi and g_times_m_max > 0.0:
            dt = min(dt, dx**2 / (16 * g_times_m_max))
        if self._clamp_c:
            dt = min(dt, dt_c)
        self.dt[None] = dt
        self._dt_c[None] = dt_c
        self._reaction_scale[None] = 0.025 * dx
        self._initialize(*self._owned, self._x_shift)

    @ti.kernel
    def _initialize(self, x_lo: ti.i32, x_hi: ti.i32, x_shift: ti.i32):
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            # The initial case is evaluated at the cell's global index.
            gI = I
            if ti.static(self.dims == 2):
                gI = ti.Vector([I[0] + x_shift, I[1]])
            else:
                gI = ti.Vector([I[0] + x_shift, I[1], I[2]])

            self.T[I] = self.T0
            c_i_eq = self.multiphase_fun.Equilibrium_concentration(self.T[I])

            # Local copies of the matrix cells; each cell is stored once, as a whole.
            phi = self.phis[I]
            c = self.c[I]
            c_i = self.c_i[I]
            phi[0], phi[1], phi[2], c[0] = self.initial_case_function(phi, c, c_i_eq, gI)
            # A case's closure phase ``1 - (phi_0 + phi_1)`` comes out -ulp where the tanh
            # profiles saturate and the backend reassociates the sum (CUDA, CASE_5), and the
            # pair weights take sqrt(phi_a * phi_b). Clamp every phase at 0; no renormalisation:
            # the clamped amount (2**-54 seen) is below half an ulp of 1, so the f64 sum stays 1.
            # see lesson L20261105-behz.
            for i in ti.static(range(self.phases)):
                phi[i] = ti.max(phi[i], 0.0)

            c_i[2, 0] = c_i_eq[2, 0] + 0.002
            c_i[0, 0] = c_i_eq[0, 0] - 0.001
            c_i[1, 0] = c_i_eq[1, 0] - 0.001

            self.phis[I] = phi
            self.c[I] = c
            self.c_i[I] = c_i
            self.phis_rates[I] = self.vector_type_phases(0.0)

            # Typed seed: a bare 0.0 is default_fp-typed.
            M_times_D_max = ti.cast(0.0, self.dtype)
            for alpha in ti.static(range(self.phases)):
                for beta in ti.static(range(alpha + 1, self.phases)):
                    driving_force = self.Driving_force(self.T[I], c_i, c_i_eq, alpha, beta)
                    if ti.static(self.has_mechanical_driving_force):
                        driving_force += ti.static(
                            self.mechanical_driving_force.delta_f(alpha, beta)
                        )[I]
                    M_times_D = (self.M_ij[alpha, beta]) * ti.abs(driving_force)
                    cond = M_times_D > M_times_D_max
                    M_times_D_max = ti.select(cond, M_times_D, M_times_D_max)

            # Parallel loop: a plain read-compare-write on the 0-D dt would race.
            if ti.static(self._clamp_phi):
                ti.atomic_min(self.dt[None], self._reaction_scale[None] / M_times_D_max)

    @ti.func
    def _partition_cell(self, I):
        """Per-cell KKS partition Newton of every species: ``c_i[I]`` from ``(T, c, phis)``."""
        c_i_eq = self.multiphase_fun.Equilibrium_concentration(self.T[I])

        # Local copies: a kernel reads and writes a matrix cell as a whole, never one component
        # of it beside the whole. The solve of a species sees the update of the ones before it.
        m = self.c_i[I]
        c = self.c[I]
        newton_concentrations = self.vector_type_phases(0.0)
        for j in range(self.species):
            newton_concentrations = self.Newton(self.T[I], c[j], self.phis[I], c_i_eq, m, j)
            for i in range(self.phases):
                m[i, j] = newton_concentrations[i]
        self.c_i[I] = m

    def compute_phase_diffusivity(self):
        """``D_phi_i = D_alpha phi_alpha`` at the current ``phis``, and nothing else."""
        self._compute_phase_diffusivity(*self._owned)

    @ti.kernel
    def _compute_phase_diffusivity(self, x_lo: ti.i32, x_hi: ti.i32):
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            self._phase_diffusivity_cell(I)

    @ti.func
    def _phase_diffusivity_cell(self, I):
        for alpha, row, col in ti.static(ti.ndrange(self.phases, self.species, self.species)):
            self.D_phi_i[I, alpha][row, col] = (
                self.D_alpha_ij[row, alpha * self.species + col] * self.phis[I][alpha]
            )

    def repartition(self):
        """Refresh ``D_alpha phi_alpha`` and re-solve the per-cell partition at the current state.

        The blocks of :meth:`compute_primary_terms` a concentration sub-step needs, so the flux
        coefficient and ``c_i`` stay consistent with the same ``phis``; no ``T`` cooling, no
        anisotropy precompute.
        """
        self._repartition(*self._owned)

    @ti.kernel
    def _repartition(self, x_lo: ti.i32, x_hi: ti.i32):
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            self._phase_diffusivity_cell(I)
            self._partition_cell(I)

    def compute_primary_terms(self):
        """Stage 1: ``D_phi_i = D_alpha phi_alpha`` and the per-cell partition Newton for ``c_i``.

        Pointwise for isotropic models (the partition Newton runs on owned cells only). A
        cubic anisotropy kernel also reads ``phis`` at the axial neighbours here (phis topology)
        and writes its two pair fields, which stage 2 differentiates.
        """
        self._compute_primary_terms(False, *self._owned)

    @ti.kernel
    def _compute_primary_terms(self, rates_only: ti.template(), x_lo: ti.i32, x_hi: ti.i32):
        # rates_only: leave out D_phi_i, which only the concentration update reads.
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            if ti.static(not rates_only):
                self._phase_diffusivity_cell(I)

            # Directional-solidification cooling, only for anisotropy kernels with cool_temperature.
            if ti.static(not isinstance(self.anisotropy, IsotropicAnisotropy)):
                if ti.static(getattr(self.anisotropy, "cool_temperature", False)):
                    self.T[I] -= self.dt[None]

            self._partition_cell(I)

            if ti.static(not isinstance(self.anisotropy, IsotropicAnisotropy)):
                grad_phi_i_aniso = self.matrix_type_phases_gradient(0.0)
                for i in ti.static(range(self.phases)):
                    grad_phi_i_aniso[i, :] = self._pair_field_gradient(self.phis, I, i)
                self.anisotropy.precompute(self.phis[I], grad_phi_i_aniso, I)

    @ti.func
    def _gate_count(self, I, lap_i):
        """Activity gate: the number of phases interior (``0 < phi < 1``) or with a nonzero Laplacian.

        A cell with count 0 is pure bulk and gets zero rates; the obstacle derivative at a pure
        phase is not zero, so this gate, not the potential, decides the bulk.
        """
        count = 0
        for i in range(self.phases):
            if ti.abs(lap_i[i]) > 0 or 0 < self.phis[I][i] < 1:
                count += 1
        return count

    @ti.func
    def _mobility_cell(self, I, c_i_eq):
        """Corrected pair mobility of cell ``I``, modulated by an anisotropy kernel."""
        M = self.multiphase_fun.Mobility_correction(self.T[I], self.c_i[I], c_i_eq)
        if ti.static(not isinstance(self.anisotropy, IsotropicAnisotropy)):
            M = self.anisotropy.modulate_mobility(M, I)
        return M

    @ti.func
    def _phi_rate_cell(self, I, active, pref_phis: ti.template(), rates_only: ti.template()):
        """Rates, energy density, mobility and antitrapping current of cell ``I``.

        ``active``: the gate count, or ``-1`` to evaluate the gate on the current ``phis``.
        ``pref_phis``: the field the pair prefactor ``sqrt(phi_a phi_b)`` reads (``phis``, or the
        step-start snapshot ``_phi_ref`` for the lagged prefactor of the implicit residual).
        ``rates_only``: write ``phis_rates`` and none of the other three.
        """
        lap_i = self.vector_type_phases(0.0)
        grad_phi_i = self.matrix_type_phases_gradient(0.0)
        # The 3-D 19-point Laplacian reduces to the 2-D Karma weights on a z-invariant field.
        for i in ti.static(range(self.phases)):
            if ti.static(self.dims == 2):
                lap_i[i] = iso_laplacian_compact_karma(self.phis, I, self._phis_map, self.dx, i)
            else:
                lap_i[i] = iso_laplacian_19pt_3d(self.phis, I, self._phis_map, self.dx, i)
            # An isotropic rate has no gradient term.
            if ti.static(not rates_only or not isinstance(self.anisotropy, IsotropicAnisotropy)):
                grad_phi_i[i, :] = self._phase_gradient(self.phis, I, i)

        c_i_eq = self.multiphase_fun.Equilibrium_concentration(self.T[I])

        if ti.static(not rates_only):
            self.energy_density[I] = self.Energy_density(
                self.T[I], self.phis[I], grad_phi_i, self.c_i[I], c_i_eq
            )

        M = self.matrix_type(0.0)
        if ti.static(not rates_only):
            M = self._mobility_cell(I, c_i_eq)
            if ti.static(self.Mob_flag):
                self.M_field[I] = M

        # active < 0: evaluate the gate here (explicit path); otherwise it is the count the
        # caller froze at the step start (implicit path, issue #977 item 6).
        count = active
        if active < 0:
            count = self._gate_count(I, lap_i)

        if count > 0:
            pair_forces = self.matrix_type(0.0)
            if ti.static(rates_only):
                # A rate reads the mobility of active cells only. The driving forces come first:
                # the compiler then reuses their logarithms in the branches of the mobility, as
                # it reuses those of the energy density in the full stage.
                for alpha, beta in ti.static(ti.ndrange(self.phases, self.phases)):
                    if ti.static(alpha != beta):
                        pair_forces[alpha, beta] = self.Driving_force(
                            self.T[I], self.c_i[I], c_i_eq, alpha, beta
                        )
                M = self._mobility_cell(I, c_i_eq)
            # Accumulate the rates in a local and store the element once, not
            # `self.phis_rates[I][alpha] +=`: see lesson L502.
            rates = self.vector_type_phases(0.0)
            for alpha in ti.static(range(self.phases)):
                for beta in ti.static(range(self.phases)):
                    cond = alpha == beta
                    driving_force = 0.0
                    if ti.static(alpha != beta):
                        if ti.static(rates_only):
                            driving_force = pair_forces[alpha, beta]
                        else:
                            driving_force = self.Driving_force(
                                self.T[I], self.c_i[I], c_i_eq, alpha, beta
                            )
                        if ti.static(self.has_mechanical_driving_force):
                            driving_force += ti.static(
                                self.mechanical_driving_force.delta_f(alpha, beta)
                            )[I]
                    if ti.static(isinstance(self.anisotropy, IsotropicAnisotropy)):
                        rates[alpha] += ti.select(
                            cond,
                            0,
                            (
                                (-M[alpha, beta] / (self.phases * self.eps))
                                * (
                                    (
                                        self.multiphase_fun.Functional_derivative_F_phi(
                                            self.phis[I], lap_i, alpha
                                        )
                                        - self.multiphase_fun.Functional_derivative_F_phi(
                                            self.phis[I], lap_i, beta
                                        )
                                    )
                                    + self.multiphase_fun.prefactor(
                                        pref_phis[I][alpha], pref_phis[I][beta]
                                    )
                                    * driving_force
                                )
                            ),
                        )
                    else:
                        rates[alpha] += ti.select(
                            cond,
                            0,
                            (
                                (-M[alpha, beta] / (self.phases * self.eps))
                                * (
                                    (
                                        self.anisotropy.func_deriv(self.phis[I], lap_i, alpha, I)
                                        - self.anisotropy.func_deriv(self.phis[I], lap_i, beta, I)
                                    )
                                    + self.multiphase_fun.prefactor(
                                        pref_phis[I][alpha], pref_phis[I][beta]
                                    )
                                    * driving_force
                                    + self.anisotropy.extra_rate_terms(grad_phi_i, I, alpha, beta)
                                )
                            ),
                        )
            self.phis_rates[I] = rates

            if ti.static(not rates_only):
                self.antitrapping_current[I] = self.multiphase_fun.Antitrapping(
                    self.phis[I], self.c_i[I], rates, grad_phi_i
                )

        else:
            self.phis_rates[I] = self.vector_type_phases(0.0)
            if ti.static(not rates_only):
                self.antitrapping_current[I] = 0

    def compute_phi_rate(self):
        """Stage 2: phase rates, energy density, mobility and antitrapping current.

        Reads ``phis`` at neighbouring cells (phis topology); ``T`` and ``c_i`` locally. With a
        cubic anisotropy kernel it also reads the pair fields of stage 1 at the axial neighbours.
        """
        self._compute_phi_rate(*self._owned)

    @ti.kernel
    def _compute_phi_rate(self, x_lo: ti.i32, x_hi: ti.i32):
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            self._phi_rate_cell(I, -1, self.phis, False)

    def freeze_phi_gate(self):
        """Store the activity gate and a copy of ``phis`` for :meth:`compute_phi_rate_implicit`.

        ``ImplicitFDStrategy`` calls it at step start, on ``phi^n``.
        """
        self._freeze_phi_gate(*self._owned)

    @ti.kernel
    def _freeze_phi_gate(self, x_lo: ti.i32, x_hi: ti.i32):
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            lap_i = self.vector_type_phases(0.0)
            for i in ti.static(range(self.phases)):
                if ti.static(self.dims == 2):
                    lap_i[i] = iso_laplacian_compact_karma(self.phis, I, self._phis_map, self.dx, i)
                else:
                    lap_i[i] = iso_laplacian_19pt_3d(self.phis, I, self._phis_map, self.dx, i)
            self._phi_gate[I] = self._gate_count(I, lap_i)
            self._phi_ref[I] = self.phis[I]

    def compute_phi_rate_implicit(
        self, frozen_gate: bool, lagged_prefactor: bool, rates_only: bool = False
    ):
        """``compute_phi_rate`` for the backward-Euler residual (issue #977 item 6).

        ``frozen_gate``: use the gate stored by :meth:`freeze_phi_gate` instead of re-evaluating
        it on the trial ``phis``. The live gate opens in every exactly-pure bulk cell under any
        perturbation, so the residual jumps by ``dt*M*Omega/(N*eps)`` there and the FD Jacobian
        action carries an O(1/eps) error. ``lagged_prefactor``: read ``sqrt(phi_a phi_b)`` from
        the step-start ``phis``; its derivative is unbounded as a phase vanishes, which makes the
        backward-Euler Jacobian singular inside a large step. Both flags off reproduce
        ``compute_phi_rate`` exactly. ``rates_only``: write ``phis_rates`` alone and leave the
        energy density, the stored mobility and the antitrapping current as they are.
        """
        self._compute_phi_rate_implicit(
            bool(frozen_gate), bool(lagged_prefactor), bool(rates_only), *self._owned
        )

    @ti.kernel
    def _compute_phi_rate_implicit(
        self,
        frozen_gate: ti.template(),
        lagged_prefactor: ti.template(),
        rates_only: ti.template(),
        x_lo: ti.i32,
        x_hi: ti.i32,
    ):
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            active = -1
            if ti.static(frozen_gate):
                active = self._phi_gate[I]
            if ti.static(lagged_prefactor):
                self._phi_rate_cell(I, active, self._phi_ref, rates_only)
            else:
                self._phi_rate_cell(I, active, self.phis, rates_only)

    def phi_rate_stage(
        self, *, frozen_gate: bool, lagged_prefactor: bool, rates_only: bool = False
    ):
        """Zero-argument stage that replaces ``compute_phi_rate`` in an implicit step."""
        return functools.partial(
            self.compute_phi_rate_implicit,
            bool(frozen_gate),
            bool(lagged_prefactor),
            rates_only=bool(rates_only),
        )

    def advance_phi(self):
        """Stage 3: forward Euler and the mobility-weighted Gibbs-simplex projection (pointwise)."""
        self._advance_phi(*self._owned)

    @ti.kernel
    def _advance_phi(self, x_lo: ti.i32, x_hi: ti.i32):
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            # Advance and project a local copy and store the cell once.
            phi = self.phis[I]
            rates = self.phis_rates[I]
            for i in range(self.phases):
                # apply_inline is inlined at compile time; see lesson L026.
                phi[i] = self._integrator.apply_inline(phi[i], rates[i], self.dt[None])

            c_i_eq = self.multiphase_fun.Equilibrium_concentration(self.T[I])
            M = self.matrix_type(0.0)
            if ti.static(self.Mob_flag):
                M = self.M_field[I]
            else:
                M = self._mobility_cell(I, c_i_eq)

            self.phis[I] = self.multiphase_fun.M_weighted_gibbs_simplex_multiphase(phi, M)

    @ti.func
    def _c_rate_cell(self, I):
        """Rate of every species at cell ``I``: ``div(sum_alpha D_alpha phi_alpha grad c_alpha) + div J_at``."""
        rate = self.vector_type_species(0.0)
        if ti.static(self.dims == 3):
            # Conservative flux q_i = sum_(alpha,k) D_(alpha,i,k) grad c_(alpha,k) + J_at,i and
            # dc_i/dt = div q_i: on a c:neumann face the total normal flux vanishes, not grad c alone.
            # Static indices avoid Taichi 1.7.4 dynamic matrix indexing.
            for i in ti.static(range(self.species)):
                # Typed seed: a bare 0.0 is default_fp-typed and would demote f64 under default_fp=f32.
                sum_phases = ti.cast(0.0, self.dtype)
                for alpha in ti.static(range(self.phases)):
                    for k in ti.static(range(self.species)):
                        sum_phases += iso_divergence_on_gradient_19pt_3d(
                            self.D_phi_i,
                            self.c_i,
                            I,
                            self._c_map,
                            self.dx,
                            alpha,
                            i,
                            k,
                        )
                rate[i] = sum_phases + antitrapping_face_divergence_3d_row(
                    self.antitrapping_current, I, self._c_map, self.dx, i
                )
        else:
            # 2-D analogue of the 3-D branch; equals divergence_3pt_2d on periodic/interior faces.
            for i in ti.static(range(self.species)):
                sum_phases = ti.cast(0.0, self.dtype)
                for alpha in ti.static(range(self.phases)):
                    for k in ti.static(range(self.species)):
                        sum_phases += iso_divergence_on_gradient_compact_karma(
                            self.D_phi_i, self.c_i, I, self._c_map, self.dx, alpha, i, k
                        )
                rate[i] = sum_phases + antitrapping_face_divergence_2d_row(
                    self.antitrapping_current, I, self._c_map, self.dx, i
                )
        return rate

    def compute_c(self):
        """Stage 4: forward-Euler species update from the stage-1 and stage-2 intermediates.

        Reads ``D_phi_i`` and ``c_i`` on the 9- or 19-point pattern and the antitrapping current
        on the axial faces, all under the c topology, at their pre-advance values.
        """
        self._compute_c(*self._owned)

    @ti.kernel
    def _compute_c(self, x_lo: ti.i32, x_hi: ti.i32):
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            # Update a local copy and store the element once, not `self.c[I][i] +=`:
            # see lesson L502.
            c_I = self.c[I]
            rate = self._c_rate_cell(I)
            for i in ti.static(range(self.species)):
                c_I[i] += self.dt[None] * rate[i]
            self.c[I] = c_I

    def compute_c_rate(self):
        """Store the explicit species rate in ``c_rate`` (the bracket of :meth:`compute_c` without ``dt``)."""
        self._compute_c_rate(*self._owned)

    @ti.kernel
    def _compute_c_rate(self, x_lo: ti.i32, x_hi: ti.i32):
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            self.c_rate[I] = self._c_rate_cell(I)

    def compute_effective_diffusivity(self):
        """``D_eff = sum_alpha phis[alpha] D_alpha k_alpha`` of species 0 from the current partition.

        ``k_alpha`` is ``KKSCouplingPhysics.partition_slope``; ``sum_alpha phis[alpha] k_alpha = 1``
        bounds ``D_eff`` by ``max D_alpha``. Species 0 only (the built-in thermodynamics).
        """
        self._compute_effective_diffusivity(*self._owned)

    @ti.kernel
    def _compute_effective_diffusivity(self, x_lo: ti.i32, x_hi: ti.i32):
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            k = self.multiphase_fun.partition_slope(self.phis[I], self.c_i[I])
            d_eff = ti.cast(0.0, self.dtype)
            for alpha in ti.static(range(self.phases)):
                d_eff += self.phis[I][alpha] * self.D_alpha_ij[0, alpha * self.species] * k[alpha]
            self.D_eff[I] = ti.max(d_eff, 0.0)

    # State checks of ``nonfinite_state_fields``, in the order a step computes them: c_i
    # (partition Newton), antitrapping_current (phi rate) and c (compute_c) holding inf or NaN,
    # then ``c_range``: a finite c outside [0, 1]. Every phase concentration of the built-in
    # thermodynamics lies in (0, 1) and c = sum_alpha phi_alpha c_alpha, so such a c has no
    # partition root; the bounded partition Newton then returns clamped, unconverged c_alpha
    # and the run would go on with finite but meaningless values.
    _STATE_FIELDS = ("c_i", "antitrapping_current", "c", "c_range")

    @property
    def dt_c(self) -> float:
        """Step limit of the explicit c update, ``dx**2 / (2 * dims * D_max)``.

        It is a sufficient forward-Euler bound: ``sum_alpha phi_alpha k_alpha = 1`` bounds the
        effective diffusivity by ``D_max``, and the five/seven-point spectral radius
        ``4 dims / dx**2`` bounds that of the stencils used. The compact 2-D and 19-point 3-D
        stencils of ``compute_c`` have spectral radius ``16 / (3 dx**2)``, so in a pure phase
        with ``D_max`` they are stable up to ``1.5 dt_c`` (2-D) and ``2.25 dt_c`` (3-D).
        ``ExplicitFDStrategy`` and ``ImplicitFDStrategy`` with an explicit concentration update
        refuse ``dt`` above it (issue #977); config runs clamp ``dt`` to it at init.
        """
        return float(self._dt_c[None])

    def partition_nonconverged_count(self) -> int:
        """Partition-Newton calls that ended unconverged since the model was built."""
        return self.multiphase_fun.newton_nonconverged_count()

    @ti.func
    def _nonfinite(self, x):
        # Exponent bits all set = inf or NaN; robust under fast-math, unlike x != x.
        bad = False
        if ti.static(self.dtype == ti.f64):
            bad = (ti.bit_cast(x, ti.u64) >> 52) & 0x7FF == 0x7FF
        else:
            bad = (ti.bit_cast(x, ti.u32) >> 23) & 0xFF == 0xFF
        return bad

    @ti.kernel
    def _scan_nonfinite(self, x_lo: ti.i32, x_hi: ti.i32):
        self._nonfinite_mask[None] = 0
        for I in ti.grouped(ti.ndrange((x_lo, x_hi), *self._transverse)):
            mask = 0
            for a, k in ti.static(ti.ndrange(self.phases, self.species)):
                if self._nonfinite(self.c_i[I][a, k]):
                    mask |= 1
            for k, d in ti.static(ti.ndrange(self.species, self.dims)):
                if self._nonfinite(self.antitrapping_current[I][k, d]):
                    mask |= 2
            for k in ti.static(range(self.species)):
                if self._nonfinite(self.c[I][k]):
                    mask |= 4
                elif self.c[I][k] < 0.0 or self.c[I][k] > 1.0:
                    mask |= 8
            if mask != 0:
                ti.atomic_or(self._nonfinite_mask[None], mask)

    def nonfinite_state_mask(self) -> int:
        """Bit k set: the k-th check of ``_STATE_FIELDS`` fails on an owned cell.

        Bits 0-2: c_i, antitrapping_current, c hold inf or NaN (exponent bits, so the test
        holds under fast math). Bit 3 (``c_range``): a finite c lies outside [0, 1]. One
        reduction kernel and one scalar read.
        """
        self._scan_nonfinite(*self._owned)
        return int(self._nonfinite_mask[None])

    def nonfinite_state_fields(self) -> tuple[str, ...]:
        """Names of the failed state checks, in step order (empty for an admissible state).

        ``c_i``, ``antitrapping_current``, ``c``: that field holds inf or NaN; ``c_range``: a
        finite c lies outside [0, 1].
        """
        return self.state_fields_of_mask(self.nonfinite_state_mask())

    @classmethod
    def state_fields_of_mask(cls, mask: int) -> tuple[str, ...]:
        """The ``_STATE_FIELDS`` names whose bit is set in ``mask``, in step order."""
        return tuple(name for bit, name in enumerate(cls._STATE_FIELDS) if mask & (1 << bit))

    def timestep_fields(self) -> dict[str, object]:
        """The 0-D fields of the step limits: ``dt`` and the explicit c limit ``dt_c``.

        A distributed run replaces each by its MIN over the ranks before the first step.
        """
        return {"dt": self.dt, "dt_c": self._dt_c}

    @ti.kernel
    def _owned_line_sums(
        self, x_lo: ti.i32, x_hi: ti.i32, partials: ti.types.ndarray(dtype=ti.f64, ndim=2)
    ):
        # One row of ``partials`` per owned line along the last axis, summed in order by one
        # thread, in f64 whatever the working dtype. Columns: the species inventories (sum of
        # c), the energy (sum of energy_density) and the line's largest |sum phis - 1|. No
        # shared accumulator, so the result does not depend on the thread count or schedule.
        for R in ti.grouped(ti.ndrange((x_lo, x_hi), *ti.static(self._transverse[:-1]))):
            row = R[0] - x_lo
            if ti.static(self.dims == 3):
                row = row * self._transverse[0] + R[1]
            acc = ti.Vector.zero(ti.f64, self.species + 1)
            simplex = ti.cast(0.0, ti.f64)
            for t in range(self._transverse[-1]):
                I = ti.Vector([R[d] for d in ti.static(range(self.dims - 1))] + [t])
                for k in ti.static(range(self.species)):
                    acc[k] += ti.cast(self.c[I][k], ti.f64)
                acc[self.species] += ti.cast(self.energy_density[I], ti.f64)
                total = ti.cast(0.0, ti.f64)
                for a in ti.static(range(self.phases)):
                    total += ti.cast(self.phis[I][a], ti.f64)
                simplex = ti.max(simplex, ti.abs(total - 1.0))
            for k in ti.static(range(self.species + 1)):
                partials[row, k] = acc[k]
            partials[row, self.species + 1] = simplex

    def _owned_sums(self) -> tuple[list[float], float]:
        """``([inventory per species..., energy sum], simplex error)`` over the owned cells.

        The kernel sums each owned line along the last axis; the line sums are added on the
        host with :func:`math.fsum`, which rounds once. Rounding is left only inside the lines
        (at most one axis long), with no systematic bias, and the value is the same on every
        call and for any thread count. Do not fold this into one shared ``ti.Vector``
        accumulator: Taichi's thread-local reduction does not apply to vector accumulators,
        so every cell would add atomically into one f64, with a bias that grows with the
        cell count and a value that depends on the thread schedule. see lesson L20261128-604q
        """
        x_lo, x_hi = self._owned
        lines = (x_hi - x_lo) * math.prod(self._transverse[:-1])
        partials = np.zeros((lines, self.species + 2), dtype=np.float64)
        self._owned_line_sums(x_lo, x_hi, partials)
        sums = [math.fsum(partials[:, k].tolist()) for k in range(self.species + 1)]
        return sums, float(partials[:, self.species + 1].max(initial=0.0))

    def owned_diagnostics(self) -> dict[str, object]:
        """Species inventory, energy and simplex error over the owned cells.

        ``inventory`` is the sum of ``c`` per species (cell values, no volume factor, as the
        serial conservation checks use), ``energy`` the sum of ``energy_density`` times the
        cell volume ``dx**dims`` (the pre-advance state of the last rate evaluation) and
        ``simplex_error`` the largest ``|sum_alpha phi_alpha - 1|``. A distributed run sums
        the first two and takes the MAX of the third over the ranks
        (:func:`tipf.parallel.slab.global_kks_diagnostics`).
        """
        sums, simplex_error = self._owned_sums()
        return {
            "inventory": tuple(sums[: self.species]),
            "energy": sums[self.species] * float(self.dx) ** self.dims,
            "simplex_error": simplex_error,
        }

    def storage_fields(self) -> dict[str, object]:
        """Every field allocated at the grid's storage shape, by attribute name.

        ``D_phi_i`` carries one more axis (the phase) after the grid axes. A cubic anisotropy
        kernel adds its two pair fields under the names they have on the kernel.
        """
        names = (
            "phis",
            "phis_rates",
            "c",
            "c_i",
            "antitrapping_current",
            "T",
            "c_rate",
            "D_eff",
            "D_phi_i",
            "energy_density",
            "M_field",
            "_phi_gate",
            "_phi_ref",
        )
        fields = {name: getattr(self, name) for name in names if hasattr(self, name)}
        return {**fields, **self._pair_fields()}

    def _pair_fields(self) -> dict[str, object]:
        """The per-cell pair fields of a cubic anisotropy kernel; empty for any other kernel.

        ``anisotropy`` holds ``a_ab`` and ``anisotropy_term`` its derivative with respect to the
        phase gradient times the pair energy, one component or row per ordered phase pair.
        """
        if not isinstance(self.anisotropy, CubicAnisotropy):
            return {}
        kernel = self.anisotropy
        return {"anisotropy": kernel.anisotropy, "anisotropy_term": kernel.anisotropy_term}

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        """Return the KKS stage order for one explicit step, with its neighbour reads.

        Isotropic stage schedule (the halo metadata a distributed strategy follows):

        1. ``compute_primary_terms`` is pointwise; afterwards ``D_phi_i`` and ``c_i`` are sent
           under the c topology.
        2. ``compute_phi_rate`` reads the old ``phis`` at neighbours (phis topology);
           afterwards the antitrapping current is sent under the c topology.
        3. ``advance_phi`` is pointwise.
        4. ``compute_c`` waits for the three intermediates, received at their pre-advance
           values; they are never recomputed from the projected phase. ``T``, ``c``,
           ``M_field`` and the rates are never read at a neighbour.

        Every exchanged field is read one plane away (``halo_depths``).

        A cubic anisotropy kernel changes the first two stages: stage 1 reads the old ``phis``
        at neighbours, and stage 2 takes the gradient of ``anisotropy`` and the divergence of
        ``anisotropy_term``, which stage 1 wrote, both under the phis topology. Stage 2 still
        reads ``phis`` at neighbours, but nothing writes it after stage 1, so its ghost planes
        are current and it is exchanged once.

        The reads of any other kernel are unknown here: its plan declares no halos and a
        distributed strategy refuses it.

        ``residual_stages`` are the first two stages without ``D_phi_i``, the energy density,
        ``M_field`` and the antitrapping current: a residual reads the rates alone, and stage 2
        reads ``T``, ``c_i``, ``phis`` and the pair fields. The neighbour reads stay the same.
        """
        stages = {
            "pre_advance": (self.compute_primary_terms, self.compute_phi_rate),
            "advance": self.advance_phi,
            "post_advance": (self.compute_c,),
            "residual_stages": (
                functools.partial(self._compute_primary_terms, True, *self._owned),
                self.phi_rate_stage(frozen_gate=False, lagged_prefactor=False, rates_only=True),
            ),
        }
        pair_fields = self._pair_fields()
        if pair_fields:
            pre_advance_halos = (("phis",), tuple(pair_fields))
        elif isinstance(self.anisotropy, IsotropicAnisotropy):
            pre_advance_halos = ((), ("phis",))
        else:
            return ExplicitFDStepPlan(**stages)
        intermediates = ("D_phi_i", "c_i", "antitrapping_current")
        return ExplicitFDStepPlan(
            **stages,
            pre_advance_halos=pre_advance_halos,
            pre_advance_sends=(("D_phi_i", "c_i"), ("antitrapping_current",)),
            post_advance_halos=(intermediates,),
            halo_fields={
                "phis": (self.phis, "phis"),
                **{name: (field, "phis") for name, field in pair_fields.items()},
                **{name: (getattr(self, name), "c") for name in intermediates},
            },
            halo_depths=dict.fromkeys(("phis", *pair_fields, *intermediates), 1),
        )

    def boundary_state_fields(self) -> dict[str, object]:
        """Return the physical model fields addressable by boundary plans."""
        return {"phis": self.phis, "c": self.c}

    def restart_fields(self) -> dict[str, object]:
        """The state a step starts from; every other field is computed from it in the step.

        ``c_i`` belongs to it: the partition Newton of the next step starts from it.
        """
        return {"phis": self.phis, "c": self.c, "c_i": self.c_i, "T": self.T}

    def _ensure_eval_fields(self) -> None:
        """Lazily allocate the single-cell protocol scratch buffers in their own SNode tree.

        A simulation run never calls a protocol method, so it never allocates them.
        """
        if self._eval_ready:
            return
        dtype = self.dtype
        fb = ti.FieldsBuilder()
        self._eval_T = ti.field(dtype)
        self._eval_phis = ti.Vector.field(self.phases, dtype)
        self._eval_c = ti.Vector.field(self.species, dtype)
        self._eval_c_i = ti.Matrix.field(self.phases, self.species, dtype)
        self._eval_c_i_eq = ti.Matrix.field(self.phases, self.species, dtype)
        self._eval_lap = ti.Vector.field(self.phases, dtype)
        self._eval_grad = ti.Matrix.field(self.phases, self.dims, dtype)
        self._eval_rates = ti.Vector.field(self.phases, dtype)
        self._eval_M_in = ti.Matrix.field(self.phases, self.phases, dtype)
        self._eval_scalar = ti.field(dtype)
        self._eval_phis_out = ti.Vector.field(self.phases, dtype)
        self._eval_c_i_out = ti.Matrix.field(self.phases, self.species, dtype)
        self._eval_c_i_eq_out = ti.Matrix.field(self.phases, self.species, dtype)
        self._eval_M_out = ti.Matrix.field(self.phases, self.phases, dtype)
        self._eval_df_out = ti.Matrix.field(self.phases, self.phases, dtype)
        self._eval_anti_out = ti.Matrix.field(self.species, self.dims, dtype)
        for _f in (
            self._eval_T,
            self._eval_phis,
            self._eval_c,
            self._eval_c_i,
            self._eval_c_i_eq,
            self._eval_lap,
            self._eval_grad,
            self._eval_rates,
            self._eval_M_in,
            self._eval_scalar,
            self._eval_phis_out,
            self._eval_c_i_out,
            self._eval_c_i_eq_out,
            self._eval_M_out,
            self._eval_df_out,
            self._eval_anti_out,
        ):
            fb.place(_f)
        # Keep the finalized tree referenced so it is not garbage-collected.
        self._eval_snode_tree = finalize_tree(fb)
        self._eval_ready = True

    @ti.kernel
    def _drive_equilibrium_concentration(self):
        self._eval_c_i_eq_out[None] = self.multiphase_fun.Equilibrium_concentration(
            self._eval_T[None]
        )

    @ti.kernel
    def _drive_free_energy(self):
        # The gradient buffer is zero, so Energy_density gives f_chem + f_obstacle.
        c_i_eq = self.multiphase_fun.Equilibrium_concentration(self._eval_T[None])
        self._eval_scalar[None] = self.Energy_density(
            self._eval_T[None],
            self._eval_phis[None],
            self._eval_grad[None],
            self._eval_c_i[None],
            c_i_eq,
        )

    @ti.kernel
    def _drive_functional_derivative(self, phase_idx: ti.i32):
        self._eval_scalar[None] = self.multiphase_fun.Functional_derivative_F_phi(
            self._eval_phis[None], self._eval_lap[None], phase_idx
        )

    @ti.kernel
    def _drive_driving_force(self):
        c_i_eq = self.multiphase_fun.Equilibrium_concentration(self._eval_T[None])
        for a in range(self.phases):
            for b in range(self.phases):
                self._eval_df_out[None][a, b] = ti.select(
                    a == b,
                    0.0,
                    self.Driving_force(self._eval_T[None], self._eval_c_i[None], c_i_eq, a, b),
                )

    @ti.kernel
    def _drive_partition(self):
        # Seeds c_i from equilibrium as ``initialize`` does, then the per-species Newton.
        T = self._eval_T[None]
        c_i_eq = self.multiphase_fun.Equilibrium_concentration(T)
        c_i_local = self._eval_c_i_out[None]
        c_i_local[2, 0] = c_i_eq[2, 0] + 0.002
        c_i_local[0, 0] = c_i_eq[0, 0] - 0.001
        c_i_local[1, 0] = c_i_eq[1, 0] - 0.001
        # Serialized: every iteration writes the shared 0-D c_i_local.
        ti.loop_config(serialize=True)
        for j in range(self.species):
            newton = self.Newton(
                T, self._eval_c[None][j], self._eval_phis[None], c_i_eq, c_i_local, j
            )
            for i in range(self.phases):
                c_i_local[i, j] = newton[i]
        self._eval_c_i_out[None] = c_i_local

    @ti.kernel
    def _drive_mobility(self):
        self._eval_M_out[None] = self.multiphase_fun.Mobility_correction(
            self._eval_T[None], self._eval_c_i[None], self._eval_c_i_eq[None]
        )

    @ti.kernel
    def _drive_antitrapping(self):
        self._eval_anti_out[None] = self.multiphase_fun.Antitrapping(
            self._eval_phis[None],
            self._eval_c_i[None],
            self._eval_rates[None],
            self._eval_grad[None],
        )

    @ti.kernel
    def _drive_gibbs(self):
        self._eval_phis_out[None] = self.multiphase_fun.M_weighted_gibbs_simplex_multiphase(
            self._eval_phis[None], self._eval_M_in[None]
        )

    def free_energy(self, phis, c_i, T):
        """Bulk (chemical + multi-obstacle) energy density at a point; no gradient term."""
        self._ensure_eval_fields()
        self._eval_T[None] = float(T)
        self._eval_phis.from_numpy(np.asarray(phis, dtype=self._np_dtype).reshape(self.phases))
        self._eval_c_i.from_numpy(
            np.asarray(c_i, dtype=self._np_dtype).reshape(self.phases, self.species)
        )
        self._eval_grad.from_numpy(np.zeros((self.phases, self.dims), dtype=self._np_dtype))
        self._drive_free_energy()
        return float(self._eval_scalar[None])

    def gibbs_simplex_project(self, phis, M):
        """Mobility-weighted Gibbs-simplex projection of ``phis``."""
        self._ensure_eval_fields()
        self._eval_phis.from_numpy(np.asarray(phis, dtype=self._np_dtype).reshape(self.phases))
        self._eval_M_in.from_numpy(
            np.asarray(M, dtype=self._np_dtype).reshape(self.phases, self.phases)
        )
        self._drive_gibbs()
        return self._eval_phis_out.to_numpy().reshape(self.phases)

    def functional_derivative_F_phi(self, phis, lap_i, phase_idx):
        """Isotropic per-phase functional derivative ``dF/dphi``."""
        self._ensure_eval_fields()
        self._eval_phis.from_numpy(np.asarray(phis, dtype=self._np_dtype).reshape(self.phases))
        self._eval_lap.from_numpy(np.asarray(lap_i, dtype=self._np_dtype).reshape(self.phases))
        self._drive_functional_derivative(int(phase_idx))
        return float(self._eval_scalar[None])

    def driving_force(self, phis, c_i, T):
        """Antisymmetric ``(n_phases, n_phases)`` driving-force matrix, zero diagonal; ``phis`` is unused."""
        self._ensure_eval_fields()
        self._eval_T[None] = float(T)
        self._eval_phis.from_numpy(np.asarray(phis, dtype=self._np_dtype).reshape(self.phases))
        self._eval_c_i.from_numpy(
            np.asarray(c_i, dtype=self._np_dtype).reshape(self.phases, self.species)
        )
        self._drive_driving_force()
        return self._eval_df_out.to_numpy().reshape(self.phases, self.phases)

    def partition_concentrations(self, phis, c, T):
        """Per-cell KKS partition Newton: phase-local ``c_i``, shape ``(n_phases, n_species)``.

        Only the built-in single-species thermodynamics is supported (asserted).
        """
        assert self.species == 1, (
            "partition_concentrations uses the built-in binary-dilute KKS "
            "thermodynamics, which is hardcoded to a single species; got "
            f"n_species == {self.species}."
        )
        self._ensure_eval_fields()
        self._eval_T[None] = float(T)
        self._eval_phis.from_numpy(np.asarray(phis, dtype=self._np_dtype).reshape(self.phases))
        self._eval_c.from_numpy(np.asarray(c, dtype=self._np_dtype).reshape(self.species))
        self._drive_partition()
        return self._eval_c_i_out.to_numpy().reshape(self.phases, self.species)

    def equilibrium_concentration(self, T):
        """Per-phase equilibrium concentrations at ``T``, shape ``(n_phases, n_species)``."""
        self._ensure_eval_fields()
        self._eval_T[None] = float(T)
        self._drive_equilibrium_concentration()
        return self._eval_c_i_eq_out.to_numpy().reshape(self.phases, self.species)

    def mobility_correction(self, T, c_i, c_eq):
        """Steinbach mobility-correction matrix at a point."""
        self._ensure_eval_fields()
        self._eval_T[None] = float(T)
        self._eval_c_i.from_numpy(
            np.asarray(c_i, dtype=self._np_dtype).reshape(self.phases, self.species)
        )
        self._eval_c_i_eq.from_numpy(
            np.asarray(c_eq, dtype=self._np_dtype).reshape(self.phases, self.species)
        )
        self._drive_mobility()
        return self._eval_M_out.to_numpy().reshape(self.phases, self.phases)

    def antitrapping(self, phis, c_i, phis_rates, grad_phi_i):
        """Anti-trapping current at a point, shape ``(n_species, dims)``."""
        self._ensure_eval_fields()
        self._eval_phis.from_numpy(np.asarray(phis, dtype=self._np_dtype).reshape(self.phases))
        self._eval_c_i.from_numpy(
            np.asarray(c_i, dtype=self._np_dtype).reshape(self.phases, self.species)
        )
        self._eval_rates.from_numpy(
            np.asarray(phis_rates, dtype=self._np_dtype).reshape(self.phases)
        )
        self._eval_grad.from_numpy(
            np.asarray(grad_phi_i, dtype=self._np_dtype).reshape(self.phases, self.dims)
        )
        self._drive_antitrapping()
        return self._eval_anti_out.to_numpy().reshape(self.species, self.dims)
