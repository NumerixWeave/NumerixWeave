"""Scalar IMEX on x-slabs: the distributed Helmholtz operator and the lifted solve.

One IMEX step solves ``H u = b`` with ``H = I + c·(-Δ_h)`` (axial 5-point in 2-D, 7-point in
3-D), ``c = dt·L·κ`` and the owned right-hand side ``b = uⁿ + dt·rate(uⁿ)``. The Krylov
recurrence stays in tisolvers (INV-IMP-4); this module supplies the operator and injects the
run's reduction provider (``context.reductions``) into the solver, so every dot product and
norm of the solve is a global sum, bitwise identical on every rank. MINRES takes the provider
itself; GMRES and FGMRES take a :class:`tisolvers.utils.collective.CollectiveSpace` over the
rank's owned rows.

Layouts
    The solver vectors (``b``, ``x`` and every solver work vector) have the *owned layout*:
    shape ``(P, ny[, nz])`` with ``P = ceil(Nx/R)`` on every rank, so every rank compiles the
    same kernels. Rows ``[0, owned_count)`` are the rank's owned planes; a rank that owns fewer
    than ``P`` planes has padding rows, on which the operator is the identity and ``b`` is
    zero. The solution field starts at zero, so every solver vector stays zero there and the
    padding adds nothing to a reduction. Ghost planes are never part of a solver vector.

    The state, the explicit rate, the prescribed values ``g``, the free mask and the cached
    ``Hg`` live in the model's padded storage layout (:class:`~tipf.grid.slab_grid.SlabGrid`).

The operator
    Every application ``y = H x`` copies the owned rows of ``x`` into a persistent ghosted
    operand (storage layout), refreshes the operand's ghost planes (a
    :class:`tidist.field.DistributedField` read one plane deep, exchanged under the x
    topology of the field's compiled boundary policy), applies the stencil through the
    rank's compiled neighbour map on the owned rows, and writes ``y``. The operator looks
    its exchange up on every application, so an exchange put in place of ``_exchange``
    takes the next one.
    Input and output stay distinct. Each operand gets its own exchange: the solver's
    iterates, the true-residual checks inside the solver, and ``g`` for the lift cache.

Lifted Dirichlet
    With any Dirichlet face in the field's policy, every rank follows the lifted schedule,
    including a rank whose slab has no constrained cell (there ``P = I`` and ``g = 0``). Let
    ``P`` project onto the free cells and ``g`` hold the prescribed values. ``Hg`` is computed
    with an exchange of ``g``; the solve is ``[P H P + (I - P)] w = P(b - Hg)``, where every
    lifted application projects ``x`` *before* the exchange; the state is recovered as
    ``u = g + P w`` followed by the exact Dirichlet writeback. ``Hg`` is cached for an
    unchanged coefficient ``c``. The cache belongs to one boundary plan and one partition,
    both fixed at construction; a new boundary or partition is a new integrator, whose cache
    starts empty, and :meth:`SlabIMEXIntegrator.invalidate_lift_cache` drops it for a caller
    that rewrites ``g`` in place.

The step
    :class:`SlabIMEXIntegrator` is :class:`tipf.integrators.IMEXIntegrator` with
    :class:`SlabIMEXStepOps`: the solve and the step orchestration are the serial ones, the
    slab supplies the storage-layout operations.

Timing
    With ``NW_TIPF_TIMING`` set (:mod:`tipf.parallel.timing`) the operator times its stencil
    kernels and its operand exchange separately, the step times each solve and the reduction
    provider is wrapped in :class:`~tipf.parallel.timing.TimedReductions`;
    :meth:`SlabIMEXIntegrator.timings` reports them with the ``applications`` counter.
    Without it none of this runs.

The arithmetic of each row follows the serial operators term by term (the Laplacian stored
before the combine, the lifted rows as ``P(Hx̃) + (x - x̃)``), so a one-rank slab run
reproduces the serial IMEX step; across ranks only the summation order of the reductions
differs.

No ``from __future__ import annotations``: the kernels take ``ti.template()`` arguments.
"""

import inspect
import math
from typing import Any

import taichi as ti

from tipf.grid.slab_grid import is_slab_grid
from tipf.integrators.imex import IMEXIntegrator
from tipf.integrators.operators import scalar_layout
from tipf.parallel.slab import (
    SlabHaloExchange,
    buffer_records,
    check_basis_capacity,
    layout_fields,
)
from tipf.parallel.timing import TimedReductions, new_phase_timer
from tipf.stencils.iso_divergence import (
    iso_divergence_on_gradient_scalar_19pt_3d,
    iso_divergence_on_gradient_scalar_compact_karma,
)
from tipf.stencils.laplacian import laplacian_3pt_2d, laplacian_3pt_3d

_INT32_MAX = 2**31 - 1
_OPERAND = "imex_operand"


@ti.data_oriented
class SlabHelmholtzOperator:
    """Matrix-free ``H = I + coeff·(-Δ_h)`` on one rank's x-slab, owned layout in and out.

    Args:
        context: the run's :class:`tidist.DistributedContext`.
        grid: the rank's :class:`~tipf.grid.slab_grid.SlabGrid`.
        neighbor_map: the field's compiled slab neighbour map (storage shape, width 3).
        face_codes: the field's compiled face codes, ``x_min`` first; the x pair selects the
            exchange topology.
        dx: grid spacing.
        dtype: ``ti.f32`` or ``ti.f64``, of every operand.
        free_mask: the field's int32 free mask (storage shape) for the lifted form
            ``P H P + (I - P)``; ``None`` for the bare ``H``.
        check: ``parallel.check_halos``: the operand's ghost and padding planes are poisoned
            with NaN before every exchange and each message carries a sequence word.

    Construction is collective (it binds the operand and builds its exchange schedule).
    """

    #: The operand's name in the exchange records and profiles.
    operand_name = _OPERAND

    def __init__(
        self,
        context: Any,
        grid: Any,
        neighbor_map: Any,
        face_codes: tuple[str, ...],
        *,
        dx: float,
        dtype: Any = ti.f64,
        free_mask: Any = None,
        check: bool = False,
    ) -> None:
        if not is_slab_grid(grid):
            raise TypeError(f"SlabHelmholtzOperator needs a SlabGrid, got {type(grid).__name__}.")
        if dtype not in (ti.f32, ti.f64):
            raise TypeError(f"SlabHelmholtzOperator dtype must be f32 or f64, got {dtype}.")
        storage = tuple(int(n) for n in grid.d_size)
        if tuple(int(n) for n in neighbor_map.d_size) != storage or int(neighbor_map.stencil) != 3:
            raise ValueError(
                f"neighbor_map must be a width-3 map of the storage shape {storage}; got "
                f"{tuple(neighbor_map.d_size)}, stencil {neighbor_map.stencil}."
            )
        if free_mask is not None and tuple(free_mask.shape) != storage:
            raise ValueError(f"free_mask shape {tuple(free_mask.shape)} is not {storage}.")
        self.grid = grid
        self.ndim = len(storage)
        self.dtype = dtype
        self.dx = float(dx)
        self.sign = -1.0
        self.halo = int(grid.halo)
        self.owned_count = int(grid.owned_count)
        self.dims = (storage[0] - 2 * self.halo, *storage[1:])
        if math.prod(storage) > _INT32_MAX:
            raise ValueError(f"slab storage {storage} exceeds the int32 index range.")
        self.lifted = free_mask is not None
        self._map = neighbor_map.field
        self._mask = free_mask
        self._coeff = 0.0
        self._operand = ti.field(dtype=dtype, shape=storage, name="imex_slab_operand")
        self._scratch = ti.field(dtype=dtype, shape=self.dims, name="imex_slab_helmholtz_scratch")
        self._exchange = SlabHaloExchange(
            context,
            grid,
            {self.operand_name: self._operand},
            {self.operand_name: tuple(face_codes)},
            check=check,
            depths={self.operand_name: 1},
        )
        self.applications = 0
        #: Times the stencil kernels of every application (phase ``matvec``); None when off.
        self.timer = new_phase_timer()

    # -- public surface -------------------------------------------------------------------------

    def layout(self):
        """Scalar tisolvers ``Layout`` of the owned layout, ``(P, ny[, nz])``."""
        return scalar_layout(self.dims)

    def set_coeff(self, coeff: float) -> None:
        """Set ``coeff = dt·L·κ >= 0`` for the next applications."""
        c = float(coeff)
        if not c >= 0.0:
            raise ValueError(f"SlabHelmholtzOperator coeff must be >= 0; got {c}.")
        self._coeff = c

    @property
    def coeff(self) -> float:
        return self._coeff

    @property
    def exchange(self) -> Any:
        """The operand's :class:`~tipf.parallel.slab.SlabHaloExchange`."""
        return self._exchange

    def apply_A(self, y: Any, x: Any) -> None:
        """``y = H x`` (or the lifted ``P H P x + (I - P) x``) on the owned layout (collective).

        ``y`` and ``x`` are distinct owned-layout fields of :attr:`dtype`; padding rows of
        ``y`` get ``x``.
        """
        if y is x:
            raise ValueError("SlabHelmholtzOperator.apply_A requires distinct y and x.")
        self._check_operand(x, "x", self.dims)
        self._check_operand(y, "y", self.dims)
        self._apply(y, x, 0, 0, self.lifted, True)

    def apply_to_storage(self, y: Any, x: Any) -> None:
        """``y = H x`` without the lift, both in the storage layout, owned planes only.

        Used for ``H g``: ``x`` is read on the owned planes and exchanged through the operand,
        ``y`` is written on the owned planes only (collective).
        """
        storage = tuple(self.grid.d_size)
        self._check_operand(x, "x", storage)
        self._check_operand(y, "y", storage)
        self._apply(y, x, self.halo, self.halo, False, False)

    def floating_fields(self) -> dict[str, Any]:
        """The operand and the Laplacian scratch, for the precision registry."""
        prefix = "tipf.parallel.imex.SlabHelmholtzOperator"
        return {f"{prefix}._operand": self._operand, f"{prefix}._scratch": self._scratch}

    # -- implementation -------------------------------------------------------------------------

    def _check_operand(self, field: Any, role: str, shape: tuple[int, ...]) -> None:
        if tuple(getattr(field, "shape", ())) != tuple(shape):
            raise ValueError(f"{role} has shape {tuple(field.shape)}, expected {tuple(shape)}.")
        if int(getattr(field, "n", 1)) != 1 or int(getattr(field, "m", 1)) != 1:
            raise ValueError(f"{role} must be a scalar field.")
        if field.dtype != self.dtype:
            raise TypeError(f"{role} dtype {field.dtype} is not {self.dtype}.")

    def _apply(self, y: Any, x: Any, y_off: int, x_off: int, lifted: bool, padding: bool) -> None:
        n, h = self.owned_count, self.halo
        timer = self.timer
        started = timer.begin() if timer is not None else 0.0
        # Project before the exchange: the ghost planes then carry P x of the neighbour.
        self._load(x, x_off, n, h, lifted)
        if timer is not None:
            # The exchange times itself; the load and the stencil below are the matvec.
            timer.end("matvec", started, count=0)
        self._exchange.refresh(self.operand_name)
        if timer is not None:
            started = timer.begin()
        if self.dtype == ti.f32:
            self._laplacian_f32(n, h, self.sign, self.dx)
            self._combine_f32(y, x, y_off, x_off, n, h, self._coeff, lifted, padding)
        else:
            self._laplacian_f64(n, h, self.sign, self.dx)
            self._combine_f64(y, x, y_off, x_off, n, h, self._coeff, lifted, padding)
        if timer is not None:
            timer.end("matvec", started)
        self.applications += 1

    @ti.func
    def _at(self, I, offset):
        """Index ``I`` of the owned layout moved by ``offset`` planes along x."""
        J = I
        if ti.static(self.ndim == 2):
            J = ti.Vector([I[0] + offset, I[1]])
        else:
            J = ti.Vector([I[0] + offset, I[1], I[2]])
        return J

    @ti.func
    def _lap(self, S, dx):
        out = self._operand[S] * 0
        if ti.static(self.ndim == 2):
            out = laplacian_3pt_2d(self._operand, S, self._map, dx)
        else:
            out = laplacian_3pt_3d(self._operand, S, self._map, dx)
        return out

    @ti.kernel
    def _load(self, x: ti.template(), x_off: ti.i32, n: ti.i32, h: ti.i32, lifted: ti.template()):
        for I in ti.grouped(self._scratch):
            if I[0] < n:
                S = self._at(I, h)
                if ti.static(lifted):
                    self._operand[S] = x[self._at(I, x_off)] * self._mask[S]
                else:
                    self._operand[S] = x[self._at(I, x_off)]

    @ti.kernel
    def _laplacian_f64(self, n: ti.i32, h: ti.i32, sign: ti.f64, dx: ti.f64):
        for I in ti.grouped(self._scratch):
            if I[0] < n:
                self._scratch[I] = sign * self._lap(self._at(I, h), dx)
            else:
                self._scratch[I] = 0.0

    @ti.kernel
    def _laplacian_f32(self, n: ti.i32, h: ti.i32, sign: ti.f32, dx: ti.f32):
        for I in ti.grouped(self._scratch):
            if I[0] < n:
                self._scratch[I] = sign * self._lap(self._at(I, h), dx)
            else:
                self._scratch[I] = 0.0

    @ti.func
    def _combine_row(
        self,
        y: ti.template(),
        x: ti.template(),
        I,
        y_off,
        x_off,
        n,
        h,
        coeff,
        lifted: ti.template(),
        padding: ti.template(),
    ):
        if I[0] < n:
            S = self._at(I, h)
            x_tilde = self._operand[S]
            hx = x_tilde + coeff * self._scratch[I]
            if ti.static(lifted):
                # As the serial lift: P(H x̃) + (x - x̃), with x̃ = P x.
                y[self._at(I, y_off)] = hx * self._mask[S] + (x[self._at(I, x_off)] - x_tilde)
            else:
                y[self._at(I, y_off)] = hx
        else:
            if ti.static(padding):
                y[I] = x[I]

    @ti.kernel
    def _combine_f64(
        self,
        y: ti.template(),
        x: ti.template(),
        y_off: ti.i32,
        x_off: ti.i32,
        n: ti.i32,
        h: ti.i32,
        coeff: ti.f64,
        lifted: ti.template(),
        padding: ti.template(),
    ):
        for I in ti.grouped(self._scratch):
            self._combine_row(y, x, I, y_off, x_off, n, h, coeff, lifted, padding)

    @ti.kernel
    def _combine_f32(
        self,
        y: ti.template(),
        x: ti.template(),
        y_off: ti.i32,
        x_off: ti.i32,
        n: ti.i32,
        h: ti.i32,
        coeff: ti.f32,
        lifted: ti.template(),
        padding: ti.template(),
    ):
        for I in ti.grouped(self._scratch):
            self._combine_row(y, x, I, y_off, x_off, n, h, coeff, lifted, padding)


@ti.data_oriented
class SlabVariableHelmholtzOperator(SlabHelmholtzOperator):
    """Matrix-free ``H = I + coeff·(-∇·(D ∇·))`` on one rank's x-slab.

    The slab form of :class:`~tipf.integrators.operators.VariableCoefficientHelmholtzOperator`:
    the same conservative 9-point (2-D) or 19-point (3-D) stencil, with the operand exchange,
    the lift and the padding rows of the base class.

    ``coefficient`` is the model's cell-centred diffusivity ``D`` in the storage layout. The
    stencil reads it at the neighbours of a cell, diagonal ones included. This operator is its
    only such reader, so the operator owns its exchange, under the same face codes as the
    operand, and no step plan of the model names the field. Whoever writes ``D`` calls
    :meth:`refresh_coefficient` before the next product. A stale ghost gives the two sides of
    a cut different face fluxes, and the solve then changes the species inventory.

    Construction is collective: the operand's exchange, then the coefficient's.

    Raises:
        ValueError: ``coefficient`` does not have the storage shape.
        TypeError: ``coefficient`` does not have the operator's dtype.
    """

    operand_name = "implicit_c_operand"
    #: The coefficient's name in the exchange records and profiles.
    coefficient_name = "D_eff"

    def __init__(
        self,
        context: Any,
        grid: Any,
        neighbor_map: Any,
        face_codes: tuple[str, ...],
        *,
        coefficient: Any,
        dx: float,
        dtype: Any = ti.f64,
        free_mask: Any = None,
        check: bool = False,
    ) -> None:
        storage = tuple(int(n) for n in grid.d_size)
        if tuple(coefficient.shape) != storage:
            raise ValueError(f"coefficient shape {tuple(coefficient.shape)} is not {storage}.")
        if coefficient.dtype != dtype:
            raise TypeError(f"coefficient dtype {coefficient.dtype} is not {dtype}.")
        self.coefficient = coefficient
        super().__init__(
            context,
            grid,
            neighbor_map,
            face_codes,
            dx=dx,
            dtype=dtype,
            free_mask=free_mask,
            check=check,
        )
        self._coefficient_exchange = SlabHaloExchange(
            context,
            grid,
            {self.coefficient_name: coefficient},
            {self.coefficient_name: tuple(face_codes)},
            check=check,
            depths={self.coefficient_name: 1},
        )

    @property
    def coefficient_exchange(self) -> Any:
        """The coefficient's :class:`~tipf.parallel.slab.SlabHaloExchange`."""
        return self._coefficient_exchange

    def refresh_coefficient(self) -> None:
        """Make the ghost planes of the coefficient current (collective)."""
        self._coefficient_exchange.refresh(self.coefficient_name)

    @ti.func
    def _lap(self, S, dx):
        out = self._operand[S] * 0
        if ti.static(self.ndim == 2):
            out = iso_divergence_on_gradient_scalar_compact_karma(
                self.coefficient, self._operand, S, self._map, dx
            )
        else:
            out = iso_divergence_on_gradient_scalar_19pt_3d(
                self.coefficient, self._operand, S, self._map, dx
            )
        return out


@ti.data_oriented
class SlabIMEXStepOps:
    """The storage-layout operations of an IMEX step on one rank's x-slab.

    The state and the explicit rate have the slab's ghosted storage shape; the solver
    vectors have the owned layout (see "Layouts" above). ``prepare_rhs`` writes ``b`` on the
    owned rows (zero on padding rows) and, with Dirichlet faces, refreshes ``H g`` through
    the operand exchange when the coefficient changed and projects ``P(b - H g)``; ``apply``
    is the slab operator; ``recover`` writes the owned planes of the state (``g + P w``
    followed by the exact Dirichlet writeback, or ``w``). Without raising, a non-converged
    solve leaves the state at ``uⁿ`` (``keep``). Every reduction of the solve is global:
    ``solver="minres"`` gets the run's reduction provider, ``"gmres"`` and ``"fgmres"`` get
    :attr:`space`, the owned rows of the solver layout with that provider.

    Construction is collective (the operator builds its exchange).

    Raises:
        ValueError: (every rank alike, before any allocation) the FGMRES basis would leave
            the int32 index range.
    """

    default_on_nonconvergence = "keep"
    solution_name = "imex_slab_x"

    def __init__(
        self,
        context: Any,
        boundary_plan: Any,
        *,
        field_name: str,
        dx: float,
        dtype: Any,
        check_halos: bool,
        solver: str = "minres",
    ) -> None:
        grid = boundary_plan.plan.grid
        if not is_slab_grid(grid):
            raise TypeError("SlabIMEXIntegrator needs a boundary plan compiled on a SlabGrid.")
        storage = tuple(int(n) for n in grid.d_size)
        if solver == "fgmres":
            # Its basis is one field over (restart + 1, *dims); GMRES keeps a scalar layout's
            # basis as components instead, which the slab grid's own size check covers.
            check_basis_capacity(
                "FGMRES",
                _default_restart(solver),
                (storage[0] - 2 * int(grid.halo), *storage[1:]),
            )
        bound = boundary_plan.fields[field_name]
        if tuple(bound.shape) != storage:
            raise ValueError(f"bound field {field_name!r} shape {bound.shape} is not {storage}.")
        if int(getattr(bound, "n", 1)) != 1 or int(getattr(bound, "m", 1)) != 1:
            raise ValueError(f"boundary_plan field {field_name!r} must be scalar for IMEX.")
        if bound.dtype != dtype:
            raise TypeError(f"bound field dtype {bound.dtype} is not {dtype}.")
        self.grid = grid
        self.dims = storage
        self.ndim = len(storage)
        self.dtype = dtype
        self.boundary_plan = boundary_plan
        self.field_name = field_name
        # Metadata, as on the serial integrator: a uniform policy's kind or the policy itself.
        self.bc = IMEXIntegrator._resolved_policy_code(
            boundary_plan.plan.policy(field_name), self.ndim
        )
        self.g = boundary_plan.prescribed_field(field_name)
        self.has_dirichlet = self.g is not None
        self.mask = boundary_plan.free_mask(field_name) if self.has_dirichlet else None
        # H g lives in the plan's lift scratch (storage layout, owned planes written).
        self.hg = boundary_plan.lift_scratch(field_name) if self.has_dirichlet else None
        self.operator = SlabHelmholtzOperator(
            context,
            grid,
            boundary_plan.neighbor_map(field_name),
            boundary_plan.plan.face_codes(field_name),
            dx=dx,
            dtype=dtype,
            free_mask=self.mask,
            check=check_halos,
        )
        self.solution_shape = self.operator.dims
        self.owned_count = self.operator.owned_count
        self.halo = self.operator.halo
        self.timer = new_phase_timer()
        reductions = context.reductions
        if self.timer is not None:
            reductions = TimedReductions(reductions, self.timer)
        self.reductions = reductions
        #: Owned rows of the solver layout; ``None`` for MINRES, which reduces every row.
        self.space = None
        if solver != "minres":
            from tisolvers.utils.collective import CollectiveSpace

            bounds = ((0, self.owned_count), *((0, n) for n in self.solution_shape[1:]))
            self.space = CollectiveSpace(
                self.operator.layout(), bounds, reductions, dtype=dtype, name="imex_slab_space"
            )
        self.b = ti.field(dtype=dtype, shape=self.solution_shape, name="imex_slab_b")
        self.cached_lift_coeff: float | None = None
        self.lift_cache_refreshes = 0

    def layout(self) -> Any:
        """The scalar tisolvers layout of the owned layout."""
        return self.operator.layout()

    def solver_options(self) -> dict[str, Any]:
        """The solver's global reductions: the space, or the run's provider for MINRES."""
        if self.space is not None:
            return {"space": self.space}
        return {"reductions": self.reductions}

    def check_step(self, state: Any, dt: Any) -> float:
        """Check the state and ``dt`` of a step; return ``dt`` as a float (NaN is refused)."""
        self.check_field(state, "state")
        dt = float(dt)
        if not dt > 0.0:
            raise ValueError(f"SlabIMEXIntegrator.step requires dt > 0; got {dt}.")
        return dt

    def prepare_rhs(self, state: Any, rhs_callback: Any, dt: float, coeff: float) -> Any:
        """Set the coefficient and return the owned-layout right-hand side (collective)."""
        n, h = self.owned_count, self.halo
        if rhs_callback is None:
            self._load_b(self.b, state, n, h)
        else:
            rate = rhs_callback(state)
            self.check_field(rate, "rhs_callback rate")
            if self.dtype == ti.f32:
                self._assemble_b_f32(self.b, state, rate, n, h, dt)
            else:
                self._assemble_b_f64(self.b, state, rate, n, h, dt)
        self.operator.set_coeff(coeff)
        if self.has_dirichlet:
            # coeff derives from the agreed dt, so every rank refreshes (and exchanges) together.
            if self.cached_lift_coeff != coeff:
                self.operator.apply_to_storage(self.hg, self.g)
                self.cached_lift_coeff = coeff
                self.lift_cache_refreshes += 1
            self._project_rhs(self.b, self.hg, self.mask, n, h)
        return self.b

    def apply(self, out: Any, x: Any) -> None:
        """``out = A x`` with the slab operator (collective)."""
        self.operator.apply_A(out, x)

    def recover(self, state: Any, correction: Any) -> None:
        """Write the owned planes of ``state`` from the solution ``correction``."""
        n, h = self.owned_count, self.halo
        if self.has_dirichlet:
            self._recover_lifted(state, correction, self.mask, self.g, n, h)
            self.boundary_plan.writeback(state, field_name=self.field_name)
        else:
            self._recover(state, correction, n, h)

    def invalidate_lift_cache(self) -> None:
        """Recompute ``H g`` at the next step."""
        self.cached_lift_coeff = None

    def check_field(self, field: Any, role: str) -> None:
        if tuple(getattr(field, "shape", ())) != self.dims:
            raise ValueError(f"{role} has shape {tuple(field.shape)}, expected {self.dims}.")
        if int(getattr(field, "n", 1)) != 1 or int(getattr(field, "m", 1)) != 1:
            raise ValueError(f"{role} must be a scalar field.")
        if field.dtype != self.dtype:
            raise TypeError(f"{role} dtype {field.dtype} is not {self.dtype}.")

    def floating_fields(self, x: Any) -> dict[str, Any]:
        """Every floating buffer of the step, ``x`` (the solution) included."""
        prefix = "tipf.parallel.imex.SlabIMEXIntegrator"
        fields = {f"{prefix}._b": self.b, f"{prefix}._x": x}
        fields.update(self.operator.floating_fields())
        fields.update(self.boundary_plan.floating_fields())
        return fields

    @ti.func
    def _at(self, I, offset):
        J = I
        if ti.static(self.ndim == 2):
            J = ti.Vector([I[0] + offset, I[1]])
        else:
            J = ti.Vector([I[0] + offset, I[1], I[2]])
        return J

    @ti.kernel
    def _load_b(self, b: ti.template(), state: ti.template(), n: ti.i32, h: ti.i32):
        for I in ti.grouped(b):
            if I[0] < n:
                b[I] = state[self._at(I, h)]
            else:
                b[I] = 0.0

    @ti.kernel
    def _assemble_b_f64(
        self,
        b: ti.template(),
        state: ti.template(),
        rate: ti.template(),
        n: ti.i32,
        h: ti.i32,
        dt: ti.f64,
    ):
        for I in ti.grouped(b):
            if I[0] < n:
                S = self._at(I, h)
                b[I] = state[S] + dt * rate[S]
            else:
                b[I] = 0.0

    @ti.kernel
    def _assemble_b_f32(
        self,
        b: ti.template(),
        state: ti.template(),
        rate: ti.template(),
        n: ti.i32,
        h: ti.i32,
        dt: ti.f32,
    ):
        for I in ti.grouped(b):
            if I[0] < n:
                S = self._at(I, h)
                b[I] = state[S] + dt * rate[S]
            else:
                b[I] = 0.0

    @ti.kernel
    def _project_rhs(
        self, b: ti.template(), hg: ti.template(), mask: ti.template(), n: ti.i32, h: ti.i32
    ):
        # b' = P(b - Hg), as the serial step computes it.
        for I in ti.grouped(b):
            if I[0] < n:
                S = self._at(I, h)
                shifted = b[I] - hg[S]
                b[I] = shifted * mask[S]

    @ti.kernel
    def _recover(self, state: ti.template(), x: ti.template(), n: ti.i32, h: ti.i32):
        for I in ti.grouped(x):
            if I[0] < n:
                state[self._at(I, h)] = x[I]

    @ti.kernel
    def _recover_lifted(
        self,
        state: ti.template(),
        x: ti.template(),
        mask: ti.template(),
        g: ti.template(),
        n: ti.i32,
        h: ti.i32,
    ):
        # u = P w + g on the owned planes.
        for I in ti.grouped(x):
            if I[0] < n:
                S = self._at(I, h)
                state[S] = x[I] * mask[S] + g[S]


def _default_restart(solver: str) -> int:
    """The restart length the solver class takes when none is given, as the IMEX step does."""
    signature = inspect.signature(IMEXIntegrator._resolve_solver(solver).__init__)
    return int(signature.parameters["restart"].default)


class SlabIMEXIntegrator(IMEXIntegrator):
    """The IMEX step of :class:`tipf.integrators.IMEXIntegrator` on one rank's x-slab.

    A forwarding constructor: the step is the shared one, on :class:`SlabIMEXStepOps`.
    ``boundary_plan`` is the field-bound plan compiled on the rank's
    :class:`~tipf.grid.slab_grid.SlabGrid`; ``state`` and the explicit rate have its storage
    shape. ``solver`` is ``minres``, ``gmres`` or ``fgmres``. Construction is collective;
    ``solver``, ``stiff_coeff`` (>= 0, not NaN) and the size of the FGMRES basis are checked
    before anything is allocated or any schedule is built, so a call every rank makes alike
    fails on every rank before the first collective.

    A non-converged solve (any nonzero status) raises ``RuntimeError`` on every rank when
    ``raise_on_nonconvergence`` is true: the status is a function of globally reduced values,
    so every rank takes the same branch. With ``raise_on_nonconvergence=False`` the state is
    left at ``uⁿ`` and the caller reads :attr:`last_result`; the x-slab strategy uses this to
    raise at the collective step boundary instead.
    """

    def __init__(
        self,
        context: Any,
        dx: float,
        *,
        stiff_coeff: float,
        boundary_plan: Any,
        field_name: str = "phis",
        solver: str = "minres",
        rtol: float | None = None,
        atol: float = 1e-14,
        maxiter: int = 500,
        dtype: Any = ti.f64,
        raise_on_nonconvergence: bool = True,
        check_halos: bool = False,
    ) -> None:
        solver_key = str(solver).lower()
        self._resolve_solver(solver_key)
        stiff = float(stiff_coeff)
        if not stiff >= 0.0:
            raise ValueError(f"stiff_coeff must be >= 0; got {stiff}.")
        field_name = str(field_name)
        ops = SlabIMEXStepOps(
            context,
            boundary_plan,
            field_name=field_name,
            dx=float(dx),
            dtype=dtype,
            check_halos=check_halos,
            solver=solver_key,
        )
        super().__init__(
            ops.dims,
            dx,
            stiff_coeff=stiff_coeff,
            boundary_plan=boundary_plan,
            field_name=field_name,
            solver=solver_key,
            rtol=rtol,
            atol=atol,
            maxiter=maxiter,
            dtype=dtype,
            raise_on_nonconvergence=raise_on_nonconvergence,
            step_ops=ops,
            space=ops.space,
        )
        self.context = context
        self.grid = ops.grid
        self.layout_dims = ops.solution_shape
        self.owned_count = ops.owned_count
        self.halo = ops.halo

    def apply_inline(self, state_elem: Any, rate_elem: Any, dt: Any) -> Any:
        """Not supported: the implicit substep is a global solve.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError(
            "SlabIMEXIntegrator has no per-element apply_inline; drive it via step()."
        )

    def exchange_bytes(self) -> dict[str, dict[str, int]]:
        """Bytes this rank sends and receives per operand exchange (payload only)."""
        return self.operator.exchange.bytes_per_refresh()

    def timings(self) -> dict[str, Any] | None:
        """The solve's timers and counters, or ``None`` when timing is off.

        ``applications`` is the operator's counter; ``solves`` and ``iterations`` count the
        linear solves and their iterations; ``solve``, ``matvec``, ``exchange`` and
        ``reductions`` are ``{"seconds", "count"}`` (``exchange`` per phase, as
        :class:`~tipf.parallel.slab.SlabHaloExchange` records it).
        """
        timer = self._step_ops.timer
        if timer is None:
            return None
        operator_timer = self.operator.timer
        # An exchange put in place of the operator's (a test double) may keep no timer.
        exchange_timer = getattr(self.operator.exchange, "timer", None)
        return {
            "applications": int(self.operator.applications),
            "solves": timer.count("solve"),
            "iterations": timer.count("iterations"),
            "solve": {"seconds": timer.seconds("solve"), "count": timer.count("solve")},
            "matvec": {
                "seconds": operator_timer.seconds("matvec") if operator_timer else 0.0,
                "count": operator_timer.count("matvec") if operator_timer else 0,
            },
            "exchange": exchange_timer.as_dict() if exchange_timer is not None else {},
            "reductions": {
                "seconds": timer.seconds("reductions"),
                "count": timer.count("reductions"),
            },
        }

    def allocation_records(self) -> list[dict[str, Any]]:
        """Allocation records of the integrator's per-point buffers, the solver's included.

        One record per field: the owned-layout solver vectors (``b``, ``x``, the Laplacian
        scratch, and every work vector and Krylov basis of the solver, named
        ``imex.<solver>.<attribute>``), and the ghosted operand in the storage layout. The
        boundary plan's ``g``, mask and ``H g`` buffer are the plan's and recorded with it.
        """
        operator = self.operator
        named: list[tuple[str, Any, str]] = [
            ("imex.b", self._b, "owned"),
            ("imex.x", self._x, "owned"),
            ("imex.helmholtz_scratch", operator._scratch, "owned"),
            ("imex.operand", operator._operand, "storage"),
        ]
        named += layout_fields(self._solver, self.layout_dims, f"imex.{self.solver_kind}")
        return buffer_records(self.grid, named)


__all__ = [
    "SlabHelmholtzOperator",
    "SlabIMEXIntegrator",
    "SlabIMEXStepOps",
    "SlabVariableHelmholtzOperator",
]
