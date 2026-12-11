"""Scalar IMEX on x-slabs: the distributed Helmholtz operator and the lifted solve.

One IMEX step solves ``H u = b`` with ``H = I + c·(-Δ_h)`` (axial 5-point in 2-D, 7-point in
3-D), ``c = dt·L·κ`` and the owned right-hand side ``b = uⁿ + dt·rate(uⁿ)``. The Krylov
recurrence stays in tisolvers (INV-IMP-4); this module supplies the operator and injects the
run's reduction provider (``context.reductions``) into the MINRES solver, so every dot product
and norm of the solve is a global sum, bitwise identical on every rank.

Layouts
    The solver vectors (``b``, ``x`` and every MINRES work vector) have the *owned layout*:
    shape ``(P, ny[, nz])`` with ``P = ceil(Nx/R)`` on every rank, so every rank compiles the
    same kernels. Rows ``[0, owned_count)`` are the rank's owned planes; a rank that owns fewer
    than ``P`` planes has padding rows, on which the operator is the identity and ``b`` is
    zero. MINRES starts from ``x = 0``, so every Krylov vector stays zero there and the
    padding never enters a reduction. Ghost planes are never part of a solver vector.

    The state, the explicit rate, the prescribed values ``g``, the free mask and the cached
    ``Hg`` live in the model's padded storage layout (:class:`~tipf.grid.slab_grid.SlabGrid`).

The operator
    Every application ``y = H x`` copies the owned rows of ``x`` into a persistent ghosted
    operand (storage layout), refreshes the operand's ghost planes over a :mod:`tidist` slab
    schedule built under the x topology of the field's compiled boundary policy, applies the
    stencil through the rank's compiled neighbour map on the owned rows, and writes ``y``.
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

Timing
    With ``NW_TIPF_TIMING`` set (:mod:`tipf.parallel.timing`) the operator times its stencil
    kernels and its operand exchange separately, the integrator times each solve and wraps
    the reduction provider in :class:`~tipf.parallel.timing.TimedReductions`;
    :meth:`SlabIMEXIntegrator.timings` reports them with the ``applications`` counter.
    Without it none of this runs.

The arithmetic of each row follows the serial operators term by term (the Laplacian stored
before the combine, the lifted rows as ``P(Hx̃) + (x - x̃)``), so a one-rank slab run
reproduces the serial IMEX step; across ranks only the summation order of the reductions
differs.

No ``from __future__ import annotations``: the kernels take ``ti.template()`` arguments.
"""

import math
from typing import Any

import numpy as np
import taichi as ti

from tipf.grid.slab_grid import is_slab_grid
from tipf.integrators.base import TimeIntegrator
from tipf.integrators.imex import (
    IMEXIntegrator,
    IMEXStepResult,
    default_imex_rtol,
    nonconvergence_message,
)
from tipf.integrators.operators import scalar_layout
from tipf.parallel.timing import TimedReductions, new_phase_timer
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

    Construction is collective (it builds and validates one exchange schedule).
    """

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
        from tipf.parallel.slab import SlabHaloExchange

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
            {_OPERAND: self._operand},
            {_OPERAND: tuple(face_codes)},
            check=check,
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
        self._exchange.refresh(_OPERAND)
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
class SlabIMEXIntegrator(TimeIntegrator):
    """The IMEX step of :class:`tipf.integrators.IMEXIntegrator` on one rank's x-slab.

    ``boundary_plan`` is the field-bound plan compiled on the rank's
    :class:`~tipf.grid.slab_grid.SlabGrid`; ``state`` and the explicit rate have its storage
    shape. Only ``solver="minres"`` has distributed reductions; the solver gets
    ``reductions=context.reductions``. Construction is collective.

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
        from tisolvers.linear import MINRESSolver

        solver_key = str(solver).lower()
        if solver_key != "minres":
            raise ValueError(
                f"SlabIMEXIntegrator supports solver='minres' only; got {solver!r} "
                "(GMRES and FGMRES have no distributed reductions yet)."
            )
        grid = boundary_plan.plan.grid
        if not is_slab_grid(grid):
            raise TypeError("SlabIMEXIntegrator needs a boundary plan compiled on a SlabGrid.")
        field_name = str(field_name)
        storage = tuple(int(n) for n in grid.d_size)
        bound = boundary_plan.fields[field_name]
        if tuple(bound.shape) != storage:
            raise ValueError(f"bound field {field_name!r} shape {bound.shape} is not {storage}.")
        if int(getattr(bound, "n", 1)) != 1 or int(getattr(bound, "m", 1)) != 1:
            raise ValueError(f"boundary_plan field {field_name!r} must be scalar for IMEX.")
        if bound.dtype != dtype:
            raise TypeError(f"bound field dtype {bound.dtype} is not {dtype}.")
        self._stiff_coeff = float(stiff_coeff)
        if self._stiff_coeff < 0.0:
            raise ValueError(f"stiff_coeff must be >= 0; got {self._stiff_coeff}.")

        self.context = context
        self.grid = grid
        self.dims = storage
        self.ndim = len(storage)
        self.dx = float(dx)
        self.dtype = dtype
        self.boundary_plan = boundary_plan
        self.field_name = field_name
        self.solver_kind = solver_key
        # Metadata, as on the serial integrator: a uniform policy's kind or the policy itself.
        self.bc = IMEXIntegrator._resolved_policy_code(
            boundary_plan.plan.policy(field_name), self.ndim
        )
        self._rtol = float(rtol) if rtol is not None else default_imex_rtol(dtype, strategy=False)
        self._atol = float(atol)
        self._maxiter = int(maxiter)
        self._raise_on_nonconvergence = bool(raise_on_nonconvergence)

        self._g = boundary_plan.prescribed_field(field_name)
        self._has_dirichlet = self._g is not None
        self._mask = boundary_plan.free_mask(field_name) if self._has_dirichlet else None
        # H g lives in the plan's lift scratch (storage layout, owned planes written).
        self._hg = boundary_plan.lift_scratch(field_name) if self._has_dirichlet else None
        self._operator = SlabHelmholtzOperator(
            context,
            grid,
            boundary_plan.neighbor_map(field_name),
            boundary_plan.plan.face_codes(field_name),
            dx=self.dx,
            dtype=dtype,
            free_mask=self._mask,
            check=check_halos,
        )
        self.layout_dims = self._operator.dims
        self.owned_count = self._operator.owned_count
        self.halo = self._operator.halo
        self._timer = new_phase_timer()
        reductions = context.reductions
        if self._timer is not None:
            reductions = TimedReductions(reductions, self._timer)
        self._solver = MINRESSolver(
            layout=self._operator.layout(), dtype=dtype, reductions=reductions
        )
        self._solver.set_operator(self._operator.apply_A)
        self._b = ti.field(dtype=dtype, shape=self.layout_dims, name="imex_slab_b")
        self._x = ti.field(dtype=dtype, shape=self.layout_dims, name="imex_slab_x")
        self._cached_lift_coeff: float | None = None
        self._lift_cache_refreshes = 0

        #: Diagnostics of the most recent step (None before the first).
        self.last_result: IMEXStepResult | None = None

    @property
    def operator(self) -> SlabHelmholtzOperator:
        return self._operator

    @property
    def solver(self) -> Any:
        return self._solver

    @property
    def lift_cache_refreshes(self) -> int:
        """How many times ``H g`` was recomputed."""
        return self._lift_cache_refreshes

    def invalidate_lift_cache(self) -> None:
        """Recompute ``H g`` at the next step (collective use: call it on every rank)."""
        self._cached_lift_coeff = None

    def step(self, state: Any, rhs_callback: Any, dt: float) -> Any:
        """Advance the storage-layout ``state`` from ``uⁿ`` to ``uⁿ⁺¹`` in place (collective).

        ``rhs_callback(state)`` returns the explicit rate in the storage layout; ``None``
        means zero. Diagnostics go to :attr:`last_result`.
        """
        self._check_storage(state, "state")
        dt = float(dt)
        if not dt > 0.0:
            raise ValueError(f"SlabIMEXIntegrator.step requires dt > 0; got {dt}.")
        n, h = self.owned_count, self.halo
        if rhs_callback is None:
            self._load_b(self._b, state, n, h)
        else:
            rate = rhs_callback(state)
            self._check_storage(rate, "rhs_callback rate")
            if self.dtype == ti.f32:
                self._assemble_b_f32(self._b, state, rate, n, h, dt)
            else:
                self._assemble_b_f64(self._b, state, rate, n, h, dt)

        coeff = dt * self._stiff_coeff
        self._operator.set_coeff(coeff)
        if self._has_dirichlet:
            # coeff derives from the agreed dt, so every rank refreshes (and exchanges) together.
            if self._cached_lift_coeff != coeff:
                self._operator.apply_to_storage(self._hg, self._g)
                self._cached_lift_coeff = coeff
                self._lift_cache_refreshes += 1
            self._project_rhs(self._b, self._hg, self._mask, n, h)

        timer = self._timer
        started = timer.begin() if timer is not None else 0.0
        status, iters, residual = self._solver.solve(
            self._b, self._x, rtol=self._rtol, atol=self._atol, maxiter=self._maxiter
        )
        if timer is not None:
            timer.end("solve", started)
            timer.add("iterations", 0.0, count=int(iters))
        result = IMEXStepResult(
            linear_status=int(status),
            linear_iters=int(iters),
            linear_residual=float(residual),
            converged=(int(status) == 0),
            dt=dt,
            # The ||b'|| MINRES reduced for its stopping rule: global, no extra reduction.
            rhs_norm=float(self._solver.last_rhs_norm),
        )
        self.last_result = result
        if not result.converged:
            if self._raise_on_nonconvergence:
                raise RuntimeError(nonconvergence_message(result))
            return state
        if self._has_dirichlet:
            self._recover_lifted(state, self._x, self._mask, self._g, n, h)
            self.boundary_plan.writeback(state, field_name=self.field_name)
        else:
            self._recover(state, self._x, n, h)
        return state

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
        return self._operator.exchange.bytes_per_refresh()

    def timings(self) -> dict[str, Any] | None:
        """The solve's timers and counters, or ``None`` when timing is off.

        ``applications`` is the operator's counter; ``solves`` and ``iterations`` count the
        MINRES solves and their iterations; ``solve``, ``matvec``, ``exchange`` and
        ``reductions`` are ``{"seconds", "count"}`` (``exchange`` per phase, as
        :class:`~tipf.parallel.slab.SlabHaloExchange` records it).
        """
        timer = self._timer
        if timer is None:
            return None
        operator_timer = self._operator.timer
        exchange_timer = self._operator.exchange.timer
        return {
            "applications": int(self._operator.applications),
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

    def floating_fields(self) -> dict[str, Any]:
        """Every floating buffer the integrator owns, for the precision registry."""
        prefix = "tipf.parallel.imex.SlabIMEXIntegrator"
        fields = {f"{prefix}._b": self._b, f"{prefix}._x": self._x}
        fields.update(self._operator.floating_fields())
        fields.update(self.boundary_plan.floating_fields())
        return fields

    def allocation_records(self) -> list[dict[str, Any]]:
        """Allocation records of the integrator's per-point buffers, MINRES's included.

        One record per field: the owned-layout solver vectors (``b``, ``x``, the Laplacian
        scratch and every MINRES work vector of the layout's shape), and the ghosted operand
        in the storage layout. The boundary plan's ``g``, mask and ``H g`` buffer are the
        plan's and recorded with it.
        """
        layout = tuple(self.layout_dims)
        named: list[tuple[str, Any, str]] = [
            ("imex.b", self._b, "owned"),
            ("imex.x", self._x, "owned"),
            ("imex.helmholtz_scratch", self._operator._scratch, "owned"),
            ("imex.operand", self._operator._operand, "storage"),
        ]
        for attr, value in sorted(vars(self._solver).items()):
            if isinstance(value, ti.Field) and tuple(value.shape) == layout:
                named.append((f"imex.minres.{attr}", value, "owned"))
        records = []
        for name, f, kind in named:
            shape = [int(n) for n in f.shape]
            dtype = np.dtype(np.float64 if f.dtype == ti.f64 else np.float32)
            elements = math.prod(shape)
            records.append(
                {
                    "field": name,
                    "kind": "field",
                    "layout": kind,
                    "shape": shape,
                    "components": 1,
                    "dtype": str(dtype),
                    "owned_planes": [self.grid.owned_start, self.grid.owned_stop],
                    "elements": elements,
                    "bytes": elements * dtype.itemsize,
                    "int32_ok": elements <= _INT32_MAX,
                }
            )
        return records

    def _check_storage(self, field: Any, role: str) -> None:
        if tuple(getattr(field, "shape", ())) != self.dims:
            raise ValueError(f"{role} has shape {tuple(field.shape)}, expected {self.dims}.")
        if int(getattr(field, "n", 1)) != 1 or int(getattr(field, "m", 1)) != 1:
            raise ValueError(f"{role} must be a scalar field.")
        if field.dtype != self.dtype:
            raise TypeError(f"{role} dtype {field.dtype} is not {self.dtype}.")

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


__all__ = ["SlabHelmholtzOperator", "SlabIMEXIntegrator"]
