"""Backward Euler on x-slabs: the field operations of :class:`ImplicitFDStrategy` on one rank.

They serve binary Allen-Cahn (one component) and KKS (one component per phase) alike.

The Newton and Krylov recurrences stay in tisolvers (INV-IMP-4). They run on a
:class:`tisolvers.utils.collective.CollectiveSpace` over the rank's owned planes, so every
norm and inner product is global and every rank takes the same branches.

Layouts
    The solver vectors have the *owned layout* ``(P, ny[, nz])`` with ``P = ceil(Nx/R)`` on
    every rank, without ghost planes. Rows past the rank's owned planes are padding: the
    residual is the identity there and the first iterate is zero, so every Newton and Krylov
    vector stays zero on them. The model fields, the step-start snapshots, the Dirichlet
    values ``g`` and the free mask live in the padded storage layout
    (:class:`~tipf.grid.slab_grid.SlabGrid`).

Ghost planes
    :meth:`SlabImplicitOps.load_state` writes the candidate ``g + P x`` on the owned planes
    only, so a rate stage that reads a neighbour needs a refresh after every load. A missed
    refresh in a perturbed evaluation gives a wrong Jacobian and not necessarily a wrong
    solution. In check mode ``load_state`` and the step-start snapshot therefore carry NaN on
    every plane outside the owned range: a read without a refresh makes the residual
    non-finite and the solve fails on every rank.

No ``from __future__ import annotations``: the kernels take ``ti.template()`` arguments.
"""

import zlib
from collections.abc import Iterable
from typing import Any

import taichi as ti

from tipf.grid.slab_grid import is_slab_grid
from tipf.parallel.admission import IMPLICIT_KRYLOV
from tipf.parallel.imex import SlabVariableHelmholtzOperator
from tipf.parallel.slab import (
    buffer_records,
    check_basis_capacity,
    layout_fields,
    poison_ghost_planes,
)
from tipf.parallel.timing import TimedReductions, new_phase_timer
from tisolvers.utils import native_field


@ti.data_oriented
class SlabImplicitOps:
    """:class:`~tipf.Sim_managers.strategies.implicit_fd.SerialImplicitOps` on one rank's x-slab.

    Construction is local: nothing here waits for a peer. The arguments are the same on every
    rank, so a refused combination is refused by every rank.

    Args:
        context: the run's :class:`tidist.DistributedContext`.
        model: the phase-field model, built on a :class:`~tipf.grid.slab_grid.SlabGrid`.
        boundary_plan: the model's bound boundary plan.
        free_mask: the free mask of ``phis``, or ``None`` without a Dirichlet face.
        halo_exchange: the model's :class:`~tipf.parallel.slab.SlabHaloExchange`; its check
            mode is also this class's.
        krylov: inner Krylov method, ``gmres`` or ``fgmres``.
        max_restart: restart length the inner solver's basis is allocated for.
        dtype: must be ``ti.f64``.

    Raises:
        TypeError: the model's grid is not a slab.
        ValueError: a Krylov method or a dtype outside the distributed envelope, or a Krylov
            basis beyond the int32 index range.
    """

    def __init__(
        self,
        context: Any,
        model: Any,
        boundary_plan: Any,
        free_mask: Any,
        halo_exchange: Any,
        *,
        krylov: str,
        max_restart: int,
        dtype: Any,
    ) -> None:
        from tisolvers.nonlinear import NonlinLayout
        from tisolvers.utils.collective import CollectiveSpace

        grid = getattr(model, "grid", None)
        if not is_slab_grid(grid):
            raise TypeError("SlabImplicitOps needs a model built on a SlabGrid.")
        if krylov not in IMPLICIT_KRYLOV:
            raise ValueError(
                f"x_slab runs implicit_fd with {' and '.join(map(repr, IMPLICIT_KRYLOV))} only; "
                f"got krylov={krylov!r}."
            )
        if dtype != ti.f64:
            raise ValueError(f"x_slab runs implicit_fd in f64 only; got {dtype}.")
        self._context = context
        phis = model.phis
        storage = tuple(int(n) for n in grid.d_size)
        self.grid = grid
        self.ndim = len(storage)
        self.components = int(phis.n)
        self.halo = int(grid.halo)
        self.owned_count = int(grid.owned_count)
        self.solution_shape = (storage[0] - 2 * self.halo, *storage[1:])
        self.krylov = krylov
        check_basis_capacity(krylov.upper(), max_restart, self.solution_shape)

        self._mask = free_mask
        self._g = boundary_plan.prescribed_field("phis") if free_mask is not None else None
        self._exchange = halo_exchange
        self._check = bool(getattr(halo_exchange, "check", False))
        self.timer = new_phase_timer()
        reductions = context.reductions
        if self.timer is not None:
            reductions = TimedReductions(reductions, self.timer)
        self.layout = NonlinLayout(
            ndim=self.ndim, dims=self.solution_shape, kind="vector", vec_dim=self.components
        )
        bounds = ((0, self.owned_count), *((0, n) for n in self.solution_shape[1:]))
        #: The run's reduction provider, timed when the timers are on.
        self.reductions = reductions
        self.space = CollectiveSpace(
            self.layout, bounds, reductions, dtype=dtype, name="implicit_slab_space"
        )

    # -- the solver's side ----------------------------------------------------------------------

    def solver_options(self) -> dict[str, Any]:
        """The space every reduction of the Newton and Krylov solves runs on."""
        return {"space": self.space}

    def agree_step(self, dt: float, dt_c: float | None = None) -> None:
        """Compare ``dt`` and, for a model with a concentration, ``dt_c`` across the ranks.

        One collective. Every check and count the step derives from the two then has the same
        outcome on every rank.

        Raises:
            tisolvers.utils.collective.CollectiveFailure: (every rank) the ranks differ.
        """
        if dt_c is None:
            values, names = (dt,), ("dt",)
        else:
            values, names = (dt, dt_c), ("dt", "dt_c")
        self.space.agree(values, names=names, what="implicit_fd step")

    def agree_outcome(self, result: dict[str, Any]) -> None:
        """Compare the solve's status and iteration counts across the ranks, one collective.

        They come from global values already. The comparison turns a rank-local decision into
        an error on every rank; without it the ranks would part here and wait for each other
        in the next exchange.

        Raises:
            tisolvers.utils.collective.CollectiveFailure: (every rank) the ranks differ.
        """
        self.space.agree(
            (
                float(zlib.crc32(str(result.get("status")).encode())),
                int(result.get("iters", 0)),
                int(result.get("total_krylov_iters", 0)),
            ),
            names=("status", "Newton iterations", "Krylov iterations"),
            what="implicit_fd Newton solve",
        )

    def sum_over_ranks(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Element-wise sum over the ranks, the same bits on every rank (collective)."""
        return tuple(self.reductions.sum_floats(tuple(values)))

    def concentration_ops(self, model: Any, boundary_plan: Any, dtype: Any) -> Any:
        """The operations of the linearly implicit concentration solve on this slab, with this
        solve's reductions and check mode (collective)."""
        return SlabConcentrationOps(
            self._context,
            model,
            boundary_plan,
            reductions=self.reductions,
            check=self._check,
            dtype=dtype,
        )

    def allocation_records(
        self,
        solver: Any,
        *,
        x: Any,
        F: Any,
        snapshots: dict[str, Any],
        extra: Iterable[tuple[str, Any, str]] = (),
    ) -> list[dict]:
        """Allocation records of the solve: the unknown and the residual, the step-start
        ``snapshots`` (name -> storage-layout field, recorded as ``implicit.<name>``), and
        every vector and basis of the Newton solver (``implicit.newton.*``) and of its inner
        Krylov solver (``implicit.<krylov>.*``). ``extra`` adds ``(name, field, layout)``."""
        named = [
            ("implicit.x", x, "owned"),
            ("implicit.F", F, "owned"),
            *((f"implicit.{name}", field, "storage") for name, field in snapshots.items()),
            *layout_fields(solver, self.solution_shape, "implicit.newton"),
            *layout_fields(solver.linear_solver, self.solution_shape, f"implicit.{self.krylov}"),
            *extra,
        ]
        return buffer_records(self.grid, named)

    # -- the model's side -----------------------------------------------------------------------

    def refresh(self, name: str) -> None:
        """Make the ghost planes of model field ``name`` current (collective)."""
        self._exchange.refresh(name)

    def post(self, name: str) -> None:
        """Start the exchange of model field ``name``; a later :meth:`refresh` completes it."""
        self._exchange.start(name)

    def snapshot(self, phi_old: Any, phis: Any) -> None:
        """``phi_old <- phis``. In check mode the snapshot's ghost planes are NaN, and so are
        those of ``phis`` whenever the strategy restores it."""
        native_field.copy(phi_old, phis)
        if self._check:
            poison_ghost_planes(phi_old, self.grid)

    def seed(self, x: Any, phi_old: Any) -> None:
        """``x <- P phi_old`` on the owned rows, zero on the padding rows."""
        if self._mask is None:
            self._seed(x, phi_old, self.owned_count, self.halo)
        else:
            self._seed_projected(x, phi_old, self._mask, self.owned_count, self.halo)

    def load_state(self, phis: Any, x: Any) -> None:
        """``phis <- g + P x`` on the owned planes; the ghost planes are left out of date."""
        if self._check:
            poison_ghost_planes(phis, self.grid)
        if self._mask is None:
            self._load(phis, x, self.owned_count, self.halo)
        else:
            self._load_lifted(phis, x, self._mask, self._g, self.owned_count, self.halo)

    def assemble(self, F: Any, x: Any, phis: Any, phi_old: Any, rate: Any, dt: float) -> None:
        """The projected backward-Euler residual on the owned rows, ``F = x`` on the padding."""
        n, h = self.owned_count, self.halo
        if self._mask is None:
            self._assemble(F, x, phi_old, rate, n, h, dt)
        else:
            self._assemble_projected(F, x, phis, phi_old, rate, self._mask, n, h, dt)

    # -- kernels: I indexes the owned layout, S the storage -------------------------------------

    @ti.func
    def _storage(self, I, halo):
        S = I
        if ti.static(self.ndim == 2):
            S = ti.Vector([I[0] + halo, I[1]])
        else:
            S = ti.Vector([I[0] + halo, I[1], I[2]])
        return S

    @ti.func
    def _zero(self, x: ti.template(), I):
        # The whole element, like every other store of these kernels.
        x[I] = ti.Vector.zero(ti.f64, self.components)

    @ti.kernel
    def _seed(self, x: ti.template(), phi_old: ti.template(), n: ti.i32, h: ti.i32):
        for I in ti.grouped(x):
            if I[0] < n:
                x[I] = phi_old[self._storage(I, h)]
            else:
                self._zero(x, I)

    @ti.kernel
    def _seed_projected(
        self, x: ti.template(), phi_old: ti.template(), mask: ti.template(), n: ti.i32, h: ti.i32
    ):
        for I in ti.grouped(x):
            if I[0] < n:
                S = self._storage(I, h)
                x[I] = phi_old[S] * mask[S]
            else:
                self._zero(x, I)

    @ti.kernel
    def _load(self, phis: ti.template(), x: ti.template(), n: ti.i32, h: ti.i32):
        for I in ti.grouped(x):
            if I[0] < n:
                phis[self._storage(I, h)] = x[I]

    @ti.kernel
    def _load_lifted(
        self,
        phis: ti.template(),
        x: ti.template(),
        mask: ti.template(),
        g: ti.template(),
        n: ti.i32,
        h: ti.i32,
    ):
        # The scalar g of a one-component field is added to its only component.
        for I in ti.grouped(x):
            if I[0] < n:
                S = self._storage(I, h)
                phis[S] = x[I] * mask[S] + g[S]

    # dt is an f64 argument and each row follows the serial kernels term by term, so one rank
    # reproduces the serial residual.
    @ti.kernel
    def _assemble(
        self,
        F: ti.template(),
        x: ti.template(),
        phi_old: ti.template(),
        rate: ti.template(),
        n: ti.i32,
        h: ti.i32,
        dt: ti.f64,
    ):
        for I in ti.grouped(x):
            if I[0] < n:
                S = self._storage(I, h)
                F[I] = x[I] - phi_old[S] - dt * rate[S]
            else:
                F[I] = x[I]

    @ti.kernel
    def _assemble_projected(
        self,
        F: ti.template(),
        x: ti.template(),
        phis: ti.template(),
        phi_old: ti.template(),
        rate: ti.template(),
        mask: ti.template(),
        n: ti.i32,
        h: ti.i32,
        dt: ti.f64,
    ):
        for I in ti.grouped(x):
            if I[0] < n:
                S = self._storage(I, h)
                is_free = mask[S]
                F[I] = is_free * (phis[S] - phi_old[S] - dt * rate[S]) + (1 - is_free) * x[I]
            else:
                F[I] = x[I]


@ti.data_oriented
class SlabConcentrationOps:
    """:class:`~tipf.integrators.implicit_c.SerialConcentrationOps` on one rank's x-slab.

    The solver vectors have the owned layout, scalar; padding rows are identities with a zero
    right-hand side. The operator owns the exchanges of its operand and of ``D_eff``, both
    under the ``c`` topology. The increment is written on the owned planes only.

    Construction is collective (the operator builds its two exchanges).
    """

    def __init__(
        self,
        context: Any,
        model: Any,
        boundary_plan: Any,
        *,
        reductions: Any,
        check: bool,
        dtype: Any,
    ) -> None:
        from tisolvers.utils.collective import CollectiveSpace

        grid = model.grid
        self._mask = boundary_plan.free_mask("c")
        self.operator = SlabVariableHelmholtzOperator(
            context,
            grid,
            boundary_plan.neighbor_map("c"),
            boundary_plan.plan.face_codes("c"),
            coefficient=model.D_eff,
            dx=model.dx,
            dtype=dtype,
            free_mask=self._mask,
            check=check,
        )
        self.ndim = self.operator.ndim
        self.halo = self.operator.halo
        self.owned_count = self.operator.owned_count
        self.solution_shape = self.operator.dims
        bounds = ((0, self.owned_count), *((0, n) for n in self.solution_shape[1:]))
        self.space = CollectiveSpace(
            self.layout(), bounds, reductions, dtype=dtype, name="implicit_c_slab_space"
        )
        self.b = ti.field(dtype=dtype, shape=self.solution_shape, name="implicit_c_slab_b")

    def layout(self) -> Any:
        return self.operator.layout()

    def solver_options(self) -> dict[str, Any]:
        """The space every reduction of the CG solve runs on."""
        return {"space": self.space}

    def refresh_coefficient(self) -> None:
        """Make the ghost planes of ``D_eff`` current (collective)."""
        self.operator.refresh_coefficient()

    def prepare_rhs(self, rate: Any, dt: float) -> Any:
        """``b = dt rate`` on the owned free rows, zero on prescribed and padding rows."""
        if self._mask is None:
            self._assemble_b(self.b, rate, self.owned_count, self.halo, dt)
        else:
            self._assemble_b_free(self.b, rate, self._mask, self.owned_count, self.halo, dt)
        self.operator.set_coeff(dt)
        return self.b

    def apply(self, y: Any, x: Any) -> None:
        """The operator's product, one operand exchange (collective)."""
        self.operator.apply_A(y, x)

    def agree_outcome(self, status: int, iters: int) -> None:
        """Compare the solve's status and iteration count across the ranks, one collective.

        Raises:
            tisolvers.utils.collective.CollectiveFailure: (every rank) the ranks differ.
        """
        self.space.agree(
            (status, iters),
            names=("status", "iterations"),
            what="implicit_fd concentration solve",
        )

    def add_increment(self, c: Any, x: Any) -> None:
        """``c[0] += x`` on the owned planes."""
        self._add_increment(c, x, self.owned_count, self.halo)

    def exchange_bytes(self) -> dict[str, dict[str, int]]:
        """Bytes this rank sends and receives per operand and per ``D_eff`` exchange."""
        operator = self.operator
        return {
            **operator.exchange.bytes_per_refresh(),
            **operator.coefficient_exchange.bytes_per_refresh(),
        }

    def timings(self) -> dict[str, Any]:
        """The operator's counter and timers; call it only when the timers are on."""
        operator = self.operator
        return {
            "applications": int(operator.applications),
            "matvec": {
                "seconds": operator.timer.seconds("matvec"),
                "count": operator.timer.count("matvec"),
            },
            "exchange": operator.exchange.timer.as_dict(),
            "coefficient_exchange": operator.coefficient_exchange.timer.as_dict(),
        }

    def named_buffers(self, solver: Any, x: Any) -> list[tuple[str, Any, str]]:
        """``(name, field, layout)`` of the solve's buffers; ``D_eff`` is the model's."""
        operator = self.operator
        return [
            ("implicit.c.b", self.b, "owned"),
            ("implicit.c.x", x, "owned"),
            ("implicit.c.helmholtz_scratch", operator._scratch, "owned"),
            ("implicit.c.operand", operator._operand, "storage"),
            *layout_fields(solver, self.solution_shape, "implicit.c.cg"),
        ]

    def floating_fields(self) -> dict[str, Any]:
        """The right-hand side and the operator's buffers, for the precision registry."""
        prefix = "tipf.parallel.implicit.SlabConcentrationOps"
        return {f"{prefix}.b": self.b, **self.operator.floating_fields()}

    # -- kernels: I indexes the owned layout, S the storage -------------------------------------

    @ti.func
    def _storage(self, I, halo):
        S = I
        if ti.static(self.ndim == 2):
            S = ti.Vector([I[0] + halo, I[1]])
        else:
            S = ti.Vector([I[0] + halo, I[1], I[2]])
        return S

    @ti.kernel
    def _assemble_b(self, b: ti.template(), rate: ti.template(), n: ti.i32, h: ti.i32, dt: ti.f64):
        for I in ti.grouped(b):
            if I[0] < n:
                b[I] = dt * rate[self._storage(I, h)][0]
            else:
                b[I] = 0.0

    @ti.kernel
    def _assemble_b_free(
        self,
        b: ti.template(),
        rate: ti.template(),
        mask: ti.template(),
        n: ti.i32,
        h: ti.i32,
        dt: ti.f64,
    ):
        for I in ti.grouped(b):
            if I[0] < n:
                S = self._storage(I, h)
                b[I] = (dt * rate[S][0]) * mask[S]
            else:
                b[I] = 0.0

    @ti.kernel
    def _add_increment(self, c: ti.template(), x: ti.template(), n: ti.i32, h: ti.i32):
        for I in ti.grouped(x):
            if I[0] < n:
                S = self._storage(I, h)
                cell = c[S]
                cell[0] += x[I]
                c[S] = cell


__all__ = ["SlabConcentrationOps", "SlabImplicitOps"]
