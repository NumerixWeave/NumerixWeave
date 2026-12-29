"""Linearly implicit KKS concentration update through tisolvers CG (issue #977 item 4, option D3).

One SPD linear solve per φ step replaces the forward-Euler ``compute_c``:

``(I − Δt ∇·(D_eff ∇)) δc = Δt · rate(cⁿ)``,  ``cⁿ⁺¹ = cⁿ + δc``,

with ``rate(cⁿ)`` the model's explicit species rate (``compute_c_rate``: diffusion of the
phase concentrations plus the antitrapping divergence) and ``D_eff = Σ_α φ_α D_α k_α`` the
partition-slope-weighted diffusivity frozen at step start (``compute_effective_diffusivity``;
``Σ_α φ_α k_α = 1`` bounds it by ``max D_α``). The operator is the conservative face-flux
stencil of the explicit update, so ``Σ δc = Δt Σ rate = 0`` to roundoff under periodic /
Neumann faces whatever the Krylov tolerance; the diffusion part is unconditionally stable,
the dropped terms (``δc ∇k_α``, the partition nonlinearity) are explicit and first order.
After the update the per-cell partition is re-solved at ``(φⁿ⁺¹, cⁿ⁺¹)`` (``repartition``), so
the next step's φ residual seeds its partition Newton from a consistent ``c_α``.
The solver is tisolvers ``CGPCGSolver`` on the matrix-free
:class:`~tipf.integrators.operators.VariableCoefficientHelmholtzOperator` (INV-IMP-4). No
``from __future__ import annotations``: kernels take ``ti.template()``.
"""

from dataclasses import dataclass
from typing import Any

import taichi as ti

from tipf.integrators.operators import LiftedDirichletOperator, VariableCoefficientHelmholtzOperator
from tisolvers.utils import native_field

#: Default CG relative tolerance per working dtype (an f32 solve stalls near 1e-6).
_DEFAULT_RTOL = {"f64": 1e-10, "f32": 1e-5}


def default_implicit_c_rtol(dtype: Any) -> float:
    """Default relative tolerance of the concentration solve for ``dtype``."""
    return _DEFAULT_RTOL["f32"] if dtype == ti.f32 else _DEFAULT_RTOL["f64"]


@dataclass(frozen=True)
class ImplicitConcentrationOptions:
    """Host-side knobs of the linearly implicit concentration solve."""

    rtol: float | None = None
    atol: float = 1e-14
    maxiter: int = 500
    raise_on_nonconvergence: bool = True

    def __post_init__(self) -> None:
        if self.rtol is not None and not (self.rtol > 0.0):
            raise ValueError(f"rtol must be > 0 or None, got {self.rtol}")
        if self.atol < 0.0:
            raise ValueError(f"atol must be >= 0, got {self.atol}")
        if self.maxiter < 1:
            raise ValueError(f"maxiter must be >= 1, got {self.maxiter}")


@dataclass(frozen=True)
class ImplicitConcentrationResult:
    """Linear-solve diagnostics of the last :meth:`LinearlyImplicitConcentrationStage.__call__`."""

    linear_status: int
    linear_iters: int
    linear_residual: float
    converged: bool
    dt: float


@ti.data_oriented
class SerialConcentrationOps:
    """The field operations of the concentration solve on a whole serial grid.

    An x-slab run uses :class:`tipf.parallel.implicit.SlabConcentrationOps`, whose solver
    vectors hold the rank's owned planes only, with the same methods:

    - ``refresh_coefficient()`` makes the ghost planes of ``D_eff`` current;
    - ``prepare_rhs(rate, dt)`` returns ``b = dt rate``, zero on prescribed cells, and sets the
      operator's coefficient; ``apply(y, x)`` is the operator, lifted with a Dirichlet face;
    - ``agree_outcome(status, iters)`` compares the solve's outcome across the ranks;
    - ``add_increment(c, x)`` adds the solution to species 0;
    - ``layout()``, ``solution_shape`` and ``solver_options()`` describe the solver vectors.
    """

    def __init__(self, model: Any, boundary_plan: Any | None, dtype: Any) -> None:
        dims = tuple(int(d) for d in model.c.shape)
        self.dtype = dtype
        self.solution_shape = dims
        self._boundary_plan = boundary_plan
        self.operator = VariableCoefficientHelmholtzOperator(
            dims, model.dx, coefficient=model.D_eff, neighbor_map=model._c_map, dtype=dtype
        )
        self._solve_operator = self.operator
        self.b = ti.field(dtype=dtype, shape=dims, name="implicit_c_b")
        self.b_free = None
        if boundary_plan is not None and boundary_plan.prescribed_field("c") is not None:
            self._solve_operator = boundary_plan.lifted_operator(
                self.operator, field_name="c", factory=LiftedDirichletOperator
            )
            self.b_free = ti.field(dtype=dtype, shape=dims, name="implicit_c_b_free")

    def layout(self) -> Any:
        return self.operator.layout()

    def solver_options(self) -> dict[str, Any]:
        """Extra keyword arguments of the CG solver: none."""
        return {}

    def refresh_coefficient(self) -> None:
        """No ghost planes."""

    def prepare_rhs(self, rate: Any, dt: float) -> Any:
        if self.dtype == ti.f32:
            self._assemble_b_f32(self.b, rate, dt)
        else:
            self._assemble_b(self.b, rate, dt)
        self.operator.set_coeff(dt)
        if self.b_free is None:
            return self.b
        # The increment vanishes on prescribed cells: solve on the free rows only.
        self._boundary_plan.project_free(self.b, self.b_free, field_name="c")
        return self.b_free

    def apply(self, y: Any, x: Any) -> None:
        self._solve_operator.apply_A(y, x)

    def agree_outcome(self, status: int, iters: int) -> None:
        """One process: nothing to compare."""

    def add_increment(self, c: Any, x: Any) -> None:
        self._add_increment(c, x)

    def floating_fields(self) -> dict[str, ti.Field]:
        """Right-hand sides and operator scratch, for the precision registry."""
        prefix = "tipf.integrators.implicit_c.SerialConcentrationOps"
        fields = {f"{prefix}.b": self.b}
        if self.b_free is not None:
            fields[f"{prefix}.b_free"] = self.b_free
        fields.update(self.operator.floating_fields())
        return fields

    @ti.kernel
    def _assemble_b(self, b: ti.template(), rate: ti.template(), dt: ti.f64):
        for I in ti.grouped(b):
            b[I] = dt * rate[I][0]

    @ti.kernel
    def _assemble_b_f32(self, b: ti.template(), rate: ti.template(), dt: ti.f32):
        for I in ti.grouped(b):
            b[I] = dt * rate[I][0]

    @ti.kernel
    def _add_increment(self, c: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            c[I][0] += x[I]


class LinearlyImplicitConcentrationStage:
    """Zero-argument post-advance stage: the linearly implicit species update of species 0.

    ``model`` is a ``KKSModel`` with one species (the built-in dilute thermodynamics behind
    ``partition_slope``); ``boundary_plan`` is its bound runtime: a Dirichlet ``c`` face turns
    the solve into the free-row correction ``P H P δ = P b`` through the plan's
    :class:`LiftedDirichletOperator` (the increment is zero on prescribed cells) and the exact
    slabs are written back afterwards. A non-converged CG raises unless
    ``options.raise_on_nonconvergence`` is false; the diagnostics are in :attr:`last`.

    ``ops`` are the field operations of the solve, by default those of a whole grid. On an
    x-slab every product of the operator refreshes its operand, and ``D_eff`` is refreshed
    once per step, here: right after the stage computed it from the owned cells and before the
    first product. The strategy completed the exchanges the species rate reads before it called
    the stage. The re-partition at the end leaves the ghost planes of ``c_i`` out of date;
    the next step exchanges ``c_i`` again before anything reads them.
    """

    def __init__(
        self,
        model: Any,
        options: ImplicitConcentrationOptions | None = None,
        *,
        boundary_plan: Any | None = None,
        dtype=ti.f64,
        ops: Any | None = None,
    ) -> None:
        from tisolvers.linear import CGPCGSolver

        for name in (
            "c",
            "c_rate",
            "D_eff",
            "compute_c_rate",
            "compute_effective_diffusivity",
            "_c_map",
            "dx",
            "dt",
            "repartition",
        ):
            if not hasattr(model, name):
                raise TypeError(
                    f"LinearlyImplicitConcentrationStage needs model.{name}; {type(model).__name__} has none."
                )
        if int(getattr(model, "n_species", 1)) != 1:
            raise ValueError(
                "LinearlyImplicitConcentrationStage supports one species (the built-in binary-dilute "
                f"partition slope); the model has n_species={model.n_species}."
            )
        if model.c.dtype != dtype:
            raise TypeError(
                f"model.c has dtype {model.c.dtype}, but the stage is built for {dtype}."
            )
        self._model = model
        self.options = options if options is not None else ImplicitConcentrationOptions()
        self.dtype = dtype
        self._boundary_plan = boundary_plan
        self.ops = ops if ops is not None else SerialConcentrationOps(model, boundary_plan, dtype)
        self._solver = CGPCGSolver(
            layout=self.ops.layout(), dtype=dtype, **self.ops.solver_options()
        )
        self._solver.set_operator(self.ops.apply)
        self._x = ti.field(dtype=dtype, shape=self.ops.solution_shape, name="implicit_c_x")
        self._rtol = (
            float(self.options.rtol)
            if self.options.rtol is not None
            else default_implicit_c_rtol(dtype)
        )
        self.last: ImplicitConcentrationResult | None = None

    def floating_fields(self) -> dict[str, ti.Field]:
        """Solver buffers and the operator scratch, for the precision registry."""
        prefix = "tipf.integrators.implicit_c.LinearlyImplicitConcentrationStage"
        return {f"{prefix}._x": self._x, **self.ops.floating_fields()}

    def named_buffers(self) -> list[tuple[str, Any, str]]:
        """``(name, field, layout)`` of the slab solve's buffers, for the allocation records."""
        return self.ops.named_buffers(self._solver, self._x)

    def __call__(self) -> None:
        model = self._model
        dt = float(model.dt[None])
        ops = self.ops
        model.compute_effective_diffusivity()
        ops.refresh_coefficient()
        model.compute_c_rate()
        rhs = ops.prepare_rhs(model.c_rate, dt)
        native_field.fill(self._x, 0.0)
        status, iters, residual = self._solver.solve(
            rhs, self._x, rtol=self._rtol, atol=self.options.atol, maxiter=self.options.maxiter
        )
        # Before anything branches on the status.
        ops.agree_outcome(int(status), int(iters))
        self.last = ImplicitConcentrationResult(
            linear_status=int(status),
            linear_iters=int(iters),
            linear_residual=float(residual),
            converged=(int(status) == 0),
            dt=dt,
        )
        if self.options.raise_on_nonconvergence and int(status) != 0:
            raise RuntimeError(
                "LinearlyImplicitConcentrationStage: the CG solve did not converge — surfacing "
                f"tisolvers diagnostics (status={status}, iters={iters}, residual={residual}, "
                f"dt/dt_c={dt / float(model.dt_c):.3g}). INV-IMP-4: no hand-rolled fallback "
                "solver. Raise solver.implicit.concentration_linear.maxiter or loosen rtol."
            )
        ops.add_increment(model.c, self._x)
        ti.sync()
        if self._boundary_plan is not None:
            self._boundary_plan.final_writeback()
        # c moved by up to dt/dt_c explicit steps; a c_i left at c^n seeds the next phi
        # residual's partition Newton far from its root, and its tolerance-level stopping
        # noise then breaks the FD Jacobian; see lesson L20261107-jaca
        model.repartition()


__all__ = [
    "ImplicitConcentrationOptions",
    "ImplicitConcentrationResult",
    "LinearlyImplicitConcentrationStage",
    "SerialConcentrationOps",
    "default_implicit_c_rtol",
]
