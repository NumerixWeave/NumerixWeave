"""IMEX integrator for one scalar phase field: implicit stiff diffusion, explicit local forcing.

``(I + Δt·M·C·(-∇²_h)) φⁿ⁺¹ = φⁿ + Δt·M·[R(φⁿ) + A(φⁿ)]``, solved by tisolvers MINRES/GMRES
on the SPD :class:`~tipf.integrators.operators.HelmholtzOperator` (INV-IMP-4); iterations
grow like ``sqrt(1 + Δt·M·C·4·ndim/dx²)``. No future-annotations: kernels take ``ti.template()``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import taichi as ti

from tipf.bcs.runtime import BoundBoundaryPlan
from tipf.integrators.base import TimeIntegrator
from tipf.integrators.operators import (
    HelmholtzOperator,
    LiftedDirichletOperator,
    StencilLaplacianOperator,
    StencilLaplacianOperator2D,
)
from tisolvers.utils import native_field

#: Default IMEX linear-solve rtol per working dtype. f32 Krylov solves stall near a
#: relative residual of 1e-6 (measured, MINRES on the Helmholtz operator), so the f32
#: default is the reachable 1e-5; f64 keeps its historical value.
_DEFAULT_INTEGRATOR_RTOL = {"f64": 1e-10, "f32": 1e-5}
_DEFAULT_STRATEGY_RTOL = {"f64": 1e-8, "f32": 1e-5}


def default_imex_rtol(dtype: Any, *, strategy: bool = True) -> float:
    """Default relative tolerance of the IMEX linear solve for working ``dtype``.

    ``strategy=True`` gives the ``solver.imex.tol`` default (f64 1e-8, f32 1e-5);
    ``strategy=False`` the bare :class:`IMEXIntegrator` default (f64 1e-10, f32 1e-5).
    """
    table = _DEFAULT_STRATEGY_RTOL if strategy else _DEFAULT_INTEGRATOR_RTOL
    return table["f32"] if dtype == ti.f32 else table["f64"]


@dataclass(frozen=True)
class IMEXStepResult:
    """Linear-solve diagnostics of one :meth:`IMEXIntegrator.step`.

    ``linear_status`` is the solver's raw code: 0 converged; MINRES returns 1 for maxiter
    reached, 3 for a (near-)breakdown, 4 for a nonpositive Lanczos ``beta²`` and -2 for an
    invalid first ``rᵀz``; GMRES and FGMRES have their own codes. ``linear_residual`` is
    the solver's verified *absolute* true residual ``‖b' - A x‖₂`` of the solved system
    (``b' = b`` and ``A = H`` without Dirichlet faces, ``b' = P(b - Hg)`` and the lifted
    operator with them); the name is kept for its consumers.

    ``rhs_norm`` is ``‖b'‖₂``, the denominator of the relative residual. The stopping rule is
    ``‖r‖ <= max(atol, rtol·max(‖r₀‖, ‖b'‖))``. MINRES starts from ``x = 0``, where ``‖r₀‖₂``
    is ``‖b'‖₂``; GMRES and FGMRES start from the solution of the step before. ``None`` when
    not recorded.
    """

    linear_status: int
    linear_iters: int
    linear_residual: float
    converged: bool
    dt: float
    rhs_norm: float | None = None

    @property
    def absolute_residual(self) -> float:
        """``‖b' - A x‖₂``: the numerator of :attr:`relative_residual`."""
        return self.linear_residual

    @property
    def relative_residual(self) -> float | None:
        """``‖b' - A x‖₂ / ‖b'‖₂``, or ``None`` when ``‖b'‖₂`` is zero or not recorded."""
        if self.rhs_norm is None or not self.rhs_norm > 0.0:
            return None
        return self.linear_residual / self.rhs_norm

    def to_step_result(self, step: int, t: float):
        """Fold these diagnostics into a strategy ``StepResult`` (lazy import avoids a cycle)."""
        from tipf.Sim_managers.strategies.base import StepResult

        return StepResult(
            step=step,
            t=t,
            dt=self.dt,
            linear_iters=self.linear_iters,
            linear_residual=self.linear_residual,
            linear_converged=self.converged,
        )


def nonconvergence_message(result: IMEXStepResult) -> str:
    """The error message of a non-converged IMEX substep, with the tisolvers diagnostics."""
    return (
        "IMEX implicit substep did not converge — surfacing tisolvers "
        f"diagnostics (status={result.linear_status}, iters={result.linear_iters}, "
        f"residual={result.linear_residual}). "
        "INV-IMP-4: no hand-rolled fallback solver. Reduce dt, raise "
        "maxiter, or loosen rtol."
    )


#: What a step does with a non-converged solve when it does not raise: ``commit`` recovers
#: and writes the unconverged solution, ``keep`` leaves the state at ``uⁿ``.
NONCONVERGENCE_POLICIES = ("commit", "keep")


@ti.data_oriented
class SerialIMEXStepOps:
    """The storage-layout operations of an IMEX step on a whole serial grid.

    Owns the Helmholtz operator (lifted with Dirichlet faces), the right-hand side, the
    shifted right-hand side of the lift and the ``H g`` cache. :class:`IMEXIntegrator`
    builds it when no ``step_ops`` is given; the solve and the step orchestration stay in
    the integrator.

    ``prepare_rhs`` writes ``b = uⁿ + dt·rate(uⁿ)`` and, with Dirichlet faces, refreshes
    ``H g`` when the coefficient changed and returns ``P(b - H g)``; ``apply`` is the solved
    operator; ``recover`` writes ``u = g + P w`` and the exact Dirichlet slabs, or copies the
    solution. Without raising, a non-converged solve is committed (``commit``).
    """

    default_on_nonconvergence = "commit"
    #: No phase timer: a serial step is not timed.
    timer = None
    solution_name = "imex_x"

    def __init__(
        self,
        dims: tuple[int, ...],
        dx: float,
        *,
        boundary_plan: BoundBoundaryPlan,
        field_name: str,
        dtype: Any,
    ) -> None:
        ndim = len(dims)
        if ndim not in (2, 3):
            raise ValueError(f"IMEXIntegrator supports 2-D or 3-D grids; got {ndim}-D dims={dims}.")
        runtime_policy = IMEXIntegrator._validate_boundary_plan(
            boundary_plan,
            field_name=field_name,
            dims=dims,
            dtype=dtype,
        )
        # The operator reads the plan's compiled map; it allocates no map of its own.
        operator_cls = StencilLaplacianOperator2D if ndim == 2 else StencilLaplacianOperator
        lap = operator_cls(
            dims,
            dx,
            sign=-1.0,
            stencil=3,
            dtype=dtype,
            neighbor_map=boundary_plan.neighbor_map(field_name),
        )
        # Metadata only: a uniform policy becomes its kind string; kernels read the compiled map.
        lap.bc = IMEXIntegrator._resolved_policy_code(runtime_policy, ndim)
        self.dims = dims
        self.solution_shape = dims
        self.dtype = dtype
        self.bc = lap.bc
        self.boundary_plan = boundary_plan
        self.field_name = field_name
        self.lap = lap
        self.helmholtz = HelmholtzOperator(lap)
        self.operator = boundary_plan.lifted_operator(
            self.helmholtz,
            field_name=field_name,
            factory=LiftedDirichletOperator,
        )
        self.b = ti.field(dtype=dtype, shape=dims, name="imex_b")
        self.has_dirichlet = boundary_plan.prescribed_field(field_name) is not None
        self.shifted_rhs = (
            ti.field(dtype=dtype, shape=dims, name="imex_shifted_rhs")
            if self.has_dirichlet
            else None
        )
        self.cached_lift_coeff: float | None = None
        self.lift_cache_refreshes = 0

    def layout(self) -> Any:
        """The solver layout of the operator."""
        return self.operator.layout()

    def solver_options(self) -> dict[str, Any]:
        """Extra keyword arguments of the solver constructor: none."""
        return {}

    def check_step(self, state: Any, dt: Any) -> float:
        """Check the state and ``dt`` of a step; return ``dt`` as a float."""
        self.check_field(state, "state")
        dt = float(dt)
        if dt <= 0.0:
            raise ValueError(f"IMEXIntegrator.step requires dt > 0; got {dt}.")
        return dt

    def prepare_rhs(self, state: Any, rhs_callback: Any, dt: float, coeff: float) -> Any:
        """Set the coefficient and return the right-hand side of the solve."""
        # rate carries M, so with coeff = dt·M·C the IMEX balance is reproduced.
        if rhs_callback is None:
            native_field.copy(self.b, state)
        else:
            rate = rhs_callback(state)
            self.check_field(rate, "rhs_callback rate")
            if self.dtype == ti.f32:
                self._assemble_b_f32(self.b, state, rate, dt)
            else:
                self._assemble_b(self.b, state, rate, dt)
        self.helmholtz.set_coeff(coeff)
        if self.has_dirichlet:
            g = self.boundary_plan.prescribed_field(self.field_name)
            hg = self.boundary_plan.lift_scratch(self.field_name)
            if self.cached_lift_coeff != coeff:
                self.helmholtz.apply_A(hg, g)
                self.cached_lift_coeff = coeff
                self.lift_cache_refreshes += 1
            self._subtract(self.shifted_rhs, self.b, hg)
            self.boundary_plan.project_free(
                self.shifted_rhs,
                self.b,
                field_name=self.field_name,
            )
        return self.b

    def apply(self, out: Any, x: Any) -> None:
        """``out = A x`` with the solved operator."""
        self.operator.apply_A(out, x)

    def recover(self, state: Any, correction: Any) -> None:
        """Write the solution of the solve into ``state``."""
        # The lifted solve returns a correction w: recover u = g + P w, then write the slabs.
        if self.has_dirichlet:
            self.boundary_plan.recover(correction, state, field_name=self.field_name)
            self.boundary_plan.writeback(state, field_name=self.field_name)
        else:
            native_field.copy(state, correction)

    def invalidate_lift_cache(self) -> None:
        """Recompute ``H g`` at the next step."""
        self.cached_lift_coeff = None

    def check_field(self, field: Any, role: str) -> None:
        """Raise on a shape, scalar-ness or dtype mismatch."""
        shape = tuple(getattr(field, "shape", ()))
        if shape != self.dims:
            raise ValueError(
                f"IMEXIntegrator {role} has shape {shape}, but this integrator is "
                f"built for {self.dims}."
            )
        n = getattr(field, "n", 1)
        m = getattr(field, "m", 1)
        if n != 1 or m != 1:
            raise ValueError(
                f"IMEXIntegrator {role} must be a scalar field (got element dims "
                f"{n}x{m}); the φ-equation IMEX operates on scalar phase fields."
            )
        if field.dtype != self.dtype:
            raise ValueError(
                f"IMEXIntegrator {role} has dtype {field.dtype}, but this integrator "
                f"is built for {self.dtype}."
            )

    def floating_fields(self, x: Any) -> dict[str, Any]:
        """Every IMEX/lifting float buffer, ``x`` (the solution) included."""
        prefix = "tipf.integrators.imex.IMEXIntegrator"
        fields = {
            f"{prefix}._b": self.b,
            f"{prefix}._x": x,
            f"{prefix}._helmholtz._scratch": self.helmholtz._scratch,
        }
        if self.shifted_rhs is not None:
            fields[f"{prefix}._shifted_rhs"] = self.shifted_rhs
        operator_fields = getattr(self.operator, "floating_fields", None)
        if callable(operator_fields):
            fields.update(operator_fields())
        fields.update(self.boundary_plan.floating_fields())
        return fields

    @ti.kernel
    def _assemble_b(self, b: ti.template(), phi: ti.template(), rate: ti.template(), dt: ti.f64):
        # f64 kernel arg for f64 fields: an f32 default_fp cannot demote the arithmetic.
        for I in ti.grouped(phi):
            b[I] = phi[I] + dt * rate[I]

    @ti.kernel
    def _assemble_b_f32(
        self, b: ti.template(), phi: ti.template(), rate: ti.template(), dt: ti.f32
    ):
        # f32 fields take an f32 argument: Metal compiles no f64 kernel argument.
        for I in ti.grouped(phi):
            b[I] = phi[I] + dt * rate[I]

    @ti.kernel
    def _subtract(self, out: ti.template(), left: ti.template(), right: ti.template()):
        for I in ti.grouped(left):
            out[I] = left[I] - right[I]


@ti.data_oriented
class IMEXIntegrator(TimeIntegrator):
    """IMEX splitting integrator for a scalar phase field on a 2-D or 3-D grid.

    ``stiff_coeff`` is ``M·C``; each step uses the Helmholtz coefficient ``dt·stiff_coeff``.
    ``boundary_plan`` supplies topology, projection, lifting and writeback for ``field_name``;
    a plan without Dirichlet faces keeps the bare Helmholtz operator. A non-converged solve
    raises unless ``raise_on_nonconvergence=False``. Requires ``ti.init`` beforehand; with
    Dirichlet faces ``H(g)`` is recomputed only when the coefficient changes. ``rtol=None``
    takes :func:`default_imex_rtol` of ``dtype`` (f64 1e-10, f32 1e-5).

    The step is shared by every storage layout; ``step_ops`` supplies the layout's
    operations (``check_step``, ``prepare_rhs``, ``apply``, ``recover``, the lift cache, the
    solver layout and options, and the shape of the solution vector). Without it the integrator builds
    :class:`SerialIMEXStepOps` on ``dims``. ``space``, when given, is the
    :class:`tisolvers.utils.collective.CollectiveSpace` of the solver vectors; it measures
    ``‖b'‖`` for a solver that does not report the norm of its stopping rule.

    A non-converged solve raises before anything is written when
    ``raise_on_nonconvergence`` is true. Otherwise ``on_nonconvergence`` decides
    (:data:`NONCONVERGENCE_POLICIES`): ``commit`` writes the unconverged solution, ``keep``
    leaves the state at ``uⁿ``; ``None`` takes the step operations' default (serial
    ``commit``).
    """

    def __init__(
        self,
        dims: tuple[int, ...],
        dx: float,
        *,
        stiff_coeff: float,
        boundary_plan: BoundBoundaryPlan,
        field_name: str = "phis",
        solver: str = "minres",
        rtol: float | None = None,
        atol: float = 1e-14,
        maxiter: int = 500,
        dtype=ti.f64,
        raise_on_nonconvergence: bool = True,
        step_ops: Any = None,
        space: Any = None,
        on_nonconvergence: str | None = None,
    ) -> None:
        dims = tuple(int(d) for d in dims)
        field_name = str(field_name)
        if not field_name:
            raise ValueError("IMEXIntegrator field_name must be non-empty.")
        if on_nonconvergence is not None and on_nonconvergence not in NONCONVERGENCE_POLICIES:
            raise ValueError(
                f"on_nonconvergence must be one of {NONCONVERGENCE_POLICIES} or None; "
                f"got {on_nonconvergence!r}."
            )
        # Every argument check comes before the step operations allocate anything (and, on
        # a slab, before they build an exchange schedule).
        stiff = float(stiff_coeff)
        if not stiff >= 0.0:
            raise ValueError(
                f"stiff_coeff (= M·C, the stiff diffusivity) must be >= 0; got {stiff}."
            )
        solver_key = str(solver).lower()
        solver_cls = self._resolve_solver(solver_key)
        if step_ops is None:
            step_ops = SerialIMEXStepOps(
                dims, dx, boundary_plan=boundary_plan, field_name=field_name, dtype=dtype
            )

        self.dims = dims
        self.ndim = len(dims)
        self.dx = float(dx)
        self.bc = step_ops.bc
        self.boundary_plan = boundary_plan
        self.field_name = field_name
        self.dtype = dtype
        self._stiff_coeff = stiff
        self._rtol = float(rtol) if rtol is not None else default_imex_rtol(dtype, strategy=False)
        self._atol = float(atol)
        self._maxiter = int(maxiter)
        self._raise_on_nonconvergence = bool(raise_on_nonconvergence)
        self._on_nonconvergence = (
            on_nonconvergence
            if on_nonconvergence is not None
            else step_ops.default_on_nonconvergence
        )
        self.solver_kind = solver_key
        self._step_ops = step_ops
        self._space = space

        self._solver = solver_cls(
            layout=step_ops.layout(), dtype=dtype, **step_ops.solver_options()
        )
        self._solver.set_operator(step_ops.apply)
        self._x = ti.field(dtype=dtype, shape=step_ops.solution_shape, name=step_ops.solution_name)

        #: Diagnostics of the most recent step (None before the first).
        self.last_result: IMEXStepResult | None = None

    @staticmethod
    def _resolve_solver(key: str):
        from tisolvers.linear import FGMRESSolver, GMRESSolver, MINRESSolver

        table = {"minres": MINRESSolver, "gmres": GMRESSolver, "fgmres": FGMRESSolver}
        if key not in table:
            raise ValueError(f"IMEXIntegrator solver must be one of {sorted(table)}; got {key!r}.")
        return table[key]

    @staticmethod
    def _resolved_policy_code(policy: Any, ndim: int) -> Any:
        """Collapse a uniform policy to its kind string; return a mixed policy unchanged."""
        names = ("x_min", "x_max", "y_min", "y_max")
        if ndim == 3:
            names += ("z_min", "z_max")
        kinds = {getattr(policy, name).kind for name in names}
        if len(kinds) == 1:
            return next(iter(kinds))
        return policy

    @staticmethod
    def _validate_boundary_plan(
        boundary_plan: Any,
        *,
        field_name: str,
        dims: tuple[int, ...],
        dtype: Any,
    ) -> Any:
        """Validate and return the runtime's resolved field policy."""
        if not isinstance(boundary_plan, BoundBoundaryPlan):
            raise TypeError(
                "IMEXIntegrator requires boundary_plan=BoundaryPlan.compile(BCConfig(...), "
                "(BoundaryFieldSpec('phis', 1),), grid, dtype).bind({'phis': field}); got "
                f"{type(boundary_plan).__name__}. The bc='periodic'|'neumann' string path "
                "was removed."
            )
        try:
            bound_field = boundary_plan.fields[field_name]
            policy = boundary_plan.plan.policy(field_name)
        except (AttributeError, KeyError) as exc:
            raise ValueError(f"boundary_plan does not contain IMEX field {field_name!r}.") from exc
        if tuple(bound_field.shape) != dims:
            raise ValueError(
                f"boundary_plan field {field_name!r} has shape {tuple(bound_field.shape)}, "
                f"but IMEXIntegrator dims are {dims}."
            )
        if int(getattr(bound_field, "n", 1)) != 1 or int(getattr(bound_field, "m", 1)) != 1:
            raise ValueError(f"boundary_plan field {field_name!r} must be scalar for IMEX.")
        if bound_field.dtype != dtype:
            raise TypeError(
                f"boundary_plan field {field_name!r} has dtype {bound_field.dtype}, "
                f"but IMEXIntegrator dtype is {dtype}."
            )
        return policy

    # -- the layout's state, through its step operations -------------------------------------

    @property
    def step_ops(self) -> Any:
        """The storage-layout operations of the step."""
        return self._step_ops

    @property
    def solver(self) -> Any:
        return self._solver

    @property
    def solve_start(self) -> Any:
        """The vector the next solve starts from: the last solution for GMRES and FGMRES,
        ``None`` for MINRES, which starts from zero."""
        return None if self.solver_kind == "minres" else self._x

    @property
    def operator(self) -> Any:
        """The operator the solver applies."""
        return self._step_ops.operator

    @property
    def lift_cache_refreshes(self) -> int:
        """How many times ``H g`` was recomputed."""
        return self._step_ops.lift_cache_refreshes

    def invalidate_lift_cache(self) -> None:
        """Recompute ``H g`` at the next step (on every rank of a distributed run)."""
        self._step_ops.invalidate_lift_cache()

    @property
    def _operator(self) -> Any:
        return self._step_ops.operator

    @property
    def _b(self) -> Any:
        return self._step_ops.b

    @property
    def _has_dirichlet(self) -> bool:
        return self._step_ops.has_dirichlet

    @property
    def _lift_cache_refreshes(self) -> int:
        return self._step_ops.lift_cache_refreshes

    @property
    def _cached_lift_coeff(self) -> float | None:
        return self._step_ops.cached_lift_coeff

    @property
    def _lap(self) -> Any:
        return self._step_ops.lap

    @property
    def _helmholtz(self) -> Any:
        return self._step_ops.helmholtz

    @property
    def _shifted_rhs(self) -> Any:
        return self._step_ops.shifted_rhs

    # -- the step ---------------------------------------------------------------------------

    def step(
        self,
        state: Any,
        rhs_callback: Callable[[Any], Any] | None,
        dt: float,
    ) -> Any:
        """Advance ``state`` (``φⁿ``) to ``φⁿ⁺¹`` in place and return it.

        ``rhs_callback(state)`` returns the explicit rate ``M·[R + A]``; ``None`` means zero.
        Diagnostics go to :attr:`last_result`.
        """
        ops = self._step_ops
        dt = ops.check_step(state, dt)
        solve_rhs = ops.prepare_rhs(state, rhs_callback, dt, dt * self._stiff_coeff)

        timer = ops.timer
        started = timer.begin() if timer is not None else 0.0
        status, iters, residual = self._solver.solve(
            solve_rhs, self._x, rtol=self._rtol, atol=self._atol, maxiter=self._maxiter
        )
        if timer is not None:
            timer.end("solve", started)
            timer.add("iterations", 0.0, count=int(iters))
        # MINRES leaves the ||b'|| of its stopping rule (a global value when its reductions
        # are); GMRES and FGMRES do not expose theirs.
        rhs_norm = getattr(self._solver, "last_rhs_norm", None)
        if rhs_norm is None:
            space = self._space
            rhs_norm = space.norm(solve_rhs) if space is not None else self._solver.norm2(solve_rhs)
        self.last_result = IMEXStepResult(
            linear_status=int(status),
            linear_iters=int(iters),
            linear_residual=float(residual),
            converged=(int(status) == 0),
            dt=dt,
            rhs_norm=float(rhs_norm),
        )
        if not self.last_result.converged:
            if self._raise_on_nonconvergence:
                raise RuntimeError(nonconvergence_message(self.last_result))
            if self._on_nonconvergence == "keep":
                return state
        ops.recover(state, self._x)
        return state

    def apply_inline(self, state_elem: Any, rate_elem: Any, dt: Any) -> Any:
        """Not supported: the implicit substep is a global solve.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError(
            "IMEXIntegrator has no per-element apply_inline: the implicit stiff "
            "substep is a global linear solve, not a per-cell state+dt·rate update. "
            "Drive the IMEX integrator via step(state, rhs_callback, dt)."
        )

    def _check_field(self, field: Any, role: str) -> None:
        """Raise on a shape, scalar-ness or dtype mismatch."""
        self._step_ops.check_field(field, role)

    def floating_fields(self) -> dict[str, ti.Field]:
        """Expose every IMEX/lifting float buffer for precision validation."""
        return self._step_ops.floating_fields(self._x)


__all__ = [
    "NONCONVERGENCE_POLICIES",
    "IMEXIntegrator",
    "IMEXStepResult",
    "SerialIMEXStepOps",
    "default_imex_rtol",
    "nonconvergence_message",
]
