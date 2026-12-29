"""Implicit-FD strategy: backward Euler on φ solved by tisolvers ``NewtonKrylov`` (Jacobian-free).

Residual from the model's own rate stages (the plan's ``residual_stages``, which leave out the
outputs a residual does not read), in correction space with Dirichlet faces:
``R(w) = P[c(w) - φⁿ - Δt·rate(c(w))] + (I-P)w``, ``c(w) = g + Pw``, ``w₀ = P(φⁿ - g)``.
Non-convergence raises with the tisolvers diagnostics, never a fallback (INV-IMP-4).
No future-annotations here: the kernels take ``ti.template()`` arguments.
"""

from dataclasses import replace
from typing import Any

import taichi as ti

from ticonstit.Microstructure.anisotropy import CubicAnisotropy
from tipf.bcs.runtime import BoundBoundaryPlan
from tipf.grid.slab_grid import is_slab_grid
from tipf.integrators import ForwardEulerIntegrator
from tipf.integrators.implicit_c import (
    ImplicitConcentrationOptions,
    LinearlyImplicitConcentrationStage,
    SerialConcentrationOps,
)
from tipf.integrators.subcycle import SubcycledConcentrationStage, SubcyclePolicy, WholeGrid
from tipf.Models.contracts import ExplicitFDStepModel, ExplicitFDStepPlan, ImplicitPhiRateModel
from tipf.Sim_managers.strategies.base import StepResult, Strategy, dump_model_fields
from tipf.Sim_managers.strategies.guards import (
    check_concentration_dt,
    check_finite_state,
    has_explicit_concentration,
)
from tisolvers.utils import native_field

#: Restart length of the inner Krylov solver and the length a stalled solve may grow it to
#: (NewtonKrylov's own defaults, written out because a slab run checks the basis size first).
KRYLOV_RESTART = 30
KRYLOV_RESTART_MAX = 60


def krylov_restart_ceiling(krylov_maxiter: int) -> int:
    """The restart length the inner solver's basis is allocated for."""
    return max(KRYLOV_RESTART, min(KRYLOV_RESTART_MAX, int(krylov_maxiter)))


@ti.data_oriented
class SerialImplicitOps(WholeGrid):
    """The field operations of a backward-Euler step on a whole serial grid.

    The solver vectors have the shape of ``phis`` here. An x-slab run uses
    :class:`tipf.parallel.implicit.SlabImplicitOps`, whose solver vectors hold the rank's
    owned planes only, with the same methods:

    - ``snapshot(phi_old, phis)`` keeps the step-start state; ``seed(x, phi_old)`` writes the
      first Newton iterate ``P phi_old``; ``load_state(phis, x)`` writes the candidate
      ``g + P x`` into the model;
    - ``assemble(F, x, phis, phi_old, rate, dt)`` writes the projected residual;
    - ``refresh(name)`` makes the ghost planes of a model field current and ``post(name)``
      starts its exchange (nothing to do on a whole grid);
    - ``sum_over_ranks(values)`` adds host values over the ranks (the values themselves here);
    - ``agree_step(dt, dt_c)`` and ``agree_outcome(result)`` compare a step's inputs and the
      solve's outcome across the ranks (``dt_c`` is ``None`` without a concentration);
    - ``layout``, ``solution_shape`` and ``solver_options()`` describe the solver vectors;
    - ``concentration_ops(model, boundary_plan, dtype)`` gives the operations of the linearly
      implicit concentration solve.
    """

    #: No phase timer: a serial step is not timed.
    timer = None

    def __init__(self, phis: Any, boundary_plan: BoundBoundaryPlan | None, free_mask: Any) -> None:
        from tisolvers.nonlinear import NonlinLayout

        self.solution_shape = tuple(int(d) for d in phis.shape)
        self.layout = NonlinLayout(
            ndim=len(self.solution_shape),
            dims=self.solution_shape,
            kind="vector",
            vec_dim=int(getattr(phis, "n", 1)),
        )
        self._boundary_plan = boundary_plan
        self._mask = free_mask

    def solver_options(self) -> dict[str, Any]:
        """Extra keyword arguments of the Newton solver: none."""
        return {}

    def concentration_ops(self, model: Any, boundary_plan: Any, dtype: Any) -> Any:
        return SerialConcentrationOps(model, boundary_plan, dtype)

    def agree_step(self, dt: float, dt_c: float | None = None) -> None:
        """One process: nothing to compare."""

    def agree_outcome(self, result: dict[str, Any]) -> None:
        """One process: nothing to compare."""

    def post(self, name: str) -> None:
        """No ghost planes."""

    def snapshot(self, phi_old: Any, phis: Any) -> None:
        native_field.copy(phi_old, phis)

    def seed(self, x: Any, phi_old: Any) -> None:
        if self._mask is not None:
            self._boundary_plan.project_free(phi_old, x, field_name="phis")
        else:
            native_field.copy(x, phi_old)

    def load_state(self, phis: Any, x: Any) -> None:
        if self._mask is not None:
            self._boundary_plan.recover(x, phis, field_name="phis")
        else:
            native_field.copy(phis, x)

    def assemble(self, F: Any, x: Any, phis: Any, phi_old: Any, rate: Any, dt: float) -> None:
        if self._mask is not None:
            self._assemble_projected_residual(F, x, phis, phi_old, rate, self._mask, dt)
        else:
            self._assemble_residual(F, x, phi_old, rate, dt)

    @ti.kernel
    def _assemble_residual(
        self,
        F: ti.template(),
        x: ti.template(),
        phi_old: ti.template(),
        rate: ti.template(),
        dt: ti.f64,
    ):
        # f64 kernel arg: an f32 default_fp cannot demote the arithmetic.
        for I in ti.grouped(x):
            F[I] = x[I] - phi_old[I] - dt * rate[I]

    @ti.kernel
    def _assemble_projected_residual(
        self,
        F: ti.template(),
        correction: ti.template(),
        candidate: ti.template(),
        phi_old: ti.template(),
        rate: ti.template(),
        free_mask: ti.template(),
        dt: ti.f64,
    ):
        # Constrained rows are exact identities, so the FD JVP sees the projected residual.
        for I in ti.grouped(correction):
            is_free = free_mask[I]
            F[I] = (
                is_free * (candidate[I] - phi_old[I] - dt * rate[I]) + (1 - is_free) * correction[I]
            )


@ti.data_oriented
class ImplicitFDStrategy(Strategy):
    """Fully implicit backward-Euler FD strategy driven by tisolvers ``NewtonKrylov``.

    ``model`` needs ``phis``, ``phis_rates``, a 0-D ``dt`` and an ``ExplicitFDStepPlan``.
    ``boundary_plan`` must be ``model.boundary`` (discovered when ``None``).
    ``finite_diff_epsilon`` (default ``1e-7``) balances FD truncation against the noise of
    the KKS per-cell partition Newton; pair it with tight ``solver.newton_*`` tolerances.
    ``raise_on_nonconvergence=False`` leaves the diagnostics in :attr:`last_result`. The
    KKS per-cell partition Newton is a local solve inside the model, not this one. For a model
    implementing ``ImplicitPhiRateModel`` the residual uses the model's activity gate frozen at
    the step start (``frozen_gate``) and the pair prefactor ``sqrt(phi_a phi_b)`` read from
    ``phi^n`` (``lagged_prefactor``): the live gate makes the residual discontinuous at every
    exactly-pure bulk cell and the live prefactor makes the Jacobian singular where a phase
    vanishes inside a large step (issue #977 item 6). Both default on; both off reproduce the
    legacy residual, bit for bit with ``fast_math=False``. A residual evaluation runs the plan's ``residual_stages``, so
    the energy density and the other outputs it does not read are computed for the accepted
    state alone; if the φ Newton solve raises they still hold the previous step's values. A
    failure after it, such as that of the concentration solve, finds them overwritten. Only φ is
    implicit: a model's explicit concentration update (``ExplicitConcentrationModel``) keeps its
    limit, so ``dt > model.dt_c`` raises and the state is checked after every step (inf/NaN, or c outside [0, 1]); see issue #977.

    An x-slab run passes ``context``, ``halo_exchange`` and ``step_boundary`` together
    (:mod:`tipf.parallel`). The Newton unknowns then hold the rank's owned planes, every
    reduction of the solve is global, and the ghost planes of the fields the rate stages read
    are refreshed on every residual evaluation, perturbed and trial evaluations included, and
    once before the activity gate is frozen. The
    ranks compare ``dt`` and ``dt_c`` before the first exchange of a step and the solve's
    outcome before anything branches on it, so every rank raises the same error or none does;
    after a failed solve ``phis`` is at the step start. ``step_boundary.check`` ends the step.
    Exchanges a stage only starts (the plan's ``*_sends``) are posted for the accepted state
    alone: a trial evaluation has no later stage to complete them, and the next one sets
    ``c_i`` again, whose planes would still be in flight. A model on a slab grid without these
    arguments is refused, and so is a distributed run without ``frozen_gate`` and
    ``lagged_prefactor`` for a model that has them: that solve stalls serially.
    """

    def __init__(
        self,
        model: ExplicitFDStepModel,
        *,
        newton_max_iter: int = 20,
        krylov: str = "gmres",
        newton_tol: float = 1e-8,
        boundary_plan: BoundBoundaryPlan | None = None,
        krylov_maxiter: int = 100,
        line_search: bool = True,
        finite_diff_epsilon: float = 1e-7,
        output_managers: tuple[Any, ...] | None = None,
        raise_on_nonconvergence: bool = True,
        dtype=ti.f64,
        frozen_gate: bool = True,
        lagged_prefactor: bool = True,
        concentration_update: str = "explicit",
        subcycle: SubcyclePolicy | None = None,
        concentration_linear: ImplicitConcentrationOptions | None = None,
        context: Any | None = None,
        halo_exchange: Any | None = None,
        step_boundary: Any | None = None,
    ) -> None:
        from tisolvers.nonlinear import NewtonKrylov

        hooks = (context, halo_exchange, step_boundary)
        self._distributed = context is not None
        if any((hook is not None) != self._distributed for hook in hooks):
            raise ValueError(
                "ImplicitFDStrategy: a distributed run needs context, halo_exchange and "
                "step_boundary together."
            )
        if not self._distributed and is_slab_grid(getattr(model, "grid", None)):
            raise ValueError(
                "ImplicitFDStrategy: the model is built on one rank's slab, so the step needs "
                "context, halo_exchange and step_boundary; the serial step would solve for the "
                "ghost planes too and never exchange them."
            )
        self._step_boundary = step_boundary
        self._model = model
        plan_fn = getattr(model, "explicit_fd_step_plan", None)
        if plan_fn is None:
            raise TypeError(
                "ImplicitFDStrategy requires model.explicit_fd_step_plan(); "
                "implement the ExplicitFDStepModel contract."
            )
        self._step_plan = plan_fn()
        self.frozen_gate = bool(frozen_gate)
        self.lagged_prefactor = bool(lagged_prefactor)
        if (
            self._distributed
            and isinstance(model, ImplicitPhiRateModel)
            and not (self.frozen_gate and self.lagged_prefactor)
        ):
            raise ValueError(
                "ImplicitFDStrategy: a distributed run needs frozen_gate=True and "
                "lagged_prefactor=True for a model with a gated phi rate."
            )
        if self._distributed and isinstance(getattr(model, "anisotropy", None), CubicAnisotropy):
            raise ValueError(
                "ImplicitFDStrategy: a distributed run is isotropic only; cubic anisotropy runs "
                "with ExplicitFDStrategy."
            )
        # Models without the hook (binary Allen-Cahn, test doubles) keep their plan untouched.
        self._freeze_phi_gate = None
        if (self.frozen_gate or self.lagged_prefactor) and isinstance(model, ImplicitPhiRateModel):
            self._step_plan = self._gated_step_plan(model, self._step_plan)
            self._freeze_phi_gate = model.freeze_phi_gate
        model_boundary = getattr(model, "boundary", None)
        if (
            boundary_plan is not None
            and model_boundary is not None
            and boundary_plan is not model_boundary
        ):
            raise ValueError(
                "ImplicitFDStrategy boundary_plan is not the model's own bound "
                "runtime (model.boundary). The backward-Euler residual drives the "
                "model's rate kernels — which read the model's compiled neighbor "
                "maps — while projection/recovery/writeback would use the injected "
                "plan: one solve, two divergent boundary topologies. Pass "
                "boundary_plan=model.boundary, or omit boundary_plan to let the "
                "strategy discover the model's runtime."
            )
        self._boundary_plan = boundary_plan if boundary_plan is not None else model_boundary
        self._phis_free_mask = None
        self._has_dirichlet = False
        if self._boundary_plan is not None:
            self._phis_free_mask = self._boundary_plan.free_mask("phis")
            self._has_dirichlet = self._phis_free_mask is not None
        self._dtype = dtype
        self._output_managers = output_managers or ()
        self._newton_max_iter = int(newton_max_iter)
        self._newton_tol = float(newton_tol)
        self._raise_on_nonconvergence = bool(raise_on_nonconvergence)
        self._guard_c = has_explicit_concentration(model)
        self.concentration_update = str(concentration_update)
        self._c_stage: SubcycledConcentrationStage | None = None
        self._c_linear: LinearlyImplicitConcentrationStage | None = None
        if self.concentration_update not in ("explicit", "subcycled", "linearly_implicit"):
            raise ValueError(
                "ImplicitFDStrategy concentration_update must be 'explicit', 'subcycled' or "
                f"'linearly_implicit' (got {self.concentration_update!r})."
            )
        if self.concentration_update != "explicit" and not self._guard_c:
            raise ValueError(
                f"concentration_update={self.concentration_update!r} needs a model with an "
                "explicit concentration update (ExplicitConcentrationModel: dt_c, compute_c); "
                f"{type(model).__name__} has none."
            )
        self.krylov_kind = str(krylov).lower()

        phis = model.phis
        dims = tuple(int(d) for d in phis.shape)
        vec_dim = int(getattr(phis, "n", 1))

        # Every snapshotted field must match ``dtype``: a mismatch would be cast silently on copy.
        self._has_c_i = hasattr(model, "c_i") and getattr(model, "c_i", None) is not None
        self._has_T = hasattr(model, "T") and getattr(model, "T", None) is not None
        _snapshotted = [("phis", phis)]
        if self._has_c_i:
            _snapshotted.append(("c_i", model.c_i))
        if self._has_T:
            _snapshotted.append(("T", model.T))
        for _name, _field in _snapshotted:
            if _field.dtype != dtype:
                raise ValueError(
                    f"ImplicitFDStrategy dtype={dtype} but model.{_name}.dtype="
                    f"{_field.dtype}. The backward-Euler residual/solve and the "
                    f"{_name} snapshot are built at the strategy dtype; a mismatch "
                    "would silently cast this field on the grouped copy. Build the "
                    "model and the strategy with the same dtype."
                )

        restart_max = krylov_restart_ceiling(krylov_maxiter)
        if self._distributed:
            from tipf.parallel.implicit import SlabImplicitOps

            if not self._step_plan.declares_halos:
                raise ValueError(
                    "ImplicitFDStrategy: a distributed run needs the model's step plan to "
                    "declare which fields each stage reads at a neighbour (pre_advance_halos / "
                    "post_advance_halos)."
                )
            self._ops: Any = SlabImplicitOps(
                context,
                model,
                self._boundary_plan,
                self._phis_free_mask,
                halo_exchange,
                krylov=self.krylov_kind,
                max_restart=restart_max,
                dtype=dtype,
            )
        else:
            self._ops = SerialImplicitOps(phis, self._boundary_plan, self._phis_free_mask)
        if self.concentration_update == "subcycled":
            self._c_stage = SubcycledConcentrationStage(
                model,
                subcycle if subcycle is not None else SubcyclePolicy(),
                boundary_plan=self._boundary_plan,
                ops=self._ops,
                restore_coefficient=(
                    self._restore_phase_diffusivity if hasattr(model, "D_phi_i") else None
                ),
            )
            self._step_plan = self._replace_compute_c(model, self._step_plan, self._c_stage)
        elif self.concentration_update == "linearly_implicit":
            self._c_linear = LinearlyImplicitConcentrationStage(
                model,
                concentration_linear
                if concentration_linear is not None
                else ImplicitConcentrationOptions(),
                boundary_plan=self._boundary_plan,
                dtype=dtype,
                ops=self._ops.concentration_ops(model, self._boundary_plan, dtype),
            )
            self._step_plan = self._replace_compute_c(model, self._step_plan, self._c_linear)
        self._solver = NewtonKrylov(
            layout=self._ops.layout,
            dtype=dtype,
            method=self.krylov_kind,
            line_search=line_search,
            krylov_maxiter=int(krylov_maxiter),
            krylov_restart=KRYLOV_RESTART,
            krylov_restart_max=restart_max,
            finite_diff_epsilon=float(finite_diff_epsilon),
            **self._ops.solver_options(),
        )
        self._x = self._solver.build_field("x_implicit")
        self._F = self._solver.build_field("F_implicit")
        self._solver.place_fields(self._x, self._F)
        # Finalize before allocating the snapshots so they land in a fresh SNode tree.
        self._solver.finalize()
        inner = getattr(self._solver, "linear_solver", None)
        if inner is not None and hasattr(inner, "finalize"):
            inner.finalize()
        self._solver.set_residual(self._eval_residual)

        # Step-start snapshots: the per-cell Newton is re-seeded from the same c_i each evaluation.
        self._phi_old = ti.Vector.field(vec_dim, dtype, shape=dims)
        if self._has_c_i:
            c_i = model.c_i
            self._c_i_old = ti.Matrix.field(int(c_i.n), int(c_i.m), dtype, shape=dims)
        # T too: cooling models decrement T inside compute_primary_terms on every residual call.
        if self._has_T:
            self._T_old = ti.field(dtype, shape=dims)

        # Forward Euler makes the increment replay in step() exact.
        self._model._integrator = ForwardEulerIntegrator()

        self.last_result: dict[str, Any] | None = None
        self._dt_cur: float = 0.0

    def _gated_step_plan(self, model: Any, plan: ExplicitFDStepPlan) -> ExplicitFDStepPlan:
        """Return ``plan`` with ``model.compute_phi_rate`` replaced by the gated stage, and the
        residual stage at its position, if the plan has one, by the gated ``rates_only`` stage."""
        gate = {"frozen_gate": self.frozen_gate, "lagged_prefactor": self.lagged_prefactor}
        stage = model.phi_rate_stage(**gate)
        # A @ti.data_oriented kernel is re-wrapped on every attribute access and the wrappers
        # do not compare equal, so match the stage by kernel name and owner.
        live_name = model.compute_phi_rate.__name__

        def _is_live(stage_fn: Any) -> bool:
            owner = getattr(stage_fn, "_kernel_owner", None) or getattr(stage_fn, "__self__", None)
            return getattr(stage_fn, "__name__", None) == live_name and owner is model

        pre = tuple(stage if _is_live(s) else s for s in plan.pre_advance)
        if all(s is not stage for s in pre):
            raise ValueError(
                "ImplicitFDStrategy: the model implements ImplicitPhiRateModel but its "
                "explicit_fd_step_plan().pre_advance does not contain model.compute_phi_rate, "
                "so the frozen-gate / lagged-prefactor residual stage cannot replace it. Pass "
                "frozen_gate=False, lagged_prefactor=False or fix the plan."
            )
        residual = plan.residual_stages
        if residual:
            rates = model.phi_rate_stage(**gate, rates_only=True)
            residual = tuple(rates if s is stage else r for s, r in zip(pre, residual, strict=True))
        return replace(plan, pre_advance=pre, residual_stages=residual)

    def _replace_compute_c(
        self, model: Any, plan: ExplicitFDStepPlan, stage: Any
    ) -> ExplicitFDStepPlan:
        """Return ``plan`` with ``model.compute_c`` replaced by ``stage``."""
        live_name = model.compute_c.__name__

        def _is_compute_c(stage_fn: Any) -> bool:
            owner = getattr(stage_fn, "_kernel_owner", None) or getattr(stage_fn, "__self__", None)
            return getattr(stage_fn, "__name__", None) == live_name and owner is model

        post = tuple(stage if _is_compute_c(s) else s for s in plan.post_advance)
        if all(s is not stage for s in post):
            raise ValueError(
                f"ImplicitFDStrategy: concentration_update={self.concentration_update!r} but "
                "explicit_fd_step_plan().post_advance does not contain model.compute_c, so the "
                "concentration stage cannot replace it."
            )
        return replace(plan, post_advance=post)

    def step(self, step_index: int) -> StepResult:
        """Advance one backward-Euler step.

        After convergence the model's own advance replays ``φⁿ + Δt·(φ* - φⁿ)/Δt = φ*`` so its
        simplex projection and post-advance stages run as in the explicit strategy; the boundary
        ``final_writeback`` comes last.
        """
        model = self._model
        ops = self._ops
        self._dt_cur = float(model.dt[None])
        # Before any check or count: with equal inputs every rank raises below, or none does.
        ops.agree_step(self._dt_cur, float(model.dt_c) if self._guard_c else None)
        if self._dt_cur <= 0.0:
            raise ValueError(f"ImplicitFDStrategy.step requires model.dt > 0; got {self._dt_cur}.")
        if self._guard_c and self._c_linear is None:
            # Sub-cycled: the explicit limit binds the sub-step, not the phi step. Linearly
            # implicit: no explicit limit, no check (the finiteness check below stays).
            dt_checked = self._dt_cur
            if self._c_stage is not None:
                dt_checked = self._dt_cur / self._c_stage.planned_substeps(self._dt_cur)
            check_concentration_dt(model, dt_checked, "ImplicitFDStrategy")

        ops.snapshot(self._phi_old, model.phis)
        if self._has_c_i:
            self._copy(self._c_i_old, model.c_i)
        if self._has_T:
            self._copy(self._T_old, model.T)
        # Gate and prefactor snapshot on phi^n: the residual is then continuous in x.
        if self._freeze_phi_gate is not None:
            # The gate reads phis at neighbours through its Laplacian, and the owned planes
            # changed since the last exchange (the accepted state was advanced and projected).
            # Nothing later reports a missing refresh: a stale ghost only opens or closes the
            # gate of pure cells next to a cut, and a NaN ghost reads as a zero Laplacian.
            ops.refresh("phis")
            self._freeze_phi_gate()

        ops.seed(self._x, self._phi_old)
        timer = ops.timer
        started = timer.begin() if timer is not None else 0.0
        # The residual leaves the state of its last evaluation, also when a stage raises after
        # launching a mutating kernel: put the step start back however the solve ends.
        # see lesson L084
        try:
            result = self._solver.solve(
                self._x, self._F, max_iters=self._newton_max_iter, tol=self._newton_tol
            )
        finally:
            self._copy(model.phis, self._phi_old)
            if self._has_c_i:
                self._copy(model.c_i, self._c_i_old)
            if self._has_T:
                self._copy(model.T, self._T_old)
        if timer is not None:
            timer.end("solve", started)
            for name, count in (
                ("newton_iterations", result.get("iters", 0)),
                ("krylov_iterations", result.get("total_krylov_iters", 0)),
                ("residual_evaluations", self._solver.residual_evaluations),
            ):
                timer.add(name, 0.0, count=int(count))
        self.last_result = result
        ops.agree_outcome(result)
        converged = result.get("status") == "converged"
        if not converged and self._raise_on_nonconvergence:
            raise RuntimeError(
                "ImplicitFDStrategy backward-Euler Newton solve did not converge — "
                "surfacing tisolvers diagnostics (status="
                f"{result.get('status')!r}, newton_iters={result.get('iters')}, "
                f"F_norm={result.get('F_norm')}, total_krylov_iters="
                f"{result.get('total_krylov_iters')}). INV-IMP-4: no hand-rolled "
                "fallback solver. Reduce dt, raise solver.implicit.newton_max_iter, "
                "or loosen the tolerance."
            )

        plan = self._step_plan
        self._load_candidate()
        for index, stage in enumerate(plan.pre_advance):
            self._refresh_halos(plan.pre_advance_halos, index)
            stage()
            self._post_sends(plan.pre_advance_sends, index)

        self._compute_increment(model.phis_rates, model.phis, self._phi_old, 1.0 / self._dt_cur)
        self._copy(model.phis, self._phi_old)
        plan.advance()

        for index, stage in enumerate(plan.post_advance):
            self._refresh_halos(plan.post_advance_halos, index)
            stage()
            self._post_sends(plan.post_advance_sends, index)

        if self._boundary_plan is not None:
            self._boundary_plan.final_writeback()

        if self._step_boundary is not None:
            self._step_boundary.check(step_index)
        elif self._guard_c:
            check_finite_state(model, step_index, "ImplicitFDStrategy")

        t = (step_index + 1) * self._dt_cur
        sr = StepResult(
            step=step_index,
            t=t,
            dt=self._dt_cur,
            linear_iters=int(result.get("total_krylov_iters", 0)),
            linear_residual=float(result.get("F_norm", 0.0)),
            linear_converged=bool(converged),
            c_substeps=(self._c_stage.last.n_sub if self._c_stage is not None else None),
            c_linear_iters=(
                self._c_linear.last.linear_iters if self._c_linear is not None else None
            ),
            c_linear_residual=(
                self._c_linear.last.linear_residual if self._c_linear is not None else None
            ),
            c_linear_converged=(
                self._c_linear.last.converged if self._c_linear is not None else None
            ),
        )

        dump_model_fields(self._output_managers, model, step_index, t, has_temperature=self._has_T)
        return sr

    @property
    def ops(self) -> Any:
        """The step's field operations: :class:`SerialImplicitOps` or the slab's."""
        return self._ops

    def timings(self) -> dict[str, Any]:
        """``{"implicit": ...}`` from the slab solve's timers; empty when timing is off or the
        run is serial (:mod:`tipf.parallel.timing`)."""
        timer = self._ops.timer
        if timer is None:
            return {}
        out: dict[str, Any] = {
            "newton_iterations": timer.count("newton_iterations"),
            "krylov_iterations": timer.count("krylov_iterations"),
            "residual_evaluations": timer.count("residual_evaluations"),
            "solve": {"seconds": timer.seconds("solve"), "count": timer.count("solve")},
            # Of the whole step: the Newton solve and the concentration update.
            "reductions": {
                "seconds": timer.seconds("reductions"),
                "count": timer.count("reductions"),
            },
        }
        if self._c_linear is not None:
            out["concentration"] = self._c_linear.ops.timings()
        return {"implicit": out}

    def allocation_records(self) -> list[dict[str, Any]]:
        """Allocation records of the slab solve's buffers; empty for a serial run."""
        records = getattr(self._ops, "allocation_records", None)
        if not callable(records):
            return []
        snapshots = {"phi_old": self._phi_old}
        if self._has_c_i:
            snapshots["c_i_old"] = self._c_i_old
        if self._has_T:
            snapshots["T_old"] = self._T_old
        if self._c_stage is not None:
            for name, field in self._c_stage.snapshot_fields().items():
                snapshots[f"subcycle.{name}"] = field
        extra = self._c_linear.named_buffers() if self._c_linear is not None else ()
        return records(self._solver, x=self._x, F=self._F, snapshots=snapshots, extra=extra)

    def exchange_bytes(self) -> dict[str, dict[str, int]]:
        """Bytes per exchange of the fields the strategy exchanges itself: the operand and the
        coefficient of a linearly implicit concentration solve on slabs."""
        if not self._distributed or self._c_linear is None:
            return {}
        return self._c_linear.ops.exchange_bytes()

    def floating_fields(self) -> dict[str, ti.Field]:
        """Return the solver unknown/residual and step-start snapshots for the precision check."""
        prefix = "tipf.Sim_managers.strategies.implicit_fd.ImplicitFDStrategy"
        fields: dict[str, ti.Field] = {
            f"{prefix}._x": self._x,
            f"{prefix}._F": self._F,
            f"{prefix}._phi_old": self._phi_old,
        }
        c_i_old = getattr(self, "_c_i_old", None)
        if c_i_old is not None:
            fields[f"{prefix}._c_i_old"] = c_i_old
        t_old = getattr(self, "_T_old", None)
        if t_old is not None:
            fields[f"{prefix}._T_old"] = t_old
        for stage in (self._c_stage, self._c_linear):
            if stage is not None:
                fields.update(stage.floating_fields())
        return fields

    def _eval_residual(self) -> None:
        """NewtonKrylov residual callback: evaluate the model rate at ``g + P x`` and assemble ``F``.

        Every call first sets ``phis``, ``c_i`` and ``T`` from ``x`` and the step-start
        snapshots, so ``F`` is a function of ``x`` alone. They keep the values of the last
        evaluation, often a perturbed one, until :meth:`step` restores them after the solve.
        Outputs only the accepted state needs are not computed (``residual_stages``).
        """
        model = self._model
        plan = self._step_plan
        self._load_candidate()
        for index, stage in enumerate(plan.residual_stages or plan.pre_advance):
            self._refresh_halos(plan.pre_advance_halos, index)
            stage()
        self._ops.assemble(
            self._F, self._x, model.phis, self._phi_old, model.phis_rates, self._dt_cur
        )

    def _load_candidate(self) -> None:
        """Model state of the current iterate: ``phis = g + P x``, step-start ``c_i`` and ``T``."""
        model = self._model
        self._ops.load_state(model.phis, self._x)
        if self._has_c_i:
            self._copy(model.c_i, self._c_i_old)
        if self._has_T:
            self._copy(model.T, self._T_old)

    def _restore_phase_diffusivity(self) -> None:
        """Recompute ``D_phi_i`` from the solved phase, as the accepted state's first stage did.

        The solver still holds that phase, while ``phis`` is the advanced and projected one.
        ``_phi_old`` keeps ``phis`` meanwhile; nothing reads it between the advance and the next
        step's snapshot.
        """
        model = self._model
        self._copy(self._phi_old, model.phis)
        self._ops.load_state(model.phis, self._x)
        model.compute_phase_diffusivity()
        self._copy(model.phis, self._phi_old)

    def _refresh_halos(self, halos: tuple[tuple[str, ...], ...], index: int) -> None:
        for name in halos[index] if halos else ():
            self._ops.refresh(name)

    def _post_sends(self, sends: tuple[tuple[str, ...], ...], index: int) -> None:
        for name in sends[index] if sends else ():
            self._ops.post(name)

    def _copy(self, dst, src) -> None:
        """Whole-field ``dst <- src`` (exact); fields of one shape, element shape and dtype."""
        native_field.copy(dst, src)

    @ti.kernel
    def _compute_increment(
        self,
        rates: ti.template(),
        x: ti.template(),
        phi_old: ti.template(),
        inv_dt: ti.f64,
    ):
        for I in ti.grouped(x):
            rates[I] = (x[I] - phi_old[I]) * inv_dt


__all__ = ["ImplicitFDStrategy", "SerialImplicitOps", "krylov_restart_ceiling"]
