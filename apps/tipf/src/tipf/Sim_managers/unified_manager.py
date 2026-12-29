"""UnifiedSimManager: the YAML-driven entry point, ``UnifiedSimManager(config).run()``.

``__init__`` builds the grid, compiled boundary plan, registry-resolved model, output
manager and the ``solver.kind`` strategy, then checks the precision invariant; ``run``
steps ``cfg.time.n_steps`` times, finalizes output and writes the handoff archives.
Models still take the legacy flat ``Case_*.yaml`` dict built by ``_build_legacy_dict``.

With ``parallel.decomposition: x_slab`` (experimental) the manager is one rank of a
distributed run: the grid is the rank's x-slab, the ghost planes are refreshed before every
stage that reads them, every step ends with a collective status check, and output is
rank-sharded (:mod:`tipf.parallel`). The rank comes from the ``context`` the distributed
entry point passes (:mod:`tipf.parallel.launch`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import taichi as ti

from nw_capabilities.experimental import experimental_options_in_use, warn_experimental_options
from tipf.backend import check_metal_scope
from tipf.bcs.runtime import BoundaryPlan
from tipf.grid import SlabGrid, grid_2D, grid_3D
from tipf.Sim_managers.config.schema import resolve_initial_condition, resolve_temperature
from tipf.Sim_managers.handoff import HandoffState, dump_all_handoffs
from tipf.Sim_managers.output_manager import build_output_manager
from tipf.Sim_managers.precision import assert_default_fp_matches, assert_precision_invariant
from tisolvers.utils.snode_trees import snode_tree_budget

if TYPE_CHECKING:
    from tipf.Models.contracts import MechanicalDrivingForce
    from tipf.Sim_managers.config.schema import SimConfig


# Legacy dict keys, misspelt on purpose: KKSModel and the migrator read them verbatim.
class _LegacyYAMLKeys:
    """Legacy upstream key strings carrying intentional typos."""

    NEWTON_NORM_TOL = "Newton_norm_tolarence"
    NEWTON_RES_TOL = "Newton_res_tolarence"


# Dimensional factors absent from SimConfig; every archived Case YAML uses these values.
_DEFAULT_TIME_FACTOR: float = 1.0e-5
_DEFAULT_LENGTH_FACTOR: float = 1.0e-9
_DEFAULT_ENERGY_FACTOR: float = 1.0e9

# Failure kinds of the x-slab setup status, most specific first; "error" is the fallback.
# Every rank raises the declared type of the lowest failing rank's exception with its
# message, so a caller's ``except ValueError`` catches the same errors as in a serial run.
_SETUP_FAILURES: dict[str, type[Exception]] = {
    "error": RuntimeError,
    "value": ValueError,
    "type": TypeError,
    "key": KeyError,
    "index": IndexError,
    "not_implemented": NotImplementedError,
    "os": OSError,
    "floating_point": FloatingPointError,
}


def _setup_failure_kind(exc: Exception) -> str:
    """The ``_SETUP_FAILURES`` kind whose type ``exc`` is an instance of, else ``"error"``."""
    for kind, error_type in _SETUP_FAILURES.items():
        if kind != "error" and isinstance(exc, error_type):
            return kind
    return "error"


class UnifiedSimManager:
    """User-facing entry point for the tipf phase-field workflow.

    Public surface is ``__init__`` and :meth:`run`. ``mechanical_driving_force`` is required
    exactly when ``physics.mechanical_coupling.enabled`` is true; its ``delta_f`` fields must
    match the grid shape and working dtype. Never opens a ``ti.GUI``.

    ``context`` is the :class:`tidist.DistributedContext` of a distributed run. It is used
    only with ``parallel.decomposition: x_slab``, which requires it, and must be passed before
    anything is allocated, which is why it is a constructor argument. The manager does not
    create one itself: the device binding and the per-rank kernel cache must be set before
    Taichi starts, so ``python -m tipf.parallel`` (:func:`tipf.parallel.launch.run_x_slab`)
    does that and then creates the context from ``parallel.transport``. A context passed
    here is used as given; ``parallel.transport`` is not consulted. A context of more than
    one rank without a decomposition is refused: every rank would hold the whole domain and
    write the same files. ``device`` is the rank's device record from
    :func:`tidist.device.verify_rank_devices`, written into the rank record.

    With ``NW_TIPF_TIMING`` set, :meth:`run` times every step and :meth:`timings` returns the
    step, exchange and IMEX timers (:mod:`tipf.parallel.timing`), serial runs included.
    """

    _QN_PREFIX: str = "tipf.Sim_managers.unified_manager.UnifiedSimManager"
    #: The distributed context of an x-slab run; ``None`` for a serial run.
    _context: Any = None
    #: The rank's device record of an x-slab run started through ``python -m tipf.parallel``.
    _device: dict[str, Any] | None = None
    #: The step timer of the last :meth:`run` when ``NW_TIPF_TIMING`` is set.
    _step_timer: Any = None

    @snode_tree_budget("tipf UnifiedSimManager")
    def __init__(
        self,
        config: SimConfig,
        mechanical_driving_force: MechanicalDrivingForce | None = None,
        *,
        context: Any | None = None,
        device: dict[str, Any] | None = None,
    ) -> None:
        # Before any allocation: Metal takes f32 and explicit_fd/imex_fd only.
        check_metal_scope(
            config.optimization.ti_type, str(getattr(getattr(config, "solver", None), "kind", ""))
        )
        self.cfg: SimConfig = config
        self._ti_type: ti.DataType = ti.f64 if config.optimization.ti_type == "f64" else ti.f32
        self._context = self._resolve_context(config, context, mechanical_driving_force)
        self._device = dict(device) if device is not None else None
        if self._context is None:
            self._construct(config, mechanical_driving_force)
            return

        # One status gather closes setup: a rank-local failure while allocating raises the
        # same error on every rank instead of leaving the others in the first exchange. The
        # type is the failure's nearest _SETUP_FAILURES type, and the failing rank chains its
        # own exception as the cause.
        setup = self._context.status.step_status(failures=_SETUP_FAILURES)
        try:
            self._construct(config, mechanical_driving_force)
        except Exception as exc:
            setup.fail(exc, kind=_setup_failure_kind(exc))
        setup.check()
        self._attach_slab_runtime()

    def _construct(
        self,
        config: SimConfig,
        mechanical_driving_force: MechanicalDrivingForce | None,
    ) -> None:
        """Build grid, boundary plan, model, output and strategy (rank-local)."""
        # Before any allocation: kernel literals take default_fp, so it must be the working dtype.
        assert_default_fp_matches(config.optimization.ti_type)
        self._mechanical_driving_force = self._resolve_mechanical_driving_force(
            config, mechanical_driving_force
        )

        legacy_dict = self._build_legacy_dict(config)
        self._initial_condition: str = legacy_dict["Initialization_case"]

        from tipf.Models import registry as model_registry

        model_cls = model_registry.resolve(config.physics.model)
        capabilities = model_registry.capabilities_of(config.physics.model)
        boundary_specs = tuple(
            replace(
                spec,
                components=(
                    getattr(config.materials, spec.components)
                    if isinstance(spec.components, str)
                    else spec.components
                ),
            )
            for spec in capabilities.boundary_fields
        )

        if self._context is not None:
            from tipf.parallel.slab import x_periodic, x_slab_partition

            # A validated config always lists phis; an unvalidated one defaults to periodic.
            phis_policy = config.bc.fields.get("phis")
            x_kind = "periodic" if phis_policy is None else phis_policy.x_min.kind
            partition = x_slab_partition(
                legacy_dict, self._context.size, periodic=x_periodic((x_kind,))
            )
            self._grid: Any = SlabGrid(legacy_dict, partition, self._context.rank)
        elif config.grid.dims == 3:
            self._grid = grid_3D(legacy_dict)
        elif config.grid.dims == 2:
            self._grid = grid_2D(legacy_dict)
        else:  # pragma: no cover — SimConfig.GridConfig.dims is Literal[2,3]
            raise ValueError(f"GridConfig.dims must be 2 or 3; got {config.grid.dims!r}.")

        self._boundary_plan = BoundaryPlan.compile(
            config.bc,
            boundary_specs,
            self._grid,
            self._ti_type,
        )
        self._neighbor_map = self._boundary_plan.neighbor_map("phis")

        folder_path = self._resolve_output_folder(config)
        self._output_dir: Path = folder_path

        model_kwargs: dict[str, Any] = {}
        implicit_opts = config.solver.implicit
        if (
            config.solver.kind == "implicit_fd"
            and implicit_opts is not None
            and implicit_opts.concentration_update != "explicit"
        ):
            # The strategy owns stability for both fields: phi implicitly, c by the chosen
            # concentration update. The model would otherwise clamp dt to the explicit limits.
            model_kwargs["clamp_dt"] = ()
        if config.physics.anisotropy.kind == "cubic":
            from ticonstit.Microstructure.anisotropy import CubicAnisotropy

            # One strength and one crystal angle for all phases: the law reads only the first
            # phase of a pair, so unequal values would make a_ab != a_ba. The temperature stays
            # uniform, as physics.temperature promises.
            phases = config.materials.n_phases
            model_kwargs["anisotropy"] = CubicAnisotropy(
                zeta=(config.physics.anisotropy.zeta,) * phases,
                angle_deg=(config.physics.anisotropy.angle_deg,) * phases,
                cool_temperature=False,
            )
        self._legacy_model = model_cls(
            legacy_dict,
            self._grid,
            str(folder_path) + "/",  # models concatenate paths as strings
            dtype=self._ti_type,
            mechanical_driving_force=self._mechanical_driving_force,
            boundary_plan=self._boundary_plan,
            **model_kwargs,
        )
        self._bound_boundary_plan = self._legacy_model.boundary

        self._initial_condition_registry = getattr(
            self._legacy_model, "initial_case_function", None
        )

        from tipf.Sim_managers.restart import config_identity

        identity = config_identity(config)
        if self._context is not None:
            from tipf.parallel.output import SlabOutputContext, build_shard_writer

            # Directories and recovery are collective; SlabOutputContext.prepare does them.
            self._output = SlabOutputContext(self._context, self._grid, folder_path)
            self._viz_output_manager: Any = build_shard_writer(
                config.output, config.name, self._output, identity=identity
            )
        else:
            self._viz_output_manager = build_output_manager(
                cfg=config.output,
                sim_name=config.name,
                model=self._legacy_model,
                identity=identity,
            )

        self._handoff_output_manager: Any = None
        if self._context is None:
            self._build_strategy()
        elif config.solver.kind == "imex_fd" and callable(
            getattr(self._legacy_model, "imex_split", None)
        ):
            # Allocate the IMEX state and the Dirichlet lifting state under the setup gather.
            # The x-slab strategy is built later and starts with a collective schedule build;
            # a rank failing before it would leave its peers waiting there. The strategy's own
            # imex_split() call reseeds the state; its lift requests find the state allocated.
            self._legacy_model.imex_split()
            self._allocate_lift_state(self._legacy_model.boundary_state_fields())
        elif config.solver.kind == "implicit_fd":
            # Under the setup gather, ahead of the collective schedule builds: the model-field
            # exchange's, and that of the concentration operator, which reads the mask of c.
            linear_c = implicit_opts is not None and (
                implicit_opts.concentration_update == "linearly_implicit"
            )
            self._allocate_lift_state(("phis", "c") if linear_c else ("phis",))

    def _allocate_lift_state(self, names: Iterable[str]) -> None:
        """Allocate the lifting state of the named fields that have a Dirichlet face."""
        boundary = self._legacy_model.boundary
        for name in names:
            if boundary.has_dirichlet(name):
                boundary.lift_scratch(name)

    def _build_strategy(self, **distributed: Any) -> None:
        """Create the ``solver.kind`` strategy and check the precision invariant."""
        from tipf.Sim_managers.factories import StrategyFactory

        self._strategy: Any = StrategyFactory.create(
            self.cfg,
            self._legacy_model,
            output_managers=(self._viz_output_manager, self._handoff_output_manager),
            dtype=self._ti_type,
            **distributed,
        )

        self._allocated_fields: dict[str, ti.Field] = self._collect_allocated_fields()
        assert_precision_invariant(self.cfg, self._allocated_fields)
        # Taichi checks the fields declared since its last materialize (kernel launch or first
        # host access of a field) only at the next one, and keeps them in program-wide pending
        # lists until then. The strategy and its solvers declare fields after the model's last
        # kernel; materialize now, while their owners are alive, so none stays pending past
        # this manager into a later program-wide check that would read it after it is gone.
        # see lesson L20261128-0w09
        ti.sync()

    def _resolve_context(
        self,
        config: SimConfig,
        context: Any | None,
        mechanical_driving_force: MechanicalDrivingForce | None,
    ) -> Any | None:
        """Return the distributed context of an ``x_slab`` run, ``None`` for a serial run.

        Admission runs here, before any allocation, on every rank together.

        Raises:
            ValueError: a multi-rank ``context`` without a decomposition, or ``x_slab``
                without a ``context``.
            tipf.parallel.slab.SlabRefused: (every rank) a combination x_slab cannot run, or
                ranks holding different configurations.
        """
        parallel = getattr(config, "parallel", None)
        if getattr(parallel, "decomposition", "none") != "x_slab":
            if context is not None and context.size > 1:
                raise ValueError(
                    f"UnifiedSimManager got a context of {context.size} ranks but "
                    "parallel.decomposition is 'none'; every rank would run the whole domain "
                    "and overwrite the others' output. Set parallel.decomposition: x_slab."
                )
            return None
        if context is None:
            raise ValueError(
                "parallel.decomposition='x_slab' needs a distributed context, and the manager "
                "cannot create one: the GPU binding and the per-rank kernel cache must be set "
                "before Taichi starts. Start the run with `python -m tipf.parallel "
                "<config.yaml>` (one process per rank) or call "
                "tipf.parallel.launch.run_x_slab(config), or pass "
                "UnifiedSimManager(config, context=ctx)."
            )
        from tipf.parallel.slab import admit_x_slab

        admit_x_slab(config, context, mechanical_provider=mechanical_driving_force is not None)
        return context

    def _attach_slab_runtime(self) -> None:
        """Wire the exchange, the global dt and the step status into an x-slab run (collective).

        Order: exchange schedules (one collective build per field the step plan exchanges,
        each under the topology the plan names for it), the global step limits, the first
        halo fill after the initial Dirichlet writeback, then the strategy with its hooks.

        ``imex_fd`` reads no model field at a neighbour (its explicit rate is pointwise), so
        it gets no model-field exchange: its Helmholtz operator builds the exchange of its own
        operand, and its step boundary also checks the linear solve's outcome.

        ``implicit_fd`` uses the model-field exchange inside every residual evaluation, and
        its strategy takes the context as well, for the reductions of the solve. With the
        linearly implicit concentration update the strategy's operator also builds two
        exchanges of its own, for its operand and for ``D_eff``.
        """
        from tipf.parallel.slab import (
            SlabHaloExchange,
            SlabStepBoundary,
            agree_on_timestep,
            poison_ghost_planes,
        )

        ctx = self._context
        model = self._legacy_model
        check = bool(self.cfg.parallel.check_halos)
        state = dict(model.boundary_state_fields())
        if self.cfg.solver.kind == "imex_fd":
            self._halo_exchange = None
            agree_on_timestep(ctx, {"dt": model.dt})
            if check:
                for field in state.values():
                    poison_ghost_planes(field, self._grid)
            self._step_boundary = SlabStepBoundary(
                ctx, self._grid, {"phis": model.phis}, model.dt, check=check, linear_solve=True
            )
            # Before the operator's collective schedule build the strategy only checks
            # arguments every rank shares (the model's IMEX state and the Dirichlet lifting
            # state were allocated under the first gather), so every rank reaches the check.
            self._build_strategy_together(
                context=ctx, step_boundary=self._step_boundary, check_halos=check
            )
            return
        step_plan = model.explicit_fd_step_plan()
        halo_fields = step_plan.halo_fields or {
            name: (field, name) for name, field in state.items()
        }
        fields = {name: field for name, (field, _) in halo_fields.items()}
        self._halo_exchange = SlabHaloExchange(
            ctx,
            self._grid,
            fields,
            {name: self._boundary_plan.face_codes(topo) for name, (_, topo) in halo_fields.items()},
            check=check,
            depths=step_plan.halo_depths,
        )
        timestep = getattr(model, "timestep_fields", None)
        agree_on_timestep(ctx, timestep() if callable(timestep) else {"dt": model.dt})
        self._halo_exchange.refresh_all()
        if check:
            # State fields never read at a neighbour keep NaN ghosts, so a read would show.
            for name, field in state.items():
                if name not in fields:
                    poison_ghost_planes(field, self._grid)
        implicit = self.cfg.solver.kind == "implicit_fd"
        watched = {"phis": model.phis, "phis_rates": model.phis_rates}
        self._step_boundary = SlabStepBoundary(
            ctx,
            self._grid,
            watched,
            model.dt,
            check=check,
            model=model,
            strategy="ImplicitFDStrategy" if implicit else "ExplicitFDStrategy",
        )
        if callable(getattr(model, "owned_diagnostics", None)):
            # KKS: global inventory, energy and simplex error at every dump (output cadence).
            self._viz_output_manager.diagnostics_model = model
        hooks = {"halo_exchange": self._halo_exchange, "step_boundary": self._step_boundary}
        if implicit:
            self._build_strategy_together(context=ctx, **hooks)
        else:
            self._build_strategy(**hooks)

    def _build_strategy_together(self, **distributed: Any) -> None:
        """Build the strategy and gather its outcome, so one rank's failure raises on every rank.

        An IMEX or implicit strategy allocates most of the run's memory (the solver vectors
        and the Krylov basis), materialized at the ``ti.sync()`` that ends the build. Without
        the gather a rank that fails there would leave the others blocked in their first
        exchange.
        """
        setup = self._context.status.step_status(failures=_SETUP_FAILURES)
        try:
            self._build_strategy(**distributed)
        except Exception as exc:
            setup.fail(exc, kind=_setup_failure_kind(exc))
        setup.check()

    @snode_tree_budget("tipf UnifiedSimManager", phase="run")
    def run(self) -> None:
        """Step to ``cfg.time.n_steps``, finalize the viz output and write the handoff archives.

        With ``restart.restart_from`` the state comes from a checkpoint and the first step is
        the one after it; with ``restart.checkpoint_frequency`` checkpoints are written
        between steps (:mod:`tipf.Sim_managers.restart`).

        Handoff ``t``/``dt`` come from the final ``StepResult`` (the model may CFL-clamp ``dt``
        below ``cfg.time.dt``), rescaled to ``cfg.time.dt`` units; ``configured_dt`` records
        the request.

        On an x-slab run the serial-format handoff archives come last: rank 0 exports them
        after every collective of the run and after the run records, while the other ranks
        return (:func:`tipf.parallel.output.export_published_handoff`).

        Raises:
            tipf.parallel.export.HandoffExportError: (x-slab, rank 0 only) the archives could
                not be exported; the shards and the handoff manifest are complete.
        """
        from tipf.parallel.timing import new_step_timer

        checkpoint = self._run_checkpoint()
        writer = self._viz_output_manager
        start = 0
        if self.cfg.restart.restart_from is not None:
            # Both checks come before a field changes or a file is written: a refused restart
            # leaves the earlier run as it was.
            start = checkpoint.open()
            writer.plan_resume(start, **self._slab_resume_fields())
            self._load(checkpoint)
        self._record_experimental_options()
        if checkpoint is not None:
            checkpoint.retire_others()
        if start:
            writer.resume()
        else:
            writer.prepare()
        if self._context is not None:
            self._output.collective(self._record_parallel_run)
        last_result: Any = None
        timer = self._step_timer = new_step_timer()
        if timer is None:
            for step in range(start, self.cfg.time.n_steps):
                last_result = self._strategy.step(step)
                if checkpoint is not None:
                    checkpoint.after_step(step + 1, last_result)
        else:
            # The setup's halo fill is not a step's exchange.
            exchange_timer = getattr(getattr(self, "_halo_exchange", None), "timer", None)
            if exchange_timer is not None:
                exchange_timer.reset()
            self._first_step_timings = None
            for step in range(start, self.cfg.time.n_steps):
                last_result = timer.time_step(self._strategy.step, step)
                if checkpoint is not None:
                    checkpoint.after_step(step + 1, last_result)
                if step == start:
                    # The first step compiles the kernels; steady figures subtract it.
                    self._first_step_timings = self._phase_timings()

        finalize = getattr(writer, "finalize", None)
        if callable(finalize):
            finalize()

        if self._context is not None:
            from tipf.parallel.output import export_published_handoff

            self._write_slab_handoff(last_result)
            staging = self._output.staging_records()
            self._output.collective(lambda: self._record_parallel_run(staging_allocated=staging))
            export_published_handoff(self._output)
            return

        # After the viz finalize so its I/O has completed.
        out_dir = self._output_dir
        t_model, dt_model = self._effective_time(last_result)
        time_scale = self._model_time_scale()
        state = HandoffState(
            phis=self._legacy_model.phis.to_numpy(),
            c=self._legacy_model.c.to_numpy() if hasattr(self._legacy_model, "c") else None,
            c_i=self._legacy_model.c_i.to_numpy() if hasattr(self._legacy_model, "c_i") else None,
            T=self._legacy_model.T.to_numpy() if hasattr(self._legacy_model, "T") else None,
            step=self.cfg.time.n_steps - 1,
            t=t_model * time_scale,
            dt=dt_model * time_scale,
            configured_dt=self.cfg.time.dt,
        )
        dump_all_handoffs(out_dir, state, mode=self.cfg.output.handoff)

    def _run_checkpoint(self) -> Any | None:
        """The run's :class:`~tipf.Sim_managers.restart.RunCheckpoint`, ``None`` when the
        ``restart`` block asks for neither checkpoints nor a restart."""
        restart = self.cfg.restart
        if restart.checkpoint_frequency == 0 and restart.restart_from is None:
            return None
        from tipf.Sim_managers.restart import RunCheckpoint

        return RunCheckpoint(
            self.cfg,
            self._legacy_model,
            self._strategy,
            self._output_dir,
            context=self._context,
            extractor=self._output.extractor if self._context is not None else None,
        )

    def _load(self, checkpoint: Any) -> None:
        """Load the opened checkpoint and rebuild what follows from it."""
        checkpoint.load()
        if self.cfg.solver.kind == "imex_fd":
            self._legacy_model.imex_split()  # copies phis into the state the solve advances
        if getattr(self, "_halo_exchange", None) is not None:
            self._halo_exchange.refresh_all()

    def _slab_resume_fields(self) -> dict[str, Any]:
        """Extra arguments of the shard writer's ``plan_resume``; none for a serial run."""
        return {} if self._context is None else {"fields": self._slab_dump_fields()}

    def timings(self) -> dict[str, Any] | None:
        """The timers of the last :meth:`run`, or ``None`` when ``NW_TIPF_TIMING`` is unset.

        ``steps`` (:meth:`tipf.parallel.timing.StepTimer.summary`), and on an x-slab run
        ``exchange`` (the model-field halo exchange, per phase), ``imex`` (the slab solve) or
        ``implicit`` (the slab Newton solve), over every step, with ``first_step`` holding the
        same timers as they stood after the first step, which includes the kernel compilation.
        """
        if self._step_timer is None:
            return None
        out: dict[str, Any] = {"steps": self._step_timer.summary(), **self._phase_timings()}
        out["first_step"] = getattr(self, "_first_step_timings", None)
        return out

    def _phase_timings(self) -> dict[str, Any]:
        """The exchange and strategy timers as they stand now (fresh dicts, safe to keep)."""
        out: dict[str, Any] = {}
        exchange_timer = getattr(getattr(self, "_halo_exchange", None), "timer", None)
        if exchange_timer is not None:
            out["exchange"] = exchange_timer.as_dict()
        strategy_timings = getattr(self._strategy, "timings", None)
        if callable(strategy_timings):
            out.update(strategy_timings())
        return out

    def _record_experimental_options(self) -> None:
        """Warn once and write ``run_metadata.json`` when the run uses experimental options.

        These are the config's experimental options, plus ``parallel.transport='nccl'`` when
        the context runs the ``nccl`` transport although the config does not name it (it says
        ``auto`` and ``NW_TIDIST_TRANSPORT=nccl`` chose it). Runs without experimental
        options write no metadata file. On an x-slab run rank 0 writes it and a failure is
        raised on every rank.
        """
        in_use = list(experimental_options_in_use(self.cfg))
        if self._context is not None and self._context.transport_name in ("nccl", "nccl_native"):
            label = f"parallel.transport={self._context.transport_name!r}"
            if label not in in_use:
                in_use.append(label)
        labels = warn_experimental_options(in_use, app="tipf")
        if not labels:
            return
        metadata = {
            "app": "tipf",
            "config_name": self.cfg.name,
            "experimental_options": list(labels),
        }

        def write() -> None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            (self._output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))

        if self._context is None:
            write()
        else:
            self._output.collective(write, root_only=True)

    def _record_parallel_run(self, staging_allocated: list[dict[str, Any]] | None = None) -> None:
        """Write ``parallel_rank<r:04d>.json`` on every rank and ``parallel.json`` on rank 0
        (rank-local; :meth:`run` calls it under the output's collective check).

        The allocation records include the planned output staging buffers. At the end of the
        run both records are rewritten: the rank record with ``staging_allocated``, the largest
        staging buffer actually allocated per purpose, and ``parallel.json`` with the global
        KKS diagnostics of every dump (``kks_diagnostics``).
        """
        from tipf.parallel.output import (
            allocation_records,
            staging_records,
            write_rank_record,
            write_run_record,
        )

        model = self._legacy_model
        storage = getattr(model, "storage_fields", None)
        slab_fields = (
            dict(storage())
            if callable(storage)
            else {
                "phis": model.phis,
                "phis_rates": model.phis_rates,
                "energy_density": model.energy_density,
            }
        )
        # Dirichlet lifting state at the storage shape, which only a lifted (IMEX or
        # implicit) solve allocates; asking through the accessors would allocate it.
        boundary = model.boundary
        for name in model.boundary_state_fields():
            if not boundary.lift_state_allocated(name):
                continue
            for label, value in (
                ("dirichlet_values", boundary.prescribed_field(name)),
                ("free_mask", boundary.free_mask(name)),
                ("lift_scratch", boundary.lift_scratch(name)),
            ):
                if value is not None:
                    slab_fields[f"{name}.{label}"] = value
        # The scalar IMEX state and explicit rate, allocated at the storage shape.
        if getattr(model, "_imex_ready", False):
            slab_fields["imex_phi"] = model._imex_phi
            slab_fields["imex_rate"] = model._imex_rate
        check = bool(self.cfg.parallel.check_halos)
        strategy_bytes = getattr(self._strategy, "exchange_bytes", None)
        strategy_records = getattr(self._strategy, "allocation_records", None)
        exchange_bytes: dict[str, dict[str, int]] = {}
        if self._halo_exchange is not None:
            exchange_bytes.update(self._halo_exchange.bytes_per_refresh())
        if callable(strategy_bytes):
            # The exchanges a strategy builds for its own operands.
            exchange_bytes.update(strategy_bytes())
        exchange_schedules, exchange_profile = self._exchange_records()
        write_rank_record(
            self._output_dir,
            self._context,
            self._grid,
            check_halos=check,
            exchange_bytes=exchange_bytes,
            allocations=allocation_records(self._grid, slab_fields)
            + (strategy_records() if callable(strategy_records) else [])
            + staging_records(
                self._output,
                self._slab_dump_fields(),
                self._slab_handoff_fields(),
                dump_format=self.cfg.output.format,
            ),
            staging_allocated=staging_allocated,
            device=self._device,
            timings=self.timings() if staging_allocated is not None else None,
            exchange_schedules=exchange_schedules,
            exchange_profile=exchange_profile if staging_allocated is not None else None,
        )
        if self._context.rank == 0:
            writer = self._viz_output_manager
            diagnostics = (
                writer.diagnostics_log
                if staging_allocated is not None and writer.diagnostics_model is not None
                else None
            )
            write_run_record(
                self._output_dir,
                self._context,
                self._grid,
                check_halos=check,
                diagnostics=diagnostics,
            )

    def _exchange_records(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        """The context's exchange schedules and, with ``NW_TIDIST_PROFILE`` set, their profiles.

        Every schedule of the run comes from the context's factory, the model-field halo
        exchange and the IMEX operand's alike, labelled by field.
        """
        schedules = getattr(self._context, "schedules", None)
        records = getattr(schedules, "records", None)
        profiles = getattr(schedules, "profiles", None)
        mode = getattr(schedules, "profile_mode", "off")
        return (
            records() if callable(records) else [],
            profiles() if callable(profiles) and mode != "off" else None,
        )

    def _slab_dump_fields(self) -> dict[str, Any]:
        """The model fields a dump may write: ``phis``, ``c``, ``T`` among ``output.fields``."""
        model = self._legacy_model
        fields = {name: getattr(model, name, None) for name in ("phis", "c", "T")}
        return {
            name: value
            for name, value in fields.items()
            if value is not None and name in self.cfg.output.fields
        }

    def _slab_handoff_fields(self) -> dict[str, Any]:
        """The model fields the handoff reads: ``phis``, plus ``c``, ``c_i``, ``T`` when present
        and the continuous archive is written."""
        model = self._legacy_model
        fields = {"phis": model.phis}
        if self.cfg.output.handoff != "label":
            for name in ("c", "c_i", "T"):
                value = getattr(model, name, None)
                if value is not None:
                    fields[name] = value
        return fields

    def _write_slab_handoff(self, last_result: Any) -> None:
        """Write the handoff shards, then rank 0 the manifest (collective).

        :func:`tipf.parallel.output.write_slab_handoff` without the export, which
        :meth:`run` starts last; the time metadata is the serial run's.
        """
        from tipf.parallel.output import write_slab_handoff

        t_model, dt_model = self._effective_time(last_result)
        time_scale = self._model_time_scale()
        write_slab_handoff(
            self._output,
            self._slab_handoff_fields(),
            step=self.cfg.time.n_steps - 1,
            t=t_model * time_scale,
            dt=dt_model * time_scale,
            configured_dt=self.cfg.time.dt,
            mode=self.cfg.output.handoff,
            export=False,  # run() exports on rank 0 after the run records
        )

    @staticmethod
    def _effective_time(last_result: Any) -> tuple[float, float]:
        """Return ``(t, dt)`` in model time units from the final ``StepResult``.

        Raises:
            TypeError: the strategy returned no ``t``/``dt``.
        """
        t = getattr(last_result, "t", None)
        dt = getattr(last_result, "dt", None)
        if t is None or dt is None:
            raise TypeError(
                "UnifiedSimManager.run() requires the strategy's step() to return a "
                "StepResult carrying `t` and `dt` (the Strategy contract); got "
                f"{type(last_result).__name__}. The handoff time metadata is derived "
                "from that result, never from cfg.time.dt alone."
            )
        return float(t), float(dt)

    def _model_time_scale(self) -> float:
        """``cfg.time.dt`` units per model time unit: the model's ``t_f`` if it has one, else 1."""
        return float(getattr(self._legacy_model, "t_f", 1.0))

    @staticmethod
    def _build_legacy_dict(cfg: SimConfig) -> dict[str, Any]:
        """Translate :class:`SimConfig` into the legacy flat dict read by models and grids.

        The dimensional factors are the fixed module constants, not config values.
        """
        legacy: dict[str, Any] = {}
        for pair, params in cfg.materials.interactions.items():
            legacy[f"interface_energy_{pair}"] = params.interface_energy
            legacy[f"mobility_{pair}"] = params.mobility
            legacy[f"Antitrapping_correction_phases_{pair}"] = int(params.antitrapping_correction)
            legacy[f"Mobility_correction_phases_{pair}"] = int(params.mobility_correction)

        # Only the (s, s) diagonal of the legacy two-digit diffusion suffix is mapped;
        # ``specie`` is the legacy key spelling.
        for ps_key, ps_params in cfg.materials.phase_species.items():
            phase_str, species_str = ps_key.split("_")
            species_digit = str(int(species_str))
            legacy[f"diffusion_phase_{phase_str}_species_{species_digit}{species_digit}"] = (
                ps_params.diffusion
            )
            legacy[f"slope_phase_{phase_str}_specie_{species_str}"] = ps_params.slope

        legacy.update(
            {
                "time_step": cfg.time.dt,
                "number_of_steps": cfg.time.n_steps,
                "space_step": cfg.grid.space_step,
                "physical_domain": tuple(cfg.grid.physical_domain),
                "number_of_cells_in_the_interface": cfg.grid.n_cells_interface,
                "dimensions": cfg.grid.dims,
                "stencil": cfg.grid.stencil_scheme,
                "time_factor": _DEFAULT_TIME_FACTOR,
                "length_factor": _DEFAULT_LENGTH_FACTOR,
                "energy_factor": _DEFAULT_ENERGY_FACTOR,
                "gas_constant": cfg.materials.gas_constant,
                "molar_volume": cfg.materials.molar_volume,
                "solvent_melting_temp": cfg.materials.solvent_melting_temp,
                "number_of_phases": cfg.materials.n_phases,
                "number_of_species": cfg.materials.n_species,
                "Newton_solve_iterations": cfg.solver.newton_max_iter or 100,
                _LegacyYAMLKeys.NEWTON_NORM_TOL: cfg.solver.newton_norm_tol or 1.0e-6,
                _LegacyYAMLKeys.NEWTON_RES_TOL: cfg.solver.newton_res_tol or 1.0e-6,
                "Initialization_case": resolve_initial_condition(cfg.physics),
                "temperature": resolve_temperature(cfg.physics),
                "folder_path": cfg.name,
            }
        )
        return legacy

    def _resolve_mechanical_driving_force(
        self,
        cfg: SimConfig,
        mechanical_driving_force: MechanicalDrivingForce | None,
    ) -> MechanicalDrivingForce | None:
        """Return the active mechanical provider or fail with an actionable error."""
        if not cfg.physics.mechanical_coupling.enabled:
            if mechanical_driving_force is not None:
                raise ValueError(
                    "mechanical_driving_force was injected but "
                    "physics.mechanical_coupling.enabled=False. Enable the config block "
                    "or omit the provider."
                )
            return None
        if mechanical_driving_force is None:
            provider = cfg.physics.mechanical_coupling.provider or "<not specified>"
            raise ValueError(
                "physics.mechanical_coupling.enabled=True requires an injected "
                "mechanical driving-force provider. Pass "
                "UnifiedSimManager(config, mechanical_driving_force=provider) "
                f"for provider={provider!r}."
            )
        if not callable(getattr(mechanical_driving_force, "delta_f", None)):
            raise TypeError(
                "mechanical_driving_force must implement "
                "delta_f(phase_a: int, phase_b: int) -> Taichi field."
            )
        expected_shape = tuple(
            round(domain / cfg.grid.space_step + 1) for domain in cfg.grid.physical_domain
        )
        for phase_a, phase_b in _mechanical_provider_pairs(cfg):
            field = mechanical_driving_force.delta_f(phase_a, phase_b)
            shape = getattr(field, "shape", None)
            if shape is None:
                raise TypeError(
                    "mechanical_driving_force.delta_f("
                    f"{phase_a}, {phase_b}) must return a Taichi field with "
                    f"shape={expected_shape}; got {type(field).__name__} without shape."
                )
            if tuple(shape) != expected_shape:
                raise ValueError(
                    "mechanical_driving_force.delta_f("
                    f"{phase_a}, {phase_b}) returned shape={tuple(shape)}, expected "
                    f"{expected_shape} from grid.physical_domain/grid.space_step."
                )
            field_dtype = getattr(field, "dtype", None)
            if field_dtype != self._ti_type:
                raise ValueError(
                    "mechanical_driving_force.delta_f("
                    f"{phase_a}, {phase_b}) returned dtype={field_dtype}, expected "
                    f"{self._ti_type} from optimization.ti_type="
                    f"{cfg.optimization.ti_type!r}. Provider fields are read "
                    "inside the model kernels and must match the working dtype "
                    "(an off-dtype field would be silently cast in-kernel)."
                )
        return mechanical_driving_force

    def _resolve_output_folder(self, cfg: SimConfig) -> Path:
        """Create and return ``output.directory / name``, shared by model, output and handoff."""
        folder = Path(cfg.output.directory) / cfg.name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _collect_allocated_fields(self) -> dict[str, ti.Field]:
        """Return the ``{qualified name: field}`` registry of float fields for the precision check.

        Covers the model, the bound boundary plan, the strategy and its integrator; integer
        fields are excluded.
        """
        fields: dict[str, ti.Field] = {}
        model = self._legacy_model

        candidates = (
            "dt",
            "phis",
            "phis_rates",
            "c",
            "c_i",
            "antitrapping_current",
            "T",
            "energy_density",
            "D_phi_i",
            "M_field",
        )
        for attr in candidates:
            field = getattr(model, attr, None)
            if field is None:
                continue
            if not hasattr(field, "dtype"):
                continue
            fields[f"{self._QN_PREFIX}.{attr}"] = field

        # The per-cell fields of a cubic anisotropy kernel; the isotropic kernel has none.
        kernel = getattr(model, "anisotropy", None)
        for attr in ("anisotropy", "anisotropy_term"):
            field = getattr(kernel, attr, None)
            if field is not None:
                fields[f"{self._QN_PREFIX}.anisotropy.{attr}"] = field

        fields.update(model.boundary.floating_fields())

        # Lazily allocated model fields (e.g. the Binary IMEX pair) exist once the factory ran.
        model_floating = getattr(model, "floating_fields", None)
        if callable(model_floating):
            fields.update(model_floating())

        # Strategy/integrator scratch (tisolvers solve buffers) is also allocated at factory
        # time; updates keyed by qualified name make re-merging shared fields idempotent.
        integrator = getattr(self._strategy, "_integrator", None)
        if integrator is not None:
            integrator_floating = getattr(integrator, "floating_fields", None)
            if callable(integrator_floating):
                fields.update(integrator_floating())

        strategy_floating = getattr(self._strategy, "floating_fields", None)
        if callable(strategy_floating):
            fields.update(strategy_floating())

        return fields


def _mechanical_provider_pairs(cfg: SimConfig) -> tuple[tuple[int, int], ...]:
    """Return ordered phase pairs the selected model may request from a provider."""
    if cfg.physics.model == "binary_allen_cahn":
        return ((1, 0),)
    return tuple(
        (phase_a, phase_b)
        for phase_a in range(cfg.materials.n_phases)
        for phase_b in range(cfg.materials.n_phases)
        if phase_a != phase_b
    )


__all__ = ["UnifiedSimManager"]
