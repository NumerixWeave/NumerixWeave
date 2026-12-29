"""``UnifiedSimManager``: YAML-driven entry point, ``UnifiedSimManager(config=cfg).run()``.

Wires grid, materials, microstructure, FFT backend, Green operator, solver bundles, output,
the precision invariant and the solve strategy. Without override callables a ``SimDataBridge``
supplies the production hooks; any override skips the bridge (all-or-nothing when damage is on).

With ``parallel.decomposition: x_slab`` every rank builds the same manager on its slab
(:mod:`tifft.parallel.runtime`) and the constructor and ``run`` are collectives.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import taichi as ti

from nw_capabilities.experimental import experimental_options_in_use, warn_experimental_options
from tifft.Math.cufft_fields import check_cufft_libraries
from tifft.parallel.admission import solves_by_newton
from tifft.Sim_managers.config.restart import restart_in_use
from tifft.Sim_managers.config.schema import (
    LoadingComponentEntry,
    SimConfig,
    TimeVaryingValue,
    resolve_torch_device,
)
from tifft.Sim_managers.factories import (
    FFTBackendFactory,
    GridFactory,
    MaterialFactory,
    MicrostructureFactory,
    OperatorFactory,
    OutputFactory,
    SolverFactory,
)
from tifft.Sim_managers.factories.fft_backend_factory import FFTBackend
from tifft.Sim_managers.factories.material_factory import (
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.layer_resolution import LayerError, describe, unresolved_layers
from tifft.Sim_managers.precision import MPS_F64_ERROR, assert_precision_invariant
from tifft.Sim_managers.restart import RunCheckpoint, run_identity
from tifft.Sim_managers.run_diagnostics import RunDiagnostics
from tifft.Sim_managers.strategies import (
    MacroDeformationGradientStrategy,
    MacroStrainStrategy,
    SolveStrategyOrchestrator,
)
from tifft.Sim_managers.strategies.anderson_controller import (
    AndersonCoupledController,
    anderson_config_enabled,
)
from tifft.Sim_managers.strategies.base import StepResult
from tifft.Sim_managers.strategies.composite_bulk_pf import CompositeBulkPFStrategy
from tifft.Sim_managers.strategies.sub_solvers import (
    LinearElasticJFFTSubSolver,
    PFFSubSolver,
)
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tifft.Utils.backend_guard import ensure_supported_backend
from tisolvers.utils.snode_trees import snode_tree_budget

LoadingFn = Callable[[int], np.ndarray]
MechStep = Callable[[int, np.ndarray, float], dict]
MechReequilibrate = Callable[[int, float], dict]
PFFStateProvider = Callable[[int], dict]
PFFOperatorBuilder = Callable[[Any, Any, Any], Callable[[Any, Any], None]]
PFFRhsBuilder = Callable[[Any, Any, Any], Any]
PFFLipschitzProvider = Callable[[Any, Any, Any], float]
FieldProvider = Callable[[int], dict]
LoadStepTransactionFn = Callable[[], None]


def is_composite_boxel_deck(config: SimConfig) -> bool:
    """True when the YAML microstructure source is a composite-boxel bundle."""
    return config.microstructure.type == "composite_boxel_bundle"


def composite_runtime_materials_for(config: SimConfig):
    """Seven runtime pair/mixture configs for a composite-boxel deck, else ``None``.

    Damage on a ComBo deck needs ``composite_boxel.pf`` (see lesson L232);
    the finite-strain families are f64- and GMRES-only (``A_eff`` has no symmetry to exploit).
    """
    if not is_composite_boxel_deck(config):
        return None
    damage = config.physics.damage
    combo_pf = config.composite_boxel.pf if config.composite_boxel is not None else None
    # ``bulk_pf`` and the energy route give pure and pair boxels their damage without the carrier.
    bulk_pf = config.composite_boxel.bulk_pf if config.composite_boxel is not None else None
    energy = config.solver.route == "variational_energy"
    if (
        damage.enabled
        and damage.model != "none"
        and combo_pf is None
        and bulk_pf is None
        and not energy
    ):
        raise ValueError(
            "composite boxel damage requires the homogenized-boxel "
            "phase-field carrier 'composite_boxel.pf'; without it composite "
            "boxels have no damage dof and would run undamaged inside a "
            "damage-enabled deck. Got physics.damage.enabled="
            f"{damage.enabled!r}, physics.damage.model={damage.model!r}, "
            "composite_boxel.pf=None."
        )
    if config.physics.mechanics.formulation == "finite_strain":
        if config.optimization.ti_type != "f64":
            raise ValueError(
                "finite-strain composite boxel is f64-only in the first "
                "release (frozen F0 dtype contract); got "
                f"optimization.ti_type={config.optimization.ti_type!r}."
            )
        if config.solver.mechanical.linear_solver not in {"gmres", "fgmres"}:
            raise ValueError(
                "finite-strain composite boxel requires "
                "solver.mechanical.linear_solver='gmres' or 'fgmres' (the "
                "condensed effective tangent is not symmetric and no "
                "operator measurement justifies MINRES/CG yet); got "
                f"{config.solver.mechanical.linear_solver!r}."
            )
        local_solver = (
            config.composite_boxel.local_solver.model_dump()
            if config.composite_boxel is not None
            else None
        )
        return generate_composite_boxel_runtime_configs(
            config.microstructure.params.pair_results,
            finite=True,
            local_solver=local_solver,
        )
    return generate_composite_boxel_runtime_configs(config.microstructure.params.pair_results)


def _has_override_callables(
    *,
    loading_fn: Any = None,
    mech_step: Any = None,
    mech_reequilibrate: Any = None,
    pff_operator_builder: Any = None,
    pff_rhs_builder: Any = None,
    pff_state_provider: Any = None,
    pff_lipschitz_provider: Any = None,
    field_provider: Any = None,
    begin_load_step_fn: Any = None,
    rollback_load_step_fn: Any = None,
    commit_load_step_fn: Any = None,
) -> bool:
    """True if any override hook is given; then no ``SimDataBridge`` is built."""
    return any(
        cb is not None
        for cb in (
            loading_fn,
            mech_step,
            mech_reequilibrate,
            pff_operator_builder,
            pff_rhs_builder,
            pff_state_provider,
            pff_lipschitz_provider,
            field_provider,
            begin_load_step_fn,
            rollback_load_step_fn,
            commit_load_step_fn,
        )
    )


_VOIGT_INDICES: dict[str, tuple[int, int]] = {
    "eps_xx": (0, 0),
    "eps_yy": (1, 1),
    "eps_zz": (2, 2),
    "eps_xy": (0, 1),
    "eps_yz": (1, 2),
    "eps_zx": (0, 2),
}

# F_ij -> (i, j); identity F has F_xx = F_yy = F_zz = 1
_F_COMPONENT_INDICES: dict[str, tuple[int, int]] = {
    "F_xx": (0, 0),
    "F_xy": (0, 1),
    "F_xz": (0, 2),
    "F_yx": (1, 0),
    "F_yy": (1, 1),
    "F_yz": (1, 2),
    "F_zx": (2, 0),
    "F_zy": (2, 1),
    "F_zz": (2, 2),
}


@dataclass
class _DebugNamespace:
    """tifem-style ``manager.debug`` namespace, synced onto the strategy at ``run()``."""

    print_solver_diagnostics: bool = False
    check_nan_inf: bool = False
    nan_inf_raise: bool = True


def _build_anderson_controller(bridge: Any, damage_cfg: Any) -> AndersonCoupledController | None:
    """Construct the mixer + checkpoint hooks only when acceleration is enabled."""
    if bridge is None or not anderson_config_enabled(damage_cfg):
        return None
    from tisolvers.nonlinear.anderson import AndersonMixer

    aa = damage_cfg.anderson
    layouts, sizes = bridge.anderson_channel_layouts()
    mixer = AndersonMixer(
        layouts,
        dtype=bridge._ti_type,
        depth=int(getattr(aa, "depth", 3)),
        beta=float(getattr(aa, "beta", 1.0)),
        warmup=int(getattr(aa, "warmup", 1)),
        rank_tol=getattr(aa, "rank_tol", None),
        regularizer=float(getattr(aa, "regularizer", 0.0) or 0.0),
        channel_sizes=sizes,
        name="coupled_damage",
    )
    ckpt_mem = bridge.allocate_candidate_checkpoint()
    bridge.enable_anderson_work_accounting()
    return AndersonCoupledController(
        mixer=mixer,
        evaluate_at_damage=bridge.evaluate_at_damage,
        begin_candidate_checkpoint=bridge.begin_candidate_checkpoint,
        restore_candidate_checkpoint=bridge.restore_candidate_checkpoint,
        discard_candidate_checkpoint=bridge.discard_candidate_checkpoint,
        abandon_candidate_checkpoint=bridge.abandon_candidate_checkpoint,
        snapshot_damage=bridge.snapshot_anderson_damage,
        live_damage=bridge.anderson_damage_fields,
        lower_bounds=bridge.anderson_lower_bound_fields,
        install_damage=bridge.install_anderson_damage,
        work_snapshot=bridge.anderson_work_snapshot,
        max_evaluations=(
            int(aa.max_evaluations) if getattr(aa, "max_evaluations", None) is not None else None
        ),
        memory_report={
            "mixer_bytes": int(mixer.memory_bytes()),
            **ckpt_mem,
        },
    )


def _build_locally(what: str, factory: Callable[[], Any]) -> Any:
    """A construction step of a serial run; the counterpart of ``SlabRun.build``."""
    return factory()


def _cufft_unavailable(arch, torch_device, *, tensor_fft):
    if arch != ti.cuda:
        return "cuFFT requires Taichi CUDA"
    if tensor_fft and torch_device != "cuda":
        return "cuFFT requires a CUDA tensor device"
    try:
        check_cufft_libraries()
    except (OSError, RuntimeError) as exc:
        return str(exc)
    return None


def _select_fft(config: SimConfig, arch, torch_device: str, overrides: bool):
    """Resolve tensor and field backends together before allocating solver storage."""
    fft = config.solver.fft
    mech = config.solver.mechanical
    physics = config.physics
    fp64 = config.optimization.ti_type == "f64"
    residual = config.solver.route == "residual"
    energy = config.solver.route == "variational_energy"
    jfft = mech.formulation == "displacement_jfft"
    if jfft:
        mechanical = residual and mech.preconditioner in {"none", "green", "green_jacobi"}
    elif energy:
        mechanical = fp64
    else:
        small = physics.mechanics.formulation == "small_strain"
        mechanical = (
            residual
            and config.grid.periodic
            and config.grid.dim in (None, 3)
            and physics.mechanics.enabled
            and mech.formulation == "strain_galerkin"
            and mech.preconditioner in {"none", "diagonal", "reference_green"}
            and (
                (small and config.loading.control == "strain")
                or (
                    not small
                    and fp64
                    and not physics.damage.enabled
                    and config.loading.control == "deformation_gradient"
                )
            )
        )
    phase = config.grid.periodic and physics.damage.enabled and (residual or energy)
    field_mech = fft.mechanical_backend == "cufft_fields"
    field_phase = fft.phase_backend == "cufft_fields"
    explicit = fft.backend != "auto" or field_mech or field_phase
    auto_fields = fft.backend == "auto" and fp64 and not overrides
    if auto_fields:
        field_mech |= mechanical and fft.mechanical_backend == "auto"
        field_phase |= phase and fft.phase_backend == "auto"

    backend = fft.backend
    if backend == "auto":
        backend = "cufft" if auto_fields and (field_mech or field_phase) else "pytorch"

    selection = "explicit" if explicit else "default"
    if explicit:
        reason = "configured FFT backend"
    elif backend == "cufft":
        reason = "qualified FP64 CUDA field route"
    elif not fp64:
        reason = "FP32 defaults to PyTorch FFT"
    elif overrides:
        reason = "override callables use PyTorch FFT"
    else:
        reason = "no eligible FP64 field route"

    if backend == "cufft" or field_mech or field_phase:
        unavailable = _cufft_unavailable(arch, torch_device, tensor_fft=backend == "cufft")
        if unavailable:
            if explicit:
                raise ValueError(f"solver.fft requested cuFFT but {unavailable}")
            selection, reason = "fallback", unavailable
            level = logging.WARNING if arch == ti.cuda else logging.INFO
            logging.getLogger(__name__).log(level, "Using PyTorch FFT: %s", reason)
            backend = "pytorch"
            field_mech = field_phase = False

    compatible_backends = {"cufft"} if energy or jfft else {"pytorch", "cufft"}
    if field_mech and (not mechanical or backend not in compatible_backends):
        raise ValueError(
            "mechanical_backend='cufft_fields' requires a compatible CUDA mechanics route and FFT backend"
        )
    if field_phase and (not phase or backend != "cufft"):
        raise ValueError(
            "phase_backend='cufft_fields' requires periodic CUDA phase-field physics and backend='cufft'"
        )
    return (
        fft.model_copy(
            update={
                "backend": backend,
                "mechanical_backend": "cufft_fields" if field_mech else "legacy",
                "phase_backend": "cufft_fields" if field_phase else "legacy",
            }
        ),
        selection,
        reason,
    )


class UnifiedSimManager:
    """User-facing entry point: wires factories + orchestrator + run loop.

    ``context`` is the :class:`tidist.DistributedContext` of an x-slab run, required by
    ``parallel.decomposition: x_slab`` and refused without it; ``device`` is this rank's device
    record for the manifest. ``python -m tifft.parallel`` provides both.
    """

    slab_run: Any = None
    _checkpoint: RunCheckpoint | None = None

    @snode_tree_budget("tifft UnifiedSimManager")
    def __init__(
        self,
        config: SimConfig,
        *,
        loading_fn: LoadingFn | None = None,
        mech_step: MechStep | None = None,
        mech_reequilibrate: MechReequilibrate | None = None,
        pff_operator_builder: PFFOperatorBuilder | None = None,
        pff_rhs_builder: PFFRhsBuilder | None = None,
        pff_state_provider: PFFStateProvider | None = None,
        pff_lipschitz_provider: PFFLipschitzProvider | None = None,
        field_provider: FieldProvider | None = None,
        begin_load_step_fn: LoadStepTransactionFn | None = None,
        rollback_load_step_fn: LoadStepTransactionFn | None = None,
        commit_load_step_fn: LoadStepTransactionFn | None = None,
        config_dir: Path | None = None,
        context: Any = None,
        device: Any = None,
    ) -> None:
        # Before any allocation: Metal is not supported (lesson L251, f64-only paths).
        ensure_supported_backend()
        self.config = config

        ti_type = ti.f64 if config.optimization.ti_type == "f64" else ti.f32
        self._ti_type = ti_type

        self._formulation = config.physics.mechanics.formulation

        _override_mode = _has_override_callables(
            loading_fn=loading_fn,
            mech_step=mech_step,
            mech_reequilibrate=mech_reequilibrate,
            pff_operator_builder=pff_operator_builder,
            pff_rhs_builder=pff_rhs_builder,
            pff_state_provider=pff_state_provider,
            pff_lipschitz_provider=pff_lipschitz_provider,
            field_provider=field_provider,
            begin_load_step_fn=begin_load_step_fn,
            rollback_load_step_fn=rollback_load_step_fn,
            commit_load_step_fn=commit_load_step_fn,
        )
        # On x slabs the admission refuses callables, also those of one rank only, on every rank.
        if _override_mode and context is None and restart_in_use(config):
            raise ValueError(
                "restart cannot be used with callables passed to UnifiedSimManager: their state is "
                "not in a checkpoint."
            )
        # Refuses, on every rank alike and before any allocation, what x slabs cannot run.
        if context is not None:
            from tifft.parallel.runtime import SlabRun

            self.slab_run = SlabRun(context, config, overrides=_override_mode, device=device)
        elif config.parallel.decomposition != "none":
            raise ValueError(
                f"parallel.decomposition={config.parallel.decomposition!r} needs one process per "
                "rank; start the run with python -m tifft.parallel."
            )
        slab_run = self.slab_run
        # Runs a construction step; on x slabs its failure on one rank raises on every rank.
        build = _build_locally if slab_run is None else slab_run.build

        # one torch device for FFT and SimData; 'auto' skips MPS for f64 (no complex128)
        self._torch_device = (
            resolve_torch_device(
                config.optimization.torch_device,
                allow_mps=(ti_type is ti.f32),
            )
            if slab_run is None
            else "cpu"  # the slab route holds no tensors
        )

        if slab_run is None:
            fft, self._fft_selection, self._fft_reason = _select_fft(
                config, ti.lang.impl.current_cfg().arch, self._torch_device, _override_mode
            )
        else:
            phase = "x_slab" if config.physics.damage.enabled else "legacy"
            fft = config.solver.fft.model_copy(
                update={"mechanical_backend": "x_slab", "phase_backend": phase}
            )
            self._fft_selection, self._fft_reason = "default", "parallel.decomposition"
        self._resolved_fft = fft
        field_mechanics = fft.mechanical_backend in ("cufft_fields", "x_slab")
        self._jfft_field_fft = (
            field_mechanics and config.solver.mechanical.formulation == "displacement_jfft"
        )
        self._energy_field_fft = field_mechanics and config.solver.route == "variational_energy"
        self._field_fft = field_mechanics and not (self._jfft_field_fft or self._energy_field_fft)
        self._phase_field_fft = fft.phase_backend in ("cufft_fields", "x_slab")

        # reject explicit mps+f64 before any torch allocation
        if self._torch_device == "mps" and ti_type is ti.f64:
            raise ValueError(f"optimization.{MPS_F64_ERROR}")

        self.grid = GridFactory.build(config.grid)

        # ComBo: bundle first, then seven runtime descriptors, then two-pass MaterialFactory (nphases 11)
        self.composite_bundle = None
        composite_materials = composite_runtime_materials_for(config)
        if composite_materials is not None:
            self.composite_bundle = MicrostructureFactory.build_bundle(
                config.microstructure, grid=self.grid, config_dir=config_dir
            )
            self.microstructure = self.composite_bundle.runtime_material_id
            self.materials = MaterialFactory.create(
                config.materials,
                ti_type=ti_type,
                formulation=self._formulation,
                composite_materials=composite_materials,
            )
        else:
            self.materials = build(
                "the materials",
                lambda: MaterialFactory.create(
                    config.materials, ti_type=ti_type, formulation=self._formulation
                ),
            )
            self.microstructure = build(
                "the microstructure",
                lambda: MicrostructureFactory.build(config.microstructure, grid=self.grid),
            )
        # Here every rank still holds the whole phase map, so the rank that reports looks alone.
        self._unresolved_layers: tuple[LayerError, ...] = ()
        if not _override_mode:
            looks = slab_run is None or slab_run.is_root
            self._unresolved_layers = build(
                "the check of the layers",
                lambda: unresolved_layers(config, self.microstructure) if looks else (),
            )
        identity = (
            build("the run identity", lambda: run_identity(config, self.microstructure))
            if restart_in_use(config)
            else None
        )
        nphases = max(self.materials.keys()) + 1 if self.materials else 1

        if slab_run is None:
            self.fft_backend = FFTBackendFactory.build(
                fft,
                dims=self.grid.dims,
                ti_type=config.optimization.ti_type,
                torch_device=self._torch_device,
            )
        else:
            transform = slab_run.open_transform(check=config.parallel.check_exchanges)
            self.fft_backend = FFTBackend(f"x_slab_{transform.backend}", transform)

        self.gops = build(
            "the Green operator",
            lambda: OperatorFactory.build(
                config.solver.fft,
                self.grid,
                nphases=nphases,
                default_fp=ti_type,
                formulation=self._formulation,
            ),
        )

        # created early so test stubs can introspect the directory
        if slab_run is None:
            self.output_manager = OutputFactory.build(
                config.output, sim_name=config.name, identity=identity
            )
        else:
            from tifft.parallel.output import SlabOutputManager

            self.output_manager = SlabOutputManager(
                slab_run, config.output, grid=self.grid, sim_name=config.name, identity=identity
            )

        from tisolvers.utils.layout import Layout

        is_displacement_jfft = config.solver.mechanical.formulation == "displacement_jfft"
        voxel_dims = self.grid.dims if slab_run is None else slab_run.slab.local_dims
        mech_layout = (
            Layout(ndim=3, dims=voxel_dims, kind="vector", vec_dim=3)
            if is_displacement_jfft
            else Layout(ndim=3, dims=voxel_dims, kind="matrix", mat_dim=3)
        )

        def _mechanical_solver() -> Any:
            mechanical = config.solver.mechanical
            if slab_run is None:
                return SolverFactory.build_mechanical(mechanical, mech_layout, dtype=ti_type)
            space = slab_run.collective_space(mech_layout, "tifft_mechanical_space")
            if solves_by_newton(config):
                return SolverFactory.describe_newton_inner(mechanical, space)
            return SolverFactory.build_mechanical(
                mechanical, mech_layout, dtype=ti_type, space=space
            )

        self.mech_solver = build("the Krylov solver", _mechanical_solver)

        # defensive arm: the schema already rejects GTN/monolithic
        damage_cfg = config.physics.damage
        match (damage_cfg.model, damage_cfg.coupling):
            case ("none", _):
                damage_active = False
            case ("phase_field", "staggered"):
                damage_active = damage_cfg.enabled
            case (model, coupling):
                raise NotImplementedError(
                    f"Unsupported damage mode (model={model!r}, "
                    f"coupling={coupling!r}); the schema validator should "
                    "have caught this. The supported combinations are listed in "
                    "docs/apps/tifft/api/config-reference.md."
                )
        # Frozen damage keeps the damage fields (seeded, degrading the stiffness) but never
        # builds the phase-field solve.
        damage_frozen = damage_active and bool(damage_cfg.frozen)
        damage_enabled = damage_active and not damage_frozen
        self.damage_frozen = damage_frozen

        # No override callables -> production SimDataBridge; any override -> no bridge.
        self._bridge: SimDataBridge | None = None
        if is_displacement_jfft and _override_mode:
            raise ValueError(
                "displacement_jfft owns its vector mechanics operator and load-step "
                "transaction state; UnifiedSimManager callback overrides are not "
                "supported for this formulation."
            )

        # With damage enabled the override hook set must be complete (no bridge fills gaps).
        if _override_mode and damage_enabled:
            _required = {
                "mech_step": mech_step,
                "mech_reequilibrate": mech_reequilibrate,
                "field_provider": field_provider,
                "pff_state_provider": pff_state_provider,
                "pff_operator_builder": pff_operator_builder,
                "pff_rhs_builder": pff_rhs_builder,
                "begin_load_step_fn": begin_load_step_fn,
                "rollback_load_step_fn": rollback_load_step_fn,
                "commit_load_step_fn": commit_load_step_fn,
            }
            if (
                config.solver.damage is not None
                and config.solver.damage.phi_solver.type == "fista"
                and config.solver.damage.phi_solver.lipschitz_mode == "analytic"
            ):
                _required["pff_lipschitz_provider"] = pff_lipschitz_provider
            _missing = [name for name, cb in _required.items() if cb is None]
            if _missing:
                raise ValueError(
                    "Incomplete damage-provider override set. With "
                    "damage.enabled=True, supplying any override callable "
                    "skips the production SimDataBridge, so you must supply "
                    "the full coupled-path hook set. Missing: "
                    f"{', '.join(_missing)}. Supported patterns: (a) pass NO "
                    "override callables and let SimDataBridge wire the whole "
                    "coupled path, or (b) pass all of "
                    f"{', '.join(_required)} (loading_fn is optional — it "
                    "falls back to the built-in constant-rate driver)."
                )

        # resolve ``auto`` once from the solver/model schema
        _phi_solver_cfg = (
            config.solver.damage.phi_solver
            if (damage_enabled and config.solver.damage is not None)
            else None
        )
        _irreversibility_mode = (
            config.solver.damage.resolved_irreversibility
            if (damage_enabled and config.solver.damage is not None)
            else "history"
        )

        if not _override_mode:
            self._bridge = SimDataBridge(
                grid=self.grid,
                materials=self.materials,
                material_configs=config.materials,
                microstructure_phases=self.microstructure,
                gops=self.gops,
                mech_solver_bundle=self.mech_solver,
                fft_backend=self.fft_backend if slab_run is None else None,
                ti_type=ti_type,
                mech_solver_cfg=config.solver.mechanical,
                damage_enabled=damage_active,
                sim_name=config.name,
                output_folder=str(self.output_manager.directory),
                loading_fn=self._default_loading_fn,
                output_field_names=list(config.output.fields),
                n_steps=config.solver.time.n_steps,
                initial_damage_cfg=getattr(damage_cfg, "initial_damage", None),
                torch_device=self._torch_device,
                formulation=self._formulation,
                composite_bundle=self.composite_bundle,
                # None: composite boxels stay damage-free
                composite_pf=(
                    config.composite_boxel.pf if config.composite_boxel is not None else None
                ),
                composite_interface=(
                    config.composite_boxel.interface if config.composite_boxel is not None else None
                ),
                irreversibility_mode=_irreversibility_mode,
                history_threshold=(
                    config.solver.damage.history_threshold
                    if config.solver.damage is not None
                    else 0.95
                ),
                lipschitz_safety=(
                    _phi_solver_cfg.lipschitz_safety if _phi_solver_cfg is not None else 1.05
                ),
                snapback_fence=(
                    config.solver.damage.snapback_fence
                    if config.solver.damage is not None
                    else "reject"
                ),
                cohesive_phase_mass=(
                    config.solver.damage.cohesive_phase_mass
                    if config.solver.damage is not None
                    else "frozen"
                ),
                a1_latch=damage_cfg.a1_latch,
                stub_dead_staging_fields=config.optimization.stub_dead_staging_fields,
                cache_cohesive_jump_inverses=(config.optimization.cache_cohesive_jump_inverses),
                slab=None if slab_run is None else slab_run.slab,
                keep_output=config.restart.restart_from is not None,
            )
            if slab_run is not None:
                # The planes of this rank; the array of the whole grid is no longer needed.
                self.microstructure = self._bridge._microstructure_phases
            if damage_active:
                _enable_anisotropic_ell(self._bridge, config)

        self.damage_solver = None
        # The cg phase solve's preconditioner (Jacobi or history-spectral), when one is built.
        self.phase_preconditioner = None
        self.pff_subsolver: PFFSubSolver | None = None
        if damage_enabled and config.solver.damage is not None:
            damage_layout = Layout(ndim=3, dims=voxel_dims, kind="scalar")

            def _damage_solver() -> Any:
                bundle = SolverFactory.build_damage(
                    config.solver.damage.phi_solver,
                    damage_layout,
                    dtype=ti_type,
                    space=(
                        None
                        if slab_run is None
                        else slab_run.collective_space(damage_layout, "tifft_phase_space")
                    ),
                    first_index=0 if slab_run is None else slab_run.slab.geometry.x_range[0],
                )
                # Finalize the damage solver's FieldsBuilder now: a later ti.ndarray launch needs every builder finalized.
                solver = bundle.solver if hasattr(bundle, "solver") else bundle
                if hasattr(solver, "finalize"):
                    solver.finalize()
                return bundle

            self.damage_solver = build("the phase-field solver", _damage_solver)
            self.pff_subsolver = PFFSubSolver(
                self.damage_solver,
                config.solver.damage,
                slab=None if slab_run is None else slab_run.slab,
            )
            phase_preconditioner = build(
                "the phase-field preconditioner",
                lambda: _build_phase_preconditioner(
                    config.solver.damage.phi_solver, self._bridge, damage_layout
                ),
            )
            if phase_preconditioner is not None:
                self.pff_subsolver.set_preconditioner(phase_preconditioner)
            self.phase_preconditioner = phase_preconditioner
            # fiber-rupture channels: one bounded solver per channel
            if self._bridge is not None and self._bridge.has_secondary_damage_channels:
                build(
                    "the fiber phase-field solvers",
                    lambda: self._bridge.configure_secondary_damage_solvers(config.solver.damage),
                )
            # Duvaut-Lions viscosity (no-op unless solver.damage.viscosity is set)
            if self._bridge is not None:
                self._bridge.configure_viscosity(config.solver.damage)
                # tangent-mass floor; must precede the first tangent kernel compilation
                self._bridge.configure_tangent_floor(config.solver.damage)
            # bridge builders unless overridden
            _bridge_for_pff = self._bridge
            _operator_builder = (
                pff_operator_builder
                if pff_operator_builder is not None
                else (_bridge_for_pff.pff_operator_builder if _bridge_for_pff is not None else None)
            )
            if phase_preconditioner is not None and _operator_builder is not None:
                _operator_builder = _refreeze_on_build(_operator_builder, phase_preconditioner)
            self.pff_subsolver.set_operator_builder(_operator_builder)
            self.pff_subsolver.set_rhs_builder(
                pff_rhs_builder
                if pff_rhs_builder is not None
                else (_bridge_for_pff.pff_rhs_builder if _bridge_for_pff is not None else None)
            )
            # refresh coefficients inside the phase solve (bridge only; lesson L300)
            self.pff_subsolver.set_coefficient_refresh(
                _bridge_for_pff.update_history_for_domain
                if (config.solver.damage.relinearise_coefficients and _bridge_for_pff is not None)
                else None
            )
            if config.solver.damage.phi_solver.type == "fista" and (
                config.solver.damage.phi_solver.lipschitz_mode == "analytic"
            ):
                self.pff_subsolver.set_lipschitz_provider(
                    pff_lipschitz_provider
                    if pff_lipschitz_provider is not None
                    else (
                        _bridge_for_pff.pff_lipschitz_provider
                        if _bridge_for_pff is not None
                        else None
                    )
                )

            if config.solver.damage.phi_solver.atol_state_units == "a0":
                if _bridge_for_pff is None:
                    raise ValueError(
                        "solver.damage.phi_solver.atol_state_units='a0' needs the production "
                        "SimDataBridge for the PF residual scale; in override mode use "
                        "atol_state_units='absolute'."
                    )
                self.pff_subsolver.set_residual_scale_provider(
                    _bridge_for_pff.pff_residual_scale_provider
                )
            if config.solver.damage.phi_solver.type == "lbfgs_b":
                if _bridge_for_pff is None:
                    raise ValueError(
                        "solver.damage.phi_solver.type='lbfgs_b' needs the production "
                        "SimDataBridge (channel energy / residual closures)."
                    )
                _bridge_for_pff.bind_energy_minimiser(self.pff_subsolver, self.damage_solver.solver)
            # channel-0 KKT certificate / energy line search (used only with kkt_tol / line_search)
            if _bridge_for_pff is not None:
                if config.solver.damage.kkt_tol is not None:
                    self.pff_subsolver.set_residual_scale_provider(
                        _bridge_for_pff.pff_residual_scale_provider
                    )
                self.pff_subsolver.set_local_energy_provider(
                    _bridge_for_pff.pff_local_energy_provider
                )
                self.pff_subsolver.set_proximal_term_provider(
                    _bridge_for_pff.pff_proximal_term_provider
                )
                self.pff_subsolver.set_sync_fn(_bridge_for_pff.gather_damage_from_full)
            elif config.solver.damage.kkt_tol is not None or (
                config.solver.damage.line_search != "none"
            ):
                raise ValueError(
                    "solver.damage.kkt_tol / line_search need the production SimDataBridge "
                    "(residual scale, channel energy); they are unavailable in override mode."
                )

        self.jfft_subsolver: LinearElasticJFFTSubSolver | None = None
        if is_displacement_jfft:
            if self._bridge is None:
                raise RuntimeError("displacement_jfft requires the production SimDataBridge.")
            self.jfft_subsolver = LinearElasticJFFTSubSolver(
                bridge=self._bridge,
                solver_bundle=self.mech_solver,
                mechanical_config=config.solver.mechanical,
                layout=mech_layout,
                fft_backend=self.fft_backend,
                damage_enabled=damage_enabled,
            )

        if self._field_fft:
            if self._bridge is None:
                raise ValueError("cufft_fields requires the production SimDataBridge")
            sd = self._bridge.sim_data
            sd.enable_mechanical_field_fft(None if slab_run is None else slab_run.fft)

        if self._phase_field_fft:
            if self._bridge is None:
                raise ValueError(
                    "phase_backend='cufft_fields' requires the production SimDataBridge"
                )
            sd = self._bridge.sim_data
            bulk_pf = (
                config.composite_boxel is not None and config.composite_boxel.bulk_pf is not None
            )
            sd.enable_phase_field_fft(
                None if slab_run is None else slab_run.fft,
                heterogeneous=(
                    bulk_pf
                    or config.solver.route == "variational_energy"
                    or self._bridge.pf_assembly_tag() == "het"
                ),
            )

        if self._energy_field_fft:
            if self._bridge is None:
                raise ValueError(
                    "Field-native energy projection requires the production SimDataBridge"
                )
            sd = self._bridge.sim_data
            sd._energy_field_fft_enabled = True
            sd._field_projector = None
            sd.energy_cufft_calls = 0

        # precision invariant; the resolved device lets the mps+f64 guard fire for 'auto' too
        assert_precision_invariant(
            optimization_ti_type=config.optimization.ti_type,
            sim_data_default_fp=ti_type,
            fft_backend=self.fft_backend,
            torch_device=self._torch_device,
        )

        # stub control modes raise here
        routing_strategy = SolveStrategyOrchestrator.build(config)

        # rebuild the routing-only strategy with live callables
        if isinstance(routing_strategy, MacroDeformationGradientStrategy):
            # F-control: ``multiplicative_pure_shear`` builds diag(1+l, 1/(1+l), 1); an explicit loading_fn wins.
            _f_control_default = (
                self._default_loading_fn_f_control_pure_shear
                if config.loading.schedule == "multiplicative_pure_shear"
                else self._default_loading_fn_f_control
            )
            self.strategy = MacroDeformationGradientStrategy(
                analysis_type=routing_strategy.analysis_type,
                damage_model=routing_strategy.damage_model,
                n_steps=config.solver.time.n_steps,
                loading_fn=loading_fn or _f_control_default,
                mech_step=mech_step
                or (self._bridge.mech_step if self._bridge is not None else None),
                field_provider=field_provider
                or (self._bridge.field_provider if self._bridge is not None else None),
                dt=config.solver.time.dt,
                output_manager=self.output_manager,
                grid=self.grid,
            )
        elif not isinstance(routing_strategy, MacroStrainStrategy):
            # defensive: stub modes raise in their constructors
            self.strategy = routing_strategy
        else:
            _bridge = self._bridge
            # outer mech<->PFF stagger controls and the FISTA seed/gather hooks need damage and a bridge
            _damage_cfg = config.solver.damage if damage_enabled else None
            _phi_seed_fn = (
                _bridge.enforce_phi_floor_for_fista_call
                if (
                    damage_enabled
                    and _bridge is not None
                    and _damage_cfg is not None
                    and _damage_cfg.phi_solver.type == "fista"
                    and _damage_cfg.phi_solver.lipschitz_mode == "power"
                )
                else None
            )
            _gather_damage_fn = (
                _bridge.gather_damage_from_full
                if (damage_enabled and _bridge is not None)
                else None
            )
            _snapshot_damage_prev_fn = (
                _bridge.snapshot_damage_prev_for_load_step
                if (damage_enabled and _bridge is not None)
                else None
            )
            _jfft = self.jfft_subsolver
            _mech_reequilibrate = mech_reequilibrate or (
                _jfft.mech_reequilibrate
                if (damage_enabled and _jfft is not None)
                else (
                    _bridge.mech_reequilibrate if (damage_enabled and _bridge is not None) else None
                )
            )
            _begin_load_step_fn = begin_load_step_fn or (
                _jfft.begin_load_step_transaction
                if (damage_enabled and _jfft is not None)
                else (
                    _bridge.begin_load_step_transaction
                    if (damage_enabled and _bridge is not None)
                    else None
                )
            )
            _rollback_load_step_fn = rollback_load_step_fn or (
                _jfft.rollback_load_step_transaction
                if (damage_enabled and _jfft is not None)
                else (
                    _bridge.rollback_load_step_transaction
                    if (damage_enabled and _bridge is not None)
                    else None
                )
            )
            _commit_load_step_fn = commit_load_step_fn or (
                _jfft.commit_load_step_transaction
                if (damage_enabled and _jfft is not None)
                else (
                    _bridge.commit_load_step_transaction
                    if (damage_enabled and _bridge is not None)
                    else None
                )
            )
            # viscosity hooks; path_arclength pre-integrates the default schedule (custom loading_fn may be stateful)
            _visc_on = (
                damage_enabled
                and _bridge is not None
                and _damage_cfg is not None
                and _damage_cfg.viscosity is not None
            )
            if _visc_on and _damage_cfg.viscosity.time_scale == "path_arclength":
                if loading_fn is None:
                    _bridge.set_viscosity_path_arclength(
                        self._loading_path_arclength(config.solver.time.n_steps)
                    )
            self.strategy = MacroStrainStrategy(
                analysis_type=routing_strategy.analysis_type,
                damage_model="none" if damage_frozen else routing_strategy.damage_model,
                n_steps=config.solver.time.n_steps,
                loading_fn=loading_fn
                or (_bridge.loading_fn if _bridge is not None else self._default_loading_fn),
                mech_step=mech_step
                or (
                    _jfft.mech_step
                    if _jfft is not None
                    else (_bridge.mech_step if _bridge is not None else None)
                ),
                mech_reequilibrate=_mech_reequilibrate,
                pff_subsolver=self.pff_subsolver,
                pff_state_provider=(
                    pff_state_provider
                    or (_bridge.pff_state_provider if _bridge is not None else None)
                )
                if damage_enabled
                else None,
                field_provider=field_provider
                or (_bridge.field_provider if _bridge is not None else None),
                damage_solver_config=_damage_cfg,
                phi_seed_fn=_phi_seed_fn,
                gather_damage_fn=_gather_damage_fn,
                snapshot_damage_prev_fn=_snapshot_damage_prev_fn,
                begin_load_step_fn=_begin_load_step_fn,
                rollback_load_step_fn=_rollback_load_step_fn,
                commit_load_step_fn=_commit_load_step_fn,
                # Without bulk damage no transaction runs; the bridge still has to accept the
                # local-CZM interface damage after each converged step.
                commit_accepted_step_fn=(
                    _bridge.commit_accepted_mechanical_step
                    if (not damage_enabled and _bridge is not None)
                    else None
                ),
                energy_diagnostics_provider=(
                    _bridge.pff_energy_diagnostics_provider
                    if (
                        damage_enabled
                        and _bridge is not None
                        and _damage_cfg is not None
                        and _damage_cfg.enable_energy_diagnostics
                    )
                    else None
                ),
                secondary_damage_solve_fn=(
                    _bridge.solve_secondary_damage_channels
                    if (
                        damage_enabled
                        and _bridge is not None
                        and _bridge.has_secondary_damage_channels
                    )
                    else None
                ),
                dt=config.solver.time.dt,
                output_manager=self.output_manager,
                grid=self.grid,
                viscous_step_fn=(_bridge.set_viscous_load_step if _visc_on else None),
                relaxation_increment_fn=(_bridge.relaxation_increment if _visc_on else None),
                viscosity_diagnostics_fn=(_bridge.pff_viscosity_diagnostics if _visc_on else None),
                # coupled-state consistency of the KKT gate
                mark_coupled_state_fn=(_bridge.mark_coupled_state if _bridge is not None else None),
                coupled_state_changes_fn=(
                    _bridge.coupled_state_changes if _bridge is not None else None
                ),
                mechanical_certificate_fn=(
                    _bridge.mechanical_certificate
                    if _bridge is not None and _jfft is None
                    else None
                ),
                anderson_controller=_build_anderson_controller(_bridge, _damage_cfg),
                coupled_correction_fn=self._build_coupled_corrections(_bridge, _damage_cfg),
                slab=None if slab_run is None else slab_run.slab,
            )
            self.composite_bulk_pf = None
            _bulk_cfg = (
                config.composite_boxel.bulk_pf if config.composite_boxel is not None else None
            )
            if _bulk_cfg is not None:
                self.strategy = self._build_composite_bulk_pf_strategy(
                    _bridge, _bulk_cfg, loading_fn=loading_fn, field_provider=field_provider
                )
            self.variational_energy = None
            if config.solver.route == "variational_energy":
                self.strategy = self._build_variational_energy_strategy(_bridge)

        if identity is not None:
            route = {
                "device": ti.lang.impl.current_cfg().arch.name,
                "tensor_device": self._torch_device,
                "fft_backend": self.fft_backend.backend_name,
                "mechanical_backend": fft.mechanical_backend,
                "phase_backend": fft.phase_backend,
            }
            self._checkpoint = RunCheckpoint(config, self._bridge, identity, slab_run, route=route)

        self.debug = _DebugNamespace(
            print_solver_diagnostics=config.debug.print_solver_diagnostics,
            check_nan_inf=config.debug.check_nan_inf,
            nan_inf_raise=config.debug.nan_inf_raise,
        )

    def _build_composite_bulk_pf_strategy(
        self, bridge: Any, bulk_cfg: Any, *, loading_fn: Any, field_provider: Any
    ) -> CompositeBulkPFStrategy:
        """The bulk phase-field route on composite boxels replaces the standard stagger."""
        if bridge is None:
            raise ValueError(
                "composite_boxel.bulk_pf needs the production SimDataBridge; it is unavailable "
                "with override callables."
            )
        from tifft.Sim_managers.wiring.composite_bulk_pf_route import CompositeBulkPFRoute

        self.composite_bulk_pf = CompositeBulkPFRoute(
            bridge,
            bulk_cfg,
            material_configs=self.config.materials,
            models=self.materials,
            spacing=tuple(float(v) for v in self.grid.spacing),
            cap=self.config.composite_boxel.cap,
            mechanical_rtol=float(self.config.solver.mechanical.rtol),
        )
        return CompositeBulkPFStrategy(
            route=self.composite_bulk_pf,
            n_steps=self.config.solver.time.n_steps,
            loading_fn=loading_fn or bridge.loading_fn,
            mech_step=bridge.mech_step,
            mech_reequilibrate=bridge.mech_reequilibrate,
            begin_load_step_fn=bridge.begin_load_step_transaction,
            rollback_load_step_fn=bridge.rollback_load_step_transaction,
            commit_load_step_fn=bridge.commit_load_step_transaction,
            field_provider=field_provider or self.composite_bulk_pf.field_provider,
            dt=self.config.solver.time.dt,
            output_manager=self.output_manager,
            grid=self.grid,
        )

    def _build_variational_energy_strategy(self, bridge: Any):
        """The incremental-energy route replaces the residual routes for the whole run."""
        if bridge is None:
            raise ValueError(
                "solver.route='variational_energy' needs the production SimDataBridge; it is "
                "unavailable with override callables."
            )
        from tifft.Sim_managers.strategies.variational_energy import VariationalEnergyStrategy
        from tifft.Sim_managers.wiring.variational_energy_route import VariationalEnergyRoute

        dt = float(self.config.solver.time.dt)

        def target(step_idx: int) -> np.ndarray:
            return self._macro_strain_at((step_idx + 1) * dt)

        self.variational_energy = VariationalEnergyRoute(
            bridge,
            self.config.solver.variational_energy,
            material_configs=self.config.materials,
            models=self.materials,
            spacing=tuple(float(v) for v in self.grid.spacing),
            first_macro_strain=target(0),
        )
        return VariationalEnergyStrategy(
            route=self.variational_energy,
            n_steps=self.config.solver.time.n_steps,
            target_fn=target,
            dt=dt,
            output_manager=self.output_manager,
            grid=self.grid,
        )

    def _build_coupled_corrections(self, bridge: Any, damage_cfg: Any):
        """The fixed-strain correction driver when ``solver.damage.coupled_correction`` is set."""
        self.coupled_corrections = None
        cc = getattr(damage_cfg, "coupled_correction", None) if damage_cfg is not None else None
        if cc is None:
            return None
        if bridge is None or self.pff_subsolver is None:
            raise ValueError(
                "solver.damage.coupled_correction needs the production SimDataBridge and the "
                "phase-field sub-solver; it is unavailable with override callables."
            )
        from tifft.Sim_managers.wiring.coupled_corrections import CoupledCorrectionDriver

        self.coupled_corrections = CoupledCorrectionDriver(
            bridge, self.pff_subsolver, cc, dt=self.config.solver.time.dt
        )
        return self.coupled_corrections

    @snode_tree_budget("tifft UnifiedSimManager", phase="run")
    def run(self) -> list[StepResult]:
        """Run the wired strategy, write the manifest, then finalize output (vti post-conversion).

        The ``debug`` block (``manager.debug`` flags plus the CSV paths) is applied for this call
        only; see :mod:`tifft.Sim_managers.run_diagnostics`.

        With ``restart.restart_from`` the run continues that checkpoint. The checkpoint and the
        earlier output are validated on every rank before a field changes, and no file changes
        before the fields are loaded on every rank.

        Returns:
            The results of the steps this call has run. ``manifest.json`` lists those from before
            a restart too.
        """
        slab_run = self.slab_run
        # Every rank has the same numbers, so one rank reports them.
        reports = slab_run is None or slab_run.is_root
        if reports:
            warn_experimental_options(experimental_options_in_use(self.config), app="tifft")
        if self._unresolved_layers:
            logging.getLogger(__name__).warning(
                "%s", describe(self._unresolved_layers, self.config.solver.fft.nyquist)
            )
        strategy = self.strategy
        strategy.print_solver_diagnostics = self.debug.print_solver_diagnostics and reports
        stagger_rows = isinstance(strategy, MacroStrainStrategy) and strategy.damage_enabled
        build = _build_locally if slab_run is None else slab_run.build
        checkpoint, start = self._checkpoint, 0
        completed: list[dict[str, Any]] = []
        if checkpoint is not None and self.config.restart.restart_from is not None:
            start = checkpoint.open()
            self.output_manager.plan_resume(start, self.grid)
        run_diag = build(
            "the run diagnostics",
            lambda: RunDiagnostics(
                print_solver_diagnostics=self.debug.print_solver_diagnostics and reports,
                check_nan_inf=self.debug.check_nan_inf,
                nan_inf_raise=self.debug.nan_inf_raise,
                solver_iteration_csv=self.config.debug.solver_iteration_csv if reports else None,
                step_diagnostics_csv=self.config.debug.step_diagnostics_csv if reports else None,
                sim_data=self._bridge.sim_data if self._bridge is not None else None,
                stagger_rows=stagger_rows,
                first_step=start,
            ),
        )
        previous_progress_fn = getattr(strategy, "stagger_progress_fn", None)
        # One rank writes the rows of the passes; all of them take part in the check of each.
        shared_rows = (
            slab_run is not None
            and stagger_rows
            and self.config.debug.solver_iteration_csv is not None
        )
        follows_stagger = shared_rows or run_diag.wants_stagger_records
        if follows_stagger:

            def _progress(step_idx: int, record: dict) -> None:
                if shared_rows:
                    slab_run.checked(lambda: run_diag.on_stagger(step_idx, record), root_only=True)
                else:
                    run_diag.on_stagger(step_idx, record)
                if previous_progress_fn is not None:
                    previous_progress_fn(step_idx, record)

            strategy.stagger_progress_fn = _progress
        results: list[StepResult] = []
        try:
            if checkpoint is not None and start:
                completed = checkpoint.load()
                strategy.first_step = start
            # From here on the files of an earlier run change.
            if checkpoint is not None:
                checkpoint.retire_others()
            build("the diagnostics files", run_diag.open)
            if start:
                self.output_manager.resume()
            if self._jfft_field_fft:
                assert self.jfft_subsolver is not None
                self.jfft_subsolver.enable_field_path()
            for result in strategy.execute():
                if slab_run is None:
                    run_diag.on_step(result)
                else:
                    slab_run.checked(lambda result=result: run_diag.on_step(result))
                results.append(result)
                completed.append(_step_record(result))
                if checkpoint is not None:
                    checkpoint.after_step(completed)
            cufft_fields = self._cufft_fields_fence()
        finally:
            try:
                run_diag.close()
            finally:
                try:
                    try:
                        if (self._field_fft or self._energy_field_fft) and self._bridge is not None:
                            self._bridge.sim_data.close_mechanical_field_fft()
                    finally:
                        if self._phase_field_fft and self._bridge is not None:
                            self._bridge.sim_data.close_phase_field_fft()
                finally:
                    try:
                        if self._jfft_field_fft and self.jfft_subsolver is not None:
                            self.jfft_subsolver.close_field_path()
                    finally:
                        if slab_run is not None:
                            slab_run.close()
                        elif self.fft_backend.backend_name == "cufft":
                            self.fft_backend.backend_obj.close()
            if follows_stagger:
                strategy.stagger_progress_fn = previous_progress_fn
        self._write_manifest(completed, cufft_fields=cufft_fields)
        finalize = getattr(self.output_manager, "finalize", None)
        if callable(finalize):
            finalize()
        return results

    def _macro_strain_at(self, t: float) -> np.ndarray:
        """Absolute macro strain ``eps_bar(t)`` from the YAML components."""
        eps = np.zeros((3, 3), dtype=np.float64)
        for entry in self.config.loading.components:
            value = self._evaluate_loading_value(entry, t)
            if entry.field not in _VOIGT_INDICES:
                continue
            i, j = _VOIGT_INDICES[entry.field]
            eps[i, j] += value
            if i != j:
                eps[j, i] += value
        return eps

    def _default_loading_fn(self, step_idx: int) -> np.ndarray:
        """Macro strain increment ``eps_bar(t_{k+1}) - eps_bar(t_k)`` for step ``k``.

        ``SimManager.step`` applies its argument as an increment; the step-0 baseline is ``eps_bar = 0``,
        so a constant component is applied in full on the first step.
        """
        dt = self.config.solver.time.dt
        eps_now = self._macro_strain_at((step_idx + 1) * dt)
        eps_prev = (
            np.zeros((3, 3), dtype=np.float64)
            if step_idx == 0
            else self._macro_strain_at(step_idx * dt)
        )
        return eps_now - eps_prev

    def _loading_path_arclength(self, n_steps: int) -> float:
        """Arc length ``L_path = sum_i |dE_i|_F`` of the default schedule; zero length is rejected."""
        total = 0.0
        for step_idx in range(int(n_steps)):
            inc = np.asarray(self._default_loading_fn(step_idx), dtype=np.float64)
            total += float(np.sqrt(np.sum(inc * inc)))
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError(
                "solver.damage.viscosity.time_scale='path_arclength' needs a load path "
                f"with positive arc length; the configured schedule integrates to {total!r}."
            )
        return total

    def _default_loading_fn_f_control(self, step_idx: int) -> np.ndarray:
        """Cumulative target ``barF`` at step ``step_idx`` from the F_ij components (identity default)."""
        dt = self.config.solver.time.dt
        t = (step_idx + 1) * dt
        barF = np.eye(3, dtype=np.float64)
        for entry in self.config.loading.components:
            value = self._evaluate_loading_value(entry, t)
            if entry.field not in _F_COMPONENT_INDICES:
                continue
            i, j = _F_COMPONENT_INDICES[entry.field]
            barF[i, j] = value
        return barF

    def _default_loading_fn_f_control_pure_shear(self, step_idx: int) -> np.ndarray:
        """GooseFFT case-2 volume-preserving pure shear ``barF = diag(1 + l, 1/(1 + l), 1)``.

        ``l = F_xx - 1`` from the YAML F_xx ramp; ``barF`` is cumulative (the strategy differences it).
        """
        component_barF = self._default_loading_fn_f_control(step_idx)
        lam = float(component_barF[0, 0]) - 1.0
        if lam <= -1.0:
            raise ValueError(
                "multiplicative_pure_shear requires F_xx > 0 (lambda > -1): the "
                f"volume-preserving partner barF[1,1] = 1/(1+lambda) is singular / "
                f"non-physical for lambda <= -1. Got F_xx={component_barF[0, 0]:.6g} "
                f"(lambda={lam:.6g}) at step {step_idx}."
            )
        barF = np.eye(3, dtype=np.float64)
        barF[0, 0] = 1.0 + lam
        barF[1, 1] = 1.0 / (1.0 + lam)
        barF[2, 2] = 1.0
        return barF

    @staticmethod
    def _evaluate_loading_value(entry: LoadingComponentEntry, t: float) -> float:
        if isinstance(entry.value, float):
            return entry.value
        if isinstance(entry.value, TimeVaryingValue):
            return _evaluate_time_varying(entry.value, t)
        return 0.0

    def _cufft_fields_fence(self):
        """Read the run's stream choice before teardown releases its projectors."""
        if self.slab_run is not None:
            return self.slab_run.fft.fence
        sd = self._bridge.sim_data if self._bridge is not None else None
        green = getattr(self.jfft_subsolver, "green", None)
        for owner, name in (
            (sd, "_field_projector"),
            (sd, "_phase_projector"),
            (sd, "_standard_phase_projector"),
            (green, "_field_fft_projector"),
        ):
            projector = getattr(owner, name, None)
            if projector is not None:
                return {"fence_mode": projector.fence_mode, "fence_reason": projector.fence_reason}
        return None

    def _write_manifest(self, steps: list[dict[str, Any]], *, cufft_fields=None) -> None:
        manifest = {
            "config_name": self.config.name,
            "n_steps": len(steps),
            "fft_backend": self.fft_backend.backend_name,
            "fft_backend_selection": self._fft_selection,
            "fft_backend_reason": self._fft_reason,
            "mechanical_backend": self._resolved_fft.mechanical_backend,
            "phase_backend": self._resolved_fft.phase_backend,
            "grid_dims": list(self.grid.dims),
            "damage_model": self.config.physics.damage.model,
            "steps": steps,
        }
        if cufft_fields is not None:
            manifest["cufft_fields"] = cufft_fields
        manifest.update(_modal_amor_manifest_labels(self.config.materials))
        manifest["experimental_options"] = list(experimental_options_in_use(self.config))
        if self.config.allow_pfczm_nonconvex_onset:
            manifest["allow_pfczm_nonconvex_onset"] = True
        damage = self.config.physics.damage
        if damage.a1_latch != "live":
            # A material-response choice: runs with different latches are not comparable.
            manifest["a1_latch"] = {
                "mode": damage.a1_latch,
                "material_change": True,
                "note": "smeared-cohesive a1 latched monotone; a different constitutive response",
            }
        if self.damage_frozen:
            manifest["damage_frozen"] = True
        corrections = getattr(self, "coupled_corrections", None)
        if corrections is not None:
            manifest["coupled_corrections"] = corrections.summary()
        energy_route = getattr(self, "variational_energy", None)
        if energy_route is not None:
            manifest["variational_energy"] = energy_route.summary()
        bulk_route = getattr(self, "composite_bulk_pf", None)
        if bulk_route is not None:
            manifest["composite_bulk_pf"] = bulk_route.summary()
        fp_map = None if self._bridge is None else self._bridge.mechanical_fixed_point
        if fp_map is not None:
            manifest["mechanical_fixed_point"] = {**fp_map.inventory(), "work": dict(fp_map.work)}
        path = self.output_manager.directory / "manifest.json"
        if self.slab_run is None:
            path.write_text(json.dumps(manifest, indent=2))
            return
        manifest["parallel"] = self.slab_run.manifest()
        self.slab_run.checked(
            lambda: path.write_text(json.dumps(manifest, indent=2)), root_only=True
        )


def _step_record(result: StepResult) -> dict[str, Any]:
    """The line of ``manifest.json`` for one accepted step."""
    return {
        "step": int(result.step),
        "time": float(result.time),
        "mech_converged": bool(result.diagnostics.get("mech", {}).get("converged", False)),
    }


def _enable_anisotropic_ell(bridge: SimDataBridge, config: SimConfig) -> None:
    """Switch on per-axis phase-field lengths when the materials set ``ell_axes``.

    The schema guarantees every phase-field material gives the same ratio ``ell_axes / ell``,
    so the first one defines the grid-wide setting.
    """
    for material in config.materials:
        params = material.PF_model.params if material.PF_model is not None else None
        axes = getattr(params, "ell_axes", None)
        if axes is not None:
            bridge.sim_data.enable_anisotropic_pf_ell(
                ell_axes=tuple(float(a) for a in axes), ell_ref=float(params.ell)
            )
            return


def _build_phase_preconditioner(phi_solver: Any, bridge: SimDataBridge | None, layout: Any):
    """Preconditioner for the unconstrained ``cg`` phase solve, or ``None``.

    ``diagonal`` is the exact Jacobi diagonal of the phase operator; ``history_spectral`` the
    frozen spectral inverse of the AT2 history operator. Bounded solvers ignore the key.
    """
    choice = phi_solver.preconditioner
    if phi_solver.type != "cg" or choice == "none":
        return None
    if bridge is None:
        if choice == "diagonal":
            # Override-callable runs own their operator; there is no SimData to probe.
            return None
        raise ValueError(
            "phi_solver.preconditioner='history_spectral' needs the production "
            "SimDataBridge (it reads the SimData FFT scratch and coefficients)."
        )
    if choice == "history_spectral":
        from tifft.Sim_managers.wiring.history_preconditioner import (
            HistorySpectralPreconditioner,
        )

        return HistorySpectralPreconditioner(bridge.sim_data, bridge.damage_full)
    from tifft.Sim_managers.wiring.phase_diagonal import PhaseFieldJacobi

    return PhaseFieldJacobi(bridge.sim_data, bridge.damage_full, bridge.pf_assembly_tag(), layout)


def _refreeze_on_build(builder: PFFOperatorBuilder, preconditioner: Any) -> PFFOperatorBuilder:
    """Re-assemble the phase preconditioner on every operator build (coefficients change)."""

    def build(stress: Any, strain: Any, phi: Any):
        apply_A = builder(stress, strain, phi)
        preconditioner.prepare(apply_A)
        return apply_A

    return build


def _modal_amor_manifest_labels(materials) -> dict[str, Any]:
    """Manifest labels marking a modal-Amor (non-Miehe) run and any ``allow_split_mismatch``; ``{}`` otherwise."""
    modal_ids: list[int] = []
    mismatched: list[int] = []
    for material in materials or ():
        pf = getattr(material, "PF_model", None)
        if pf is None:
            continue
        if "modal_amor" not in (pf.pf_type, pf.mechanical_degradation):
            continue
        modal_ids.append(int(material.id))
        if getattr(pf, "allow_split_mismatch", False) and (pf.pf_type != pf.mechanical_degradation):
            mismatched.append(int(material.id))
    if not modal_ids:
        return {}
    return {
        "reference_equivalent": False,
        "mechanical_split": {
            "model": "modal_amor",
            "experimental": True,
            "material_ids": sorted(modal_ids),
            "allow_split_mismatch": sorted(mismatched),
        },
    }


def _evaluate_time_varying(value: TimeVaryingValue, t: float) -> float:
    """Evaluate a ``TimeVaryingValue`` at ``t`` (every type; see ``TimeVaryingValue``)."""
    return value.evaluate(t)


__all__ = [
    "UnifiedSimManager",
    "_has_override_callables",
    "composite_runtime_materials_for",
    "is_composite_boxel_deck",
]
