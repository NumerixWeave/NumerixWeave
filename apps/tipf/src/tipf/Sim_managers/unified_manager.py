"""UnifiedSimManager: the YAML-driven entry point, ``UnifiedSimManager(config).run()``.

``__init__`` builds the grid, compiled boundary plan, registry-resolved model, output
manager and the ``solver.kind`` strategy, then checks the precision invariant; ``run``
steps ``cfg.time.n_steps`` times, finalizes output and writes the handoff archives.
Models still take the legacy flat ``Case_*.yaml`` dict built by ``_build_legacy_dict``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import taichi as ti

from nw_capabilities.experimental import experimental_options_in_use, warn_experimental_options
from tipf.backend import check_metal_scope
from tipf.bcs.runtime import BoundaryPlan
from tipf.grid import grid_2D, grid_3D
from tipf.Sim_managers.config.schema import resolve_initial_condition, resolve_temperature
from tipf.Sim_managers.handoff import HandoffState, dump_all_handoffs
from tipf.Sim_managers.output_manager import TipfOutputManager, build_output_manager
from tipf.Sim_managers.precision import assert_precision_invariant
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


class UnifiedSimManager:
    """User-facing entry point for the tipf phase-field workflow.

    Public surface is ``__init__`` and :meth:`run`. ``mechanical_driving_force`` is required
    exactly when ``physics.mechanical_coupling.enabled`` is true; its ``delta_f`` fields must
    match the grid shape and working dtype. Never opens a ``ti.GUI``.
    """

    _QN_PREFIX: str = "tipf.Sim_managers.unified_manager.UnifiedSimManager"

    @snode_tree_budget("tipf UnifiedSimManager")
    def __init__(
        self,
        config: SimConfig,
        mechanical_driving_force: MechanicalDrivingForce | None = None,
    ) -> None:
        # Before any allocation: Metal takes f32 and explicit_fd/imex_fd only.
        check_metal_scope(
            config.optimization.ti_type, str(getattr(getattr(config, "solver", None), "kind", ""))
        )
        self.cfg: SimConfig = config
        self._ti_type: ti.DataType = ti.f64 if config.optimization.ti_type == "f64" else ti.f32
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

        if config.grid.dims == 3:
            self._grid: Any = grid_3D(legacy_dict)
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

        self._viz_output_manager: TipfOutputManager = build_output_manager(
            cfg=config.output,
            sim_name=config.name,
            model=self._legacy_model,
        )

        self._handoff_output_manager: Any = None

        from tipf.Sim_managers.factories import StrategyFactory

        self._strategy: Any = StrategyFactory.create(
            config,
            self._legacy_model,
            output_managers=(self._viz_output_manager, self._handoff_output_manager),
            dtype=self._ti_type,
        )

        self._allocated_fields: dict[str, ti.Field] = self._collect_allocated_fields()
        assert_precision_invariant(self.cfg, self._allocated_fields)

    @snode_tree_budget("tipf UnifiedSimManager", phase="run")
    def run(self) -> None:
        """Step ``cfg.time.n_steps`` times, finalize the viz output and write the handoff archives.

        Handoff ``t``/``dt`` come from the final ``StepResult`` (the model may CFL-clamp ``dt``
        below ``cfg.time.dt``), rescaled to ``cfg.time.dt`` units; ``configured_dt`` records
        the request.
        """
        self._record_experimental_options()
        last_result: Any = None
        for step in range(self.cfg.time.n_steps):
            last_result = self._strategy.step(step)

        finalize = getattr(self._viz_output_manager, "finalize", None)
        if callable(finalize):
            finalize()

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

    def _record_experimental_options(self) -> None:
        """Warn once and write ``run_metadata.json`` when the config uses experimental options.

        Runs without experimental options write no metadata file.
        """
        labels = warn_experimental_options(experimental_options_in_use(self.cfg), app="tipf")
        if not labels:
            return
        self._output_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "app": "tipf",
            "config_name": self.cfg.name,
            "experimental_options": list(labels),
        }
        (self._output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))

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
