"""``UnifiedSimManager``: the single tifem simulation entry point.

``UnifiedSimManager("sim.yaml").run()`` or ``UnifiedSimManager(config=SimConfig(...))``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import taichi as ti

from nw_capabilities.experimental import experimental_options_in_use, warn_experimental_options
from tifem.Sim_managers.config.loader import ConfigLoader
from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.component_factory import (
    ComponentFactory,
    ComponentSet,
)
from tifem.Sim_managers.Sim_manager_base import SimManagerBase
from tifem.Sim_managers.strategies import (
    SolveStrategyBase,
    SolveStrategyOrchestrator,
)
from tifem.utils.backend_guard import ensure_supported_backend
from tisolvers.utils.snode_trees import snode_tree_budget

logger = logging.getLogger(__name__)


@ti.data_oriented
def _refuse_unwired_decomposition(config: SimConfig) -> None:
    """Refuse a ``parallel.decomposition`` the manager does not act on, before any allocation.

    The ``parallel`` block validates (``centroid_slab`` with ``allow_experimental: true``) and
    the host-side ``tifem.parallel`` modules exist, but no tifem manager or launcher sets up a
    distributed run from it yet. Without this check such a config would run serially on every
    rank, each over the whole mesh.
    """
    parallel = getattr(config, "parallel", None)
    decomposition = getattr(parallel, "decomposition", "none")
    if decomposition != "none":
        raise NotImplementedError(
            f"parallel.decomposition={decomposition!r} is not wired in tifem yet: the config "
            "validates, but UnifiedSimManager does not set up a distributed run from it, so the "
            "run would be serial. Remove the parallel block (or set decomposition: none) to run "
            "serially. Distributed runs are wired in tipf (parallel.decomposition: x_slab, "
            "python -m tipf.parallel)."
        )


class UnifiedSimManager(SimManagerBase):
    """Build a simulation from a ``SimConfig``: allocate fields, assemble components, pick the strategy."""

    @snode_tree_budget("tifem UnifiedSimManager")
    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        config: SimConfig | None = None,
    ) -> None:
        """Pass either ``config_path`` (YAML) or ``config`` (a built ``SimConfig``), not both.

        Raises:
            UnsupportedBackendError: Taichi was initialised on Metal (not supported).
            NotImplementedError: ``parallel.decomposition`` is not ``none``; the option
                validates but is not wired in tifem yet.
            SNodeTreeLimitError: the Taichi program has no room for this manager's
                SNode trees (managers built earlier in the process still hold theirs).
        """
        # Before any allocation: on Metal the first f64 upload aborts the process.
        ensure_supported_backend()
        if config_path is not None and config is not None:
            raise ValueError("Provide either config_path or config, not both")

        if config_path is not None:
            self.config = ConfigLoader.load(config_path)
            logger.info("Config loaded from %s", config_path)
        elif config is not None:
            self.config = config
            logger.info("Config provided programmatically")
        else:
            raise ValueError("Must provide either config_path or config")
        _refuse_unwired_decomposition(self.config)

        ti_type_str = self.config.optimization.ti_type
        ti_type = ti.f32 if ti_type_str == "f32" else ti.f64

        from tifem.Sim_managers.factories.mesh_factory import MeshFactory

        mesh = MeshFactory.create(self.config)
        nelm = mesh.NELM
        nnodes = mesh.Nnodes

        from tifem.Sim_managers.factories.element_factory import (
            ElementFactory,
        )

        elements_by_type = None
        if self.config.mesh.element_type == "mesh":
            elements_by_type = ElementFactory.create_for_mesh(
                self.config.mesh, self.config.physics, mesh, ti_type
            )
            self.elements_by_type = elements_by_type
            ngp, nverts = 0, 0
        else:
            self.element = ElementFactory.create(self.config.mesh, self.config.physics, ti_type)
            ngp = getattr(self.element, "nGP", 8)
            nverts = self.nverts = getattr(self.element, "nverts", 8)

        # DomainManager must exist before FieldAllocator, which consumes it.
        try:
            from tifem.Sim_managers.allocation.mat_phys_id_builder import (
                build as build_mat_phys_ids,
            )

            mat_id, phys_id = build_mat_phys_ids(self.config, mesh)
            mesh.build_domain_manager(
                mat_id,
                phys_id,
                enable_permutation=self.config.optimization.enable_permutation,
                enable_morton_sort=self.config.optimization.enable_morton_sort,
            )
            self.domain_manager = mesh.domain_manager
        except Exception as exc:
            raise RuntimeError(f"DomainManager build failed: {exc}") from exc

        from tifem.Sim_managers.config.material_traits import validate_domain_material_routes

        validate_domain_material_routes(self.config, self.domain_manager.domains)
        from tifem.Sim_managers.allocation.pfczm_resolution import warn_pfczm_resolution

        warn_pfczm_resolution(self.config, mesh, mat_id)
        if (
            elements_by_type is not None
            and self.config.materials[0].type == "PowerLawModel"
            and len(np.unique(mat_id)) != len(self.config.materials)
        ):
            raise ValueError(
                "Each mesh-selected PowerLawModel card must own at least one bulk element"
            )

        # fields must be allocated in __init__ for @ti.data_oriented
        from tifem.Sim_managers.allocation.field_allocator import (
            FieldAllocator,
            resolve_manager_allocation_mode,
        )

        self.fields = FieldAllocator.allocate(
            config=self.config,
            nelm=nelm,
            nnodes=nnodes,
            ngp=ngp,
            nverts=nverts,
            dim=3,
            ti_type=ti_type,
            domain_mgr=mesh.domain_manager,
            mode=resolve_manager_allocation_mode(self.config, mesh.domain_manager),
            elements_by_type=elements_by_type,
        )

        if elements_by_type is None:
            self.ICON = self.fields.ICON
        self.position = self.fields.position
        self.NELM = nelm
        self.Nnodes = nnodes
        self.dim = self.config.mesh.dim
        self.default_fp = ti_type

        # debug.assemble_full_K disables the lower-triangle mirror in get_E_tangent (symmetry diagnostics).
        debug_cfg = getattr(self.config, "debug", None)
        self.debug = SimpleNamespace(
            assemble_full_K=False,
            print_solver_diagnostics=bool(getattr(debug_cfg, "print_solver_diagnostics", False)),
            solver_iteration_csv=getattr(debug_cfg, "solver_iteration_csv", None),
            step_diagnostics_csv=getattr(debug_cfg, "step_diagnostics_csv", None),
        )

        # without mesh geometry every kernel sees zero Jacobians -> NaN tangent.
        if elements_by_type is None:
            self._populate_mesh_fields(mesh)
        else:
            self._populate_element_blocks(mesh)

        self.components: ComponentSet = ComponentFactory.build(
            config=self.config,
            sim=self,
            mesh=mesh,
            fields=self.fields,
        )

        self._initialize_temperature_by_material()
        self._initialize_held_temperature()

        self.strategy: SolveStrategyBase = SolveStrategyOrchestrator.create(
            config=self.config,
            components=self.components,
        )

        logger.info(
            "UnifiedSimManager initialized: strategy=%s, nelm=%d, nnodes=%d, ti_type=%s",
            type(self.strategy).__name__,
            nelm,
            nnodes,
            ti_type_str,
        )

    def _populate_element_blocks(self, mesh: Any) -> None:
        from tifem.Sim_managers.allocation.field_registry import get_old_state_pairs
        from tifem.Sim_managers.config.material_traits import initial_thermal_temperature
        from tifem.Sim_managers.config.predicates import (
            has_plasticity,
            uses_rate_form_eigenstrain_rotation,
        )
        from tifem.Sim_managers.factories.element_factory import MESH_ELEMENT_TYPES
        from tifem.Sim_managers.mixed_element import ElementBlock

        plastic = has_plasticity(self.config)
        pairs = get_old_state_pairs(
            self.config.physics,
            has_plasticity=plastic,
            eigenstrain_rotation=uses_rate_form_eigenstrain_rotation(self.config),
        )
        state_names = tuple(name for pair in pairs for name in pair)
        if plastic:
            self.dt = 1.0
            temperature = initial_thermal_temperature(
                self.config.materials[0], self.config.physics.thermal
            )

        self.position.from_numpy(mesh.XYZnp.astype(np.float64))
        self.element_blocks = {}
        for etype, element in self.elements_by_type.items():
            connectivity = self.domain_manager.conn_per_type[etype]
            mesh_type = mesh._etype_name(etype)
            name = MESH_ELEMENT_TYPES[mesh_type]
            offset = mesh.El_dict[mesh_type]["global_offset"]
            original_ids = np.arange(offset, offset + len(connectivity), dtype=np.int32)
            original_ids.setflags(write=False)
            block = ElementBlock(
                self, name, element, self.fields.element_fields[etype], original_ids, state_names
            )
            if plastic:
                block.dt_field = self.dt_field
                block.El_Temp.fill(temperature)
                block.El_Temp0.fill(temperature)
            block.ICON.from_numpy(connectivity)
            block.Fill_Vol0()
            self.element_blocks[etype] = block

    def _populate_mesh_fields(self, mesh: Any) -> None:
        """Write mesh connectivity and coordinates into ``ICON`` / ``position`` and fill ``Vol0``."""
        self.position.from_numpy(mesh.XYZnp.astype(np.float64))

        # mixed element types with different nverts raise rather than truncate. Only the bulk
        # types (el_type_names) own global element ids; a cohesive block sits in El_dict with
        # global_offset=None and its own connectivity.
        icon_np = np.zeros((self.NELM, self.nverts), dtype=np.int32)
        for et_name in mesh.el_type_names:
            entry = mesh.El_dict[et_name]
            conn = entry["connectivity"]
            offset = entry["global_offset"]
            n_elems = entry["num_els"]
            if conn.shape[1] != self.nverts:
                raise NotImplementedError(
                    f"UnifiedSimManager does not yet handle mixed element types: "
                    f"{et_name} has nverts={conn.shape[1]} but the sim is "
                    f"configured for nverts={self.nverts}."
                )
            icon_np[offset : offset + n_elems, :] = conn.astype(np.int32)
        self.ICON.from_numpy(icon_np)

        self.Fill_Vol0()

        self._initialize_primary_fields_from_config()

    def _initialize_primary_fields_from_config(self) -> None:
        """Seed primary fields from config: ``Temperature``/``Temperature0``, the Gauss-point
        ``El_Temp``/``El_Temp0`` and GTN ``VolFrc``/``VolFrc0``."""
        from tifem.Sim_managers.config.predicates import ROOM_TEMPERATURE_K

        thermal_cfg = getattr(self.config.physics, "thermal", None)
        # The initial temperature, also with the thermal PDE off: the return maps' thermal
        # softening reads El_Temp in K, and an unseeded 0 K drops it (JohnsonCook, PowerLaw) or
        # inflates the Voce flow stress by exp(alpha T_ref). see lessons L20261108-5em8, L20261108-q7p9
        t_init = float(getattr(thermal_cfg, "initial_temperature", ROOM_TEMPERATURE_K))
        for name in ("El_Temp", "El_Temp0"):
            if hasattr(self, name):
                getattr(self, name).fill(t_init)
        if thermal_cfg is not None and thermal_cfg.enabled and hasattr(self, "Temperature"):
            t0 = t_init
            self.Temperature.fill(t0)
            support = self.fields.thermal_support
            if support is not None:
                self.T_GP.fill(support.retained.initial_kelvin)
            if hasattr(self, "Temperature0"):
                self.Temperature0.fill(t0)
            if hasattr(self, "dTemperature"):
                self.dTemperature.fill(0.0)
            if hasattr(self, "Residual_T"):
                self.Residual_T.fill(0.0)

        if hasattr(self, "VolFrc"):
            from tifem.Sim_managers.allocation.material_initialization import initial_porosity

            values = initial_porosity(self.config.materials, self.domain_manager.mat_id_orig)
            from tifem.Sim_managers.allocation.scope_support import ScopeSupport

            gp_view = getattr(getattr(self, "fields", None), "gp_view", None)
            porosity_rows = gp_view("VolFrc") if callable(gp_view) else None
            if isinstance(porosity_rows, ScopeSupport):
                # The porosity is stored on the GTN elements only, one row per owner.
                values = values[porosity_rows.row_original_ids]
            for name in ("VolFrc", "VolFrc0"):
                field = getattr(self, name, None)
                if field is None:
                    continue
                if field.shape[0] != len(values):
                    raise ValueError(
                        "Porosity initialization requires an original-order field view"
                    )
                shape = (len(values),) + (1,) * (len(field.shape) - 1)
                data = np.broadcast_to(values.reshape(shape), field.shape)
                dtype = np.float32 if self.default_fp == ti.f32 else np.float64
                field.from_numpy(np.array(data, dtype=dtype, copy=True))

        damage_cfg = getattr(self.config.physics, "damage", None)
        if (
            damage_cfg is not None
            and damage_cfg.enabled
            and getattr(damage_cfg, "initial_damage", None) is not None
        ):
            from tifem.Sim_managers.initial_damage import apply_initial_damage

            apply_initial_damage(damage_cfg.initial_damage, self)

    def _initialize_temperature_by_material(self) -> None:
        """Project authored material temperatures after binding the thermal operator."""
        if not any(
            card.Thermal is not None and card.Thermal.initial_temperature is not None
            for card in self.config.materials
        ):
            return

        from tifem.Sim_managers.config.material_traits import initial_thermal_temperature

        temperature = np.array(
            [
                initial_thermal_temperature(card, self.config.physics.thermal)
                for card in self.config.materials
            ],
            dtype=np.float64,
        )
        operator = self.components.fe_operators["thermal"]
        operator.integrator.initialize_temperature_by_material(temperature)

    def _initialize_held_temperature(self) -> None:
        """Impose the fixed boundary before archiving the initial state. See lesson L20261112-m3gw."""
        operator = self.components.fe_operators.get("thermal")
        if getattr(operator, "held_temperature_values", None) is None:
            return
        fixed = operator.bc_context.get_constraints("temperature")
        operator.integrator.bind_held_temperature_mask(fixed.mask)
        fixed.apply_state(self.Temperature, self)
        self.Temperature0.copy_from(self.Temperature)
        operator.integrator.interpolate_T_to_GP()

    def __getattr__(self, name: str) -> Any:
        """Proxy missing attributes to ``self.fields`` (integrators read ``Sim.Phi``, ``Sim.Stress`` ...)."""
        fields = self.__dict__.get("fields")
        if fields is not None and fields.has_field(name):
            return fields.get(name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    @snode_tree_budget("tifem UnifiedSimManager", phase="run")
    def run(self) -> None:
        """Run the strategy; ``strategy.execute()`` performs its own ``initialize()`` first."""
        self._record_experimental_options()
        logger.info("Starting simulation: %s", self.config.name)
        self.strategy.execute()
        logger.info("Simulation complete: %s", self.config.name)

    def _record_experimental_options(self) -> None:
        """Warn once and write ``run_metadata.json`` when the config uses experimental options.

        ``allow_pfczm_nonconvex_onset: true`` is recorded in the same file. Runs with neither
        write no metadata file.
        """
        labels = warn_experimental_options(experimental_options_in_use(self.config), app="tifem")
        pfczm_override = self.config.allow_pfczm_nonconvex_onset
        if not labels and not pfczm_override:
            return
        directory = Path(self.config.output.directory)
        directory.mkdir(parents=True, exist_ok=True)
        metadata = {
            "app": "tifem",
            "config_name": self.config.name,
            "experimental_options": list(labels),
        }
        if pfczm_override:
            metadata["allow_pfczm_nonconvex_onset"] = True
        (directory / "run_metadata.json").write_text(json.dumps(metadata, indent=2))

    def solve_static(self, *, warm_start: bool = False, t: float | None = None) -> Any:
        """Re-solve static equilibrium with the current material state (no rebuild, no re-JIT).

        One Newton-Krylov solve; does not advance time, archive state, stagger or write output.
        ``warm_start=False`` starts from ``u = 0``, ``True`` from the current ``Displacement``;
        ``t`` re-evaluates time-dependent BCs first. Returns the ``SubSolveResult``.
        Raises ``NotImplementedError`` unless ``analysis_type: quasi_static``.
        """
        solve = getattr(self.strategy, "solve_static", None)
        if not callable(solve):
            raise NotImplementedError(
                f"{type(self.strategy).__name__} provides no static re-solve; "
                "solve_static needs physics.mechanics.analysis_type='quasi_static'."
            )
        return solve(warm_start=warm_start, t=t)

    @classmethod
    def from_legacy(
        cls,
        manager_name: str,
        **kwargs: Any,
    ) -> UnifiedSimManager:
        """Build a manager from a legacy manager's constructor kwargs (see ``config_from_legacy``)."""
        from tifem.Sim_managers.config.migration import config_from_legacy

        config = config_from_legacy(manager_name, **kwargs)
        return cls(config=config)
