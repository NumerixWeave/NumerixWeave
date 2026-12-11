"""Base class and shared services for the solve strategies.

``SolveStrategyBase.execute`` runs the time loop around a subclass ``_step``;
``OutputManager`` writes npz or fast-dump (VTU) output, ``check_fields_finite``
stops on NaN/Inf, ``swap_state_fields`` archives old-state fields.
"""

from __future__ import annotations

import csv
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.Sim_managers.strategies._inner_solve_report import describe_newton, newton_summary
from tifem.Sim_managers.strategies._material_trial import (
    first_failed_flag,
    grouped_failure_flags,
    raises_on_failed_trial,
    reset_failure_flags,
)
from tifem.Sim_managers.strategies.state_registry import StateRegistry
from tisolvers.utils.partials import InvalidResidual

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import OutputConfig, SimConfig
    from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

logger = logging.getLogger(__name__)


# meshio element name -> VTK cell type code
_VTK_CODE_BY_ELEMENT: dict[str, int] = {
    "hexahedron": 12,  # VTK_HEXAHEDRON
    "hexahedron20": 25,  # VTK_QUADRATIC_HEXAHEDRON
    "tetrahedron": 10,  # VTK_TETRA
    "tetrahedron10": 24,  # VTK_QUADRATIC_TETRA
}


def _vtk_cell_types_from_mesh(mesh: Any) -> np.ndarray | None:
    """Return per-element VTK cell types from ``mesh.El_dict`` (``None`` without it).

    Raises:
        ValueError: an element type has no VTK code.
    """
    el_dict = getattr(mesh, "El_dict", None)
    if not el_dict:
        return None
    # Bulk types only: a cohesive block is in El_dict with global_offset=None and no global ids.
    bulk_names = getattr(mesh, "el_type_names", None)
    if bulk_names is None:
        bulk_names = [n for n, e in el_dict.items() if e.get("global_offset") is not None]
    nelm = sum(int(el_dict[n]["num_els"]) for n in bulk_names)
    codes = np.zeros(nelm, dtype=np.uint8)
    for et_name in bulk_names:
        entry = el_dict[et_name]
        code = _VTK_CODE_BY_ELEMENT.get(et_name)
        if code is None:
            raise ValueError(
                f"Cannot map element type '{et_name}' to a VTK cell-type code; "
                f"extend _VTK_CODE_BY_ELEMENT in strategies/base.py."
            )
        offset = int(entry["global_offset"])
        n = int(entry["num_els"])
        codes[offset : offset + n] = code
    return codes


@dataclass
class _DumpMeshView:
    """Expose ``X0``/``ICON``/``vtk_cell_types``/``nGP`` from the sim and mesh for VTU output."""

    sim: Any
    mesh: Any
    append_output: bool = False

    @property
    def X0(self) -> Any:
        return self.sim.position

    @property
    def ICON(self) -> Any:
        return self.sim.ICON

    @property
    def vtk_cell_types(self) -> np.ndarray | None:
        return _vtk_cell_types_from_mesh(self.mesh)

    @property
    def nGP(self) -> int | None:
        element = getattr(self.sim, "element", None)
        if element is None:
            return None
        n_gp = getattr(element, "nGP", None)
        return int(n_gp) if n_gp is not None else None


@dataclass
class StepResult:
    """Outcome of one time/load step, reported to the main loop.

    ``solver_failed`` marks a mechanical Newton solve that did not converge: on a strategy with
    ``_supports_cutback`` the step is rolled back and retried with a smaller dt
    (``solver.time.cutback``). ``converged`` alone also covers softer outcomes (an exhausted PF
    stagger under ``on_stagger_failure: accept_best``) that keep the step. ``metadata['newton']``
    (``_inner_solve_report.newton_summary``) carries the Newton status, reason, iterations,
    residual and tolerance that the cut-back warning and ``CutbackBudgetExhausted`` quote.
    """

    step: int
    time: float
    dt: float
    converged: bool = True
    iterations: int = 0
    residual_norm: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    solver_failed: bool = False


#: Old-state pairs aside, the fields a step reads as its starting state (the Newmark predictor
#: reads the live kinematics, the thermal step the live temperature, the PF solve warm-starts
#: from the live phase field). A cut-back retry restores them, with every archive pair, to the
#: last accepted state.
_CUTBACK_LIVE_STATE_FIELDS: tuple[str, ...] = (
    "Displacement",
    "Velocity",
    "Acceleration",
    "Temperature",
    "El_Temp",
    "Phi",
    "Phi_shear",
    "History",
    "History_shear",
)

#: A cut step whose remainder to the nominal step end is within this fraction of the cut dt
#: takes the remainder too and ends on the nominal end time itself.
_CUTBACK_LANDING_RTOL: float = 1.0e-9

# Wall-clock cadence [s] of the run loop's INFO progress line (step, t, dt, wall). It reads only
# host scalars, so it never synchronises the device; the first step (JIT included) always logs.
_PROGRESS_INTERVAL_S: float = 60.0
_wall_clock = time.monotonic


def mechanical_failure_text(result: StepResult) -> str:
    """Why the mechanical solve of ``result`` failed, with the Newton status when known.

    Reads ``metadata['newton']``, else the mechanical sub-solver metadata of a transient
    coupled step (``metadata['solver_diagnostics']['mechanical']``).
    """
    metadata = result.metadata or {}
    summary = metadata.get("newton")
    if summary is None:
        mech = (metadata.get("solver_diagnostics") or {}).get("mechanical")
        if isinstance(mech, Mapping) and mech.get("status") is not None:
            summary = newton_summary(
                status=mech.get("status"),
                reason=mech.get("reason"),
                iterations=result.iterations,
                residual_norm=result.residual_norm,
                tol=mech.get("tol"),
            )
    detail = describe_newton(summary)
    return "the mechanical solve did not converge" + (f" ({detail})" if detail else "")


#: Newton statuses that end a solve as converged: the tolerance met, or (``NewtonKrylov`` given
#: the residual round-off scale) a residual at its round-off floor that no iteration can lower.
CONVERGED_NEWTON_STATUSES = frozenset({"converged", "converged_at_floor"})


def newton_converged(status: Any) -> bool:
    """Whether a Newton status counts as converged (see ``CONVERGED_NEWTON_STATUSES``)."""
    return status in CONVERGED_NEWTON_STATUSES


def newton_failed(converged: bool, status: Any) -> bool:
    """Whether an unconverged Newton solve is a failure a smaller step can cure.

    ``'stagnated'`` (``NewtonKrylov``: the step fell below the resolution of the unknowns, the
    residual sits at its round-off floor above the tolerance) is not: the step is kept, as an
    unconverged step always was.
    """
    return not converged and status != "stagnated"


class CutbackBudgetExhausted(RuntimeError):
    """An unconverged step that still fails at the smallest dt the cut-back policy allows."""


class ExplicitDtCollapse(RuntimeError):
    """An explicit stability bound fell below ``solver.time.min_dt_ratio`` of the initial dt."""


def _clone_device_field(src: Any) -> Any:
    """A new Taichi field with ``src``'s dtype, shape and (vector/matrix) element layout."""
    import taichi as ti
    from taichi.lang.matrix import MatrixField

    shape = tuple(src.shape)
    if isinstance(src, MatrixField):
        if getattr(src, "ndim", 2) == 1:
            return ti.Vector.field(src.n, dtype=src.dtype, shape=shape)
        return ti.Matrix.field(src.n, src.m, dtype=src.dtype, shape=shape)
    return ti.field(dtype=src.dtype, shape=shape)


class _StateSnapshot:
    """Device copies of named sim fields, taken at an accepted state and restored bitwise.

    Taichi fields are copied on the device (``copy_from``); anything else (numpy-backed test
    doubles) through ``to_numpy`` / ``from_numpy``. The copies are allocated on the first take
    and reused.
    """

    def __init__(
        self,
        sim: Any,
        names: list[str],
        *,
        extra_fields: Mapping[str, Any] | None = None,
        device_only: bool = False,
        host_state: Sequence[Any] = (),
    ) -> None:
        self._registry = StateRegistry(sim, names, required=False, extra_fields=extra_fields)
        if device_only:
            for name, src in self._registry.fields.items():
                if not is_device_field(src):
                    raise ValueError(f"Trial state field {name!r} must be device-resident")
        self._copies: dict[str, Any] = {}
        # Objects whose host-side state is saved and restored with the fields; each provides
        # snapshot_state() and restore_state(state).
        self._host_owners = tuple(host_state)
        self._host_copies: list[Any] = []

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._registry.fields)

    @property
    def payload_bytes(self) -> dict[str, int]:
        """Logical size of each field's copy, in bytes. A copy has its field's own shape."""
        from tifem.Sim_managers.allocation.field_allocator import field_payload_bytes

        return {name: field_payload_bytes(src) for name, src in self._registry.fields.items()}

    def take(self) -> None:
        # Place the clones before the first copy materializes them. See lesson L20261111-b6tj.
        for name, src in self._registry.fields.items():
            if name not in self._copies and is_device_field(src):
                self._copies[name] = _clone_device_field(src)
        for name, src in self._registry.fields.items():
            if is_device_field(src):
                self._copies[name].copy_from(src)
            else:
                self._copies[name] = np.array(src.to_numpy(), copy=True)
        self._host_copies = [owner.snapshot_state() for owner in self._host_owners]

    def restore(self) -> None:
        for name, dst in self._registry.fields.items():
            copy = self._copies[name]
            if isinstance(copy, np.ndarray):
                dst.from_numpy(copy)
            else:
                dst.copy_from(copy)
        for owner, state in zip(self._host_owners, self._host_copies, strict=True):
            owner.restore_state(state)


class OutputManager:
    """Write output fields at the configured step or time cadence.

    ``format="vtu"`` with a mesh streams binary dumps through ``FastDumpManager``
    (assembled into ``.vtu`` after the run); otherwise fields go to ``.npy`` files.
    """

    def __init__(self, config: OutputConfig) -> None:
        self._directory = Path(config.directory)
        self._frequency = config.frequency
        self._mode = getattr(config, "mode", "step_count")
        self._time_interval = getattr(config, "time_interval", None)
        self._output_fields = set(config.fields)
        self._format = config.format
        self._directory.mkdir(parents=True, exist_ok=True)
        self._next_output_time = (
            float(self._time_interval)
            if self._mode == "time_interval" and self._time_interval is not None
            else None
        )

        self._dump_mgr: Any = None
        self._mesh_written = False

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def frequency(self) -> int:
        return self._frequency

    @property
    def output_fields(self) -> frozenset[str]:
        """Names of the fields written (``output.fields`` plus ``include_field`` additions)."""
        return frozenset(self._output_fields)

    def include_field(self, name: str) -> None:
        """Add ``name`` to the written fields (a strategy's always-on output, e.g. ``eroded``)."""
        self._output_fields.add(name)

    @staticmethod
    def _time_eps(interval: float) -> float:
        """Round-off slack for time-cadence checks, ``1e-9 * interval``.

        See lesson L029.
        """
        return 1.0e-9 * float(interval) if interval > 0.0 else 0.0

    def should_write(self, step: int, time: float | None = None) -> bool:
        """Check if output should be written at this step/time."""
        if self._mode == "time_interval":
            if self._next_output_time is None or time is None or self._time_interval is None:
                return False
            return time + self._time_eps(self._time_interval) >= self._next_output_time
        return step % self._frequency == 0

    def _mark_written(self, time: float) -> None:
        """Advance the next-write schedule after a successful write."""
        if self._mode != "time_interval" or self._time_interval is None:
            return
        interval = float(self._time_interval)
        eps = self._time_eps(interval)
        if self._next_output_time is None:
            self._next_output_time = interval
            return
        while time + eps >= self._next_output_time:
            self._next_output_time += interval

    def write_step(
        self,
        step: int,
        time: float,
        fields: dict[str, np.ndarray],
        mesh: Any = None,
        dt: float | None = None,
    ) -> None:
        """Write the configured subset of ``fields`` if output is due at this step/time."""
        if not self.should_write(step, time):
            return

        if self._format == "vtu" and mesh is not None:
            self._write_vtu(step, time, fields, mesh, dt=dt)
        else:
            self._write_npz(step, time, fields, dt=dt)
        self._mark_written(time)

    def _write_npz(
        self,
        step: int,
        time: float,
        fields: dict[str, np.ndarray],
        dt: float | None = None,
    ) -> None:
        """Write fields as ``.npy`` files plus ``metadata.npz``."""
        step_dir = self._directory / f"step_{step:08d}"
        step_dir.mkdir(parents=True, exist_ok=True)

        for name, data in fields.items():
            if name in self._output_fields:
                filepath = step_dir / f"{name}.npy"
                np.save(filepath, data)

        meta_path = step_dir / "metadata.npz"
        np.savez(meta_path, step=step, time=time, dt=np.nan if dt is None else dt)

        logger.debug("Output written (npz): step=%d, time=%.6e", step, time)

    def _write_vtu(
        self,
        step: int,
        time: float,
        fields: dict[str, np.ndarray],
        mesh: Any,
        dt: float | None = None,
    ) -> None:
        """Stream fields through ``FastDumpManager`` with the output mesh."""
        append = getattr(mesh, "append_output", False) is True
        try:
            from tifem.IOPost.Output_New import FastDumpManager

            if self._dump_mgr is None:
                n_gp = getattr(mesh, "nGP", None) if mesh is not None else None
                options = {"delete_existing": False, "append_existing": True} if append else {}
                self._dump_mgr = FastDumpManager(
                    str(self._directory),
                    nGP=8 if n_gp is None else int(n_gp),
                    **options,
                )

            if not self._mesh_written and mesh is not None:
                X0 = mesh.X0 if hasattr(mesh, "X0") else None
                conn = mesh.ICON if hasattr(mesh, "ICON") else None
                vtk_types = mesh.vtk_cell_types if hasattr(mesh, "vtk_cell_types") else None
                if X0 is not None and conn is not None and vtk_types is not None:
                    self._dump_mgr.write_mesh_once(X0, conn, vtk_types)
                    self._mesh_written = True

            self._dump_mgr.begin_step(step, time=time, dt=dt)
            for name, data in fields.items():
                if name in self._output_fields:
                    self._dump_mgr.dump_field(data, name)
            self._dump_mgr.end_step()

            logger.debug("Output written (fast-dump): step=%d, time=%.6e", step, time)

        except ImportError:
            if append:
                raise
            logger.warning(
                "VTU output requested but FastDumpManager not available. "
                "Falling back to npz format."
            )
            self._write_npz(step, time, fields)

    def close(self) -> None:
        """Flush queued writes and shut down the background writer thread."""
        if self._dump_mgr is not None:
            self._dump_mgr.close()


def check_fields_finite(
    fields: dict[str, np.ndarray],
    step: int,
    field_names: list[str] | None = None,
) -> None:
    """Raise ``RuntimeError`` if any listed field (default: all) contains NaN or Inf."""
    names_to_check = field_names if field_names is not None else list(fields.keys())

    for name in names_to_check:
        if name not in fields:
            continue
        arr = fields[name]
        if not isinstance(arr, np.ndarray):
            continue

        nan_count = int(np.count_nonzero(np.isnan(arr)))
        inf_count = int(np.count_nonzero(np.isinf(arr)))

        if nan_count > 0 or inf_count > 0:
            total = arr.size
            raise RuntimeError(
                f"Divergence detected at step {step}: "
                f"field '{name}' has {nan_count} NaN and {inf_count} Inf "
                f"out of {total} values "
                f"(max={np.nanmax(np.abs(arr)):.6e})"
            )


#: Device-side state operations (state swap, explicit predictor / corrector / BC rates, stagger
#: snapshots) for Taichi fields. False routes them through the numpy fallbacks, which are the
#: bitwise reference (tests compare the two).
DEVICE_STATE_OPS = True


def is_device_field(obj: Any) -> bool:
    """True when ``obj`` is a Taichi field and device-side state operations are on."""
    if not DEVICE_STATE_OPS:
        return False
    from taichi.lang.field import Field

    return isinstance(obj, Field)


def copy_state_pairs(sim: Any, pairs: list[tuple[str, str]]) -> None:
    """Copy selected pairs in native storage order, skipping in-place archives."""
    registry = StateRegistry(sim, (name for pair in pairs for name in pair), required=False)
    for current, old in pairs:
        src = registry.field(current)
        dst = registry.field(old)
        if src is None or dst is None or dst is src:
            continue
        if is_device_field(src) and is_device_field(dst):
            dst.copy_from(src)
        else:
            dst.from_numpy(src.to_numpy())


def swap_state_fields(sim: Any, pairs: list[tuple[str, str]]) -> None:
    """Archive state using the legacy full-state kernel when available."""
    if sim is None:
        return
    if hasattr(sim, "Swap"):
        sim.Swap()
    else:
        copy_state_pairs(sim, pairs)


class SolveStrategyBase(ABC):
    """Base class for solve strategies: ``execute()`` drives the loop, ``_step()`` the physics."""

    def __init__(self, config: SimConfig, components: Any) -> None:
        self._config = config
        self._components = components
        self._step_count: int = 0
        self._time: float = 0.0
        self._dt: float = 0.0
        self._output_mgr = OutputManager(config.output)
        # A scope that only some elements carry is written with its ownership mask: its
        # fields read 0 on the other elements, which a stored zero cannot be told from.
        for name in self._scope_owner_masks():
            self._output_mgr.include_field(name)
        # Element-level dump; None unless enabled (the schema allows it for TL plastic only).
        self._element_dump_mgr: Any = None
        elem_dump_cfg = getattr(config.output, "element_dump", None)
        if elem_dump_cfg is not None and elem_dump_cfg.enabled:
            from tifem.IOPost.element_dump import ElementDumpManager

            self._element_dump_mgr = ElementDumpManager(
                elem_dump_cfg, parent_dir=config.output.directory
            )
        self._step_diag_path: Path | None = None
        self._step_diag_handle: Any = None
        self._step_diag_writer: Any = None
        self._step_diag_fieldnames: tuple[str, ...] = (
            "step",
            "time",
            "dt",
            "wrote_output",
            "converged",
            "iterations",
            "residual_norm",
            "vz_min",
            "vz_max",
            "von_mises_min",
            "von_mises_max",
        )

        # Cut-back state: the dt the next step starts from (None = nominal) and the accepted
        # steps since the last cut or growth.
        self._cutback_dt: float | None = None
        self._cutback_successes: int = 0
        self._cutback_snapshot: _StateSnapshot | None = None
        self._cut_landing: tuple[float, float, float] | None = None

        self._checkpoint_mgr: CheckpointManager | None = None
        self._checkpoint_fields: Any = None
        restart_cfg = getattr(config, "restart", None)
        if restart_cfg is not None and (
            restart_cfg.checkpoint_frequency > 0 or restart_cfg.restart_from is not None
        ):
            from tifem.fe_operators.adapters import OwnedForwardEulerPhaseOperator
            from tifem.Sim_managers.allocation.field_allocator import FieldSet
            from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout, CheckpointManager

            fields = getattr(components, "fields", None)
            field_names = getattr(
                fields, "field_names", getattr(components, "field_names", frozenset())
            )
            layout = None
            extra_fields = {}
            if isinstance(fields, FieldSet):
                layout = CheckpointLayout.from_components(config, components)
                self._checkpoint_fields = fields
                extra_fields.update(self._element_state_fields())
                phase = getattr(components, "fe_operators", {}).get("phase_field")
                if isinstance(phase, OwnedForwardEulerPhaseOperator):
                    extra_fields.update(phase.checkpoint_state_fields())
                # Point history an ungrouped mechanical integrator keeps outside the registry
                # (the single-material generalized GTN route).
                mechanical = getattr(components, "fe_operators", {}).get("mechanical")
                history_fields = getattr(
                    getattr(mechanical, "integrator", None), "checkpoint_state_fields", None
                )
                if callable(history_fields):
                    extra_fields.update(history_fields())
                if any(
                    card.yield_scatter_std > 0 or card.yield_scatter_halfwidth > 0
                    for card in config.materials
                ):
                    # Preserve the scatter sampled during setup. See lesson L20261111-6k72.
                    extra_fields["yield_scale_by_elem"] = getattr(
                        self._get_sim(), "yield_scale_by_elem", None
                    )

            self._checkpoint_mgr = CheckpointManager(
                config=restart_cfg,
                field_names=field_names,
                layout=layout,
                extra_fields=extra_fields,
            )

    @property
    def config(self) -> SimConfig:
        return self._config

    @property
    def components(self) -> Any:
        return self._components

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def time(self) -> float:
        return self._time

    @property
    def dt(self) -> float:
        return self._dt

    @dt.setter
    def dt(self, value: float) -> None:
        if value <= 0:
            raise ValueError(f"dt must be positive, got {value}")
        self._dt = value

    @property
    def output_manager(self) -> OutputManager:
        return self._output_mgr

    @property
    def element_dump_manager(self) -> Any:
        """Element-level dump manager, or ``None`` when disabled."""
        return self._element_dump_mgr

    def _find_dump_capable_integrator(self) -> Any:
        """Return the first operator integrator with ``collect_element_dump`` (TL plastic only)."""
        fe_ops = getattr(self._components, "fe_operators", None)
        if fe_ops is None:
            return None
        for op in fe_ops.values():
            integrator = getattr(op, "integrator", None) or getattr(op, "_integrator", None)
            if integrator is not None and hasattr(integrator, "collect_element_dump"):
                return integrator
        return None

    def _collect_element_dump_fields(self) -> dict[str, np.ndarray]:
        """Collect this step's element-dump arrays from the dump-capable integrator."""
        if self._element_dump_mgr is None:
            raise RuntimeError(
                "_collect_element_dump_fields called but element_dump "
                "manager is None — guard at the caller."
            )
        integrator = self._find_dump_capable_integrator()
        if integrator is None:
            raise RuntimeError(
                "output.element_dump is enabled but no integrator on this "
                "strategy exposes collect_element_dump. v1 supports the "
                "TL plastic integrators only (Disp_Plastic, "
                "Disp_PF_Plastic); elastic and VPF integrators do not "
                "support element dumps."
            )
        return integrator.collect_element_dump(self._element_dump_mgr.quantities)

    @abstractmethod
    def initialize(self) -> None:
        """Set up strategy state (dt, lumped mass, CFL, ...) before the first step."""

    # ------------------------------------------------------------------
    # Unconverged-step policy: roll back, cut dt, grow back
    # ------------------------------------------------------------------

    def _supports_cutback(self) -> bool:
        """Whether this strategy reports Newton failures (``StepResult.solver_failed``) that a
        smaller step can cure; the implicit strategies override it."""
        return False

    def _cutback_config(self) -> Any:
        """The active ``solver.time.cutback`` settings, or ``None`` (off or unsupported)."""
        if not self._supports_cutback():
            return None
        time_cfg = getattr(getattr(self._config, "solver", None), "time", None)
        cfg = getattr(time_cfg, "cutback", None)
        if cfg is None or not getattr(cfg, "enabled", False):
            return None
        return cfg

    def _cutback_state_names(self) -> list[str]:
        """Fields restored on a rollback: every old-state pair (live and archive) plus
        ``_CUTBACK_LIVE_STATE_FIELDS``."""
        from tifem.Sim_managers.allocation.field_registry import get_old_state_pairs
        from tifem.Sim_managers.config.predicates import (
            has_finite_strain_plasticity,
            has_plasticity,
            pf_drive_field_names,
            uses_rate_form_eigenstrain_rotation,
        )

        config = self._config
        names: list[str] = list(_CUTBACK_LIVE_STATE_FIELDS)
        for current, old in get_old_state_pairs(
            config.physics,
            has_plasticity=has_plasticity(config),
            has_finite_strain_plasticity=has_finite_strain_plasticity(config),
            pf_drive_fields=pf_drive_field_names(config),
            eigenstrain_rotation=uses_rate_form_eigenstrain_rotation(config),
        ):
            names.extend((current, old))
        return list(dict.fromkeys(names))

    def _cutback_trial_state_fields(self) -> dict[str, Any]:
        """Collect operator-owned trial fields alongside the simulation state."""
        operators = getattr(self._components, "fe_operators", None)
        if not isinstance(operators, Mapping):
            return {}
        fields = {}
        for physics, operator in sorted(operators.items()):
            trial_state_fields = getattr(operator, "trial_state_fields", None)
            if callable(trial_state_fields):
                fields.update(
                    (f"{physics}.{name}", field) for name, field in trial_state_fields().items()
                )
        return fields

    def _step_end_time(self) -> float:
        """End time of the step about to run: ``time + dt``, or the nominal step end a cut
        step was resolved to land on (so cut steps end on the uncut time grid exactly)."""
        landing = self.__dict__.get("_cut_landing")
        if landing is not None and landing[0] == self._time and landing[1] == self._dt:
            return landing[2]
        return self._time + self._dt

    def _mechanical_trial_flags(self) -> tuple:
        if not self._supports_cutback():
            return ()
        operators = getattr(self._components, "fe_operators", {})
        return grouped_failure_flags(operators.get("mechanical"))

    def _reset_material_flags(self) -> tuple:
        """Reset and return the mechanical operator's material failure flags (empty if none),
        for a route that reads them itself (``_read_material_failure``)."""
        operators = getattr(self._components, "fe_operators", None)
        flags = grouped_failure_flags(operators.get("mechanical")) if operators else ()
        if flags:
            reset_failure_flags(flags)
        return flags

    def _read_material_failure(self, flags: tuple) -> str | None:
        """Describe the first set flag of ``flags``, or ``None``; one scalar read."""
        if not flags:
            return None
        import taichi as ti

        status = self.__dict__.get("_material_flag_status")
        if status is None:
            status = self._material_flag_status = ti.field(ti.i32, shape=())
        index = first_failed_flag(flags, status)
        if index is None:
            return None
        return self._material_trial_failure(index) or "the local return map failed"

    def _material_trial_failure(self, flag_index: int) -> str | None:
        operator = self._components.fe_operators["mechanical"]
        flag_names = tuple(operator.trial_state_fields())
        if 0 <= flag_index < len(flag_names):
            name = flag_names[flag_index]
            if name == "return_map_failure":
                report = operator.local_failure_report()
                return "the local return map failed" + (f" ({report})" if report else "")
            if name == "kinematic_failure":
                return "the stateless total-Lagrangian trial had invalid kinematics or nonfinite response"
            if name.startswith("material_failure_id_"):
                owner = name.removeprefix("material_failure_id_")
                return f"the return map failed for material ID {owner}"
            if name.startswith("composite_local_failure_region_"):
                region = name.removeprefix("composite_local_failure_region_")
                return (
                    "the local surface-jump solve did not converge at a Gauss point of the "
                    f"composite boxels of pair region {region}"
                )
        return None

    def _element_blocks(self) -> Mapping[int, Any]:
        """Return the type-local field owners of a mixed simulation."""
        blocks = getattr(self._get_sim(), "element_blocks", None)
        return blocks if isinstance(blocks, Mapping) else {}

    def _element_state_fields(self) -> dict[str, Any]:
        """Collect the registered GP state from each bulk element type."""
        return {
            name: field
            for block in self._element_blocks().values()
            for name, field in block.state_fields.items()
        }

    def _device_step_state(self) -> tuple[list[str], dict[str, Any]]:
        """Return the names and supplemental fields of a device-only step snapshot.

        Covers the rollback fields, ``Force``, the operator trial fields and the values of
        the time-dependent BC updaters. Callers add their own entries to the returned
        containers.
        """
        names = [*self._cutback_state_names(), "Force"]
        extras = self._cutback_trial_state_fields()
        for index, updater in enumerate(getattr(self._components, "time_bcs", ())):
            values = getattr(updater, "_vals_field", None)
            if values is not None:
                extras[f"bc_updater_values_{index}"] = values
        return names, extras

    def _step_snapshot(self, *, checked_material_trial: bool) -> _StateSnapshot:
        if self._cutback_snapshot is None:
            element_state = self._element_state_fields()
            device_only = checked_material_trial or bool(element_state)
            if device_only:
                names, extras = self._device_step_state()
                op = self._components.fe_operators["mechanical"]
                context = getattr(op, "bc_context", None)
                constraints = None if context is None else context.get_constraints("displacement")
                if constraints is not None:
                    extras["displacement_bc_values"] = constraints.xD
            else:
                names = self._cutback_state_names()
                extras = self._cutback_trial_state_fields()
            extras.update(element_state)
            releasing = self._releasing_bc_updaters()
            masks = list({id(u.constraint.mask): u.constraint.mask for u in releasing}.values())
            for index, mask in enumerate(masks):
                extras[f"bc_release_mask_{index}"] = mask
            self._cutback_snapshot = _StateSnapshot(
                self._get_sim(),
                names,
                extra_fields=extras,
                device_only=device_only,
                host_state=releasing,
            )
        return self._cutback_snapshot

    def _releasing_bc_updaters(self) -> list[Any]:
        """Time-BC updaters that free their DOFs after the ramp (``after_ramp: release``).

        A release zeroes the constraint mask and sets a host latch, so a rolled-back step
        restores both; otherwise a retry before the release time would start with the DOFs
        already free. Updaters that also arm a contact wall are left out: contact arming is
        not rolled back, and contact runs on the explicit routes only.
        """
        return [
            updater
            for updater in getattr(self._components, "time_bcs", ())
            if getattr(updater, "release_at", None) is not None
            and getattr(updater, "contact", None) is None
            and callable(getattr(updater, "snapshot_state", None))
        ]

    def _run_material_trial(self, run, *, step: bool = False):
        """Restore accepted fields after failure. See lesson L20261111-ners.

        A grouped operator raises on a failed trial. A single-material operator reports a
        failed local return as an unconverged solve (``solver_failed`` for a ``step``), the
        outcome its route gives an unconverged Newton solve, from the restored start state.
        """
        flags = self._mechanical_trial_flags()
        mixed = bool(self._element_blocks())
        if not flags and not mixed:
            return run()
        raises = raises_on_failed_trial(self._components.fe_operators["mechanical"])
        snapshot = self._step_snapshot(checked_material_trial=bool(flags))
        snapshot.take()
        try:
            if flags:
                reset_failure_flags(flags)
            result = run()
            if raises and isinstance(result, StepResult) and result.solver_failed:
                raise RuntimeError(
                    f"Grouped mechanical solve did not converge at t={result.time:.6g}, "
                    f"dt={result.dt:.6g}"
                )
            if mixed and not result.converged:
                snapshot.restore()
            return result
        except InvalidResidual as error:
            # The description reads the failure counters, which the restore resets.
            failure = self._material_trial_failure(error.flag_index) if flags else None
            snapshot.restore()
            if not flags:
                raise
            if not raises:
                return self._local_failure_result(failure, step=step)
            raise RuntimeError(
                failure
                or f"Grouped constitutive return map failed in material group {error.flag_index}"
            ) from error
        except Exception:
            snapshot.restore()
            raise

    def _local_failure_result(self, failure: str | None, *, step: bool) -> Any:
        """Unconverged result of a solve stopped by a failed local return (single material)."""
        failure = failure or "the local return map failed"
        logger.warning(
            "Step %d: %s at t=%.6e s, dt=%.6e s; the step is not accepted",
            self._step_count,
            failure,
            self._time,
            self._dt,
        )
        if not step:
            from tifem.Sim_managers.strategies.sub_solvers._result import SubSolveResult

            return SubSolveResult(
                converged=False,
                residual_norm=float("inf"),
                metadata={"status": "material_failure", "material_failure": failure},
            )
        return StepResult(
            step=self._step_count,
            time=self._step_end_time(),
            dt=self._dt,
            converged=False,
            residual_norm=float("inf"),
            metadata={"material_failure": failure},
            solver_failed=True,
        )

    def _advance(self) -> StepResult:
        """One nominal step: ``_step()``, or the cut-back loop when the policy is active."""
        cfg = self._cutback_config()
        if cfg is None:
            result = self._run_material_trial(self._step, step=True)
            if self._supports_cutback() and result.solver_failed:
                self._stop_on_failed_step(result)
            return result
        return self._step_with_cutback(cfg)

    def _stop_on_failed_step(self, result: StepResult) -> None:
        """Stop the run at a failed solve that no cut-back retries.

        The strategy has not committed the step (``solver_failed`` steps are never archived),
        and continuing from its uncommitted trial state would advance time from a state that
        was never accepted, so the run stops instead. This includes a single-material step
        that ``_run_material_trial`` reports failed after a local return failure. A
        'stagnated' Newton solve is not ``solver_failed`` and is kept and committed as before.
        """
        metadata = result.metadata or {}
        if metadata.get("material_failure"):
            cause = str(metadata["material_failure"])
        else:
            cause = mechanical_failure_text(result)
        if metadata.get("phase_field_failure"):
            cause += f"; phase field: {metadata['phase_field_failure']}"
        raise RuntimeError(
            f"Implicit step failed at step {result.step} (t={result.time:.6g}, "
            f"dt={result.dt:.6g}): {cause}. The step is not committed and the run stops "
            "(solver.time.cutback.enabled: false). Set solver.time.cutback.enabled: true to "
            "retry a failed step with a smaller dt."
        )

    def _step_with_cutback(self, cfg: Any) -> StepResult:
        """Advance from ``time`` to ``time + dt`` (the nominal step), cutting dt on failure.

        A step whose Newton solve fails (``solver_failed``) is rolled back to the last accepted
        state (``_StateSnapshot`` of ``_cutback_state_names``) and retried with
        ``dt * cfg.factor``; after ``cfg.grow_after`` accepted steps the dt grows by
        ``cfg.growth`` up to the nominal dt, also across nominal steps. The last sub-step ends
        on the nominal end time exactly. A failure at a dt that would need more than
        ``cfg.max_cuts`` cuts below the nominal dt (or a dt below ``cfg.dt_min``) raises
        ``CutbackBudgetExhausted`` with the state at the last accepted step.
        """
        flags = self._mechanical_trial_flags()
        operators = getattr(self._components, "fe_operators", {})
        phase = operators.get("phase_field")
        strict_history = getattr(phase, "requires_converged_history", False) is True
        snapshot = self._step_snapshot(checked_material_trial=bool(flags) or strict_history)

        t_start = self._time
        dt_nominal = float(self._dt)
        t_end = t_start + dt_nominal
        dt_floor = dt_nominal * cfg.factor**cfg.max_cuts * (1.0 - 1.0e-12)
        if cfg.dt_min is not None:
            dt_floor = max(dt_floor, float(cfg.dt_min) * (1.0 - 1.0e-12))
        h = dt_nominal if self._cutback_dt is None else min(self._cutback_dt, dt_nominal)

        snapshot.take()
        substeps = 0
        cuts = 0
        iterations = 0
        result: StepResult | None = None
        try:
            while True:
                remaining = t_end - self._time
                landing = remaining <= h * (1.0 + _CUTBACK_LANDING_RTOL)
                h_try = remaining if landing else h
                self._dt = h_try
                self._cut_landing = (self._time, h_try, t_end) if landing else None
                try:
                    if flags:
                        reset_failure_flags(flags)
                    result = self._step()
                except InvalidResidual as error:
                    if not flags:
                        snapshot.restore()
                        raise
                    result = StepResult(
                        step=self._step_count,
                        time=self._step_end_time(),
                        dt=h_try,
                        converged=False,
                        residual_norm=float("inf"),
                        metadata={
                            "failed_material_group": error.flag_index,
                            # Read before the rollback, which resets the failure counters.
                            "material_failure": self._material_trial_failure(error.flag_index),
                        },
                        solver_failed=True,
                    )
                except Exception:
                    snapshot.restore()
                    raise
                iterations += int(result.iterations)

                if result.solver_failed:
                    snapshot.restore()
                    h_new = h_try * cfg.factor
                    phase_failure = result.metadata.get("phase_field_failure")
                    if h_new < dt_floor:
                        failed_group = result.metadata.get("failed_material_group")
                        failure = (
                            phase_failure or mechanical_failure_text(result)
                            if failed_group is None
                            else result.metadata.get("material_failure")
                            or f"the return map failed in material group {failed_group}"
                        )
                        raise CutbackBudgetExhausted(
                            f"Step {self._step_count}: {failure} at "
                            f"t = {self._time:.6e} s with dt = {h_try:.6e} s (residual "
                            f"{result.residual_norm:.6e} after {result.iterations} iterations), "
                            f"and the next cut ({h_new:.6e} s) is below the cut-back floor "
                            f"{dt_floor:.6e} s (solver.time.cutback: factor={cfg.factor}, "
                            f"max_cuts={cfg.max_cuts}, dt_min={cfg.dt_min}). The state is the "
                            "last accepted step's."
                        )
                    cuts += 1
                    h = h_new
                    self._cutback_successes = 0
                    logger.warning(
                        "Step %d: %s at t=%.6e s, dt=%.6e s "
                        "(residual=%.6e, iterations=%d); rolled back, retrying with dt=%.6e s",
                        self._step_count,
                        phase_failure
                        or result.metadata.get("material_failure")
                        or mechanical_failure_text(result),
                        self._time,
                        h_try,
                        result.residual_norm,
                        result.iterations,
                        h,
                    )
                    continue

                substeps += 1
                self._time = t_end if landing else result.time
                self._cutback_successes += 1
                if h < dt_nominal and self._cutback_successes >= cfg.grow_after:
                    h = min(h * cfg.growth, dt_nominal)
                    self._cutback_successes = 0
                if landing:
                    break
                snapshot.take()
        finally:
            self._cut_landing = None
            self._dt = dt_nominal

        self._cutback_dt = None if h >= dt_nominal else h
        metadata = dict(result.metadata)
        metadata["cutback"] = {"substeps": substeps, "cuts": cuts, "next_dt": h}
        if cuts or substeps > 1:
            logger.info(
                "Step %d reached t=%.6e s in %d sub-steps after %d cut(s); next dt=%.6e s",
                self._step_count,
                t_end,
                substeps,
                cuts,
                h,
            )
        return StepResult(
            step=result.step,
            time=t_end,
            dt=dt_nominal,
            converged=result.converged,
            iterations=iterations,
            residual_norm=result.residual_norm,
            metadata=metadata,
        )

    def _report_inner_solve_caps(self, *, aborted: bool) -> None:
        """Log the run total of capped inner solves (the strategy's and its mechanical sub-solver's)."""
        for owner in (self, getattr(self, "_mech_sub", None)):
            log = getattr(owner, "__dict__", {}).get("_inner_cap_log")
            if log is not None:
                log.report_total(aborted=aborted)

    @abstractmethod
    def _step(self) -> StepResult:
        """Execute one time/load step."""

    @abstractmethod
    def _get_output_fields(self) -> dict[str, np.ndarray]:
        """Return the current output fields as numpy arrays."""

    # Output names a write needs; None (the default, e.g. a direct ``_get_output_fields`` call)
    # pulls every field. Class-level so strategies built without __init__ have it.
    _output_wanted: frozenset[str] | None = None

    def _wants_output(self, *aliases: str) -> bool:
        """True when a field published under ``aliases`` is needed by the write in progress."""
        wanted = self._output_wanted
        return wanted is None or any(alias in wanted for alias in aliases)

    def _collect_output_fields(self) -> dict[str, np.ndarray]:
        """``_get_output_fields`` restricted to the written fields (strategies that honour
        ``_wants_output`` skip the device-to-host copy of the others)."""
        self._output_wanted = self._output_mgr.output_fields
        try:
            fields = self._get_output_fields()
        finally:
            self._output_wanted = None
        fields.update(self._scope_owner_masks())
        return fields

    def _scope_owner_masks(self) -> dict[str, np.ndarray]:
        """Element ownership masks of the scopes stored or active on part of the mesh."""
        fields = getattr(getattr(self, "_components", None), "fields", None)
        masks = getattr(fields, "owner_masks", None)
        return dict(masks) if isinstance(masks, dict) else {}

    def _get_mesh(self) -> Any:
        """Return a VTU mesh view, or ``None`` (npz output) when sim or mesh is unavailable."""
        if self._components is None:
            return None
        mesh = getattr(self._components, "mesh", None)
        sim = self._get_sim()
        if mesh is None or sim is None:
            return None
        if not (hasattr(sim, "position") and hasattr(sim, "ICON")):
            return None
        return _DumpMeshView(sim=sim, mesh=mesh)

    def finalize(self) -> None:
        """Hook run after the loop; no-op by default."""
        return

    def _get_sim(self) -> Any:
        """Return the sim object (``components.sim`` or the mechanical operator's ``sim``)."""
        if hasattr(self._components, "sim"):
            return self._components.sim
        if hasattr(self._components, "fe_operators"):
            ops = self._components.fe_operators
            if isinstance(ops, dict) and "mechanical" in ops:
                return getattr(ops["mechanical"], "sim", None)
        return None

    def _checkpoint_controls(self) -> dict[str, int | float | None]:
        controls = {}
        if self._cutback_config() is not None:
            controls["_cutback_dt"] = self._cutback_dt
            controls["_cutback_successes"] = self._cutback_successes
        if hasattr(self, "_dt_base"):
            controls["_dt_base"] = self._dt_base
        return controls

    def _checkpoint_save(self, step: int) -> None:
        """Write a checkpoint if the manager is active and due."""
        if self._checkpoint_mgr is None or not self._checkpoint_mgr.should_save(step):
            return
        owner = self._checkpoint_fields if self._checkpoint_fields is not None else self._get_sim()
        if owner is not None:
            self._checkpoint_mgr.save(
                owner, step=step, time=self._time, dt=self._dt, controls=self._checkpoint_controls()
            )

    def _checkpoint_load(self) -> tuple[int, float, float] | None:
        """Load the restart checkpoint if requested."""
        if self._checkpoint_mgr is None or not self._checkpoint_mgr.restart_requested:
            return None
        owner = self._checkpoint_fields if self._checkpoint_fields is not None else self._get_sim()
        if owner is None:
            raise RuntimeError("Cannot load checkpoint without a state owner")
        result = self._checkpoint_mgr.load(
            owner, step=self._config.restart.restart_step, controls=self._checkpoint_controls()
        )
        for name, value in self._checkpoint_mgr.restored_controls.items():
            setattr(self, name, value)
        return result

    @staticmethod
    def _coerce_csv_path(value: Any) -> Path | None:
        """Return a ``Path`` for a ``str``/``Path`` CSV setting, else ``None``.

        See lesson L030.
        """
        if value is None:
            return None
        if isinstance(value, (str, Path)):
            text = str(value)
            return Path(text) if text != "" else None
        return None

    def _configure_step_diagnostics(self) -> None:
        """Open the per-step diagnostics CSV, if configured, for the whole run.

        See lesson L031.
        """
        self._step_diag_path = None
        self._step_diag_handle = None
        self._step_diag_writer = None

        csv_path = getattr(getattr(self._config, "debug", None), "step_diagnostics_csv", None)
        sim = self._get_sim()
        debug_ns = getattr(sim, "debug", None) if sim is not None else None
        if debug_ns is not None:
            csv_path = getattr(debug_ns, "step_diagnostics_csv", csv_path)

        self._step_diag_path = self._coerce_csv_path(csv_path)
        if self._step_diag_path is None:
            return

        self._step_diag_path.parent.mkdir(parents=True, exist_ok=True)
        self._step_diag_handle = self._step_diag_path.open("w", newline="", encoding="utf-8")
        self._step_diag_writer = csv.DictWriter(
            self._step_diag_handle, fieldnames=list(self._step_diag_fieldnames)
        )
        self._step_diag_writer.writeheader()
        self._step_diag_handle.flush()

    def _close_step_diagnostics(self) -> None:
        """Flush and close the per-step diagnostics CSV handle if open."""
        handle = self._step_diag_handle
        self._step_diag_handle = None
        self._step_diag_writer = None
        if handle is not None:
            try:
                handle.flush()
            except Exception:  # pragma: no cover — defensive
                pass
            try:
                handle.close()
            except Exception:  # pragma: no cover
                pass

    @staticmethod
    def _nan_min_max(values: np.ndarray) -> tuple[float, float]:
        """Return ``(min, max)`` while handling empty/all-NaN arrays."""
        if values.size == 0:
            return float("nan"), float("nan")
        finite_mask = np.isfinite(values)
        if not np.any(finite_mask):
            return float("nan"), float("nan")
        finite_values = values[finite_mask]
        return float(np.min(finite_values)), float(np.max(finite_values))

    def _step_diag_vz_min_max(self) -> tuple[float, float]:
        """Return min/max z-velocity from ``sim.Velocity`` for diagnostics."""
        sim = self._get_sim()
        velocity = getattr(sim, "Velocity", None) if sim is not None else None
        if velocity is None or not hasattr(velocity, "to_numpy"):
            return float("nan"), float("nan")

        try:
            vel_np = np.asarray(velocity.to_numpy(), dtype=float)
        except Exception:
            return float("nan"), float("nan")

        if vel_np.ndim == 0:
            return float("nan"), float("nan")

        if vel_np.ndim == 1:
            vz = vel_np
        elif vel_np.shape[-1] >= 3:
            vz = vel_np[..., 2]
        else:
            return float("nan"), float("nan")

        return self._nan_min_max(np.asarray(vz, dtype=float))

    def _step_diag_von_mises_min_max(self) -> tuple[float, float]:
        """Return min/max von Mises stress from ``sim.Stress`` for diagnostics."""
        sim = self._get_sim()
        stress_field = getattr(sim, "Stress", None) if sim is not None else None
        if stress_field is None or not hasattr(stress_field, "to_numpy"):
            return float("nan"), float("nan")

        try:
            stress = np.asarray(stress_field.to_numpy(), dtype=float)
        except Exception:
            return float("nan"), float("nan")

        if stress.size == 0:
            return float("nan"), float("nan")

        if stress.shape[-1] == 6:
            sxx = stress[..., 0]
            syy = stress[..., 1]
            szz = stress[..., 2]
            sxy = stress[..., 3]
            sxz = stress[..., 4]
            syz = stress[..., 5]
        elif stress.ndim >= 2 and stress.shape[-2:] == (3, 3):
            sxx = stress[..., 0, 0]
            syy = stress[..., 1, 1]
            szz = stress[..., 2, 2]
            sxy = stress[..., 0, 1]
            sxz = stress[..., 0, 2]
            syz = stress[..., 1, 2]
        else:
            return float("nan"), float("nan")

        vm_sq = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (
            sxy**2 + sxz**2 + syz**2
        )
        vm = np.sqrt(np.maximum(vm_sq, 0.0))
        return self._nan_min_max(np.asarray(vm, dtype=float))

    def _record_step_diagnostics(
        self,
        *,
        step: int,
        result: StepResult,
        wrote_output: bool,
    ) -> None:
        """Append one row to the diagnostics CSV through the persistent handle."""
        if self._step_diag_writer is None or self._step_diag_handle is None:
            return

        vz_min, vz_max = self._step_diag_vz_min_max()
        vm_min, vm_max = self._step_diag_von_mises_min_max()

        row = {
            "step": int(result.step),
            "time": float(result.time),
            "dt": float(result.dt),
            "wrote_output": bool(wrote_output),
            "converged": bool(result.converged),
            "iterations": int(result.iterations),
            "residual_norm": float(result.residual_norm),
            "vz_min": vz_min,
            "vz_max": vz_max,
            "von_mises_min": vm_min,
            "von_mises_max": vm_max,
        }
        # Strategy-specific columns (added to the fieldnames by the strategy) come from metadata.
        for key in self._step_diag_fieldnames[len(row) :]:
            row[key] = result.metadata.get(key, float("nan"))
        self._step_diag_writer.writerow(row)
        self._step_diag_handle.flush()

    def _log_progress(
        self,
        step: int,
        dt: float,
        total_time: float,
        now: float,
        wall_start: float,
        last: tuple[float, int],
    ) -> tuple[float, int]:
        """Log one progress line for the step just taken and return the new ``(wall, step)`` mark.

        The rate is over the steps since the last line (wall time per step, the first line
        includes the JIT compile); it reads host scalars only.
        """
        n = step + 1 - last[1]
        rate = (now - last[0]) / n if n > 0 else float("nan")
        logger.info(
            "step %d: t = %.6e / %.6e s, dt = %.4e s, wall %.1f s (%.4g s/step over %d)",
            step,
            self._time,
            total_time,
            dt,
            now - wall_start,
            rate,
            n,
        )
        return now, step + 1

    def _run_step_limit(self) -> int | None:
        """Return the step budget, or None to use the end time."""
        time_cfg = self._config.solver.time
        if time_cfg.n_steps is not None:
            return time_cfg.n_steps
        if isinstance(time_cfg.dt, (int, float)):
            return max(1, int(time_cfg.total / time_cfg.dt))
        return None

    def _advance_execution_step(self, step: int) -> StepResult:
        """Set the one-based step number used during the advance."""
        self._step_count = step + 1
        return self._advance()

    def _restore_accepted_step_count(self, checkpoint_step: int) -> None:
        self._step_count = checkpoint_step

    def execute(self) -> None:
        """Run the simulation: initialize, optional restart, step loop, output, checkpoints."""
        self.initialize()
        checkpoint = self._checkpoint_mgr
        defer_diagnostics = checkpoint is not None and checkpoint.grouped_erosion_restart_requested
        if not defer_diagnostics:
            self._configure_step_diagnostics()

        total_time = self._config.solver.time.total
        n_steps = self._run_step_limit()
        step = 0
        ckpt = self._checkpoint_load()
        if ckpt is not None:
            ckpt_step, ckpt_time, ckpt_dt = ckpt
            step = ckpt_step + 1
            self._time = ckpt_time
            self._dt = ckpt_dt
            self._restore_accepted_step_count(ckpt_step)
            logger.info(
                "Resuming from checkpoint: step=%d, time=%.6e, dt=%.6e",
                ckpt_step,
                ckpt_time,
                ckpt_dt,
            )

        if defer_diagnostics:
            self._configure_step_diagnostics()
        wall_start = _wall_clock()
        progress_at = (wall_start, step)  # (wall, first step not yet in a progress line)
        first_step = step
        completed = False
        try:
            while True:
                if n_steps is not None and step >= n_steps:
                    break
                if n_steps is None and self._time >= total_time:
                    break

                result = self._advance_execution_step(step)
                self._time = result.time

                now = _wall_clock()
                if step == first_step or now - progress_at[0] >= _PROGRESS_INTERVAL_S:
                    progress_at = self._log_progress(
                        step, result.dt, total_time, now, wall_start, progress_at
                    )

                # residual_norm == 0.0 means static equilibrium (no work), which
                # strict ``< atol`` Newton checks would otherwise report as failure.
                if not result.converged and result.residual_norm != 0.0:
                    logger.warning(
                        "Step %d did not converge (residual=%.6e, iterations=%d)",
                        step,
                        result.residual_norm,
                        result.iterations,
                    )

                should_write_output = self._output_mgr.should_write(step, self._time)
                self._record_step_diagnostics(
                    step=step,
                    result=result,
                    wrote_output=should_write_output,
                )

                if should_write_output:
                    output_fields = self._collect_output_fields()
                    check_fields_finite(output_fields, step)
                    self._output_mgr.write_step(
                        step,
                        self._time,
                        output_fields,
                        mesh=self._get_mesh(),
                        dt=result.dt,
                    )

                # Element dump at the listed steps only; collection recomputes the
                # tangent so the dump reflects the converged state.
                if self._element_dump_mgr is not None and self._element_dump_mgr.should_write(step):
                    dump_fields = self._collect_element_dump_fields()
                    self._element_dump_mgr.write_step(
                        step,
                        time=self._time,
                        arrays=dump_fields,
                        dt=result.dt,
                    )

                self._checkpoint_save(step)

                step += 1

            self.finalize()
            logger.info(
                "Simulation complete: %d steps, final time=%.6e",
                step,
                self._time,
            )
            completed = True
        finally:
            self._report_inner_solve_caps(aborted=not completed)
            self._close_step_diagnostics()
            self._output_mgr.close()
            if self._element_dump_mgr is not None:
                # close() warns about configured steps that never fired.
                self._element_dump_mgr.close()
