"""Base class and shared services for the solve strategies.

``SolveStrategyBase.execute`` runs the time loop around a subclass ``_step``;
``OutputManager`` writes npz or fast-dump (VTU) output, ``check_fields_finite``
stops on NaN/Inf, ``swap_state_fields`` archives old-state fields.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.Sim_managers.strategies._csv_resume import kept_csv_rows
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


def _vtk_order(table: Any) -> np.ndarray:
    """``order[i]``: the local node of ``table`` at VTK position ``i`` (``vtk.permutation``)."""
    order = np.asarray(table.vtk[1], dtype=np.int64)
    if sorted(order.tolist()) != list(range(int(table.n_nodes))):
        raise ValueError(
            f"element {table.name!r}: vtk.permutation {order.tolist()} is not a permutation of its nodes"
        )
    return order


@dataclass
class _DumpMeshView:
    """Expose ``X0``/``ICON``/``vtk_cell_types``/``nGP`` from the sim and mesh for VTU output.

    The cells of a table element are written in the order of the table's ``vtk.permutation``:
    the connectivity and the columns of the recorded shape functions both go through it, so
    the dump is consistent in itself whichever of VTK's wedge orders (before 9.7 or from 9.7)
    the table holds; nothing here depends on which. The points of the rule keep the table's
    order, which is the order of every per-point field.
    """

    sim: Any
    mesh: Any
    append_output: bool = False
    #: Output names of fields with a value per integration point whatever their shape (the
    #: state variables of a Law card).
    point_fields: frozenset[str] = frozenset()

    @property
    def _table(self) -> Any:
        return getattr(getattr(self.sim, "element", None), "table", None)

    @property
    def X0(self) -> Any:
        return self.sim.position

    @property
    def ICON(self) -> Any:
        table = self._table
        if table is None:
            return self.sim.ICON
        icon = self.sim.ICON
        icon = icon.to_numpy() if hasattr(icon, "to_numpy") else np.asarray(icon)
        return np.ascontiguousarray(icon[:, _vtk_order(table)], dtype=np.int32)

    @property
    def vtk_cell_types(self) -> np.ndarray | None:
        table = self._table
        if table is None:
            return _vtk_cell_types_from_mesh(self.mesh)
        icon = self.sim.ICON
        count = int(icon.shape[0])
        return np.full(count, int(table.vtk[0]), dtype=np.uint8)

    def field_locations(self, fields: Mapping[str, Any]) -> dict[str, str | None]:
        """``node``, ``element`` or ``point`` for each field, as the dump records it; None
        when its shape and name do not tell (``_output_fields.field_locations``)."""
        from tifem.Sim_managers.strategies._output_fields import field_locations

        n_gp = self.nGP
        return field_locations(
            fields,
            int(np.shape(self.X0)[0]),
            int(np.shape(self.sim.ICON)[0]),
            -1 if n_gp is None else n_gp,
            self.point_fields,
        )

    @property
    def nGP(self) -> int | None:
        element = getattr(self.sim, "element", None)
        if element is None:
            return None
        n_gp = getattr(element, "nGP", None)
        return int(n_gp) if n_gp is not None else None

    @property
    def quadrature(self) -> dict[str, Any] | None:
        """The stiffness rule of a table element, in the order its per-point fields are
        stored, as ``points``, ``weights``, ``N`` and ``dN`` with the nodes in the order of
        the written connectivity; None for a class element, whose rule the converter rebuilds
        itself."""
        table = self._table
        if table is None:
            return None
        rule = table.stiffness
        order = _vtk_order(table)
        N = np.asarray(rule.N, dtype=np.float64)[:, order]
        dN = np.asarray(rule.dN, dtype=np.float64)[:, order, :]
        return {"points": rule.points, "weights": rule.weights, "N": N, "dN": dN}


@dataclass
class StepResult:
    """Outcome of one time/load step, reported to the main loop.

    ``solver_failed`` marks a rejected trial (including a cohesive damage cut). On a strategy with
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

#: Rounded operations behind a remainder ``t_end - t`` besides the time additions of the
#: sub-steps: the sum that formed the end time and the subtraction itself.
_CUTBACK_CLOCK_ROUNDINGS: int = 2


def _clock_rounding(t_start: float, t_end: float, additions: int) -> float:
    """Bound [s] of the rounding error of a remainder to ``t_end`` after ``additions`` steps.

    Each rounded operation on times up to ``max(|t_start|, |t_end|)`` is off by at most one ulp
    of that size (half an ulp when rounded to nearest).
    """
    ulp = math.ulp(max(abs(t_start), abs(t_end)))
    return ulp * (additions + _CUTBACK_CLOCK_ROUNDINGS)


#: A remainder of ``total / dt`` up to this fraction of a step is rounding and gets no step of
#: its own: the last step takes it. It also bounds the shortest last step from below; the
#: Newmark acceleration divides by ``dt**2`` and is pure round-off in a much shorter one.
_STEP_COUNT_RTOL: float = 1.0e-6


def fixed_step_count(span: float, dt: float, *, drift: float = 0.0) -> int:
    """Number of steps of ``dt`` [s] that cover ``span`` [s], the last one shorter if need be.

    A whole number of steps up to ``_STEP_COUNT_RTOL`` of a step gives exactly that number.
    ``drift`` [s] is the rounding error ``span`` may carry on top (a start time summed step by
    step); it widens the tolerance, to half a step at most. A ``span`` within the tolerance of
    zero, or negative, needs no step.
    """
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"a fixed time step must be finite and > 0, got dt={dt!r}")
    ratio = span / dt
    if not math.isfinite(ratio):
        raise ValueError(f"no finite number of steps of dt={dt!r} covers {span!r}")
    return max(0, math.ceil(ratio - min(_STEP_COUNT_RTOL + drift / dt, 0.5)))


# Wall-clock cadence [s] of the run loop's INFO progress line (step, t, dt, wall). It reads only
# host scalars, so it never synchronises the device; the first step (JIT included) always logs.
_PROGRESS_INTERVAL_S: float = 60.0
_wall_clock = time.monotonic


def mechanical_failure_text(result: StepResult) -> str:
    """Why the trial was rejected, with the Newton status when relevant.

    ``metadata['cohesive_cutback']``, ``['coupled_failure']`` (a field solve or the stagger of a
    coupled step) and ``['material_failure']`` hold the reason itself. Otherwise reads
    ``metadata['newton']``, else the mechanical sub-solver metadata of a transient coupled step
    (``metadata['solver_diagnostics']['mechanical']``).
    """
    metadata = result.metadata or {}
    for key in ("cohesive_cutback", "coupled_failure", "material_failure"):
        if metadata.get(key):
            return str(metadata[key])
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
        self._names_compared = False
        self._unplaced_warned = False
        self._kept: set[str] = set()
        self._resumed_at: int | None = None

    def resume(self, step: int, mesh: Any = None) -> None:
        """Continue the output of the run a checkpoint was taken from; ``step`` comes first.

        VTU output in the directory is then added to and not cleared: a step from ``step`` on is
        replaced when it is written again, all else stays. What is there already is checked now,
        before any step is computed and before another file of the run changes; ``ValueError``
        when it is damaged (also when only its manifest is gone) or of another mesh. NumPy output
        never clears the directory.
        """
        self._resumed_at = int(step)
        if self._format != "vtu" or mesh is None:
            return
        later = [n for n in self._listed_steps() if n >= step]
        if later:
            logger.warning(
                "%s holds output of step %d and later, past the checkpoint; each of these steps "
                "is replaced when this run writes it again",
                self._directory,
                later[0],
            )
        self._open_dump(mesh, append=True)

    @property
    def _manifest_path(self) -> Path:
        return self._directory / "manifest.json"

    def _listed_steps(self) -> list[int]:
        """Steps in the manifest of an existing dump; none if it cannot be read (the check on
        opening it says why)."""
        try:
            steps = json.loads(self._manifest_path.read_text())["steps"]
            return sorted(int(step) for step in steps)
        except (OSError, ValueError, TypeError, KeyError):
            return []

    def keep_on_reuse(self, path: str | Path) -> None:
        """Keep ``path``, a file or folder of this run or one it must not delete, when the first
        VTU output clears a previous run's dump from the output directory. Of a path in a
        subfolder the whole subfolder stays; a path outside the directory is not in danger."""
        path = Path(path)
        try:
            # Only the parent is resolved: a link in the directory is itself what stays.
            inside = (path.parent.resolve() / path.name).relative_to(self._directory.resolve())
        except ValueError:
            return
        self._kept.update(inside.parts[:1])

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

    def resume_after(self, time: float) -> None:
        """Advance the time schedule past ``time``, the restored time of a restart.

        The run that wrote the checkpoint wrote every output due up to that time (output is
        written before the checkpoint of a step), so the restarted run writes at the times
        it would have written next. The schedule advances by the same additions, so the
        times are the same bits. Nothing changes under ``mode: step_count``.
        """
        if self._mode != "time_interval" or self._time_interval is None:
            return
        if self._next_output_time is not None:
            self._mark_written(time)

    def write_step(
        self,
        step: int,
        time: float,
        fields: dict[str, np.ndarray],
        mesh: Any = None,
        dt: float | None = None,
        *,
        force: bool = False,
    ) -> None:
        """Write the configured subset of ``fields`` if output is due at this step/time.

        ``force`` writes a step the schedule does not list (the last step of a run).
        """
        if not (force or self.should_write(step, time)):
            return
        if not self._names_compared:
            self._names_compared = True
            missing = sorted(self._output_fields.difference(fields))
            if missing:
                logger.warning(
                    "output.fields %s are not written: this analysis has no such fields. It has %s.",
                    missing,
                    sorted(fields),
                )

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
        append = self._resumed_at is not None or getattr(mesh, "append_output", False) is True
        try:
            self._open_dump(mesh, append=append)
            self._dump_mgr.begin_step(step, time=time, dt=dt)
            written = {name: data for name, data in fields.items() if name in self._output_fields}
            locations = self._field_locations(written, mesh)
            for name, data in written.items():
                self._dump_mgr.dump_field(data, name, location=locations.get(name))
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

    def _open_dump(self, mesh: Any, *, append: bool) -> None:
        """Open the VTU dump and write its mesh, unless that is done; ``append`` keeps the dump
        that is in the directory and checks it against ``mesh``."""
        from tifem.IOPost.Output_New import FastDumpManager

        if self._dump_mgr is None:
            n_gp = getattr(mesh, "nGP", None) if mesh is not None else None
            if n_gp is None:
                # The converter reads per-point fields by this count; no element is assumed.
                raise ValueError(
                    "VTU output needs the number of integration points of the element; the "
                    "output mesh does not give it (nGP)"
                )
            options: dict[str, Any] = {}
            if append:
                options = {"delete_existing": False, "append_existing": True}
                if self._resumed_at is not None:
                    options["replace_from"] = self._resumed_at
            quadrature = getattr(mesh, "quadrature", None)
            if isinstance(quadrature, dict):
                options["quadrature"] = quadrature
            if self._kept and not append:
                options["keep"] = tuple(sorted(self._kept))
            self._dump_mgr = FastDumpManager(
                str(self._directory),
                nGP=int(n_gp),
                **options,
            )

        if not self._mesh_written and mesh is not None:
            X0 = mesh.X0 if hasattr(mesh, "X0") else None
            conn = mesh.ICON if hasattr(mesh, "ICON") else None
            vtk_types = mesh.vtk_cell_types if hasattr(mesh, "vtk_cell_types") else None
            if X0 is not None and conn is not None and vtk_types is not None:
                self._dump_mgr.write_mesh_once(X0, conn, vtk_types)
                self._mesh_written = True

    def _field_locations(self, fields: dict[str, Any], mesh: Any) -> dict[str, str | None]:
        """Where each written field lives, from the output mesh; warns once of the fields
        whose place neither shape nor name tells, which the dump then records without it."""
        locate = getattr(mesh, "field_locations", None)
        if not callable(locate):
            return {}
        locations = locate(fields)
        unknown = sorted(name for name, place in locations.items() if place is None)
        if unknown and not self._unplaced_warned:
            self._unplaced_warned = True
            logger.warning(
                "output fields %s are written without their place (nodes, elements or points): "
                "their shapes fit several places or none; tifem-to-vtu guesses it from the shape",
                unknown,
            )
        return locations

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


@contextmanager
def time_increment(operator: Any, dt: float) -> Iterator[None]:
    """Give an operator that takes one (the mechanical operator's cohesive law) the time
    increment ``dt`` for the duration of one step attempt, and 0 again when the attempt ends,
    accepted, failed or raised; other operators are left alone."""
    setter = getattr(operator, "set_time_increment", None)
    if not callable(setter):
        yield
        return
    setter(dt)
    try:
        yield
    finally:
        setter(0.0)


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

    # One-based number of the step that ends on the end time (``_fixed_step_limit``), set by
    # ``execute``. Class-level so strategies built without __init__ have it.
    _landing_step: int | None = None

    # The ``tifem.parallel.runtime.ParallelRun`` of a decomposed run, set by the manager.
    parallel_run: Any = None

    #: True once a restart has passed every check and has steps to take. Until then nothing that
    #: an earlier run left in the output directory is touched; ``on_resume`` is called then.
    resumed: bool = False
    on_resume: Callable[[], None] | None = None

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
        # Set by a step that reached a stop criterion of its own (path following); the run
        # loop ends before the next step.
        self._stop_requested: bool = False
        #: Steps that the run kept although their solve did not converge.
        self.unconverged_steps: list[int] = []

        # On ranks a ``tifem.parallel.checkpoint.RankCheckpoints`` (``attach_run``).
        self._checkpoint_mgr: Any = None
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
            state_guard = None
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
                # A Law card writes and reads checkpoints only with the configuration's rows.
                state_guard = getattr(
                    getattr(mechanical, "integrator", None), "checkpoint_rows_problem", None
                )
                # State an operator keeps outside its integrators' registry (the composite-boxel
                # interface state).
                operator_fields = getattr(mechanical, "checkpoint_state_fields", None)
                if callable(operator_fields):
                    extra_fields.update(operator_fields())
                cohesive = self._cohesive_element()
                if cohesive is not None:
                    # Committed interface history (a seeded pre-crack included). The trial
                    # buffers are not saved; _checkpoint_load rebuilds them.
                    extra_fields["cohesive_max_delta"] = cohesive.max_delta
                    extra_fields["cohesive_damage"] = cohesive.damage
                    extra_fields["cohesive_opening_n"] = cohesive.opening_n
                    extra_fields["cohesive_opening_s"] = cohesive.opening_s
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
                state_guard=state_guard if callable(state_guard) else None,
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
        """Whether this strategy reports failed trials (``StepResult.solver_failed``) that a
        smaller step can cure; the implicit strategies override it."""
        return False

    def _uncut_step_keeps_dt(self) -> bool:
        """Whether a step taken in one piece uses the nominal dt itself.

        The remainder ``(t + dt) - t``, which the cut-back loop takes otherwise, differs from dt
        by the rounding of the clock.
        """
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
        from tifem.Sim_managers.allocation.field_registry import config_old_state_pairs

        names: list[str] = list(_CUTBACK_LIVE_STATE_FIELDS)
        for current, old in config_old_state_pairs(self._config):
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

    def _nominal_step_end(self, t_start: float, dt: float) -> float:
        """End time of the nominal step that starts at ``t_start`` with step ``dt``: the end time
        of the run for the last step of a fixed-step run (``_fixed_step_limit``). A step taken
        after that one keeps its full ``dt``; ending it on the end time too would give it none."""
        if self._landing_step is not None and self._step_count >= self._landing_step:
            total = float(self._config.solver.time.total)
            if total > t_start:
                return total
        return t_start + dt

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
            if name == "user_law_failure":
                return operator.integrator.law_failure_report()
            if name == "kinematic_failure":
                return "the stateless total-Lagrangian trial had invalid kinematics or nonfinite response"
            if name.startswith("material_failure_id_"):
                owner = name.removeprefix("material_failure_id_")
                return f"the return map failed for material ID {owner}"
            if name.startswith("composite_local_failure_"):
                report = getattr(operator, "composite_failure_report", None)
                text = report(name) if callable(report) else None
                if text:
                    return text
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

    def _keeps_step(self, *, solver_failed: bool, converged: bool) -> bool:
        """Whether this step's state is archived (committed as the next step's baseline).

        Every implicit route archives through this one test, so archiving and the owner of
        the step (the cut-back loop or ``_run_material_trial``) cannot disagree:

        * a failed solve (``solver_failed``) is never archived: the cut-back loop rolls it
          back, and with cut-back off the run stops at it (``_stop_on_failed_step``);
        * with cut-back off, ``_run_material_trial`` restores the entry state of an
          unconverged step of a mixed-element simulation, so that step is not archived;
        * every other step is archived, unconverged ones included (an exhausted stagger that
          its policy keeps, a 'stagnated' Newton solve): the run advances time from it.

        see lesson L20261129-865q
        """
        if solver_failed:
            return False
        return not (self._cutback_config() is None and self._element_blocks() and not converged)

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
        # A Law card's point stress, strain and trial state, which its evaluations overwrite.
        operators = getattr(self._components, "fe_operators", None)
        operator = operators.get("mechanical") if isinstance(operators, Mapping) else None
        live = getattr(getattr(operator, "integrator", None), "law_live_fields", None)
        if callable(live):
            extras.update((f"mechanical.law.{name}", field) for name, field in live().items())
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
            cohesive = self._cohesive_element()
            if cohesive is not None:
                # Committed and trial interface history. Without the trial pair a rolled-back
                # step would leave its rejected opening staged, and the next promotion of
                # the staged trial (commit_history without arguments) would accept it.
                extras["cohesive_max_delta"] = cohesive.max_delta
                extras["cohesive_damage"] = cohesive.damage
                extras["cohesive_max_delta_new"] = cohesive.max_delta_new
                extras["cohesive_damage_new"] = cohesive.damage_new
                extras["cohesive_opening_n"] = cohesive.opening_n
                extras["cohesive_opening_s"] = cohesive.opening_s
                extras["cohesive_opening_n_new"] = cohesive.opening_n_new
                extras["cohesive_opening_s_new"] = cohesive.opening_s_new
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
            elif getattr(self, "_converged_steps_only", False) and not result.converged:
                # A Law card's unsuccessful step leaves no rejected iterate in the live fields.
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
        """One nominal step: ``_step()``, or the cut-back loop when the policy is active.

        A step that ends on the nominal grid time instead of the rounded ``time + dt`` takes its
        own length as ``dt``, unless the two agree up to rounding; ``dt`` is the nominal one
        again afterwards.
        """
        dt_nominal = float(self._dt)
        end = self._nominal_step_end(self._time, dt_nominal)
        landed = end != self._time + dt_nominal
        carried_dt = None
        if landed:
            length = end - self._time
            if abs(length - dt_nominal) > _CUTBACK_LANDING_RTOL * dt_nominal:
                self._dt = length
                carried_dt = self._cutback_dt
            self._cut_landing = (self._time, self._dt, end)
        try:
            cfg = self._cutback_config()
            if cfg is not None:
                result = self._step_with_cutback(cfg)
                if self._cutback_dt is None:
                    # Uncut against its own short length only: a run continued from here
                    # still starts from the cut dt.
                    self._cutback_dt = carried_dt
                return result
            result = self._run_material_trial(self._step, step=True)
            if self._supports_cutback() and result.solver_failed:
                self._stop_on_failed_step(result)
            return result
        finally:
            if landed:
                self._cut_landing = None
                self._dt = dt_nominal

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
        # The number of the other step messages: a quasi-static StepResult counts one further.
        raise RuntimeError(
            f"Implicit step failed at step {max(self._step_count, 1)} (t={result.time:.6g}, "
            f"dt={result.dt:.6g}): {cause}. The step is not committed and the run stops "
            "(solver.time.cutback.enabled: false). Set solver.time.cutback.enabled: true to "
            "retry a failed step with a smaller dt."
        )

    def _step_with_cutback(self, cfg: Any) -> StepResult:
        """Advance from ``time`` to ``time + dt`` (the nominal step), cutting dt on failure.

        A rejected step (``solver_failed``) is rolled back to the last accepted
        state (``_StateSnapshot`` of ``_cutback_state_names``) and retried with
        ``dt * cfg.factor``; after ``cfg.grow_after`` accepted steps the dt grows by
        ``cfg.growth`` up to the nominal dt, also across nominal steps. The last sub-step ends
        on the nominal end time exactly; when it fails and is the carried dt up to the rounding
        of the clock, the carried dt is cut. A failure at a dt that would need more than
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
        t_end = self._nominal_step_end(t_start, dt_nominal)
        dt_floor = dt_nominal * cfg.factor**cfg.max_cuts * (1.0 - 1.0e-12)
        if cfg.dt_min is not None:
            dt_floor = max(dt_floor, float(cfg.dt_min) * (1.0 - 1.0e-12))
        h = dt_nominal if self._cutback_dt is None else min(self._cutback_dt, dt_nominal)

        snapshot.take()
        substeps = 0
        cuts = 0
        iterations = 0
        kept_unconverged = 0
        result: StepResult | None = None
        try:
            while True:
                remaining = t_end - self._time
                landing = remaining <= h * (1.0 + _CUTBACK_LANDING_RTOL)
                h_try = remaining if landing else h
                if landing and self._time == t_start and self._uncut_step_keeps_dt():
                    h_try = dt_nominal
                if not landing and self._time + h_try <= self._time:
                    # Accepting it would make no progress and regrow h without end.
                    raise CutbackBudgetExhausted(
                        f"Step {self._step_count}: the cut dt = {h_try:.6e} s does not advance "
                        f"t = {self._time:.17g} s in floating point (t + dt == t), so the "
                        "cut-back stops instead of accepting a step with no progress "
                        f"(solver.time.cutback: factor={cfg.factor}, max_cuts={cfg.max_cuts}, "
                        f"dt_min={cfg.dt_min}). Set dt_min or fewer max_cuts. The state is the "
                        "last accepted step's."
                    )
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
                    # The last sub-step takes the remainder, which holds the rounding of the clock.
                    # Where that is the whole difference, the carried dt is the one to cut: a
                    # rounded one would shift the grid of all later sub-steps and leave slivers.
                    rounding = _clock_rounding(t_start, t_end, substeps + cuts)
                    h_new = (h if abs(h_try - h) <= rounding else h_try) * cfg.factor
                    phase_failure = result.metadata.get("phase_field_failure")
                    if h_new + rounding < dt_floor:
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
                kept_unconverged += not result.converged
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
        metadata["cutback"] = {
            "substeps": substeps,
            "cuts": cuts,
            "next_dt": h,
            "unconverged_substeps": kept_unconverged,
        }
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
            converged=kept_unconverged == 0,  # a sub-step may be kept without convergence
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

    def _report_gtn_searches(self, *, completed: bool) -> None:
        """Log how many local GTN returns of the run Newton did not solve, if any.

        A completed run on several ranks sums over them (collective); every element is on one rank.
        A run that stops may have left its peers, so each rank counts its own elements then.
        """
        owner = getattr(self, "_mech_op", None) or getattr(self, "_mech_sub", None)
        operator = getattr(owner, "_operator", owner)
        counts = [
            type(part.integrator).return_search_counts(part.integrator)
            for part in getattr(operator, "group_operators", (operator,))
            if hasattr(type(getattr(part, "integrator", None)), "return_search_counts")
        ]
        if not counts:
            return
        searched, jumped = (sum(column) for column in zip(*counts, strict=True))
        where = ""
        if self._on_ranks():
            if completed:
                searched, jumped = map(round, self.parallel_run.sum(searched, jumped))
            else:
                where = " in the elements of this rank"
        if searched:
            logger.info(
                "GTN: a search found the state of %d local return(s)%s that Newton does not solve, "
                "%d of them behind a drop of the matrix strength that a growing load cannot follow "
                "(counted over all points, iterates and step attempts)",
                searched,
                where,
                jumped,
            )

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
        # A Law card's state variables have a value per integration point.
        integrator = getattr(getattr(self, "_mech_op", None), "integrator", None)
        state_names = getattr(integrator, "state_output_names", None)
        point_fields = frozenset(state_names()) if callable(state_names) else frozenset()
        return _DumpMeshView(sim=sim, mesh=mesh, point_fields=point_fields)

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

    def _cohesive_element(self) -> Any:
        """Return the cohesive interface element the mechanical operator uses, or ``None``."""
        from tifem.fe_operators.adapters import _resolve_cohesive_element

        return _resolve_cohesive_element(self._get_sim())

    def _checkpoint_controls(self) -> dict[str, int | float | None]:
        controls = {}
        if self._cutback_config() is not None:
            controls["_cutback_dt"] = self._cutback_dt
            controls["_cutback_successes"] = self._cutback_successes
        if hasattr(self, "_dt_base"):
            controls["_dt_base"] = self._dt_base
        return controls

    def _checkpoint_arrays(self) -> dict[str, np.ndarray]:
        """Arrays beside the state fields that a restart needs, by their checkpoint names."""
        return {}

    def _restore_checkpoint_arrays(self, arrays: dict[str, np.ndarray]) -> None:
        """Take back what ``_checkpoint_arrays`` gave to the checkpoint."""
        return None

    def attach_run(self, run: Any) -> None:
        """Make this the strategy of one rank of the decomposed run ``run``."""
        self.parallel_run = run
        for name in run.files_beside_output:
            self._output_mgr.keep_on_reuse(self._output_mgr.directory / name)
        if self._checkpoint_mgr is not None:
            from tifem.parallel.checkpoint import RankCheckpoints

            self._checkpoint_mgr = RankCheckpoints(self._checkpoint_mgr, run)

    def _checkpoint_save(self, step: int) -> None:
        """Write a checkpoint if the manager is active and due."""
        if self._checkpoint_mgr is None or not self._checkpoint_mgr.should_save(step):
            return
        self._check_steps()
        owner = self._checkpoint_fields if self._checkpoint_fields is not None else self._get_sim()
        if owner is not None:
            writer = self.__dict__.get("_roller_writer")
            if writer is not None:
                # A restart from this checkpoint does not write the rows up to it again.
                writer.commit()
            self._checkpoint_mgr.save(
                owner,
                step=step,
                time=self._time,
                dt=self._dt,
                controls=self._checkpoint_controls(),
                arrays=self._checkpoint_arrays(),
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
        self._restore_checkpoint_arrays(self._checkpoint_mgr.restored_arrays)
        cohesive = self._cohesive_element()
        if cohesive is not None:
            # The checkpoint restored the committed interface history only.
            cohesive.sync_trial_history()
        # Likewise a Law card's committed values: its trial values and diagnostics follow them.
        operators = getattr(self._components, "fe_operators", None)
        mechanical = operators.get("mechanical") if isinstance(operators, Mapping) else None
        sync_law = getattr(
            getattr(mechanical, "integrator", None), "sync_trial_from_committed", None
        )
        if callable(sync_law):
            sync_law()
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

    @property
    def restart_requested(self) -> bool:
        """Whether the configuration restarts this run from a checkpoint."""
        manager = self.__dict__.get("_checkpoint_mgr")
        return manager is not None and manager.restart_requested

    def _start_solver_iteration_csv(self) -> None:
        """Begin ``debug.solver_iteration_csv`` with its header, if configured.

        A strategy calls this in ``initialize``. A restart does nothing there: until its
        checkpoint is accepted the file is the earlier run's (``_begin_resumed_files``).
        """
        if not self.restart_requested:
            self._write_solver_iteration_header()

    def _write_solver_iteration_header(self) -> None:
        path = self.__dict__.get("_solver_diag_path")
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=list(self._solver_diag_fieldnames)).writeheader()

    def _step_diagnostics_path(self) -> Path | None:
        """The configured per-step diagnostics CSV, or ``None``."""
        csv_path = getattr(getattr(self._config, "debug", None), "step_diagnostics_csv", None)
        sim = self._get_sim()
        debug_ns = getattr(sim, "debug", None) if sim is not None else None
        if debug_ns is not None:
            csv_path = getattr(debug_ns, "step_diagnostics_csv", csv_path)
        return self._coerce_csv_path(csv_path)

    def _begin_new_files(self) -> None:
        """Set earlier checkpoints aside and open the files of a run that starts anew."""
        if self._checkpoint_mgr is not None:
            self._checkpoint_mgr.set_aside_later(None)
        paths = [
            self.__dict__.get("_solver_diag_path"),
            self._step_diagnostics_path(),
            self._roller_history_path,
        ]
        restart = getattr(self._config, "restart", None)
        if restart is not None:
            paths.append(restart.checkpoint_directory)
        for path in paths:
            if path is not None:
                self._output_mgr.keep_on_reuse(path)
        self._configure_step_diagnostics()
        self._open_roller_history()

    def _begin_resumed_files(self, step: int) -> None:
        """Take over the files of the earlier run; ``step`` is the first step of this one.

        The output directory and the CSV files are checked first. Until all have passed, nothing
        there is changed, renamed or replaced.
        """
        iterations = self.__dict__.get("_solver_diag_path")
        diagnostics = self._step_diagnostics_path()
        rollers = self._roller_contact()
        files = []
        if iterations is not None:
            # ``step`` is also the one-based number of the checkpoint's step.
            files.append((iterations, self._solver_diag_fieldnames, "step", step))
        if diagnostics is not None:
            files.append((diagnostics, self._step_diag_fieldnames, "time", self._time))
        if rollers is not None:
            from tifem.Sim_managers.strategies._roller_history import roller_history_fields

            fields = roller_history_fields(rollers, self._roller_history_extra_fields())
            files.append((self._roller_history_path, fields, "time", self._time))
        with kept_csv_rows(files) as kept:
            self._output_mgr.resume(step, self._get_mesh())
            if self.parallel_run is not None:
                self.parallel_run.check_resumed_output()
                # What one rank refuses stops all of them before any has changed a file.
                self.parallel_run.status.check()
            self.resumed = True
            if self._checkpoint_mgr is not None:
                self._checkpoint_mgr.set_aside_later(step - 1)
            if self.on_resume is not None:
                self.on_resume()
        if iterations not in kept:
            self._write_solver_iteration_header()
        self._configure_step_diagnostics(append=diagnostics in kept)
        self._open_roller_history(append=self._roller_history_path in kept)

    def _configure_step_diagnostics(self, append: bool = False) -> None:
        """Open the per-step diagnostics CSV, if configured, for the whole run.

        See lesson L031.
        """
        self._step_diag_handle = None
        self._step_diag_writer = None
        self._step_diag_path = path = self._step_diagnostics_path()
        if path is None:
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        self._step_diag_handle = path.open("a" if append else "w", newline="", encoding="utf-8")
        self._step_diag_writer = csv.DictWriter(
            self._step_diag_handle, fieldnames=list(self._step_diag_fieldnames)
        )
        if not append:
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

    def _roller_contact(self) -> Any:
        """The ``RollerContact`` of the run's external loads, or ``None``."""
        from tifem.Sim_managers.strategies._path_following import find_rollers

        rollers = find_rollers(getattr(self._components, "bc_context", None))
        if rollers is None:
            operators = getattr(self._components, "fe_operators", None)
            if isinstance(operators, Mapping):
                rollers = find_rollers(getattr(operators.get("mechanical"), "bc_context", None))
        return rollers

    @property
    def _roller_history_path(self) -> Path:
        return self._output_mgr.directory / "roller_history.csv"

    def _open_roller_history(self, append: bool = False) -> None:
        """Open ``roller_history.csv`` in the output directory when the run has rollers."""
        self._roller_writer = None
        rollers = self._roller_contact()
        if rollers is None:
            return
        from tifem.Sim_managers.strategies._roller_history import RollerHistoryWriter

        self._roller_writer = RollerHistoryWriter(
            self._roller_history_path,
            rollers,
            append=append,
            extra_fields=self._roller_history_extra_fields(),
        )

    def _roller_history_extra_fields(self) -> tuple[str, ...]:
        """Columns a strategy adds after the roller columns (none here)."""
        return ()

    def _roller_history_row(self, result: StepResult) -> dict[str, Any]:
        """Roller history data of an accepted step: ``lam``, ``snapshot``, ``turning`` and
        ``previous_is_limit_point``. Time stepping reads the rollers now; path following
        overrides this with the state read when the step was committed."""
        return {
            "lam": None,
            "snapshot": self._roller_writer.snapshot(),
            "turning": None,
            "previous_is_limit_point": False,
        }

    def _roller_history_every(self) -> int:
        """Accepted steps between two roller history rows: every step here; explicit runs
        override this with ``contact.history_every``."""
        return 1

    def _write_roller_history(self, step: int, result: StepResult, *, first: bool = False) -> None:
        """Hand the accepted step to the roller history (no-op without rollers).

        With a cadence above one only the ``first`` step and multiples of the cadence are
        read; a skipped step is remembered so that ``_finish_roller_history`` can write the
        last step of the run.
        """
        writer = self.__dict__.get("_roller_writer")
        if writer is None:
            return
        every = self._roller_history_every()
        if every > 1 and not first and step % every != 0:
            self._roller_unwritten = (step, result)
            return
        self._roller_unwritten = None
        row = self._roller_history_row(result)
        if row["snapshot"] is None:
            return
        if row["previous_is_limit_point"]:
            writer.mark_limit_point()
        writer.write(
            step=step,
            time=float(result.time),
            lam=row["lam"],
            snapshot=row["snapshot"],
            turning=row["turning"],
            extra=row.get("extra"),
        )

    def _finish_roller_history(self) -> None:
        """Write the last accepted step of a run if the cadence skipped it.

        The fields must still hold that step: nothing has been assembled since.
        """
        pending = self.__dict__.get("_roller_unwritten")
        if pending is not None:
            step, result = pending
            self._write_roller_history(step, result, first=True)

    def _close_roller_history(self) -> Exception | None:
        """Write the held row and close ``roller_history.csv`` if open.

        Never raises: an error is logged and returned, so that the run loop can finish the
        rest of its cleanup and raise it only when the run itself succeeded (it must not
        mask the run's own exception).
        """
        writer = self.__dict__.get("_roller_writer")
        self._roller_writer = None
        self._roller_unwritten = None
        if writer is None:
            return None
        try:
            writer.close()
        except Exception as exc:
            logger.exception("closing roller_history.csv failed")
            return exc
        return None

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
        return self._fixed_step_limit()

    def _takes_fixed_steps(self) -> bool:
        """Whether every step takes the strategy's nominal ``dt`` and the run ends at the end
        time; a route that sizes its own steps or has another budget overrides this."""
        return True

    def _fixed_step_limit(self, resumed_at: int | None = None) -> int | None:
        """Number of the step that ends on the end time in a run of fixed steps, else ``None``
        (``n_steps`` set, or not ``_takes_fixed_steps``).

        ``resumed_at`` is the index of the first step after a restart. A checkpoint on this run's
        own grid (``_on_step_grid``) keeps the count of the uninterrupted run. From any other the
        steps left are counted from the restored time with this run's dt and end on the end time,
        also with ``n_steps``.
        """
        time_cfg = self._config.solver.time
        if not self._takes_fixed_steps():
            return None
        total = float(time_cfg.total)
        if resumed_at is not None and not self._on_step_grid(resumed_at):
            # The restored time is a sum of rounded steps: up to one ulp of error for each.
            drift = resumed_at * math.ulp(total)
            return resumed_at + fixed_step_count(total - self._time, float(self._dt), drift=drift)
        if time_cfg.n_steps is not None:
            return None
        # ``auto`` is ``total / 100`` here, and ``_dt`` is 0 until ``initialize`` sets it.
        auto_dt = self._dt or total / 100
        dt = time_cfg.dt if isinstance(time_cfg.dt, (int, float)) else auto_dt
        return max(1, fixed_step_count(total, float(dt)))

    def _on_step_grid(self, steps: int) -> bool:
        """Whether the current time is, to the bit, the one this run reaches after ``steps`` steps
        of its nominal dt from 0. The run loop sums the time in the same way, and a checkpoint
        stores it exactly."""
        t, dt = 0.0, float(self._dt)
        for _ in range(steps):
            t += dt
        return t == self._time

    def _run_ends(self, step: int, n_steps: int | None, total_time: float) -> bool:
        """Whether the run takes no step ``step``: a stop was requested, the step budget is
        used up, or, without a budget, the end time is reached."""
        if self.__dict__.get("_stop_requested", False):
            return True
        if n_steps is not None:
            return step >= n_steps
        return self._time >= total_time

    def _advance_execution_step(self, step: int) -> StepResult:
        """Advance the step of index ``step``; its one-based number is ``step_count`` during the
        advance and the ``step`` of the result."""
        self._step_count = step + 1
        result = self._advance()
        # Some routes number a step from the count before it, as a direct ``_step`` needs.
        result.step = self._step_count
        return result

    def _finish_execution_step(self) -> None:
        """Finish any shared step controls after local diagnostics and output."""
        return None

    def _check_steps(self) -> None:
        """Raise for a failure of an earlier step that was not read yet.

        Called before the state is written (output, element dump, checkpoint).
        """
        return None

    def _on_ranks(self) -> bool:
        """Whether the run spans several ranks."""
        return self.parallel_run is not None and self.parallel_run.ctx.size > 1

    def _solving(self) -> Any:
        """The context of a solve whose reductions and exchanges the ranks make together."""
        return self.parallel_run.solving() if self._on_ranks() else nullcontext()

    def run_counters(self) -> dict[str, Any]:
        """Run-level counts of experimental step controls, recorded in ``run_metadata.json``."""
        return {}

    def execute(self) -> None:
        """Run the simulation: initialize, optional restart, step loop, output, checkpoints."""
        self.initialize()

        time_cfg = self._config.solver.time
        total_time = time_cfg.total
        n_steps = self._run_step_limit()
        # Not taken from ``n_steps``: a caller may replace that budget with a smaller one, and
        # a run cut short does not end on the end time.
        self._landing_step = self._fixed_step_limit()
        step = 0
        ckpt = self._checkpoint_load()
        if ckpt is not None:
            ckpt_step, ckpt_time, ckpt_dt = ckpt
            step = ckpt_step + 1
            self._time = ckpt_time
            self._step_count = step
            if not self._takes_fixed_steps():
                self._dt = ckpt_dt
            elif not math.isclose(self._dt, ckpt_dt, rel_tol=_STEP_COUNT_RTOL):
                logger.warning(
                    "solver.time (total, dt, n_steps) gives dt=%.6e, the run that wrote the "
                    "checkpoint had dt=%.6e; the steps left are taken with the new dt",
                    self._dt,
                    ckpt_dt,
                )
            self._output_mgr.resume_after(ckpt_time)
            self._landing_step = self._fixed_step_limit(resumed_at=step)
            if self._landing_step is not None:
                n_steps = self._landing_step
            logger.info(
                "Resuming from checkpoint: step=%d, time=%.6e, dt=%.6e",
                ckpt_step,
                ckpt_time,
                self._dt,
            )

        wall_start = _wall_clock()
        progress_at = (wall_start, step)  # (wall, first step not yet in a progress line)
        first_step = step
        completed = False
        try:
            if ckpt is None:
                self._begin_new_files()
            elif not self._run_ends(step, n_steps, total_time):
                self._begin_resumed_files(step)
            if self.parallel_run is not None:
                # A file that one rank could not open, before the exchanges of the first step.
                self.parallel_run.status.check()
            while True:
                if self._run_ends(step, n_steps, total_time):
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
                    self.unconverged_steps.append(int(step))
                    logger.warning(
                        "Step %d did not converge (residual=%.6e, iterations=%d)",
                        step,
                        result.residual_norm,
                        result.iterations,
                    )

                self._write_roller_history(step, result, first=step == first_step)
                # The last accepted step is always written, whatever the output schedule.
                last_step = self._run_ends(step + 1, n_steps, total_time)
                if last_step:
                    # Before its checkpoint: a restart from there writes no row.
                    self._finish_roller_history()
                should_write_output = self._output_mgr.should_write(step, self._time) or last_step
                if should_write_output:
                    self._check_steps()
                if should_write_output and (run := self.parallel_run) is not None:
                    # All ranks must accept the numerical state before a shard publishes it.
                    run.status.check()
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
                        force=last_step,
                    )

                # Element dump at the listed steps only; collection recomputes the
                # tangent so the dump reflects the converged state.
                if self._element_dump_mgr is not None and self._element_dump_mgr.should_write(step):
                    self._check_steps()
                    dump_fields = self._collect_element_dump_fields()
                    self._element_dump_mgr.write_step(
                        step,
                        time=self._time,
                        arrays=dump_fields,
                        dt=result.dt,
                    )

                # Before the checkpoint: ranks agree here on the step and on what sizes the next.
                self._finish_execution_step()
                self._checkpoint_save(step)

                step += 1

            self._finish_roller_history()
            self.finalize()
            logger.info(
                "Simulation complete: %d steps, final time=%.6e",
                step,
                self._time,
            )
            completed = True
        finally:
            self._report_inner_solve_caps(aborted=not completed)
            self._report_gtn_searches(completed=completed)
            roller_error = self._close_roller_history()
            self._close_step_diagnostics()
            output_error = self._close_output()
            if self._element_dump_mgr is not None:
                # close() warns about configured steps that never fired.
                self._element_dump_mgr.close()
            for close_error in (output_error, roller_error):
                if close_error is not None and completed:
                    raise close_error

    def _close_output(self) -> Exception | None:
        """Close the output writer, which raises a failed write that no step has raised yet.

        Never raises, as ``_close_roller_history``: the error is logged and returned.
        """
        try:
            self._output_mgr.close()
        except Exception as exc:
            logger.exception("closing the output failed")
            return exc
        return None
