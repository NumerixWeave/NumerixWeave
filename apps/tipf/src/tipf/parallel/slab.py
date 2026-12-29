"""The x-slab decomposition at run time: partition, admission, halo refresh, step status.

One rank per process. Every rank holds its slab in the same padded storage shape
(:class:`~tipf.grid.slab_grid.SlabGrid`) and updates only its owned planes. Before a stage
reads a field at a neighbouring cell, :class:`SlabHaloExchange` refreshes that field's one
ghost plane per side with full transverse planes, so every transverse offset the 9- and
19-point stencils use, face diagonals included, is present. The exchange runs over a
:mod:`tidist` slab schedule, one per field, built under the x topology (periodic or not) of
the boundary field the step plan names for it; a non-periodic domain edge has no message and
its ghost plane is never read. An exchange can be posted right after the stage that produces
the field and completed before the stage that reads it.

At the end of each step :class:`SlabStepBoundary` runs one collective status check
(:class:`tidist.status.StepStatus`): every rank raises the same exception, or none does.
For a model with an explicit concentration update (KKS) the same check carries the
state-check mask (non-finite fields, c outside [0, 1]; bitwise OR over the ranks) and the
partition Newton's unconverged calls (summed over the ranks).

No full-field host copy happens on a per-step path: :func:`gather_owned` and
:func:`scatter_owned` move owned planes only, through the :mod:`tidist.pack` plane kernels.

No ``from __future__ import annotations``: the kernels below take typed runtime arguments.
"""

import hashlib
import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import taichi as ti

from tidist import pack
from tidist.partition import SlabPartition
from tidist.schedule import ScheduleError
from tipf.grid.slab_grid import global_grid_size
from tipf.parallel.admission import refusal_message, x_slab_refusals
from tipf.parallel.timing import new_phase_timer

_INT32_MAX = 2**31 - 1


class SlabRefused(ValueError):
    """The configuration cannot run as an x-slab; raised on every rank alike."""


def x_periodic(face_codes: tuple[str, ...]) -> bool:
    """Whether a field's x faces (the first two face codes) are periodic."""
    return face_codes[0] == "periodic"


def x_slab_partition(legacy_dict: Mapping[str, Any], size: int, *, periodic: bool) -> SlabPartition:
    """The x-slab partition of the global grid over ``size`` ranks, one ghost plane per side.

    Raises:
        ValueError: (on every rank alike) fewer x planes than ranks.
    """
    halo = (int(legacy_dict["stencil"]) - 1) // 2
    return SlabPartition(global_grid_size(legacy_dict), size, axis=0, halo=halo, periodic=periodic)


def config_fingerprint(config: Any) -> str:
    """A hash of the validated configuration, to check that every rank runs the same one."""
    text = config.model_dump_json()
    return hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()


def admit_x_slab(config: Any, context: Any, *, mechanical_provider: bool) -> None:
    """Refuse, on every rank alike and before any allocation, what x_slab cannot run.

    One ``allgather_object`` of each rank's refusals and config fingerprint. The schema has
    refused a bad config already; this also catches a programmatically injected mechanical
    provider, a config built without validation, and ranks started with different configs.

    Raises:
        SlabRefused: some rank refuses, or the ranks hold different configurations.
    """
    record = {
        "reasons": list(x_slab_refusals(config, mechanical_provider=mechanical_provider)),
        "fingerprint": config_fingerprint(config),
    }
    gathered = context.transport.allgather_object(record)
    fingerprints = {item["fingerprint"] for item in gathered}
    if len(fingerprints) != 1:
        by_rank = ", ".join(f"rank {r}: {item['fingerprint']}" for r, item in enumerate(gathered))
        raise SlabRefused(f"the ranks were started with different configurations ({by_rank}).")
    reasons: list[str] = []
    for item in gathered:
        reasons.extend(r for r in item["reasons"] if r not in reasons)
    if reasons:
        raise SlabRefused(refusal_message(tuple(reasons)))


def owned_shape(field: Any, grid: Any) -> tuple[int, ...]:
    """Shape of the owned block of ``field``: ``(owned_count, *other axes, *components)``.

    The other axes are the field's own after x: the transverse grid axes, then any extra
    axis a field carries past the grid (``D_phi_i`` has one per phase).
    """
    return (grid.owned_count, *tuple(field.shape)[1:], *pack.component_shape(field))


def gather_owned(field: Any, grid: Any) -> np.ndarray:
    """Copy the owned planes of a slab field into a new host array of :func:`owned_shape`."""
    shape = owned_shape(field, grid)
    buffer = np.empty(math.prod(shape), dtype=pack.field_dtype(field))
    pack.gather_planes(field, 0, grid.owned_storage[0], grid.owned_count, buffer, 0)
    return buffer.reshape(shape)


def scatter_owned(field: Any, grid: Any, values: np.ndarray) -> None:
    """Overwrite the owned planes of a slab field from a host array of :func:`owned_shape`.

    Raises:
        ValueError: ``values`` has the wrong shape.
    """
    shape = owned_shape(field, grid)
    values = np.asarray(values)
    if values.shape != shape:
        raise ValueError(f"owned block has shape {shape}, got {values.shape}.")
    buffer = np.ascontiguousarray(values, dtype=pack.field_dtype(field)).reshape(-1)
    pack.scatter_planes(field, 0, grid.owned_storage[0], grid.owned_count, buffer, 0)


def check_basis_capacity(solver: str, max_restart: int, dims: tuple[int, ...]) -> None:
    """Refuse a Krylov basis whose entries leave the int32 index range of Taichi's kernels.

    Vector layouts, and FGMRES for every layout, keep the basis in one field over
    ``(max_restart + 1, *dims)``. ``dims`` is the solver layout, the same on every rank, so
    every rank refuses alike. Call it before anything is allocated.

    Raises:
        ValueError: ``(max_restart + 1) * prod(dims)`` exceeds ``2**31 - 1``.
    """
    points = math.prod(int(n) for n in dims)
    entries = (int(max_restart) + 1) * points
    if entries > _INT32_MAX:
        raise ValueError(
            f"{solver}: a Krylov basis of {int(max_restart) + 1} vectors on {points} points per "
            f"rank has {entries} entries, beyond the int32 index range of Taichi kernels; use "
            "more ranks."
        )


def layout_fields(owner: Any, dims: tuple[int, ...], prefix: str) -> list[tuple[str, Any, str]]:
    """``(prefix.attribute, field, "owned")`` of every field ``owner`` holds on the layout ``dims``.

    Covers fields of shape ``dims`` and Krylov bases with one leading axis before it.
    """
    dims = tuple(dims)
    return [
        (f"{prefix}.{attr}", value, "owned")
        for attr, value in sorted(vars(owner).items())
        if isinstance(value, ti.Field) and dims in (tuple(value.shape), tuple(value.shape)[1:])
    ]


def buffer_records(grid: Any, named: Iterable[tuple[str, Any, str]]) -> list[dict[str, Any]]:
    """Allocation records of solver buffers, one per field; a field named twice is counted once.

    ``named`` holds ``(name, field, layout)`` with ``layout`` ``"owned"`` or ``"storage"``.
    ``elements`` counts components; ``int32_ok`` is about the points of the field's index
    range. Counts are Python integers, so they cannot overflow.
    """
    records = []
    seen: set[int] = set()
    for name, field, layout in named:
        if id(field) in seen:
            continue
        seen.add(id(field))
        shape = [int(n) for n in field.shape]
        components = math.prod(pack.component_shape(field))
        dtype = np.dtype(pack.field_dtype(field))
        elements = math.prod(shape) * components
        records.append(
            {
                "field": name,
                "kind": "field",
                "layout": layout,
                "shape": shape,
                "components": components,
                "dtype": str(dtype),
                "owned_planes": [grid.owned_start, grid.owned_stop],
                "elements": elements,
                "bytes": elements * dtype.itemsize,
                "int32_ok": math.prod(shape) <= _INT32_MAX,
            }
        )
    return records


def owned_slice(grid: Any) -> slice:
    """Global x slice of the rank's owned planes."""
    return slice(grid.owned_start, grid.owned_stop)


class SlabHaloExchange:
    """Refreshes the ghost planes of named slab fields, each bound as a
    :class:`tidist.field.DistributedField` with a schedule of its own, labelled with the
    field's name in the context's schedule records and profiles.

    Construction is collective: every rank binds the same fields in the same (sorted) order.
    Each field's layout (:meth:`~tipf.grid.slab_grid.SlabGrid.layout`) has the x periodicity
    of the face codes given for it, taken from the compiled boundary plan of the field whose
    topology it follows, so fields with different topologies never share a schedule. A
    field with axes past the grid's (``D_phi_i``) has those axes appended, never cut. Its
    :class:`~tidist.field.Footprint` reads ``depths[name]`` ghost planes (by default the
    grid's halo); a slab exchange moves the whole halo, so the depth must be the halo. Every
    field gets its schedule from its own :class:`~tidist.field.SchedulePool` slot, since a
    field posted early may overlap the exchange of any other.

    :meth:`refresh` makes a field's ghost planes current: it completes the exchange
    :meth:`start` posted for the field, or runs one now. A failure inside an exchange ends
    the job (:func:`tidist.status.abort_entered_exchange`; on one rank it is raised), since
    a peer may be waiting in it.

    With ``check=True`` (``parallel.check_halos``) the ghost and padding planes of a field are
    filled with NaN before each exchange, and each message carries tidist's sequence word. A
    plane the exchange does not overwrite then stays NaN, and any stencil read of it turns an
    owned value non-finite, which :class:`SlabStepBoundary` reports at the end of the step.
    tidist's own check mode poisons only the planes an exchange receives; this one also
    covers the ghost planes beyond a bounded domain edge and the padding.

    With ``NW_TIPF_TIMING`` set, :attr:`timer` is a :class:`~tipf.parallel.timing.PhaseTimer`
    charging :meth:`start` to ``post``, the completion of a started exchange to ``complete``
    and a blocking :meth:`refresh` to ``refresh``; otherwise it is ``None``.

    Args:
        context: the :class:`tidist.DistributedContext`.
        grid: the rank's :class:`~tipf.grid.slab_grid.SlabGrid`.
        fields: boundary field name -> slab field.
        face_codes: field name -> the compiled face codes (``x_min`` first) of the topology
            the field follows.
        check: debug mode, see above.
        depths: field name -> ghost planes its readers need, an int >= 1; a field not named
            reads the grid's halo.

    Raises:
        ValueError: (before any binding) a depth that is not an int >= 1, or names a field
            that is not exchanged.
    """

    def __init__(
        self,
        context: Any,
        grid: Any,
        fields: Mapping[str, Any],
        face_codes: Mapping[str, tuple[str, ...]],
        *,
        check: bool = False,
        depths: Mapping[str, int] | None = None,
    ) -> None:
        from tidist.field import DistributedField, Footprint, SchedulePool

        self._grid = grid
        self._fields = dict(fields)
        self._check = bool(check)
        depths = dict(depths or {})
        unknown = sorted(set(depths) - set(self._fields))
        if unknown:
            raise ValueError(f"depths name fields that are not exchanged: {unknown}.")
        bad = {
            name: depth
            for name, depth in depths.items()
            if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1
        }
        if bad:
            raise ValueError(f"depths must be ints >= 1 (ghost planes read); got {bad}.")
        self._schedules: dict[str, Any] = {}
        self._bound: dict[str, Any] = {}
        self._pending: dict[str, Any] = {}
        self.refreshes = 0
        self.timer = new_phase_timer()
        pool = SchedulePool(context)
        for name in sorted(self._fields):
            field = self._fields[name]
            bound = DistributedField.bind(
                field,
                grid.layout(field, periodic=x_periodic(tuple(face_codes[name]))),
                schedule=pool.reserve(name),
                footprint=Footprint(depth=depths.get(name, grid.halo)),
                check=self._check,
                name=name,
            )
            self._bound[name] = bound
            self._schedules[name] = bound.schedule

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._fields))

    @property
    def check(self) -> bool:
        return self._check

    def schedule(self, name: str) -> Any:
        """The :class:`tidist.schedule.ExchangeSchedule` of field ``name``."""
        return self._schedules[name]

    def distributed_field(self, name: str) -> Any:
        """The :class:`tidist.field.DistributedField` of field ``name``."""
        return self._bound[name]

    def start(self, name: str) -> None:
        """Pack the owned boundary planes of field ``name`` and post them (collective).

        Until :meth:`refresh` completes it, the field's owned planes must not change and its
        ghost planes must not be read.

        Raises:
            KeyError: ``name`` is not an exchanged field.
            tidist.schedule.ScheduleError: an exchange of the field is already in flight.
        """
        bound = self._bound[name]
        if name in self._pending:
            raise ScheduleError(f"{name}: an exchange of the field is already in flight")
        timer = self.timer
        started = timer.begin() if timer is not None else 0.0
        if self._check:
            poison_ghost_planes(self._fields[name], self._grid)
        self._pending[name] = bound.begin_refresh()
        if timer is not None:
            timer.end("post", started)

    def refresh(self, name: str) -> None:
        """Make the ghost planes of field ``name`` current (collective).

        Completes the exchange :meth:`start` posted, or exchanges the field now.

        Raises:
            KeyError: ``name`` is not an exchanged field.
        """
        bound = self._bound[name]
        timer = self.timer
        started = timer.begin() if timer is not None else 0.0
        pending = self._pending.pop(name, None)
        if pending is not None:
            bound.finish_refresh(pending)
            phase = "complete"
        else:
            if self._check:
                poison_ghost_planes(self._fields[name], self._grid)
            bound.refresh()
            phase = "refresh"
        if timer is not None:
            timer.end(phase, started)
        self.refreshes += 1

    def in_flight(self) -> tuple[str, ...]:
        """Fields whose exchange was started and not completed yet, in sorted order."""
        return tuple(name for name in self.field_names if name in self._pending)

    def refresh_all(self) -> None:
        """Refresh every exchanged field, in sorted order."""
        for name in self.field_names:
            self.refresh(name)

    def bytes_per_refresh(self) -> dict[str, dict[str, int]]:
        """Bytes this rank sends and receives in one refresh of each field (payload only)."""
        result = {}
        for name, schedule in self._schedules.items():
            itemsize = np.dtype(schedule.plan.dtype).itemsize
            passes = schedule.plan.passes["refresh"]
            result[name] = {
                "sent": sum(t.elements for t in passes.sends) * itemsize,
                "received": sum(t.elements for t in passes.recvs) * itemsize,
            }
        return result


@ti.kernel
def _poison_outside_owned(field: ti.template(), x_lo: ti.i32, x_hi: ti.i32, value: ti.f64):
    for I in ti.grouped(field):
        if I[0] < x_lo or I[0] >= x_hi:
            field[I] = field[I] * 0 + value


def poison_ghost_planes(field: Any, grid: Any) -> None:
    """Fill every storage plane outside the owned range of a slab field with NaN."""
    lo, hi = grid.owned_storage
    _poison_outside_owned(field, lo, hi, math.nan)


@ti.func
def _nonfinite(x, is_f64: ti.template()):
    # Exponent bits all set = inf or NaN; robust under fast-math, unlike x != x.
    bad = False
    if ti.static(is_f64):
        bad = (ti.bit_cast(x, ti.u64) >> 52) & 0x7FF == 0x7FF
    else:
        bad = (ti.bit_cast(x, ti.u32) >> 23) & 0xFF == 0xFF
    return bad


@ti.kernel
def _count_nonfinite_owned(
    field: ti.template(), x_lo: ti.i32, x_hi: ti.i32, n: ti.template(), is_f64: ti.template()
) -> ti.i32:
    bad = 0
    for I in ti.grouped(field):
        if I[0] >= x_lo and I[0] < x_hi:
            if ti.static(n == 0):
                if _nonfinite(field[I], is_f64):
                    bad += 1
            else:
                for c in ti.static(range(n)):
                    if _nonfinite(field[I][c], is_f64):
                        bad += 1
    return bad


def count_nonfinite_owned(field: Any, grid: Any) -> int:
    """Number of non-finite owned values of a scalar or vector slab field."""
    components = pack.component_shape(field)
    if len(components) > 1:
        raise TypeError("count_nonfinite_owned takes scalar or vector fields.")
    n = components[0] if components else 0
    is_f64 = pack.field_dtype(field) == np.float64
    lo, hi = grid.owned_storage
    return int(_count_nonfinite_owned(field, lo, hi, n, is_f64))


#: Linear-solve outcomes that must agree across the ranks of an IMEX step.
_LINEAR_SCALARS = ("linear_status", "linear_iters")


class SlabStepBoundary:
    """The collective status check that ends every step of a slab run.

    One :meth:`tidist.status.StepStatus.check` per step, after the last post-advance stage
    and before any output. Its record carries:

    - failures recorded during the step on one rank (``status.fail``): a ``dt`` above the
      explicit concentration limit (kind ``value``, raised as ``ValueError``) or any other
      error (kind ``error``);
    - for a ``model`` with an explicit concentration update (one with
      ``nonfinite_state_mask``, i.e. KKS), the mask of its state checks (inf/NaN per field,
      c outside [0, 1]) over the owned cells, OR-reduced (one MAX scalar per check), and the
      partition Newton's unconverged calls during the step, summed. A non-zero mask raises the
      serial guard's ``FloatingPointError`` on every rank, naming the first failed check over
      all ranks and the global unconverged count;
    - in check mode, the non-finite owned values of the watched fields (failure kind
      ``nonfinite``) and ``dt`` as a global MIN and MAX, which must agree bit for bit;
    - with ``linear_solve`` (an IMEX run), the step's linear-solve status and iteration
      count as a global MIN and MAX each (:meth:`record_linear_solve`). Every reduction of
      the solve is global, so both are the same on every rank; a disagreement raises
      ``RuntimeError`` on every rank, and so does a non-converged solve, with the serial
      integrator's message.

    Args:
        context: the :class:`tidist.DistributedContext`.
        grid: the rank's :class:`~tipf.grid.slab_grid.SlabGrid`.
        fields: name -> slab field checked for non-finite owned values in check mode.
        dt_field: the model's 0-D ``dt`` field.
        check: ``parallel.check_halos``.
        model: the model, for the explicit-concentration scan; ``None`` skips it.
        linear_solve: carry the linear-solve agreement scalars (IMEX).
        strategy: the strategy's name in the state check's error message.
    """

    def __init__(
        self,
        context: Any,
        grid: Any,
        fields: Mapping[str, Any],
        dt_field: Any,
        *,
        check: bool = False,
        model: Any = None,
        linear_solve: bool = False,
        strategy: str = "ExplicitFDStrategy",
    ) -> None:
        self._strategy_name = str(strategy)
        self._grid = grid
        self._fields = dict(fields)
        self._dt = dt_field
        self._check = bool(check)
        self._model = model if callable(getattr(model, "nonfinite_state_mask", None)) else None
        scalars = {"dt_min": "min", "dt_max": "max"}
        self._state_names: tuple[str, ...] = ()
        if self._model is not None:
            self._state_names = tuple(self._model.state_fields_of_mask(-1))
            scalars.update({f"nonfinite.{name}": "max" for name in self._state_names})
            scalars["newton_unconverged"] = "sum"
            self._newton_seen = self._newton_count()
        self._linear_solve = bool(linear_solve)
        if self._linear_solve:
            for name in _LINEAR_SCALARS:
                scalars[f"{name}_min"] = "min"
                scalars[f"{name}_max"] = "max"
        self._status = context.status.step_status(
            failures={"error": RuntimeError, "value": ValueError, "nonfinite": FloatingPointError},
            scalars=scalars,
        )
        self.checks = 0
        #: Partition Newton calls that ended unconverged on any rank since construction.
        self.newton_unconverged = 0

    @property
    def status(self) -> Any:
        """The underlying :class:`tidist.status.StepStatus`, for recording rank-local failures."""
        return self._status

    def record_linear_solve(self, result: Any) -> None:
        """Record this rank's linear-solve outcome of the step (local).

        ``result`` is an :class:`~tipf.integrators.imex.IMEXStepResult`. A nonzero status
        records a failure (kind ``error``) carrying the serial integrator's message.

        Raises:
            ValueError: the boundary was built without ``linear_solve``.
        """
        if not self._linear_solve:
            raise ValueError("this step boundary was built without linear_solve=True.")
        status = self._status
        for name, value in zip(
            _LINEAR_SCALARS, (result.linear_status, result.linear_iters), strict=True
        ):
            status.contribute(f"{name}_min", float(value))
            status.contribute(f"{name}_max", float(value))
        if not result.converged:
            from tipf.integrators.imex import nonconvergence_message

            status.fail(nonconvergence_message(result), kind="error")

    def _newton_count(self) -> int:
        count = getattr(self._model, "partition_nonconverged_count", None)
        return int(count()) if callable(count) else 0

    def check(self, step_index: int) -> dict[str, float]:
        """Fold every rank's record for step ``step_index``; raise on every rank on failure."""
        status = self._status
        if self._check:
            bad = [name for name, f in self._fields.items() if count_nonfinite_owned(f, self._grid)]
            if bad:
                status.fail(
                    f"step {step_index}: non-finite owned values in {', '.join(bad)}",
                    kind="nonfinite",
                )
            dt = float(self._dt[None])
            status.contribute("dt_min", dt)
            status.contribute("dt_max", dt)
        if self._model is not None:
            mask = self._model.nonfinite_state_mask()
            for bit, name in enumerate(self._state_names):
                status.contribute(f"nonfinite.{name}", float(bool(mask & (1 << bit))))
            # The model's counter is int32 and may wrap. Its difference modulo 2**32 is exact
            # while one step adds fewer than 2**32 unconverged calls on a rank, and so is its f64
            # sum over ranks. An implicit step solves the partition in every residual evaluation,
            # so only a step in which most cells of a very large slab fail hundreds of times could
            # report too few. The count is reported, never acted on.
            now = self._newton_count()
            status.contribute("newton_unconverged", float((now - self._newton_seen) % 2**32))
            self._newton_seen = now
        folded = status.check()
        self.checks += 1
        # Every value below is global, so every rank takes the same branches.
        if self._model is not None:
            self.newton_unconverged += int(folded["newton_unconverged"])
            bad_state = tuple(n for n in self._state_names if folded[f"nonfinite.{n}"] > 0.0)
            if bad_state:
                from tipf.Sim_managers.strategies.guards import nonfinite_state_error

                raise nonfinite_state_error(
                    bad_state, step_index, self._strategy_name, self.newton_unconverged
                )
        if self._linear_solve:
            for name in _LINEAR_SCALARS:
                low, high = folded[f"{name}_min"], folded[f"{name}_max"]
                if low != high:
                    raise RuntimeError(
                        f"step {step_index}: the linear solve's {name} differs across ranks "
                        f"(min {low!r}, max {high!r})."
                    )
        if self._check and folded["dt_min"] != folded["dt_max"]:
            raise RuntimeError(
                f"step {step_index}: dt differs across ranks "
                f"(min {folded['dt_min']!r}, max {folded['dt_max']!r})."
            )
        return folded


def agree_on_dt(context: Any, dt_field: Any) -> float:
    """Set ``dt`` to its global minimum over the ranks and return it (collective).

    The binary model derives ``dt`` from global constants only, so every rank computes the
    same value already; the reduction makes the agreement explicit and survives a model whose
    candidate depends on local data.
    """
    return agree_on_timestep(context, {"dt": dt_field})["dt"]


def agree_on_timestep(context: Any, fields: Mapping[str, Any]) -> dict[str, float]:
    """Set each 0-D step-limit field to its global minimum over the ranks (one collective).

    ``fields`` maps a name to a 0-D field, for example the model's ``timestep_fields()``:
    KKS reduces its ``dt`` (the MIN of ``time_step / t_f`` and the phase and concentration
    limits over the rank's cells) together with ``dt_c``. Every value is in the model's time
    units and the field's dtype, so the MIN of the stored values is exact and the
    working-dtype comparison ``dt <= dt_c`` gives the same answer on every rank. Returns the
    global values by name.
    """
    names = sorted(fields)
    local = tuple(float(fields[name][None]) for name in names)
    folded = context.reductions.min_floats(local)
    for name, mine, value in zip(names, local, folded, strict=True):
        if value != mine:
            fields[name][None] = value
    return dict(zip(names, folded, strict=True))


def global_kks_diagnostics(
    context: Any, model: Any, *, local: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Species inventory, energy and simplex error of the whole grid (collective).

    Sums the owned inventories and energies (``KKSModel.owned_diagnostics``, or ``local``
    when the caller computed them already) over the ranks in rank order and takes the MAX of
    the simplex error: two host reductions, the same values on every rank. On closed
    (Neumann or periodic) concentration faces the inventory is conserved; a Dirichlet face
    is a reservoir and moves it. An x-slab run records them at every field dump
    (:class:`tipf.parallel.output.SlabShardWriter`).
    """
    if local is None:
        local = model.owned_diagnostics()
    sums = context.reductions.sum_floats((*local["inventory"], local["energy"]))
    (simplex,) = context.reductions.max_floats((local["simplex_error"],))
    species = len(local["inventory"])
    return {
        "inventory": tuple(sums[:species]),
        "energy": sums[species],
        "simplex_error": simplex,
    }


__all__ = [
    "SlabHaloExchange",
    "SlabRefused",
    "SlabStepBoundary",
    "admit_x_slab",
    "agree_on_dt",
    "agree_on_timestep",
    "buffer_records",
    "check_basis_capacity",
    "config_fingerprint",
    "count_nonfinite_owned",
    "gather_owned",
    "global_kks_diagnostics",
    "layout_fields",
    "owned_shape",
    "owned_slice",
    "poison_ghost_planes",
    "scatter_owned",
    "x_periodic",
    "x_slab_partition",
]
