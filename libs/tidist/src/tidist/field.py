"""Distributed fields: a borrowed storage bound to its layout and a pooled exchange schedule.

:meth:`DistributedField.bind` ties one field's storage (a Taichi field, kept as it is; kernels
keep receiving the raw field) to its :class:`~tidist.layout.FieldLayout`, a declared
:class:`Footprint` and an :class:`~tidist.schedule.ExchangeSchedule`. Everything a call needs
is resolved at binding: the schedule's pre-validated field entry
(:class:`~tidist.schedule.FieldExchange`), the bytes each pass moves and the reusable
:class:`Pending` records. A refresh or assembly then runs the resolved operation directly:
no lookup by name, no validation of the field and no new records.

Operations
    ``refresh`` overwrites the ghosts from their owners. ``begin_refresh`` and
    ``finish_refresh`` split it: the owned values are packed into the staging buffer when the
    refresh begins, so the values sent are that snapshot even if the owned entries change
    before it finishes; the ghosts receive the values only in ``finish_refresh``, which must
    come before anything reads them. ``assemble`` adds each ghost's partial contribution into
    its owner once, in ascending sharer rank; the owner's own partial is its starting value,
    and the ghosts keep their partials (they are stale afterwards). ``publish=True`` then
    copies the completed owner values to every sharer. The ``*_host`` variants do the same
    on a NumPy array of shape ``(*field_shape, *components)``.

Host arrays and peers
    The host methods validate their array (shape, dtype, writeable) on the calling rank and
    refuse an invalid one before they communicate. A rank whose array alone is invalid would
    then leave its peers inside the exchange. Where the ranks can hold different arrays, call
    :meth:`DistributedField.check_host` before the collective point that precedes the
    exchange (a :meth:`~tidist.status.StepStatus.check`, with the refusal recorded by
    :meth:`~tidist.status.StepStatus.fail`), so every rank raises the same failure there.

One assembly per set of partials
    After an assembly the owned entries hold the sum, and on ghosts either stale partials or
    the published sum; after a refresh every entry holds its owner's value. Submitting that
    as partials would add the remote contributions a second time. So every set of partials
    is declared with :meth:`DistributedField.prepare_assembly` and summed once: the
    preparation is consumed by exactly one assembly, through the field path
    (:meth:`~DistributedField.assemble`) or the host path
    (:meth:`~DistributedField.assemble_host`), given its record. Only the first assembly
    after binding may run unprepared. Any assembly or refresh (of the storage or of a host
    array) ends the set, and while a preparation is open the field refuses every other
    exchange, so prepared partials cannot be overwritten by a refresh before they are
    summed. Nothing is consumed by a call that is refused.

Failures
    With a :class:`~tidist.status.StepStatus` (given to the pool, or to :meth:`~DistributedField.bind`
    for a borrowed schedule), :meth:`DistributedField.prepare_assembly` is the collective
    promise of the next assembly and :meth:`DistributedField.assemble` enters it (see
    "Promised exchanges" in :mod:`tidist.status`; the status is built with
    ``promises=True``). The ranks agree on what is promised: the field's name (the same on
    every rank and unique on its schedule, checked at binding), its schedule, the operation
    and the publication flag go into the promise key. Between the two no other exchange of a
    field on that status may run: a rank that failed in between would replay the promised
    assembly while its peers waited in the other exchange. Once a rank is inside any
    exchange, an exception ends the job (:func:`tidist.status.abort_entered_exchange`); on one
    rank it is raised. The operations themselves run no status collective, so an operator
    application (a Krylov matvec, say) costs only its data exchanges.

Binding is collective
    :meth:`DistributedField.bind` runs one gather on every rank (a cold pooled binding adds
    the build's validation gather). Everything a rank can get wrong locally (a storage,
    footprint, status or schedule that does not fit its layout, a name already bound to the
    pool or schedule, an unreadable layout) travels in that gather, and every rank raises
    the error of the lowest failing rank. The ranks must also agree on the field's name, on
    borrowing or pooling, on the check mode, on whether the field is exchanged, on the layout
    kind, on the status (none, or with or without promises) and on the schedule they use: a
    borrowed schedule, or a pooled one found on every rank, must be the same schedule, built
    for the current assignment of mesh pieces to ranks; otherwise every rank raises the same
    :class:`~tidist.schedule.ScheduleError`. A pooled schedule found on some ranks only is
    built again on all. A rank that cannot take part in the gather, or fails to finish its
    binding after it, ends the job (:func:`tidist.status.abort_entered_exchange`): its peers
    would otherwise wait in the gather, or hold a field their peer does not. Every rank must
    therefore bind the same fields, in the same order. A ``schedule`` argument that is no
    pool, slot or schedule is refused before any gather, as there is no transport to gather
    over.

Schedule pooling
    A :class:`SchedulePool` keeps one schedule per layout key (the partition or mesh piece,
    the dtype, the component shape, trailing grid axes and the topology) and check mode.
    Fields that are exchanged one after another borrow the same schedule and its staging
    buffers. A schedule carries one exchange at a time, so fields whose split refreshes
    overlap need separate schedules: bind them through :meth:`SchedulePool.reserve` slots. A
    pool hit, and a schedule given to :meth:`~DistributedField.bind` directly, are checked
    against the layout's transfer signature (the peer rank, count, global IDs and, for mesh
    pieces, the local rows of every message), its rank and size: a periodic schedule cannot
    stand in for a bounded field, nor one mesh piece's schedule for another's. The fields of
    one pool, and of one schedule, have distinct names, since a promised assembly is named
    by its field's name and schedule.

Footprints
    The footprint is a declaration; it does not change the schedule. A slab exchange moves
    the whole halo, so a slab footprint reads either no ghost layer or all of them
    (``depth`` 0 or the halo). A footprint that needs no exchange (``depth=0`` and no
    assembly) builds no schedule.

Check mode
    With ``check=True`` the schedule carries the debug sequence word and the entries a
    refresh receives are filled with NaN (the most negative integer for integer fields)
    before each refresh, so an entry the exchange fails to deliver stays visibly wrong.
    Owned entries, ghost planes beyond a bounded domain edge and slab padding are never
    written by a refresh or by the poisoning.

Replacing schedule methods
    A test that replaces an exchange method on the schedule object after binding (for fault
    injection), or a :mod:`tidist.pack` kernel, calls :meth:`DistributedField.rebind` to make
    the field use it: the field resolves its operations at binding, and a replaced
    ``refresh``, ``assemble``, ``start``, ``finish``, ``poison``, ``refresh_ghosts`` or
    ``reduce_to_owners`` on the schedule instance then takes the place of the resolved one.
    The field path launches the Taichi kernels ``tidist.pack._gather_rows``,
    ``_scatter_rows``, ``_add_rows_csr``, ``_gather_planes`` and ``_scatter_planes``
    directly; replacing the public wrappers (``tidist.pack.gather_rows`` and the like)
    affects only the schedule's own methods and the host path.

Counters
    Every field counts its own calls, the bytes they moved to and from other ranks and the
    host time spent in them, also when it shares its schedule with other fields
    (:meth:`DistributedField.counters`). The bytes are the elements of every message to or
    from another rank, debug sequence words included, times the item size; local copies to
    the rank itself are not counted. The schedule's own profile, when profiling is on, covers
    all its fields together.
"""

from __future__ import annotations

import functools
import hashlib
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .layout import plan_signature
from .partition import rank_of_labels
from .schedule import ASSEMBLE, REFRESH, ExchangeSchedule, ScheduleError, _traffic
from .status import abort_entered_exchange

__all__ = [
    "DistributedField",
    "Footprint",
    "Pending",
    "SchedulePool",
    "ScheduleSlot",
]

_OVERRIDABLE = (
    "refresh",
    "assemble",
    "start",
    "finish",
    "poison",
    "refresh_ghosts",
    "reduce_to_owners",
    "poison_host",
)


@dataclass(frozen=True)
class Footprint:
    """What an operator reads from and adds into other ranks' entries of one field.

    Attributes:
        depth: ghost layers the operator reads: 0 or the halo for a slab layout (its
            exchange moves the whole halo), 0 or 1 for a node layout. 0 declares that
            nothing is read across ranks; such a field refuses a refresh.
        assemble: the operator writes partial contributions on ghost entries that must be
            summed into their owners (node layouts only).
    """

    depth: int = 1
    assemble: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.depth, bool) or not isinstance(self.depth, int) or self.depth < 0:
            raise ValueError(f"footprint depth must be a non-negative int, got {self.depth!r}")
        if not isinstance(self.assemble, bool):
            raise ValueError(f"footprint assemble must be a bool, got {self.assemble!r}")

    @property
    def exchanges(self) -> bool:
        """Whether the footprint needs any exchange."""
        return self.depth > 0 or self.assemble


class Pending:
    """The record of one started or promised exchange of a field; reused for every call.

    Attributes:
        field: the field the record belongs to.
        operation: ``"refresh"`` or ``"assembly"``.
        publish: for an assembly, whether its owner values are published afterwards.
        active: whether the exchange is started (refresh) or promised (assembly) and not yet
            finished or entered.
    """

    __slots__ = ("active", "field", "operation", "publish")

    def __init__(self, field: DistributedField, operation: str) -> None:
        self.field = field
        self.operation = operation
        self.publish = False
        self.active = False

    def __repr__(self) -> str:
        state = "active" if self.active else "idle"
        return f"Pending({self.field.name!r}, {self.operation}, {state})"


@dataclass(frozen=True)
class ScheduleSlot:
    """A named slot of a :class:`SchedulePool`: fields bound through it get their own
    schedules, apart from the pool's shared ones and from other slots."""

    pool: SchedulePool
    name: str


class SchedulePool:
    """Schedules shared by the fields bound through it; see "Schedule pooling" above.

    Args:
        context: the :class:`~tidist.context.DistributedContext`; schedules are built through
            its ``schedules`` factory, so they appear in its records and profiles.
        status: an optional :class:`~tidist.status.StepStatus` the bound fields report
            through.
    """

    def __init__(self, context: Any, *, status: Any = None) -> None:
        self.context = context
        self.status = status
        self._schedules: dict[tuple[Any, ...], ExchangeSchedule] = {}
        self._names: set[str] = set()
        self._bound = 0

    def reserve(self, name: str) -> ScheduleSlot:
        """A slot whose fields get schedules (and staging buffers) of their own."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"a slot name must be a non-empty string, got {name!r}")
        return ScheduleSlot(self, name)

    def __len__(self) -> int:
        return len(self._schedules)


class DistributedField:
    """A field's storage bound to its layout and exchange schedule; see the module docstring.

    Build it with :meth:`bind`. Attributes ``storage``, ``layout``, ``footprint``,
    ``schedule`` (``None`` when the footprint needs no exchange), ``status``, ``check`` and
    ``name`` are fixed at binding.
    """

    def __init__(self) -> None:
        raise TypeError("use DistributedField.bind(...)")

    @classmethod
    def bind(
        cls,
        storage: Any,
        layout: Any,
        *,
        schedule: SchedulePool | ScheduleSlot | ExchangeSchedule,
        footprint: Footprint,
        check: bool = False,
        name: str | None = None,
        status: Any = None,
        timeout: float | None = None,
    ) -> DistributedField:
        """Bind ``storage`` (borrowed, not copied) to ``layout`` and a schedule (collective).

        Args:
            storage: the Taichi field holding the rank's entries, of the layout's storage
                shape, dtype and components; ``None`` for a field exchanged through the host
                methods only.
            layout: the field's :class:`~tidist.layout.FieldLayout`.
            schedule: a :class:`SchedulePool` (borrow its shared schedule), one of its
                :meth:`~SchedulePool.reserve` slots, or an existing schedule of the same
                layout to borrow directly.
            footprint: what the field's operators read and add across ranks.
            check: debug mode, see "Check mode" above.
            name: the field's name, the same on every rank; by default the pool's (or the
                schedule's) count of bound fields.
            status: the :class:`~tidist.status.StepStatus` of a borrowed schedule; a pool
                gives its own.
            timeout: timeout of the binding gather and of a schedule build.

        Raises:
            ValueError: the footprint or status does not fit the layout, or the name is
                already bound to the pool or schedule.
            TypeError: ``schedule`` is none of the accepted kinds (local, before any
                gather), or the footprint is not a :class:`Footprint`.
            ScheduleError: the storage or a given or pooled schedule does not fit the
                layout, anything else failed while this rank prepared its binding, or the
                ranks disagree on how they bind (see "Binding is collective").
            Every rank raises the error of the lowest rank that could not bind.
        """
        self = object.__new__(cls)
        self.storage = storage
        self.layout = layout
        self.footprint = footprint
        self.check = bool(check)
        pool: SchedulePool | None = None
        slot: str | None = None
        borrowed: ExchangeSchedule | None = None
        if isinstance(schedule, ExchangeSchedule):
            borrowed = schedule
            transport = schedule.transport
        elif isinstance(schedule, SchedulePool):
            pool = schedule
            transport = pool.context.transport
        elif isinstance(schedule, ScheduleSlot) and isinstance(schedule.pool, SchedulePool):
            pool, slot = schedule.pool, schedule.name
            transport = pool.context.transport
        else:
            # Without a pool or schedule there is no transport to gather over. Every rank of
            # a program that binds the same way passes the same wrong argument and raises.
            raise TypeError(
                "schedule must be a SchedulePool, a ScheduleSlot or an ExchangeSchedule, got "
                f"{type(schedule).__name__}"
            )
        if pool is not None:
            pool._bound += 1
            default_name = f"field{pool._bound}"
        else:
            count = getattr(borrowed, "_tidist_bound_fields", 0) + 1
            borrowed._tidist_bound_fields = count
            default_name = f"schedule{borrowed.schedule_id}-field{count}"
        self.name = str(name) if name is not None else default_name
        self.pool = pool
        self.status = status if status is not None else getattr(pool, "status", None)
        mine: dict[str, Any] = {
            "error": None,
            "name": self.name,
            "mode": "borrowed" if borrowed is not None else "pool",
            "check": self.check,
        }
        key = None
        selected: ExchangeSchedule | None = None
        try:
            # Everything that can fail on one rank runs here and travels in the gather, so
            # that no rank raises while its peers wait.
            if status is not None and pool is not None and pool.status not in (None, status):
                raise ValueError("the field's status differs from its pool's")
            needs = _check_footprint(layout, footprint)
            promises = None if self.status is None else bool(self.status.layout.promises)
            if footprint.assemble and promises is False:
                raise ValueError(
                    "an assembling field's status must be built with promises=True, so the "
                    "ranks can agree on each promised assembly"
                )
            kind = str(layout.kind)
            label = int(layout.label) if kind == "rows" else None
            if storage is not None:
                _check_storage(storage, layout)
            _check_rank(layout, transport)
            if borrowed is not None:
                _check_schedule(borrowed, layout, self.check)
                selected = borrowed
            elif needs:
                key = (layout.key, self.check, slot)
                selected = pool._schedules.get(key)
                if selected is not None and _stale(selected, label, transport):
                    selected = None  # the pieces moved between ranks; rebuilt below
                if selected is not None:
                    _check_schedule(selected, layout, self.check)
            taken = set(pool._names) if pool is not None else set()
            if selected is not None:
                taken |= getattr(selected, "_tidist_names", set())
            if self.name in taken:
                raise ValueError(
                    f"a field named {self.name!r} is already bound to this "
                    f"{'pool' if pool is not None else 'schedule'}; the fields of one schedule "
                    "need distinct names, which name their promised assemblies"
                )
            mine.update(
                needs=needs,
                footprint=(footprint.depth, footprint.assemble),
                # A status-backed assembling field replays its promised assembly on its
                # storage; a rank without storage could not, so the ranks must agree.
                replay=None
                if self.status is None or not footprint.assemble
                else storage is not None,
                kind=kind,
                label=label,
                status=promises,
                selected=None if selected is None else selected.schedule_id,
                map=None
                if selected is None or selected.rank_of_label is None
                else tuple(sorted(selected.rank_of_label.items())),
            )
        except Exception as exc:
            mine = {"error": (type(exc).__name__, str(exc)), "name": self.name}
        try:
            gathered = transport.allgather_object(mine, timeout)
        except BaseException:
            # A rank that cannot take part in the gather leaves its peers inside it.
            abort_entered_exchange(transport, f"binding of {self.name}")
        decision, rank_of_label = _agree(gathered)
        if decision == "build":
            selected = pool.context.schedules._build_layout(
                layout, rank_of_label, self.check, timeout, self.name
            )
            pool._schedules[key] = selected
        elif decision == "none":
            selected = None
        try:
            self._finish_bind(selected, transport)
        except BaseException:
            # The peers have bound and may enter an exchange this rank cannot run.
            abort_entered_exchange(transport, f"binding of {self.name}")
        if pool is not None:
            pool._names.add(self.name)
        if selected is not None:
            names = selected.__dict__.setdefault("_tidist_names", set())
            names.add(self.name)
        return self

    def _finish_bind(self, built: ExchangeSchedule | None, transport: Any) -> None:
        """The local part of a binding after the ranks agreed on it."""
        footprint = self.footprint
        self.schedule = built
        self._transport = transport
        self._refresh_pending = Pending(self, "refresh")
        self._assembly_pending = Pending(self, "assembly")
        self._assembled = False
        sid = None if built is None else built.schedule_id
        self._promise_keys = tuple(
            hashlib.blake2b(
                f"{self.name}|schedule {sid}|assembly|publish={publish}".encode(), digest_size=16
            ).digest()
            for publish in (False, True)
        )
        self._replay_call = self._replay_assembly
        self._release_call = self._release_assembly
        if built is not None:
            plan = built.plan
            self._refresh_traffic = _traffic(plan, plan.passes[REFRESH])
            self._assemble_traffic = (
                _traffic(plan, plan.passes[ASSEMBLE]) if ASSEMBLE in plan.passes else None
            )
        else:
            self._refresh_traffic = self._assemble_traffic = None
        self._can_refresh = built is not None and footprint.depth > 0
        self._can_assemble = built is not None and footprint.assemble
        self._n_refresh = self._n_begin = self._n_assemble = self._n_publish = 0
        self._n_refresh_host = self._n_assemble_host = 0
        self._bytes_sent = 0
        self._bytes_received = 0
        self._seconds = 0.0
        self.rebind()

    def rebind(self) -> None:
        """Resolve the field's operations again (local).

        Picks up exchange methods replaced on the schedule object, and :mod:`tidist.pack`
        kernels replaced in the module, after binding; see "Replacing schedule methods".
        """
        schedule, storage = self.schedule, self.storage
        self._entry = None
        if schedule is None:
            return
        replaced = {
            name: schedule.__dict__[name] for name in _OVERRIDABLE if name in schedule.__dict__
        }
        entry = schedule.bind_field(storage) if storage is not None else None
        self._entry = entry
        if entry is not None:
            refresh_entry, assemble_entry = entry.refresh_entry, entry.assemble_entry
            self._do_refresh = (
                functools.partial(replaced["refresh"], storage)
                if "refresh" in replaced
                else functools.partial(entry.exchange, refresh_entry)
            )
            self._do_start = (
                functools.partial(replaced["start"], storage)
                if "start" in replaced
                else functools.partial(entry.start, refresh_entry)
            )
            self._do_finish = replaced.get("finish", entry.finish)
            self._do_poison = (
                functools.partial(replaced["poison"], storage)
                if "poison" in replaced
                else functools.partial(entry.poison, refresh_entry)
            )
            if assemble_entry is not None:
                self._do_assemble = (
                    functools.partial(replaced["assemble"], storage)
                    if "assemble" in replaced
                    else functools.partial(entry.exchange, assemble_entry)
                )
            else:
                self._do_assemble = None
        self._do_refresh_ghosts = replaced.get("refresh_ghosts", schedule.refresh_ghosts)
        self._do_reduce_to_owners = replaced.get("reduce_to_owners", schedule.reduce_to_owners)
        self._do_poison_host = replaced.get("poison_host", schedule.poison_host)

    # -- refresh --------------------------------------------------------------------------------

    def refresh(self) -> None:
        """Overwrite the ghost entries with their owners' values (collective)."""
        self._require_refresh()
        self._require_storage()
        self._require_idle()
        started = time.perf_counter()
        try:
            if self.check:
                self._do_poison()
            self._do_refresh()
        except BaseException:
            abort_entered_exchange(self._transport, "refresh of " + self.name)
        self._assembled = True
        self._n_refresh += 1
        self._add_traffic(self._refresh_traffic)
        self._seconds += time.perf_counter() - started

    def begin_refresh(self) -> Pending:
        """Pack the owned entries the peers need and post them (collective).

        Returns the field's refresh record, to pass to :meth:`finish_refresh`. Until then
        nothing may read the ghost entries.
        """
        self._require_refresh()
        self._require_storage()
        self._require_idle()
        started = time.perf_counter()
        try:
            if self.check:
                self._do_poison()
            self._do_start()
        except BaseException:
            abort_entered_exchange(self._transport, "refresh of " + self.name)
        pending = self._refresh_pending
        pending.active = True
        self._n_begin += 1
        self._add_traffic(self._refresh_traffic)
        self._seconds += time.perf_counter() - started
        return pending

    def finish_refresh(self, pending: Pending) -> None:
        """Wait for the refresh :meth:`begin_refresh` started and write the ghosts.

        Raises:
            ScheduleError: ``pending`` is not this field's active refresh, or an assembly is
                promised on the field's status (a rank failing before it would replay the
                assembly while its peers waited here).
        """
        if pending is not self._refresh_pending or not pending.active:
            raise ScheduleError(f"{self.name}: {pending!r} is not this field's started refresh")
        status = self.status
        if status is not None and status.promised is not None:
            raise ScheduleError(
                f"{self.name}: {status.promised!r} is promised; finish the refresh before the "
                "promise, or after the promised assembly"
            )
        started = time.perf_counter()
        pending.active = False
        try:
            self._do_finish()
        except BaseException:
            abort_entered_exchange(self._transport, "refresh of " + self.name)
        self._assembled = True
        self._seconds += time.perf_counter() - started

    # -- assembly -------------------------------------------------------------------------------

    def prepare_assembly(self, *, publish: bool = False) -> Pending:
        """Declare that the storage, or the host array of the next :meth:`assemble_host`, is
        about to hold a new set of partials, and promise the assembly that will sum them.

        With a status this is collective: it runs the status check, so a failure any rank
        recorded earlier is raised on every rank before anything is promised, and registers
        the promise (:meth:`tidist.status.StepStatus.promise`). If this rank then fails before
        the assembly, :meth:`tidist.status.StepStatus.boundary` runs the promised assembly
        once, on the field's storage, so the peers waiting in it can finish. Without a status
        it is local.

        Returns:
            The field's assembly record, to pass to :meth:`assemble` or
            :meth:`assemble_host`.

        Raises:
            ScheduleError: an assembly of this field is already prepared, the field has a
                status but no storage (a replay could not run), or its schedule carries an
                exchange (a replay could not enter it).
            The common failure of the status check.
        """
        self._require_assembly()
        status = self.status
        if status is not None:
            self._require_storage()
        pending = self._assembly_pending
        if pending.active:
            raise ScheduleError(f"{self.name}: an assembly is already prepared")
        if self.schedule._in_flight is not None:
            raise ScheduleError(
                f"{self.name}: schedule {self.schedule.schedule_id} carries an exchange; "
                "finish it before preparing an assembly"
            )
        if status is not None:
            status.promise(
                pending,
                self._replay_call,
                key=self._promise_keys[1 if publish else 0],
                release=self._release_call,
            )
        pending.publish = bool(publish)
        pending.active = True
        self._assembled = False
        return pending

    def assemble(
        self, op: str = "sum", *, publish: bool = False, pending: Pending | None = None
    ) -> None:
        """Sum every ghost's partial contribution into its owner, once (collective).

        Entering the exchange clears a promise. A failure inside it ends the job
        (:func:`tidist.status.abort_entered_exchange`): contributions may already have been
        added, so it is never run again. No status collective runs here.

        Args:
            op: ``"sum"``, the only reduction.
            publish: afterwards copy the completed owner values to every sharer.
            pending: the record :meth:`prepare_assembly` returned, when it was prepared.

        Raises:
            ValueError: ``op`` is not ``"sum"``.
            ScheduleError: the field was already assembled or refreshed and not prepared
                again, the record is not this field's open preparation, ``publish`` differs
                from it, or another exchange is promised on the status.
        """
        if op != "sum":
            raise ValueError(f"assembly op must be 'sum', got {op!r}")
        self._require_assembly()
        self._require_storage()
        self._check_preparation(pending, publish)
        self._enter(pending)
        self._run_assembly(publish)

    def _check_preparation(self, pending: Pending | None, publish: bool) -> None:
        """Everything an assembly checks before it consumes anything (local)."""
        if pending is None:
            if self._assembly_pending.active:
                raise ScheduleError(
                    f"{self.name}: an assembly is prepared; enter it with the record "
                    "prepare_assembly() returned"
                )
            if self._assembled:
                raise ScheduleError(
                    f"{self.name}: the field holds assembled or refreshed values, not "
                    "partials; call prepare_assembly() before writing the next partials"
                )
        else:
            if pending is not self._assembly_pending or not pending.active:
                raise ScheduleError(f"{self.name}: {pending!r} is not this field's preparation")
            if pending.publish != bool(publish):
                raise ScheduleError(
                    f"{self.name}: the assembly was prepared with publish={pending.publish}"
                )
        self._require_idle(pending)

    def _enter(self, pending: Pending | None) -> None:
        """Consume the preparation: from here on the assembly runs or the job ends."""
        if pending is not None:
            if self.status is not None:
                self.status.enter(pending)
            pending.active = False
        self._assembled = True

    def _release_assembly(self) -> None:
        """Drop the promised assembly without running it (the status abandoned it)."""
        self._assembly_pending.active = False

    def _replay_assembly(self) -> None:
        """Run the promised assembly once on behalf of a rank that failed before entering it."""
        pending = self._assembly_pending
        pending.active = False
        self._assembled = True
        self._run_assembly(pending.publish)

    def _run_assembly(self, publish: bool) -> None:
        started = time.perf_counter()
        try:
            self._do_assemble()
            if publish:
                if self.check:
                    self._do_poison()
                self._do_refresh()
        except BaseException:
            abort_entered_exchange(self._transport, "assembly of " + self.name)
        self._n_assemble += 1
        self._add_traffic(self._assemble_traffic)
        if publish:
            self._n_publish += 1
            self._add_traffic(self._refresh_traffic)
        self._seconds += time.perf_counter() - started

    # -- host arrays ----------------------------------------------------------------------------

    def refresh_host(self, rows: np.ndarray) -> None:
        """:meth:`refresh` on a host array of shape ``(*field_shape, *components)``, in place.

        Like a refresh of the storage it ends the current set of partials: the next
        assembly, on either path, needs a new preparation.
        """
        self._require_refresh()
        self._require_idle()
        self.schedule._check_values(rows)
        started = time.perf_counter()
        try:
            if self.check:
                self._do_poison_host(rows)
            self._do_refresh_ghosts(rows)
        except BaseException:
            abort_entered_exchange(self._transport, "host refresh of " + self.name)
        self._assembled = True
        self._n_refresh_host += 1
        self._add_traffic(self._refresh_traffic)
        self._seconds += time.perf_counter() - started

    def check_host(self, rows: np.ndarray, *, assemble: bool = False) -> None:
        """Refuse, on this rank and without communicating or consuming anything, a host array
        that :meth:`refresh_host` (or :meth:`assemble_host` with ``assemble=True``) would
        refuse for its shape, dtype or writability; see "Host arrays and peers".

        Raises:
            ScheduleError: the footprint declares no such exchange, or ``rows`` does not fit
                the layout.
        """
        if assemble:
            self._require_assembly()
        else:
            self._require_refresh()
        self.schedule._check_values(rows)

    def assemble_host(
        self, rows: np.ndarray, *, publish: bool = False, pending: Pending | None = None
    ) -> None:
        """:meth:`assemble` on a host array of shape ``(*field_shape, *components)``, in place.

        The owner adds its sharers' contributions one sharer at a time, in ascending rank.
        The host and field paths carry the same messages and consume the same preparation:
        every set of partials is prepared once and assembled once, by either path, so a
        host buffer can be reused step after step, and the same values (the same array, a
        view of it, or an array assembled earlier) cannot be summed twice without a new
        preparation. A replay after a failure runs the field path.

        Raises:
            ScheduleError: as :meth:`assemble`, or ``rows`` does not fit the layout. Nothing
                is consumed when it raises.
        """
        self._require_assembly()
        self._check_preparation(pending, publish)
        self.schedule._check_values(rows)
        self._enter(pending)
        started = time.perf_counter()
        try:
            self._do_reduce_to_owners(rows)
            if publish:
                if self.check:
                    self._do_poison_host(rows)
                self._do_refresh_ghosts(rows)
        except BaseException:
            abort_entered_exchange(self._transport, "host assembly of " + self.name)
        self._n_assemble_host += 1
        self._add_traffic(self._assemble_traffic)
        if publish:
            self._n_publish += 1
            self._add_traffic(self._refresh_traffic)
        self._seconds += time.perf_counter() - started

    # -- records --------------------------------------------------------------------------------

    def counters(self) -> dict[str, Any]:
        """This field's calls by operation, payload bytes to and from other ranks, and host
        seconds spent in its exchanges (local; no communication). See "Counters" above."""
        return {
            "name": self.name,
            "schedule_id": None if self.schedule is None else self.schedule.schedule_id,
            "calls": {
                "refresh": self._n_refresh,
                "begin_refresh": self._n_begin,
                "assemble": self._n_assemble,
                "publish": self._n_publish,
                "refresh_host": self._n_refresh_host,
                "assemble_host": self._n_assemble_host,
            },
            "bytes_sent": self._bytes_sent,
            "bytes_received": self._bytes_received,
            "seconds": self._seconds,
        }

    def __repr__(self) -> str:
        sid = None if self.schedule is None else self.schedule.schedule_id
        return (
            f"DistributedField({self.name!r}, {self.layout.kind}, schedule={sid}, "
            f"check={self.check})"
        )

    # -- internals ------------------------------------------------------------------------------

    def _add_traffic(self, traffic: Any) -> None:
        self._bytes_sent += traffic.bytes_sent
        self._bytes_received += traffic.bytes_received

    def _require_refresh(self) -> None:
        if not self._can_refresh:
            raise ScheduleError(f"{self.name}: its footprint declares no ghost reads")

    def _require_assembly(self) -> None:
        if not self._can_assemble:
            raise ScheduleError(f"{self.name}: its footprint declares no assembly")

    def _require_storage(self) -> None:
        if self._entry is None:
            raise ScheduleError(f"{self.name}: bound without storage; use the host methods")

    def _require_idle(self, promised: Pending | None = None) -> None:
        prepared = self._assembly_pending
        if prepared.active and prepared is not promised:
            raise ScheduleError(
                f"{self.name}: an assembly is prepared; run it, with the record "
                "prepare_assembly() returned, before any other exchange of the field"
            )
        status = self.status
        if status is not None:
            open_promise = status.promised
            if open_promise is not None and open_promise is not promised:
                raise ScheduleError(
                    f"{self.name}: {open_promise!r} is promised; no other exchange may run "
                    "before it, or a rank that fails first would replay a different one"
                )
        if self.schedule._in_flight is not None:
            raise ScheduleError(
                f"{self.name}: schedule {self.schedule.schedule_id} already carries an "
                "exchange; fields whose exchanges overlap need separate (reserved) schedules"
            )


_AGREED = (
    ("name", "field names"),
    ("mode", "binding modes (a pool or slot, or a borrowed schedule)"),
    ("check", "check modes"),
    ("kind", "layout kinds"),
    ("status", "statuses (none, or with or without promises)"),
    ("needs", "footprints (whether the field is exchanged)"),
    ("footprint", "footprints (ghost depth and assembly)"),
    ("replay", "storage (a status-backed assembling field needs it on every rank)"),
)


def _agree(gathered: list[dict[str, Any]]) -> tuple[str, dict[int, int] | None]:
    """Decide a binding from every rank's report, identically on every rank.

    Returns ``("none", None)`` when the field needs no schedule, ``("selected", map)`` when
    every rank uses the schedule it found (borrowed, or pooled on every rank), and
    ``("build", map)`` when the ranks build a new one; ``map`` is the label-to-rank map of a
    node layout. Raises the binding error of the lowest failing rank, or a
    :class:`ScheduleError` when the ranks disagree, on every rank alike.
    """
    failed = [(r, entry["error"]) for r, entry in enumerate(gathered) if entry["error"]]
    if failed:
        rank, (kind, message) = failed[0]
        name = gathered[rank]["name"]
        known = kind in ("ValueError", "TypeError", "ScheduleError")
        detail = message if known else f"{kind}: {message}"
        text = f"binding {name!r} failed on rank {rank}: {detail}"
        if len(failed) > 1:
            text += f" (also failed: rank {', '.join(str(r) for r, _ in failed[1:])})"
        raise {"ValueError": ValueError, "TypeError": TypeError}.get(kind, ScheduleError)(text)
    name = gathered[0]["name"]
    for field_key, what in _AGREED:
        values = [entry[field_key] for entry in gathered]
        if any(v != values[0] for v in values):
            raise ScheduleError(f"ranks bind {name!r} with different {what}: {values}")
    first = gathered[0]
    if not first["needs"]:
        return "none", None
    rank_of_label = None
    if first["kind"] == "rows":
        try:
            rank_of_label = rank_of_labels([entry["label"] for entry in gathered])
        except ValueError as exc:
            raise ScheduleError(f"binding {name!r}: {exc}") from None
    expected_map = None if rank_of_label is None else tuple(sorted(rank_of_label.items()))
    selected = [entry["selected"] for entry in gathered]
    current = all(entry["map"] == expected_map for entry in gathered)
    if first["mode"] == "borrowed":
        if any(sid != selected[0] for sid in selected):
            raise ScheduleError(f"ranks bind {name!r} to different schedules: {selected}")
        if not current:
            raise ScheduleError(
                f"binding {name!r}: the borrowed schedule was built for another assignment of "
                "mesh pieces to ranks"
            )
        return "selected", rank_of_label
    if all(sid is not None for sid in selected):
        if any(sid != selected[0] for sid in selected):
            raise ScheduleError(
                f"ranks find different pooled schedules for {name!r}: {selected}; bind it "
                "through the same pool or slot on every rank"
            )
        if current:
            return "selected", rank_of_label
    return "build", rank_of_label


def _stale(schedule: ExchangeSchedule, label: int | None, transport: Any) -> bool:
    """Whether a pooled node schedule was built with this piece on another rank."""
    if label is None:
        return False
    rank_of_label = schedule.rank_of_label
    return rank_of_label is None or rank_of_label.get(label) != transport.rank()


def _check_footprint(layout: Any, footprint: Footprint) -> bool:
    """Refuse a footprint that does not fit the layout; returns whether it needs exchanges."""
    if not isinstance(footprint, Footprint):
        raise TypeError(f"footprint must be a Footprint, got {type(footprint).__name__}")
    if layout.kind == "planes":
        if footprint.depth not in (0, layout.halo):
            raise ValueError(
                f"slab footprint depth {footprint.depth} on a halo of {layout.halo}: the slab "
                f"exchange moves the whole halo, so declare depth 0 or {layout.halo}"
            )
        if footprint.assemble:
            raise ValueError("slab layouts have no assembly; the footprint may not declare one")
    elif footprint.depth > 1:
        raise ValueError(f"a node layout has one ghost layer; footprint depth {footprint.depth}")
    return footprint.exchanges


def _check_rank(layout: Any, transport: Any) -> None:
    if layout.kind == "planes" and (
        layout.rank != transport.rank() or layout.partition.size != transport.size()
    ):
        raise ScheduleError(
            f"a slab layout of rank {layout.rank} of {layout.partition.size} is bound on rank "
            f"{transport.rank()} of {transport.size()}"
        )


def _check_storage(storage: Any, layout: Any) -> None:
    from . import pack

    try:
        dtype = pack.field_dtype(storage)
        components = pack.component_shape(storage)
        shape = tuple(storage.shape)
    except (AttributeError, TypeError):
        raise ScheduleError(
            f"storage must be a Taichi scalar, vector or matrix field, got {type(storage).__name__}"
        ) from None
    if shape != layout.field_shape or dtype != layout.dtype or components != layout.components:
        raise ScheduleError(
            f"storage of shape {shape}, dtype {dtype}, components {components} does not fit "
            f"the layout: shape {layout.field_shape}, dtype {layout.dtype}, "
            f"components {layout.components}"
        )


def _check_schedule(schedule: ExchangeSchedule, layout: Any, check: bool) -> None:
    """Refuse a schedule that does not move ``layout``: its kind, dtype, components, storage
    shape, cut axis, debug mode, rank and size, and the peers, counts and global IDs of every
    message must be the layout's."""
    plan = schedule.plan
    if layout.kind == "planes" and (plan.rank != layout.rank or plan.size != layout.partition.size):
        raise ScheduleError(
            f"schedule {schedule.schedule_id} is rank {plan.rank} of {plan.size}'s; the layout "
            f"is rank {layout.rank} of {layout.partition.size}'s"
        )
    rank_of_label = None
    if layout.kind == "rows":
        rank_of_label = schedule.rank_of_label
        if rank_of_label is None or plan.kind != "rows":
            raise ScheduleError(
                f"schedule {schedule.schedule_id} was not built from mesh pieces (use "
                "ScheduleFactory.nodes or .layout), so its peers cannot be matched to the "
                "layout's"
            )
        if rank_of_label.get(layout.label) != plan.rank:
            raise ScheduleError(
                f"schedule {schedule.schedule_id} holds piece "
                f"{_label_of_rank(rank_of_label, plan.rank)} on this rank, not piece "
                f"{layout.label}"
            )
    have = plan_signature(plan)
    try:
        want = layout.transfer_signature(check=check, rank_of_label=rank_of_label)
    except ValueError as exc:
        raise ScheduleError(
            f"schedule {schedule.schedule_id} does not move this layout: {exc}"
        ) from None
    if have != want:
        differing = sorted(k for k in want if have.get(k) != want[k])
        raise ScheduleError(
            f"schedule {schedule.schedule_id} does not move this layout (differs in "
            f"{', '.join(differing)}): a different topology, cut, halo, mesh piece, dtype, "
            "component shape or debug mode"
        )


def _label_of_rank(rank_of_label: dict[int, int], rank: int) -> int | None:
    return next((label for label, r in rank_of_label.items() if r == rank), None)
