"""Exchange schedules: who sends which rows or planes to whom, built and validated once.

An :class:`ExchangeSchedule` holds, for each peer and channel, the send and receive row maps
(node partitions) or storage plane ranges (slab partitions), together with the component
shape, the dtype and the operation of each pass. It owns the staging buffers of its messages,
allocates them once and reuses them for every exchange. The transport allocates them
(``transport.allocate_buffer``): NumPy arrays for the host transports, Torch tensors on the
GPU for the ``nccl`` transport, which the pack kernels then fill by device pointer.

Passes
    ``refresh`` (phase 0, operation ``overwrite``): owners send their values and the ghosts
    are overwritten. ``assemble`` (phase 1, operation ``add``; node schedules only): ghosts send
    their contributions and the owner adds them to its own value, one peer at a time in
    ascending peer rank. An assemble-and-refresh is the two passes in that order; the refresh
    packs owner values only after every addition has landed, so every copy of a row holds the
    owner's bits.

Summation order
    The owner's sum is deterministic and the same on every rank. On the field path it equals
    the serial rank-order sum bit for bit only when Taichi runs with ``fast_math=False``; under
    the default ``fast_math=True`` a row with many contributions may differ from it in the last
    bits (see :func:`tidist.pack.add_rows_csr`). The host path (:meth:`reduce_to_owners`) adds
    with NumPy, in rank order.

Building and validation
    Every rank builds its schedules in the same program order, through
    :class:`ScheduleFactory` (``ctx.schedules``), which numbers them; the number is the
    ``schedule_id`` of every tag. Construction runs one ``allgather_object`` that compares, on
    every rank, every rank's description: schedule ID, kind, dtype, component shape, field
    shape (for slabs the storage shape; for rows everything but the local row count), cut
    axis, passes and operations, the debug flag, and for each message its element count and a
    hash of the global IDs (node IDs or global plane indices) in wire order. Any disagreement,
    and any exception a rank raises while planning or while it allocates its staging buffers,
    raises the same :class:`ScheduleError` on every rank. Exchanges never validate again.

Wire format
    A message is the listed rows (or the plane block) one after the other, each row's
    components in the order of :mod:`tidist.pack`. Rows go in the order of the row map, which
    for node partitions is ascending global ID on both sides. With ``check=True`` each message
    carries one trailing element, the sequence word (see below).

Field and host paths
    :meth:`ExchangeSchedule.refresh`, :meth:`~ExchangeSchedule.assemble`,
    :meth:`~ExchangeSchedule.start` and :meth:`~ExchangeSchedule.finish` move Taichi fields with
    the kernels of :mod:`tidist.pack`; their row maps are uploaded as Taichi int32 ndarrays on
    the first field exchange (no SNode fields, so no SNode tree is spent). Taichi must be
    initialised by then. :meth:`~ExchangeSchedule.refresh_ghosts` and
    :meth:`~ExchangeSchedule.reduce_to_owners` take NumPy arrays of shape
    ``(rows, *components)`` (or the slab storage shape plus components), for one-time setup
    work, and need no Taichi. :meth:`~ExchangeSchedule.poison` and
    :meth:`~ExchangeSchedule.poison_host` fill the entries a refresh will overwrite with the
    poison value below, so an entry it fails to deliver stays visibly wrong.

Layouts
    :meth:`ScheduleFactory.layout` builds the schedule of a :class:`tidist.layout.FieldLayout`
    (the slab or node plan of that layout); :class:`tidist.field.SchedulePool` shares such
    schedules between fields.

Debug sequence word
    With ``check=True`` every message ends with the schedule's exchange count (both passes,
    host and field paths alike), and the receiver compares it with its own count before
    unpacking; receive buffers are also filled with a poison value (NaN, or the most negative
    integer) before each post. A mismatch raises :class:`SequenceMismatch`. It means the two
    ranks had run different numbers of exchanges of this schedule, for example one rank skipped
    an assemble whose messages all went the other way and then both ran a refresh, or a message
    from an earlier failed exchange was received. A skip that leaves a receive with no sender
    surfaces as a transport timeout instead. The skipped-assemble case is detected only on a
    transport that buffers an unmatched send, such as loopback: on the torch.distributed
    transports (``host`` over gloo, ``nccl``) that send blocks, so the run fails by
    ``TransportTimeout`` (or, under ``nccl`` with the ``stream`` fence, by Torch's NCCL
    watchdog) rather than by ``SequenceMismatch``.

Limits
    Row indices, buffer positions and buffer lengths are int32: a schedule whose staging buffer
    would exceed ``2**31 - 1`` elements is refused when it is built.

Labels and profiling
    A schedule may carry a ``label`` (the field it moves), given to the factory method. With
    profiling on (:mod:`tidist.profile`, ``NW_TIDIST_PROFILE``) each schedule counts the
    traffic of its field exchanges and times their pack, post, fence, wait and unpack phases;
    :meth:`ScheduleFactory.profiles` returns every schedule's record. With profiling off the
    exchange path reads no clock and adds no synchronisation.

At most one exchange per schedule is in flight: :meth:`ExchangeSchedule.start` raises while
an earlier one has not been finished. Exchanges of different schedules may overlap.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .partition import LOWER, UPPER, NodePartition, SlabPartition, rank_of_labels
from .profile import (
    ExchangeProfile,
    PassTraffic,
    check_profile_mode,
    device_sync,
    profile_mode_from_environment,
)
from .transport import (
    MAX_SCHEDULE_ID,
    PHASE_ASSEMBLE,
    PHASE_REFRESH,
    Message,
    PendingExchange,
    Transport,
    message_tag,
)

__all__ = [
    "ADD",
    "ASSEMBLE",
    "FIELD_DTYPES",
    "OVERWRITE",
    "REFRESH",
    "ExchangePass",
    "ExchangeSchedule",
    "ScheduleError",
    "ScheduleFactory",
    "SchedulePlan",
    "SequenceMismatch",
    "Transfer",
    "check_descriptors",
    "plan_nodes",
    "plan_rows",
    "plan_slab",
]

REFRESH = "refresh"
"""Pass name: owners overwrite ghosts."""
ASSEMBLE = "assemble"
"""Pass name: ghost contributions are added into owners."""
OVERWRITE = "overwrite"
ADD = "add"

FIELD_DTYPES: tuple[np.dtype, ...] = tuple(
    np.dtype(t) for t in (np.float32, np.float64, np.int32, np.int64)
)
"""Element types a schedule can carry."""

_INT32_MAX = np.iinfo(np.int32).max

# The sequence word is the exchange count modulo a bound the dtype represents exactly.
_SEQUENCE_MODULUS = {
    np.dtype(np.float32): 1 << 24,
    np.dtype(np.float64): 1 << 53,
    np.dtype(np.int32): _INT32_MAX,
    np.dtype(np.int64): 1 << 62,
}


class ScheduleError(RuntimeError):
    """A schedule is inconsistent across ranks, misused, or was given a mismatched field."""


class SequenceMismatch(ScheduleError):
    """A received sequence word differs from the receiver's exchange count (``check=True``)."""


@dataclass(frozen=True, eq=False)
class Transfer:
    """One message of one pass, seen from this rank.

    ``rows`` (row schedules) lists the local rows in wire order; ``planes`` (slab schedules) is
    the storage plane range ``[begin, end)`` along the cut axis. ``count`` is the number of rows
    or planes and ``elements`` the payload length, without the sequence word. ``digest`` hashes
    the global IDs of the rows or planes in wire order.
    """

    peer: int
    channel: int
    tag: int
    count: int
    elements: int
    digest: str
    rows: np.ndarray | None = None
    planes: tuple[int, int] | None = None


@dataclass(frozen=True, eq=False)
class ExchangePass:
    """The messages of one pass, sends and receives each sorted by ``(peer, channel)``."""

    name: str
    phase: int
    op: str
    sends: tuple[Transfer, ...]
    recvs: tuple[Transfer, ...]


@dataclass(frozen=True, eq=False)
class SchedulePlan:
    """This rank's part of a schedule: plain host data, no transport and no Taichi.

    ``kind`` is ``rows`` or ``planes``. ``field_shape`` is ``(num_rows,)`` for rows and the
    slab storage shape for planes; ``axis`` is the slab cut axis (0 for rows). ``row_size`` is
    the number of elements one row or one plane carries.
    """

    kind: str
    rank: int
    size: int
    schedule_id: int
    dtype: np.dtype
    components: tuple[int, ...]
    field_shape: tuple[int, ...]
    axis: int
    row_size: int
    check: bool
    passes: Mapping[str, ExchangePass]

    @property
    def peers(self) -> tuple[int, ...]:
        """Ranks this rank exchanges with in any pass, ascending (may include itself)."""
        found = {t.peer for p in self.passes.values() for t in (*p.sends, *p.recvs)}
        return tuple(sorted(found))

    def descriptor(self) -> dict[str, Any]:
        """The picklable summary that the collective validation compares across ranks."""
        return {
            "error": None,
            "rank": self.rank,
            "size": self.size,
            "schedule_id": self.schedule_id,
            "kind": self.kind,
            "dtype": self.dtype.str,
            "components": self.components,
            "field_shape": self.field_shape,
            "axis": self.axis,
            "row_size": self.row_size,
            "check": self.check,
            "passes": {
                name: {
                    "op": p.op,
                    "phase": p.phase,
                    "sends": [(t.peer, t.tag, t.count, t.elements, t.digest) for t in p.sends],
                    "recvs": [(t.peer, t.tag, t.count, t.elements, t.digest) for t in p.recvs],
                }
                for name, p in self.passes.items()
            },
        }


# -- planning (host only) ---------------------------------------------------------------------


def plan_rows(
    rank: int,
    size: int,
    schedule_id: int,
    num_rows: int,
    owned_rows_by_rank: Mapping[int, Sequence[int]],
    ghost_rows_by_rank: Mapping[int, Sequence[int]],
    *,
    global_ids: Sequence[int] | None = None,
    components: Sequence[int] = (),
    dtype: Any = np.float64,
    check: bool = False,
) -> SchedulePlan:
    """Plan a row schedule with a refresh and an assemble pass.

    Args:
        rank, size: this rank and the rank count.
        schedule_id: the schedule's number, the same on every rank.
        num_rows: local rows of the fields this schedule moves.
        owned_rows_by_rank: for each peer rank, the owned rows that peer ghosts, in wire order.
            Sent on a refresh, added into on an assemble. A row may be listed for several peers.
        ghost_rows_by_rank: for each owner rank, the ghost rows it owns, in wire order.
            Overwritten on a refresh, sent on an assemble. A row may appear only once overall.
        global_ids: global ID of every local row, for the validation hash; default the row
            index itself.
        components: per-row component shape, ``()``, ``(n,)`` or ``(n, m)``.
        dtype: one of :data:`FIELD_DTYPES`.
        check: carry and check the debug sequence word.

    Raises:
        ValueError: a row is out of range or repeated where it may not be, a peer is out of
            range or is this rank, or a buffer would exceed the int32 range.
    """
    _check_rank(rank, size)
    num_rows = _nonneg_int(num_rows, "num_rows")
    if num_rows > _INT32_MAX:
        raise ValueError(f"num_rows {num_rows} exceeds the int32 row index range")
    dtype, components, row_size = _check_layout(dtype, components)
    if global_ids is None:
        gids = np.arange(num_rows, dtype=np.int64)
    else:
        gids = np.asarray(global_ids)
        if gids.shape != (num_rows,) or not (
            gids.size == 0 or np.issubdtype(gids.dtype, np.integer)
        ):
            raise ValueError(f"global_ids must hold one integer per local row ({num_rows})")
        gids = gids.astype(np.int64, copy=False)
    owned = _row_lists(owned_rows_by_rank, num_rows, rank, size, "owned rows for peer")
    ghosts = _row_lists(ghost_rows_by_rank, num_rows, rank, size, "ghost rows of owner")
    all_ghosts = np.concatenate([np.empty(0, np.int64), *ghosts.values()])
    if np.unique(all_ghosts).size != all_ghosts.size:
        raise ValueError("a ghost row is listed twice; each ghost has exactly one owner")
    all_owned = np.concatenate([np.empty(0, np.int64), *owned.values()])
    if np.intersect1d(all_owned, all_ghosts).size:
        raise ValueError("a row is listed both as owned (sent to a peer) and as a ghost")

    def transfers(lists: dict[int, np.ndarray], phase: int) -> tuple[Transfer, ...]:
        return tuple(
            Transfer(
                peer=peer,
                channel=0,
                tag=message_tag(schedule_id, 0, phase),
                count=int(rows.size),
                elements=int(rows.size) * row_size,
                digest=_digest(gids[rows]),
                rows=rows,
            )
            for peer, rows in sorted(lists.items())
        )

    passes = {
        REFRESH: ExchangePass(
            REFRESH,
            PHASE_REFRESH,
            OVERWRITE,
            transfers(owned, PHASE_REFRESH),
            transfers(ghosts, PHASE_REFRESH),
        ),
        ASSEMBLE: ExchangePass(
            ASSEMBLE,
            PHASE_ASSEMBLE,
            ADD,
            transfers(ghosts, PHASE_ASSEMBLE),
            transfers(owned, PHASE_ASSEMBLE),
        ),
    }
    plan = SchedulePlan(
        kind="rows",
        rank=rank,
        size=size,
        schedule_id=schedule_id,
        dtype=dtype,
        components=components,
        field_shape=(num_rows,),
        axis=0,
        row_size=row_size,
        check=bool(check),
        passes=passes,
    )
    _check_buffer_sizes(plan)
    return plan


def plan_nodes(
    partition: NodePartition,
    rank: int,
    size: int,
    schedule_id: int,
    rank_of_label: Mapping[int, int],
    *,
    components: Sequence[int] = (),
    dtype: Any = np.float64,
    check: bool = False,
) -> SchedulePlan:
    """Plan the row schedule of one :class:`~tidist.partition.NodePartition` piece.

    Peers are addressed by rank through ``rank_of_label`` (see
    :func:`~tidist.partition.rank_of_labels`); the rows travel in ascending global node ID on
    both sides, and the validation hash covers the node IDs.

    Raises:
        ValueError: a peer label has no rank, ``partition.label`` does not map to ``rank``, or
            :func:`plan_rows` refuses the rows.
    """
    if rank_of_label.get(partition.label) != rank:
        raise ValueError(
            f"piece {partition.label} is held by rank "
            f"{rank_of_label.get(partition.label)}, not by this rank {rank}"
        )
    owned, ghosts = partition.rows_by_rank(rank_of_label)
    return plan_rows(
        rank,
        size,
        schedule_id,
        partition.num_nodes,
        owned,
        ghosts,
        global_ids=partition.node_ids,
        components=components,
        dtype=dtype,
        check=check,
    )


def plan_slab(
    partition: SlabPartition,
    rank: int,
    schedule_id: int,
    *,
    components: Sequence[int] = (),
    dtype: Any = np.float64,
    check: bool = False,
) -> SchedulePlan:
    """Plan the halo refresh of one rank of a :class:`~tidist.partition.SlabPartition`.

    Each side with a neighbour sends ``halo`` owned planes and receives ``halo`` ghost planes.
    The channel is the sender's side: 0 for the planes a rank sends from its lower side, 1 for
    those from its upper side. A rank's lower ghosts therefore arrive on channel 1 and its upper
    ghosts on channel 0. That keeps the two faces apart at R = 2 periodic, where both
    neighbours are the same peer, and at R = 1 periodic, where the rank sends to itself (a local
    copy). On a non-periodic domain edge there is no message; the ghost planes there belong to
    the boundary condition. Slab schedules have only the refresh pass.

    Raises:
        ValueError: a bad rank or layout, or a buffer would exceed the int32 range.
    """
    size = partition.size
    _check_rank(rank, size)
    dtype, components, ncomp = _check_layout(dtype, components)
    shape = partition.storage_shape
    axis = partition.axis
    plane_points = math.prod(shape) // shape[axis]
    row_size = plane_points * ncomp
    if math.prod(shape) > _INT32_MAX:
        raise ValueError(f"slab storage {shape} exceeds the int32 index range of the kernels")
    halo = partition.halo
    start, _ = partition.owned_range(rank)

    def global_planes(begin: int, end: int) -> np.ndarray:
        planes = np.arange(begin, end, dtype=np.int64) - halo + start
        return planes % partition.extent if partition.periodic else planes

    sends, recvs = [], []
    for side in (LOWER, UPPER) if halo else ():
        peer = partition.neighbor(rank, side)
        if peer is None:
            continue
        send_range, recv_range = partition.halo_ranges(rank, side)
        send_channel = 0 if side == LOWER else 1
        recv_channel = 1 - send_channel  # the neighbour sends from its opposite side
        for out, planes, channel in (
            (sends, send_range, send_channel),
            (recvs, recv_range, recv_channel),
        ):
            out.append(
                Transfer(
                    peer=peer,
                    channel=channel,
                    tag=message_tag(schedule_id, channel, PHASE_REFRESH),
                    count=halo,
                    elements=halo * row_size,
                    digest=_digest(global_planes(*planes)),
                    planes=(int(planes[0]), int(planes[1])),
                )
            )
    key = _peer_channel
    passes = {
        REFRESH: ExchangePass(
            REFRESH,
            PHASE_REFRESH,
            OVERWRITE,
            tuple(sorted(sends, key=key)),
            tuple(sorted(recvs, key=key)),
        )
    }
    plan = SchedulePlan(
        kind="planes",
        rank=rank,
        size=size,
        schedule_id=schedule_id,
        dtype=dtype,
        components=components,
        field_shape=shape,
        axis=axis,
        row_size=row_size,
        check=bool(check),
        passes=passes,
    )
    _check_buffer_sizes(plan)
    return plan


# -- validation -------------------------------------------------------------------------------

_GLOBAL_KEYS = (
    "schedule_id",
    "kind",
    "dtype",
    "components",
    "field_shape",
    "axis",
    "row_size",
    "check",
)


def check_descriptors(descriptors: Sequence[Mapping[str, Any]]) -> None:
    """Check every rank's schedule description against the others.

    ``descriptors[r]`` is :meth:`SchedulePlan.descriptor` of rank ``r`` (or a dict with an
    ``error`` string when rank ``r`` could not build it). The check is a pure function
    of the list, so every rank that runs it on the same gathered list raises the same error.

    Raises:
        ScheduleError: a rank failed to build its part; the ranks disagree on a schedule-wide
            property; or a send has no matching receive (or the reverse), or the two differ in element
            count or in the global IDs they carry.
    """
    size = len(descriptors)
    failed = [(r, d["error"]) for r, d in enumerate(descriptors) if d.get("error")]
    if failed:
        detail = "; ".join(f"rank {r}: {msg}" for r, msg in failed)
        raise ScheduleError(f"schedule could not be built on {len(failed)} rank(s): {detail}")
    for r, d in enumerate(descriptors):
        if d["rank"] != r or d["size"] != size:
            raise ScheduleError(
                f"descriptor {r} claims rank {d['rank']} of {d['size']}, gathered from {size}"
            )
    first = descriptors[0]
    for key in (*_GLOBAL_KEYS, "passes"):
        values = [_global_value(d, key) for d in descriptors]
        if any(v != values[0] for v in values):
            detail = ", ".join(f"rank {r}: {v!r}" for r, v in enumerate(values))
            raise ScheduleError(f"ranks disagree on the schedule's {key} ({detail})")
    problems: list[str] = []
    for name in first["passes"]:
        sends: dict[tuple[int, int, int], tuple[int, int, str]] = {}
        recvs: dict[tuple[int, int, int], tuple[int, int, str]] = {}
        for r, d in enumerate(descriptors):
            entry = d["passes"][name]
            for side, table, items in (
                ("send", sends, entry["sends"]),
                ("receive", recvs, entry["recvs"]),
            ):
                for peer, tag, count, elements, digest in items:
                    key = (r, peer, tag) if side == "send" else (peer, r, tag)
                    if key in table:
                        problems.append(f"{name}: rank {r} lists the {side} {key} twice")
                    table[key] = (count, elements, digest)
        for key in sorted(sends.keys() | recvs.keys()):
            src, dst, tag = key
            where = f"{name}: rank {src} -> rank {dst}, tag {tag}"
            if key not in recvs:
                problems.append(f"{where}: sent but never received")
            elif key not in sends:
                problems.append(f"{where}: received but never sent")
            else:
                (sc, se, sd), (rc, re, rd) = sends[key], recvs[key]
                if (sc, se) != (rc, re):
                    problems.append(
                        f"{where}: sends {sc} rows ({se} elements), receiver expects {rc} "
                        f"({re} elements)"
                    )
                elif sd != rd:
                    problems.append(f"{where}: the global IDs or their order differ")
    if problems:
        shown = "; ".join(problems[:8])
        more = f" (and {len(problems) - 8} more)" if len(problems) > 8 else ""
        raise ScheduleError(f"schedule {first['schedule_id']} does not match up: {shown}{more}")


def _global_value(descriptor: Mapping[str, Any], key: str) -> Any:
    if key == "passes":
        return sorted((n, p["op"], p["phase"]) for n, p in descriptor["passes"].items())
    if key == "field_shape" and descriptor["kind"] == "rows":
        # The row count is local to each rank; any trailing extents must still agree.
        return tuple(descriptor[key][1:])
    if key == "field_shape":
        return tuple(descriptor[key])
    return descriptor[key]


# -- the schedule -----------------------------------------------------------------------------


@dataclass
class _Staging:
    """The staging buffers and host-side maps of one pass.

    ``send`` and ``recv`` are whatever the transport allocates (NumPy arrays, or Torch tensors
    on a device transport); every message buffer is a slice of one of them.
    """

    send: Any
    recv: Any
    send_messages: list[Message]
    recv_messages: list[Message]
    send_offsets: list[int]
    recv_offsets: list[int]
    # Row schedules: concatenated maps over the transfers, int32.
    send_rows: np.ndarray | None = None
    send_positions: np.ndarray | None = None
    recv_rows: np.ndarray | None = None
    recv_positions: np.ndarray | None = None
    # Assemble pass: CSR over the target rows, contributions in ascending peer order.
    add_targets: np.ndarray | None = None
    add_offsets: np.ndarray | None = None
    add_positions: np.ndarray | None = None


@dataclass
class _InFlight:
    name: str
    pending: PendingExchange
    sequence: int
    field: Any = None


class ExchangeSchedule:
    """A validated exchange schedule with its staging buffers; see the module docstring.

    Prefer :class:`ScheduleFactory` (``ctx.schedules``), which numbers schedules in program
    order. Constructing one directly is collective: every rank must construct the matching
    schedule, with the same ``schedule_id``, at the same point of its program.

    Args:
        transport: the transport to exchange over; its rank and size must match the plan's.
        plan: this rank's :class:`SchedulePlan`, or ``None`` with ``error`` set when planning
            failed here, so that the other ranks fail with the same message instead of waiting.
        error: why this rank could not plan.
        timeout: timeout of the validation collective; ``None`` uses the transport default.
        label: a name for records and profiles, typically the field the schedule moves.
        profile: ``off``, ``host`` or ``sync`` (:mod:`tidist.profile`).

    Raises:
        ScheduleError: validation failed, or a rank had no room for its staging buffers (on
            every rank alike).
    """

    def __init__(
        self,
        transport: Transport,
        plan: SchedulePlan | None,
        *,
        error: str | None = None,
        timeout: float | None = None,
        label: str | None = None,
        profile: str = "off",
    ) -> None:
        profile = check_profile_mode(profile)
        if plan is None and not error:
            raise ValueError("either a plan or the planning error is required")
        if plan is not None and (plan.rank != transport.rank() or plan.size != transport.size()):
            error = (
                f"plan for rank {plan.rank} of {plan.size} on a transport of rank "
                f"{transport.rank()} of {transport.size()}"
            )
        cause: Exception | None = None
        if plan is not None and not error:
            # Before the gather, so that a rank without room for its buffers fails every rank
            # instead of leaving its peers in the first exchange.
            try:
                self._construct(transport, plan, label, profile)
            except Exception as exc:
                error, cause = f"{type(exc).__name__}: {exc}", exc
        if error:
            descriptor = {"error": error, "rank": transport.rank(), "size": transport.size()}
        else:
            assert plan is not None
            descriptor = plan.descriptor()
        gathered = transport.allgather_object(descriptor, timeout)
        try:
            check_descriptors(gathered)
        except ScheduleError as exc:
            raise exc from cause

    def _construct(
        self, transport: Transport, plan: SchedulePlan, label: str | None, profile: str
    ) -> None:
        """The rank-local part of construction. It must not communicate."""
        self._transport = transport
        self._plan = plan
        self._label = label
        self._staging = {name: _make_staging(transport, plan, p) for name, p in plan.passes.items()}
        self._sequence = 0
        self._in_flight: _InFlight | None = None
        self._device_maps: dict[str, dict[str, Any]] | None = None
        self._poison_sources: dict[str, Any] = {}
        # The label-to-rank map a node schedule was built with (ScheduleFactory.nodes and
        # .layout); None for schedules built from rank-keyed row lists or slabs.
        self.rank_of_label: dict[int, int] | None = None
        self._modulus = _SEQUENCE_MODULUS[plan.dtype]
        self._profile: ExchangeProfile | None = None
        if profile != "off":
            self._profile = ExchangeProfile(
                label=label,
                schedule_id=plan.schedule_id,
                kind=plan.kind,
                mode=profile,
                traffic={name: _traffic(plan, p) for name, p in plan.passes.items()},
            )

    # -- description ----------------------------------------------------------------------------

    @property
    def plan(self) -> SchedulePlan:
        """This rank's plan."""
        return self._plan

    @property
    def schedule_id(self) -> int:
        return self._plan.schedule_id

    @property
    def transport(self) -> Transport:
        """The transport the schedule exchanges over."""
        return self._transport

    @property
    def label(self) -> str | None:
        """The name given at build time, or ``None``."""
        return self._label

    @property
    def profile(self) -> ExchangeProfile | None:
        """The exchange profile, or ``None`` when profiling is off."""
        return self._profile

    @property
    def kind(self) -> str:
        """``rows`` or ``planes``."""
        return self._plan.kind

    @property
    def passes(self) -> tuple[str, ...]:
        """Pass names: ``("refresh", "assemble")`` for rows, ``("refresh",)`` for slabs."""
        return tuple(self._plan.passes)

    @property
    def peers(self) -> tuple[int, ...]:
        return self._plan.peers

    @property
    def check(self) -> bool:
        """Whether messages carry the debug sequence word."""
        return self._plan.check

    @property
    def sequence(self) -> int:
        """How many exchanges (both passes, field and host paths) this schedule has started."""
        return self._sequence

    @property
    def in_flight(self) -> bool:
        """Whether an exchange has been started and not yet finished."""
        return self._in_flight is not None

    def staging(self, name: str = REFRESH) -> tuple[Any, Any]:
        """The ``(send, receive)`` staging buffers of pass ``name``, allocated once.

        NumPy arrays on the host transports, Torch tensors on a device transport. Each message
        buffer is a slice of one of them. Read them only while no exchange is in flight.
        """
        staging = self._staging[self._pass(name).name]
        return staging.send, staging.recv

    def staging_bytes(self) -> int:
        """Bytes of every staging buffer of every pass, send and receive."""
        itemsize = self._plan.dtype.itemsize
        return sum((_length(s.send) + _length(s.recv)) * itemsize for s in self._staging.values())

    def staging_location(self) -> str:
        """Where the staging buffers live: ``host``, or the Torch device (``cuda:0``, ``cpu``)."""
        buffer = next(iter(self._staging.values())).send
        return "host" if isinstance(buffer, np.ndarray) else str(buffer.device)

    def __repr__(self) -> str:
        p = self._plan
        return (
            f"ExchangeSchedule(id={p.schedule_id}, kind={p.kind}, rank={p.rank}, "
            f"peers={list(self.peers)}, dtype={p.dtype}, components={p.components})"
        )

    # -- field exchanges ------------------------------------------------------------------------

    def start(self, field: Any, name: str = REFRESH) -> None:
        """Pack ``field`` and post the messages of pass ``name``; complete with :meth:`finish`.

        The rows (or planes) it sends are packed into the staging buffer here, in stream
        order with the field's other kernels, so writing them afterwards does not change what
        is sent. Until :meth:`finish` returns, the rows (or planes) this pass writes must not
        be read.

        Raises:
            ScheduleError: an exchange of this schedule is in flight, or ``field`` does not
                match the schedule's row count (or storage shape), dtype or components.
            ValueError: unknown pass name.
        """
        self._check_idle()
        p = self._pass(name)
        self._check_field(field)
        from . import pack

        maps = self._maps()[name]
        staging = self._staging[name]
        profile = self._profile
        started = self._phase_start(profile)
        if self._plan.kind == "rows":
            pack.gather_rows(
                field,
                maps["send_rows"],
                maps["send_positions"],
                _kernel_array(staging.send),
                len(staging.send_rows),
            )
        else:
            for t, offset in zip(p.sends, staging.send_offsets, strict=True):
                pack.gather_planes(
                    field,
                    self._plan.axis,
                    t.planes[0],
                    t.count,
                    _kernel_array(staging.send),
                    offset,
                )
        if profile is not None:
            if profile.sync:
                device_sync()
            profile.add("pack", time.perf_counter() - started)
        self._post(name, field=field)

    def finish(self, timeout: float | None = None) -> None:
        """Wait for the exchange :meth:`start` posted and unpack it into the field.

        Raises:
            ScheduleError: nothing is in flight.
            SequenceMismatch: ``check=True`` and a sequence word does not match.
            TransportError: the transport failed; the field is then left as it was.
        """
        flight = self._take_in_flight()
        self._complete(flight, timeout)
        from . import pack

        field = flight.field
        name = flight.name
        p = self._plan.passes[name]
        staging = self._staging[name]
        maps = self._maps()[name]
        profile = self._profile
        started = time.perf_counter() if profile is not None else 0.0
        if self._plan.kind == "planes":
            for t, offset in zip(p.recvs, staging.recv_offsets, strict=True):
                pack.scatter_planes(
                    field,
                    self._plan.axis,
                    t.planes[0],
                    t.count,
                    _kernel_array(staging.recv),
                    offset,
                )
        elif p.op == OVERWRITE:
            pack.scatter_rows(
                field,
                maps["recv_rows"],
                maps["recv_positions"],
                _kernel_array(staging.recv),
                len(staging.recv_rows),
            )
        else:
            pack.add_rows_csr(
                field,
                maps["add_targets"],
                maps["add_offsets"],
                maps["add_positions"],
                _kernel_array(staging.recv),
                len(staging.add_targets),
            )
        if profile is not None:
            if profile.sync:
                device_sync()
            profile.add("unpack", time.perf_counter() - started)

    def poison(self, field: Any, name: str = REFRESH) -> None:
        """Fill the rows (or planes) pass ``name`` overwrites with NaN, or the most negative
        integer, so an entry the next exchange fails to deliver stays visibly wrong.

        Only the received entries are written: owned rows, ghost planes beyond a bounded
        domain edge and slab padding keep their values. The assemble pass adds into owned
        rows and is never poisoned.

        Raises:
            ScheduleError: an exchange of this schedule is in flight, or ``field`` does not
                fit the schedule.
            ValueError: unknown pass name, or ``name`` is an adding pass.
        """
        self._check_idle()
        p = self._pass(name)
        if p.op != OVERWRITE:
            raise ValueError(f"pass {name!r} adds into owned rows; only overwrites are poisoned")
        self._check_field(field)
        from . import pack

        source = self._poison_source(name)
        if self._plan.kind == "planes":
            for t in p.recvs:
                pack.scatter_planes(field, self._plan.axis, t.planes[0], t.count, source, 0)
        else:
            staging = self._staging[name]
            maps = self._maps()[name]
            pack.scatter_rows(
                field, maps["recv_rows"], maps["recv_positions"], source, len(staging.recv_rows)
            )

    def poison_host(self, values: np.ndarray, name: str = REFRESH) -> None:
        """:meth:`poison` for a host array of shape ``(*field_shape, *components)``."""
        self._check_idle()
        p = self._pass(name)
        if p.op != OVERWRITE:
            raise ValueError(f"pass {name!r} adds into owned rows; only overwrites are poisoned")
        self._check_values(values)
        value = _poison(self._plan.dtype)
        for t in p.recvs:
            if self._plan.kind == "planes":
                values[self._plane_slice(t)] = value
            else:
                values[t.rows] = value

    def bind_field(self, field: Any) -> FieldExchange:
        """A :class:`FieldExchange` of ``field`` on this schedule: the field is checked once
        and every pass is resolved, so its calls do no lookup or validation.

        Raises:
            ScheduleError: ``field`` does not fit the schedule.
        """
        return FieldExchange(self, field)

    def _poison_source(self, name: str) -> Any:
        """A Taichi ndarray of poison values long enough for every receive of pass ``name``,
        allocated on first use and kept."""
        source = self._poison_sources.get(name)
        if source is None:
            import taichi as ti

            staging = self._staging[name]
            length = max(1, _length(staging.recv))
            dtype = {"f4": ti.f32, "f8": ti.f64, "i4": ti.i32, "i8": ti.i64}[
                self._plan.dtype.str[1:]
            ]
            source = ti.ndarray(dtype, shape=length)
            # from_numpy, not fill: fill passes the value as a literal of the default integer
            # type, which cannot hold the int64 poison.
            source.from_numpy(np.full(length, _poison(self._plan.dtype), dtype=self._plan.dtype))
            self._poison_sources[name] = source
        return source

    def exchange(self, field: Any, name: str = REFRESH, timeout: float | None = None) -> None:
        """:meth:`start` then :meth:`finish`."""
        self.start(field, name)
        self.finish(timeout)

    def refresh(self, field: Any, timeout: float | None = None) -> None:
        """Overwrite the ghost rows (or planes) of ``field`` with their owners' values."""
        self.exchange(field, REFRESH, timeout)

    def assemble(self, field: Any, timeout: float | None = None) -> None:
        """Add the ghost rows of ``field`` into their owners' rows (row schedules only).

        Each owned row gets its sharers' contributions added to its own value, in ascending
        sharer rank. Ghost rows keep their values. The sum is deterministic; it matches the
        serial rank-order sum bit for bit only under ``ti.init(fast_math=False)`` (see
        "Summation order" in the module docstring).
        """
        self.exchange(field, ASSEMBLE, timeout)

    def assemble_and_refresh(self, field: Any, timeout: float | None = None) -> None:
        """:meth:`assemble`, then :meth:`refresh` of the summed owner values."""
        self.assemble(field, timeout)
        self.refresh(field, timeout)

    # -- host-array exchanges -------------------------------------------------------------------

    def refresh_ghosts(self, values: np.ndarray, timeout: float | None = None) -> None:
        """Overwrite the ghost rows (or planes) of a host array with their owners' values.

        ``values`` has shape ``(*field_shape, *components)`` and the schedule's dtype, and is
        modified in place.
        """
        self._host_exchange(values, REFRESH, timeout)

    def reduce_to_owners(self, values: np.ndarray, timeout: float | None = None) -> None:
        """Add the ghost rows of a host array into their owners' rows, in place.

        The owner adds its sharers' buffers one sharer at a time, in ascending rank, as
        ``values[rows] += received``; ghost rows keep their values. Row schedules only.
        """
        self._host_exchange(values, ASSEMBLE, timeout)

    def _host_exchange(self, values: np.ndarray, name: str, timeout: float | None) -> None:
        self._check_idle()
        p = self._pass(name)
        self._check_values(values)
        staging = self._staging[name]
        for t, offset in zip(p.sends, staging.send_offsets, strict=True):
            _write_host(staging.send, offset, self._host_block(values, t).reshape(-1))
        self._post(name)
        flight = self._take_in_flight()
        self._complete(flight, timeout)
        comp = self._plan.components
        for t, offset in zip(p.recvs, staging.recv_offsets, strict=True):
            data = _read_host(staging.recv, offset, t.elements)
            if self._plan.kind == "planes":
                index = self._plane_slice(t)
                values[index] = data.reshape(values[index].shape)
            elif p.op == OVERWRITE:
                values[t.rows] = data.reshape(t.count, *comp)
            else:
                values[t.rows] += data.reshape(t.count, *comp)

    def _host_block(self, values: np.ndarray, t: Transfer) -> np.ndarray:
        if self._plan.kind == "planes":
            return values[self._plane_slice(t)]
        return values[t.rows]

    def _plane_slice(self, t: Transfer) -> tuple[slice, ...]:
        index = [slice(None)] * len(self._plan.field_shape)
        index[self._plan.axis] = slice(*t.planes)
        return tuple(index)

    # -- shared machinery -----------------------------------------------------------------------

    def _post(self, name: str, *, field: Any = None) -> None:
        staging = self._staging[name]
        self._sequence += 1
        if self._plan.check:
            word = self._sequence % self._modulus
            for message in staging.send_messages:
                message.buffer[-1] = word
            _fill(staging.recv, _poison(self._plan.dtype))
        profile = self._profile if field is not None else None
        started = time.perf_counter() if profile is not None else 0.0
        pending = self._transport.post(staging.send_messages, staging.recv_messages)
        if profile is not None:
            fence = getattr(pending, "fence_seconds", 0.0)
            profile.add("post", time.perf_counter() - started - fence)
            profile.add("fence", fence)
            profile.count(name)
        self._in_flight = _InFlight(name, pending, self._sequence, field=field)

    @staticmethod
    def _phase_start(profile: ExchangeProfile | None) -> float:
        """The start time of a profiled phase; ``0.0`` (no clock read) when not profiling.

        Under the ``sync`` profile the device is synchronised first, so work queued before the
        phase (the step's compute before a pack, interior kernels overlapped between start and
        finish before a wait) is charged to no phase rather than to this one.
        """
        if profile is None:
            return 0.0
        if profile.sync:
            device_sync()
        return time.perf_counter()

    def _take_in_flight(self) -> _InFlight:
        flight = self._in_flight
        if flight is None:
            raise ScheduleError(f"schedule {self.schedule_id} has no exchange in flight")
        self._in_flight = None
        return flight

    def _complete(self, flight: _InFlight, timeout: float | None) -> None:
        profile = self._profile if flight.field is not None else None
        if profile is None:
            self._transport.wait(flight.pending, timeout)
        else:
            posted_fence = getattr(flight.pending, "fence_seconds", 0.0)
            started = self._phase_start(profile)
            self._transport.wait(flight.pending, timeout)
            if profile.sync:
                device_sync()
            fence = getattr(flight.pending, "fence_seconds", 0.0) - posted_fence
            profile.add("wait", time.perf_counter() - started - fence)
            profile.add("fence", fence)
        if not self._plan.check:
            return
        want = flight.sequence % self._modulus
        p = self._plan.passes[flight.name]
        staging = self._staging[flight.name]
        for t, message in zip(p.recvs, staging.recv_messages, strict=True):
            got = message.buffer[-1].item()
            if not got == want:  # also true for a NaN poison left in place
                raise SequenceMismatch(
                    f"rank {self._plan.rank}, schedule {self.schedule_id}, {flight.name}: the "
                    f"message from rank {t.peer} (tag {t.tag}) carries exchange {got!r}, but "
                    f"this rank is at exchange {want}; the ranks ran different numbers of "
                    "exchanges of this schedule"
                )

    def _check_idle(self) -> None:
        if self._in_flight is not None:
            raise ScheduleError(
                f"schedule {self.schedule_id} already has a {self._in_flight.name} exchange in "
                "flight; finish it before starting another"
            )

    def _pass(self, name: str) -> ExchangePass:
        try:
            return self._plan.passes[name]
        except KeyError:
            raise ValueError(
                f"schedule {self.schedule_id} ({self.kind}) has no pass {name!r}; "
                f"it has {', '.join(self.passes)}"
            ) from None

    def _check_field(self, field: Any) -> None:
        from . import pack

        plan = self._plan
        shape = getattr(field, "shape", None)
        try:
            dtype = pack.field_dtype(field)
            comp = pack.component_shape(field)
        except (AttributeError, TypeError):
            raise ScheduleError(
                f"expected a Taichi scalar, vector or matrix field, got {type(field).__name__}"
            ) from None
        if tuple(shape) != plan.field_shape or dtype != plan.dtype or comp != plan.components:
            raise ScheduleError(
                f"field of shape {tuple(shape)}, dtype {dtype}, components {comp} does not fit "
                f"schedule {self.schedule_id}: shape {plan.field_shape}, dtype {plan.dtype}, "
                f"components {plan.components}"
            )

    def _check_values(self, values: np.ndarray) -> None:
        plan = self._plan
        want = (*plan.field_shape, *plan.components)
        if (
            not isinstance(values, np.ndarray)
            or values.shape != want
            or values.dtype != plan.dtype
            or not values.flags.writeable
        ):
            got = (
                f"{type(values).__name__} {getattr(values, 'shape', '')} "
                f"{getattr(values, 'dtype', '')}"
            )
            raise ScheduleError(
                f"schedule {self.schedule_id} takes a writeable {plan.dtype} array of shape "
                f"{want}, got {got}"
            )

    def _maps(self) -> dict[str, dict[str, Any]]:
        """Upload the int32 row maps as Taichi ndarrays, once (row schedules only)."""
        if self._device_maps is None:
            maps: dict[str, dict[str, Any]] = {}
            if self._plan.kind == "rows":
                for name, staging in self._staging.items():
                    keys = [
                        "send_rows",
                        "send_positions",
                        "recv_rows",
                        "recv_positions",
                        "add_targets",
                        "add_offsets",
                        "add_positions",
                    ]
                    maps[name] = {
                        k: _to_ndarray(getattr(staging, k))
                        for k in keys
                        if getattr(staging, k) is not None
                    }
            else:
                maps = {name: {} for name in self._staging}
            self._device_maps = maps
        return self._device_maps


class _PassEntry:
    """One pass of a schedule resolved for one field: messages, maps, plane blocks, the
    reusable in-flight record and the poison source of an overwriting pass."""

    __slots__ = (
        "add",
        "check_recvs",
        "flight",
        "name",
        "poison_source",
        "recv_blocks",
        "recv_buffer",
        "recv_kernel",
        "recv_messages",
        "recv_rows",
        "send_blocks",
        "send_kernel",
        "send_messages",
        "send_rows",
    )


class FieldExchange:
    """A field bound to an :class:`ExchangeSchedule` for repeated exchanges.

    The field is checked against the schedule once, the row maps are uploaded once, and
    each pass's messages, maps, plane blocks and Taichi kernels are resolved here. A call
    then reads attributes and launches kernels: no pass lookup by name, no field
    validation, no new records. It shares the schedule's sequence count, in-flight state
    and debug words with the schedule's public methods, so the two can be mixed, one
    exchange at a time.

    The pack kernels are taken from :mod:`tidist.pack` when the entry is made; replacing
    them there afterwards (for fault injection, say) takes effect for an entry made after
    the replacement. With profiling on, every call runs the schedule's public, profiled
    methods instead.
    """

    def __init__(self, schedule: ExchangeSchedule, field: Any) -> None:
        from . import pack

        schedule._check_field(field)
        plan = schedule._plan
        self.schedule = schedule
        self.field = field
        self._profiled = schedule._profile is not None
        self._check = plan.check
        self._planes = plan.kind == "planes"
        self._axis = plan.axis
        n, m = pack._nm(field)
        self._n, self._m = n, m
        self._inner = pack._inner_size(field, plan.axis) if self._planes else 0
        self._gather_rows = pack._gather_rows
        self._scatter_rows = pack._scatter_rows
        self._add_rows_csr = pack._add_rows_csr
        self._gather_planes = pack._gather_planes
        self._scatter_planes = pack._scatter_planes
        self._poison_value = _poison(plan.dtype)
        maps = schedule._maps()
        self._entries: dict[str, _PassEntry] = {}
        for name, p in plan.passes.items():
            staging = schedule._staging[name]
            entry = _PassEntry()
            entry.name = name
            entry.send_messages = staging.send_messages
            entry.recv_messages = staging.recv_messages
            entry.send_kernel = _kernel_array(staging.send)
            entry.recv_kernel = _kernel_array(staging.recv)
            entry.recv_buffer = staging.recv
            entry.flight = _InFlight(name, None, 0, field=field)
            entry.flight.entry = entry
            entry.check_recvs = tuple(
                (t.peer, t.tag, message)
                for t, message in zip(p.recvs, staging.recv_messages, strict=True)
            )
            entry.add = p.op == ADD
            # The poison source is only needed in check mode; it costs one receive buffer.
            entry.poison_source = (
                schedule._poison_source(name) if p.op == OVERWRITE and plan.check else None
            )
            if self._planes:
                entry.send_blocks = tuple(
                    (t.planes[0], t.count, o)
                    for t, o in zip(p.sends, staging.send_offsets, strict=True)
                    if t.count
                )
                entry.recv_blocks = tuple(
                    (t.planes[0], t.count, o)
                    for t, o in zip(p.recvs, staging.recv_offsets, strict=True)
                    if t.count
                )
                entry.send_rows = entry.recv_rows = None
            else:
                pass_maps = maps[name]
                entry.send_blocks = entry.recv_blocks = ()
                entry.send_rows = (
                    pass_maps["send_rows"],
                    pass_maps["send_positions"],
                    len(staging.send_rows),
                )
                if entry.add:
                    entry.recv_rows = (
                        pass_maps["add_targets"],
                        pass_maps["add_offsets"],
                        pass_maps["add_positions"],
                        len(staging.add_targets),
                    )
                else:
                    entry.recv_rows = (
                        pass_maps["recv_rows"],
                        pass_maps["recv_positions"],
                        len(staging.recv_rows),
                    )
            self._entries[name] = entry
        self.refresh_entry = self._entries[REFRESH]
        self.assemble_entry = self._entries.get(ASSEMBLE)

    # -- calls ----------------------------------------------------------------------------------

    def start(self, entry: _PassEntry) -> None:
        """Pack and post pass ``entry``; complete it with :meth:`finish`."""
        schedule = self.schedule
        if self._profiled:
            schedule.start(self.field, entry.name)
            return
        if schedule._in_flight is not None:
            schedule._check_idle()
        field, n, m = self.field, self._n, self._m
        if self._planes:
            gather, axis, inner, buffer = (
                self._gather_planes,
                self._axis,
                self._inner,
                entry.send_kernel,
            )
            for begin, count, offset in entry.send_blocks:
                gather(field, buffer, offset, begin, count, axis, inner, n, m)
        else:
            rows, positions, count = entry.send_rows
            if count:
                self._gather_rows(field, rows, positions, entry.send_kernel, count, n, m)
        schedule._sequence += 1
        sequence = schedule._sequence
        if self._check:
            word = sequence % schedule._modulus
            for message in entry.send_messages:
                message.buffer[-1] = word
            _fill(entry.recv_buffer, self._poison_value)
        flight = entry.flight
        flight.pending = schedule._transport.post(entry.send_messages, entry.recv_messages)
        flight.sequence = sequence
        schedule._in_flight = flight

    def finish(self, timeout: float | None = None) -> None:
        """Wait for the pass :meth:`start` posted and unpack it into the field."""
        schedule = self.schedule
        if self._profiled:
            schedule.finish(timeout)
            return
        flight = schedule._in_flight
        entry = getattr(flight, "entry", None)
        if entry is None or flight.field is not self.field:
            # Not started through this entry: the public path completes it (or raises when
            # nothing is in flight).
            schedule.finish(timeout)
            return
        schedule._in_flight = None
        pending, flight.pending = flight.pending, None
        schedule._transport.wait(pending, timeout)
        if self._check:
            want = flight.sequence % schedule._modulus
            for peer, tag, message in entry.check_recvs:
                got = message.buffer[-1].item()
                if not got == want:
                    raise SequenceMismatch(
                        f"rank {schedule._plan.rank}, schedule {schedule.schedule_id}, "
                        f"{entry.name}: the message from rank {peer} (tag {tag}) carries "
                        f"exchange {got!r}, but this rank is at exchange {want}; the ranks ran "
                        "different numbers of exchanges of this schedule"
                    )
        field, n, m = self.field, self._n, self._m
        if self._planes:
            scatter, axis, inner, buffer = (
                self._scatter_planes,
                self._axis,
                self._inner,
                entry.recv_kernel,
            )
            for begin, count, offset in entry.recv_blocks:
                scatter(field, buffer, offset, begin, count, axis, inner, n, m)
        elif entry.add:
            targets, offsets, positions, count = entry.recv_rows
            if count:
                self._add_rows_csr(
                    field, targets, offsets, positions, entry.recv_kernel, count, n, m
                )
        else:
            rows, positions, count = entry.recv_rows
            if count:
                self._scatter_rows(field, rows, positions, entry.recv_kernel, count, n, m)

    def exchange(self, entry: _PassEntry, timeout: float | None = None) -> None:
        """:meth:`start` then :meth:`finish`."""
        self.start(entry)
        self.finish(timeout)

    def poison(self, entry: _PassEntry) -> None:
        """:meth:`ExchangeSchedule.poison` of pass ``entry``, for this field."""
        schedule = self.schedule
        if entry.add:
            raise ScheduleError(
                f"schedule {schedule.schedule_id}: the {entry.name} pass adds into owned "
                "entries; only an overwriting pass can be poisoned"
            )
        if entry.poison_source is None:
            entry.poison_source = schedule._poison_source(entry.name)
        if schedule._in_flight is not None:
            schedule._check_idle()
        source = entry.poison_source
        field, n, m = self.field, self._n, self._m
        if self._planes:
            scatter, axis, inner = self._scatter_planes, self._axis, self._inner
            for begin, count, _ in entry.recv_blocks:
                scatter(field, source, 0, begin, count, axis, inner, n, m)
        else:
            rows, positions, count = entry.recv_rows
            if count:
                self._scatter_rows(field, rows, positions, source, count, n, m)


class ScheduleFactory:
    """Builds :class:`ExchangeSchedule` objects and numbers them in program order.

    ``ctx.schedules`` is the factory of a context. Every rank must build the same schedules in
    the same order: the n-th schedule built gets ``schedule_id = n`` on every rank, and
    building is collective (one ``allgather_object``, plus one more when :meth:`nodes` has to
    gather the label-to-rank map).
    """

    def __init__(self, transport: Transport, *, profile: str | None = None) -> None:
        self._transport = transport
        self._next_id = 0
        self._profile_mode = (
            profile_mode_from_environment() if profile is None else check_profile_mode(profile)
        )
        self._profiles: list[ExchangeProfile] = []
        self._records: list[dict[str, Any]] = []

    @property
    def built(self) -> int:
        """Number of schedule IDs handed out so far."""
        return self._next_id

    @property
    def profile_mode(self) -> str:
        """``off``, ``host`` or ``sync``: the profiling of every schedule this factory builds."""
        return self._profile_mode

    def profiles(self) -> list[dict[str, Any]]:
        """The profile of every schedule built so far, in build order; empty when off."""
        return [profile.as_dict() for profile in self._profiles]

    def records(self) -> list[dict[str, Any]]:
        """What every schedule built so far holds, in build order, for a run record.

        Each entry: ``schedule_id``, ``label``, ``kind``, ``dtype``, ``components``,
        ``peers``, ``check``, ``staging_bytes`` (send and receive buffers of every pass) and
        ``staging_location`` (``host``, the Torch device of a device transport, or ``none``
        for a redistribution on one rank).
        """
        return [dict(record) for record in self._records]

    def rows(
        self,
        num_rows: int,
        owned_rows_by_rank: Mapping[int, Sequence[int]],
        ghost_rows_by_rank: Mapping[int, Sequence[int]],
        *,
        global_ids: Sequence[int] | None = None,
        components: Sequence[int] = (),
        dtype: Any = np.float64,
        check: bool = False,
        timeout: float | None = None,
        label: str | None = None,
    ) -> ExchangeSchedule:
        """A row schedule from explicit per-rank row lists; arguments as :func:`plan_rows`."""
        t = self._transport
        return self._build(
            lambda sid: plan_rows(
                t.rank(),
                t.size(),
                sid,
                num_rows,
                owned_rows_by_rank,
                ghost_rows_by_rank,
                global_ids=global_ids,
                components=components,
                dtype=dtype,
                check=check,
            ),
            timeout,
            label,
        )

    def nodes(
        self,
        partition: NodePartition,
        *,
        rank_of_label: Mapping[int, int] | None = None,
        components: Sequence[int] = (),
        dtype: Any = np.float64,
        check: bool = False,
        timeout: float | None = None,
        label: str | None = None,
    ) -> ExchangeSchedule:
        """A row schedule for one :class:`~tidist.partition.NodePartition` piece per rank.

        Without ``rank_of_label`` the factory gathers every rank's ``partition.label`` and maps
        labels to ranks with :func:`~tidist.partition.rank_of_labels`.
        """
        t = self._transport
        if rank_of_label is None:
            rank_of_label = self._gather_labels(lambda: partition.label, timeout)
        rank_of_label = dict(rank_of_label)
        schedule = self._build(
            lambda sid: plan_nodes(
                partition,
                t.rank(),
                t.size(),
                sid,
                rank_of_label,
                components=components,
                dtype=dtype,
                check=check,
            ),
            timeout,
            label,
        )
        schedule.rank_of_label = rank_of_label
        return schedule

    def slab(
        self,
        partition: SlabPartition,
        *,
        components: Sequence[int] = (),
        dtype: Any = np.float64,
        check: bool = False,
        timeout: float | None = None,
        label: str | None = None,
    ) -> ExchangeSchedule:
        """The halo refresh of a :class:`~tidist.partition.SlabPartition`; see :func:`plan_slab`."""
        t = self._transport
        return self._build(
            lambda sid: plan_slab(
                partition, t.rank(), sid, components=components, dtype=dtype, check=check
            ),
            timeout,
            label,
        )

    def redistribution(
        self,
        source: Any,
        destination: Any,
        *,
        lead: int = 1,
        trail: int = 1,
        dtype: Any = np.float64,
        check: bool = False,
        max_staging_elements: int = _INT32_MAX,
        max_message_bytes: int = 1 << 30,
        timeout: float | None = None,
        label: str | None = None,
    ) -> Any:
        """A :class:`~tidist.redistribution.Redistribution` between two
        :class:`~tidist.redistribution.BoxLayout` decompositions of one grid; arguments as
        :func:`~tidist.redistribution.plan_redistribution`.

        It takes the next schedule number, so its tags differ from every other schedule's, and
        appears in :meth:`records` with kind ``redistribution`` and components
        ``[lead, trail]``. Collective, like every build. It is not profiled; see
        :meth:`~tidist.redistribution.BoundRedistribution.counters`.

        Raises:
            RedistributionError: on every rank alike.
        """
        from .redistribution import Redistribution, plan_redistribution

        t = self._transport
        sid = self._take_id()
        built = Redistribution(
            t,
            sid,
            lambda: plan_redistribution(
                source,
                destination,
                t.rank(),
                lead=lead,
                trail=trail,
                dtype=dtype,
                check=check,
                max_staging_elements=max_staging_elements,
                max_message_bytes=max_message_bytes,
            ),
            timeout=timeout,
            label=label,
        )
        plan = built.plan
        peers = {b.peer for b in (*plan.forward_sends, *plan.forward_recvs)}
        self._records.append(
            {
                "schedule_id": sid,
                "label": label,
                "kind": "redistribution",
                "dtype": str(plan.dtype),
                "components": [plan.lead, plan.trail],
                "peers": sorted(peers),
                "check": plan.check,
                "staging_bytes": built.staging_bytes(),
                "staging_location": built.staging_location(),
            }
        )
        return built

    def layout(
        self,
        layout: Any,
        *,
        check: bool = False,
        timeout: float | None = None,
        label: str | None = None,
    ) -> ExchangeSchedule:
        """The schedule of a :class:`~tidist.layout.FieldLayout` on this rank.

        Every rank first gathers the layout kind and, for node layouts, the piece label (as
        :meth:`nodes` does), so that ranks holding layouts of different kinds all raise the
        same :class:`ScheduleError`. A slab layout must be the layout of this rank.
        Collective, like every build.
        """
        t = self._transport
        try:
            kind = str(layout.kind)
            mine: tuple[str, int] | str = (kind, int(layout.label) if kind == "rows" else -1)
        except Exception as exc:
            mine = f"{type(exc).__name__}: {exc}"
        gathered = t.allgather_object(mine, timeout)
        bad = [f"rank {r}: {item}" for r, item in enumerate(gathered) if isinstance(item, str)]
        if bad:
            raise ScheduleError(f"layouts could not be read: {'; '.join(bad)}")
        kinds = {item[0] for item in gathered}
        if len(kinds) != 1:
            detail = ", ".join(f"rank {r}: {item[0]}" for r, item in enumerate(gathered))
            raise ScheduleError(f"ranks build schedules of different layout kinds ({detail})")
        rank_of_label = None
        if kinds == {"rows"}:
            try:
                rank_of_label = rank_of_labels([item[1] for item in gathered])
            except ValueError as exc:  # same list on every rank: every rank raises
                raise ScheduleError(str(exc)) from None
        return self._build_layout(layout, rank_of_label, check, timeout, label)

    def _build_layout(
        self,
        layout: Any,
        rank_of_label: Mapping[int, int] | None,
        check: bool,
        timeout: float | None,
        label: str | None,
    ) -> ExchangeSchedule:
        """Build the schedule of ``layout`` once the ranks have agreed on the layout kind and,
        for node layouts, on ``rank_of_label`` (collective: one validation gather)."""
        t = self._transport
        schedule = self._build(
            lambda sid: layout.plan(
                sid, rank=t.rank(), size=t.size(), rank_of_label=rank_of_label, check=check
            ),
            timeout,
            label,
        )
        if rank_of_label is not None:
            schedule.rank_of_label = dict(rank_of_label)
        return schedule

    def _gather_labels(
        self, read_label: Callable[[], Any], timeout: float | None
    ) -> dict[int, int]:
        """Gather every rank's piece label and map labels to ranks (collective).

        ``read_label`` is called inside the guarded part: a label that cannot be read or is
        not an integer travels as an error string, so that every rank leaves the gather and
        raises the same :class:`ScheduleError`.
        """
        try:
            mine: int | str = int(read_label())
        except Exception as exc:
            mine = f"{type(exc).__name__}: {exc}"
        labels = self._transport.allgather_object(mine, timeout)
        bad = [f"rank {r}: {item}" for r, item in enumerate(labels) if isinstance(item, str)]
        if bad:
            raise ScheduleError(f"partition labels could not be read: {'; '.join(bad)}")
        try:
            return rank_of_labels(labels)
        except ValueError as exc:  # same list on every rank: every rank raises
            raise ScheduleError(str(exc)) from None

    def _take_id(self) -> int:
        """The next schedule number; every rank takes the same numbers in the same order."""
        if self._next_id > MAX_SCHEDULE_ID:
            raise ScheduleError(
                f"more than {MAX_SCHEDULE_ID + 1} schedules; the tag layout has no room for more"
            )
        sid = self._next_id
        self._next_id += 1
        return sid

    def _build(
        self,
        planner: Callable[[int], SchedulePlan],
        timeout: float | None,
        label: str | None = None,
    ) -> ExchangeSchedule:
        sid = self._take_id()
        # Any planning exception is reported through the validation collective, so the peers
        # raise the same ScheduleError instead of waiting in the gather. KeyboardInterrupt and
        # SystemExit are not Exceptions and propagate as they are.
        cause: Exception | None = None
        try:
            plan, error = planner(sid), None
        except Exception as exc:
            plan, error, cause = None, f"{type(exc).__name__}: {exc}", exc
        try:
            schedule = ExchangeSchedule(
                self._transport,
                plan,
                error=error,
                timeout=timeout,
                label=label,
                profile=self._profile_mode,
            )
        except ScheduleError as exc:
            if cause is not None:
                raise exc from cause
            raise
        if schedule.profile is not None:
            self._profiles.append(schedule.profile)
        plan = schedule.plan
        self._records.append(
            {
                "schedule_id": plan.schedule_id,
                "label": label,
                "kind": plan.kind,
                "dtype": str(plan.dtype),
                "components": list(plan.components),
                "peers": list(plan.peers),
                "check": plan.check,
                "staging_bytes": schedule.staging_bytes(),
                "staging_location": schedule.staging_location(),
            }
        )
        return schedule


# -- helpers ----------------------------------------------------------------------------------


def _make_staging(transport: Transport, plan: SchedulePlan, p: ExchangePass) -> _Staging:
    extra = 1 if plan.check else 0
    send, send_messages, send_offsets = _allocate(transport, plan.dtype, p.sends, extra)
    recv, recv_messages, recv_offsets = _allocate(transport, plan.dtype, p.recvs, extra)
    staging = _Staging(send, recv, send_messages, recv_messages, send_offsets, recv_offsets)
    if plan.kind != "rows":
        return staging
    size = plan.row_size
    staging.send_rows, staging.send_positions = _row_maps(p.sends, send_offsets, size)
    recv_rows, recv_positions = _row_maps(p.recvs, recv_offsets, size)
    if p.op == OVERWRITE:
        staging.recv_rows, staging.recv_positions = recv_rows, recv_positions
    else:
        # Receives are concatenated in ascending peer order; a stable sort by row keeps that
        # order among the contributions to one row.
        order = np.argsort(recv_rows, kind="stable")
        targets, counts = np.unique(recv_rows[order], return_counts=True)
        staging.add_targets = targets.astype(np.int32)
        staging.add_offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        staging.add_positions = recv_positions[order].astype(np.int32)
    return staging


def _allocate(
    transport: Transport, dtype: np.dtype, transfers: Sequence[Transfer], extra: int
) -> tuple[Any, list[Message], list[int]]:
    offsets, total = [], 0
    for t in transfers:
        offsets.append(total)
        total += t.elements + extra
    allocate = getattr(transport, "allocate_buffer", None)
    buffer = allocate(total, dtype) if callable(allocate) else np.zeros(total, dtype=dtype)
    messages = [
        Message(t.peer, t.tag, buffer[o : o + t.elements + extra])
        for t, o in zip(transfers, offsets, strict=True)
    ]
    return buffer, messages, offsets


def _row_maps(
    transfers: Sequence[Transfer], offsets: Sequence[int], row_size: int
) -> tuple[np.ndarray, np.ndarray]:
    rows = [t.rows for t in transfers]
    positions = [
        o + row_size * np.arange(t.count, dtype=np.int64)
        for t, o in zip(transfers, offsets, strict=True)
    ]
    return (
        np.concatenate([np.empty(0, np.int64), *rows]).astype(np.int32),
        np.concatenate([np.empty(0, np.int64), *positions]).astype(np.int32),
    )


def _to_ndarray(values: np.ndarray) -> Any:
    """An int32 Taichi ndarray holding ``values``; padded to one element when empty."""
    import taichi as ti

    array = ti.ndarray(ti.i32, shape=max(1, len(values)))
    padded = np.zeros(max(1, len(values)), dtype=np.int32)
    padded[: len(values)] = values
    array.from_numpy(padded)
    return array


def _poison(dtype: np.dtype) -> Any:
    if dtype.kind == "f":
        return np.nan
    return int(np.iinfo(dtype).min)


def _kernel_array(buffer: Any) -> Any:
    """Pass the backing Taichi ndarray, not its offset-aware transport view."""
    return getattr(buffer, "kernel_array", buffer)


def _fill(buffer: Any, value: Any) -> None:
    """Fill a NumPy or Torch staging buffer (in place, on the tensor's stream)."""
    if isinstance(buffer, np.ndarray):
        buffer.fill(value)
    else:
        buffer.fill_(value)


def _length(buffer: Any) -> int:
    return int(buffer.size) if isinstance(buffer, np.ndarray) else int(buffer.numel())


def _write_host(buffer: Any, offset: int, values: np.ndarray) -> None:
    """Copy host values into ``buffer[offset:]`` (NumPy, or a Torch tensor on any device)."""
    if isinstance(buffer, np.ndarray):
        buffer[offset : offset + values.size] = values
        return
    if hasattr(buffer, "kernel_array"):
        if values.size:
            # This helper is only used by the explicit host-array entry point.
            scratch = buffer.kernel_array.to_numpy()
            scratch[offset : offset + values.size] = values
            buffer.kernel_array.from_numpy(scratch)
        return
    import torch

    buffer[offset : offset + values.size].copy_(torch.from_numpy(np.ascontiguousarray(values)))


def _read_host(buffer: Any, offset: int, count: int) -> np.ndarray:
    """``buffer[offset:offset + count]`` as a host array (a copy for a device tensor)."""
    if isinstance(buffer, np.ndarray):
        return buffer[offset : offset + count]
    if hasattr(buffer, "kernel_array"):
        return buffer.kernel_array.to_numpy()[offset : offset + count]
    return buffer[offset : offset + count].cpu().numpy()


def _traffic(plan: SchedulePlan, p: ExchangePass) -> PassTraffic:
    """Messages and bytes one exchange of pass ``p`` moves on this rank (see tidist.profile)."""
    extra = 1 if plan.check else 0
    itemsize = plan.dtype.itemsize

    def remote(transfers: Sequence[Transfer]) -> list[int]:
        return [t.elements + extra for t in transfers if t.peer != plan.rank and t.elements + extra]

    sent, received = remote(p.sends), remote(p.recvs)
    local = sum(t.elements + extra for t in p.sends if t.peer == plan.rank)
    return PassTraffic(
        messages_sent=len(sent),
        messages_received=len(received),
        bytes_sent=sum(sent) * itemsize,
        bytes_received=sum(received) * itemsize,
        local_copy_bytes=local * itemsize,
    )


def _digest(global_ids: np.ndarray) -> str:
    data = np.ascontiguousarray(global_ids, dtype="<i8").tobytes()
    return hashlib.blake2b(data, digest_size=12).hexdigest()


def _peer_channel(t: Transfer) -> tuple[int, int]:
    return (t.peer, t.channel)


def _check_rank(rank: int, size: int) -> None:
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError(f"size must be a positive int, got {size!r}")
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or not 0 <= rank < size:
        raise ValueError(f"rank must be an int in [0, {size}), got {rank!r}")


def _nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return int(value)


def _check_layout(dtype: Any, components: Sequence[int]) -> tuple[np.dtype, tuple[int, ...], int]:
    """Validate dtype and component shape; return them with the components per row."""
    try:
        dt = np.dtype(dtype)
    except TypeError:
        raise ValueError(f"dtype {dtype!r} is not a NumPy dtype") from None
    if dt not in FIELD_DTYPES:
        names = ", ".join(str(d) for d in FIELD_DTYPES)
        raise ValueError(f"dtype {dt} is not one of {names}")
    comp = tuple(int(c) for c in components)
    if len(comp) > 2 or any(c < 1 for c in comp):
        raise ValueError(f"components must be (), (n,) or (n, m) with positive n, m; got {comp}")
    return dt, comp, math.prod(comp)


def _row_lists(
    lists: Mapping[int, Sequence[int]], num_rows: int, rank: int, size: int, what: str
) -> dict[int, np.ndarray]:
    out = {}
    for peer, rows in lists.items():
        if isinstance(peer, bool) or not isinstance(peer, (int, np.integer)):
            raise ValueError(f"{what} {peer!r}: peer must be an int rank")
        peer = int(peer)
        if not 0 <= peer < size or peer == rank:
            raise ValueError(f"{what} {peer}: peer must be another rank in [0, {size})")
        array = np.asarray(rows)
        if array.ndim != 1 or not (array.size == 0 or np.issubdtype(array.dtype, np.integer)):
            raise ValueError(f"{what} {peer} must be a one-dimensional integer array")
        # A private, read-only copy: the plan's rows feed both its staging maps and its
        # signature, so a later in-place change of the caller's arrays must not reach either.
        array = np.array(array, dtype=np.int64, copy=True)
        array.setflags(write=False)
        if array.size and (array.min() < 0 or array.max() >= num_rows):
            raise ValueError(f"{what} {peer} fall outside the {num_rows} local rows")
        if np.unique(array).size != array.size:
            raise ValueError(f"{what} {peer} repeat a row")
        out[peer] = array
    return out


def _check_buffer_sizes(plan: SchedulePlan) -> None:
    extra = 1 if plan.check else 0
    for p in plan.passes.values():
        for side, transfers in (("send", p.sends), ("receive", p.recvs)):
            total = sum(t.elements + extra for t in transfers)
            if total > _INT32_MAX:
                raise ValueError(
                    f"{p.name} {side} staging would hold {total} elements, beyond the int32 "
                    "range of the pack kernels"
                )
