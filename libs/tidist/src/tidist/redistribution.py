"""Redistribution of a grid between two box decompositions, for example the transpose of a
distributed Fourier transform.

A halo schedule (:mod:`tidist.schedule`) copies a few planes between neighbours. A
redistribution moves every point: each rank holds one box of the global grid before the call
and another box after it, and the two decompositions may be cut along different axes and
stored in different axis orders. The module knows boxes, counts, staging and messages. It knows
nothing about transforms or wave numbers.

Layouts
    A :class:`BoxLayout` lists the global box of every rank and the storage order of the axes.
    A box may be empty (more ranks than planes). Storage has the exact extents of the box, no
    ghosts and no padding, with one leading axis (channels) and one trailing axis (2 for a
    complex number as a real and an imaginary part, else 1)::

        (lead, *BoxLayout.storage_shape(rank), trail)

    It is a C-contiguous NumPy array with any number of global axes, or a scalar Taichi field
    with exactly three. A rank whose box is empty passes ``None`` or a NumPy array of zero
    size, since a Taichi field cannot be empty.

Plan
    :func:`plan_redistribution` intersects this rank's box with every peer's box. All boxes are
    known to all ranks, so counts and offsets are computed on each rank without communication
    and agree. One plan serves both directions. A peer's block travels in **wire order**, the
    same in both directions: the leading axis, the global axes in ascending order, the trailing
    axis. The block that stays on the rank is copied directly and never staged.

Bounds
    Kernel indices are int32. A call that would need more than ``max_staging_elements`` in one
    buffer runs in several rounds over the leading axis. The number of leading entries per
    round follows from the largest block sum over all ranks, so every rank runs the same rounds.
    Counts are Python integers until they are known to fit. A peer's segment is cut into
    messages of at most ``max_message_bytes``, all with the same tag, in ascending offset; the
    transports match them in posted order.

Agreement and failure
    Building and binding are collective: a problem on any rank raises the same
    :class:`RedistributionError` on every rank, and nothing stays allocated. The calls
    themselves (:meth:`BoundRedistribution.forward`, :meth:`BoundRedistribution.inverse`) run
    inside solver products and check nothing collectively. An exception inside a call on several
    ranks ends the job (:func:`tidist.status.abort_entered_exchange`), because the peers may be
    waiting for this rank's messages; on one rank it is raised.

Transports
    The exchange is the ordinary ``post``/``wait`` of any transport named in
    :data:`REDISTRIBUTION_TRANSPORTS`; every other transport is refused by name. NumPy storage
    needs buffers the host can address, so it is refused on ``nccl`` and ``nccl_native``.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import operator
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .layout import INT32_MAX, LayoutLimitError
from .schedule import (
    _SEQUENCE_MODULUS,
    FIELD_DTYPES,
    ScheduleError,
    SequenceMismatch,
    _fill,
    _kernel_array,
    _length,
    _poison,
)
from .status import abort_entered_exchange
from .transport import (
    PHASE_ASSEMBLE,
    PHASE_REFRESH,
    Transport,
    message_tag,
    segment_messages,
)

__all__ = [
    "DEFAULT_MAX_MESSAGE_BYTES",
    "FORWARD",
    "INVERSE",
    "REDISTRIBUTION_TRANSPORTS",
    "Block",
    "BoundRedistribution",
    "BoxLayout",
    "Redistribution",
    "RedistributionError",
    "RedistributionPlan",
    "plan_redistribution",
    "split_extent",
]

Range = tuple[int, int]
"""A half-open range ``[begin, end)`` of global indices."""

FORWARD = "forward"
"""Direction from the source layout to the destination layout."""
INVERSE = "inverse"
"""Direction from the destination layout back to the source layout."""

DEFAULT_MAX_MESSAGE_BYTES = 1 << 30
"""Largest message by default. No transport then meets a byte count beyond int32."""

REDISTRIBUTION_TRANSPORTS = (
    "serial",
    "loopback",
    "gloo",
    "mpi",
    "torch_gloo",
    "nccl",
    "nccl_native",
)
"""Transports a redistribution accepts."""

_PHASES = {FORWARD: PHASE_REFRESH, INVERSE: PHASE_ASSEMBLE}


class RedistributionError(ScheduleError):
    """A redistribution could not be built or bound; the same message on every rank."""


# -- layouts ----------------------------------------------------------------------------------


def split_extent(extent: int, size: int) -> tuple[Range, ...]:
    """The range each of ``size`` ranks holds of ``extent`` planes.

    The first ``extent % size`` ranks hold one plane more, as in
    :meth:`tidist.partition.SlabPartition.owned_range`. With fewer planes than ranks the last
    ranks get the empty range ``(extent, extent)``.
    """
    extent, size = _positive(extent, "extent"), _positive(size, "size")
    base, extra = divmod(extent, size)
    starts = [r * base + min(r, extra) for r in range(size + 1)]
    return tuple(itertools.pairwise(starts))


@dataclass(frozen=True)
class BoxLayout:
    """Which box of a global grid every rank holds, and in which axis order it is stored.

    Attributes:
        global_shape: extents of the grid.
        boxes: ``boxes[rank][axis]`` is the range ``[begin, end)`` of that global axis.
        order: storage axis ``k`` holds global axis ``order[k]``.

    Raises:
        ValueError: a non-positive extent, a range outside the grid, an ``order`` that is no
            permutation, or boxes that overlap or leave points uncovered.
    """

    global_shape: tuple[int, ...]
    boxes: tuple[tuple[Range, ...], ...]
    order: tuple[int, ...]

    def __post_init__(self) -> None:
        shape = tuple(_positive(n, "a global extent") for n in self.global_shape)
        if not shape:
            raise ValueError("a box layout needs at least one global axis")
        boxes = tuple(
            tuple((operator.index(b), operator.index(e)) for b, e in box) for box in self.boxes
        )
        order = tuple(operator.index(a) for a in self.order)
        if not boxes:
            raise ValueError("a box layout needs at least one rank")
        if sorted(order) != list(range(len(shape))):
            raise ValueError(f"order {order} is not a permutation of the {len(shape)} global axes")
        for rank, box in enumerate(boxes):
            if len(box) != len(shape):
                raise ValueError(f"the box of rank {rank} has {len(box)} axes, not {len(shape)}")
            for axis, ((begin, end), extent) in enumerate(zip(box, shape, strict=True)):
                if not 0 <= begin <= end <= extent:
                    raise ValueError(
                        f"rank {rank}, axis {axis}: [{begin}, {end}) is not inside [0, {extent})"
                    )
        object.__setattr__(self, "global_shape", shape)
        object.__setattr__(self, "boxes", boxes)
        object.__setattr__(self, "order", order)
        # Disjoint boxes whose volumes add up to the grid cover it exactly once.
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                if _intersection(boxes[a], boxes[b]) is not None:
                    raise ValueError(f"the boxes of ranks {a} and {b} overlap")
        covered = sum(self.points(r) for r in range(len(boxes)))
        if covered != math.prod(shape):
            raise ValueError(f"the boxes cover {covered} of {math.prod(shape)} grid points")

    @classmethod
    def slabs(
        cls,
        global_shape: Sequence[int],
        size: int,
        *,
        axis: int,
        order: Sequence[int] | None = None,
    ) -> BoxLayout:
        """The grid cut into ``size`` slabs along ``axis`` with :func:`split_extent`; stored in
        ascending axis order unless ``order`` is given."""
        shape = tuple(global_shape)
        axis = operator.index(axis)
        if not 0 <= axis < len(shape):
            raise ValueError(f"axis {axis} is out of range for a {len(shape)}-D grid")
        ranges = split_extent(shape[axis], size)
        boxes = tuple(
            tuple(cut if a == axis else (0, n) for a, n in enumerate(shape)) for cut in ranges
        )
        return cls(shape, boxes, tuple(range(len(shape))) if order is None else tuple(order))

    @property
    def size(self) -> int:
        """Number of ranks."""
        return len(self.boxes)

    def extents(self, rank: int) -> tuple[int, ...]:
        """Local extents of ``rank`` by global axis."""
        return tuple(end - begin for begin, end in self.boxes[rank])

    def storage_shape(self, rank: int) -> tuple[int, ...]:
        """Local extents of ``rank`` by storage axis."""
        extents = self.extents(rank)
        return tuple(extents[a] for a in self.order)

    def points(self, rank: int) -> int:
        """Grid points of ``rank``."""
        return math.prod(self.extents(rank))

    def owner(self, index: Sequence[int]) -> int:
        """The rank that holds the global point ``index``."""
        point = tuple(operator.index(i) for i in index)
        if len(point) == len(self.global_shape):
            for rank, box in enumerate(self.boxes):
                if all(b <= i < e for i, (b, e) in zip(point, box, strict=True)):
                    return rank
        raise ValueError(f"point {point} is outside the grid {self.global_shape}")


# -- plan -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Block:
    """The points this rank exchanges with one peer: a non-empty global box.

    ``offset`` is the number of points of the lower-ranked peers in the same buffer.
    """

    peer: int
    begin: tuple[int, ...]
    end: tuple[int, ...]
    points: int
    offset: int

    @property
    def extent(self) -> tuple[int, ...]:
        """Extents of the box by global axis."""
        return tuple(e - b for b, e in zip(self.begin, self.end, strict=True))


@dataclass(frozen=True, eq=False)
class RedistributionPlan:
    """This rank's part of a redistribution: host data only, no transport and no Taichi.

    Attributes:
        source, destination: the two layouts of one grid.
        rank: this rank.
        lead: allocated leading extent (channels).
        trail: trailing extent, 2 for complex numbers stored as pairs.
        dtype: element type.
        check: whether each segment ends with the sequence word.
        max_staging_elements: bound of one staging buffer.
        max_message_bytes: bound of one message.
        forward_sends, forward_recvs: remote blocks of the forward direction, ascending peer.
            The inverse direction swaps them.
        self_block: the points that stay on this rank, or ``None``.
        lead_per_round: leading entries one round moves; the same on every rank.
        staging_elements: length of each of this rank's two staging buffers.
    """

    source: BoxLayout
    destination: BoxLayout
    rank: int
    lead: int
    trail: int
    dtype: np.dtype
    check: bool
    max_staging_elements: int
    max_message_bytes: int
    forward_sends: tuple[Block, ...]
    forward_recvs: tuple[Block, ...]
    self_block: Block | None
    lead_per_round: int
    staging_elements: int

    @property
    def size(self) -> int:
        """Number of ranks."""
        return self.source.size

    def sends(self, direction: str) -> tuple[Block, ...]:
        """The blocks this rank sends in ``direction``."""
        return self.forward_sends if _direction(direction) == FORWARD else self.forward_recvs

    def recvs(self, direction: str) -> tuple[Block, ...]:
        """The blocks this rank receives in ``direction``."""
        return self.forward_recvs if _direction(direction) == FORWARD else self.forward_sends

    def rounds(self, lead: int) -> tuple[Range, ...]:
        """The leading ranges a call moves one after the other."""
        step = self.lead_per_round
        return tuple((b, min(b + step, lead)) for b in range(0, lead, step))

    def segments(self, blocks: Sequence[Block], leads: int) -> tuple[tuple[int, int, int], ...]:
        """``(peer, offset, count)`` of each block in a buffer of ``leads`` leading entries.

        ``count`` includes the sequence word when the plan carries one.
        """
        extra = int(self.check)
        return tuple(
            (
                b.peer,
                leads * self.trail * b.offset + k * extra,
                leads * self.trail * b.points + extra,
            )
            for k, b in enumerate(blocks)
        )

    def key(self) -> bytes:
        """16-byte hash of what all ranks must agree on: the global inputs of the plan.

        The block lists, the self block and the staging length differ between ranks and are
        left out. They follow from the hashed values and the rank.
        """
        content = (
            [(x.global_shape, x.boxes, x.order) for x in (self.source, self.destination)],
            self.lead,
            self.trail,
            self.dtype.str,
            self.check,
            self.max_staging_elements,
            self.max_message_bytes,
            self.lead_per_round,
        )
        return hashlib.blake2b(repr(content).encode(), digest_size=16).digest()


def plan_redistribution(
    source: BoxLayout,
    destination: BoxLayout,
    rank: int,
    *,
    lead: int = 1,
    trail: int = 1,
    dtype: Any = np.float64,
    check: bool = False,
    max_staging_elements: int = INT32_MAX,
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
) -> RedistributionPlan:
    """Plan the move from ``source`` to ``destination`` and back, as seen from ``rank``.

    Raises:
        TypeError: a layout is not a :class:`BoxLayout`, or a count is not an integer.
        ValueError: the layouts describe different grids or rank counts, or an argument is out
            of range.
        LayoutLimitError: not even one leading entry fits ``max_staging_elements``.
    """
    for name, layout in (("source", source), ("destination", destination)):
        if not isinstance(layout, BoxLayout):
            raise TypeError(f"{name} must be a BoxLayout, got {type(layout).__name__}")
    if source.global_shape != destination.global_shape:
        raise ValueError(
            f"the layouts describe different grids: {source.global_shape} and "
            f"{destination.global_shape}"
        )
    size = source.size
    if destination.size != size:
        raise ValueError(f"the layouts have {size} and {destination.size} ranks")
    rank = operator.index(rank)
    if not 0 <= rank < size:
        raise ValueError(f"rank {rank} is outside [0, {size})")
    lead, trail = _positive(lead, "lead"), _positive(trail, "trail")
    try:
        dt = np.dtype(dtype)
    except TypeError:
        raise ValueError(f"dtype {dtype!r} is not a NumPy dtype") from None
    if dt not in FIELD_DTYPES:
        names = ", ".join(str(d) for d in FIELD_DTYPES)
        raise ValueError(f"dtype {dt} is not one of {names}")
    limit = _positive(max_staging_elements, "max_staging_elements")
    message = _positive(max_message_bytes, "max_message_bytes")
    for name, value in (("max_staging_elements", limit), ("max_message_bytes", message)):
        if value > INT32_MAX:
            raise ValueError(f"{name} {value} exceeds {INT32_MAX}")
    if message < dt.itemsize:
        raise ValueError(f"max_message_bytes {message} cannot hold one element of {dt}")

    # The largest remote point count of any rank and direction. It is global, so every rank
    # derives the same number of leading entries per round.
    worst = 0
    for r in range(size):
        kept = _intersection(source.boxes[r], destination.boxes[r])
        kept_points = 0 if kept is None else _volume(kept)
        worst = max(worst, source.points(r) - kept_points, destination.points(r) - kept_points)
    extra = int(bool(check))
    per_round = lead
    if worst:
        per_round = min(lead, (limit - (size - 1) * extra) // (worst * trail))
        if per_round < 1:
            raise LayoutLimitError(
                "staging",
                worst * trail + (size - 1) * extra,
                "one leading entry of the redistribution needs this many staging elements",
                bound=limit,
            )

    sends = _blocks(source.boxes[rank], destination, rank)
    recvs = _blocks(destination.boxes[rank], source, rank)
    kept = _intersection(source.boxes[rank], destination.boxes[rank])
    return RedistributionPlan(
        source=source,
        destination=destination,
        rank=rank,
        lead=lead,
        trail=trail,
        dtype=dt,
        check=bool(check),
        max_staging_elements=limit,
        max_message_bytes=message,
        forward_sends=sends,
        forward_recvs=recvs,
        self_block=None if kept is None else _block(rank, kept, 0),
        lead_per_round=per_round,
        staging_elements=max(
            per_round * trail * sum(b.points for b in blocks) + extra * len(blocks)
            for blocks in (sends, recvs)
        ),
    )


def _blocks(box: tuple[Range, ...], other: BoxLayout, rank: int) -> tuple[Block, ...]:
    """The non-empty intersections of ``box`` with the boxes of the other ranks."""
    blocks, offset = [], 0
    for peer, theirs in enumerate(other.boxes):
        common = None if peer == rank else _intersection(box, theirs)
        if common is not None:
            blocks.append(_block(peer, common, offset))
            offset += blocks[-1].points
    return tuple(blocks)


def _block(peer: int, box: tuple[Range, ...], offset: int) -> Block:
    return Block(peer, tuple(b for b, _ in box), tuple(e for _, e in box), _volume(box), offset)


def _intersection(a: tuple[Range, ...], b: tuple[Range, ...]) -> tuple[Range, ...] | None:
    box = tuple((max(p, r), min(q, s)) for (p, q), (r, s) in zip(a, b, strict=True))
    return box if all(begin < end for begin, end in box) else None


def _volume(box: tuple[Range, ...]) -> int:
    return math.prod(end - begin for begin, end in box)


# -- storage ----------------------------------------------------------------------------------


class _Side:
    """One bound storage: the array or field, its layout and how a block is copied."""

    def __init__(self, storage: Any, layout: BoxLayout, plan: RedistributionPlan) -> None:
        self.storage = storage
        self.order = layout.order
        self.shift = tuple(b for b, _ in layout.boxes[plan.rank])
        self.trail = plan.trail
        self.on_host = storage is None or isinstance(storage, np.ndarray)

    def host_view(self, block: Block, begin: int, end: int) -> np.ndarray:
        """``block`` of a NumPy storage, leading entries ``[begin, end)``, in wire order."""
        index = tuple(
            slice(block.begin[a] - self.shift[a], block.end[a] - self.shift[a]) for a in self.order
        )
        view = self.storage[(slice(begin, end), *index, slice(None))]
        ndim = len(self.order)
        axes = [1 + self.order.index(a) for a in range(ndim)]
        return view.transpose(0, *axes, ndim + 1)


def _check_storage(
    storage: Any, layout: BoxLayout, plan: RedistributionPlan, what: str, host_buffers: bool
) -> None:
    """Refuse a storage that does not fit; the caller reports it collectively."""
    shape = (plan.lead, *layout.storage_shape(plan.rank), plan.trail)
    empty = math.prod(shape) == 0
    if storage is None:
        if empty:
            return
        raise ValueError(f"the {what} is None, but this rank holds {shape}")
    if isinstance(storage, np.ndarray):
        if storage.shape != shape or storage.dtype != plan.dtype:
            raise ValueError(
                f"the {what} must be a {plan.dtype} array of shape {shape}, got {storage.dtype} "
                f"{storage.shape}"
            )
        if not (storage.flags.c_contiguous and storage.flags.writeable):
            raise ValueError(f"the {what} must be C-contiguous and writeable")
        if not empty and not host_buffers:
            raise ValueError(
                f"the {what} is a NumPy array, but the staging buffers are on the GPU; bind "
                "Taichi fields"
            )
        return
    from . import pack

    try:
        got, dtype, components = (
            tuple(storage.shape),
            pack.field_dtype(storage),
            pack.component_shape(storage),
        )
    except (AttributeError, TypeError):
        raise TypeError(
            f"the {what} must be a NumPy array or a scalar Taichi field, got "
            f"{type(storage).__name__}"
        ) from None
    if len(plan.source.global_shape) != 3:
        raise ValueError("a Taichi field needs a grid of exactly three axes")
    if got != shape or dtype != plan.dtype or components != ():
        raise ValueError(
            f"the {what} must be a scalar {plan.dtype} field of shape {shape}, got {dtype} {got} "
            f"with components {components}"
        )
    if math.prod(shape) > INT32_MAX:
        raise LayoutLimitError("flat_elements", math.prod(shape), f"the {what} field")


def _host_buffer(buffer: Any) -> np.ndarray | None:
    """The buffer as a NumPy array on the same memory, or ``None`` for a device buffer."""
    if isinstance(buffer, np.ndarray):
        return buffer
    if hasattr(buffer, "kernel_array") or getattr(buffer.device, "type", "") != "cpu":
        return None
    return buffer.numpy()


# -- the executable object --------------------------------------------------------------------


class Redistribution:
    """A planned redistribution with its two staging buffers; build it with
    :meth:`tidist.schedule.ScheduleFactory.redistribution`, which numbers it.

    The buffers are allocated once by the transport and shared by every binding, direction and
    channel count, so only one call may run at a time. On one rank there are no buffers.

    Construction is collective. ``planner`` returns this rank's plan; what it raises is reported
    on every rank.

    Raises:
        RedistributionError: on every rank alike, see the module docstring.
    """

    def __init__(
        self,
        transport: Transport,
        schedule_id: int,
        planner: Callable[[], RedistributionPlan],
        *,
        timeout: float | None = None,
        label: str | None = None,
    ) -> None:
        self._transport = transport
        self._id = schedule_id
        self._label = label
        self._send: Any = None
        self._recv: Any = None
        self._messages: dict[tuple[str, int], tuple[list[Any], list[Any]]] = {}
        self._sequence = 0
        self._active = False
        self._closed = False

        plan: RedistributionPlan | None = None
        cause: Exception | None = None
        try:
            name = transport.name()
            if name not in REDISTRIBUTION_TRANSPORTS:
                raise ValueError(
                    f"transport {name!r} does not carry a redistribution; use one of "
                    f"{REDISTRIBUTION_TRANSPORTS}"
                )
            plan = planner()
            if (plan.rank, plan.size) != (transport.rank(), transport.size()):
                raise ValueError(
                    f"the plan is for rank {plan.rank} of {plan.size}, the transport is rank "
                    f"{transport.rank()} of {transport.size()}"
                )
        except Exception as exc:
            cause = exc
        key = b"" if cause is not None or plan is None else plan.key()
        self._agree("could not be planned", cause, (schedule_id, key), timeout)
        assert plan is not None
        self._plan = plan
        self._modulus = _SEQUENCE_MODULUS[plan.dtype]
        if plan.size == 1:
            return
        cause = None
        try:
            allocate = getattr(transport, "allocate_buffer", None)
            if not callable(allocate):
                allocate = np.zeros
            self._send = allocate(plan.staging_elements, plan.dtype)
            self._recv = allocate(plan.staging_elements, plan.dtype)
        except Exception as exc:
            cause = exc
        try:
            self._agree("could not allocate its staging buffers", cause, None, timeout)
        except BaseException:
            self.close()
            raise

    def _agree(self, what: str, cause: Exception | None, key: Any, timeout: float | None) -> None:
        """Gather ``(error, key)`` and raise the same error on every rank if anything differs."""
        error = None if cause is None else f"{type(cause).__name__}: {cause}"
        gathered = self._transport.allgather_object((error, key), timeout)
        name = f"redistribution {self._id}" + (f" ({self._label})" if self._label else "")
        failed = [f"rank {r}: {e}" for r, (e, _) in enumerate(gathered) if e is not None]
        if failed:
            raise RedistributionError(f"{name} {what}: {'; '.join(failed)}") from cause
        differing = [r for r, (_, k) in enumerate(gathered) if k != gathered[0][1]]
        if differing:
            raise RedistributionError(
                f"{name}: ranks {differing} differ from rank 0 in the layouts, the leading or "
                "trailing extent, the dtype, the check flag, the limits or the schedule number"
            )

    # -- description ----------------------------------------------------------------------------

    @property
    def plan(self) -> RedistributionPlan:
        """This rank's plan."""
        return self._plan

    @property
    def schedule_id(self) -> int:
        """The schedule number that enters the message tags."""
        return self._id

    @property
    def label(self) -> str | None:
        """The name given at build time, or ``None``."""
        return self._label

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has run."""
        return self._closed

    def staging(self) -> tuple[Any, Any]:
        """The ``(send, receive)`` buffers, or ``(None, None)`` on one rank and after closing."""
        return self._send, self._recv

    def staging_bytes(self) -> int:
        """Bytes of the two staging buffers."""
        held = [b for b in (self._send, self._recv) if b is not None]
        return sum(_length(b) for b in held) * self._plan.dtype.itemsize

    def staging_location(self) -> str:
        """Where the staging buffers live: ``none``, ``host`` or the Torch or CUDA device."""
        if self._send is None:
            return "none"
        return "host" if isinstance(self._send, np.ndarray) else str(self._send.device)

    def __repr__(self) -> str:
        return (
            f"Redistribution(id={self._id}, rank={self._plan.rank} of {self._plan.size}, "
            f"grid={self._plan.source.global_shape}, dtype={self._plan.dtype})"
        )

    # -- use ------------------------------------------------------------------------------------

    def bind(
        self, source: Any, destination: Any, *, timeout: float | None = None
    ) -> BoundRedistribution:
        """Check the two storages of this rank and return the callable object (collective).

        Raises:
            RedistributionError: on every rank, when a storage of any rank has the wrong shape,
                dtype or kind, or the two share memory.
        """
        cause: Exception | None = None
        try:
            if self._closed:
                raise ValueError("the redistribution is closed")
            plan = self._plan
            host = plan.size == 1 or _host_buffer(self._send) is not None
            _check_storage(source, plan.source, plan, "source", host)
            _check_storage(destination, plan.destination, plan, "destination", host)
            if source is not None and destination is not None:
                arrays = [isinstance(s, np.ndarray) for s in (source, destination)]
                if source is destination or (
                    all(arrays) and np.may_share_memory(source, destination)
                ):
                    raise ValueError("source and destination share memory")
                if arrays[0] != arrays[1] and plan.self_block is not None:
                    raise ValueError(
                        "source and destination must both be NumPy arrays or both be Taichi fields"
                    )
        except Exception as exc:
            cause = exc
        self._agree("could not be bound", cause, None, timeout)
        return BoundRedistribution(self, source, destination)

    def close(self) -> None:
        """Drop the staging buffers; later calls raise. Idempotent."""
        self._closed = True
        self._messages = {}
        self._send = self._recv = None

    def _message_lists(self, direction: str, leads: int) -> tuple[list[Any], list[Any]]:
        """The send and receive messages of a round of ``leads`` leading entries, built once."""
        held = self._messages.get((direction, leads))
        if held is None:
            plan = self._plan
            tag = message_tag(self._id, 0, _PHASES[direction])
            held = tuple(
                segment_messages(
                    buffer,
                    plan.segments(blocks, leads),
                    tag=tag,
                    itemsize=plan.dtype.itemsize,
                    max_message_bytes=plan.max_message_bytes,
                )
                for buffer, blocks in (
                    (self._send, plan.sends(direction)),
                    (self._recv, plan.recvs(direction)),
                )
            )
            self._messages[(direction, leads)] = held
        return held


class BoundRedistribution:
    """A :class:`Redistribution` bound to this rank's source and destination storage.

    Every rank must make the same calls in the same order with the same ``lead``.
    """

    def __init__(self, owner: Redistribution, source: Any, destination: Any) -> None:
        self._owner = owner
        self._source = _Side(source, owner.plan.source, owner.plan)
        self._destination = _Side(destination, owner.plan.destination, owner.plan)
        self._counters = {
            "forward_calls": 0,
            "inverse_calls": 0,
            "messages_sent": 0,
            "messages_received": 0,
            "bytes_sent": 0,
            "bytes_received": 0,
            "seconds": 0.0,
        }

    def forward(self, lead: int | None = None, timeout: float | None = None) -> None:
        """Overwrite the destination with the source, leading entries ``[0, lead)`` (all by
        default). The other leading entries keep their values."""
        self._call(FORWARD, self._source, self._destination, lead, timeout)

    def inverse(self, lead: int | None = None, timeout: float | None = None) -> None:
        """Overwrite the source with the destination, leading entries ``[0, lead)``."""
        self._call(INVERSE, self._destination, self._source, lead, timeout)

    def counters(self) -> dict[str, Any]:
        """Calls, remote messages and bytes of this rank, and host seconds spent in the calls.

        On a device transport the last unpacking kernel may still run when a call returns.
        """
        return dict(self._counters)

    def _call(
        self, direction: str, src: _Side, dst: _Side, lead: int | None, timeout: float | None
    ) -> None:
        owner = self._owner
        started = time.perf_counter()
        try:
            if owner._closed:
                raise RedistributionError(f"{owner!r} is closed")
            if owner._active:
                raise RedistributionError(f"{owner!r} is already running a call")
            leads = owner.plan.lead if lead is None else operator.index(lead)
            if not 1 <= leads <= owner.plan.lead:
                raise ValueError(f"lead must be in [1, {owner.plan.lead}], got {leads}")
            owner._active = True
            try:
                for begin, end in owner.plan.rounds(leads):
                    self._round(direction, src, dst, begin, end, timeout)
            finally:
                owner._active = False
        except BaseException:
            # The peers may already wait for this rank's messages, where no status check
            # reaches them. On one rank this re-raises.
            abort_entered_exchange(owner._transport, f"{direction} redistribution {owner._id}")
        self._counters[f"{direction}_calls"] += 1
        self._counters["seconds"] += time.perf_counter() - started

    def _round(
        self, direction: str, src: _Side, dst: _Side, begin: int, end: int, timeout: float | None
    ) -> None:
        owner, plan = self._owner, self._owner.plan
        leads = end - begin
        if plan.size == 1:
            self._copy_kept(src, dst, begin, end)
            return
        sends, recvs = plan.sends(direction), plan.recvs(direction)
        send_segments, recv_segments = plan.segments(sends, leads), plan.segments(recvs, leads)
        for block, (_, offset, _) in zip(sends, send_segments, strict=True):
            _pack(src, block, begin, leads, owner._send, offset)
        owner._sequence += 1
        word = owner._sequence % owner._modulus
        if plan.check:
            for _, offset, count in send_segments:
                owner._send[offset + count - 1] = word
            _fill(owner._recv, _poison(plan.dtype))
        send_messages, recv_messages = owner._message_lists(direction, leads)
        pending = owner._transport.post(send_messages, recv_messages)
        self._copy_kept(src, dst, begin, end)
        owner._transport.wait(pending, timeout)
        if plan.check:
            for peer, offset, count in recv_segments:
                got = owner._recv[offset + count - 1].item()
                if not got == word:  # also true for a NaN left in place
                    raise SequenceMismatch(
                        f"rank {plan.rank}, {direction} redistribution {owner._id}: the segment "
                        f"from rank {peer} carries exchange {got!r}, but this rank is at exchange "
                        f"{word}; the ranks made different calls"
                    )
        for block, (_, offset, _) in zip(recvs, recv_segments, strict=True):
            _unpack(dst, block, begin, leads, owner._recv, offset)
        counters = self._counters
        counters["messages_sent"] += len(send_messages)
        counters["messages_received"] += len(recv_messages)
        counters["bytes_sent"] += sum(c for _, _, c in send_segments) * plan.dtype.itemsize
        counters["bytes_received"] += sum(c for _, _, c in recv_segments) * plan.dtype.itemsize

    def _copy_kept(self, src: _Side, dst: _Side, begin: int, end: int) -> None:
        """Copy the points that stay on this rank straight from storage to storage."""
        block = self._owner.plan.self_block
        if block is None:
            return
        if src.on_host:
            dst.host_view(block, begin, end)[...] = src.host_view(block, begin, end)
            return
        from . import pack

        pack.copy_box(
            src.storage,
            src.order,
            src.shift,
            dst.storage,
            dst.order,
            dst.shift,
            block.begin,
            block.extent,
            begin,
            end - begin,
            src.trail,
        )


def _wire(buffer: Any, block: Block, leads: int, trail: int, offset: int) -> np.ndarray:
    """The segment of ``block`` in a host buffer, shaped in wire order."""
    count = leads * trail * block.points
    return _host_buffer(buffer)[offset : offset + count].reshape(leads, *block.extent, trail)


def _pack(side: _Side, block: Block, begin: int, leads: int, buffer: Any, offset: int) -> None:
    if side.on_host:
        wire = _wire(buffer, block, leads, side.trail, offset)
        wire[...] = side.host_view(block, begin, begin + leads)
        return
    from . import pack

    pack.gather_box(
        side.storage,
        side.order,
        side.shift,
        block.begin,
        block.extent,
        begin,
        leads,
        side.trail,
        _kernel_array(buffer),
        offset,
    )


def _unpack(side: _Side, block: Block, begin: int, leads: int, buffer: Any, offset: int) -> None:
    if side.on_host:
        wire = _wire(buffer, block, leads, side.trail, offset)
        side.host_view(block, begin, begin + leads)[...] = wire
        return
    from . import pack

    pack.scatter_box(
        side.storage,
        side.order,
        side.shift,
        block.begin,
        block.extent,
        begin,
        leads,
        side.trail,
        _kernel_array(buffer),
        offset,
    )


# -- helpers ----------------------------------------------------------------------------------


def _direction(direction: str) -> str:
    if direction not in _PHASES:
        raise ValueError(f"direction must be {FORWARD!r} or {INVERSE!r}, got {direction!r}")
    return direction


def _positive(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
    if number < 1:
        raise ValueError(f"{name} must be at least 1, got {number}")
    return number
