"""Message tags for halo and interface exchanges.

Every exchange message is identified by the key ``(schedule_id, channel, phase)``:

* ``schedule_id`` (0..1023) is assigned to each exchange schedule at setup, in program order,
  so it is the same on every rank;
* ``channel`` (0..15) numbers the messages of one schedule between one rank pair, by the
  *sender-side* direction or field slot;
* ``phase`` is :data:`PHASE_REFRESH` (owners overwrite ghosts) or :data:`PHASE_ASSEMBLE`
  (ghost contributions are added into owners).

The key packs into one integer, ``(schedule_id << 5) | (channel << 1) | phase``. The largest
value is :data:`MAX_TAG` = 32767, the smallest ``MPI_TAG_UB`` the MPI standard allows, so the
same tag is valid for MPI and gloo. NCCL has no tags; there the transport posts messages in
``(peer, tag)`` order, which this packing makes identical to ``(peer, schedule_id, channel,
phase)`` order.

Epochs are not part of the tag. A schedule has at most one exchange in flight, and per-pair
message order (MPI non-overtaking, NCCL issue order, pipe order) separates successive
exchanges of the same schedule.
"""

from __future__ import annotations

import operator
from typing import NamedTuple

SCHEDULE_ID_BITS = 10
CHANNEL_BITS = 4
PHASE_BITS = 1

MAX_SCHEDULE_ID = (1 << SCHEDULE_ID_BITS) - 1  # 1023
MAX_CHANNEL = (1 << CHANNEL_BITS) - 1  # 15
PHASE_REFRESH = 0
PHASE_ASSEMBLE = 1

MAX_TAG = (1 << (SCHEDULE_ID_BITS + CHANNEL_BITS + PHASE_BITS)) - 1  # 32767


class TagKey(NamedTuple):
    """The decoded parts of a message tag."""

    schedule_id: int
    channel: int
    phase: int


def message_tag(schedule_id: int, channel: int, phase: int) -> int:
    """Pack ``(schedule_id, channel, phase)`` into a tag in ``[0, MAX_TAG]``.

    Raises:
        ValueError: a part is out of range or not an ``int``.
    """
    schedule_id = _check_part("schedule_id", schedule_id, MAX_SCHEDULE_ID)
    channel = _check_part("channel", channel, MAX_CHANNEL)
    phase = _check_part("phase", phase, PHASE_ASSEMBLE)
    return (schedule_id << (CHANNEL_BITS + PHASE_BITS)) | (channel << PHASE_BITS) | phase


def split_tag(tag: int) -> TagKey:
    """Inverse of :func:`message_tag`.

    Raises:
        ValueError: ``tag`` is outside ``[0, MAX_TAG]``.
    """
    tag = check_tag(tag)
    return TagKey(
        schedule_id=tag >> (CHANNEL_BITS + PHASE_BITS),
        channel=(tag >> PHASE_BITS) & MAX_CHANNEL,
        phase=tag & 1,
    )


def check_tag(tag: int) -> int:
    """Return ``tag`` as an ``int`` if it is an integer in ``[0, MAX_TAG]``.

    NumPy integers are accepted; ``bool`` is not.

    Raises:
        ValueError: ``tag`` is not an integer or is out of range.
    """
    return _check_part("message tag", tag, MAX_TAG)


def _check_part(name: str, value: int, upper: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an int in [0, {upper}], got {value!r}")
    try:
        index = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an int in [0, {upper}], got {value!r}") from None
    if not 0 <= index <= upper:
        raise ValueError(f"{name} must be an int in [0, {upper}], got {value!r}")
    return index
