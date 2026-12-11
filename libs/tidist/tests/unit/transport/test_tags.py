"""Message tag packing: ``(schedule_id, channel, phase)`` within the MPI minimum tag bound."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from tidist.transport import (
    MAX_CHANNEL,
    MAX_SCHEDULE_ID,
    MAX_TAG,
    PHASE_ASSEMBLE,
    PHASE_REFRESH,
    check_tag,
    message_tag,
    split_tag,
)


def test_largest_key_packs_to_the_mpi_minimum_tag_bound():
    assert MAX_TAG == 32767
    assert message_tag(MAX_SCHEDULE_ID, MAX_CHANNEL, PHASE_ASSEMBLE) == MAX_TAG
    assert message_tag(0, 0, PHASE_REFRESH) == 0


def test_every_key_round_trips_and_tags_are_unique():
    seen = set()
    for sid, ch, ph in itertools.product(
        (0, 1, 2, 511, MAX_SCHEDULE_ID), range(MAX_CHANNEL + 1), (PHASE_REFRESH, PHASE_ASSEMBLE)
    ):
        tag = message_tag(sid, ch, ph)
        assert 0 <= tag <= MAX_TAG
        assert split_tag(tag) == (sid, ch, ph)
        seen.add(tag)
    assert len(seen) == 5 * (MAX_CHANNEL + 1) * 2


def test_tag_order_is_schedule_then_channel_then_phase():
    keys = list(itertools.product(range(3), range(MAX_CHANNEL + 1), range(2)))
    tags = [message_tag(*k) for k in keys]
    assert tags == sorted(tags)


@pytest.mark.parametrize(
    "args",
    [
        (MAX_SCHEDULE_ID + 1, 0, 0),
        (-1, 0, 0),
        (0, MAX_CHANNEL + 1, 0),
        (0, 0, 2),
        (0, 0, True),
        (1.0, 0, 0),
    ],
)
def test_out_of_range_parts_are_rejected(args):
    with pytest.raises(ValueError):
        message_tag(*args)


def test_check_tag_accepts_numpy_integers_and_rejects_the_rest():
    assert check_tag(np.int64(42)) == 42
    assert type(check_tag(np.int32(7))) is int
    for bad in (-1, MAX_TAG + 1, 3.0, "1", False):
        with pytest.raises(ValueError):
            check_tag(bad)
