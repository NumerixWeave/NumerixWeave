"""Opt-in exchange profiling and the schedule records, on the host-memory transport.

Profiling counts each field exchange's messages and bytes from the plan and times its pack,
post, fence, wait and unpack phases; the records list every schedule's staging buffers. The
same counters run on the device transport (``test_device_transport_cpu.py``), so host-staged
and device-resident runs report comparable numbers.
"""

from __future__ import annotations

import pytest
from _helpers import tidist_schedule_programs as prog

from tidist.profile import PHASES, profile_mode_from_environment
from tidist.testing import run_ranks

RUN = {"timeout": 90}


@pytest.mark.parametrize(
    ("value", "mode"),
    [("", "off"), ("0", "off"), ("off", "off"), ("1", "host"), ("ON", "host"), ("sync", "sync")],
)
def test_profile_mode_from_the_environment(value, mode):
    assert profile_mode_from_environment({"NW_TIDIST_PROFILE": value}) == mode


def test_unknown_profile_mode_is_refused():
    with pytest.raises(ValueError, match="NW_TIDIST_PROFILE"):
        profile_mode_from_environment({"NW_TIDIST_PROFILE": "verbose"})


@pytest.mark.parametrize("n", [1, 2, 3])
def test_profile_counts_traffic_per_exchange_and_times_every_phase(n):
    exchanges = 3
    results = run_ranks(n, prog.profiled_slab, "host", exchanges, **RUN)
    plane = 4 * 2 * 3  # transverse points times components
    for result in results:
        (record,) = result["records"]
        assert record["label"] == "c_i" and record["kind"] == "planes"
        assert record["staging_location"] == "host" and record["check"]
        # Two faces sent and two received, each one plane plus the sequence word.
        assert record["staging_bytes"] == 4 * (plane + 1) * 4
        (profile,) = result["profiles"]
        assert profile["label"] == "c_i" and profile["mode"] == "host"
        assert profile["exchanges"] == exchanges
        per_exchange = profile["per_exchange"]["refresh"]
        if n == 1:  # the periodic wrap is a copy to the rank itself
            assert per_exchange["messages_sent"] == per_exchange["bytes_sent"] == 0
            assert per_exchange["local_copy_bytes"] == 2 * (plane + 1) * 4
        else:
            assert per_exchange["messages_sent"] == per_exchange["messages_received"] == 2
            assert per_exchange["bytes_sent"] == 2 * (plane + 1) * 4
            assert profile["bytes_received"] == exchanges * per_exchange["bytes_received"]
        assert tuple(profile["seconds"]) == PHASES
        assert profile["seconds"]["fence"] == 0.0  # host transports have no fences
        assert profile["seconds"]["pack"] > 0.0 and profile["seconds"]["unpack"] > 0.0


def test_profiling_off_records_schedules_but_no_profiles():
    (result,) = run_ranks(1, prog.profiled_slab, "off", 2, **RUN)
    assert result["profiles"] == []
    assert [r["label"] for r in result["records"]] == ["c_i"]


#: Per exchange, the expected order of device syncs, clock reads, kernels and transport
#: calls. Under ``sync`` the device is synchronised before each phase's clock starts, so the
#: pack and wait phases do not absorb device work queued before them.
EVENT_ORDER = {
    "off": ["pack", "post", "wait", "unpack"],
    "host": [
        *("clock", "pack", "clock"),
        *("clock", "post", "clock"),
        *("clock", "wait", "clock"),
        *("clock", "unpack", "clock"),
    ],
    "sync": [
        *("sync", "clock", "pack", "sync", "clock"),
        *("clock", "post", "clock"),
        *("sync", "clock", "wait", "sync", "clock"),
        *("clock", "unpack", "sync", "clock"),
    ],
}


@pytest.mark.parametrize("mode", sorted(EVENT_ORDER))
def test_sync_profile_fences_the_device_before_each_phase_starts(mode):
    results = run_ranks(2, prog.profile_event_order, mode, 2, **RUN)
    for per_exchange in results:
        assert per_exchange == [EVENT_ORDER[mode]] * 2
