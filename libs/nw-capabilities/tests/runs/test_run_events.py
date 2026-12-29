"""Ordered event storage and structured-process-line parsing."""

from __future__ import annotations

import pytest

from nw_capabilities.contracts import LogStream, RunEventKind
from nw_capabilities.run_events import OrderedRunEvents, parse_process_line


def test_plain_and_structured_process_lines_are_distinguished() -> None:
    plain = parse_process_line("ordinary text\n", LogStream.STDOUT)
    progress = parse_process_line(
        'NW_RUN_EVENT {"kind":"progress","progress":{"fraction":0.25}}\n',
        LogStream.STDOUT,
    )
    forged_terminal = parse_process_line(
        'NW_RUN_EVENT {"kind":"completed","exit_code":0}\n',
        LogStream.STDOUT,
    )

    assert plain.kind == RunEventKind.LOG
    assert plain.payload["log"].stream is LogStream.STDOUT
    assert progress.kind == RunEventKind.PROGRESS
    assert progress.payload["progress"].fraction == 0.25
    assert forged_terminal.kind == RunEventKind.LOG
    assert "completed" in forged_terminal.payload["log"].text


@pytest.mark.parametrize(("rank", "kept"), [("3", 3), ("-1", None), ("true", None), ('"0"', None)])
def test_a_log_line_keeps_a_valid_rank(rank: str, kept: int | None) -> None:
    line = 'NW_RUN_EVENT {"kind":"log","log":{"text":"step 1","rank":' + rank + "}}\n"

    log = parse_process_line(line, LogStream.STDERR).payload["log"]

    assert (log.text, log.rank, log.stream) == ("step 1", kept, LogStream.STDERR)


@pytest.mark.anyio
async def test_ordered_store_assigns_sequences_and_accepts_one_terminal() -> None:
    events = OrderedRunEvents("run-1")

    started = await events.append(RunEventKind.STARTED)
    completed = await events.append(RunEventKind.COMPLETED, exit_code=0)
    ignored = await events.append(RunEventKind.CANCELLED, reason="too late")

    assert [event.sequence for event in events.snapshot()] == [0, 1]
    assert started.sequence == 0
    assert completed.sequence == 1
    assert ignored is None
    assert events.terminal is completed


@pytest.mark.anyio
async def test_subscribers_can_replay_without_backpressuring_the_producer() -> None:
    events = OrderedRunEvents("run-1")
    await events.append(RunEventKind.STARTED)
    await events.append(
        RunEventKind.LOG, log=parse_process_line("a", LogStream.STDOUT).payload["log"]
    )

    replay = await events.wait_after(-1)

    assert [event.sequence for event in replay] == [0, 1]


@pytest.mark.anyio
async def test_replay_after_a_terminal_sequence_finishes_without_spinning() -> None:
    events = OrderedRunEvents("run-1")
    await events.append(RunEventKind.STARTED)
    await events.append(RunEventKind.COMPLETED, exit_code=0)

    replay = [event async for event in events.subscribe(after=99)]

    assert replay == []
