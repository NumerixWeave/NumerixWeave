"""RunSpec is structured data; run events are ordered and forward-compatible."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    FORBIDDEN_RUNSPEC_KEYS,
    KNOWN_RUN_EVENT_KINDS,
    TERMINAL_RUN_EVENT_KINDS,
    ArtifactDeclaration,
    Diagnostic,
    DiagnosticSource,
    EnvEntry,
    ErrorCode,
    ErrorEnvelope,
    LogStream,
    ResourceHandle,
    ResourceLimits,
    RunArtifact,
    RunEvent,
    RunEventKind,
    RunLog,
    RunProgress,
    RunSpec,
    SemanticVersion,
    Severity,
    StagingAction,
    StagingEntry,
    is_terminal_run_event,
    validate_run_event_order,
)

V1 = SemanticVersion(major=1, minor=0, patch=0)


def _event(sequence: int, kind: str, **payload: object) -> RunEvent:
    return RunEvent(run_id="run-1", sequence=sequence, kind=kind, version=V1, **payload)


def _completed(sequence: int) -> RunEvent:
    return _event(sequence, RunEventKind.COMPLETED, exit_code=0)


def test_a_runspec_is_structured_not_a_shell_line() -> None:
    spec = RunSpec(
        argv=("python", "-m", "mockapp.run", "--case", "case.yaml"),
        env=(EnvEntry(name="MOCKAPP_THREADS", value="4"),),
        env_passthrough=("PATH", "HOME"),
        staging=(StagingEntry(action=StagingAction.WRITE, target="case.yaml", content="a: 1\n"),),
        limits=ResourceLimits(wall_time_seconds=3600, cpu_count=4),
        artifacts=(ArtifactDeclaration(name="results", path="results/*.vtu"),),
    )
    assert spec.argv[0] == "python"
    assert spec.limits.wall_time_seconds == 3600
    assert "shell" not in spec.model_dump()


def test_a_shell_string_cannot_be_smuggled_in_under_another_key() -> None:
    for key in sorted(FORBIDDEN_RUNSPEC_KEYS):
        with pytest.raises(ValidationError, match="must not carry"):
            RunSpec.model_validate({"argv": ["python"], key: "python run.py && rm -rf results"})


def test_argv0_must_be_an_executable_not_a_pipeline() -> None:
    for shelled in (
        "python run.py | tee log",
        "python run.py && echo done",
        "python run.py > out.txt",
        "python $(which run)",
        "python run.py; rm -rf /",
    ):
        with pytest.raises(ValidationError, match="looks like a shell line"):
            RunSpec(argv=(shelled,))
    # Arguments may still contain characters a shell would treat specially,
    # because nothing here is ever handed to a shell.
    RunSpec(argv=("python", "-c", "print(1 & 2)"))
    # A Windows path with spaces and parentheses is an executable, not a pipeline.
    RunSpec(argv=("C:\\Program Files (x86)\\Python\\python.exe", "-m", "mockapp.run"))


def test_argv_entries_are_non_empty_single_arguments() -> None:
    with pytest.raises(ValidationError, match="must name an executable"):
        RunSpec(argv=())
    with pytest.raises(ValidationError, match="is empty"):
        RunSpec(argv=("python", ""))
    with pytest.raises(ValidationError, match="NUL or newline"):
        RunSpec(argv=("python", "line1\nline2"))


def test_environment_entries_are_named_pairs() -> None:
    with pytest.raises(ValidationError, match="not a valid environment variable name"):
        EnvEntry(name="not a name", value="x")
    with pytest.raises(ValidationError, match="not a valid environment variable name"):
        EnvEntry(name="1STARTS_WITH_DIGIT", value="x")
    with pytest.raises(ValidationError, match="must be unique"):
        RunSpec(
            argv=("python",),
            env=(EnvEntry(name="A", value="1"), EnvEntry(name="A", value="2")),
        )


def test_staging_stays_inside_the_run_directory() -> None:
    for escape in ("../outside.txt", "a/../../b.txt", "/etc/passwd", "\\\\server\\share"):
        with pytest.raises(ValidationError):
            StagingEntry(action=StagingAction.WRITE, target=escape, content="x")
    StagingEntry(action=StagingAction.WRITE, target="nested/case.yaml", content="x")


def test_staging_payload_matches_its_action() -> None:
    with pytest.raises(ValidationError, match="must name a source"):
        StagingEntry(action=StagingAction.COPY, target="beam.msh")
    with pytest.raises(ValidationError, match="takes no source"):
        StagingEntry(action=StagingAction.WRITE, target="a.yaml", source="b.yaml", content="x")
    with pytest.raises(ValidationError, match="takes no content"):
        StagingEntry(action=StagingAction.MKDIR, target="results", content="x")


def test_limits_are_positive_when_present() -> None:
    assert ResourceLimits().wall_time_seconds is None
    with pytest.raises(ValidationError):
        ResourceLimits(wall_time_seconds=0)
    assert ResourceLimits().terminate_grace_seconds is None
    with pytest.raises(ValidationError):
        ResourceLimits(terminate_grace_seconds=0)


def test_progress_is_a_fraction_and_a_position() -> None:
    RunProgress(fraction=0.0)
    RunProgress(fraction=1.0, step=500, total_steps=500)
    with pytest.raises(ValidationError):
        RunProgress(fraction=1.5)
    with pytest.raises(ValidationError, match="must not exceed total_steps"):
        RunProgress(step=501, total_steps=500)


def test_known_event_kinds_must_carry_their_payload() -> None:
    with pytest.raises(ValidationError, match="must carry 'progress'"):
        _event(1, RunEventKind.PROGRESS)
    with pytest.raises(ValidationError, match="must carry 'log'"):
        _event(1, RunEventKind.LOG)
    with pytest.raises(ValidationError, match="must carry 'artifact'"):
        _event(1, RunEventKind.ARTIFACT)
    with pytest.raises(ValidationError, match="must carry 'diagnostic'"):
        _event(1, RunEventKind.DIAGNOSTIC)
    with pytest.raises(ValidationError, match="must carry 'error'"):
        _event(1, RunEventKind.FAILED)
    with pytest.raises(ValidationError, match="must carry an exit code"):
        _event(1, RunEventKind.COMPLETED)


def test_a_newer_producer_may_emit_a_kind_this_client_has_never_heard_of() -> None:
    """Event kinds are strings, so a compatible minor can add one (D-014)."""
    event = _event(1, "heartbeat", details={"uptime_seconds": 30})
    assert not event.is_known_kind
    assert not event.is_terminal
    assert event.model_dump(mode="json")["details"] == {"uptime_seconds": 30}
    assert "heartbeat" not in KNOWN_RUN_EVENT_KINDS


def test_exactly_three_kinds_end_a_run() -> None:
    assert {"completed", "failed", "cancelled"} == TERMINAL_RUN_EVENT_KINDS
    for kind in TERMINAL_RUN_EVENT_KINDS:
        assert is_terminal_run_event(kind)
    assert not is_terminal_run_event(RunEventKind.PROGRESS)


def test_a_conforming_stream_has_no_violations() -> None:
    events = (
        _event(0, RunEventKind.STARTED),
        _event(1, RunEventKind.LOG, log=RunLog(stream=LogStream.STDOUT, text="go\n")),
        _event(2, RunEventKind.PROGRESS, progress=RunProgress(fraction=0.5)),
        _event(
            3,
            RunEventKind.ARTIFACT,
            artifact=RunArtifact(
                name="results", handle=ResourceHandle(handle="artifact:run-1/results")
            ),
        ),
        _event(
            4,
            RunEventKind.DIAGNOSTIC,
            diagnostic=Diagnostic(
                code="slow",
                severity=Severity.WARNING,
                message="convergence was slow",
                source=DiagnosticSource.PROVIDER,
            ),
        ),
        _completed(5),
    )
    assert validate_run_event_order(events) == ()


def test_the_ordering_contract_catches_every_way_a_stream_can_lie() -> None:
    started = _event(0, RunEventKind.STARTED)
    assert "empty" in validate_run_event_order(())[0]

    out_of_order = (
        started,
        _event(2, RunEventKind.PROGRESS, progress=RunProgress()),
        _completed(1),
    )
    assert any("strictly increasing" in v for v in validate_run_event_order(out_of_order))

    no_start = (_event(0, RunEventKind.PROGRESS, progress=RunProgress()), _completed(1))
    assert any("expected 'started'" in v for v in validate_run_event_order(no_start))

    unterminated = (started,)
    assert any("no terminal event" in v for v in validate_run_event_order(unterminated))

    two_endings = (started, _completed(1), _event(2, RunEventKind.CANCELLED))
    assert any("2 terminal events" in v for v in validate_run_event_order(two_endings))

    after_the_end = (
        started,
        _completed(1),
        _event(2, RunEventKind.LOG, log=RunLog(stream=LogStream.STDERR, text="late\n")),
    )
    assert any("follow the terminal" in v for v in validate_run_event_order(after_the_end))

    late_start = (_event(7, RunEventKind.STARTED), _completed(8))
    assert any("expected 0" in v for v in validate_run_event_order(late_start))

    other_run = RunEvent(
        run_id="run-2", sequence=1, kind=RunEventKind.COMPLETED, version=V1, exit_code=0
    )
    assert any("run ids" in v for v in validate_run_event_order((started, other_run)))


def test_a_failed_run_carries_the_envelope_that_explains_it() -> None:
    failure = _event(
        1,
        RunEventKind.FAILED,
        error=ErrorEnvelope(
            code=ErrorCode.RUN_FAILED,
            message="the solver diverged at step 12",
            producer_version=V1,
        ),
    )
    assert failure.is_terminal
    assert failure.error is not None
    assert failure.error.code == ErrorCode.RUN_FAILED


def test_run_events_round_trip_through_json() -> None:
    event = _event(2, RunEventKind.PROGRESS, progress=RunProgress(fraction=0.25, stage="assemble"))
    assert RunEvent.model_validate(event.model_dump(mode="json")) == event
