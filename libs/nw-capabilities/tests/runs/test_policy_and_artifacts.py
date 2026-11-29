"""RunSpec boundary policy, safe staging, and artifact containment."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from nw_capabilities.contracts import (
    ArtifactDeclaration,
    EnvEntry,
    ResourceLimits,
    RunEventKind,
    RunSpec,
    StagingAction,
    StagingEntry,
)
from nw_capabilities.process_supervisor import ProcessSupervisor, RunPolicyError


@pytest.mark.anyio
@pytest.mark.parametrize(
    "argv",
    [
        ("sh", "-c", "exit 0"),
        ("bash", "-c", "exit 0"),
        ("zsh", "-c", "exit 0"),
        ("dash", "-c", "exit 0"),
        ("fish", "-c", "exit 0"),
        ("cmd.exe", "/c", "exit 0"),
        ("powershell.exe", "-Command", "exit 0"),
        ("pwsh", "-Command", "exit 0"),
        ("job.cmd",),
        ("job.ps1",),
        ("/usr/bin/env", "-Ssh", "-c", "exit 0"),
        ("/usr/bin/env", "-C", "/", "sh", "-c", "exit 0"),
        ("/usr/bin/env", "NAME=value", "--", "bash", "-c", "exit 0"),
    ],
)
async def test_shell_policy_rejects_direct_and_env_variants(
    tmp_path: Path,
    argv: tuple[str, ...],
) -> None:
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs")
    with pytest.raises(RunPolicyError, match="shell interpreter"):
        await supervisor.start(RunSpec(argv=argv))


@pytest.mark.anyio
async def test_shell_interpreters_and_env_shell_indirection_are_rejected(
    tmp_path: Path,
) -> None:
    shell = Path("/bin/sh")
    if not shell.exists():
        pytest.skip("exact POSIX shell hostile probe")
    marker = tmp_path / "shell-marker"
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs")
    try:
        with pytest.raises(RunPolicyError, match="shell interpreter"):
            await supervisor.start(RunSpec(argv=(str(shell), "-c", f"printf owned > {marker}")))
        with pytest.raises(RunPolicyError, match="shell interpreter"):
            await supervisor.start(
                RunSpec(argv=("/usr/bin/env", "sh", "-c", f"printf owned > {marker}"))
            )
        assert not marker.exists()

        approved = await supervisor.start(
            RunSpec(argv=(sys.executable, "-c", "print('structured argv')"))
        )
        assert (await supervisor.wait(approved.run_id, timeout=5)).kind == RunEventKind.COMPLETED
    finally:
        await supervisor.shutdown()


@pytest.mark.anyio
async def test_cwd_environment_and_staging_sources_are_policy_bounded(
    tmp_path: Path,
    run_spec: object,
) -> None:
    source_root = tmp_path / "inputs"
    source_root.mkdir()
    source = source_root / "case.txt"
    source.write_text("safe input\n", encoding="utf-8")
    supervisor = ProcessSupervisor(
        run_root=tmp_path / "runs",
        staging_roots=(source_root,),
        staging_source_resolver=lambda handle: source if handle == "input:case" else Path(handle),
        env_allowlist={"NW_TEST_VALUE"},
    )
    try:
        spec = run_spec(
            "staged",
            cwd="work",
            env=(EnvEntry(name="NW_TEST_VALUE", value="safe"),),
            staging=(
                StagingEntry(action=StagingAction.MKDIR, target="work"),
                StagingEntry(
                    action=StagingAction.COPY,
                    target="work/case.txt",
                    source="input:case",
                ),
            ),
            artifacts=(ArtifactDeclaration(name="result", path="work/result.txt", optional=False),),
        )
        status = await supervisor.start(spec)
        terminal = await supervisor.wait(status.run_id, timeout=5)
        assert terminal.kind == RunEventKind.COMPLETED

        with pytest.raises(RunPolicyError, match="cwd"):
            await supervisor.start(run_spec("staged", cwd="../outside"))
        with pytest.raises(RunPolicyError, match="environment"):
            await supervisor.start(
                run_spec("events", env=(EnvEntry(name="LD_PRELOAD", value="attack"),))
            )
        with pytest.raises(RunPolicyError, match="staging source"):
            await supervisor.start(
                run_spec(
                    "staged",
                    staging=(
                        StagingEntry(
                            action=StagingAction.COPY,
                            target="case.txt",
                            source=str(tmp_path / "outside.txt"),
                        ),
                    ),
                )
            )
    finally:
        await supervisor.shutdown()


@pytest.mark.anyio
async def test_copy_staging_uses_a_snapshot_not_a_reopened_source_path(
    tmp_path: Path,
    run_spec: object,
) -> None:
    source_root = tmp_path / "inputs"
    source_root.mkdir()
    source = source_root / "case.txt"
    source.write_text("SAFE\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET\n", encoding="utf-8")

    class SwapBeforeStage(ProcessSupervisor):
        def _stage(self, record: object) -> None:
            source.unlink()
            source.symlink_to(outside)
            super()._stage(record)  # type: ignore[arg-type]

    supervisor = SwapBeforeStage(
        run_root=tmp_path / "runs",
        staging_roots=(source_root,),
        staging_source_resolver=lambda _handle: source,
    )
    try:
        started = await supervisor.start(
            run_spec(
                "staged",
                staging=(
                    StagingEntry(
                        action=StagingAction.COPY,
                        target="case.txt",
                        source="input:case",
                    ),
                ),
                artifacts=(ArtifactDeclaration(name="result", path="result.txt", optional=False),),
            )
        )
        assert (await supervisor.wait(started.run_id, timeout=5)).kind == RunEventKind.COMPLETED
        result_handle = next(
            event.artifact.handle.handle
            for event in supervisor.events(started.run_id)
            if event.artifact is not None
        )
        relative = result_handle.split(f"artifact:{started.run_id}/", 1)[1]
        result_path = supervisor.run_root / started.run_id / relative
        assert result_path.read_text(encoding="utf-8") == "SAFE\n"
        assert "SECRET" not in result_path.read_text(encoding="utf-8")
    finally:
        await supervisor.shutdown()


@pytest.mark.anyio
async def test_copy_staging_snapshots_directory_tree_bytes_before_path_swap(
    tmp_path: Path,
    run_spec: object,
) -> None:
    source_root = tmp_path / "inputs"
    source = source_root / "tree"
    source.mkdir(parents=True)
    (source / "case.txt").write_text("SAFE TREE\n", encoding="utf-8")
    outside = tmp_path / "outside-tree"
    outside.mkdir()
    (outside / "case.txt").write_text("SECRET TREE\n", encoding="utf-8")

    class SwapTreeBeforeStage(ProcessSupervisor):
        def _stage(self, record: object) -> None:
            source.rename(source_root / "original-tree")
            source.symlink_to(outside, target_is_directory=True)
            super()._stage(record)  # type: ignore[arg-type]

    supervisor = SwapTreeBeforeStage(
        run_root=tmp_path / "runs",
        staging_roots=(source_root,),
        staging_source_resolver=lambda _handle: source,
    )
    try:
        started = await supervisor.start(
            run_spec(
                "staged",
                cwd="bundle",
                staging=(
                    StagingEntry(
                        action=StagingAction.COPY,
                        target="bundle",
                        source="input:tree",
                    ),
                ),
                artifacts=(
                    ArtifactDeclaration(
                        name="result",
                        path="bundle/result.txt",
                        optional=False,
                    ),
                ),
            )
        )
        assert (await supervisor.wait(started.run_id, timeout=5)).kind == RunEventKind.COMPLETED
        result_path = supervisor.run_root / started.run_id / "bundle" / "result.txt"
        assert result_path.read_text(encoding="utf-8") == "SAFE TREE\n"
        assert "SECRET" not in result_path.read_text(encoding="utf-8")
    finally:
        await supervisor.shutdown()


@pytest.mark.anyio
async def test_artifact_announcements_require_existing_contained_files(
    supervisor: ProcessSupervisor,
    run_spec: object,
) -> None:
    valid = await supervisor.start(
        run_spec(
            "events",
            "--tag",
            "artifact",
            artifacts=(ArtifactDeclaration(name="result", path="result.txt", optional=False),),
        )
    )
    await supervisor.wait(valid.run_id, timeout=5)
    artifact_events = [
        event for event in supervisor.events(valid.run_id) if event.kind == RunEventKind.ARTIFACT
    ]
    assert len(artifact_events) == 1
    assert artifact_events[0].artifact is not None
    assert artifact_events[0].artifact.handle.handle.startswith(f"artifact:{valid.run_id}/")

    for path in ("../outside.txt", "/tmp/outside.txt", "nested/../../outside.txt"):
        with pytest.raises(RunPolicyError, match="artifact"):
            await supervisor.start(
                run_spec("events", artifacts=(ArtifactDeclaration(name="bad", path=path),))
            )


@pytest.mark.anyio
async def test_process_cannot_announce_traversal_or_an_outside_symlink(
    supervisor: ProcessSupervisor,
    run_spec: object,
    tmp_path: Path,
) -> None:
    escaped = await supervisor.start(run_spec("artifact-escape"))
    await supervisor.wait(escaped.run_id, timeout=5)
    assert not any(
        event.kind == RunEventKind.ARTIFACT for event in supervisor.events(escaped.run_id)
    )
    assert any(
        event.diagnostic is not None and event.diagnostic.code == "artifact_path_rejected"
        for event in supervisor.events(escaped.run_id)
    )

    if os.name == "nt":
        return
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    symlink = await supervisor.start(run_spec("artifact-symlink", "--outside", str(outside)))
    await supervisor.wait(symlink.run_id, timeout=5)
    assert not any(
        event.kind == RunEventKind.ARTIFACT for event in supervisor.events(symlink.run_id)
    )


@pytest.mark.anyio
async def test_wall_clock_and_output_limits_are_enforced(
    supervisor: ProcessSupervisor,
    run_spec: object,
) -> None:
    timed = await supervisor.start(run_spec("sleep", limits=ResourceLimits(wall_time_seconds=1)))
    timeout_terminal = await supervisor.wait(timed.run_id, timeout=4)
    assert timeout_terminal.kind == RunEventKind.FAILED
    assert timeout_terminal.reason == "timeout"

    noisy = await supervisor.start(
        run_spec("large-output", limits=ResourceLimits(max_output_bytes=1024))
    )
    output_terminal = await supervisor.wait(noisy.run_id, timeout=4)
    assert output_terminal.kind == RunEventKind.FAILED
    assert output_terminal.reason == "output_limit"


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["event-flood", "structured-event-flood"])
async def test_event_amplification_is_bounded_and_fails_predictably(
    tmp_path: Path,
    run_spec: object,
    mode: str,
) -> None:
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs", max_events_per_run=64)
    try:
        started = await supervisor.start(run_spec(mode))
        terminal = await supervisor.wait(started.run_id, timeout=5)
        events = supervisor.events(started.run_id)

        assert terminal.kind == RunEventKind.FAILED
        assert terminal.reason == "event_limit"
        assert len(events) <= 64
        assert [event.sequence for event in events] == list(range(len(events)))
        assert len([event for event in events if event.is_terminal]) == 1
        assert any(
            event.diagnostic is not None and event.diagnostic.code == "run_event_limit_reached"
            for event in events
        )
    finally:
        await supervisor.shutdown()
