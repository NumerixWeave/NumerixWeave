"""Run a frozen case, after the engineer has confirmed it in the terminal."""

from __future__ import annotations

import asyncio
import shlex
import sys
from collections import deque
from collections.abc import Callable, Iterable
from pathlib import Path

from ..contracts import DocumentSource, LogStream, RunEvent, RunEventKind, RunSpec, SourceFormat
from ..process_supervisor import ProcessSupervisor
from ..run_events import FAILURE_FILE
from ..services.documents import DocumentService
from ..services.runs import RunPreparationService
from .errors import CaseToolError
from .folders import usable_start_folder
from .lock import CASE_NAME, RUNS_FOLDER, ExperimentLock
from .software import installed_packages, package_differences
from .tools import CaseTools

_ANSWER = "run"
#: Lines of the application's error output that a failed run shows.
_ERROR_LINES = 15


def _start_folder(lock: ExperimentLock) -> Path | None:
    """Where the inputs were looked for at the freeze, so that the run looks there as well."""
    if lock.start_folder is None:
        return None
    return usable_start_folder(
        Path(lock.start_folder), "Not started: the start folder of the frozen case"
    )


def _prepare(tools: CaseTools, lock_file: Path) -> tuple[ExperimentLock, RunSpec]:
    """Compare the case, its inputs and the version with the lock, and prepare the same run."""
    file, _ = tools.folders.containing(lock_file)
    if not file.is_file():
        raise CaseToolError("file_missing", f"{file} is not a file.")
    lock = ExperimentLock.load(file)
    start_in = _start_folder(lock)
    changes = tools.lock_changes(lock, file.parent, start_in)
    with tools.exclusive():
        version = tools.registry.invocation_target(lock.app_id).distribution_version
        if version != lock.package_version:
            changes.append(
                f"{lock.package} is version {version}; the case was frozen with "
                f"{lock.package_version}."
            )
        if changes:
            raise CaseToolError(
                "lock_broken", "Not started: " + " ".join(changes) + " Freeze the case again."
            )
        _, folder = tools.folders.containing(Path(lock.frozen_from))
        policy = tools.case_policy(folder, start_in)
        source = DocumentSource(format=SourceFormat.YAML, path=lock.frozen_from)
        content = (file.parent / CASE_NAME).read_bytes()
        parsed = DocumentService(tools.registry, policy=policy).parse(lock.app_id, content, source)
        if parsed.document is None:  # pragma: no cover - the hash was just confirmed
            raise CaseToolError("case_unreadable", f"{file.parent / CASE_NAME} cannot be read.")
        spec = RunPreparationService(tools.registry, policy=policy).prepare_run(
            lock.app_id, parsed.document
        )
    if spec.staged_config_revision != lock.run_revision:
        raise CaseToolError(
            "lock_broken",
            "Not started: the application now makes another configuration of this case than at "
            "the freeze. Freeze the case again.",
        )
    return lock, spec


def _differences(lock: ExperimentLock) -> list[str]:
    """What is not as it was at the freeze and does not stop the run."""
    original = lock.original_note()
    return [
        *([original] if original else []),
        *package_differences(lock.packages, installed_packages()),
    ]


def _summary(lock: ExperimentLock, spec: RunSpec, runs: Path, differences: list[str]) -> str:
    """What the engineer reads before the start. "Unchanged" names only what was compared."""
    backend = (spec.model_extra or {}).get("backend", "")
    compared = ["the frozen case", *(["its input files"] if lock.inputs else [])]
    lines = [
        f"Case      {lock.frozen_from}",
        f"Frozen    {lock.frozen_at:%Y-%m-%d %H:%M} UTC",
        f"Unchanged {', '.join(compared)}, the configuration made of it",
        f"Runs with {lock.package} {lock.package_version}" + (f" on {backend}" if backend else ""),
        *([f"Start in  {lock.start_folder}"] if lock.start_folder else []),
        *(f"Input     {item.path}" for item in lock.inputs),
        f"Results   {runs}",
        *(f"Differs   {text}" for text in differences),
        *(f"Warning   {text}" for text in lock.warnings),
    ]
    return "\n".join(lines)


def _confirmed() -> bool:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise CaseToolError(
            "not_a_terminal",
            "Not started: a run is confirmed by a person in a terminal, and this is not one.",
        )
    return input(f"Type {_ANSWER} to start, or press Enter to stop: ").strip().lower() == _ANSWER


def _report(event: RunEvent) -> None:
    if event.progress is not None:
        print(f"{(event.progress.fraction or 0.0):4.0%}  {event.progress.message}", flush=True)
    elif event.diagnostic is not None:
        print(f"      {event.diagnostic.message}", flush=True)


async def _run(spec: RunSpec, runs: Path, errors: deque[str]) -> tuple[str, RunEvent]:
    supervisor = ProcessSupervisor(run_root=runs, env_allowlist=("HOME",))
    try:
        started = await supervisor.start(spec)
        async for event in supervisor.subscribe(started.run_id):
            _report(event)
            if event.log is not None and event.log.stream is LogStream.STDERR:
                errors.append(event.log.text.rstrip())
        return started.run_id, await supervisor.wait(started.run_id)
    finally:
        await supervisor.shutdown()


def _cause(run_folder: Path, errors: Iterable[str]) -> str:
    """What the application said about its failure, for the person at the terminal."""
    file = run_folder / FAILURE_FILE
    if file.is_file():
        lines = file.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return f"{lines[-1] if lines else 'No text.'}\nThe full error is in {file}."
    return "\n".join(line for line in errors if line)


def run_frozen_case(
    tools: CaseTools, lock_file: Path, *, confirmed: Callable[[], bool] = _confirmed
) -> int:
    """Show what will run, wait for the engineer's word, run it, and return an exit status."""
    lock, spec = _prepare(tools, lock_file)
    tools.close()  # the run starts its own process; free the memory of the idle ones
    runs = lock_file.resolve().parent / RUNS_FOLDER
    print(_summary(lock, spec, runs, _differences(lock)))
    if not confirmed():
        print("Nothing was started.")
        return 1
    # The question can stand on the screen for hours, and the answer is about what it showed.
    changes = tools.lock_changes(lock, runs.parent, _start_folder(lock))
    if changes:
        raise CaseToolError(
            "lock_broken", "Not started: " + " ".join(changes) + " Freeze the case again."
        )
    errors: deque[str] = deque(maxlen=_ERROR_LINES)
    try:
        run_id, last = asyncio.run(_run(spec, runs, errors))
    except KeyboardInterrupt:
        print(f"Stopped. What the run had written is in {runs}.")
        return 130
    print(f"Run folder: {runs / run_id}")
    quoted = shlex.quote(str(runs / run_id))
    if last.kind == RunEventKind.COMPLETED:
        print(f"Completed. Averages and extremes: numerixweave-capabilities results {quoted}")
        return last.exit_code or 0
    reason = last.error.message if last.error is not None else last.reason
    print(f"The run did not complete: {last.kind}. {reason}".rstrip())
    cause = _cause(runs / run_id, errors)
    if cause:
        print(cause)
    return last.exit_code or 1


__all__ = ["run_frozen_case"]
