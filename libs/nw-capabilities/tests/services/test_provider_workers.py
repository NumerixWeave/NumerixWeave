"""The long-lived provider processes: reuse, isolation, and clean ends."""

from __future__ import annotations

import gc
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities.provider_runtime import (
    ProviderLoadError,
    ProviderRefusal,
    ProviderRuntimeError,
    ProviderRuntimeTimeout,
    ProviderWorkerPool,
)


@pytest.fixture
def call(registry_for: Any) -> Any:
    registry = registry_for(("probed", "service_provider_targets:probed_registration"))
    target = registry.invocation_target("probed")

    def invoke(behaviour: str, *, timeout: float = 10.0, directory: Path | None = None) -> str:
        candidate = registry.workers.invoke(
            target,
            "recognize",
            (behaviour.encode(), None),
            timeout_seconds=timeout,
            start_timeout_seconds=60.0,
            directory=directory,
        )
        return candidate.reasons[0]

    invoke.registry = registry  # type: ignore[attr-defined]
    yield invoke
    registry.close()


def _ended(pid: int) -> bool:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def test_calls_share_one_process_that_is_not_this_one(call: Any) -> None:
    first, second = int(call("pid")), int(call("pid"))

    assert first == second != os.getpid()


def test_overlapping_calls_do_not_wait_for_each_other(call: Any) -> None:
    call("pid")
    slow = threading.Thread(target=call, args=("sleep",))
    slow.start()
    time.sleep(0.1)
    started = time.monotonic()
    call("pid")
    overlapping = time.monotonic() - started
    slow.join()

    assert overlapping < 1.4  # "sleep" takes 1.5 s
    assert len(call.registry.workers._idle) == 1


def test_a_call_can_name_the_directory_that_the_provider_works_in(
    call: Any, tmp_path: Path
) -> None:
    pid = call("pid")

    assert call("directory", directory=tmp_path) == str(tmp_path)
    assert call("directory") == str(Path.cwd())
    assert call("pid") == pid


def test_provider_output_never_reaches_the_protocol(call: Any) -> None:
    assert call("noise") == "noise survived"
    assert call("pid")


def test_a_refusal_and_an_exception_keep_the_process(call: Any) -> None:
    pid = call("pid")
    with pytest.raises(ProviderRefusal) as refused:
        call("refuse")
    with pytest.raises(ProviderRuntimeError, match="exploded") as failed:
        call("raise")

    assert refused.value.diagnostics[0].pointer == "/mode"
    assert failed.value.exception_type == "RuntimeError"
    assert call("pid") == pid


def test_a_timed_out_call_ends_the_process_and_the_next_call_gets_a_new_one(call: Any) -> None:
    pid = int(call("pid"))
    with pytest.raises(ProviderRuntimeTimeout) as raised:
        call("sleep", timeout=0.05)

    assert raised.value.stage == "provider-call"
    assert _ended(pid)
    assert int(call("pid")) != pid


def test_a_crashed_process_is_reported_and_replaced(call: Any) -> None:
    pid = int(call("pid"))
    with pytest.raises(ProviderRuntimeError, match="native code gave up"):
        call("abort")
    assert int(call("pid")) != pid


@pytest.mark.skipif(os.name != "posix", reason="uses POSIX signals")
def test_an_idle_process_killed_from_outside_is_replaced(call: Any) -> None:
    pid = int(call("pid"))
    os.kill(pid, signal.SIGKILL)
    time.sleep(0.1)

    assert int(call("pid")) != pid


def test_import_has_its_own_budget_and_its_own_failure(registry_for: Any) -> None:
    registry = registry_for(
        ("slow-import", "service_provider_targets:slow_import_registration"),
        ("broken-import", "service_provider_targets:broken_import_registration"),
    )
    slow = registry.invocation_target("slow-import")
    with pytest.raises(ProviderRuntimeTimeout) as timed_out:
        registry.workers.invoke(slow, "manifest", timeout_seconds=60.0, start_timeout_seconds=0.05)
    assert timed_out.value.stage == "provider-start"
    # The import takes longer than the call budget and must not use it up.
    registry.workers.invoke(slow, "manifest", timeout_seconds=0.4, start_timeout_seconds=60.0)
    with pytest.raises(ProviderLoadError, match="import exploded"):
        registry.workers.invoke(
            registry.invocation_target("broken-import"),
            "manifest",
            timeout_seconds=10.0,
            start_timeout_seconds=60.0,
        )
    registry.close()


def _in_background(function: Any, *arguments: Any) -> tuple[threading.Thread, list[Any]]:
    """Run a call that is expected to fail, and collect how it did."""
    outcome: list[Any] = []

    def run() -> None:
        try:
            outcome.append(function(*arguments))
        except Exception as exception:
            outcome.append(exception)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, outcome


@pytest.mark.skipif(os.name != "posix", reason="uses POSIX signals")
def test_close_ends_a_busy_process_with_what_it_started(call: Any, tmp_path: Path) -> None:
    file = tmp_path / "pids"
    thread, outcome = _in_background(lambda: call(f"work {file}", timeout=100.0))
    deadline = time.monotonic() + 60.0
    while not file.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    pids = [int(word) for word in file.read_text().split()]

    started = time.monotonic()
    call.registry.close()
    assert time.monotonic() - started < 5.0  # the work takes 120 s
    thread.join(timeout=5.0)

    assert not thread.is_alive() and isinstance(outcome[0], ProviderRuntimeError)
    assert all(_ended(pid) for pid in pids)
    assert not call.registry.workers._living
    assert int(call("pid")) not in pids


def test_no_process_starts_after_a_close_for_good(call: Any) -> None:
    pid = int(call("pid"))
    call.registry.close(for_good=True)
    call.registry.close()
    with pytest.raises(ProviderRuntimeError, match="closed for good"):
        call("pid")
    assert _ended(pid) and not call.registry.workers._living


def test_close_ends_a_process_that_is_still_starting(registry_for: Any) -> None:
    registry = registry_for(("slow-import", "service_provider_targets:slow_import_registration"))
    target = registry.invocation_target("slow-import")
    thread, outcome = _in_background(
        lambda: registry.workers.invoke(
            target, "manifest", timeout_seconds=10.0, start_timeout_seconds=60.0
        )
    )
    deadline = time.monotonic() + 10.0
    while not registry.workers._living and time.monotonic() < deadline:
        time.sleep(0.005)
    (worker,) = registry.workers._living
    registry.close()
    thread.join(timeout=5.0)

    assert not thread.is_alive() and isinstance(outcome[0], ProviderRuntimeError)
    assert worker.process.poll() is not None
    assert not registry.workers._living and not registry.workers._idle


def test_processes_end_with_close_and_with_their_pool(registry_for: Any) -> None:
    registry = registry_for(("probed", "service_provider_targets:probed_registration"))
    target = registry.invocation_target("probed")

    def pid_from(pool: ProviderWorkerPool) -> int:
        candidate = pool.invoke(
            target,
            "recognize",
            (b"pid", None),
            timeout_seconds=10.0,
            start_timeout_seconds=60.0,
        )
        return int(candidate.reasons[0])

    pool = ProviderWorkerPool()
    closed = pid_from(pool)
    pool.close()
    assert _ended(closed)
    dropped = pid_from(pool)
    del pool
    gc.collect()
    assert _ended(dropped)
