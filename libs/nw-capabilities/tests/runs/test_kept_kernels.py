"""The kernel folders that outlive a run: slots, locks, cleaning and the user's own settings.

The lock tests run on every platform, so on Windows they cover the ``msvcrt`` branch.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest

from nw_capabilities import kept_kernels
from nw_capabilities.contracts import RunSpec
from nw_capabilities.kept_kernels import (
    CACHE_BYTES,
    SLOT_LIMIT,
    SWITCH,
    UNUSED_SECONDS,
    KeptKernels,
    kernel_request,
    kernel_root,
    remove_unused,
    take_slot,
)
from nw_capabilities.process_supervisor import ProcessSupervisor

TIFEM = "tifem cpu f64"
TIPF = "tipf cuda f32"
PATH = "TI_OFFLINE_CACHE_FILE_PATH"
SIZE = "TI_OFFLINE_CACHE_MAX_SIZE_OF_FILES"
#: Names of the form that backend_key makes.
CURRENT = "nw-engine-0.1.0-0123456789ab"
OLD = "nw-engine-0.0.9-ba9876543210"
BUSY = "taichi-1.7.4-00112233aabb"

needs_links = pytest.mark.skipif(
    os.name == "nt", reason="making a link needs a privilege on Windows"
)

_HOLD_A_SLOT = """
import sys, time
from pathlib import Path
from nw_capabilities.kept_kernels import take_slot
slot, lock = take_slot(Path(sys.argv[1]), sys.argv[2])
print(slot.name, flush=True)
time.sleep(600)
"""

_REPORT_AND_WAIT = (
    "import json, os, pathlib, time; "
    "pathlib.Path('part').write_text(json.dumps(dict(os.environ))); "
    "os.replace('part', 'environment.json'); "
    "time.sleep(600)"
)


def _spec(**extra: object) -> RunSpec:
    fields = {"app_id": "tifem", "backend": "cpu", "taichi_default_fp": "f64", **extra}
    return RunSpec.model_validate({"argv": (sys.executable, "-c", _REPORT_AND_WAIT), **fields})


def _take(folder: Path, use: str):
    taken = take_slot(folder, use)
    assert taken is not None
    return taken


@pytest.fixture
def kernels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Kept kernels switched on, in a temporary folder and for a build with a fixed name."""
    root = tmp_path / "kernels"
    monkeypatch.setattr(kept_kernels, "kernel_root", lambda environ: root)
    monkeypatch.setattr(kept_kernels, "backend_key", lambda: "build")
    monkeypatch.setenv(SWITCH, "1")
    for name in ("TI_OFFLINE_CACHE", PATH, SIZE):
        monkeypatch.delenv(name, raising=False)
    return root


@pytest.fixture
def posix_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run without a slot keeps its environment, also when the tests run on Windows."""
    monkeypatch.setattr(sys, "platform", "linux")


def test_a_run_gets_the_slot_that_was_used_last_for_the_same_purpose(tmp_path: Path) -> None:
    first, first_lock = _take(tmp_path, TIFEM)
    second, second_lock = _take(tmp_path, TIPF)
    assert (first.name, second.name) == ("slot-0", "slot-1")
    first_lock.close()
    second_lock.close()

    again, lock = _take(tmp_path, TIPF)
    assert again == second
    lock.close()
    other, lock = _take(tmp_path, "tifft cpu f64")
    assert other == first  # no slot of its own yet: the lowest free one, not a new one
    lock.close()


def test_the_later_of_two_slots_for_the_same_purpose_comes_first(tmp_path: Path) -> None:
    _, first_lock = _take(tmp_path, TIFEM)
    second, second_lock = _take(tmp_path, TIFEM)
    first_lock.close()
    second_lock.close()
    os.utime(tmp_path / "slot-0.lock", (1000, 1000))

    slot, lock = _take(tmp_path, TIFEM)
    assert slot == second
    lock.close()


@pytest.mark.usefixtures("posix_rules")
def test_the_number_of_slots_is_limited(tmp_path: Path) -> None:
    taken = [_take(tmp_path, TIFEM) for _ in range(SLOT_LIMIT)]
    assert len({slot for slot, _ in taken}) == SLOT_LIMIT
    assert take_slot(tmp_path, TIFEM) is None

    request = {"use": TIFEM, "variables": {}, "folder": str(tmp_path), "problem": ""}
    run = KeptKernels(request, {"HOME": "runtime-home"})
    assert run.environment == {"HOME": "runtime-home"}
    assert "none of the" in run.note
    for _, lock in taken:
        lock.close()


@pytest.mark.usefixtures("posix_rules")
def test_a_slot_that_comes_too_late_is_released_and_not_used(
    kernels: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    go_on = threading.Event()
    threads = []

    def blocked(folder: Path, use: str):
        threads.append(threading.current_thread())
        go_on.wait(60)
        return take_slot(folder, use)

    monkeypatch.setattr(kept_kernels, "take_slot", blocked)
    monkeypatch.setattr(kept_kernels, "TAKE_SECONDS", 0.2)
    try:
        run = KeptKernels(kernel_request(_spec(), {}), {"HOME": "runtime-home"})
        assert (run.environment, run.pass_fds) == ({"HOME": "runtime-home"}, ())
        assert "did not answer" in run.note
    finally:
        go_on.set()
    threads[0].join(60)
    assert not threads[0].is_alive()

    assert (kernels / "build" / "slot-0").is_dir()  # the thread did take it
    slot, lock = _take(kernels / "build", TIFEM)
    assert slot.name == "slot-0"
    lock.close()
    assert run.environment == {"HOME": "runtime-home"}


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_named_pipe_in_place_of_a_lock_file_is_not_read(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "slot-0.lock")
    taken = []
    # A thread, so that a read that blocks fails this test instead of stopping it.
    thread = threading.Thread(target=lambda: taken.append(_take(tmp_path, TIFEM)), daemon=True)
    thread.start()
    thread.join(30)
    assert taken, "taking a slot blocked or failed"
    slot, lock = taken[0]
    assert slot.name == "slot-1"
    lock.close()


@needs_links
def test_a_slot_that_is_a_link_is_not_used(tmp_path: Path) -> None:
    folder, outside = tmp_path / "build", tmp_path / "outside"
    folder.mkdir()
    outside.mkdir()
    (outside / "notes").write_text("text of the user")
    (folder / "slot-0").symlink_to(folder / "slot-2")
    (folder / "slot-1.lock").symlink_to(outside / "notes")

    slot, lock = _take(folder, TIFEM)
    assert slot.name == "slot-2"
    lock.close()
    assert (outside / "notes").read_text() == "text of the user"


def test_a_killed_process_frees_its_slot(tmp_path: Path) -> None:
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_A_SLOT, str(tmp_path), TIFEM],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "slot-0"
        slot, lock = _take(tmp_path, TIFEM)
        assert slot.name == "slot-1"
        lock.close()
    finally:
        holder.kill()
        holder.wait()
        holder.stdout.close()

    os.utime(tmp_path / "slot-1.lock", (1000, 1000))
    slot, lock = _take(tmp_path, TIFEM)
    assert slot.name == "slot-0"
    lock.close()


async def _environment(supervisor: ProcessSupervisor, run_id: str, timeout: float) -> dict:
    file = supervisor.run_root / run_id / "environment.json"
    deadline = time.monotonic() + timeout
    while not file.exists():
        assert time.monotonic() < deadline, "the run did not start"
        await asyncio.sleep(0.02)
    return json.loads(file.read_text())


@pytest.mark.anyio
async def test_runs_at_once_have_different_slots_and_a_stopped_run_frees_its_own(
    kernels: Path, tmp_path: Path, cold_start_seconds: float
) -> None:
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs", terminate_grace_seconds=0.15)
    try:
        first = await supervisor.start(_spec())
        second = await supervisor.start(_spec())
        environment = await _environment(supervisor, first.run_id, cold_start_seconds)
        assert environment[PATH] == str(kernels / "build" / "slot-0")
        assert environment[SIZE] == str(CACHE_BYTES)
        environment = await _environment(supervisor, second.run_id, cold_start_seconds)
        assert environment[PATH] == str(kernels / "build" / "slot-1")

        # The log names the folder, without the home folder of the user.
        logs = [event.log.text for event in supervisor.events(first.run_id) if event.log]
        assert any("numerixweave/kernels/build/slot-0" in text for text in logs)
        assert not any(str(tmp_path) in text for text in logs)

        await supervisor.cancel(first.run_id)
        third = await supervisor.start(_spec())
        environment = await _environment(supervisor, third.run_id, cold_start_seconds)
        assert environment[PATH] == str(kernels / "build" / "slot-0")
    finally:
        await supervisor.shutdown()


def test_the_variables_of_the_user_win(kernels: Path) -> None:
    run = KeptKernels(kernel_request(_spec(), {PATH: "/of/the/user"}), {})
    assert run.environment == {PATH: "/of/the/user"}
    run = KeptKernels(kernel_request(_spec(), {"TI_OFFLINE_CACHE": "0"}), {})
    assert run.environment == {"TI_OFFLINE_CACHE": "0"}
    assert not kernels.exists()

    run = KeptKernels(kernel_request(_spec(), {SIZE: "5"}), {})
    assert run.environment == {PATH: str(kernels / "build" / "slot-0"), SIZE: "5"}


@pytest.mark.parametrize("cause", ["switched off", "all taken", "error"])
def test_on_windows_a_run_without_a_slot_has_a_folder_of_its_own(
    kernels: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    request = kernel_request(_spec(), {SWITCH: "0"} if cause == "switched off" else {})
    if cause == "all taken":
        monkeypatch.setattr(kept_kernels, "take_slot", lambda folder, use: None)
    elif cause == "error":
        kernels.write_text("a file where the folder should be")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "platform", "win32")

    run = KeptKernels(request, {"HOME": "runtime-home"})

    own = Path.cwd() / "runtime-home" / ".cache" / "taichi" / "ticache"
    assert run.environment == {"HOME": "runtime-home", PATH: str(own)}
    assert run.pass_fds == ()


def test_on_windows_a_slot_and_the_variables_of_the_user_still_win(
    kernels: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    for variables in ({PATH: "/of/the/user"}, {"TI_OFFLINE_CACHE": "0"}):
        assert KeptKernels(kernel_request(_spec(), variables), {}).environment == variables
    run = KeptKernels(kernel_request(_spec(), {}), {"HOME": "runtime-home"})
    assert run.environment[PATH] == str(kernels / "build" / "slot-0")


@pytest.mark.usefixtures("posix_rules")
@pytest.mark.parametrize("value", ["0", "off", "False"])
def test_the_switch_leaves_a_run_as_it_was(kernels: Path, value: str) -> None:
    request = kernel_request(_spec(), {SWITCH: value, PATH: "/of/the/user"})
    assert request is None
    run = KeptKernels(request, {"HOME": "runtime-home"})
    assert (run.environment, run.note, run.pass_fds) == ({"HOME": "runtime-home"}, "", ())
    assert not kernels.exists()


@pytest.mark.usefixtures("posix_rules")
def test_a_folder_that_cannot_be_made_leaves_a_note(kernels: Path) -> None:
    kernels.write_text("a file where the folder should be")
    run = KeptKernels(kernel_request(_spec(), {}), {"HOME": "runtime-home"})
    assert run.environment == {"HOME": "runtime-home"}
    assert "not kept" in run.note
    assert str(kernels) not in run.note


def test_an_unknown_taichi_build_leaves_a_note(
    kernels: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()
    monkeypatch.setattr(sys, "platform", "linux")

    def not_installed(name: str) -> None:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "files", not_installed)
    run = KeptKernels(kernel_request(_spec(), {"HOME": str(kernels)}), {})
    assert run.environment == {}
    assert "cannot be identified" in run.note


def test_the_key_tells_builds_of_one_version_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = "first"

    def files(name: str) -> list[SimpleNamespace]:
        if name != "nw-engine":
            raise metadata.PackageNotFoundError(name)
        return [
            SimpleNamespace(name="taichi_python.pyi", hash=SimpleNamespace(value="stub")),
            SimpleNamespace(name="taichi_python.so", hash=SimpleNamespace(value=recorded)),
        ]

    monkeypatch.setattr(metadata, "files", files)
    monkeypatch.setattr(metadata, "version", lambda name: "1.2.3")
    first = kept_kernels.backend_key()
    recorded = "second"
    second = kept_kernels.backend_key()
    assert first.startswith("nw-engine-1.2.3-") and second.startswith("nw-engine-1.2.3-")
    assert first != second
    # Cleaning must know the names that are made here.
    assert kept_kernels._BUILD_NAME.fullmatch(first)
    assert kept_kernels._BUILD_NAME.fullmatch(f"{first}+taichi-1.7.4-0123456789ab")


def test_the_root_follows_the_platform(tmp_path: Path) -> None:
    home, other = tmp_path / "home", tmp_path / "other"
    environ = {"HOME": str(home), "XDG_CACHE_HOME": str(other), "LOCALAPPDATA": str(other)}
    below = Path("numerixweave", "kernels")
    assert kernel_root(environ, "darwin") == home / "Library" / "Caches" / below
    assert kernel_root(environ, "linux") == other / below
    assert kernel_root(environ, "win32") == other / below
    environ = {"HOME": str(home), "XDG_CACHE_HOME": "relative"}
    assert kernel_root(environ, "linux") == home / ".cache" / below


def _old_slot(root: Path, build: str, number: int, *, age: float = UNUSED_SECONDS + 3600) -> Path:
    slot = root / build / f"slot-{number}"
    slot.mkdir(parents=True)
    (slot / "kernel.tic").write_text("kernel")
    _set_age(slot, age)
    return slot


def _set_age(slot: Path, age: float) -> None:
    lock_file = slot.with_name(f"{slot.name}.lock")
    lock_file.touch()
    used = time.time() - age
    os.utime(lock_file, (used, used))


def test_cleaning_respects_the_build_the_age_and_the_lock(tmp_path: Path) -> None:
    current = _old_slot(tmp_path, CURRENT, 0)
    unused = _old_slot(tmp_path, OLD, 0)
    recent = _old_slot(tmp_path, OLD, 1, age=UNUSED_SECONDS - 3600)
    held, lock = _take(tmp_path / BUSY, TIFEM)
    (held / "kernel.tic").write_text("kernel")
    _set_age(held, UNUSED_SECONDS + 3600)

    remove_unused(tmp_path, CURRENT)

    assert not unused.exists()
    assert unused.with_name("slot-0.lock").exists()
    assert (current / "kernel.tic").exists()
    assert (recent / "kernel.tic").exists()
    assert (held / "kernel.tic").exists()

    lock.close()
    _set_age(held, UNUSED_SECONDS + 3600)
    remove_unused(tmp_path, CURRENT)
    assert not held.exists()


def test_cleaning_leaves_folders_that_are_not_slots(tmp_path: Path) -> None:
    foreign = [
        _old_slot(tmp_path, "archive", 0),
        _old_slot(tmp_path, "taichi-notes", 0),
        _old_slot(tmp_path, OLD, SLOT_LIMIT),
        _old_slot(tmp_path, OLD, 99),
    ]
    unused = _old_slot(tmp_path, OLD, SLOT_LIMIT - 1)

    remove_unused(tmp_path, CURRENT)

    assert not unused.exists()
    assert all((slot / "kernel.tic").exists() for slot in foreign)


@needs_links
def test_cleaning_never_follows_a_link(tmp_path: Path) -> None:
    root, outside = tmp_path / "kernels", tmp_path / "outside"
    target = _old_slot(outside, BUSY, 0)
    unused = _old_slot(root, OLD, 0)
    (unused / "link").symlink_to(target)
    (root / BUSY).symlink_to(outside / BUSY)
    (root / OLD / "slot-1").symlink_to(target)
    _set_age(root / OLD / "slot-1", UNUSED_SECONDS + 3600)

    remove_unused(root, CURRENT)

    assert not unused.exists()
    assert (target / "kernel.tic").exists()
    assert (root / BUSY).is_symlink()
    assert (root / OLD / "slot-1").is_symlink()
