"""The assistant server as a client sees it, with TiPF as the lightest application."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters

from nw_capabilities import cli

REPO_ROOT = Path(__file__).resolve().parents[4]
EXAMPLE = REPO_ROOT / "examples/pf/demos/01a_three_phase_liquid_layer_gb_2d/config.yaml"


@pytest.fixture
def cases(case_folder: Path) -> Path:
    """The listed folder with one case, next to a folder that is not listed."""
    partner = case_folder.parent / "partner"
    partner.mkdir()
    for directory in (case_folder, partner):
        (directory / "case.yaml").write_bytes(EXAMPLE.read_bytes())
    return case_folder


def _talk(
    root: Path, *calls: tuple[str, dict[str, Any]], options: tuple[str, ...] = ()
) -> tuple[Any, list[Any]]:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "nw_capabilities", "mcp", "--root", str(root), *options],
        env=dict(os.environ),
    )

    async def run() -> tuple[Any, list[Any]]:
        async with Client(server) as client:
            tools = (await client.list_tools()).tools
            return tools, [await client.call_tool(name, values) for name, values in calls]

    return asyncio.run(run())


def test_the_whole_exchange_over_standard_input_and_output(cases: Path) -> None:
    tools, (check, refused, fields, unknown) = _talk(
        cases,
        ("case_check", {"path": "case.yaml", "app": "tipf"}),
        ("case_check", {"path": str(cases.parent / "partner/case.yaml"), "app": "tipf"}),
        ("app_describe", {"app": "tipf", "topic": "schema", "item": "/grid"}),
        ("app_describe", {"app": "nothing", "topic": "schema"}),
    )

    assert {tool.name for tool in tools} == {
        "apps_list",
        "app_describe",
        "case_check",
        "resource_inspect",
        "result_summarize",
        "case_new",
        "case_workflow",
        "case_patch",
        "case_freeze",
    }
    read_only = {tool.name for tool in tools if tool.annotations.read_only_hint}
    assert read_only == {
        "apps_list",
        "app_describe",
        "case_check",
        "resource_inspect",
        "result_summarize",
    }

    answer = json.loads(check.content[0].text)
    assert answer["ready"] and answer["app"] == "tipf"
    assert answer["file"] == str(cases / "case.yaml")

    assert refused.is_error
    assert "not in a listed folder" in refused.content[0].text
    assert "case-folders.txt" in refused.content[0].text

    assert json.loads(fields.content[0].text)["items"]
    assert unknown.is_error and "nothing" in unknown.content[0].text


def test_the_server_does_not_start_in_a_folder_that_is_not_listed(cases: Path) -> None:
    with pytest.raises(SystemExit, match="not in a listed folder"):
        cli.main(["mcp", "--root", str(cases.parent / "partner")])


def test_the_server_looks_for_inputs_in_the_folder_of_start_in(
    case_folder: Path, start_folder: Path
) -> None:
    call = ("case_check", {"path": "study/block.yaml", "app": "tifem"})
    ready = []
    for options in ((), ("--start-in", str(start_folder))):
        _, (check,) = _talk(case_folder, call, options=options)
        ready.append(json.loads(check.content[0].text)["ready"])
    assert ready == [False, True]


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("gone", "is not an existing folder"),
        ("file.txt", "is not an existing folder"),
        ("users/me", "holds your whole home folder"),
        ("users", "holds your whole home folder"),
    ],
)
def test_the_server_refuses_an_unusable_start_folder(
    cases: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, reason: str
) -> None:
    (tmp_path / "file.txt").touch()
    (tmp_path / "users/me").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "users/me"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "users/me"))
    with pytest.raises(SystemExit, match=f"^--start-in: .*{reason}"):
        cli.main(["mcp", "--root", str(cases), "--start-in", str(tmp_path / name)])


def _busy_environment(site: Path) -> dict[str, str]:
    """An environment in which the application of ``fixtures/busy_provider.py`` is installed."""
    package = site / "nw_busy_provider-0.1.0.dist-info"
    package.mkdir(parents=True)
    (package / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: nw-busy-provider\nVersion: 0.1.0\n", encoding="utf-8"
    )
    (package / "entry_points.txt").write_text(
        "[numerixweave.capability_providers]\nbusy = busy_provider:registration\n",
        encoding="utf-8",
    )
    tests = Path(__file__).resolve().parent
    paths = [site, tests / "fixtures", tests.parents[1] / "examples/mock_provider/src"]
    known = os.environ.get("PYTHONPATH")
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([*map(str, paths), *([known] if known else [])]),
    }


def _gone(pid: int) -> bool:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_a_signal_ends_the_server_with_a_busy_application(
    cases: Path, tmp_path: Path, cold_start_seconds: float, name: str
) -> None:
    number = getattr(signal, name)
    if signal.getsignal(number) is signal.SIG_IGN:
        pytest.skip(f"{name} is ignored here, and the server keeps that")
    process = subprocess.Popen(
        [sys.executable, "-m", "nw_capabilities", "mcp", "--root", str(cases)],
        env=_busy_environment(tmp_path / "site"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None and process.stdout is not None

    def send(method: str, params: dict[str, Any], **identity: int) -> None:
        message = {"jsonrpc": "2.0", "method": method, "params": params, **identity}
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()

    try:
        client = {"clientInfo": {"name": "test", "version": "0"}, "capabilities": {}}
        send("initialize", {"protocolVersion": "2025-06-18", **client}, id=1)
        assert "result" in json.loads(process.stdout.readline())
        send("notifications/initialized", {})
        arguments = {"path": "case.yaml", "app": "busy"}
        send("tools/call", {"name": "case_check", "arguments": arguments}, id=2)
        deadline = time.monotonic() + cold_start_seconds
        while not (cases / "worker.txt").exists() and time.monotonic() < deadline:
            assert process.poll() is None
            time.sleep(0.02)
        pids = [int(word) for word in (cases / "pids").read_text().split()]

        process.send_signal(number)
        assert process.wait(timeout=5) == 128 + number  # the work takes a minute
        assert all(_gone(pid) for pid in pids)
        written = [(cases / file).stat().st_size for file in ("worker.txt", "child.txt")]
        time.sleep(0.3)
        assert written == [(cases / file).stat().st_size for file in ("worker.txt", "child.txt")]
        for line in process.stdout.read().splitlines():
            json.loads(line)  # nothing but the protocol
    finally:
        process.kill()
        process.wait(timeout=10)
        process.stdin.close()
        process.stdout.close()


def test_the_command_line_applies_the_same_list(
    cases: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["check", str(cases.parent / "partner/case.yaml"), "--app", "tipf"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "not in a listed folder" in captured.err


def test_a_voxel_file_is_inspected_where_it_is_listed(
    cases: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    numpy = pytest.importorskip("numpy")
    numpy.savez(cases / "cell.npz", phase=numpy.zeros((2, 3, 4), dtype=numpy.int32))
    assert cli.main(["inspect", str(cases / "cell.npz"), "--app", "tipf"]) == 0
    assert "2x3x4" in capsys.readouterr().out
