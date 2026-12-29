"""The Claude Code hook: runs are denied, scripts are asked about, the rest is left alone."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities import cli
from nw_capabilities.cases.guard import answer, judge, judge_command

APPS = ("tifem", "tifft", "tipf")
DOCUMENTATION = Path(__file__).resolve().parents[4] / "docs/capabilities/assistant.md"


@pytest.mark.parametrize(
    "command",
    [
        'numerixweave-capabilities run "/cases/frozen/a b/experiment.lock.json"',
        "/opt/nw/.venv/bin/numerixweave-capabilities run x.json",
        "uv run numerixweave-capabilities run x.json",
        "python -m nw_capabilities run x.json",
        "cd /cases && TI_BACKEND=cpu nohup python3 -m tifft.capabilities.runner config.yaml &",
        "python -m tipf",
        "bash -c 'python -m tifem.cli.to_vtu; true'",
        "yes run | script -c 'numerixweave-capabilities run x.json' /dev/null",
        "echo ok\nnumerixweave-capabilities run x.json",
        "echo `numerixweave-capabilities run x.json`",
        "numerixweave-capabilities \\\n  run x.json",
        "find frozen -name '*.json' -exec numerixweave-capabilities run {} +",
        "ls frozen/*/*.json | xargs -n 1 numerixweave-capabilities run",
    ],
)
def test_starting_a_run_is_denied(command: str, tmp_path: Path) -> None:
    assert judge_command(command, APPS, tmp_path)[0] == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "numerixweave-capabilities check case.yaml",
        "uv run numerixweave-capabilities freeze case.yaml 0a1b",
        "rg 'numerixweave-capabilities run' docs",
        "git log --oneline -- apps/tifft",
        "python -m pytest apps/tifft/tests",
        "python plot.py",
        "ls runs; cat run.log",
    ],
)
def test_other_commands_are_left_to_claude_code(command: str, tmp_path: Path) -> None:
    (tmp_path / "plot.py").write_text("import numpy\n")
    assert judge_command(command, APPS, tmp_path) == ("", "")


@pytest.mark.parametrize(
    "command",
    [
        "python demo.py",
        "python -c 'from tifft.Sim_managers import x; x.run()'",
        "python - <<'EOF'\nimport tifft\ntifft.main()\nEOF",
        "python -c 'from nw_capabilities.cases.running import run_frozen_case'",
        "cd scripts && python solve.py",
        "numerixweave-capabilities run 'unfinished",
        "echo /partner >> ~/.config/numerixweave/case-folders.txt",
    ],
)
def test_what_may_start_a_run_or_widen_the_list_is_asked(command: str, tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    for script in ("demo.py", "scripts/solve.py"):
        (tmp_path / script).write_text('"""Demo."""\nimport tifft\ntifft.main()\n')
    assert judge_command(command, APPS, tmp_path)[0] == "ask"


def test_editing_the_folder_list_is_denied(case_folder: Path) -> None:
    listed = case_folder.parent / "config/numerixweave/case-folders.txt"
    for tool in ("Edit", "Write"):
        assert judge({"tool_name": tool, "tool_input": {"file_path": str(listed)}}, APPS)[0] == (
            "deny"
        )
    other = {"tool_name": "Write", "tool_input": {"file_path": str(case_folder / "a.txt")}}
    assert judge(other, APPS) == ("", "")


def _hook_output(
    call: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> str:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(call)))
    assert cli.main(["guard"]) == 0
    return capsys.readouterr().out


def test_the_command_speaks_the_hook_protocol_and_knows_the_installed_apps(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    call = {"tool_name": "Bash", "tool_input": {"command": "python -m tipf.capabilities.runner"}}
    output = json.loads(_hook_output(call, monkeypatch, capsys))["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "deny" and output["permissionDecisionReason"]

    call["tool_input"] = {"command": "ls"}
    assert _hook_output(call, monkeypatch, capsys) == ""


@pytest.mark.parametrize("text", ["", "not json", "[]", '{"tool_name": "Bash", "tool_input": 3}'])
def test_a_call_that_cannot_be_judged_is_asked(text: str) -> None:
    output = json.loads(answer(text))["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"


def test_the_documented_settings_use_the_hook_and_deny_the_run_command() -> None:
    blocks = re.findall(r"```json\n(.*?)```", DOCUMENTATION.read_text("utf-8"), re.DOTALL)
    settings = json.loads(blocks[0])
    assert "Bash(numerixweave-capabilities run:*)" in settings["permissions"]["deny"]
    (entry,) = settings["hooks"]["PreToolUse"]
    assert entry["matcher"] == "Bash|Edit|Write"
    assert entry["hooks"][0]["command"].endswith("numerixweave-capabilities guard")
