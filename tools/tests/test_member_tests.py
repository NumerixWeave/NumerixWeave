"""tools/member_tests.sh on a fake workspace: grouping, summary lines, per-file mode, timeout."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "member_tests.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("perl") is None, reason="needs bash and perl"
)


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    for member, body in (
        ("libs/alpha", "def test_ok():\n    assert True\n"),
        ("apps/beta", "def test_fails():\n    assert False\n"),
    ):
        tests = root / member / "tests"
        tests.mkdir(parents=True)
        (tests / f"test_{member.split('/')[1]}.py").write_text(body)
    (root / "libs/alpha/tests/test_slow.py").write_text(
        "import time\n\ndef test_slow():\n    time.sleep(30)\n"
    )
    return root


def _run(workspace, tmp_path, lines, **env):
    files = tmp_path / "files.txt"
    files.write_text("\n".join(lines) + "\n")
    logs = tmp_path / "logs"
    proc = subprocess.run(
        ["bash", str(SCRIPT), str(workspace), sys.executable, str(files), str(logs)],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=120,
    )
    return proc, (logs / "summary.txt").read_text()


def test_usage_without_arguments():
    proc = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True)
    assert proc.returncode == 2
    assert "member_tests.sh <checkout>" in proc.stdout


def test_one_line_per_member_and_exit_status(workspace, tmp_path):
    proc, summary = _run(
        workspace,
        tmp_path,
        ["# comment", "libs/alpha/tests/test_alpha.py", "", "public/apps/beta/tests/test_beta.py"],
    )
    assert proc.returncode == 1
    lines = summary.splitlines()
    assert lines[0].startswith("== libs/alpha (1 files)")
    assert any(line.startswith("rc=0 ") and " libs/alpha :: " in line for line in lines)
    assert any(line.startswith("rc=1 ") and " apps/beta :: " in line for line in lines)
    assert any(line.startswith("FAILED ") for line in lines)
    assert lines[-1].startswith("== done")


def test_checkout_holding_the_workspace_as_public(workspace, tmp_path):
    outer = tmp_path / "outer"
    outer.mkdir()
    workspace.rename(outer / "public")
    proc, summary = _run(outer, tmp_path, ["libs/alpha/tests/test_alpha.py"])
    assert proc.returncode == 0, proc.stderr
    assert "1 passed" in summary


def test_per_file_lines_and_timeout(workspace, tmp_path):
    proc, summary = _run(
        workspace,
        tmp_path,
        ["libs/alpha/tests/test_alpha.py", "libs/alpha/tests/test_slow.py"],
        MEMBER_TESTS_PER_FILE="1",
        MEMBER_TESTS_TIMEOUT="5",
    )
    assert proc.returncode == 1
    lines = summary.splitlines()
    assert any(line.startswith("rc=0 ") and "test_alpha.py :: 1 passed" in line for line in lines)
    assert any(
        line.startswith("rc=142 ") and "test_slow.py :: timed out after 5s" in line
        for line in lines
    )
