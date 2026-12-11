"""``python -m tidist.loopback``: run a script on N ranks; the exit status reports failures."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import tidist

_SRC = str(Path(tidist.__file__).resolve().parents[1])

PROGRAM = textwrap.dedent(
    """
    import sys

    import numpy as np

    import tidist
    from tidist.transport import Message

    ctx = tidist.init()
    peer = 1 - ctx.rank
    inn = np.zeros(1)
    ctx.transport.exchange([Message(peer, 0, np.array([float(ctx.rank)]))], [Message(peer, 0, inn)])
    assert inn[0] == peer
    if "--fail" in sys.argv and ctx.rank == 1:
        raise SystemExit(4)
    print(f"rank {ctx.rank} of {ctx.size} ok via {ctx.transport_name}")
    """
)


def _launch(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    script = tmp_path / "program.py"
    script.write_text(PROGRAM)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([_SRC, os.environ.get("PYTHONPATH", "")])}
    return subprocess.run(
        [sys.executable, "-m", "tidist.loopback", "-n", "2", "--timeout", "60", str(script), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_launcher_runs_a_script_on_two_ranks(tmp_path):
    done = _launch(tmp_path)
    assert done.returncode == 0, done.stderr
    assert "rank 0 of 2 ok via loopback" in done.stdout
    assert "rank 1 of 2 ok via loopback" in done.stdout


def test_launcher_exit_status_reports_a_failing_rank(tmp_path):
    done = _launch(tmp_path, "--fail")
    assert done.returncode == 1
    assert "SystemExit: 4" in done.stderr
