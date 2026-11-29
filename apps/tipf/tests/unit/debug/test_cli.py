"""``python -m tipf.debug`` exposes every subcommand and runs ``invariants`` on a snapshot."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SUBCOMMANDS = [
    "inspect",
    "invariants",
    "slice",
    "profile",
    "compare",
    "validate-stencils",
    "fourier",
    "isotropy",
]


def _run(*args: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tipf.debug", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.mark.unit
def test_help_lists_every_subcommand_and_each_subcommand_help_succeeds():
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    combined = result.stdout + result.stderr
    missing = [name for name in _SUBCOMMANDS if name not in combined]
    assert not missing, f"subcommands missing from --help: {missing}"

    failures = [
        f"{name}: exit {r.returncode}: {r.stderr[:200]}"
        for name in _SUBCOMMANDS
        if (r := _run(name, "--help")).returncode != 0
    ]
    assert not failures, "\n".join(failures)


@pytest.mark.unit
def test_invariants_on_snapshot_exits_zero_with_output(minimal_snapshot_npz: Path):
    result = _run("invariants", str(minimal_snapshot_npz))
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert (result.stdout + result.stderr).strip()
