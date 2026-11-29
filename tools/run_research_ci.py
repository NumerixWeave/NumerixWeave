#!/usr/bin/env python3
"""Run the inexpensive NumerixWeave capability-platform CI slice."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    commands = (
        [sys.executable, "tools/check_dependency_graph.py"],
        [
            sys.executable,
            "-m",
            "pytest",
            "libs/nw-capabilities/tests",
            "apps/tifem/tests/capabilities",
            "apps/tifft/tests/capabilities",
            "apps/tipf/tests/capabilities",
            "tests/capability_platform",
            "-q",
            "-p",
            "no:randomly",
        ],
    )
    for command in commands:
        print(f"[research-ci] running: {' '.join(command)}", flush=True)
        completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
        if completed.returncode != 0:
            return completed.returncode
    print("[research-ci] PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
