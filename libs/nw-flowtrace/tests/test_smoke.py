"""Public import and static-mode boundary checks for the frozen member."""

from __future__ import annotations

import subprocess
import sys


def test_public_api_imports() -> None:
    import nw_flowtrace

    assert nw_flowtrace.FlowTracePipeline is not None
    assert nw_flowtrace.RunOptions is not None
    assert nw_flowtrace.TraceMode.STATIC.value == "static"


def test_import_does_not_load_taichi() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import nw_flowtrace; assert 'taichi' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
