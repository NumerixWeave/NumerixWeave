"""The sample client drives the mock provider without Studio or an app import."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def test_non_gui_mock_client_smoke() -> None:
    package_root = Path(__file__).resolve().parents[2]
    client = package_root / "examples" / "mock_client.py"
    mock_src = package_root / "examples" / "mock_provider" / "src"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(mock_src), env.get("PYTHONPATH", "")) if path
    )
    completed = subprocess.run(
        [sys.executable, str(client)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    payload = json.loads(completed.stdout)
    assert payload["app_id"] == "mockapp"
    assert payload["conformance"] == "passed"
    assert payload["run_argv"][0] == sys.executable
    assert payload["studio_imported"] is False
