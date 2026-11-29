"""Cold import of nw_capabilities.contracts must not load server or app stacks."""

from __future__ import annotations

import subprocess
import sys

# Scanned after `import nw_capabilities.contracts` in a fresh interpreter.
FORBIDDEN_MODULES = (
    "fastapi",
    "uvicorn",
    "taichi",
    "torch",
    "tifem",
    "tifft",
    "tipf",
)


def test_contracts_cold_import_excludes_server_and_simulation_apps() -> None:
    script = (
        "import sys\n"
        "import nw_capabilities.contracts\n"
        f"forbidden = {list(FORBIDDEN_MODULES)!r}\n"
        "loaded = [name for name in forbidden if name in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
