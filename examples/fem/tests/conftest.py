"""Pytest conftest for example-driven canary tests.

**Purpose: sys.path injection so canary tests see this worktree's ``src/``
rather than whatever editable ``tifem`` install happens to be in the
active venv's ``site-packages``.**

The tests here are not below the package's own ``tests/`` folder, so pytest does not load its
conftest for them. Without this file they would import ``tifem`` from the installed package,
which can be the source of another checkout.

The insertion is idempotent: ``sys.path.insert`` is guarded by an
``in sys.path`` check, so a second conftest loading (e.g. if
``tests/conftest.py`` and ``examples/tests/conftest.py`` somehow both
load during a combined run) is a no-op on the second pass.

Deliberately narrow scope: this file contains **only** the sys.path
injection. It does NOT initialize Taichi, register pytest markers, or
modify any other state — the canary helper module
``examples/tests/test_demos_10_13_step1.py`` handles Taichi init per-case
via ``run_demo_one_step`` and reads ``default_fp`` from each demo's YAML
config, so a second init here would conflict.
"""

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
