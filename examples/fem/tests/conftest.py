"""Pytest conftest for example-driven canary tests.

**Purpose: sys.path injection so canary tests see this worktree's ``src/``
rather than whatever editable ``tifem`` install happens to be in the
active venv's ``site-packages``.**

Background (infrastructure quirk diagnosed during the post-P1-3 triage on
2026-04-15): the repository already has a conftest at ``tests/conftest.py``
that inserts ``<rootdir>/src`` into ``sys.path``, but pytest's conftest
discovery walks only from ``rootdir`` *down* to each test file's
directory. Tests under ``examples/tests/`` are siblings of the ``tests/``
directory, not descendants, so pytest never loads ``tests/conftest.py`` for
them — any canary run under ``examples/tests/`` therefore imports
``tifem`` via whatever editable install the venv's ``site-packages`` has
first, which in a git-worktree setup may point at a completely different
worktree's sources.

This was not a theoretical problem: P1-3's Gate C attempt 2 reported the
step-1 canary as "demo 12 still XFAIL with ``Calc_Inner_Force``
AttributeError" because the main worktree's editable install was being
loaded, not this worktree's P1-3 sources, and the main worktree didn't
have P1-3 at all. The signal was a false negative. The post-P1-3 triage
only caught the real tertiary blocker after manually setting
``PYTHONPATH=$PWD/src`` on the pytest invocation.

This conftest closes that gap for good. It mirrors the exact sys.path
insertion from ``tests/conftest.py`` (lines 13–16 of that file at the
time of writing) so that every canary run under ``examples/tests/``
resolves ``import tifem`` to this worktree's ``src/tifem/`` automatically,
without requiring a ``PYTHONPATH`` override.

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
