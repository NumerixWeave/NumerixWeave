"""tiprpo test configuration: a source-tree fallback on ``sys.path`` and the tier auto-marker."""

from __future__ import annotations

import sys
from pathlib import Path

# A no-op after `uv sync --all-packages`; lets pytest run against an unsynced tree.
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# A test's tier is its directory under tests/; the matching marker is applied here.
# Orthogonal markers (slow, gpu, requires_*) stay explicit.
_TIERS = ("unit", "integration", "regression", "e2e")


def pytest_collection_modifyitems(items):
    for item in items:
        path = getattr(item, "path", None)  # custom/plugin items may carry no path
        if path is None:
            continue
        parts = path.parts
        for tier in _TIERS:
            if tier in parts:
                item.add_marker(tier)
                break
