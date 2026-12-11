"""tidist test configuration: import paths and the tier auto-marker.

The multi-process tests run their rank functions from ``tests/_helpers``; spawned ranks
inherit this process's ``sys.path``, so the paths added here reach them too.
"""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
_SRC = _TESTS.parent / "src"
for _path in (_SRC, _TESTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# Tier auto-marker hook (docs/testing_strategy.md §2): the directory is the tier.
_TIERS = ("unit", "integration", "regression", "e2e")


def pytest_collection_modifyitems(items):
    for item in items:
        path = getattr(item, "path", None)
        if path is None:
            continue
        for tier in _TIERS:
            if tier in path.parts:
                item.add_marker(tier)
                break
