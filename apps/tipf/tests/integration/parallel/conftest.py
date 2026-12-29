"""Skips this folder on GitHub-hosted macOS runners.

GitHub sets ``GITHUB_ACTIONS=true`` and ``RUNNER_OS=macOS`` there. Those runners have 3 cores and
start processes slowly: two or three ranks that each compile their kernels take hours, and gloo
ranks end in a timeout. The tests still run on Linux and on a developer's Mac.
"""

import os
from pathlib import Path

import pytest

ON_HOSTED_MACOS = (
    os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("RUNNER_OS") == "macOS"
)


def pytest_collection_modifyitems(items):
    if not ON_HOSTED_MACOS:
        return
    here = Path(__file__).parent
    skip = pytest.mark.skip(reason="GitHub-hosted macOS runner: 3 cores, slow process start")
    for item in items:
        # The hook receives the items of the whole session.
        if here in item.path.parents:
            item.add_marker(skip)
