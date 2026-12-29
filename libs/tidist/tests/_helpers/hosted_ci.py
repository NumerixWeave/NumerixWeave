"""Skip marker for GitHub-hosted macOS runners.

GitHub sets ``GITHUB_ACTIONS=true`` and ``RUNNER_OS=macOS`` on its hosted macOS runners.
Those runners have 3 cores and start processes slowly; the marked tests still run on Linux
and on a developer's Mac.
"""

import os

import pytest

ON_HOSTED_MACOS = (
    os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("RUNNER_OS") == "macOS"
)

skip_on_hosted_macos = pytest.mark.skipif(
    ON_HOSTED_MACOS,
    reason=(
        "GitHub-hosted macOS runner (3 cores, slow process start): spawned gloo ranks "
        "end in RankTimeout after 120 s"
    ),
)
