"""Shared non-fixture utilities for the tisolvers test suite."""

import os

import pytest

# GitHub sets GITHUB_ACTIONS=true and RUNNER_OS=macOS on its hosted macOS runners
# (3 cores, slow process start). Marked tests still run on Linux and on a developer's Mac.
ON_HOSTED_MACOS = (
    os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("RUNNER_OS") == "macOS"
)

skip_on_hosted_macos = pytest.mark.skipif(
    ON_HOSTED_MACOS,
    reason=(
        "GitHub-hosted macOS runner (3 cores): the undeflated Krylov solve sometimes "
        "converges (1460 iterations) where the test expects it to stall"
    ),
)
