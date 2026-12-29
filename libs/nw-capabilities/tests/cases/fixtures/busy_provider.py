"""An application that reads a case for a minute, with a child process, and keeps on writing.

Both processes ignore a polite end. They stop by themselves after the minute, so a test that
fails leaves nothing behind.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from nw_mock_provider.implementation import MockProvider

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.provider import ProviderRegistration

WRITE = """
import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
for _ in range(3000):
    with open(sys.argv[1], "a") as file:
        file.write("x")
    time.sleep(0.02)
"""


class BusyProvider(MockProvider):
    def parse(self, content: bytes, source: Any) -> Any:
        """Write ``child.txt`` and ``worker.txt`` beside the case, and both ids to ``pids``."""
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        folder = Path(source.path).parent
        child = subprocess.Popen([sys.executable, "-c", WRITE, str(folder / "child.txt")])
        while not (folder / "child.txt").exists():
            time.sleep(0.01)
        (folder / "pids.part").write_text(f"{os.getpid()} {child.pid}", encoding="utf-8")
        (folder / "pids.part").rename(folder / "pids")
        for _ in range(3000):
            with (folder / "worker.txt").open("a", encoding="utf-8") as file:
                file.write("x")
            time.sleep(0.02)
        return super().parse(content, source)


def registration() -> ProviderRegistration:
    version = SemanticVersion(major=1, minor=0, patch=0)
    return ProviderRegistration(
        app_id="busy",
        descriptor=ProviderDescriptor(
            provider_id="busy-provider",
            distribution="nw-busy-provider",
            distribution_version="0.1.0",
            provider_api_version=version,
        ),
        provider_factory=BusyProvider,
    )
