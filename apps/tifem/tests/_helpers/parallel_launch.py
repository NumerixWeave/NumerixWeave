"""Rank programs of the ``python -m tifem.parallel`` tests.

:func:`run_manager` runs under ``tidist.testing.run_ranks``. The file itself is the program of
the failure test, started as ``python -m tidist.loopback -n 2 parallel_launch.py <config>``: the
launcher's own ``main`` with a manager whose rank 1 fails while rank 0 is busy.
"""

from __future__ import annotations

import os
import sys
import time

BLOCKED_S = 3600.0
"""How long rank 0 would stay blocked if nothing ended it."""


def run_manager(ctx, config):
    """Run ``config`` through the manager, called directly: serially on one rank."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    UnifiedSimManager(config, context=ctx if ctx.size > 1 else None).run()


class FailingManager:
    """In place of ``UnifiedSimManager``: rank 1 fails where no status check reaches rank 0."""

    def __init__(self, *, config, context) -> None:
        self.rank = context.rank

    def run(self) -> None:
        if self.rank == 1:
            raise OSError("no space left for rank 1")
        time.sleep(BLOCKED_S)


if __name__ == "__main__":
    assert os.environ["WORLD_SIZE"] == "2"
    import tifem.Sim_managers.unified_manager as unified_manager
    from tifem.parallel.launch import main

    unified_manager.UnifiedSimManager = FailingManager
    raise SystemExit(main(sys.argv[1:]))
