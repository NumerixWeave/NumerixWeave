"""A process that owns one run and then dies, or ends without a shutdown."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from nw_capabilities.contracts import RunSpec
from nw_capabilities.process_supervisor import ProcessSupervisor


async def _own(ending: str, run_root: Path, spec: RunSpec, ready: list[Path]) -> None:
    supervisor = ProcessSupervisor(run_root=run_root, terminate_grace_seconds=60)
    started = await supervisor.start(spec)
    while not all(path.exists() and path.read_text() for path in ready):
        await asyncio.sleep(0.01)
    if ending == "exit":
        return
    if ending == "cancel":
        cancelling = asyncio.create_task(supervisor.cancel(started.run_id))
        await asyncio.sleep(0.3)
        print("CANCELLING", flush=True)
        await cancelling
        return
    print("RUNNING", flush=True)
    await asyncio.sleep(3600)


if __name__ == "__main__":
    asyncio.run(
        _own(
            sys.argv[1],
            Path(sys.argv[2]),
            RunSpec.model_validate(json.loads(sys.argv[3])),
            [Path(path) for path in sys.argv[4:]],
        )
    )
