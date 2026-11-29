"""B1-5 run fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from nw_capabilities.contracts import RunSpec
from nw_capabilities.process_supervisor import DisconnectPolicy, ProcessSupervisor

HOSTILE_PROCESS = Path(__file__).parent / "fixtures" / "hostile_process.py"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def run_spec() -> object:
    def factory(mode: str, *args: str, **overrides: object) -> RunSpec:
        payload: dict[str, object] = {
            "argv": (sys.executable, str(HOSTILE_PROCESS), mode, *args),
        }
        payload.update(overrides)
        return RunSpec.model_validate(payload)

    return factory


@pytest.fixture
async def supervisor(tmp_path: Path) -> ProcessSupervisor:
    instance = ProcessSupervisor(
        run_root=tmp_path / "runs",
        staging_roots=(tmp_path / "inputs",),
        env_allowlist={"NW_TEST_VALUE"},
        env_passthrough_allowlist={"PATH", "SYSTEMROOT", "SystemRoot"},
        disconnect_policy=DisconnectPolicy.CANCEL,
        terminate_grace_seconds=0.15,
    )
    yield instance
    await instance.shutdown()
