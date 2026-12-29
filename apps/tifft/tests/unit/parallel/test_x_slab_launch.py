"""The distributed entry point ``tifft.parallel.launch``, without real ranks.

The binding, cache, Taichi and tidist calls are replaced by recorders, and the transport is a fake
whose ``abort`` raises instead of ending the process. The command on real ranks is in
``tests/integration/parallel/test_x_slab_launcher.py``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tifft_slab_run_programs as prog
import yaml

import tidist
import tidist.cache
import tidist.device
import tifft.parallel.launch as launch
import tifft.Sim_managers.unified_manager as unified_manager
from tidist.device import DeviceBindingError
from tidist.transport import TransportUnavailable
from tifft.parallel.launch import LaunchRefused, run_x_slab
from tifft.Sim_managers.config.loader import ConfigLoader

RECORD = {"ranks": [["node", None]] * 2}


class _Aborted(BaseException):
    """Raised by the fake transport's ``abort`` in place of ending the process."""


class _FakeTransport:
    def __init__(self) -> None:
        self.aborts: list[int] = []

    def abort(self, errorcode: int = 1):
        self.aborts.append(errorcode)
        raise _Aborted(errorcode)


@pytest.fixture
def entry(monkeypatch) -> dict[str, Any]:
    """Rank 1 of 2 on CUDA; every start-up step notes its name in ``calls``, and ``fail`` maps a
    step to the exception it raises."""
    calls: list[tuple[str, Any]] = []
    fail: dict[str, BaseException] = {}

    def step(name: str, value: Any = None, result: Any = None) -> Any:
        calls.append((name, value))
        if name in fail:
            raise fail[name]
        return result

    context = SimpleNamespace(
        rank=1,
        size=2,
        transport=_FakeTransport(),
        transport_name="fake",
        close=lambda: step("close"),
    )

    class _Manager:
        def __init__(self, *, config, context, device=None):
            step("manager", (context, device))

        def run(self) -> None:
            step("run")

    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "NW_LOCAL_RANK", "OMPI_COMM_WORLD_RANK",
                 "OMPI_COMM_WORLD_SIZE", "SLURM_PROCID", "SLURM_NTASKS"):  # fmt: skip
        monkeypatch.delenv(name, raising=False)
    for name, value in (("RANK", "1"), ("WORLD_SIZE", "2"), ("LOCAL_RANK", "1")):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TI_BACKEND", "cuda")
    monkeypatch.setattr(
        tidist, "init", lambda transport="auto", **_: step("tidist.init", transport, context)
    )
    monkeypatch.setattr(tidist.cache, "set_rank_cache_path", lambda: step("cache"))
    monkeypatch.setattr(tidist.device, "bind_from_environment", lambda: step("bind"))
    monkeypatch.setattr(tidist.device, "verify_rank_devices", lambda *a: step("verify", a, RECORD))
    monkeypatch.setattr(launch, "_init_taichi", lambda backend: step("taichi", backend))
    monkeypatch.setattr(launch, "_log_to_stderr", lambda level: None)
    monkeypatch.setattr(launch, "rank_device_identity", lambda: None)
    monkeypatch.setattr(unified_manager, "UnifiedSimManager", _Manager)
    return {"calls": calls, "fail": fail, "context": context}


def _names(entry) -> list[str]:
    return [name for name, _ in entry["calls"]]


def _config(folder: Path, change=None) -> Path:
    raw = prog.deck(folder, "out", (5, 4, 6))
    if change is not None:
        change(raw)
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_start_up_order_on_cuda(entry, tmp_path) -> None:
    assert launch.main([str(_config(tmp_path))]) == 0
    assert _names(entry) == [
        "bind", "cache", "taichi", "tidist.init", "verify", "manager", "run", "close",
    ]  # fmt: skip
    assert dict(entry["calls"])["manager"] == (entry["context"], RECORD)
    assert entry["context"].transport.aborts == []


def test_cpu_ranks_do_not_bind_a_gpu(entry, monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("TI_BACKEND")
    assert launch.main([str(_config(tmp_path))]) == 0
    assert "bind" not in _names(entry)
    assert dict(entry["calls"])["taichi"] == "cpu"


@pytest.mark.parametrize("step", ["verify", "manager", "run"])
def test_an_exception_aborts_the_job_after_its_traceback(entry, tmp_path, capsys, step) -> None:
    entry["fail"][step] = OSError("disk full")
    with pytest.raises(_Aborted):
        launch.main([str(_config(tmp_path))])
    assert entry["context"].transport.aborts == [1]
    err = capsys.readouterr().err
    assert "tifft.parallel: exception on rank 1 of 2; aborting the job" in err
    assert "Traceback" in err and "OSError: disk full" in err


def test_a_given_context_skips_start_up_and_abort(entry, tmp_path) -> None:
    entry["fail"]["run"] = RuntimeError("raised inside the harness")
    config = ConfigLoader.load(_config(tmp_path))
    with pytest.raises(RuntimeError, match="inside the harness"):
        run_x_slab(config, context=entry["context"])
    assert _names(entry) == ["manager", "run"]


def _no_block(raw) -> None:
    del raw["parallel"]


def _no_opt_in(raw) -> None:
    del raw["allow_experimental"]


def _pytorch(raw) -> None:
    raw["solver"]["fft"] = {"backend": "pytorch"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_no_block, "parallel: {decomposition: x_slab}"),
        (_no_opt_in, "allow_experimental: true"),
        (_pytorch, "solver.fft.backend='pytorch'"),
    ],
)
def test_a_config_that_cannot_run_is_refused(entry, tmp_path, capsys, change, message) -> None:
    assert launch.main([str(_config(tmp_path, change))]) == launch.REFUSED == 2
    assert _names(entry) == []
    err = capsys.readouterr().err
    assert "rank 1 of 2: refused: " in err and message in err
    assert "Traceback" not in err


def test_one_rank_is_refused(entry, monkeypatch, tmp_path) -> None:
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name)
    with pytest.raises(LaunchRefused, match="at least two ranks"):
        run_x_slab(_config(tmp_path))


@pytest.mark.parametrize(
    "error",
    [
        TransportUnavailable("needs MASTER_ADDR and MASTER_PORT"),
        DeviceBindingError("ranks 0 and 1 share device GPU-aa on node1"),
    ],
    ids=["rendezvous", "one GPU"],
)
def test_an_unavailable_transport_is_refused(entry, tmp_path, capsys, error) -> None:
    entry["fail"]["tidist.init"] = error
    assert launch.main([str(_config(tmp_path))]) == launch.REFUSED
    err = capsys.readouterr().err
    assert str(error) in err and "Traceback" not in err
    assert "manager" not in _names(entry)


def _over(transport):
    return lambda raw: raw["parallel"].update(transport=transport)


@pytest.mark.parametrize("transport", ["auto", "host", "nccl", "nccl_native"])
def test_the_transport_of_the_config_reaches_tidist(entry, tmp_path, transport) -> None:
    assert launch.main([str(_config(tmp_path, _over(transport)))]) == 0
    assert dict(entry["calls"])["tidist.init"] == transport


@pytest.mark.parametrize("transport", ["nccl", "nccl_native"])
def test_nccl_without_cuda_is_refused_before_taichi_starts(
    entry, monkeypatch, tmp_path, capsys, transport
) -> None:
    monkeypatch.setenv("TI_BACKEND", "cpu")
    assert launch.main([str(_config(tmp_path, _over(transport)))]) == launch.REFUSED
    err = capsys.readouterr().err
    assert f"parallel.transport={transport!r}" in err and "TI_BACKEND=cuda" in err
    assert _names(entry) == []
