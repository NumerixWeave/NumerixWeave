"""The distributed entry point ``tifem.parallel.launch``, without real ranks.

Started without a context, ``run_centroid_slab`` binds the device, points the kernel cache at a
per-rank directory and initialises Taichi before it creates the context, then checks the binding
collectively. An exception from the check or the manager ends the job through
``transport.abort()`` after the traceback is written. What cannot run is refused before Taichi
starts, with exit status 2 and no traceback. The binding, cache, Taichi and tidist calls are
replaced by recorders, and the transport is a fake whose ``abort`` raises instead of ending the
process.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

import tidist
import tidist.cache
import tidist.device
import tifem.parallel.launch as launch
import tifem.Sim_managers.unified_manager as unified_manager
import tifem.utils.backend_guard as backend_guard
from tidist.transport import TransportUnavailable
from tifem.parallel.launch import LaunchRefused, run_centroid_slab
from tifem.Sim_managers.config.loader import ConfigLoader

DEMO = Path(__file__).resolve().parents[5] / "examples/fem/demos/26_zhang2023_expanding_shell"
RANK_VARIABLES = (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "NW_LOCAL_RANK",
    "OMPI_COMM_WORLD_RANK",
    "OMPI_COMM_WORLD_SIZE",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "SLURM_PROCID",
    "SLURM_NTASKS",
    "SLURM_NPROCS",
    "SLURM_LOCALID",
)
IDENTITY = {"uuid": "GPU-1b2c3d4e-0000-1111-2222-333344445555"}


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
    """Rank 1 of 2 on CUDA, every start-up step replaced by one that notes its name in
    ``calls``; ``fail`` maps a step to the exception it raises."""
    calls: list[tuple[str, Any]] = []
    fail: dict[str, BaseException] = {}
    binding = object()

    def step(name: str, value: Any = None) -> None:
        calls.append((name, value))
        if name in fail:
            raise fail[name]

    def bind():
        step("bind")
        return binding

    def init(transport="auto", **_: Any):
        step("tidist.init", transport)
        return context

    def verify(transport, bound, identity):
        step("verify", (transport, bound, identity))
        return {"ranks": [["node", None]] * 2}

    context = SimpleNamespace(
        rank=1,
        size=2,
        transport=_FakeTransport(),
        transport_name="fake",
        close=lambda: step("close"),
    )

    class _Manager:
        def __init__(self, *, config, context):
            step("manager", context)

        def run(self) -> None:
            step("run")

    for name in RANK_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name, value in (("RANK", "1"), ("WORLD_SIZE", "2"), ("LOCAL_RANK", "1")):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TI_BACKEND", "cuda")
    monkeypatch.setattr(tidist, "init", init)
    monkeypatch.setattr(tidist.cache, "set_rank_cache_path", lambda: step("cache"))
    monkeypatch.setattr(tidist.device, "bind_from_environment", bind)
    monkeypatch.setattr(tidist.device, "verify_rank_devices", verify)
    monkeypatch.setattr(launch, "_init_taichi", lambda backend: step("taichi", backend))
    monkeypatch.setattr(launch, "_log_to_stderr", lambda level: None)
    monkeypatch.setattr(launch, "rank_device_identity", lambda: IDENTITY)
    monkeypatch.setattr(unified_manager, "UnifiedSimManager", _Manager)
    return {"calls": calls, "fail": fail, "context": context, "binding": binding}


def _names(entry) -> list[str]:
    return [name for name, _ in entry["calls"]]


def _config(tmp_path: Path, change=None) -> Path:
    """The decomposed demo config, changed in place by ``change``, as a file."""
    raw = yaml.safe_load((DEMO / "config_3d_ranks.yaml").read_text(encoding="utf-8"))
    if change is not None:
        change(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_start_up_order_on_cuda(entry, tmp_path) -> None:
    def host(raw):
        raw["parallel"]["transport"] = "host"

    assert launch.main([str(_config(tmp_path, host))]) == 0
    order = ["bind", "cache", "taichi", "tidist.init", "verify", "manager", "run", "close"]
    assert _names(entry) == order
    calls = dict(entry["calls"])
    assert calls["taichi"] == "cuda"
    assert calls["tidist.init"] == "host"
    assert calls["verify"] == (entry["context"].transport, entry["binding"], IDENTITY)
    assert calls["manager"] is entry["context"]
    assert entry["context"].transport.aborts == []


def test_cpu_ranks_do_not_bind_a_gpu(entry, monkeypatch, tmp_path) -> None:
    """More CPU ranks than GPUs on the node are fine, so the binding must not see them."""
    monkeypatch.delenv("TI_BACKEND")
    assert launch.main([str(_config(tmp_path))]) == 0
    assert "bind" not in _names(entry)
    assert dict(entry["calls"])["taichi"] == "cpu"
    assert dict(entry["calls"])["verify"][1] is None


@pytest.mark.parametrize("arch", ["x64", "cuda"])
def test_only_a_cuda_run_reads_a_device(monkeypatch, arch) -> None:
    monkeypatch.setattr(backend_guard, "active_arch_name", lambda: arch)
    monkeypatch.setattr(tidist.device, "cuda_device_identity", lambda: IDENTITY)
    assert launch.rank_device_identity() is (IDENTITY if arch == "cuda" else None)


@pytest.mark.parametrize("step", ["verify", "manager", "run"])
def test_an_exception_aborts_the_job_after_its_traceback(entry, tmp_path, capsys, step) -> None:
    entry["fail"][step] = OSError("disk full")
    with pytest.raises(_Aborted):
        launch.main([str(_config(tmp_path))])
    assert entry["context"].transport.aborts == [1]
    assert _names(entry)[-1] == step
    err = capsys.readouterr().err
    assert "tifem.parallel: exception on rank 1 of 2; aborting the job" in err
    assert "Traceback" in err and "OSError: disk full" in err


def test_a_given_context_skips_start_up_and_abort(entry) -> None:
    entry["fail"]["run"] = RuntimeError("raised inside the harness")
    config = ConfigLoader.load(DEMO / "config_3d_ranks.yaml")
    with pytest.raises(RuntimeError, match="inside the harness"):
        run_centroid_slab(config, context=entry["context"])
    assert entry["calls"] == [("manager", entry["context"]), ("run", None)]
    assert entry["context"].transport.aborts == []


def _no_block(raw) -> None:
    del raw["parallel"], raw["allow_experimental"]


def _no_opt_in(raw) -> None:
    del raw["allow_experimental"]


def _nan_scan(raw) -> None:
    raw.setdefault("debug", {})["check_nan_inf"] = True


REFUSED_CONFIGS = {
    "no parallel block": (_no_block, "parallel: {decomposition: centroid_slab}"),
    "no opt-in": (_no_opt_in, "allow_experimental: true"),
    "not admitted": (_nan_scan, "debug.check_nan_inf"),
}


def _refusal(entry, capsys, config: Path) -> str:
    """The message of a run refused before Taichi starts."""
    assert launch.main([str(config)]) == launch.REFUSED == 2
    assert not {"taichi", "tidist.init", "manager"} & set(_names(entry))
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "tifem.parallel" in err and "refused: " in err
    return err


@pytest.mark.parametrize("case", sorted(REFUSED_CONFIGS))
def test_a_config_that_cannot_run_is_refused(entry, tmp_path, capsys, case) -> None:
    change, message = REFUSED_CONFIGS[case]
    err = _refusal(entry, capsys, _config(tmp_path, change))
    assert message in err
    assert "rank 1 of 2" in err


def test_a_missing_config_is_refused(entry, tmp_path, capsys) -> None:
    err = _refusal(entry, capsys, tmp_path / "absent.yaml")
    assert "Configuration file not found" in err and "absent.yaml" in err


@pytest.mark.parametrize("launched", [True, False])
def test_one_rank_is_refused(entry, monkeypatch, tmp_path, capsys, launched) -> None:
    """One rank of a launcher, and a process started without one."""
    for name, value in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")):
        if launched:
            monkeypatch.setenv(name, value)
        else:
            monkeypatch.delenv(name)
    err = _refusal(entry, capsys, _config(tmp_path))
    assert "at least two ranks" in err and "torchrun" in err


def test_a_rank_without_a_gpu_of_its_own_is_refused(entry, tmp_path, capsys) -> None:
    entry["fail"]["bind"] = tidist.device.DeviceBindingError(
        "local rank 1 (from LOCAL_RANK) has no device of its own: 1 visible (0)"
    )
    err = _refusal(entry, capsys, _config(tmp_path))
    assert "no device of its own" in err and "one rank per GPU" in err


def test_rank_variables_that_disagree_are_refused(entry, monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setenv("RANK", "2")
    assert "rank 2 of 2" in _refusal(entry, capsys, _config(tmp_path))


def test_an_unsupported_backend_is_refused(entry, monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setenv("TI_BACKEND", "metal")
    assert "TI_BACKEND='metal'" in _refusal(entry, capsys, _config(tmp_path))


def test_an_unavailable_transport_is_refused(entry, tmp_path, capsys) -> None:
    entry["fail"]["tidist.init"] = TransportUnavailable("needs MASTER_ADDR and MASTER_PORT")
    assert launch.main([str(_config(tmp_path))]) == launch.REFUSED
    err = capsys.readouterr().err
    assert "parallel.transport='auto'" in err and "MASTER_ADDR" in err
    assert "Traceback" not in err
    assert "manager" not in _names(entry)


def test_a_refusal_is_an_exception_for_python_callers(entry) -> None:
    with pytest.raises(LaunchRefused, match="decomposition"):
        run_centroid_slab(DEMO / "config_3d.yaml")


def test_help_shows_how_to_start_the_ranks(capsys) -> None:
    with pytest.raises(SystemExit) as done:
        launch.main(["--help"])
    assert done.value.code == 0
    text = capsys.readouterr().out
    for word in ("experimental", "torchrun", "srun", "tidist.loopback", "--bind-to none"):
        assert word in text
