"""The distributed entry point ``tipf.parallel.launch.run_x_slab``, without real ranks.

Started without a context, ``run_x_slab`` binds the device, points the kernel cache at a
per-rank directory and initialises Taichi before it creates the context, then checks the
binding collectively and hands the device record to the manager. An exception from the check
or the manager on a multi-rank run ends the job through ``transport.abort()`` after the
traceback is written. The binding, cache, Taichi and tidist calls are replaced by recorders,
and the transport is a fake whose ``abort`` raises instead of ending the process.

The config's ``parallel.transport`` is the name ``tidist.init`` receives, and a run whose
context uses ``nccl`` lists it as an experimental option even when the config says ``auto``
(``NW_TIDIST_TRANSPORT`` chose it).
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from tipf_slab_programs import scenario_config

import tidist
import tidist.cache
import tidist.device
import tipf.backend
import tipf.parallel.launch as launch
import tipf.Sim_managers.unified_manager as unified_manager
from nw_capabilities.experimental import ExperimentalOptionWarning
from tipf.parallel.launch import run_x_slab
from tipf.Sim_managers.config.schema import SimConfig


class _Aborted(BaseException):
    """Raised by the fake transport's ``abort`` in place of ending the process."""


class _FakeTransport:
    def __init__(self) -> None:
        self.aborts: list[int] = []

    def abort(self, errorcode: int = 1):
        self.aborts.append(errorcode)
        raise _Aborted(errorcode)


def _context(size: int) -> SimpleNamespace:
    return SimpleNamespace(rank=size - 1, size=size, transport=_FakeTransport())


@pytest.fixture
def entry(monkeypatch, tmp_path) -> dict[str, Any]:
    """Patch every start-up step of ``run_x_slab`` to append its name to ``calls``."""
    state: dict[str, Any] = {
        "calls": [],
        "context": _context(2),
        "fail": None,
        "verify_fail": None,
        "binding": object(),
        "identity": {"uuid": "GPU-1b2c3d4e-0000-1111-2222-333344445555"},
        "device": {"uuid": "GPU-1b2c3d4e-0000-1111-2222-333344445555", "verified": True},
    }
    calls = state["calls"]

    def init_taichi_from_env(requested=None, *, enable_fallback=True):
        assert not enable_fallback, "a rank must not fall back to the CPU"
        calls.append(("taichi", requested))
        return "cpu", requested

    def init(transport="auto", **_: Any):
        calls.append(("tidist.init", transport))
        return state["context"]

    def verify_rank_devices(transport, binding, identity):
        calls.append(("verify", (transport, binding, identity)))
        if state["verify_fail"] is not None:
            raise state["verify_fail"]
        return state["device"]

    def rank_device_identity():
        calls.append(("identity", None))
        return state["identity"]

    class _Manager:
        def __init__(self, cfg, *, context, device=None):
            calls.append(("manager", context))
            calls.append(("device", device))
            if state["fail"] is not None:
                raise state["fail"]

        def run(self) -> None:
            calls.append(("run", None))

    def bind_from_environment():
        calls.append(("bind", None))
        return state["binding"]

    monkeypatch.setattr(tidist.device, "bind_from_environment", bind_from_environment)
    monkeypatch.setattr(tidist.device, "verify_rank_devices", verify_rank_devices)
    monkeypatch.setattr(launch, "rank_device_identity", rank_device_identity)
    monkeypatch.setattr(tidist.cache, "set_rank_cache_path", lambda: calls.append(("cache", None)))
    monkeypatch.setattr(tipf.backend, "init_taichi_from_env", init_taichi_from_env)
    monkeypatch.setattr(tipf.backend, "with_working_precision", lambda cfg, ti_type: cfg)
    monkeypatch.setattr(tidist, "init", init)
    monkeypatch.setattr(unified_manager, "UnifiedSimManager", _Manager)
    raw = scenario_config("2d_dirichlet_x_f64", tmp_path)
    raw["parallel"]["transport"] = "host"
    state["config"] = SimConfig.model_validate(raw)
    state["raw"] = raw
    return state


def test_start_up_order_without_a_context(entry) -> None:
    manager = run_x_slab(entry["config"])
    assert [name for name, _ in entry["calls"]] == [
        "bind",
        "cache",
        "taichi",
        "tidist.init",
        "identity",
        "verify",
        "manager",
        "device",
        "run",
    ]
    assert ("taichi", "f64") in entry["calls"]
    assert ("tidist.init", "host") in entry["calls"]
    assert ("manager", entry["context"]) in entry["calls"]
    # The check gets the context's transport, the binding and this rank's identity, and its
    # record goes to the manager.
    verify = dict(entry["calls"])["verify"]
    assert verify == (entry["context"].transport, entry["binding"], entry["identity"])
    assert ("device", entry["device"]) in entry["calls"]
    assert manager is not None
    assert entry["context"].transport.aborts == []


def test_failed_binding_check_aborts_a_multi_rank_job(entry, capsys) -> None:
    entry["verify_fail"] = tidist.device.DeviceBindingError("ranks 0 and 1 share device X")
    with pytest.raises(_Aborted):
        run_x_slab(entry["config"])
    assert entry["context"].transport.aborts == [1]
    assert "manager" not in [name for name, _ in entry["calls"]]
    assert "DeviceBindingError: ranks 0 and 1 share device X" in capsys.readouterr().err


def test_cpu_backend_has_no_device_identity(monkeypatch) -> None:
    monkeypatch.setattr(tipf.backend, "active_arch_name", lambda: "x64")
    monkeypatch.setattr(
        tidist.device,
        "cuda_device_identity",
        lambda: pytest.fail("a CPU run must not query the CUDA driver"),
    )
    assert launch.rank_device_identity() is None


def test_cuda_backend_reads_ordinal_zero(monkeypatch) -> None:
    identity = {"uuid": "GPU-1b2c3d4e-0000-1111-2222-333344445555"}
    monkeypatch.setattr(tipf.backend, "active_arch_name", lambda: "cuda")
    monkeypatch.setattr(tidist.device, "cuda_device_identity", lambda: identity)
    assert launch.rank_device_identity() is identity


def test_manager_exception_aborts_a_multi_rank_job(entry, capsys) -> None:
    entry["fail"] = OSError("shard directory is not writable")
    with pytest.raises(_Aborted):
        run_x_slab(entry["config"])
    assert entry["context"].transport.aborts == [1]
    err = capsys.readouterr().err
    assert "exception on rank 1 of 2; aborting the job" in err
    assert "OSError: shard directory is not writable" in err


def test_one_rank_run_raises_without_abort(entry) -> None:
    entry["context"] = _context(1)
    entry["fail"] = ValueError("bad setup")
    with pytest.raises(ValueError, match="bad setup"):
        run_x_slab(entry["config"])
    assert entry["context"].transport.aborts == []


def test_given_context_skips_start_up_and_abort(entry) -> None:
    context = _context(2)
    entry["fail"] = RuntimeError("raised inside the harness")
    with pytest.raises(RuntimeError, match="inside the harness"):
        run_x_slab(entry["config"], context=context)
    # No binding check: the manager gets no device record.
    assert entry["calls"] == [("manager", context), ("device", None)]
    assert context.transport.aborts == []


def test_serial_config_is_refused(entry, tmp_path) -> None:
    raw = scenario_config("2d_dirichlet_x_f64", tmp_path, decomposition="none")
    with pytest.raises(ValueError, match=r"parallel\.decomposition: x_slab"):
        run_x_slab(SimConfig.model_validate(raw))
    assert entry["calls"] == []


@pytest.mark.parametrize("transport", ["auto", "host", "nccl"])
def test_config_transport_is_the_name_tidist_init_receives(entry, transport) -> None:
    raw = dict(entry["raw"], parallel={**entry["raw"]["parallel"], "transport": transport})
    run_x_slab(SimConfig.model_validate(raw))
    assert [call for call in entry["calls"] if call[0] == "tidist.init"] == [
        ("tidist.init", transport)
    ]


#: (config transport, context transport name, experimental options recorded).
RECORDED_OPTIONS = [
    ("auto", "host", ["parallel.decomposition"]),
    ("auto", "nccl", ["parallel.decomposition", "parallel.transport='nccl'"]),
    ("nccl", "nccl", ["parallel.decomposition", "parallel.transport='nccl'"]),
]


@pytest.mark.parametrize(("configured", "running", "recorded"), RECORDED_OPTIONS)
def test_a_run_on_nccl_records_the_experimental_transport(
    tmp_path, configured, running, recorded
) -> None:
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = scenario_config("2d_dirichlet_x_f64", tmp_path)
    raw["parallel"]["transport"] = configured
    manager = object.__new__(UnifiedSimManager)
    manager.cfg = SimConfig.model_validate(raw)
    manager._context = SimpleNamespace(rank=0, size=2, transport_name=running)
    manager._output_dir = tmp_path / "out"
    manager._output = SimpleNamespace(collective=lambda action, root_only: action())
    with pytest.warns(ExperimentalOptionWarning) as caught:
        manager._record_experimental_options()
    assert len(caught) == 1
    for label in recorded:
        assert label in str(caught[0].message)
    metadata = json.loads((tmp_path / "out" / "run_metadata.json").read_text())
    assert metadata["experimental_options"] == recorded
