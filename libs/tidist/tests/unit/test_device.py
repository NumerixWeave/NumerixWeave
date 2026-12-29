"""Device binding from fake launcher environments, and the duplicate-device check."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from unittest.mock import Mock

import pytest

from tidist import device
from tidist.device import (
    DeviceBinding,
    DeviceBindingError,
    bind_from_environment,
    local_rank_from_environment,
    verify_binding,
)

UUIDS = [
    "GPU-1b2c3d4e-0000-1111-2222-333344445555",
    "GPU-2b2c3d4e-0000-1111-2222-333344445555",
    "GPU-3b2c3d4e-0000-1111-2222-333344445555",
    "GPU-4b2c3d4e-0000-1111-2222-333344445555",
]


@pytest.fixture(autouse=True)
def _no_nvidia_smi(monkeypatch):
    """Fail if a test reaches nvidia-smi without asking for it."""

    def refuse():
        raise AssertionError("nvidia-smi must not be queried here")

    monkeypatch.setattr(device, "nvidia_smi_device_count", refuse)


@pytest.mark.parametrize(
    ("variable", "rank"),
    [("SLURM_LOCALID", 2), ("OMPI_COMM_WORLD_LOCAL_RANK", 1), ("LOCAL_RANK", 3)],
)
def test_index_mask_rotates_to_the_local_rank(variable, rank):
    env = {variable: str(rank), "CUDA_VISIBLE_DEVICES": "0,1,2,3"}
    binding = bind_from_environment(env)
    expected = [str((rank + i) % 4) for i in range(4)]
    assert env["CUDA_VISIBLE_DEVICES"] == ",".join(expected)
    assert binding == DeviceBinding(rank, variable, tuple(expected), changed=True)
    assert binding.device == str(rank)


def test_index_mask_subset_rotates_its_own_entries():
    env = {"SLURM_LOCALID": "1", "CUDA_VISIBLE_DEVICES": "4, 6"}
    bind_from_environment(env)
    assert env["CUDA_VISIBLE_DEVICES"] == "6,4"


def test_uuid_mask_rotates_verbatim():
    env = {"SLURM_LOCALID": "3", "CUDA_VISIBLE_DEVICES": ",".join(UUIDS)}
    binding = bind_from_environment(env)
    assert env["CUDA_VISIBLE_DEVICES"] == ",".join([UUIDS[3], *UUIDS[:3]])
    assert binding.device == UUIDS[3]


@pytest.mark.parametrize("mask", ["2", UUIDS[1], "MIG-abcdef01-2345-6789-abcd-ef0123456789"])
def test_singleton_mask_is_left_unchanged(mask):
    env = {"SLURM_LOCALID": "5", "CUDA_VISIBLE_DEVICES": mask}
    binding = bind_from_environment(env)
    assert env["CUDA_VISIBLE_DEVICES"] == mask
    assert binding == DeviceBinding(5, "SLURM_LOCALID", (mask,), changed=False)


def test_missing_local_rank_leaves_the_environment_unchanged():
    env = {"CUDA_VISIBLE_DEVICES": "0,1"}
    binding = bind_from_environment(env)
    assert env == {"CUDA_VISIBLE_DEVICES": "0,1"}
    assert binding.local_rank is None
    assert binding.source is None
    assert not binding.changed


def test_no_mask_uses_the_given_device_count():
    env = {"LOCAL_RANK": "2"}
    binding = bind_from_environment(env, device_count=3)
    assert env["CUDA_VISIBLE_DEVICES"] == "2,0,1"
    assert binding.visible_devices == ("2", "0", "1")


def test_no_mask_queries_nvidia_smi_only_without_a_count(monkeypatch):
    calls = []
    monkeypatch.setattr(device, "nvidia_smi_device_count", lambda: calls.append(1) or 2)
    env = {"LOCAL_RANK": "1"}
    bind_from_environment(env)
    assert calls == [1]
    assert env["CUDA_VISIBLE_DEVICES"] == "1,0"
    bind_from_environment({"LOCAL_RANK": "1", "CUDA_VISIBLE_DEVICES": "0,1"})
    bind_from_environment({"LOCAL_RANK": "1"}, device_count=2)
    assert calls == [1]


def test_no_devices_leaves_the_environment_unchanged():
    env = {"LOCAL_RANK": "1"}
    binding = bind_from_environment(env, device_count=0)
    assert env == {"LOCAL_RANK": "1"}
    assert binding.visible_devices == ()
    assert binding.device is None
    empty = {"LOCAL_RANK": "1", "CUDA_VISIBLE_DEVICES": ""}
    assert not bind_from_environment(empty).changed
    assert empty["CUDA_VISIBLE_DEVICES"] == ""


def test_explicit_local_rank_overrides_the_environment():
    env = {"SLURM_LOCALID": "0", "CUDA_VISIBLE_DEVICES": "0,1,2"}
    binding = bind_from_environment(env, local_rank=2)
    assert env["CUDA_VISIBLE_DEVICES"] == "2,0,1"
    assert binding.source == "argument"


def test_innermost_launcher_variable_wins():
    # torchrun inside an srun step: SLURM_LOCALID names the launcher task, LOCAL_RANK the worker.
    env = {"SLURM_LOCALID": "0", "LOCAL_RANK": "1", "OMPI_COMM_WORLD_LOCAL_RANK": "0"}
    assert local_rank_from_environment(env) == (1, "LOCAL_RANK")
    env["NW_LOCAL_RANK"] = "3"
    assert local_rank_from_environment(env) == (3, "NW_LOCAL_RANK")
    assert local_rank_from_environment({}) == (None, None)


@pytest.mark.parametrize("value", ["one", "-1", "1.5"])
def test_malformed_local_rank_is_refused(value):
    with pytest.raises(DeviceBindingError, match="SLURM_LOCALID"):
        local_rank_from_environment({"SLURM_LOCALID": value})


def test_local_rank_without_its_own_device_is_refused():
    env = {"SLURM_LOCALID": "2", "CUDA_VISIBLE_DEVICES": "0,1"}
    with pytest.raises(DeviceBindingError, match="no device of its own"):
        bind_from_environment(env)
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"


@pytest.mark.parametrize("mask", ["0,,1", "0,1,0", "0,gpu0", f"{UUIDS[0]},{UUIDS[0].lower()}"])
def test_malformed_or_repeating_mask_is_refused(mask):
    with pytest.raises(DeviceBindingError):
        bind_from_environment({"SLURM_LOCALID": "0", "CUDA_VISIBLE_DEVICES": mask})


def test_binding_after_cuda_init_is_refused(monkeypatch):
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(DeviceBindingError, match="already initialised"):
        bind_from_environment({"SLURM_LOCALID": "0", "CUDA_VISIBLE_DEVICES": "0,1"})


def test_nvidia_smi_listing_counts_whole_gpus():
    listing = (
        "GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-1b2c)\n"
        "  MIG 3g.40gb     Device  0: (UUID: MIG-aaaa)\n"
        "GPU 1: NVIDIA A100-SXM4-80GB (UUID: GPU-2b2c)\n"
    )
    assert device._count_nvidia_smi_gpus(listing) == 2
    assert device._count_nvidia_smi_gpus("") == 0


# --- verify_binding --------------------------------------------------------------------------


def test_verify_accepts_distinct_devices():
    verify_binding([("node1", UUIDS[0]), ("node1", UUIDS[1]), ("node2", UUIDS[0][4:])])


def test_verify_refuses_two_ranks_on_one_device():
    gathered = [("node1", UUIDS[0]), ("node1", UUIDS[1]), ("node1", UUIDS[0][4:].upper())]
    with pytest.raises(DeviceBindingError, match="ranks 0 and 2 share device"):
        verify_binding(gathered)


def test_verify_refuses_a_missing_uuid():
    with pytest.raises(DeviceBindingError, match="rank 1"):
        verify_binding([("node1", UUIDS[0]), ("node1", "")])


def test_verify_checks_a_uuid_binding_against_the_gathered_device():
    gathered = [("node1", UUIDS[0][4:]), ("node1", UUIDS[1][4:])]
    bound = DeviceBinding(1, "SLURM_LOCALID", (UUIDS[1], UUIDS[0]), changed=True)
    verify_binding(gathered, rank=1, binding=bound)
    prefix = DeviceBinding(1, "SLURM_LOCALID", (UUIDS[1][:12], UUIDS[0]), changed=True)
    verify_binding(gathered, rank=1, binding=prefix)
    with pytest.raises(DeviceBindingError, match="was bound to"):
        verify_binding(gathered, rank=0, binding=bound)
    # An index-valued binding names no particular GPU, so only the duplicate check applies.
    by_index = DeviceBinding(1, "SLURM_LOCALID", ("1", "0"), changed=True)
    verify_binding(gathered, rank=0, binding=by_index)


# --- verify_rank_devices ----------------------------------------------------------------------


class _GatherTransport:
    """Stands in for a transport: ``allgather_object`` returns the given per-rank items."""

    def __init__(self, rank: int, others: dict[int, tuple[str, str | None]], size: int):
        self._rank = rank
        self._others = others
        self._size = size
        self.calls = 0

    def rank(self) -> int:
        return self._rank

    def allgather_object(self, obj):
        self.calls += 1
        return [obj if r == self._rank else self._others[r] for r in range(self._size)]


def test_cpu_run_checks_nothing_and_records_no_device():
    transport = _GatherTransport(0, {1: ("node1", None)}, 2)
    record = device.verify_rank_devices(transport, None, None, hostname="node1")
    assert transport.calls == 1
    assert record["verified"] is False
    assert record["uuid"] is None and record["local_rank"] is None
    assert record["ranks"] == [["node1", None], ["node1", None]]


def test_gpu_run_records_its_device_and_the_rank_to_gpu_map():
    binding = DeviceBinding(1, "LOCAL_RANK", ("1", "0"), changed=True)
    identity = {
        "uuid": UUIDS[1],
        "pci_bus_id": "0000:07:00.0",
        "name": "A100",
        "driver_version": "12.4",
    }
    transport = _GatherTransport(1, {0: ("node1", UUIDS[0])}, 2)
    record = device.verify_rank_devices(transport, binding, identity, hostname="node1")
    assert record["verified"] is True
    assert record["uuid"] == UUIDS[1] and record["pci_bus_id"] == "0000:07:00.0"
    assert record["local_rank"] == 1 and record["binding_source"] == "LOCAL_RANK"
    assert record["visible_devices"] == ["1", "0"] and record["mask_changed"] is True
    assert record["ranks"] == [["node1", UUIDS[0]], ["node1", UUIDS[1]]]


def test_two_ranks_on_one_gpu_are_refused():
    identity = {"uuid": UUIDS[0]}
    transport = _GatherTransport(1, {0: ("node1", UUIDS[0])}, 2)
    with pytest.raises(DeviceBindingError, match="ranks 0 and 1 share device"):
        device.verify_rank_devices(transport, None, identity, hostname="node1")


def test_a_rank_without_a_device_among_gpu_ranks_is_refused():
    transport = _GatherTransport(0, {1: ("node1", UUIDS[1])}, 2)
    with pytest.raises(DeviceBindingError, match="rank 0 on node1 reported no device UUID"):
        device.verify_rank_devices(transport, None, None, hostname="node1")


# --- cuda_device_identity ---------------------------------------------------------------------

RAW_UUID = bytes.fromhex("4f48ea767bf741b0b3b7f93b34f99a49")


class _FakeDriver:
    """The CUDA driver calls :func:`cuda_device_identity` makes, writing through ctypes."""

    def __init__(self, *, init_status: int = 0, count: int = 2) -> None:
        self.init_status = init_status
        self.count = count

    def cuInit(self, flags):
        return self.init_status

    def cuDeviceGetCount(self, ref):
        ref._obj.value = self.count
        return 0

    def cuDeviceGet(self, ref, ordinal):
        ref._obj.value = 100 + ordinal
        return 0

    def cuDeviceGetUuid_v2(self, out, handle):
        out[:] = list(RAW_UUID)
        return 0

    def cuDeviceGetPCIBusId(self, buffer, size, handle):
        buffer.value = b"0000:07:00.0"
        return 0

    def cuDeviceGetName(self, buffer, size, handle):
        buffer.value = b"NVIDIA A100-SXM4-40GB"
        return 0

    def cuDriverGetVersion(self, ref):
        ref._obj.value = 12040
        return 0


def test_uuid_bytes_are_formatted_as_nvidia_smi_prints_them():
    assert device.format_uuid(RAW_UUID) == "GPU-4f48ea76-7bf7-41b0-b3b7-f93b34f99a49"
    with pytest.raises(ValueError, match="16 bytes"):
        device.format_uuid(b"\x00" * 15)


def test_identity_reads_uuid_bus_name_and_driver_through_the_driver_api():
    identity = device.cuda_device_identity(library=_FakeDriver())
    assert identity == {
        "uuid": "GPU-4f48ea76-7bf7-41b0-b3b7-f93b34f99a49",
        "pci_bus_id": "0000:07:00.0",
        "name": "NVIDIA A100-SXM4-40GB",
        "driver_version": "12.4",
    }


@pytest.mark.parametrize(
    ("driver", "ordinal"),
    [(_FakeDriver(init_status=100), 0), (_FakeDriver(count=0), 0), (_FakeDriver(count=1), 1)],
)
def test_identity_is_none_without_a_usable_device(driver, ordinal):
    assert device.cuda_device_identity(ordinal, library=driver) is None


def test_identity_is_none_without_a_driver_library(monkeypatch):
    monkeypatch.setattr(device, "_load_cuda_driver", lambda: None)
    assert device.cuda_device_identity() is None


@dataclass(frozen=True)
class _EngineIdentity:
    """What an engine without the ``ordinal`` field returns."""

    uuid: str = UUIDS[0]
    pci_bus_id: str = "0000:AB:00.0"
    name: str = "GPU 0"
    driver_version: int = 13010


@dataclass(frozen=True)
class _EngineDevice(_EngineIdentity):
    """What the current engine returns: the identity plus the device's ordinal."""

    ordinal: int = 0
    compute_capability: tuple = (8, 0)


@pytest.mark.parametrize("mode", ["supported", "no_ordinal", "unsupported", "missing"])
def test_identity_engine_entry(monkeypatch, mode):
    nw = types.SimpleNamespace(supports=Mock(return_value=mode != "unsupported"))
    if mode != "missing":
        identity = _EngineIdentity() if mode == "no_ordinal" else _EngineDevice()
        nw.cuda_device = Mock(return_value=identity)
    ti = Mock(nw=nw, cuda="cuda")
    ti.lang.impl.current_cfg.return_value.arch = ti.cuda
    monkeypatch.setitem(sys.modules, "taichi", ti)
    driver = Mock(return_value=_FakeDriver())
    monkeypatch.setattr(device, "_load_cuda_driver", driver)
    identity = device.cuda_device_identity()
    if mode in ("supported", "no_ordinal"):
        nw.supports.assert_called_once_with("runtime.cuda_device", arch=ti.cuda)
        assert identity == {
            "uuid": UUIDS[0],
            "pci_bus_id": "0000:ab:00.0",
            "name": "GPU 0",
            "driver_version": "13.1",
        }
        driver.assert_not_called()
    else:
        driver.assert_called_once_with()
        assert identity == device.cuda_device_identity(library=_FakeDriver())


def test_identity_engine_entry_on_another_ordinal_falls_through_to_the_driver(monkeypatch):
    engine = _EngineDevice(ordinal=1)
    nw = types.SimpleNamespace(supports=Mock(return_value=True))
    nw.cuda_device = Mock(return_value=engine)
    ti = Mock(nw=nw, cuda="cuda")
    ti.lang.impl.current_cfg.return_value.arch = ti.cuda
    monkeypatch.setitem(sys.modules, "taichi", ti)
    driver = Mock(return_value=_FakeDriver())
    monkeypatch.setattr(device, "_load_cuda_driver", driver)
    identity = device.cuda_device_identity()
    nw.cuda_device.assert_called_once_with()
    driver.assert_called_once_with()
    assert identity == device.cuda_device_identity(library=_FakeDriver())
    assert identity["uuid"] != engine.uuid


# --- cuda_memory_info ------------------------------------------------------------------------

GIB = 1 << 30


class _FakeMemoryDriver:
    """The CUDA driver calls :func:`cuda_memory_info` makes, with a recorded call log.

    ``current`` is whether a context is current on the calling thread; ``primary_active`` is
    whether ordinal 0's primary context exists. ``calls`` lists the context calls made, so a
    test can check that no context is created and every push is popped.
    """

    def __init__(self, *, current=True, primary_active=True, init_status=0, mem_status=0):
        self.current = current
        self.primary_active = primary_active
        self.init_status = init_status
        self.mem_status = mem_status
        self.calls: list[str] = []
        self.pushed = False

    def cuInit(self, flags):
        return self.init_status

    def cuCtxGetCurrent(self, ref):
        ref._obj.value = 0xC0 if (self.current or self.pushed) else None
        return 0

    def cuDeviceGetCount(self, ref):
        ref._obj.value = 1
        return 0

    def cuDeviceGet(self, ref, ordinal):
        ref._obj.value = 100 + ordinal
        return 0

    def cuDevicePrimaryCtxGetState(self, handle, flags, active):
        self.calls.append("get_state")
        active._obj.value = int(self.primary_active)
        return 0

    def cuDevicePrimaryCtxRetain(self, ref, handle):
        self.calls.append("retain")
        ref._obj.value = 0xC1
        return 0

    def cuDevicePrimaryCtxRelease_v2(self, handle):
        self.calls.append("release")
        return 0

    def cuCtxPushCurrent_v2(self, ctx):
        self.calls.append("push")
        self.pushed = True
        return 0

    def cuCtxPopCurrent_v2(self, ref):
        self.calls.append("pop")
        self.pushed = False
        return 0

    def cuMemGetInfo_v2(self, free, total):
        if not (self.current or self.pushed):
            return 201  # CUDA_ERROR_INVALID_CONTEXT
        free._obj.value = 3 * GIB
        total._obj.value = 24 * GIB
        return self.mem_status


def test_memory_info_reads_free_and_total_bytes_in_the_current_context():
    driver = _FakeMemoryDriver()
    assert device.cuda_memory_info(library=driver) == (3 * GIB, 24 * GIB)
    assert driver.calls == []


def test_memory_info_borrows_an_active_primary_context_and_gives_it_back():
    driver = _FakeMemoryDriver(current=False)
    assert device.cuda_memory_info(library=driver) == (3 * GIB, 24 * GIB)
    assert driver.calls == ["get_state", "retain", "push", "pop", "release"]


def test_memory_info_never_creates_a_context():
    driver = _FakeMemoryDriver(current=False, primary_active=False)
    assert device.cuda_memory_info(library=driver) is None
    assert driver.calls == ["get_state"]


@pytest.mark.parametrize(
    "driver", [_FakeMemoryDriver(init_status=100), _FakeMemoryDriver(mem_status=1)]
)
def test_memory_info_is_none_when_the_driver_fails(driver):
    assert device.cuda_memory_info(library=driver) is None


def test_memory_info_is_none_without_a_driver_library(monkeypatch):
    monkeypatch.setattr(device, "_load_cuda_driver", lambda: None)
    assert device.cuda_memory_info() is None
