"""Bind each rank to its own GPU through ``CUDA_VISIBLE_DEVICES``, and check the binding.

Taichi 1.7.4 always opens CUDA ordinal 0 (the primary context) and Torch defaults to
``cuda:0``, so a rank selects its GPU by reordering the visible list so that its own device
comes first. With local rank ``k`` and visible list ``L``, the rank sees
``L[k], L[k+1], ..., L[k-1]``: ordinal 0 is its own GPU and the peers stay visible for
peer-to-peer transfers.

The reordering only takes effect if it happens before anything in the process creates a CUDA
context: ``ti.init`` with a CUDA arch, ``torch.cuda``, or a CUDA-aware MPI. Call
:func:`bind_from_environment` first thing in the entry point, then initialise, then call
:func:`verify_rank_devices` (collective), which gathers every rank's device UUID and checks
the result with :func:`verify_binding`. :func:`cuda_device_identity` reads the UUID, PCI bus
ID, name and driver version of ordinal 0 from the active engine or CUDA driver.

Nothing here imports Taichi or Torch, and the environment and device count can be passed in,
so the module can be exercised without a GPU.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LOCAL_RANK_VARIABLES",
    "DeviceBinding",
    "DeviceBindingError",
    "bind_from_environment",
    "cuda_device_identity",
    "cuda_memory_info",
    "format_uuid",
    "local_rank_from_environment",
    "nvidia_smi_device_count",
    "verify_binding",
    "verify_rank_devices",
]

LOCAL_RANK_VARIABLES = (
    "NW_LOCAL_RANK",
    "LOCAL_RANK",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "SLURM_LOCALID",
)
"""Variables that carry the node-local rank, in the order they are consulted.

``NW_LOCAL_RANK`` is an explicit override. The others run from the innermost launcher to the
outermost: ``torchrun`` inside an ``srun`` step, or ``mpirun`` inside an ``sbatch`` script,
inherits a ``SLURM_LOCALID`` that names the launcher's task, not the worker's.
"""


class DeviceBindingError(RuntimeError):
    """The rank-to-device binding is impossible or was found broken."""


@dataclass(frozen=True)
class DeviceBinding:
    """What :func:`bind_from_environment` decided.

    Attributes
    ----------
    local_rank:
        The node-local rank, or ``None`` when no launcher variable was found.
    source:
        The variable the local rank came from (``"argument"`` when passed explicitly), or
        ``None``.
    visible_devices:
        The device list now in effect, ordinal 0 first: indices or UUIDs as they appear in
        ``CUDA_VISIBLE_DEVICES``. Empty when no device list is known.
    changed:
        Whether ``CUDA_VISIBLE_DEVICES`` was written.
    """

    local_rank: int | None
    source: str | None
    visible_devices: tuple[str, ...]
    changed: bool

    @property
    def device(self) -> str | None:
        """This rank's device (ordinal 0) as named in the mask, or ``None``."""
        return self.visible_devices[0] if self.visible_devices else None


def local_rank_from_environment(
    environ: Mapping[str, str] | None = None,
) -> tuple[int, str] | tuple[None, None]:
    """Return ``(local_rank, variable)`` from the first set variable of
    :data:`LOCAL_RANK_VARIABLES`, or ``(None, None)`` when none is set.

    Raises
    ------
    DeviceBindingError
        If the first set variable is not a non-negative integer.
    """
    environ = os.environ if environ is None else environ
    for name in LOCAL_RANK_VARIABLES:
        raw = environ.get(name, "").strip()
        if not raw:
            continue
        try:
            value = int(raw)
        except ValueError:
            raise DeviceBindingError(f"{name}={raw!r} is not an integer local rank") from None
        if value < 0:
            raise DeviceBindingError(f"{name}={raw!r} is negative")
        return value, name
    return None, None


def nvidia_smi_device_count() -> int:
    """Count the GPUs ``nvidia-smi -L`` lists, or return 0 when it is missing or fails.

    MIG instances are listed under their parent GPU and are not counted: with no mask, CUDA
    enumerates whole GPUs.
    """
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return 0
    try:
        result = subprocess.run(
            [executable, "-L"], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    if result.returncode != 0:
        return 0
    return _count_nvidia_smi_gpus(result.stdout)


def _count_nvidia_smi_gpus(listing: str) -> int:
    return sum(1 for line in listing.splitlines() if line.startswith("GPU "))


def bind_from_environment(
    environ: MutableMapping[str, str] | None = None,
    *,
    local_rank: int | None = None,
    device_count: int | None = None,
) -> DeviceBinding:
    """Rotate ``CUDA_VISIBLE_DEVICES`` so that this rank's GPU is ordinal 0.

    The local rank comes from ``local_rank`` when given, else from the environment
    (:func:`local_rank_from_environment`). The visible list is the existing mask when
    ``CUDA_VISIBLE_DEVICES`` is set (indices or UUIDs, kept verbatim), else the indices
    ``0..n-1`` with ``n = device_count`` or, when that is ``None``, the count ``nvidia-smi -L``
    reports. ``nvidia-smi`` runs only in that last case.

    The environment is left unchanged when there is nothing to choose:

    - no local rank is known (a plain single-process run);
    - the mask holds one device, as under cgroup or ``--gpu-bind`` isolation, where every rank
      sees only its own GPU;
    - no device is known (no mask and a device count of 0, e.g. a CPU-only host).

    Parameters
    ----------
    environ:
        The environment to read and update; defaults to ``os.environ``.
    local_rank:
        Explicit node-local rank, overriding the environment.
    device_count:
        Number of GPUs on the node, used only when there is no mask.

    Raises
    ------
    DeviceBindingError
        If a CUDA context may already exist (Torch has initialised CUDA), the mask is malformed
        or repeats a device, or the local rank has no device of its own in a list of two or more.
    """
    environ = os.environ if environ is None else environ
    _refuse_after_cuda_init()
    if local_rank is None:
        local_rank, source = local_rank_from_environment(environ)
    else:
        if local_rank < 0:
            raise DeviceBindingError(f"local rank must be non-negative, got {local_rank}")
        source = "argument"

    mask = environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        devices = _parse_mask(mask)
    else:
        count = nvidia_smi_device_count() if device_count is None else int(device_count)
        if count < 0:
            raise DeviceBindingError(f"device count must be non-negative, got {count}")
        devices = tuple(str(index) for index in range(count))

    if local_rank is None or len(devices) <= 1:
        return DeviceBinding(local_rank, source, devices, changed=False)
    if local_rank >= len(devices):
        raise DeviceBindingError(
            f"local rank {local_rank} (from {source}) has no device of its own: "
            f"{len(devices)} visible ({', '.join(devices)})"
        )
    rotated = devices[local_rank:] + devices[:local_rank]
    environ["CUDA_VISIBLE_DEVICES"] = ",".join(rotated)
    return DeviceBinding(local_rank, source, rotated, changed=True)


def verify_binding(
    gathered: Sequence[tuple[str, str]],
    *,
    rank: int | None = None,
    binding: DeviceBinding | None = None,
) -> None:
    """Refuse two ranks on one device, and optionally check this rank's own device.

    Parameters
    ----------
    gathered:
        ``(hostname, device UUID)`` of every rank, in rank order, as an allgather returns it.
        UUIDs may carry the ``GPU-`` prefix of ``nvidia-smi`` or not (Torch prints them bare);
        the comparison ignores the prefix and case.
    rank:
        This rank's index into ``gathered``; needed with ``binding``.
    binding:
        This rank's :class:`DeviceBinding`. When its device is a UUID (or UUID prefix, as CUDA
        accepts), this rank's gathered UUID must match it. Index-valued masks cannot be checked
        this way, since indices name no particular GPU.

    Raises
    ------
    DeviceBindingError
        If a rank reports no UUID, two ranks on one host report the same UUID, or this rank's
        device differs from the one it was bound to. Every rank raises the same message for the
        duplicate check, since each folds the same gathered list.
    """
    seen: dict[tuple[str, str], int] = {}
    clashes: list[str] = []
    for index, (host, uuid) in enumerate(gathered):
        if not uuid:
            raise DeviceBindingError(f"rank {index} on {host} reported no device UUID")
        key = (host, _normalise_uuid(uuid))
        if key in seen:
            clashes.append(f"ranks {seen[key]} and {index} share device {uuid} on {host}")
        else:
            seen[key] = index
    if clashes:
        raise DeviceBindingError(
            "; ".join(clashes) + ". Check the launcher's GPU binding and the local-rank variables."
        )
    if binding is None or binding.device is None or not _is_uuid(binding.device):
        return
    if rank is None:
        raise DeviceBindingError("verify_binding needs rank to check a binding")
    actual = _normalise_uuid(gathered[rank][1])
    expected = _normalise_uuid(binding.device)
    if not actual.startswith(expected):
        raise DeviceBindingError(
            f"rank {rank} runs on {gathered[rank][1]}, but was bound to {binding.device}"
        )


def _cuda_entry(ti, name):
    nw = getattr(ti, "nw", None)
    entry = getattr(nw, name, None)
    if (
        entry is not None
        and getattr(nw, "supports", None)
        and nw.supports(f"runtime.{name}", arch=ti.cuda)
    ):
        return entry
    return None


def cuda_device_identity(ordinal: int = 0, *, library: Any = None) -> dict[str, Any] | None:
    """Identify CUDA device ``ordinal`` as this process sees it, through the CUDA driver API.

    Returns ``{"uuid", "pci_bus_id", "name", "driver_version"}``, with the UUID in the
    ``GPU-xxxxxxxx-...`` form ``nvidia-smi`` prints, or ``None`` when the driver library cannot
    be loaded, does not initialise, or has no such device (a CPU-only host). Ordinal 0 is the
    device Taichi and Torch open after :func:`bind_from_environment`. ``cuInit`` creates no
    context and allocates no device memory, so the call is cheap before or after ``ti.init``.

    ``library`` replaces the loaded driver library (a ``ctypes`` handle or a stand-in with the
    same functions); tests use it.
    """
    ti = sys.modules.get("taichi")
    entry = _cuda_entry(ti, "cuda_device") if ordinal == 0 and library is None else None
    if (
        entry
        and ti.lang.impl.get_runtime().prog is not None
        and ti.lang.impl.current_cfg().arch == ti.cuda
    ):
        info = entry()
        # The engine describes the device its context is on. A result for another ordinal
        # falls through to the driver; an older result without ``ordinal`` is ordinal 0.
        if getattr(info, "ordinal", 0) == ordinal:
            version = info.driver_version
            return {
                "uuid": info.uuid,
                "pci_bus_id": info.pci_bus_id.lower(),
                "name": info.name,
                "driver_version": f"{version // 1000}.{version % 1000 // 10}",
            }
    lib = _load_cuda_driver() if library is None else library
    if lib is None:
        return None
    try:
        if lib.cuInit(0) != 0:
            return None
        count = ctypes.c_int(0)
        if lib.cuDeviceGetCount(ctypes.byref(count)) != 0 or not 0 <= ordinal < count.value:
            return None
        handle = ctypes.c_int(0)
        if lib.cuDeviceGet(ctypes.byref(handle), ordinal) != 0:
            return None
        raw_uuid = (ctypes.c_ubyte * 16)()
        uuid_call = getattr(lib, "cuDeviceGetUuid_v2", None) or lib.cuDeviceGetUuid
        if uuid_call(raw_uuid, handle) != 0:
            return None
        bus = ctypes.create_string_buffer(64)
        name = ctypes.create_string_buffer(256)
        version = ctypes.c_int(0)
        bus_ok = lib.cuDeviceGetPCIBusId(bus, len(bus), handle) == 0
        name_ok = lib.cuDeviceGetName(name, len(name), handle) == 0
        version_ok = lib.cuDriverGetVersion(ctypes.byref(version)) == 0
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return {
        "uuid": format_uuid(bytes(raw_uuid)),
        "pci_bus_id": bus.value.decode(errors="replace").lower() if bus_ok else None,
        "name": name.value.decode(errors="replace") if name_ok else None,
        "driver_version": (
            f"{version.value // 1000}.{(version.value % 1000) // 10}" if version_ok else None
        ),
    }


def cuda_memory_info(*, library: Any = None) -> tuple[int, int] | None:
    """``(free, total)`` bytes of the CUDA device this process works on, or ``None``.

    Reads ``cuMemGetInfo`` through the driver library, in the context current on the calling
    thread (the one ``ti.init(arch=ti.cuda)`` or Torch made current). Without a current
    context, ordinal 0's primary context is borrowed for the call, but only when it already
    exists: it is retained, pushed, popped and released again. A context is never created,
    since creating one takes device memory itself. ``free`` is device-wide, so it includes
    what other processes on the GPU hold.

    Returns ``None`` when the driver library cannot be loaded or initialised, when no context
    exists in this process (a CPU-only run, or before any CUDA initialisation), or when a
    driver call fails. ``library`` replaces the loaded driver library, as in
    :func:`cuda_device_identity`.
    """
    lib = _load_cuda_driver() if library is None else library
    if lib is None:
        return None
    free = ctypes.c_size_t(0)
    total = ctypes.c_size_t(0)
    try:
        if lib.cuInit(0) != 0:
            return None
        mem_get_info = _driver_call(lib, "cuMemGetInfo")
        current = ctypes.c_void_p(None)
        if lib.cuCtxGetCurrent(ctypes.byref(current)) != 0:
            return None
        if current.value:
            status = mem_get_info(ctypes.byref(free), ctypes.byref(total))
        else:
            status = _mem_info_in_active_primary_context(lib, mem_get_info, free, total)
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    if status != 0:
        return None
    return int(free.value), int(total.value)


def _driver_call(lib: Any, name: str) -> Any:
    # cuda.h maps these names to their _v2 entry points; older drivers have only the plain one.
    return getattr(lib, f"{name}_v2", None) or getattr(lib, name)


def _mem_info_in_active_primary_context(
    lib: Any, mem_get_info: Any, free: ctypes.c_size_t, total: ctypes.c_size_t
) -> int:
    """Run ``mem_get_info`` in ordinal 0's primary context if it is active; nonzero otherwise."""
    count = ctypes.c_int(0)
    if lib.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value < 1:
        return 1
    handle = ctypes.c_int(0)
    if lib.cuDeviceGet(ctypes.byref(handle), 0) != 0:
        return 1
    flags = ctypes.c_uint(0)
    active = ctypes.c_int(0)
    if lib.cuDevicePrimaryCtxGetState(handle, ctypes.byref(flags), ctypes.byref(active)) != 0:
        return 1
    if not active.value:
        return 1
    context = ctypes.c_void_p(None)
    if lib.cuDevicePrimaryCtxRetain(ctypes.byref(context), handle) != 0:
        return 1
    try:
        if _driver_call(lib, "cuCtxPushCurrent")(context) != 0:
            return 1
        try:
            return mem_get_info(ctypes.byref(free), ctypes.byref(total))
        finally:
            popped = ctypes.c_void_p(None)
            _driver_call(lib, "cuCtxPopCurrent")(ctypes.byref(popped))
    finally:
        _driver_call(lib, "cuDevicePrimaryCtxRelease")(handle)


def format_uuid(raw: bytes) -> str:
    """Format the 16 bytes of a CUDA device UUID as ``nvidia-smi`` does: ``GPU-8-4-4-4-12``."""
    if len(raw) != 16:
        raise ValueError(f"a CUDA UUID has 16 bytes, got {len(raw)}")
    h = raw.hex()
    return f"GPU-{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def _load_cuda_driver() -> Any:
    names = ("nvcuda.dll",) if sys.platform.startswith("win") else ("libcuda.so.1", "libcuda.so")
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def verify_rank_devices(
    transport: Any,
    binding: DeviceBinding | None,
    identity: Mapping[str, Any] | None,
    *,
    hostname: str | None = None,
) -> dict[str, Any]:
    """Gather every rank's device, check the binding, and return this rank's device record.

    Collective: every rank calls it once, in the same program order, through
    ``transport.allgather_object``. When no rank has a device (``identity`` is ``None``
    everywhere, a CPU run) nothing is checked. Otherwise :func:`verify_binding` runs on the
    gathered ``(hostname, UUID)`` list, so a rank without a UUID, two ranks on one GPU, or a
    UUID mask that does not match the device raises the same error on every rank (the last
    check only on the rank concerned).

    The record holds the hostname, this rank's identity (``uuid``, ``pci_bus_id``, ``name``,
    ``driver_version``; ``None`` each without a device), the binding (``local_rank``,
    ``binding_source``, ``visible_devices``, ``mask_changed``), ``verified`` and ``ranks``:
    the gathered ``[hostname, uuid]`` of every rank in rank order, the run's rank-to-GPU map.

    Raises:
        DeviceBindingError: see above.
    """
    host = socket.gethostname() if hostname is None else hostname
    ident = dict(identity) if identity is not None else {}
    uuid = ident.get("uuid") or None
    gathered = [tuple(item) for item in transport.allgather_object((host, uuid))]
    verified = any(item[1] for item in gathered)
    if verified:
        verify_binding(
            [(h, u or "") for h, u in gathered], rank=int(transport.rank()), binding=binding
        )
    return {
        "hostname": host,
        "uuid": uuid,
        "pci_bus_id": ident.get("pci_bus_id"),
        "name": ident.get("name"),
        "driver_version": ident.get("driver_version"),
        "local_rank": binding.local_rank if binding is not None else None,
        "binding_source": binding.source if binding is not None else None,
        "visible_devices": list(binding.visible_devices) if binding is not None else None,
        "mask_changed": bool(binding.changed) if binding is not None else False,
        "verified": verified,
        "ranks": [[h, u] for h, u in gathered],
    }


def _parse_mask(mask: str) -> tuple[str, ...]:
    entries = tuple(entry.strip() for entry in mask.split(","))
    if entries == ("",):
        return ()
    if any(not entry for entry in entries):
        raise DeviceBindingError(f"CUDA_VISIBLE_DEVICES={mask!r} has an empty entry")
    for entry in entries:
        if not _is_uuid(entry) and not (entry.isdigit()):
            raise DeviceBindingError(
                f"CUDA_VISIBLE_DEVICES={mask!r}: {entry!r} is neither an index nor a UUID"
            )
    canonical = [
        _normalise_uuid(entry) if _is_uuid(entry) else str(int(entry)) for entry in entries
    ]
    if len(set(canonical)) != len(canonical):
        raise DeviceBindingError(f"CUDA_VISIBLE_DEVICES={mask!r} lists a device twice")
    return entries


def _is_uuid(entry: str) -> bool:
    return entry.upper().startswith(("GPU-", "MIG-"))


def _normalise_uuid(uuid: str) -> str:
    uuid = uuid.strip().lower()
    return uuid[4:] if uuid.startswith("gpu-") else uuid


def _refuse_after_cuda_init() -> None:
    # Only Torch exposes a public "is a CUDA context up" query. Taichi does not, so a
    # ti.init(arch=ti.cuda) before this call goes undetected here; verify_binding catches the
    # resulting clash afterwards.
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    is_initialized = getattr(cuda, "is_initialized", None)
    if callable(is_initialized) and is_initialized():
        raise DeviceBindingError(
            "CUDA is already initialised in this process; call bind_from_environment() before "
            "torch.cuda, ti.init or a CUDA-aware MPI touch the GPU"
        )
