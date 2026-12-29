"""Free and total memory of the CUDA device this process works on, read through the driver.

Used by the start-state guard to decide whether device clones fit. Only the standard library
is used (``ctypes`` on the CUDA driver library), so the guard needs no optional or experimental
package for this query.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any

_DEVICE_ATTRIBUTE_INTEGRATED = 18  # CU_DEVICE_ATTRIBUTE_INTEGRATED of cuda.h


def cuda_memory_info(*, library: Any = None) -> tuple[int, int] | None:
    """``(free, total)`` bytes from ``cuMemGetInfo`` in the context current on this thread.

    After ``ti.init(arch=ti.cuda)`` Taichi's context is current on the thread that initialised
    it. ``free`` is device-wide, so it excludes what other processes on the GPU hold.

    An integrated GPU (DGX Spark, Jetson) shares the system memory, and the driver counts only
    its unused pages. The kernel gives up file-cache pages to an allocation, so there ``free``
    is the larger of the driver's value and ``MemAvailable``; otherwise the answer would
    depend on which files were read before the run.

    Returns ``None`` when the driver library cannot be loaded or initialised, when no context
    is current on this thread (a context is never created or borrowed here, since that would
    take device memory itself), or when a driver call fails. Callers treat ``None`` as
    "unknown" and take their safe path. ``library`` replaces the loaded driver library (tests).
    """
    lib = _load_cuda_driver() if library is None else library
    if lib is None:
        return None
    free = ctypes.c_size_t(0)
    total = ctypes.c_size_t(0)
    try:
        if lib.cuInit(0) != 0:
            return None
        current = ctypes.c_void_p(None)
        if lib.cuCtxGetCurrent(ctypes.byref(current)) != 0 or not current.value:
            return None
        # cuda.h maps cuMemGetInfo to its _v2 entry point; older drivers have only the plain one.
        mem_get_info = getattr(lib, "cuMemGetInfo_v2", None) or lib.cuMemGetInfo
        if mem_get_info(ctypes.byref(free), ctypes.byref(total)) != 0:
            return None
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    free_bytes, total_bytes = int(free.value), int(total.value)
    if _is_integrated(lib):
        free_bytes = max(free_bytes, min(_available_system_bytes(), total_bytes))
    return free_bytes, total_bytes


def _is_integrated(lib: Any) -> bool:
    """Whether the current context's device shares the system memory; False when unknown."""
    device = ctypes.c_int(0)
    value = ctypes.c_int(0)
    try:
        if lib.cuCtxGetDevice(ctypes.byref(device)) != 0:
            return False
        if lib.cuDeviceGetAttribute(ctypes.byref(value), _DEVICE_ATTRIBUTE_INTEGRATED, device) != 0:
            return False
    except (AttributeError, OSError, TypeError, ValueError):
        return False
    return value.value != 0


def _available_system_bytes(path: str = "/proc/meminfo") -> int:
    """``MemAvailable`` of Linux in bytes; 0 when it cannot be read."""
    try:
        for line in Path(path).read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _load_cuda_driver() -> Any:
    names = ("nvcuda.dll",) if sys.platform.startswith("win") else ("libcuda.so.1", "libcuda.so")
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None
