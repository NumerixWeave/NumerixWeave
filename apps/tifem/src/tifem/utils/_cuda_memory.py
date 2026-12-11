"""Free and total memory of the CUDA device this process works on, read through the driver.

Used by the start-state guard to decide whether device clones fit. Only the standard library
is used (``ctypes`` on the CUDA driver library), so the guard needs no optional or experimental
package for this query.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any


def cuda_memory_info(*, library: Any = None) -> tuple[int, int] | None:
    """``(free, total)`` bytes from ``cuMemGetInfo`` in the context current on this thread.

    After ``ti.init(arch=ti.cuda)`` Taichi's context is current on the thread that initialised
    it. ``free`` is device-wide, so it includes what other processes on the GPU hold.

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
    return int(free.value), int(total.value)


def _load_cuda_driver() -> Any:
    names = ("nvcuda.dll",) if sys.platform.startswith("win") else ("libcuda.so.1", "libcuda.so")
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None
