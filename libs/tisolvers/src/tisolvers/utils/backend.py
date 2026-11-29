"""Backend-aware dtype and layout choices for solver reductions.

Entry points: :func:`resolve_reduce_dtype`, :func:`is_cpu_arch`. Metal and
Vulkan (SPIR-V) have no ``f64``, so reduction accumulators fall back to the
field dtype there; CPU and CUDA accumulate in ``f64``.
"""

from __future__ import annotations

import taichi as ti


def _archs_without_f64() -> frozenset:
    """Arch enums without ``f64``; looked up lazily since a build may lack them."""
    archs: set = set()
    for name in ("metal", "vulkan"):
        arch = getattr(ti, name, None)
        if arch is not None:
            archs.add(arch)
    return frozenset(archs)


def is_cpu_arch() -> bool:
    """True when the active arch is a CPU backend (or Taichi is not initialised).

    Decides reduction layout: CPU uses few cache-line-padded slots to avoid
    false sharing, GPU many unpadded slots.
    """
    try:
        arch = ti.lang.impl.current_cfg().arch
    except Exception:
        return True
    cpu_archs = {
        a for a in (getattr(ti, n, None) for n in ("x64", "arm64", "cpu")) if a is not None
    }
    return arch in cpu_archs


def resolve_reduce_dtype(field_dtype):
    """Accumulator dtype: ``ti.f64``, or ``field_dtype`` on Metal/Vulkan.

    Reads the active arch, so call after ``ti.init``; returns ``ti.f64`` if
    Taichi is not initialised.
    """
    try:
        arch = ti.lang.impl.current_cfg().arch
    except Exception:
        return ti.f64
    if arch in _archs_without_f64():
        return field_dtype
    return ti.f64
