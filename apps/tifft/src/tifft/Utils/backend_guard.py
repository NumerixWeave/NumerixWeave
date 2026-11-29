"""Fail fast when tifft is used on a Taichi backend it does not support (Metal).

tifft is not qualified on Metal: a Metal external-array write can erase earlier
material domains (see lesson L251) and the finite-strain paths are f64-only, so a
Metal run could return a wrong certificate or abort inside Taichi. The torch MPS
device for the FFT is a separate setting (``optimization.torch_device``) and is not
affected. See ``docs/backend_support.md`` for the backend x precision table.
"""

from __future__ import annotations

import taichi as ti

UNSUPPORTED_ARCH_NAMES = frozenset({"metal"})

_SCOPE = (
    "On Metal (Apple Silicon) NumerixWeave supports, experimentally and in f32 only: "
    "tipf (explicit_fd, imex_fd), tiprpo, and the tisolvers Krylov solvers, L-BFGS-box "
    "and NewtonKrylov. tifem, tifft and the ticonstit material laws are not supported "
    "on Metal; run tifft with Taichi on CPU (TI_BACKEND=cpu) or CUDA. "
    "See docs/backend_support.md."
)


class UnsupportedBackendError(RuntimeError):
    """tifft was initialised on a Taichi backend it does not support."""


def active_arch_name() -> str | None:
    """Name of the active Taichi arch (``"metal"``, ``"x64"``, ...); ``None`` before ``ti.init``."""
    try:
        arch = ti.lang.impl.current_cfg().arch
    except Exception:
        return None
    return str(getattr(arch, "name", arch)).lower()


def ensure_supported_backend(arch_name: str | None = None) -> None:
    """Raise :class:`UnsupportedBackendError` when the active (or given) arch is Metal.

    Raises:
        UnsupportedBackendError: the arch is in :data:`UNSUPPORTED_ARCH_NAMES`.
    """
    name = active_arch_name() if arch_name is None else str(arch_name).lower()
    if name in UNSUPPORTED_ARCH_NAMES:
        raise UnsupportedBackendError(
            f"tifft is not supported on the Taichi {name!r} backend. {_SCOPE}"
        )


__all__ = [
    "UNSUPPORTED_ARCH_NAMES",
    "UnsupportedBackendError",
    "active_arch_name",
    "ensure_supported_backend",
]
