"""Detection of NW_Engine native operations and the choice between native and reference paths.

NW_Engine (``nw-engine``, the NumerixWeave Taichi fork) exports ``taichi.nw`` with a
capability description: ``CAPABILITIES_VERSION``, ``capabilities()`` and ``supports()``.
Upstream Taichi has no ``taichi.nw``. Detection uses only that symbol; distribution
metadata and ``taichi.__version__`` (``1.7.4`` on both) say nothing about the operations.

An operation takes its native path only when the engine implements it for the dtype and
backend at hand, the kernel is not differentiated, and the (operation, dtype, backend)
triple is in the caller's qualified set, which holds triples with native qualification
evidence. Everything else runs the caller's reference implementation, which stays the
tested default on upstream Taichi. A native path that is selected and then fails raises;
it never falls back silently. ``set_path_override`` forces one path for tests and
measurements; it is not a user setting.

Every NumerixWeave library that adapts a native operation ships an identical copy of this
file: libraries may not import each other (INV-DG-1). ``tests/cross_package/
test_nw_engine_copies.py`` checks that the copies are equal. It uses only Taichi's
public module attributes and must run after the package's ``_taichi_backend`` check.
"""

from __future__ import annotations

REQUIRED_CAPABILITIES_VERSION = 1

NATIVE = "native"
REFERENCE = "reference"

_override: str | None = None


def engine():
    """``taichi.nw`` when the running Taichi is NW_Engine with a usable capability
    description, else ``None``."""
    import taichi as ti

    nw = getattr(ti, "nw", None)
    if nw is None:
        return None
    version = getattr(nw, "CAPABILITIES_VERSION", 0)
    if not isinstance(version, int) or version < REQUIRED_CAPABILITIES_VERSION:
        return None
    return nw


def supports(operation: str, **query) -> bool:
    """Whether the engine implements ``operation`` for every given dtype/arch/... query."""
    nw = engine()
    return nw is not None and bool(nw.supports(operation, **query))


def current_arch_name() -> str:
    """Name of the backend of the current Taichi program (``x64``, ``arm64``, ``cuda``...)."""
    from taichi._lib import core as _ti_core
    from taichi.lang import impl

    return _ti_core.arch_name(impl.current_cfg().arch)


def compiling_differentiated_kernel() -> bool:
    """Whether the kernel being compiled is a forward- or reverse-mode autodiff kernel."""
    from taichi.lang import impl
    from taichi.lang.enums import AutodiffMode

    kernel = impl.get_runtime().current_kernel
    return kernel is not None and kernel.autodiff_mode in (
        AutodiffMode.FORWARD,
        AutodiffMode.REVERSE,
    )


def set_path_override(path: str | None) -> str | None:
    """Force ``"native"`` or ``"reference"`` for every adapted operation (``None`` restores
    the qualified-set rule). Returns the previous value. For tests and measurements."""
    global _override
    if path not in (None, NATIVE, REFERENCE):
        raise ValueError(f"path override must be None, {NATIVE!r} or {REFERENCE!r}, got {path!r}")
    previous, _override = _override, path
    return previous


def path_override() -> str | None:
    """The path forced by :func:`set_path_override`, or ``None``. A caller whose qualified
    set is empty can return its reference path when this is ``None`` without probing the
    engine, since :func:`select_path` would then return ``"reference"`` anyway."""
    return _override


def select_path(
    operation: str, qualified, *, dtype: str, arch: str, differentiated: bool = False, **query
) -> str:
    """``"native"`` or ``"reference"`` for ``operation`` (see the module docstring).

    ``qualified`` is a collection of ``(operation, dtype, arch)`` triples. An override to
    ``"native"`` for an operation the engine lacks raises ``RuntimeError``.
    """
    if differentiated or _override == REFERENCE:
        return REFERENCE
    available = supports(operation, dtype=dtype, arch=arch, **query)
    if _override == NATIVE:
        if not available:
            raise RuntimeError(
                f"native {operation} was requested but this Taichi does not provide it for "
                f"dtype={dtype}, arch={arch}, {query}"
            )
        return NATIVE
    if available and (operation, dtype, arch) in qualified:
        return NATIVE
    return REFERENCE
