"""Taichi backend selection for tipf scripts: ``TI_BACKEND`` -> arch and working precision.

Metal compiles no f64 kernel argument or field, so a Metal run uses f32 (experimental,
see ``docs/backend_support.md``); CPU and CUDA keep the configured precision (f64 by
default). The demo ``run.py`` files call :func:`init_taichi_from_env` and then
:func:`with_working_precision` on the loaded ``SimConfig``.
"""

from __future__ import annotations

import os
from typing import Any

BACKEND_ENV = "TI_BACKEND"
SUPPORTED_BACKENDS = ("cpu", "cuda", "metal", "vulkan")
#: Backends that cannot run f64: the working precision is forced to f32 there.
F32_ONLY_BACKENDS = frozenset({"metal"})


def backend_from_env(default: str = "cpu") -> str:
    """Return the lower-cased ``TI_BACKEND`` value (``default`` when unset).

    Raises:
        ValueError: the value is not one of :data:`SUPPORTED_BACKENDS`.
    """
    backend = os.environ.get(BACKEND_ENV, default).strip().lower()
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"{BACKEND_ENV}={backend!r} is not supported; expected one of {SUPPORTED_BACKENDS}."
        )
    return backend


def working_precision(backend: str, requested: str = "f64") -> str:
    """``"f32"`` on an f32-only backend (Metal), else ``requested``."""
    return "f32" if backend in F32_ONLY_BACKENDS else requested


def init_taichi_from_env(
    *, requested: str = "f64", default_backend: str = "cpu", enable_fallback: bool = True
) -> tuple[Any, str]:
    """``ti.init`` on the ``TI_BACKEND`` arch with the backend's working precision.

    Returns ``(ti, ti_type)`` where ``ti_type`` is the ``"f32"``/``"f64"`` literal the
    run must use for ``optimization.ti_type``. Without ``enable_fallback`` a backend that
    Taichi cannot start raises ``RuntimeError`` instead of running on the CPU.
    """
    import taichi as ti

    backend = backend_from_env(default_backend)
    ti_type = working_precision(backend, requested)
    arch = {"cpu": ti.cpu, "cuda": ti.cuda, "metal": ti.metal, "vulkan": ti.vulkan}[backend]
    ti.init(
        arch=arch,
        default_fp=ti.f32 if ti_type == "f32" else ti.f64,
        enable_fallback=enable_fallback,
    )
    ti.set_logging_level("critical")
    return ti, ti_type


#: ``solver.kind`` values supported on Metal (f32). ``implicit_fd`` is not: its
#: finite-difference JVP step is fixed at an f64-sized 1e-7 and its kernels take f64 args.
METAL_SOLVER_KINDS = frozenset({"explicit_fd", "imex_fd"})


def active_arch_name() -> str | None:
    """Name of the active Taichi arch (``"metal"``, ``"x64"``, ...); ``None`` before ``ti.init``."""
    import taichi as ti

    try:
        arch = ti.lang.impl.current_cfg().arch
    except Exception:
        return None
    return str(getattr(arch, "name", arch)).lower()


def check_metal_scope(ti_type: str, solver_kind: str, arch_name: str | None = None) -> None:
    """Raise when a Metal run asks for f64 or for a solver kind outside the Metal scope.

    A no-op on every other arch. Called by ``UnifiedSimManager`` before any allocation,
    because on Metal a failed f64 compile leaves the process to abort on its next write.

    Raises:
        ValueError: Metal with ``ti_type="f64"`` or ``solver_kind`` not in
            :data:`METAL_SOLVER_KINDS`.
    """
    name = active_arch_name() if arch_name is None else str(arch_name).lower()
    if name not in F32_ONLY_BACKENDS:
        return
    if ti_type != "f32":
        raise ValueError(
            f"tipf on Metal runs in f32 only (Metal has no f64); got optimization.ti_type="
            f"{ti_type!r}. Set ti_type: f32 and ti.init(default_fp=ti.f32), or run on CPU/CUDA. "
            "See docs/backend_support.md."
        )
    if solver_kind not in METAL_SOLVER_KINDS:
        raise ValueError(
            f"solver.kind={solver_kind!r} is not supported on Metal; Metal (experimental, "
            f"f32) supports {sorted(METAL_SOLVER_KINDS)}. Run implicit_fd on CPU/CUDA in f64. "
            "See docs/backend_support.md."
        )


def with_working_precision(cfg: Any, ti_type: str) -> Any:
    """Return ``cfg`` re-validated with ``optimization.ti_type = ti_type`` (``cfg`` if equal).

    Re-validation (not ``model_copy``) re-runs the precision-dependent validators, such
    as the boundary-value tolerance.
    """
    if cfg.optimization.ti_type == ti_type:
        return cfg
    data = cfg.model_dump(mode="python", exclude_unset=True)
    data.setdefault("optimization", {})["ti_type"] = ti_type
    return type(cfg).model_validate(data)


__all__ = [
    "BACKEND_ENV",
    "F32_ONLY_BACKENDS",
    "METAL_SOLVER_KINDS",
    "SUPPORTED_BACKENDS",
    "active_arch_name",
    "backend_from_env",
    "check_metal_scope",
    "init_taichi_from_env",
    "with_working_precision",
    "working_precision",
]
