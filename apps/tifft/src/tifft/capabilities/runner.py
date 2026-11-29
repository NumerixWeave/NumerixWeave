"""TiFFT child entry point for the neutral process supervisor.

The child emits only non-terminal events; the supervisor owns cancellation and terminal status.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .runs import SUPPORTED_TAICHI_BACKENDS

_EVENT_PREFIX = "NW_RUN_EVENT "


def _emit(kind: str, **payload: Any) -> None:
    print(_EVENT_PREFIX + json.dumps({"kind": kind, **payload}, separators=(",", ":")), flush=True)


def _progress(fraction: float, stage: str, message: str) -> None:
    _emit("progress", progress={"fraction": fraction, "stage": stage, "message": message})


def _diagnostic(code: str, message: str, exception: Exception) -> None:
    """Report a bounded, secret-free failure summary rather than a traceback."""
    _emit(
        "diagnostic",
        diagnostic={
            "code": code,
            "severity": "error",
            "message": message,
            "source": "provider",
            "details": {"exception_type": type(exception).__name__},
        },
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one provider-staged TiFFT configuration")
    parser.add_argument("config", type=Path)
    parser.add_argument("--backend", required=True, choices=sorted(SUPPORTED_TAICHI_BACKENDS))
    parser.add_argument("--default-fp", required=True, choices=("f32", "f64"))
    return parser


def _load_config(path: Path):
    from tifft.Sim_managers.config.loader import ConfigLoader

    return ConfigLoader.load(path)


def _initialize_runtime(*, backend: str, default_fp: str, config: Any) -> str:
    """Initialize the provider-owned Taichi and Torch runtime once per child."""
    import taichi as ti
    import torch

    from tifft.Sim_managers.config.schema import resolve_torch_device

    configured_precision = config.optimization.ti_type
    if configured_precision != default_fp:
        raise ValueError(
            "staged TiFFT precision does not match the runner precision "
            f"({configured_precision!r} != {default_fp!r})"
        )
    resolved_device = resolve_torch_device(
        config.optimization.torch_device,
        allow_mps=(default_fp == "f32"),
    )
    # Validates the resolved device before the manager is built.
    torch.device(resolved_device)
    if backend == "cpu":
        torch.use_deterministic_algorithms(True)
    ti.init(
        arch={
            "cpu": ti.cpu,
            "cuda": ti.cuda,
            "metal": ti.metal,
            "vulkan": ti.vulkan,
        }[backend],
        default_fp=ti.f64 if default_fp == "f64" else ti.f32,
    )
    ti.set_logging_level("critical")
    return resolved_device


def _run_manager(config: Any) -> int:
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    UnifiedSimManager(config=config).run()
    return 0


def _media_type(path: Path) -> str:
    return {
        ".csv": "text/csv",
        ".json": "application/json",
        ".npz": "application/x-npz",
        ".vti": "application/vnd.vtk.vti+xml",
        ".pvd": "application/vnd.vtk.collection+xml",
    }.get(path.suffix.lower(), "application/octet-stream")


def _announce_artifacts(run_directory: Path) -> None:
    root = (run_directory / "results").resolve()
    if not root.is_dir() or not root.is_relative_to(run_directory):
        return
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        resolved = path.resolve()
        if not resolved.is_relative_to(run_directory):
            continue
        _emit(
            "artifact",
            artifact={
                "name": "results",
                "path": resolved.relative_to(run_directory).as_posix(),
                "media_type": _media_type(resolved),
            },
        )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    run_directory = Path.cwd().resolve()
    config_path = args.config.resolve()
    os.environ["TI_BACKEND"] = args.backend

    _progress(0.0, "loading_configuration", "Loading staged TiFFT configuration")
    try:
        config = _load_config(config_path)
    except Exception as exception:
        _diagnostic(
            "tifft.run.configuration_failed", "TiFFT configuration could not be loaded.", exception
        )
        return 2

    _progress(0.1, "initializing", f"Initializing TiFFT on {args.backend} ({args.default_fp})")
    try:
        torch_device = _initialize_runtime(
            backend=args.backend,
            default_fp=args.default_fp,
            config=config,
        )
    except Exception as exception:
        _diagnostic(
            "tifft.run.initialization_failed", "TiFFT runtime initialization failed.", exception
        )
        return 3

    _progress(0.2, "running", f"Running TiFFT with Torch device {torch_device}")
    try:
        result = _run_manager(config)
    except Exception as exception:
        _diagnostic(
            "tifft.run.manager_failed",
            "TiFFT simulation failed during manager execution.",
            exception,
        )
        return 4
    if result != 0:
        failure = RuntimeError(f"manager returned exit code {result}")
        _diagnostic(
            "tifft.run.manager_failed", "TiFFT manager returned a non-zero result.", failure
        )
        return result

    _progress(0.9, "collecting_artifacts", "TiFFT solve completed; announcing artifacts")
    _announce_artifacts(run_directory)
    _progress(1.0, "finished", "TiFFT provider work completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
