"""TiPF child entry point consumed by the neutral process supervisor.

This module owns TiPF configuration loading, Taichi initialization, manager
construction, artifact mapping, and backend cleanup. It deliberately emits no
terminal lifecycle event; the neutral supervisor alone owns lifecycle truth.
"""

from __future__ import annotations

import argparse
import json
import signal
from collections.abc import Callable
from pathlib import Path
from types import FrameType, ModuleType
from typing import Any

import yaml
from pydantic import ValidationError

from nw_capabilities.rank_launcher import add_launch_arguments, parse_launch, run_decomposed
from tipf.Sim_managers.config.loader import ConfigError, ConfigLoader

from .documents import APP_ID, DOCUMENT_VERSION, PROVIDER_REVISION, SCHEMA_ID
from .results import STATUS_FILE
from .runs import SUPPORTED_BACKENDS

_EVENT_PREFIX = "NW_RUN_EVENT "
_HANDOFF_NAMES = {
    "handoff_label.npz": ("handoff-label", "label"),
    "handoff_continuous.npz": ("handoff-continuous", "continuous"),
}
_EXIT_VALIDATION = 2
_EXIT_INITIALIZATION = 3
_EXIT_CONSTRUCTION = 4
_EXIT_RUNTIME = 5
_EXIT_CANCELLED = 130


class _CancellationRequested(KeyboardInterrupt):
    """A supervisor signal requested graceful provider cleanup."""


def _emit(kind: str, **payload: Any) -> None:
    print(
        _EVENT_PREFIX + json.dumps({"kind": kind, **payload}, separators=(",", ":")),
        flush=True,
    )


def _progress(
    fraction: float | None,
    stage: str,
    message: str,
    *,
    step: int | None = None,
    total_steps: int | None = None,
) -> None:
    progress: dict[str, Any] = {"fraction": fraction, "stage": stage, "message": message}
    if step is not None:
        progress["step"] = step
    if total_steps is not None:
        progress["total_steps"] = total_steps
    _emit("progress", progress=progress)


def _log(message: str) -> None:
    _emit("log", log={"text": message})


def _diagnostic(code: str, stage: str, message: str, exception: BaseException) -> None:
    _emit(
        "diagnostic",
        diagnostic={
            "code": code,
            "severity": "error",
            "message": message,
            "source": "provider",
            "details": {
                "stage": stage,
                "exception_type": type(exception).__name__,
                "app_id": APP_ID,
                "provider_revision": PROVIDER_REVISION,
                "schema_id": SCHEMA_ID,
                "schema_version": str(DOCUMENT_VERSION),
            },
        },
    )


def _media_type(path: Path) -> str:
    return {
        ".json": "application/json",
        ".npz": "application/x-npz",
        ".pvd": "application/vnd.vtk.pvd+xml",
        ".pvti": "application/vnd.vtk.pvti+xml",
        ".vti": "application/vnd.vtk.vti+xml",
    }.get(path.suffix.lower(), "application/octet-stream")


def _announce_artifacts(run_directory: Path, output_directory: Path) -> None:
    for path in sorted(item for item in output_directory.rglob("*") if item.is_file()):
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(run_directory)
        except ValueError:
            _emit(
                "diagnostic",
                diagnostic={
                    "code": "tipf.run.artifact_outside_run",
                    "severity": "error",
                    "message": f"Refusing TiPF artifact outside the run directory: {path}",
                    "source": "provider",
                    "details": {"stage": "runtime", "path": str(path)},
                },
            )
            continue
        if "_chunks" in relative.parts:
            continue
        name, channel = _HANDOFF_NAMES.get(path.name, ("visualization", "visualization"))
        _emit(
            "artifact",
            artifact={
                "name": name,
                "path": relative.as_posix(),
                "media_type": _media_type(path),
                "metadata": {
                    "channel": channel,
                    "app_id": APP_ID,
                    "provider_revision": PROVIDER_REVISION,
                    "schema_id": SCHEMA_ID,
                    "schema_version": str(DOCUMENT_VERSION),
                },
            },
        )


def _initialize_taichi(backend: str, default_fp: str, require_backend: bool = False) -> ModuleType:
    """``ti.init``; with ``require_backend`` it raises instead of falling back to the CPU."""
    import taichi as ti

    backend_map = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }
    precision_map = {"f32": ti.f32, "f64": ti.f64}
    ti.init(
        arch=backend_map[backend],
        default_fp=precision_map[default_fp],
        enable_fallback=not require_backend,
    )
    ti.set_logging_level("critical")
    return ti


def _manager_factory(config: Any) -> Any:
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=config)


def _install_signal_handlers() -> Callable[[], None]:
    previous: dict[int, Any] = {}

    def request_cancel(signum: int, _frame: FrameType | None) -> None:
        raise _CancellationRequested(f"received signal {signum}")

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, request_cancel)

    def restore() -> None:
        for signum, handler in previous.items():
            signal.signal(signum, handler)

    return restore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one provider-staged TiPF configuration")
    parser.add_argument("config", type=Path)
    parser.add_argument("--backend", required=True, choices=sorted(SUPPORTED_BACKENDS))
    parser.add_argument("--default-fp", required=True, choices=("f32", "f64"))
    add_launch_arguments(parser)
    return parser


def _run_ranks(args: argparse.Namespace) -> int:
    staged = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = f"results/{staged['name']}"
    return run_decomposed(
        args,
        app_id=APP_ID,
        module="tipf.parallel",
        transport=staged["parallel"].get("transport", "auto"),
        artifacts=(
            *((name, f"{root}/{file}") for file, (name, _) in _HANDOFF_NAMES.items()),
            ("visualization", f"{root}/*.pvd"),
            ("visualization", f"{root}/*.json"),
            ("visualization", f"{root}/*.pvti"),
        ),
        media_type=_media_type,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_launch(_parser(), argv)
    if args.processes > 1:
        return _run_ranks(args)
    config_path = args.config.resolve()
    run_directory = Path.cwd().resolve()
    taichi: ModuleType | None = None
    restore_signals = _install_signal_handlers()
    try:
        _progress(0.0, "validation", "Loading and validating staged TiPF configuration")
        try:
            config = ConfigLoader.load(config_path)
            if config.optimization.ti_type != args.default_fp:
                raise ConfigError(
                    "staged optimization.ti_type does not match the validated RunSpec precision"
                )
            output_directory = (Path(config.output.directory) / config.name).resolve()
            output_directory.relative_to(run_directory)
        except (ConfigError, FileNotFoundError, ValidationError, ValueError) as exception:
            _diagnostic(
                "tipf.run.validation_failed",
                "validation",
                f"TiPF staged configuration validation failed: {exception}",
                exception,
            )
            return _EXIT_VALIDATION

        _progress(0.1, "initialization", f"Initializing Taichi {args.backend}/{args.default_fp}")
        try:
            taichi = _initialize_taichi(args.backend, args.default_fp, args.require_backend)
        except Exception as exception:
            _diagnostic(
                "tipf.run.initialization_failed",
                "initialization",
                f"TiPF Taichi initialization failed: {exception}",
                exception,
            )
            return _EXIT_INITIALIZATION

        _progress(0.2, "construction", "Constructing the registry-resolved TiPF manager")
        try:
            manager = _manager_factory(config)
        except Exception as exception:
            _diagnostic(
                "tipf.run.construction_failed",
                "construction",
                f"TiPF manager construction failed: {exception}",
                exception,
            )
            return _EXIT_CONSTRUCTION

        total_steps = int(config.time.n_steps)
        _log(f"Executing {total_steps} TiPF time steps through UnifiedSimManager")
        _progress(
            0.25,
            "running",
            "TiPF manager owns the time loop; awaiting completion",
            step=0,
            total_steps=total_steps,
        )
        try:
            manager.run()
        except _CancellationRequested:
            raise
        except Exception as exception:
            _diagnostic(
                "tipf.run.runtime_failed",
                "runtime",
                f"TiPF runtime failed: {exception}",
                exception,
            )
            return _EXIT_RUNTIME
        (run_directory / STATUS_FILE).write_text('{"completed": true}\n', encoding="utf-8")

        _progress(
            0.95,
            "collecting_artifacts",
            "TiPF run completed; verifying and announcing finalized artifacts",
            step=total_steps,
            total_steps=total_steps,
        )
        _announce_artifacts(run_directory, output_directory)
        _progress(
            1.0,
            "finished",
            "TiPF provider work completed",
            step=total_steps,
            total_steps=total_steps,
        )
        return 0
    except _CancellationRequested as exception:
        _log(f"TiPF cancellation requested: {exception}")
        return _EXIT_CANCELLED
    finally:
        if taichi is not None:
            try:
                taichi.sync()
            except Exception:
                pass
            try:
                taichi.reset()
            except Exception:
                pass
        restore_signals()


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
