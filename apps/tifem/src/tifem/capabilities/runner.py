"""TiFEM child entry point for a neutral process supervisor.

Emits only non-terminal events; lifecycle, cancellation and artifacts belong to
:class:`nw_capabilities.process_supervisor.ProcessSupervisor`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

from nw_capabilities.rank_launcher import add_launch_arguments, parse_launch, run_decomposed

from .runs import DEFAULT_TAICHI_PRECISION, RANK_MANIFESTS, SUPPORTED_BACKENDS

_RANK_ARTIFACTS = (
    ("results", "results/*"),
    ("results", RANK_MANIFESTS),
    ("diagnostics", "diagnostics/*"),
    ("results", "results/rank*/*"),
)
_EVENT_PREFIX = "NW_RUN_EVENT "
_ARTIFACT_ROOTS = (
    ("element-dumps", Path("results/element_dumps")),
    ("results", Path("results")),
    ("checkpoints", Path("checkpoints")),
    ("diagnostics", Path("diagnostics")),
)


def _emit(kind: str, **payload: Any) -> None:
    print(
        _EVENT_PREFIX + json.dumps({"kind": kind, **payload}, separators=(",", ":")),
        flush=True,
    )


def _progress(fraction: float, stage: str, message: str) -> None:
    _emit(
        "progress",
        progress={"fraction": fraction, "stage": stage, "message": message},
    )


def _legacy_main(argv: list[str]) -> int:
    from tifem.capabilities.support.runner_subprocess import main

    return main(argv)


def _media_type(path: Path) -> str:
    return {
        ".csv": "text/csv",
        ".json": "application/json",
        ".log": "text/plain",
        ".npz": "application/x-npz",
        ".vtu": "application/vnd.vtk.vtu+xml",
    }.get(path.suffix.lower(), "application/octet-stream")


def _announce_artifacts(run_directory: Path) -> None:
    seen: set[Path] = set()
    for name, root in _ARTIFACT_ROOTS:
        absolute_root = run_directory / root
        if not absolute_root.is_dir():
            continue
        for path in sorted(item for item in absolute_root.rglob("*") if item.is_file()):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            _emit(
                "artifact",
                artifact={
                    "name": name,
                    "path": path.relative_to(run_directory).as_posix(),
                    "media_type": _media_type(path),
                },
            )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one provider-staged TiFEM configuration")
    parser.add_argument("config", type=Path)
    parser.add_argument("--backend", required=True, choices=sorted(SUPPORTED_BACKENDS))
    parser.add_argument("--default-fp", default=DEFAULT_TAICHI_PRECISION, choices=("f64",))
    add_launch_arguments(parser)
    return parser


def _run_ranks(args: argparse.Namespace) -> int:
    staged = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    return run_decomposed(
        args,
        app_id="tifem",
        module="tifem.parallel",
        transport=staged["parallel"].get("transport", "auto"),
        artifacts=_RANK_ARTIFACTS,
        media_type=_media_type,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_launch(_parser(), argv)
    if args.processes > 1:
        return _run_ranks(args)
    os.environ["TI_BACKEND"] = args.backend
    config = args.config.resolve()
    run_directory = Path.cwd().resolve()

    _progress(0.0, "initializing", f"Initializing TiFEM on {args.backend} ({args.default_fp})")
    options = ["--require-backend"] if args.require_backend else []
    result = _legacy_main([str(config), *options])
    if result != 0:
        _emit(
            "diagnostic",
            diagnostic={
                "code": "tifem.run.manager_failed",
                "severity": "error",
                "message": f"TiFEM manager exited with code {result}.",
                "source": "provider",
                "details": {"exit_code": result, "backend": args.backend},
            },
        )
        return result

    _progress(0.95, "collecting_artifacts", "TiFEM solve completed; announcing artifacts")
    _announce_artifacts(run_directory)
    _progress(1.0, "finished", "TiFEM provider work completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
