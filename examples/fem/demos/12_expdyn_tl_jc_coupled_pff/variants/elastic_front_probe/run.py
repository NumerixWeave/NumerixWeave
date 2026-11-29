"""Run the pure-elastic front-probe variant of demo 12.

This wrapper resolves mesh/output/debug paths relative to this variant folder so
it behaves the same whether launched from the repo root or from inside the
variant directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml


def _resolve_path(value: str | None, base_dir: Path) -> str | None:
    if not value:
        return value
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())


def _resolve_config_paths(raw: dict, config_path: Path) -> dict:
    base_dir = config_path.parent

    mesh = raw.get("mesh") or {}
    if "file" in mesh:
        mesh["file"] = _resolve_path(mesh["file"], base_dir)

    output = raw.get("output") or {}
    if "directory" in output:
        output["directory"] = _resolve_path(output["directory"], base_dir)

    debug = raw.get("debug") or {}
    if "step_diagnostics_csv" in debug:
        debug["step_diagnostics_csv"] = _resolve_path(debug["step_diagnostics_csv"], base_dir)

    return raw


def main(config_path: Path | None = None) -> None:
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    backend_name = os.environ.get("TI_BACKEND", "cpu").lower()
    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }.get(backend_name, ti.cpu)
    ti.init(arch=backend, default_fp=ti.f64)

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    config_path = config_path.resolve()

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw = _resolve_config_paths(raw, config_path)
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
