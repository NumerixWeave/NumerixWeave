"""Four-phase composite-boxel six-load-case report from a YAML deck.

Loads ``config.yaml`` (pairwise ComBoNormal HDF5s + fine labels), builds
``UnifiedSimManager``, and prints the L6 six-load homogenization report
plus CPU timings labeled by geometry class.

Usage (from the NumerixWeave worktree root):

    TI_BACKEND=cpu python examples/fft/composite_boxel_4phase/run.py --help
    TI_BACKEND=cpu python examples/fft/composite_boxel_4phase/run.py
    TI_BACKEND=cpu python examples/fft/composite_boxel_4phase/run.py --out report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config.yaml"
COMBO_NORMAL_SHA256 = "42efdb317d242e5005b0c3830e2e0c6767ef1ce64cc0af0e013b7cca81d4bd67"
GEOMETRY_CLASS = "four_phase_slabs"


def _compact_composite_nbytes(manager) -> int:
    total = 0
    for domain in manager.domains:
        data = getattr(domain, "composite_data", None)
        if data is None:
            continue
        for name in ("C_eff_p2", "c_plus", "normal_xyz", "phase_fractions"):
            field = getattr(data, name, None)
            if field is not None and hasattr(field, "to_numpy"):
                total += int(np.asarray(field.to_numpy()).nbytes)
    return total


def _named_field_shapes(root: object):
    stack: list[tuple[str, object]] = [("root", root)]
    seen: set[int] = set()
    while stack:
        name, obj = stack.pop()
        ident = id(obj)
        if ident in seen:
            continue
        seen.add(ident)
        shape = getattr(obj, "shape", None)
        if shape is not None and hasattr(obj, "to_numpy"):
            yield name, tuple(int(s) for s in shape)
        mapping = getattr(obj, "__dict__", None)
        if mapping is not None:
            for key, val in mapping.items():
                stack.append((f"{name}.{key}", val))
        if isinstance(obj, list | tuple):
            for i, val in enumerate(obj):
                stack.append((f"{name}[{i}]", val))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Four-phase composite-boxel six-load-case report from pairwise "
            "ComBoNormal HDF5s (YAML-driven)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="SimConfig YAML (default: config.yaml next to this script).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON path for the machine-readable report.",
    )
    args = parser.parse_args(argv)

    import taichi as ti

    from tifft.domains.composite_boxel_output import (
        format_six_load_case_report,
        run_six_load_cases,
    )
    from tifft.Sim_managers.config.loader import ConfigLoader
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    backend_name = os.environ.get("TI_BACKEND", "cpu").lower()
    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }[backend_name]
    ti.init(arch=backend, default_fp=ti.f64)
    ti.set_logging_level("critical")

    config_path = args.config.resolve()
    config = ConfigLoader.load(config_path)
    t0 = time.perf_counter()
    manager = UnifiedSimManager(config=config, config_dir=config_path.parent)
    preprocess_s = time.perf_counter() - t0
    if manager._bridge is None or manager.composite_bundle is None:
        raise RuntimeError("expected a composite_boxel_bundle SimDataBridge")

    report = run_six_load_cases(manager._bridge)
    compact = _compact_composite_nbytes(manager._bridge.domain_manager)
    nx, ny, nz = (int(s) for s in manager.composite_bundle.coarse_shape_xyz)
    dense = nx * ny * nz * 6 * 6 * 8
    banned = (nx, ny, nz, 6, 6)
    dense_hits = [
        name
        for name, shape in _named_field_shapes(manager._bridge.domain_manager)
        if shape == banned
    ]
    pops = report.populations
    total = max(sum(pops.values()), 1)
    fractions = {key: pops[key] / total for key in ("pure", "pair", "multiphase")}

    print(f"geometry_class: {GEOMETRY_CLASS}")
    print(f"backend: {backend_name}")
    print(f"combo_normal_torch.py sha256 pin: {COMBO_NORMAL_SHA256}")
    print(format_six_load_case_report(report))
    print("CPU performance (this host; not a CI gate):")
    print(f"  manager_init_s (assemble + Route A attach + wiring): {preprocess_s:.4f}")
    print(f"  fft_solve_s (six load cases): {report.wall_time_s:.4f}")
    print(f"  compact_composite_bytes: {compact}")
    print(f"  hypothetical_dense_full_grid_tangent_bytes: {dense}")
    print(f"  dense_full_grid_tangent_allocated: {bool(dense_hits)}")
    print(f"  voxel_fractions: {fractions}")
    print(f"  voxel_counts: {pops}")

    payload = report.as_dict()
    payload["geometry_class"] = GEOMETRY_CLASS
    payload["backend"] = backend_name
    payload["combo_normal_torch_sha256"] = COMBO_NORMAL_SHA256
    payload["performance"] = {
        "geometry_class": GEOMETRY_CLASS,
        "backend": backend_name,
        "manager_init_s": preprocess_s,
        "fft_solve_s": float(report.wall_time_s),
        "compact_composite_bytes": int(compact),
        "hypothetical_dense_full_grid_tangent_bytes": int(dense),
        "dense_full_grid_tangent_allocated": bool(dense_hits),
        "voxel_fractions": fractions,
        "voxel_counts": pops,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
