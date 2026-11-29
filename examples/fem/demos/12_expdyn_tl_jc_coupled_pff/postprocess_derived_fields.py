"""Generate derived VTU outputs for demo 12 with and without SPR.

This helper reads the demo ``config.yaml`` to locate the FastDump output
folder, then runs the VTU converter twice:

- ``vtu_derived_spr``: derived ``von_mises`` and ``green_lagrange`` with SPR
- ``vtu_derived_no_spr``: the same derived fields without SPR

Usage:
    uv run python postprocess_derived_fields.py
    uv run python postprocess_derived_fields.py --dump-dir /path/to/dump
    TI_BACKEND=cuda uv run python postprocess_derived_fields.py --only spr
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

DERIVED_FIELDS = ["von_mises", "green_lagrange"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate derived VTU outputs for demo 12 with and without SPR "
            "from an existing FastDump result directory."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.yaml"),
        help="Path to the demo config file.",
    )
    parser.add_argument(
        "--dump-dir",
        type=Path,
        default=None,
        help="Override the FastDump directory. Defaults to output.directory from config.yaml.",
    )
    parser.add_argument(
        "--only",
        choices=["spr", "no-spr", "both"],
        default="both",
        help="Which conversion variant to generate.",
    )
    parser.add_argument(
        "--gp-mode",
        choices=["gp_points", "none"],
        default="none",
        help="Whether to also emit Gauss-point cloud VTUs.",
    )
    return parser


def _load_config(config_path: Path) -> dict:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def _resolve_dump_dir(config_path: Path, override: Path | None) -> Path:
    if override is not None:
        return override.resolve()

    raw = _load_config(config_path)
    configured = Path(raw["output"]["directory"])
    if configured.is_absolute():
        return configured

    candidates = [
        (config_path.parent / configured).resolve(),
        (Path.cwd() / configured).resolve(),
    ]
    for candidate in candidates:
        if (candidate / "manifest.json").exists():
            return candidate
    return candidates[0]


def _load_raw_field_names(dump_dir: Path) -> list[str]:
    manifest_path = dump_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    steps: list[int] = manifest.get("steps", [])
    if not steps:
        raise RuntimeError(f"No steps recorded in {manifest_path}")
    first_step = int(steps[0])
    meta_path = dump_dir / f"step_{first_step:06d}" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return list(meta.get("fields", {}).keys())


def _init_taichi_from_env() -> None:
    import taichi as ti

    backend_name = os.environ.get("TI_BACKEND", "cpu").lower()
    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
        "opengl": ti.opengl,
    }.get(backend_name, ti.cpu)
    ti.init(arch=backend, default_fp=ti.f64)


def _convert_variant(
    dump_dir: Path,
    out_dir: Path,
    include_fields: list[str],
    *,
    do_spr: bool,
    gp_mode: str,
) -> Path:
    from tiprpo.post import VTUAssembler

    assembler = VTUAssembler(dump_dir=dump_dir, out_dir=out_dir)
    return assembler.assemble(
        include_fields=include_fields,
        do_SPR=do_spr,
        gp_mode=gp_mode,
    )


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    config_path = args.config.resolve()
    dump_dir = _resolve_dump_dir(config_path, args.dump_dir)
    manifest_path = dump_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"FastDump manifest not found at {manifest_path}. Run the demo first or pass --dump-dir."
        )

    raw_fields = _load_raw_field_names(dump_dir)
    include_fields = raw_fields + [field for field in DERIVED_FIELDS if field not in raw_fields]

    _init_taichi_from_env()

    if args.only in {"spr", "both"}:
        out_dir = dump_dir / "vtu_derived_spr"
        result = _convert_variant(
            dump_dir,
            out_dir,
            include_fields,
            do_spr=True,
            gp_mode=args.gp_mode,
        )
        print(f"[demo12] with SPR   -> {result / 'series.pvd'}")

    if args.only in {"no-spr", "both"}:
        out_dir = dump_dir / "vtu_derived_no_spr"
        result = _convert_variant(
            dump_dir,
            out_dir,
            include_fields,
            do_spr=False,
            gp_mode=args.gp_mode,
        )
        print(f"[demo12] without SPR -> {result / 'series.pvd'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
