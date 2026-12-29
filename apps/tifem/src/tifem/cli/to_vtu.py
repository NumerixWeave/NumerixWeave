"""CLI entry point ``tifem-to-vtu``: convert a FastDumpManager binary output directory to VTU/PVD.

Example: ``tifem-to-vtu results/quench --steps 0 10 20 --gp-mode none --arch cuda``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tifem-to-vtu",
        description=(
            "Convert a tifem FastDump binary output directory to VTU/PVD files. "
            "Outputs are written to <dump_dir>/vtu/ by default."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument(
        "dump_dir",
        type=Path,
        help="Path to the FastDump output directory (must contain manifest.json).",
    )

    p.add_argument(
        "--out",
        dest="out_dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory to write .vtu and .pvd files into. Defaults to <dump_dir>/vtu/.",
    )

    p.add_argument(
        "--steps",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="Explicit list of step indices to convert. "
        "Defaults to all steps recorded in manifest.json.",
    )

    p.add_argument(
        "--no-deformed",
        dest="deformed",
        action="store_false",
        default=True,
        help="Keep the points where they are even when the dump has a nodal field 'U'. "
        "Only that field moves the points; tifem runs write 'displacement' instead, so their "
        "files keep the undeformed shape and carry the displacement as a field.",
    )

    p.add_argument(
        "--include",
        dest="include_fields",
        nargs="+",
        default=None,
        metavar="FIELD",
        help="Whitelist of field names to include (e.g. displacement stress von_mises green_lagrange). "
        "Derived fields 'von_mises' and 'green_lagrange' are computed during conversion. "
        "If omitted, all raw available fields are written.",
    )
    p.add_argument(
        "--exclude",
        dest="exclude_fields",
        nargs="+",
        default=None,
        metavar="FIELD",
        help="Field names to drop from the output.",
    )

    p.add_argument(
        "--no-spr",
        dest="do_spr",
        action="store_false",
        default=True,
        help="Disable SPR (Superconvergent Patch Recovery) stress smoothing. "
        "Raw GP cell averages are still written.",
    )
    p.add_argument(
        "--spr-fields",
        nargs="+",
        default=None,
        metavar="FIELD",
        help="Names of GP fields to run SPR on. Defaults to all GP fields. "
        "When 'stress' is selected and derived 'von_mises' is requested, the "
        "converter smooths 'von_mises' too.",
    )
    p.add_argument(
        "--spr-order",
        default="Linear",
        choices=["Linear", "Quadratic"],
        help="Polynomial order used in SPR fitting. 'Quadratic' falls back to the linear fit "
        "at nodes whose patch does not determine it, such as those on the surface of a HEX8 mesh.",
    )
    p.add_argument(
        "--patch-size",
        type=int,
        default=1,
        metavar="K",
        help="k-ring patch size for SPR node patches.",
    )
    p.add_argument(
        "--spr-method",
        default="ne",
        choices=["ne", "qr"],
        help="SPR linear-system solver: 'ne' = normal equations, 'qr' = QR.",
    )

    p.add_argument(
        "--gp-mode",
        default="gp_points",
        choices=["gp_points", "none"],
        help="Whether to also write per-step Gauss-point cloud VTU files.",
    )

    p.add_argument(
        "--arch",
        default="cpu",
        choices=["cpu", "cuda", "vulkan", "metal", "opengl"],
        help="Taichi compute architecture.",
    )
    p.add_argument(
        "--fp64",
        dest="fp64",
        action="store_true",
        default=True,
        help="Use 64-bit floats (default). Taichi default_fp=ti.f64.",
    )
    p.add_argument(
        "--fp32",
        dest="fp64",
        action="store_false",
        help="Use 32-bit floats instead of 64-bit.",
    )

    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    dump_dir: Path = args.dump_dir.resolve()

    if not dump_dir.exists():
        print(f"[error] dump directory not found: {dump_dir}", file=sys.stderr)
        return 1

    manifest = dump_dir / "manifest.json"
    if not manifest.exists():
        print(
            f"[error] no manifest.json in {dump_dir}. Is this a valid tifem FastDump directory?",
            file=sys.stderr,
        )
        return 1

    # Late imports keep --help fast and taichi-free.
    import taichi as ti

    from tiprpo.post import VTUAssembler

    fp = ti.f64 if args.fp64 else ti.f32
    arch_map = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "vulkan": ti.vulkan,
        "metal": ti.metal,
        "opengl": ti.opengl,
    }
    ti.init(arch=arch_map[args.arch], default_fp=fp)

    print(f"[tifem-to-vtu] dump  : {dump_dir}")
    out_dir = args.out_dir.resolve() if args.out_dir else dump_dir / "vtu"
    print(f"[tifem-to-vtu] output: {out_dir}")

    assembler = VTUAssembler(
        dump_dir=dump_dir,
        out_dir=out_dir,
        SPR_order=args.spr_order,
        Patch_Size=args.patch_size,
        SPR_Method=args.spr_method,
    )

    result = assembler.assemble(
        deformed=args.deformed,
        gp_mode=args.gp_mode,
        include_fields=args.include_fields,
        exclude_fields=args.exclude_fields,
        steps=args.steps,
        do_SPR=args.do_spr,
        spr_fields=args.spr_fields,
    )

    print(f"[tifem-to-vtu] done  : {result}")
    print(f"[tifem-to-vtu] open  : {result / 'series.pvd'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
