"""CLI: ``python -m tools.ti_diagnostics {capture,stores,offload,witness} ...`` (repo root)."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from . import __version__
from .capture import run_capture
from .offload import analyze_dump, format_report
from .stores import format_result, scan_dump
from .witnesses import WITNESSES, self_check


def _env_pair(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key, value


def _cmd_capture(args) -> int:
    if not args.cmd:
        print("capture: no command given (put it after --)", file=sys.stderr)
        return 2
    try:
        res = run_capture(
            args.cmd,
            args.dump,
            cfg_off=args.cfg_off,
            arch=args.arch,
            extra_env=dict(args.env),
            timeout=args.timeout,
            cwd=args.cwd,
        )
    except OSError as exc:
        print(f"capture: cannot run {args.cmd[0]!r}: {exc}", file=sys.stderr)
        return 127
    print("command:", " ".join(res.command))
    print(res.describe())
    return res.exit_status


def _cmd_stores(args) -> int:
    res = scan_dump(args.dump, all_stages=args.all_stages)
    print(format_result(res, all_stages=args.all_stages))
    if not res.n_blocks:
        print("no kernel blocks in the dump", file=sys.stderr)
        return 2
    return 1 if res.mismatches else 0


def _cmd_offload(args) -> int:
    reports = analyze_dump(args.dump, kernel=args.kernel)
    if not reports:
        print("no kernel with offloaded tasks in the dump", file=sys.stderr)
        return 2
    for rep in reports:
        print(format_report(rep, show_tasks=not args.no_tasks))
    if args.write_block:
        with open(args.write_block, "w") as fh:
            for rep in reports:
                b = rep.block
                fh.write(f"# kernel {rep.kernel} block #{b.index} ({b.stage})\nkernel {{\n")
                fh.writelines(b.lines)
        print(f"post-offload block(s) written to {args.write_block}")
    return 1 if any(r.misaligned for r in reports) else 0


def _cmd_witness(args) -> int:
    names = WITNESSES if args.name == "all" else (args.name,)
    out_dir = Path(args.dump_dir or tempfile.mkdtemp(prefix="ti_witness_"))
    ok = True
    for name in names:
        chk = self_check(name, out_dir / f"{name}.ir.txt", arch=args.arch, timeout=args.timeout)
        print(chk.text)
        ok &= chk.ok
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tools.ti_diagnostics",
        description="Capture Taichi print_ir dumps and scan them (#909 stores, #934 offload layout).",
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser(
        "capture",
        help="run a command with TI_PRINT_IR=1, stdout+stderr merged into a dump file",
        description="Run CMD in a subprocess with TI_PRINT_IR=1, TI_OFFLINE_CACHE=0, "
        "TI_NUM_COMPILE_THREADS=1 and TI_LOG_LEVEL=info, stdout and stderr redirected (fd level) into DUMP. A "
        "*.py CMD runs with this interpreter; a pytest CMD gets -s.",
        usage="%(prog)s [options] DUMP -- CMD [ARG ...]",
    )
    c.add_argument("dump", type=Path, help="output dump file")
    c.add_argument("--cfg-off", action="store_true", help="TI_CFG_OPTIMIZATION=0 (bounded lane)")
    c.add_argument("--arch", help="TI_ARCH for the child (x64, cuda, arm64, ...)")
    c.add_argument("--env", action="append", type=_env_pair, default=[], metavar="KEY=VALUE")
    c.add_argument("--timeout", type=float, help="kill the child after this many seconds")
    c.add_argument("--cwd", type=Path, help="working directory of the child")
    c.set_defaults(func=_cmd_capture)

    s = sub.add_parser("stores", help="shape-mismatched local/global stores (#909)")
    s.add_argument("dump", type=Path)
    s.add_argument(
        "--all-stages",
        action="store_true",
        help="every printed stage (first appearance) instead of the codegen-visible blocks",
    )
    s.set_defaults(func=_cmd_stores)

    o = sub.add_parser("offload", help="global-temporary layout, alignment and tasks (#934)")
    o.add_argument("dump", type=Path)
    o.add_argument("--kernel", help="only kernels whose instance name contains this text")
    o.add_argument("--no-tasks", action="store_true", help="omit the per-task table")
    o.add_argument("--write-block", type=Path, help="write the selected post-offload block(s)")
    o.set_defaults(func=_cmd_offload)

    w = sub.add_parser("witness", help="compile a tiny witness kernel and check the analysis")
    w.add_argument("name", choices=(*WITNESSES, "all"))
    w.add_argument("--dump-dir", type=Path, help="where to keep the dumps (default: a temp dir)")
    w.add_argument("--arch", help="TI_ARCH for the witness (default: cpu)")
    w.add_argument("--timeout", type=float, default=300.0)
    w.set_defaults(func=_cmd_witness)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if argv[:1] == ["capture"] and "--" in argv:
        cut = argv.index("--")
        argv, cmd = argv[:cut], argv[cut + 1 :]
    args = build_parser().parse_args(argv)
    args.cmd = cmd
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
