from __future__ import annotations

import argparse
import os
from pathlib import Path

from .models import RunOptions, TraceMode
from .pipeline import FlowTracePipeline


def default_jarvis_command_file(decy: bool = False) -> Path:
    """Where scripts/install_jarvis.sh saves the JARVIS command template.

    Mirrors the installer's DEST default: ``$XDG_DATA_HOME/nw_flowtrace/jarvis``
    (falling back to ``~/.local/share``). Used to auto-discover
    ``--jarvis-command`` so users don't paste the long absolute paths. With
    ``decy=True`` returns the dependency-tracing variant the installer also
    writes (``--decy`` in the template).
    """
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    name = "jarvis_command_decy.txt" if decy else "jarvis_command.txt"
    return Path(base) / "nw_flowtrace" / "jarvis" / name


def parse_args() -> RunOptions:
    p = argparse.ArgumentParser(description="Generate a static/runtime NumerixWeave flow trace.")
    p.add_argument("--repo", type=Path, required=True, help="Path to NumerixWeave repository root")
    p.add_argument("--config", type=Path, required=True, help="Path to TiFEM YAML config")
    p.add_argument(
        "--entry",
        type=Path,
        default=None,
        help="Optional entrypoint file, recorded as metadata only",
    )
    p.add_argument("--mode", choices=[m.value for m in TraceMode], default="hybrid")
    p.add_argument("--static-backend", choices=["ast", "external-json", "jarvis"], default="ast")
    p.add_argument(
        "--external-graph",
        type=Path,
        default=None,
        help="Precomputed JARVIS/PyCG/CodeQL graph JSON",
    )
    p.add_argument(
        "--jarvis-command",
        type=str,
        default=None,
        help="JARVIS command template. Placeholders: {repo}, {config}, {entry}, {entry_symbol}, {output}, {workdir}. If omitted with --static-backend jarvis, auto-discovered from the file install_jarvis.sh writes.",
    )
    p.add_argument(
        "--jarvis-output",
        type=Path,
        default=None,
        help="Raw JARVIS graph path to write/read. Defaults to <workdir>/jarvis_callgraph.json",
    )
    p.add_argument(
        "--jarvis-entry-symbol",
        type=str,
        default=None,
        help="Entry symbol passed to {entry_symbol}; defaults to module.main derived from --entry",
    )
    p.add_argument(
        "--jarvis-package-root",
        type=Path,
        default=None,
        help="Directory passed to {package_root} (PyCG --package): the import root of the package to analyze, e.g. <repo>/apps/tifem/src. Auto-detected from --entry imports when omitted.",
    )
    p.add_argument(
        "--jarvis-workdir",
        type=Path,
        default=None,
        help="Directory for JARVIS raw output and stdout/stderr logs",
    )
    p.add_argument(
        "--jarvis-timeout", type=int, default=600, help="JARVIS command timeout in seconds"
    )
    p.add_argument(
        "--jarvis-no-run",
        action="store_true",
        help="Do not execute JARVIS; load --jarvis-output instead",
    )
    p.add_argument(
        "--jarvis-decy",
        action="store_true",
        help="Auto-discover the --decy (dependency-tracing) command template instead of the standard one. Ignored if --jarvis-command is given.",
    )
    p.add_argument(
        "--jarvis-no-ast-enrich",
        action="store_true",
        help="Do not enrich JARVIS nodes with AST file/line metadata",
    )
    p.add_argument("--assume-spall-only", action="store_true")
    p.add_argument(
        "--backend",
        choices=["cpu", "cuda", "metal", "vulkan"],
        default="cpu",
        help="Taichi backend for inspect/hybrid mode",
    )
    p.add_argument(
        "--no-initialize",
        action="store_true",
        help="Construct manager but do not call strategy.initialize()",
    )
    p.add_argument("--no-html", action="store_true")
    p.add_argument("--no-json", action="store_true")
    p.add_argument(
        "--no-source-extractors",
        action="store_true",
        help="Disable AST extraction of source factory maps such as _STRATEGY_MAP",
    )
    p.add_argument("--output-html", type=Path, default=Path("flow_trace.html"))
    p.add_argument("--output-json", type=Path, default=Path("flow_trace.json"))
    p.add_argument(
        "--trace-prefix",
        action="append",
        default=None,
        help="Package prefix to keep in runtime profiler; repeatable",
    )
    p.add_argument(
        "--extra-sys-path",
        action="append",
        type=Path,
        default=[],
        help="Additional import path for runtime inspector; repeatable",
    )
    ns = p.parse_args()

    # Auto-discover the JARVIS command template when the user selected the
    # jarvis backend, will actually run JARVIS, and didn't pass --jarvis-command.
    # install_jarvis.sh saves it to a deterministic path, so reading it here
    # removes the need to paste long absolute paths on the command line.
    jarvis_command = ns.jarvis_command
    if ns.static_backend == "jarvis" and jarvis_command is None and not ns.jarvis_no_run:
        cmd_file = default_jarvis_command_file(decy=ns.jarvis_decy)
        if cmd_file.is_file():
            jarvis_command = cmd_file.read_text().strip()
            print(f"[nw-flowtrace] Using JARVIS command from {cmd_file}")
        else:
            p.error(
                "--static-backend jarvis needs --jarvis-command, and none was "
                f"found at {cmd_file}. Run scripts/install_jarvis.sh first, or "
                "pass --jarvis-command explicitly."
            )

    return RunOptions(
        repo=ns.repo,
        config=ns.config,
        entry=ns.entry,
        mode=TraceMode(ns.mode),
        static_backend=ns.static_backend,
        external_graph=ns.external_graph,
        jarvis_command=jarvis_command,
        jarvis_output=ns.jarvis_output,
        jarvis_entry_symbol=ns.jarvis_entry_symbol,
        jarvis_package_root=ns.jarvis_package_root,
        jarvis_workdir=ns.jarvis_workdir,
        jarvis_timeout=ns.jarvis_timeout,
        jarvis_run=not ns.jarvis_no_run,
        jarvis_enrich_ast=not ns.jarvis_no_ast_enrich,
        assume_spall_only=ns.assume_spall_only,
        backend=ns.backend,
        run_initialize=not ns.no_initialize,
        html=not ns.no_html,
        json=not ns.no_json,
        output_html=None if ns.no_html else ns.output_html,
        output_json=None if ns.no_json else ns.output_json,
        trace_prefixes=tuple(ns.trace_prefix or ["tifem", "ticonstit", "tiprpo", "tisolvers"]),
        extra_sys_paths=tuple(ns.extra_sys_path),
        source_extractors=not ns.no_source_extractors,
    )


def main() -> None:
    opts = parse_args()
    flow = FlowTracePipeline(opts).run()
    print(f"Generated flow trace with {len(flow.nodes)} nodes and {len(flow.edges)} edges")
    if opts.output_html and opts.html:
        print(f"HTML: {opts.output_html}")
    if opts.output_json and opts.json:
        print(f"JSON: {opts.output_json}")


if __name__ == "__main__":
    main()
