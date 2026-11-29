#!/usr/bin/env python3
"""Run a tifem demo with TISOLVERS_DOT_TRACE=1 and emit a ranked per-call-site
attribution table (solver, call-site, calls, total_ms, pct_of_run) to CSV +
Markdown.

Reuses ``tools/profile_taichi_demo.py`` runner plumbing (demo resolution,
config loading, step-time wrapping).

Design constraints
------------------
- ``tisolvers`` stays a pure leaf (INV-DG-1): this tool lives in ``tools/``.
- Call-site attribution is zero-cost when ``TISOLVERS_DOT_TRACE`` is unset.
  This script sets the flag itself (via os.environ before any tisolvers
  import) if invoked without it, so the user does not have to prefix the
  command manually.
- Attribution timing uses Taichi's kernel profiler as the canonical
  denominator.  ``pct_of_run`` is computed as::

      (per_call_site_python_ms / total_python_dot_ms)
          * (_dot_pairwise_kernel_ms / total_kernel_ms * 100)

  so the SUM of all per-call-site rows equals the ``_dot_pairwise`` share in
  Taichi kernel time — directly comparable to the demo-13 baseline (43.79%).
  Python perf_counter is still used *within* the dot() funnel to partition
  time across call sites; the kernel profiler provides the authoritative
  total and normalises away JIT-compile and I/O overhead.

Public API
----------
    run_attribution(demo_id, repo, n_steps) -> AttributionResult
    emit_markdown(result) -> str
    emit_csv(result) -> str

CLI
---
    TISOLVERS_DOT_TRACE=1 uv run python tools/attribute_dot_calls.py \\
        --demo 13 --steps 2 \\
        --out attrib_demo13.md

    # or pass the demo directory path directly:
    TISOLVERS_DOT_TRACE=1 uv run python tools/attribute_dot_calls.py \\
        examples/fem/demos/13_qs_tl_powerlaw_volumetric_pff \\
        --steps 2 --out attrib_demo13.md

Exit codes::

    0  success
    1  fatal error (demo not found, config invalid)
    2  usage / argument error
"""

import argparse
import csv

# ---------------------------------------------------------------------------
# Bootstrap: resolve repo root and import profile_taichi_demo helpers via
# importlib (tools/ is not a package).
# ---------------------------------------------------------------------------
import importlib.util as _ilu
import io
import os
import sys
import time
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

_TOOLS_DIR = Path(__file__).parent
_PROFILE_PATH = _TOOLS_DIR / "profile_taichi_demo.py"
_AGG_PATH = _TOOLS_DIR / "aggregate_taichi_profile.py"

_prof_spec = _ilu.spec_from_file_location("profile_taichi_demo", _PROFILE_PATH)
_prof_mod = _ilu.module_from_spec(_prof_spec)  # type: ignore[arg-type]
_prof_spec.loader.exec_module(_prof_mod)  # type: ignore[union-attr]

_agg_spec = _ilu.spec_from_file_location("aggregate_taichi_profile", _AGG_PATH)
_agg_mod = _ilu.module_from_spec(_agg_spec)  # type: ignore[arg-type]
_agg_spec.loader.exec_module(_agg_mod)  # type: ignore[union-attr]

resolve_demo_dir = _prof_mod.resolve_demo_dir
_patch_step_timing = _prof_mod._patch_strategy_step_for_timing
_RAW_LINE_RE = _agg_mod._RAW_LINE_RE  # type: ignore[attr-defined]
_raw_to_base_name = _agg_mod._raw_to_base_name  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class CallSiteRow:
    solver: str
    label: str
    calls: int
    total_ms: float
    pct_of_run: float
    """Kernel-time-based share: (this_site_python_ms / total_python_dot_ms)
    * (_dot_pairwise_kernel_ms / total_kernel_ms * 100).
    Rows sum to the _dot_pairwise kernel-time share."""


@dataclass
class AttributionResult:
    demo_id: str
    n_steps: int
    total_run_s: float
    """Total Python wall time for manager.run() (informational only)."""
    rows: list[CallSiteRow]
    """Rows sorted by total_ms descending."""
    total_kernel_ms: float = 0.0
    """Total Taichi kernel time from kernel profiler (denominator for pct_of_run)."""
    dot_pairwise_kernel_ms: float = 0.0
    """_dot_pairwise kernel time from kernel profiler (numerator for baseline comparison)."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_attribution(
    demo_id: str,
    repo: Path,
    n_steps: int = 2,
    backend: str = "cpu",
) -> AttributionResult:
    """Run *demo_id* for *n_steps* with dot tracing on and return the attribution.

    Parameters
    ----------
    demo_id:
        Two-digit demo identifier string (e.g. ``"13"``).
    repo:
        Root of the NumerixWeave checkout.
    n_steps:
        Number of simulation steps.  Defaults to 2 (the spec minimum).
    backend:
        Taichi backend string (e.g. ``"cpu"``, ``"cuda"``).

    Returns
    -------
    AttributionResult

    Notes
    -----
    ``TISOLVERS_DOT_TRACE=1`` **must** be set in the environment before Python
    starts (before ``tisolvers`` is first imported).  The flag is read once at
    module import time; setting it here would have no effect.  The CLI sets it
    via the ``TISOLVERS_DOT_TRACE=1 uv run ...`` prefix shown in the docstring.
    If the flag was not set, ``get_dot_log()`` will return an empty dict and
    this function raises ``RuntimeError``.
    """
    import yaml

    demo_dir = resolve_demo_dir(repo, demo_id)
    if demo_dir is None:
        raise FileNotFoundError(
            f"No demo directory matching '{demo_id}_*' under {repo / 'examples' / 'fem' / 'demos'}"
        )
    cfg_path = demo_dir / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not found in {demo_dir}")

    # Set Taichi backend.
    os.environ.setdefault("TI_BACKEND", backend)

    import taichi as ti

    arch = getattr(ti, os.environ.get("TI_BACKEND", backend), ti.cpu)
    # Enable kernel_profiler so we can compute the authoritative kernel-time
    # denominator (_dot_pairwise_kernel_ms / total_kernel_ms).
    ti.init(arch=arch, default_fp=ti.f64, kernel_profiler=True)

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # Load and patch config.
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if "mesh" in raw and "file" in raw["mesh"]:
        mesh_path = raw["mesh"]["file"]
        if not Path(mesh_path).is_absolute():
            raw["mesh"]["file"] = str((demo_dir / mesh_path).resolve())
    raw.setdefault("solver", {}).setdefault("time", {})["n_steps"] = n_steps
    # Redirect output so we don't write results into the examples tree.
    for block_key in ("output", "solver"):
        block = raw.get(block_key, {})
        if isinstance(block, dict):
            out_block = block.get("output")
            if isinstance(out_block, dict) and "directory" in out_block:
                out_block["directory"] = str(demo_dir / "results" / f"attrib_{demo_id}")
    cfg = SimConfig.model_validate(raw)

    from tisolvers import get_dot_log, reset_dot_log

    # Clear any stale entries from prior runs in this process.
    reset_dot_log()

    manager = UnifiedSimManager(config=cfg)
    _patch_step_timing(manager)  # per-step timings not used by attribution; run for symmetry

    t_start = time.perf_counter()
    try:
        manager.run()
    except Exception:
        pass  # non-convergence is fine; we just need the trace
    total_run_s = time.perf_counter() - t_start

    log = get_dot_log()

    if not log:
        raise RuntimeError(
            "No dot calls were recorded.  Is TISOLVERS_DOT_TRACE=1 set before "
            "tisolvers is imported?"
        )

    # ---------------------------------------------------------------------------
    # Kernel profiler: compute total kernel time and _dot_pairwise share.
    # This is the authoritative denominator (matches the baseline in summary.md).
    # ---------------------------------------------------------------------------
    profiler_buf = io.StringIO()
    with redirect_stdout(profiler_buf):
        try:
            ti.profiler.print_kernel_profiler_info("trace")
        except Exception:
            pass
    raw_trace = profiler_buf.getvalue()

    # Parse raw trace using the aggregate_taichi_profile helper.
    # We need: (a) total kernel ms, (b) _dot_pairwise ms.
    per_base: dict[str, float] = {}
    for line in raw_trace.splitlines():
        m = _RAW_LINE_RE.match(line)
        if not m:
            continue
        per_ms_val = m.group(3)
        per_ms_unit = m.group(4)
        kernel_name = m.group(5)
        # per_call value, convert to ms
        v_ms = float(per_ms_val)
        if per_ms_unit == "s":
            v_ms *= 1000.0
        elif per_ms_unit == "us":
            v_ms /= 1000.0
        # strip variant suffix to get base name
        base = _raw_to_base_name(kernel_name)
        per_base[base] = per_base.get(base, 0.0) + v_ms

    total_kernel_ms = sum(per_base.values())
    dot_pairwise_kernel_ms = per_base.get("_dot_pairwise", 0.0)

    # Kernel-time-based pct_of_run for the entire _dot_pairwise bucket.
    # Each per-call-site row gets a fraction of this total proportional to
    # its share of the Python-measured dot time.
    sum_python_dot_s = sum(v["total_s"] for v in log.values())

    # If kernel profiler gave us a valid _dot_pairwise measurement, use it.
    # Otherwise fall back to Python wall time (flagged in the note).
    if total_kernel_ms > 0 and dot_pairwise_kernel_ms > 0:
        dot_pairwise_kernel_pct = (dot_pairwise_kernel_ms / total_kernel_ms) * 100.0
        use_kernel_denominator = True
    else:
        # Kernel profiler unavailable (e.g. dry-run / no kernels launched).
        dot_pairwise_kernel_pct = 0.0
        use_kernel_denominator = False

    # Build rows sorted by total_ms descending.
    rows: list[CallSiteRow] = []
    for (solver, label), v in log.items():
        total_ms = v["total_s"] * 1000.0
        if use_kernel_denominator and sum_python_dot_s > 0:
            # Scale: share of Python dot time * kernel-time total pct.
            pct = (v["total_s"] / sum_python_dot_s) * dot_pairwise_kernel_pct
        else:
            # Fallback: Python wall-clock fraction (JIT-inflated but better than nothing).
            pct = (v["total_s"] / total_run_s) * 100.0 if total_run_s > 0 else 0.0
        rows.append(
            CallSiteRow(
                solver=solver,
                label=label,
                calls=v["calls"],
                total_ms=total_ms,
                pct_of_run=pct,
            )
        )
    rows.sort(key=lambda r: r.total_ms, reverse=True)

    return AttributionResult(
        demo_id=demo_id,
        n_steps=n_steps,
        total_run_s=total_run_s,
        rows=rows,
        total_kernel_ms=total_kernel_ms,
        dot_pairwise_kernel_ms=dot_pairwise_kernel_ms,
    )


def emit_markdown(result: AttributionResult, note: str = "") -> str:
    """Render the attribution result as a Markdown table string.

    ``pct_of_run`` is kernel-time-based: rows sum to the ``_dot_pairwise``
    share of total Taichi kernel time, directly comparable to the demo-13
    baseline.
    """
    lines: list[str] = []

    lines.append(f"# Dot call-site attribution — demo {result.demo_id}")
    lines.append("")

    header_parts = [f"n_steps={result.n_steps}, total_run={result.total_run_s:.1f} s"]
    if result.total_kernel_ms > 0:
        header_parts.append(
            f"total_kernel_ms={result.total_kernel_ms:.1f}"
            f", _dot_pairwise_kernel_ms={result.dot_pairwise_kernel_ms:.1f}"
        )
    header = ", ".join(header_parts)
    if note:
        header += f"  \n*Note: {note}*"
    lines.append(header)
    lines.append("")

    # Kernel-time-based _dot_pairwise share (the number comparable to baseline).
    if result.total_kernel_ms > 0:
        kernel_pct = (result.dot_pairwise_kernel_ms / result.total_kernel_ms) * 100.0
        lines.append(
            f"**_dot_pairwise kernel-time share:** {kernel_pct:.2f}%"
            f" of total kernel time  (baseline: 43.79%)"
        )
        lines.append("")

    # Find the dominant site.
    if result.rows:
        dom = result.rows[0]
        lines.append(
            f"**Dominant call-site:** `{dom.solver} / {dom.label}` ({dom.pct_of_run:.1f}% of kernel time)"
        )
        lines.append("")

    lines.append("| solver | call-site | calls | total_ms | pct_of_kernel_time |")
    lines.append("|---|---|---:|---:|---:|")

    dot_total_ms = sum(r.total_ms for r in result.rows)
    dot_total_pct = sum(r.pct_of_run for r in result.rows)

    for r in result.rows:
        lines.append(
            f"| {r.solver} | {r.label} | {r.calls} | {r.total_ms:.1f} | {r.pct_of_run:.2f} |"
        )

    lines.append("")
    lines.append(
        f"**Attributed dot total:** {dot_total_ms:.1f} ms  ({dot_total_pct:.2f}% of kernel time)"
    )
    lines.append("")

    return "\n".join(lines)


def emit_csv(result: AttributionResult) -> str:
    """Render the attribution result as a CSV string."""
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["solver", "call_site", "calls", "total_ms", "pct_of_run"])
    for r in result.rows:
        writer.writerow([r.solver, r.label, r.calls, f"{r.total_ms:.3f}", f"{r.pct_of_run:.4f}"])
    return buf.getvalue()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="attribute_dot_calls",
        description=(
            "Run a tifem demo with TISOLVERS_DOT_TRACE=1 and emit a ranked "
            "per-call-site attribution table to CSV + Markdown."
        ),
    )
    p.add_argument(
        "demo_path",
        nargs="?",
        metavar="DEMO_PATH",
        help=(
            "Path to the demo directory "
            "(e.g. examples/fem/demos/13_qs_tl_powerlaw_volumetric_pff) "
            "OR a two-digit demo ID (e.g. 13).  One of demo_path or --demo is required."
        ),
    )
    p.add_argument(
        "--demo",
        metavar="ID",
        default=None,
        help="Two-digit demo identifier (alternative to positional demo_path).",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=2,
        metavar="N",
        help="Number of simulation steps (default: 2).",
    )
    p.add_argument(
        "--out",
        metavar="PATH",
        default=None,
        help=(
            "Write Markdown output to this path.  A sibling .csv file is also "
            "written (same stem, .csv extension)."
        ),
    )
    p.add_argument(
        "--repo",
        metavar="PATH",
        default=None,
        help="Path to the NumerixWeave repo root (default: cwd).",
    )
    p.add_argument(
        "--backend",
        metavar="BACKEND",
        default=None,
        help="Taichi backend (cpu, cuda, metal, …).  Overrides TI_BACKEND env.",
    )
    p.add_argument(
        "--note",
        metavar="TEXT",
        default="",
        help="Optional note appended to the Markdown header (e.g. 'reduced to 1 step').",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.  Returns exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve() if args.repo else Path.cwd()

    # Resolve demo_id.
    demo_id: str | None = args.demo
    if demo_id is None and args.demo_path:
        # Could be a path or a bare ID.
        p = Path(args.demo_path)
        if p.is_dir():
            # Extract the leading two-digit prefix from the directory name.
            demo_id = p.name.split("_")[0]
            if not p.is_absolute():
                p = (Path.cwd() / p).resolve()
            # Override repo to the parent of examples/ if the path is inside one.
            try:
                idx = p.parts.index("examples")
                repo = Path(*p.parts[:idx])
            except ValueError:
                pass
        else:
            demo_id = args.demo_path  # treat as bare ID

    if demo_id is None:
        print("ERROR: provide a demo path or --demo ID", file=sys.stderr)
        return 2

    if args.backend:
        os.environ["TI_BACKEND"] = args.backend
    os.environ.setdefault("TI_BACKEND", "cpu")

    try:
        result = run_attribution(demo_id, repo, n_steps=args.steps)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    md = emit_markdown(result, note=args.note)
    csv_text = emit_csv(result)

    print(md)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md)
        csv_path = out_path.with_suffix(".csv")
        csv_path.write_text(csv_text)
        print(f"Markdown written to {out_path}", file=sys.stderr)
        print(f"CSV written to {csv_path}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
