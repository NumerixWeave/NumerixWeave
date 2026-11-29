#!/usr/bin/env python3
"""Run one tifem demo under Taichi's kernel profiler and dump the trace.

Promoted from ``/tmp/profile_coarse_demo.py`` (ad-hoc) to
``tools/profile_taichi_demo.py`` (permanent, importable, argparse CLI).

The script:
  1. Resolves the demo directory (``examples/fem/demos/<ID>_*/``).
  2. Calls ``ti.init(kernel_profiler=True)``.
  3. Loads the demo's ``config.yaml``, overrides ``n_steps`` with ``--steps``.
  4. Wraps ``strategy._step()`` to measure per-step wall time.
  5. Runs ``UnifiedSimManager.run()``.
  6. Prints the profiler output in two clearly-delimited sections:
     - ``=== RAW TRACE ===`` — one row per kernel invocation (from
       ``ti.profiler.print_kernel_profiler_info("trace")``), which captures
       per-variant argument signatures needed by ``--variant-detail``.
     - ``=== SUMMARY ===`` — the aggregated-by-logical-kernel table used by
       the normal aggregation path of ``tools/aggregate_taichi_profile.py``.
  7. Writes all printed output to ``--out`` (if specified) as a ``.stdout``
     trace file suitable for ``tools/aggregate_taichi_profile.py``.

Public functions (importable by tests)::

    resolve_demo_dir(repo_root, demo_id) -> Path
    fmt_dt(t: float) -> str

Usage::

    uv run python tools/profile_taichi_demo.py --demo 13 --steps 2 --out trace.stdout
    uv run python tools/profile_taichi_demo.py --help

Exit codes::

    0  demo ran (even if solver did not converge — non-convergence is expected
       in some profiling runs)
    1  fatal error (demo not found, config invalid, unexpected exception)
    2  usage / argument error
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

# ---------------------------------------------------------------------------
# Import aggregation helpers from tools/aggregate_taichi_profile.py.
# tools/ is not a package, so we load the module via importlib.
# ---------------------------------------------------------------------------
_TOOLS_DIR = Path(__file__).parent
_AGG_PATH = _TOOLS_DIR / "aggregate_taichi_profile.py"

_agg_spec = importlib.util.spec_from_file_location("aggregate_taichi_profile", _AGG_PATH)
_agg_mod = importlib.util.module_from_spec(_agg_spec)
_agg_spec.loader.exec_module(_agg_mod)

_aggregate_from_raw = _agg_mod._aggregate_profiler  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Formatting helpers (public — importable by tests)
# ---------------------------------------------------------------------------


def fmt_dt(t: float) -> str:
    """Format a duration in seconds as a human-readable string."""
    if t < 0.001:
        return f"{t * 1e6:>9.1f} us"
    if t < 1:
        return f"{t * 1000:>9.1f} ms"
    return f"{t:>10.3f} s "


def resolve_demo_dir(repo_root: Path, demo_id: str) -> Path | None:
    """Resolve the demo directory for a given demo ID.

    Parameters
    ----------
    repo_root:
        Root of the NumerixWeave workspace (the directory containing
        ``examples/``).
    demo_id:
        Two-digit string demo identifier, e.g. ``"13"``.

    Returns
    -------
    Path or None
        The resolved demo directory, or ``None`` if not found.
    """
    dirs = sorted((repo_root / "examples" / "fem" / "demos").glob(f"{demo_id}_*/"))
    return dirs[0] if dirs else None


# ---------------------------------------------------------------------------
# Step-timing helper
# ---------------------------------------------------------------------------


def _patch_strategy_step_for_timing(manager) -> list[float]:
    """Wrap ``strategy._step()`` to record per-call wall time."""
    timings: list[float] = []
    strat = getattr(manager, "strategy", None)
    if strat is None or not hasattr(strat, "_step"):
        return timings
    orig = strat._step

    def wrapped(*args, **kwargs):
        t0 = time.perf_counter()
        out = orig(*args, **kwargs)
        timings.append(time.perf_counter() - t0)
        return out

    strat._step = wrapped
    return timings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="profile_taichi_demo",
        description=(
            "Run one tifem demo under Taichi's kernel profiler and dump the "
            "trace to a .stdout file for later aggregation."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--demo",
        required=True,
        metavar="ID",
        help=(
            "Two-digit demo identifier (e.g. '13').  The script resolves "
            "``examples/fem/demos/<ID>_*/`` under the repo root."
        ),
    )
    p.add_argument(
        "--steps",
        type=int,
        default=2,
        metavar="N",
        help="Number of simulation steps to run (default: 2).",
    )
    p.add_argument(
        "--out",
        metavar="PATH",
        default=None,
        help=(
            "Write the full output (including profiler tables) to this file "
            "in addition to printing to stdout.  The file is suitable as "
            "input to aggregate_taichi_profile.py."
        ),
    )
    p.add_argument(
        "--repo",
        metavar="PATH",
        default=None,
        help="Path to the NumerixWeave repo root (default: current directory).",
    )
    p.add_argument(
        "--backend",
        metavar="BACKEND",
        default=None,
        help=(
            "Taichi backend (cpu, cuda, metal, …).  Overrides the TI_BACKEND "
            "environment variable if set (default: cpu if TI_BACKEND unset)."
        ),
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.  Returns exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    demo_id = args.demo
    n_steps = args.steps
    repo = Path(args.repo).resolve() if args.repo else Path.cwd()

    # Resolve demo directory.
    demo_dir = resolve_demo_dir(repo, demo_id)
    if demo_dir is None:
        print(
            f"ERROR: no demo directory matching '{demo_id}_*' under {repo / 'examples' / 'fem' / 'demos'}",
            file=sys.stderr,
        )
        return 1
    cfg_path = demo_dir / "config.yaml"
    if not cfg_path.exists():
        print(f"ERROR: no config.yaml in {demo_dir}", file=sys.stderr)
        return 1

    # Set Taichi backend.
    if args.backend:
        os.environ["TI_BACKEND"] = args.backend
    else:
        os.environ.setdefault("TI_BACKEND", "cpu")

    # Tee everything to --out via a file handle opened up-front. Buffering the
    # whole trace in memory (the original /tmp prototype's pattern) blew RAM
    # on demos with > ~100 k kernel invocations — Taichi's "trace" mode emits
    # one line per invocation, so demo 10 alone produces > 800 k lines and
    # ~60 MB; demo 18 reaches > 1.5 M lines. Direct streaming caps memory.
    out_fh = None
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        # Lint exemption: the file handle must outlive the surrounding
        # try/except so emit() can write to it across the demo run; the
        # explicit close() calls in the FATAL branch and the normal-exit
        # branch below are the manual context-manager equivalent.
        out_fh = Path(args.out).open("w", buffering=1)  # noqa: SIM115 (the handle must outlive this block; see the comment above)

    def emit(msg: str = "", **print_kwargs) -> None:
        print(msg, **print_kwargs)
        if out_fh is not None:
            out_fh.write(msg)
            if not msg.endswith("\n"):
                out_fh.write("\n")

    emit(f"\n{'=' * 70}")
    emit(f"[demo {demo_id}] PROFILE coarse mesh, n_steps={n_steps}")
    emit(f"{'=' * 70}", flush=True)

    timings: list[tuple[str, float]] = []
    t_start = time.perf_counter()

    try:
        import yaml

        t0 = time.perf_counter()
        import taichi as ti

        timings.append(("import taichi", time.perf_counter() - t0))

        t0 = time.perf_counter()
        backend_str = os.environ.get("TI_BACKEND", "cpu")
        arch = getattr(ti, backend_str, ti.cpu)
        ti.init(arch=arch, default_fp=ti.f64, kernel_profiler=True)
        timings.append(("ti.init kernel_profiler=True", time.perf_counter() - t0))

        t0 = time.perf_counter()
        from tifem.Sim_managers.config.schema import SimConfig
        from tifem.Sim_managers.unified_manager import UnifiedSimManager

        timings.append(("import tifem", time.perf_counter() - t0))

        t0 = time.perf_counter()
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if "mesh" in raw and "file" in raw["mesh"]:
            mesh_path = raw["mesh"]["file"]
            if not Path(mesh_path).is_absolute():
                raw["mesh"]["file"] = str((demo_dir / mesh_path).resolve())
        raw.setdefault("solver", {}).setdefault("time", {})["n_steps"] = n_steps
        for block_key in ("output", "solver"):
            block = raw.get(block_key, {})
            if isinstance(block, dict):
                out_block = block.get("output")
                if isinstance(out_block, dict) and "directory" in out_block:
                    out_block["directory"] = str(demo_dir / "results" / f"profile_coarse_{demo_id}")
        cfg = SimConfig.model_validate(raw)
        timings.append(("config load + validate", time.perf_counter() - t0))

        t0 = time.perf_counter()
        manager = UnifiedSimManager(config=cfg)
        timings.append(("UnifiedSimManager build", time.perf_counter() - t0))

        mesh = manager.components.mesh
        emit(f"[demo {demo_id}] mesh: NELM={mesh.NELM}, Nnodes={mesh.Nnodes}", flush=True)

        step_times = _patch_strategy_step_for_timing(manager)

        t0 = time.perf_counter()
        try:
            manager.run()
            run_ok, run_err = True, None
        except Exception as exc:
            run_ok, run_err = False, f"{type(exc).__name__}: {str(exc)[:300]}"
        timings.append((f"manager.run() ({n_steps} steps total)", time.perf_counter() - t0))
        timings.append(("TOTAL", time.perf_counter() - t_start))

        emit(f"\n[demo {demo_id}] wall-time breakdown:")
        for name, dt in timings:
            emit(f"  {name:<46} {fmt_dt(dt)}")

        if step_times:
            emit(f"\n[demo {demo_id}] per-step wall time:")
            for i, t in enumerate(step_times):
                tag = "  (first — includes compile)" if i == 0 else ""
                emit(f"  step {i}: {fmt_dt(t)}{tag}")

        emit(f"\n[demo {demo_id}] aggregated kernel profile:")

        # Emit the RAW TRACE section directly — capture into a temp buffer
        # ONLY long enough to feed `_aggregate_from_raw` (which needs the
        # full text), then emit line-by-line through the streaming `emit()`
        # so the giant trace does not duplicate-live in two large strings.
        buf = io.StringIO()
        with redirect_stdout(buf):
            try:
                ti.profiler.print_kernel_profiler_info("trace")
            except Exception as exc:
                print(f"(profiler dump failed: {exc})")
        raw_trace = buf.getvalue()

        emit("=== RAW TRACE ===")
        # Stream line-by-line — emit() writes through to disk and stdout
        # without re-buffering the entire trace string.
        for line in raw_trace.splitlines():
            emit(line)
        emit("=== SUMMARY ===")

        # Aggregate from the now-on-disk RAW TRACE string. Discard `buf` and
        # `raw_trace` after this point so the GC reclaims the memory before
        # any further allocation.
        summary_text = _aggregate_from_raw(raw_trace, top_n=15)
        del raw_trace, buf
        emit(summary_text)

        if run_ok:
            emit(f"\n[demo {demo_id}] STATUS: PASS")
        else:
            emit(f"\n[demo {demo_id}] STATUS: FAIL — {run_err}")

    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        if out_fh is not None:
            out_fh.close()
        return 1

    if out_fh is not None:
        out_fh.close()
        print(f"Trace written to {args.out}", file=sys.stderr)

    # Non-convergence of the underlying solver is NOT a failure of the
    # profiler harness — the trace was still captured and is the artifact
    # this tool exists to produce. Exit 0 unconditionally; users grep the
    # trace if they need to know whether the solver converged.
    return 0


if __name__ == "__main__":
    sys.exit(main())
