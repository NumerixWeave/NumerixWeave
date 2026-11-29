#!/usr/bin/env python3
"""Aggregate one or more Taichi kernel-profiler trace dumps.

Each trace file is the stdout produced by ``tools/profile_taichi_demo.py``
(or the earlier ``/tmp/profile_coarse_demo.py``).  The script parses the
aggregated-by-logical-kernel table that the profiler runner embeds in its
output, then emits:

  - a CSV (``--csv PATH``) with columns:
    kernel, variants, calls, total_ms, per_call_us, pct_of_run
  - a Markdown summary table (``--md PATH``) of the same rows sorted by
    total_ms descending.

The public module-level functions are importable by other tools and tests::

    from tools.aggregate_taichi_profile import parse_trace, aggregate, variant_signatures

Usage::

    uv run python tools/aggregate_taichi_profile.py trace1.stdout [trace2.stdout ...]
    uv run python tools/aggregate_taichi_profile.py trace.stdout --variant-detail _dot_pairwise
    uv run python tools/aggregate_taichi_profile.py trace.stdout --csv out.csv --md out.md

Exit codes::

    0  success
    1  one or more input files could not be parsed (still processes others)
    2  usage / argument error
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import NamedTuple

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


class KernelRow(NamedTuple):
    """One logical-kernel summary row parsed from an aggregated table."""

    kernel: str
    variants: int
    calls: int
    total_ms: float
    per_call_us: float
    pct_of_run: float


class VariantSig(NamedTuple):
    """Per-variant entry for ``--variant-detail`` output."""

    kernel: str
    variant_tag: str  # e.g. "_c0_1" or empty string if only one variant
    variants: int
    calls: int
    total_ms: float


# ---------------------------------------------------------------------------
# Regex patterns matching the aggregated table format produced by
# profile_taichi_demo.py / /tmp/profile_coarse_demo.py
# ---------------------------------------------------------------------------

# Matches the aggregated-by-base-name rows:
#   _dot_pairwise                                                        11   425740    222031.87
# or the recompile-variant rows (same format, both tables have same columns).
_AGG_ROW_RE = re.compile(r"^([A-Za-z0-9_]+)\s+(\d+)\s+(\d+)\s+([0-9.]+)\s*$")

# Section header sentinels from aggregate_profiler()
_SEC_HEADER_AGG = "--- Aggregated by logical kernel (base name) ---"
_SEC_HEADER_REC = "--- Kernels with the MOST recompile variants"

# Sentinels for the RAW TRACE section added by the extended runner.
_SEC_RAW_TRACE_START = "=== RAW TRACE ==="
_SEC_SUMMARY_START = "=== SUMMARY ==="

# Footer line: "Profiler total accounted time: ..."
_TOTAL_LINE_RE = re.compile(r"Profiler total accounted time:\s*([0-9.]+)\s*ms")

# Raw-trace line from ti.profiler.print_kernel_profiler_info("trace"):
#   [  total_ms | per_call_ms ]  kernel_name_c0_0_kernel_0_range_for
# Taichi formats the time columns with different units (ms / s / us); the
# unit capture groups (2, 4) are normalized to ms by ``_to_ms()`` below
# so consumers can sum mixed-unit lines without scale errors.
_RAW_LINE_RE = re.compile(
    r"^\s*\[\s*([0-9.]+)\s*(ms|s|us)\s*\|\s*([0-9.]+)\s*(ms|s|us)\s*\]\s+(\S+)\s*$"
)


def _to_ms(value_str: str, unit: str) -> float:
    """Normalize a (value, unit) pair to milliseconds.

    Taichi's raw-trace formatter picks the unit per-row based on magnitude
    (``us`` for sub-millisecond, ``ms`` for milliseconds, ``s`` for
    seconds). Normalize before summing; see
    lesson L013.
    """
    v = float(value_str)
    if unit == "s":
        return v * 1000.0
    if unit == "us":
        return v / 1000.0
    return v  # already ms


# ---------------------------------------------------------------------------
# Raw-trace aggregation (used by profile_taichi_demo.py to build the SUMMARY
# section from the raw per-invocation profiler output).
# ---------------------------------------------------------------------------


def _raw_to_base_name(full: str) -> str:
    """Strip Taichi's ``_kernel_K_(range_for|serial)`` and ``_cN_M`` suffixes."""
    s = re.sub(r"_kernel_\d+_[a-z_]+$", "", full)
    s = re.sub(r"_c\d+_\d+$", "", s)
    return s


def _raw_to_variant_tag(full: str) -> str:
    """Return the ``_cN_M`` tag from a raw-trace kernel name, or '' if none."""
    m = re.search(r"(_c\d+_\d+)", full)
    return m.group(1) if m else ""


def _aggregate_profiler(text: str, top_n: int = 25) -> str:
    """Build aggregated kernel table string from raw profiler trace text.

    Parses the per-invocation lines produced by
    ``ti.profiler.print_kernel_profiler_info("trace")`` and emits the
    aggregated-by-logical-kernel table that ``parse_trace`` can read.

    Parameters
    ----------
    text:
        Raw output of ``ti.profiler.print_kernel_profiler_info("trace")``.
    top_n:
        Maximum number of kernels to include in the aggregated section.

    Returns
    -------
    str
        Multi-line string containing the aggregated table, suitable for
        embedding inside a ``=== SUMMARY ===`` section.
    """
    rows: list[tuple[str, float]] = []
    for line in text.splitlines():
        m = _RAW_LINE_RE.match(line)
        if not m:
            continue
        # Group 3/4 = per-call (value, unit); group 5 = kernel name. The
        # unit capture (group 4) is REQUIRED for correct accumulation when
        # the trace mixes units across rows — see ``_to_ms``.
        per_ms = _to_ms(m.group(3), m.group(4))
        name = m.group(5)
        rows.append((name, per_ms))

    if not rows:
        return "(no profiler lines parsed)"

    per_base: dict[str, dict] = {}
    for name, per_ms in rows:
        base = _raw_to_base_name(name)
        d = per_base.setdefault(base, {"total_ms": 0.0, "count": 0, "variants": set()})
        d["total_ms"] = float(d["total_ms"]) + per_ms
        d["count"] = int(d["count"]) + 1
        variants = d["variants"]
        if isinstance(variants, set):
            variants.add(_raw_to_variant_tag(name))

    out: list[str] = []
    out.append("\n--- Aggregated by logical kernel (base name) ---")
    out.append(f"{'base kernel':<60} {'#variants':>10} {'#calls':>8} {'total ms':>12}")
    out.append("-" * 95)
    by_total = sorted(per_base.items(), key=lambda kv: -float(kv[1]["total_ms"]))
    for base, d in by_total[:top_n]:
        n_variants = len(d["variants"]) if isinstance(d["variants"], set) else 0
        out.append(
            f"{base[:60]:<60} {n_variants:>10} {int(d['count']):>8} {float(d['total_ms']):>12.2f}"
        )
    out.append(f"... ({len(per_base) - top_n} more)" if len(per_base) > top_n else "")

    out.append(
        "\n--- Kernels with the MOST recompile variants (potential type-signature thrash) ---"
    )
    most_variants = sorted(
        per_base.items(),
        key=lambda kv: -len(kv[1]["variants"]) if isinstance(kv[1]["variants"], set) else 0,
    )
    out.append(f"{'base kernel':<60} {'#variants':>10} {'#calls':>8} {'total ms':>12}")
    out.append("-" * 95)
    for base, d in most_variants[:15]:
        n_variants = len(d["variants"]) if isinstance(d["variants"], set) else 0
        if n_variants < 2:
            break
        out.append(
            f"{base[:60]:<60} {n_variants:>10} {int(d['count']):>8} {float(d['total_ms']):>12.2f}"
        )

    total = sum(float(d["total_ms"]) for d in per_base.values())
    out.append(
        f"\nProfiler total accounted time: {total:.2f} ms across "
        f"{sum(int(d['count']) for d in per_base.values())} kernel calls "
        f"({len(per_base)} distinct logical kernels, "
        f"{sum(len(d['variants']) if isinstance(d['variants'], set) else 0 for d in per_base.values())} total variants)"
    )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Public parsing API
# ---------------------------------------------------------------------------


def parse_trace(text: str) -> list[KernelRow]:
    """Parse the aggregated kernel table from a profile stdout dump.

    Finds the section starting with ``--- Aggregated by logical kernel (base
    name) ---`` and parses every data row until the next section header or a
    blank line after the data block.  Rows that appear only in the recompile
    section (but not the aggregated section) are NOT included — the aggregated
    section is the authoritative source because it covers all kernels.

    Parameters
    ----------
    text:
        Full content of a ``.stdout`` trace file.

    Returns
    -------
    list[KernelRow]
        One row per logical kernel, sorted by ``total_ms`` descending.  Empty
        list if no aggregated table is found.
    """
    rows: list[KernelRow] = []

    # Find total_ms for the run (used to compute pct_of_run).
    run_total_ms: float = 0.0
    for line in text.splitlines():
        m = _TOTAL_LINE_RE.search(line)
        if m:
            run_total_ms = float(m.group(1))
            break

    # Extract the aggregated-by-base-name section.
    agg_text = _extract_section(text, _SEC_HEADER_AGG, _SEC_HEADER_REC)
    for line in agg_text.splitlines():
        m = _AGG_ROW_RE.match(line.strip())
        if not m:
            continue
        kernel = m.group(1)
        variants = int(m.group(2))
        calls = int(m.group(3))
        total_ms = float(m.group(4))
        per_call_us = (total_ms / calls * 1000.0) if calls > 0 else 0.0
        pct = (total_ms / run_total_ms * 100.0) if run_total_ms > 0.0 else 0.0
        rows.append(
            KernelRow(
                kernel=kernel,
                variants=variants,
                calls=calls,
                total_ms=total_ms,
                per_call_us=round(per_call_us, 3),
                pct_of_run=round(pct, 3),
            )
        )

    return sorted(rows, key=lambda r: -r.total_ms)


def aggregate(texts: list[str]) -> list[KernelRow]:
    """Merge parsed rows from multiple trace files.

    Kernels that appear in more than one trace have their calls and total_ms
    summed; variants takes the maximum across files; per_call_us and
    pct_of_run are recomputed from the merged totals.

    Parameters
    ----------
    texts:
        List of trace file contents.

    Returns
    -------
    list[KernelRow]
        Merged rows sorted by total_ms descending.
    """
    merged: dict[str, dict] = {}
    run_total_ms = 0.0
    for text in texts:
        m = _TOTAL_LINE_RE.search(text)
        if m:
            run_total_ms += float(m.group(1))
        for row in parse_trace(text):
            d = merged.setdefault(
                row.kernel,
                {"variants": 0, "calls": 0, "total_ms": 0.0},
            )
            d["variants"] = max(d["variants"], row.variants)
            d["calls"] += row.calls
            d["total_ms"] += row.total_ms

    result: list[KernelRow] = []
    for kernel, d in merged.items():
        calls = d["calls"]
        total_ms = d["total_ms"]
        per_call_us = (total_ms / calls * 1000.0) if calls > 0 else 0.0
        pct = (total_ms / run_total_ms * 100.0) if run_total_ms > 0.0 else 0.0
        result.append(
            KernelRow(
                kernel=kernel,
                variants=d["variants"],
                calls=calls,
                total_ms=total_ms,
                per_call_us=round(per_call_us, 3),
                pct_of_run=round(pct, 3),
            )
        )
    return sorted(result, key=lambda r: -r.total_ms)


def variant_signatures(text: str, kernel_name: str) -> list[VariantSig]:
    """Return per-variant signature information for a named kernel.

    **Preferred (new-format) path:** if the trace contains a ``=== RAW TRACE
    ===`` section (produced by the extended ``profile_taichi_demo.py``), the
    function parses it and returns one ``VariantSig`` entry per *distinct
    Taichi-cached variant* of ``kernel_name`` (deduplicated by variant tag,
    with calls and total_ms aggregated across all invocations of that variant).
    The number of entries therefore equals the number of distinct compiled
    variants, i.e. the number of JIT compilations of the kernel.

    **Fallback (legacy-format) path:** if only the aggregated ``===
    SUMMARY ===`` / "Aggregated by logical kernel" section is present, the
    function returns a single ``VariantSig`` whose ``variant_tag`` is the
    human-readable count string (e.g. ``"11 variant(s)"``).  A warning is
    emitted to stderr so callers know per-variant granularity was not
    captured.

    Parameters
    ----------
    text:
        Full content of a ``.stdout`` trace file.
    kernel_name:
        Logical (base) kernel name to filter on, e.g. ``"_dot_pairwise"``.

    Returns
    -------
    list[VariantSig]
        One entry per Taichi-cached variant (new format) or one entry with a
        variant-count summary (legacy format).  Empty list if the kernel is
        not present in the trace.
    """
    # ------------------------------------------------------------------
    # Preferred path: RAW TRACE section present.
    # _extract_section returns everything from start_marker to end_marker
    # (exclusive), or to EOF if end_marker is absent — so this covers
    # both "RAW TRACE...SUMMARY" and "RAW TRACE at EOF" layouts.
    # ------------------------------------------------------------------
    raw_section = _extract_section(text, _SEC_RAW_TRACE_START, _SEC_SUMMARY_START)

    if raw_section.strip():
        # Parse every raw-trace line for this kernel, aggregating by variant tag.
        per_variant: dict[str, dict] = {}
        for line in raw_section.splitlines():
            m = _RAW_LINE_RE.match(line)
            if not m:
                continue
            full_name = m.group(5)
            if _raw_to_base_name(full_name) != kernel_name:
                continue
            tag = _raw_to_variant_tag(full_name) or "_c0_0"
            # The raw-trace line's second column is per-call time. Capture
            # the unit (group 4) and normalize to ms so accumulation across
            # rows-with-mixed-units is correct.
            per_ms = _to_ms(m.group(3), m.group(4))
            d = per_variant.setdefault(tag, {"calls": 0, "total_ms": 0.0})
            d["calls"] += 1
            d["total_ms"] += per_ms

        if per_variant:
            return [
                VariantSig(
                    kernel=kernel_name,
                    variant_tag=tag,
                    variants=len(per_variant),
                    calls=d["calls"],
                    total_ms=round(d["total_ms"], 3),
                )
                for tag, d in sorted(per_variant.items())
            ]
        # RAW TRACE section present but no matching lines — fall through.

    # ------------------------------------------------------------------
    # Fallback path: no RAW TRACE section (or no matching lines there).
    # Warn and return the summary-level aggregated data.
    # ------------------------------------------------------------------
    print(
        f"WARNING: no RAW TRACE section found in trace for kernel '{kernel_name}'. "
        "Per-variant granularity not captured; returning summary-level data. "
        "Re-run with the extended profile_taichi_demo.py to capture per-variant signatures.",
        file=sys.stderr,
    )

    found: dict[str, VariantSig] = {}

    # Parse the "Aggregated by logical kernel (base name)" section once —
    # the section terminator is the recompile-table header that follows it.
    agg = _extract_section(text, _SEC_HEADER_AGG, _SEC_HEADER_REC)
    for line in agg.splitlines():
        m = _AGG_ROW_RE.match(line.strip())
        if not m:
            continue
        if m.group(1) == kernel_name:
            variants = int(m.group(2))
            calls = int(m.group(3))
            total_ms = float(m.group(4))
            found[kernel_name] = VariantSig(
                kernel=kernel_name,
                variant_tag=f"{variants} variant(s)",
                variants=variants,
                calls=calls,
                total_ms=total_ms,
            )

    rec = _extract_section(text, _SEC_HEADER_REC, "Profiler total")
    for line in rec.splitlines():
        m = _AGG_ROW_RE.match(line.strip())
        if not m:
            continue
        if m.group(1) == kernel_name:
            variants = int(m.group(2))
            calls = int(m.group(3))
            total_ms = float(m.group(4))
            key = f"recompile:{kernel_name}"
            if key not in found:
                found[key] = VariantSig(
                    kernel=kernel_name,
                    variant_tag=f"{variants} variant(s) [recompile table]",
                    variants=variants,
                    calls=calls,
                    total_ms=total_ms,
                )

    return list(found.values())


# ---------------------------------------------------------------------------
# CSV / Markdown output helpers
# ---------------------------------------------------------------------------


def rows_to_csv(rows: list[KernelRow]) -> str:
    """Serialise rows to CSV text (header + data)."""
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["kernel", "variants", "calls", "total_ms", "per_call_us", "pct_of_run"])
    for r in rows:
        writer.writerow(
            [
                r.kernel,
                r.variants,
                r.calls,
                f"{r.total_ms:.3f}",
                f"{r.per_call_us:.3f}",
                f"{r.pct_of_run:.3f}",
            ]
        )
    return buf.getvalue()


def rows_to_markdown(rows: list[KernelRow]) -> str:
    """Serialise rows to a Markdown table."""
    lines = [
        "| kernel | variants | calls | total_ms | per_call_us | pct_of_run |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.kernel} | {r.variants} | {r.calls} | {r.total_ms:.3f} | {r.per_call_us:.3f} | {r.pct_of_run:.3f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_section(text: str, start_marker: str, end_marker: str) -> str:
    """Return the text between *start_marker* and *end_marker* (exclusive)."""
    i = text.find(start_marker)
    if i == -1:
        return ""
    j = text.find(end_marker, i + len(start_marker))
    if j == -1:
        return text[i + len(start_marker) :]
    return text[i + len(start_marker) : j]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aggregate_taichi_profile",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "traces",
        nargs="+",
        metavar="TRACE",
        help="One or more .stdout trace files produced by profile_taichi_demo.py.",
    )
    p.add_argument(
        "--csv",
        metavar="PATH",
        default=None,
        help="Write CSV output to this file (default: print to stdout).",
    )
    p.add_argument(
        "--md",
        metavar="PATH",
        default=None,
        help="Write Markdown table to this file (default: print to stdout).",
    )
    p.add_argument(
        "--variant-detail",
        metavar="KERNEL",
        default=None,
        help=(
            "Print per-variant signature information for the named kernel "
            "(e.g. '_dot_pairwise') and exit."
        ),
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.  Returns exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    exit_code = 0
    texts: list[str] = []
    for path_str in args.traces:
        p = Path(path_str)
        if not p.exists():
            print(f"ERROR: trace file not found: {p}", file=sys.stderr)
            exit_code = 1
            continue
        texts.append(p.read_text(encoding="utf-8"))

    if not texts:
        print("ERROR: no readable trace files.", file=sys.stderr)
        return 1

    # --variant-detail mode: print and exit.
    if args.variant_detail:
        kernel = args.variant_detail
        all_sigs: list[VariantSig] = []
        for text in texts:
            all_sigs.extend(variant_signatures(text, kernel))
        if not all_sigs:
            print(f"No variant data found for kernel '{kernel}'.", file=sys.stderr)
            return 1
        print(f"Variant detail for kernel: {kernel}")
        print(f"{'kernel':<40} {'tag':<35} {'variants':>9} {'calls':>10} {'total_ms':>12}")
        print("-" * 110)
        for sig in all_sigs:
            print(
                f"{sig.kernel:<40} {sig.variant_tag:<35} {sig.variants:>9} {sig.calls:>10} {sig.total_ms:>12.2f}"
            )
        return exit_code

    # Normal aggregation mode.
    rows = aggregate(texts)
    if not rows:
        print("WARNING: no kernel rows parsed from provided trace files.", file=sys.stderr)
        return 1

    csv_text = rows_to_csv(rows)
    md_text = rows_to_markdown(rows)

    if args.csv:
        Path(args.csv).write_text(csv_text)
        print(f"CSV written to {args.csv}")
    if args.md:
        Path(args.md).write_text(md_text)
        print(f"Markdown written to {args.md}")

    # If neither output file specified, print both to stdout.
    if not args.csv and not args.md:
        print(csv_text)
        print(md_text)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
