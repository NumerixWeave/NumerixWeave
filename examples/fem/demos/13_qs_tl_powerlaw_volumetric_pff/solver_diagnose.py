from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

DEFAULT_OUTPUT_MD = Path("results/demo13_solver_diag_summary.md")

NUMERIC_FIELDS = {
    "step",
    "stagger_iter",
    "newton_iter",
    "newton_iters_total",
    "linear_iters",
    "nk_initial_norm",
    "nk_norm",
    "linear_initial_norm",
    "linear_norm",
    "linear_exit_flag",
    "phi_max",
    "peeq_max",
    "vm_max",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize Demo 13 solver-diagnostic JSON into markdown."
    )
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_OUTPUT_MD,
    )
    return parser.parse_args()


def parse_rows(input_json: Path) -> list[dict]:
    raw = json.loads(input_json.read_text())
    rows: list[dict] = []
    for i, row in enumerate(raw, start=1):
        parsed = {"row": i}
        for key, value in row.items():
            if key in NUMERIC_FIELDS:
                parsed[key] = float(value)
            else:
                parsed[key] = value
        rows.append(parsed)
    return rows


def pct(n: int, d: int) -> str:
    return f"{(100.0 * n / d):.1f}%"


def fmt(x: float) -> str:
    return f"{x:.3e}"


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or not xs:
        return float("nan")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0.0 or vy <= 0.0:
        return float("nan")
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def row_key(r: dict) -> tuple[int, int, int]:
    return int(r["step"]), int(r["stagger_iter"]), int(r["newton_iter"])


def format_row(r: dict, extra: str = "") -> str:
    base = (
        f"- row {r['row']}: step={int(r['step'])}, stagger={int(r['stagger_iter'])}, "
        f"newton={int(r['newton_iter'])}, newton_total={int(r['newton_iters_total'])}, "
        f"linear_iters={int(r['linear_iters'])}, nk0={fmt(r['nk_initial_norm'])}, "
        f"nk={fmt(r['nk_norm'])}, lin0={fmt(r['linear_initial_norm'])}, "
        f"lin={fmt(r['linear_norm'])}, nk_flag={r['nk_exit_flag']}, "
        f"lin_flag={int(r['linear_exit_flag'])}, phi_max={fmt(r['phi_max'])}, "
        f"peeq_max={fmt(r['peeq_max'])}, vm_max={fmt(r['vm_max'])}"
    )
    return base + (f" ({extra})" if extra else "")


def main() -> None:
    args = _parse_args()
    rows = parse_rows(args.input_json)
    total = len(rows)
    steps = sorted({int(r["step"]) for r in rows})
    nk_counts = Counter(r["nk_exit_flag"] for r in rows)
    lin_counts = Counter(int(r["linear_exit_flag"]) for r in rows)

    worse_lin = []
    worse_nk = []
    linear_fail = []
    for r in rows:
        if r["linear_initial_norm"] > 0.0:
            r["linear_ratio"] = r["linear_norm"] / r["linear_initial_norm"]
        else:
            r["linear_ratio"] = math.inf
        if r["nk_initial_norm"] > 0.0:
            r["nk_ratio"] = r["nk_norm"] / r["nk_initial_norm"]
        else:
            r["nk_ratio"] = math.inf
        if r["linear_norm"] > r["linear_initial_norm"]:
            worse_lin.append(r)
        if r["nk_norm"] > r["nk_initial_norm"]:
            worse_nk.append(r)
        if int(r["linear_exit_flag"]) != 0:
            linear_fail.append(r)

    by_step_stagger: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in rows:
        by_step_stagger[(int(r["step"]), int(r["stagger_iter"]))].append(r)

    group_summaries = []
    for (step, stagger), rs in by_step_stagger.items():
        group_summaries.append(
            {
                "step": step,
                "stagger": stagger,
                "rows": len(rs),
                "newton_total_max": int(max(r["newton_iters_total"] for r in rs)),
                "linear_iters_max": int(max(r["linear_iters"] for r in rs)),
                "nk_norm_max": max(r["nk_norm"] for r in rs),
                "lin_ratio_max": max(r["linear_ratio"] for r in rs),
                "lin_fail_count": sum(int(r["linear_exit_flag"]) != 0 for r in rs),
                "lin_worse_count": sum(r["linear_norm"] > r["linear_initial_norm"] for r in rs),
                "nk_worse_count": sum(r["nk_norm"] > r["nk_initial_norm"] for r in rs),
                "phi_max": max(r["phi_max"] for r in rs),
                "peeq_max": max(r["peeq_max"] for r in rs),
                "vm_max": max(r["vm_max"] for r in rs),
            }
        )
    group_summaries.sort(
        key=lambda g: (
            g["newton_total_max"],
            g["linear_iters_max"],
            g["lin_fail_count"],
            g["lin_ratio_max"],
            g["nk_norm_max"],
        ),
        reverse=True,
    )

    top_newton = sorted(rows, key=lambda r: (r["newton_iters_total"], r["row"]), reverse=True)[:12]
    top_linear_iters = sorted(rows, key=lambda r: (r["linear_iters"], r["row"]), reverse=True)[:12]
    top_nk = sorted(rows, key=lambda r: (r["nk_norm"], r["row"]), reverse=True)[:12]
    top_lin_ratio = sorted(rows, key=lambda r: (r["linear_ratio"], r["row"]), reverse=True)[:12]

    # simple correlations on row-level metrics
    phi = [r["phi_max"] for r in rows]
    peeq = [r["peeq_max"] for r in rows]
    vm = [r["vm_max"] for r in rows]
    newton_total = [r["newton_iters_total"] for r in rows]
    linear_iters = [r["linear_iters"] for r in rows]
    nk_norm = [math.log10(max(r["nk_norm"], 1e-30)) for r in rows]
    linear_ratio = [math.log10(max(r["linear_ratio"], 1e-30)) for r in rows]

    corr_rows = [
        (
            "phi_max",
            pearson(phi, newton_total),
            pearson(phi, linear_iters),
            pearson(phi, nk_norm),
            pearson(phi, linear_ratio),
        ),
        (
            "peeq_max",
            pearson(peeq, newton_total),
            pearson(peeq, linear_iters),
            pearson(peeq, nk_norm),
            pearson(peeq, linear_ratio),
        ),
        (
            "vm_max",
            pearson(vm, newton_total),
            pearson(vm, linear_iters),
            pearson(vm, nk_norm),
            pearson(vm, linear_ratio),
        ),
    ]

    suspicious_union: dict[int, tuple[dict, list[str]]] = {}

    def add_reason(r: dict, reason: str) -> None:
        bucket = suspicious_union.setdefault(r["row"], (r, []))[1]
        if reason not in bucket:
            bucket.append(reason)

    for r in top_newton[:8]:
        add_reason(r, "top newton_iters_total")
    for r in top_linear_iters[:8]:
        add_reason(r, "top linear_iters")
    for r in top_nk[:8]:
        add_reason(r, "top nk_norm")
    for r in top_lin_ratio[:8]:
        add_reason(r, "worst linear_norm/linear_initial_norm")
    for r in sorted(
        linear_fail,
        key=lambda r: (r["linear_iters"], r["linear_ratio"], r["row"]),
        reverse=True,
    )[:10]:
        add_reason(r, "linear_exit_flag != 0")
    for r in sorted(worse_lin, key=lambda r: (r["linear_ratio"], r["row"]), reverse=True)[:10]:
        add_reason(r, "linear residual grew")
    for r in sorted(worse_nk, key=lambda r: (r["nk_ratio"], r["row"]), reverse=True)[:10]:
        add_reason(r, "Newton residual grew")

    suspicious_rows = sorted(
        suspicious_union.values(),
        key=lambda item: (
            item[0]["newton_iters_total"],
            item[0]["linear_iters"],
            item[0]["linear_ratio"],
            item[0]["nk_norm"],
            len(item[1]),
            item[0]["row"],
        ),
        reverse=True,
    )[:15]

    top_fail_groups = []
    for g in group_summaries:
        if g["lin_fail_count"] or g["lin_worse_count"] or g["newton_total_max"] >= 80:
            top_fail_groups.append(g)
        if len(top_fail_groups) >= 12:
            break

    lines: list[str] = []
    lines.append("# Demo 13 solver diagnostics analysis\n")
    lines.append("## Table structure\n")
    lines.append(f"- Rows: {total}")
    lines.append(
        "- Columns analyzed: step, stagger_iter, newton_iter, newton_iters_total, linear_iters, nk_initial_norm, nk_norm, linear_initial_norm, linear_norm, nk_exit_flag, linear_exit_flag, phi_max, peeq_max, vm_max"
    )
    lines.append(f"- Step range: {steps[0]} to {steps[-1]} ({len(steps)} unique load steps)\n")

    lines.append("## Flag distributions\n")
    lines.append("### nk_exit_flag")
    for key, value in nk_counts.most_common():
        lines.append(f"- {key}: {value} / {total} ({pct(value, total)})")
    lines.append("### linear_exit_flag")
    for key, value in sorted(lin_counts.items()):
        lines.append(f"- {key}: {value} / {total} ({pct(value, total)})")
    lines.append(
        f"- linear_norm > linear_initial_norm: {len(worse_lin)} / {total} ({pct(len(worse_lin), total)})"
    )
    lines.append(
        f"- nk_norm > nk_initial_norm: {len(worse_nk)} / {total} ({pct(len(worse_nk), total)})\n"
    )

    lines.append("## Worst individual rows\n")
    lines.append("### Highest newton_iters_total")
    for r in top_newton[:8]:
        lines.append(format_row(r))
    lines.append("\n### Highest linear_iters")
    for r in top_linear_iters[:8]:
        lines.append(format_row(r, extra=f"linear_ratio={r['linear_ratio']:.3e}"))
    lines.append("\n### Highest nk_norm")
    for r in top_nk[:8]:
        lines.append(format_row(r, extra=f"nk_ratio={r['nk_ratio']:.3e}"))
    lines.append("\n### Worst linear residual growth")
    for r in top_lin_ratio[:8]:
        lines.append(format_row(r, extra=f"linear_ratio={r['linear_ratio']:.3e}"))

    lines.append("\n## Worst step/stagger groups\n")
    for g in top_fail_groups:
        lines.append(
            f"- step={g['step']}, stagger={g['stagger']}: rows={g['rows']}, "
            f"newton_total_max={g['newton_total_max']}, linear_iters_max={g['linear_iters_max']}, "
            f"nk_norm_max={fmt(g['nk_norm_max'])}, lin_ratio_max={g['lin_ratio_max']:.3e}, "
            f"lin_fail_count={g['lin_fail_count']}, lin_worse_count={g['lin_worse_count']}, "
            f"nk_worse_count={g['nk_worse_count']}, phi_max={fmt(g['phi_max'])}, "
            f"peeq_max={fmt(g['peeq_max'])}, vm_max={fmt(g['vm_max'])}"
        )

    lines.append("\n## Correlation snapshot\n")
    lines.append(
        "Pearson correlations on row-level data. For residual metrics, log10-transformed values are used to reduce dynamic-range chaos."
    )
    lines.append(
        "- metric | vs newton_iters_total | vs linear_iters | vs log10(nk_norm) | vs log10(linear_norm/linear_initial_norm)"
    )
    for name, c_newton, c_linear, c_nk, c_lratio in corr_rows:
        lines.append(f"- {name}: {c_newton:+.3f}, {c_linear:+.3f}, {c_nk:+.3f}, {c_lratio:+.3f}")

    suspicious_phi = [r[0]["phi_max"] for r in suspicious_rows]
    suspicious_peeq = [r[0]["peeq_max"] for r in suspicious_rows]
    suspicious_vm = [r[0]["vm_max"] for r in suspicious_rows]
    lines.append("\n## Suspicious shortlist for code inspection\n")
    lines.append(
        f"These rows are the union of the strongest outliers in newton_iters_total, linear_iters, nk_norm, linear residual growth, and explicit linear solver failures.\n"
        f"Average state on shortlist: phi_max={fmt(mean(suspicious_phi))}, peeq_max={fmt(mean(suspicious_peeq))}, vm_max={fmt(mean(suspicious_vm))}."
    )
    for r, reasons in suspicious_rows:
        lines.append(format_row(r, extra=", ".join(reasons)))

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.output_md}")


if __name__ == "__main__":
    main()
