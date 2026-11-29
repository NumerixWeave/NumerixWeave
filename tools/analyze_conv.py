from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze FEM solver diagnostics from a CSV export."
    )
    parser.add_argument("csv", type=Path, help="Path to solver_iteration_diagnostics.csv")
    return parser.parse_args()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for i, r in enumerate(reader, start=1):
            row: dict[str, Any] = {"row": i}
            for k, v in r.items():
                if k == "nk_exit_flag":
                    row[k] = v
                else:
                    row[k] = float(v)
            rows.append(row)
    return rows


def main() -> None:
    path = _parse_args().csv
    rows = _load_rows(path)

    print(f"rows={len(rows)}")
    print("nk_exit_flag counts:", Counter(r["nk_exit_flag"] for r in rows))
    print("linear_exit_flag counts:", Counter(int(r["linear_exit_flag"]) for r in rows))
    print(
        "steps:",
        int(min(r["step"] for r in rows)),
        "->",
        int(max(r["step"] for r in rows)),
        "unique",
        len({int(r["step"]) for r in rows}),
    )

    for key in [
        "nk_norm",
        "linear_norm",
        "linear_iters",
        "newton_iters_total",
        "phi_max",
        "peeq_max",
        "vm_max",
    ]:
        worst = sorted(rows, key=lambda r: (r[key], r["row"]), reverse=True)[:8]
        print(f"\nTop {len(worst)} rows by {key}:")
        for r in worst:
            print(
                "  row={row} step={step:.0f} stag={stagger_iter:.0f} newton={newton_iter:.0f} total={newton_iters_total:.0f} lin={linear_iters:.0f} nk0={nk_initial_norm:.3e} nk={nk_norm:.3e} lin0={linear_initial_norm:.3e} linN={linear_norm:.3e} nk_flag={nk_exit_flag} lin_flag={linear_exit_flag:.0f} phi=[{phi_min:.3e},{phi_max:.3e}] peeq_max={peeq_max:.3e} vm_max={vm_max:.3e}".format(
                    **r
                )
            )

    per_step = defaultdict(list)
    for r in rows:
        per_step[int(r["step"])].append(r)

    print("\nPer-step summary (sorted by max newton_iters_total desc):")
    summary = []
    for step, rs in per_step.items():
        summary.append(
            {
                "step": step,
                "rows": len(rs),
                "stagger_max": int(max(r["stagger_iter"] for r in rs)),
                "newton_total_max": int(max(r["newton_iters_total"] for r in rs)),
                "linear_iters_max": int(max(r["linear_iters"] for r in rs)),
                "nk_norm_max": max(r["nk_norm"] for r in rs),
                "nk_norm_min": min(r["nk_norm"] for r in rs),
                "linear_norm_max": max(r["linear_norm"] for r in rs),
                "phi_max": max(r["phi_max"] for r in rs),
                "peeq_max": max(r["peeq_max"] for r in rs),
                "vm_max": max(r["vm_max"] for r in rs),
                "nk_flags": Counter(r["nk_exit_flag"] for r in rs),
            }
        )
    summary.sort(
        key=lambda s: (s["newton_total_max"], s["linear_iters_max"], s["nk_norm_max"]),
        reverse=True,
    )
    for s in summary[:15]:
        print(
            f"  step={s['step']:>3} rows={s['rows']:>2} stag_max={s['stagger_max']:>2} newton_total_max={s['newton_total_max']:>3} linear_iters_max={s['linear_iters_max']:>4} nk_norm_min={s['nk_norm_min']:.3e} nk_norm_max={s['nk_norm_max']:.3e} linear_norm_max={s['linear_norm_max']:.3e} phi_max={s['phi_max']:.3e} peeq_max={s['peeq_max']:.3e} vm_max={s['vm_max']:.3e} nk_flags={dict(s['nk_flags'])}"
        )

    worse_nk = [r for r in rows if r["nk_norm"] > r["nk_initial_norm"]]
    worse_lin = [r for r in rows if r["linear_norm"] > r["linear_initial_norm"]]
    print(f"\nRows with nk_norm > nk_initial_norm: {len(worse_nk)}")
    for r in sorted(
        worse_nk,
        key=lambda r: r["nk_norm"] / r["nk_initial_norm"] if r["nk_initial_norm"] else math.inf,
        reverse=True,
    )[:10]:
        ratio = r["nk_norm"] / r["nk_initial_norm"] if r["nk_initial_norm"] else math.inf
        print(
            f"  row={r['row']} step={int(r['step'])} stag={int(r['stagger_iter'])} newton={int(r['newton_iter'])} ratio={ratio:.3e} nk0={r['nk_initial_norm']:.3e} nk={r['nk_norm']:.3e} flag={r['nk_exit_flag']}"
        )
    print(f"Rows with linear_norm > linear_initial_norm: {len(worse_lin)}")
    for r in sorted(
        worse_lin,
        key=lambda r: (
            r["linear_norm"] / r["linear_initial_norm"] if r["linear_initial_norm"] else math.inf
        ),
        reverse=True,
    )[:10]:
        ratio = (
            r["linear_norm"] / r["linear_initial_norm"] if r["linear_initial_norm"] else math.inf
        )
        print(
            f"  row={r['row']} step={int(r['step'])} stag={int(r['stagger_iter'])} newton={int(r['newton_iter'])} ratio={ratio:.3e} lin0={r['linear_initial_norm']:.3e} lin={r['linear_norm']:.3e} flag={int(r['linear_exit_flag'])}"
        )

    print("\nLast row for selected problematic steps:")
    for step in [s["step"] for s in summary[:10]]:
        r = max(
            per_step[step],
            key=lambda x: (x["newton_iters_total"], x["stagger_iter"], x["newton_iter"], x["row"]),
        )
        print(
            "  row={row} step={step:.0f} stag={stagger_iter:.0f} newton={newton_iter:.0f} total={newton_iters_total:.0f} lin={linear_iters:.0f} nk0={nk_initial_norm:.3e} nk={nk_norm:.3e} lin0={linear_initial_norm:.3e} linN={linear_norm:.3e} nk_flag={nk_exit_flag} lin_flag={linear_exit_flag:.0f} phi=[{phi_min:.3e},{phi_max:.3e}] peeq_max={peeq_max:.3e} vm_max={vm_max:.3e}".format(
                **r
            )
        )


if __name__ == "__main__":
    main()
