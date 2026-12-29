"""Summarize TransferGuard JSON lines per solver, as a Markdown table.

    python transfer_guard_summary.py normal.jsonl [split.jsonl ...]

Reads the iteration and summary records written by transfer_guard_plugin.py and prints,
per input file and solver: the number of solves, mean iterations per solve, the
steady-state host wait per iteration, its product with iterations per solve (the
re-ranking rule's cost per solve), the backlog per iteration (split mode only; zero
otherwise), and steady-state crossings and bytes per iteration by kind.

Steady-state rows are iteration rows without a first use (first_use_read false), so
compilation stays out of the means. Host wait leaves out kernel-argument staging, as the
guard's own summaries do. Nested solves are counted under their own solver name.
Solvers whose iterations carry sections (L-BFGS two_loop and history_update, safeguarded
Anderson proposal) get one more row per section, named <solver>.<section>, right below the
solver's row: the section's share of each iteration, with the solver's iteration counts.
"""

import json
import sys
from collections import defaultdict


def _wait(kinds):
    return sum(m["seconds"] for k, m in kinds.items() if k != "kernel_arg_upload")


def summarize(path):
    solves = defaultdict(int)
    iterations = defaultdict(int)
    warm = defaultdict(int)
    wait = defaultdict(float)
    backlog = defaultdict(float)
    counts = defaultdict(lambda: defaultdict(int))
    nbytes = defaultdict(lambda: defaultdict(int))
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            solver = row.get("solver")
            if solver is None:
                continue
            if row["type"] == "summary":
                solves[solver] += 1
                iterations[solver] += row["iterations"]
            elif row["type"] == "iteration" and not row["first_use_read"]:
                parts = [(solver, row["kinds"])]
                parts += [(f"{solver}.{name}", k) for name, k in row.get("sections", {}).items()]
                for key, kinds in parts:
                    warm[key] += 1
                    wait[key] += _wait(kinds)
                    backlog[key] += sum(m["backlog_seconds"] for m in kinds.values())
                    for kind, m in kinds.items():
                        counts[key][kind] += m["count"]
                        nbytes[key][kind] += m["bytes"]
    print(f"\n### {path}\n")
    print(
        "| solver | solves | iters/solve | steady iters | host wait/iter (us) "
        "| wait x iters/solve (ms) | backlog/iter (us) | crossings/iter by kind | bytes/iter |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    rows = []
    for solver in sorted(solves, key=lambda s: -iterations[s]):
        rows.append(solver)
        rows += sorted(k for k in warm if k.startswith(solver + "."))
    for solver in rows:
        base = solver.split(".")[0]
        n = warm[solver]
        per_solve = iterations[base] / solves[base]
        w = wait[solver] / n if n else float("nan")
        b = backlog[solver] / n if n else float("nan")
        kinds = (
            " ".join(f"{k}={c / n:.2f}" for k, c in sorted(counts[solver].items()) if c)
            if n
            else ""
        )
        total_bytes = sum(nbytes[solver].values()) / n if n else float("nan")
        print(
            f"| {solver} | {solves[base]} | {per_solve:.1f} | {n} | {w * 1e6:.1f} "
            f"| {w * per_solve * 1e3:.3f} | {b * 1e6:.1f} | {kinds} | {total_bytes:.0f} |"
        )


if __name__ == "__main__":
    if not sys.argv[1:] or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if sys.argv[1:] else 2)
    for arg in sys.argv[1:]:
        summarize(arg)
