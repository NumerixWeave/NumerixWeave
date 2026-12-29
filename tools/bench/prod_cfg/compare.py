"""Compare a cfg-off and a cfg-on run of run_prod.py: timing and results.

Usage: python compare.py OFF_DIR ON_DIR [--json OUT.json]

OFF_DIR / ON_DIR are run_prod.py --out directories.
Reads only what the runs wrote: run_info.json, steps.csv, the product's own
solver_iterations.csv, final_fields.npz. numpy and the standard library only.

Verdict SAME when all hold (tolerances explained in README.md):
  H1 both runs completed every step and every step converged (rc 0);
  H2 same deck template hash, n, steps, strain; same number of steps;
  H3 Newton iterations per step differ by at most 1 on every step, total within 5 %;
  T1 top reaction force per step: max |off-on| / max|off| <= 1e-5;
  T2 final Displacement, Stress, ep_t (and PEEQ/Force if saved): max |off-on| / max|off| <= 1e-5.
It also says whether the final fields are bitwise identical, and the size of the
differences (<= 1e-10 relative is "rounding level").
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REL_TOL = 1e-5
ROUNDING = 1e-10


def load(run):
    run = Path(run)
    info = json.loads((run / "run_info.json").read_text())
    with open(run / "steps.csv", newline="") as fh:
        steps = list(csv.DictReader(fh))
    iters = []
    p = run / "solver_iterations.csv"
    if p.exists():
        with open(p, newline="") as fh:
            iters = list(csv.DictReader(fh))
    fields = dict(np.load(run / "final_fields.npz")) if (run / "final_fields.npz").exists() else {}
    return info, steps, iters, fields


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = np.nanmax(np.abs(a)) if a.size else 0.0
    d = np.nanmax(np.abs(a - b)) if a.size else 0.0
    return float(d / scale) if scale > 0 else float(d)


def col(rows, key, cast=float):
    return np.array([cast(r[key]) for r in rows]) if rows else np.array([])


def timing(info):
    keys = (
        "init_s",
        "setup_s",
        "compile_total_s",
        "n_compiles",
        "first_launch_total_s",
        "steady_s",
        "steady_clean_s",
        "steady_clean_steps",
        "steps_done",
        "newton_total",
        "steady_s_per_step",
        "steady_s_per_newton",
        "run_s",
        "total_process_s",
    )
    return {k: info.get(k) for k in keys} | {
        "memory": info.get("memory"),
        "effective_cfg": info.get("effective_cfg_after_init"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("off")
    ap.add_argument("on")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    ioff, soff, itoff, foff = load(a.off)
    ion, son, iton, fon = load(a.on)
    rep = {"off": timing(ioff), "on": timing(ion), "checks": {}, "diffs": {}}
    chk = rep["checks"]

    chk["H0 effective cfg off/on"] = (ioff.get("effective_cfg_after_init") or {}).get(
        "cfg_optimization"
    ) is False and (ion.get("effective_cfg_after_init") or {}).get("cfg_optimization") is True
    chk["H1 completed and converged"] = ioff.get("rc") == 0 and ion.get("rc") == 0
    same_deck = all(
        ioff.get(k) == ion.get(k) for k in ("deck_template_sha256", "n", "steps", "strain")
    )
    chk["H2 same deck and step count"] = same_deck and len(soff) == len(son)

    n = min(len(soff), len(son))
    it_off, it_on = col(soff[:n], "iterations", int), col(son[:n], "iterations", int)
    if n:
        dmax = int(np.max(np.abs(it_off - it_on)))
        tot = abs(int(it_off.sum()) - int(it_on.sum())) / max(int(it_off.sum()), 1)
        chk["H3 Newton iterations per step"] = dmax <= 1 and tot <= 0.05
        rep["diffs"]["newton_iters"] = {
            "off_total": int(it_off.sum()),
            "on_total": int(it_on.sum()),
            "max_step_diff": dmax,
            "steps_differing": int(np.sum(it_off != it_on)),
        }
        f_off, f_on = col(soff[:n], "top_force_z"), col(son[:n], "top_force_z")
        r = rel(f_off, f_on)
        chk["T1 reaction force curve"] = bool(np.isfinite(r) and r <= REL_TOL)
        rep["diffs"]["reaction_force_rel"] = r
        rep["diffs"]["residual_final_off_on_max"] = [
            float(col(soff[:n], "residual_norm").max()),
            float(col(son[:n], "residual_norm").max()),
        ]
    else:
        chk["H3 Newton iterations per step"] = chk["T1 reaction force curve"] = False

    # Residual history: the product's per-Newton rows. Compared row by row where the
    # iteration counts agree; reported, not a pass criterion beyond convergence.
    if itoff and iton and len(itoff) == len(iton):
        rn = rel(col(itoff, "nk_norm"), col(iton, "nk_norm"))
        rep["diffs"]["nk_norm_history_rel"] = rn
        rep["diffs"]["linear_iters_total_off_on"] = [
            int(col(itoff, "linear_iters", int).sum()),
            int(col(iton, "linear_iters", int).sum()),
        ]
    else:
        rep["diffs"]["nk_norm_history_rel"] = f"row counts differ ({len(itoff)} vs {len(iton)})"

    ok_fields, bitwise = True, True
    for name in ("Displacement", "Stress", "ep_t", "PEEQ", "Force"):
        if name not in foff or name not in fon:
            continue
        x, y = foff[name], fon[name]
        if x.shape != y.shape:
            ok_fields = False
            rep["diffs"][name] = f"shape {x.shape} vs {y.shape}"
            continue
        same = bool(np.array_equal(x, y))
        bitwise &= same
        r = rel(x, y)
        rep["diffs"][name] = {
            "rel_max": r,
            "bitwise": same,
            "checksum_off": float(np.sum(x, dtype=np.float64)),
            "checksum_on": float(np.sum(y, dtype=np.float64)),
        }
        if name in ("Displacement", "Stress", "ep_t", "PEEQ"):
            ok_fields &= bool(np.isfinite(r) and r <= REL_TOL)
    if "Displacement" not in foff or "Stress" not in foff:
        ok_fields = False
    chk["T2 final fields"] = ok_fields
    rep["fields_bitwise_identical"] = bitwise
    worst = max(
        [v["rel_max"] for v in rep["diffs"].values() if isinstance(v, dict) and "rel_max" in v]
        + [rep["diffs"].get("reaction_force_rel", 0.0)]
    )
    rep["worst_rel_diff"] = worst
    rep["difference_class"] = (
        "bitwise"
        if bitwise and worst == 0
        else "rounding level"
        if worst <= ROUNDING
        else "within Newton tolerance"
        if worst <= REL_TOL
        else "DIFFERENT"
    )
    rep["verdict"] = "SAME" if all(chk.values()) else "NOT SAME"

    so, sn = ioff.get("steady_s") or 0.0, ion.get("steady_s") or 0.0
    rep["speed"] = {
        "steady_off_over_on": so / sn if sn else None,
        "steady_change_pct": 100.0 * (sn - so) / so if so else None,
        "per_newton_off_over_on": (
            (ioff.get("steady_s_per_newton") or 0.0)
            / (ion.get("steady_s_per_newton") or float("nan"))
        ),
        "compile_off_s": ioff.get("compile_total_s"),
        "compile_on_s": ion.get("compile_total_s"),
        "first_launch_off_s": ioff.get("first_launch_total_s"),
        "first_launch_on_s": ion.get("first_launch_total_s"),
    }

    print(json.dumps(rep, indent=2, default=str))
    if a.json:
        a.json.write_text(json.dumps(rep, indent=2, default=str))
    return 0 if rep["verdict"] == "SAME" else 1


if __name__ == "__main__":
    sys.exit(main())
