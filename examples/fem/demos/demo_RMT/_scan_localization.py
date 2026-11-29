"""Scan mu*(t) across all element_dump snapshots in a demo_RMT run.

Loads each step_NNNNNNNN/ folder via the verify_dump adapter, computes the
domain-minimum acoustic-tensor margin mu* = min_n lambda_min(A(n)), and
prints a (step, t_us, mu_min, frac_localized) table. Then reports the
near-onset snapshot (last with mu* > 0) and the just-crossed snapshot
(first with mu* <= 0).

Usage:
    uv run python _scan_localization.py results/adiabatic_75k_80us
    uv run python _scan_localization.py results/adiabatic_75k_80us --dirs 600 --stride 50

The default --stride 50 scans every 50th GP for speed (153,600 GPs total
-> 3,072 sampled per dump); set --stride 1 for the exhaustive scan if you
want the absolute minimum, not a sampled one. For the *first crossing*
analysis a stride of 50 is plenty -- when localization is real, it tends
to grab a large fraction of the domain very quickly, so sampling
1/50th still catches the crossing within a few snapshots of the truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from verify_dump import (  # type: ignore
    critical_margin,
    expand_voigt_6x6_to_full,
)


def scan_run(run_dir: Path, *, dirs: int, stride: int, max_snaps: int | None):
    """Yield (step, time_us, mu_min, pt_idx, frac_localized) per snapshot."""
    dump_root = run_dir / "element_dumps"
    if not dump_root.is_dir():
        raise FileNotFoundError(f"no element_dumps/ under {run_dir}")

    # Need the step->time map from the run's step_diagnostics.csv (the
    # manifest doesn't carry per-step times; we have the index list).
    diag = run_dir / "step_diagnostics.csv"
    step_to_t: dict[int, float] = {}
    if diag.is_file():
        with diag.open() as fh:
            header = fh.readline().strip().split(",")
            t_col = header.index("time")
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) <= t_col:
                    continue
                step_to_t[int(parts[0])] = float(parts[t_col])

    folders = sorted(p for p in dump_root.iterdir() if p.is_dir() and p.name.startswith("step_"))
    if max_snaps:
        folders = folders[:max_snaps]

    for folder in folders:
        try:
            step = int(folder.name.split("_")[-1])
        except ValueError:
            continue
        F_raw = np.load(folder / "F.npy")
        S_raw = np.load(folder / "PK2.npy")
        C_raw = np.load(folder / "C_PK2.npy")
        nelem, ngp = F_raw.shape[:2]
        F = F_raw.reshape(nelem * ngp, 3, 3)
        S = S_raw.reshape(nelem * ngp, 3, 3)
        C66 = C_raw.reshape(nelem * ngp, 6, 6)
        # Expand only the points we'll scan -- the full (Ngp,3,3,3,3)
        # buffer is 153600*81*8 ~= 100 MB per snapshot, manageable but
        # wasteful when we only touch every k-th point.
        idx = np.arange(0, F.shape[0], max(1, stride))
        C_sub = expand_voigt_6x6_to_full(C66[idx])

        mus = np.empty(idx.size)
        for j, ii in enumerate(idx):
            mu, _, _, _ = critical_margin(C_sub[j], F[ii], S[ii], m=dirs)
            mus[j] = mu
        j_min = int(np.argmin(mus))
        mu_min = float(mus[j_min])
        pt_min = int(idx[j_min])
        frac_loc = float(np.mean(mus <= 0))
        t = step_to_t.get(step, float("nan"))
        yield step, t, mu_min, pt_min, frac_loc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="results/<variant>/  (parent of element_dumps/)")
    ap.add_argument("--dirs", type=int, default=300)
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--max-snaps", type=int, default=None)
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    print(f"# scanning {run_dir} (dirs={args.dirs}, stride={args.stride})")
    print("# columns: step, time_us, mu_min_Pa, hot_point, frac_localized")
    rows = []
    for step, t, mu_min, pt, frac in scan_run(
        run_dir, dirs=args.dirs, stride=args.stride, max_snaps=args.max_snaps
    ):
        print(f"{step:6d}  {t * 1e6:8.3f}  {mu_min:+.4e}  {pt:8d}  {frac * 100:6.2f}%", flush=True)
        rows.append(
            {"step": step, "time_us": t * 1e6, "mu_min": mu_min, "hot_point": pt, "frac_loc": frac}
        )

    # Onset analysis
    near_onset = None  # last positive
    just_crossed = None  # first non-positive
    for r in rows:
        if r["mu_min"] > 0:
            near_onset = r
        else:
            just_crossed = r
            break
    print("")
    print("# near-onset (last mu*>0):  ", near_onset)
    print("# just-crossed (first mu*<=0): ", just_crossed)

    if args.out_json:
        out = {
            "run_dir": str(run_dir),
            "dirs": args.dirs,
            "stride": args.stride,
            "rows": rows,
            "near_onset": near_onset,
            "just_crossed": just_crossed,
        }
        Path(args.out_json).write_text(json.dumps(out, indent=2))
        print(f"# wrote {args.out_json}")


if __name__ == "__main__":
    main()
