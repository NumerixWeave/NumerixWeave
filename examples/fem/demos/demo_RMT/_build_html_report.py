"""Build the demo_RMT HTML report with a tab per variant.

For each variant (adiabatic, thermal) the report shows a column of peeq
contour plots at user-chosen times, with the acoustic-tensor margin mu*
written next to each plot (read from the matching scan JSON).

The element ordering is the post-DomainManager Morton permutation, so we
can't assume row-major (i,j) layout. Each element's spatial position is
recovered from its centroid (mean of the 8 node coords in X0.bin), then
binned onto the 240x80 image grid. Mesh-load cache keyed on results_dir.

Usage:
    uv run python _build_html_report.py
    # writes results/_reports/demo_RMT_report.html with adiabatic + thermal

Or override:
    uv run python _build_html_report.py \
        --variants adiabatic_75k_80us=results/adiabatic_75k_80us \
                   thermal_75k_80us=results/thermal_75k_80us \
        --times 1 5 10 20 30 40 50 60 70 80
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent

# --- Mesh shape -- hardcoded for demo_RMT's bar_12x4x0p05.inp ---
NX, NY, NZ = 240, 80, 1
NELEM = NX * NY * NZ  # 19200
NGP = 8
NNODES_X, NNODES_Y, NNODES_Z = NX + 1, NY + 1, NZ + 1
NNODES = NNODES_X * NNODES_Y * NNODES_Z  # 39042

# Bar dimensions (m) -- consumed only for axis labels / aspect
LX_M, LY_M = 12.0e-3, 4.0e-3


def load_mesh(results_dir: Path) -> dict:
    """Build the (i, j) -> linear-element-index map from the X0/conn.bin.

    Returns a dict with:
      grid_to_elem  -- (NY, NX) int32, value = post-Morton element index
                       containing that grid cell
      bin_edges_x   -- length NX+1 cell-edge positions in metres
      bin_edges_y   -- length NY+1
    """
    X0 = np.fromfile(results_dir / "X0.bin", dtype=np.float32).reshape(NNODES, 3)
    conn = np.fromfile(results_dir / "conn.bin", dtype=np.int32).reshape(NELEM, NGP)
    centroids_xy = X0[conn].mean(axis=1)[:, :2]  # (NELEM, 2)
    # Columns are uniform in x and y is centered around 0. The width seed
    # narrows the bar near midspan, so rows are not straight lines: the row
    # index is the element's rank in y within its column, which holds for any
    # structured 240x80x1 layout. y_edges stay the unseeded rows for plotting.
    x_min, x_max = float(X0[:, 0].min()), float(X0[:, 0].max())
    y_min, y_max = float(X0[:, 1].min()), float(X0[:, 1].max())
    x_edges = np.linspace(x_min, x_max, NX + 1)
    y_edges = np.linspace(y_min, y_max, NY + 1)
    # np.digitize is 1-based; clamp to last cell for centroids right on the
    # final edge (numerical exactly-on-boundary).
    ix = np.clip(np.digitize(centroids_xy[:, 0], x_edges) - 1, 0, NX - 1)
    iy = np.empty(NELEM, dtype=np.int64)
    for col in range(NX):
        members = np.flatnonzero(ix == col)
        iy[members[np.argsort(centroids_xy[members, 1])]] = np.arange(members.size)
    grid = np.full((NY, NX), -1, dtype=np.int32)
    grid[iy, ix] = np.arange(NELEM, dtype=np.int32)
    if (grid < 0).any():
        n_missing = int((grid < 0).sum())
        raise RuntimeError(f"{n_missing} grid cells unbinned; mesh shape assumption wrong")
    return {
        "grid_to_elem": grid,
        "x_edges": x_edges,
        "y_edges": y_edges,
        "extent_mm": (x_min * 1e3, x_max * 1e3, y_min * 1e3, y_max * 1e3),
    }


def load_peeq_at_step(results_dir: Path, step: int) -> np.ndarray:
    """Load peeq for a step and average over GPs -> (NELEM,) per-element."""
    step_dir = results_dir / f"step_{step:06d}"
    peeq_gp = np.fromfile(step_dir / "peeq.bin", dtype=np.float32).reshape(NELEM, NGP)
    return peeq_gp.mean(axis=1)


def load_vm_at_step(results_dir: Path, step: int) -> np.ndarray:
    """Compute per-element von Mises from stress.bin (tensorial Voigt, [xx,yy,zz,xy,xz,yz]).

    sigma_vm = sqrt(3/2 * s:s) with s = sigma - 1/3 tr(sigma) I,
    expanded directly on the Voigt components. Used as a peeq stand-in
    for the thermal-coupled variant whose VTU writer drops peeq.bin (a
    separate tifem bug, but not blocking for visualization).
    """
    step_dir = results_dir / f"step_{step:06d}"
    s = np.fromfile(step_dir / "stress.bin", dtype=np.float32).reshape(NELEM, NGP, 6)
    sxx, syy, szz, sxy, sxz, syz = (s[..., i] for i in range(6))
    p = (sxx + syy + szz) / 3.0
    dxx, dyy, dzz = sxx - p, syy - p, szz - p
    j2 = 0.5 * (dxx * dxx + dyy * dyy + dzz * dzz) + sxy * sxy + sxz * sxz + syz * syz
    vm_gp = np.sqrt(3.0 * j2)
    return vm_gp.mean(axis=1)


def load_scalar_at_step(results_dir: Path, step: int) -> tuple[np.ndarray, str]:
    """Return (per_element_array, label). Prefer peeq.bin; fall back to vM."""
    step_dir = results_dir / f"step_{step:06d}"
    if (step_dir / "peeq.bin").is_file():
        return load_peeq_at_step(results_dir, step), "peeq"
    return load_vm_at_step(results_dir, step), "sigma_vM [Pa]"


def render_scalar_png(
    grid: np.ndarray,
    value_per_elem: np.ndarray,
    title: str,
    extent_mm: tuple[float, float, float, float],
    cbar_label: str,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> bytes:
    """Render any per-element scalar on the (NY, NX) grid; return PNG bytes."""
    img = value_per_elem[grid]  # (NY, NX)
    fig, ax = plt.subplots(figsize=(8.0, 3.0), dpi=120)
    im = ax.imshow(
        img,
        origin="lower",
        extent=list(extent_mm),
        aspect="equal",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(title, fontsize=10)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.025)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def list_vtu_steps(results_dir: Path) -> list[tuple[int, float]]:
    """Return (step, time_s) for every step_NNNNNN folder via meta.json."""
    out = []
    for d in sorted(results_dir.iterdir()):
        if not (d.is_dir() and d.name.startswith("step_") and len(d.name) == 11):
            # 11 = "step_" + 6 digits (the VTU dirs; element_dumps are 13)
            continue
        meta_path = d / "meta.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text())
        try:
            out.append((int(meta["step"]), float(meta["time"])))
        except (KeyError, ValueError):
            continue
    return out


def pick_steps_by_time(steps: list[tuple[int, float]], targets_us: list[float]):
    """Greedy nearest-time picker."""
    ts = np.array([t for _, t in steps])
    picked = []
    for t_us in targets_us:
        idx = int(np.argmin(np.abs(ts - t_us * 1e-6)))
        picked.append((steps[idx][0], steps[idx][1], t_us))
    return picked


def load_scan_rows(scan_json: Path) -> list[dict]:
    if not scan_json.is_file():
        return []
    return json.loads(scan_json.read_text())["rows"]


def nearest_mu(scan_rows: list[dict], t_target_us: float) -> dict | None:
    if not scan_rows:
        return None
    ts = np.array([r["time_us"] for r in scan_rows])
    idx = int(np.argmin(np.abs(ts - t_target_us)))
    return scan_rows[idx]


def render_variant_panels(
    label: str,
    results_dir: Path,
    scan_json: Path,
    target_times_us: list[float],
):
    """Return (cards_html, peeq_global_max) for the variant."""
    mesh = load_mesh(results_dir)
    grid = mesh["grid_to_elem"]
    extent_mm = mesh["extent_mm"]
    vtu_steps = list_vtu_steps(results_dir)
    picks = pick_steps_by_time(vtu_steps, target_times_us)
    scan_rows = load_scan_rows(scan_json)

    # Common color scale across all panels for the variant so the eye can
    # compare time-evolving heterogeneity directly. Determine which scalar
    # to use from the first step's contents -- adiabatic has peeq.bin,
    # thermal-staggered drops it (separate tifem bug, see report).
    cached = {}
    cached_label = None
    val_maxes = []
    for step, _, _ in picks:
        vals, label_used = load_scalar_at_step(results_dir, step)
        if cached_label is None:
            cached_label = label_used
        cached[step] = vals
        val_maxes.append(float(vals.max()))
    vmax = max(val_maxes) if val_maxes else 1.0
    cbar_label = cached_label or "value"

    cards = []
    for step, t_s, t_us_target in picks:
        vals = cached[step]
        title = (
            f"{label} -- t = {t_s * 1e6:.2f} us  (step {step}, "
            f"target {t_us_target} us)  [{cbar_label}]"
        )
        png = render_scalar_png(grid, vals, title, extent_mm, cbar_label, vmin=0.0, vmax=vmax)
        png_b64 = base64.b64encode(png).decode("ascii")

        mu_row = nearest_mu(scan_rows, t_s * 1e6)
        if mu_row is not None:
            mu_min = mu_row["mu_min"]
            mu_step = mu_row["step"]
            mu_t = mu_row["time_us"]
            mu_html = (
                f'<div class="mu-block"><span class="mu-label">mu*</span> '
                f'<span class="mu-val{"" if mu_min > 0 else " mu-neg"}">'
                f"{mu_min:+.3e} Pa</span><br/>"
                f'<span class="mu-meta">from scan @ step {mu_step}, '
                f"t = {mu_t:.3f} us</span><br/>"
                f'<span class="mu-meta">{cbar_label}: '
                f"min={vals.min():.4g}, mean={vals.mean():.4g}, "
                f"max={vals.max():.4g}</span></div>"
            )
        else:
            mu_html = (
                '<div class="mu-block"><span class="mu-meta">'
                "no scan data for this variant</span></div>"
            )

        card = (
            '<div class="card">'
            f'<img alt="{title}" src="data:image/png;base64,{png_b64}"/>'
            f"{mu_html}"
            "</div>"
        )
        cards.append(card)
    return "\n".join(cards), vmax, cbar_label


HTML_SHELL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>demo_RMT verification report</title>
<style>
  :root {
    --bg: #0e1116;
    --fg: #d7dde7;
    --muted: #8993a4;
    --accent: #4f8fff;
    --bad: #e36868;
    --card: #161b22;
    --border: #2c333d;
  }
  html, body { background: var(--bg); color: var(--fg); margin: 0; padding: 0;
               font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; }
  header { padding: 1.2rem 1.6rem; border-bottom: 1px solid var(--border); }
  header h1 { margin: 0 0 0.3rem 0; font-size: 1.4rem; }
  header p { margin: 0; color: var(--muted); font-size: 0.85rem; }
  .tabs { display: flex; border-bottom: 1px solid var(--border);
          background: #11161d; }
  .tab-btn { padding: 0.8rem 1.4rem; cursor: pointer; border: none;
             background: transparent; color: var(--muted);
             font: inherit; font-size: 0.95rem;
             border-bottom: 2px solid transparent; }
  .tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }
  .tab-content { display: none; padding: 1rem 1.6rem; }
  .tab-content.active { display: block; }
  .meta { display: grid; grid-template-columns: max-content 1fr;
          gap: 0.2rem 1rem; color: var(--muted); font-size: 0.85rem;
          margin-bottom: 1.2rem; }
  .meta b { color: var(--fg); }
  .card { display: grid; grid-template-columns: minmax(0, 1fr) 320px;
          gap: 1rem; background: var(--card); border: 1px solid var(--border);
          border-radius: 8px; padding: 0.8rem; margin-bottom: 1rem; align-items: center; }
  .card img { width: 100%; height: auto; border-radius: 4px; background: white; }
  .mu-block { font-size: 0.95rem; }
  .mu-label { color: var(--muted); margin-right: 0.4rem; }
  .mu-val { font-weight: 600; color: var(--accent); font-variant-numeric: tabular-nums; }
  .mu-val.mu-neg { color: var(--bad); }
  .mu-meta { color: var(--muted); font-size: 0.78rem; }
  footer { padding: 1rem 1.6rem; color: var(--muted); font-size: 0.78rem;
           border-top: 1px solid var(--border); }
  code { background: #11161d; padding: 0.1rem 0.3rem; border-radius: 3px;
         font-size: 0.85em; }
</style>
</head>
<body>
<header>
  <h1>demo_RMT verification report</h1>
  <p>Per-variant peeq contour plots at sampled times, with acoustic-tensor
     margin mu* from the matched scan snapshot.</p>
</header>
<div class="tabs">__TAB_BUTTONS__</div>
__TAB_PANELS__
<footer>
  Generated by <code>_build_html_report.py</code>.
  Color scale per variant is the variant's peeq max across the plotted
  frames; absolute values still differ tab-to-tab.
  mu* is matched to each panel by nearest scan-snapshot time (the
  element_dump and VTU cadences are not aligned by step number).
</footer>
<script>
  const buttons = document.querySelectorAll('.tab-btn');
  const panels = document.querySelectorAll('.tab-content');
  buttons.forEach(b => b.addEventListener('click', () => {
    buttons.forEach(x => x.classList.remove('active'));
    panels.forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    document.getElementById(b.dataset.target).classList.add('active');
  }));
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variants",
        nargs="+",
        default=[
            "adiabatic_75k_80us=results/adiabatic_75k_80us",
            "thermal_75k_80us=results/thermal_75k_80us",
        ],
        help="label=resultsdir pairs",
    )
    ap.add_argument(
        "--times",
        nargs="+",
        type=float,
        default=[1.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        help="target times (us) per panel",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="results/_reports/demo_RMT_report.html",
    )
    args = ap.parse_args()

    tab_buttons = []
    tab_panels = []
    for i, spec in enumerate(args.variants):
        label, _, results_rel = spec.partition("=")
        results_dir = HERE / results_rel
        if not results_dir.is_dir():
            print(f"skip {label}: {results_dir} missing")
            continue
        scan_json = HERE / f"results/_reports/{label}_scan.json"
        # Cap target times to the variant's actual run length so the picker
        # doesn't repeatedly snap to the last frame.
        steps_all = list_vtu_steps(results_dir)
        t_end_us = max(t for _, t in steps_all) * 1e6 if steps_all else 0
        targets = [t for t in args.times if t <= t_end_us + 1e-6]
        if not targets:
            print(f"skip {label}: no requested times within run length {t_end_us:.2f} us")
            continue
        print(
            f"rendering {label}: {len(targets)} panels, t_end={t_end_us:.2f} us, "
            f"scan_json={'found' if scan_json.is_file() else 'absent'}"
        )
        cards_html, vmax, cbar_label = render_variant_panels(label, results_dir, scan_json, targets)
        active = "active" if i == 0 else ""
        tab_buttons.append(
            f'<button class="tab-btn {active}" data-target="tab-{label}">{label}</button>'
        )
        meta = (
            '<div class="meta">'
            f"<b>results dir</b><span>{results_rel}</span>"
            f"<b>panels</b><span>{len(targets)} target times: {targets}</span>"
            f"<b>field plotted</b><span>{cbar_label}</span>"
            f"<b>color scale</b><span>[0, {vmax:.4g}]</span>"
            f"<b>scan source</b><span>{scan_json.name if scan_json.is_file() else 'absent'}</span>"
            "</div>"
        )
        tab_panels.append(
            f'<section class="tab-content {active}" id="tab-{label}">{meta}{cards_html}</section>'
        )

    html = HTML_SHELL.replace("__TAB_BUTTONS__", "\n".join(tab_buttons)).replace(
        "__TAB_PANELS__", "\n".join(tab_panels)
    )

    out_path = HERE / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    print(f"wrote {out_path}  ({len(html) // 1024} kB)")


if __name__ == "__main__":
    main()
