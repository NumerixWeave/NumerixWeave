"""Crack map, ASB count and outer-surface velocity of demo fem/26 (Zhang et al. 2023 sec. 4.3).

Reads ``<results>/outer_surface_velocity.csv`` (written by ``run.py``) and the last field
frame of the run's raw dump (``X0.bin`` + ``step_*/*.bin``; or ``--step``), and reports:

* the pullback of the outer-surface radial velocity (spall signature, paper ~0.33 us) and the
  time the five probe traces bifurcate (ASB signature, paper ~3.3 us);
* the spall plane: per angular bin the reference radius of the maximum spall damage, as a
  fraction of the wall (paper: mid-thickness);
* the ASB count: peaks of the shear damage ``d_s`` along a circle near the inner surface of the
  main body whose prominence is at least ``ASB_PROMINENCE``, per quarter (paper Table 2: 18 per
  quarter, spacing 0.2 mm). A band on a damaged background still counts, so the median ``d_s``
  and the fraction of the circle above 0.5 are reported beside the count. The circle is taken
  on the lowest z plane and, when the mesh has three or more z levels, on the middle plane too;
* ``crack_map.png``: the combined damage ``d = 1 - (1 - d_t)(1 - d_s)`` with ``d > 0.9``
  removed, as in Fig. 9(a), plus the two damage fields (Fig. 9(c), (d)).

Writes ``summary.json`` next to the CSV. Usage::

    uv run python postprocess.py results/demo26_zhang2023_shell_quick
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

R_INNER, R_OUTER = 1.75e-3, 2.5e-3
CSV_NAME = "outer_surface_velocity.csv"
# Minimum prominence of a d_s peak to count as a band: well above the ripple of an element-sized
# mesh and well below a developed band (d_s ~ 1) on a background of up to ~0.7.
ASB_PROMINENCE = 0.2


def load_frame(results: Path, step: int | None = None) -> dict | None:
    """Reference coordinates and the nodal fields of one dump step (default: the last)."""
    manifest = results / "manifest.json"
    if not manifest.exists():
        return None
    meta = json.loads(manifest.read_text())
    steps = meta.get("steps") or []
    if not steps:
        return None
    step = steps[-1] if step is None else step
    step_dir = results / f"step_{step:06d}"
    fields = json.loads((step_dir / "meta.json").read_text())
    # A results copy can hold the manifest and step metadata without the binary payloads
    # (a fetch that skips the field files): no frame then.
    payloads = [results / "X0.bin", *(step_dir / f"{name}.bin" for name in fields["fields"])]
    missing = [p.name for p in payloads if not p.exists()]
    if missing:
        print(f"no field frame at step {step}: missing {', '.join(missing)}")
        return None
    out = {"step": step, "time": fields.get("time")}
    out["X"] = np.fromfile(results / "X0.bin", dtype="<f4").reshape(-1, 3).astype(np.float64)
    for name, info in fields["fields"].items():
        dtype = np.dtype(info.get("dtype", "float32")).newbyteorder("<")
        out[name] = np.fromfile(step_dir / f"{name}.bin", dtype=dtype).reshape(info["shape"])
    return out


def velocity_features(csv_path: Path, window: float = 0.15e-6, hold: float = 0.3e-6) -> dict:
    """Pullback and bifurcation of the outer-surface radial velocity.

    Arrival: the mean first exceeds 20 % of its maximum. Plateau: the maximum of the mean within
    ``window`` after the arrival; pullback minimum: the minimum within ``window`` after that
    (the spall signature). Bifurcation: the first time after which the probes' relative spread
    stays above 5 % for ``hold`` (the ASB signature, paper ~3.3 us).
    """
    d = np.genfromtxt(csv_path, delimiter=",", names=True)
    t = d["t_s"]
    cols = [n for n in d.dtype.names if n.startswith("v_r_node")]
    v = np.stack([d[c] for c in cols], axis=1)
    finite = np.isfinite(v).all(axis=1)  # a diverged run leaves NaN rows at the end
    t, v, d = t[finite], v[finite], d[finite]
    mean = v.mean(axis=1)
    i_arr = int(np.argmax(mean > 0.2 * mean.max()))
    in_win = np.flatnonzero((t >= t[i_arr]) & (t <= t[i_arr] + window))
    i_pk = int(in_win[np.argmax(mean[in_win])])
    after = np.flatnonzero((t > t[i_pk]) & (t <= t[i_pk] + window))
    i_min = int(after[np.argmin(mean[after])]) if after.size else i_pk
    spread = v.std(axis=1) / np.maximum(np.abs(mean), 1.0)
    wide = spread > 0.05
    t_bif = None
    for k in np.flatnonzero(wide & (t > t[i_min])):
        span = (t >= t[k]) & (t <= t[k] + hold)
        if t[k] + hold <= t[-1] and wide[span].all():
            t_bif = float(t[k])
            break
    return {
        "t_arrival_s": float(t[i_arr]),
        "t_plateau_s": float(t[i_pk]),
        "v_plateau_m_s": float(mean[i_pk]),
        "t_pullback_min_s": float(t[i_min]),
        "v_pullback_min_m_s": float(mean[i_min]),
        "pullback_dv_m_s": float(mean[i_pk] - mean[i_min]),
        "t_bifurcation_s": t_bif,
        "v_final_mean_m_s": float(mean[-1]),
        "t_last_finite_s": float(t[-1]),
        "nonfinite_rows": int((~finite).sum()),
        "d_t_max": float(d["d_t_max"].max()),
        "d_s_max": float(d["d_s_max"].max()),
        "t_first_spall_damage_s": float(t[np.argmax(d["d_t_max"] > 0.1)])
        if d["d_t_max"].max() > 0.1
        else None,
    }


def _peak_prominences(x: np.ndarray) -> list[tuple[int, float]]:
    """Local maxima of ``x`` with their prominence (the usual topographic definition).

    A plateau counts once, at its middle sample. The prominence is the height above the higher of
    the two lowest points reached before a strictly higher sample (or the end of the array) on
    each side.
    """
    out = []
    n = x.size
    i = 1
    while i < n - 1:
        if x[i] > x[i - 1]:
            j = i
            while j < n - 1 and x[j + 1] == x[i]:
                j += 1
            if j < n - 1 and x[j + 1] < x[i]:
                mid = (i + j) // 2
                left = x[i]
                for k in range(i - 1, -1, -1):
                    if x[k] > x[i]:
                        break
                    left = min(left, x[k])
                right = x[i]
                for k in range(j + 1, n):
                    if x[k] > x[i]:
                        break
                    right = min(right, x[k])
                out.append((mid, float(x[i] - max(left, right))))
            i = j + 1
        else:
            i += 1
    return out


def count_bands(ring_d_s: np.ndarray, prominence: float = ASB_PROMINENCE) -> float:
    """Shear bands along a quarter ring: peaks of ``d_s`` with prominence >= ``prominence``.

    ``ring_d_s`` is ordered by theta from one symmetry plane to the other. The quarter is
    continued by mirroring across both planes before the prominence is measured, so a band
    straddling a plane is not cut in two. A peak sitting on a plane is half a band of the full
    ring and counts 0.5; every other peak counts 1. A flat ring has no peaks (count 0).
    """
    x = np.asarray(ring_d_s, dtype=np.float64).reshape(-1)
    n = x.size
    if n < 2:
        return 0.0
    ext = np.concatenate([x[:0:-1], x, x[-2::-1]])
    total = 0.0
    for idx, prom in _peak_prominences(ext):
        if prom >= prominence and n - 1 <= idx <= 2 * (n - 1):
            pos = idx - (n - 1)
            total += 0.5 if pos in (0, n - 1) else 1.0
    return total


def _ring_summary(d_s_ring: np.ndarray) -> tuple[float, float, float]:
    """Band count, median ``d_s`` (background) and fraction of the ring above 0.5."""
    return (
        count_bands(d_s_ring),
        float(np.median(d_s_ring)) if d_s_ring.size else float("nan"),
        float(np.mean(d_s_ring > 0.5)) if d_s_ring.size else float("nan"),
    )


def damage_features(frame: dict, n_bins: int = 90) -> tuple[dict, dict]:
    """Spall-plane depth per angular bin and the ASB count near the inner surface.

    The band count is ``count_bands`` of the ring (half-bands on the symmetry planes included).
    """
    X = frame["X"]
    u = frame.get("displacement")
    d_t = np.asarray(frame["phi_spall"], dtype=np.float64).reshape(-1)
    d_s = np.asarray(frame["phi_shear"], dtype=np.float64).reshape(-1)
    d = 1.0 - (1.0 - d_t) * (1.0 - d_s)
    r = np.hypot(X[:, 0], X[:, 1])
    th = np.arctan2(X[:, 1], X[:, 0])
    depth = (r - R_INNER) / (R_OUTER - R_INNER)
    lower = np.isclose(X[:, 2], X[:, 2].min())
    bins = np.linspace(0.0, 0.5 * np.pi, n_bins + 1)
    planes = []
    for a, b in itertools.pairwise(bins):
        sel = lower & (th >= a) & (th < b)
        if sel.any() and d_t[sel].max() > 0.5:
            planes.append(float(depth[sel][np.argmax(d_t[sel])]))
    # ASB count: peaks of d_s along the node circle nearest 10 % of the wall from the inner
    # surface (inside the main body, below the spall plane), on the lowest z plane and, with
    # three or more z levels, on the middle one.
    z_levels = np.unique(np.round(X[:, 2], 9))
    z_planes = {"": lower}
    if z_levels.size >= 3:
        z_mid = z_levels[np.argmin(np.abs(z_levels - 0.5 * (z_levels[0] + z_levels[-1])))]
        z_planes["_mid_z"] = np.isclose(X[:, 2], z_mid, atol=1e-9)
    ring_stats = {}
    for suffix, plane in z_planes.items():
        levels = np.unique(np.round(depth[plane], 6))
        level = levels[np.argmin(np.abs(levels - 0.1))]
        ring = plane & np.isclose(depth, level, atol=1e-6)
        order = np.argsort(th[ring])
        ring_stats[suffix] = (ring, order, *_ring_summary(d_s[ring][order]))
    ring, order, n_bands, background, fraction = ring_stats[""]
    arc_now = None
    if u is not None and n_bands:
        x = X[ring][order] + np.asarray(u)[ring][order]
        arc_now = float(np.hypot(x[:, 0], x[:, 1]).mean() * 0.5 * np.pi / n_bands)
    feats = {
        "step": frame["step"],
        "time_s": frame["time"],
        "spall_bins_damaged": len(planes),
        "spall_bins_total": n_bins,
        "spall_plane_depth_mean": float(np.mean(planes)) if planes else None,
        "spall_plane_depth_std": float(np.std(planes)) if planes else None,
        "asb_bands_per_quarter": n_bands,
        "asb_prominence_threshold": ASB_PROMINENCE,
        "asb_background_ds_median": background,
        "asb_fraction_ds_gt_0p5": fraction,
        "asb_spacing_current_m": arc_now,
        "d_comb_max": float(d.max()),
        "fraction_nodes_d_gt_0p9": float((d > 0.9).mean()),
    }
    for suffix, (_, _, n_mid, bg_mid, frac_mid) in ring_stats.items():
        if suffix:
            feats[f"asb_bands_per_quarter{suffix}"] = n_mid
            feats[f"asb_background_ds_median{suffix}"] = bg_mid
            feats[f"asb_fraction_ds_gt_0p5{suffix}"] = frac_mid
    return feats, {"X": X, "u": u, "d": d, "d_t": d_t, "d_s": d_s, "lower": lower}


def plot(results: Path, fields: dict) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    X, u, low = fields["X"], fields["u"], fields["lower"]
    x = X + (u if u is not None else 0.0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    keep = low & (fields["d"] <= 0.9)
    panels = [
        (axes[0], keep, fields["d"], "combined d (d > 0.9 removed)"),
        (axes[1], low, fields["d_t"], "spall damage d_t"),
        (axes[2], low, fields["d_s"], "ASB damage d_s"),
    ]
    for ax, sel, val, title in panels:
        sc = ax.scatter(
            x[sel, 0] * 1e3, x[sel, 1] * 1e3, c=val[sel], s=0.5, vmin=0, vmax=1, cmap="jet"
        )
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x [mm]")
    axes[0].set_ylabel("y [mm]")
    fig.colorbar(sc, ax=axes, shrink=0.8)
    out = results / "crack_map.png"
    fig.savefig(out, dpi=150)
    return out


def plot_velocity(results: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    d = np.genfromtxt(results / CSV_NAME, delimiter=",", names=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in (n for n in d.dtype.names if n.startswith("v_r_node")):
        ax.plot(d["t_s"] * 1e6, d[c], lw=0.8)
    ax.set_xlabel("t [us]")
    ax.set_ylabel("outer-surface radial velocity [m/s]")
    ax.set_title("five outer-surface points (cf. Fig. 13)")
    fig.tight_layout()
    out = results / "outer_surface_velocity.png"
    fig.savefig(out, dpi=150)
    return out


def summarize(results: Path, step: int | None = None, plots: bool = True) -> dict:
    """Velocity and damage features of a run directory; writes ``summary.json`` (and plots)."""
    summary: dict = {"paper": {"t_spall_us": 0.33, "t_asb_init_us": 3.72, "asb_per_quarter": 18}}
    if (results / CSV_NAME).exists():
        summary["velocity"] = velocity_features(results / CSV_NAME)
        if plots:
            plot_velocity(results)
    frame = load_frame(results, step)
    if frame is not None:
        summary["damage"], fields = damage_features(frame)
        if plots:
            out = plot(results, fields)
            if out is not None:
                print(f"crack map: {out}")
    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", type=Path)
    p.add_argument("--step", type=int, default=None, help="dump step (default: the last)")
    a = p.parse_args()
    print(json.dumps(summarize(a.results, a.step), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
