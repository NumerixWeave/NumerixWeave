"""Estimate an apparent elastic wave speed from demo 12 results.

The script uses the written FastDump outputs as a sanity check:

1. infer which z-face is the impacted side from the earliest velocity change,
2. bin the specimen along the launch axis,
3. detect when each bin first departs from the initial launch velocity, and
4. fit a front speed from the bin arrival times.

It also prints theoretical elastic wave speeds from the material parameters:

- axial rod speed: ``sqrt(E / rho)``
- longitudinal bulk wave speed: ``sqrt((lambda + 2 mu) / rho)``
- shear wave speed: ``sqrt(mu / rho)``

Usage:
    uv run python check_elastic_wave_speed.py
    uv run python check_elastic_wave_speed.py --dump-dir results/v_negative_200
    uv run python check_elastic_wave_speed.py --bins 96 --threshold-fraction 0.0025
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import yaml


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate an apparent elastic wave speed from demo 12 FastDump results "
            "and compare it with theoretical elastic wave speeds."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.yaml"),
        help="Path to the demo config file.",
    )
    parser.add_argument(
        "--dump-dir",
        type=Path,
        default=None,
        help="Override the FastDump directory. Defaults to output.directory from config.yaml.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=64,
        help="Number of 1D bins used to track the apparent wave front.",
    )
    parser.add_argument(
        "--threshold-fraction",
        type=float,
        default=5.0e-3,
        help=(
            "Velocity-change threshold as a fraction of the launch speed magnitude. "
            "The default 0.005 corresponds to a 1 m/s threshold for a 200 m/s launch."
        ),
    )
    parser.add_argument(
        "--min-threshold",
        type=float,
        default=1.0,
        help="Minimum absolute velocity-change threshold in m/s.",
    )
    parser.add_argument(
        "--max-fit-fraction",
        type=float,
        default=0.75,
        help=(
            "Only bins up to this fraction of the specimen length are used in the front-speed fit, "
            "to avoid late-time reflected-wave contamination."
        ),
    )
    return parser


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _resolve_dump_dir(config_path: Path, override: Path | None) -> Path:
    if override is not None:
        return override.resolve()

    raw = _load_yaml(config_path)
    configured = Path(raw["output"]["directory"])
    if configured.is_absolute():
        return configured

    candidates = [
        (config_path.parent / configured).resolve(),
        (Path.cwd() / configured).resolve(),
    ]
    for candidate in candidates:
        if (candidate / "manifest.json").exists():
            return candidate
    return candidates[0]


def _launch_axis_and_speed(raw_cfg: dict) -> tuple[int, str, float]:
    bc = raw_cfg.get("boundary_conditions", {})
    initial_velocity = bc.get("initial_velocity", [])
    if not initial_velocity:
        raise ValueError("config.yaml does not define boundary_conditions.initial_velocity")

    iv = initial_velocity[0]
    components = iv.get("components", [])
    if not components:
        raise ValueError("initial_velocity entry has no components")

    axis_name = str(components[0]).lower()
    axis_idx = {"x": 0, "y": 1, "z": 2}[axis_name]
    launch_speed = float(iv["value"])
    return axis_idx, axis_name, launch_speed


def _elastic_wave_speeds(raw_cfg: dict) -> dict[str, float]:
    elastic = raw_cfg["materials"][0]["Elastic"]
    E = float(elastic["E"])
    nu = float(elastic["nu"])
    rho = float(elastic["rho"])

    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    return {
        "rod": math.sqrt(E / rho),
        "longitudinal": math.sqrt((lam + 2.0 * mu) / rho),
        "shear": math.sqrt(mu / rho),
    }


def _load_velocity_component(step_dir: Path, axis_idx: int) -> tuple[float, np.ndarray]:
    meta = json.loads((step_dir / "meta.json").read_text(encoding="utf-8"))
    spec = meta["fields"]["velocity"]
    shape = tuple(spec["shape"])
    dtype = np.dtype(spec["dtype"])
    velocity = np.fromfile(step_dir / "velocity.bin", dtype=dtype).reshape(shape)
    return float(meta["time"]), velocity[:, axis_idx].astype(np.float64)


def _face_masks(coord: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    span = float(coord.max() - coord.min())
    tol = max(1.0e-12, 1.0e-6 * span)
    lo = np.isclose(coord, coord.min(), atol=tol)
    hi = np.isclose(coord, coord.max(), atol=tol)
    return lo, hi


def _bin_means(
    coord_from_impact: np.ndarray, values: np.ndarray, nbins: int
) -> tuple[np.ndarray, np.ndarray]:
    length = float(coord_from_impact.max() - coord_from_impact.min())
    edges = np.linspace(0.0, length, nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    means = np.full(nbins, np.nan, dtype=np.float64)
    for i, (lo, hi) in enumerate(pairwise(edges)):
        mask = (coord_from_impact >= lo) & (
            coord_from_impact <= hi if i == nbins - 1 else coord_from_impact < hi
        )
        if np.any(mask):
            means[i] = float(values[mask].mean())
    return centers, means


def _first_crossing_time(
    times: np.ndarray, signal: np.ndarray, threshold: float, *, impact_bin: bool
) -> float | None:
    finite = np.isfinite(signal)
    if not np.any(finite):
        return None

    first = np.flatnonzero((signal >= threshold) & finite)
    if first.size == 0:
        return None

    idx = int(first[0])
    if idx == 0:
        return 0.0 if impact_bin else float(times[0])

    t0, t1 = float(times[idx - 1]), float(times[idx])
    y0, y1 = float(signal[idx - 1]), float(signal[idx])
    if y1 <= y0:
        return t1
    alpha = (threshold - y0) / (y1 - y0)
    alpha = min(1.0, max(0.0, alpha))
    return t0 + alpha * (t1 - t0)


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    return float(slope), float(intercept), r2


def main() -> int:
    args = _build_parser().parse_args()

    config_path = args.config.resolve()
    raw_cfg = _load_yaml(config_path)
    dump_dir = _resolve_dump_dir(config_path, args.dump_dir)
    manifest_path = dump_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"FastDump manifest not found at {manifest_path}. Run the demo first or pass --dump-dir."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    steps = [int(step) for step in manifest.get("steps", [])]
    if not steps:
        raise RuntimeError(f"No recorded steps found in {manifest_path}")

    axis_idx, axis_name, launch_speed = _launch_axis_and_speed(raw_cfg)
    theory = _elastic_wave_speeds(raw_cfg)

    x0 = np.fromfile(dump_dir / "X0.bin", dtype=np.float32).reshape(-1, 3)
    coord = x0[:, axis_idx].astype(np.float64)
    lo_face, hi_face = _face_masks(coord)

    times: list[float] = []
    traces: list[np.ndarray] = []
    lo_face_mean: list[float] = []
    hi_face_mean: list[float] = []

    for step in steps:
        step_dir = dump_dir / f"step_{step:06d}"
        time, vz = _load_velocity_component(step_dir, axis_idx)
        times.append(time)
        traces.append(vz)
        lo_face_mean.append(float(vz[lo_face].mean()))
        hi_face_mean.append(float(vz[hi_face].mean()))

    times_arr = np.asarray(times, dtype=np.float64)
    lo_face_mean_arr = np.asarray(lo_face_mean, dtype=np.float64)
    hi_face_mean_arr = np.asarray(hi_face_mean, dtype=np.float64)

    probe = min(5, len(times_arr))
    lo_dev = float(np.mean(np.abs(lo_face_mean_arr[:probe] - launch_speed)))
    hi_dev = float(np.mean(np.abs(hi_face_mean_arr[:probe] - launch_speed)))
    impact_is_min = lo_dev >= hi_dev

    if impact_is_min:
        impact_label = f"{axis_name}_min"
        free_label = f"{axis_name}_max"
        coord_from_impact = coord - float(coord.min())
    else:
        impact_label = f"{axis_name}_max"
        free_label = f"{axis_name}_min"
        coord_from_impact = float(coord.max()) - coord

    length = float(coord_from_impact.max())
    threshold = max(float(args.min_threshold), abs(launch_speed) * float(args.threshold_fraction))

    centers: np.ndarray | None = None
    profiles = []
    for vz in traces:
        centers_i, profile = _bin_means(coord_from_impact, vz, int(args.bins))
        centers = centers_i
        profiles.append(profile)
    assert centers is not None
    profiles_arr = np.asarray(profiles, dtype=np.float64)
    change_arr = np.abs(profiles_arr - launch_speed)

    arrival_positions: list[float] = []
    arrival_times: list[float] = []
    max_fit_distance = float(args.max_fit_fraction) * length
    bin_width = float(centers[1] - centers[0]) if centers.size > 1 else length

    for i, pos in enumerate(centers):
        t_cross = _first_crossing_time(times_arr, change_arr[:, i], threshold, impact_bin=i == 0)
        if t_cross is None:
            continue
        if pos <= 0.5 * bin_width:
            # Boundary-controlled bin: useful for reporting, but skip it in the propagation fit.
            continue
        if pos > max_fit_distance:
            continue
        arrival_positions.append(float(pos))
        arrival_times.append(float(t_cross))

    print("Elastic wave-speed sanity check")
    print("-" * 72)
    print(f"dump directory          : {dump_dir}")
    print(f"launch axis             : {axis_name}")
    print(f"launch speed            : {launch_speed:.6f} m/s")
    print(f"detected impact face    : {impact_label}")
    print(f"opposite face           : {free_label}")
    print(f"specimen length         : {length:.6e} m")
    print(f"output steps analysed   : {len(steps)}")
    print(f"bin count               : {int(args.bins)}")
    print(f"front threshold         : {threshold:.6f} m/s")
    print()
    print("Theoretical elastic speeds")
    print(f"  rod/axial             : {theory['rod']:.6f} m/s")
    print(f"  longitudinal bulk     : {theory['longitudinal']:.6f} m/s")
    print(f"  shear                 : {theory['shear']:.6f} m/s")
    print()

    furthest_changed = 0.0
    if np.any(np.isfinite(change_arr[-1])):
        changed_bins = centers[np.isfinite(change_arr[-1]) & (change_arr[-1] >= threshold)]
        if changed_bins.size:
            furthest_changed = float(changed_bins.max())
    print(f"furthest changed bin    : {furthest_changed:.6e} m from impact face")

    if len(arrival_times) < 2:
        print("observed front speed    : unavailable")
        print(
            "reason                 : fewer than two interior bins crossed the threshold; "
            "the front did not propagate far enough for a stable fit."
        )
        return 0

    x = np.asarray(arrival_times, dtype=np.float64)
    y = np.asarray(arrival_positions, dtype=np.float64)
    observed_speed, intercept, r2 = _linear_fit(x, y)

    print(f"observed front speed    : {observed_speed:.6f} m/s")
    print(f"fit intercept           : {intercept:.6e} m")
    print(f"fit R^2                 : {r2:.6f}")
    print(f"relative to rod speed   : {observed_speed / theory['rod']:.6f} x")
    print(f"relative to P-wave speed: {observed_speed / theory['longitudinal']:.6f} x")

    if observed_speed < 0.25 * theory["rod"]:
        print()
        print(
            "warning                : the apparent front speed is far below the elastic rod speed; "
            "this is a strong hint that the demo response is not behaving like a clean elastic wave."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
