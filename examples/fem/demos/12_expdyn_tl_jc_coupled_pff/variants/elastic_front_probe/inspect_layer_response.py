"""Inspect the first few z-layers for the elastic front-probe variant.

This script is meant to answer a very specific question: does the stopping wave
from the impacted face propagate cleanly into the first interior layers, or does
it appear to stall between the first and second layers?
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Report first-arrival times and velocity traces for the first few z-layers."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.yaml"),
        help="Path to the variant config file.",
    )
    parser.add_argument(
        "--dump-dir",
        type=Path,
        default=None,
        help="Override the FastDump directory. Defaults to output.directory from config.yaml.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=6,
        help="How many layers from the impact face to report.",
    )
    parser.add_argument(
        "--threshold-fraction",
        type=float,
        default=5.0e-3,
        help="Arrival threshold as a fraction of the launch-speed magnitude.",
    )
    parser.add_argument(
        "--min-threshold",
        type=float,
        default=1.0,
        help="Minimum absolute arrival threshold in m/s.",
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
    return (config_path.parent / configured).resolve()


def _elastic_pwave_speed(raw_cfg: dict) -> float:
    elastic = raw_cfg["materials"][0]["Elastic"]
    E = float(elastic["E"])
    nu = float(elastic["nu"])
    rho = float(elastic["rho"])
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return math.sqrt((lam + 2.0 * mu) / rho)


def _launch_axis_and_speed(raw_cfg: dict) -> tuple[int, str, float]:
    iv = raw_cfg["boundary_conditions"]["initial_velocity"][0]
    axis_name = str(iv["components"][0]).lower()
    axis_idx = {"x": 0, "y": 1, "z": 2}[axis_name]
    return axis_idx, axis_name, float(iv["value"])


def _load_velocity(step_dir: Path, axis_idx: int) -> tuple[float, np.ndarray]:
    meta = json.loads((step_dir / "meta.json").read_text(encoding="utf-8"))
    spec = meta["fields"]["velocity"]
    shape = tuple(spec["shape"])
    dtype = np.dtype(spec["dtype"])
    velocity = np.fromfile(step_dir / "velocity.bin", dtype=dtype).reshape(shape)
    return float(meta["time"]), velocity[:, axis_idx].astype(np.float64)


def _first_crossing_time(
    times: np.ndarray, signal: np.ndarray, threshold: float, initial_value: float
) -> float | None:
    delta = np.abs(signal - initial_value)
    hits = np.flatnonzero(delta >= threshold)
    if hits.size == 0:
        return None
    idx = int(hits[0])
    if idx == 0:
        return float(times[0])
    t0, t1 = float(times[idx - 1]), float(times[idx])
    y0, y1 = float(delta[idx - 1]), float(delta[idx])
    if y1 <= y0:
        return t1
    alpha = (threshold - y0) / (y1 - y0)
    alpha = min(1.0, max(0.0, alpha))
    return t0 + alpha * (t1 - t0)


def main() -> int:
    args = _build_parser().parse_args()

    config_path = args.config.resolve()
    raw_cfg = _load_yaml(config_path)
    dump_dir = _resolve_dump_dir(config_path, args.dump_dir)
    manifest = json.loads((dump_dir / "manifest.json").read_text(encoding="utf-8"))
    steps = [int(step) for step in manifest.get("steps", [])]
    if not steps:
        raise RuntimeError(f"No recorded steps found in {dump_dir / 'manifest.json'}")

    axis_idx, axis_name, launch_speed = _launch_axis_and_speed(raw_cfg)
    cp = _elastic_pwave_speed(raw_cfg)

    x0 = np.fromfile(dump_dir / "X0.bin", dtype=np.float32).reshape(-1, 3)
    coord = x0[:, axis_idx].astype(np.float64)
    unique_levels = np.unique(np.round(coord, 12))

    # Detect impacted side from earliest deviation.
    probe_steps = steps[: min(5, len(steps))]
    lo_mask = np.isclose(coord, unique_levels.min(), atol=1.0e-12)
    hi_mask = np.isclose(coord, unique_levels.max(), atol=1.0e-12)
    lo_dev = 0.0
    hi_dev = 0.0
    traces = []
    times = []
    for step in steps:
        t, vz = _load_velocity(dump_dir / f"step_{step:06d}", axis_idx)
        times.append(t)
        traces.append(vz)
        if step in probe_steps:
            lo_dev += abs(float(vz[lo_mask].mean()) - launch_speed)
            hi_dev += abs(float(vz[hi_mask].mean()) - launch_speed)

    impact_is_min = lo_dev >= hi_dev
    levels = unique_levels if impact_is_min else unique_levels[::-1]
    levels = levels[: int(args.layers)]

    times_arr = np.asarray(times, dtype=np.float64)
    traces_arr = np.asarray(traces, dtype=np.float64)
    threshold = max(float(args.min_threshold), abs(launch_speed) * float(args.threshold_fraction))

    print("Elastic front-probe layer inspection")
    print("-" * 72)
    print(f"dump directory        : {dump_dir}")
    print(f"launch axis           : {axis_name}")
    print(f"launch speed          : {launch_speed:.6f} m/s")
    print(f"detected impact side  : {axis_name}_{'min' if impact_is_min else 'max'}")
    print(f"theoretical c_p       : {cp:.6f} m/s")
    print(f"arrival threshold     : {threshold:.6f} m/s")
    print()
    print("layer  z_from_impact [m]   first-arrival [us]   expected [us]   ratio")

    impact_coord = float(levels[0])
    for layer_idx, level in enumerate(levels):
        mask = np.isclose(coord, level, atol=1.0e-12)
        layer_trace = traces_arr[:, mask].mean(axis=1)
        arrival = _first_crossing_time(times_arr, layer_trace, threshold, launch_speed)
        z_from_impact = abs(float(level) - impact_coord)
        expected = z_from_impact / cp if cp > 0.0 else float("nan")
        if arrival is None:
            arrival_us = "n/a"
            ratio = "n/a"
        else:
            arrival_us = f"{arrival * 1.0e6:12.6f}"
            ratio_val = arrival / expected if expected > 0.0 else float("nan")
            ratio = f"{ratio_val:7.3f}" if math.isfinite(ratio_val) else "   n/a"
        expected_us = f"{expected * 1.0e6:10.6f}" if expected > 0.0 else "  0.000000"
        print(
            f"{layer_idx:>3}   {z_from_impact:>16.9e}   {arrival_us:>16}   {expected_us:>12}   {ratio}"
        )

    print()
    print("Early written steps (layer-mean velocity, m/s)")
    preview_steps = min(6, len(steps))
    for row_idx in range(preview_steps):
        layer_means = []
        for level in levels:
            mask = np.isclose(coord, level, atol=1.0e-12)
            layer_means.append(float(traces_arr[row_idx, mask].mean()))
        pretty = ", ".join(f"L{i}={v:8.3f}" for i, v in enumerate(layer_means))
        print(f"  step {steps[row_idx]:>4}  t={times_arr[row_idx] * 1.0e6:8.4f} us  {pretty}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
