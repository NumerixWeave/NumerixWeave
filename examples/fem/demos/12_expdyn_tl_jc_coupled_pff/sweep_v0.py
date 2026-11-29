"""Velocity sweep driver for demo 12 (JC + coupled PFF).

Runs the full demo for 50 microseconds at each impact velocity in
``v0 in {-100, -150, -200, -250, -300} m/s``, writing each run into its
own subfolder of the demo directory and outputting every 1 microsecond.

Each run reinitialises Taichi from scratch in a subprocess so the
runtime is clean between sweeps.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent
BASE_CFG = HERE / "config.yaml"
V0_LIST = [-100.0, -150.0, -200.0, -250.0, -300.0]
TOTAL_TIME = 50.0e-6
OUTPUT_INTERVAL = 1.0e-6
RAMP_T_END = 10.0e-6


def build_config_for(v0: float) -> dict:
    raw = yaml.safe_load(BASE_CFG.read_text(encoding="utf-8"))

    raw["name"] = f"sim03_v_{int(abs(v0))}"

    bcs = raw["boundary_conditions"]
    bcs["initial_velocity"][0]["value"] = float(v0)
    for dbc in bcs["dirichlet"]:
        if dbc.get("field") == "velocity" and dbc.get("region") == "impact_face":
            ramp = dbc["value"]
            ramp["start"] = float(v0)
            ramp["end"] = 0.0
            ramp["t_start"] = 0.0
            ramp["t_end"] = RAMP_T_END

    raw["solver"]["time"]["total"] = TOTAL_TIME

    tag = f"v_neg{int(abs(v0))}"
    out_dir = HERE / "results" / tag
    raw["output"]["directory"] = str(out_dir)
    raw["output"]["mode"] = "time_interval"
    raw["output"]["time_interval"] = OUTPUT_INTERVAL

    debug = raw.get("debug") or {}
    debug["step_diagnostics_csv"] = str(out_dir / "step_diagnostics.csv")
    raw["debug"] = debug
    return raw


def run_one(v0: float) -> int:
    cfg = build_config_for(v0)
    tag = f"v_neg{int(abs(v0))}"
    cfg_path = HERE / f"_sweep_config_{tag}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    log_path = HERE / "results" / tag / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== Running v0 = {v0:+.1f} m/s  (log: {log_path}) ===", flush=True)
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.run(
            ["uv", "run", "python", str(HERE / "run.py"), str(cfg_path)],
            stdout=logf,
            stderr=subprocess.STDOUT,
            cwd=HERE,
            env=env,
            check=False,
        )
    print(f"    exit={proc.returncode}", flush=True)
    return proc.returncode


def main() -> int:
    rc_total = 0
    for v0 in V0_LIST:
        rc = run_one(v0)
        rc_total |= rc
    return rc_total


if __name__ == "__main__":
    sys.exit(main())
