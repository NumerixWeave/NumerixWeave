"""Compute the element_dump.steps list for demo_RMT.

The user spec is "every 1 microsec until t=20 microsec, then every
0.5 microsec until t=40 microsec", which the schema's
``steps: list[int]`` can express directly once the time->step mapping
is known.

This helper computes the mapping from an estimated ``dt`` based on
material properties (E, rho) and the configured CFL factor and prints
the step list as a copy-paste YAML snippet.

Defaults match the WHA material and 0.05 mm mesh in the two demo
configs; pass --dt to override if the actual CFL-derived ``dt`` ends
up different.

Usage:
    uv run python _gen_dump_steps.py
    uv run python _gen_dump_steps.py --dt 4.0e-9
"""

from __future__ import annotations

import argparse
import math


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--E", type=float, default=320e9, help="Young's modulus [Pa]")
    p.add_argument("--rho", type=float, default=14250.0, help="Density [kg/m^3]")
    p.add_argument(
        "--h", type=float, default=5.0e-5, help="Min element edge length [m] (default 0.05 mm)"
    )
    p.add_argument("--cfl", type=float, default=0.4, help="CFL factor")
    p.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Override dt explicitly [s]; bypass the c=sqrt(E/rho) estimate",
    )
    p.add_argument(
        "--t-mid",
        type=float,
        default=20e-6,
        help="Switch-cadence time [s] (1 us cadence below, 0.5 us above)",
    )
    p.add_argument("--t-end", type=float, default=40e-6, help="Final simulation time [s]")
    p.add_argument("--coarse-dt-us", type=float, default=1.0)
    p.add_argument("--fine-dt-us", type=float, default=0.5)
    a = p.parse_args()

    if a.dt is not None:
        dt = float(a.dt)
        c = "(user-supplied)"
    else:
        c = math.sqrt(a.E / a.rho)
        dt = a.cfl * a.h / c

    def step_of(t: float) -> int:
        # Round UP so the dump fires at or just after the time mark --
        # ensures we never silently miss a requested moment.
        return math.ceil(t / dt)

    coarse_dt = a.coarse_dt_us * 1e-6
    fine_dt = a.fine_dt_us * 1e-6

    coarse = [round(k * coarse_dt, 12) for k in range(1, round(a.t_mid / coarse_dt) + 1)]
    fine = [a.t_mid + k * fine_dt for k in range(1, round((a.t_end - a.t_mid) / fine_dt) + 1)]
    times = coarse + fine

    steps = sorted({step_of(t) for t in times})

    print(f"# dt estimate: {dt:.3e} s  (c={c} m/s, h={a.h} m, CFL={a.cfl})")
    print(
        f"# {len(steps)} dump steps spanning t = [{times[0] * 1e6:.2f}, {times[-1] * 1e6:.2f}] µs"
    )
    print("# Paste under output.element_dump.steps in the YAML:")
    # Break into rows of ~10 for readability.
    print("    steps:")
    chunk_size = 10
    for i in range(0, len(steps), chunk_size):
        chunk = steps[i : i + chunk_size]
        prefix = "      [" if i == 0 else "       "
        suffix = "]" if i + chunk_size >= len(steps) else ","
        print(prefix + ", ".join(str(s) for s in chunk) + suffix)
    # Also print as a single line for easy copy/paste into YAML inline:
    print("# inline form:")
    print("    steps: [" + ", ".join(str(s) for s in steps) + "]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
