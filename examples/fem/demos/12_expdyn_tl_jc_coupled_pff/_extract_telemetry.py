"""Extract time-series telemetry from a demo 12 FastDump result directory.

Reads the manifest + per-step bin files and writes a JSON with:
  - time, dt, step
  - max/mean phase_field, fraction of nodes with phi > 0.95
  - max von Mises stress, max peeq, max temperature

The JSON is consumed by the demo 12 slide-deck generator. Pure numpy,
no Taichi, no SPR — fast.

Usage:
    uv run python _extract_telemetry.py <result_dir> [--out telemetry.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _voigt_to_vonmises(s: np.ndarray) -> np.ndarray:
    """s: (..., 6) Voigt [sxx, syy, szz, syz, sxz, sxy] -> von Mises (..., )."""
    sxx, syy, szz = s[..., 0], s[..., 1], s[..., 2]
    syz, sxz, sxy = s[..., 3], s[..., 4], s[..., 5]
    j2 = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (
        syz * syz + sxz * sxz + sxy * sxy
    )
    return np.sqrt(j2)


def _read_bin(path: Path, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.dtype(dtype))
    return arr.reshape(shape)


def extract(result_dir: Path) -> dict:
    manifest = json.loads((result_dir / "manifest.json").read_text())
    Np = int(manifest["Np"])
    Ne = int(manifest["Ne"])
    nGP = int(manifest["nGP"])
    step_ids = list(manifest["steps"])

    times: list[float] = []
    dts: list[float] = []
    pf_max: list[float] = []
    pf_mean: list[float] = []
    pf_frac_high: list[float] = []  # fraction of nodes with phi > 0.95
    vm_max: list[float] = []
    peeq_max: list[float] = []
    temp_max: list[float] = []

    for sid in step_ids:
        sdir = result_dir / f"step_{int(sid):06d}"
        meta = json.loads((sdir / "meta.json").read_text())
        f = meta["fields"]
        times.append(float(meta["time"]))
        dts.append(float(meta["dt"]))

        phi = _read_bin(
            sdir / "phase_field.bin", tuple(f["phase_field"]["shape"]), f["phase_field"]["dtype"]
        )
        pf_max.append(float(phi.max()))
        pf_mean.append(float(phi.mean()))
        pf_frac_high.append(float((phi > 0.95).sum()) / Np)

        stress = _read_bin(sdir / "stress.bin", tuple(f["stress"]["shape"]), f["stress"]["dtype"])
        # average across GPs (nGP=1 here but generic)
        vm = _voigt_to_vonmises(stress)
        vm_max.append(float(vm.max()))

        peeq = _read_bin(sdir / "peeq.bin", tuple(f["peeq"]["shape"]), f["peeq"]["dtype"])
        peeq_max.append(float(peeq.max()))

        T = _read_bin(
            sdir / "temperature.bin", tuple(f["temperature"]["shape"]), f["temperature"]["dtype"]
        )
        temp_max.append(float(T.max()))

    return {
        "Np": Np,
        "Ne": Ne,
        "nGP": nGP,
        "n_snapshots": len(step_ids),
        "step": [int(s) for s in step_ids],
        "time": times,
        "dt": dts,
        "phase_field_max": pf_max,
        "phase_field_mean": pf_mean,
        "phase_field_frac_above_0p95": pf_frac_high,
        "von_mises_max": vm_max,
        "peeq_max": peeq_max,
        "temperature_max": temp_max,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("result_dir", type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    result_dir = args.result_dir.resolve()
    out = args.out or (result_dir / "telemetry.json")
    data = extract(result_dir)
    out.write_text(json.dumps(data, indent=2))
    print(
        f"Wrote {out} ({data['n_snapshots']} snapshots, "
        f"PF_max final={data['phase_field_max'][-1]:.4f}, "
        f"σVM_peak={max(data['von_mises_max']):.3e} Pa, "
        f"peeq_peak={max(data['peeq_max']):.4f}, "
        f"T_peak={max(data['temperature_max']):.1f} K)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
