"""Demo 31: a Chaboche card (``type: Law``) on one HEX8 under a cyclic strain path.

Writes the cube mesh into the output directory, runs the simulation through
``UnifiedSimManager``, then drives the ticonstit material-point driver along the same
path and compares stress, ``p``, ``X1`` and ``X2`` at every written step:

* ``config.yaml``, explicit dynamics, every node prescribed: uniaxial strain ``e_zz``,
  against ``run_strain_path``;
* ``config_quasi_static.yaml``, implicit quasi-statics on three symmetry planes: uniaxial
  stress with the axial strain ``e_xx`` prescribed, against ``run_uniaxial_stress``; the
  strain (lateral contraction included) is compared too.

Writes ``summary.json`` and ``loop.csv`` (axial strain, axial stress, ``p``) and exits
nonzero when an error exceeds 1e-9 (stress and backstress of the largest stress, ``p`` of
its final value, strain of the largest strain) or when the final step was not written.

Each config writes to its own folder, ``results/<config name>/`` next to this file unless
``--output`` names one. Only the step files this run wrote are compared: files left in the
folder by an earlier run are ignored (and never deleted).

Usage:
    uv run python examples/fem/demos/31_chaboche_cyclic_cube/run.py
    uv run python run.py config_quasi_static.yaml
    uv run python run.py --output /tmp/demo31
    TI_BACKEND=cuda uv run python run.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EDGE = 1.0e-3  # cube edge [m]
TOLERANCE = 1.0e-9


def write_cube(path: Path) -> Path:
    """One HEX8 with node sets ``bottom`` (z = 0), ``top`` (z = EDGE), ``x0``, ``y0`` and
    ``x1`` (x = EDGE)."""
    corners = [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]
    lines = ["*NODE"]
    lines += [
        f"{i + 1}, {x * EDGE!r}, {y * EDGE!r}, {z * EDGE!r}" for i, (x, y, z) in enumerate(corners)
    ]
    lines += ["*ELEMENT, TYPE=C3D8", "1, 1, 2, 3, 4, 5, 6, 7, 8", "*ELSET, ELSET=0", "1"]
    lines += ["*NSET, NSET=bottom", "1, 2, 3, 4", "*NSET, NSET=top", "5, 6, 7, 8"]
    lines += ["*NSET, NSET=x0", "1, 4, 5, 8", "*NSET, NSET=y0", "1, 2, 5, 6"]
    lines += ["*NSET, NSET=x1", "2, 3, 6, 7"]
    path.write_text("\n".join(lines) + "\n")
    return path


def strain_path(raw: dict, times: np.ndarray) -> tuple[np.ndarray, int]:
    """Prescribed tensorial Voigt strain at ``times`` and the axial component: ``e_zz`` from
    the top-face table (uniaxial strain), or ``e_xx`` from the ``x1`` table (uniaxial stress,
    the lateral components left at zero)."""
    for region, comp, axis in (("top", "z", 2), ("x1", "x", 0)):
        for bc in raw["boundary_conditions"]["dirichlet"]:
            if bc["region"] == region and bc["components"] == [comp]:
                t, u = np.array(bc["value"]["table"], dtype=float).T
                eps = np.zeros((times.size, 6))
                eps[:, axis] = np.interp(times, t, u) / EDGE
                return eps, axis
    raise ValueError("no tabular displacement on 'top' (z) or 'x1' (x) in the config")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", default=str(HERE / "config.yaml"))
    parser.add_argument("--output", default=None, help="default: results/<config name>/")
    args = parser.parse_args()

    import taichi as ti

    backend = {"cpu": ti.cpu, "cuda": ti.cuda}.get(os.environ.get("TI_BACKEND", "cpu"), ti.cpu)
    ti.init(arch=backend, default_fp=ti.f64)

    from ticonstit.user_law.driver import run_strain_path, run_uniaxial_stress
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    config_path = Path(args.config)
    if not config_path.is_absolute() and not config_path.exists():
        config_path = HERE / config_path
    output = args.output or HERE / "results" / config_path.stem
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(write_cube(out / "cube.inp"))
    raw["output"]["directory"] = str(out / "fields")
    manager = UnifiedSimManager(config=SimConfig.model_validate(raw))
    started = time.time_ns()
    manager.run()

    integrator = manager.components.fe_operators["mechanical"].integrator
    dt = float(raw["solver"]["time"]["dt"])
    # this run's step files only: a folder reused from an earlier run keeps its old ones
    candidates = sorted((out / "fields").glob("step_*"))
    written = [
        d
        for d in candidates
        if (d / "metadata.npz").exists() and (d / "metadata.npz").stat().st_mtime_ns >= started
    ]
    ignored = len(candidates) - len(written)
    steps = [round(float(np.load(d / "metadata.npz")["time"]) / dt) for d in written]
    n_steps = max(steps)
    time_cfg = raw["solver"]["time"]
    final_step = int(time_cfg.get("n_steps") or round(float(time_cfg["total"]) / dt))
    eps, axis = strain_path(raw, dt * np.arange(n_steps + 1))
    quasi_static = raw["physics"]["mechanics"]["analysis_type"] == "quasi_static"
    if quasi_static:
        # the lateral strains are unknowns of the FE solve and of the driver alike
        reference = run_uniaxial_stress(integrator.resolved, np.diff(eps[:, 0]))
        eps = np.asarray(reference.strain)
    else:
        reference = run_strain_path(integrator.resolved, np.diff(eps, axis=0), dt=dt)
    ref_stress = np.asarray(reference.stress)
    ref_state = np.asarray(reference.state)

    scale = float(np.abs(ref_stress).max())
    strain_scale = float(np.abs(eps).max())
    stress_error = state_p_error = back_error = strain_error = 0.0
    rows = []
    for folder, n in zip(written, steps, strict=True):
        stress = np.load(folder / "stress.npy")[0]
        strain = np.load(folder / "strain.npy")[0]
        p = np.load(folder / "p.npy")[0]
        back = np.concatenate([np.load(folder / "X1.npy")[0], np.load(folder / "X2.npy")[0]], -1)
        stress_error = max(stress_error, float(np.abs(stress - ref_stress[n]).max()) / scale)
        strain_error = max(strain_error, float(np.abs(strain - eps[n]).max()) / strain_scale)
        state_p_error = max(state_p_error, float(np.abs(p - ref_state[n, 0]).max()))
        back_error = max(back_error, float(np.abs(back - ref_state[n, 1:]).max()) / scale)
        rows.append((eps[n, axis], stress[0, axis], p[0]))

    p_scale = float(ref_state[-1, 0])
    summary = {
        "law": integrator.resolved.name,
        "analysis_type": raw["physics"]["mechanics"]["analysis_type"],
        "steps": n_steps,
        "final_step": final_step,
        "written_steps": len(steps),
        "ignored_files_of_earlier_runs": ignored,
        "max_stress_Pa": scale,
        "final_p": p_scale,
        "stress_error_inf": stress_error,
        "p_error_inf": state_p_error / p_scale,
        "backstress_error_inf": back_error,
        "strain_error_inf": strain_error,
        "tolerance": TOLERANCE,
    }
    accepted = n_steps == final_step and all(
        summary[key] <= TOLERANCE
        for key in ("stress_error_inf", "p_error_inf", "backstress_error_inf", "strain_error_inf")
    )
    summary["accepted"] = accepted
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    name = "xx" if axis == 0 else "zz"
    header = f"e_{name},s_{name}_Pa,p"
    np.savetxt(out / "loop.csv", np.array(rows), delimiter=",", header=header)
    print(json.dumps(summary, indent=2))
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())
