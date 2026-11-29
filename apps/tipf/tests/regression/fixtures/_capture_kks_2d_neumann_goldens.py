"""One-shot golden-trajectory capture for the KKS 2-D Neumann regression goldens.

Invoked **manually** (not as a pytest test) to regenerate the NPZ goldens
``kks_2d_neumann_golden_01a.npz`` / ``kks_2d_neumann_golden_02a.npz`` in this
directory, consumed by ``tests/regression/models/test_kks_model.py``. Same
subprocess-per-config pattern as the tests so each interpreter gets a fresh
``ti.init``.

The goldens are captured from the current ``tipf.Models.kks.KKSModel`` with an
injected uniform-Neumann ``phis``/``c`` ``BoundaryPlan`` (the construction path
the test drives); see ``tests/regression/evidence/kks_2d_neumann_species_balance.md``.

This script produces two shrunk-config trajectories -- ``..._01a.npz`` (CASE_2,
gamma_12 = 1.0; mirrors demo 01a) and ``..._02a.npz`` (CASE_5, gamma_12 = 3.0;
mirrors demo 02a) -- each after ``N_STEPS`` steps on a tiny CI-friendly grid,
and prints the global species balance of each run.

Usage
-----
    PYTHONPATH=apps/tipf/src:libs/ticonstit/src:libs/tisolvers/src:libs/tiprpo/src \\
      uv run python apps/tipf/tests/regression/fixtures/_capture_kks_2d_neumann_goldens.py

``*.npz`` is gitignored at the workspace root; regenerated goldens must be
force-added (``git add -f``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent
N_STEPS = 8  # tiny -- keeps each NPZ well under ~100 KB and runs in seconds


def _base_config() -> dict:
    """Shared tiny 3-phase / 1-species neumann config (kept in lock-step with
    ``tests/regression/models/test_kks_model.py``)."""
    return {
        "time_step": 1.0e-9,
        "number_of_steps": N_STEPS,
        "showFrameFrequency": N_STEPS + 1,  # never dump intermediate
        "space_step": 1.0e-9,
        "number_of_cells_in_the_interface": 4,
        "dimensions": 2,
        "time_factor": 1.0e-5,
        "length_factor": 1.0e-9,
        "energy_factor": 1.0e9,
        "interface_energy_12": 1.0,
        "interface_energy_13": 1.0,
        "interface_energy_23": 1.0,
        "mobility_12": 1.0e-14,
        "mobility_13": 1.0e-12,
        "mobility_23": 1.0e-12,
        "gas_constant": 8.31446,
        "molar_volume": 1.0e-5,
        "diffusion_phase_1_species_11": 1.0e-12,
        "diffusion_phase_2_species_11": 1.0e-12,
        "diffusion_phase_3_species_11": 1.0e-10,
        "solvent_melting_temp": 1000.0,
        "number_of_phases": 3,
        "number_of_species": 1,
        "slope_phase_1_specie_1": -10000.0,
        "slope_phase_2_specie_1": -10000.0,
        "slope_phase_3_specie_1": -105.0,
        "Newton_solve_iterations": 100,
        "Newton_norm_tolarence": 1.0e-6,  # upstream typo: legacy YAML key
        "Newton_res_tolarence": 1.0e-6,  # upstream typo: legacy YAML key
        "stencil": 3,
        "Antitrapping_correction_phases_12": 0,
        "Antitrapping_correction_phases_13": 1,
        "Antitrapping_correction_phases_23": 1,
        "Mobility_correction_phases_12": 0,
        "Mobility_correction_phases_13": 1,
        "Mobility_correction_phases_23": 1,
        "Boundary_conditions": "neumann",
        "folder_path": "_kks_2d_neumann_golden",
    }


def config_01a() -> dict:
    """Shrunk demo 01a: 3-phase liquid layer in GB (CASE_2), 24x12 grid."""
    cfg = _base_config()
    cfg["Initialization_case"] = "CASE_2"
    cfg["physical_domain"] = (23.0e-9, 11.0e-9)  # 24 x 12
    return cfg


def config_02a() -> dict:
    """Shrunk demo 02a: 3-phase grooving (CASE_5) with gamma_12 = 3.0, 30x12 grid."""
    cfg = _base_config()
    cfg["Initialization_case"] = "CASE_5"
    cfg["interface_energy_12"] = 3.0  # solid-solid asymmetry (the 02a distinctive)
    cfg["physical_domain"] = (29.0e-9, 11.0e-9)  # 30 x 12
    return cfg


# --------------------------------------------------------------------------- #
# Worker: run the current KKSModel in a subprocess (fresh ti.init). This is the
# exact class + construction path (injected uniform-Neumann phis/c plan) that
# the consuming regression tests drive, so
# the captured golden is what they compare against.
# --------------------------------------------------------------------------- #
WORKER = textwrap.dedent(
    """
    import json
    import os
    import sys
    from pathlib import Path

    import numpy as np
    import taichi as ti
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    cfg = json.loads(os.environ["GP_CFG"])
    cfg["physical_domain"] = tuple(cfg["physical_domain"])
    sys.path.insert(0, os.environ["GP_SRC"])

    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig, FieldBCConfig
    from tipf.grid import grid_2D
    from tipf.Models.kks import KKSModel
    from tipf.Models.registry import BoundaryFieldSpec

    folder_path = os.environ["GP_OUTDIR"]
    os.makedirs(folder_path, exist_ok=True)
    if not folder_path.endswith(os.sep):
        folder_path = folder_path + os.sep

    grid = grid_2D(cfg)
    specs = (BoundaryFieldSpec("phis", 3), BoundaryFieldSpec("c", 1))
    plan = BoundaryPlan.compile(
        BCConfig(fields={s.name: FieldBCConfig.uniform("neumann", 2) for s in specs}),
        specs, grid, ti.f64,
    )
    sim = KKSModel(cfg, grid, folder_path, dtype=ti.f64, boundary_plan=plan)
    S0 = float(sim.c.to_numpy().sum())
    for _ in range(int(os.environ["GP_NSTEPS"])):
        sim.compute_primary_terms(); ti.sync()
        sim.compute_phi_rate();      ti.sync()
        sim.advance_phi();           ti.sync()
        sim.compute_c();             ti.sync()

    Sf = float(sim.c.to_numpy().sum())
    print("BALANCE:" + json.dumps({"S0": S0, "Sf": Sf,
        "residual": abs(Sf - S0) / abs(S0)}))
    np.savez(os.environ["GP_OUT_NPZ"], phis=sim.phis.to_numpy(), c=sim.c.to_numpy())
    """
)


def _run_worker(env: dict[str, str]) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", WORKER],
        env={**os.environ, **env},
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print("STDOUT:\n", proc.stdout)
        print("STDERR:\n", proc.stderr)
        raise SystemExit(proc.returncode)
    for line in proc.stdout.splitlines():
        if line.startswith("BALANCE:"):
            print("  species balance:", line[len("BALANCE:") :])


def main() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    # apps/tipf/tests/regression/fixtures -> apps/tipf/src
    src_dir = FIXTURE_DIR.parents[2] / "src"

    with tempfile.TemporaryDirectory() as tmp:
        for name, cfg in (("01a", config_01a()), ("02a", config_02a())):
            out_npz = FIXTURE_DIR / f"kks_2d_neumann_golden_{name}.npz"
            _run_worker(
                {
                    "GP_CFG": json.dumps(cfg),
                    "GP_SRC": str(src_dir),
                    "GP_OUTDIR": str(Path(tmp) / f"out_{name}"),
                    "GP_NSTEPS": str(N_STEPS),
                    "GP_OUT_NPZ": str(out_npz),
                }
            )
            print(f"wrote {out_npz}")


if __name__ == "__main__":
    main()
