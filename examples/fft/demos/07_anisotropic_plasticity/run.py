"""Run the supported CPU-f64, two-phase Hill48 FFT workflow.

This driver configures the existing manager and measures its committed output.
It contains no constitutive equations or iterative solver implementation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def run_anisotropic_fft_demo(output: Path) -> dict:
    """Run after the caller initializes Taichi; return measured acceptance data."""
    from tifft.Sim_managers.config.schema import SimConfig
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    config_path = Path(__file__).with_name("config.yaml")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    phases = np.zeros((2, 2, 2), dtype=np.int32)
    phases.reshape(-1)[1::2] = 1
    np.savez(output / "phases.npz", phase=phases)
    raw["microstructure"]["params"]["path"] = str(output / "phases.npz")
    raw["output"]["directory"] = str(output / "fields")
    config = SimConfig.model_validate(raw)
    manager = UnifiedSimManager(config=config)
    results = manager.run()
    data = manager._bridge.sim_data
    strain = data.strain.to_numpy()
    stress = data.stress_t.to_numpy().reshape((*phases.shape, 3, 3))
    peeq = data.peeq_t.to_numpy().reshape(phases.shape)
    target = np.zeros((3, 3))
    coordinates = {
        "eps_xx": (0, 0),
        "eps_yy": (1, 1),
        "eps_zz": (2, 2),
        "eps_xy": (0, 1),
        "eps_yz": (1, 2),
        "eps_zx": (2, 0),
    }
    for component in raw["loading"]["components"]:
        i, j = coordinates[component["field"]]
        target[i, j] = target[j, i] = float(component["value"])
    mechanical = results[-1].diagnostics["mech"]
    macro_error = float(np.max(np.abs(strain.mean(axis=(0, 1, 2)) - target)))
    finite = bool(
        np.isfinite(stress).all() and np.isfinite(strain).all() and np.isfinite(peeq).all()
    )
    report = {
        "backend": "cpu",
        "dtype": "f64",
        "criterion": "hill48",
        "behaviour_types": [type(manager.materials[i]).__name__ for i in (0, 1)],
        "criterion_types": [type(manager.materials[i].criterion).__name__ for i in (0, 1)],
        "material_ids": [domain.mat_id for domain in manager._bridge.domain_manager.domains],
        "converged": bool(mechanical["converged"]),
        "residual": float(mechanical["residual"]),
        "macro_strain_max_abs_error": macro_error,
        "peeq_max": float(np.max(peeq)),
        "phase_mean_stresses": [stress[phases == i].mean(axis=0).tolist() for i in (0, 1)],
        "finite": finite,
    }
    report["accepted"] = bool(
        report["converged"]
        and report["residual"] < 1.0e-8
        and macro_error < 1.0e-10
        and report["peeq_max"] > 0.0
        and report["material_ids"] == [0, 1]
        and finite
    )
    np.savez(output / "committed.npz", strain=strain, stress=stress, peeq=peeq, phase=phases)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/aniso_fft_demo"))
    args = parser.parse_args()
    import taichi as ti

    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False)
    report = run_anisotropic_fft_demo(args.output)
    print(json.dumps(report, indent=2))
    if not report["accepted"]:
        raise SystemExit("FFT demo did not satisfy its measured acceptance checks")


if __name__ == "__main__":
    main()
