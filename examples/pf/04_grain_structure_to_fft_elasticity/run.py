"""Two-stage tipf -> tifft mechanics-coupling demo.

Stage 1 runs a small 01a-family tipf grain-structure problem and writes the
P3-1 label/continuous handoff files. Stage 2 extrudes the label handoff into a
thin 3-D voxel stack and runs a tifft elastic homogenization from config.yaml.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parents[2]
for _src in (
    REPO_ROOT / "apps" / "tipf" / "src",
    REPO_ROOT / "apps" / "tifft" / "src",
    REPO_ROOT / "libs" / "tiprpo" / "src",
    REPO_ROOT,
):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from tifft.Sim_managers.config.schema import SimConfig as TifftSimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager as TifftManager
from tipf.Sim_managers.config.schema import SimConfig as TipfSimConfig
from tipf.Sim_managers.handoff import CONTINUOUS_FILENAME, LABEL_FILENAME
from tipf.Sim_managers.unified_manager import UnifiedSimManager as TipfManager
from tiprpo.pre.microstructure.generators import voxel_file
from tools.migrate_tipf_case import migrate


def _init_taichi() -> Any:
    import taichi as ti

    backend_name = os.environ.get("TI_BACKEND", "cpu").lower()
    if backend_name == "metal":
        # Stage 2 runs tifft, which is not supported on Metal (CPU f64 on macOS).
        raise SystemExit(
            "TI_BACKEND=metal is not supported by this pipeline: stage 2 runs tifft, "
            "which is not supported on Metal. Run it with TI_BACKEND=cpu (or cuda). "
            "See docs/backend_support.md."
        )
    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "vulkan": ti.vulkan,
    }[backend_name]
    ti.init(arch=backend, default_fp=ti.f64)
    ti.set_logging_level("critical")
    return ti


def _tipf_config(output_root: Path, *, n_steps: int) -> TipfSimConfig:
    legacy: dict[str, Any] = {
        "time_step": 1.0e-9,
        "number_of_steps": n_steps,
        "showFrameFrequency": n_steps,
        "space_step": 1.0e-9,
        "physical_domain": (31.0e-9, 31.0e-9),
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
        "Newton_norm_tolarence": 1.0e-6,
        "Newton_res_tolarence": 1.0e-6,
        "stencil": 3,
        "Initialization_case": "CASE_2",
        "Antitrapping_correction_phases_12": 0,
        "Antitrapping_correction_phases_13": 1,
        "Antitrapping_correction_phases_23": 1,
        "Mobility_correction_phases_12": 0,
        "Mobility_correction_phases_13": 1,
        "Mobility_correction_phases_23": 1,
        "Boundary_conditions": "neumann",
        "folder_path": "test_case",
    }
    nested = migrate(legacy, verbose=False)
    nested["name"] = "stage1_tipf_grain_structure"
    nested.setdefault("output", {})
    nested["output"]["directory"] = str(output_root / "tipf")
    nested["output"]["handoff"] = "both"
    return TipfSimConfig.model_validate(nested)


def _loading_component(raw: dict[str, Any], field: str) -> float:
    for component in raw.get("loading", {}).get("components", ()):
        if component.get("field") == field:
            return float(component["value"])
    raise KeyError(f"loading.components does not define {field!r}")


def _resolve_tifft_paths(raw: dict[str, Any], output_root: Path, micro_path: Path) -> None:
    params = raw["microstructure"]["params"]
    params["path"] = str(micro_path)
    raw["output"]["directory"] = str(output_root / "tifft_elasticity")


def _extrude_label_handoff(label_path: Path, out_path: Path, *, depth: int) -> np.ndarray:
    labels_2d = voxel_file(label_path)
    labels_3d = np.repeat(labels_2d[:, :, np.newaxis], depth, axis=2).astype(np.int32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, phase=labels_3d)
    return labels_3d


def _as_numpy(value: Any) -> np.ndarray:
    return value.to_numpy() if hasattr(value, "to_numpy") else np.asarray(value)


def _mean_component(field: np.ndarray, component: tuple[int, int]) -> float | None:
    if field.ndim >= 2 and tuple(field.shape[-2:]) == (3, 3):
        return float(np.mean(field[..., component[0], component[1]]))
    if field.ndim >= 1 and field.shape[-1] >= 6 and component == (0, 1):
        return float(np.mean(field[..., 3]))
    return None


def _write_effective_summary(
    results: list[Any],
    summary_path: Path,
    *,
    applied_eps_xy: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    final = results[-1]
    fields = {name: _as_numpy(value) for name, value in final.fields.items()}
    stress_xy = _mean_component(fields["stress"], (0, 1)) if "stress" in fields else None
    strain_xy = _mean_component(fields["strain"], (0, 1)) if "strain" in fields else None
    tensor_eps_xy = strain_xy if strain_xy is not None else applied_eps_xy
    shear_denominator = 2.0 * tensor_eps_xy
    effective_shear_xy = (
        None if stress_xy is None or shear_denominator == 0.0 else stress_xy / shear_denominator
    )
    summary = {
        "elapsed_seconds": elapsed_seconds,
        "steps": len(results),
        "applied_eps_xy": applied_eps_xy,
        "mean_stress_xy": stress_xy,
        "mean_strain_xy": strain_xy,
        "effective_shear_xy": effective_shear_xy,
        "effective_shear_xy_convention": "G = sigma_xy / (2 * epsilon_xy_tensor)",
        "stress_over_applied_eps_xy": (
            None if stress_xy is None or applied_eps_xy == 0.0 else stress_xy / applied_eps_xy
        ),
        "field_shapes": {name: list(value.shape) for name, value in fields.items()},
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_workflow(
    *,
    config_path: Path | None = None,
    output_root: Path | None = None,
    tipf_steps: int = 200,
    fft_depth: int = 4,
    reset_taichi: bool = True,
) -> dict[str, Any]:
    config_path = config_path or DEMO_DIR / "config.yaml"
    output_root = output_root or DEMO_DIR / "results"
    output_root.mkdir(parents=True, exist_ok=True)

    ti = _init_taichi()
    try:
        tipf_cfg = _tipf_config(output_root, n_steps=tipf_steps)
        TipfManager(tipf_cfg).run()
    finally:
        ti.reset()

    tipf_dir = output_root / "tipf" / "stage1_tipf_grain_structure"
    label_path = tipf_dir / LABEL_FILENAME
    continuous_path = tipf_dir / CONTINUOUS_FILENAME
    if not label_path.exists() or not continuous_path.exists():
        raise RuntimeError(f"tipf handoff files missing under {tipf_dir}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    applied_eps_xy = _loading_component(raw, "eps_xy")
    micro_name = Path(raw["microstructure"]["params"]["path"]).name
    micro_path = output_root / "tifft_input" / micro_name
    labels_3d = _extrude_label_handoff(label_path, micro_path, depth=fft_depth)
    raw["grid"]["dims"] = list(labels_3d.shape)
    _resolve_tifft_paths(raw, output_root, micro_path)

    ti = _init_taichi()
    try:
        tifft_cfg = TifftSimConfig.model_validate(raw)
        ti.sync()
        t0 = time.perf_counter()
        results = TifftManager(config=tifft_cfg).run()
        ti.sync()
        elapsed = time.perf_counter() - t0
        summary_path = output_root / "effective_stiffness.json"
        summary = _write_effective_summary(
            results,
            summary_path,
            applied_eps_xy=applied_eps_xy,
            elapsed_seconds=elapsed,
        )
    finally:
        if reset_taichi:
            ti.reset()

    tifft_dir = Path(raw["output"]["directory"])

    return {
        "tipf_label": str(label_path),
        "tipf_continuous": str(continuous_path),
        "tipf_pvd": str(tipf_dir / "stage1_tipf_grain_structure.pvd"),
        "tifft_microstructure": str(micro_path),
        "tifft_pvd": str(tifft_dir / f"{raw['name']}.pvd"),
        "effective_stiffness": str(summary_path),
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEMO_DIR / "config.yaml")
    parser.add_argument("--output-root", type=Path, default=DEMO_DIR / "results")
    parser.add_argument("--tipf-steps", type=int, default=200)
    parser.add_argument("--fft-depth", type=int, default=4)
    args = parser.parse_args()

    paths = run_workflow(
        config_path=args.config,
        output_root=args.output_root,
        tipf_steps=args.tipf_steps,
        fft_depth=args.fft_depth,
    )
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
