"""L6.3 six-load-case composite-boxel homogenization report.

Drives the six independent symmetric macro-strain states on an L2 fixture
and writes effective stiffness (Pattern-1 and Mandel), Mandel eigenvalues,
four physical phase averages (IDs 0–3 only), pair/fallback populations,
solver iterations, and wall time.

Usage (from the NumerixWeave worktree root):

    TI_BACKEND=cpu python examples/fft/composite_boxel_homogenization/run.py
    TI_BACKEND=cpu python examples/fft/composite_boxel_homogenization/run.py \\
        --fixture multiphase_junction --out report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_ROOT = REPO_ROOT / "libs" / "tiprpo" / "tests" / "_fixtures" / "composite_boxel"


def _params_for_fixture(name: str):
    import yaml

    from tiprpo.pre.microstructure.schema import CompositeBoxelBundleParams

    directory = FIXTURE_ROOT / name
    manifest = yaml.safe_load((directory / "manifest.yaml").read_text(encoding="utf-8"))
    meta = yaml.safe_load((directory / "meta.yaml").read_text(encoding="utf-8"))
    return CompositeBoxelBundleParams.model_validate(
        {
            "phase_ids": [0, 1, 2, 3],
            "fine_phase_labels": {
                "path": directory / "labels.npz",
                "dataset": "phases",
                "axis_order": "xyz",
            },
            "block_shape": list(meta["block_shape_xyz"]),
            "pair_results": [
                {
                    "plus_phase": entry["plus_phase"],
                    "minus_phase": entry["minus_phase"],
                    "path": directory / entry["path"],
                }
                for entry in manifest["pairs"]
            ],
        }
    )


def _elastic(material_id: int, E: float, nu: float):
    from tifft.Sim_managers.config.schema import MaterialConfig

    return MaterialConfig.model_validate(
        {
            "id": material_id,
            "type": "Elastic",
            "Elastic": {"E": E, "nu": nu, "rho": 1.0},
        }
    )


def _build_bridge(fixture: str):
    import numpy as np
    import taichi as ti

    from tifft.domains.composite_boxel_output import COMBO_OUTPUT_FIELD_NAMES
    from tifft.Operators.GOps import GOps
    from tifft.Sim_managers.config.schema import MechanicalSolverConfig
    from tifft.Sim_managers.factories.grid_factory import GridMetadata
    from tifft.Sim_managers.factories.material_factory import (
        MaterialFactory,
        generate_composite_boxel_runtime_configs,
    )
    from tifft.Sim_managers.factories.solver_factory import SolverFactory
    from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
    from tiprpo.pre.microstructure.composite_boxel_bundle import (
        assemble_composite_boxel_bundle,
    )
    from tisolvers.utils.layout import Layout

    params = _params_for_fixture(fixture)
    bundle = assemble_composite_boxel_bundle(params)
    physical = [
        _elastic(0, 100.0, 0.25),
        _elastic(1, 200.0, 0.30),
        _elastic(2, 50.0, 0.20),
        _elastic(3, 150.0, 0.28),
    ]
    models = MaterialFactory.create(
        physical,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    gops = GOps(dims, max(models.keys()) + 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag",
        linear_solver="cg",
        preconditioner="none",
        rtol=1e-10,
        maxiter=400,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=physical,
        microstructure_phases=bundle.runtime_material_id,
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=False,
        sim_name=f"combo_l6_{fixture}",
        output_folder=str(Path("results") / f"combo_l6_{fixture}"),
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        composite_bundle=bundle,
        output_field_names=["stress", "strain", *COMBO_OUTPUT_FIELD_NAMES],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Six-load-case composite-boxel homogenization report (L6.3)."
    )
    parser.add_argument(
        "--fixture",
        default="four_phase_slabs",
        choices=("four_phase_slabs", "multiphase_junction", "planar_x"),
        help="L2 fixture under libs/tiprpo/tests/_fixtures/composite_boxel/",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON path for the machine-readable report.",
    )
    args = parser.parse_args(argv)

    import taichi as ti

    from tifft.domains.composite_boxel_output import (
        format_six_load_case_report,
        run_six_load_cases,
    )

    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }[os.environ.get("TI_BACKEND", "cpu").lower()]
    ti.init(arch=backend, default_fp=ti.f64)
    ti.set_logging_level("critical")

    bridge = _build_bridge(args.fixture)
    report = run_six_load_cases(bridge)
    text = format_six_load_case_report(report)
    print(f"fixture: {args.fixture}")
    print(text)
    payload = report.as_dict()
    payload["fixture"] = args.fixture
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
