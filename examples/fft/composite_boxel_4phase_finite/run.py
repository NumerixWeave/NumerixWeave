"""Four-phase FINITE-STRAIN composite-boxel run from a YAML deck.

Loads ``config.yaml`` (pairwise ComBoNormal HDF5s + fine labels), builds
``UnifiedSimManager``, runs the ramped deformation-gradient schedule, and
prints the F6 four-physical-phase report plus the F6.4 local-solve
diagnostics and CPU timings.

The run also instruments the Plan-2 §12.4 acceptance invariant: the local
Newton runs **once per residual evaluation** and **never** inside a Krylov
action, which is what makes the cached condensed 9×9 tangent worth
storing. The counters are printed and written into the JSON report.

Usage (from the NumerixWeave worktree root):

    TI_BACKEND=cpu python examples/fft/composite_boxel_4phase_finite/run.py --help
    TI_BACKEND=cpu python examples/fft/composite_boxel_4phase_finite/run.py
    TI_BACKEND=cpu python examples/fft/composite_boxel_4phase_finite/run.py --out report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config.yaml"
COMBO_NORMAL_SHA256 = "42efdb317d242e5005b0c3830e2e0c6767ef1ce64cc0af0e013b7cca81d4bd67"
GEOMETRY_CLASS = "four_phase_slabs"


def _compact_composite_nbytes(manager) -> int:
    """Host bytes of the compact §12.1 pair fields and §12.5 fallback cache."""
    total = 0
    for domain in manager.domains:
        for holder in ("composite_data", "composite_finite_cache"):
            data = getattr(domain, holder, None)
            if data is None:
                continue
            for name in (
                "c_plus",
                "normal_xyz",
                "phase_fractions",
                "a_cache",
                "P_cache",
                "K4_cache",
                "local_iterations",
                "local_converged",
                "backprojection_count",
                "failure_reason",
            ):
                field = getattr(data, name, None)
                if field is not None and hasattr(field, "to_numpy"):
                    total += int(np.asarray(field.to_numpy()).nbytes)
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Four-phase finite-strain composite-boxel run from pairwise "
            "ComBoNormal HDF5s (YAML-driven)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="SimConfig YAML (default: config.yaml next to this script).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON path for the machine-readable report.",
    )
    args = parser.parse_args(argv)

    import taichi as ti

    from tifft.domains.composite_boxel_finite_output import (
        FINITE_COMBO_DIAGNOSTIC_FIELDS,
        PHYSICAL_PHASE_IDS,
        finite_combo_diagnostics_report,
        format_finite_phase_report,
        recover_finite_physical_phase_fields,
    )
    from tifft.Sim_managers.config.loader import ConfigLoader
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    backend_name = os.environ.get("TI_BACKEND", "cpu").lower()
    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }[backend_name]
    # f64 is mandatory: the finite composite cache allocation rejects f32.
    ti.init(arch=backend, default_fp=ti.f64)
    ti.set_logging_level("critical")

    config_path = args.config.resolve()
    config = ConfigLoader.load(config_path)
    t0 = time.perf_counter()
    manager = UnifiedSimManager(config=config, config_dir=config_path.parent)
    preprocess_s = time.perf_counter() - t0
    if manager._bridge is None or manager.composite_bundle is None:
        raise RuntimeError("expected a composite_boxel_bundle SimDataBridge")

    bridge = manager._bridge
    sim_data = bridge._sim_data

    # §12.4 instrumentation. ``composite_pair_solve_launches`` counts local
    # Newton launches; wrapping the tangent-apply wrapper counts cached-K4
    # replays. A correct run has many replays and one solve per residual
    # evaluation — never a solve from inside a Krylov action.
    tangent_applications = {"n": 0}
    original_apply = sim_data._apply_C_deps_composite_pair_cache

    def counting_apply(idx_list, k4, x, r1, r2):
        tangent_applications["n"] += 1
        return original_apply(idx_list, k4, x, r1, r2)

    sim_data._apply_C_deps_composite_pair_cache = counting_apply

    t1 = time.perf_counter()
    results = manager.run()
    solve_s = time.perf_counter() - t1

    solve_launches = int(sim_data.composite_pair_solve_launches)
    taylor_launches = int(sim_data.composite_taylor_eval_launches)
    replays = int(tangent_applications["n"])

    # Gate F7: a burst of pure tangent actions at the converged state must
    # move the solve counter by exactly zero. This is the acceptance test
    # for "the example uses cached condensed tangents".
    import torch

    dims = tuple(int(s) for s in manager.grid.dims)
    probe = torch.from_numpy(np.random.default_rng(0).standard_normal((*dims, 3, 3))).to(
        sim_data.res1.dtype
    )
    launches_before = sim_data.composite_pair_solve_launches
    replays_before = tangent_applications["n"]
    for _ in range(5):
        sim_data.Apply_C_deps(probe, sim_data.res1, sim_data.res2)
    ti.sync()
    krylov_only_solves = int(sim_data.composite_pair_solve_launches - launches_before)
    krylov_only_replays = int(tangent_applications["n"] - replays_before)

    F_state = np.asarray(sim_data.strain.to_numpy(), dtype=np.float64)
    recon = recover_finite_physical_phase_fields(bridge._dm, bridge._materials, F_state)
    report = finite_combo_diagnostics_report(bridge._dm, F_state, sim_data)
    compact_bytes = _compact_composite_nbytes(bridge._dm)

    newton_per_step = [
        int(r.diagnostics.get("mech", {}).get("newton_iterations", -1)) for r in results
    ]
    converged_per_step = [
        bool(r.diagnostics.get("mech", {}).get("converged", False)) for r in results
    ]

    print(f"geometry_class: {GEOMETRY_CLASS}")
    print(f"backend: {backend_name}   formulation: finite_strain   dtype: f64")
    print(f"combo_normal_torch.py sha256 pin: {COMBO_NORMAL_SHA256}")
    print(f"grid: {dims}   load steps: {len(results)}")
    print(f"newton iterations per step: {newton_per_step}")
    print(f"converged per step: {converged_per_step}")
    print()
    print(format_finite_phase_report(recon, report))
    print()
    print("Cached condensed tangent (plan section 12.4):")
    print(f"  local pair solve launches (whole run): {solve_launches}")
    print(f"  Taylor mixture evaluations (whole run): {taylor_launches}")
    print(f"  cached-K4 tangent applications (whole run): {replays}")
    print(f"  solves triggered by 5 pure Krylov actions: {krylov_only_solves}")
    print(f"  replays triggered by 5 pure Krylov actions: {krylov_only_replays}")
    print()
    print("CPU performance (this host; not a CI gate):")
    print(f"  manager_init_s (bundle assemble + attach + wiring): {preprocess_s:.4f}")
    print(f"  fft_solve_s (all load steps): {solve_s:.4f}")
    print(f"  compact_composite_bytes: {compact_bytes}")
    print(f"  output fields emitted: {list(config.output.fields)}")
    print(f"  frozen combo diagnostics: {list(FINITE_COMBO_DIAGNOSTIC_FIELDS)}")

    payload = {
        "geometry_class": GEOMETRY_CLASS,
        "backend": backend_name,
        "formulation": "finite_strain",
        "combo_normal_torch_sha256": COMBO_NORMAL_SHA256,
        "grid_dims": list(dims),
        "n_steps": len(results),
        "newton_iterations_per_step": newton_per_step,
        "converged_per_step": converged_per_step,
        "P_bar": recon.P_bar.tolist(),
        "phase_pk1_averages": {
            str(p): (None if recon.pk1_averages[p] is None else recon.pk1_averages[p].tolist())
            for p in PHYSICAL_PHASE_IDS
        },
        "phase_cauchy_averages": {
            str(p): (
                None if recon.cauchy_averages[p] is None else recon.cauchy_averages[p].tolist()
            )
            for p in PHYSICAL_PHASE_IDS
        },
        "phase_reference_mass": {str(p): recon.pk1_mass[p] for p in PHYSICAL_PHASE_IDS},
        "pair_mixture_error": recon.pair_mixture_error,
        "taylor_mixture_error": recon.taylor_mixture_error,
        "diagnostics": report.as_dict(),
        "cached_tangent": {
            "local_pair_solve_launches": solve_launches,
            "taylor_eval_launches": taylor_launches,
            "cached_k4_tangent_applications": replays,
            "krylov_only_solve_launches": krylov_only_solves,
            "krylov_only_tangent_applications": krylov_only_replays,
        },
        "performance": {
            "backend": backend_name,
            "manager_init_s": preprocess_s,
            "fft_solve_s": solve_s,
            "compact_composite_bytes": int(compact_bytes),
        },
        "output_fields": list(config.output.fields),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
