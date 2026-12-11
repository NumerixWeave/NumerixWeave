"""Rank programs that measure the device bytes a binary Allen-Cahn run holds per storage point.

The bytes are the sum of the SNode trees a manager adds to the Taichi program, from
construction through a short run, divided by the storage points of the grid (the owned planes
plus the ghost planes on an x-slab). Pending fields are materialized before each count, so
every placed field is included. Output staging and other host or ndarray buffers are not
SNode trees and are not counted.

The configuration is the capacity job's ``bin1280`` case (Dirichlet ``y_min`` and ``z_min``,
Neumann elsewhere, f64, explicit) on a small grid; ``kind="imex_fd"`` runs the same case with
the lifted MINRES IMEX solve.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

#: Global grid of the scaled-down case: uneven x extent, so R = 2 gives slabs of 8 and 7 planes.
SHAPE = (15, 12, 10)
STEPS = 4


def bin1280_config(directory: str | Path, *, kind: str = "explicit_fd", slab: bool) -> dict:
    """The raw ``bin1280`` config on :data:`SHAPE`, writing to ``directory``."""
    faces: dict[str, Any] = {name: {"kind": "neumann"} for name in ("x_min", "x_max", "y_max")}
    faces["z_max"] = {"kind": "neumann"}
    faces["y_min"] = {"kind": "dirichlet", "value": [0.25]}
    faces["z_min"] = {"kind": "dirichlet", "value": [0.25]}
    cfg: dict[str, Any] = {
        "version": "2.0",
        "name": "bin1280_small",
        "grid": {
            "dims": 3,
            "physical_domain": [(n - 1) * 1.0e-9 for n in SHAPE],
            "space_step": 1.0e-9,
            "stencil_scheme": 3,
            "n_cells_interface": 4,
        },
        "bc": {"fields": {"phis": faces}},
        "materials": {
            "n_phases": 1,
            "n_species": 0,
            "molar_volume": 1.0e-5,
            "solvent_melting_temp": 1000.0,
            "interactions": {"01": {"interface_energy": 1.0, "mobility": 1.0e-12}},
            "phase_species": {},
        },
        "time": {"dt": 1.5e9, "n_steps": STEPS},
        "physics": {"model": "binary_allen_cahn"},
        "solver": {"kind": kind},
        "output": {
            "directory": str(directory),
            "frequency": STEPS // 2,
            "format": "npz",
            "fields": ["phis"],
            "handoff": "both",
        },
        "optimization": {"ti_type": "f64"},
    }
    if slab:
        cfg["parallel"] = {"decomposition": "x_slab", "transport": "auto"}
        cfg["allow_experimental"] = True
    return cfg


def tree_bytes() -> int:
    """Total cell bytes of every SNode tree of the program, pending fields included."""
    from taichi.lang import impl

    runtime = impl.get_runtime()
    runtime.materialize()
    prog = runtime.prog
    return sum(
        int(prog.get_snode_root(t).cell_size_bytes) for t in range(prog.get_snode_tree_size())
    )


def _measure(build_and_run: Any) -> tuple[Any, dict[str, Any]]:
    """Run ``build_and_run()`` (which returns the manager) and count the trees it added."""
    from tisolvers.utils.backend import is_cpu_arch

    before = tree_bytes()
    manager = build_and_run()
    added = tree_bytes() - before
    return manager, {
        "bytes": added,
        "points": math.prod(manager._grid.d_size),
        "lift_allocated": manager._legacy_model.boundary.lift_state_allocated("phis"),
        # The solvers' partial-sum bank is padded on CPU only, so its bytes depend on this.
        "cpu": is_cpu_arch(),
    }


def rank_storage_bytes(ctx: Any, root: str, kind: str) -> dict[str, Any]:
    """Bytes per storage point of the x-slab run on this rank and, on rank 0, the serial run.

    Also returns the field names of this rank's allocation records.
    """
    from tipf.parallel.launch import run_x_slab
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    def serial_run() -> Any:
        raw = bin1280_config(Path(root) / "serial", kind=kind, slab=False)
        manager = UnifiedSimManager(SimConfig.model_validate(raw))
        manager.run()
        return manager

    slab_dir = Path(root) / "x_slab"
    raw = bin1280_config(slab_dir, kind=kind, slab=True)
    _, slab = _measure(lambda: run_x_slab(SimConfig.model_validate(raw), context=ctx))
    record_path = slab_dir / raw["name"] / f"parallel_rank{ctx.rank:04d}.json"
    record = json.loads(record_path.read_text())
    result: dict[str, Any] = {
        "rank": ctx.rank,
        "slab": slab,
        "records": sorted(a["field"] for a in record["allocations"] if a["kind"] == "field"),
    }
    if ctx.rank == 0:
        result["serial"] = _measure(serial_run)[1]
    return result


__all__ = ["SHAPE", "STEPS", "bin1280_config", "rank_storage_bytes", "tree_bytes"]
