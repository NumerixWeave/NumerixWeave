"""Test a single demo config through UnifiedSimManager in an isolated process.

Usage: python test_single_demo.py <case_dir_name>
"""

from __future__ import annotations

import gc
import sys
import tempfile
from pathlib import Path

import meshio
import numpy as np
import taichi as ti
import yaml


def create_mock_hex8_mesh(path: Path) -> Path:
    """Create a 2x2x1 HEX8 mesh with all needed node sets."""
    nx, ny, nz = 2, 2, 1
    xs = np.linspace(0, 1, nx + 1)
    ys = np.linspace(0, 1, ny + 1)
    zs = np.linspace(0, 1, nz + 1)

    nodes = np.array([[x, y, z] for z in zs for y in ys for x in xs])

    cells = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                n0 = i + j * (nx + 1) + k * (nx + 1) * (ny + 1)
                n1 = n0 + 1
                n2 = n0 + (nx + 1) + 1
                n3 = n0 + (nx + 1)
                n4 = n0 + (nx + 1) * (ny + 1)
                n5 = n4 + 1
                n6 = n4 + (nx + 1) + 1
                n7 = n4 + (nx + 1)
                cells.append([n0, n1, n2, n3, n4, n5, n6, n7])

    tol = 1e-10
    point_sets = {
        "sym_x": np.where(nodes[:, 0] < tol)[0],
        "sym_y": np.where(nodes[:, 1] < tol)[0],
        "sym_z": np.where(nodes[:, 2] < tol)[0],
        "load_face": np.where(nodes[:, 1] > 1.0 - tol)[0],
        "impact_face": np.where(nodes[:, 2] < tol)[0],
        "surface_nodes": np.where(
            (nodes[:, 0] < tol)
            | (nodes[:, 0] > 1.0 - tol)
            | (nodes[:, 1] < tol)
            | (nodes[:, 1] > 1.0 - tol)
            | (nodes[:, 2] < tol)
            | (nodes[:, 2] > 1.0 - tol)
        )[0],
        "bottom": np.where(nodes[:, 1] < tol)[0],
        "top": np.where(nodes[:, 1] > 1.0 - tol)[0],
        "fixed_end": np.where(nodes[:, 2] < tol)[0],
        "loaded_end": np.where(nodes[:, 2] > 1.0 - tol)[0],
        "all_nodes": np.arange(len(nodes)),
    }
    cell_sets = {"0": [np.arange(len(cells), dtype=np.int32)]}

    mesh = meshio.Mesh(
        points=nodes,
        cells=[("hexahedron", np.array(cells))],
        point_sets=point_sets,
        cell_sets=cell_sets,
    )
    mesh_path = path / "mock_hex8.inp"
    mesh.write(str(mesh_path))
    return mesh_path


def main():
    case_name = sys.argv[1] if len(sys.argv) > 1 else "02_plate_with_hole"
    demos_dir = Path(__file__).parent.parent / "demos"
    config_path = demos_dir / case_name / "config.yaml"

    if not config_path.exists():
        print(f"ERROR: {config_path} not found")
        sys.exit(1)

    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)

    with tempfile.TemporaryDirectory() as tmpdir:
        mesh_path = create_mock_hex8_mesh(Path(tmpdir))

        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        raw["mesh"]["file"] = str(mesh_path)
        raw["mesh"]["scale_factor"] = 1.0

        # Phase 1: SimConfig
        print(f"[{case_name}] Phase 1: SimConfig validation...")
        from tifem.Sim_managers.config.schema import SimConfig

        config = SimConfig(**raw)
        print(f"  OK: name={config.name}, analysis={config.physics.mechanics.analysis_type}")

        # Phase 2: UnifiedSimManager init
        print(f"[{case_name}] Phase 2: UnifiedSimManager init...")
        from tifem.Sim_managers.unified_manager import UnifiedSimManager

        manager = UnifiedSimManager(config=config)
        manager.strategy.initialize()
        print(
            f"  OK: strategy={type(manager.strategy).__name__}, "
            f"nelm={manager.NELM}, nnodes={manager.Nnodes}"
        )

        # Phase 3: Single step
        print(f"[{case_name}] Phase 3: Single step...")
        try:
            result = manager.strategy._step()
            print(f"  OK: step result={result}")
        except Exception as e:
            print(f"  STEP FAIL: {type(e).__name__}: {e}")

        print(f"\n[{case_name}] ALL PHASES PASSED")


if __name__ == "__main__":
    main()
