"""Smoke test: verify each demo YAML config loads through UnifiedSimManager.

Creates a minimal HEX8 mesh (2x2x1 = 4 elements), writes it as .msh,
patches each demo config to use that mesh, and attempts to instantiate
the UnifiedSimManager.  This validates the full pipeline:
  YAML → SimConfig → MeshFactory → ElementFactory → FieldAllocator
       → ComponentFactory → SolveStrategyOrchestrator
"""

from __future__ import annotations

import gc
import tempfile
from pathlib import Path

import meshio
import numpy as np
import yaml


def create_mock_hex8_mesh(path: Path, *, nx: int = 2, ny: int = 2, nz: int = 1) -> Path:
    """Create a minimal HEX8 mesh and write it as .msh.

    Creates a structured grid of hex8 elements with node sets useful
    for boundary conditions.
    """
    # Generate nodes on a unit cube grid
    xs = np.linspace(0, 1, nx + 1)
    ys = np.linspace(0, 1, ny + 1)
    zs = np.linspace(0, 1, nz + 1)

    nodes = []
    for z in zs:
        for y in ys:
            for x in xs:
                nodes.append([x, y, z])
    nodes = np.array(nodes)

    # Generate hex8 connectivity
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
    cells = np.array(cells)

    # Create node sets for BCs
    nnodes = len(nodes)
    tol = 1e-10

    point_sets = {
        # Faces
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
        # Ends
        "bottom": np.where(nodes[:, 1] < tol)[0],
        "top": np.where(nodes[:, 1] > 1.0 - tol)[0],
        "fixed_end": np.where(nodes[:, 2] < tol)[0],
        "loaded_end": np.where(nodes[:, 2] > 1.0 - tol)[0],
        "all_nodes": np.arange(nnodes),
    }

    mesh = meshio.Mesh(
        points=nodes,
        cells=[("hexahedron", cells)],
        point_sets=point_sets,
    )

    mesh_path = path / "mock_hex8.inp"
    mesh.write(str(mesh_path))
    return mesh_path


def patch_config(raw: dict, mesh_path: Path) -> dict:
    """Patch a demo config dict to use the mock mesh."""
    raw = dict(raw)  # shallow copy
    raw["mesh"] = dict(raw["mesh"])
    raw["mesh"]["file"] = str(mesh_path)
    raw["mesh"]["scale_factor"] = 1.0  # already in meters
    return raw


def test_config_loads(case_name: str, config_path: Path, mesh_path: Path) -> str:
    """Test that a demo config can be loaded and parsed into SimConfig."""
    from tifem.Sim_managers.config.schema import SimConfig

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw = patch_config(raw, mesh_path)

    try:
        config = SimConfig(**raw)
        return f"SimConfig OK (name={config.name})"
    except Exception as e:
        return f"SimConfig FAIL: {e}"


def test_manager_init(case_name: str, config_path: Path, mesh_path: Path) -> str:
    """Test that UnifiedSimManager can be instantiated with the config."""
    from tifem.Sim_managers.config.schema import SimConfig

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw = patch_config(raw, mesh_path)
    config = SimConfig(**raw)

    try:
        from tifem.Sim_managers.unified_manager import UnifiedSimManager

        manager = UnifiedSimManager(config=config)
        return f"Manager init OK (strategy={type(manager.strategy).__name__})"
    except Exception as e:
        return f"Manager init FAIL: {type(e).__name__}: {e}"


def main():
    import taichi as ti

    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)

    demos_dir = Path(__file__).parent.parent / "demos"
    cases = sorted(p.name for p in demos_dir.iterdir() if p.is_dir())

    with tempfile.TemporaryDirectory() as tmpdir:
        mesh_path = create_mock_hex8_mesh(Path(tmpdir))
        print(f"Mock mesh: {mesh_path}")
        print(f"  nodes={2 * 3 * 3}, elements={2 * 2 * 1}")
        print()

        for case in cases:
            config_path = demos_dir / case / "config.yaml"
            if not config_path.exists():
                continue

            print(f"--- {case} ---")

            # Phase 1: SimConfig validation
            result1 = test_config_loads(case, config_path, mesh_path)
            print(f"  [1] {result1}")

            if "FAIL" in result1:
                continue

            # Phase 2: Manager instantiation
            result2 = test_manager_init(case, config_path, mesh_path)
            print(f"  [2] {result2}")
            print()


if __name__ == "__main__":
    main()
