"""Regression guard for demo 05 quench-block thermal activation.

Demo 05 previously "ran" but did not actually cool because two pieces of the
thermal path were inert in the unified stack:

1. ``physics.thermal.initial_temperature`` was never copied into the allocated
   ``Temperature`` / ``Temperature0`` fields.
2. Temperature Dirichlet BCs from YAML were dropped in ``bc_factory._build_dirichlet``
   and therefore never reached the staggered thermal solve.

This test drives the real demo config through a single staggered step on a
minimal mock mesh and asserts that the surface temperature follows the configured
quench ramp after one step.
"""

from __future__ import annotations

import gc
import tempfile
from pathlib import Path

import meshio
import numpy as np
import pytest
import taichi as ti
import yaml


def _create_mock_hex8_mesh(path: Path) -> Path:
    nx = ny = nz = 2
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    zs = np.linspace(0.0, 1.0, nz + 1)
    nodes = np.array([[x, y, z] for z in zs for y in ys for x in xs])

    hexes: list[list[int]] = []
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
                hexes.append([n0, n1, n2, n3, n4, n5, n6, n7])
    hexes_arr = np.array(hexes, dtype=np.int64)

    tol = 1e-10
    point_sets = {
        "sym_x": np.where(nodes[:, 0] < tol)[0].astype(np.int32),
        "sym_y": np.where(nodes[:, 1] < tol)[0].astype(np.int32),
        "sym_z": np.where(nodes[:, 2] < tol)[0].astype(np.int32),
        "surface_nodes": np.where(
            (nodes[:, 0] < tol)
            | (nodes[:, 0] > 1.0 - tol)
            | (nodes[:, 1] < tol)
            | (nodes[:, 1] > 1.0 - tol)
            | (nodes[:, 2] < tol)
            | (nodes[:, 2] > 1.0 - tol)
        )[0].astype(np.int32),
    }
    cell_sets = {"0": [np.arange(hexes_arr.shape[0], dtype=np.int32)]}

    mesh = meshio.Mesh(
        points=nodes,
        cells=[("hexahedron", hexes_arr)],
        point_sets=point_sets,
        cell_sets=cell_sets,
    )
    mesh_path = path / "mock_quench_hex8.inp"
    mesh.write(str(mesh_path))
    return mesh_path


def _patch_demo_config(raw: dict, mesh_path: Path) -> dict:
    raw = dict(raw)
    raw["mesh"] = dict(raw["mesh"])
    raw["mesh"]["file"] = str(mesh_path)
    raw["mesh"]["scale_factor"] = 1.0

    raw["solver"] = dict(raw["solver"])
    raw["solver"]["time"] = dict(raw["solver"]["time"])
    dt = float(raw["solver"]["time"]["dt"])
    raw["solver"]["time"]["n_steps"] = 1
    raw["solver"]["time"]["total"] = dt

    raw["output"] = dict(raw["output"])
    raw["output"]["frequency"] = 1_000_000
    return raw


@pytest.mark.integration
def test_demo05_quench_step_applies_surface_temperature_ramp():
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.bc_factory import TimeDependentBC
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)

    try:
        demo_dir = Path(__file__).parent.parent / "demos" / "05_quench_block"
        config_path = demo_dir / "config.yaml"

        with tempfile.TemporaryDirectory() as tmpdir:
            mesh_path = _create_mock_hex8_mesh(Path(tmpdir))
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            raw = _patch_demo_config(raw, mesh_path)
            config = SimConfig(**raw)

            manager = UnifiedSimManager(config=config)
            manager.strategy.initialize()

            initial_T = manager.Temperature.to_numpy().copy()
            np.testing.assert_allclose(initial_T, config.physics.thermal.initial_temperature)

            temp_constraint = manager.components.bc_context.get_constraints("temperature")
            assert temp_constraint is not None, (
                "demo5 must materialize temperature Dirichlet constraints"
            )

            surface_mask = temp_constraint.mask.to_numpy().astype(bool)
            assert surface_mask.any(), "mock mesh must expose constrained surface nodes"
            assert np.any(~surface_mask), "mock mesh must also include free interior nodes"

            result = manager.strategy._step()
            assert result.step == 1

            temp_bc = next(
                dbc for dbc in config.boundary_conditions.dirichlet if dbc.field == "temperature"
            )
            expected_surface = TimeDependentBC.from_config(temp_bc.value)(config.solver.time.dt)

            updated_T = manager.Temperature.to_numpy()
            np.testing.assert_allclose(updated_T[surface_mask], expected_surface, atol=1e-8)
            assert updated_T[surface_mask].mean() < initial_T[surface_mask].mean()
    finally:
        gc.collect()
        ti.reset()
