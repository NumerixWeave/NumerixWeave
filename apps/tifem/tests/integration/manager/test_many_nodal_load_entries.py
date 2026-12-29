"""A config with hundreds of nodal load entries builds and runs.

Consistent nodal forces are written as one ``traction`` entry per node. All such entries
share one load object, so their count does not use up the SNode trees of the program (512).
The column is loaded twice: once with one entry per free node and once with a single entry
on the union of those nodes; both runs must give the same displacement.
"""

from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_SHAPE = (5, 5, 9)  # 6 * 6 * 10 = 360 nodes, 324 of them above the held base
_FORCE = (0.25, -0.5, 3.0)  # [N] per loaded node


def _write_mesh(directory: Path) -> tuple[Path, np.ndarray]:
    """HEX8 column with node sets ``z0`` (base), ``loaded`` and one set ``n<i>`` per loaded node."""
    mesh = hex8_box(_SHAPE, (1.0, 1.0, 2.0), {})
    xyz = mesh.XYZnp
    hexes = mesh.get_connectivity_per_type()[0]
    base = np.flatnonzero(np.isclose(xyz[:, 2], 0.0))
    loaded = np.flatnonzero(~np.isclose(xyz[:, 2], 0.0))
    lines = ["*NODE"]
    lines.extend(f"{i}, {x!r}, {y!r}, {z!r}" for i, (x, y, z) in enumerate(xyz.tolist(), 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    lines.extend(", ".join(map(str, (i, *(cell + 1)))) for i, cell in enumerate(hexes, 1))
    lines.extend(("*ELSET, ELSET=1", ", ".join(map(str, range(1, len(hexes) + 1)))))
    lines.extend(("*NSET, NSET=z0", ", ".join(map(str, base + 1))))
    lines.extend(("*NSET, NSET=loaded", ", ".join(map(str, loaded + 1))))
    for node in loaded:
        lines.extend((f"*NSET, NSET=n{node}", str(node + 1)))
    path = directory / "column.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, loaded


def _manager(directory: Path, *, per_node: bool) -> tuple[UnifiedSimManager, np.ndarray]:
    directory.mkdir()
    mesh_path, loaded = _write_mesh(directory)
    if per_node:
        loads = [{"type": "traction", "region": f"n{n}", "value": list(_FORCE)} for n in loaded]
    else:
        loads = [{"type": "traction", "region": "loaded", "value": list(_FORCE)}]
    raw = {
        "name": "many_nodal_loads",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {"mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"}},
        "materials": [
            {
                "id": 1,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 2.0e5, "nu": 0.3, "rho": 7800.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [{"field": "displacement", "region": "z0", "value": 0.0}],
            "loads": loads,
        },
        "solver": {
            "time": {"total": 1.0, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "atol": 1e-12,
                "rtol": 1e-12,
                "maxiter": 20,
            },
        },
        "optimization": {
            "ti_type": "f64",
            "field_allocation": "global",
            "enable_permutation": False,
            "enable_morton_sort": False,
        },
        "output": {"directory": str(directory / "out"), "format": "npz"},
    }
    config_path = directory / "column.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=config_path), loaded


def _run(directory: Path, monkeypatch, *, per_node: bool) -> np.ndarray:
    sim, loaded = _manager(directory, per_node=per_node)
    assert len(sim.config.boundary_conditions.loads) == (len(loaded) if per_node else 1)
    op = sim.components.fe_operators["mechanical"]
    assert len(op.bc_context.loads) == 1

    fext = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)
    op.bc_context.assemble_fext(None, fext)
    expected = np.zeros((sim.Nnodes, 3))
    expected[loaded] = _FORCE
    np.testing.assert_array_equal(fext.to_numpy(), expected)

    monkeypatch.setattr(sim.strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    assert sim.strategy.time == 1.0
    displacement = sim.Displacement.to_numpy()
    assert np.isfinite(displacement).all()
    assert np.abs(displacement[loaded]).max() > 0.0
    return displacement


def test_one_entry_per_node_runs_like_one_entry_on_the_union(tmp_path, monkeypatch):
    per_node = _run(tmp_path / "per_node", monkeypatch, per_node=True)
    union = _run(tmp_path / "union", monkeypatch, per_node=False)
    np.testing.assert_allclose(per_node, union, rtol=1e-10, atol=1e-14 * np.abs(union).max())
