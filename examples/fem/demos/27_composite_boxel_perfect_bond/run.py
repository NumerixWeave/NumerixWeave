"""Demo 27: perfect-bond composite boxels on a voxel HEX8 bar (small strain).

A two-phase bar (8 x 2 x 2 elements of 1 mm, 4^3 fine voxels each) is cut by an
oblique plane. tiprpo writes the voxel HEX8 mesh and the per-element geometry;
:func:`perfect_bond.perfect_bond_field` fills tifem's ``Elastic.model: field``
card with the ticonstit laminate on the cut elements; tifem solves one
quasi-static step under a prescribed end displacement.

The perfect-bond laminate has no interface compliance and no damage; the
Chen-2021 cohesive interface is a separate (experimental) route.

Usage:
    uv run python examples/fem/demos/27_composite_boxel_perfect_bond/run.py
    TI_BACKEND=cuda uv run python run.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from perfect_bond import perfect_bond_field

E = {0: 100.0e9, 1: 40.0e9}  # Pa
NU = {0: 0.3, 1: 0.25}
ELEMENT_MM = 1.0
BLOCK = 4
SHAPE = (8, 2, 2)


def ensure_mesh(mesh_dir: Path):
    """Write ``specimen.inp`` and ``geometry.npz`` (idempotent) and return the geometry."""
    from tiprpo.pre.mesh.voxel_hex8 import write_voxel_hex8_mesh
    from tiprpo.pre.microstructure.composite_boxel_mesh import (
        composite_boxel_hex8_mesh,
        write_composite_boxel_geometry,
    )

    h = ELEMENT_MM * 1.0e-3
    fine = [n * BLOCK for n in SHAPE]
    axes = [(np.arange(n) + 0.5) * h / BLOCK for n in fine]
    X, _Y, Z = np.meshgrid(*axes, indexing="ij")
    labels = np.where(X + 0.5 * Z < 4.0e-3, 0, 1).astype(np.int64)
    mesh, geom = composite_boxel_hex8_mesh(labels, BLOCK, h)
    write_voxel_hex8_mesh(mesh_dir / "specimen.inp", mesh)
    write_composite_boxel_geometry(mesh_dir / "geometry.npz", geom)
    return geom


def main(config_path: Path | None = None) -> None:
    import taichi as ti

    from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.elastic_field import elastic_field_law
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    backend = {"cpu": ti.cpu, "cuda": ti.cuda}.get(os.environ.get("TI_BACKEND", "cpu"), ti.cpu)
    ti.init(arch=backend, default_fp=ti.f64)

    config_path = config_path or HERE / "config.yaml"
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    os.chdir(HERE)
    geom = ensure_mesh(HERE / "meshes")
    manager = UnifiedSimManager(config=SimConfig(**raw))

    C4 = {p: isotropic_C4_from_Ev(E[p], NU[p]) for p in E}
    elastic_field_law(manager).set_C_voigt(perfect_bond_field(geom, C4, manager.element.nGP))
    res = manager.solve_static()
    if not res.converged:
        raise SystemExit(f"solve did not converge: {res}")

    stress_xx = manager.Stress.to_numpy()[..., 0]
    strain = 8.0e-7 / (SHAPE[0] * ELEMENT_MM * 1.0e-3)
    n_cut = int(np.count_nonzero(geom.kind == 1))
    frac0 = float(geom.phase_fractions[:, 0].mean())
    print(f"elements: {geom.n_elem} ({n_cut} cut), phase-0 volume fraction {frac0:.3f}")
    print(f"apparent axial modulus: {stress_xx.mean() / strain / 1e9:.3f} GPa")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
