"""Voxel HEX8 specimens with composite boxels and the decks that run them.

``write_specimen`` turns a fine phase-label image into tiprpo's voxel HEX8 mesh and the
per-element composite-boxel geometry NPZ. ``column_labels`` is the laminate column used by the
patch tests: ``n`` cubic elements along x, phase 0 up to ``x = cut`` (in element lengths) and
phase 1 beyond, so exactly one element is cut by a plane normal to x when ``cut`` is not an
integer. ``composite_deck`` is a quasi-static small-strain deck over such a mesh with one
isotropic card per phase and the ``composite_boxel`` block; the caller adds the constraints.

All quantities are SI: lengths in metres, stresses in pascals, fracture energies in J/m^2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: Fine voxels per element edge (ComBoNormal needs at least 3; 4 is the practical minimum).
BLOCK = 4
#: Element edge length (m).
H = 1.0e-3
E = {0: 100.0e9, 1: 40.0e9}
#: Weak interface: K = t0^2 / (2 (1 - eta) Gc) = 4.5e14 Pa/m, s0 = 6.7e-8 m, sc = 6.7e-6 m.
WEAK = {"t0n": 30.0e6, "t0t": 30.0e6, "GIc": 100.0, "GIIc": 100.0, "eta_shape": 0.99}


def stack_labels(n: int, bounds, *, block: int = BLOCK) -> np.ndarray:
    """Body labels of an ``n x 1 x 1`` element column: body ``k`` from x = ``bounds[k]`` on.

    ``bounds`` are in element lengths (``bounds[0] = 0``); put them off the element faces so
    every boundary cuts an element.
    """
    labels = np.zeros((n * block, block, block), dtype=np.int64)
    for body, lo in enumerate(bounds):
        labels[round(lo * block) :] = body
    return labels


def column_labels(n: int, cut: float, *, block: int = BLOCK) -> np.ndarray:
    """Labels of an ``n x 1 x 1`` element column: phase 0 for ``x < cut`` elements, then 1."""
    labels = np.ones((n * block, block, block), dtype=np.int64)
    labels[: round(cut * block)] = 0
    return labels


def write_specimen(
    directory: Path,
    labels: np.ndarray,
    *,
    block: int = BLOCK,
    h: float = H,
    pairs=None,
    body_phase=None,
):
    """Write ``specimen.inp`` and ``geometry.npz`` under ``directory``; return (mesh, geometry).

    ``pairs`` is tiprpo's ``(plus, minus)`` override per pair of phases. With ``body_phase``
    the labels are body ids and the geometry is tiprpo's format version 2.
    """
    from tiprpo.pre.mesh.voxel_hex8 import write_voxel_hex8_mesh
    from tiprpo.pre.microstructure.composite_boxel_mesh import (
        composite_boxel_hex8_mesh,
        write_composite_boxel_geometry,
    )

    directory = Path(directory)
    mesh, geom = composite_boxel_hex8_mesh(labels, block, h, pairs=pairs, body_phase=body_phase)
    write_voxel_hex8_mesh(directory / "specimen.inp", mesh)
    write_composite_boxel_geometry(directory / "geometry.npz", geom)
    return mesh, geom


def composite_deck(
    directory: Path,
    *,
    phases=(0, 1),
    moduli: dict[int, float] | None = None,
    nu: float = 0.0,
    interface: dict | None = None,
    dirichlet: list | None = None,
    n_steps: int = 1,
    total: float = 1.0,
    linear_solver: str = "gmres",
    rtol: float = 1.0e-10,
    maxiter: int = 25,
    output_fields=("displacement", "stress"),
    cutback: bool = False,
) -> dict:
    """Raw deck over ``directory/specimen.inp`` and ``directory/geometry.npz``."""
    directory = Path(directory)
    moduli = E if moduli is None else moduli
    time = {"total": total, "n_steps": n_steps, "dt": total / n_steps}
    if cutback:
        time["cutback"] = {"enabled": True, "factor": 0.5, "max_cuts": 6}
    return {
        "name": "composite_boxel_test",
        "allow_experimental": True,
        "mesh": {
            "file": str(directory / "specimen.inp"),
            "element_type": "hex8",
            "dim": 3,
            "integration": "full",
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [
            {
                "id": int(p),
                "regions": [int(p)],
                "type": "Elastic",
                "Elastic": {"E": float(moduli[p]), "nu": float(nu), "rho": 1000.0},
            }
            for p in phases
        ],
        "composite_boxel": {
            "geometry": str(directory / "geometry.npz"),
            "interface": dict(WEAK if interface is None else interface),
        },
        "boundary_conditions": {"dirichlet": list(dirichlet or [])},
        "solver": {
            "time": time,
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": linear_solver,
                "preconditioner": "diagonal",
                "rtol": rtol,
                "atol": 1.0e-30,
                "maxiter": maxiter,
                "line_search": "none",
                "nk_eta_choice": "constant",
                "nk_eta_constant": 1.0e-13,
                "nk_krylov_maxiter": 2000,
            },
        },
        "output": {
            "directory": str(directory / "out"),
            "frequency": 1,
            "format": "npz",
            "fields": list(output_fields),
        },
        "optimization": {"ti_type": "f64"},
    }


def uniaxial_strain_bcs(u_end) -> list:
    """Uniaxial strain along x on a one-element cross-section: rollers on every lateral face."""
    return [
        {"field": "displacement", "region": "left", "components": ["x"], "value": 0.0},
        {"field": "displacement", "region": "front", "components": ["y"], "value": 0.0},
        {"field": "displacement", "region": "back", "components": ["y"], "value": 0.0},
        {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
        {"field": "displacement", "region": "top", "components": ["z"], "value": 0.0},
        {"field": "displacement", "region": "right", "components": ["x"], "value": u_end},
    ]


def simple_shear_bcs(u_end) -> list:
    """Shear of a one-element cross-section column: only u_y is free, prescribed at both ends.

    ``front`` and ``back`` hold every node of a 1 x 1 cross-section, so u_x = u_z = 0 everywhere.
    """
    return [
        {"field": "displacement", "region": "front", "components": ["x", "z"], "value": 0.0},
        {"field": "displacement", "region": "back", "components": ["x", "z"], "value": 0.0},
        {"field": "displacement", "region": "left", "components": ["y"], "value": 0.0},
        {"field": "displacement", "region": "right", "components": ["y"], "value": u_end},
    ]


def isotropic_c4(E_mod: float, nu: float) -> np.ndarray:
    from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev

    return isotropic_C4_from_Ev(E_mod, nu)
