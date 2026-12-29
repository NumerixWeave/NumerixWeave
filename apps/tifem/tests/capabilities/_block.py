"""A small hexahedron block as an Abaqus file, with its faces as node sets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml


def block_arrays(
    cells: tuple[int, int, int] = (2, 2, 2), size: float = 1.0
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Points, connectivity and the nodes of the faces x0, x1, y0, y1, z0, z1 of a cube."""
    nx, ny, nz = cells
    index = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    grids = np.meshgrid(*(np.linspace(0.0, size, n + 1) for n in cells), indexing="ij")
    points = np.stack([grid.reshape(-1) for grid in grids], axis=1)
    corners = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))
    corners += tuple((i, j, 1) for i, j, _ in corners)
    connectivity = np.array(
        [[index[i + a, j + b, k + c] for a, b, c in corners] for i, j, k in np.ndindex(nx, ny, nz)]
    )
    faces = {
        f"{name}{side}": np.take(index, -side, axis=axis).reshape(-1)
        for axis, name in enumerate("xyz")
        for side in (0, 1)
    }
    return points, connectivity, faces


def write_block(path: Path, cells: tuple[int, int, int] = (2, 2, 2), size: float = 1.0) -> Path:
    points, connectivity, faces = block_arrays(cells, size)
    lines = ["*HEADING", "block", "*NODE, NSET=all_nodes"]
    lines += [
        f"{number}, {x:.9g}, {y:.9g}, {z:.9g}" for number, (x, y, z) in enumerate(points, start=1)
    ]
    lines.append("*ELEMENT, TYPE=C3D8, ELSET=0")
    lines += [
        ", ".join(map(str, [number, *(nodes + 1)]))
        for number, nodes in enumerate(connectivity, start=1)
    ]
    for name, nodes in faces.items():
        lines.append(f"*NSET, NSET={name}")
        lines += [", ".join(map(str, nodes[at : at + 12] + 1)) for at in range(0, len(nodes), 12)]
    path.write_text("\n".join(lines) + "\n")
    return path


def stretched_block(mesh: str = "block.inp") -> dict[str, Any]:
    """A linear elastic block, pulled along z by 0.1 % in two steps, free at its sides."""
    return {
        "name": "block",
        "mesh": {
            "file": mesh,
            "element_type": "hex8",
            "scale_factor": 1.0,
            "integration": "full",
        },
        "physics": {"mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"}},
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 200.0, "nu": 0.3, "rho": 1.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                *(
                    {
                        "field": "displacement",
                        "region": f"{axis}0",
                        "components": [axis],
                        "value": 0.0,
                    }
                    for axis in "xyz"
                ),
                {
                    "field": "displacement",
                    "region": "z1",
                    "components": ["z"],
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": 1.0e-3,
                        "t_start": 0.0,
                        "t_end": 2.0,
                    },
                },
            ]
        },
        "solver": {
            "time": {"total": 2.0, "n_steps": 2, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "rtol": 1.0e-9,
                "atol": 1.0e-12,
            },
        },
        "output": {"fields": ["displacement", "stress", "strain"]},
        "optimization": {"ti_type": "f64"},
    }


def write_case(folder: Path, case: dict[str, Any]) -> Path:
    file = folder / "case.yaml"
    file.write_text(yaml.safe_dump(case))
    return file
