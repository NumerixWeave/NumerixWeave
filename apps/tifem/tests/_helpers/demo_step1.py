"""Mock mesh and config patching for one-step demo builds (demos 10-13).

``create_mock_hex8_mesh`` writes a 2x2x2 HEX8 unit cube carrying every
point set the demo 10-13 configs reference; ``patch_config_for_step1`` points
a demo config at that mesh and caps it at one time step.
"""

from __future__ import annotations

from pathlib import Path

import meshio
import numpy as np


def create_mock_hex8_mesh(path: Path) -> Path:
    """Build a 2x2x2 HEX8 unit cube with every point_set referenced by sims 10-13.

    Nodes: 27, elements: 8. Point sets cover all BC regions used by the four
    demos (``sym_x/y/z``, ``bottom``, ``top``, ``top_face``, ``impact_face``,
    ``free_face``) plus ``outer_surface`` (all boundary nodes) for sim 11's
    radiation BC attachment path.
    """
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
    X, Y, Z = nodes[:, 0], nodes[:, 1], nodes[:, 2]
    point_sets = {
        "sym_x": np.where(tol > X)[0].astype(np.int32),
        "sym_y": np.where(tol > Y)[0].astype(np.int32),
        "sym_z": np.where(tol > Z)[0].astype(np.int32),
        "bottom": np.where(tol > Z)[0].astype(np.int32),
        "top": np.where(1.0 - tol < Z)[0].astype(np.int32),
        "top_face": np.where(1.0 - tol < Z)[0].astype(np.int32),
        "impact_face": np.where(tol > Z)[0].astype(np.int32),
        "free_face": np.where(1.0 - tol < Z)[0].astype(np.int32),
        "outer_surface": np.where(
            (tol > X) | (1.0 - tol < X) | (tol > Y) | (1.0 - tol < Y) | (tol > Z) | (1.0 - tol < Z)
        )[0].astype(np.int32),
    }

    # Tag every element with physical region "0" so materials whose config
    # says ``regions: [0]`` (the demo 10-13 convention) are assigned; without
    # it every element reads as "unassigned" and ``ComponentFactory`` aborts.
    cell_sets = {"0": [np.arange(hexes_arr.shape[0], dtype=np.int32)]}

    mesh = meshio.Mesh(
        points=nodes,
        cells=[("hexahedron", hexes_arr)],
        point_sets=point_sets,
        cell_sets=cell_sets,
    )
    mesh_path = path / "mock_hex8.inp"
    mesh.write(str(mesh_path))
    return mesh_path


def patch_config_for_step1(raw: dict, mesh_path: Path) -> dict:
    """Point the config at the mock mesh and force exactly 1 time step."""
    raw = dict(raw)
    raw["mesh"] = dict(raw["mesh"])
    raw["mesh"]["file"] = str(mesh_path)
    raw["mesh"]["scale_factor"] = 1.0

    raw["solver"] = dict(raw["solver"])
    raw["solver"]["time"] = dict(raw["solver"]["time"])
    time_cfg = raw["solver"]["time"]
    time_cfg["n_steps"] = 1
    if isinstance(time_cfg.get("dt"), (int, float)):
        time_cfg["total"] = float(time_cfg["dt"])
    elif time_cfg.get("dt") == "auto":
        time_cfg["total"] = 1.0e-7
    else:
        total = time_cfg.get("total", 1.0)
        time_cfg["total"] = total
        time_cfg["dt"] = total

    # Cap Newton and stagger iterations so step-1 builds finish in seconds;
    # callers check that the pipeline runs, not tight solver convergence.
    if "mechanical" in raw["solver"]:
        raw["solver"]["mechanical"] = dict(raw["solver"]["mechanical"])
        raw["solver"]["mechanical"]["maxiter"] = 20
    if "damage" in raw["solver"]:
        raw["solver"]["damage"] = dict(raw["solver"]["damage"])
        raw["solver"]["damage"]["max_stagger"] = 2

    if "output" in raw:
        raw["output"] = dict(raw["output"])
        raw["output"]["frequency"] = 1_000_000  # effectively "never"
    return raw
