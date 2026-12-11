"""Element-erosion bar fixtures: a 1 x 1 x NZ column on the explicit TL VPF route.

``bar_manager`` builds the column for each volumetric mode (``standard``, ``fbar``,
``hourglass``: one-point HEX8 with hourglass control, ``hex20``) with an elastic JC steel and a
coupled phase field that never initiates by itself; tests prescribe the damage (or the
erosion latch) and the velocity. ``run_steps`` advances the strategy step by step.
"""

from __future__ import annotations

import gc
import itertools
import os
from typing import Any

import numpy as np
import pytest

from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

RHO = 7850.0
E_YOUNG, NU = 210.0e9, 0.3
H = 0.5e-3  # [m] element edge
MODES = ("standard", "fbar", "hourglass", "hex20")


def material() -> dict[str, Any]:
    """JC steel that stays elastic (huge A) with a coupled phase field that never initiates."""
    return {
        "id": 0,
        "regions": [0],
        "type": "JohnsonCook",
        "Physical": {"rho": RHO, "cp": 450.0, "taylor_quinney": 0.9},
        "Elastic": {"E": E_YOUNG, "nu": NU},
        "Plastic": {
            "A": 1.0e13,
            "B": 0.0,
            "n": 1.0,
            "C": 0.0,
            "m": 1.0,
            "edot0": 1.0,
            "T_ref": 293.0,
            "T_melt": 1.0e12,
        },
        "PF_model": {
            "pf_type": "coupled",
            "params": {
                "asb": {
                    "model": "canonical",
                    "Gc": 1.0e9,
                    "ell": 5.0e-4,
                    "xi": 1.0,
                    "a1": 1.0,
                    "a2": 0.0,
                },
                "spall": {
                    "model": "zhang_spall_pfczm",
                    "Gf": 1.0e9,
                    "ft": 1.0e13,
                    "b": 5.0e-4,
                    "volumetric_tangent": "elastic_bulk",
                    "kappa": 1.0e-8,
                    "eta_d": 1.0e-6,
                },
            },
        },
    }


def config(mode: str, mesh_file: str, erosion: dict[str, Any] | None) -> dict[str, Any]:
    """Raw ``SimConfig`` dict of the column (explicit TL, coupled PF, forward-Euler damage)."""
    mesh: dict[str, Any] = {"file": mesh_file, "element_type": "hex8", "integration": "full"}
    if mode == "fbar":
        mesh.update({"volumetric": "fbar", "fbar_jbar": "centroid"})
    elif mode == "hourglass":
        mesh.update({"integration": "reduced", "hourglass_control": "deviatoric_fluctuation"})
    elif mode == "hex20":
        mesh = {"file": mesh_file, "element_type": "hex20"}
    damage: dict[str, Any] = {
        "enabled": True,
        "model": "phase_field",
        "coupling": "staggered",
        "pf_type": "coupled",
        "solver_approach": "explicit",
        # Slow damage: the PF limit never governs dt and phi barely diffuses.
        "pf_viscosity": 1.0e-3,
        "pf_viscosity_asb": 1.0e-3,
    }
    if erosion is not None:
        damage["erosion"] = erosion
    return {
        "name": "erosion",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": mesh,
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": damage,
        },
        "materials": [material()],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {"total": 1.0e-3, "dt": "auto", "cfl_factor": 0.5},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": "unused", "mode": "step_count", "frequency": 10**9, "fields": []},
        "optimization": {"ti_type": "f64"},
    }


def manager(raw: dict[str, Any], mesh: Any, tmp_path, *, threads: int | None = None) -> Any:
    """Fresh Taichi program + ``UnifiedSimManager`` (in-memory HEX8 mesh, or ``mesh.file``)."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()  # see lesson L507
    ti.reset()
    kw: dict[str, Any] = {} if threads is None else {"cpu_max_num_threads": threads}
    gc.collect()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        log_level=ti.WARN,
        fast_math=False,
        **kw,
    )
    raw["output"]["directory"] = str(tmp_path / "out")
    if mesh is None:
        return UnifiedSimManager(config=SimConfig(**raw))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MeshFactory, "create", staticmethod(lambda _c: mesh))
        return UnifiedSimManager(config=SimConfig(**raw))


_HEX20_REF = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        [0, -1, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1],
        [0, -1, 1], [1, 0, 1], [0, 1, 1], [-1, 0, 1],
        [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
    ],
    dtype=np.int64,
)  # fmt: skip


def hex20_column(path, nz: int) -> str:
    """1 x 1 x ``nz`` HEX20 column (C3D20) with element set ``0``; returns the file path."""
    import meshio

    grid: dict[tuple[int, int, int], int] = {}
    xyz = []
    for k, j, i in itertools.product(range(2 * nz + 1), range(3), range(3)):
        if sum(v % 2 for v in (i, j, k)) > 1:
            continue
        grid[(i, j, k)] = len(xyz)
        xyz.append([i * H / 2, j * H / 2, k * H / 2])
    conn = []
    for ez in range(nz):
        base = np.array([0, 0, 2 * ez])
        conn.append([grid[tuple(base + (r + 1))] for r in _HEX20_REF])
    mesh = meshio.Mesh(
        np.array(xyz),
        [("hexahedron20", np.array(conn, dtype=np.int64))],
        cell_sets={"0": [np.arange(nz, dtype=np.int64)]},
    )
    meshio.write(str(path), mesh, file_format="abaqus")
    return str(path)


def bar_manager(
    mode: str, nz: int, tmp_path, erosion: dict[str, Any] | None, *, threads: int | None = None
):
    """``(manager, strategy, sim)`` of an initialised 1 x 1 x ``nz`` column."""
    if mode == "hex20":
        raw = config(mode, hex20_column(tmp_path / "col20.inp", nz), erosion)
        mgr = manager(raw, None, tmp_path, threads=threads)
    else:
        mesh = hex8_box((1, 1, nz), (H, H, nz * H), {})
        mgr = manager(config(mode, "unused.inp", erosion), mesh, tmp_path, threads=threads)
    strategy = mgr.strategy
    strategy.initialize()
    return mgr, strategy, strategy._get_sim()


def set_velocity(strategy, sim, v: np.ndarray, erosion: bool) -> None:
    """Prescribe the nodal velocity (and its archive); re-baseline the erosion ledger on it."""
    sim.Velocity.from_numpy(v)
    sim.Velocity0.from_numpy(v)
    if erosion:
        strategy._start_erosion()


def damage_element_nodes(sim, elements) -> None:
    """Set both archives of the spall field to 1 on the nodes of ``elements``."""
    conn = np.asarray(sim.ICON.to_numpy(), dtype=np.int64)
    hit = np.unique(conn[list(elements)].reshape(-1))
    for name in ("Phi", "Phi0"):
        phi = getattr(sim, name).to_numpy()
        phi[hit] = 1.0
        getattr(sim, name).from_numpy(phi)


def run_steps(strategy, first: int, n: int) -> None:
    """Advance ``n`` explicit steps, numbering them from ``first``."""
    for k in range(first, first + n):
        strategy._step_count = k + 1
        result = strategy._step()
        strategy._time = result.time
