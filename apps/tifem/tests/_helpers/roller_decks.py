"""Small HEX8 decks with rigid rollers, built in memory for manager-level roller tests.

``graded_mesh`` takes the node coordinates along each axis (so the mesh can be refined under a
roller) and named node sets given as predicates on the coordinates. ``deck`` returns a raw
config dict and ``build_manager`` constructs a ``UnifiedSimManager`` on the in-memory mesh with
``MeshFactory.create`` patched.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from _helpers.tiny_hex8_mesh import InMemoryHex8Mesh


def graded_mesh(
    xs: Sequence[float],
    ys: Sequence[float],
    zs: Sequence[float],
    sets: dict[str, Callable[[np.ndarray], np.ndarray]],
    *,
    regions: Callable[[np.ndarray], np.ndarray] | None = None,
) -> InMemoryHex8Mesh:
    """Structured HEX8 mesh on the tensor grid ``xs x ys x zs``.

    ``sets`` maps a node-set name to a predicate on the ``(N, 3)`` coordinates. ``regions``, if
    given, maps the ``(NELM, 3)`` element centroids to integer region ids (default: region 0).
    """
    xs, ys, zs = (np.asarray(v, dtype=np.float64) for v in (xs, ys, zs))
    nx, ny, nz = xs.size - 1, ys.size - 1, zs.size - 1
    points = np.array([[x, y, z] for z in zs for y in ys for x in xs], dtype=np.float64)
    hexes = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                n0 = i + j * (nx + 1) + k * (nx + 1) * (ny + 1)
                n3 = n0 + (nx + 1)
                n4 = n0 + (nx + 1) * (ny + 1)
                n7 = n4 + (nx + 1)
                hexes.append([n0, n0 + 1, n3 + 1, n3, n4, n4 + 1, n7 + 1, n7])
    point_sets = {name: np.flatnonzero(pred(points)) for name, pred in sets.items()}
    for name, nodes in point_sets.items():
        if nodes.size == 0:
            raise ValueError(f"node set {name!r} is empty")
    mesh = InMemoryHex8Mesh(points, np.asarray(hexes), point_sets)
    if regions is not None:
        ids = np.asarray(regions(mesh.compute_centroids()), dtype=np.int64)
        mesh.El_dict["hexahedron"]["cell_sets"] = {
            int(r): np.flatnonzero(ids == r).astype(np.int32) for r in np.unique(ids)
        }
    return mesh


def near(axis: int, value: float, tol: float = 1e-9) -> Callable[[np.ndarray], np.ndarray]:
    """Predicate: coordinate ``axis`` equals ``value``."""
    return lambda p: np.abs(p[:, axis] - value) <= tol


def every(*preds: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Predicate: all of ``preds``."""
    return lambda p: np.logical_and.reduce([pred(p) for pred in preds])


def ramp(start: float, end: float, t_end: float = 1.0, t_start: float = 0.0) -> dict[str, Any]:
    return {"type": "ramp", "start": start, "end": end, "t_start": t_start, "t_end": t_end}


def roller(
    name: str,
    region: str,
    *,
    axis: Sequence[float],
    radius: float,
    center: Sequence[float],
    penalty: float,
    travel: Sequence[float] | None = None,
    amplitude: dict[str, Any] | None = None,
    seat: bool = True,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": name,
        "axis": list(axis),
        "radius": radius,
        "center": list(center),
        "region": region,
        "penalty": penalty,
        "seat": seat,
    }
    if travel is not None:
        out["travel"] = list(travel)
    if amplitude is not None:
        out["amplitude"] = amplitude
    return out


def fixed(region: str, components: Sequence[str] = ("x", "y", "z"), value: Any = 0.0):
    return {
        "field": "displacement",
        "region": region,
        "components": list(components),
        "value": value,
    }


def elastic(card_id: int, regions: Sequence[int], E: float, nu: float = 0.3, rho: float = 1.0):
    return {
        "id": card_id,
        "regions": list(regions),
        "type": "Elastic",
        "Elastic": {"E": E, "nu": nu, "rho": rho},
    }


def deck(
    tmp_path: Path,
    *,
    rollers: list[dict[str, Any]] | None,
    dirichlet: list[dict[str, Any]],
    materials: list[dict[str, Any]] | None = None,
    explicit: bool = False,
    n_steps: int | None = 1,
    total: float = 1.0,
    dt: float = 1.0,
    rtol: float = 1.0e-12,
    atol: float = 1.0e-14,
) -> dict[str, Any]:
    """Raw roller config: quasi-static small strain (GMRES, point Jacobi) or explicit TL."""
    if explicit:
        physics = {"formulation": "total_lagrangian", "analysis_type": "explicit_dynamic"}
        mechanical: dict[str, Any] = {"type": "explicit_central_diff"}
    else:
        physics = {"formulation": "small_strain", "analysis_type": "quasi_static"}
        mechanical = {
            "type": "newton_krylov",
            "linear_solver": "gmres",
            "preconditioner": "diagonal",
            "rtol": rtol,
            "atol": atol,
            "maxiter": 50,
            "line_search": "armijo",
            "nk_eta_choice": "constant",
            "nk_eta_constant": 1.0e-10,
            "nk_krylov_maxiter": 4000,
        }
    time: dict[str, Any] = {"total": total, "dt": dt}
    if n_steps is not None:
        time["n_steps"] = n_steps
    raw: dict[str, Any] = {
        "name": "roller_deck",
        "allow_experimental": True,
        "mesh": {"file": str(tmp_path / "mesh.inp"), "element_type": "hex8", "integration": "full"},
        "physics": {"mechanics": physics},
        "materials": materials or [elastic(0, [0], 1000.0)],
        "boundary_conditions": {"dirichlet": dirichlet},
        "solver": {"time": time, "mechanical": mechanical},
        "output": {"directory": str(tmp_path / "out"), "frequency": 1_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    if rollers:
        raw["contact"] = {"rollers": rollers}
    return raw


def build_manager(monkeypatch: Any, mesh: Any, raw: dict[str, Any]) -> Any:
    """Construct (not run) a ``UnifiedSimManager`` on ``mesh`` with MeshFactory patched."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _config: mesh))
    return UnifiedSimManager(config=SimConfig(**raw))


def mechanical(manager: Any) -> Any:
    return manager.components.fe_operators["mechanical"]


def rollers_of(manager: Any) -> Any:
    from tifem.bc_loads.roller import RollerContact

    for load in mechanical(manager).bc_context.loads:
        if isinstance(load, RollerContact):
            return load
    raise AssertionError("the manager has no RollerContact load")


def sim_of(manager: Any) -> Any:
    """The field owner the mechanical operator assembles on."""
    return mechanical(manager).sim


def unprojected_residual(manager: Any) -> np.ndarray:
    """``f_int - f_ext`` at the current displacement on every DOF, ``(N, 3)``.

    The quasi-static strategy must be initialized.
    """
    _, eval_residual, _ = manager.strategy._newton_callbacks(None)
    eval_residual()
    return np.asarray(sim_of(manager).Force.to_numpy(), dtype=np.float64).copy()


def nodal_mass(manager: Any) -> np.ndarray:
    """Lumped mass per node."""
    sim = sim_of(manager)
    mass = np.asarray(sim.Mass.to_numpy(), dtype=np.float64).reshape(-1)
    n = int(sim.Nnodes)
    return mass[::3] if mass.size == 3 * n else mass


def history_rows(directory: Path) -> list[dict[str, str]]:
    with (Path(directory) / "roller_history.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
