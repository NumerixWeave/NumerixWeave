"""Quasi-static phase-field rigs for the ``PFParams.model`` family references.

Two in-memory HEX8 meshes on the small-strain degraded-elastic phase-field route
(``MechanicalPFIntegrator``, ``disp_pf``), stepped one load step at a time:

* ``hydrostatic_cube``: a 2 x 2 x 2 unit cube under homogeneous hydrostatic tension
  ``u = e(t) x``, prescribed on the boundary faces (normal component). Every element carries the
  same strain ``e I``, so the spall drive is ``K/2 (3 e)^2``, the whole elastic energy.
* ``shear_bar``: an ``n x 1 x 1`` bar along x in simple shear ``u_y(x)`` (``u_x = u_z = 0``
  everywhere, ``u_y = 0`` at x = 0 and ``u_y = U(t)`` at x = L). The strain is purely
  deviatoric, so the ASB drive ``s:s/(4 mu)`` is the whole elastic energy ``tau gamma / 2``:
  a 1-D phase-field problem in (tau, gamma) with modulus mu. A self-equilibrated pair of nodal
  y-forces on the two node layers of element ``m`` raises its shear stress by ``f`` above the
  rest of the bar (``tau_m = tau + f``), so the crack starts in that element instead of the
  homogeneous state choosing a place from round-off.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np

from _helpers.tiny_hex8_mesh import InMemoryHex8Mesh, hex8_box


def _box_faces() -> dict[str, str]:
    return {f"{axis}{side}": f"{axis}{side}" for axis in "xyz" for side in "-+"}


def hydrostatic_cube() -> InMemoryHex8Mesh:
    """2 x 2 x 2 unit cube with the six face node sets ``x-`` ... ``z+``."""
    return hex8_box((2, 2, 2), (1.0, 1.0, 1.0), _box_faces())


def shear_bar(n: int, length: float, m: int) -> InMemoryHex8Mesh:
    """``n x 1 x 1`` bar (unit cross-section) with node sets ``all``, ``x-``, ``x+``, the
    layers ``pair_left`` / ``pair_right`` of element ``m``, and ``left`` / ``right`` (the nodes
    up to layer ``m`` and from layer ``m + 1``)."""
    mesh = hex8_box((n, 1, 1), (length, 1.0, 1.0), {"x-": "x-", "x+": "x+"})
    mesh.point_sets["all"] = np.arange(mesh.Nnodes, dtype=np.int32)
    x = mesh.XYZnp[:, 0]
    h = length / n
    for name, layer in (("pair_left", m), ("pair_right", m + 1)):
        mesh.point_sets[name] = np.flatnonzero(np.abs(x - layer * h) < 1e-9 * length)
    mesh.point_sets["left"] = np.flatnonzero(x < (m + 0.5) * h)
    mesh.point_sets["right"] = np.flatnonzero(x > (m + 0.5) * h)
    return mesh


def shear_pair_loads(f: float) -> list[dict[str, Any]]:
    """Nodal forces ``-f`` / ``+f`` (per unit area, four nodes per layer) on element m's layers.

    Equilibrium of a layer, ``tau_left - tau_right = F/A`` with the internal force
    ``int B^T sigma``, gives ``tau_m = tau + f`` and zero net force.
    """
    return [
        {"type": "body_force", "region": "pair_left", "value": [0.0, -f / 4.0, 0.0]},
        {"type": "body_force", "region": "pair_right", "value": [0.0, f / 4.0, 0.0]},
    ]


def _ramp(end: float) -> dict[str, Any]:
    return {"type": "ramp", "start": 0.0, "end": float(end), "t_start": 0.0, "t_end": 1.0}


def hydrostatic_dirichlet(strain_end: float) -> list[dict[str, Any]]:
    """Normal displacement ``e x_i`` on the six faces of the unit cube, ramped to ``strain_end``."""
    bcs = []
    for axis in "xyz":
        bcs.append(
            {"field": "displacement", "region": f"{axis}-", "components": [axis], "value": 0.0}
        )
        bcs.append(
            {
                "field": "displacement",
                "region": f"{axis}+",
                "components": [axis],
                "value": _ramp(strain_end),
            }
        )
    return bcs


def shear_jump_dirichlet(m: int, u_jump: float) -> list[dict[str, Any]]:
    """Every node prescribed: ``u_x = u_z = 0``, ``u_y = 0`` up to layer ``m`` and ``u_jump``
    from layer ``m + 1`` on (node sets ``left`` / ``right`` of ``shear_bar``), so the whole
    shear strain sits in element ``m``."""
    return [
        {"field": "displacement", "region": "all", "components": ["x", "z"], "value": 0.0},
        {"field": "displacement", "region": "left", "components": ["y"], "value": 0.0},
        {
            "field": "displacement",
            "region": "right",
            "components": ["y"],
            "value": {"type": "ramp", "start": 0.0, "end": u_jump, "t_start": 0.0, "t_end": 1.0},
        },
    ]


def shear_dirichlet(table: list[list[float]]) -> list[dict[str, Any]]:
    """``u_x = u_z = 0`` everywhere, ``u_y = 0`` at x = 0, ``u_y = U(t)`` (``table``) at x = L."""
    return [
        {"field": "displacement", "region": "all", "components": ["x", "z"], "value": 0.0},
        {"field": "displacement", "region": "x-", "components": ["y"], "value": 0.0},
        {
            "field": "displacement",
            "region": "x+",
            "components": ["y"],
            "value": {"type": "tabular", "table": table},
        },
    ]


def card(
    material_id: int,
    region: int,
    pf_type: str,
    params: dict[str, Any],
    *,
    E: float,
    nu: float,
    plastic: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """An ``Elastic`` card (or a power-law plastic one) with one phase-field driver."""
    raw: dict[str, Any] = {
        "id": material_id,
        "regions": [region],
        "type": "Elastic",
        "Elastic": {"E": E, "nu": nu, "rho": 1.0},
        "PF_model": {"pf_type": pf_type, "params": dict(params)},
    }
    if plastic is not None:
        raw.update(plastic)
    return raw


def config(
    out: Path,
    cards: list[dict[str, Any]],
    dirichlet: list[dict[str, Any]],
    *,
    pf_type: str,
    n_steps: int,
    solver_approach: str = "damage_solver",
    phi_solver: str = "fista",
    max_stagger: int = 50,
    stagger_tol: float = 1.0e-10,
    phi_rtol: float = 1.0e-12,
    loads: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Raw quasi-static staggered phase-field config over ``n_steps`` equal load steps."""
    return {
        "name": "pf_family",
        "mesh": {
            "file": str(out / "mesh.inp"),  # MeshFactory.create is patched; never read
            "element_type": "hex8",
            "dim": 3,
            "integration": "full",
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": pf_type,
                "solver_approach": solver_approach,
            },
        },
        "materials": cards,
        "boundary_conditions": {"dirichlet": dirichlet, "loads": list(loads or [])},
        "solver": {
            "time": {"total": 1.0, "dt": 1.0 / n_steps, "n_steps": n_steps},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-12,
                "atol": 1.0e-10,
                "maxiter": 50,
            },
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": max_stagger,
                "stagger_tol": stagger_tol,
                "on_stagger_failure": "raise",
                "phi_solver": {"type": phi_solver, "rtol": phi_rtol, "maxiter": 20000},
            },
        },
        "output": {"directory": str(out / "out"), "frequency": 10**9, "fields": []},
    }


def build(raw: dict[str, Any], mesh: InMemoryHex8Mesh, monkeypatch):
    """Build the manager on a fresh f64 CPU runtime with ``mesh`` in place of the mesh file."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)
    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _config: mesh))
    return UnifiedSimManager(config=SimConfig(**raw))


def run_steps(manager, n_steps: int, observe) -> list[Any]:
    """Advance ``n_steps`` load steps the way ``execute`` does; ``observe(sim)`` after each."""
    strategy = manager.strategy
    strategy.initialize()
    sim = manager
    rows = []
    for step in range(n_steps):
        result = strategy._advance_execution_step(step)
        strategy._time = result.time
        rows.append(observe(sim))
    return rows


def mean_stress(sim) -> np.ndarray:
    """Volume-unweighted mean of the GP Cauchy stress (Voigt xx, yy, zz, xy, xz, yz)."""
    return sim.Stress.to_numpy().reshape(-1, 6).mean(axis=0)
