"""Shared single-hex8 LIVE-manager driver for the tifem parity lanes.

Not a test module (no ``test_`` prefix, never collected). Builds a real
``UnifiedSimManager`` over a 1-element hex8 mesh (materials via
``ticonstit.Mat_Obj_builder`` through ``tifem``'s own ``MaterialFactory``,
``INV-IMP-4``), writes a uniform nodal displacement realising an exact
homogeneous strain/deformation-gradient state, and drives the SAME
production operator methods (``update_operator`` / ``assemble_residual``)
the manager's own Newton solve calls -- this is the live per-element
constitutive-integration path, not a host certification assembly.

Pattern lifted from the existing permanent regression suite
``apps/tifem/tests/regression/test_plasticity_consistency.py`` (a 1-hex8,
uniform-displacement-write, ``update_operator``/``assemble_residual`` probe;
that suite already establishes this AS a live-path pattern, not a bypass).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import meshio
import numpy as np

L = 1.0

HEX8_CORNERS = np.array(
    [
        [0.0, 0.0, 0.0],
        [L, 0.0, 0.0],
        [L, L, 0.0],
        [0.0, L, 0.0],
        [0.0, 0.0, L],
        [L, 0.0, L],
        [L, L, L],
        [0.0, L, L],
    ],
    dtype=np.float64,
)
HEX8_CONN = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)

POINT_SETS = {
    "sym_x": np.array([0, 3, 4, 7], dtype=np.int32),
    "sym_y": np.array([0, 1, 4, 5], dtype=np.int32),
    "bottom": np.array([0, 1, 2, 3], dtype=np.int32),
    "top": np.array([4, 5, 6, 7], dtype=np.int32),
}

# Minimal Dirichlet block: field-allocator plumbing only. Every test writes
# ``Displacement`` directly and never runs Newton, so these BCs are never
# actually solved against.
_BC = {
    "dirichlet": [
        {"field": "displacement", "region": "sym_x", "components": ["x"], "value": 0.0},
        {"field": "displacement", "region": "sym_y", "components": ["y"], "value": 0.0},
        {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
    ],
}


def write_single_hex8_mesh(path: Path) -> Path:
    if path.suffix != ".inp":
        path = path.with_suffix(".inp")
    cells = [meshio.CellBlock("hexahedron", HEX8_CONN.copy())]
    cell_sets = {"0": [np.array([0], dtype=np.int32)]}
    mesh = meshio.Mesh(
        points=HEX8_CORNERS.copy(),
        cells=cells,
        point_sets={k: v.copy() for k, v in POINT_SETS.items()},
        cell_sets=cell_sets,
    )
    mesh.write(str(path))
    return path


def build_manager(
    mesh_path: Path,
    materials: list[dict],
    formulation: str,
    results_dir: Path,
    *,
    edit_config=None,
):
    """Construct a live ``UnifiedSimManager`` for the 1-element mesh.

    ``edit_config(cfg)`` runs on the validated ``SimConfig`` before the manager is built; it
    lets a test reach a configuration the schema refuses, to show what the route would do.
    """
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    raw: dict[str, Any] = {
        "name": "single_hex8",
        "mesh": {
            "file": str(mesh_path),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": formulation,
                "analysis_type": "quasi_static",
            },
        },
        "materials": materials,
        "boundary_conditions": _BC,
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-8,
                "atol": 1.0e-10,
                "maxiter": 50,
            },
        },
        "output": {
            "directory": str(results_dir),
            "frequency": 1,
            "format": "vtu",
            "fields": ["displacement", "stress", "strain", "peeq"],
        },
        "optimization": {"ti_type": "f64"},
    }
    cfg = SimConfig(**raw)
    if edit_config is not None:
        edit_config(cfg)
    return UnifiedSimManager(config=cfg)


def set_uniform_displacement_gradient(sim, H: np.ndarray) -> None:
    """Write ``U_i = H @ X_i`` -- realises the exact displacement gradient ``H``
    (``F = I + H`` for finite strain; ``H`` itself is the small-strain gradient
    when ``H`` is symmetric)."""
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    U = X @ H.T
    sim.Displacement.from_numpy(U.astype(np.float64))
    sim.dU.fill(0.0)


def reset_state(sim) -> None:
    for name in ("Stress", "Stress0", "Strain", "Strain0", "PEEQ", "EPrate", "El_Temp"):
        if hasattr(sim, name):
            getattr(sim, name).fill(0.0)
    sim.Force.fill(0.0)
    sim.dU.fill(0.0)


def evaluate_homogeneous(mgr, H: np.ndarray, dt: float = 1.0):
    """Write ``H``, run the live constitutive-integration operator once.

    ``policy={"force": True}`` is required, not cosmetic: on the small-strain
    formulation, ``tifem``'s adapter (``fe_operators/adapters.py``, the
    ``is_small_strain and self._tangent_assembled and not force`` guard)
    skips reassembly on every call after the first, reporting the ALREADY
    CACHED tangent instead of one assembled at the state just written by
    ``set_uniform_displacement_gradient``. Forcing every call to reassemble
    makes each ``evaluate_homogeneous`` a true "assemble K at this state" step
    -- which the tangent-action self-consistency tests rely on when they
    re-call this at the base state to restore the cache before probing
    ``apply_tangent`` (see the failure lessons in ``.knowledge/lessons/`` for the
    stale-tangent finding). On the finite-strain (``total_lagrangian``)
    formulation ``is_small_strain`` is False, so this guard never applied
    there and ``force=True`` is a no-op change for those lanes.

    Returns the raw ``sim`` state object (element/GP fields readable off it).
    """
    mech_op = mgr.components.fe_operators["mechanical"]
    sim = mech_op.sim
    reset_state(sim)
    set_uniform_displacement_gradient(sim, H)
    sim.dt = dt
    mech_op.update_operator(state=None, policy={"force": True})
    mech_op.assemble_residual(x=None, state=None, out_r=None)
    return sim


def apply_tangent(mgr, direction: np.ndarray) -> np.ndarray:
    """Live tangent action ``K @ direction`` via the production operator matvec."""
    mech_op = mgr.components.fe_operators["mechanical"]
    sim = mech_op.sim
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    dU = X @ direction.T
    du_field = sim.dU
    du_field.from_numpy(dU.astype(np.float64))
    out_field = sim.Force  # scratch reuse pattern mirrors _assemble_K_and_R
    out_field.fill(0.0)
    mech_op.apply_A(du_field, None, out_field)
    out = out_field.to_numpy().copy()
    du_field.fill(0.0)
    out_field.fill(0.0)
    return out


def gp_stress(sim) -> np.ndarray:
    """Element-0 GP-averaged stress, Voigt ``[xx,yy,zz,xy,xz,yz]`` (tensorial)."""
    return sim.Stress.to_numpy()[0].mean(axis=0)


def gp_history(sim) -> float:
    """Element-0 GP-averaged equivalent plastic strain (small-strain ``PEEQ``).

    Only the small-strain lanes call this helper. Finite-strain lanes read
    ``ep_t`` directly via ``_tifem_cauchy_and_history`` in
    ``test_finite_strain_homogeneous_parity.py`` instead, so there is no
    ``ep_t`` fallback here to keep in sync (a prior version carried one; it
    was unreachable dead code since ``sim.PEEQ`` always exists on the
    small-strain path this function is used on).
    """
    if not hasattr(sim, "PEEQ"):
        raise AttributeError("no PEEQ history field found on sim")
    return float(sim.PEEQ.to_numpy()[0].mean())
