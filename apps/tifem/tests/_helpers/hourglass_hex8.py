"""Small-strain elastic HEX8 managers and host operators for the hourglass-control tests.

``build_elastic_manager`` constructs a ``UnifiedSimManager`` on an in-memory mesh (no run);
``host_stiffness`` assembles the same element operators on the host from
``tifem.Elements.hex8_hourglass`` or, for ``kind="full"``, an independent 2x2x2 rule.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from tifem.Elements.hex8_hourglass import (
    VOIGT_METRIC,
    hex8_hourglass_stiffness,
    hex8_mean_geometry,
    hourglass_stiffness_matrix,
    strain_operator,
)

E_MOD = 1000.0
NU = 0.3


def isotropic_voigt(E: float = E_MOD, nu: float = NU) -> tuple[np.ndarray, float]:
    """Tensorial-Voigt stiffness (shear 2 mu) and the shear modulus."""
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    one = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    return lam * np.outer(one, one) + 2.0 * mu * np.eye(6), mu


def element_stiffness(X: np.ndarray, kind: str, E: float = E_MOD, nu: float = NU) -> np.ndarray:
    """(n, 24, 24) element matrices: ``"stabilised"`` (K_0 + K_h) or ``"full"`` (2x2x2 rule)."""
    C, mu = isotropic_voigt(E, nu)
    geom = hex8_mean_geometry(X)
    MC = VOIGT_METRIC @ C
    if kind == "stabilised":
        Bbar = strain_operator(geom.mean_gradients)
        K0 = np.einsum("e,eki,kl,elj->eij", geom.volume, Bbar, MC, Bbar)
        h = hex8_hourglass_stiffness(X, mu)
        return K0 + hourglass_stiffness_matrix(h.basis, h.stabilisation)
    if kind == "full":
        Bg = strain_operator(geom.point_gradients)
        return np.einsum("eg,egki,kl,eglj->eij", geom.point_weights, Bg, MC, Bg)
    raise ValueError(kind)


def assemble(blocks: np.ndarray, conn: np.ndarray, nnodes: int) -> sp.csr_matrix:
    """Scatter (n, 24, 24) element blocks over node-major dofs."""
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(conn.shape[0], 24)
    rows = np.repeat(dofs, 24, axis=1).ravel()
    cols = np.tile(dofs, (1, 24)).ravel()
    return sp.coo_matrix((blocks.ravel(), (rows, cols)), shape=(3 * nnodes, 3 * nnodes)).tocsr()


def host_stiffness(mesh: Any, kind: str, E: float = E_MOD, nu: float = NU) -> sp.csr_matrix:
    """Global host stiffness of an ``InMemoryHex8Mesh``."""
    conn = mesh.El_dict["hexahedron"]["connectivity"].astype(np.int64)
    return assemble(element_stiffness(mesh.XYZnp[conn], kind, E, nu), conn, mesh.Nnodes)


def elastic_config(
    tmp_path: Path,
    hourglass_control: str,
    dirichlet: list[dict[str, Any]],
    *,
    integration: str = "reduced",
    E: float = E_MOD,
    nu: float = NU,
) -> dict[str, Any]:
    """Raw small-strain quasi-static single-material elastic config, no file output."""
    return {
        "name": "hex8_hourglass",
        "mesh": {
            "file": str(tmp_path / "mesh.inp"),
            "element_type": "hex8",
            "integration": integration,
            "hourglass_control": hourglass_control,
        },
        "physics": {"mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"}},
        "materials": [
            {"id": 0, "regions": [0], "type": "Elastic", "Elastic": {"E": E, "nu": nu, "rho": 1.0}}
        ],
        "boundary_conditions": {"dirichlet": dirichlet},
        "solver": {
            "time": {"total": 1.0, "dt": 1.0, "n_steps": 1},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-12,
                "atol": 1.0e-14,
                "maxiter": 50,
                "nk_eta_choice": "constant",
                "nk_eta_constant": 1.0e-10,
                "nk_krylov_maxiter": 2000,
            },
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 1_000_000, "fields": []},
    }


def build_elastic_manager(monkeypatch: Any, mesh: Any, raw: dict[str, Any]) -> Any:
    """Construct (not run) a ``UnifiedSimManager`` on ``mesh`` with MeshFactory patched."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _config: mesh))
    return UnifiedSimManager(config=SimConfig(**raw))
