"""Diagonal (Jacobi) preconditioner on a 2x2x2 HEX8 mesh with shared nodes.

``Sim.GlobalDiag`` equals ``diag(K_global)`` assembled densely from the element
tangents (inverting per element and summing at shared nodes would not), and
``Precon_Ku`` applies ``r / GlobalDiag``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import meshio
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Material parameters — same elastic constants as demo10 mild steel.
# Yield is well above the test's strain magnitudes so we stay elastic and
# the constitutive return-mapping never activates the plastic branch
# (this lets us probe the preconditioner against a deterministic linear-
# elastic tangent assembled in the same code path that demo10 uses).
# ---------------------------------------------------------------------------
E_VAL = 200.0e9
NU_VAL = 0.29
RHO_VAL = 7850.0
SIGMA0_VAL = 250.0e6
K_HARD = 500.0e6
N_HARD = 0.25

# 2×2×2 unit cube: side L, 27 nodes on a uniform 3×3×3 lattice.
L = 0.025  # matches demo10 scale
N_PER_SIDE = 3  # 3 nodes per axis ⇒ 27 nodes total
N_ELEM_PER_SIDE = N_PER_SIDE - 1  # 2 sub-cubes per axis ⇒ 8 elements

EPS_ELASTIC = 1.0e-4
GAMMA_ELASTIC = 1.0e-4


# ---------------------------------------------------------------------------
# 2×2×2 hex8 mesh builder.
# ---------------------------------------------------------------------------
def _build_2x2x2_mesh() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return ``(points, conn, point_sets)`` for a 2×2×2 hex8 unit cube.

    Node ordering: lexicographic over (k, j, i) with i fastest, so node
    ``(i, j, k)`` has linear index ``k * 9 + j * 3 + i``. Hex8 connectivity
    follows the meshio / VTK convention (bottom face CCW, then top face
    CCW): ``[v000, v100, v110, v010, v001, v101, v111, v011]``.
    """
    coords = []
    for k in range(N_PER_SIDE):
        for j in range(N_PER_SIDE):
            for i in range(N_PER_SIDE):
                coords.append((i * (L / 2), j * (L / 2), k * (L / 2)))
    points = np.asarray(coords, dtype=np.float64)

    def lin(i: int, j: int, k: int) -> int:
        return k * 9 + j * 3 + i

    conn: list[list[int]] = []
    for k in range(N_ELEM_PER_SIDE):
        for j in range(N_ELEM_PER_SIDE):
            for i in range(N_ELEM_PER_SIDE):
                conn.append(
                    [
                        lin(i, j, k),
                        lin(i + 1, j, k),
                        lin(i + 1, j + 1, k),
                        lin(i, j + 1, k),
                        lin(i, j, k + 1),
                        lin(i + 1, j, k + 1),
                        lin(i + 1, j + 1, k + 1),
                        lin(i, j + 1, k + 1),
                    ]
                )
    conn_np = np.asarray(conn, dtype=np.int32)
    assert conn_np.shape == (8, 8)

    # Face point sets — needed for the BCContextFactory to build a constraint
    # policy. We never apply BCs here (Displacement is overwritten directly),
    # but the schema validator requires the named regions to exist.
    def face(mask) -> np.ndarray:
        return np.asarray([n for n, p in enumerate(points) if mask(p)], dtype=np.int32)

    point_sets = {
        "face_x0": face(lambda p: p[0] == 0.0),
        "face_x1": face(lambda p: p[0] == L),
        "face_y0": face(lambda p: p[1] == 0.0),
        "face_y1": face(lambda p: p[1] == L),
        "face_z0": face(lambda p: p[2] == 0.0),
        "face_z1": face(lambda p: p[2] == L),
        "sym_x": face(lambda p: p[0] == 0.0),
        "sym_y": face(lambda p: p[1] == 0.0),
        "bottom": face(lambda p: p[2] == 0.0),
        "top": face(lambda p: p[2] == L),
    }
    return points, conn_np, point_sets


def _write_2x2x2_mesh(path: Path) -> Path:
    if path.suffix != ".inp":
        path = path.with_suffix(".inp")
    points, conn, point_sets = _build_2x2x2_mesh()
    cell_sets = {"0": [np.arange(conn.shape[0], dtype=np.int32)]}
    mesh = meshio.Mesh(
        points=points,
        cells=[meshio.CellBlock("hexahedron", conn.copy())],
        point_sets={k: v.copy() for k, v in point_sets.items()},
        cell_sets=cell_sets,
    )
    mesh.write(str(path))
    return path


# ---------------------------------------------------------------------------
# Sim config builder — elastic-loading-only PowerLawSimp regression rig.
# ---------------------------------------------------------------------------
def _build_config(mesh_path: Path, results_dir: Path) -> Any:
    from tifem.Sim_managers.config.schema import SimConfig

    raw = {
        "name": "regression_jacobi_precon_multi_element",
        "mesh": {
            "file": str(mesh_path),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "quasi_static",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "PowerLawSimp",
                "Elastic": {"E": E_VAL, "nu": NU_VAL, "rho": RHO_VAL},
                "Plastic": {"sigma0": SIGMA0_VAL, "K": K_HARD, "n": N_HARD},
                "Thermal": {
                    "thermal_expansion": 12.0e-6,
                    "specific_heat": 460.0,
                    "QT_factor": 0.0,
                    "conductivity": 45.0,
                },
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "sym_x",
                    "components": ["x"],
                    "value": 0.0,
                },
                {
                    "field": "displacement",
                    "region": "sym_y",
                    "components": ["y"],
                    "value": 0.0,
                },
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["z"],
                    "value": 0.0,
                },
            ],
        },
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
    return SimConfig(**raw)


@pytest.fixture(scope="module")
def multi_element_manager(tmp_path_factory):
    """One UnifiedSimManager on the 2x2x2 mesh, shared by the tests (compiled once)."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    tmp_path = tmp_path_factory.mktemp("jacobi_2x2x2")
    mesh_path = _write_2x2x2_mesh(tmp_path / "cube_2x2x2.inp")
    results = tmp_path / "results"
    results.mkdir(exist_ok=True)
    return UnifiedSimManager(config=_build_config(mesh_path, results))


# ---------------------------------------------------------------------------
# Helpers driving the integrator at the field level.
# ---------------------------------------------------------------------------
def _eps_to_grad(eps_voigt: np.ndarray) -> np.ndarray:
    e = eps_voigt
    return np.array(
        [
            [e[0], 0.5 * e[3], 0.5 * e[4]],
            [0.5 * e[3], e[1], 0.5 * e[5]],
            [0.5 * e[4], 0.5 * e[5], e[2]],
        ],
        dtype=np.float64,
    )


def _set_displacement_uniform(sim, eps_voigt: np.ndarray) -> None:
    H = _eps_to_grad(eps_voigt)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    U = X @ H.T
    sim.Displacement.from_numpy(U.astype(np.float64))
    sim.dU.fill(0.0)


def _reset_state(sim) -> None:
    sim.Stress.fill(0.0)
    sim.Strain.fill(0.0)
    if hasattr(sim, "Stress0"):
        sim.Stress0.fill(0.0)
    if hasattr(sim, "Strain0"):
        sim.Strain0.fill(0.0)
    if hasattr(sim, "PEEQ"):
        sim.PEEQ.fill(0.0)
    if hasattr(sim, "EPrate"):
        sim.EPrate.fill(0.0)
    if hasattr(sim, "El_Temp"):
        sim.El_Temp.fill(0.0)


def _assemble_dense_K(sim) -> np.ndarray:
    """Walk ICON + Ktangent and assemble the dense global K (NDOF×NDOF).

    Reference computation: independent of Sim.GlobalDiag, so the multi-
    element check ``GlobalDiag == diag(K_global)`` is a real assertion
    rather than a tautology.
    """
    nelm = int(sim.NELM)
    nverts = int(sim.nverts)
    dim = int(sim.dim)
    nnodes = int(sim.Nnodes)
    ndof = nnodes * dim

    icon = np.asarray(sim.ICON.to_numpy(), dtype=np.int64)  # (NELM, nverts)
    ktan = np.asarray(sim.Ktangent.to_numpy(), dtype=np.float64)
    # Ktangent is (NELM, nverts*dim, nverts*dim).
    assert ktan.shape == (nelm, nverts * dim, nverts * dim)

    K_global = np.zeros((ndof, ndof), dtype=np.float64)
    for e in range(nelm):
        for i in range(nverts):
            gi = int(icon[e, i])
            for ci in range(dim):
                row = gi * dim + ci
                for j in range(nverts):
                    gj = int(icon[e, j])
                    for cj in range(dim):
                        col = gj * dim + cj
                        K_global[row, col] += ktan[e, i * dim + ci, j * dim + cj]
    return K_global


def _trigger_assembly(mgr, eps_voigt: np.ndarray) -> None:
    """Set displacement, archive state once so the predictor sees ``Δε = ε``,
    then call ``update_operator`` so the integrator's
    ``Calc_Element_Stiffness`` fires with the configured strain state."""
    mech = mgr.components.fe_operators["mechanical"]
    sim = mech.sim
    _reset_state(sim)
    _set_displacement_uniform(sim, eps_voigt)
    sim.dt = 1.0
    mech.update_operator(state=None)


class TestJacobiPreconMultiElement:
    def test_global_diag_matches_dense_diag(self, multi_element_manager) -> None:
        """Uniaxial + shear strain, so element cross terms do not vanish by symmetry."""
        eps = np.array([EPS_ELASTIC, 0.0, 0.0, GAMMA_ELASTIC, 0.0, 0.0])
        _trigger_assembly(multi_element_manager, eps)
        sim = multi_element_manager.components.fe_operators["mechanical"].sim

        gdiag = np.asarray(sim.GlobalDiag.to_numpy(), dtype=np.float64)
        K_global = _assemble_dense_K(sim)
        diag_K = np.diag(K_global)

        assert np.allclose(gdiag.flatten(), diag_K, rtol=1e-12, atol=0), (
            "GlobalDiag mismatch under uniaxial + shear loading: "
            f"max abs err = {np.max(np.abs(gdiag.flatten() - diag_K)):.3e}"
        )

    def test_precon_ku_applies_inverse_global_diag(self, multi_element_manager) -> None:
        """``z = r / max(GlobalDiag, 1e-10)``, equal to ``diag(K_global)^-1 r``."""
        eps = np.array([EPS_ELASTIC, 0.0, 0.0, GAMMA_ELASTIC, 0.0, 0.0])
        _trigger_assembly(multi_element_manager, eps)
        mech = multi_element_manager.components.fe_operators["mechanical"]
        sim = mech.sim
        integrator = mech.integrator

        rng = np.random.default_rng(seed=0xC0FFEE)
        r_np = rng.standard_normal((int(sim.Nnodes), int(sim.dim)))

        r_field = sim.Force
        z_field = sim.dU
        r_field.from_numpy(r_np.astype(np.float64))
        z_field.fill(0.0)

        integrator.Precon_Ku(r_field, z_field)

        z_np = np.asarray(z_field.to_numpy(), dtype=np.float64)
        gdiag = np.asarray(sim.GlobalDiag.to_numpy(), dtype=np.float64)
        z_expected = r_np / np.maximum(gdiag, 1e-10)

        assert np.allclose(z_np, z_expected, rtol=1e-12, atol=0)

        # And the assertion plumbs through to the dense K reference.
        K_global = _assemble_dense_K(sim)
        diag_K = np.diag(K_global).reshape(int(sim.Nnodes), int(sim.dim))
        z_from_dense = r_np / np.maximum(diag_K, 1e-10)
        assert np.allclose(z_np, z_from_dense, rtol=1e-12, atol=0)
