"""End-to-end Newton solve with ``physics.mechanics.tl_tangent`` (#929).

A 2x2x2 HEX8 cube (PowerLawSimp, corotational TL route) is clamped at the bottom and pulled at
the top to 3x the uniaxial yield strain in three steps, with GMRES. The exact (unsymmetric)
tangent must converge every step in no more Newton iterations than the symmetric default.
"""

from __future__ import annotations

import gc
from pathlib import Path

import meshio
import numpy as np
import pytest
import taichi as ti

L = 0.025  # cube side, m
N_CELLS = 2
N_STEPS = 3
E_VAL = 200.0e9  # Pa
SIGMA0_VAL = 250.0e6  # Pa
TOP_DISPLACEMENT = 3.0 * SIGMA0_VAL / E_VAL * L  # m, 3x the uniaxial yield strain


def _write_cube_mesh(path: Path) -> Path:
    xs = np.linspace(0.0, L, N_CELLS + 1)
    points = np.array([[x, y, z] for z in xs for y in xs for x in xs])

    def node(i, j, k):
        return k * (N_CELLS + 1) ** 2 + j * (N_CELLS + 1) + i

    cells = np.array(
        [
            [
                node(i, j, k),
                node(i + 1, j, k),
                node(i + 1, j + 1, k),
                node(i, j + 1, k),
                node(i, j, k + 1),
                node(i + 1, j, k + 1),
                node(i + 1, j + 1, k + 1),
                node(i, j + 1, k + 1),
            ]
            for k in range(N_CELLS)
            for j in range(N_CELLS)
            for i in range(N_CELLS)
        ],
        dtype=np.int32,
    )
    meshio.Mesh(
        points=points,
        cells=[meshio.CellBlock("hexahedron", cells)],
        point_sets={
            "bottom": np.flatnonzero(np.isclose(points[:, 2], 0.0)).astype(np.int32),
            "top": np.flatnonzero(np.isclose(points[:, 2], L)).astype(np.int32),
        },
        cell_sets={"0": [np.arange(len(cells), dtype=np.int32)]},
    ).write(str(path))
    return path


def _config(mesh_path: Path, results: Path, tl_tangent: str):
    from tifem.Sim_managers.config.schema import SimConfig

    return SimConfig(
        name=f"tl_tangent_{tl_tangent}",
        mesh={"file": str(mesh_path), "element_type": "hex8", "dim": 3, "scale_factor": 1.0},
        physics={
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "quasi_static",
                "tl_tangent": tl_tangent,
            }
        },
        materials=[
            {
                "id": 0,
                "regions": [0],
                "type": "PowerLawSimp",
                "Elastic": {"E": E_VAL, "nu": 0.29, "rho": 7850.0},
                "Plastic": {"sigma0": SIGMA0_VAL, "K": 500.0e6, "n": 0.25},
                "Thermal": {
                    "thermal_expansion": 12.0e-6,
                    "specific_heat": 460.0,
                    "QT_factor": 0.0,
                    "conductivity": 45.0,
                },
            }
        ],
        boundary_conditions={
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                },
                {
                    "field": "displacement",
                    "region": "top",
                    "components": ["z"],
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": TOP_DISPLACEMENT,
                        "t_start": 0.0,
                        "t_end": float(N_STEPS),
                    },
                },
            ]
        },
        solver={
            "time": {"total": float(N_STEPS), "n_steps": N_STEPS, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "gmres",
                "preconditioner": "diagonal",
                "rtol": 1.0e-8,
                "atol": 1.0e-10,
                "maxiter": 30,
                "line_search": "armijo",
                "nk_eta_choice": "constant",
                "nk_eta_constant": 1.0e-10,
                "nk_krylov_maxiter": 1000,
            },
        },
        output={
            "directory": str(results),
            "frequency": 1000,
            "format": "vtu",
            "fields": ["displacement"],
        },
        optimization={"ti_type": "f64"},
    )


def _newton_iterations(tmp_path: Path, tl_tangent: str) -> tuple[list[int], bool, float]:
    """Run the ramp; return per-step Newton iterations, all-converged and the final max PEEQ."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    mesh_path = _write_cube_mesh(tmp_path / f"cube_{tl_tangent}.inp")
    results = tmp_path / f"results_{tl_tangent}"
    results.mkdir()
    mgr = UnifiedSimManager(config=_config(mesh_path, results, tl_tangent))
    integrator = mgr.components.fe_operators["mechanical"].integrator
    assert integrator._tl_tangent_symmetric is (tl_tangent == "symmetric")

    strategy = mgr.strategy
    step = strategy._step
    step_results = []

    def recording_step():
        result = step()
        step_results.append(result)
        return result

    strategy._step = recording_step
    mgr.run()
    peeq = float(mgr.components.fe_operators["mechanical"].sim.PEEQ.to_numpy().max())
    return (
        [int(r.iterations) for r in step_results],
        all(r.converged for r in step_results),
        peeq,
    )


@pytest.fixture(scope="module", autouse=True)
def _restore_taichi():
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def test_exact_tl_tangent_converges_in_no_more_newton_iterations(tmp_path):
    """Exact converges every step in no more Newton iterations than symmetric.

    Measured 2026-10-22, per step: symmetric [4, 5, 4], exact [4, 5, 4]; 21 s with a warm
    Taichi offline cache, ~5.5 min cold (compile). On the 3x3x3 cube with six steps (GMRES,
    eta 1e-10) the totals are 25 and 23.
    """
    sym_iters, sym_ok, sym_peeq = _newton_iterations(tmp_path, "symmetric")
    exact_iters, exact_ok, exact_peeq = _newton_iterations(tmp_path, "exact")

    assert sym_ok and exact_ok, (sym_iters, exact_iters)
    assert len(exact_iters) == len(sym_iters) == N_STEPS
    assert sym_peeq > 1.0e-4, "the ramp must yield, or the stress terms are not exercised"
    assert exact_peeq == pytest.approx(sym_peeq, rel=1e-6)
    assert sum(exact_iters) <= sum(sym_iters), (sym_iters, exact_iters)
