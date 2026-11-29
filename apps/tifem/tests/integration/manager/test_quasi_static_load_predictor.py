"""Quasi-static tangent load predictor (``solver.mechanical.load_predictor``).

A 3x3x2 HEX8 TL Neo-Hookean block is clamped at ``z = 0`` and stretched at ``z = H``.
The predictor must solve the Dirichlet lifting ``K_ff du_f = -(R_f + K_fd du_d)`` at the
converged state (the linearised residual at the predicted start vanishes), lower the start
residual, and cut the Newton iterations of the ramp against ``load_predictor='none'``
with the same converged answer.
"""

from __future__ import annotations

import gc
from pathlib import Path

import meshio
import numpy as np
import pytest
import taichi as ti

L = 0.01  # block side, m
H = 0.005  # block height, m
NXY, NZ = 3, 2
N_STEPS = 3
TOP_DISPLACEMENT = 0.05 * H  # 5 % nominal stretch at the end of the ramp


def _write_block_mesh(path: Path) -> Path:
    xs = np.linspace(0.0, L, NXY + 1)
    zs = np.linspace(0.0, H, NZ + 1)
    points = np.array([[x, y, z] for z in zs for y in xs for x in xs])

    def node(i, j, k):
        return k * (NXY + 1) ** 2 + j * (NXY + 1) + i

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
            for k in range(NZ)
            for j in range(NXY)
            for i in range(NXY)
        ],
        dtype=np.int32,
    )
    meshio.Mesh(
        points=points,
        cells=[meshio.CellBlock("hexahedron", cells)],
        point_sets={
            "bottom": np.flatnonzero(np.isclose(points[:, 2], 0.0)).astype(np.int32),
            "top": np.flatnonzero(np.isclose(points[:, 2], H)).astype(np.int32),
        },
        cell_sets={"0": [np.arange(len(cells), dtype=np.int32)]},
    ).write(str(path))
    return path


def _config(mesh_path: Path, results: Path, predictor: str):
    from tifem.Sim_managers.config.schema import SimConfig

    return SimConfig(
        name=f"load_predictor_{predictor}",
        mesh={"file": str(mesh_path), "element_type": "hex8", "dim": 3, "scale_factor": 1.0},
        physics={
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "quasi_static",
            }
        },
        materials=[
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7800.0},
                "HyperElastic": {"model": "neo_hookean", "mu": 80.77e9, "kappa": 175.0e9},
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
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-10,
                "atol": 1.0e-12,
                "maxiter": 50,
                "nk_eta_choice": "constant",
                "nk_eta_constant": 1.0e-10,
                "nk_krylov_maxiter": 2000,
                "load_predictor": predictor,
                "load_predictor_rtol": 1.0e-10,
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


def _reset_taichi() -> None:
    # free the previous program's objects first (see lesson L507)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)


@pytest.fixture(scope="module", autouse=True)
def _restore_taichi():
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _manager(tmp_path: Path, predictor: str):
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    _reset_taichi()
    mesh_path = _write_block_mesh(tmp_path / f"block_{predictor}.inp")
    results = tmp_path / f"results_{predictor}"
    results.mkdir()
    return UnifiedSimManager(config=_config(mesh_path, results, predictor))


def _run(tmp_path: Path, predictor: str):
    """Run the ramp; return per-step Newton iterations, all-converged and the final U."""
    mgr = _manager(tmp_path, predictor)
    strategy = mgr.strategy
    step = strategy._step
    results = []

    def recording_step():
        result = step()
        results.append(result)
        return result

    strategy._step = recording_step
    mgr.run()
    u = mgr.components.fe_operators["mechanical"].sim.Displacement.to_numpy()
    out = ([int(r.iterations) for r in results], all(r.converged for r in results), u)
    del mgr
    return out


def test_predictor_solves_the_dirichlet_lifting(tmp_path):
    """At the predicted start, ``P (R(u_n) + K(u_n) (u - u_n)) = 0`` and ``||R||`` drops."""
    from tifem.Sim_managers.strategies._load_predictor import TangentLoadPredictor

    mgr = _manager(tmp_path, "tangent")
    strategy = mgr.strategy
    strategy.initialize()
    assert isinstance(strategy._load_predictor, TangentLoadPredictor)
    sim = strategy._sim
    op = strategy._mech_op
    constraints = strategy._get_constraints()
    u_n = sim.Displacement.to_numpy()

    strategy._update_bcs(strategy._time + strategy._dt)
    strategy._predict_load_step()
    result = strategy._last_predictor
    u_pred = sim.Displacement.to_numpy()

    assert result.applied, result.reason
    assert result.start_norm < 1e-2 * result.reference_norm
    mask = constraints.mask.to_numpy().astype(bool)
    xd = constraints.xD.to_numpy()
    np.testing.assert_array_equal(u_pred[mask], xd[mask])
    assert np.abs(u_pred[~mask] - u_n[~mask]).max() > 0.0, "the interior must move"

    # linearised residual at u_n along the predicted increment
    sim.Displacement.from_numpy(u_n)
    op.update_operator(state=None)
    op.assemble_residual(sim.Displacement, sim, sim.Force)
    r_n = sim.Force.to_numpy()
    du = ti.Vector.field(3, ti.f64, shape=u_n.shape[0])
    k_du = ti.Vector.field(3, ti.f64, shape=u_n.shape[0])
    du.from_numpy(u_pred - u_n)
    op.apply_A(du, sim, k_du)
    lin = (r_n + k_du.to_numpy())[~mask]
    # scale: the free-DOF load of the boundary increment alone, K_fd du_d
    du.from_numpy(np.where(mask, u_pred - u_n, 0.0))
    op.apply_A(du, sim, k_du)
    k_fd = k_du.to_numpy()[~mask]
    assert np.linalg.norm(lin) <= 1e-8 * np.linalg.norm(k_fd)
    del mgr, strategy, sim, op, constraints


def test_predictor_cuts_newton_iterations_and_keeps_the_answer(tmp_path):
    """Same converged ramp with fewer Newton iterations per step than the plain start."""
    plain_iters, plain_ok, u_plain = _run(tmp_path, "none")
    pred_iters, pred_ok, u_pred = _run(tmp_path, "tangent")

    assert plain_ok and pred_ok, (plain_iters, pred_iters)
    assert len(pred_iters) == len(plain_iters) == N_STEPS
    assert all(p <= q for p, q in zip(pred_iters, plain_iters, strict=True)), (
        pred_iters,
        plain_iters,
    )
    assert sum(pred_iters) < sum(plain_iters), (pred_iters, plain_iters)
    np.testing.assert_allclose(u_pred, u_plain, rtol=0.0, atol=1e-10 * np.abs(u_plain).max())
