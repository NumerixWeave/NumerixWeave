"""Quasi-static tangent load predictor (``solver.mechanical.load_predictor``).

A 3x3x2 HEX8 TL Neo-Hookean block is clamped at ``z = 0`` and stretched at ``z = H``.
The predictor must solve the Dirichlet lifting ``K_ff du_f = -(R_f + K_fd du_d)`` at the
converged state (the linearised residual at the predicted start vanishes), lower the start
residual, and cut the Newton iterations of the ramp against ``load_predictor='none'``
with the same converged answer.

The same file checks ``solver.mechanical.residual_floor_factor`` (experimental). A stiff HEX8
column (E = 200 GPa, 50 mm x 50 mm x 150 mm) stretched by 1 nm has element forces of order
1 N, so ``||R||`` cannot go below about ``eps * ||sum_e |f^e| ||``. With ``atol`` and ``rtol``
far below that, every step ends ``'stagnated'`` (kept but reported unconverged). With the
factor set the operator assembles the scale and every step ends ``'converged_at_floor'``, at
the same displacement.
"""

from __future__ import annotations

import gc
from pathlib import Path

import meshio
import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.unified_manager import UnifiedSimManager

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


# Residual round-off floor (solver.mechanical.residual_floor_factor).

_FLOOR_EPS = {"f64": 2.0**-52, "f32": 2.0**-23}
_FLOOR_FACTOR = 64.0


def _write_floor_column(directory: Path) -> Path:
    mesh = hex8_box((2, 2, 6), (0.05, 0.05, 0.15), {})
    xyz = mesh.XYZnp
    hexes = mesh.get_connectivity_per_type()[0]
    lines = ["*NODE"]
    lines.extend(
        f"{i}, {float(x)!r}, {float(y)!r}, {float(z)!r}" for i, (x, y, z) in enumerate(xyz, 1)
    )
    lines.append("*ELEMENT, TYPE=C3D8")
    lines.extend(", ".join(map(str, (i, *(cell + 1)))) for i, cell in enumerate(hexes, 1))
    lines.extend(("*ELSET, ELSET=1", ", ".join(str(i) for i in range(1, len(hexes) + 1))))
    for name, z in (("bottom", xyz[:, 2].min()), ("top", xyz[:, 2].max())):
        nodes = np.flatnonzero(np.isclose(xyz[:, 2], z)) + 1
        lines.extend((f"*NSET, NSET={name}", ", ".join(map(str, nodes))))
    path = directory / "column.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run_floor(directory: Path, ti_type: str, factor: float | None):
    directory.mkdir()
    mechanical = {
        "type": "newton_krylov",
        "linear_solver": "cg",
        "preconditioner": "diagonal",
        "atol": 1e-20,
        "rtol": 1e-20,
        "maxiter": 30,
    }
    if factor is not None:
        mechanical["residual_floor_factor"] = factor
    raw = {
        "name": "residual_floor",
        **({} if factor is None else {"allow_experimental": True}),
        "mesh": {"file": str(_write_floor_column(directory)), "element_type": "hex8"},
        "physics": {"mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"}},
        "materials": [
            {
                "id": 1,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 2.0e11, "nu": 0.3, "rho": 7800.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                },
                {"field": "displacement", "region": "top", "components": ["z"], "value": 1e-9},
            ]
        },
        "solver": {"time": {"total": 1.0, "dt": 1.0 / 3.0}, "mechanical": mechanical},
        "optimization": {"ti_type": ti_type},
        "output": {"directory": str(directory / "out"), "format": "npz"},
    }
    config_path = directory / "column.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    sim = UnifiedSimManager(config_path=config_path)
    strategy = sim.strategy
    steps = []
    real_step = strategy._step

    def step():
        result = real_step()
        steps.append((result, dict(strategy._last_newton_diagnostics)))
        return result

    strategy._step = step
    sim.run()
    return sim, steps


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
@pytest.mark.parametrize("ti_type", ["f64", "f32"])
def test_steps_below_the_floor_end_converged_at_floor(tmp_path, ti_type):
    plain_sim, plain = _run_floor(tmp_path / "plain", ti_type, None)
    floor_sim, floor = _run_floor(tmp_path / "floor", ti_type, _FLOOR_FACTOR)
    assert len(plain) == len(floor) == 3

    # Without the scale the tolerance is out of reach: kept, unconverged, at the floor.
    for result, diag in plain:
        assert diag["status"] == "stagnated"
        assert result.converged is False and result.solver_failed is False

    op = floor_sim.components.fe_operators["mechanical"]
    for (result, diag), (_plain_result, plain_diag) in zip(floor, plain, strict=True):
        assert diag["status"] == "converged_at_floor", diag["reason"]
        assert result.converged is True and result.solver_failed is False
        assert result.metadata["newton"]["status"] == "converged_at_floor"
        floor_value = diag["residual_floor"]
        assert result.metadata["newton"]["residual_floor"] == floor_value
        assert diag["F_norm"] <= floor_value
        # eps * S tracks the residual the plain solve stagnated at.
        roundoff = floor_value / _FLOOR_FACTOR
        assert 0.25 < roundoff / plain_diag["F_norm"] < 4.0

    scale = op.residual_scale(floor_sim.strategy._get_constraints())
    assert scale == pytest.approx(
        floor[-1][1]["residual_floor"] / (_FLOOR_FACTOR * _FLOOR_EPS[ti_type]), rel=1e-2
    )

    u_plain = plain_sim.Displacement.to_numpy()
    u_floor = floor_sim.Displacement.to_numpy()
    rtol = 1e-10 if ti_type == "f64" else 1e-4
    np.testing.assert_allclose(u_floor, u_plain, rtol=0, atol=rtol * np.abs(u_plain).max())


def test_integrators_without_the_scatter_refuse_the_scale():
    from tifem.FE_integrators.FE_integrator_Disp_CompositeBoxel import CompositeBoxelIntegrator
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator as Elastic
    from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator as GTN
    from tifem.fe_operators.residual_scale import supports_abs_force

    assert Elastic.ABS_FORCE_SCATTER is True
    assert GTN.ABS_FORCE_SCATTER is False
    assert CompositeBoxelIntegrator.ABS_FORCE_SCATTER is False
    assert not supports_abs_force(())
    with pytest.raises(NotImplementedError):
        GTN.enable_abs_force(object.__new__(GTN), object())
