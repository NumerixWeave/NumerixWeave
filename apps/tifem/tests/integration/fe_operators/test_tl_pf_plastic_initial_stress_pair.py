"""The default TL tangent of the phase-field plastic route carries the full initial-stress pair.

With ``geometric_stiffness: true`` the corotational tangent adds K_geo and, to the material
modulus, the pull-back stress modulus of the same (degraded) PK2 stress, as the plain plastic
route does. K_geo alone is no closer to the residual than neither term. Checked two ways:

* the tangent action against central differences of the internal force on the hand-set
  plastic states of ``test_consistent_tl_tangent_phase_field.py`` (nodal phase field 0.1 to
  0.8, tension and compression), at the level of the plain plastic route on similar states
  (5e-3 to 6e-3; K_geo alone gave 1.4e-2 and 3.3e-2);
* Newton iterations on a 3^3 HEX8 block stretched 1 % while turning 30 degrees, against the same
  run with ``geometric_stiffness: false`` (K_geo alone took one more iteration per step).
"""

from __future__ import annotations

import csv
import gc
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_SIZES = (1e-6, 1e-7, 1e-8, 1e-9)  # [m] on 0.01 m elements


@pytest.fixture(scope="module", autouse=True)
def _release_taichi():
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _phase_field_states():
    path = Path(__file__).with_name("test_consistent_tl_tangent_phase_field.py")
    spec = importlib.util.spec_from_file_location("_pf_tangent_states", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_tangent_matches_central_differences_at_the_plain_route_level(tmp_path):
    states = _phase_field_states()
    mesh = hw.write_hex8_cube(tmp_path / "cube.inp", 2)
    raw = hw.raw_config(
        mesh,
        tmp_path,
        tl_tangent="symmetric",
        linear_solver="cg",
        materials=[hw.phase_field_card(0, "spall", "none")],
        phase_field="spall",
    )
    step = hw.build(raw, local_tolerance=1e-13)
    direction = np.random.default_rng(21).standard_normal(step.points.shape)
    for sign in (1.0, -1.0):
        u, _peeq0 = states._state(step, sign)
        errors = hw.directional_errors(step, u, direction, _SIZES)
        assert errors.min() < 8e-3, (sign, errors)
    assert not step.failed()


def _block_mesh(path: Path, n: int, side: float) -> Path:
    import meshio

    m = n + 1
    xs = np.linspace(0.0, side, m)
    points = np.array([[x, y, z] for z in xs for y in xs for x in xs])

    def nid(i, j, k):
        return i + m * (j + m * k)

    cells = np.array(
        [
            [
                nid(i, j, k),
                nid(i + 1, j, k),
                nid(i + 1, j + 1, k),
                nid(i, j + 1, k),
                nid(i, j, k + 1),
                nid(i + 1, j, k + 1),
                nid(i + 1, j + 1, k + 1),
                nid(i, j + 1, k + 1),
            ]
            for k in range(n)
            for j in range(n)
            for i in range(n)
        ],
        dtype=np.int64,
    )
    sets = {"pin": np.array([nid(n // 2, n // 2, 0)])}
    for i in range(m):
        sets[f"bx_{i}"] = np.array([nid(i, j, 0) for j in range(m)])
        sets[f"tx_{i}"] = np.array([nid(i, j, n) for j in range(m)])
    meshio.Mesh(
        points=points,
        cells=[meshio.CellBlock("hexahedron", cells)],
        point_sets=sets,
        cell_sets={"0": [np.arange(len(cells))]},
    ).write(str(path), file_format="abaqus")
    return path


def _rotated_block_newton_iterations(out: Path, geometric_stiffness: bool) -> list[int]:
    """Newton iterations per step of the 3^3 block, stretched 1 % and turned 30 deg in 4 steps of 10."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    n, side, n_steps, n_run = 3, 0.01, 10, 4
    times = np.linspace(0.0, 1.0, n_steps + 1)
    dirichlet = [{"field": "displacement", "region": "pin", "components": ["y"], "value": 0.0}]
    for face, z0 in (("bx", 0.0), ("tx", side)):
        for i in range(n + 1):
            x0 = side * i / n
            table = {"x": [], "z": []}
            for t in times:
                angle = math.radians(30.0) * t
                z = z0 * (1.0 + 0.01 * t)
                table["x"].append([float(t), math.cos(angle) * x0 + math.sin(angle) * z - x0])
                table["z"].append([float(t), -math.sin(angle) * x0 + math.cos(angle) * z - z0])
            for component, values in table.items():
                dirichlet.append(
                    {
                        "field": "displacement",
                        "region": f"{face}_{i}",
                        "components": [component],
                        "value": {"type": "tabular", "table": values},
                    }
                )
    card = {
        "id": 0,
        "regions": [0],
        "type": "PowerLawSimp",
        "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7850.0},
        "Plastic": {"sigma0": 250.0e6, "K": 500.0e6, "n": 0.25},
        "Thermal": {
            "thermal_expansion": 1.2e-5,
            "specific_heat": 460.0,
            "QT_factor": 0.0,
            "conductivity": 45.0,
        },
        "PF_model": {
            "pf_type": "spall",
            "params": {
                "model": "canonical",
                "Gc": 1000.0,
                "ell": 2.0e-3,
                "xi": 1.0,
                "a1": 1.0,
                "a2": 0.0,
            },
            "deviatoric_spall_closure": "none",
        },
    }
    raw = {
        "name": "tl_pf_rotated_block",
        # The default canonical law is below its onset-convexity floor.
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {
            "file": str(_block_mesh(out / "block.inp", n, side)),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "geometric_stiffness": geometric_stiffness,
                "analysis_type": "quasi_static",
            },
            "thermal": {"enabled": False, "initial_temperature": 293.15},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "damage_solver",
            },
        },
        "materials": [card],
        "boundary_conditions": {"dirichlet": dirichlet},
        "solver": {
            "time": {"total": n_run / n_steps, "n_steps": n_run, "dt": 1.0 / n_steps},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-7,
                "atol": 1.0e-10,
                "maxiter": 50,
                "line_search": "armijo",
                "nk_eta_choice": "constant",
                "nk_eta_constant": 1.0e-3,
                "nk_krylov_maxiter": 500,
            },
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": 10,
                "stagger_tol": 1.0e-4,
                "phi_solver": {"type": "fista", "rtol": 1.0e-8, "maxiter": 200},
            },
        },
        "output": {
            "directory": str(out / "results"),
            "frequency": 100000,
            "format": "vtu",
            "fields": ["displacement"],
        },
        "optimization": {"ti_type": "f64", "enable_morton_sort": False},
        "debug": {"solver_iteration_csv": str(out / "newton.csv")},
    }
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    UnifiedSimManager(config=SimConfig(**raw)).run()
    per_step: dict[int, int] = {}
    with open(out / "newton.csv") as handle:
        for row in csv.DictReader(handle):
            per_step[int(row["step"])] = per_step.get(int(row["step"]), 0) + 1
    return [per_step[k] for k in sorted(per_step)]


@pytest.mark.slow
def test_rotated_block_needs_no_more_newton_iterations_than_without_the_pair(tmp_path):
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    with_pair = _rotated_block_newton_iterations(tmp_path / "on", True)
    without = _rotated_block_newton_iterations(tmp_path / "off", False)
    assert len(with_pair) == len(without) == 4
    assert sum(with_pair) <= sum(without), (with_pair, without)
