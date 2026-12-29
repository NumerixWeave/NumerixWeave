"""A Law card on the HEX8 of an installed ``element/1`` table equals the same card on the class
HEX8, on implicit quasi-statics, through the real manager, strategy and Newton-Krylov solver.

The example table holds the class's nodes and 2x2x2 Gauss rule with its points in another
order; stress and state are compared after mapping the table's points to the class's.

* the assembled element tangents agree to 1e-12 in a nonproportional plastic state, and the
  elastic tangent of the table element has exactly six zero-energy modes;
* a nonproportional run on distorted elements with free nodes agrees in displacement, stress
  and state to 1e-10;
* the quasi-static run of demo 31 (one cube, two cycles of uniaxial stress) agrees to 1e-12.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml
from _helpers.law_package import HEX8_TABLE, install_elements

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

DEMO = Path(__file__).resolve().parents[5] / "examples/fem/demos/31_chaboche_cyclic_cube"
H = 1.0e-3  # element edge [m]
LAW = {
    "name": "Chaboche",
    "params": {
        "sigma0": 200.0e6,
        "Q": 100.0e6,
        "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
    },
}
# Top face: tension along z first, then shear along x with the tension held.
NONPROPORTIONAL = {
    "z": [(0.0, 0.0), (1.0, 3.0e-3), (2.0, 3.0e-3)],
    "x": [(0.0, 0.0), (1.0, 0.0), (2.0, 4.0e-3)],
}
N_STEPS = 6


def _write_mesh(path, nodes, elements, nsets=()):
    lines = ["*NODE"] + [
        f"{i + 1}, {float(x)!r}, {float(y)!r}, {float(z)!r}" for i, (x, y, z) in enumerate(nodes)
    ]
    lines.append("*ELEMENT, TYPE=C3D8")
    lines += [f"{e + 1}, " + ", ".join(str(n + 1) for n in conn) for e, conn in enumerate(elements)]
    lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(len(elements)))]
    for name, ids in nsets:
        lines += [f"*NSET, NSET={name}", ", ".join(str(i + 1) for i in ids)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _block_raw(folder: Path):
    """2 x 2 x 2 distorted elements, bottom fixed, top moved on ``NONPROPORTIONAL``; the
    middle layer of nodes is free."""
    rng = np.random.default_rng(3)
    index, nodes = {}, []
    for k in range(3):
        for j in range(3):
            for i in range(3):
                index[(i, j, k)] = len(nodes)
                nodes.append(tuple((np.array([i, j, k], float) + rng.uniform(-0.15, 0.15, 3)) * H))
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    corners += [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    elements = [
        [index[(i + a, j + b, k + c)] for a, b, c in corners]
        for k in range(2)
        for j in range(2)
        for i in range(2)
    ]
    nsets = [(name, [n for (i, j, k), n in index.items() if k == level])
             for name, level in (("bottom", 0), ("top", 2))]  # fmt: skip
    mesh = _write_mesh(folder / "block.inp", nodes, elements, nsets)
    dirichlet = [
        {"field": "displacement", "region": "bottom", "components": ["x", "y", "z"], "value": 0.0},
        {"field": "displacement", "region": "top", "components": ["y"], "value": 0.0},
    ]
    for comp, table in NONPROPORTIONAL.items():
        dirichlet.append(
            {"field": "displacement", "region": "top", "components": [comp],
             "value": {"type": "tabular", "table": [[t, v * 2 * H] for t, v in table]}}
        )  # fmt: skip
    return {
        "name": "table_element_quasi_static",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Law",
                "Physical": {"rho": 7850.0},
                "Elastic": {"E": 200.0e9, "nu": 0.3},
                "Law": deepcopy(LAW),
            }
        ],
        "boundary_conditions": {"dirichlet": dirichlet, "loads": []},
        "solver": {
            "time": {"total": 2.0, "dt": 2.0 / N_STEPS, "n_steps": N_STEPS},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "gmres",
                "preconditioner": "diagonal",
                "rtol": 1.0e-11,
                "atol": 1.0e-9,
                "nk_krylov_maxiter": 400,
            },
        },
        "output": {"directory": str(folder / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }


def _demo_raw(folder: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("demo31_run", DEMO / "run.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    raw = yaml.safe_load((DEMO / "config_quasi_static.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(demo.write_cube(folder / "cube.inp"))
    raw["output"]["directory"] = str(folder / "fields")
    raw["output"]["fields"] = ["stress", "p"]
    return raw


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _pair(tmp_path, monkeypatch, make_raw):
    install_elements(tmp_path / "site", monkeypatch)
    managers = {}
    for name in ("class", "table"):
        folder = tmp_path / name
        folder.mkdir()
        raw = make_raw(folder)
        if name == "table":
            raw["mesh"]["table_element"] = HEX8_TABLE
        managers[name] = _manager(raw)
    return managers


def _integrator(manager):
    return manager.components.fe_operators["mechanical"].integrator


def _point_map(managers) -> np.ndarray:
    points = {name: m.element.GPs.to_numpy() for name, m in managers.items()}
    distance = np.abs(points["table"][:, None, :] - points["class"][None, :, :]).max(axis=2)
    assert np.all(distance.min(axis=1) == 0.0)
    order = distance.argmin(axis=1)
    assert type(managers["table"].element).__name__ == "TableElement"
    assert not np.array_equal(order, np.arange(len(order))), "the orders should differ"
    return order


def _relative(a, b, scale=None) -> float:
    scale = np.abs(b).max() if scale is None else scale
    difference = float(np.abs(a - b).max())
    return difference / scale if scale > 0.0 else difference


def _step(strategy, step):
    strategy._step_count = step
    result = strategy._advance()
    strategy._time = result.time
    return result


def _results(managers, order):
    found = {}
    for name, manager in managers.items():
        sim = manager.strategy._get_sim()
        take = (lambda a: a) if name == "class" else (lambda a: a[:, np.argsort(order)])
        found[name] = {
            "displacement": sim.Displacement.to_numpy(),
            "stress": take(sim.Stress.to_numpy()),
            "state": take(_integrator(manager).state_committed.to_numpy()),
        }
    return found


def _compare(found, limit):
    a, b = found["table"], found["class"]
    stress_scale = np.abs(b["stress"]).max()
    errors = {
        "displacement": _relative(a["displacement"], b["displacement"]),
        "stress": _relative(a["stress"], b["stress"]),
        "p": _relative(a["state"][..., 0], b["state"][..., 0]),
        "backstress": _relative(a["state"][..., 1:], b["state"][..., 1:], stress_scale),
    }
    print({k: f"{v:.2e}" for k, v in errors.items()})
    assert max(errors.values()) <= limit, errors
    assert b["state"][..., 0].max() > 1e-4, "the path must reach the plastic range"


def test_the_element_tangents_equal_the_class_and_have_six_rigid_modes(tmp_path, monkeypatch):
    managers = _pair(tmp_path, monkeypatch, _block_raw)
    tangents, elastic = {}, {}
    for name, manager in managers.items():
        strategy = manager.strategy
        strategy.initialize()
        integrator = _integrator(manager)
        sim = strategy._get_sim()
        sim.dt = 1.0  # a quasi-static law update takes dt = 1; set by the first step otherwise
        integrator.Calc_Element_Stiffness()  # at zero displacement: the elastic tangent
        elastic[name] = sim.Ktangent.to_numpy()
        displacements = []
        for step in range(1, N_STEPS):  # into the shear leg
            assert _step(strategy, step).converged
            displacements.append(sim.Displacement.to_numpy().copy())
        # one step further along the path: a plastic state on a nonproportional path
        sim.Displacement.from_numpy(2.0 * displacements[-1] - displacements[-2])
        sim.Force.fill(0.0)
        integrator.Calc_Inner_Force()
        p_committed = integrator.state_committed.to_numpy()[..., 0]
        assert (integrator.state_trial.to_numpy()[..., 0] > p_committed).all()
        integrator.Calc_Element_Stiffness()
        assert integrator.failure_flag[None] == 0
        tangents[name] = sim.Ktangent.to_numpy()
    error = _relative(tangents["table"], tangents["class"])
    elastic_error = _relative(elastic["table"], elastic["class"])
    K = tangents["class"]
    asym = np.abs(K - np.transpose(K, (0, 2, 1))).max() / np.abs(K).max()
    print(f"plastic tangent {error:.2e}, elastic tangent {elastic_error:.2e}, asym {asym:.1e}")
    assert asym > 1e-6, "the plastic tangent is not symmetric"
    assert error <= 1e-12 and elastic_error <= 1e-12
    for element in elastic["table"]:
        values = np.linalg.eigvalsh(0.5 * (element + element.T))
        zero = np.abs(values) <= 1e-10 * values.max()
        assert zero.sum() == 6 and values.min() >= -1e-10 * values.max()


def test_a_nonproportional_run_on_distorted_elements_equals_the_class(tmp_path, monkeypatch):
    managers = _pair(tmp_path, monkeypatch, _block_raw)
    order = _point_map(managers)
    for manager in managers.values():
        strategy = manager.strategy
        strategy.initialize()
        for step in range(1, N_STEPS + 1):
            assert _step(strategy, step).converged
    found = _results(managers, order)
    middle = np.abs(found["class"]["displacement"][9:18]).max()
    assert middle > 0.1 * np.abs(found["class"]["displacement"]).max(), "free nodes move"
    _compare(found, 1e-10)


def test_demo_31_quasi_static_on_the_table_element_equals_the_class(tmp_path, monkeypatch):
    managers = _pair(tmp_path, monkeypatch, _demo_raw)
    order = _point_map(managers)
    for manager in managers.values():
        manager.run()
    steps = {name: m.strategy._step_count for name, m in managers.items()}
    assert steps["table"] == steps["class"] == 80
    found = _results(managers, order)
    _compare(found, 1e-12)
    written = {name: sorted((tmp_path / name / "fields").glob("step_*")) for name in managers}
    assert len(written["table"]) == len(written["class"]) >= 40
    scales = {"stress.npy": np.abs(found["class"]["stress"]).max(),
              "p.npy": found["class"]["state"][..., 0].max()}  # fmt: skip
    worst = 0.0
    for table_step, class_step in zip(written["table"], written["class"], strict=True):
        for field, scale in scales.items():
            a = np.load(table_step / field)[:, np.argsort(order)]
            worst = max(worst, _relative(a, np.load(class_step / field), scale))
    print(f"written steps: {worst:.2e}")
    assert worst <= 1e-12
