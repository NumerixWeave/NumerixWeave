"""A Law card on the HEX8 of an installed ``element/1`` table equals the same card on the class
HEX8, on explicit dynamics, through the real manager and strategy.

The example table holds the class's nodes and 2x2x2 Gauss rule with its points in another
order, so stress and state are compared point by point after mapping the table's points to
the class's.

* the lumped mass and the internal force on a distorted patch agree to 1e-13;
* a short cyclic run on a distorted patch with free nodes agrees in displacement, stress
  and state to 1e-12;
* demo 31 (one cube, two strain cycles) agrees to 1e-12, and its run metadata records the
  table with its package and hashes;
* a second run into the same VTU output directory keeps its own run metadata, and the dump
  records the table's point rule.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml
from _helpers.law_package import HEX8_TABLE, install_elements

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

DEMO = Path(__file__).resolve().parents[5] / "examples/fem/demos/31_chaboche_cyclic_cube"
H = 1.0e-3  # element edge [m]
DT = 1.0e-9
SEGMENT = 100  # steps per leg of the cyclic path
LAW = {
    "name": "Chaboche",
    "params": {
        "sigma0": 200.0e6,
        "Q": 100.0e6,
        "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
    },
}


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


def _patch_mesh(path, nx=2, ny=2, nz=1, perturb=0.15, seed=3):
    """Distorted HEX8 grid with node sets ``bottom`` (k = 0) and ``top`` (k = nz)."""
    rng = np.random.default_rng(seed)
    index, nodes = {}, []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                x = np.array([i, j, k], float) * H + rng.uniform(-perturb, perturb, 3) * H
                index[(i, j, k)] = len(nodes)
                nodes.append(tuple(x))
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    corners += [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    elements = [
        [index[(i + a, j + b, k + c)] for a, b, c in corners]
        for k in range(nz)
        for j in range(ny)
        for i in range(nx)
    ]
    bottom = [n for (i, j, k), n in index.items() if k == 0]
    top = [n for (i, j, k), n in index.items() if k == nz]
    return _write_mesh(path, nodes, elements, [("bottom", bottom), ("top", top)])


def _patch_raw(folder: Path, legs=(1.0, -1.0, 1.0)):
    mesh = _patch_mesh(folder / "patch.inp")
    times = [0.0] + [(i + 1) * SEGMENT * DT for i in range(len(legs))]

    def table(amplitude):
        return {"type": "tabular", "table": [[t, a * amplitude] for t, a in zip(times, (0, *legs))]}

    return {
        "name": "table_element_explicit",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "explicit_dynamic",
                "geometric_stiffness": False,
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
        "boundary_conditions": {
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
                    "value": table(4.0e-6),
                },
                {
                    "field": "displacement",
                    "region": "top",
                    "components": ["x"],
                    "value": table(2.0e-6),
                },
            ],
            "loads": [],
        },
        "solver": {
            "time": {"total": DT * SEGMENT * len(legs), "dt": DT, "cfl_factor": 0.8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(folder / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _pair(tmp_path, monkeypatch, make_raw):
    """The same configuration on the class HEX8 and on the installed table."""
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


def point_map(managers) -> np.ndarray:
    """``order[t]``: the class point at the place of the table's point ``t``."""
    points = {name: m.element.GPs.to_numpy() for name, m in managers.items()}
    distance = np.abs(points["table"][:, None, :] - points["class"][None, :, :]).max(axis=2)
    order = distance.argmin(axis=1)
    assert np.all(distance.min(axis=1) == 0.0) and len(set(order.tolist())) == len(order)
    assert not np.array_equal(order, np.arange(len(order))), "the orders should differ"
    return order


def _relative(a, b, scale=None) -> float:
    """Largest difference over ``scale``, by default the largest value of ``b``; arrays that
    are zero both are equal."""
    scale = np.abs(b).max() if scale is None else scale
    difference = float(np.abs(a - b).max())
    return difference / scale if scale > 0.0 else difference


def _snapshot(manager, order=None):
    sim = manager.strategy._get_sim()
    integrator = _integrator(manager)
    take = (lambda a: a) if order is None else (lambda a: a[:, np.argsort(order)])
    return {
        "displacement": sim.Displacement.to_numpy(),
        "stress": take(sim.Stress.to_numpy()),
        "state": take(integrator.state_committed.to_numpy()),
    }


def _compare(results, limit):
    a, b = results["table"], results["class"]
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


def _nonuniform_displacement(sim, scale=5.0e-4, seed=5):
    x = sim.position.to_numpy()
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1.0, 1.0, (3, 3))
    b = rng.uniform(-1.0, 1.0, (3, 3))
    return scale * (0.2 * x @ a.T + (x * x) @ b.T / H)


def test_mass_and_force_equal_the_class_on_a_distorted_patch(tmp_path, monkeypatch):
    managers = _pair(tmp_path, monkeypatch, _patch_raw)
    order = point_map(managers)
    assert type(managers["table"].element).__name__ == "TableElement"
    mass, force, stress, state = {}, {}, {}, {}
    for name, manager in managers.items():
        strategy = manager.strategy
        strategy.initialize()
        sim = strategy._get_sim()
        mass[name] = sim.Mass.to_numpy()
        sim.Displacement.from_numpy(_nonuniform_displacement(sim))
        strategy._update_stress()
        strategy._assemble_internal_forces()
        force[name] = sim.Force.to_numpy()
        take = (lambda a: a) if name == "class" else (lambda a: a[:, np.argsort(order)])
        stress[name] = take(sim.Stress.to_numpy())
        state[name] = take(_integrator(manager).state_trial.to_numpy())
    p = state["class"][..., 0]
    assert (p > 0).any() and (p == 0).any(), "the patch must mix plastic and elastic points"
    mass_error = float(np.abs(mass["table"] - mass["class"]).max() / np.abs(mass["class"]).max())
    force_error = _relative(force["table"], force["class"])
    stress_error = _relative(stress["table"], stress["class"])
    print(f"mass {mass_error:.2e} force {force_error:.2e} stress {stress_error:.2e}")
    assert mass_error <= 1e-13 and force_error <= 1e-13 and stress_error <= 1e-13
    assert np.isclose(mass["table"].sum(), mass["class"].sum(), rtol=1e-14, atol=0.0)


def test_a_cyclic_run_on_a_distorted_patch_equals_the_class(tmp_path, monkeypatch):
    managers = _pair(tmp_path, monkeypatch, _patch_raw)
    order = point_map(managers)
    results = {}
    for name, manager in managers.items():
        manager.run()
        results[name] = _snapshot(manager, order if name == "table" else None)
    steps = {name: m.strategy._step_count for name, m in managers.items()}
    assert steps["table"] == steps["class"] == 3 * SEGMENT
    _compare(results, 1e-12)


def _demo_raw(folder: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("demo31_run", DEMO / "run.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    raw = yaml.safe_load((DEMO / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(demo.write_cube(folder / "cube.inp"))
    raw["output"]["directory"] = str(folder / "fields")
    raw["output"]["fields"] = ["stress", "p"]
    return raw


def test_demo_31_on_the_table_element_equals_the_class(tmp_path, monkeypatch):
    managers = _pair(tmp_path, monkeypatch, _demo_raw)
    order = point_map(managers)
    results = {}
    for name, manager in managers.items():
        manager.run()
        results[name] = _snapshot(manager, order if name == "table" else None)
    _compare(results, 1e-12)
    # every written step agrees too, point for point: the path returns to zero strain
    steps = {name: sorted((tmp_path / name / "fields").glob("step_*")) for name in managers}
    assert len(steps["table"]) == len(steps["class"]) > 40
    scales = {"stress.npy": np.abs(results["class"]["stress"]).max(),
              "p.npy": results["class"]["state"][..., 0].max()}  # fmt: skip
    worst = 0.0
    for table_step, class_step in zip(steps["table"], steps["class"], strict=True):
        for field, field_scale in scales.items():
            a = np.load(table_step / field)[:, np.argsort(order)]
            worst = max(worst, _relative(a, np.load(class_step / field), field_scale))
    print(f"written steps: {worst:.2e}")
    assert worst <= 1e-12

    metadata = json.loads((tmp_path / "table" / "fields" / "run_metadata.json").read_text())
    assert "mesh.table_element" in metadata["experimental_options"]
    element = metadata["table_element"]
    assert (element["name"], element["nodes"], element["stiffness_points"]) == (HEX8_TABLE, 8, 8)
    origin = element["provenance"]
    assert origin["distribution"] == "nw-example-elements" and origin["kind"] == "element/1"
    assert origin["files"]["elements/hex8_table.json"] == element["table_sha256"]
    plain = json.loads((tmp_path / "class" / "fields" / "run_metadata.json").read_text())
    assert "table_element" not in plain


def test_a_second_run_into_one_vtu_directory_keeps_its_metadata(tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    folder = tmp_path / "run"
    folder.mkdir()
    raw = _patch_raw(folder)
    raw["mesh"]["table_element"] = HEX8_TABLE
    raw["solver"]["time"]["total"] = 10 * DT
    raw["output"].update(format="vtu", frequency=5, fields=["stress", "p"])
    out = folder / "out"
    for run in range(2):
        manager = _manager(deepcopy(raw))
        manager.run()
        metadata = json.loads((out / "run_metadata.json").read_text())
        assert metadata["table_element"]["name"] == HEX8_TABLE, f"run {run}"
        manifest = json.loads((out / "manifest.json").read_text())
        # every fifth step and the last of the ten
        assert manifest["steps"] == [0, 5, 9], f"run {run}"
        points = manager.element.table.stiffness.points
        np.testing.assert_array_equal(manifest["quadrature"]["points"], points)
