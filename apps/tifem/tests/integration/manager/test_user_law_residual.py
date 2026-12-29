"""A ``type: Law`` card with an installed ``local_residual/1`` law, through the real manager.

* the one-unknown Chaboche example equals the shipped ``Chaboche`` card with the same
  parameters, on explicit dynamics (one cube on a cyclic homogeneous path) and on implicit
  quasi-statics (distorted elements on a nonproportional path), in stress and state;
* a law that declares ``stiffer_than_elastic`` is refused on explicit dynamics, a law that
  declares ``rate_dependent`` on quasi-statics, each by name.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from _helpers.law_package import CHABOCHE_LAW, CHABOCHE_RESIDUAL_LAW, install_chaboche_residual

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

H = 1.0e-3  # element edge [m]
RHO = 7850.0
E_YOUNG = 200.0e9
NU = 0.3
# Homogeneous strain direction (tensorial shear), scaled by the amplitude of the path.
E_DIR = np.array([[1.0, 0.3, 0.0], [0.3, -0.4, 0.2], [0.0, 0.2, -0.3]]) * 4.0e-3
DT = 1.0e-9
SEGMENT = 40  # explicit steps per leg of the cyclic path


def _write_mesh(path, nodes, elements, nsets=()):
    lines = ["*NODE"] + [
        f"{i + 1}, {float(x)!r}, {float(y)!r}, {float(z)!r}" for i, (x, y, z) in enumerate(nodes)
    ]
    lines.append("*ELEMENT, TYPE=C3D8")
    lines += [f"{e + 1}, " + ", ".join(str(n + 1) for n in conn) for e, conn in enumerate(elements)]
    lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(len(elements)))]
    lines += ["*NSET, NSET=all_n", ", ".join(str(i + 1) for i in range(len(nodes)))]
    for name, ids in nsets:
        lines += [f"*NSET, NSET={name}", ", ".join(str(i + 1) for i in ids)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _grid(nx, ny, nz, perturb=0.0, seed=0):
    """Structured HEX8 grid and its ``(i, j, k)`` node labels; with ``perturb`` every node
    moves by up to ``perturb * H``."""
    rng = np.random.default_rng(seed)
    index, nodes, labels = {}, [], []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                x = np.array([i, j, k], float) * H
                if perturb:
                    x += rng.uniform(-perturb, perturb, 3) * H
                index[(i, j, k)] = len(nodes)
                nodes.append(tuple(x))
                labels.append((i, j, k))
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    corners += [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    elements = [
        [index[(i + a, j + b, k + c)] for a, b, c in corners]
        for k in range(nz)
        for j in range(ny)
        for i in range(nx)
    ]
    return np.array(nodes), elements, np.array(labels)


def _card(law):
    return {
        "type": "Law",
        "Physical": {"rho": RHO},
        "Elastic": {"E": E_YOUNG, "nu": NU},
        "Law": deepcopy(law),
    }


def _table(region, comp, table):
    return {
        "field": "displacement",
        "region": region,
        "components": [comp],
        "value": {"type": "tabular", "table": [[float(t), float(v)] for t, v in table]},
    }


def _explicit(tmp_path, law, legs=(1.0, -1.0, 1.0)):
    """One cube, every node prescribed on ``u = a(t) E_DIR x`` with ``a`` through ``legs``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    nodes, elements, _labels = _grid(1, 1, 1)
    nsets = [(f"n{i}", [i]) for i in range(len(nodes))]
    mesh = _write_mesh(tmp_path / "cube.inp", nodes, elements, nsets)
    times = [0.0] + [(i + 1) * SEGMENT * DT for i in range(len(legs))]
    amplitude = [0.0, *legs]
    dirichlet = [
        _table(f"n{i}", comp, [(t, a * (E_DIR @ x)[c]) for t, a in zip(times, amplitude)])
        for i, x in enumerate(nodes)
        for c, comp in enumerate("xyz")
    ]
    return {
        "name": "user_law_residual_explicit",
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
        "materials": [{"id": 0, "regions": [0], **_card(law)}],
        "boundary_conditions": {"dirichlet": dirichlet, "initial_velocity": [], "loads": []},
        "solver": {
            "time": {"total": DT * (SEGMENT * len(legs) + 10), "dt": DT, "cfl_factor": 0.8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }


# Top face of the distorted block: tension along z first, then shear along x with the
# tension held: the backstress turns away from the flow direction.
NONPROPORTIONAL = {
    "z": [(0.0, 0.0), (1.0, 3.0e-3), (2.0, 3.0e-3)],
    "x": [(0.0, 0.0), (1.0, 0.0), (2.0, 4.0e-3)],
}


def _quasi_static(tmp_path, law, n_steps=8):
    """2 x 2 x 2 distorted elements, bottom fixed, top moved on ``NONPROPORTIONAL``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    nodes, elements, labels = _grid(2, 2, 2, perturb=0.15, seed=3)
    nsets = [
        ("bottom", np.flatnonzero(labels[:, 2] == 0)),
        ("top", np.flatnonzero(labels[:, 2] == 2)),
    ]
    mesh = _write_mesh(tmp_path / "block.inp", nodes, elements, nsets)
    height = 2 * H
    fixed = {"field": "displacement", "value": 0.0}
    dirichlet = [
        {**fixed, "region": "bottom", "components": ["x", "y", "z"]},
        {**fixed, "region": "top", "components": ["y"]},
    ]
    for comp, table in NONPROPORTIONAL.items():
        dirichlet.append(_table("top", comp, [(t, v * height) for t, v in table]))
    return {
        "name": "user_law_residual_quasi_static",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [{"id": 0, "regions": [0], **_card(law)}],
        "boundary_conditions": {"dirichlet": dirichlet, "loads": []},
        "solver": {
            "time": {"total": 2.0, "dt": 2.0 / n_steps, "n_steps": n_steps},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "gmres",
                "preconditioner": "diagonal",
                "rtol": 1.0e-11,
                "atol": 1.0e-9,
                "nk_krylov_maxiter": 400,
            },
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _refused(raw) -> str:
    from tifem.Sim_managers.config.schema import SimConfig

    with pytest.raises(Exception) as info:
        SimConfig(**raw)
    return str(info.value)


def _integrator(manager):
    return manager.components.fe_operators["mechanical"].integrator


def _explicit_history(raw, n):
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    stresses = []
    for step in range(1, n + 1):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        stresses.append(sim.Stress.to_numpy().copy())
    return np.array(stresses), _integrator(manager).state_committed.to_numpy()


def _quasi_static_history(raw, n):
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    stresses = []
    for step in range(1, n + 1):
        strategy._step_count = step
        result = strategy._advance()
        strategy._time = result.time
        stresses.append(sim.Stress.to_numpy().copy())
    return np.array(stresses), _integrator(manager).state_committed.to_numpy()


def _assert_same(history, reference, stress_rtol):
    (stress, state), (stress_ref, state_ref) = history, reference
    scale = np.abs(stress_ref).max()
    stress_error = np.abs(stress - stress_ref).max() / scale
    p_error = np.abs(state[..., 0] - state_ref[..., 0]).max() / np.abs(state_ref[..., 0]).max()
    back_error = np.abs(state[..., 1:] - state_ref[..., 1:]).max() / scale
    print(f"stress {stress_error:.3e} p {p_error:.3e} backstress {back_error:.3e}")
    assert np.abs(state_ref[..., 0]).min() > 1e-4  # every point yielded
    assert stress_error <= stress_rtol and p_error <= stress_rtol and back_error <= stress_rtol


def test_explicit_one_unknown_law_equals_the_chaboche_card(tmp_path, monkeypatch):
    install_chaboche_residual(tmp_path / "site", monkeypatch)
    n = 3 * SEGMENT
    reference = _explicit_history(_explicit(tmp_path / "a", CHABOCHE_LAW), n)
    raw = _explicit(tmp_path / "b", CHABOCHE_RESIDUAL_LAW)
    history = _explicit_history(raw, n)
    _assert_same(history, reference, 1e-10)


def test_quasi_static_one_unknown_law_equals_the_chaboche_card(tmp_path, monkeypatch):
    install_chaboche_residual(tmp_path / "site", monkeypatch)
    n = 8
    reference = _quasi_static_history(_quasi_static(tmp_path / "a", CHABOCHE_LAW, n), n)
    history = _quasi_static_history(_quasi_static(tmp_path / "b", CHABOCHE_RESIDUAL_LAW, n), n)
    # Both runs solve the global equations to rtol 1e-11, each on its own Newton path.
    _assert_same(history, reference, 1e-8)


def _flag(name):
    def change(manifest):
        manifest["items"][0][name] = True

    return change


def test_a_law_stiffer_than_elastic_is_refused_on_explicit_runs(tmp_path, monkeypatch):
    install_chaboche_residual(tmp_path / "site", monkeypatch, _flag("stiffer_than_elastic"))
    text = _refused(_explicit(tmp_path / "a", CHABOCHE_RESIDUAL_LAW))
    assert "materials[id=0]: law 'ChabocheResidual' declares stiffer_than_elastic" in text, text
    assert "elastic wave speed" in text
    from tifem.Sim_managers.config.schema import SimConfig

    SimConfig(**_quasi_static(tmp_path / "b", CHABOCHE_RESIDUAL_LAW))


def test_a_rate_dependent_law_is_refused_on_quasi_static_runs(tmp_path, monkeypatch):
    install_chaboche_residual(tmp_path / "site", monkeypatch, _flag("rate_dependent"))
    text = _refused(_quasi_static(tmp_path / "a", CHABOCHE_RESIDUAL_LAW))
    assert "materials[id=0]: law 'ChabocheResidual' is rate dependent" in text, text
    assert "dt = 1.0" in text
    from tifem.Sim_managers.config.schema import SimConfig

    SimConfig(**_explicit(tmp_path / "b", CHABOCHE_RESIDUAL_LAW))
