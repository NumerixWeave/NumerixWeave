"""A ``type: Law`` card on explicit small-strain dynamics of 6-node wedges, through the real
manager and the real explicit strategy, with the wedge table of the example element package.

* the step the strategy takes at ``cfl_factor = 1`` lies below the exact limit ``2 / omega_max``
  of the assembled mesh with its lumped mass, for regular, flat, tall, sheared, small-angle and
  distorted wedges at Poisson ratios 0, 0.3 and 0.45; the assembled-limit measurement and the
  free-element bound run on the table's six nodes and six points and bound the exact values;
* the lumped mass adds up to ``rho V`` and equals an independent HRZ lumping per node;
* a free bar keeps its momentum to round-off and, below yield, its energy to the scheme's error;
* homogeneous cyclic strain on one wedge and on a small distorted mesh gives at every point the
  stress and state of the ticonstit material-point driver fed the same strain increments.
"""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import pytest
from _helpers import wedge_mesh as wm
from _helpers.law_package import install_elements, law_packages

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

H = 1.0e-3  # brick edge [m]
RHO = 7850.0
E_YOUNG = 200.0e9
NU = 0.3
TABLE = "wedge6"
LAW = {
    "name": "Chaboche",
    "params": {
        "sigma0": 200.0e6,
        "Q": 100.0e6,
        "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
    },
}
E_DIR = np.array([[1.0, 0.3, 0.0], [0.3, -0.4, 0.2], [0.0, 0.2, -0.3]]) * 4.0e-3
DT = 1.0e-9
SEGMENT = 100  # steps per leg of the cyclic path


def _law_card(nu=NU, law=None):
    return {
        "type": "Law",
        "Physical": {"rho": RHO},
        "Elastic": {"E": E_YOUNG, "nu": nu},
        "Law": deepcopy(law or LAW),
    }


def _raw(tmp_path, mesh, *, card=None, dirichlet=(), initial_velocity=(), total=None):
    return {
        "name": "wedge_explicit",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "wedge6", "table_element": TABLE, "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "explicit_dynamic",
                "geometric_stiffness": False,
            }
        },
        "materials": [{"id": 0, "regions": [0], **(card or _law_card())}],
        "boundary_conditions": {
            "dirichlet": list(dirichlet),
            "initial_velocity": list(initial_velocity),
            "loads": [],
        },
        "solver": {
            "time": {"total": total or DT * 1000, "dt": DT, "cfl_factor": 0.8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "frequency": 10_000_000,
            "fields": [],
            "format": "npz",
        },
        "optimization": {"ti_type": "f64"},
    }


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _integrator(manager):
    return manager.components.fe_operators["mechanical"].integrator


def _table():
    from ticonstit.user_law.element_table import ElementTable

    return ElementTable.from_file(
        law_packages.root_of(law_packages.ELEMENT_PROJECT) / f"elements/{TABLE}.json"
    )


def _moduli(nu, E=E_YOUNG):
    return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


# -- the stable step ------------------------------------------------------------------------

SHAPES = {
    "regular": {"size": (3.0, 3.0, 2.0)},
    "flat": {"size": (3.0, 3.0, 0.2)},
    "tall": {"size": (3.0, 3.0, 20.0)},
    "sheared": {
        "size": (3.0, 3.0, 2.0),
        "transform": lambda x: x + x[:, 2:3] * np.array([0.9, 0.4, 0.0]),
    },
    "small_angle": {"size": (3.0, 0.45, 2.0)},
    "distorted": {"size": (3.0, 3.0, 2.0), "perturb": 0.2, "seed": 7},
}


def _shape_mesh(shape):
    kwargs = dict(SHAPES[shape])
    kwargs["size"] = tuple(H * s for s in kwargs["size"])
    nodes, wedges, _ = wm.wedge_grid(3, 3, 2, **kwargs)
    assert wm.volume(nodes, wedges).min() > 0.0
    return nodes, wedges


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_step_lies_below_the_exact_limit_of_the_assembled_mesh(tmp_path, monkeypatch, shape):
    from tifem.Sim_managers.strategies import _stable_courant as courant
    from tifem.Sim_managers.strategies._table_cfl import element_frequencies_sq

    install_elements(tmp_path / "site", monkeypatch)
    nodes, wedges = _shape_mesh(shape)
    mesh = wm.write_inp(tmp_path / "mesh.inp", nodes, wedges)
    ratios, measured = [], []
    for nu in (0.0, 0.3, 0.45):
        raw = _raw(tmp_path, mesh, card=_law_card(nu))
        raw["solver"]["time"].update(dt=1.0e-6, total=1.0e-3, cfl_factor=1.0)
        strategy = _manager(raw).strategy
        strategy.initialize()
        sim = strategy._get_sim()
        lame, mu = _moduli(nu)
        exact = wm.exact_frequency_sq(nodes, wedges, lame, mu, RHO)
        limit = 2.0 / math.sqrt(exact)
        unit = strategy._estimate_min_element_length(sim) / math.sqrt((lame + 2.0 * mu) / RHO)
        r_exact = limit / unit
        r = strategy._stable_courant
        assert strategy._stable_courant_products > 0
        # the measured Courant number bounds the exact one from below, a little under it
        assert r_exact * 0.97 - 1.0 / 512.0 <= r <= r_exact
        assert strategy.dt == pytest.approx(min(1.0, courant.START_SHARE * r) * unit, rel=1e-12)
        assert strategy.dt < limit
        ratios.append(strategy.dt / limit)
        measured.append(r / r_exact)

        # the bound of the single free elements, by the device kernel on six nodes and points
        bound = courant.element_eigenvalue_bound(sim, strategy._start_card_moduli)
        free = element_frequencies_sq(nodes[wedges], _table(), lame, mu).max() / RHO
        assert free * (1.0 - 1e-9) <= bound <= 1.05 * free
    print(
        f"RESULT {shape}: strategy dt / (2 / omega_max) at nu (0.0, 0.3, 0.45): "
        + ", ".join(f"{q:.4f}" for q in ratios)
        + "; measured r / exact r: "
        + ", ".join(f"{q:.4f}" for q in measured)
    )


def test_the_lumped_mass_is_rho_v_and_the_hrz_lumping_of_each_element(tmp_path, monkeypatch):
    from tifem.Sim_managers.strategies._table_cfl import lumped_mass

    install_elements(tmp_path / "site", monkeypatch)
    nodes, wedges, _ = wm.wedge_grid(3, 2, 2, h=H, perturb=0.25, seed=11)
    mesh = wm.write_inp(tmp_path / "mesh.inp", nodes, wedges)
    strategy = _manager(_raw(tmp_path, mesh)).strategy
    strategy.initialize()
    mass = np.asarray(strategy._lumped_mass, float).reshape(-1, 3)
    np.testing.assert_array_equal(mass[:, 1], mass[:, 0])
    np.testing.assert_array_equal(mass[:, 2], mass[:, 0])
    total = RHO * wm.volume(nodes, wedges).sum()
    error = abs(mass[:, 0].sum() - total) / total
    print(f"RESULT lumped mass against rho V: {error:.3e}")
    assert error <= 1e-13
    reference = np.zeros(len(nodes))
    np.add.at(reference, wedges, RHO * lumped_mass(nodes[wedges], _table()))
    np.testing.assert_allclose(mass[:, 0], reference, rtol=1e-13, atol=0.0)


# -- a free bar -----------------------------------------------------------------------------


def _energy_and_momentum(strategy, mass):
    """Momentum, and ``1/2 v- . M v+ + U`` with ``v+- = v -+ dt a / 2`` and ``U`` the stored
    elastic energy: the energy the central-difference scheme conserves exactly for a linear
    elastic body."""
    sim = strategy._get_sim()
    v = sim.Velocity.to_numpy().reshape(-1)
    a = sim.Acceleration.to_numpy().reshape(-1)
    half = 0.5 * strategy.dt * a
    kinetic = 0.5 * float(np.sum(mass * (v - half) * (v + half)))
    momentum = (mass * v).reshape(-1, 3).sum(axis=0)
    stress = sim.Stress.to_numpy()
    metric = np.array([1, 1, 1, 2, 2, 2], float)
    G = E_YOUNG / (2.0 * (1.0 + NU))
    K = E_YOUNG / (3.0 * (1.0 - 2.0 * NU))
    trace = stress[..., :3].sum(axis=-1)
    dev = stress.copy()
    dev[..., :3] -= trace[..., None] / 3.0
    density = np.sum(dev * dev * metric, axis=-1) / (4.0 * G) + trace**2 / (18.0 * K)
    strain_energy = float(np.sum(density * _point_volumes(sim)))
    return kinetic + strain_energy, momentum


def _point_volumes(sim):
    gps = sim.element.GPs
    weights = np.asarray(gps.to_numpy() if hasattr(gps, "to_numpy") else gps)[:, 3]
    return sim.Vol0.to_numpy() * weights[None, :]


@pytest.mark.parametrize("velocity", [1.0, 60.0], ids=["elastic", "plastic"])
def test_a_free_bar_keeps_its_momentum_and_below_yield_its_energy(tmp_path, monkeypatch, velocity):
    install_elements(tmp_path / "site", monkeypatch)
    nodes, wedges, _ = wm.wedge_grid(1, 1, 8, h=H)
    mesh = wm.write_inp(tmp_path / "bar.inp", nodes, wedges)
    L = 8 * H
    initial = [
        {"region": "all", "components": ["z"], "value": velocity, "gradient": [0, 0, -velocity / L]}
    ]
    raw = _raw(tmp_path, mesh, initial_velocity=initial)
    raw["solver"]["time"].update(dt=1.0e-6, total=1.0e-3)  # the stable step governs
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    np.testing.assert_allclose(_point_volumes(sim).sum(), 8 * H**3, rtol=1e-13)
    mass = np.asarray(strategy._lumped_mass, float)
    e0, m0 = _energy_and_momentum(strategy, mass)
    energies = [e0]
    worst_momentum = 0.0
    for step in range(1, 401):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        e, m = _energy_and_momentum(strategy, mass)
        energies.append(e)
        worst_momentum = max(worst_momentum, float(np.abs(m - m0).max() / np.abs(m0).max()))
    energies = np.array(energies) / e0
    p = _integrator(manager).state_committed.to_numpy()[..., 0]
    drift = np.abs(energies - 1.0).max()
    rise = np.diff(energies).max()
    print(
        f"RESULT free bar v={velocity}: momentum {worst_momentum:.3e}, energy drift "
        f"{drift:.3e}, largest rise {rise:.3e}, end {energies[-1]:.6f}, p {p.max():.3e}"
    )
    assert worst_momentum <= 1e-12
    if velocity == 1.0:
        assert p.max() == 0.0
        assert drift <= 1e-10
    else:
        assert p.max() > 0.0
        assert rise <= 1e-10 and energies[-1] < 0.99


# -- homogeneous strain against the material-point driver ----------------------------------


def _path_config(tmp_path, nodes, wedges, legs):
    """Every node prescribed on ``u = a(t) E_DIR x`` with ``a`` through ``legs``."""
    nsets = {f"n{i}": [i] for i in range(len(nodes))}
    mesh = wm.write_inp(tmp_path / "mesh.inp", nodes, wedges, nsets=nsets)
    table = [[0.0, 0.0]] + [[(i + 1) * SEGMENT * DT, a] for i, a in enumerate(legs)]
    dirichlet = []
    for i, x in enumerate(nodes):
        u = E_DIR @ x
        for c, comp in enumerate("xyz"):
            dirichlet.append(
                {
                    "field": "displacement",
                    "region": f"n{i}",
                    "components": [comp],
                    "value": {"type": "tabular", "table": [[t, a * u[c]] for t, a in table]},
                }
            )
    return _raw(tmp_path, mesh, dirichlet=dirichlet, total=DT * (SEGMENT * len(legs) + 10))


@pytest.mark.parametrize("mesh", ["one wedge", "distorted 2x2x1"])
def test_cyclic_homogeneous_strain_equals_the_material_point_driver(tmp_path, monkeypatch, mesh):
    from ticonstit.user_law.driver import run_strain_path
    from tifem.FE_integrators.FE_integrator_Disp_UserLaw import UserLawIntegrator

    install_elements(tmp_path / "site", monkeypatch)
    if mesh == "one wedge":
        nodes = H * np.array(
            [
                [0.1, 0.0, 0.0],
                [1.0, 0.2, 0.1],
                [0.3, 0.9, 0.0],
                [0.0, 0.1, 1.1],
                [0.9, 0.0, 0.8],
                [0.2, 1.0, 1.0],
            ]
        )
        wedges = np.array([[0, 1, 2, 3, 4, 5]])
    else:
        nodes, wedges, _ = wm.wedge_grid(2, 2, 1, h=H, perturb=0.2, seed=4)
    legs = (1.0, -1.0, 1.0)
    manager = _manager(_path_config(tmp_path, nodes, wedges, legs))
    integrator = _integrator(manager)
    assert type(integrator) is UserLawIntegrator
    assert manager.element.nverts == 6 and manager.element.nGP == 6
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    n = SEGMENT * len(legs)
    strains, stresses = [], []
    for step in range(1, n + 1):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        strains.append(sim.Strain.to_numpy().copy())
        stresses.append(sim.Stress.to_numpy().copy())
    strains, stresses = np.array(strains), np.array(stresses)
    state = integrator.state_committed.to_numpy()

    times = DT * np.arange(1, n + 1)
    amplitude = np.interp(times, SEGMENT * DT * np.arange(len(legs) + 1), (0.0, *legs))
    direction = E_DIR[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]
    prescribed = amplitude[:, None] * direction[None, :]
    strain_error = np.abs(strains - prescribed[:, None, None, :]).max() / np.abs(direction).max()
    reference = run_strain_path(
        integrator.resolved, np.diff(prescribed, axis=0, prepend=0.0), dt=DT
    )
    sig_ref = np.asarray(reference.stress)[1:]
    state_ref = np.asarray(reference.state)[-1]
    scale = np.abs(sig_ref).max()
    stress_error = np.abs(stresses - sig_ref[:, None, None, :]).max() / scale
    p_error = np.abs(state[..., 0] - state_ref[0]).max() / state_ref[0]
    back_error = np.abs(state[..., 1:] - state_ref[1:]).max() / scale
    print(
        f"RESULT explicit {mesh}: strain {strain_error:.3e} stress {stress_error:.3e} "
        f"p {p_error:.3e} backstress {back_error:.3e}"
    )
    assert strain_error <= 1e-12
    assert stress_error <= 1e-9 and p_error <= 1e-9 and back_error <= 1e-9
    p_path = np.asarray(reference.state)[1:, 0]
    for leg in range(len(legs)):
        assert p_path[(leg + 1) * SEGMENT - 1] > p_path[leg * SEGMENT] + 1e-4
