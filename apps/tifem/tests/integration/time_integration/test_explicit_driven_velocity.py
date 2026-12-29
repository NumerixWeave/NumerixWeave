"""Prescribed motion in explicit dynamics: travel, velocity and acceleration of a driven face.

A 1 x 1 x 3 HEX8 bar (1 mm cubes), bottom face held, top face driven along z. A velocity-driven
node must satisfy ``u_n+1 = u_n + dt (V_n + V_n+1) / 2``, ``v_n+1 = V(t_n+1)`` and
``a_n+1 = (V_n+1 - V_n) / dt``. The trapezoid is the exact travel of a velocity that is linear
within each step, so linear histories whose corners fall on step ends are compared with their
analytic integral. A displacement that is nonzero at ``t = 0`` must load the free nodes through
the start acceleration, and a displacement the state already has at the start counts only on
nodes whose displacement is not prescribed.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import hex8_box

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

NZ = 3
H = 1.0e-3  # [m]
E_YOUNG, NU, RHO = 200.0e9, 0.3, 7850.0
DT = 1.0e-8  # [s], below the stable step of the bar (~1.2e-7 s)
NSTEPS = 12
V = 5.0  # [m/s]

_THERMAL = {
    "thermal_expansion": 0.0,
    "specific_heat": 460.0,
    "QT_factor": 0.0,
    "conductivity": 45.0,
}
_ELASTIC = {"type": "Elastic"}
_SPALL = {
    "type": "JohnsonCook",
    "Plastic": {
        "A": 792.0e6,
        "B": 510.0e6,
        "n": 0.26,
        "C": 0.014,
        "m": 1.03,
        "edot0": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
    "PF_model": {
        "pf_type": "spall",
        "params": {
            "model": "zhang_spall_pfczm",
            "Gf": 2.7e3,
            "ft": 1.0e9,
            "b": 5.0e-4,
            "volumetric_tangent": "elastic_bulk",
            "kappa": 1.0e-8,
            "eta_d": 1.0e-6,
        },
    },
}
_GTN = {
    "type": "VoceHardening",
    "Plastic": {
        "sigma0": 50.0e6,
        "Q_inf": 200.0e6,
        "b": 10.0,
        "m": 0.0,
        "edot0": 1.0,
        "alpha": 0.0,
        "T_ref": 293.0,
    },
    "GTN": {
        "q1": 1.5,
        "q2": 1.0,
        "fc": 0.15,
        "ff": 0.25,
        "f_N": 0.04,
        "nucleation_strain": 0.0,
        "gaussian_width": 0.1,
        "initial_void_fraction": 0.001,
    },
}
_POWERLAW = {
    "type": "PowerLawModel",
    "Plastic": {
        "sigma0": 50.0e6,
        "eps0": 1.0e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 0.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
}
_PF_DAMAGE = {
    "enabled": True,
    "model": "phase_field",
    "coupling": "staggered",
    "pf_type": "spall",
    "solver_approach": "history",
    "pf_viscosity": 0.0,
}
_PF_SOLVER = {
    "type": "staggered_iteration",
    "max_stagger": 3,
    "stagger_tol": 1.0e-4,
    "on_stagger_failure": "accept_last",
    "phi_solver": {"type": "fista", "rtol": 1.0e-5, "maxiter": 500, "preconditioner": "diagonal"},
}
# id -> (cards, damage, damage solver, strategy class name)
ROUTES = {
    "plain": ([_ELASTIC], None, None, "ExplicitDynamicStrategy"),
    "grouped": (
        [_POWERLAW, {**_POWERLAW, "rho": 2.0 * RHO}],
        None,
        None,
        "ExplicitDynamicStrategy",
    ),
    "stagger_passes": ([_SPALL], _PF_DAMAGE, _PF_SOLVER, "ExplicitDynamicPFFStrategy"),
    "gtn": ([_GTN], {"enabled": True, "model": "gtn"}, None, "ExplicitDynamicGTNStrategy"),
}


def _strategy(tmp_path, top, route="plain", start=None):
    """The initialised strategy of the bar with ``top`` prescribed on the top face along z.

    ``start`` gives the z displacement [m] of each node plane before the initialisation.
    """
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    cards, damage, damage_solver, name = ROUTES[route]
    mesh = hex8_box((1, 1, NZ), (H, H, NZ * H), {"z0": "z-", "zN": "z+"})
    xyz = mesh.XYZnp
    lines = ["*NODE", *(f"{i}, {x!r}, {y!r}, {z!r}" for i, (x, y, z) in enumerate(xyz.tolist(), 1))]
    lines.append("*ELEMENT, TYPE=C3D8")
    conn = mesh.get_connectivity_per_type()[0]
    lines.extend(", ".join(map(str, (i, *(row + 1)))) for i, row in enumerate(conn, 1))
    owners = [["1", "2", "3"]] if len(cards) == 1 else [["1", "2"], ["3"]]
    for region, elements in enumerate(owners):
        lines.extend((f"*ELSET, ELSET={region}", ", ".join(elements)))
    for region, z in (("z0", 0.0), ("zN", NZ * H)):
        nodes = np.flatnonzero(np.isclose(xyz[:, 2], z)) + 1
        lines.extend((f"*NSET, NSET={region}", ", ".join(map(str, nodes))))
    path = tmp_path / "bar.inp"
    path.write_text("\n".join(lines) + "\n")

    materials = []
    for i, card in enumerate(cards):
        card = deepcopy(card)
        rho = card.pop("rho", RHO)
        card.update(Elastic={"E": E_YOUNG, "nu": NU, "rho": rho}, Thermal=dict(_THERMAL))
        materials.append({"id": i, "regions": [i], **card})
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": "small_strain" if len(cards) == 2 else "total_lagrangian",
            "analysis_type": "explicit_dynamic",
        }
    }
    if damage is not None:
        physics["damage"] = deepcopy(damage)
    solver = {
        # The end time lies beyond the compared steps, so no step is clipped onto it.
        "time": {"total": DT * (NSTEPS + 10), "dt": DT, "cfl_factor": 0.6},
        "mechanical": {"type": "explicit_central_diff"},
    }
    if damage_solver is not None:
        solver["damage"] = deepcopy(damage_solver)
    config = SimConfig(
        name="explicit_driven_velocity",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        allow_pfczm_nonconvex_onset=True,
        mesh={"file": str(path), "element_type": "hex8", "dim": 3, "scale_factor": 1.0},
        physics=physics,
        materials=materials,
        boundary_conditions={
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
                {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
                {"region": "zN", "components": ["z"], **top},
            ]
        },
        solver=solver,
        output={"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        optimization={"ti_type": "f64"},
    )
    manager = UnifiedSimManager(config=config)
    strategy = manager.strategy
    assert type(strategy).__name__ == name
    if start is not None:
        u = np.zeros_like(xyz)
        u[:, 2] = np.asarray(start)[np.rint(manager.position.to_numpy()[:, 2] / H).astype(int)]
        # The accepted state has both: the predictor starts from the archive.
        manager.Displacement.from_numpy(u)
        manager.Displacement0.from_numpy(u)
    strategy.initialize()
    # Kept alive with the strategy: it owns the fields.
    strategy._test_manager = manager
    return strategy


def _drive(strategy, steps=NSTEPS):
    """Step and return ``t, u, v, a`` of the top face, the start state first."""
    sim = strategy._get_sim()
    top = np.isclose(sim.position.to_numpy()[:, 2], NZ * H)

    def face(name):
        values = getattr(sim, name).to_numpy()[top, 2]
        assert np.ptp(values) == 0.0, name
        return float(values[0])

    names = ("Displacement", "Velocity", "Acceleration")
    rows = [(0.0, *map(face, names))]
    for step in range(1, steps + 1):
        strategy._step_count = step - 1
        result = strategy._step()
        strategy._time = result.time
        rows.append((result.time, *map(face, names)))
    return np.array(rows).T


def _table_velocity(table, t):
    return np.interp(t, *np.transpose(table))


def _table_travel(table, t):
    """Exact integral of the piecewise-linear ``table`` from 0 to each ``t``."""
    corners = np.array([row[0] for row in table])
    travel = []
    for end in np.atleast_1d(t):
        knots = np.unique(np.r_[0.0, corners[(corners > 0.0) & (corners < end)], end])
        values = _table_velocity(table, knots)
        travel.append(np.sum(0.5 * np.diff(knots) * (values[1:] + values[:-1])))
    return np.array(travel)


def _check_rates(t, u, v, a, velocity):
    """The central-difference relations of a driven node at every step."""
    expected = velocity(t)
    dt = np.diff(t)
    np.testing.assert_allclose(v, expected, rtol=1e-12, atol=1e-12 * V)
    np.testing.assert_allclose(a[1:], np.diff(expected) / dt, rtol=1e-9, atol=1e-9 * V / DT)
    trapezoid = np.cumsum(0.5 * dt * (expected[1:] + expected[:-1]))
    np.testing.assert_allclose(u[1:], trapezoid, rtol=1e-11, atol=1e-12 * V * DT)
    assert u[0] == 0.0


# Piecewise-linear histories with every corner on a step end.
_HISTORIES = {
    "ramp_then_hold": [(0.0, 0.0), (3 * DT, V), (30 * DT, V)],
    "ramp_through_the_run": [(0.0, 0.0), (NSTEPS * DT, V)],
    "nonzero_start_ramped_down": [(0.0, V), (6 * DT, 0.0), (30 * DT, 0.0)],
    "held_then_switched_off": [(0.0, V), (5 * DT, V), (6 * DT, 0.0), (30 * DT, 0.0)],
    "constant": [(0.0, V), (30 * DT, V)],
}


@pytest.mark.parametrize("device", [True, False], ids=["device", "numpy"])
@pytest.mark.parametrize("history", list(_HISTORIES))
def test_driven_face_travels_the_integral_of_its_velocity(tmp_path, monkeypatch, history, device):
    import tifem.Sim_managers.strategies.base as base_mod

    monkeypatch.setattr(base_mod, "DEVICE_STATE_OPS", device)
    table = _HISTORIES[history]
    value = V if history == "constant" else {"type": "tabular", "table": [list(r) for r in table]}
    t, u, v, a = _drive(_strategy(tmp_path, {"field": "velocity", "value": value}))
    np.testing.assert_allclose(np.diff(t), DT, rtol=1e-9)
    _check_rates(t, u, v, a, lambda s: _table_velocity(table, s))
    np.testing.assert_allclose(u, _table_travel(table, t), rtol=1e-9, atol=1e-9 * V * DT)


@pytest.mark.parametrize("route", [r for r in ROUTES if r != "plain"])
def test_every_explicit_route_uses_the_same_driven_travel(tmp_path, monkeypatch, route):
    """A cosine ramp from ``-V`` to rest; the damage route repeats each step three times."""
    ramp = {"type": "cosine_ramp", "start": -V, "end": 0.0, "t_start": 0.0, "t_end": 8 * DT}
    strategy = _strategy(tmp_path, {"field": "velocity", "value": ramp}, route)
    if route == "stagger_passes":
        passes = []
        monkeypatch.setattr(
            strategy, "_solve_phase_field", lambda *_args, **_kwargs: passes.append(1) or 1.0
        )
    t, u, v, a = _drive(strategy)
    if route == "stagger_passes":
        assert len(passes) == 3 * NSTEPS
    _check_rates(
        t, u, v, a, lambda s: -0.5 * V * (1.0 + np.cos(np.pi * np.minimum(s / (8 * DT), 1.0)))
    )
    # The trapezoid of a full half-period cosine is its integral, V t_end / 2.
    assert u[-1] == pytest.approx(-0.5 * V * 8 * DT, rel=1e-9)


def test_velocity_switched_off_inside_a_step_misses_at_most_half_a_step(tmp_path):
    off = 5.3 * DT
    table = [(0.0, V), (off, V), (off * (1.0 + 1e-9), 0.0), (30 * DT, 0.0)]
    value = {"type": "tabular", "table": [list(r) for r in table]}
    t, u, v, a = _drive(_strategy(tmp_path, {"field": "velocity", "value": value}))
    _check_rates(t, u, v, a, lambda s: _table_velocity(table, s))
    assert np.abs(u - _table_travel(table, t)).max() <= 0.5 * V * DT * (1.0 + 1e-9)
    assert np.all(u[7:] == u[6])


def _check_start_pull(sim, elongation, route):
    """Only the top element is stretched, by ``elongation`` in uniaxial strain, at the start.

    Returns the plane index of every node and the start acceleration, which is nonzero on the
    plane below the top face alone.
    """
    z = np.rint(sim.position.to_numpy()[:, 2] / H).astype(int)
    modulus = E_YOUNG * (1.0 - NU) / ((1.0 + NU) * (1.0 - 2.0 * NU))
    pull = modulus * (elongation / H) * H**2 / 4.0
    density = RHO + (RHO if route == "plain" else 2.0 * RHO)
    expected = np.zeros((z.size, 3))
    expected[z == NZ - 1, 2] = pull / (density * H**3 / 8.0)
    # The nonlinear strain measure changes the pull by the order of the strain, 1e-6.
    np.testing.assert_allclose(
        sim.Acceleration.to_numpy(), expected, rtol=1e-5, atol=1e-9 * expected.max()
    )
    return z, expected


@pytest.mark.parametrize("route", ["plain", "grouped"])
def test_start_displacement_stays_on_velocity_driven_nodes_only(tmp_path, route):
    """The state is displaced at both faces before the start.

    The top face is velocity-driven: its displacement is state, loads the start force and is
    what the first step adds the travel to. The bottom face has ``U = 0`` prescribed: the start
    force and the first step both take 0 for the displacement the state holds there.
    """
    held, driven = 2.0e-6 * H, 1.0e-6 * H
    top = {"field": "velocity", "value": V}
    strategy = _strategy(tmp_path, top, route, start=(held, 0.0, 0.0, driven))
    sim = strategy._get_sim()
    z, _ = _check_start_pull(sim, driven, route)
    # The start evaluation leaves the state itself as it was.
    start = sim.Displacement.to_numpy()[:, 2]
    assert np.all(start[z == 0] == held) and np.all(start[z == NZ] == driven)
    _, u, v, a = _drive(strategy, 1)
    assert u[1] == pytest.approx(driven + V * DT, rel=1e-12)
    assert v[1] == V and a[1] == 0.0
    assert np.all(sim.Displacement.to_numpy()[z == 0, 2] == 0.0)
    assert np.all(sim.Velocity.to_numpy()[z == 0, 2] == 0.0)


@pytest.mark.parametrize("route", ["plain", "grouped"])
def test_displacement_prescribed_at_the_start_loads_the_free_nodes(tmp_path, route):
    """A constant ``U(0) = 1e-6 H`` stretches only the top element, in uniaxial strain."""
    u0 = 1.0e-6 * H
    strategy = _strategy(tmp_path, {"field": "displacement", "value": u0}, route)
    sim = strategy._get_sim()
    z, expected = _check_start_pull(sim, u0, route)
    # Only the start force sees U(0): the first step applies it to the state.
    np.testing.assert_array_equal(sim.Displacement.to_numpy(), 0.0)
    _, u, v, _ = _drive(strategy, 1)
    assert u[1] == u0 and v[1] == 0.0
    free = z == NZ - 1
    np.testing.assert_allclose(
        sim.Displacement.to_numpy()[free, 2], 0.5 * DT**2 * expected[free, 2], rtol=1e-5
    )
