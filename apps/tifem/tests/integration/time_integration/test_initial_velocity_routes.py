"""Every route that integrates mechanics in time starts from ``boundary_conditions.initial_velocity``.

Each dynamic route is built through ``UnifiedSimManager`` on a 1 x 1 x 3 HEX8 bar (1 mm cubes):

- a free bar with a uniform ``initial_velocity`` and no loads translates rigidly,
  ``u(t) = v0 t``, keeps ``v = v0`` and carries no stress;
- a ``gradient`` makes the velocity at ``t = 0`` the configured linear field, on ``Velocity`` and
  on the archived ``Velocity0`` the integrators read.

A velocity Dirichlet value that is nonzero at ``t = 0`` is on the start state of every explicit
route before the first step (``Velocity``, the archived ``Velocity0`` and a zero start
acceleration on its DOFs), and the staggered explicit route takes the same first step as the
plain explicit strategy.

Quasi-static and thermal-only configurations have no inertia to carry the velocity, so the
schema refuses ``initial_velocity`` there instead of dropping it.

A new dynamic route belongs in ``ROUTES``: a route that ignores the key then fails here.
``SinglePhysicsStrategy`` is in it although no config selects it (the orchestrator never returns
it): its routes build the plain explicit or implicit run and replace the strategy by it.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

H = 1.0e-3  # element edge [m]
NZ = 3
RHO = 7850.0  # [kg/m^3]
E_YOUNG = 200.0e9  # [Pa]
NSTEPS = 4
DT_EXPLICIT = 1.0e-8  # [s], below the HEX8 P-wave limit h / c ~ 1.7e-7 s
DT_IMPLICIT = 1.0e-4  # [s]
V0 = (1.5, -2.0, 3.0)  # [m/s]
RATE = 40.0  # velocity gradient dv_z/dZ [1/s]
V_FACE = 2.5  # prescribed velocity of the top face [m/s]

_THERMAL_PHYSICS = {"enabled": True, "coupling": "staggered", "initial_temperature": 293.15}
_THERMAL_SOLVER = {
    "type": "implicit",
    "linear_solver": "cg",
    "preconditioner": "diagonal",
    "rtol": 1e-13,
    "maxiter": 2000,
}
_THERMAL_CARD = {
    "thermal_expansion": 0.0,
    "specific_heat": 460.0,
    "QT_factor": 0.9,
    "conductivity": 45.0,
}
_POWERLAW = {
    "type": "PowerLawModel",
    "Elastic": {"E": E_YOUNG, "nu": 0.3, "rho": RHO},
    "Plastic": {
        "sigma0": 350.0e6,
        "eps0": 1.0e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
    "Thermal": _THERMAL_CARD,
}
_JOHNSON_COOK_SPALL = {
    "type": "JohnsonCook",
    "Elastic": {"E": E_YOUNG, "nu": 0.3, "rho": RHO},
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
    "Thermal": _THERMAL_CARD,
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
_VOCE_GTN = {
    "type": "VoceHardening",
    "Elastic": {"E": E_YOUNG, "nu": 0.3, "rho": RHO},
    "Plastic": {
        "sigma0": 400.0e6,
        "Q_inf": 200.0e6,
        "b": 10.0,
        "m": 0.0,
        "edot0": 1.0,
        "alpha": 0.0,
        "T_ref": 293.0,
    },
    "Thermal": {"thermal_expansion": 0.0, "specific_heat": 460.0, "QT_factor": 0.0},
    "GTN": {
        "q1": 1.5,
        "q2": 1.0,
        "fc": 0.15,
        "ff": 0.25,
        "f_N": 0.04,
        "nucleation_strain": 0.3,
        "gaussian_width": 0.1,
        "initial_void_fraction": 0.001,
    },
}
_EXPLICIT_SOLVER = {"mechanical": {"type": "explicit_central_diff"}}
_IMPLICIT_SOLVER = {
    "mechanical": {
        "type": "newton_krylov",
        "linear_solver": "cg",
        "preconditioner": "diagonal",
        "rtol": 1e-10,
        "atol": 1e-12,
        "maxiter": 50,
    }
}


def _route(
    analysis, cards, *, damage=None, thermal=False, solver=None, formulation=None, single=False
):
    return {
        "analysis": analysis,
        "cards": cards,
        "damage": damage,
        "thermal": thermal,
        "solver": solver or {},
        "formulation": formulation or "total_lagrangian",
        # Replace the orchestrator's strategy by SinglePhysicsStrategy on the same components.
        "single": single,
    }


# id -> (route description, expected strategy class name, expected operator class name or None)
ROUTES = {
    "explicit_dynamic": (
        _route("explicit_dynamic", [_POWERLAW], solver=_EXPLICIT_SOLVER),
        "ExplicitDynamicStrategy",
        None,
    ),
    "explicit_dynamic_grouped": (
        _route(
            "explicit_dynamic",
            [_POWERLAW, {**_POWERLAW, "Elastic": {"E": E_YOUNG, "nu": 0.3, "rho": 2.0 * RHO}}],
            solver=_EXPLICIT_SOLVER,
            formulation="small_strain",
        ),
        "ExplicitDynamicStrategy",
        "GroupedMechanicalOperator",
    ),
    "explicit_dynamic_pff": (
        _route(
            "explicit_dynamic",
            [_JOHNSON_COOK_SPALL],
            damage={
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": "spall",
                "solver_approach": "history",
                "pf_viscosity": 0.0,
            },
            solver={
                **_EXPLICIT_SOLVER,
                "damage": {
                    "type": "staggered_iteration",
                    "max_stagger": 1,
                    "stagger_tol": 1.0e-4,
                    "phi_solver": {
                        "type": "fista",
                        "rtol": 1.0e-5,
                        "maxiter": 500,
                        "preconditioner": "diagonal",
                    },
                },
            },
        ),
        "ExplicitDynamicPFFStrategy",
        None,
    ),
    "explicit_forward_euler_pff": (
        _route(
            "explicit_dynamic",
            [_JOHNSON_COOK_SPALL],
            damage={
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": "spall",
                "solver_approach": "explicit",
                "pf_viscosity": 1.0e-7,
            },
            solver=_EXPLICIT_SOLVER,
        ),
        "ExplicitForwardEulerPFFStrategy",
        None,
    ),
    "explicit_dynamic_gtn": (
        _route(
            "explicit_dynamic",
            [_VOCE_GTN],
            damage={"enabled": True, "model": "gtn"},
            solver=_EXPLICIT_SOLVER,
        ),
        "ExplicitDynamicGTNStrategy",
        None,
    ),
    "staggered_explicit": (
        _route(
            "explicit_dynamic",
            [_POWERLAW],
            thermal=True,
            solver={**_EXPLICIT_SOLVER, "thermal": _THERMAL_SOLVER},
        ),
        "StaggeredMultiPhysicsStrategy",
        None,
    ),
    "implicit_dynamic": (
        _route("implicit_dynamic", [_POWERLAW], solver=_IMPLICIT_SOLVER),
        "ImplicitDynamicStrategy",
        None,
    ),
    "single_physics_explicit": (
        _route("explicit_dynamic", [_POWERLAW], solver=_EXPLICIT_SOLVER, single=True),
        "SinglePhysicsStrategy",
        None,
    ),
    "single_physics_implicit": (
        _route("implicit_dynamic", [_POWERLAW], solver=_IMPLICIT_SOLVER, single=True),
        "SinglePhysicsStrategy",
        None,
    ),
    "staggered_implicit": (
        _route(
            "implicit_dynamic",
            [_POWERLAW],
            thermal=True,
            solver={**_IMPLICIT_SOLVER, "thermal": _THERMAL_SOLVER},
        ),
        "StaggeredMultiPhysicsStrategy",
        None,
    ),
}


def _write_bar(path, n_regions):
    """1 x 1 x NZ column of unit (mm) cubes; element sets 0 (and 1 for the top element)."""
    nodes = [(i, j, k) for k in range(NZ + 1) for j in range(2) for i in range(2)]
    idx = {n: m + 1 for m, n in enumerate(nodes)}
    lines = ["*NODE"] + [f"{idx[n]}, {n[0]}.0, {n[1]}.0, {n[2]}.0" for n in nodes]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(NZ):
        conn = [(0, 0, e), (1, 0, e), (1, 1, e), (0, 1, e)]
        conn += [(0, 0, e + 1), (1, 0, e + 1), (1, 1, e + 1), (0, 1, e + 1)]
        lines.append(f"{e + 1}, " + ", ".join(str(idx[c]) for c in conn))
    if n_regions == 1:
        lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(NZ))]
    else:
        lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(NZ - 1))]
        lines += ["*ELSET, ELSET=1", str(NZ)]
    sets = {
        "all": [idx[n] for n in nodes],
        "z0": [idx[n] for n in nodes if n[2] == 0],
        "zN": [idx[n] for n in nodes if n[2] == NZ],
    }
    for name, ids in sets.items():
        lines += [f"*NSET, NSET={name}", ", ".join(map(str, sorted(ids)))]
    path.write_text("\n".join(lines) + "\n")
    return path


def _raw(tmp_path, route, boundary):
    explicit = route["analysis"] == "explicit_dynamic"
    dt = DT_EXPLICIT if explicit else DT_IMPLICIT
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": route["formulation"],
            "analysis_type": route["analysis"],
        }
    }
    if route["damage"] is not None:
        physics["damage"] = deepcopy(route["damage"])
    if route["thermal"]:
        physics["thermal"] = dict(_THERMAL_PHYSICS)
    materials = [
        {"id": i, "regions": [i], **deepcopy(card)} for i, card in enumerate(route["cards"])
    ]
    time = {"total": dt * NSTEPS, "dt": dt}
    if explicit:
        time["cfl_factor"] = 0.8
    return {
        "name": "initial_velocity_routes",
        "mesh": {
            "file": str(_write_bar(tmp_path / "bar.inp", len(materials))),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1e-3,
        },
        "physics": physics,
        "materials": materials,
        "boundary_conditions": boundary,
        "solver": {"time": time, **deepcopy(route["solver"])},
        "output": {
            "directory": str(tmp_path / "out"),
            "frequency": 10_000,
            "fields": ["displacement"],
        },
        "optimization": {"ti_type": "f64"},
    }


def _manager(tmp_path, route_id, boundary):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    route, strategy_name, operator_name = ROUTES[route_id]
    manager = UnifiedSimManager(config=SimConfig(**_raw(tmp_path, route, boundary)))
    if route["single"]:
        from tifem.Sim_managers.strategies.single_physics import SinglePhysicsStrategy

        manager.strategy = SinglePhysicsStrategy(manager.config, manager.components)
    assert type(manager.strategy).__name__ == strategy_name
    if operator_name is not None:
        operator = manager.components.fe_operators["mechanical"]
        assert type(operator).__name__ == operator_name
    return manager


def _explicit_routes():
    return [
        rid for rid, (route, *_rest) in ROUTES.items() if route["analysis"] == "explicit_dynamic"
    ]


def _moving_top_face():
    """Bottom face held, top face moving at ``V_FACE`` along z from ``t = 0``."""
    return {
        "dirichlet": [
            {"field": "displacement", "region": "z0", "components": ["x", "y", "z"], "value": 0.0},
            {"field": "velocity", "region": "zN", "components": ["z"], "value": V_FACE},
        ]
    }


def _uniform_velocity():
    return [
        {"region": "all", "components": [c], "value": v}
        for c, v in zip(("x", "y", "z"), V0, strict=True)
    ]


@pytest.mark.parametrize("route_id", list(ROUTES))
def test_free_bar_with_uniform_initial_velocity_translates_rigidly(tmp_path, route_id):
    manager = _manager(tmp_path, route_id, {"initial_velocity": _uniform_velocity()})
    manager.run()

    strategy = manager.strategy
    sim = strategy._get_sim()
    t_end = strategy._time
    route = ROUTES[route_id][0]
    dt = DT_EXPLICIT if route["analysis"] == "explicit_dynamic" else DT_IMPLICIT
    assert t_end == pytest.approx(dt * NSTEPS, rel=1e-10)
    assert strategy._step_count == NSTEPS

    u = sim.Displacement.to_numpy()
    # u is a sum of NSTEPS increments dt v0: its round-off is a few ulp of |u|.
    np.testing.assert_allclose(u, np.broadcast_to(np.multiply(V0, t_end), u.shape), rtol=1e-10)
    np.testing.assert_allclose(sim.Velocity.to_numpy(), np.broadcast_to(V0, u.shape), rtol=1e-10)
    # Round-off of u (~1e-19 m explicit, ~1e-16 m implicit) over 1 mm elements gives strains of
    # at most ~1e-13, so stresses below 1e-13 E; a velocity that never reached the state would
    # leave u = 0 and fail the displacement check instead.
    assert np.abs(sim.Stress.to_numpy()).max() <= 1e-13 * E_YOUNG


@pytest.mark.parametrize("route_id", list(ROUTES))
def test_initial_velocity_gradient_reaches_the_start_state(tmp_path, route_id):
    boundary = {
        "initial_velocity": [
            {"region": "all", "components": ["z"], "value": 0.0, "gradient": [0.0, 0.0, RATE]},
            {"region": "zN", "components": ["x"], "value": 0.5},
        ]
    }
    manager = _manager(tmp_path, route_id, boundary)
    manager.strategy.initialize()

    sim = manager.strategy._get_sim()
    xyz = sim.position.to_numpy()
    top = np.isclose(xyz[:, 2], NZ * H)
    for name in ("Velocity", "Velocity0"):
        field = getattr(sim, name, None)
        if field is None:
            assert name == "Velocity0"
            continue
        v0 = field.to_numpy()
        np.testing.assert_allclose(v0[:, 2], RATE * xyz[:, 2], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(v0[top, 0], 0.5, rtol=1e-12)
        np.testing.assert_allclose(v0[~top, 0], 0.0, atol=0.0)
        np.testing.assert_allclose(v0[:, 1], 0.0, atol=0.0)


@pytest.mark.parametrize("route_id", _explicit_routes())
def test_prescribed_velocity_is_on_the_start_state(tmp_path, route_id):
    manager = _manager(tmp_path, route_id, _moving_top_face())
    manager.strategy.initialize()

    sim = manager.strategy._get_sim()
    top = np.isclose(sim.position.to_numpy()[:, 2], NZ * H)
    for name in ("Velocity", "Velocity0"):
        v0 = getattr(sim, name).to_numpy()
        np.testing.assert_array_equal(v0[top, 2], V_FACE, err_msg=name)
        np.testing.assert_array_equal(v0[~top], 0.0, err_msg=name)
        np.testing.assert_array_equal(v0[:, :2], 0.0, err_msg=name)
    np.testing.assert_array_equal(sim.Acceleration.to_numpy()[top, 2], 0.0)


def test_staggered_explicit_takes_the_plain_explicit_first_step(tmp_path):
    """Bitwise: both routes start from the same state and the first step is the same predictor
    ``u_1 = u_0 + dt v_0 + dt^2 a_0 / 2`` with ``v_0 = V_FACE`` and ``a_0 = 0`` on the moving
    face and a body at rest elsewhere."""
    displacements = {}
    for route_id in ("explicit_dynamic", "staggered_explicit"):
        (tmp_path / route_id).mkdir()
        manager = _manager(tmp_path / route_id, route_id, _moving_top_face())
        manager.strategy.initialize()
        manager.strategy._step_count = 1
        manager.strategy._step()
        displacements[route_id] = manager.strategy._get_sim().Displacement.to_numpy()
    u = displacements["explicit_dynamic"]
    top = np.isclose(manager.strategy._get_sim().position.to_numpy()[:, 2], NZ * H)
    np.testing.assert_array_equal(u[top, 2], DT_EXPLICIT * V_FACE)
    np.testing.assert_array_equal(displacements["staggered_explicit"], u)


@pytest.mark.parametrize(
    ("mechanics", "extra_physics"),
    [
        pytest.param({"analysis_type": "quasi_static"}, {}, id="quasi_static"),
        pytest.param(
            {"analysis_type": "quasi_static"},
            {"thermal": dict(_THERMAL_PHYSICS)},
            id="quasi_static_staggered_thermal",
        ),
        pytest.param(
            {"analysis_type": "quasi_static"},
            {"damage": {"enabled": True, "model": "gtn"}},
            id="quasi_static_gtn",
        ),
        pytest.param(
            {"enabled": False},
            {"thermal": {**_THERMAL_PHYSICS, "coupling": "sequential"}},
            id="thermal_only",
        ),
    ],
)
def test_routes_without_inertia_refuse_initial_velocity(tmp_path, mechanics, extra_physics):
    from pydantic import ValidationError

    from tifem.Sim_managers.config.schema import SimConfig

    route = _route(
        "quasi_static", [_POWERLAW], solver={**_IMPLICIT_SOLVER, "thermal": _THERMAL_SOLVER}
    )
    raw = _raw(tmp_path, route, {"initial_velocity": _uniform_velocity()})
    raw["physics"]["mechanics"].update(mechanics)
    raw["physics"].update(deepcopy(extra_physics))
    with pytest.raises(ValidationError, match=r"initial_velocity .* requires physics\.mechanics"):
        SimConfig(**raw)
