"""Implicit (Newmark) dynamics starts from the configured initial velocity and a consistent
initial acceleration, through ``UnifiedSimManager`` on a 1 x 1 x 3 HEX8 bar.

- A free bar given a uniform ``initial_velocity`` and no loads translates rigidly:
  ``u(t) = v0 t`` and zero stress, on both the plain implicit-dynamic strategy and the
  staggered thermo-mechanical one.
- A bar loaded at ``t = 0`` starts with ``a0 = M^-1 (f_ext - f_int(u0))``: ``F / m`` at the
  loaded nodes, zero at the free unloaded and the clamped nodes.
- A ``gradient`` makes the initial velocity linear in the reference coordinates.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

H = 1.0e-3  # element edge [m]
NZ = 3
RHO = 7850.0  # [kg/m^3]
E_YOUNG = 200.0e9  # [Pa]
DT = 1.0e-4  # [s]
NSTEPS = 4
V0 = (1.5, -2.0, 3.0)  # [m/s]
F_NODE = 10.0  # [N] per loaded node


def _write_bar(path):
    """1 x 1 x NZ column of unit (mm) cubes with node sets all, z0 (bottom) and zN (top)."""
    nodes = [(i, j, k) for k in range(NZ + 1) for j in range(2) for i in range(2)]
    idx = {n: m + 1 for m, n in enumerate(nodes)}
    lines = ["*NODE"] + [f"{idx[n]}, {n[0]}.0, {n[1]}.0, {n[2]}.0" for n in nodes]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(NZ):
        conn = [(0, 0, e), (1, 0, e), (1, 1, e), (0, 1, e)]
        conn += [(0, 0, e + 1), (1, 0, e + 1), (1, 1, e + 1), (0, 1, e + 1)]
        lines.append(f"{e + 1}, " + ", ".join(str(idx[c]) for c in conn))
    lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(NZ))]
    sets = {
        "all": [idx[n] for n in nodes],
        "z0": [idx[n] for n in nodes if n[2] == 0],
        "zN": [idx[n] for n in nodes if n[2] == NZ],
    }
    for name, ids in sets.items():
        lines += [f"*NSET, NSET={name}", ", ".join(map(str, sorted(ids)))]
    path.write_text("\n".join(lines) + "\n")
    return path


def _raw(tmp_path, *, thermal, boundary, formulation="total_lagrangian"):
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": formulation,
            "analysis_type": "implicit_dynamic",
        }
    }
    solver = {
        "time": {"total": DT * NSTEPS, "dt": DT},
        "mechanical": {
            "type": "newton_krylov",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-10,
            "atol": 1e-12,
            "maxiter": 50,
        },
    }
    if thermal:
        physics["thermal"] = {
            "enabled": True,
            "coupling": "staggered",
            "initial_temperature": 293.15,
        }
        solver["thermal"] = {
            "type": "implicit",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-13,
            "maxiter": 2000,
        }
    return {
        "name": "implicit_initial_state",
        "mesh": {
            "file": str(_write_bar(tmp_path / "bar.inp")),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1e-3,
        },
        "physics": physics,
        "materials": [
            {
                "id": 0,
                "regions": [0],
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
                "Thermal": {
                    "thermal_expansion": 0.0,
                    "specific_heat": 460.0,
                    "QT_factor": 0.9,
                    "conductivity": 45.0,
                },
            }
        ],
        "boundary_conditions": boundary,
        "solver": solver,
        "output": {
            "directory": str(tmp_path / "out"),
            "frequency": 10_000,
            "fields": ["displacement"],
        },
    }


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _uniform_velocity():
    return [
        {"region": "all", "components": [c], "value": v}
        for c, v in zip(("x", "y", "z"), V0, strict=True)
    ]


@pytest.mark.parametrize("thermal", [False, True], ids=["implicit_dynamic", "staggered_thermal"])
def test_free_bar_with_uniform_initial_velocity_translates_rigidly(tmp_path, thermal):
    from tifem.Sim_managers.strategies.implicit_dynamic import ImplicitDynamicStrategy
    from tifem.Sim_managers.strategies.staggered import StaggeredMultiPhysicsStrategy

    raw = _raw(tmp_path, thermal=thermal, boundary={"initial_velocity": _uniform_velocity()})
    manager = _manager(raw)
    expected = StaggeredMultiPhysicsStrategy if thermal else ImplicitDynamicStrategy
    assert isinstance(manager.strategy, expected)
    manager.run()

    sim = manager.strategy._get_sim()
    t_end = manager.strategy._time
    assert t_end == pytest.approx(DT * NSTEPS, rel=1e-12)
    u = sim.Displacement.to_numpy()
    np.testing.assert_allclose(u, np.broadcast_to(np.multiply(V0, t_end), u.shape), rtol=1e-10)
    np.testing.assert_allclose(sim.Velocity.to_numpy(), np.broadcast_to(V0, u.shape), rtol=1e-10)
    # a = (u - u_pred) / (beta dt^2) carries the round-off of u: compare with the scale |v0| / dt.
    a_scale = max(abs(v) for v in V0) / DT
    np.testing.assert_allclose(sim.Acceleration.to_numpy(), 0.0, atol=1e-12 * a_scale)
    # Round-off of u ~ 1e-3 m on 1 mm elements: strains of 1e-16, stresses of ~1e-5 Pa.
    assert np.abs(sim.Stress.to_numpy()).max() <= 1e-13 * E_YOUNG


def test_loaded_bar_starts_with_the_equilibrium_acceleration(tmp_path):
    boundary = {
        "dirichlet": [{"field": "displacement", "region": "z0", "value": 0.0}],
        "loads": [{"type": "traction", "region": "zN", "value": [0.0, 0.0, F_NODE]}],
    }
    manager = _manager(_raw(tmp_path, thermal=False, boundary=boundary))
    manager.strategy.initialize()

    sim = manager.strategy._get_sim()
    a0 = sim.Acceleration.to_numpy()
    z = sim.position.to_numpy()[:, 2]
    top, bottom = np.isclose(z, NZ * H), np.isclose(z, 0.0)
    corner_mass = RHO * H**3 / 8.0  # each top node belongs to one element

    np.testing.assert_allclose(a0[top, 2], F_NODE / corner_mass, rtol=1e-10)
    np.testing.assert_allclose(a0[top, :2], 0.0, atol=1e-10)
    np.testing.assert_allclose(a0[~top], 0.0, atol=1e-10)
    assert bottom.sum() == 4
    np.testing.assert_allclose(sim.Velocity.to_numpy(), 0.0, atol=0.0)


def test_initial_velocity_gradient_is_linear_in_reference_coordinates(tmp_path):
    rate = 40.0  # [1/s]
    boundary = {
        "initial_velocity": [
            {"region": "all", "components": ["z"], "value": 0.0, "gradient": [0.0, 0.0, rate]},
            {"region": "zN", "components": ["x"], "value": 0.5},
        ],
        "dirichlet": [{"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0}],
    }
    manager = _manager(_raw(tmp_path, thermal=False, boundary=boundary))
    manager.strategy.initialize()

    sim = manager.strategy._get_sim()
    v0 = sim.Velocity.to_numpy()
    xyz = sim.position.to_numpy()
    top = np.isclose(xyz[:, 2], NZ * H)
    np.testing.assert_allclose(v0[:, 2], rate * xyz[:, 2], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(v0[top, 0], 0.5, rtol=1e-12)
    np.testing.assert_allclose(v0[~top, 0], 0.0, atol=0.0)
    np.testing.assert_allclose(v0[:, 1], 0.0, atol=0.0)
