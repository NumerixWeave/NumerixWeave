"""The Gauss-point temperature ``El_Temp`` starts at the initial temperature on every route.

With the thermal PDE off nothing used to seed it, so the return maps' thermal softening read
0 K: no softening for JohnsonCook / PowerLaw, an ``exp(alpha T_ref)`` boost for Voce. It now
starts at ``physics.thermal.initial_temperature`` (also with ``enabled: false``), else at room
temperature (293.15 K), with the thermal PDE on or off.
"""

import gc

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

T_MELT = 1793.0
SIGMA0, EPS0, N_HARD = 350.0e6, 1.0e-3, 0.3
EDOT0, M_RATE = 1.0, 0.02


def _write_cube(path):
    nodes = [(i, j, k) for k in range(2) for j in range(2) for i in range(2)]
    lines = ["*HEADING", "cube", "*NODE"]
    lines += [f"{n}, {x}.0, {y}.0, {z}.0" for n, (x, y, z) in enumerate(nodes, 1)]
    lines += ["*ELEMENT, TYPE=C3D8", "1, 1, 2, 4, 3, 5, 6, 8, 7", "*ELSET, ELSET=0", "1"]
    lines += ["*NSET, NSET=all", ", ".join(str(n) for n in range(1, 9))]
    lines += ["*NSET, NSET=z0", "1, 2, 3, 4", "*NSET, NSET=z1", "5, 6, 7, 8"]
    path.write_text("\n".join(lines) + "\n")


def _raw(mesh, out, route, thermal, strain):
    material = {
        "id": 0,
        "regions": [0],
        "type": "PowerLawModel",
        "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": 7850.0},
        "Plastic": {
            "sigma0": SIGMA0,
            "eps0": EPS0,
            "n": N_HARD,
            "edot0": EDOT0,
            "m": M_RATE,
            "k": 1.0,
            "T_ref": 293.0,
            "T_melt": T_MELT,
        },
        "Thermal": {
            "thermal_expansion": 0.0,
            "specific_heat": 460.0,
            "QT_factor": 0.9,
            "conductivity": 45.0,
        },
    }
    u = strain * 1e-3
    ramp = {"type": "ramp", "start": 0.0, "end": u, "t_start": 0.0, "t_end": 1.0}
    physics = {
        "mechanics": {"enabled": True, "formulation": "small_strain", "analysis_type": route}
    }
    if thermal is not None:
        physics["thermal"] = thermal
    solver = {
        "time": {"total": 1.0, "dt": 1.0 if route != "explicit_dynamic" else 1e-7},
        "mechanical": {
            "type": "newton_krylov",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-12,
            "atol": 1e-6,
            "maxiter": 50,
        },
    }
    if thermal is not None and thermal.get("enabled"):
        solver["thermal"] = {"type": "implicit", "linear_solver": "cg", "rtol": 1e-12}
    return {
        "name": f"gp_temperature_{route}",
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3, "scale_factor": 1e-3},
        "physics": physics,
        "materials": [material],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["x"], "value": 0.0},
                {"field": "displacement", "region": "all", "components": ["y"], "value": 0.0},
                {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
                {"field": "displacement", "region": "z1", "components": ["z"], "value": ramp},
            ]
        },
        "solver": solver,
        "output": {"directory": str(out), "frequency": 10_000, "fields": ["displacement"]},
    }


def _manager(tmp, route, thermal=None, strain=0.0):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp / "cube.inp"
    _write_cube(mesh)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=True, log_level=ti.WARN)
    return UnifiedSimManager(config=SimConfig(**_raw(mesh, tmp / "out", route, thermal, strain)))


@pytest.mark.parametrize(
    ("route", "thermal", "expected"),
    [
        ("quasi_static", None, 293.15),
        ("implicit_dynamic", None, 293.15),
        ("explicit_dynamic", None, 293.15),
        ("quasi_static", {"enabled": False, "initial_temperature": 500.0}, 500.0),
        (
            "implicit_dynamic",
            {"enabled": True, "coupling": "staggered", "initial_temperature": 400.0},
            400.0,
        ),
    ],
    ids=["qs", "implicit", "explicit", "qs_thermal_block_off", "implicit_thermal_on"],
)
def test_gp_temperature_is_seeded_at_setup(tmp_path, route, thermal, expected):
    mgr = _manager(tmp_path, route, thermal)
    sim = mgr.strategy._get_sim()
    np.testing.assert_array_equal(sim.El_Temp.to_numpy(), expected)
    if hasattr(sim, "El_Temp0"):
        np.testing.assert_array_equal(sim.El_Temp0.to_numpy(), expected)


def test_first_plastic_step_softens_at_room_temperature(tmp_path):
    """One quasi-static uniaxial-strain step: VM = sigma0 (1 + p/eps0)^n (1 + x)^m (1 - T0/T_melt)
    with T0 = 293.15 K and x = p / (edot0 dt), dt = 1 s being the step over which the quasi-static
    strategy evaluates the rate; at 0 K the softening factor would be 1."""
    mgr = _manager(tmp_path, "quasi_static", strain=0.01)
    mgr.run()
    sim = mgr.strategy._get_sim()
    peeq = sim.PEEQ.to_numpy()
    s = sim.Stress.to_numpy()
    vm = np.sqrt(
        0.5
        * (
            (s[..., 0] - s[..., 1]) ** 2
            + (s[..., 1] - s[..., 2]) ** 2
            + (s[..., 2] - s[..., 0]) ** 2
        )
        + 3.0 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2)
    )
    assert peeq.min() > 1e-3
    rate_factor = (1.0 + peeq / (EDOT0 * 1.0)) ** M_RATE
    flow = SIGMA0 * (1.0 + peeq / EPS0) ** N_HARD * rate_factor * (1.0 - 293.15 / T_MELT)
    np.testing.assert_allclose(vm, flow, rtol=1e-5)
