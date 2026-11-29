"""A radiating cube cools through ``UnifiedSimManager.run()`` (thermal-only, implicit).

One HEX8 cube (1 mm) starts at T0 = 900 K and radiates from all six faces to 300 K (black
body). Every node carries the same lumped capacity and the same share of face area, so the
temperature stays uniform and each step of the thermal sub-solver (one linear solve of the
linearised backward-Euler step, ``(C/dt + h A) dT = -q(T_n) A`` with ``h = 4 eps sigma T_n^3``)
is reproduced by the scalar recursion below. Before the sign fix the radiative flux entered
the residual as a heat INPUT (``R = K T - Q - f_ext`` with ``f_ext = +q A``) and the cube heated
up, and the operator ``K - K_ext`` lost its positive radiative conductance.
"""

import gc
import os

import numpy as np
import pytest

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

ti = pytest.importorskip("taichi")

RHO, CP, K = 7850.0, 460.0, 45.0
SIGMA = 5.670374419e-8
T0, T_INF = 900.0, 300.0  # [K]
L = 1.0e-3  # cube side [m]
DT, NSTEPS = 0.05, 40  # [s]


def _write_cube(path):
    nodes = [(i * 1.0, j * 1.0, k * 1.0) for i in range(2) for j in range(2) for k in range(2)]
    idx = {(i, j, k): 4 * i + 2 * j + k for i in range(2) for j in range(2) for k in range(2)}
    conn = [idx[c] + 1 for c in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))]
    conn += [idx[c] + 1 for c in ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]
    lines = ["*HEADING", "radiating cube", "*NODE"]
    lines += [f"{n}, {x!r}, {y!r}, {z!r}" for n, (x, y, z) in enumerate(nodes, 1)]
    lines += ["*ELEMENT, TYPE=C3D8", "1, " + ", ".join(map(str, conn)), "*ELSET, ELSET=0", "1"]
    path.write_text("\n".join(lines) + "\n")
    # Six faces, corner nodes in cyclic order (0-based ids).
    faces = []
    for axis in range(3):
        for side in range(2):
            ring = []
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = [0, 0, 0]
                c[axis] = side
                c[(axis + 1) % 3] = a
                c[(axis + 2) % 3] = b
                ring.append(idx[tuple(c)])
            faces.append(ring)
    return np.array(faces, dtype=np.int32)


@pytest.fixture(scope="module")
def cooled_cube(tmp_path_factory):
    from tifem.bc_loads import BCContext, RadiationBC
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    tmp = tmp_path_factory.mktemp("radiating_cube")
    faces = _write_cube(tmp / "cube.inp")
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw = {
        "name": "radiating_cube",
        "mesh": {
            "file": str(tmp / "cube.inp"),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1e-3,
        },
        "physics": {
            "mechanics": {"enabled": False},
            "thermal": {"enabled": True, "coupling": "staggered", "initial_temperature": T0},
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 210e9, "nu": 0.3, "rho": RHO},
                "Thermal": {"specific_heat": CP, "conductivity": K, "thermal_expansion": 0.0},
            }
        ],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {"total": DT * NSTEPS, "dt": DT},
            "thermal": {
                "type": "implicit",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1e-13,
                "maxiter": 200,
            },
        },
        "output": {"directory": str(tmp / "out"), "frequency": 10_000, "fields": ["temperature"]},
    }
    mgr = UnifiedSimManager(config=SimConfig(**raw))
    op = mgr.components.fe_operators["thermal"]
    rad = RadiationBC(n_faces=len(faces))
    rad.set_bc_faces(
        faces,
        emissivity=np.ones(len(faces)),
        T_ambient=np.full(len(faces), T_INF),
        view_factor=np.ones(len(faces)),
    )
    rad.compute_face_areas(op.sim.position)
    existing = getattr(op, "bc_context", None)
    constraints = existing.constraints if existing is not None else None
    op.bc_context = BCContext(constraints=constraints, loads=[rad])
    history = []
    step = mgr.strategy._step

    def _recording_step():
        result = step()
        history.append(op.sim.Temperature.to_numpy().copy())
        return result

    mgr.strategy._step = _recording_step
    mgr.run()
    return {"T": np.array(history), "area": rad.face_area.to_numpy()}


def test_face_areas(cooled_cube):
    np.testing.assert_allclose(cooled_cube["area"], L * L, rtol=1e-12)


def test_cube_cools_at_the_linearised_backward_euler_rate(cooled_cube):
    hist = cooled_cube["T"]
    assert hist.shape == (NSTEPS, 8)
    # Uniform: every node has the same capacity and face share.
    np.testing.assert_allclose(hist, hist[:, :1].repeat(8, axis=1), rtol=1e-12)
    c_tot = RHO * CP * L**3  # [J/K]
    area = 6.0 * L * L  # [m^2]
    t = T0
    expected = []
    for _ in range(NSTEPS):
        q = SIGMA * (t**4 - T_INF**4)  # [W/m^2] lost
        h = 4.0 * SIGMA * t**3
        t = t - q * area / (c_tot / DT + h * area)
        expected.append(t)
    expected = np.array(expected)
    assert np.all(np.diff(hist[:, 0]) < 0.0)  # cools monotonically
    assert hist[-1, 0] > T_INF
    np.testing.assert_allclose(hist[:, 0], expected, rtol=1e-10)
    # Against the exact lumped ODE the linearised step is first-order accurate.
    assert T0 - hist[-1, 0] > 50.0
