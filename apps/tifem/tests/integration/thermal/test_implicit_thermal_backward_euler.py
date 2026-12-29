"""Fourier thermal steps against the analytic 1-D cosine decay through ``UnifiedSimManager.run()``.

A column of HEX8 (insulated everywhere) starts at T0 + A cos(pi x / L). With
``solver.thermal.type: implicit`` it runs on three routes: the staggered implicit-dynamic
route (demo 05's), the quasi-static stagger loop (thermal solved once per stagger pass, all
passes from the same T_n) and a thermal-only run (``physics.mechanics.enabled: false``). The
mode amplitude must decay as the backward-Euler factor (1 + alpha lambda_h dt)^-n, with
lambda_h the lumped-capacity linear-element eigenvalue of the mode, which is (pi/L)^2 up to
O(h^2); it also sits within the time error of exp(-alpha (pi/L)^2 t). A step that drops the
capacity solves the steady problem instead (amplitude 0 after one step), and one that never
assembles K leaves it at A. The thermal-only run with ``type: explicit`` must follow the
forward-Euler factor (1 - alpha lambda_h dt)^n of the lumped scheme.
"""

import gc
import math
import os

import numpy as np
import pytest

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

ti = pytest.importorskip("taichi")

RHO, CP, K = 7800.0, 460.0, 45.0  # steel [kg/m^3], [J/(kg K)], [W/(m K)]
ALPHA = K / (RHO * CP)  # diffusivity [m^2/s]
NX = 20  # elements along the bar
L_MM, H_MM = 10.0, 0.5  # bar length and square cross-section side [mm]
T0, AMP = 300.0, 10.0  # [K]
DT, NSTEPS = 0.05, 20  # [s]; alpha (pi/L)^2 DT = 0.062, total decay ~ 0.30


def _write_bar_mesh(path):
    """One row of NX HEX8 along x, a single element across y and z (Abaqus .inp, mm)."""
    idx = {}
    nodes = []
    for i in range(NX + 1):
        for j in range(2):
            for k in range(2):
                idx[(i, j, k)] = len(nodes) + 1
                nodes.append((i * L_MM / NX, j * H_MM, k * H_MM))
    lines = ["*HEADING", "1-D thermal bar", "*NODE"]
    lines += [f"{n}, {x!r}, {y!r}, {z!r}" for n, (x, y, z) in enumerate(nodes, 1)]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(NX):
        conn = [
            idx[(e, 0, 0)],
            idx[(e + 1, 0, 0)],
            idx[(e + 1, 1, 0)],
            idx[(e, 1, 0)],
            idx[(e, 0, 1)],
            idx[(e + 1, 0, 1)],
            idx[(e + 1, 1, 1)],
            idx[(e, 1, 1)],
        ]
        lines.append(f"{e + 1}, " + ", ".join(map(str, conn)))
    lines.append("*ELSET, ELSET=0")
    lines.append(", ".join(str(e + 1) for e in range(NX)))
    path.write_text("\n".join(lines) + "\n")


ROUTES = ("implicit_dynamic", "quasi_static", "thermal_only")
DT_EXPLICIT, NSTEPS_EXPLICIT = 0.005, 200  # [s]; below the lumped HEX8 stability bound


def _raw(route, thermal_type, dt, nsteps, mesh, out):
    """Manager config of the bar on ``route`` with ``solver.thermal.type = thermal_type``."""
    mechanics = {"enabled": route != "thermal_only"}
    solver = {
        "time": {"total": dt * nsteps, "dt": dt},
        "thermal": {
            "type": thermal_type,
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-12,
            "maxiter": 2000,
        },
    }
    if route != "thermal_only":
        mechanics.update(formulation="total_lagrangian", analysis_type=route)
        solver["mechanical"] = {
            "type": "newton_krylov",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-8,
        }
    if route == "implicit_dynamic":
        solver["time"]["integrator"] = {"type": "newmark_average_accel"}
    return {
        "name": f"thermal_bar_{route}_{thermal_type}",
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3, "scale_factor": 1e-3},
        "physics": {
            "mechanics": mechanics,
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
        "boundary_conditions": {"dirichlet": []},  # insulated, unloaded
        "solver": solver,
        "output": {"directory": str(out), "frequency": 10_000, "fields": ["temperature"]},
    }


def _run_bar(tmp, route, thermal_type, dt, nsteps):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp / "bar.inp"
    _write_bar_mesh(mesh)

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw = _raw(route, thermal_type, dt, nsteps, mesh, tmp / "out")
    mgr = UnifiedSimManager(config=SimConfig(**raw))
    op = mgr.components.fe_operators["thermal"]
    sim = op.sim
    x = sim.position.to_numpy()[:, 0]  # [m]
    mode = np.cos(np.pi * x / (L_MM * 1e-3))
    t_init = T0 + AMP * mode
    sim.Temperature.from_numpy(t_init)
    sim.Temperature0.from_numpy(t_init)
    converged = []
    step = mgr.strategy._step

    def _recording_step():
        result = step()
        converged.append(bool(result.converged))
        return result

    mgr.strategy._step = _recording_step
    mgr.run()
    return {
        "t_init": t_init,
        "t_end": sim.Temperature.to_numpy(),
        "t_archive": sim.Temperature0.to_numpy(),
        "mode": mode,
        "cap": sim.Lumped_Capacity.to_numpy(),
        "steps": mgr.strategy._step_count,
        "converged": converged,
        "lumped": getattr(op, "lumped_capacity", None),
        "strategy": type(mgr.strategy).__name__,
        "has_displacement": hasattr(sim, "Displacement"),
    }


@pytest.fixture(scope="module", params=ROUTES)
def decayed_bar(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"bar_{request.param}")
    r = _run_bar(tmp, request.param, "implicit", DT, NSTEPS)
    r["route"] = request.param
    return r


@pytest.fixture(scope="module")
def explicit_thermal_only_bar(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bar_explicit_thermal_only")
    return _run_bar(tmp, "thermal_only", "explicit", DT_EXPLICIT, NSTEPS_EXPLICIT)


def _lam_h():
    """Lumped-capacity linear-element eigenvalue of cos(k x): (2/h^2)(1 - cos kh)."""
    k = math.pi / (L_MM * 1e-3)
    h = L_MM * 1e-3 / NX
    return 2.0 / (h * h) * (1.0 - math.cos(k * h))


def _amplitude(t, mode):
    return float(((t - T0) * mode).sum() / (mode * mode).sum())


def test_cosine_mode_decays_at_the_backward_euler_rate(decayed_bar):
    r = decayed_bar
    assert r["steps"] == NSTEPS
    # Every step archived: the quasi-static stagger loop converges (pass 2 sees no change).
    assert r["converged"] == [True] * NSTEPS
    np.testing.assert_array_equal(r["t_archive"], r["t_end"])
    k = math.pi / (L_MM * 1e-3)
    # (2/h^2)(1 - cos kh) = k^2 (1 - (kh)^2/12 + ...).
    lam_h = _lam_h()
    amp = _amplitude(r["t_end"], r["mode"])
    discrete = AMP * (1.0 + ALPHA * lam_h * DT) ** -NSTEPS
    continuum_be = AMP * (1.0 + ALPHA * k * k * DT) ** -NSTEPS
    exact = AMP * math.exp(-ALPHA * k * k * DT * NSTEPS)
    # Fully discrete backward Euler: exact up to the CG tolerance.
    assert amp == pytest.approx(discrete, rel=1e-6)
    # Spatial error O((kh)^2/12) = 2e-3 relative on the rate.
    assert amp == pytest.approx(continuum_be, rel=5e-3)
    # Backward-Euler time error against the analytic decay, ~ n (alpha k^2 dt)^2 / 2 = 4 %.
    assert amp == pytest.approx(exact, rel=6e-2)
    assert amp > exact  # backward Euler under-damps the mode at this dt
    assert r["lumped"] is True  # HEX8: the explicit route's row-sum capacity


def test_profile_stays_a_cosine_and_heat_is_conserved(decayed_bar):
    r = decayed_bar
    amp = _amplitude(r["t_end"], r["mode"])
    np.testing.assert_allclose(r["t_end"], T0 + amp * r["mode"], atol=1e-6 * AMP)
    # Insulated: the lumped heat content sum C_L T is conserved.
    np.testing.assert_allclose(
        (r["cap"] * r["t_end"]).sum(), (r["cap"] * r["t_init"]).sum(), rtol=1e-12
    )


def test_route_strategy_and_mechanics_fields(decayed_bar):
    r = decayed_bar
    assert r["strategy"] == "StaggeredMultiPhysicsStrategy"
    assert r["has_displacement"] is (r["route"] != "thermal_only")


@pytest.mark.parametrize(
    ("route", "thermal_type"),
    [
        ("implicit_dynamic", "implicit"),
        ("quasi_static", "implicit"),
        ("thermal_only", "implicit"),
        ("thermal_only", "explicit"),
    ],
)
def test_a_shorter_last_step_decays_by_its_own_length(tmp_path, route, thermal_type):
    """Two and a half steps: two factors of dt and one of dt / 2, each exact for the scheme."""
    dt = DT if thermal_type == "implicit" else DT_EXPLICIT
    r = _run_bar(tmp_path, route, thermal_type, dt, 2.5)
    assert r["steps"] == 3 and r["converged"] == [True] * 3
    z = ALPHA * _lam_h() * dt
    if thermal_type == "implicit":
        factor, full_last = 1.0 / ((1.0 + z) ** 2 * (1.0 + z / 2)), (1.0 + z) ** -3
    else:
        factor, full_last = (1.0 - z) ** 2 * (1.0 - z / 2), (1.0 - z) ** 3
    amp = _amplitude(r["t_end"], r["mode"])
    assert amp == pytest.approx(AMP * factor, rel=1e-6)
    assert amp != pytest.approx(AMP * full_last, rel=1e-3)


def test_explicit_thermal_only_follows_the_forward_euler_factor(explicit_thermal_only_bar):
    r = explicit_thermal_only_bar
    assert r["steps"] == NSTEPS_EXPLICIT
    assert r["converged"] == [True] * NSTEPS_EXPLICIT
    lam_h = _lam_h()
    k = math.pi / (L_MM * 1e-3)
    amp = _amplitude(r["t_end"], r["mode"])
    discrete = AMP * (1.0 - ALPHA * lam_h * DT_EXPLICIT) ** NSTEPS_EXPLICIT
    exact = AMP * math.exp(-ALPHA * k * k * DT_EXPLICIT * NSTEPS_EXPLICIT)
    # Lumped forward Euler on the cosine mode: exact up to round-off.
    assert amp == pytest.approx(discrete, rel=1e-9)
    # Forward Euler over-damps: below the analytic decay, within its time error (~0.3 %).
    assert amp < exact
    assert amp == pytest.approx(exact, rel=5e-3)
    np.testing.assert_allclose(r["t_end"], T0 + amp * r["mode"], atol=1e-9 * AMP)
    np.testing.assert_allclose(
        (r["cap"] * r["t_end"]).sum(), (r["cap"] * r["t_init"]).sum(), rtol=1e-12
    )
