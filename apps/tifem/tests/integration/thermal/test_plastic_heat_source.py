"""Taylor-Quinney plastic heat reaches the nodal temperature through ``UnifiedSimManager.run()``.

A bar of HEX8 along x (one element across y and z) is strained in uniaxial strain: every node
has ``u_x = u_y = 0``, the ``z = 0`` face is held and (part of) the ``z = H`` face is pulled, so
the displacement field is fully prescribed and every strained Gauss point follows the same
return map. The power-law EVP
material heats by ``chi sigma : d eps_p / (rho c_p)`` per step; the integrator publishes the
same power to ``Heat_Source`` and the thermal step (backward Euler, insulated) turns it into
nodal temperature. Two checks:

- adiabatic block (one plastic material, conductivity tiny): the nodal temperature rise equals
  the per-step sum ``chi VM_{n+1} (p_{n+1} - p_n) / (rho c_p)`` read off the Gauss points, and
  equals the Gauss-point ``El_Temp`` (reset to the nodal value at every accepted step, so heat
  is counted once). Runs on the staggered implicit-dynamic route (demo 11's) and on the
  quasi-static stagger loop, TL and small strain.
- conduction: only the ``z = H`` nodes of the first quarter of the bar are pulled (the rest
  are held), so only that zone (and one transition element) flows; its heat spreads into the
  unstrained part, and the lumped heat content ``sum C_L (T - T0)`` equals the generated heat
  ``sum_steps sum_gp Q dt w detJ0``. (A second, stronger material would not do: the rate-form
  plastic route binds one constitutive block, ``Sim.Constit``, to every element.)

Before the wiring (D41) nothing wrote ``Heat_Source`` and the nodal temperature stayed at T0.
"""

import gc
import os

import numpy as np
import pytest

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

ti = pytest.importorskip("taichi")

RHO, CP = 7850.0, 460.0  # [kg/m^3], [J/(kg K)]
CHI = 0.9  # Taylor-Quinney fraction
T0 = 293.15  # [K]
H_MM = 1.0  # bar cross-section side [mm]
DT, NSTEPS = 0.01, 40  # [s]
EPS_END = 0.04  # final uniaxial strain e_zz
SIGMA0 = 350.0e6  # [Pa]


def _write_bar_mesh(path, nx, n_hot):
    """``nx`` HEX8 along x (``H_MM`` each, ELSET 0); ``z1`` = top nodes with ``i <= n_hot``, ``z1_held`` the rest."""
    idx = {}
    nodes = []
    for i in range(nx + 1):
        for j in range(2):
            for k in range(2):
                idx[(i, j, k)] = len(nodes) + 1
                nodes.append((i * H_MM, j * H_MM, k * H_MM))
    lines = ["*HEADING", "uniaxial-strain bar", "*NODE"]
    lines += [f"{n}, {x!r}, {y!r}, {z!r}" for n, (x, y, z) in enumerate(nodes, 1)]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(nx):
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
    lines.append(", ".join(str(e + 1) for e in range(nx)))
    sets = {
        "all": list(range(1, len(nodes) + 1)),
        "z0": [idx[(i, j, 0)] for i in range(nx + 1) for j in range(2)],
        "z1": [idx[(i, j, 1)] for i in range(n_hot + 1) for j in range(2)],
        "z1_held": [idx[(i, j, 1)] for i in range(n_hot + 1, nx + 1) for j in range(2)],
    }
    for name, ids in sets.items():
        if not ids:
            continue
        lines.append(f"*NSET, NSET={name}")
        lines.append(", ".join(map(str, sorted(ids))))
    path.write_text("\n".join(lines) + "\n")


def _material(mid, sigma0, conductivity):
    return {
        "id": mid,
        "regions": [mid],
        "type": "PowerLawModel",
        "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": RHO},
        "Plastic": {
            "sigma0": sigma0,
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
            "specific_heat": CP,
            "QT_factor": CHI,
            "conductivity": conductivity,
        },
    }


def _raw(route, formulation, mesh, out, *, held, conductivity):
    u_end = EPS_END * H_MM * 1e-3  # [m]
    dirichlet = [
        {"field": "displacement", "region": "all", "components": ["x"], "value": 0.0},
        {"field": "displacement", "region": "all", "components": ["y"], "value": 0.0},
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
        {
            "field": "displacement",
            "region": "z1",
            "components": ["z"],
            "value": {
                "type": "ramp",
                "start": 0.0,
                "end": u_end,
                "t_start": 0.0,
                "t_end": DT * NSTEPS,
            },
        },
    ]
    solver = {
        "time": {"total": DT * NSTEPS, "dt": DT},
        "mechanical": {
            "type": "newton_krylov",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-10,
            "atol": 1e-12,
            "maxiter": 200,
            # Relative displacement change between stagger passes; the block moves less than
            # 1e-4 m in norm, so this is at most the former absolute 1e-12 m.
            "stagger_tol": 1e-8,
        },
        "thermal": {
            "type": "implicit",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-13,
            "maxiter": 2000,
        },
    }
    if route == "implicit_dynamic":
        solver["time"]["integrator"] = {"type": "newmark_average_accel"}
    else:
        solver["damage"] = {"max_stagger": 30, "stagger_tol": 1e-12}
    if held:
        dirichlet.append(
            {"field": "displacement", "region": "z1_held", "components": ["z"], "value": 0.0}
        )
    materials = [_material(0, SIGMA0, conductivity)]
    return {
        "name": f"plastic_heat_{route}_{formulation}",
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3, "scale_factor": 1e-3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": formulation,
                "analysis_type": route,
            },
            "thermal": {"enabled": True, "coupling": "staggered", "initial_temperature": T0},
        },
        "materials": materials,
        "boundary_conditions": {"dirichlet": dirichlet},
        "solver": solver,
        "output": {"directory": str(out), "frequency": 10_000, "fields": ["temperature"]},
    }


def _von_mises(s):
    """Von Mises stress of tensorial-Voigt rows (xx, yy, zz, yz, xz, xy)."""
    sxx, syy, szz, syz, sxz, sxy = (s[..., i] for i in range(6))
    return np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (syz**2 + sxz**2 + sxy**2)
    )


def _run(tmp, route, formulation, *, nx, n_hot, conductivity, rejected=()):
    """Run the bar. ``rejected`` numbers the attempts, from 1, whose finished trial is refused
    before its archive, so that the step is cut (quasi-static stagger)."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp / "bar.inp"
    _write_bar_mesh(mesh, nx, n_hot)

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw = _raw(
        route,
        formulation,
        mesh,
        tmp / "out",
        held=n_hot < nx,
        conductivity=conductivity,
    )
    mgr = UnifiedSimManager(config=SimConfig(**raw))
    sim = mgr.components.fe_operators["thermal"].sim
    weights = np.array([sim.element.GPs[g][3] for g in range(sim.element.nGP)])
    vol_w = sim.Vol0.to_numpy() * weights[None, :]  # w detJ0 per GP [m^3]

    rec = {"converged": [], "heat_J": 0.0, "adiabatic_K": np.zeros(sim.Vol0.shape)}
    peeq_prev = [sim.PEEQ.to_numpy()]
    step = mgr.strategy._step
    if rejected:
        refuse = mgr.strategy._refuse_failed_returns

        def _refuse(*, step, t):
            if len(rec["converged"]) + 1 in rejected:
                return mgr.strategy._rejected_step("forced failure", step=step, t=t)
            return refuse(step=step, t=t)

        mgr.strategy._refuse_failed_returns = _refuse

    def _recording_step():
        result = step()
        rec["converged"].append(bool(result.converged))
        if not result.converged:
            return result
        peeq = sim.PEEQ.to_numpy()
        vm = _von_mises(sim.Stress.to_numpy())
        # Backward-Euler return: the step heats by chi VM_{n+1} dp / (rho c_p).
        rec["adiabatic_K"] += CHI * vm * (peeq - peeq_prev[0]) / (RHO * CP)
        rec["heat_J"] += float((sim.Heat_Source.to_numpy() * vol_w).sum()) * result.dt
        peeq_prev[0] = peeq
        return result

    mgr.strategy._step = _recording_step
    mgr.run()
    rec.update(
        steps=mgr.strategy._step_count,
        x=sim.position.to_numpy()[:, 0],
        T=sim.Temperature.to_numpy(),
        el_temp=sim.El_Temp.to_numpy(),
        peeq=sim.PEEQ.to_numpy(),
        cap=sim.Lumped_Capacity.to_numpy(),
        vol_w=vol_w,
    )
    return rec


ADIABATIC_CASES = (
    ("implicit_dynamic", "total_lagrangian"),
    ("quasi_static", "total_lagrangian"),
    ("quasi_static", "small_strain"),
)


@pytest.fixture(scope="module", params=ADIABATIC_CASES, ids=lambda c: f"{c[0]}-{c[1]}")
def adiabatic_block(request, tmp_path_factory):
    route, formulation = request.param
    tmp = tmp_path_factory.mktemp(f"adiabatic_{route}_{formulation}")
    return _run(tmp, route, formulation, nx=1, n_hot=1, conductivity=1.0e-9)


def test_adiabatic_nodal_rise_equals_the_plastic_work_estimate(adiabatic_block):
    r = adiabatic_block
    assert r["steps"] == NSTEPS
    assert r["converged"] == [True] * NSTEPS
    assert r["peeq"].min() > 0.02  # the block flowed plastically
    rise_gp = r["adiabatic_K"]
    # Uniform strain: every GP has the same history.
    np.testing.assert_allclose(rise_gp, rise_gp.mean(), rtol=1e-9)
    expected = float(rise_gp.mean())
    assert expected > 3.0  # [K]; chi sigma eps_p / (rho c_p) ~ 0.9 * 1e9 * 0.03 / 3.6e6
    rise = r["T"] - T0
    np.testing.assert_allclose(rise, expected, rtol=1e-8)


def test_gp_temperature_follows_the_nodal_one(adiabatic_block):
    r = adiabatic_block
    # Reset to the interpolated nodal temperature at every accepted step: one heat budget.
    np.testing.assert_allclose(r["el_temp"], r["T"].mean(), rtol=1e-12)


def test_cut_steps_keep_the_heat_balance(tmp_path):
    """Insulated, two elements, one of them pulled: the heat content gained is the plastic work
    of the accepted sub-steps. The heat of a rejected trial would show, each one being about
    1/40 of the total."""
    rejected = (10, 20, 21)  # one cut, then two cuts in a row
    r = _run(
        tmp_path,
        "quasi_static",
        "total_lagrangian",
        nx=2,
        n_hot=1,
        conductivity=45.0,
        rejected=rejected,
    )
    assert r["steps"] == NSTEPS
    assert [n for n, ok in enumerate(r["converged"], 1) if not ok] == list(rejected)
    assert len(r["converged"]) > NSTEPS + len(rejected)  # the cut steps took sub-steps
    gained = float((r["cap"] * (r["T"] - T0)).sum())
    assert gained > 0.0 and np.ptp(r["T"]) > 1e-3
    np.testing.assert_allclose(gained, r["heat_J"], rtol=1e-9)
    work = RHO * CP * float((r["adiabatic_K"] * r["vol_w"]).sum())
    np.testing.assert_allclose(gained, work, rtol=1e-8)
    mean_rise = gained / r["cap"].sum()
    np.testing.assert_allclose(mean_rise, work / (RHO * CP * r["vol_w"].sum()), rtol=1e-8)


@pytest.fixture(scope="module")
def hot_zone_bar(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hot_zone")
    return _run(tmp, "implicit_dynamic", "total_lagrangian", nx=12, n_hot=3, conductivity=45.0)


def test_hot_zone_heat_is_conserved_and_diffuses(hot_zone_bar):
    r = hot_zone_bar
    assert r["steps"] == NSTEPS
    assert r["converged"] == [True] * NSTEPS
    peeq = r["peeq"]
    assert peeq[:3].min() > 0.02 and peeq[4:].max() == 0.0  # hot zone + transition element 3
    # Insulated: the lumped heat content gained equals the published Taylor-Quinney heat.
    heat = r["heat_J"]
    assert heat > 0.0
    np.testing.assert_allclose((r["cap"] * (r["T"] - T0)).sum(), heat, rtol=1e-9)
    x = r["x"]
    t_far = r["T"][x == x.max()]
    t_hot = r["T"][x == 0.0]
    # Conduction carried heat into the unstrained part (diffusion length ~ sqrt(alpha t) ~ 2.5 mm)
    # and kept every node below the largest adiabatic rise (maximum principle); without
    # conduction the far end would stay at T0 and the hot end would sit at its adiabatic rise.
    assert t_far.min() > T0 + 1e-3
    assert t_hot.max() < T0 + float(r["adiabatic_K"].max())
    assert t_hot.min() > t_far.max()
