"""Nodal traction and body force drive the explicit classical GTN route (f64, CPU).

The explicit GTN integrator assembles the internal force in its own ``Force_update`` kernel,
so the strategy subtracts the nodal loads after it. A 1 x 1 x 4 HEX8 column (1 mm cubes) is held
at its base and laterally on every node, so each element deforms in uniaxial strain with a
uniform stretch ``lambda_e``.

Below yield the column is compared, at every step, with an independent 1-D central-difference
chain. The GTN route is total Lagrangian with a mid-configuration hypoelastic update, so the
chain carries the same kinematics: the strain increment of a step is
``(lambda_new - lambda_old) / lambda_mid``, the Cauchy stress grows by ``(lambda + 2 mu)`` times
it, and in uniaxial strain the first Piola stress equals that Cauchy stress, so each element
pushes ``sigma_zz h^2 / 4`` on each of its face nodes. Lumped node mass is ``rho h^3 / 8`` per
element touching the node; the chain starts from the consistent acceleration
``a_0 = f_ext / m`` of the stress-free column, as the strategy does.

Past yield the GTN return has no closed form. The traction-driven column is checked against two
statements that hold whatever the return gives: the top nodes satisfy ``m a = F - sigma_zz h^2
/ 4`` with the stress the law returned, and the same column driven by a prescribed top-face
displacement equal to the traction run's top trajectory reproduces every field of the traction
run (its interior sees the same boundary motion).
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

H = 1.0e-3  # element edge [m]
NZ = 4
AREA = H * H  # [m^2]
RHO = 7850.0  # [kg/m^3]
E_YOUNG = 200.0e9  # [Pa]
NU = 0.3
LAME = E_YOUNG * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
MU = E_YOUNG / (2.0 * (1.0 + NU))
DT = 1.0e-8  # [s], below the HEX8 P-wave limit ~1.4e-7 s
SIGMA0 = 50.0e6  # initial flow stress [Pa]

_CARD = {
    "id": 0,
    "regions": [0],
    "type": "VoceHardening",
    "Elastic": {"E": E_YOUNG, "nu": NU, "rho": RHO},
    "Thermal": {"thermal_expansion": 0.0, "specific_heat": 460.0, "QT_factor": 0.0},
    "Plastic": {
        "sigma0": SIGMA0,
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
        "nucleation_strain": 0.3,
        "gaussian_width": 0.1,
        "initial_void_fraction": 0.001,
    },
}
_HELD = [
    {"field": "displacement", "region": "z0", "components": ["x", "y", "z"], "value": 0.0},
    {"field": "displacement", "region": "every", "components": ["x", "y"], "value": 0.0},
]


def _write_column(path):
    nodes = [(i, j, k) for k in range(NZ + 1) for j in range(2) for i in range(2)]
    idx = {n: m + 1 for m, n in enumerate(nodes)}
    lines = ["*NODE"] + [f"{idx[n]}, {n[0]}.0, {n[1]}.0, {n[2]}.0" for n in nodes]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(NZ):
        conn = [(0, 0, e), (1, 0, e), (1, 1, e), (0, 1, e)]
        conn += [(0, 0, e + 1), (1, 0, e + 1), (1, 1, e + 1), (0, 1, e + 1)]
        lines.append(f"{e + 1}, " + ", ".join(str(idx[c]) for c in conn))
    lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(NZ))]
    for name, ids in {
        "z0": [idx[n] for n in nodes if n[2] == 0],
        "zN": [idx[n] for n in nodes if n[2] == NZ],
        "every": list(idx.values()),
    }.items():
        lines += [f"*NSET, NSET={name}", ", ".join(map(str, sorted(ids)))]
    path.write_text("\n".join(lines) + "\n")
    return path


def _manager(tmp_path, *, loads=(), dirichlet=(), total_steps):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    tmp_path.mkdir(parents=True, exist_ok=True)
    raw = {
        "name": "explicit_gtn_external_loads",
        "mesh": {
            "file": str(_write_column(tmp_path / "column.inp")),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1e-3,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": {"enabled": True, "model": "gtn"},
        },
        "materials": [dict(_CARD)],
        "boundary_conditions": {
            "dirichlet": [*_HELD, *dirichlet],
            "loads": list(loads),
        },
        "solver": {
            # The end time lies beyond the compared steps, so no step is clipped to land on it.
            "time": {"total": DT * (total_steps + 10), "dt": DT, "cfl_factor": 0.8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000, "fields": []},
        "optimization": {"ti_type": "f64", "enable_permutation": False},
    }
    manager = UnifiedSimManager(config=SimConfig(**raw))
    assert type(manager.strategy).__name__ == "ExplicitDynamicGTNStrategy"
    return manager


def _run(manager, nsteps):
    """Step the strategy and return per-step copies of the nodal and Gauss-point fields."""
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    level = np.rint(sim.position.to_numpy()[:, 2] / H).astype(int)
    states = []
    for step in range(1, nsteps + 1):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        states.append(
            {
                name: getattr(sim, name).to_numpy().copy()
                for name in ("Displacement", "Velocity", "Acceleration", "Stress", "PEEQ", "VolFrc")
            }
            | {"time": result.time}
        )
    return states, level


def _reference_chain(nsteps, f_ext):
    """1-D central-difference chain of the column (one quarter: one node per level)."""
    nnode = NZ + 1
    mass = np.full(nnode, 2.0 * RHO * H**3 / 8.0)
    mass[[0, -1]] = RHO * H**3 / 8.0
    u = np.zeros(nnode)
    v = np.zeros(nnode)
    a = f_ext / mass
    a[0] = 0.0
    sigma = np.zeros(NZ)
    history = []
    for _ in range(nsteps):
        u_new = u + DT * v + 0.5 * DT**2 * a
        u_new[0] = 0.0
        stretch_old = 1.0 + np.diff(u) / H
        stretch_new = 1.0 + np.diff(u_new) / H
        stretch_mid = 0.5 * (stretch_old + stretch_new)
        sigma = sigma + (LAME + 2.0 * MU) * (stretch_new - stretch_old) / stretch_mid
        f_int = np.zeros(nnode)
        f_int[1:] += sigma * AREA / 4.0
        f_int[:-1] -= sigma * AREA / 4.0
        a_new = (f_ext - f_int) / mass
        a_new[0] = 0.0
        v = v + DT * 0.5 * (a + a_new)
        v[0] = 0.0
        u, a = u_new, a_new
        history.append({"u": u.copy(), "v": v.copy(), "sigma": sigma.copy()})
    return history


def _assert_matches_chain(states, level, chain):
    u_scale = max(np.abs(c["u"]).max() for c in chain)
    v_scale = max(np.abs(c["v"]).max() for c in chain)
    s_scale = max(np.abs(c["sigma"]).max() for c in chain)
    assert u_scale > 0.0 and v_scale > 0.0 and s_scale > 0.0
    for n, (got, ref) in enumerate(zip(states, chain, strict=True), start=1):
        u = got["Displacement"]
        assert np.all(got["PEEQ"] == 0.0), f"plastic flow at step {n}"
        np.testing.assert_array_equal(u[:, :2], 0.0)
        np.testing.assert_allclose(u[:, 2], ref["u"][level], rtol=0.0, atol=1e-10 * u_scale)
        np.testing.assert_allclose(
            got["Velocity"][:, 2], ref["v"][level], rtol=0.0, atol=1e-10 * v_scale
        )
        # Voigt index 2 is sigma_zz; every Gauss point of an element carries the same stress.
        np.testing.assert_allclose(
            got["Stress"][:, :, 2],
            np.repeat(ref["sigma"][:, None], got["Stress"].shape[1], axis=1),
            rtol=0.0,
            atol=1e-10 * s_scale,
        )


NSTEPS_ELASTIC = 150
# Peak stresses stay below 3 MPa, far under the 50 MPa flow stress and the GTN pressure term.
TRACTION_ELASTIC = 0.25  # nodal force on each top node [N]
BODY_FORCE_ELASTIC = 0.1  # nodal force on every node [N]


def test_traction_drives_the_elastic_gtn_column_like_the_1d_chain(tmp_path):
    loads = [{"type": "traction", "region": "zN", "value": [0.0, 0.0, TRACTION_ELASTIC]}]
    states, level = _run(
        _manager(tmp_path, loads=loads, total_steps=NSTEPS_ELASTIC), NSTEPS_ELASTIC
    )
    f_ext = np.zeros(NZ + 1)
    f_ext[-1] = TRACTION_ELASTIC
    _assert_matches_chain(states, level, _reference_chain(NSTEPS_ELASTIC, f_ext))


def test_body_force_drives_the_elastic_gtn_column_like_the_1d_chain(tmp_path):
    loads = [{"type": "body_force", "region": "every", "value": [0.0, 0.0, BODY_FORCE_ELASTIC]}]
    states, level = _run(
        _manager(tmp_path, loads=loads, total_steps=NSTEPS_ELASTIC), NSTEPS_ELASTIC
    )
    f_ext = np.full(NZ + 1, BODY_FORCE_ELASTIC)
    _assert_matches_chain(states, level, _reference_chain(NSTEPS_ELASTIC, f_ext))


NSTEPS_PLASTIC = 60
# A nominal 160 MPa step load: sigma_zz needs ~117 MPa to yield in uniaxial strain.
TRACTION_PLASTIC = 40.0  # nodal force on each top node [N]


def test_traction_past_yield_balances_momentum_and_matches_the_prescribed_motion(tmp_path):
    loads = [{"type": "traction", "region": "zN", "value": [0.0, 0.0, TRACTION_PLASTIC]}]
    traction, level = _run(
        _manager(tmp_path / "traction", loads=loads, total_steps=NSTEPS_PLASTIC), NSTEPS_PLASTIC
    )
    top = level == NZ
    top_elem = NZ - 1
    assert traction[-1]["PEEQ"][top_elem].min() > 0.0, "the top element must have yielded"

    # Top-node momentum balance with the stress the GTN return produced.
    m_top = RHO * H**3 / 8.0
    f_scale = TRACTION_PLASTIC
    for n, state in enumerate(traction, start=1):
        sigma_zz = state["Stress"][top_elem, :, 2]
        assert np.ptp(sigma_zz) <= 1e-12 * np.abs(sigma_zz).max()
        residual = m_top * state["Acceleration"][top, 2] - (
            TRACTION_PLASTIC - sigma_zz.mean() * AREA / 4.0
        )
        np.testing.assert_allclose(residual, 0.0, atol=1e-10 * f_scale, err_msg=f"step {n}")

    # The same column with its top face following the traction run's trajectory.
    table = [[0.0, 0.0]] + [
        [state["time"], float(state["Displacement"][top, 2][0])] for state in traction
    ]
    prescribed_top = [
        {
            "field": "displacement",
            "region": "zN",
            "components": ["z"],
            "value": {"type": "tabular", "table": table},
        }
    ]
    driven, level_d = _run(
        _manager(tmp_path / "driven", dirichlet=prescribed_top, total_steps=NSTEPS_PLASTIC),
        NSTEPS_PLASTIC,
    )
    np.testing.assert_array_equal(level_d, level)
    for name in ("Displacement", "Stress", "PEEQ", "VolFrc"):
        scale = max(np.abs(s[name]).max() for s in traction)
        for n, (got, ref) in enumerate(zip(driven, traction, strict=True), start=1):
            assert got["time"] == ref["time"]
            np.testing.assert_allclose(
                got[name], ref[name], rtol=0.0, atol=1e-10 * scale, err_msg=f"{name} step {n}"
            )
