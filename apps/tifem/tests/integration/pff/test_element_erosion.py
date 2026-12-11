"""Phase-field element erosion on the explicit TL VPF route (``damage.erosion``).

The criterion: each field choice (spall, shear, either, combined), ``all_gp`` against
``element_mean``, the ``min_jacobian`` distortion trigger, and the permanent latch, on four
disconnected cubes with prescribed nodal damage. The bar: a free 1 x 1 x 6 column breathing
in its first axial mode; its end element and one interior element are driven to phi = 1 and
erode. The run then stays finite, the eroded elements carry no stress or force, their mass
leaves the nodes (the end element's outer face is orphaned and frozen), and the energy balance
``KE + E_kin_eroded + W_F - W_R - C = KE_0`` closes to round-off; on a column braked onto a
rigid wall it closes once the wall's impact loss ``E_wall`` is booked. Every volumetric mode of the route runs it:
fully integrated HEX8, F-bar, one-point HEX8 with hourglass control, and HEX20.
"""

from __future__ import annotations

import gc
import itertools
import os
from typing import Any

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import InMemoryHex8Mesh, hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_RHO = 7850.0
_E, _NU = 210.0e9, 0.3
_H = 0.5e-3  # [m] element edge
_NZ = 6
_L = _NZ * _H
_V0 = 20.0  # [m/s] amplitude of the breathing velocity


def _material() -> dict[str, Any]:
    """JC steel that stays elastic (huge A) with a coupled phase field that never initiates."""
    return {
        "id": 0,
        "regions": [0],
        "type": "JohnsonCook",
        "Physical": {"rho": _RHO, "cp": 450.0, "taylor_quinney": 0.9},
        "Elastic": {"E": _E, "nu": _NU},
        "Plastic": {
            "A": 1.0e13,
            "B": 0.0,
            "n": 1.0,
            "C": 0.0,
            "m": 1.0,
            "edot0": 1.0,
            "T_ref": 293.0,
            "T_melt": 1.0e12,
        },
        "PF_model": {
            "pf_type": "coupled",
            "params": {
                "asb": {
                    "model": "canonical",
                    "Gc": 1.0e9,
                    "ell": 5.0e-4,
                    "xi": 1.0,
                    "a1": 1.0,
                    "a2": 0.0,
                },
                "spall": {
                    "model": "zhang_spall_pfczm",
                    "Gf": 1.0e9,
                    "ft": 1.0e13,
                    "b": 5.0e-4,
                    "volumetric_tangent": "elastic_bulk",
                    "kappa": 1.0e-8,
                    "eta_d": 1.0e-6,
                },
            },
        },
    }


def _config(mode: str, mesh_file: str, erosion: dict[str, Any] | None) -> dict[str, Any]:
    mesh: dict[str, Any] = {"file": mesh_file, "element_type": "hex8", "integration": "full"}
    if mode == "fbar":
        mesh.update({"volumetric": "fbar", "fbar_jbar": "centroid"})
    elif mode == "hourglass":
        mesh.update({"integration": "reduced", "hourglass_control": "deviatoric_fluctuation"})
    elif mode == "hex20":
        mesh = {"file": mesh_file, "element_type": "hex20"}
    damage: dict[str, Any] = {
        "enabled": True,
        "model": "phase_field",
        "coupling": "staggered",
        "pf_type": "coupled",
        "solver_approach": "explicit",
        # Slow damage: the PF limit never governs dt and phi barely diffuses.
        "pf_viscosity": 1.0e-3,
        "pf_viscosity_asb": 1.0e-3,
    }
    if erosion is not None:
        damage["erosion"] = erosion
    return {
        "name": "erosion",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": mesh,
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": damage,
        },
        "materials": [_material()],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {"total": 1.0e-3, "dt": "auto", "cfl_factor": 0.5},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": "unused", "mode": "step_count", "frequency": 10**9, "fields": []},
        "optimization": {"ti_type": "f64"},
    }


def _manager(raw: dict[str, Any], mesh: Any, tmp_path) -> Any:
    """Fresh Taichi program + ``UnifiedSimManager`` (in-memory HEX8 mesh, or ``mesh.file``)."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw["output"]["directory"] = str(tmp_path / "out")
    if mesh is None:
        return UnifiedSimManager(config=SimConfig(**raw))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MeshFactory, "create", staticmethod(lambda _c: mesh))
        return UnifiedSimManager(config=SimConfig(**raw))


# ---------------------------------------------------------------------------
# HEX20 column (serendipity, written as an Abaqus deck)
# ---------------------------------------------------------------------------
_HEX20_REF = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        [0, -1, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1],
        [0, -1, 1], [1, 0, 1], [0, 1, 1], [-1, 0, 1],
        [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
    ],
    dtype=np.int64,
)  # fmt: skip


def _hex20_column(path) -> str:
    """1 x 1 x NZ HEX20 column (C3D20) with element set ``0``; returns the file path."""
    import meshio

    grid: dict[tuple[int, int, int], int] = {}
    xyz = []
    for k, j, i in itertools.product(range(2 * _NZ + 1), range(3), range(3)):
        if sum(v % 2 for v in (i, j, k)) > 1:
            continue
        grid[(i, j, k)] = len(xyz)
        xyz.append([i * _H / 2, j * _H / 2, k * _H / 2])
    conn = []
    for ez in range(_NZ):
        base = np.array([0, 0, 2 * ez])
        conn.append([grid[tuple(base + (r + 1))] for r in _HEX20_REF])
    mesh = meshio.Mesh(
        np.array(xyz),
        [("hexahedron20", np.array(conn, dtype=np.int64))],
        cell_sets={"0": [np.arange(_NZ, dtype=np.int64)]},
    )
    meshio.write(str(path), mesh, file_format="abaqus")
    return str(path)


# ---------------------------------------------------------------------------
# Criterion
# ---------------------------------------------------------------------------
def _cubes(n: int = 4) -> InMemoryHex8Mesh:
    """``n`` disconnected unit cubes of edge ``_H`` along x (independent nodal damage)."""
    unit = hex8_box((1, 1, 1), (_H, _H, _H), {})
    shift = np.array([2.0 * _H, 0.0, 0.0])
    pts = np.concatenate([unit.XYZnp + e * shift for e in range(n)])
    conn = np.stack([unit.El_dict["hexahedron"]["connectivity"][0] + 8 * e for e in range(n)])
    return InMemoryHex8Mesh(pts, conn, {})


def _criterion(sim, **kw) -> np.ndarray:
    """A fresh mechanics on ``sim`` with this criterion; returns the elements it erodes."""
    from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator

    integ = MechanicalVPFIntegrator(sim)
    integ._formulation = "total_lagrangian"
    integ.enable_erosion(coupled=True, **kw)
    integ.erosion_check()
    return np.flatnonzero(integ.erosion_mask())


def test_erosion_criterion(tmp_path):
    """Spall / shear / either / combined, all_gp vs element_mean, min_jacobian, and the latch."""
    mesh = _cubes()
    manager = _manager(_config("standard", "unused.inp", {"enabled": True}), mesh, tmp_path)
    sim = manager.strategy._get_sim()
    z = mesh.XYZnp[:, 2]
    top = z > 0.5 * _H
    d_t = np.zeros(mesh.Nnodes)
    d_s = np.zeros(mesh.Nnodes)
    nodes = mesh.El_dict["hexahedron"]["connectivity"]
    d_t[nodes[0]] = 0.995  # cube 0: spall
    d_t[nodes[1]], d_s[nodes[1]] = 0.9, 0.95  # cube 1: combined 0.995, neither field alone
    d_t[nodes[2]] = np.where(top[nodes[2]], 1.0, 0.97)  # cube 2: GP min 0.976, mean 0.985
    sim.Phi.from_numpy(d_t)
    sim.Phi_shear.from_numpy(d_s)
    u = np.zeros((mesh.Nnodes, 3))
    u[nodes[3], 2] = -0.6 * z[nodes[3]]  # cube 3: uniaxial det F = 0.4
    sim.Displacement.from_numpy(u)

    def run(**kw):
        base = {"phi_threshold": 0.99, "field": "combined", "require": "all_gp"}
        base.update(kw)
        base.setdefault("min_jacobian", None)
        return _criterion(sim, **base).tolist()

    assert run() == [0, 1]
    assert run(field="spall") == [0]
    assert run(field="shear") == []
    assert run(field="shear", phi_threshold=0.94) == [1]
    assert run(field="either") == [0]
    assert run(field="either", phi_threshold=0.94) == [0, 1, 2]
    assert run(field="spall", phi_threshold=0.98) == [0]
    assert run(field="spall", phi_threshold=0.98, require="element_mean") == [0, 2]
    assert run(field="spall", min_jacobian=0.5) == [0, 3]
    assert run(field="spall", min_jacobian=0.3) == [0]

    # The latch is permanent: healing the damage does not revive the element.
    from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator

    integ = MechanicalVPFIntegrator(sim)
    integ._formulation = "total_lagrangian"
    integ.enable_erosion(
        phi_threshold=0.99, field="spall", require="all_gp", min_jacobian=None, coupled=True
    )
    assert integ.erosion_check() == 1
    sim.Phi.fill(0.0)
    assert integ.erosion_check() == 0
    assert np.flatnonzero(integ.erosion_mask()).tolist() == [0]


# ---------------------------------------------------------------------------
# Bar: erosion mid-run, every volumetric mode
# ---------------------------------------------------------------------------
_ERODE = (0, 3)  # the end element (outer face orphaned) and an interior one
_N_PRE, _N_POST = 40, 260


def _bar(mode: str, tmp_path, erosion: dict[str, Any] | None):
    if mode == "hex20":
        manager = _manager(
            _config(mode, _hex20_column(tmp_path / "col20.inp"), erosion), None, tmp_path
        )
    else:
        mesh = hex8_box((1, 1, _NZ), (_H, _H, _L), {})
        manager = _manager(_config(mode, "unused.inp", erosion), mesh, tmp_path)
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    v = np.zeros_like(X)
    v[:, 2] = _V0 * np.cos(np.pi * X[:, 2] / _L)  # first free-free axial mode
    v[:, 0] = 0.2 * _V0 * (X[:, 2] / _L - 0.5)  # plus some bending, so shear is loaded too
    sim.Velocity.from_numpy(v)
    sim.Velocity0.from_numpy(v)
    if erosion is not None:
        strategy._start_erosion()  # re-baseline the ledger on the prescribed velocity
    return manager, strategy, sim


def _steps(strategy, first: int, n: int) -> None:
    for k in range(first, first + n):
        strategy._step_count = k + 1
        result = strategy._step()
        strategy._time = result.time


def _element_nodes(sim) -> np.ndarray:
    return np.asarray(sim.ICON.to_numpy(), dtype=np.int64)


@pytest.mark.parametrize("mode", ["standard", "fbar", "hourglass", "hex20"])
def test_bar_erodes_and_stays_finite_with_a_closed_energy_balance(mode, tmp_path):
    erosion = {"enabled": True, "field": "spall", "phi_threshold": 0.99, "log_interval": 20}
    _mgr, strategy, sim = _bar(mode, tmp_path, erosion)
    driver = strategy._erosion
    assert driver is not None
    mass0 = driver.m_kin.copy()
    _steps(strategy, 0, _N_PRE)
    assert not driver.events

    conn = _element_nodes(sim)
    hit = np.unique(conn[list(_ERODE)].reshape(-1))
    for name in ("Phi", "Phi0"):
        phi = getattr(sim, name).to_numpy()
        phi[hit] = 1.0
        getattr(sim, name).from_numpy(phi)
    _steps(strategy, _N_PRE, _N_POST)

    # Both elements eroded on the first pass after the damage reached them, nothing else.
    assert len(driver.events) == 1
    assert driver.events[0]["n_new"] == 2
    integ = strategy._mech_op.integrator
    assert np.flatnonzero(integ.erosion_mask()).tolist() == list(_ERODE)

    # Finite state; eroded elements carry no stress, effective stress or history.
    for name in ("Displacement", "Velocity", "Acceleration", "Force", "Stress", "Phi", "Phi_shear"):
        assert np.all(np.isfinite(getattr(sim, name).to_numpy())), name
    for name in ("Stress", "Stress0", "Stress_eff", "Stress_eff0"):
        if hasattr(sim, name):  # Stress0: small-strain route only
            assert np.all(getattr(sim, name).to_numpy()[list(_ERODE)] == 0.0), name

    # Mass: the eroded elements' mass left the nodes; the orphaned end face is frozen.
    vol_e = _H**3
    np.testing.assert_allclose(driver.m_kin.sum(), mass0.sum() - 2 * _RHO * vol_e, rtol=1e-10)
    live_nodes = np.unique(conn[[e for e in range(_NZ) if e not in _ERODE]].reshape(-1))
    orphans = np.setdiff1d(np.arange(sim.Mass.shape[0]), live_nodes)
    assert np.flatnonzero(driver.orphans).tolist() == orphans.tolist()
    # HEX8: the end face (4). HEX20: the end face and its 4 vertical mid-edges, plus the 4
    # vertical mid-edge nodes of the interior element, which no other element shares.
    assert orphans.size == (16 if mode == "hex20" else 4)
    assert np.all(driver.m_kin[live_nodes] > 0.0)
    assert np.all(sim.Velocity.to_numpy()[orphans] == 0.0)
    assert np.all(sim.Phi.to_numpy()[orphans] == 1.0)

    # Energy: kinetic energy booked at erosion, internal energy of the eroded elements booked,
    # and the balance closes over the whole run.
    e = driver.energies()
    ke0 = driver.KE0
    assert e["E_kin_eroded"] > 0.01 * ke0
    assert abs(e["W_R"]) < 1e-10 * ke0  # free body: no reactions
    assert abs(e["W_loads"]) < 1e-6 * ke0  # no external loads: sum_e W_e = W_F
    # Exact discrete identity of central difference (see ErosionDriver): round-off only.
    assert abs(e["balance"]) < 1e-10 * ke0, e
    assert max(abs(r["balance_rel"]) for r in driver.rows) < 1e-10
    w_e = integ.erosion_element_work()
    assert e["E_int_eroded"] == pytest.approx(w_e[list(_ERODE)].sum(), rel=1e-12)

    if mode == "hourglass":
        for name in ("_hg_g", "_hg_g0", "_hg_ew", "_hg_ew0"):
            assert np.all(getattr(integ, name).to_numpy()[list(_ERODE)] == 0.0), name
        assert np.abs(integ._hg_g.to_numpy()).max() > 0.0  # live elements keep theirs

    # Output: the eroded flag is written, and the log has its rows.
    fields = strategy._get_output_fields()
    assert fields["eroded"].tolist() == [1 if k in _ERODE else 0 for k in range(_NZ)]
    assert "eroded" in strategy.output_manager._output_fields
    strategy.finalize()
    log = np.genfromtxt(tmp_path / "out" / "erosion_log.csv", delimiter=",", names=True)
    assert log["n_eroded"][-1] == 2 and log["n_new"].sum() == 2


def test_untriggered_erosion_reproduces_the_run_without_it(tmp_path):
    """Erosion off (the default) allocates nothing; enabled but never met, it changes nothing.

    Bitwise identity of the off route against the code before erosion is checked on the fem/12
    window by the regression digest (``test_demo12_erosion_off_digest``).
    """
    states = {}
    for key, erosion in (("off", None), ("on", {"enabled": True, "phi_threshold": 1.0})):
        _mgr, strategy, sim = _bar("fbar", tmp_path / key, erosion)
        _steps(strategy, 0, 60)
        states[key] = {n: getattr(sim, n).to_numpy() for n in ("Displacement", "Stress", "Phi")}
        integ = strategy._mech_op.integrator
        if erosion is None:
            assert integ._erosion is False and integ.eroded is None
            for op in ("phase_field", "phase_field_shear"):
                assert strategy.components.fe_operators[op].integrator._erosion is False
            assert strategy._erosion is None and strategy._frozen_dofs is None
            assert "eroded" not in strategy._get_output_fields()
        else:
            assert not np.any(integ.erosion_mask())
    for name, ref in states["off"].items():
        atol = 1e-13 * float(np.abs(ref).max())
        np.testing.assert_allclose(states["on"][name], ref, rtol=1e-12, atol=atol, err_msg=name)


def test_surface_exposed_by_erosion_meets_the_rigid_wall(tmp_path):
    """fem/12-like column braked onto a wall; its impact element erodes as the wall takes over,
    and the rest of the column, still at -v0, is held by the same wall plane instead of passing
    through it."""
    v0 = 200.0  # [m/s]
    mesh = hex8_box((1, 1, _NZ), (_H, _H, _L), {"impact_face": "z-"})
    raw = _config("standard", "unused.inp", {"enabled": True, "field": "spall"})
    raw["boundary_conditions"] = {
        "initial_velocity": [{"region": "all", "components": ["z"], "value": -v0}],
        "dirichlet": [
            {
                "field": "velocity",
                "region": "impact_face",
                "components": ["z"],
                "value": {
                    "type": "cosine_ramp",
                    "start": -v0,
                    "end": 0.0,
                    "t_start": 0.0,
                    "t_end": 0.2e-6,
                },
                "after_ramp": "contact",
            }
        ],
    }
    manager = _manager(raw, mesh, tmp_path)
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    _steps(strategy, 0, 8)  # the ramp ends at 0.2 us; the wall is active from then on
    (contact,) = strategy._get_contacts()
    assert contact.active and contact.nodes.size == 4
    hit = _element_nodes(sim)[0]
    for name in ("Phi", "Phi0"):
        phi = getattr(sim, name).to_numpy()
        phi[hit] = 1.0
        getattr(sim, name).from_numpy(phi)
    z_ref = np.asarray(sim.position.to_numpy())[:, 2]
    # The wall plane: the impact face moved by the braking ramp before the wall took over.
    plane = float(np.median(z_ref[contact.nodes] + contact.wall))
    assert plane < 0.0
    live = np.unique(_element_nodes(sim)[1:].reshape(-1))
    lowest = np.inf
    touched = False
    for k in range(8, 208):
        _steps(strategy, k, 1)
        z = z_ref + sim.Displacement.to_numpy()[:, 2]
        lowest = min(lowest, float(z[live].min()))
        touched |= bool(np.any(contact.touching[4:]))
    assert strategy._erosion.contact_nodes_added == live.size
    assert touched  # the exposed face reached the wall
    assert lowest > plane - 1e-12  # and never passed through the wall plane
    assert np.all(np.isfinite(sim.Velocity.to_numpy()))

    # Ledger: the wall's kinematic hold removes kinetic energy (perfectly plastic impact of
    # the arriving nodes); booked as E_wall, it closes the balance to round-off, which is all
    # the unconstrained dofs leave (E_kin_other).
    e = strategy._erosion.energies()
    ke0 = strategy._erosion.KE0
    assert e["E_wall"] > 1e-3 * ke0
    assert abs(e["E_kin_other"]) < 1e-10 * ke0
    assert abs(e["balance"]) < 1e-10 * ke0, e
