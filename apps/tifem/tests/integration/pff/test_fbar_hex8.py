"""F-bar for the fully integrated HEX8 on the explicit TL phase-field route (``mesh.volumetric``).

``F_bar = (J_bar / J)^(1/3) F`` with ``J_bar`` the centroid or volume-average element
dilatation, fed to the corotational return as ``D_bar = dev D + tr(D_bar)/3 I``, with the
variationally consistent internal force (docs/apps/tifem/workflows/fbar-hex8.md). Checks:
the patch test (homogeneous F: F-bar == standard), the force against an independent numpy
evaluation with a finite-difference ``d ln J_bar / du``, a uniform per-element pressure, the
plane-strain thick cylinder (near-incompressible elastic Lame and J2 limit pressure: standard
locks, F-bar does not), the energy of a free elastic vibration, and an impact bar whose per-GP
pressure checkerboard F-bar removes. Phase field is on but never initiates (ft huge).
"""

from __future__ import annotations

import gc
import os
from typing import Any

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import InMemoryHex8Mesh, hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_RHO = 7850.0
_DT = 1.0e-9
_MODES = ("standard", "centroid", "volume_average")
_GP = 1.0 / np.sqrt(3.0)
_SIGNS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float64,
)
_GPS = np.array([[a, b, c] for a in (-_GP, _GP) for b in (-_GP, _GP) for c in (-_GP, _GP)])


def _material(E: float, nu: float, A: float, eos: bool = False) -> dict[str, Any]:
    mat: dict[str, Any] = {
        "id": 0,
        "regions": [0],
        "type": "JohnsonCook",
        "Physical": {"rho": _RHO, "cp": 450.0, "taylor_quinney": 0.0},
        "Elastic": {"E": E, "nu": nu},
        # Perfectly plastic and rate-independent (B = C = 0, no thermal softening).
        "Plastic": {
            "A": A,
            "B": 0.0,
            "n": 1.0,
            "C": 0.0,
            "m": 1.0,
            "edot0": 1.0,
            "T_ref": 293.0,
            "T_melt": 1.0e12,
        },
        "PF_model": {
            "pf_type": "spall",
            "params": {"model": "zhang_spall_pfczm", "Gf": 1.0e3, "ft": 1.0e13, "b": 1.0e-4},
        },
    }
    if eos:
        mat["EOS"] = {"C0": 4570.0, "S1": 1.48, "gamma0": 1.75, "a": 0.0}
    return mat


def _config(mode: str, material: dict[str, Any], **solver: Any) -> dict[str, Any]:
    mesh: dict[str, Any] = {"file": "unused.inp", "element_type": "hex8", "integration": "full"}
    if mode != "standard":
        mesh.update({"volumetric": "fbar", "fbar_jbar": mode})
    time = {"total": 1.0e-6, "dt": _DT, "integrator": {"type": "central_difference"}}
    time.update(solver)
    return {
        "name": "fbar_hex8",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": mesh,
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "explicit",
                "pf_viscosity": 1.0e-8,
            },
        },
        "materials": [material],
        "boundary_conditions": {"dirichlet": []},
        "solver": {"time": time, "mechanical": {"type": "explicit_central_diff"}},
        "output": {"directory": "unused", "mode": "step_count", "frequency": 10**9},
        "optimization": {"ti_type": "f64"},
    }


def _manager(raw: dict[str, Any], mesh: InMemoryHex8Mesh, tmp_path) -> Any:
    """Fresh Taichi program + ``UnifiedSimManager`` on an in-memory mesh."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # Free the previous program's cyclic garbage before the reset (see lesson L507).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw["output"]["directory"] = str(tmp_path / "out")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MeshFactory, "create", staticmethod(lambda _c: mesh))
        manager = UnifiedSimManager(config=SimConfig(**raw))
    manager.dt = _DT
    return manager


def _distorted_box(shape=(2, 2, 2), lengths=(1.0e-3, 1.0e-3, 1.0e-3), seed=3, amp=0.18):
    """Structured box with interior nodes shuffled by ``amp`` of the element size."""
    mesh = hex8_box(shape, lengths, {})
    h = np.asarray(lengths) / np.asarray(shape)
    xyz = mesh.XYZnp
    interior = np.all((xyz > 1e-12) & (xyz < np.asarray(lengths) - 1e-12), axis=1)
    rng = np.random.default_rng(seed)
    xyz[interior] += amp * h * rng.uniform(-1.0, 1.0, size=(int(interior.sum()), 3))
    return mesh


def _one_pass(sim, integrator, u: np.ndarray) -> dict[str, np.ndarray]:
    """One ``Calc_Inner_Force`` from rest to ``u``; the GP state is reset first."""
    sim.Displacement.from_numpy(u)
    sim.Displacement0.fill(0.0)
    # Stress0 / Strain0 exist only on the small-strain route (allocation_route).
    for name in ("Stress", "Stress0", "Stress_eff", "Stress_eff0", "Strain", "Strain0", "PEEQ"):
        if hasattr(sim, name):
            getattr(sim, name).fill(0.0)
    sim.El_Temp.fill(293.0)
    if hasattr(sim, "E_int_eos"):
        sim.E_int_eos.fill(0.0)
    sim.Phi.fill(0.0)
    sim.Force.fill(0.0)
    integrator.Calc_Inner_Force()
    return {
        "force": sim.Force.to_numpy(),
        "stress": sim.Stress.to_numpy(),
        "strain": sim.Strain.to_numpy(),
        "peeq": sim.PEEQ.to_numpy(),
    }


def _mech_integrator(manager):
    return manager.strategy.components.fe_operators["mechanical"].integrator


# ---------------------------------------------------------------------------
# numpy twin of the element kinematics
# ---------------------------------------------------------------------------
def _dN_dxi(p: np.ndarray) -> np.ndarray:
    s = _SIGNS
    fx, fy, fz = (1.0 + p[k] * s[:, k] for k in range(3))
    return 0.125 * np.stack([s[:, 0] * fy * fz, s[:, 1] * fx * fz, s[:, 2] * fx * fy], axis=1)


def _gp_kinematics(X: np.ndarray, U: np.ndarray, p: np.ndarray):
    """``(w J0, F, grad_X N)`` at natural point ``p`` (weights are 1 on the 2x2x2 rule)."""
    dN = _dN_dxi(p)
    J_ref = X.T @ dN
    dN_dX = dN @ np.linalg.inv(J_ref)
    return np.linalg.det(J_ref), U.T @ dN_dX + np.eye(3), dN_dX


def _jbar(X: np.ndarray, U: np.ndarray, mode: str) -> float:
    if mode == "centroid":
        return float(np.linalg.det(_gp_kinematics(X, U, np.zeros(3))[1]))
    v = V = 0.0
    for p in _GPS:
        w0, F, _ = _gp_kinematics(X, U, p)
        v += w0 * np.linalg.det(F)
        V += w0
    return v / V


def _numpy_fbar_force(X, U, sigma_gp, mode, h=1.0e-9):
    """``f_a = sum_g w J0 J_bar (s grad_x N_a + p g_bar_a)``, ``g_bar`` by central differences."""
    jbar = _jbar(X, U, mode)
    g_bar = np.zeros_like(U)
    for a in range(8):
        for i in range(3):
            Up, Um = U.copy(), U.copy()
            Up[a, i] += h
            Um[a, i] -= h
            g_bar[a, i] = (np.log(_jbar(X, Up, mode)) - np.log(_jbar(X, Um, mode))) / (2 * h)
    f = np.zeros_like(U)
    p_res = 0.0
    for g, p in enumerate(_GPS):
        w0, F, dN_dX = _gp_kinematics(X, U, p)
        sig = sigma_gp[g]
        pg = np.trace(sig) / 3.0
        dN_dx = dN_dX @ np.linalg.inv(F)
        f += w0 * jbar * dN_dx @ (sig - pg * np.eye(3)).T
        p_res += w0 * jbar * pg
    return f + p_res * g_bar


def _voigt_to_tensor(v: np.ndarray) -> np.ndarray:
    t = np.empty((*v.shape[:-1], 3, 3))
    for k, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
        t[..., i, j] = v[..., k]
        t[..., j, i] = v[..., k]
    return t


def _gp_order(manager) -> np.ndarray:
    """Map the integrator's GP index to ``_GPS`` (natural coordinates of the element's rule)."""
    gps = manager.element.GPs.to_numpy()[:, :3]
    return np.array([int(np.argmin(np.linalg.norm(_GPS - q, axis=1))) for q in gps])


# ---------------------------------------------------------------------------
# One-pass checks on a distorted 2x2x2 block
# ---------------------------------------------------------------------------
_F0 = np.array([[1.004, 0.0015, -0.002], [0.001, 0.997, 0.0025], [-0.0005, 0.002, 1.006]])


@pytest.mark.parametrize("eos", [False, True], ids=["jc", "jc_eos"])
def test_patch_homogeneous_deformation_matches_standard(eos, tmp_path):
    """Uniform F (yielding): every mode gives the standard state; interior nodes are unloaded."""
    mesh = _distorted_box()
    xyz = mesh.XYZnp.copy()
    u = xyz @ (_F0 - np.eye(3)).T
    results = {}
    for mode in _MODES:
        manager = _manager(_config(mode, _material(200.0e9, 0.3, 300.0e6, eos)), mesh, tmp_path)
        results[mode] = _one_pass(manager, _mech_integrator(manager), u)
        del manager
    ref = results["standard"]
    assert np.all(ref["peeq"] > 0.0)
    fmax = np.abs(ref["force"]).max()
    boundary = np.any((xyz < 1e-12) | (xyz > 1e-3 - 1e-12), axis=1)
    for mode in _MODES[1:]:
        out = results[mode]
        np.testing.assert_allclose(out["force"], ref["force"], rtol=0, atol=1e-10 * fmax)
        np.testing.assert_allclose(out["stress"], ref["stress"], rtol=1e-10, atol=1e-6)
        np.testing.assert_allclose(out["strain"], ref["strain"], rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(out["peeq"], ref["peeq"], rtol=1e-10, atol=1e-14)
        assert np.abs(out["force"][~boundary]).max() < 1e-9 * fmax


@pytest.mark.parametrize("mode", _MODES[1:])
def test_fbar_force_state_and_dilatation(mode, tmp_path):
    """Random field: uniform per-element pressure and J_bar, and the force matches numpy."""
    mesh = _distorted_box()
    rng = np.random.default_rng(11)
    u = 2.0e-6 * rng.standard_normal(mesh.XYZnp.shape)
    mat = _material(200.0e9, 0.3, 300.0e6)
    std = _manager(_config("standard", mat), mesh, tmp_path)
    out_std = _one_pass(std, _mech_integrator(std), u)
    del std
    manager = _manager(_config(mode, mat), mesh, tmp_path)
    out = _one_pass(manager, _mech_integrator(manager), u)
    order = _gp_order(manager)
    conn = mesh.El_dict["hexahedron"]["connectivity"]

    p_std = out_std["stress"][..., :3].mean(-1)
    p_bar = out["stress"][..., :3].mean(-1)
    scale = np.abs(p_std).max()
    # Standard checkerboards; F-bar's GP pressures agree to rounding within each element.
    assert np.ptp(p_std, axis=1).max() > 0.05 * scale
    assert np.ptp(p_bar, axis=1).max() < 1e-9 * scale
    # Strain is E(F_bar): det C = J_bar^2 at every GP, J_bar the numpy element dilatation.
    C = 2.0 * _voigt_to_tensor(out["strain"]) + np.eye(3)
    J_gp = np.sqrt(np.linalg.det(C))
    for e, nodes in enumerate(conn):
        np.testing.assert_allclose(J_gp[e], _jbar(mesh.XYZnp[nodes], u[nodes], mode), rtol=1e-12)

    # Assembled force against the independent numpy formula (finite-difference g_bar).
    sigma = _voigt_to_tensor(out["stress"])
    f_np = np.zeros_like(u)
    for e, nodes in enumerate(conn):
        sig_e = np.empty((8, 3, 3))
        sig_e[order] = sigma[e]
        f_np[nodes] += _numpy_fbar_force(mesh.XYZnp[nodes], u[nodes], sig_e, mode)
    np.testing.assert_allclose(out["force"], f_np, rtol=0, atol=1e-6 * np.abs(f_np).max())


# ---------------------------------------------------------------------------
# Locking: plane-strain thick cylinder, quasi-static by Newton on the explicit force
# ---------------------------------------------------------------------------
_A_IN, _B_OUT, _T = 1.0e-3, 2.0e-3, 0.25e-3
_NR, _NT = 4, 8


def _quarter_annulus() -> InMemoryHex8Mesh:
    box = hex8_box((_NR, _NT, 1), (1.0, 1.0, _T), {"inner": "x-", "sym_x0": "y+", "sym_y0": "y-"})
    rt = box.XYZnp
    # Radial grading toward the bore, where the gradients are.
    r = _A_IN + (_B_OUT - _A_IN) * rt[:, 0] ** 1.3
    th = 0.5 * np.pi * rt[:, 1]
    xyz = np.stack([r * np.cos(th), r * np.sin(th), rt[:, 2]], axis=1)
    return InMemoryHex8Mesh(xyz, box.El_dict["hexahedron"]["connectivity"], box.point_sets)


def _cylinder_pressure(manager, mesh, u_a: float) -> float:
    """Bore pressure (current area) for a prescribed bore displacement ``u_a`` (static solve).

    ``f_int(u)`` of one pass from rest is the static internal force; Newton on the free DOFs
    uses a finite-difference Jacobian (the F-bar tangent is not assembled anywhere).
    """
    sim, integ = manager, _mech_integrator(manager)
    xyz = mesh.XYZnp
    n = xyz.shape[0]
    inner = mesh.point_sets["inner"]
    fixed = np.zeros((n, 3), dtype=bool)
    fixed[:, 2] = True  # plane strain
    fixed[inner, :2] = True
    fixed[mesh.point_sets["sym_x0"], 0] = True
    fixed[mesh.point_sets["sym_y0"], 1] = True
    u = np.zeros((n, 3))
    r_in = np.linalg.norm(xyz[inner, :2], axis=1)
    u[inner, :2] = u_a * xyz[inner, :2] / r_in[:, None]
    # Start from the radial Lame-like field so Newton starts close.
    r = np.linalg.norm(xyz[:, :2], axis=1)
    free = ~fixed
    guess = u_a * _A_IN / r
    u[:, :2] = np.where(free[:, :2], (guess / r)[:, None] * xyz[:, :2], u[:, :2])
    idx = np.flatnonzero(free.ravel())

    def residual(uu):
        return _one_pass(sim, integ, uu)["force"].ravel()[idx]

    h = 1.0e-10
    for _ in range(12):
        res = residual(u)
        base = _one_pass(sim, integ, u)["force"]
        scale = np.abs(base).max()
        if np.abs(res).max() < 1e-9 * scale:
            break
        K = np.empty((idx.size, idx.size))
        for k, dof in enumerate(idx):
            up = u.copy().ravel()
            up[dof] += h
            K[:, k] = (residual(up.reshape(n, 3)) - res) / h
        du = np.linalg.solve(K, -res)
        uf = u.ravel()
        uf[idx] += du
        u = uf.reshape(n, 3)
    else:
        raise AssertionError("cylinder Newton did not converge")
    f = _one_pass(sim, integ, u)["force"]
    x_cur = xyz + u
    radial = x_cur[inner, :2] / np.linalg.norm(x_cur[inner, :2], axis=1)[:, None]
    load = float(np.sum(f[inner, :2] * radial))
    return load / (0.5 * np.pi * (_A_IN + u_a) * _T)


def _lame_pressure(u_a: float, E: float, nu: float) -> float:
    """Plane-strain Lame bore pressure for bore displacement ``u_a`` (free outer surface)."""
    a, b = _A_IN, _B_OUT
    return u_a * E * (b * b - a * a) / (a * (1.0 + nu) * ((1.0 - 2.0 * nu) * a * a + b * b))


def test_near_incompressible_elastic_cylinder(tmp_path):
    """nu = 0.4999: standard HEX8 locks (bore pressure far too high), F-bar gives Lame."""
    E, nu, u_a = 200.0e9, 0.4999, 1.0e-7
    mesh = _quarter_annulus()
    p_ref = _lame_pressure(u_a, E, nu)
    p = {}
    for mode in _MODES:
        manager = _manager(_config(mode, _material(E, nu, 1.0e15)), mesh, tmp_path)
        p[mode] = _cylinder_pressure(manager, mesh, u_a)
        del manager
    # Measured on this mesh: standard 13.3 p_ref, F-bar within 1e-4 of Lame.
    assert p["standard"] > 5.0 * p_ref, p
    for mode in _MODES[1:]:
        assert abs(p[mode] / p_ref - 1.0) < 0.01, p


def test_j2_cylinder_limit_pressure(tmp_path):
    """Fully plastic bore: F-bar meets the Mises limit pressure, standard overshoots it."""
    E, nu, sy = 200.0e9, 0.3, 300.0e6
    u_a = 0.05 * _A_IN
    mesh = _quarter_annulus()
    # Incompressible plane-strain limit in the current geometry: (2/sqrt3) sy ln(b'/a').
    b_cur = np.sqrt(_B_OUT**2 + (_A_IN + u_a) ** 2 - _A_IN**2)
    p_lim = 2.0 / np.sqrt(3.0) * sy * np.log(b_cur / (_A_IN + u_a))
    p = {}
    for mode in _MODES:
        manager = _manager(_config(mode, _material(E, nu, sy)), mesh, tmp_path)
        p[mode] = _cylinder_pressure(manager, mesh, u_a)
        del manager
    # Measured: standard +11.6 %, F-bar +0.03 % of p_lim.
    for mode in _MODES[1:]:
        assert abs(p[mode] / p_lim - 1.0) < 0.01, p
        assert p["standard"] > p[mode] * 1.08, p


# ---------------------------------------------------------------------------
# Dynamics through the explicit strategy
# ---------------------------------------------------------------------------
def _run_steps(manager, n_steps: int, on_step=None):
    strategy = manager.strategy
    for k in range(n_steps):
        strategy._step_count = k + 1
        result = strategy._step()
        strategy._time = result.time
        if on_step is not None:
            on_step(strategy)


@pytest.mark.parametrize("mode", _MODES)
def test_free_elastic_vibration_conserves_energy(mode, tmp_path):
    """Free block in a bending/breathing mode: KE + internal work stays at its initial value."""
    lengths = (1.0e-3, 1.0e-3, 3.0e-3)
    mesh = _distorted_box((2, 2, 4), lengths, seed=5, amp=0.1)
    raw = _config(mode, _material(200.0e9, 0.45, 1.0e15), dt="auto", cfl_factor=0.5)
    manager = _manager(raw, mesh, tmp_path)
    strategy = manager.strategy
    strategy.initialize()
    xyz = mesh.XYZnp
    zeta = xyz[:, 2] / lengths[2]
    v = np.zeros_like(xyz)
    v[:, 0] = 2.0 * np.sin(np.pi * zeta)
    v[:, 2] = 2.0 * (xyz[:, 0] / lengths[0] - 0.5)
    v -= v.mean(axis=0)
    manager.Velocity.from_numpy(v)
    manager.Velocity0.from_numpy(v)
    mass = np.asarray(strategy._lumped_mass).reshape(xyz.shape)
    e0 = 0.5 * np.sum(mass * v * v)
    state = {"u": np.zeros_like(xyz), "f": np.zeros_like(xyz), "w": 0.0, "e": []}

    def record(strat):
        u = manager.Displacement.to_numpy()
        f = manager.Force.to_numpy()
        state["w"] += float(np.sum((u - state["u"]) * 0.5 * (f + state["f"])))
        state["u"], state["f"] = u, f
        vel = manager.Velocity.to_numpy()
        state["e"].append(0.5 * np.sum(mass * vel * vel) + state["w"])

    _run_steps(manager, 600, record)
    e = np.asarray(state["e"]) / e0
    w_max = max(abs(state["w"]), 0.0)
    assert w_max > 0.05 * e0  # the mode really strains the block
    assert np.abs(e - 1.0).max() < 0.02
    assert e[-150:].mean() < 1.005


@pytest.mark.parametrize("mode", ["standard", "centroid"])
def test_impact_bar_pressure_checkerboard(mode, tmp_path):
    """fem/12-like bar (JC, -200 m/s onto a wall): F-bar's per-element GP pressure is uniform."""
    lengths = (1.0e-3, 1.0e-3, 8.0e-3)
    mesh = hex8_box((2, 2, 16), lengths, {"impact_face": "z-"})
    raw = _config(mode, _material(210.0e9, 0.3, 792.0e6), dt="auto", cfl_factor=0.6)
    raw["boundary_conditions"] = {
        "initial_velocity": [{"region": "all", "components": ["z"], "value": -200.0}],
        "dirichlet": [
            {"field": "velocity", "region": "impact_face", "components": ["z"], "value": 0.0}
        ],
    }
    manager = _manager(raw, mesh, tmp_path)
    manager.strategy.initialize()
    _run_steps(manager, 150)
    stress = manager.Stress.to_numpy()
    peeq = manager.PEEQ.to_numpy()
    zc = mesh.compute_centroids()[:, 2]
    hot = zc < 1.5e-3  # the plastic impact zone
    assert peeq[hot].max() > 1e-3
    p = stress[..., :3].mean(-1)
    spread = np.ptp(p[hot], axis=1).max() / np.abs(p[hot]).max()
    if mode == "standard":
        assert spread > 0.05
    else:
        assert spread < 1e-8
