"""MCV (Cattaneo) thermal step through the real demo-05 component stack and CG solve.

A uniform field with no source stays static, uniform heating follows the MCV ramp lagged by
g*tau, tau -> 0 recovers Fourier, insulated conduction conserves heat and a Dirichlet surface
is held with zero rate.
"""

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

ti = pytest.importorskip("taichi")

REPO_ROOT = Path(__file__).resolve().parents[5]
DEMO05 = REPO_ROOT / "examples" / "fem" / "demos" / "05_quench_block"
MESH = DEMO05 / "meshes" / "block_eighth.inp"


@pytest.fixture(autouse=True)
def _demo05_mesh(demo_meshes):
    """Every test here reads the demo 05 mesh, which is generated rather than committed."""
    demo_meshes("fem05_block_eighth")


def _base_raw(surface_temp: float | None = None) -> dict:
    raw = yaml.safe_load((DEMO05 / "coarse_config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(MESH)
    raw["physics"]["thermal"]["coupling"] = "sequential"
    raw["physics"]["thermal"]["initial_temperature"] = 300.0
    # Drop the demo's surface-temperature ramp. Default is insulated (no
    # temperature Dirichlet); pass surface_temp to pin a constant T instead.
    others = [
        bc for bc in raw["boundary_conditions"]["dirichlet"] if bc.get("field") != "temperature"
    ]
    if surface_temp is not None:
        others.append(
            {
                "field": "temperature",
                "region": "surface_nodes",
                "value": float(surface_temp),
            }
        )
    raw["boundary_conditions"]["dirichlet"] = others
    return raw


def _build(thermal_type: str, tau: float | None, surface_temp: float | None = None) -> tuple:
    """Build components for a thermal config and return (sub_solver, sim)."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.strategies.sub_solvers.thermal import ThermalSubSolver
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    raw = _base_raw(surface_temp=surface_temp)
    raw["solver"]["thermal"] = {
        "type": thermal_type,
        "linear_solver": "cg",
        "preconditioner": "none" if thermal_type == "implicit_mcv" else "diagonal",
        "rtol": 1e-11,
        "maxiter": 2000,
    }
    if thermal_type == "implicit_mcv":
        raw["solver"]["thermal"].update(mcv_beta=0.25, mcv_gamma=0.5)
        raw["allow_experimental"] = True  # implicit_mcv is experimental
    if tau is not None:
        raw["materials"][0]["Thermal"]["tau_relaxation"] = tau

    cfg = SimConfig(**copy.deepcopy(raw))
    mgr = UnifiedSimManager(config=cfg)
    op = mgr.components.fe_operators["thermal"]
    sim = op.sim
    ts = ThermalSubSolver(op, mgr.components.solvers, cfg, sim)
    return ts, sim


def _reset(sim, T0: np.ndarray, Q: float = 0.0) -> None:
    n = sim.Nnodes
    sim.Temperature.from_numpy(np.asarray(T0, dtype=np.float64).reshape(n))
    # Ṫ/T̈ are only allocated on the hyperbolic (MCV) path; a Fourier sim
    # has neither, so guard before zeroing them.
    for name in ("Temperature_dot", "Temperature_ddot"):
        if hasattr(sim, name):
            getattr(sim, name).from_numpy(np.zeros(n))
    sim.Heat_Source.from_numpy(np.full(sim.Heat_Source.to_numpy().shape, Q))


def _node_xyz(sim) -> np.ndarray:
    for attr in ("XYZnp", "X0", "position"):
        obj = getattr(sim, attr, None)
        if obj is None:
            continue
        arr = obj.to_numpy() if hasattr(obj, "to_numpy") else np.asarray(obj)
        if arr.ndim == 2 and arr.shape[1] == 3:
            return arr
    raise RuntimeError("could not locate nodal coordinates on sim")


# ---------------------------------------------------------------------------
# Module-scoped MCV build (manager construction is the expensive part).
# ---------------------------------------------------------------------------
TAU = 1.0e-7  # relaxation time; tests resolve it with dt = TAU/10


@pytest.fixture(scope="module")
def mcv():
    if not MESH.exists():
        pytest.skip(f"demo-05 mesh missing: {MESH}")
    return _build("implicit_mcv", tau=TAU)


class TestMCVPipeline:
    def test_zero_source_uniform_is_static(self, mcv):
        ts, sim = mcv
        _reset(sim, np.full(sim.Nnodes, 300.0), Q=0.0)
        for i in range(10):
            ts.step(i * 1e-7, 1e-7)
        T = sim.Temperature.to_numpy()
        assert np.all(np.isfinite(T))
        np.testing.assert_allclose(T, 300.0, atol=1e-6)

    def test_uniform_heating_matches_mcv_lag(self, mcv):
        """Uniform body source: T follows the MCV ramp *lagged by g·τ*."""
        ts, sim = mcv
        g = 1.0e8 / float(sim.Constit_Thermal.heat_capacity[0])  # Q/ρc_p
        _reset(sim, np.full(sim.Nnodes, 300.0), Q=1.0e8)
        dt, nsteps = TAU / 10.0, 100  # resolve τ; t_end = 10·τ
        for i in range(nsteps):
            ts.step(i * dt, dt)
        T = sim.Temperature.to_numpy()
        t = nsteps * dt
        mcv_dT = g * (t - TAU * (1.0 - np.exp(-t / TAU)))
        fourier_dT = g * t
        assert np.all(np.isfinite(T))
        # Preconditioned solve keeps the field spatially uniform.
        assert T.std() < 1e-6 * mcv_dT
        # Matches the lagged MCV ramp (not the Fourier ramp).
        np.testing.assert_allclose(T.mean() - 300.0, mcv_dT, rtol=1e-2)
        # And it genuinely lags Fourier (finite signal speed).
        assert (T.mean() - 300.0) < fourier_dT * (1.0 - 1e-3)

    def test_tau_zero_matches_fourier(self, mcv):
        """τ→0 MCV reproduces the Fourier ramp under uniform heating.

        Compares the temperature *rise* (about 3e-5 K here), not the absolute temperature: a
        relative tolerance on T ≈ 300 K cannot see a thermal step that does nothing. Under a
        uniform source on an insulated body K T = 0, so backward-Euler Fourier gives
        ΔT = g t exactly (g = Q / ρc_p). With τ ≪ dt the MCV rate jumps to g within the first
        step, but the average-acceleration (trapezoidal) update starts from the initial rate
        Ṫ = 0, so the first step gains g dt / 2 and every later step g dt: ΔT = g (t - dt/2).
        See lesson L20261107-41mz.
        """
        ts_mcv, sim_mcv = _build("implicit_mcv", tau=1.0e-15)
        ts_f, sim_f = _build("implicit", tau=None)
        Q = 1.0e8
        dt, nsteps = 1e-8, 100
        for sim, ts in ((sim_mcv, ts_mcv), (sim_f, ts_f)):
            _reset(sim, np.full(sim.Nnodes, 300.0), Q=Q)
            for i in range(nsteps):
                ts.step(i * dt, dt)
        g = Q / float(sim_f.Constit_Thermal.heat_capacity[0])  # [K/s]
        analytic_dT = g * nsteps * dt
        dTm = sim_mcv.Temperature.to_numpy() - 300.0
        dTf = sim_f.Temperature.to_numpy() - 300.0
        # Fourier: the analytic rise at every node (a no-op step leaves dTf = 0).
        np.testing.assert_allclose(dTf, analytic_dT, rtol=1e-6)
        # τ→0 removes the wave term (τ/t = 1e-9): the Fourier rise less the trapezoidal start.
        np.testing.assert_allclose(dTm, analytic_dT - 0.5 * g * dt, rtol=1e-6)

    def test_enthalpy_conserved_under_insulated_conduction(self, mcv):
        """Zero source + insulated: total heat ∑ C_lumped·T is conserved."""
        ts, sim = _build("implicit_mcv", tau=1.0e-13)
        xyz = _node_xyz(sim)
        # Smooth spatial temperature variation to drive real conduction.
        L = xyz[:, 0].max() - xyz[:, 0].min() + 1e-30
        T0 = 300.0 + 50.0 * np.sin(np.pi * (xyz[:, 0] - xyz[:, 0].min()) / L)
        _reset(sim, T0, Q=0.0)
        # Assemble capacity once to read the lumped weights.
        sim_op_integ = ts._operator.integrator
        sim_op_integ.assemble_capacity_matrix()
        C = sim.Lumped_Capacity.to_numpy()
        H0 = float(C @ sim.Temperature.to_numpy())
        for i in range(40):
            ts.step(i * 1e-7, 1e-7)
        T = sim.Temperature.to_numpy()
        assert np.all(np.isfinite(T))
        H1 = float(C @ T)
        np.testing.assert_allclose(H1, H0, rtol=1e-6)
        # And conduction must have reduced the spatial spread (diffusion).
        assert T.std() < T0.std()

    def test_dirichlet_surface_held_with_zero_rate(self):
        """Constant-T Dirichlet on the surface is held with zero Ṫ there."""
        ts, sim = _build("implicit_mcv", tau=1.0e-9, surface_temp=400.0)
        n = sim.Nnodes
        sim.Temperature.from_numpy(np.full(n, 300.0))
        sim.Temperature_dot.from_numpy(np.full(n, 50.0))  # spurious rate to clear
        sim.Temperature_ddot.from_numpy(np.zeros(n))
        sim.Heat_Source.from_numpy(np.zeros(sim.Heat_Source.to_numpy().shape))
        for i in range(20):
            ts.step(i * 1e-7, 1e-7)
        T = sim.Temperature.to_numpy()
        Td = sim.Temperature_dot.to_numpy()
        assert np.all(np.isfinite(T))
        surf = np.abs(T - 400.0) < 1e-6  # nodes pinned by the Dirichlet BC
        assert surf.any(), "no surface node held at the prescribed temperature"
        np.testing.assert_allclose(T[surf], 400.0, atol=1e-6)
        # The fix: constrained-node rate is zeroed (injected 50 cleared).
        np.testing.assert_allclose(Td[surf], 0.0, atol=1e-6)
        # Interior stays bounded near the IC (no source; τ≪dt relaxes the
        # injected rate in ~1 step; conduction is negligible on this scale).
        assert abs(T[~surf].mean() - 300.0) < 1.0
