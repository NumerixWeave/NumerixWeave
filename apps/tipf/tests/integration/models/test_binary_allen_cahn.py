"""``BinaryAllenCahn`` against its analytic derivations (see ``tipf.Models.binary_ac``).

The tanh profile is an exact stationary point of the functional (f64 and f32, each
in a fresh subprocess); relaxing a step recovers the analytic width and energy; a
tilted front moves at ``6*L*delta*df``; the manager runs are finite and energy
monotone; ``imex_fd`` converges to the same-stencil explicit solution; the
``n_phases=1`` / ``n_species=0`` capabilities are enforced.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

_REPO_ROOT = Path(__file__).resolve().parents[5]
_SRC_PATHS = [
    str(_REPO_ROOT / "apps" / "tipf" / "src"),
    str(_REPO_ROOT / "libs" / "ticonstit" / "src"),
    str(_REPO_ROOT / "libs" / "tisolvers" / "src"),
    str(_REPO_ROOT / "libs" / "tiprpo" / "src"),
]

_FACES_2D = ("x_min", "x_max", "y_min", "y_max")


def _base_dict(**overrides: Any) -> dict:
    """Legacy-shaped dict; ``length_factor=1`` keeps ``grid.dx == space_step``."""
    d: dict[str, Any] = {
        "dimensions": 2,
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (23.0, 3.0),  # -> grid_2D.d_size == (24, 4)
        "stencil": 3,
        "number_of_cells_in_the_interface": 8,
        "interface_energy_01": 1.0,
        "mobility_01": 1.0,
        "Boundary_conditions": "neumann",
        "time_step": 1.0e-3,
    }
    d.update(overrides)
    return d


def _make_equilibrium_script(dtype_name: str, cfg: dict, folder: str) -> str:
    return f"""
import json
import os
import sys

import numpy as np
import taichi as ti
ti.init(default_fp=ti.{dtype_name}, arch=ti.cpu)

for _p in {_SRC_PATHS!r}:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tipf.bcs.runtime import BoundaryPlan
from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid import grid_2D
from tipf.Models.binary_ac import BinaryAllenCahn
from tipf.Models.registry import BoundaryFieldSpec

cfg = {cfg!r}
cfg["physical_domain"] = tuple(cfg["physical_domain"])

os.makedirs({folder!r}, exist_ok=True)
grid = grid_2D(cfg)
plan = BoundaryPlan.compile(
    BCConfig(fields={{"phis": FieldBCConfig.uniform("neumann", 2)}}),
    (BoundaryFieldSpec("phis", 1),),
    grid,
    ti.{dtype_name},
)
m = BinaryAllenCahn(cfg, grid, {folder!r}, dtype=ti.{dtype_name}, boundary_plan=plan)

W = float(m.W)
kappa = float(m.kappa)
delta = float(m.delta)
gamma = float(m.gamma)
delta_check = (kappa / (2.0 * W)) ** 0.5
gamma_check = (2.0 * W * kappa) ** 0.5 / 6.0

xs = [-3.0 * delta, -delta, 0.0, delta, 3.0 * delta]
fd_residuals = []
fe_values = []
g_analytic_values = []
for x in xs:
    y = x / (2.0 * delta)
    phi = 0.5 * (1.0 + np.tanh(y))
    sech2 = 1.0 / np.cosh(y) ** 2
    lap = -(1.0 / (4.0 * delta ** 2)) * np.tanh(y) * sech2
    fd = m.functional_derivative_F_phi([phi], [lap], 0)
    fd_residuals.append(float(fd))
    fe = m.free_energy([phi], [0.0], 0.0)
    fe_values.append(float(fe))
    g_analytic_values.append(float(W * (phi ** 2) * (1.0 - phi) ** 2))

proj_hi = float(np.asarray(m.gibbs_simplex_project([1.5], None)).reshape(-1)[0])
proj_lo = float(np.asarray(m.gibbs_simplex_project([-0.3], None)).reshape(-1)[0])
proj_mid = float(np.asarray(m.gibbs_simplex_project([0.5], None)).reshape(-1)[0])

print("RESULT:" + json.dumps({{
    "W": W, "kappa": kappa, "delta": delta, "gamma": gamma,
    "delta_check": delta_check, "gamma_check": gamma_check,
    "fd_residuals": fd_residuals, "fe_values": fe_values,
    "g_analytic_values": g_analytic_values,
    "proj_hi": proj_hi, "proj_lo": proj_lo, "proj_mid": proj_mid,
}}))
"""


def _run_equilibrium_probe(dtype_name: str, tmp_path: Path) -> dict:
    script = _make_equilibrium_script(dtype_name, _base_dict(), str(tmp_path / "out"))
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"worker failed (dtype={dtype_name}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT:"):
            return json.loads(line[len("RESULT:") :])
    raise AssertionError(f"no RESULT line (dtype={dtype_name}):\n{proc.stdout}")


def _interface_position(phi_row: np.ndarray, dx: float) -> float:
    """Sub-grid interface position (linear interpolation of the phi=0.5 crossing)."""
    idx = int(np.argmax(phi_row >= 0.5))
    if idx == 0:
        return 0.0
    p0, p1 = float(phi_row[idx - 1]), float(phi_row[idx])
    frac = (0.5 - p0) / (p1 - p0)
    return (idx - 1) * dx + frac * dx


def _integration_config_dict(tmp_path: Path, n: int = 64, n_steps: int = 500) -> dict:
    """Schema-v2 n x n ``binary_allen_cahn`` config, homogeneous Neumann."""
    dx = 1.0e-9
    return {
        "version": "2.0",
        "name": "binary_allen_cahn_integration",
        "grid": {
            "dims": 2,
            "physical_domain": [(n - 1) * dx, (n - 1) * dx],
            "space_step": dx,
            "n_cells_interface": 8,
        },
        "bc": {"fields": {"phis": {face: {"kind": "neumann"} for face in _FACES_2D}}},
        "materials": {
            "n_phases": 1,
            "n_species": 0,
            "molar_volume": 1.0,
            "solvent_melting_temp": 1.0,
            "interactions": {"01": {"interface_energy": 1.0, "mobility": 1.0e-12}},
            "phase_species": {},
        },
        "time": {"dt": 1.0e-9, "n_steps": n_steps},
        "physics": {"model": "binary_allen_cahn"},
        "output": {
            "directory": str(tmp_path),
            "frequency": 100,
            "format": "npz",
            "fields": ["phis"],
        },
        "optimization": {"ti_type": "f64"},
    }


def _lap5_periodic(a: np.ndarray, dx: float) -> np.ndarray:
    lap = -4.0 * a
    for ax in range(2):
        lap += np.roll(a, 1, ax) + np.roll(a, -1, ax)
    return lap / dx**2


class TestBinaryAllenCahn:
    """Equilibrium profile, relaxation, front velocity, manager run, validator."""

    @pytest.mark.parametrize(("dtype_name", "rtol"), [("f64", 1e-8), ("f32", 1e-5)])
    def test_equilibrium_interface_matches_analytic_tanh_profile(
        self, tmp_path: Path, dtype_name: str, rtol: float
    ) -> None:
        """On the exact profile and Laplacian the functional derivative vanishes,
        the bulk energy equals ``W*g(phi)``, and the projection box-clips."""
        r = _run_equilibrium_probe(dtype_name, tmp_path)
        W = r["W"]
        if dtype_name == "f64":
            assert r["delta_check"] == pytest.approx(r["delta"], rel=1e-12)
            assert r["gamma_check"] == pytest.approx(r["gamma"], rel=1e-12)
        for fd in r["fd_residuals"]:
            assert abs(fd) <= rtol * W, f"functional derivative residual too large: {fd!r}"
        for fe, g_analytic in zip(r["fe_values"], r["g_analytic_values"], strict=True):
            assert fe == pytest.approx(g_analytic, abs=rtol * W)
        clip_tol = 1e-10 if dtype_name == "f64" else 1e-5
        assert r["proj_hi"] == pytest.approx(1.0, abs=clip_tol)
        assert r["proj_lo"] == pytest.approx(0.0, abs=clip_tol)
        assert r["proj_mid"] == pytest.approx(0.5, abs=clip_tol)

    def test_equilibrium_interface_grid_relaxation_matches_analytic_width_and_energy(
        self, tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan
    ) -> None:
        """A relaxed step gives ``int phi(1-phi) dx = delta`` and ``int e dx = gamma``
        to the grid-limited ~1e-3 (delta resolves ~6 cells)."""
        import taichi as ti

        from tipf.grid import grid_2D
        from tipf.Models.binary_ac import BinaryAllenCahn

        dx = 1.0
        nx, ny = 128, 4
        cfg = _base_dict(
            space_step=dx,
            physical_domain=((nx - 1) * dx, (ny - 1) * dx),  # -> grid_2D.d_size == (128, 4)
            number_of_cells_in_the_interface=12,  # delta = 0.5*12*dx = 6*dx (resolves ~6 cells)
            interface_energy_01=1.0,
            mobility_01=1.0,
            Boundary_conditions="neumann",
            # Large time_step so the model's OWN CFL auto-clamp governs dt
            # (here -> dt_diffusive = dx**2/(8*L*kappa) ~ 3.5e-3), rather
            # than an arbitrarily small user dt that would just slow
            # convergence. This also implicitly exercises that the
            # auto-clamp yields a stable run.
            time_step=1.0,
        )
        grid = grid_2D(cfg)
        model = BinaryAllenCahn(
            cfg,
            grid,
            str(tmp_path / "relax"),
            dtype=ti.f64,
            boundary_plan=uniform_boundary_plan(grid),
        )
        delta = model.delta
        gamma = model.gamma

        # Maximally non-equilibrium initial condition: a STEP (zero
        # interfacial width). Overwrites the constructor's equilibrium
        # tanh seed so the relaxation has genuine work to do.
        phi_init = np.zeros((nx, ny), dtype=np.float64)
        phi_init[nx // 2 :, :] = 1.0
        model.phis.from_numpy(phi_init[..., None])

        # Relax with the REAL explicit-FD kernels until converged. 6000
        # steps is comfortably past convergence at delta=6*dx (empirically
        # the integral width is stable to <1e-4 by ~4000 steps).
        for _ in range(6000):
            model.compute_phi_rate()
            ti.sync()
            model.advance_phi()
            ti.sync()

        # Refresh energy_density at the CONVERGED phi (compute_phi_rate
        # writes energy_density from the current phi; without this final
        # call it would lag one advance behind).
        model.compute_phi_rate()
        ti.sync()

        phi_row = model.phis.to_numpy()[:, ny // 2, 0]
        energy_row = model.energy_density.to_numpy()[:, ny // 2]
        assert np.isfinite(phi_row).all(), "phis went non-finite during relaxation"
        assert np.isfinite(energy_row).all(), "energy_density went non-finite during relaxation"

        # Integral width identity: integral phi*(1-phi) dx == delta.
        delta_measured = float(np.sum(phi_row * (1.0 - phi_row)) * dx)
        # Integral interfacial energy: integral energy_density dx == gamma.
        gamma_measured = float(np.sum(energy_row) * dx)

        assert delta_measured == pytest.approx(delta, rel=1e-3), (
            f"relaxed interface width {delta_measured!r} != analytic delta {delta!r} "
            f"(rel err {abs(delta_measured - delta) / delta:.2e})"
        )
        assert gamma_measured == pytest.approx(gamma, rel=2e-3), (
            f"relaxed interfacial energy {gamma_measured!r} != analytic gamma {gamma!r} "
            f"(rel err {abs(gamma_measured - gamma) / gamma:.2e})"
        )

    def test_traveling_interface_velocity_vs_sharp_interface_limit(
        self, tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan
    ) -> None:
        """With ``df = 0.03*W`` the front speed between steps 1000 and 2000 is within
        20 % of ``6*L*delta*df`` (leading order in ``df/W``)."""
        import taichi as ti

        from tipf.grid import grid_2D
        from tipf.Models.binary_ac import BinaryAllenCahn

        cfg = _base_dict(physical_domain=(299.0, 3.0))  # -> grid_2D.d_size == (300, 4)
        delta_hint = 0.5 * cfg["number_of_cells_in_the_interface"] * cfg["space_step"]
        w_hint = 3.0 * cfg["interface_energy_01"] / delta_hint
        cfg["bulk_driving_force"] = 0.03 * w_hint

        folder = tmp_path / "velocity"
        grid = grid_2D(cfg)
        model = BinaryAllenCahn(
            cfg, grid, str(folder), dtype=ti.f64, boundary_plan=uniform_boundary_plan(grid)
        )

        n_total = 2000
        checkpoints: dict[int, float] = {}
        for step in range(1, n_total + 1):
            model.compute_phi_rate()
            ti.sync()
            model.advance_phi()
            ti.sync()
            if step in (1000, 2000):
                row = model.phis.to_numpy()[:, 0, 0]
                checkpoints[step] = _interface_position(row, model.dx)

        final_field = model.phis.to_numpy()
        assert np.isfinite(final_field).all(), "phis field went non-finite during the front run"

        dt = float(model.dt[None])
        v_measured = (checkpoints[2000] - checkpoints[1000]) / (1000 * dt)
        v_analytic = 6.0 * model.L * model.delta * model.delta_f

        assert v_analytic > 0.0
        assert 0.8 * v_analytic <= v_measured <= 1.2 * v_analytic, (
            f"v_measured={v_measured!r} not within a factor of 1.2 of "
            f"v_analytic={v_analytic!r} (checkpoints={checkpoints!r}, dt={dt!r})"
        )

    def test_full_manager_run_64x64_500_steps_no_nan_energy_monotone(
        self, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        """500 manager steps on 64x64 stay finite with non-increasing energy (1e-3 jitter)."""

        from tipf.Sim_managers.config.schema import SimConfig
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        nested = _integration_config_dict(tmp_path)
        cfg = SimConfig.model_validate(nested)
        assert cfg.physics.model == "binary_allen_cahn"

        manager = UnifiedSimManager(cfg)

        energies = []
        for step in range(cfg.time.n_steps):
            manager._strategy.step(step)
            arr = manager._legacy_model.phis.to_numpy()
            assert np.isfinite(arr).all(), f"non-finite phis at step {step}"
            energies.append(float(manager._legacy_model.energy_density.to_numpy().sum()))

        energies_arr = np.asarray(energies)
        diffs = np.diff(energies_arr)
        tol = 1e-3 * np.abs(energies_arr[:-1]) + 1e-12
        violations = np.nonzero(diffs > tol)[0]
        assert violations.size == 0, (
            f"energy increased beyond tolerance at steps {violations.tolist()}; "
            f"energies around first violation: "
            f"{energies_arr[max(0, violations[0] - 1) : violations[0] + 2].tolist() if violations.size else []}"
        )

    def test_capability_validator_rejects_binary_allen_cahn_violation(self, tmp_path: Path) -> None:
        base = _integration_config_dict(tmp_path, n=8, n_steps=1)

        from tipf.Sim_managers.config.schema import SimConfig

        # Violates the declared n_phases=1 capability.
        bad_phases = copy.deepcopy(base)
        bad_phases["materials"]["n_phases"] = 2
        with pytest.raises(ValidationError) as exc_phases:
            SimConfig.model_validate(bad_phases)
        phases_message = str(exc_phases.value)
        assert "binary_allen_cahn" in phases_message
        assert "n_phases" in phases_message

        # Violates the declared n_species=0 capability.
        bad_species = copy.deepcopy(base)
        bad_species["materials"]["n_species"] = 1
        with pytest.raises(ValidationError) as exc_species:
            SimConfig.model_validate(bad_species)
        species_message = str(exc_species.value)
        assert "binary_allen_cahn" in species_message
        assert "species" in species_message

    def test_imex_split_converges_to_same_stencil_explicit_forward_euler(
        self, taichi_initialized: Any, tmp_path: Path
    ) -> None:
        """Periodic ``imex_fd`` matches 5-point forward Euler of the full rate to 5e-5
        and the residual shrinks with dt (a wrong split would be O(1) off)."""
        from tipf.Sim_managers.config.schema import SimConfig
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        def _imex_vs_fe(dt: float, n_steps: int) -> float:
            nested = _integration_config_dict(tmp_path, n=33, n_steps=n_steps)
            nested["name"] = "binary_ac_imex_split"
            nested["grid"]["n_cells_interface"] = 4
            nested["bc"] = {"fields": {"phis": {face: {"kind": "periodic"} for face in _FACES_2D}}}
            nested["materials"].update({"molar_volume": 1.0e-5, "solvent_melting_temp": 1000.0})
            nested["time"]["dt"] = dt
            nested["solver"] = {"kind": "imex_fd", "imex": {"linear": "minres", "tol": 1.0e-12}}
            nested["output"]["frequency"] = 100000
            mgr = UnifiedSimManager(SimConfig.model_validate(nested))
            model = mgr._legacy_model
            dt_used = float(model.dt[None])
            dx, L, W, kappa, df = model.dx, model.L, model.W, model.kappa, model.delta_f
            phi0 = model._imex_phi.to_numpy().copy()
            for i in range(n_steps):
                mgr._strategy.step(i)
            pe = phi0.copy()
            for _ in range(n_steps):
                g_prime = 2.0 * pe * (1.0 - pe) * (1.0 - 2.0 * pe)
                p_prime = 6.0 * pe * (1.0 - pe)
                rate = L * kappa * _lap5_periodic(pe, dx) + L * (-W * g_prime - df * p_prime)
                pe = pe + dt_used * rate
            scale = max(float(np.max(np.abs(pe))), 1e-30)
            return float(np.max(np.abs(model._imex_phi.to_numpy() - pe)) / scale)

        rel_coarse = _imex_vs_fe(dt=1.0e8, n_steps=20)
        rel_fine = _imex_vs_fe(dt=5.0e7, n_steps=20)
        assert rel_fine <= 5.0e-5, f"imex vs 5pt-FE not tight at small dt: {rel_fine:.3e}"
        assert rel_fine < rel_coarse
