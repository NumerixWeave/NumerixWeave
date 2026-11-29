"""Injected ``MechanicalDrivingForce`` providers on BinaryAllenCahn, KKSModel and the manager.

A provider adds to the bulk driving force (explicit rate, IMEX rate, front velocity);
the manager rejects an enabled/provider mismatch and a wrong field shape or dtype.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import taichi as ti

from tipf.grid import grid_2D
from tipf.Models.binary_ac import BinaryAllenCahn
from tipf.Models.kks import KKSModel
from tipf.Sim_managers.config.schema import SimConfig
from tipf.Sim_managers.unified_manager import UnifiedSimManager

_FACES_2D = ("x_min", "x_max", "y_min", "y_max")


def _base_dict(**overrides: Any) -> dict:
    d: dict[str, Any] = {
        "dimensions": 2,
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (127.0, 3.0),
        "stencil": 3,
        "number_of_cells_in_the_interface": 8,
        "interface_energy_01": 1.0,
        "mobility_01": 1.0,
        "Boundary_conditions": "neumann",
        "time_step": 1.0e-3,
    }
    d.update(overrides)
    return d


def _integration_config_dict(tmp_path: Path, n: int = 16, n_steps: int = 1) -> dict:
    dx = 1.0e-9
    return {
        "version": "2.0",
        "name": "mechanical_coupling_seam",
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
        "physics": {
            "model": "binary_allen_cahn",
            "mechanical_coupling": {"enabled": True, "provider": "toy_uniform_misfit"},
        },
        "output": {
            "directory": str(tmp_path),
            "frequency": 100,
            "format": "npz",
            "fields": ["phis"],
        },
        "optimization": {"ti_type": "f64"},
    }


@ti.data_oriented
class UniformMechanicalDrivingForce:
    """Toy uniform eigenstrain-misfit provider (one constant field for every pair)."""

    version = "mechanical-driving-force-v1"
    description = "uniform eigenstrain misfit toy provider"

    def __init__(self, value: float, shape: tuple[int, int], dtype: ti.DataType):
        self._field = ti.field(dtype=dtype, shape=shape)
        self._field.fill(value)

    def delta_f(self, phase_a: int, phase_b: int):
        return self._field


@ti.data_oriented
class OffDiagonalOnlyMechanicalDrivingForce:
    """Provider that fails if KKS asks for a diagonal phase pair."""

    version = "mechanical-driving-force-v1"
    description = "off-diagonal-only zero provider"

    def __init__(self, shape: tuple[int, int], dtype: ti.DataType):
        self._field = ti.field(dtype=dtype, shape=shape)
        self._field.fill(0.0)

    def delta_f(self, phase_a: int, phase_b: int):
        if phase_a == phase_b:
            raise AssertionError(f"diagonal mechanical pair requested: {(phase_a, phase_b)}")
        return self._field


def _interface_position(phi_row: np.ndarray, dx: float) -> float:
    idx = int(np.argmax(phi_row >= 0.5))
    if idx == 0:
        return 0.0
    p0, p1 = float(phi_row[idx - 1]), float(phi_row[idx])
    frac = (0.5 - p0) / (p1 - p0)
    return (idx - 1) * dx + frac * dx


class TestMechanicalDrivingForceSeam:
    """Provider injection on the models and the manager's enable/provider guards."""

    def test_zero_provider_matches_no_provider_trajectory(
        self, tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan: Any
    ) -> None:
        cfg = _base_dict(physical_domain=(63.0, 3.0))
        zero_grid = grid_2D(cfg)
        base_grid = grid_2D(cfg)
        zero_provider = UniformMechanicalDrivingForce(0.0, zero_grid.d_size, ti.f64)
        model_baseline = BinaryAllenCahn(
            cfg,
            base_grid,
            str(tmp_path / "baseline"),
            dtype=ti.f64,
            boundary_plan=uniform_boundary_plan(base_grid),
        )
        model_zero_provider = BinaryAllenCahn(
            cfg,
            zero_grid,
            str(tmp_path / "zero_provider"),
            dtype=ti.f64,
            mechanical_driving_force=zero_provider,
            boundary_plan=uniform_boundary_plan(zero_grid),
        )

        for _ in range(8):
            model_baseline.compute_phi_rate()
            ti.sync()
            model_zero_provider.compute_phi_rate()
            ti.sync()
            np.testing.assert_allclose(
                model_baseline.phis_rates.to_numpy(),
                model_zero_provider.phis_rates.to_numpy(),
                rtol=1.0e-12,
                atol=1.0e-14,
            )
            np.testing.assert_allclose(
                model_baseline.energy_density.to_numpy(),
                model_zero_provider.energy_density.to_numpy(),
                rtol=1.0e-12,
                atol=1.0e-14,
            )
            model_baseline.advance_phi()
            ti.sync()
            model_zero_provider.advance_phi()
            ti.sync()
            np.testing.assert_allclose(
                model_baseline.phis.to_numpy(),
                model_zero_provider.phis.to_numpy(),
                rtol=1.0e-12,
                atol=1.0e-14,
            )

    def test_imex_explicit_rate_includes_mechanical_provider(
        self, tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan: Any
    ) -> None:
        """IMEX rate = ``L*(-W*g'(phi) - (df + df_mech)*p'(phi))``."""
        cfg = _base_dict(physical_domain=(15.0, 3.0), Boundary_conditions="periodic")
        grid = grid_2D(cfg)
        delta_f = 0.125
        provider = UniformMechanicalDrivingForce(delta_f, grid.d_size, ti.f64)
        model = BinaryAllenCahn(
            cfg,
            grid,
            str(tmp_path / "imex_provider"),
            dtype=ti.f64,
            mechanical_driving_force=provider,
            boundary_plan=uniform_boundary_plan(grid, "periodic"),
        )

        split = model.imex_split()
        state = split["state"]
        rate = split["rate_callback"](state).to_numpy()

        phi = state.to_numpy()
        g_prime = 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi)
        p_prime = 6.0 * phi * (1.0 - phi)
        expected = model.L * (-model.W * g_prime - (model.delta_f + delta_f) * p_prime)
        np.testing.assert_allclose(rate, expected, rtol=1.0e-12, atol=1.0e-12)

    def test_toy_provider_shifts_interface_velocity_with_analytic_sign(
        self, tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan: Any
    ) -> None:
        """Front velocity matches ``v = 6*L*delta*df_mech`` within 20 %."""
        cfg = _base_dict(physical_domain=(299.0, 3.0))
        grid = grid_2D(cfg)
        probe_grid = grid_2D(cfg)
        probe = BinaryAllenCahn(
            cfg,
            probe_grid,
            str(tmp_path / "probe"),
            dtype=ti.f64,
            boundary_plan=uniform_boundary_plan(probe_grid),
        )
        delta_f = 0.03 * probe.W
        provider = UniformMechanicalDrivingForce(delta_f, grid.d_size, ti.f64)
        model = BinaryAllenCahn(
            cfg,
            grid,
            str(tmp_path / "provider"),
            dtype=ti.f64,
            mechanical_driving_force=provider,
            boundary_plan=uniform_boundary_plan(grid),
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
        assert np.isfinite(final_field).all(), "phis field went non-finite during provider run"

        dt = float(model.dt[None])
        v_measured = (checkpoints[2000] - checkpoints[1000]) / (1000 * dt)
        v_analytic = 6.0 * model.L * model.delta * delta_f

        assert v_analytic > 0.0
        assert 0.8 * v_analytic <= v_measured <= 1.2 * v_analytic, (
            f"v_measured={v_measured!r} not within a factor of 1.2 of "
            f"v_analytic={v_analytic!r} (checkpoints={checkpoints!r}, dt={dt!r})"
        )

    def test_enabled_mechanical_coupling_requires_injected_provider(self, tmp_path: Path) -> None:
        cfg = SimConfig.model_validate(_integration_config_dict(tmp_path))

        with pytest.raises(ValueError, match="mechanical driving-force provider"):
            UnifiedSimManager(cfg)

    def test_disabled_config_rejects_injected_provider(
        self, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        nested = _integration_config_dict(tmp_path)
        nested["physics"]["mechanical_coupling"]["enabled"] = False
        cfg = SimConfig.model_validate(nested)
        provider = UniformMechanicalDrivingForce(0.0, (16, 16), ti.f64)

        with pytest.raises(ValueError, match="enabled=False"):
            UnifiedSimManager(cfg, mechanical_driving_force=provider)

    def test_enabled_provider_shape_must_match_grid(
        self, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        cfg = SimConfig.model_validate(_integration_config_dict(tmp_path, n=16))
        provider = UniformMechanicalDrivingForce(0.0, (15, 16), ti.f64)

        with pytest.raises(ValueError, match=r"returned shape=\(15, 16\), expected \(16, 16\)"):
            UnifiedSimManager(cfg, mechanical_driving_force=provider)

    def test_enabled_provider_dtype_must_match_working_dtype(
        self, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        cfg = SimConfig.model_validate(_integration_config_dict(tmp_path, n=16))
        provider = UniformMechanicalDrivingForce(0.0, (16, 16), ti.f32)

        with pytest.raises(ValueError, match="dtype"):
            UnifiedSimManager(cfg, mechanical_driving_force=provider)

    def test_kks_mechanical_provider_is_off_diagonal_only(
        self,
        tmp_path: Path,
        minimal_config_dict: dict[str, Any],
        taichi_initialized: Any,
        uniform_boundary_plan: Any,
    ) -> None:
        grid = grid_2D(minimal_config_dict)
        provider = OffDiagonalOnlyMechanicalDrivingForce(grid.d_size, ti.f64)
        model = KKSModel(
            minimal_config_dict,
            grid,
            str(tmp_path / "kks_offdiag"),
            dtype=ti.f64,
            mechanical_driving_force=provider,
            boundary_plan=uniform_boundary_plan(grid, fields={"phis": 3, "c": 1}),
        )
        model.compute_phi_rate()
        ti.sync()
