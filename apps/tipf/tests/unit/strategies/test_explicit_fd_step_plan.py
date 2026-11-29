"""Explicit/implicit FD strategies drive any model through its ``explicit_fd_step_plan``.

Species-free models run without KKS-only kernels or phantom concentration fields (issue #666).
see lesson L061
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import taichi as ti

from tipf.grid import grid_2D
from tipf.Models.binary_ac import BinaryAllenCahn
from tipf.Models.contracts import ExplicitFDStepPlan
from tipf.Sim_managers.strategies import ExplicitFDStrategy, ImplicitFDStrategy


def _base_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "dimensions": 2,
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (31.0, 3.0),
        "stencil": 3,
        "number_of_cells_in_the_interface": 8,
        "interface_energy_01": 1.0,
        "mobility_01": 1.0,
        "Boundary_conditions": "neumann",
    }
    data.update(overrides)
    return data


def _build(tmp_path: Path, name: str, plan: Any) -> BinaryAllenCahn:
    config = _base_dict()
    grid = grid_2D(config)
    return BinaryAllenCahn(
        config,
        grid,
        str(tmp_path / name),
        dtype=ti.f64,
        boundary_plan=plan(grid),
    )


class _CaptureViz:
    """Minimal output manager that records fields offered to ``dump``."""

    def __init__(self) -> None:
        self.dumps: list[dict[str, object]] = []

    def should_dump(self, step: int, t: float) -> bool:
        return True

    def dump(self, *, step: int, t: float, fields: dict[str, object]) -> None:
        self.dumps.append(fields)


class _PlanlessModel:
    """Structurally step-shaped model lacking ``explicit_fd_step_plan``."""

    def __init__(self) -> None:
        self.n_phases = 1
        self.n_species = 0
        self.phis = ti.Vector.field(1, ti.f64, shape=(4, 4))
        self.phis_rates = ti.Vector.field(1, ti.f64, shape=(4, 4))
        self.dt = ti.field(ti.f64, shape=())


@ti.data_oriented
class _ThermalRelaxModel:
    """Species-free model with a real temperature field."""

    def __init__(self, dims: tuple[int, int]) -> None:
        self.n_phases = 1
        self.n_species = 0
        self.dtype = ti.f64
        self.phis = ti.Vector.field(1, ti.f64, shape=dims)
        self.phis_rates = ti.Vector.field(1, ti.f64, shape=dims)
        self.T = ti.field(ti.f64, shape=dims)
        self.dt = ti.field(ti.f64, shape=())
        self.dt[None] = 1.0e-3
        self.phis.fill(1.0)
        self.T.fill(300.0)

    @ti.kernel
    def compute_phi_rate(self):
        for I in ti.grouped(self.phis):
            self.phis_rates[I][0] = -self.phis[I][0]

    @ti.kernel
    def advance_phi(self):
        for I in ti.grouped(self.phis):
            # Plain store, not `self.phis[I][0] +=`: see lesson L502.
            self.phis[I][0] = self.phis[I][0] + self.dt[None] * self.phis_rates[I][0]

    @ti.kernel
    def cool(self):
        for I in ti.grouped(self.T):
            self.T[I] -= 1.0

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        return ExplicitFDStepPlan(
            pre_advance=(self.compute_phi_rate,),
            advance=self.advance_phi,
            post_advance=(self.cool,),
        )


def test_species_free_model_uses_real_stages_and_dumps_only_phis(
    tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan: Any
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    model = _build(tmp_path, "model_agnostic_step", uniform_boundary_plan)
    plan = model.explicit_fd_step_plan()

    assert model.n_species == 0
    assert not hasattr(model, "c")
    assert not hasattr(model, "T")
    assert len(plan.pre_advance) == 1
    assert not plan.post_advance

    viz = _CaptureViz()
    result = ExplicitFDStrategy(model, output_managers=(viz,)).step(0)

    assert result.dt > 0.0
    assert len(viz.dumps) == 1
    assert set(viz.dumps[0]) == {"phis"}


def test_none_viz_slot_is_skipped(
    tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan: Any
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    model = _build(tmp_path, "none_viz_slot", uniform_boundary_plan)
    result = ExplicitFDStrategy(model, output_managers=(None, None)).step(0)
    assert result.dt > 0.0


def test_species_free_thermal_model_still_dumps_temperature(
    taichi_initialized: Any,
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    model = _ThermalRelaxModel((8, 8))
    viz = _CaptureViz()
    ExplicitFDStrategy(model, output_managers=(viz,)).step(0)

    assert len(viz.dumps) == 1
    assert set(viz.dumps[0]) == {"phis", "T"}
    assert np.allclose(viz.dumps[0]["T"], 299.0)


@pytest.mark.parametrize("strategy_cls", [ExplicitFDStrategy, ImplicitFDStrategy])
def test_planless_model_rejected_at_construction(
    strategy_cls: type, taichi_initialized: Any
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    with pytest.raises(TypeError, match=r"explicit_fd_step_plan"):
        strategy_cls(_PlanlessModel())


def test_implicit_strategy_drives_species_free_binary_ac(
    tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan: Any
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    model = _build(tmp_path, "implicit_binary_ac", uniform_boundary_plan)
    phi_before = model.phis.to_numpy()

    viz = _CaptureViz()
    strategy = ImplicitFDStrategy(
        model,
        newton_max_iter=20,
        krylov="gmres",
        newton_tol=1e-10,
        output_managers=(viz,),
    )
    result = strategy.step(0)

    assert result.linear_converged
    phi_after = model.phis.to_numpy()
    assert np.all(np.isfinite(phi_after))
    assert not np.allclose(phi_after, phi_before)
    assert len(viz.dumps) == 1
    assert set(viz.dumps[0]) == {"phis"}
