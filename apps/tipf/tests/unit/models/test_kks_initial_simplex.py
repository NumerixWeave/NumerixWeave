"""``KKSModel.initialize`` leaves every phase fraction ``>= 0`` on the demo-02a grid.

CASE_5 closes the simplex with ``phi_2 = 1 - (phi_0 + phi_1)``, which a reassociating
backend (CUDA) evaluates to ``-ulp`` where the tanh profiles saturate; the KKS pair
weights take ``sqrt(phi_a * phi_b)``. The model clamps each phase at 0 after the case
initializer, so the first explicit step is finite.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

_DEMO_02A = (
    Path(__file__).resolve().parents[5]
    / "examples"
    / "pf"
    / "demos"
    / "02a_three_phase_grooving_dihedral_2d"
    / "config.yaml"
)

pytestmark = pytest.mark.taichi


def _demo_02a_manager(tmp_path: Path):
    """The demo-02a manager (251 x 101, CASE_5), cut to one step, writing into tmp_path."""
    from tipf.Sim_managers.config.loader import load_sim_config
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    base = load_sim_config(_DEMO_02A)
    data = base.model_dump(mode="python")
    data["time"] = {**data["time"], "n_steps": 1}
    data["output"] = {**data["output"], "directory": str(tmp_path), "frequency": 100000}
    return UnifiedSimManager(type(base).model_validate(data))


def _assert_nonnegative_init_and_finite_step(manager) -> None:
    model = manager._legacy_model
    phis0 = model.phis.to_numpy()
    assert phis0.shape == (251, 101, 3)
    assert phis0.min() >= 0.0
    assert (phis0[..., 2] == 0.0).any(), "CASE_5 must saturate phase 2 somewhere"
    np.testing.assert_allclose(phis0.sum(axis=-1), 1.0, rtol=0, atol=1e-15)

    manager.run()
    assert np.all(np.isfinite(model.phis.to_numpy()))
    assert np.all(np.isfinite(model.c.to_numpy()))


def test_case_5_demo_grid_init_is_nonnegative_and_one_step_is_finite(
    taichi_initialized: Any, tmp_path: Path
) -> None:
    _assert_nonnegative_init_and_finite_step(_demo_02a_manager(tmp_path))


def test_case_5_closure_residue_is_clamped_at_init(
    taichi_initialized: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CUDA residue reproduced on any backend: phi_2 = -1e-17 where it saturates at 0."""
    import taichi as ti

    from tipf.initialization.cases import InitialConditionRegistry

    case_5 = InitialConditionRegistry.CASE_5

    @ti.func
    def case_5_with_residue(self, phis, c, c_i_eq, I):
        p0, p1, p2, c0 = case_5(self, phis, c, c_i_eq, I)
        if p2 <= 0.0:
            p2 = -1.0e-17
        return p0, p1, p2, c0

    monkeypatch.setattr(InitialConditionRegistry, "CASE_5", case_5_with_residue)
    _assert_nonnegative_init_and_finite_step(_demo_02a_manager(tmp_path))
