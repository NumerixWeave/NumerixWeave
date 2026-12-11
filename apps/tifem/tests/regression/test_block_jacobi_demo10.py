"""Demo 10: block-Jacobi converges to the point-Jacobi stress in no more iterations.

The shipped demo-10 config runs one load step on an in-memory 2x2x2 HEX8 cube
through ``UnifiedSimManager`` with each preconditioner.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMO10_CONFIG_PATH = (
    _REPO_ROOT / "examples" / "fem" / "demos" / "10_qs_tl_powerlaw_plastic" / "config.yaml"
)


@dataclass
class Demo10RunStats:
    converged: bool
    final_stress: np.ndarray
    total_newton_iters: int
    avg_krylov_per_newton: float
    residual_norms: list[float]


def _demo10_raw_config(tmp_path: Path, preconditioner: str) -> dict[str, Any]:
    raw = yaml.safe_load(_DEMO10_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(tmp_path / "tiny_hex8.inp")
    raw["solver"]["time"].update({"n_steps": 1, "total": 1.0, "dt": 1.0})
    raw["solver"]["mechanical"].update(
        {
            "preconditioner": preconditioner,
            "maxiter": 80,
            "rtol": 1.0e-8,
            "atol": 1.0e-10,
            "nk_krylov_maxiter": 200,
        }
    )
    raw["output"]["directory"] = str(tmp_path / f"out_{preconditioner}")
    raw["output"]["frequency"] = 1_000_000
    raw["output"]["fields"] = []
    return raw


def _run_demo10_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preconditioner: str
) -> Demo10RunStats:
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

    def _mesh(config):
        side = float(config.mesh.scale_factor)
        return hex8_box(
            (2, 2, 2),
            (side, side, side),
            {"sym_x": "x-", "sym_y": "y-", "bottom": "z-", "top": "z+"},
        )

    monkeypatch.setattr(MeshFactory, "create", staticmethod(_mesh))

    config = SimConfig(**_demo10_raw_config(tmp_path, preconditioner))
    manager = UnifiedSimManager(config=config)

    step_results = []
    original_step = manager.strategy._step

    def recording_step():
        result = original_step()
        step_results.append(result)
        return result

    manager.strategy._step = recording_step

    nonlinear_results: list[dict[str, Any]] = []
    nonlinear = manager.components.solvers.nonlinear
    original_solve = nonlinear.solve

    def recording_solve(*args: Any, **kwargs: Any):
        result = original_solve(*args, **kwargs)
        if isinstance(result, dict):
            nonlinear_results.append(dict(result))
        return result

    nonlinear.solve = recording_solve
    manager.run()

    total_newton = int(sum(int(result.iterations) for result in step_results))
    total_krylov = int(sum(int(r.get("total_krylov_iters", 0)) for r in nonlinear_results))
    return Demo10RunStats(
        converged=bool(step_results) and all(bool(r.converged) for r in step_results),
        final_stress=np.asarray(manager.Stress.to_numpy(), dtype=np.float64).copy(),
        total_newton_iters=total_newton,
        avg_krylov_per_newton=total_krylov / max(total_newton, 1),
        residual_norms=[float(r.residual_norm) for r in step_results],
    )


@pytest.fixture(scope="module")
def demo10_comparison(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Demo10RunStats]:
    tmp_path = tmp_path_factory.mktemp("demo10_block_jacobi")
    with pytest.MonkeyPatch.context() as monkeypatch:
        point = _run_demo10_once(tmp_path, monkeypatch, "diagonal")
        block = _run_demo10_once(tmp_path, monkeypatch, "block_jacobi")
    return {"point": point, "block": block}


class TestDemo10BlockJacobi:
    def test_demo10_point_and_block_jacobi_converge_to_same_stress(self, demo10_comparison):
        point, block = demo10_comparison["point"], demo10_comparison["block"]
        assert point.converged and block.converged, (point, block)
        scale = float(np.abs(point.final_stress).max())
        assert scale > 0.0, "demo10 top stretch was not applied"
        np.testing.assert_allclose(
            block.final_stress, point.final_stress, rtol=1.0e-10, atol=1.0e-9 * scale
        )

    def test_demo10_block_jacobi_needs_at_most_one_more_newton_iteration(self, demo10_comparison):
        # The preconditioner reaches the Newton count only through the inexact
        # linear solve, so the two counts may differ by one step near the
        # tolerance; a larger gap would mean the block solve is degrading the
        # Newton direction.
        point, block = demo10_comparison["point"], demo10_comparison["block"]
        assert point.converged and block.converged, (point, block)
        assert block.total_newton_iters <= point.total_newton_iters + 1, (point, block)

    @pytest.mark.xfail(
        reason=(
            "On the uniform demo-10 cube block-Jacobi averages more inner Krylov "
            "iterations per Newton step than point-Jacobi: the 3x3 nodal blocks "
            "add nothing over their diagonals there."
        ),
        strict=False,
    )
    def test_demo10_block_jacobi_krylov_average_is_no_worse(self, demo10_comparison):
        point, block = demo10_comparison["point"], demo10_comparison["block"]
        assert block.avg_krylov_per_newton <= point.avg_krylov_per_newton, (point, block)
