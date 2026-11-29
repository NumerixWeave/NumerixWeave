"""Demo 02 (plate with hole): the first two load steps converge in a few Newton iterations.

The shipped config on the shipped 123k-HEX8 mesh, cut to the first 0.2 s of its ramp
(the ramp's ``t_end`` is absolute, so this is a prefix of the full run). Before the tangent
load predictor, Newton started each step from the old interior with the whole 1 mm
increment in the load-face element layer (von Mises ~1e12 Pa, CG negative curvature,
Armijo steps of 1e-3) and took 95-182 iterations per step, some steps failing.
Measured 2026-11-05 on arm64 CPU: 5 and 5 Newton iterations, ~90 s per step.
"""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMO_DIR = _REPO_ROOT / "examples" / "fem" / "demos" / "02_plate_with_hole"
_MESH = _DEMO_DIR / "meshes" / "plate_hole_quarter.inp"
N_STEPS = 2
MAX_NEWTON_PER_STEP = 8

pytestmark = pytest.mark.slow


def _run_demo02_prefix(tmp_path: Path) -> list:
    """Run the first ``N_STEPS`` steps; return ``(StepResult, PredictorResult)`` per step."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    raw = yaml.safe_load((_DEMO_DIR / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(_MESH)
    dt = raw["solver"]["time"]["total"] / raw["solver"]["time"]["n_steps"]
    raw["solver"]["time"].update({"total": N_STEPS * dt, "n_steps": N_STEPS, "dt": dt})
    raw["output"].update({"directory": str(tmp_path / "out"), "frequency": 1_000_000})

    manager = UnifiedSimManager(config=SimConfig(**raw))
    strategy = manager.strategy
    step = strategy._step
    records = []

    def recording_step():
        result = step()
        records.append((result, strategy._last_predictor))
        return result

    strategy._step = recording_step
    manager.run()
    return records


@pytest.fixture(scope="module")
def demo02_steps(tmp_path_factory: pytest.TempPathFactory, demo_meshes):
    import taichi as ti

    demo_meshes("fem02_plate_hole_quarter")
    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    records = _run_demo02_prefix(tmp_path_factory.mktemp("demo02"))
    yield records
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def test_every_step_converges_in_a_few_newton_iterations(demo02_steps):
    assert len(demo02_steps) == N_STEPS
    iters = [int(r.iterations) for r, _ in demo02_steps]
    assert all(r.converged for r, _ in demo02_steps), iters
    assert max(iters) <= MAX_NEWTON_PER_STEP, iters


def test_the_load_predictor_takes_the_distortion_out_of_the_start(demo02_steps):
    for _, pred in demo02_steps:
        assert pred is not None and pred.applied, pred
        # measured ~5e-4: the plain start carries the increment in one element layer
        assert pred.start_norm < 1e-2 * pred.reference_norm, pred
