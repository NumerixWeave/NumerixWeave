"""Demo 04b quasi-static GTN round bar (implicit Aravas return map).

The shipped config runs on a 1x1x4 HEX8 throat column: every Newton step
converges and porosity grows monotonically above the seed while staying under
the 0.10 sub-coalescence cap. At 5 % strain it reaches about 2.8e-4.
"""

from __future__ import annotations

import gc
import itertools
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import gtn_throat_column

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[5]
_DEMO04B_CONFIG_PATH = (
    _REPO_ROOT / "examples" / "fem" / "demos" / "04b_gtn_round_bar_quasistatic" / "config.yaml"
)

_VOLFRC_CAP = 0.10  # ~2/3 of ff = 0.25, below fc = 0.15
_INITIAL_SEED = 1.0e-4


def _load_demo04b_raw() -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return yaml.safe_load(_DEMO04B_CONFIG_PATH.read_text(encoding="utf-8"))


def _run_demo04b_tiny() -> dict[str, Any]:
    """Run the demo-04b config on the throat column at 0.25 % strain per step."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

    raw = _load_demo04b_raw()
    raw["mesh"]["file"] = "/tmp/04b_throat.inp"  # monkeypatched; never read
    raw["mesh"]["scale_factor"] = 1.0
    n_steps = 20
    raw["solver"]["time"]["n_steps"] = n_steps
    raw["solver"]["time"]["total"] = n_steps
    raw["output"]["directory"] = "/tmp/04b_gtn_tiny_out"
    raw["output"]["frequency"] = 100000
    # 5 % nominal strain on the 1 mm column over 20 steps.
    for bc in raw["boundary_conditions"]["dirichlet"]:
        if bc["region"] == "loaded_end":
            bc["value"] = {
                "type": "ramp",
                "start": 0.0,
                "end": 5.0e-5,
                "t_start": 0.0,
                "t_end": float(n_steps),
            }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        config = SimConfig(**raw)

    mesh = gtn_throat_column()
    _orig_create = MeshFactory.create
    MeshFactory.create = staticmethod(lambda _config: mesh)

    conv_flags: list[bool] = []
    vf_trace: list[float] = []
    try:
        manager = UnifiedSimManager(config=config)
        strategy = manager.strategy
        _orig_step = strategy._step

        def _recording_step():
            result = _orig_step()
            conv_flags.append(bool(result.converged))
            vf_trace.append(float(strategy._sim.VolFrc.to_numpy().max()))
            return result

        strategy._step = _recording_step
        manager.run()

        sim = strategy._sim
        return {
            "strategy_name": type(strategy).__name__,
            "n_steps": n_steps,
            "conv_flags": conv_flags,
            "all_converged": len(conv_flags) == n_steps and all(conv_flags),
            "vf_trace": vf_trace,
            "vf_peak": float(sim.VolFrc.to_numpy().max()),
            "stress_finite": bool(np.all(np.isfinite(sim.Stress.to_numpy()))),
        }
    finally:
        MeshFactory.create = staticmethod(_orig_create)


@pytest.fixture(scope="module")
def demo04b_run() -> dict[str, Any]:
    return _run_demo04b_tiny()


class TestDemo04bQuasiStaticGTN:
    @pytest.mark.unit
    def test_demo04b_config_selects_implicit_gtn_with_metre_load(self) -> None:
        from tifem.Sim_managers.config.schema import SimConfig

        raw = _load_demo04b_raw()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            config = SimConfig(**raw)

        assert config.physics.mechanics.analysis_type == "quasi_static"
        assert config.physics.damage is not None and config.physics.damage.enabled
        assert config.physics.damage.model == "gtn"
        assert config.solver.mechanical.type == "newton_krylov"
        gtn = config.materials[0].GTN
        assert gtn is not None
        assert gtn.initial_void_fraction > 0.0  # a zero seed never engages the void path
        # Quasi-static runs refuse the rate tangent; the corrector key belongs to it only.
        assert gtn.update_flag == "implicit"
        assert "corrector" not in raw["materials"][0]["GTN"]

        # The loaded_end ramp is in post-scale metres, inside the real-mesh
        # convergent envelope (<= 3e-6 m per step).
        n_steps = int(raw["solver"]["time"]["n_steps"])
        end_val = next(
            float(bc["value"]["end"])
            for bc in raw["boundary_conditions"]["dirichlet"]
            if bc["region"] == "loaded_end"
        )
        assert 0.0 < end_val < 1.0e-3
        assert end_val / n_steps <= 3.0e-6

    def test_demo04b_runs_to_completion(self, demo04b_run) -> None:
        assert demo04b_run["strategy_name"] == "QuasiStaticGTNStrategy"
        assert demo04b_run["stress_finite"]
        assert demo04b_run["all_converged"], demo04b_run["conv_flags"]

    def test_demo04b_porosity_grows_monotonically_under_cap(self, demo04b_run) -> None:
        vf_peak = demo04b_run["vf_peak"]
        vf_trace = demo04b_run["vf_trace"]
        assert _INITIAL_SEED < vf_peak < _VOLFRC_CAP, vf_peak
        assert all(b >= a - 1e-9 for a, b in itertools.pairwise(vf_trace)), vf_trace
