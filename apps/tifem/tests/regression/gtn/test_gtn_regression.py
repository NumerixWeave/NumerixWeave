"""Demo 04 explicit GTN round bar: void growth, deletion and nucleation detector.

The shipped demo-04 config runs on a 1x1x4 HEX8 throat column at a fixed dt
until the GP porosity reaches the failure value ff; the staged void trajectory
is compared against a ~1e-2 window (the explicit-dynamics floor).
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

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.unified_manager import UnifiedSimManager

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[5]
_DEMO04_CONFIG_PATH = _REPO_ROOT / "examples" / "fem" / "demos" / "04_gtn_round_bar" / "config.yaml"

# Reference run: fixed dt (deterministic across machines), loaded_end ramp
# 0 -> 0.5 mm over 8e-7 s (~50 % axial strain), drives PEEQ past the
# nucleation strain 0.3 so porosity reaches ff = 0.25.
_DT = 2.0e-9
_STEPS = 400
_RAMP_END_DISP = 0.5e-3
_RAMP_T_END = 8.0e-7
_STAGE_STEPS = (50, 100, 200, 400)

# Per-GP max void fraction at each stage: (expected, absolute window). Re-recorded for
# issue #958: the run now starts at the configured f_0 = 1e-3 instead of 0, so the void
# reaches ff sooner.
_VOID_BASELINE = {
    50: (0.199301, 2.0e-2),
    100: (0.250000, 1.0e-2),
    200: (0.250000, 1.0e-2),
    400: (0.250000, 1.0e-2),
}
_PEEQ_MIN_AT_STEP100 = 0.30  # nucleation strain
_FF = 0.25
_RAMP_WINDOW = 50  # element-deletion force-ramp length (demo-04 default)


def _load_demo04_raw() -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        raw = yaml.safe_load(_DEMO04_CONFIG_PATH.read_text(encoding="utf-8"))

    raw["mesh"]["file"] = "/tmp/gtn_demo04_tiny.inp"  # monkeypatched; never read
    raw["mesh"]["scale_factor"] = 1.0
    # The staged baseline, the one-GP-per-element deletion ramp and the detector counts were
    # recorded on the one-point HEX8; pinned since the HEX8 default became full (issue #533).
    raw["mesh"]["integration"] = "reduced"
    raw["solver"]["time"]["dt"] = _DT
    raw["solver"]["time"]["n_steps"] = _STEPS
    raw["solver"]["time"]["total"] = 1.0  # overridden by n_steps
    for bc in raw["boundary_conditions"]["dirichlet"]:
        if bc["region"] == "loaded_end":
            bc["value"] = {
                "type": "ramp",
                "start": 0.0,
                "end": _RAMP_END_DISP,
                "t_start": 0.0,
                "t_end": _RAMP_T_END,
            }
    raw["output"]["directory"] = "/tmp/gtn_demo04_tiny_out"
    raw["output"]["frequency"] = 100000  # no VTU writes in the hot loop
    return raw


def _run_gtn_demo04_tiny() -> dict[str, Any]:
    import taichi as ti

    from tifem.Sim_managers.factories.mesh_factory import MeshFactory

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

    config = SimConfig(**_load_demo04_raw())
    mesh = gtn_throat_column()

    _orig_create = MeshFactory.create
    MeshFactory.create = staticmethod(lambda _config: mesh)
    try:
        manager = UnifiedSimManager(config=config)
        strategy = manager.strategy

        # Explicit GTN reads the live VolFrc as f_n: it must start at the material's f_0.
        volfrc_init = manager.VolFrc.to_numpy().copy()
        # Running per-GP porosity bounds over every step (issue #958).
        bounds = {"min": float(volfrc_init.min()), "max": float(volfrc_init.max())}
        traj: dict[int, dict[str, float]] = {}
        # (step, max ramp_counter, n vanished GPs) for every step after deletion begins.
        ramp_traj: list[tuple[int, float, int]] = []
        counter = {"n": 0}
        _orig_step = strategy._step

        def _recording_step():
            result = _orig_step()
            counter["n"] += 1
            sim = strategy._sim
            vf = sim.VolFrc.to_numpy()
            bounds["min"] = min(bounds["min"], float(vf.min()))
            bounds["max"] = max(bounds["max"], float(vf.max()))
            iv = sim.is_vanished.to_numpy()
            rc = sim.ramp_counter.to_numpy()
            n_vanished = int((iv != 0).sum())
            if n_vanished > 0:
                ramp_traj.append((counter["n"], float(rc.max()), n_vanished))
            if counter["n"] in _STAGE_STEPS:
                traj[counter["n"]] = {
                    "void_max": float(sim.VolFrc.to_numpy().max()),
                    "peeq_max": float(sim.PEEQ.to_numpy().max()),
                    "stress_finite": bool(np.all(np.isfinite(sim.Stress.to_numpy()))),
                    "snumx_max": float(sim.SNUMX.to_numpy().max()),
                    "isnuc_loading": int(sim.IsNuc.to_numpy().sum()),
                }
            return result

        strategy._step = _recording_step
        manager.run()

        sim = strategy._sim
        return {
            "strategy": strategy,
            "f0": float(config.materials[0].GTN.initial_void_fraction),
            "volfrc_init": volfrc_init,
            "volfrc_bounds": bounds,
            "traj": traj,
            "ramp_traj": ramp_traj,
            "final": {
                "void_max": float(sim.VolFrc.to_numpy().max()),
                "frac_max": int(sim.Frac.to_numpy().max()),
                "stress_finite": bool(np.all(np.isfinite(sim.Stress.to_numpy()))),
                "snumx_max": float(sim.SNUMX.to_numpy().max()),
                "n_vanished": int((sim.is_vanished.to_numpy() != 0).sum()),
            },
        }
    finally:
        MeshFactory.create = staticmethod(_orig_create)


@pytest.fixture(scope="module")
def gtn_demo04_run() -> dict[str, Any]:
    return _run_gtn_demo04_tiny()


class TestGTNDemo04VoidRegression:
    def test_uses_gtn_integrator_and_strategy(self, gtn_demo04_run):
        from tifem.FE_integrators.FE_integrator_Disp_GTN import (
            MechanicalIntegrator as GTNIntegrator,
        )
        from tifem.Sim_managers.strategies.explicit_dynamic_gtn import (
            ExplicitDynamicGTNStrategy,
        )

        strategy = gtn_demo04_run["strategy"]
        assert isinstance(strategy, ExplicitDynamicGTNStrategy)
        integrator = strategy._mech_op.integrator
        assert isinstance(integrator, GTNIntegrator), type(integrator).__name__

    def test_runs_to_completion_finite(self, gtn_demo04_run):
        traj = gtn_demo04_run["traj"]
        assert set(_STAGE_STEPS).issubset(traj), sorted(traj)
        for step, rec in traj.items():
            assert rec["stress_finite"], f"step {step}: non-finite stress"
        assert gtn_demo04_run["final"]["stress_finite"]

    def test_void_fraction_staged_baseline(self, gtn_demo04_run):
        traj = gtn_demo04_run["traj"]
        failures = [
            f"step {step}: void_max={traj[step]['void_max']:.6f} not within "
            f"{pad:.1e} of {expected:.6f}"
            for step, (expected, pad) in _VOID_BASELINE.items()
            if abs(traj[step]["void_max"] - expected) > pad
        ]
        assert not failures, "\n".join(failures)

    def test_porosity_starts_at_initial_void_fraction(self, gtn_demo04_run):
        f0 = gtn_demo04_run["f0"]
        assert f0 > 0.0
        np.testing.assert_array_equal(gtn_demo04_run["volfrc_init"], f0)

    def test_porosity_stays_in_admissible_band(self, gtn_demo04_run):
        """Every GP porosity of every step lies in [0, ff]."""
        bounds = gtn_demo04_run["volfrc_bounds"]
        assert bounds["min"] >= 0.0, bounds
        assert bounds["max"] <= _FF + 1.0e-12, bounds

    def test_void_grows_monotonically_to_failure_porosity(self, gtn_demo04_run):
        traj = gtn_demo04_run["traj"]
        seq = [traj[s]["void_max"] for s in _STAGE_STEPS]
        for a, b in itertools.pairwise(seq):
            assert b >= a - 1.0e-6, seq
        # A vanished GP's porosity is pinned to ff.
        assert gtn_demo04_run["final"]["void_max"] == pytest.approx(_FF, abs=1.0e-6)

    def test_peeq_crosses_nucleation_strain(self, gtn_demo04_run):
        assert gtn_demo04_run["traj"][100]["peeq_max"] >= _PEEQ_MIN_AT_STEP100

    def test_element_deletion_fires_at_fstar_trigger(self, gtn_demo04_run):
        final = gtn_demo04_run["final"]
        assert final["n_vanished"] >= 1, "element deletion never fired"
        assert final["frac_max"] >= 1, "no failed GP registered"

    def test_force_ramp_is_linear_to_zero(self, gtn_demo04_run):
        """The vanished element's force decays as ramp_counter XVAN-1, ..., 1, 0, then holds."""
        ramp_traj = gtn_demo04_run["ramp_traj"]
        assert ramp_traj, "no GP entered the deletion ramp"
        # The max-over-GP counter is one GP's ramp only while a single GP vanishes.
        assert max(nv for (_s, _rc, nv) in ramp_traj) == 1
        rc_seq = [rc for (_s, rc, _nv) in ramp_traj]
        assert rc_seq[0] == pytest.approx(_RAMP_WINDOW - 1.0, abs=1.0e-9)
        for a, b in itertools.pairwise(rc_seq):
            linear_step = (b == pytest.approx(a - 1.0, abs=1.0e-9)) and a > 0.0
            held_at_zero = a == pytest.approx(0.0, abs=1.0e-9) and b == pytest.approx(
                0.0, abs=1.0e-9
            )
            assert linear_step or held_at_zero, f"{a} -> {b}; {rc_seq}"
        assert min(rc_seq) == pytest.approx(0.0, abs=1.0e-9)

    def test_stress_nucleation_detector_running_max(self, gtn_demo04_run):
        traj = gtn_demo04_run["traj"]
        snumx = [traj[s]["snumx_max"] for s in sorted(traj)]
        assert all(v > 0.0 for v in snumx) and gtn_demo04_run["final"]["snumx_max"] > 0.0
        assert all(b >= a for a, b in itertools.pairwise(snumx)), snumx

    def test_stress_nucleation_detector_fires_on_loading_only(self, gtn_demo04_run):
        """IsNuc is 1 while sigma_bar + p sets new peaks and returns to 0 once the GP softens."""
        loading = [
            gtn_demo04_run["traj"][s]["isnuc_loading"] for s in sorted(gtn_demo04_run["traj"])
        ]
        assert max(loading) >= 1, loading
        assert min(loading) == 0, loading
