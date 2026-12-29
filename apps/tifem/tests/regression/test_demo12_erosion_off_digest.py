"""Erosion off is bitwise the route before erosion existed: a 3 us fem/12 window, digested.

``examples/fem/demos/12_expdyn_tl_jc_coupled_pff/config.yaml`` (F-bar HEX8, JC + coupled phase
field, FISTA damage solve, ``damage.erosion`` absent so off) runs 61 steps on one CPU thread
(the multi-threaded atomic force scatter is not bitwise reproducible run to run). The sha256
of the end state must equal the recorded digest (first recorded from the tree before
erosion, commit 9e271f8e9, the same config with ``mesh.volumetric: fbar``; re-recorded
only for the bug fixes named in ``_DIGESTS``); by then the impact zone is plastic
and the shear damage has reached 1. Floating-point results depend on the platform and the
Taichi/LLVM build, so the digests are keyed by them; elsewhere the test skips.
"""

from __future__ import annotations

import gc
import hashlib
import os
import platform
from pathlib import Path

import numpy as np
import pytest
import yaml

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMO = _REPO_ROOT / "examples" / "fem" / "demos" / "12_expdyn_tl_jc_coupled_pff"
_T_END = 3.0e-6

# (system, machine, taichi version) -> field -> sha256 prefix.
_DIGESTS = {
    ("Darwin", "arm64", "1.7.4"): {
        "steps": 61,
        # Re-recorded three times since 9e271f8e9: after Sim.dt became a 0-d field (step 61 is
        # clipped to 4.9e-10 s at the window end and its JC rates no longer use the baked
        # first-step dt, 5.0e-8 s), and after the phase-field operator zeroes the shear
        # driver's own Force_phi_shear (it accumulated across steps: Phi_shear moves by up to
        # 0.86, stress by up to 0.85 GPa over this window). Re-recorded for D43: the JC
        # return map's overstress rate factor (no rate drop at plastic onset) with the relative
        # residual stop, and El_Temp seeded at 293.15 K instead of 0 K (thermal off), which
        # makes the adiabatic softening act; stress moves by up to 2.4 MPa (0.24 % of the
        # field max), PEEQ by 2.3e-5, Phi_shear by 3.5e-4; each change alone moves it as much.
        # Re-recorded when the corotational TL route started handing the return map the
        # unrotated midpoint rate (lesson L20261114-0qf7): stress moves by 0.09 MPa (9.2e-5 of
        # the field max), Stress_eff by 1.2 MPa (6.8e-4), PEEQ by 9.5e-6, Phi_shear by 6.5e-5,
        # velocity by 4.7e-5 of its max; 61 steps as before.
        # Re-recorded when the radial return started taking one Newton update after its stop
        # (no stress step where the local iteration count changes): stress moves by 4.5e-7 of
        # the field max, Stress_eff by 2.8e-7, PEEQ by 8.6e-8, Phi_shear by 8.2e-8, velocity by
        # 4.6e-8 of its max; 61 steps as before.
        # Re-recorded when the Johnson-Cook hardening term became the shifted smooth pair
        # B (p + 1e-12)^n: stress moves by 3.9e-10 of the field max, Stress_eff by 2.2e-10,
        # PEEQ by 1.4e-11; 61 steps as before.
        # Re-recorded when the Johnson-Cook rate factor became 1 + C ln(1 + edot/edot0):
        # stress moves by 1.05e-4 of the field max (0.10 MPa), Stress_eff by 6.1e-5, PEEQ by
        # 1.0e-5, Phi_shear by 4.1e-6, velocity by 4.7e-6 of its max; 61 steps as before.
        # Re-recorded for two fixes. The phase-field tangent became exact: the forward
        # difference was zero at a damage of 1, so a node that overshot to 1 stayed there (242
        # nodes; none now, maximum 0.968, as with converged solves); stress moves by up to 20 %
        # of the field max, PEEQ by 8 %. Velocity-driven boundaries travel by the integral of
        # their velocity: stress moves by up to 12 %, PEEQ by 6 %, displacement by 7.9e-6 m; 61
        # steps as before.
        "Displacement": "da0e2cf6bfae59e1",
        "Velocity": "aa695c84d43c2d88",
        "Stress": "e7bdab5e2c79c9f3",
        "Stress_eff": "dc1d463f485fff74",
        "PEEQ": "8ed96f66df2ac34c",
        "Phi_shear": "5e1f4d3f0dce3ffc",
    },
}


def test_demo12_window_is_bitwise_unchanged_with_erosion_off(tmp_path, demo_meshes):
    demo_meshes("fem12_impact_bar")
    import taichi as ti

    key = (platform.system(), platform.machine(), ".".join(map(str, ti.__version__)))
    if key not in _DIGESTS:
        pytest.skip(f"no fem/12 digest recorded for {key}")
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        fast_math=False,
        **_TI_CACHE,
        log_level=ti.ERROR,
        cpu_max_num_threads=1,
    )
    raw = yaml.safe_load((_DEMO / "config.yaml").read_text(encoding="utf-8"))
    assert raw["mesh"]["volumetric"] == "fbar"
    raw["physics"]["damage"].pop("erosion", None)
    raw["materials"][0]["PF_model"]["params"]["asb"]["Gc"] = 1.0e3
    # The PF knobs of the recording tree: FISTA ran its default 100 iterations against the
    # 1e-6 floor (phi_solver.rtol / maxiter were not passed), and an unconverged stagger kept
    # its last iterate. A positive rtol this small leaves the floor in charge.
    raw["solver"]["damage"]["phi_solver"].update({"maxiter": 100, "rtol": 1.0e-300})
    raw["solver"]["damage"]["on_stagger_failure"] = "accept_last"
    raw["mesh"]["file"] = str(_DEMO / raw["mesh"]["file"])
    raw["solver"]["time"]["total"] = _T_END
    raw["output"] = {
        "directory": str(tmp_path),
        "mode": "step_count",
        "frequency": 10**9,
        "fields": [],
    }
    raw.pop("debug", None)
    manager = UnifiedSimManager(config=SimConfig(**raw))
    manager.run()
    strategy = manager.strategy
    sim = strategy._get_sim()
    assert strategy._erosion is None
    expected = _DIGESTS[key]
    assert strategy.step_count == expected["steps"]
    got = {
        name: hashlib.sha256(
            np.ascontiguousarray(getattr(sim, name).to_numpy()).tobytes()
        ).hexdigest()[:16]
        for name in expected
        if name != "steps"
    }
    assert got == {k: v for k, v in expected.items() if k != "steps"}
