"""Demo 11 (implicit dynamic TL EVP + heat) starts consistently, undamped and dissipative.

With the trapezoidal rule (beta = 1/4, gamma = 1/2) a body at rest under a face that moves at
``v`` from ``t = 0`` gets a face velocity alternating 0 / 2v and an acceleration that alternates
in sign and grows like ``4 v n / dt``; that start drove the demo's Newton failures (issue #944).
The demo ships two consistent starts, and each is run for its first ten steps on the demo's own
mesh (``meshes/block.inp``) through ``UnifiedSimManager``:

- ``config.yaml``: the face ramps up from rest (tabular samples of ``u = v t^2 / (2 T_r)``,
  ``T_r`` = 10 steps). Its Newmark velocity rises linearly to ``v`` and its acceleration stays
  at ``v / T_r``.
- ``config_initial_velocity.yaml``: the face moves at ``v`` from ``t = 0`` and the body starts
  with the matching homogeneous stretching rate. The face keeps ``v`` and accelerates by
  nothing.

Each start also ships with dissipative Newmark (beta = 0.3025, gamma = 0.6):
``config_dissipative.yaml`` and ``config_initial_velocity_dissipative.yaml``. Newmark integrates
a constant acceleration exactly for any beta and gamma, so the face follows the same prescribed
velocity over the first ten steps with either scheme.

Every step converges and no config warns. The axial (z) acceleration stays bounded and
does not grow, and no velocity grows. The lateral (x, y) accelerations are not pinned: when the
block yields (step ~3 with the initial velocity, ~7 with the ramp) the lateral contraction rate
jumps from the elastic ``nu edot`` towards the plastic ``edot / 2``. The trapezoidal rule cannot
follow a velocity jump on free DOFs whose periods are far below ``dt``, so the lateral
velocity alternates around the new rate with a bounded amplitude (~1e-3 m/s) and its
acceleration alternates with an amplitude that grows by ``~4 dv / dt`` a step. That is the
undamped high-frequency response of average acceleration, not a start inconsistency; the
dissipative Newmark step damps it, which ``test_dissipative_lateral_acceleration_does_not_grow``
checks past the onset. The radiation BC that ``run.py`` attaches is left out; it
does not touch the mechanics.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")]


@pytest.fixture(autouse=True)
def _demo11_mesh(demo_meshes):
    """Every test here reads the demo 11 mesh, which is generated rather than committed."""
    demo_meshes("fem11_block")


_DEMO11 = Path(__file__).resolve().parents[4] / "examples/fem/demos/11_impdyn_tl_evp_thermorad"
NSTEPS = 10
DT = 2.0e-3  # [s]
L_BLOCK = 0.025  # [m]
AVERAGE = {"beta": 0.25, "gamma": 0.5}
DISSIPATIVE = {"beta": 0.3025, "gamma": 0.6}
SMOOTH_CONFIGS = {"config.yaml": AVERAGE, "config_dissipative.yaml": DISSIPATIVE}
INITIAL_VELOCITY_CONFIGS = {
    "config_initial_velocity.yaml": AVERAGE,
    "config_initial_velocity_dissipative.yaml": DISSIPATIVE,
}
CONFIGS = {**SMOOTH_CONFIGS, **INITIAL_VELOCITY_CONFIGS}


def _run(tmp_path, config_name, nsteps=NSTEPS):
    """``nsteps`` steps of the shipped config; returns per-step records and the top-face mask."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.strategies._initial_state import InconsistentImplicitStartWarning
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    raw = yaml.safe_load((_DEMO11 / config_name).read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(_DEMO11 / raw["mesh"]["file"])
    assert raw["solver"]["newmark"] == CONFIGS[config_name]
    assert raw["solver"]["time"]["dt"] == DT
    raw["solver"]["time"]["total"] = nsteps * DT
    raw["output"]["directory"] = str(tmp_path / "out")
    raw["output"]["frequency"] = 10**9
    raw.pop("debug", None)

    manager = UnifiedSimManager(config=SimConfig(**raw))
    strategy = manager.strategy
    sim = strategy._get_sim()
    records = []
    advance = strategy._advance_execution_step

    def recording_advance(step):
        result = advance(step)
        records.append(
            {
                "converged": bool(result.converged),
                "time": float(result.time),
                "v": sim.Velocity.to_numpy().copy(),
                "a": sim.Acceleration.to_numpy().copy(),
            }
        )
        return result

    strategy._advance_execution_step = recording_advance
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentImplicitStartWarning)
        manager.run()

    xyz = sim.position.to_numpy()
    top = np.isclose(xyz[:, 2], L_BLOCK)
    assert top.sum() == 169
    return records, top


def _assert_bounded_start(records):
    """Axial acceleration bounded without growth; every velocity bounded by the flow rates."""
    peaks_z = [float(np.abs(r["a"][:, 2]).max()) for r in records]
    # The inconsistent start grows by 4 v / dt (20 m/s^2) a step; a thousandth of it is noise.
    floor = 1.0e-3 * 4.0 * (5.0e-3 / 0.5) / DT
    assert max(peaks_z[5:]) <= 1.1 * max(peaks_z[:5]) + floor, peaks_z
    # Incompressible plastic flow at edot = v / L contracts the free faces at edot * L / 2.
    v_lateral_flow = 0.5 * (5.0e-3 / 0.5)
    for rec in records:
        assert np.abs(rec["v"][:, :2]).max() <= 1.5 * v_lateral_flow
        assert np.abs(rec["v"][:, 2]).max() <= 1.05 * 5.0e-3 / 0.49


@pytest.mark.parametrize("config_name", list(SMOOTH_CONFIGS))
def test_smooth_start_ramps_the_face_velocity_without_alternation(tmp_path, config_name):
    records, top = _run(tmp_path, config_name)
    assert len(records) == NSTEPS and all(r["converged"] for r in records)

    v_cruise = 5.0e-3 / (0.5 - 0.01)  # [m/s]
    t_ramp = 10 * DT
    for n, rec in enumerate(records, start=1):
        vz_top = rec["v"][top, 2]
        np.testing.assert_allclose(vz_top, v_cruise * min(n * DT / t_ramp, 1.0), rtol=1e-5)
        np.testing.assert_allclose(rec["a"][top, 2], v_cruise / t_ramp, rtol=1e-4)
    _assert_bounded_start(records)


@pytest.mark.parametrize("config_name", list(INITIAL_VELOCITY_CONFIGS))
def test_initial_velocity_start_keeps_the_face_velocity(tmp_path, config_name):
    records, top = _run(tmp_path, config_name)
    assert len(records) == NSTEPS and all(r["converged"] for r in records)

    v_face = 5.0e-3 / 0.5  # [m/s]
    for rec in records:
        np.testing.assert_allclose(rec["v"][top, 2], v_face, rtol=1e-8)
        np.testing.assert_allclose(rec["a"][top, 2], 0.0, atol=1e-6)
    _assert_bounded_start(records)


ONSET_STEPS = 30


@pytest.mark.parametrize(
    "config_name", ["config_dissipative.yaml", "config_initial_velocity_dissipative.yaml"]
)
def test_dissipative_lateral_acceleration_does_not_grow(tmp_path, config_name):
    """Past the plastic onset (step ~3 / ~7) the damped lateral acceleration stays bounded.

    Average acceleration lets it grow by about 1.9 m/s^2 a step after the onset (issue #1005),
    so its peak over steps 21-30 is roughly twice its peak over steps 1-12. The dissipative
    step must keep the later peak at or below the peak around the onset.
    """
    records, _top = _run(tmp_path, config_name, nsteps=ONSET_STEPS)
    assert len(records) == ONSET_STEPS and all(r["converged"] for r in records)
    peaks = [float(np.abs(r["a"][:, :2]).max()) for r in records]
    assert max(peaks[20:]) <= max(peaks[:12]), peaks
