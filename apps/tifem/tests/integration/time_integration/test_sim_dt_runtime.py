"""``Sim.dt`` reaches the kernels at run time, not as the first step's compile-time constant.

A kernel that reads a Python float attribute bakes its value in at the first compile. When
``Sim.dt`` was such a float, every step after the first reused the first step's dt in the
rate-dependent stress update (a velocity-ramp window, the last step clipped to the end time).
The probe drives the real explicit TL Johnson-Cook integrator of a ``UnifiedSimManager``:
the same plastic increment evaluated at a second dt must match a fresh build that only ever
saw that dt, and must differ from the first dt's result.
"""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.hourglass_vpf import build_vpf_manager, jc_pf_config
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.allocation.field_registry import FIELD_REGISTRY

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_H = 0.5e-3  # element edge [m]
_STRETCH = 0.02  # uniaxial engineering strain of the probe increment, well past JC yield
_OBSERVED = ("Stress", "Strain_eq", "EPrate", "Temperature", "Force")


def _fresh_runtime():
    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        log_level=ti.WARN,
        cpu_max_num_threads=1,
    )


def _build(tmp_path, monkeypatch):
    mesh = hex8_box((1, 1, 1), (_H, _H, _H), {})
    raw = jc_pf_config(tmp_path, hourglass=False, total_time=1.0)
    manager = build_vpf_manager(monkeypatch, mesh, raw)
    strategy = manager.strategy
    strategy.initialize()
    integ = strategy._mech_op.integrator
    return integ.Sim, integ, float(strategy.dt)


def _increment(sim, integ, dt):
    """One trial stress update + internal force from the pristine state at step ``dt``."""
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    U = np.zeros_like(X)
    U[:, 0] = _STRETCH * (X[:, 0] - X[:, 0].min())
    sim.Displacement.from_numpy(U)
    sim.dt = dt
    sim.Force.fill(0.0)
    integ.Calc_Inner_Force()
    out = {}
    for name in _OBSERVED:
        field = getattr(sim, name, None)
        if field is not None:
            out[name] = field.to_numpy()
    return out


def _state_fields(sim, integ):
    """Every registry field of the sim plus the integrator's own fields (its history)."""
    names = {fd.name for fields in FIELD_REGISTRY.values() for fd in fields}
    out = [
        obj
        for name in sorted(names)
        if isinstance(obj := getattr(sim, name, None), (ti.ScalarField, ti.MatrixField))
    ]
    out += [v for v in vars(integ).values() if isinstance(v, (ti.ScalarField, ti.MatrixField))]
    return out


def _snapshot(fields):
    return [f.to_numpy() for f in fields]


def _restore(fields, snap):
    for f, v in zip(fields, snap):
        f.from_numpy(v)


@pytest.mark.parametrize("dt_ratio", [0.5, 3.0])
def test_explicit_jc_update_reads_the_current_dt(tmp_path, dt_ratio):
    """A changed ``sim.dt`` reaches the compiled JC kernels (no first-step constant)."""
    mp = pytest.MonkeyPatch()
    try:
        _fresh_runtime()
        sim, integ, dt1 = _build(tmp_path / "a", mp)
        dt2 = dt1 * dt_ratio
        state = _state_fields(sim, integ)
        pristine = _snapshot(state)
        first = _increment(sim, integ, dt1)  # compiles every kernel at dt1
        _restore(state, pristine)
        second = _increment(sim, integ, dt2)

        _fresh_runtime()
        sim_ref, integ_ref, _ = _build(tmp_path / "b", mp)
        reference = _increment(sim_ref, integ_ref, dt2)  # compiles at dt2
    finally:
        mp.undo()
        gc.collect()

    assert first.keys() == reference.keys() and "Stress" in first
    assert not np.array_equal(first["Stress"], reference["Stress"]), (
        "probe is blind: the JC stress does not depend on dt at this increment"
    )
    for name in reference:
        np.testing.assert_array_equal(
            second[name],
            reference[name],
            err_msg=f"{name} at dt2 used a stale dt baked in at the first compile",
        )
