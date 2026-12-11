"""``optimization.native_gtn_tangent_store``: the classical GTN switch on against off.

Two implicit total-Lagrangian GTN managers are built from the same deck on the CPU, one with
the switch set. Each runs the committed states of ``test_consistent_tl_tangent_gtn.py`` (a
rotated, strained HEX8 cube with point-to-point porosity and matrix strain): an elastic step,
plastic loading in tension and compression, a load reversal, and porosity beyond the
coalescence freeze. The switch changes only the tangent store, which then runs the engine
Mandel transform; stress, state and tangent are compared to an f64 tolerance, never bit for
bit. Skipped when the engine has no CPU f64 Mandel transform.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

from ticonstit import _nw_engine
from ticonstit.utils import native_tensor

# The store's two Mandel transforms sum in a different order than the reference; the
# assembled element tangents then agree to a few hundred ulps of their largest entry.
_RTOL = 1.0e-10
_CASES = ("elastic", "tension", "compression", "reversal", "near_failure")
_STATE_FIELDS = ("Stress", "PEEQ", "VolFrc", "EPrate", "Hydro")


def _state(step, case):
    """Set the committed state of ``case`` and return the trial displacement ``u``."""
    rng = np.random.default_rng(7)
    points = step.points
    stress_sign = -1.0 if case == "compression" else 1.0
    increment_sign = -1.0 if case in ("compression", "reversal") else 1.0
    strain = {"elastic": 1.0e-4, "reversal": 1.0e-3}.get(case, 4.0e-3)
    F_n = hw.rotation([0.2, -0.1, 0.3]) @ (np.eye(3) + 0.02 * rng.standard_normal((3, 3)))
    u0 = hw.affine_displacement(points, F_n) + 2.0e-5 * rng.standard_normal(points.shape)
    gp_shape = step.sim.Stress0.to_numpy().shape
    stress0 = np.array([0.0, 0.0, 0.0, 0.6e8, -0.4e8, 0.3e8]) + 1.5e7 * rng.standard_normal(
        gp_shape
    )
    stress0[..., :3] += np.array([1.0e8, -0.7e8, -0.3e8]) + stress_sign * 2.5e8
    increment = rng.standard_normal((3, 3))
    increment += (0.05 * increment_sign - np.trace(increment) / 3.0) * np.eye(3)
    F = hw.rotation([0.05, -0.1, 0.075]) @ (F_n + strain * increment)
    u = (
        u0
        + hw.affine_displacement(points, F)
        - hw.affine_displacement(points, F_n)
        + 0.03 * strain * hw.SIDE * rng.standard_normal(points.shape)
    )
    f0 = 0.02 + 0.08 * rng.random(gp_shape[:2])
    peeq0 = 0.002 + 0.01 * rng.random(gp_shape[:2])
    if case == "elastic":
        peeq0 = peeq0 + 0.05
    if case == "near_failure":
        # f = 0.24 is beyond the coalescence freeze, f = 0.14 just below fc = 0.15.
        draw = rng.random(gp_shape[:2])
        f0 = np.where(draw < 0.4, 0.24, np.where(draw < 0.7, 0.14, f0))
    step.set_start(u0, stress0, peeq0, 1.0e-3)
    step.set_gtn_start(f0)
    return u


def _results(step):
    direction = np.random.default_rng(21).standard_normal(step.points.shape)
    out = {}
    for case in _CASES:
        u = _state(step, case)
        step.internal_force(u)
        values = {name: getattr(step.sim, name).to_numpy().copy() for name in _STATE_FIELDS}
        step.assemble_tangent(u)
        values["Ktangent"] = step.sim.Ktangent.to_numpy().copy()
        values["GlobalDiag"] = step.sim.GlobalDiag.to_numpy().copy()
        values["action"] = step.tangent_action(direction)
        values["failed"] = step.failed()
        out[case] = values
    return out


def _build(tmp_path_factory, switch):
    out = tmp_path_factory.mktemp("on" if switch else "off")
    mesh = hw.write_hex8_cube(out / "cube.inp", 2)
    card = hw.gtn_card(0, local_tol_res=1e-13, local_tol_inc=1e-16)
    raw = hw.raw_config(
        mesh, out, tl_tangent="symmetric", linear_solver="cg", materials=[card], gtn=True
    )
    if switch:
        raw["allow_experimental"] = True
        raw["optimization"]["native_gtn_tangent_store"] = True
    return hw.build(raw)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """``{"off": ..., "on": ...}`` per case; one live manager at a time."""
    previous = _nw_engine.set_path_override(None)
    try:
        step = _build(tmp_path_factory, False)
        arch = _nw_engine.current_arch_name()
        if not _nw_engine.supports(
            native_tensor.OPERATION, dtype="f64", arch=arch, representation="mandel"
        ):
            pytest.skip(f"this engine has no {arch} f64 Mandel transform")
        if (native_tensor.OPERATION, "f64", arch) in native_tensor.QUALIFIED:
            pytest.skip(f"{arch} f64 already takes the engine store with the switch off")
        (integrator,) = step.integrators
        assert integrator._native_tangent_store_opt_in is False
        assert native_tensor.selected_path(ti.f64, "mandel") == "reference"
        off = _results(step)
        del step, integrator
        gc.collect()

        step = _build(tmp_path_factory, True)
        (integrator,) = step.integrators
        assert integrator._native_tangent_store_opt_in is True
        assert native_tensor.selected_path(ti.f64, "mandel", True) == "native"
        on = _results(step)
        del step, integrator
        yield {"off": off, "on": on}
    finally:
        _nw_engine.set_path_override(previous)
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)


@pytest.mark.parametrize("case", _CASES)
def test_switch_on_matches_switch_off(results, case):
    off, on = results["off"][case], results["on"][case]
    assert on["failed"] == off["failed"]
    for name, expected in off.items():
        if name == "failed":
            continue
        actual = on[name]
        scale = max(float(np.max(np.abs(expected))), np.finfo(np.float64).tiny)
        np.testing.assert_allclose(
            actual, expected, rtol=_RTOL, atol=_RTOL * scale, err_msg=f"{case}: {name}"
        )
    assert np.any(off["Ktangent"])


def test_cases_cover_elastic_plastic_and_coalesced_points(results):
    off = results["off"]
    assert not off["elastic"]["failed"]
    assert off["near_failure"]["failed"]
    assert np.all(off["near_failure"]["VolFrc"] >= 0.0)
