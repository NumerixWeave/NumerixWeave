"""Inverted Gauss points on the explicit TL phase-field mechanics (``MechanicalVPFIntegrator``).

The stress return reads each point's mid-step gradient and the force its current ``F``, both
through an inverse that does not exist at ``det F <= 0``. A live inverted point is skipped and,
unless ``damage.erosion.min_jacobian`` will erode its element at the end of the step, reported
by ``gp_inversion_failure``, which the explicit step driver turns into an error. Checked on one
HEX8 driven through an hourglass mode (the element dilatation stays 1 while four of its eight
points invert, the F-bar failure) and through a uniform inversion (one-point HEX8).
"""

from __future__ import annotations

import gc
import os
from typing import Any

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import InMemoryHex8Mesh, hex8_box

_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}
_DT = 1.0e-9
_H = 1.0e-3


def _material() -> dict[str, Any]:
    return {
        "id": 0,
        "regions": [0],
        "type": "JohnsonCook",
        "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.0},
        "Elastic": {"E": 200.0e9, "nu": 0.3},
        "Plastic": {
            "A": 300.0e6,
            "B": 0.0,
            "n": 1.0,
            "C": 0.0,
            "m": 1.0,
            "edot0": 1.0,
            "T_ref": 293.0,
            "T_melt": 1.0e12,
        },
        "PF_model": {
            "pf_type": "spall",
            "params": {"model": "zhang_spall_pfczm", "Gf": 1.0e3, "ft": 1.0e13, "b": 1.0e-4},
        },
    }


def _config(route: str, erosion: dict[str, Any] | None = None) -> dict[str, Any]:
    mesh: dict[str, Any] = {"file": "unused.inp", "element_type": "hex8"}
    if route == "fbar":
        mesh.update({"integration": "full", "volumetric": "fbar"})
    elif route == "full":
        mesh.update({"integration": "full"})
    else:
        mesh.update({"integration": "reduced", "hourglass_control": "deviatoric_fluctuation"})
    damage: dict[str, Any] = {
        "enabled": True,
        "model": "phase_field",
        "pf_type": "spall",
        "solver_approach": "explicit",
        "pf_viscosity": 1.0e-8,
    }
    if erosion is not None:
        damage["erosion"] = erosion
    return {
        "name": "gp_inversion",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": mesh,
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": damage,
        },
        "materials": [_material()],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {"total": 1.0e-6, "dt": _DT, "integrator": {"type": "central_difference"}},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": "unused", "mode": "step_count", "frequency": 10**9},
        "optimization": {"ti_type": "f64"},
    }


def _manager(raw: dict[str, Any], mesh: InMemoryHex8Mesh, tmp_path) -> Any:
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw["output"]["directory"] = str(tmp_path / "out")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MeshFactory, "create", staticmethod(lambda _c: mesh))
        manager = UnifiedSimManager(config=SimConfig(**raw))
    manager.dt = _DT
    return manager


def _hourglass_u(xyz: np.ndarray, amplitude: float) -> np.ndarray:
    """``u_x = a s_x s_y``: zero mean gradient, ``F_xx = 1 +- 2 a / (h sqrt 3)`` at the points."""
    s = np.sign(xyz - xyz.mean(axis=0))
    u = np.zeros_like(xyz)
    u[:, 0] = amplitude * s[:, 0] * s[:, 1]
    return u


def _set_state(sim, u_start: np.ndarray, u_end: np.ndarray) -> None:
    sim.Displacement0.from_numpy(u_start)
    sim.Displacement.from_numpy(u_end)
    for name in ("Stress", "Stress_eff", "Stress_eff0", "Strain", "PEEQ"):
        if hasattr(sim, name):
            getattr(sim, name).fill(0.0)
    sim.El_Temp.fill(293.0)
    sim.Phi.fill(0.0)
    sim.Force.fill(0.0)


def _parts(manager):
    """``(strategy, sim, mechanical integrator)`` of an initialised strategy (zero start state)."""
    strategy = manager.strategy
    strategy.initialize()
    return strategy, strategy._sim, strategy.components.fe_operators["mechanical"].integrator


@pytest.mark.parametrize("route", ["fbar", "full"])
def test_inverted_points_at_constant_element_volume_stop_the_step(route, tmp_path):
    """Four points inverted by an hourglass mode: skipped, reported, the step raises."""
    mesh = hex8_box((1, 1, 1), (_H, _H, _H), {})
    manager = _manager(_config(route), mesh, tmp_path)
    strategy, sim, integrator = _parts(manager)
    u = _hourglass_u(mesh.XYZnp, 1.0e-3)
    _set_state(sim, np.zeros_like(u), u)

    integrator.Calc_Inner_Force()
    message = integrator.gp_inversion_failure()
    assert message is not None
    assert message.startswith("4 Gauss point(s)")
    assert "element index 0" in message
    assert "damage.erosion.min_jacobian" in message
    # The skipped points kept their state; the force is finite.
    peeq = sim.PEEQ.to_numpy()[0]
    assert np.count_nonzero(peeq == 0.0) >= 4
    assert np.all(np.isfinite(sim.Force.to_numpy()))
    # Read once: the count is cleared.
    assert integrator.gp_inversion_failure() is None

    _set_state(sim, np.zeros_like(u), u)
    with pytest.raises(RuntimeError, match=r"Gauss point\(s\) of live elements reached det F <= 0"):
        strategy._assemble_internal_forces()


def test_uniformly_inverted_one_point_element_stops_the_step(tmp_path):
    """One-point HEX8 with hourglass control: the element mean F inverted."""
    mesh = hex8_box((1, 1, 1), (_H, _H, _H), {})
    manager = _manager(_config("hourglass"), mesh, tmp_path)
    _strategy, sim, integrator = _parts(manager)
    u = np.zeros_like(mesh.XYZnp)
    u[:, 0] = -2.0 * mesh.XYZnp[:, 0]  # F_xx = -1 at the end, 0 at the mid-step
    _set_state(sim, np.zeros_like(u), u)
    integrator.Calc_Inner_Force()
    message = integrator.gp_inversion_failure()
    assert message is not None and "det F = -1" in message


def test_sound_element_reports_nothing(tmp_path):
    mesh = hex8_box((1, 1, 1), (_H, _H, _H), {})
    manager = _manager(_config("fbar"), mesh, tmp_path)
    strategy, sim, integrator = _parts(manager)
    u = _hourglass_u(mesh.XYZnp, 1.0e-4)
    _set_state(sim, np.zeros_like(u), u)
    strategy._assemble_internal_forces()
    assert integrator.gp_inversion_failure() is None
    assert np.all(sim.PEEQ.to_numpy() > 0.0)


_EROSION = {"enabled": True, "phi_threshold": None, "min_jacobian": 0.2}


def test_min_jacobian_erosion_takes_the_inverted_element(tmp_path):
    """With min_jacobian the points are skipped without an error and the element erodes."""
    mesh = hex8_box((1, 1, 1), (_H, _H, _H), {})
    manager = _manager(_config("fbar", _EROSION), mesh, tmp_path)
    strategy, sim, integrator = _parts(manager)
    u = _hourglass_u(mesh.XYZnp, 1.0e-3)
    _set_state(sim, np.zeros_like(u), u)
    strategy._assemble_internal_forces()
    assert integrator.gp_inversion_failure() is None
    assert np.count_nonzero(sim.PEEQ.to_numpy()[0] == 0.0) >= 4
    assert integrator.erosion_check() == 1
    assert integrator.erosion_state()[0] != 0


def test_point_inverted_only_mid_step_is_reported_despite_min_jacobian(tmp_path):
    """Inverted at the mid-step configuration but sound at the end: erosion will not fire."""
    mesh = hex8_box((1, 1, 1), (_H, _H, _H), {})
    manager = _manager(_config("fbar", _EROSION), mesh, tmp_path)
    _strategy, sim, integrator = _parts(manager)
    u_start = _hourglass_u(mesh.XYZnp, 2.4e-3)
    _set_state(sim, u_start, np.zeros_like(u_start))
    integrator.Calc_Inner_Force()
    message = integrator.gp_inversion_failure()
    assert message is not None
    assert "det F = 1 at the end of the step" in message
    assert integrator.erosion_check() == 0
