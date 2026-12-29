"""Experimental ``deviatoric_spall_closure: crack_normal`` on the explicit TL route (MechanicalVPFIntegrator).

A tiny JC bar pulled along z cracks in spall. The integrator keeps a per-GP crack normal
(``Sim.CrackN``, frozen at ``CRACK_NORMAL_FREEZE_DAMAGE``) and degrades the effective stress
(the return map sees ``d_t = 0``) only along it: ``sigma_eff - sigma = k (lam I + 2 mu n(x)n)``
with ``k >= 0`` (zero for a closed crack), on the standard and the F-bar HEX8. ``CrackN`` is
route-gated (``allocation_route.crack_normal``): the default closure does not allocate it. The
schema refuses the closure off the explicit route, with hourglass control and with an EOS
(``tests/unit/config/test_run_start_refusals_schema.py``); the factory check behind it is here.
"""

from __future__ import annotations

import gc
import os
from typing import Any

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_E, _NU, _RHO = 210.0e9, 0.30, 7850.0
_K = _E / (3.0 * (1.0 - 2.0 * _NU))
_MU = _E / (2.0 * (1.0 + _NU))
_LAM = _K - 2.0 * _MU / 3.0


def _config(
    closure: str | None, analysis: str = "explicit_dynamic", fbar: bool = False
) -> dict[str, Any]:
    pf: dict[str, Any] = {
        "pf_type": "spall",
        # Low toughness: AT1 onset at H_c = 3 Gc / (16 ell) = 375 J/m^3, reached in a few steps.
        "params": {"model": "canonical", "Gc": 1.0, "ell": 5.0e-4, "xi": 1.0, "a1": 1.0, "a2": 0.0},
    }
    if closure is not None:
        pf["deviatoric_spall_closure"] = closure
    return {
        # crack_normal is experimental: the run-level opt-in is required to select it.
        "allow_experimental": closure == "crack_normal",
        "name": "crack_normal_closure",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3}
        | ({"integration": "full", "volumetric": "fbar"} if fbar else {}),
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": analysis,
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "damage_solver",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "JohnsonCook",
                "Physical": {"rho": _RHO, "cp": 450.0, "taylor_quinney": 0.9},
                "Elastic": {"E": _E, "nu": _NU},
                "Plastic": {
                    "A": 792.0e6,
                    "B": 510.0e6,
                    "n": 0.26,
                    "C": 0.014,
                    "m": 1.03,
                    "edot0": 1.0,
                    "T_ref": 293.0,
                    "T_melt": 1793.0,
                },
                "PF_model": pf,
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "velocity", "region": "zmin", "components": ["z"], "value": -150.0},
                {"field": "velocity", "region": "zmax", "components": ["z"], "value": 150.0},
                {"field": "velocity", "region": "xmin", "components": ["x"], "value": 0.0},
                {"field": "velocity", "region": "ymin", "components": ["y"], "value": 0.0},
            ]
        },
        "solver": {
            "time": {
                "total": 1.0e-3,
                "dt": 2.0e-9,
                "n_steps": 30,
                "integrator": {"type": "central_difference"},
            },
            "mechanical": {"type": "explicit_central_diff"},
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": 1,
                "phi_solver": {"type": "fista", "rtol": 1.0e-8, "maxiter": 200},
            },
        },
        "output": {"directory": "unused", "mode": "step_count", "frequency": 1000},
        "optimization": {"ti_type": "f64"},
    }


def _manager(raw: dict[str, Any], tmp_path, monkeypatch):
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # Free the previous program's cyclic garbage before the reset (see lesson L507).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw["output"]["directory"] = str(tmp_path / "out")
    config = SimConfig(**raw)
    monkeypatch.setattr(
        MeshFactory,
        "create",
        staticmethod(
            lambda _c: hex8_box(
                (1, 1, 2),
                (0.5e-3, 0.5e-3, 1.0e-3),
                {"zmin": "z-", "zmax": "z+", "xmin": "x-", "ymin": "y-"},
            )
        ),
    )
    return UnifiedSimManager(config=config)


def _tens(v):
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


@pytest.mark.parametrize("fbar", [False, True], ids=["standard", "fbar"])
def test_crack_normal_freezes_along_the_pull_and_degrades_only_the_normal_traction(
    tmp_path, monkeypatch, fbar
):
    from ticonstit.bricks.damage_coupling import CRACK_NORMAL_FREEZE_DAMAGE

    manager = _manager(_config("crack_normal", fbar=fbar), tmp_path, monkeypatch)
    assert manager.strategy.components.fe_operators["mechanical"].integrator._crack_normal is True
    manager.run()
    sim = manager.strategy._sim
    assert manager.strategy._sim.Phi.to_numpy().max() > 10 * CRACK_NORMAL_FREEZE_DAMAGE
    n = sim.CrackN.to_numpy().reshape(-1, 3)
    s = sim.Stress.to_numpy().reshape(-1, 6)
    s_eff = sim.Stress_eff.to_numpy().reshape(-1, 6)
    frozen = np.linalg.norm(n, axis=1) > 0.5
    assert frozen.any()
    # Unit normals along the pull axis.
    np.testing.assert_allclose(np.linalg.norm(n[frozen], axis=1), 1.0, rtol=1e-12)
    assert np.all(np.abs(n[frozen, 2]) > 0.99)
    released_any = False
    for g in np.flatnonzero(frozen):
        a = _LAM * np.eye(3) + 2.0 * _MU * np.outer(n[g], n[g])
        delta = _tens(s_eff[g]) - _tens(s[g])
        k = np.sum(delta * a) / np.sum(a * a)
        # The released stress is a non-negative multiple of a(n): nothing else is degraded.
        np.testing.assert_allclose(delta, k * a, rtol=0, atol=1e-9 * np.abs(s_eff[g]).max())
        assert k >= -1e-9 * np.abs(s_eff[g]).max() / (_LAM + 2 * _MU)
        snn_eff = n[g] @ _tens(s_eff[g]) @ n[g]
        if snn_eff <= 0.0:
            assert k == pytest.approx(0.0, abs=1e-12)
        else:
            released_any = released_any or k > 0.0
            # wt in [0, 1]: the normal traction keeps a fraction of the effective one.
            snn = n[g] @ _tens(s[g]) @ n[g]
            assert -1e-9 * snn_eff <= snn <= snn_eff * (1 + 1e-12)
    assert released_any


def test_default_closure_allocates_no_crack_normal(tmp_path, monkeypatch):
    manager = _manager(_config(None), tmp_path, monkeypatch)
    assert getattr(manager.strategy._sim, "CrackN", None) is None
    assert manager.strategy.components.fe_operators["mechanical"].integrator._crack_normal is False


def test_crack_normal_route_flag():
    from tifem.Sim_managers.config.predicates import allocation_route
    from tifem.Sim_managers.config.schema import SimConfig

    assert allocation_route(SimConfig(**_config("crack_normal"))).crack_normal is True
    assert allocation_route(SimConfig(**_config("mean_stress_unilateral"))).crack_normal is False
    assert allocation_route(SimConfig(**_config(None))).crack_normal is False


def _with_crack_normal(raw):
    """A valid config of another closure, changed to ``crack_normal`` after its validation.

    The schema refuses these combinations; the operator factory refuses them again.
    """
    from tifem.Sim_managers.config.schema import SimConfig

    config = SimConfig(**raw)
    config.materials[0].PF_model.deviatoric_spall_closure = "crack_normal"
    return config


def _refused(raw, match):
    from tifem.Sim_managers.factories.operator_factory import FEOperatorFactory

    with pytest.raises(NotImplementedError, match=match):
        FEOperatorFactory.create(_with_crack_normal(raw), sim=None)


def test_the_operator_factory_refuses_crack_normal_with_hourglass_control():
    raw = _config(None)
    raw["mesh"] |= {"integration": "reduced", "hourglass_control": "deviatoric_fluctuation"}
    _refused(raw, "hourglass_control")


def test_the_operator_factory_refuses_crack_normal_with_an_eos():
    raw = _config(None)
    raw["materials"][0]["EOS"] = {"eos_type": "Gruneisen", "C0": 4570.0, "S1": 1.49, "gamma0": 1.93}
    _refused(raw, "EOS")


def test_the_operator_factory_refuses_crack_normal_off_the_explicit_route():
    from tifem.Sim_managers.config.predicates import (
        allocation_route,
        uses_crack_normal_spall_closure,
    )
    from tifem.Sim_managers.factories.operator_factory import FEOperatorFactory

    raw = _config(None, analysis="quasi_static")
    raw["solver"]["mechanical"] = {"type": "newton_krylov", "linear_solver": "cg"}
    raw["solver"]["time"] = {"total": 1.0, "dt": 0.5, "n_steps": 2}
    # A quasi-static solve has no velocity, so the bar's end velocities become displacements.
    for dbc in raw["boundary_conditions"]["dirichlet"]:
        if dbc["field"] == "velocity":
            dbc["field"] = "displacement"
            dbc["value"] = 1.0e-3 if dbc["value"] > 0 else (-1.0e-3 if dbc["value"] < 0 else 0.0)
    config = _with_crack_normal(raw)
    assert uses_crack_normal_spall_closure(config)
    # Off the explicit phase-field mechanics nothing reads it: the route gate drops CrackN.
    assert allocation_route(config).crack_normal is False
    with pytest.raises(NotImplementedError, match="crack_normal"):
        FEOperatorFactory.create(config, sim=None)


def test_crack_normal_on_hex20_releases_only_the_normal_traction(tmp_path):
    """HEX20 (2x2x2 Gauss points) carries the closure: a damaged element under axial stretch.

    The erosion-bar column (elastic JC, a phase field that never initiates by itself) gets
    phi = 1 on the nodes of its bottom element and an affine axial stretch rate; the crack
    normal freezes along z there and only the normal traction is released.
    """
    from _helpers import erosion_bar as eb

    raw = eb.config("hex20", eb.hex20_column(tmp_path / "col20.inp", 3), None)
    raw["materials"][0]["PF_model"]["deviatoric_spall_closure"] = "crack_normal"
    raw["allow_experimental"] = True
    mgr = eb.manager(raw, None, tmp_path)
    strategy = mgr.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    assert strategy._mech_op.integrator._crack_normal is True
    eb.damage_element_nodes(sim, [0])
    X = np.asarray(sim.position.to_numpy())
    v = np.zeros_like(X)
    v[:, 2] = 20.0 * X[:, 2] / X[:, 2].max()
    eb.set_velocity(strategy, sim, v, erosion=False)
    eb.run_steps(strategy, 0, 5)

    n = sim.CrackN.to_numpy()  # (NELM, nGP, 3)
    s = sim.Stress.to_numpy()
    s_eff = sim.Stress_eff.to_numpy()
    assert n.shape[1] == 8
    frozen = np.linalg.norm(n, axis=-1) > 0.5
    # The damaged element and the points of its neighbour near the shared (phi = 1) face froze,
    # along the pull; the far element did not.
    assert frozen[0].all() and frozen[1].any() and not frozen[2].any()
    assert np.all(np.abs(n[frozen][:, 2]) > 0.99)
    for e, g in zip(*np.nonzero(frozen)):
        a = _LAM * np.eye(3) + 2.0 * _MU * np.outer(n[e, g], n[e, g])
        delta = _tens(s_eff[e, g]) - _tens(s[e, g])
        k = np.sum(delta * a) / np.sum(a * a)
        np.testing.assert_allclose(delta, k * a, rtol=0, atol=1e-9 * np.abs(s_eff[e, g]).max())
        snn_eff = n[e, g] @ _tens(s_eff[e, g]) @ n[e, g]
        snn = n[e, g] @ _tens(s[e, g]) @ n[e, g]
        assert snn_eff > 0.0 and k > 0.0
        assert -1e-9 * snn_eff <= snn < snn_eff
        if e == 0:
            # phi = 1 at every node: wt is the residual stiffness, almost all of it released.
            assert snn < 1e-3 * snn_eff
    mgr = strategy = sim = None
    gc.collect()
