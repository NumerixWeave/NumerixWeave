"""The ``PFParams.model`` presets reach the explicit forward-Euler and the implicit plastic routes.

An equivalence check, not a reference: each preset card must run bit-identically to the
``canonical`` card carrying the coefficients ``ticonstit.PFF.normalize_pf_params`` derives for it
(``at2_miehe``: ``xi = 0, m = 2, a1 = 2, a2 = -1/2, a3 = 0, c_alpha = 2``; ``wu_pfczm`` linear:
``xi = 2, m = 2, a1 = 4 E Gc/(pi ell ft^2), a2 = -1/2, a3 = 0, c_alpha = pi``), with damage
growing over the run so the phase-field kernels see the coefficients.

* Explicit forward Euler: a 1 x 1 x 4 HEX8 column (explicit TL, ``MechanicalVPFIntegrator`` +
  ``ViscoplasticPFIntegrator``, ``solver_approach: explicit``) of an elastic-range Johnson-Cook
  card with a ``wu_pfczm`` spall driver, stretched by an initial velocity field.
* Implicit plastic: one quasi-static HEX8 (``FE_integrator_Disp_PF_Plastic``) of a power-law card
  with an ``at2_miehe`` shear driver, sheared past yield.
"""

from __future__ import annotations

import gc
import math
from typing import Any

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import hex8_box

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

E, NU, RHO = 210.0e9, 0.3, 7850.0
H = 0.5e-3


def _fresh_runtime():
    import taichi as ti

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN, fast_math=False)


def _build(raw: dict[str, Any], mesh, monkeypatch):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    _fresh_runtime()
    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _c: mesh))
    return UnifiedSimManager(config=SimConfig(**raw))


# --- explicit forward Euler, wu_pfczm spall -------------------------------------------------

WU = {"Gc": 50.0, "ell": 5.0e-4, "ft": 2.0e8, "kappa": 1.0e-8, "eta_d": 0.0}


def _wu_canonical() -> dict[str, Any]:
    a1 = 4.0 * E * WU["Gc"] / (math.pi * WU["ell"] * WU["ft"] ** 2)
    params = {k: v for k, v in WU.items() if k != "ft"}
    return {
        "model": "canonical",
        **params,
        "xi": 2.0,
        "m": 2.0,
        "a1": a1,
        "a2": -0.5,
        "a3": 0.0,
        "c_alpha": math.pi,
    }


def _explicit_raw(pf_params: dict[str, Any], out) -> dict[str, Any]:
    return {
        "name": "pf_family_explicit",
        # the PF-CZM card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {"file": "unused.inp", "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": "spall",
                "solver_approach": "explicit",
                "pf_viscosity": 1.0e-7,
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "JohnsonCook",
                "Physical": {"rho": RHO, "cp": 450.0, "taylor_quinney": 0.9},
                "Elastic": {"E": E, "nu": NU},
                "Plastic": {
                    "A": 1.0e13,
                    "B": 0.0,
                    "n": 1.0,
                    "C": 0.0,
                    "m": 1.0,
                    "edot0": 1.0,
                    "T_ref": 293.0,
                    "T_melt": 1.0e12,
                },
                "PF_model": {"pf_type": "spall", "params": dict(pf_params)},
            }
        ],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {"total": 1.0e-3, "dt": "auto", "cfl_factor": 0.5},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {
            "directory": str(out),
            "mode": "step_count",
            "frequency": 10**9,
            "fields": [],
        },
        "optimization": {"ti_type": "f64"},
    }


def _run_explicit(pf_params, tmp_path, monkeypatch, steps=60):
    mesh = hex8_box((1, 1, 4), (H, H, 4 * H), {})
    manager = _build(_explicit_raw(pf_params, tmp_path / "out"), mesh, monkeypatch)
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    # Uniaxial stretch rate 2e4 1/s about the column mid-height.
    xyz = sim.XYZ.to_numpy() if hasattr(sim, "XYZ") else mesh.XYZnp
    v = np.zeros_like(mesh.XYZnp)
    v[:, 2] = 2.0e4 * (xyz[:, 2] - 2.0 * H)
    sim.Velocity.from_numpy(v)
    sim.Velocity0.from_numpy(v)
    for k in range(steps):
        strategy._step_count = k + 1
        result = strategy._step()
        strategy._time = result.time
    params = strategy._components.fe_operators["phase_field"].integrator._constitutive.PF_Spall
    return (
        {k: float(getattr(params.Params, k)) for k in ("xi", "m", "a1", "a2", "a3", "c_alpha")},
        sim.Phi.to_numpy().copy(),
        sim.Stress.to_numpy().copy(),
        float(strategy._time),
    )


def test_wu_preset_equals_canonical_on_explicit_forward_euler(tmp_path, monkeypatch):
    preset = _run_explicit({"model": "wu_pfczm", **WU}, tmp_path / "preset", monkeypatch)
    canonical = _run_explicit(_wu_canonical(), tmp_path / "canonical", monkeypatch)
    assert preset[0] == canonical[0]
    assert preset[1].max() > 1.0e-3  # the damage grew, so the PF kernels read the law
    np.testing.assert_array_equal(preset[1], canonical[1])
    np.testing.assert_array_equal(preset[2], canonical[2])
    assert preset[3] == canonical[3]


# --- implicit plastic, at2_miehe shear -----------------------------------------------------

AT2 = {"Gc": 2.0e2, "ell": 5.0e-4, "kappa": 1.0e-8, "eta_d": 0.0}
AT2_CANONICAL = {
    "model": "canonical",
    **AT2,
    "xi": 0.0,
    "m": 2.0,
    "a1": 2.0,
    "a2": -0.5,
    "a3": 0.0,
    "c_alpha": 2.0,
}


def _plastic_raw(pf_params: dict[str, Any], out) -> dict[str, Any]:
    return {
        "name": "pf_family_plastic",
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "asb",
                "solver_approach": "damage_solver",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "PowerLawSimp",
                "Elastic": {"E": E, "nu": NU, "rho": RHO},
                "Plastic": {"sigma0": 2.5e8, "K": 1.0e8, "n": 0.5},
                "Thermal": {"specific_heat": 460.0, "QT_factor": 0.0},
                "PF_model": {
                    "pf_type": "asb",
                    "params": {**pf_params, "drive": {"elastic": True, "plastic": True}},
                },
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "zmin", "value": 0.0},
                {"field": "displacement", "region": "zmax", "components": ["z"], "value": 0.0},
                {
                    "field": "displacement",
                    "region": "zmax",
                    "components": ["x"],
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": 2.0e-5,
                        "t_start": 0.0,
                        "t_end": 1.0,
                    },
                },
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": 0.125, "n_steps": 8},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-10,
                "atol": 1.0e-12,
            },
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": 5,
                "phi_solver": {"type": "fista", "rtol": 1.0e-10, "maxiter": 500},
            },
        },
        "output": {"directory": str(out), "mode": "step_count", "frequency": 1000},
        "optimization": {"ti_type": "f64"},
    }


def _run_plastic(pf_params, tmp_path, monkeypatch):
    mesh = hex8_box((1, 1, 1), (1.0e-3, 1.0e-3, 1.0e-3), {"zmin": "z-", "zmax": "z+"})
    manager = _build(_plastic_raw(pf_params, tmp_path / "out"), mesh, monkeypatch)
    manager.run()
    sim = manager.strategy._sim
    pf = manager.strategy._pf_op.integrator._constitutive.PF_ASB
    return (
        {k: float(getattr(pf.Params, k)) for k in ("xi", "m", "a1", "a2", "a3", "c_alpha")},
        sim.Phi.to_numpy().copy(),
        sim.Stress.to_numpy().copy(),
        sim.PEEQ.to_numpy().copy(),
    )


def test_at2_preset_equals_canonical_on_implicit_plastic(tmp_path, monkeypatch):
    preset = _run_plastic({"model": "at2_miehe", **AT2}, tmp_path / "preset", monkeypatch)
    canonical = _run_plastic(AT2_CANONICAL, tmp_path / "canonical", monkeypatch)
    assert preset[0] == canonical[0]
    assert preset[1].max() > 1.0e-3 and preset[3].max() > 0.0  # damaged and yielded
    for a, b in zip(preset[1:], canonical[1:], strict=True):
        np.testing.assert_array_equal(a, b)
