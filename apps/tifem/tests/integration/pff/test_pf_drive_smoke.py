"""PF drive smoke matrix on a tiny TL bar: {shear, spall} x {EOS off, on} x {plastic
off, on}. A few explicit steps of a two-sided pull (quasi-static for the elastic material, which
has no explicit PF route) load the bar in tension and shear; the drive the PF
residual assembles (``drive_at_gp``) must be finite and equal the configured formula at every GP.
EOS without plasticity is not a valid material, so that cell checks the validation error.
"""

from __future__ import annotations

import copy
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
_EOS = {"C0": 4570.0, "S1": 1.49, "gamma0": 1.67}
_K_VOL = _RHO * _EOS["C0"] ** 2
_CHI = 0.9
_A = 792.0e6
# High Gc keeps both damage fields at zero over the window, so g(d) = 1 and the drive is
# the undamaged formula.
_PF_SHEAR = {"model": "canonical", "Gc": 1.0e9, "ell": 5.0e-4, "xi": 1.0, "a1": 1.0, "a2": 0.0}
_PF_SPALL = {"model": "canonical", "Gc": 1.0e9, "ell": 5.0e-4, "xi": 1.0, "a1": 1.0, "a2": 0.0}


def _material(plastic: bool, eos: bool, pf: dict[str, Any]) -> dict[str, Any]:
    mat: dict[str, Any] = {
        "id": 0,
        "regions": [0],
        "type": "JohnsonCook" if plastic else "Elastic",
        "Physical": {"rho": _RHO, "cp": 450.0, "taylor_quinney": _CHI},
        "Elastic": {"E": _E, "nu": _NU},
        "PF_model": pf,
    }
    if plastic:
        mat["Plastic"] = {
            "A": _A,
            "B": 510.0e6,
            "n": 0.26,
            "C": 0.014,
            "m": 1.03,
            "edot0": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        }
    if eos:
        mat["EOS"] = dict(_EOS)
    return mat


def _config(driver: str, plastic: bool, eos: bool, spall_drive=None) -> dict[str, Any]:
    pf_type = "asb" if driver == "shear" else "spall"
    params = copy.deepcopy(_PF_SHEAR if driver == "shear" else _PF_SPALL)
    if spall_drive is not None:
        params["drive"] = spall_drive
    raw = {
        "name": f"pf_drive_smoke_{driver}",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": pf_type,
                "solver_approach": "damage_solver",
            },
        },
        "materials": [_material(plastic, eos, {"pf_type": pf_type, "params": params})],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "velocity", "region": "zmin", "components": ["z"], "value": -150.0},
                {"field": "velocity", "region": "zmax", "components": ["z"], "value": 150.0},
                {"field": "velocity", "region": "xmin", "components": ["x"], "value": 0.0},
            ]
        },
        "solver": {
            "time": {
                "total": 1.0e-3,
                "dt": 2.0e-9,
                "n_steps": 12,
                "integrator": {"type": "central_difference"},
            },
            "mechanical": {"type": "explicit_central_diff"},
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": 1,
                "phi_solver": {"type": "fista", "rtol": 1.0e-6, "maxiter": 50},
            },
        },
        "output": {"directory": "unused", "mode": "step_count", "frequency": 1000},
        "optimization": {"ti_type": "f64"},
    }
    if not plastic:
        # An elastic material has no explicit PF route (the VPF integrator is plastic-only):
        # pull it quasi-statically instead.
        raw["physics"]["mechanics"]["analysis_type"] = "quasi_static"
        raw["boundary_conditions"]["dirichlet"] = [
            {"field": "displacement", "region": "zmin", "components": ["z"], "value": 0.0},
            {"field": "displacement", "region": "xmin", "components": ["x"], "value": 0.0},
            {"field": "displacement", "region": "ymin", "components": ["y"], "value": 0.0},
            {
                "field": "displacement",
                "region": "zmax",
                "components": ["z", "x"],
                "value": {
                    "type": "ramp",
                    "start": 0.0,
                    "end": 2.0e-6,
                    "t_start": 0.0,
                    "t_end": 1.0,
                },
            },
        ]
        raw["solver"]["time"] = {"total": 1.0, "dt": 0.5, "n_steps": 2}
        raw["solver"]["mechanical"] = {
            "type": "newton_krylov",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1.0e-10,
        }
    return raw


def _quasi_static(raw: dict[str, Any]) -> dict[str, Any]:
    """The explicit plastic config as a quasi-static one; its face velocities become held faces
    (a quasi-static solve has no velocity, so the schema refuses velocity entries)."""
    raw["physics"]["mechanics"]["analysis_type"] = "quasi_static"
    raw["solver"]["mechanical"] = {"type": "newton_krylov", "linear_solver": "cg"}
    raw["solver"]["time"] = {"total": 1.0, "dt": 0.5, "n_steps": 2}
    raw["boundary_conditions"]["dirichlet"] = [
        {**dbc, "field": "displacement", "value": 0.0}
        for dbc in raw["boundary_conditions"]["dirichlet"]
    ]
    return raw


def _run(raw: dict[str, Any], tmp_path, monkeypatch):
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
    manager = UnifiedSimManager(config=config)
    manager.run()
    sim = manager.strategy._sim
    pf = manager.strategy._pf_op.integrator
    H = ti.field(ti.f64, shape=(sim.NELM, sim.element.nGP))
    pf.drive_at_gp(H)
    return sim, H.to_numpy()


def _ln_j(sim) -> np.ndarray:
    """ln J from the stored Green-Lagrange strain: J^2 = det(I + 2E)."""
    E = sim.Strain.to_numpy()
    out = np.empty(E.shape[:2])
    for e in range(E.shape[0]):
        for g in range(E.shape[1]):
            xx, yy, zz, xy, xz, yz = E[e, g]
            Emat = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            out[e, g] = 0.5 * np.log(np.linalg.det(np.eye(3) + 2.0 * Emat))
    return out


def _dev_energy(sim) -> np.ndarray:
    s = sim.Stress.to_numpy()
    p = s[..., :3].mean(axis=-1, keepdims=True)
    dev = s.copy()
    dev[..., :3] -= p
    sq = (dev[..., :3] ** 2).sum(-1) + 2.0 * (dev[..., 3:] ** 2).sum(-1)
    return sq / (4.0 * _MU)


_CASES = [
    # (driver, plastic, eos, spall_drive)
    ("shear", False, False, None),
    ("shear", True, False, None),
    ("shear", True, True, None),
    ("spall", False, False, None),
    ("spall", True, False, None),
    ("spall", True, True, None),  # EOS + plasticity: eos_energy defaults to full
    ("spall", True, True, {"eos_energy": "full"}),
    ("spall", True, True, {"eos_energy": "cold"}),
]


@pytest.mark.parametrize(("driver", "plastic", "eos", "spall_drive"), _CASES)
def test_drive_matches_formula(driver, plastic, eos, spall_drive, tmp_path, monkeypatch):
    sim, H = _run(_config(driver, plastic, eos, spall_drive), tmp_path, monkeypatch)
    assert np.all(np.isfinite(H))
    assert np.max(np.abs(sim.Phi.to_numpy())) == 0.0  # g(d) = 1 over the window
    if driver == "shear":
        if plastic:
            W = sim.W_p_dev.to_numpy()
            peeq = sim.PEEQ.to_numpy()
            assert np.max(peeq) > 0.0, "the pull must yield the bar"
            np.testing.assert_allclose(H, (1.0 - _CHI) * W, rtol=1e-12, atol=0.0)
            # W_p,dev = int J sigma_y,eff d eps_p >= ~A peeq where the bar yielded
            yielded = peeq > 0.0
            assert np.all(W[yielded] >= 0.9 * _A * peeq[yielded])
            assert np.all(W[~yielded] == 0.0)
        else:
            np.testing.assert_allclose(H, _dev_energy(sim), rtol=1e-10, atol=0.0)
    else:
        lnJ = _ln_j(sim)
        assert np.max(lnJ) > 0.0, "the pull must put the bar in tension"
        x = np.maximum(lnJ, 0.0)
        if not eos:
            np.testing.assert_allclose(H, 0.5 * _K * x**2, rtol=1e-8, atol=1e-6)
        elif spall_drive == {"eos_energy": "cold"}:
            np.testing.assert_allclose(H, _K_VOL * (x + np.exp(-x) - 1.0), rtol=1e-8, atol=1e-6)
        else:
            np.testing.assert_allclose(H, sim.psi_vol_eos_full.to_numpy(), rtol=1e-14, atol=0.0)
            # monotone tensile loading: the path sum stays near the cold closed form, lowered
            # by the thermal pressure of the dissipated plastic work
            cold = _K_VOL * (x + np.exp(-x) - 1.0)
            assert np.all(cold * (1.0 + 1e-3) + 1e-6 >= H)
            assert np.max(H) > 0.5 * np.max(cold)


def test_eos_without_plasticity_is_rejected():
    from pydantic import ValidationError

    from tifem.Sim_managers.config.schema import SimConfig

    with pytest.raises(ValidationError, match="EOS requires a Plastic model"):
        SimConfig(**_config("spall", False, True))


@pytest.mark.parametrize(
    ("driver", "plastic", "drive", "match"),
    [
        ("spall", True, {"plastic": True}, "pressure-dependent plasticity"),
        ("shear", False, {"plastic": True}, "needs a plasticity model"),
        ("spall", False, {"elastic": False}, "leaves no drive term"),
    ],
)
def test_drive_validation_errors(driver, plastic, drive, match):
    from pydantic import ValidationError

    from tifem.Sim_managers.config.schema import SimConfig

    raw = _config(driver, plastic, False)
    raw["materials"][0]["PF_model"]["params"]["drive"] = drive
    with pytest.raises(ValidationError, match=match):
        SimConfig(**raw)


@pytest.mark.parametrize("drive", [None, {"eos_energy": "full"}, {}])
def test_state_drive_terms_are_accepted_on_the_implicit_route(drive):
    """The implicit plastic PF integrator accumulates W_p / the EOS path integral too.

    ``{}`` is the spall drive with the default ``eos_energy`` (``full`` with EOS + plasticity).
    """
    from tifem.Sim_managers.config.predicates import pf_drive_field_names
    from tifem.Sim_managers.config.schema import SimConfig

    raw = _quasi_static(
        _config("shear" if drive is None else "spall", True, drive is not None, drive or None)
    )
    config = SimConfig(**raw)
    assert pf_drive_field_names(config) == (
        {"W_p_dev"} if drive is None else {"psi_vol_eos_full", "E_int_eos"}
    )


def test_full_eos_drive_needs_an_accumulating_mechanics():
    """The default ``full`` EOS drive is refused on mechanics without the path-integral pass."""
    from tifem.FE_integrators.FE_integrator_Disp_PF_Elastic import (
        MechanicalPFIntegrator as ElasticPF,
    )
    from tifem.FE_integrators.FE_integrator_Disp_PF_Plastic import (
        MechanicalPFIntegrator as PlasticPF,
    )
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.operator_factory import _check_eos_drive_route

    def config(drive):
        return SimConfig(**_quasi_static(_config("spall", True, True, drive)))

    default = config(None)
    _check_eos_drive_route(default, "disp_pf", PlasticPF)
    with pytest.raises(NotImplementedError, match="eos_energy: cold"):
        _check_eos_drive_route(default, "disp_pf", ElasticPF)
    _check_eos_drive_route(config({"eos_energy": "cold"}), "disp_pf", ElasticPF)
