"""The explicit PF route returns the Mie-Grueneisen pressure (Zhang 2023 eqs. 29-32).

One HEX8 element in uniaxial strain along z, one ``Calc_Inner_Force`` pass of the explicit VPF
integrator from rest: at every GP the mean stress is minus the EOS pressure of the kinematic
``J`` (``det F`` on TL, ``exp(tr eps)`` on small strain) and the end-of-step internal energy
``E_int_eos``; a damaged GP degrades the tensile pressure by the spall factor but not the
compressive one; a yielding step heats ``E_int_eos`` by ``chi J sigma_y d eps_p``.
"""

import gc
import os
from typing import Any

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_RHO, _E, _NU = 7900.0, 183.04e9, 0.28
_G = _E / (2.0 * (1.0 + _NU))
_EOS = {"C0": 4570.0, "S1": 1.48, "gamma0": 1.75, "a": 0.0}  # SS304L, Zhang 2023 Table 1
_CHI = 0.9
_A = 300.0e6  # perfectly plastic Johnson-Cook (B = C = 0, no thermal softening)
_DT = 1.0e-9


def _pressure(chi: float, energy: float) -> float:
    """Zhang 2023 eqs. 29-30 with alpha = 0."""
    beta = 1.0
    if chi > 0.0:
        g0, s1 = _EOS["gamma0"], _EOS["S1"]
        beta = (1.0 + (1.0 - 0.5 * g0) * chi) / (1.0 - (s1 - 1.0) * chi) ** 2
    return beta * _RHO * _EOS["C0"] ** 2 * chi + _EOS["gamma0"] * energy


def _config(formulation: str) -> dict[str, Any]:
    return {
        "name": "explicit_eos_stress",
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": formulation,
                "analysis_type": "explicit_dynamic",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "explicit",
                "pf_viscosity": 1.0e-8,
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "JohnsonCook",
                "Physical": {"rho": _RHO, "cp": 500.0, "taylor_quinney": _CHI},
                "Elastic": {"E": _E, "nu": _NU},
                "Plastic": {
                    "A": _A,
                    "B": 0.0,
                    "n": 1.0,
                    "C": 0.0,
                    "m": 1.0,
                    "edot0": 1.0,
                    "T_ref": 293.0,
                    "T_melt": 1.0e12,
                },
                "EOS": dict(_EOS),
                "PF_model": {
                    "pf_type": "spall",
                    "params": {
                        "model": "zhang_spall_pfczm",
                        "Gf": 1000.0,
                        "ft": 2.0e9,
                        "b": 1.0e-5,
                        "volumetric_tangent": "eos",
                        "drive": {"eos_energy": "full"},
                    },
                },
            }
        ],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {"total": 1.0e-6, "dt": _DT, "integrator": {"type": "central_difference"}},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": "unused", "mode": "step_count", "frequency": 1000},
        "optimization": {"ti_type": "f64"},
    }


@pytest.fixture(scope="module", params=["total_lagrangian", "small_strain"])
def element(request, tmp_path_factory):
    """``(sim, integrator, formulation)`` for one element; ``Phi`` and the state are set per test."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # Free the previous program's cyclic garbage before the reset (see lesson L507).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw = _config(request.param)
    raw["output"]["directory"] = str(tmp_path_factory.mktemp("eos") / "out")
    mesh = hex8_box((1, 1, 1), (1.0e-4, 1.0e-4, 1.0e-4), {"zmin": "z-"})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MeshFactory, "create", staticmethod(lambda _c: mesh))
        manager = UnifiedSimManager(config=SimConfig(**raw))
    manager.dt = _DT
    integrator = manager.strategy.components.fe_operators["mechanical"].integrator
    assert integrator._eos_stress
    yield manager, integrator, request.param, mesh.XYZnp
    del manager, integrator
    gc.collect()


def _pass(element, eps_z: float, phi: float = 0.0, E_n: float = 0.0):
    """One mechanics pass from rest to ``u_z = eps_z z``; returns ``(stress, E, peeq, J)``."""
    sim, integrator, formulation, xyz = element
    u = np.zeros_like(xyz)
    u[:, 2] = eps_z * xyz[:, 2]
    sim.Displacement.from_numpy(u)
    sim.Displacement0.fill(0.0)
    # Stress0 / Strain0 exist only on the small-strain route (allocation_route).
    for name in ("Stress", "Stress0", "Stress_eff", "Stress_eff0", "Strain", "Strain0", "PEEQ"):
        if hasattr(sim, name):
            getattr(sim, name).fill(0.0)
    sim.El_Temp.fill(293.0)
    sim.E_int_eos.fill(E_n)
    sim.psi_vol_eos_full.fill(0.0)
    sim.Phi.fill(phi)
    sim.Force.fill(0.0)
    integrator.Calc_Inner_Force()
    J = 1.0 + eps_z if formulation == "total_lagrangian" else float(np.exp(eps_z))
    return sim.Stress.to_numpy(), sim.E_int_eos.to_numpy(), sim.PEEQ.to_numpy(), J


@pytest.mark.parametrize("eps_z", [-3.0e-4, 3.0e-4], ids=["compression", "tension"])
def test_mean_stress_is_the_gruneisen_pressure(element, eps_z):
    stress, E, peeq, J = _pass(element, eps_z)
    assert np.all(peeq == 0.0) and np.all(E == 0.0)
    p_ref = _pressure(1.0 / J - 1.0, 0.0)
    np.testing.assert_allclose(-stress[..., :3].mean(axis=-1), p_ref, rtol=1e-10)
    # Elastic deviator 2 G dev(eps) (TL: Hughes-Winget mid-point increment eps/(1 + eps/2)).
    inc = eps_z / (1.0 + 0.5 * eps_z) if element[2] == "total_lagrangian" else eps_z
    s_zz = stress[..., 2] + p_ref
    np.testing.assert_allclose(s_zz, 4.0 / 3.0 * _G * inc, rtol=1e-8)


def test_spall_damage_degrades_tension_only(element):
    sim = element[0]
    for eps_z in (-3.0e-4, 3.0e-4):
        intact, *_ = _pass(element, eps_z)
        damaged, *_ = _pass(element, eps_z, phi=0.5)
        wt = _wt(sim, 0.5)
        p = -intact[..., :3].mean(axis=-1)
        h = damaged[..., :3].mean(axis=-1)
        expected = -wt * p if eps_z > 0.0 else -p
        assert 0.0 < wt < 1.0
        np.testing.assert_allclose(h, expected, rtol=1e-10)


def test_yielding_heats_the_eos_internal_energy(element):
    E_n = 5.0e6
    stress, E, peeq, J = _pass(element, -8.0e-3, E_n=E_n)
    assert np.all(peeq > 0.0)
    np.testing.assert_allclose(E - E_n, _CHI * J * _A * peeq, rtol=1e-10)
    np.testing.assert_allclose(
        -stress[..., :3].mean(axis=-1), _pressure(1.0 / J - 1.0, E), rtol=1e-10
    )


def _wt(sim, d: float) -> float:
    import taichi as ti

    pf = sim.Constit.PF_Spall

    @ti.kernel
    def degradation(x: ti.f64) -> ti.f64:
        return pf.degradation(x)

    return float(degradation(d))
