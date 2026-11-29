"""One HEX8 cube pulled along z, for material cards that name a generated plasticity law.

The cube sits on three symmetry planes (``ux = 0`` on x-, ``uy = 0`` on y-, ``uz = 0`` on z-)
and its top face is driven along z; the lateral faces are free. Every state the elements can
reach is homogeneous: a linear displacement field is exact in HEX8, and under these conditions
the nodal forces of a homogeneous stress are equal on each face, quasi-statically and with a
lumped mass. The strain is therefore read from three nodal displacements, independently of
the code under test, and fed to an independent NumPy J2 radial return.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import brentq

from _helpers.tiny_hex8_mesh import hex8_box

EDGE = 1.0e-3  # cube edge [m]
E_YOUNG = 200.0e9  # [Pa]
NU = 0.3
RHO = 7800.0  # [kg/m^3]
LAME = E_YOUNG * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
MU = E_YOUNG / (2.0 * (1.0 + NU))

#: The return map accepts ``|g| <= 1e-6 R`` (``EVP_Uni`` default ``tol_res``), so stresses and
#: plastic strains match the exact radial return to this relative budget, not to round-off.
RETURN_MAP_RTOL = 2.0e-6

# Node indices of the 1 x 1 x 1 box: x+ (bottom), y+ (bottom) and z+ corners.
_NODE_X = 1
_NODE_Y = 2
_NODE_Z = 4


def card(
    law: str, plastic: dict[str, float], *, cp: float = 460.0, taylor_quinney: float = 0.0
) -> dict[str, Any]:
    """Material card for ``law`` with isotropic elasticity; no heating unless asked."""
    return {
        "id": 0,
        "regions": [0],
        "type": law,
        "Elastic": {"E": E_YOUNG, "nu": NU},
        "Physical": {"rho": RHO, "cp": cp, "taylor_quinney": taylor_quinney},
        "Plastic": dict(plastic),
    }


def quasi_static_config(
    tmp_path,
    material: dict,
    *,
    formulation: str,
    top_strain: float,
    steps: int,
    analysis: str = "quasi_static",
    total: float = 1.0,
):
    """Newton-solved pull of the top face to ``top_strain`` in ``steps`` equal steps.

    ``analysis`` is ``quasi_static`` or ``implicit_dynamic`` (Newmark average acceleration over
    ``total`` seconds).
    """
    return {
        "name": "generated_law_cube_qs",
        "mesh": {
            "file": str(tmp_path / "unused.inp"),
            "element_type": "hex8",
            "integration": "full",
        },
        "physics": {"mechanics": {"formulation": formulation, "analysis_type": analysis}},
        "materials": [material],
        "boundary_conditions": {
            "dirichlet": [
                *_symmetry(),
                {
                    "field": "displacement",
                    "region": "top",
                    "components": ["z"],
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": top_strain * EDGE,
                        "t_start": 0.0,
                        "t_end": total,
                    },
                },
            ]
        },
        "solver": {
            "time": {
                "total": total,
                "dt": total / steps,
                "n_steps": steps,
                **(
                    {"integrator": {"type": "newmark_average_accel"}}
                    if analysis == "implicit_dynamic"
                    else {}
                ),
            },
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-11,
                "atol": 1.0e-14,
                "maxiter": 50,
            },
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 10**9, "fields": []},
        "optimization": {"ti_type": "f64"},
    }


def explicit_config(
    tmp_path, material: dict, *, formulation: str, velocity: float, dt: float, steps: int
):
    """Explicit central-difference pull of the top face at a constant ``velocity`` [m/s]."""
    return {
        "name": "generated_law_cube_explicit",
        "mesh": {
            "file": str(tmp_path / "unused.inp"),
            "element_type": "hex8",
            "integration": "full",
        },
        "physics": {"mechanics": {"formulation": formulation, "analysis_type": "explicit_dynamic"}},
        "materials": [material],
        "boundary_conditions": {
            "dirichlet": [
                *_symmetry(),
                {"field": "velocity", "region": "top", "components": ["z"], "value": velocity},
            ]
        },
        "solver": {
            "time": {
                "total": dt * steps,
                "dt": dt,
                "n_steps": steps,
                "integrator": {"type": "central_difference"},
            },
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 10**9, "fields": []},
        "optimization": {"ti_type": "f64"},
    }


def _symmetry() -> list[dict]:
    return [
        {"field": "displacement", "region": "x0", "components": ["x"], "value": 0.0},
        {"field": "displacement", "region": "y0", "components": ["y"], "value": 0.0},
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
    ]


def build_manager(raw: dict) -> Any:
    """``UnifiedSimManager`` for ``raw`` on the in-memory cube."""
    import pytest

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = hex8_box(
        (1, 1, 1),
        (EDGE, EDGE, EDGE),
        {"x0": "x-", "y0": "y-", "z0": "z-", "top": "z+"},
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MeshFactory, "create", staticmethod(lambda _config: mesh))
        return UnifiedSimManager(config=SimConfig(**raw))


def run(manager: Any, steps: int) -> dict[str, np.ndarray]:
    """Advance ``steps`` steps; return per-step strain, stress, PEEQ and GP temperature.

    ``strain`` (steps, 3) is the normal strain read from the nodal displacements; ``stress``
    (steps, nGP, 6) and ``peeq`` (steps, nGP) are the element 0 Gauss-point values.
    """
    strategy = manager.strategy
    strategy.initialize()
    strain, stress, peeq, temperature = [], [], [], []
    for step in range(steps):
        result = strategy._advance_execution_step(step)
        strategy._time = result.time
        assert result.converged, (step, result)
        u = manager.Displacement.to_numpy()
        strain.append([u[_NODE_X, 0] / EDGE, u[_NODE_Y, 1] / EDGE, u[_NODE_Z, 2] / EDGE])
        stress.append(manager.Stress.to_numpy()[0].copy())
        peeq.append(manager.PEEQ.to_numpy()[0].copy())
        temperature.append(manager.El_Temp.to_numpy()[0].copy())
    return {
        "strain": np.asarray(strain),
        "stress": np.asarray(stress),
        "peeq": np.asarray(peeq),
        "temperature": np.asarray(temperature),
    }


def radial_return(
    strains: np.ndarray, flow_stress: Callable[[float], float]
) -> tuple[np.ndarray, np.ndarray]:
    """Small-strain isotropic J2 radial return along a normal-strain path, without heating.

    ``strains`` (n, 3) are total normal strains (no shear). ``flow_stress(p)`` is the static
    flow stress. Returns the normal stresses (n, 3) and the accumulated plastic strain (n,).
    """
    stresses, plastic, _temperature = adiabatic_radial_return(
        strains, lambda p, _rate, _t: flow_stress(p), dt=1.0, initial_temperature=0.0
    )
    return stresses, plastic


def adiabatic_radial_return(
    strains: np.ndarray,
    flow_stress: Callable[[float, float, float], float],
    *,
    dt: float,
    initial_temperature: float,
    heat_per_work: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Small-strain J2 radial return with adiabatic Taylor-Quinney heating.

    ``flow_stress(p, edot, T)`` is the full flow stress at the end-of-step plastic strain
    ``p``, plastic strain rate ``edot = dp / dt`` and temperature ``T``. As in ``EVP_Uni``,
    each step's return is solved at the start-of-step temperature ``T_n`` (backward Euler in
    ``p``, explicit in ``T``), and the temperature then rises by
    ``heat_per_work * dp * q_final`` with ``heat_per_work = QT / (rho cp)`` and ``q_final`` the
    end-of-step von Mises stress. The elastic check uses ``flow_stress(p_n, 0, T_n)``. Returns
    normal stresses (n, 3), accumulated plastic strain (n,) and temperature (n,). The return is
    exact for this proportional path; ``[0, q_trial / (3 mu)]`` brackets the increment.
    """
    eps_p = np.zeros(3)
    p = 0.0
    temperature = initial_temperature
    stresses, plastic, temperatures = [], [], []
    for eps in strains:
        elastic = np.asarray(eps, dtype=float) - eps_p
        trial = LAME * elastic.sum() + 2.0 * MU * elastic
        dev = trial - trial.mean()
        q = math.sqrt(1.5 * float(dev @ dev))
        if q > flow_stress(p, 0.0, temperature):
            t_n, p_n = temperature, p
            dp = brentq(
                lambda x: q - 3.0 * MU * x - flow_stress(p_n + x, x / dt, t_n),
                0.0,
                q / (3.0 * MU),
                xtol=1.0e-22,
                rtol=4.0 * np.finfo(float).eps,
                maxiter=500,
            )
            direction = 1.5 * dev / q
            eps_p = eps_p + dp * direction
            p += dp
            trial = trial - 2.0 * MU * dp * direction
            temperature += heat_per_work * dp * (q - 3.0 * MU * dp)
        stresses.append(trial)
        plastic.append(p)
        temperatures.append(temperature)
    return np.asarray(stresses), np.asarray(plastic), np.asarray(temperatures)
