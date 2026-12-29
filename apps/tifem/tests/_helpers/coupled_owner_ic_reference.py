"""Independent prescribed-strain and Fourier reference for owner initial temperatures.

Two 1 mm HEX8 cells (owners 7 and 101) in uniaxial strain, five steps of ``dt = 0.01 s``.
Each Gauss point runs its own scalar PowerLaw radial return; the plastic heat feeds a
three-node backward-Euler Fourier bar. Nothing here calls the solver. ``uniform`` starts both
owners at 293.15 K, ``regional`` at 293.15 K and 500 K.

Run ``python -m _helpers.coupled_owner_ic_reference`` from ``apps/tifem/tests``; the output
is ``fixtures/material_domain_thermal/references/coupled_owner_ic_reference.json``.
"""

import json

import numpy as np
from scipy.optimize import brentq

DT = 0.01
STEPS = 5
MU = 200e9 / (2 * 1.3)
LENGTH = 1.0e-3
AREA = LENGTH**2
VOLUME = LENGTH * AREA
C_OWNER = np.array([7850.0 * 460.0, 7900.0 * 530.0]) * VOLUME
K_OWNER = np.array([45.0, 11.0]) * AREA / LENGTH
CHI = np.array([0.35, 0.85])
SIGMA0 = np.array([330e6, 450e6])
EPS0, N_HARD, EDOT0, M_RATE, T_MELT = 1.0e-3, 0.3, 1.0, 0.02, 1793.0
# Linear shape functions at the two Gauss abscissae along the bar.
N = np.array(
    [
        [0.5 + 1 / (2 * np.sqrt(3)), 0.5 - 1 / (2 * np.sqrt(3))],
        [0.5 - 1 / (2 * np.sqrt(3)), 0.5 + 1 / (2 * np.sqrt(3))],
    ]
)
C = np.array([C_OWNER[0], C_OWNER.sum(), C_OWNER[1]]) / 2.0
K = np.zeros((3, 3))
for _element in range(2):
    _pair = np.s_[_element : _element + 2]
    K[_pair, _pair] += K_OWNER[_element] * np.array([[1.0, -1.0], [-1.0, 1.0]])
A = np.diag(C) + DT * K
# Uniaxial strain ramps to 0.04 at t = 6 dt, so each step adds 0.04 / 6.
STRAIN_INCREMENT = 0.04 / 6


def flow(element, p_old, dp, T):
    """PowerLaw flow stress: hardening, linear thermal softening and the rate factor.

    The rate factor is ``(1 + edot/edot0)^m``, clamped to ``[1, 1e8]`` as EVP_Uni does.
    """
    hardening = SIGMA0[element] * (1.0 + (p_old + dp) / EPS0) ** N_HARD
    thermal = 1.0 - np.clip(T / T_MELT, 0.0, 1.0)
    rate = np.clip((1.0 + max(dp / DT, 0.0) / EDOT0) ** M_RATE, 1.0, 1.0e8)
    return hardening * thermal * rate


def march(card_temperature):
    left, right = card_temperature
    nodal = np.array([left, C_OWNER @ card_temperature / C_OWNER.sum(), right])
    total_heat = float(C_OWNER @ card_temperature)
    assert abs(C @ nodal - total_heat) < 1.0e-14
    initial = nodal.copy()
    p = np.zeros((2, 2))
    vm = np.zeros_like(p)
    histories = []
    for _ in range(STEPS):
        trial = vm + 2 * MU * STRAIN_INCREMENT
        at_gp = np.stack([N @ nodal[i : i + 2] for i in range(2)])
        power = np.zeros_like(p)
        rhs = np.zeros(3)
        for e in range(2):
            for j in range(2):

                def residual(dp, e=e, j=j):
                    return trial[e, j] - 3 * MU * dp - flow(e, p[e, j], dp, at_gp[e, j])

                delta = (
                    brentq(residual, 0.0, trial[e, j] / (3 * MU), xtol=1e-16)
                    if residual(0.0) > 0.0
                    else 0.0
                )
                vm[e, j] = trial[e, j] - 3 * MU * delta
                p[e, j] += delta
                power[e, j] = CHI[e] * vm[e, j] * delta / DT
            rhs[e : e + 2] += N.T @ power[e] * VOLUME / 2.0
        nodal = np.linalg.solve(A, C * nodal + DT * rhs)
        heat = power.sum(axis=1) * VOLUME / 2.0 * DT
        total_heat += float(heat.sum())
        assert abs(C @ nodal - total_heat) < 1.0e-14
        histories.append(
            {
                "mechanical_T_in_gp_K": at_gp.tolist(),
                "equivalent_stress_Pa": vm.tolist(),
                "plastic_eq_strain": p.tolist(),
                "nodal_temperature_K": nodal.tolist(),
                "generated_owner_heat_J": heat.tolist(),
                "sensible_heat_J": float(C @ nodal),
            }
        )
    return {
        "initial_nodal_K": initial.tolist(),
        "initial_sensible_heat_J": float(C @ initial),
        "steps": histories,
    }


def solve_reference():
    return {
        "reference_uniform": march(np.array([293.15, 293.15])),
        "reference_regional": march(np.array([293.15, 500.0])),
    }


if __name__ == "__main__":
    print(json.dumps(solve_reference(), indent=2))
