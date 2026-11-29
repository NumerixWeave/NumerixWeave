"""Independent HEX8 Newmark and Fourier trajectory for one free displacement DOF."""

import json
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq

from _helpers.powerlaw_reference import advance_powerlaw, initial_state

SIDE = 1e-3
DT = 1e-5
STEPS = 5
BETA = 0.25
GAMMA = 0.5
INITIAL_K = 293.15
END_U = 4e-5
OWNERS = [7, 101, 7]
VOLUME = SIDE**3
REFERENCE_NODES = np.asarray(list(product(range(4), range(2), range(2)))) * SIDE
POINTS = np.asarray(list(product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3)))
FREE = int(np.flatnonzero(np.all(REFERENCE_NODES == [SIDE, 0.0, SIDE], axis=1))[0])
CARDS = {
    owner: SimpleNamespace(
        Elastic=SimpleNamespace(E=200e9, nu=0.3, rho=rho),
        Plastic=SimpleNamespace(
            sigma0=sigma0, eps0=1e-3, n=0.3, edot0=1.0, m=0.02, k=1.0, T_melt=1793.0
        ),
        Thermal=SimpleNamespace(specific_heat=cp, QT_factor=chi, conductivity=k),
    )
    for owner, rho, cp, k, chi, sigma0 in (
        (7, 7850.0, 460.0, 45.0, 0.35, 330e6),
        (101, 7900.0, 530.0, 11.0, 0.85, 450e6),
    )
}


def geometry():
    """Use lexicographic corner order and independent tensor-product quadrature."""
    conn = np.asarray([np.arange(4 * e, 4 * (e + 2)) for e in range(len(OWNERS))])
    corners = np.asarray(list(product((-1, 1), repeat=3)))
    factors = 1.0 + POINTS[:, None, :] * corners
    shape = np.prod(factors, axis=-1) / 8
    gradients = np.stack(
        [
            corners[None, :, a] * np.prod(np.delete(factors, a, axis=2), axis=2) / (4 * SIDE)
            for a in range(3)
        ],
        axis=-1,
    )
    return conn, shape, gradients


def strain_at_gp(u, conn, gradients):
    g = np.einsum("en,gnj->egj", u[conn], gradients)
    zero = np.zeros_like(g[..., 2])
    return np.stack((zero, zero, g[..., 2], zero, g[..., 0] / 2, g[..., 1] / 2), axis=-1)


def solve_reference():
    conn, shape, gradients = geometry()
    n = len(REFERENCE_NODES)
    mass = np.zeros(n)
    capacity = np.zeros(n)
    stiffness = np.zeros((n, n))
    for owner, nodes in zip(OWNERS, conn, strict=True):
        card = CARDS[owner]
        mass[nodes] += card.Elastic.rho * VOLUME / 8
        capacity[nodes] += card.Elastic.rho * card.Thermal.specific_heat * VOLUME / 8
        k = card.Thermal.conductivity
        stiffness[np.ix_(nodes, nodes)] += (
            k * VOLUME / 8 * np.einsum("gni,gmi->nm", gradients, gradients)
        )
    be = np.diag(capacity) + DT * stiffness
    temperature = np.full(n, INITIAL_K)
    u = np.zeros(n)
    v = np.zeros(n)
    a = np.zeros(n)
    last = initial_state(np.zeros((len(OWNERS), 8)), temperature[conn] @ shape.T)
    q_previous = 0.0
    step_results = []
    top = REFERENCE_NODES[:, 2] == SIDE
    for step in range(1, STEPS + 1):
        pred = u + DT * v + DT**2 * (0.5 - BETA) * a
        u = np.where(top, END_U * step / (STEPS + 1), 0.0)

        def evaluate(free_u, u=u, last=last, pred=pred):
            u[FREE] = free_u
            point = advance_powerlaw(last, strain_at_gp(u, conn, gradients), DT, CARDS, OWNERS)
            z_stress = point["Stress"][..., [4, 5, 2]]
            local_force = VOLUME / 8 * np.einsum("egj,gnj->en", z_stress, gradients)
            internal = np.zeros(n)
            np.add.at(internal, conn, local_force)
            r = internal[FREE] + mass[FREE] * (free_u - pred[FREE]) / (BETA * DT**2)
            return float(r), point, internal

        root = brentq(lambda x: evaluate(x)[0], -2e-4, 2e-4, xtol=1e-16)
        residual, point, internal = evaluate(root)
        old_a = a
        a = (u - pred) / (BETA * DT**2)
        v = v + DT * ((1 - GAMMA) * old_a + GAMMA * a)

        rho_cp = np.asarray([CARDS[o].Elastic.rho * CARDS[o].Thermal.specific_heat for o in OWNERS])
        source_energy_density = rho_cp[:, None] * (point["El_Temp"] - last["El_Temp"])
        local_heat = VOLUME / 8 * (source_energy_density @ shape)
        nodal_heat = np.zeros(n)
        np.add.at(nodal_heat, conn, local_heat)
        cumulative_heat = q_previous + float(nodal_heat.sum())
        old_temperature = temperature
        temperature = np.linalg.solve(be, capacity * temperature + nodal_heat)
        no_conduction = old_temperature + nodal_heat / capacity
        gp_temperature = temperature[conn] @ shape.T
        assert abs(capacity @ (temperature - INITIAL_K) - cumulative_heat) < 1e-12
        step_results.append(
            {
                "time_s": step * DT,
                "u_z_m": u.tolist(),
                "v_z_m_s": v.tolist(),
                "a_z_m_s2": a.tolist(),
                "free_projected_residual_N": residual,
                "free_internal_force_N": internal[FREE],
                "free_inertial_force_N": mass[FREE] * a[FREE],
                "stress_Pa": point["Stress"].tolist(),
                "strain": point["Strain"].tolist(),
                "peeq": point["PEEQ"].tolist(),
                "plastic_rate_s_inv": point["EPrate"].tolist(),
                "old_gp_temperature_K": last["El_Temp"].tolist(),
                "temperature_K": temperature.tolist(),
                "temperature_increment_K": (temperature - old_temperature).tolist(),
                "gp_temperature_K": gp_temperature.tolist(),
                "heat_source_W_m3": (source_energy_density / DT).tolist(),
                "owner_heat_J": [float(local_heat[np.asarray(OWNERS) == o].sum()) for o in CARDS],
                "cumulative_heat_J": cumulative_heat,
                "max_conduction_effect_K": float(np.max(np.abs(temperature - no_conduction))),
            }
        )
        point["El_Temp"] = gp_temperature
        last = point
        q_previous = cumulative_heat
    return {
        "owners": OWNERS,
        "dt_s": DT,
        "initial_K": INITIAL_K,
        "ramp_end_displacement_m": END_U,
        "free_original_node_id_zero_based": FREE,
        "position_m": REFERENCE_NODES.tolist(),
        "natural_gp_coordinates": POINTS.tolist(),
        "capacity_J_K": capacity.tolist(),
        "lumped_mass_kg": mass.tolist(),
        "steps": step_results,
    }


if __name__ == "__main__":
    print(json.dumps(solve_reference(), indent=2))
