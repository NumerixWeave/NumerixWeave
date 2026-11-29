"""Fiber-rupture deck: the yarn deck with a fiber plane on each tow.

``build_fiber_bridge`` attaches one fiber damage channel per tow on top of the
transverse yarn planes of ``yarn_cohesive_deck``.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

import yarn_cohesive_deck as yarn

from tifft.Sim_managers.config.schema import DamageSolverConfig

# X_t >> the Poisson traction a transverse-plane initiation puts on the fiber plane
# (C_aann/E_n ~ 3 with the harness tow), so transverse paths leave the fiber plane inert.
FIBER_1 = {"fiber_axis": (1.0, 0.0, 0.0), "X_t": 300.0, "G_Ic": 0.3}
FIBER_2 = {"fiber_axis": (0.0, 1.0, 0.0), "X_t": 300.0, "G_Ic": 0.3}


def fiber_configs(extra_1=None, extra_2=None, *, sigma_s=None):
    knobs = {} if sigma_s is None else {"sigma_s": sigma_s}
    return [
        yarn.matrix_material(yarn.MATRIX_PF),
        yarn.yarn_material(
            1,
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            yarn.YARN_PF,
            {**knobs, "fiber_rupture": {**FIBER_1, **(extra_1 or {})}},
        ),
        yarn.yarn_material(
            2,
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            yarn.YARN_PF,
            {**knobs, "fiber_rupture": {**FIBER_2, **(extra_2 or {})}},
        ),
    ]


def damage_cfg(**over):
    # The production bounded phi-solver knobs: KKT residual in gradient units,
    # ``atol_state`` in a0 units, budget 1500. The damage-channel golden is
    # captured under these knobs (``_capture_damage_channels_goldens.py``).
    base = {
        "phi_solver": {
            "type": "fista",
            "lipschitz_mode": "analytic",
            "lipschitz_safety": 1.05,
            "maxiter": 1500,
            "rtol": 1e-10,
            "stop_units": "gradient",
            "atol_state": 1e-5,
            "atol_state_units": "a0",
        },
        "irreversibility": "bounds",
    }
    base.update(over)
    return DamageSolverConfig(**base)


def build_fiber_bridge(configs=None, *, cfg=None, cohesive_phase_mass="frozen"):
    bridge = yarn.build_bridge(configs or fiber_configs(), cohesive_phase_mass=cohesive_phase_mass)
    bridge.configure_secondary_damage_solvers(cfg or damage_cfg())
    return bridge
