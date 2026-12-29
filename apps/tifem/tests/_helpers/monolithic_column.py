"""An elastic column with phase-field damage, solved monolithically or staggered.

Two elements high unless ``layers`` says otherwise.

``damage_column`` builds the manager on the mesh of ``layered_column``: clamped bottom, top face
pulled along z by ``pull`` (its displacement at the end of each unit step). ``uniform`` holds
x and y on every node plane, so the strain is uniform and the solution has a closed form
(:func:`uniform_damage`). ``march`` advances it and returns the accepted states.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from _helpers.layered_column import column_levels, column_manager
from _helpers.roller_decks import fixed, sim_of

OWNERS = (0, 0)
LENGTH = 2.0
E, NU = 1.0e5, 0.3
KAPPA = 1.0e-8


def phase_params(law: str, Gc: float, ell: float) -> dict[str, Any]:
    """``PF_model.params`` of AT1 or AT2, both with ``omega = (1 - d)^2``."""
    if law == "at2":
        return {"model": "at2_miehe", "Gc": Gc, "ell": ell, "kappa": KAPPA}
    return {
        "model": "canonical", "Gc": Gc, "ell": ell, "kappa": KAPPA,
        "xi": 1.0, "m": 2.0, "a1": 2.0, "a2": -0.5, "a3": 0.0,
    }  # fmt: skip


def damage_column(
    directory: Path,
    *,
    monolithic: bool = True,
    element: str = "hex8",
    law: str = "at2",
    pf_type: str = "spall",
    degradation: str = "isotropic",
    Gc: float = 0.02,
    ell: float = 0.5,
    pull: tuple[float, ...] = (0.0, 1.5e-3, 3.0e-3, 1.0e-3),
    uniform: bool = False,
    options: dict[str, Any] | None = None,
    cutback: dict[str, Any] | None = None,
    layers: int = len(OWNERS),
    modulus: float = E,
    rtol: float = 1.0e-10,
    scale: float | None = None,
) -> Any:
    """The manager. ``options`` is the ``solver.monolithic`` block, ``layers`` the unit elements.

    ``rtol`` is that of ``solver.mechanical``. ``scale`` is the edge length of an element (one
    for ``None``).
    """
    owners, top = (0,) * layers, f"z{layers}"
    card = {
        "type": "Elastic",
        "Elastic": {"E": modulus, "nu": NU, "rho": 1.0},
        "PF_model": {
            "pf_type": pf_type,
            "mechanical_degradation": degradation,
            "params": phase_params(law, Gc, ell),
        },
    }
    table = [[float(t), u] for t, u in enumerate(pull)]
    dirichlet = [fixed("z0"), fixed(top, ("z",), {"type": "tabular", "table": table})]
    if uniform:
        planes = [name for name, _z in column_levels(owners, element) if name != "z0"]
        dirichlet += [fixed(name, ("x", "y")) for name in planes]
    elif element == "hex20":
        # The 2x2x2 rule leaves a mode without stiffness unless both planes are held.
        dirichlet += [fixed(name, ("x", "y")) for name in ("z1", "z2")]
    if monolithic:
        solver: dict[str, Any] = {} if options is None else {"monolithic": options}
    else:
        solver = {
            "damage": {
                "max_stagger": 5000,
                "stagger_tol": 1.0e-9,
                "on_stagger_failure": "raise",
                "phi_solver": {"type": "fista", "rtol": 1.0e-12, "maxiter": 20000},
            }
        }
    time: dict[str, Any] = {"total": float(len(pull) - 1), "dt": 1.0}
    if cutback is not None:
        time["cutback"] = cutback
    return column_manager(
        directory,
        {0: card},
        owners,
        analysis="quasi_static",
        formulation="small_strain",
        dirichlet=dirichlet,
        time=time,
        mechanical={
            "type": "newton_krylov",
            "linear_solver": "direct",
            "preconditioner": "none",
            "rtol": rtol,
            "maxiter": 50,
        },
        damage={
            "enabled": True,
            "model": "phase_field",
            "pf_type": pf_type,
            "solver_approach": "damage_solver",
        },
        solver=solver,
        element=element,
        allow_experimental=True,
        coupling_mode="monolithic" if monolithic else None,
        scale=scale,
    )


def march(manager: Any, steps: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[Any]]:
    """Advance ``steps`` load steps; ``(displacement, damage)`` after each, and the results."""
    strategy, sim = manager.strategy, sim_of(manager)
    strategy.initialize()
    states, results = [], []
    for step in range(steps):
        result = strategy._advance_execution_step(step)
        assert result.converged, result
        strategy._time = result.time
        strategy._finish_execution_step()
        states.append((sim.Displacement.to_numpy().copy(), sim.Phi.to_numpy().copy()))
        results.append(result)
    return states, results


def uniform_damage(law: str, strain: float, Gc: float, ell: float) -> float:
    """Damage of the uniform bar in uniaxial strain, for the largest ``strain`` so far.

    Spall drive ``H = K strain^2 / 2``. AT2: ``d Gc / ell = 2 (1 - kappa)(1 - d) H``. AT1:
    ``3 Gc / (8 ell) = 2 (1 - kappa)(1 - d) H`` above its threshold, zero below.
    """
    drive = (1.0 - KAPPA) * E / (3.0 * (1.0 - 2.0 * NU)) * strain**2  # 2 (1 - kappa) H
    if law == "at2":
        return drive / (Gc / ell + drive)
    return max(0.0, 1.0 - 3.0 * Gc / (8.0 * ell * drive)) if drive > 0.0 else 0.0


def uniform_stress(strain: float, damage: float) -> float:
    """``sigma_zz`` of the uniform bar with isotropic degradation."""
    modulus = E * (1.0 - NU) / ((1.0 + NU) * (1.0 - 2.0 * NU))
    return (KAPPA + (1.0 - KAPPA) * (1.0 - damage) ** 2) * modulus * strain
