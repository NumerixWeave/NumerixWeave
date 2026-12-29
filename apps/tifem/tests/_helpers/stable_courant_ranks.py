"""Rank programs: the step of a tapered HEX8 bar whose thin end limits it, start and deformed."""

import itertools
import math

import numpy as np

from _helpers.parallel_family import _CORNERS
from _helpers.stable_courant_reference import scaled_stiffness

PLANES = (0.0, 2.0, 4.0, 5.5, 6.5)
# Edge of the square section at each plane. The slab decomposition gives two ranks two elements
# each; both the shortest element and the highest frequency belong to the last two.
EDGES = (2.0, 2.0, 1.5, 1.0, 1.0)


def bar():
    """``(points, connectivity)`` of the four elements along x."""
    section = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
    points = np.array(
        [(x, s * y, s * z) for x, s in zip(PLANES, EDGES, strict=True) for y, z in section]
    )
    near = 4 * np.arange(len(PLANES) - 1)[:, None]
    return points, near + np.array([0, 4, 5, 1, 3, 7, 6, 2])


def stable_length(elements, nu, shear=0.0):
    """``c dt`` at the stability limit of ``elements`` of the bar, free and on their own.

    Dense numpy: 2 x 2 x 2 Gauss points and the lumped mass ``m_e int N_a^2 / sum_b int N_b^2``,
    in units with ``rho = lambda + 2 mu = 1``, so ``c = 1``. With ``shear`` the gradients are those
    of the bar displaced by ``y = shear x``.
    """
    points, connectivity = bar()
    nodes, rows = np.unique(connectivity[elements], return_inverse=True)
    points, rows = points[nodes], rows.reshape(-1, 8)
    signs = 2.0 * np.array(_CORNERS) - 1.0
    gauss = np.array(list(itertools.product((-(3**-0.5), 3**-0.5), repeat=3)))
    factors = 1.0 + signs * gauss[:, None, :]
    N = factors.prod(axis=2) / 8.0
    dN = np.stack(
        [signs[:, k] * np.delete(factors, k, axis=2).prod(axis=2) / 8.0 for k in range(3)], axis=2
    )
    mass = np.zeros(len(points))
    for row in rows:
        volume = np.abs(np.linalg.det(np.einsum("ai,gaj->gij", points[row], dN)))
        share = volume @ N**2
        mass[row] += volume.sum() * share / share.sum()
    lame, mu = nu / (1.0 - nu), (1.0 - 2.0 * nu) / (2.0 * (1.0 - nu))
    A = scaled_stiffness(
        points, rows, dN, np.ones(len(gauss)), mass, lame, mu, deformed=sheared(points, shear)
    )
    return 2.0 / math.sqrt(np.linalg.eigvalsh(A)[-1])


def sheared(points, shear):
    return points + np.outer(points[:, 0], (0.0, shear, 0.0))


def shear_bar(ctx, directory, shear):
    """Shear the bar between two steps, so that the check of the next one measures it again.

    Returns what that check decided. The displacement is taken back right after it, so the run
    goes on from its own state.
    """
    from _helpers.parallel_explicit import config
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    distributed = ctx.size > 1
    cfg = config(directory, *bar(), False, distributed)
    raw = cfg.model_dump(mode="json", exclude_unset=True)
    raw["solver"]["time"] = {"total": 1.0, "dt": "auto", "cfl_factor": 0.8, "n_steps": 11}
    manager = UnifiedSimManager(config=type(cfg)(**raw), context=ctx if distributed else None)
    strategy = manager.strategy
    sim = manager.components.fe_operators["mechanical"].sim
    advance, follow = strategy._advance_execution_step, strategy._follow_element_shape
    kept, out = {}, {}

    def advance_then_shear(step):
        result = advance(step)
        if step == 8:  # The next step is number 10, the first with a deformed-mesh check.
            kept["u"] = sim.Displacement.to_numpy()
            points = sim.position.to_numpy()
            sim.Displacement.from_numpy(sheared(points, shear) - points)
        return result

    def follow_then_restore(h, step):
        force = sim.Force.to_numpy()
        out["start"] = strategy._stable_courant, strategy._stable_courant_products
        out["change"] = strategy._element_shape_change(h)
        out["measured"] = follow(h, step)
        out["force kept"] = bool(np.array_equal(force, sim.Force.to_numpy()))
        sim.Displacement.from_numpy(kept["u"])
        out["h"] = h
        out["products"] = strategy._stable_courant_products
        out["courants"] = strategy._shape_courant, strategy._stable_courant
        return out["measured"]

    strategy._advance_execution_step = advance_then_shear
    strategy._follow_element_shape = follow_then_restore
    manager.run()
    out["dt"] = strategy._dt_base
    return out


def run_bar(ctx, directory):
    """Run a few automatic steps; return the start limits, the steps taken and the end state."""
    from _helpers.parallel_explicit import config
    from tifem.Sim_managers.strategies._stable_courant import element_eigenvalue_bound
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    distributed = ctx.size > 1
    cfg = config(directory, *bar(), False, distributed)
    raw = cfg.model_dump(mode="json", exclude_unset=True)
    raw["solver"]["time"] = {"total": 1.0, "dt": "auto", "cfl_factor": 0.8, "n_steps": 4}
    manager = UnifiedSimManager(config=type(cfg)(**raw), context=ctx if distributed else None)
    strategy = manager.strategy
    dts = []
    advance = strategy._advance_execution_step

    def recorded(step):
        result = advance(step)
        dts.append(result.dt)
        return result

    strategy._advance_execution_step = recorded
    manager.run()
    sim = manager.components.fe_operators["mechanical"].sim
    points, connectivity = bar()
    nodes, elements = np.arange(len(points)), np.arange(len(connectivity))
    if distributed:
        nodes = manager.parallel_run.local.node_ids
        elements = manager.parallel_run.local.element_ids
    # Every rank calls it: the value is reduced over the ranks.
    element_bound = element_eigenvalue_bound(
        sim, strategy._pristine_card_moduli(), strategy.parallel_run
    )
    return {
        "element bound": element_bound,
        "courant": strategy._stable_courant,
        "products": strategy._stable_courant_products,
        "dts": dts,
        "own length": strategy._min_current_dilatational_length(sim, displaced=False),
        "nodes": nodes,
        "elements": np.sort(elements).tolist(),
        "displacement": sim.Displacement.to_numpy(),
    }
