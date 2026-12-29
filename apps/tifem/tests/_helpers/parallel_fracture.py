"""Quasi-static phase-field fracture decks, serial or on loopback ranks, and their programs.

The mesh and the supports are those of ``parallel_implicit``: six distorted bricks, two of them on
each of three ranks, with an edge that every rank holds. The far face is pulled, pulled further and
moved back, so the damage grows in two steps and must stay in the third.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tidist.testing import run_ranks

PATH = ((0.0, 0.0), (1.0, 0.15), (2.0, 0.3), (3.0, 0.1))
"""Time and displacement of the far face at the end of every step."""
STEPS = len(PATH) - 1

FORCE = (1.0, -2.0, 1.5)
"""On one node: small enough that the damaged elements around it stay regular."""

AT1 = {"Gc": 8.0, "ell": 1.0, "xi": 1.0, "a1": 2.0, "a2": -0.5}
AT2 = {"model": "at2_miehe", "Gc": 8.0, "ell": 1.0}
CZM = {"model": "wu_pfczm", "Gc": 20.0, "ell": 1.0, "ft": 40.0}
SPALL_CZM = {**CZM, "Gc": 8.0, "ft": 15.0}
SPALL_ZHANG = {"model": "zhang_spall_pfczm", "Gf": 20.0, "ft": 20.0, "b": 1.0}
"""Cards that damage the body (Young's modulus 1000) in part at the strains of :data:`PATH`; the
volumetric drive of the spall cards is the smaller one."""

NODAL = ("Displacement", "Phi", "residual", "action")


def fracture_config(
    directory: Path,
    family: str = "hex8",
    *,
    params: dict = AT2,
    pf_type: str = "asb",
    degradation: str = "isotropic",
    approach: str = "damage_solver",
    phi: dict | None = None,
    damage: dict | None = None,
    formulation: str = "small_strain",
    solver: dict | None = None,
    path: tuple = PATH,
    decomposition: str | None = None,
):
    """The deck; ``phi`` and ``damage`` change ``solver.damage.phi_solver`` and its owner."""
    from _helpers.parallel_implicit import implicit_config
    from tifem.Sim_managers.config.schema import SimConfig

    base = implicit_config(
        directory,
        family,
        formulation=formulation,
        force=FORCE,
        # In an elastic step the load predictor gives the solution. It ends far below the tolerance
        # of Newton: near it round-off would decide whether Newton has an iteration left, and the
        # small stress after the step back needs a residual below the compared 1e-10.
        solver={"rtol": 1.0e-10, "load_predictor_rtol": 1.0e-13, **(solver or {})},
        decomposition=decomposition,
    )
    raw = base.model_dump(mode="json", exclude_unset=True)
    span = path[-1][0]
    for entry in raw["boundary_conditions"]["dirichlet"]:
        if entry["region"] == "pulled":
            entry["value"] = {"type": "tabular", "table": [list(row) for row in path]}
    raw["physics"]["damage"] = {
        "enabled": True,
        "model": "phase_field",
        "pf_type": pf_type,
        "solver_approach": approach,
    }
    raw["materials"][0]["PF_model"] = {
        "pf_type": pf_type,
        "mechanical_degradation": degradation,
        "params": params,
    }
    count = len(path) - 1
    raw["solver"]["time"] = {"total": span, "dt": span / count, "n_steps": count}
    raw["solver"]["damage"] = {
        "max_stagger": 300,
        "stagger_tol": 1.0e-7,
        "on_stagger_failure": "raise",
        **(damage or {}),
        "phi_solver": {"type": "pdas_cg", "rtol": 1.0e-12, "maxiter": 2000, **(phi or {})},
    }
    raw["output"]["fields"] = ["displacement", "stress", "phi", "history"]
    return SimConfig(**raw)


def launch(cache: Path, ranks: int, program, *args) -> list:
    """``program(ctx, *args)`` on ``ranks`` CPU processes that keep their compiled kernels in
    ``cache`` for the next launch, in a folder each: processes that run together must not share
    one."""
    return run_ranks(ranks, _on_cpu, str(cache), program, *args, timeout=1800, init_taichi=False)


def _on_cpu(ctx, cache, program, *args):
    import taichi as ti

    os.environ.pop("TI_ARCH", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        cpu_max_num_threads=1,  # fixes the order of the atomic adds, and so every bit
        cfg_optimization=False,  # compiles faster; the serial runs have the same setting
        offline_cache=True,
        offline_cache_file_path=os.path.join(cache, f"ranks{ctx.size}_rank{ctx.rank}"),
    )
    try:
        return program(ctx, *args)
    finally:
        ti.reset()  # writes the index of the cache; a rank process ends without exit handlers


def _manager(ctx, directory, options):
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    options = dict(options)
    family = options.pop("family", "hex8")
    if ctx.size > 1:
        options.setdefault("decomposition", "centroid_slab")
    distributed = "decomposition" in options
    config = fracture_config(directory, family, **options)
    return UnifiedSimManager(config=config, context=ctx if distributed else None)


def _smooth(ids):
    """A nodal vector that depends on the global node number only."""
    return np.cos(1.7 * np.asarray(ids, dtype=np.float64)) + 0.3


def _observe_phase(op, sim, probe, ids):
    """Residual, stiffness action and energy of the damage at the accepted state, all of which
    need the sums over the ranks. The energy is that above the undamaged field."""
    # At Phi alone: the box solver leaves its load in dPhi, which the operator adds to Phi.
    sim.dPhi.fill(0.0)
    op.update_operator(None)
    op.assemble_residual(None, None, None)
    residual = sim.Force_phi.to_numpy()
    probe.from_numpy(_smooth(ids))
    op.apply_A(probe, None, sim.Force_phi)
    reference = op.energy_reference(sim.Phi)
    reference.fill(0.0)
    return residual, sim.Force_phi.to_numpy(), op.energy_change(sim.Phi, reference)["change"]


def fracture_program(ctx, directory, options, unsummed=False):
    """Run the deck, serially on one rank without a ``decomposition``, and return its history.

    Per accepted step: the owned rows of displacement, damage, damage residual and action, the
    element fields, the energy and the solver's record; per stagger pass the Newton iterations, the
    iterations of the damage solver and the change of the damage.
    ``attempts`` holds the damage at the start and at the end of every trial of a step. On ranks
    the ghost rows of every solved damage are overwritten with NaN, because a solver leaves
    anything there; the run must replace them before it reads them. ``unsummed`` leaves out the
    sums of the shared damage rows, which must show in the results.
    """
    import taichi as ti

    from tifem.Sim_managers.strategies._pf_helper import box_solve_iterations

    manager = _manager(ctx, directory, options)
    strategy, run = manager.strategy, manager.parallel_run
    mechanical = manager.components.fe_operators["mechanical"]
    phase = manager.components.fe_operators["phase_field"]
    sim = mechanical.sim
    count = int(sim.Nnodes)
    ids = np.arange(count) if run is None else run.local.node_ids
    owned = np.ones(count, dtype=bool) if run is None else run.local.owned_mask
    if unsummed:
        run.scalar.assemble = lambda field: None
    if run is not None and ctx.size > 1:
        publish = phase.publish_phase

        def poisoned(phi):
            rows = phi.to_numpy()
            rows[~owned] = np.nan
            phi.from_numpy(rows)
            publish(phi)

        phase.publish_phase = poisoned
    probe = ti.field(ti.f64, shape=count)
    history, changes, newton, inner, attempts = {}, [], [], [], []
    damage = manager.components.solvers.damage
    damage_solve = damage.solve
    advance, attempt, equilibrate, solve = (
        strategy._advance_execution_step,
        strategy._step,
        strategy._newton_solve,
        strategy._solve_phase_field,
    )

    def equilibrated(**kwargs):
        result = equilibrate(**kwargs)
        newton.append(result[1])
        return result

    def damage_solved(*args, **kwargs):
        result = damage_solve(*args, **kwargs)
        # The history CG returns (info, iterations, residual), the box solvers a dictionary.
        inner.append(result[1] if isinstance(result, tuple) else box_solve_iterations(result))
        return result

    def solved(*args):
        changes.append(solve(*args))
        return changes[-1]

    def attempted():
        start = sim.Phi.to_numpy()[owned]
        result = attempt()
        attempts.append((start, sim.Phi.to_numpy()[owned]))
        return result

    def observe(step):
        changes.clear()
        newton.clear()
        inner.clear()
        result = advance(step)
        key = f"{step + 1}/"
        history[key + "step"] = {
            "converged": result.converged,
            "newton": list(newton),
            "inner": [int(count) for count in inner],
            "cuts": (result.metadata or {}).get("cutback", {}).get("cuts", 0),
            "changes": list(changes),
        }
        for name in ("Displacement", "Phi", "Stress", "History"):
            if getattr(sim, name, None) is not None:
                rows = getattr(sim, name).to_numpy()
                history[key + name] = rows[owned] if name in NODAL else rows
        residual, action, energy = _observe_phase(phase, sim, probe, ids)
        history[key + "residual"], history[key + "action"] = residual[owned], action[owned]
        history[key + "energy"] = energy
        return result

    with (
        patch.object(strategy, "_advance_execution_step", side_effect=observe),
        patch.object(strategy, "_step", side_effect=attempted),
        patch.object(strategy, "_newton_solve", side_effect=equilibrated),
        patch.object(strategy, "_solve_phase_field", side_effect=solved),
        patch.object(damage, "solve", new=damage_solved),  # Taichi classes take no mock
    ):
        manager.run()
    precond = manager.components.solvers.nonlinear.preconditioner
    return {
        "ids": ids[owned],
        "elements": np.arange(int(sim.NELM)) if run is None else run.local.element_ids,
        "history": history,
        "attempts": attempts,
        "coarse_inverses": getattr(getattr(precond, "coarse", None), "assemblies", 0),
        "ghost_ulp": 0 if run is None else run.max_ghost_ulp,
        "output": str((manager.config if run is None else run.config).output.directory),
    }


def failing_program(ctx, directory, options, alone=False):
    """The deck fails in its phase-field solve: by the ``options``, or on rank 1 ``alone``.

    Returns the error and the damage it leaves, with that at the start of the solve.
    """
    manager = _manager(ctx, directory, options)
    strategy = manager.strategy
    sim = manager.components.fe_operators["mechanical"].sim
    solve, starts = strategy._solve_phase_field, []

    def observed(*args):
        starts.append(sim.Phi.to_numpy())
        if alone and ctx.rank == 1:
            raise OSError("rank 1 alone")
        return solve(*args)

    with patch.object(strategy, "_solve_phase_field", side_effect=observed):
        try:
            manager.run()
        except RuntimeError as error:
            return type(error).__name__, str(error), starts[-1], sim.Phi.to_numpy()
    return None
