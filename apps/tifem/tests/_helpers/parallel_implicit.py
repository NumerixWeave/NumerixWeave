"""Implicit runs of small decks, serial or on loopback ranks.

The mesh is the distorted L of six bricks of ``parallel_family.distorted_mesh``. On three ranks
every rank holds two bricks (or their tetrahedra) and the nodes of one edge. The nodes at
``x = 0`` are held, a force acts on one node of that edge, and the far face is ``pulled``. Three
slabs give a rank without a held node and one without a pulled one. With a plastic card the far
face may follow a table instead (``cycle``), to load, unload and load again.
"""

from __future__ import annotations

import copy
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

HGO = {
    "type": "HyperElastic",
    "HyperElastic": {
        "model": "hgo",
        "mu": 400.0,
        "kappa": 900.0,
        "fibers": [{"a0": [0.8, 0.6, 0.0], "k1": 150.0, "k2": 2.0}],
    },
    "Physical": {"rho": 1.0},
}
_THERMAL = {"specific_heat": 1.0, "QT_factor": 0.9}
_ELASTIC = {"E": 1000.0, "nu": 0.3, "rho": 1.0}
PLASTIC = {
    "voce": {
        "type": "VoceHardening",
        "Elastic": _ELASTIC,
        "Plastic": {
            "sigma0": 1.0, "Q_inf": 1.5, "b": 40.0, "m": 0.01, "edot0": 1.0e-3,
            "alpha": 1.0e-3, "T_ref": 293.0,
        },
        "Thermal": _THERMAL,
    },
    "johnson_cook": {
        "type": "JohnsonCook",
        "Elastic": _ELASTIC,
        "Plastic": {
            "A": 1.0, "B": 5.0, "n": 0.4, "C": 0.02, "edot0": 1.0e-3,
            "m": 1.0, "T_ref": 293.0, "T_melt": 1793.0,
        },
        "Thermal": _THERMAL,
    },
    "swift_voce": {
        "type": "SwiftVoce",
        "Elastic": _ELASTIC,
        "Plastic": {"sigma0": 1.0, "Q_inf": 1.0, "b": 50.0, "K": 5.0, "n": 0.4, "p0": 2.0e-3},
        "Physical": {"cp": 1.0, "taylor_quinney": 0.0},
    },
}  # fmt: skip
"""Plastic cards besides those of ``quadrature_tangent.LAWS``; the last is a generated law."""
GTN = {
    "q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.04, "nucleation_strain": 0.01,
    "gaussian_width": 0.005, "initial_void_fraction": 0.02,
    "local_tol_res": 1.0e-12, "local_tol_inc": 1.0e-14,
}  # fmt: skip
"""The porous part of the card ``gtn``, whose matrix is the card ``viscoplastic``."""
SOFTENING = {"nucleation_strain": 0.005, "gaussian_width": 0.002, "fc": 0.03, "ff": 0.2}
"""The card ``softening``: coalescence starts at a small porosity, and the matrix hardens little."""
FORCE = [10.0, -20.0, 15.0]
PULL = 0.3
STEPS = 2


def _card(law):
    from _helpers.quadrature_tangent import LAWS

    if law in ("gtn", "softening"):
        card = {**copy.deepcopy(LAWS["viscoplastic"]), "GTN": dict(GTN)}
        if law == "softening":
            card["Plastic"]["n"] = 0.1
            card["GTN"].update(SOFTENING)
        return card
    return copy.deepcopy({**LAWS, **PLASTIC, "hgo": HGO}[law])


def _bar():
    """``distorted_mesh`` for a straight bar of six equal HEX8 elements along x."""
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    points = np.array([[0.5 * i, y, z] for i in range(7) for y, z in corners], dtype=float)
    conn = np.arange(8) + 4 * np.arange(6)[:, None]
    return points, conn, 12, np.arange(4)


def implicit_config(
    directory: Path,
    family: str,
    *,
    analysis: str = "quasi_static",
    formulation: str = "total_lagrangian",
    law: str = "isotropic",
    hourglass: str = "none",
    hourglass_tangent: str | None = None,
    tangent: str = "stored",
    density: float = 1.0,
    pulled: str = "displacement",
    push: float = 0.0,
    force: tuple = FORCE,
    cycle: list | None = None,
    steps: int = STEPS,
    mechanics: dict | None = None,
    initial_velocity: bool | list = False,
    time: dict | None = None,
    solver: dict | None = None,
    decomposition: str | None = None,
    bar: bool = False,
):
    """The deck; ``pulled`` is ``"displacement"``, ``"velocity"`` or ``"free"``.

    ``cycle`` is a table of the share of the run's time and the displacement of the far face
    along x, in place of ``pulled``. The nodes at ``x = 0`` end at ``push`` along x, half of it after the first of two steps.
    ``bar`` replaces the body by :func:`_bar`, which keeps its cross section.
    """
    from _helpers.parallel_family import distorted_mesh, write_mesh
    from tifem.Sim_managers.config.schema import SimConfig

    points, conn, loaded, held = _bar() if bar else distorted_mesh(family)
    path = directory / f"{'bar' if bar else family}.inp"
    if not path.exists():
        end = 3.0 if bar else 3.0 * (1.0 + 0.4 * points[:, 1])
        far = np.flatnonzero(np.isclose(points[:, 0], end))
        write_mesh(path, family, points, conn, loaded, held, pulled=far)
    dynamic = analysis == "implicit_dynamic"
    span = 0.08 if dynamic else 1.0
    fixed = {"field": "displacement", "region": "held", "components": ["x", "y", "z"], "value": 0.0}
    dirichlet = [fixed]
    if bar:
        dirichlet.append({**fixed, "region": "all", "components": ["y", "z"]})
    if push:
        fixed["components"] = ["y", "z"]
        ramp = {"type": "cosine_ramp", "start": 0.0, "end": push, "t_start": 0.0, "t_end": span}
        dirichlet.append(
            {"field": "displacement", "region": "held", "components": ["x"], "value": ramp}
        )
    if cycle is not None:
        table = {"type": "tabular", "table": [[span * t, value] for t, value in cycle]}
        dirichlet.append(
            {"field": "displacement", "region": "pulled", "components": ["x"], "value": table}
        )
    elif pulled == "displacement":
        ramp = {"type": "cosine_ramp", "start": 0.0, "end": PULL, "t_start": 0.0, "t_end": span}
        dirichlet.append(
            {"field": "displacement", "region": "pulled", "components": ["x"], "value": ramp}
        )
    elif pulled == "velocity":
        dirichlet.append(
            {"field": "velocity", "region": "pulled", "components": ["x"], "value": PULL / span}
        )
    card = _card(law)
    card["Elastic" if "Elastic" in card else "Physical"]["rho"] = density
    mechanical = {
        "type": "newton_krylov",
        "linear_solver": "cg",
        "preconditioner": "block_jacobi",
        "rtol": 1.0e-11,
        "atol": 1.0e-13,
        "maxiter": 30,
        "nk_eta_choice": "constant",
        "nk_eta_constant": 1.0e-9,
        "nk_krylov_maxiter": 2000,
        # More than the unknowns of most decks: short cycles of GMRES take many times as long.
        "nk_krylov_restart": 100,
        "load_predictor_rtol": 1.0e-9,
        **(solver or {}),
    }
    raw = {
        "name": "parallel_implicit",
        "mesh": {
            "file": str(path),
            "element_type": family,
            "integration": "full" if family == "hex8" and hourglass == "none" else "reduced",
            "hourglass_control": hourglass,
        },
        "physics": {"mechanics": {"formulation": formulation, "analysis_type": analysis}},
        "materials": [{"id": 0, "regions": [0], **card}],
        "boundary_conditions": {
            "dirichlet": dirichlet,
            "loads": [{"type": "body_force", "region": "loaded", "value": list(force)}],
        },
        "solver": {
            "time": {"total": span, "dt": span / steps, "n_steps": steps, **(time or {})},
            "mechanical": mechanical,
        },
        "output": {
            "directory": str(directory / ("out" if decomposition else "serial")),
            "format": "npz",
            "frequency": 1,
            "fields": ["displacement", "stress"],
        },
        "optimization": {"ti_type": "f64"},
    }
    if hourglass_tangent is not None:
        raw["mesh"]["hourglass_tangent"] = hourglass_tangent
    if initial_velocity:
        if initial_velocity is True:
            initial_velocity = [
                {"region": "all", "components": ["y"], "value": 0.2, "gradient": [0.3, 0.0, 0.1]}
            ]
        raw["boundary_conditions"]["initial_velocity"] = initial_velocity
    raw["physics"]["mechanics"].update(mechanics or {})
    if "GTN" in card:
        raw["physics"]["damage"] = {"enabled": True, "model": "gtn"}
    if tangent != "stored":
        raw["physics"]["mechanics"]["element_tangent"] = tangent
    if decomposition:
        raw["parallel"] = {"decomposition": decomposition, "check_ghosts": 1}
    raw["allow_experimental"] = True
    return SimConfig(**raw)


NODAL = ("Displacement", "Velocity", "Acceleration", "reaction")


def gathered(parts, key):
    """The rows of ``key`` in global order: owned nodes, or elements."""
    ids = "ids" if key.partition("/")[2] in NODAL else "elements"
    rows = np.concatenate([part["history"][key] for part in parts])
    order = np.concatenate([part[ids] for part in parts])
    assert np.array_equal(np.sort(order), np.arange(len(order)))
    out = np.empty_like(rows)
    out[order] = rows
    return out


def worst(serial, parts, rtol):
    """The largest difference of any field and step, over ``rtol`` of the field's largest value."""
    found = 0.0
    for key, expected in serial["history"].items():
        if key.endswith("/step"):
            continue
        value = gathered(parts, key)
        assert np.isfinite(value).all(), key
        scale = np.abs(expected).max()
        if scale == 0.0:
            assert np.array_equal(value, expected), key
            continue
        found = max(found, float(np.abs(value - expected).max() / (rtol * scale)))
    return found


def check(serial, parts, rtol):
    """Every step converged with the same record on every rank and the values of the serial run."""
    steps = [key for key in serial["history"] if key.endswith("/step")]
    assert steps
    for key in steps:
        records = [part["history"][key] for part in parts]
        assert records == [records[0]] * len(records)
        assert records[0]["converged"] and serial["history"][key]["converged"]
    assert [part["starts"] for part in parts] == [serial["starts"]] * len(parts)
    assert {part["ghost_ulp"] for part in parts} == {0}
    assert worst(serial, parts, rtol) <= 1.0


def _reaction(op, sim):
    """``f_int - f_ext`` at the last state, supports included."""
    op.assemble_residual(sim.Displacement, sim, sim.Force)
    return sim.Force.to_numpy()


def _fail_first_step(manager, rank, attempt=1):
    """The first attempt at step 1, or attempt number ``attempt`` of the run, fails: in a serial
    run its result says so, on ranks a point of rank 1 is flagged in its third residual and in all
    later ones, so that no line-search trial or other start is valid. The flag is that of an
    inverted element, of a failed return map, or with a GTN card that of the last assembled
    state."""
    strategy = manager.strategy
    if rank is None:
        from dataclasses import replace

        step, calls = strategy._step, []

        def rejected():
            result = step()
            calls.append(1)
            return replace(result, solver_failed=True) if len(calls) == attempt else result

        return patch.object(strategy, "_step", side_effect=rejected)
    if rank != 1:
        return nullcontext()
    op = manager.components.fe_operators["mechanical"]
    fields = op.trial_state_fields()
    flag = next(iter(fields.values())) if fields else op.accepted_return_flag()
    residual, state = op.assemble_residual, {"attempts": 0, "residuals": 0}
    begin = strategy._step

    def armed():
        state["attempts"] += 1
        return begin()

    def flagged(*args):
        residual(*args)
        if state["attempts"] == attempt:
            state["residuals"] += 1
            if state["residuals"] >= 3:
                flag[None] = 1

    op.assemble_residual = flagged
    return patch.object(strategy, "_step", side_effect=armed)


def implicit_program(ctx, directory, family, options, *, fail_first=False, unsummed=False):
    """Run the deck (serially on one rank without a ``decomposition``) and return its history.

    The owned rows of the nodal fields and the reaction, and the element fields, after every
    step; the iterations and residual norm of every step; the choice of the Newton start of
    every dynamic step; the backtracks of every line search and the number of residual norms
    refused by the flag of inverted points; the iterations of the Krylov solver; the classes of the
    Krylov solver and the preconditioner; the failed local
    returns of this rank at every rejected trial; for every coarse inverse built, whether the
    tangent was not positive on the coarse space; the factors of block Jacobi after the run; the
    tangent at a further step (:func:`_further_step`). ``unsummed`` leaves out the
    sums of the shared rows, which must show in the results.
    """
    from tifem.Sim_managers.unified_manager import UnifiedSimManager
    from tisolvers.utils.partials import InvalidResidual

    options = dict(options)
    if ctx.size > 1:
        options.setdefault("decomposition", "centroid_slab")
    distributed = "decomposition" in options
    config = implicit_config(directory, family, **options)
    manager = UnifiedSimManager(config=config, context=ctx if distributed else None)
    strategy, run = manager.strategy, manager.parallel_run
    op = manager.components.fe_operators["mechanical"]
    sim, nonlinear = op.sim, manager.components.solvers.nonlinear
    if unsummed:
        run.vector.assemble = lambda field: None
    count = int(sim.Nnodes)
    ids = run.local.node_ids if distributed else np.arange(count)
    owned = run.local.owned_mask if distributed else np.ones(count, dtype=bool)
    history, starts, backtracks, refused, krylov, failed = {}, [], [], [], [], []
    search, checked = nonlinear._backtracking_line_search, nonlinear.norm2_checked

    def counted_search(*args, **kwargs):
        result = search(*args, **kwargs)
        backtracks.append(result[2])
        return result

    def counted_norm(*args):
        try:
            return checked(*args)
        except InvalidResidual:
            refused.append(1)
            raise

    inner, describe = nonlinear.linear_solver.solve, op.local_failure_report

    def counted_solve(*args, **kwargs):
        result = inner(*args, **kwargs)
        krylov.append(int(result[1]))
        return result

    def counted_failure():
        count = op.trial_state_fields().get("return_map_failure_count")
        failed.append((0 if count is None else int(count[None]), describe()))
        return failed[-1][1]

    coarse, not_positive = getattr(nonlinear.preconditioner, "coarse", None), []
    if coarse is not None:
        build = coarse.assemble

        def counted_build():
            try:
                return build()
            finally:
                not_positive.append(coarse.not_positive)

        coarse.assemble = counted_build
    nonlinear.linear_solver.solve = counted_solve
    op.local_failure_report = counted_failure
    nonlinear._backtracking_line_search = counted_search
    nonlinear.norm2_checked = counted_norm
    advance = strategy._advance_execution_step

    def observe(step):
        if step == 0 and getattr(strategy, "_mech_sub", None) is not None:
            history["0/Acceleration"] = sim.Acceleration.to_numpy()[owned]
            choose = strategy._mech_sub._start_from_previous_displacement

            def chosen(**kwargs):
                norm = choose(**kwargs)
                starts.append(norm is not None)
                return norm

            strategy._mech_sub._start_from_previous_displacement = chosen
        result = advance(step)
        history[f"{step + 1}/step"] = {
            "converged": result.converged,
            "iterations": result.iterations,
            "residual": result.residual_norm,
            "time": result.time,
            "cuts": (result.metadata or {}).get("cutback", {}).get("cuts", 0),
        }
        for name in (*NODAL[:3], "Stress", "Strain", "PEEQ", "El_Temp", "VolFrc"):
            field = getattr(sim, name, None)
            if field is not None:
                rows = field.to_numpy()
                history[f"{step + 1}/{name}"] = rows[owned] if name in NODAL else rows
        history[f"{step + 1}/reaction"] = _reaction(op, sim)[owned]
        return result

    rank = ctx.rank if distributed else None
    with (
        _fail_first_step(manager, rank) if fail_first else nullcontext(),
        patch.object(strategy, "_advance_execution_step", side_effect=observe),
    ):
        manager.run()
    seam = None
    if hasattr(sim, "PEEQ0"):
        seam = _further_step(op, sim, owned, run)
    precond = getattr(nonlinear.preconditioner, "base", nonlinear.preconditioner)
    factor = getattr(precond, "M", None)
    dynamic = strategy.__class__.__name__ == "ImplicitDynamicStrategy"
    return {
        "ids": ids[owned],
        "held": ids,
        "elements": run.local.element_ids if distributed else np.arange(int(sim.NELM)),
        "history": history,
        "starts": starts,
        "backtracks": backtracks,
        "refused": len(refused),
        "krylov": krylov,
        "built": tuple(
            type(part).__name__ for part in (nonlinear.linear_solver, nonlinear.preconditioner)
        ),
        "failed": failed,
        "seam": seam,
        "not_positive": not_positive,
        "ghost_ulp": run.max_ghost_ulp if distributed else 0,
        "factor": None if factor is None else factor.to_numpy(),
        "mass_factor": getattr(precond, "newmark_a1", None),
        "mass": sim.Mass.to_numpy()[owned] if dynamic else None,
        "output": str(config.output.directory if not distributed else run.config.output.directory),
    }


def _further_step(op, sim, owned, run):
    """The tangent action at a strain step from the last committed state that yields again.

    Returns the owned rows of ``K v`` and of the central difference of the residual along ``v``,
    and the share of the yielding points. The ghost rows of ``v`` start as NaN. On ranks
    ``unsummed`` is the action without the sums over the cut.
    """
    import taichi as ti

    points = sim.position.to_numpy()
    strain = 0.01 * np.array([[1.0, 0.5, 0.0], [0.5, -0.6, 0.3], [0.0, 0.3, 0.2]])
    u = sim.Displacement0.to_numpy() + points @ strain.T
    smooth = np.sin(points @ np.array([[1.0, 2.0, 0.5], [0.7, 1.1, 1.9], [2.3, 0.4, 1.3]]) + 1.0)
    v = np.where(owned[:, None], smooth, np.nan)

    def force(values):
        sim.Displacement.from_numpy(values)
        op.assemble_residual(sim.Displacement, sim, sim.Force)
        return sim.Force.to_numpy()[owned]

    h = 1.0e-7
    quotient = (force(u + h * smooth) - force(u - h * smooth)) / (2.0 * h)
    force(u)
    yielding = float(np.mean(sim.PEEQ.to_numpy() > sim.PEEQ0.to_numpy()))
    op.update_operator(None, {"force": True})
    x, y = (ti.Vector.field(3, ti.f64, shape=len(points)) for _ in range(2))
    x.from_numpy(v)
    op.apply_A(x, None, y)
    out = {"action": y.to_numpy()[owned], "quotient": quotient, "yielding": yielding}
    if run is not None:
        with patch.object(run.vector, "assemble", lambda field: None):
            op.apply_A(x, None, y)
        out["unsummed"] = y.to_numpy()[owned]
    return out


def launch(cache, ranks, program, *args, wait=900):
    """``program(ctx, *args)`` on ``ranks`` new CPU processes.

    Compiling takes most of the time of a run. ``cache`` keeps the compiled kernels from one
    launch to the next, in a folder per rank, because processes that run at the same time must
    not share one.
    """
    from tidist.testing import run_ranks

    return run_ranks(
        ranks,
        _with_cache,
        str(cache),
        program,
        *args,
        timeout=1800,
        transport_timeout=wait,
        init_taichi=False,
    )


def _with_cache(ctx, cache, program, *args):
    import taichi as ti

    os.environ.pop("TI_ARCH", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        # One thread per rank fixes the order of the atomic adds, and so every bit.
        cpu_max_num_threads=1,
        # A finite-strain plastic deck compiles several times as fast without it.
        cfg_optimization=False,
        offline_cache=True,
        offline_cache_file_path=os.path.join(cache, f"ranks{ctx.size}_rank{ctx.rank}"),
    )
    try:
        return program(ctx, *args)
    finally:
        ti.reset()  # writes the index of the cache; a rank process ends without exit handlers


def capped_program(ctx, directory, family, options, limit):
    """:func:`implicit_program` with a SwiftVoce card whose return map fails above ``limit``.

    Beyond that plastic strain increment (a quasi-static step has ``dt = 1``) the law reports a
    slope that no Newton step of the return can use, so its line search stalls. A step cut in two
    has about half the increment.
    """
    import taichi as ti

    from ticonstit import registry
    from ticonstit.generated.plasticity.swift_voce import SwiftVoce

    @ti.data_oriented
    class CappedSwiftVoce(SwiftVoce):
        @ti.func
        def eval_components(self, peeq, edot, T, yield_scale=1.0):
            R, H, Q, dR, dH, dQ = SwiftVoce.eval_components(self, peeq, edot, T, yield_scale)
            return R, H, Q, ti.select(edot > ti.f64(limit), ti.f64(-1.0e30), dR), dH, dQ

    spec = registry.get("plasticity", "SwiftVoce")
    registry.register_plasticity(
        "CappedSwiftVoce",
        CappedSwiftVoce,
        spec.required,
        spec.optional,
        generated=True,
        source_hash="test",
        contract=spec.contract,
    )
    PLASTIC["capped"] = {**PLASTIC["swift_voce"], "type": "CappedSwiftVoce"}
    return implicit_program(ctx, directory, family, {**options, "law": "capped"})


def stiffness_program(ctx, directory, family, options):
    """The dense stiffness, lumped mass and constraint mask of the whole deck."""
    from _helpers.quadrature_tangent import dense_stored
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    manager = UnifiedSimManager(config=implicit_config(directory, family, **options))
    op = manager.components.fe_operators["mechanical"]
    op.update_operator(None)
    mass = op.compute_lumped_mass().reshape(-1, 3)[:, 0]
    return dense_stored(op.sim), mass, op.bc_context.constraints.mask.to_numpy()


def broken_program(ctx, directory, family, where):
    """Rank 1 fails alone: inside the ``solve``, or in the ``output`` of the first step."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    config = implicit_config(directory, family, decomposition="centroid_slab")
    manager = UnifiedSimManager(config=config, context=ctx)
    strategy = manager.strategy
    if ctx.rank == 1:

        def fail(*args, **kwargs):
            raise OSError("rank 1 alone")

        if where == "solve":
            strategy._newton_solve = fail
        else:
            strategy._output_mgr.write_step = fail
    try:
        manager.run()
    except RuntimeError as error:
        return type(error).__name__, str(error), int(strategy._step_count)
    return None
