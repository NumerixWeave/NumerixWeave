"""CPU rank program for the explicit HEX8 interface tests."""

import sys
from unittest.mock import patch

import numpy as np

DT = 1.0e-5
STEPS = 3
RHO = 2700.0
LOAD = np.array([2.0, -3.0, 5.0])
LOADED_NODE = 5


def _two_hex_mesh():
    # Unequal widths give unequal interface mass, and the quadratic initial
    # displacement sampled at the nodes gives different strain on either side.
    points = np.array(
        [(x, y, z) for x in (0.0, 1.0, 3.0) for y, z in ((0, 0), (1, 0), (1, 1), (0, 1))]
    )
    conn = np.array([[0, 4, 5, 1, 3, 7, 6, 2], [4, 8, 9, 5, 7, 11, 10, 6]])
    return points, conn


def config(directory, points, conn, damage, distributed, debug=False):
    from tifem.Sim_managers.config.schema import SimConfig

    path = directory / "mesh.inp"
    held = np.flatnonzero(points[:, 0] == 0)
    lines = ["*NODE", *(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(points, 1))]
    lines += ["*ELEMENT, TYPE=C3D8"]
    lines.extend(
        f"{i}, " + ", ".join(str(node + 1) for node in row) for i, row in enumerate(conn, 1)
    )
    lines += ["*ELSET, ELSET=0", ", ".join(map(str, range(1, len(conn) + 1)))]
    bc = {}
    if held.size:
        lines += ["*NSET, NSET=held", ", ".join(map(str, held + 1))]
        bc["dirichlet"] = [
            {"field": "displacement", "region": "held", "components": ["x", "y", "z"], "value": 0.0}
        ]
    lines += ["*NSET, NSET=loaded", str(LOADED_NODE + 1)]
    bc["loads"] = [{"type": "body_force", "region": "loaded", "value": LOAD.tolist()}]
    if len(conn) == 3:
        bc["loads"][0]["type"] = "traction"
        lines += ["*NSET, NSET=surface", ", ".join(str(i) for i in range(1, len(points) + 1))]
        bc["loads"].append({"type": "pressure", "region": "surface", "value": 1.5})
    if not distributed:
        path.write_text("\n".join(lines) + "\n")

    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": "total_lagrangian",
            "analysis_type": "explicit_dynamic",
        }
    }
    material = {
        "id": 0,
        "regions": [0],
        "type": "Elastic",
        "Elastic": {"E": 1.2e8, "nu": 0.29, "rho": RHO},
        "Thermal": {
            "thermal_expansion": 0.0,
            "specific_heat": 460.0,
            "QT_factor": 0.0,
            "conductivity": 45.0,
        },
    }
    if damage:
        physics["damage"] = {
            "enabled": True,
            "model": "phase_field",
            "coupling": "staggered",
            "pf_type": "spall",
            "solver_approach": "explicit",
            "pf_viscosity": 0.002,
        }
        material.update(
            type="PowerLawModel",
            PF_model={
                "pf_type": "spall",
                "params": {"ell": 0.2, "Gc": 0.1, "kappa": 1e-8, "xi": 1.0, "a1": 1.0, "a2": 0.0},
            },
            Plastic={
                "sigma0": 2.0e7,
                "eps0": 0.01,
                "n": 0.2,
                "edot0": 1.0,
                "m": 0.0,
                "k": 0.0,
                "T_ref": 293.0,
                "T_melt": 1500.0,
            },
        )
    return SimConfig(
        allow_experimental=distributed,
        allow_pfczm_nonconvex_onset=damage,
        parallel={
            "decomposition": "centroid_slab",
            "check_ghosts": 1,
            "debug": debug,
            "refresh_every": 2 if debug else 0,
        }
        if distributed
        else {},
        name="explicit_hex8_cut",
        mesh={"file": str(path), "element_type": "hex8", "dim": 3, "scale_factor": 1.0},
        physics=physics,
        materials=[material],
        boundary_conditions=bc,
        solver={
            "time": {"total": STEPS * DT, "dt": DT, "cfl_factor": 0.8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        output={
            "directory": str(directory / ("out" if distributed else "serial")),
            "frequency": 100,
            "fields": [],
        },
        optimization={"ti_type": "f64"},
    )


def _initial_displacement(points):
    x, y, z = points.T
    return 1e-4 * np.column_stack((x**2, x * y, -2.0 * x * z))


def _solve(manager, u):
    strategy = manager.strategy
    sim = manager.components.fe_operators["mechanical"].sim
    sim.Displacement.from_numpy(u)
    sim.Displacement0.from_numpy(u)
    if getattr(manager.config.physics.damage, "enabled", False):
        # Smooth tensile extension of a specimen, initially below its yield stress.
        velocity = np.zeros_like(u)
        velocity[:, 0] = 10.0 * sim.position.to_numpy()[:, 0]
        sim.Velocity.from_numpy(velocity)
        sim.Velocity0.from_numpy(velocity)
    history = {}
    advance = strategy._advance_execution_step

    def observe(step):
        if step == 0:
            history["0/Displacement"] = sim.Displacement.to_numpy()
            history["0/Velocity"] = sim.Velocity.to_numpy()
            history["mass"] = strategy._lumped_mass.reshape(-1, 3).copy()
            history["start residual"] = sim.Force.to_numpy()
            history["start acceleration"] = sim.Acceleration.to_numpy()
        result = advance(step)
        assert result.converged and np.isclose(result.dt, DT, rtol=1e-12, atol=0.0)
        fields = ["Force", "Displacement", "Acceleration", "Velocity", "Stress", "Strain"]
        if getattr(manager.config.physics.damage, "enabled", False):
            fields.append("Phi")
        for name in fields:
            history[f"{step + 1}/{name}"] = getattr(sim, name).to_numpy()
        return result

    with patch.object(strategy, "_advance_execution_step", side_effect=observe):
        manager.run()
    assert strategy._time == STEPS * DT
    return history


def mesh(size):
    points, conn = _two_hex_mesh()
    if size == 3:
        points[points[:, 0] == 1.0, 0] = 0.5
        shifted = points[conn[0]] + [0, 1, 0]
        coords = points.tolist()
        rows = []
        for xyz in shifted.tolist():
            if xyz not in coords:
                coords.append(xyz)
            rows.append(coords.index(xyz))
        points, conn = np.array(coords), np.vstack((conn, rows))
    return points, conn


def rank_program(ctx, directory, size, damage, fault=None, debug=False):
    from tifem.parallel.runtime import ParallelFailure
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    points, conn = mesh(size)
    distributed = ctx.size > 1
    cfg = config(directory, points, conn, damage, distributed, debug)
    if fault == "config":
        previous_hook = sys.excepthook

        path = directory / ("missing.yaml" if ctx.rank else "config.yaml")
        try:
            UnifiedSimManager(path)
        except RuntimeError as exc:
            assert sys.excepthook is previous_hook
            return str(exc)
        raise AssertionError("config failure did not reach this rank")
    if fault == "regions":
        cfg.materials[0].regions = [0, 7]
        try:
            UnifiedSimManager(config=cfg, context=ctx)
        except Exception as exc:
            return str(exc)
        raise AssertionError("the unknown region was accepted")

    previous_hook = sys.excepthook
    manager = UnifiedSimManager(config=cfg, context=None if size == 3 and not debug else ctx)
    if distributed:
        assert sys.excepthook is not previous_hook
    if distributed:
        local = manager.parallel_run.local
        u = _initial_displacement(local.points)
        u[~local.owned_mask] = 42.0
        if fault == "inversion":
            u[local.points[:, 0] == 3.0, 0] = -4.0
        if fault == "step_inversion" and ctx.rank == 1:
            apply_bcs = manager.strategy._apply_displacement_bcs

            def invert():
                apply_bcs()
                displacement = manager.Displacement.to_numpy()
                displacement[local.points[:, 0] == 3.0, 0] = -4.0
                manager.Displacement.from_numpy(displacement)

            manager.strategy._apply_displacement_bcs = invert
        if fault == "output" and ctx.rank == 1:

            def fail_output(*args, **kwargs):
                raise OSError("local output failure")

            manager.strategy._output_mgr.write_step = fail_output
        if fault == "skipped_damage":
            strategy = manager.strategy
            sweep = strategy._forward_euler_damage

            def skip_sweep(tag):
                with patch.object(strategy, "_pf_op", None):
                    sweep(tag)
                if ctx.rank == 1:
                    raise RuntimeError("failure after skipped damage sweep")

            strategy._forward_euler_damage = skip_sweep
        if fault == "damage_abort" and ctx.rank == 1:
            operator = manager.components.fe_operators["phase_field"]
            assemble = operator.assemble_residual

            def fail_damage(**kwargs):
                if manager.strategy._step_count:
                    raise RuntimeError("local damage residual failure")
                return assemble(**kwargs)

            operator.assemble_residual = fail_damage
        if fault == "abort" and ctx.rank == 1:
            update = manager.strategy._update_stress

            def fail():
                if manager.strategy._step_count:
                    raise RuntimeError("local force failure")
                update()

            manager.strategy._update_stress = fail
        if fault == "pack_abort" and ctx.rank == 1:
            # Fails while packing the force assembly, after the peer has posted its half.
            import tidist.pack

            force = manager.components.fe_operators["mechanical"].sim.Force
            gather_rows = tidist.pack.gather_rows

            def fail_pack(field, *args):
                if field is force and manager.strategy._step_count:
                    raise RuntimeError("local pack failure")
                return gather_rows(field, *args)

            tidist.pack.gather_rows = fail_pack
        if fault == "refresh_abort" and ctx.rank == 1:
            # Fails after the owners have summed the force, before the ghost refresh.
            schedule = manager.parallel_run.vector
            refresh = schedule.refresh

            def fail_refresh(field, timeout=None):
                if manager.strategy._step_count:
                    raise RuntimeError("local failure between reduction and refresh")
                return refresh(field, timeout)

            schedule.refresh = fail_refresh
        if fault == "debug_refresh_abort" and ctx.rank == 1:
            # Fails in the step's debug refresh of the displacement (ParallelRun.refresh).
            schedule = manager.parallel_run.vector
            refresh = schedule.refresh
            displacement = manager.components.fe_operators["mechanical"].sim.Displacement

            def fail_debug_refresh(field, timeout=None):
                if field is displacement and manager.strategy._step_count:
                    raise RuntimeError("local debug refresh failure")
                return refresh(field, timeout)

            schedule.refresh = fail_debug_refresh
        if fault in ("host_assembly_abort", "ghost_check_abort") and ctx.rank == 1:
            # host_assembly_abort: after the owners have summed the lumped mass, before its
            # ghost refresh (ParallelRun.assemble_host at the start). ghost_check_abort: the
            # ghost comparison after a step (ParallelRun.finish_step).
            schedule = manager.parallel_run.vector
            refresh_ghosts = schedule.refresh_ghosts
            in_steps = fault == "ghost_check_abort"

            def fail_refresh_ghosts(values, timeout=None):
                if bool(manager.strategy._step_count) == in_steps:
                    raise RuntimeError("local host exchange failure")
                return refresh_ghosts(values, timeout)

            schedule.refresh_ghosts = fail_refresh_ghosts
    else:
        u = _initial_displacement(points)
    try:
        fields = _solve(manager, u)
    except ParallelFailure as exc:
        if fault:
            return str(exc)
        raise
    finally:
        assert sys.excepthook is previous_hook
    assert fault is None
    strategy = manager.strategy
    controls = (
        strategy._dt_base,
        strategy._dt_floor,
        strategy._cfl_h0,
        *(driver.dt_diff for driver in getattr(strategy, "_reaction_drivers", ())),
    )
    if distributed:
        return (
            local.node_ids,
            local.element_ids,
            fields,
            manager.parallel_run.max_ghost_ulp,
            controls,
        )
    return fields, controls


def damage_substeps(ctx):
    """Only the second rank observes a tangent large enough to split the sweep."""
    from tifem.parallel.runtime import ParallelRun
    from tifem.Sim_managers.strategies._pf_helper import SPALL
    from tifem.Sim_managers.strategies.explicit_forward_euler_pff import (
        ExplicitForwardEulerPFFStrategy,
        _ReactionDriver,
    )

    driver = _ReactionDriver(np.array([4.0 * ctx.rank]), 1.0, 0.0, None, SPALL)
    strategy = object.__new__(ExplicitForwardEulerPFFStrategy)
    run = object.__new__(ParallelRun)
    run.status = ctx.status.step_status(scalars={"max": "max"})
    strategy.parallel_run = run
    strategy._reaction_drivers = (driver,)
    strategy._dt = 1.0
    strategy._cfl_factor = 0.5
    return strategy._damage_substeps(SPALL), driver.last_k2()


def coupled_step_sizes(ctx):
    """Agree on the next step of two damage drivers whose maxima sit on different ranks.

    Rank 0 holds the largest spall tangent, rank 1 the largest shear tangent and the shortest
    element. Returns what each rank reads back and the resulting reaction-limited step.
    """
    from types import SimpleNamespace

    from tifem.parallel.runtime import TANGENT_SLOTS, ParallelRun
    from tifem.Sim_managers.strategies._pf_helper import SHEAR, SPALL
    from tifem.Sim_managers.strategies.explicit_forward_euler_pff import (
        ExplicitForwardEulerPFFStrategy,
        _ReactionDriver,
    )

    tangents = ((9.0, 2.0), (4.0, 7.0))[ctx.rank]
    drivers = tuple(
        _ReactionDriver(np.array([k2]), 1.0, 0.0, 1.0, tag)
        for k2, tag in zip(tangents, (SPALL, SHEAR), strict=True)
    )
    run = object.__new__(ParallelRun)
    run.options = SimpleNamespace(check_ghosts=0)
    run.status = ctx.status.step_status(
        scalars={"min": "min", **dict.fromkeys(TANGENT_SLOTS, "max")}
    )
    checks = []
    check = run.status.check

    def counted(*args, **kwargs):
        checks.append(1)
        return check(*args, **kwargs)

    run.status.check = counted
    strategy = object.__new__(ExplicitForwardEulerPFFStrategy)
    strategy.parallel_run = run
    strategy._sim = None
    strategy._step_count = 1
    strategy._reaction_drivers = drivers
    strategy._min_current_dilatational_length = lambda sim, displaced: (3.0, 2.0)[ctx.rank]
    strategy._cfl_factor = 0.5
    strategy._dt_base = 1.0
    run.finish_step(strategy, True)
    return (
        [driver.last_k2() for driver in drivers],
        run.next_length,
        len(checks),
        strategy._reaction_limited_dt(),
    )
