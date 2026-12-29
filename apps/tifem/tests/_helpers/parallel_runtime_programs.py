"""Rank programs for ParallelRun's exchange entry points on a small box mesh.

The run is built from its exchange setup alone (no config, mesh file or manager), on the
centroid-slab pieces of a 4 x 1 x 1 HEX8 box: each piece borrows the run's two node
schedules, as in a simulation.
"""

from types import SimpleNamespace

import numpy as np


def minimal_run(ctx, route="powerlaw_spall"):
    from _helpers.parallel_programs import box_mesh
    from tifem.parallel.decomposition import centroid_slab
    from tifem.parallel.runtime import ParallelRun

    points, conn = box_mesh(4, 1, 1)
    piece = centroid_slab(points, conn, ctx.size, "x").pieces[ctx.rank]
    run = object.__new__(ParallelRun)
    run._start(ctx, SimpleNamespace(debug=False, check_ghosts=0, refresh_every=0))
    run._setup_exchanges(piece, route)
    return run, piece


def sim_fields(count, names):
    import taichi as ti

    fields = {}
    for name in names:
        if name in ("Force", "Displacement", "Velocity", "Acceleration"):
            fields[name] = ti.Vector.field(3, ti.f64, shape=count)
        else:
            fields[name] = ti.field(ti.f64, shape=count)
    return SimpleNamespace(**fields)


def host_buffer_on_one_rank(ctx, operation):
    """Rank 1 passes a read-only host array; return the failure each rank raises."""
    from tifem.parallel.runtime import ParallelFailure

    run, piece = minimal_run(ctx)
    rows = np.zeros((len(piece.node_ids), 3))
    if ctx.rank == 1:
        rows.flags.writeable = False
    call = run.assemble_host if operation == "assemble" else run.refresh_host
    try:
        call(rows)
    except ParallelFailure as exc:
        return str(exc)
    return None


def field_missing_on_one_rank(ctx):
    """Rank 1's state lacks ``Force_phi``; return the failure each rank raises."""
    from tifem.parallel.runtime import ParallelFailure

    run, piece = minimal_run(ctx)
    names = ["Force", "Phi", "Mass_phi", "Force_phi"]
    if ctx.rank == 1:
        names.remove("Force_phi")
    try:
        run.bind_fields(sim_fields(len(piece.node_ids), names))
    except ParallelFailure as exc:
        return str(exc)
    return None


def replacements(ctx):
    """Named checks of how assemblies follow replaced packing wrappers and schedule
    arguments."""
    import tidist.pack

    original = tidist.pack.gather_rows
    calls = {"n": 0}

    def counting(field, *args):
        calls["n"] += 1
        return original(field, *args)

    checks = {}
    # A wrapper replaced before the run is built is followed from the first exchange.
    tidist.pack.gather_rows = counting
    try:
        run, piece = minimal_run(ctx)
        sim = sim_fields(len(piece.node_ids), ["Force"])
        run.bind_fields(sim)
        run.assemble(sim.Force)
        checks["wrapper_installed_before_the_run_is_followed"] = calls["n"] > 0
    finally:
        tidist.pack.gather_rows = original
    calls["n"] = 0
    run.assemble(sim.Force)
    checks["restored_wrapper_leaves_no_schedule_attributes"] = not any(
        name in schedule.__dict__
        for schedule in (run.vector, run.scalar)
        for name in ("refresh", "assemble")
    )
    checks["restored_wrapper_is_not_called"] = calls["n"] == 0

    # A wrapper replaced between the promise and the assembly is followed by the assembly.
    run.expect_assembly(sim.Force)
    tidist.pack.gather_rows = counting
    try:
        run.assemble(sim.Force)
    finally:
        tidist.pack.gather_rows = original
    checks["replacement_after_the_promise_is_followed"] = calls["n"] > 0
    run.assemble(sim.Force)

    # The schedule argument of the base signature is kept and checked.
    run.expect_assembly(sim.Force, run.vector)
    run.assemble(sim.Force, run.vector)
    try:
        run.assemble(sim.Force, run.scalar)
        checks["wrong_schedule_refused"] = False
    except ValueError:
        checks["wrong_schedule_refused"] = True
    try:
        run.expect_assembly(sim.Force, run.scalar)
        checks["wrong_schedule_refused_before_the_promise"] = False
    except ValueError:
        checks["wrong_schedule_refused_before_the_promise"] = run.status.promised is None
    return checks
