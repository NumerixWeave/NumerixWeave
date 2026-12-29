"""Rank programs for the exchange bookkeeping of distributed explicit dynamics."""

import numpy as np


def exchange_counts(ctx, directory, damage):
    """Run the two-element cut deck; return each bound field's exchange counters, the
    ordered exchange passes, the schedule each field is bound to, the aliases and the number of
    force products of the start-mesh frequency bound."""
    import tidist.schedule
    from _helpers.parallel_explicit import _initial_displacement, _solve, config, mesh
    from tidist.field import DistributedField
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # Record every pass in order: bound field passes run FieldExchange.exchange (resolved at
    # binding, so patched before the run is built), host passes the public host methods.
    passes = []
    exchange = tidist.schedule.FieldExchange.exchange

    def record_exchange(self, entry, timeout=None):
        passes.append((id(self.field), entry.name))
        return exchange(self, entry, timeout)

    host = {}
    for method in ("assemble_host", "refresh_host"):
        original = getattr(DistributedField, method)

        def record_host(self, rows, *args, _original=original, _method=method, **kwargs):
            passes.append((self.name, _method))
            return _original(self, rows, *args, **kwargs)

        host[method] = original
        setattr(DistributedField, method, record_host)
    tidist.schedule.FieldExchange.exchange = record_exchange
    try:
        cfg = config(directory, *mesh(2), damage, True)
        manager = UnifiedSimManager(config=cfg, context=ctx)
        run = manager.parallel_run
        _solve(manager, _initial_displacement(run.local.points))
    finally:
        tidist.schedule.FieldExchange.exchange = exchange
        for method, original in host.items():
            setattr(DistributedField, method, original)
    names = {id(field.storage): field.name for field in run.fields.values()}
    ordered = [(names.get(key, key), op) for key, op in passes]
    fields = {name: field.counters()["calls"] for name, field in run.fields.items()}
    fields["host vector"] = run.host_vector.counters()["calls"]
    fields["host scalar"] = run.host_scalar.counters()["calls"]
    schedules = {
        name: (field.schedule is run.vector, field.schedule is run.scalar)
        for name, field in [
            *run.fields.items(),
            ("host vector", run.host_vector),
            ("host scalar", run.host_scalar),
        ]
    }
    # Names bound to the same storage (an archive kept in place) share one field.
    aliases = {
        name: sorted(other for other, f in run.fields.items() if f is field)
        for name, field in run.fields.items()
    }
    return (
        fields,
        schedules,
        manager.strategy._step_count,
        ctx.schedules.built,
        aliases,
        {name: field.name for name, field in run.fields.items()},
        ordered,
        run.vector is not run.scalar,
        manager.strategy._stable_courant_products,
    )


def declarations(ctx, routes):
    """Check this rank's declarations of ``routes[ctx.rank]`` on two real mesh pieces."""
    from _helpers.parallel_programs import box_mesh
    from tidist.requirements import CapabilityRequirements
    from tifem.parallel.decomposition import centroid_slab
    from tifem.parallel.runtime import route_requirements

    points, conn = box_mesh(4, 1, 1)
    piece = centroid_slab(points, conn, ctx.size, "x").pieces[ctx.rank]
    layouts = [piece.layout("node", c, np.float64) for c in ((3,), ())]
    try:
        CapabilityRequirements.check(ctx, route_requirements(routes[ctx.rank], *layouts))
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None
