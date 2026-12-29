"""Per-rank programs for the distributed-field tests.

``run_ranks`` imports these by name in the spawned ranks. Each takes the rank's
``DistributedContext`` first and returns plain data for the test to check.

The expected values come from the slab rule and from the hand-written ownership of the quad
mesh below, not from the layouts under test.

No ``from __future__ import annotations`` here: Taichi reads kernel annotations at runtime.
"""

import itertools
import math
import sys

import numpy as np
from _helpers.tidist_schedule_programs import QUADS, RANK_LABELS, contribution, quad_pieces

from tidist.field import DistributedField, Footprint, SchedulePool
from tidist.partition import NodePartition, SlabPartition
from tidist.schedule import ScheduleError

SENTINEL = -7
"""What ghost and padding entries hold before an exchange."""

COMPONENTS = ((), (3,), (3, 3))

# The quad mesh of tidist_schedule_programs, its ownership worked out by hand: a node belongs
# to the lowest label among the elements touching it; label 7 is rank 0, 2 rank 1, 5 rank 2.
#   e0 (label 7): nodes 0 1 4 3    e1 (label 2): nodes 1 2 5 4
#   e2 (label 5): nodes 3 4 7 6    e3 (label 2): nodes 4 5 8 7
QUAD_HOLDERS = {
    0: (0,),
    1: (0, 1),
    2: (1,),
    3: (0, 2),
    4: (0, 1, 2),
    5: (1,),
    6: (2,),
    7: (1, 2),
    8: (1,),
}
"""Global node -> ranks holding it."""
QUAD_OWNER = {0: 0, 1: 1, 2: 1, 3: 2, 4: 1, 5: 1, 6: 2, 7: 1, 8: 1}
"""Global node -> owner rank."""


def global_value(gid, comp, trial):
    """The owner's value of component ``comp`` of global entity ``gid`` at ``trial``."""
    return 1000 * trial + 10 * gid + comp + 0.25


def _ti_dtype(dtype):
    import taichi as ti

    return {
        np.dtype(np.float64): ti.f64,
        np.dtype(np.float32): ti.f32,
        np.dtype(np.int32): ti.i32,
        np.dtype(np.int64): ti.i64,
    }[np.dtype(dtype)]


def make_storage(layout):
    import taichi as ti

    dtype = _ti_dtype(layout.dtype)
    shape = layout.field_shape
    if len(layout.components) == 2:
        return ti.Matrix.field(*layout.components, dtype, shape=shape)
    if len(layout.components) == 1:
        return ti.Vector.field(layout.components[0], dtype, shape=shape)
    return ti.field(dtype, shape=shape)


def poison_value(dtype):
    dtype = np.dtype(dtype)
    return np.nan if dtype.kind == "f" else np.iinfo(dtype).min


def is_poison(values, dtype):
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        return np.isnan(values)
    return values == np.iinfo(dtype).min


def reference_slab(shape, size, axis, halo, periodic, rank, trailing=()):
    """Global flat ID of every storage point of ``rank`` (-1 where none) and the owned mask,
    enumerated from the slab rule: rank r owns planes ``[r*(N//R) + min(r, N%R), ...)``,
    stored after ``halo`` ghost planes, padded to ``ceil(N/R) + 2*halo``."""
    extent = shape[axis]
    base, extra = divmod(extent, size)
    start = rank * base + min(rank, extra)
    n = base + (rank < extra)
    storage_extent = -(-extent // size) + 2 * halo
    storage = [*shape, *trailing]
    storage[axis] = storage_extent
    global_shape = (*shape, *trailing)
    ids = np.full(storage, -1, dtype=np.int64)
    owned = np.zeros(storage, dtype=bool)
    for index in itertools.product(*(range(s) for s in storage)):
        s = index[axis]
        if s >= n + 2 * halo:
            continue
        g = s - halo + start
        if periodic:
            g %= extent
        elif not 0 <= g < extent:
            continue
        point = list(index)
        point[axis] = g
        ids[index] = np.ravel_multi_index(tuple(point), global_shape)
        owned[index] = halo <= s < halo + n
    return ids.reshape(-1), owned.reshape(-1)


def values_of(gids, ncomp, trial, dtype, fill=SENTINEL):
    """``(points, ncomp)`` owner values for global IDs, ``fill`` where the ID is -1."""
    flat = np.empty((len(gids), ncomp), dtype=np.dtype(dtype))
    for c in range(ncomp):
        flat[:, c] = global_value(gids, c, trial)
    flat[gids < 0] = fill
    return flat


def slab_refresh(ctx, shape, axis, halo, periodic, check, trailing, dtype="f8"):
    """Refresh, split refresh with its send snapshot, and the host refresh, on slab fields of
    every component shape. Returns named checks per component shape."""
    partition = SlabPartition(shape, ctx.size, axis=axis, halo=halo, periodic=periodic)
    gids, owned = reference_slab(shape, ctx.size, axis, halo, periodic, ctx.rank, trailing)
    receiving = (~owned) & (gids >= 0)
    padding = gids < 0
    pool = SchedulePool(ctx)
    out = {}
    for components in COMPONENTS:
        layout = partition.layout("point", components, dtype, rank=ctx.rank, trailing=trailing)
        shaped = (*layout.field_shape, *components)
        storage = make_storage(layout)
        field = DistributedField.bind(
            storage,
            layout,
            schedule=pool,
            footprint=Footprint(depth=halo),
            check=check,
            name=f"u{len(components)}",
        )
        ncomp = math.prod(components)
        expected = [values_of(gids, ncomp, trial, dtype) for trial in (0, 1)]
        starts = []
        for e in expected:
            start = e.copy()
            start[~owned] = SENTINEL
            starts.append(start)
        storage.from_numpy(starts[0].reshape(shaped))
        field.refresh()
        got = storage.to_numpy().reshape(-1, ncomp)
        checks = {
            "refresh": bool(np.array_equal(got, expected[0])),
            "padding_untouched": bool(np.all(got[padding] == SENTINEL)),
        }
        # Split refresh: the owned values change between begin and finish; the ghosts must
        # receive the values packed at begin.
        storage.from_numpy(starts[1].reshape(shaped))
        pending = field.begin_refresh()
        between = storage.to_numpy().reshape(-1, ncomp)
        if check:
            checks["poisoned_before_finish"] = bool(np.all(is_poison(between[receiving], dtype)))
        else:
            checks["poisoned_before_finish"] = bool(np.all(between[receiving] == SENTINEL))
        later = starts[1].copy()
        later[owned] += 3
        storage.from_numpy(later.reshape(shaped))
        field.finish_refresh(pending)
        got = storage.to_numpy().reshape(-1, ncomp)
        checks["snapshot"] = bool(
            np.array_equal(got[receiving], expected[1][receiving])
            and np.array_equal(got[owned], later[owned])
            and np.all(got[padding] == SENTINEL)
        )
        try:
            field.finish_refresh(pending)
            checks["double_finish_refused"] = False
        except ScheduleError:
            checks["double_finish_refused"] = True
        # Host path, with poisoning in check mode.
        host = starts[0].reshape(shaped).copy()
        if check:
            probe = host.copy()
            field.schedule.poison_host(probe)
            probe = probe.reshape(-1, ncomp)
            checks["poison_host_receives_only"] = bool(
                np.all(is_poison(probe[receiving], dtype))
                and np.array_equal(probe[owned], starts[0][owned])
                and np.all(probe[padding] == SENTINEL)
            )
        field.refresh_host(host)
        checks["refresh_host"] = bool(np.array_equal(host.reshape(-1, ncomp), expected[0]))
        counters = field.counters()
        checks["counted"] = counters["calls"] == {
            "refresh": 1,
            "begin_refresh": 1,
            "assemble": 0,
            "publish": 0,
            "refresh_host": 1,
            "assemble_host": 0,
        }
        out[str(components)] = checks
    out["schedules"] = len(pool)
    return out


def node_assembly(ctx, trials):
    """Refresh, reverse sum, publication and the host path on the three-piece quad mesh.

    Returns per component shape the raw bytes of the field after each operation, for the
    test to compare with a serial rank-order sum, plus named checks and the counters.
    """
    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    gids = piece.node_ids
    owned = np.array([QUAD_OWNER[int(g)] == ctx.rank for g in gids])
    pool = SchedulePool(ctx)
    out = {"node_ids": gids.tolist(), "layouts": {}}
    for components in COMPONENTS:
        layout = piece.layout("node", components, np.float64)
        storage = make_storage(layout)
        field = DistributedField.bind(
            storage,
            layout,
            schedule=pool,
            footprint=Footprint(depth=1, assemble=True),
            check=True,
            name=f"f{len(components)}",
        )
        ncomp = math.prod(components)
        shape = (*layout.field_shape, *components)
        record = {"refresh": [], "assembled": [], "published": [], "host": [], "checks": {}}
        refusals = record["checks"]
        for trial in range(trials):
            values = values_of(gids, ncomp, trial, np.float64)
            start = values.copy()
            start[~owned] = 42.0
            storage.from_numpy(start.reshape(shape))
            field.refresh()
            record["refresh"].append(
                bool(np.array_equal(storage.to_numpy().reshape(-1, ncomp), values))
            )

            mine = np.array(
                [[contribution(int(g), ctx.rank, c, trial) for c in range(ncomp)] for g in gids]
            )
            pending = field.prepare_assembly()
            storage.from_numpy(mine.reshape(shape))
            field.assemble(pending=pending)
            record["assembled"].append(storage.to_numpy().tobytes())
            refusals.setdefault("resubmission_refused", []).append(_refused(field.assemble))
            refusals.setdefault("consumed_record_refused", []).append(
                _refused(lambda p=pending, f=field: f.assemble(pending=p))
            )

            pending = field.prepare_assembly(publish=True)
            storage.from_numpy(mine.reshape(shape))
            field.assemble(publish=True, pending=pending)
            record["published"].append(storage.to_numpy().tobytes())
            refusals.setdefault("post_publish_resubmission_refused", []).append(
                _refused(lambda f=field: f.assemble(publish=True))
            )

            host = mine.reshape(shape).copy()
            pending = field.prepare_assembly(publish=True)
            field.assemble_host(host, publish=True, pending=pending)
            record["host"].append(host.tobytes())
        pending = field.prepare_assembly(publish=False)
        refusals["publish_mismatch_refused"] = [
            _refused(lambda p=pending, f=field: f.assemble(publish=True, pending=p))
        ]
        field.assemble(publish=False, pending=pending)
        record["counters"] = field.counters()
        out["layouts"][str(components)] = record
    return out


def _refused(call):
    try:
        call()
    except ScheduleError:
        return True
    return False


def pool_and_counters(ctx):
    """Pool reuse by layout key, reserved slots, per-field counters on a shared schedule and
    overlapping split refreshes with different payloads."""
    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    pool = SchedulePool(ctx)
    built = ctx.schedules.built
    foot = Footprint(depth=1, assemble=True)

    def bind(layout, schedule=pool, footprint=foot, check=False, name=None):
        return DistributedField.bind(
            make_storage(layout),
            layout,
            schedule=schedule,
            footprint=footprint,
            check=check,
            name=name,
        )

    vec = piece.layout("node", (3,), np.float64)
    a = bind(vec, name="a")
    b = bind(piece.layout("node", (3,), np.float64), name="b")  # same key, new layout object
    rebuilt = quad_pieces()[RANK_LABELS[ctx.rank]]  # same piece, new object
    e = bind(rebuilt.layout("node", (3,), np.float64), name="e")
    c = bind(vec, schedule=pool.reserve("early"), name="c")
    d = bind(vec, schedule=pool.reserve("early"), name="d")
    read_only = bind(vec, footprint=Footprint(depth=1), name="read-only")
    others = [
        bind(piece.layout("node", (), np.float64), name="scalar"),
        bind(piece.layout("node", (3,), np.float32), name="f32"),
        bind(vec, check=True, name="checked"),
        bind(vec, schedule=pool.reserve("late"), name="late"),
    ]
    local = bind(vec, footprint=Footprint(depth=0), name="local")
    checks = {
        "shared": a.schedule is b.schedule is e.schedule,
        "footprint_not_in_key": read_only.schedule is a.schedule,
        "slot_shared": c.schedule is d.schedule,
        "slot_separate": c.schedule is not a.schedule,
        "distinct": len({id(f.schedule) for f in (a, c, *others)}) == 6,
        "no_exchange_no_schedule": local.schedule is None,
        "built": ctx.schedules.built - built == 6,
        "pool_size": len(pool) == 6,
    }

    gids = piece.node_ids
    owned = np.array([QUAD_OWNER[int(g)] == ctx.rank for g in gids])
    values = [values_of(gids, 3, trial, np.float64) for trial in (0, 7)]
    starts = []
    for v in values:
        s = v.copy()
        s[~owned] = SENTINEL
        starts.append(s)
    for field in (a, b):
        field.storage.from_numpy(starts[0])
    a.refresh()
    a.refresh()
    b.refresh()
    ca, cb = a.counters(), b.counters()
    checks["calls_attributed"] = ca["calls"]["refresh"] == 2 and cb["calls"]["refresh"] == 1
    checks["shared_sequence"] = a.schedule.sequence == 3
    checks["seconds"] = ca["seconds"] > 0.0 and math.isfinite(ca["seconds"])

    # Overlapping split refreshes with different payloads: a and c are on different
    # schedules and may overlap; b shares a's schedule and must wait.
    a.storage.from_numpy(starts[0])
    c.storage.from_numpy(starts[1])
    pa = a.begin_refresh()
    pc = c.begin_refresh()
    checks["shared_overlap_refused"] = _refused(b.begin_refresh)
    c.finish_refresh(pc)
    a.finish_refresh(pa)
    checks["overlap_a"] = bool(np.array_equal(a.storage.to_numpy(), values[0]))
    checks["overlap_c"] = bool(np.array_equal(c.storage.to_numpy(), values[1]))
    return {"checks": checks, "a": ca, "b": cb}


def refusals(ctx):
    """Bindings and calls that must be refused, on one rank; returns exception type names."""
    partition = SlabPartition((6, 2), 1, halo=1)
    slab = partition.layout("point", (), np.float64, rank=0)
    wide = SlabPartition((6, 2), 1, halo=2).layout("point", (), np.float64, rank=0)
    nodes = quad_pieces()[RANK_LABELS[0]].layout("node", (3,), np.float64)
    pool = SchedulePool(ctx)
    built = ctx.schedules.built
    cases = {
        "slab_depth_past_halo": lambda: DistributedField.bind(
            make_storage(slab), slab, schedule=pool, footprint=Footprint(depth=2)
        ),
        "slab_depth_below_halo": lambda: DistributedField.bind(
            make_storage(wide), wide, schedule=pool, footprint=Footprint(depth=1)
        ),
        "slab_assembly": lambda: DistributedField.bind(
            make_storage(slab), slab, schedule=pool, footprint=Footprint(depth=1, assemble=True)
        ),
        "node_depth_two": lambda: DistributedField.bind(
            make_storage(nodes), nodes, schedule=pool, footprint=Footprint(depth=2)
        ),
        "storage_mismatch": lambda: DistributedField.bind(
            make_storage(slab), nodes, schedule=pool, footprint=Footprint()
        ),
        "negative_depth": lambda: Footprint(depth=-1),
        "not_a_pool": lambda: DistributedField.bind(
            make_storage(slab), slab, schedule="shared", footprint=Footprint()
        ),
    }
    out = {}
    for name, case in cases.items():
        try:
            case()
            out[name] = None
        except Exception as exc:
            out[name] = type(exc).__name__
    out["nothing_built_by_refusals"] = ctx.schedules.built == built
    local = DistributedField.bind(
        make_storage(slab), slab, schedule=pool, footprint=Footprint(depth=0), name="local"
    )
    out["no_exchange_no_schedule"] = local.schedule is None and ctx.schedules.built == built
    out["refresh_without_reads"] = "ScheduleError" if _refused(local.refresh) else None
    out["slab_assemble_call"] = "ScheduleError" if _refused(local.assemble) else None
    host_only = DistributedField.bind(None, slab, schedule=pool, footprint=Footprint(), name="h")
    out["storage_none_refresh"] = "ScheduleError" if _refused(host_only.refresh) else None
    values = np.arange(slab.num_points, dtype=np.float64).reshape(slab.field_shape)
    host_only.refresh_host(values)  # periodic at R = 1? no: bounded, so nothing moves
    out["storage_none_host"] = bool(np.array_equal(values.reshape(-1), np.arange(slab.num_points)))
    out["bad_host_array"] = (
        "ScheduleError" if _refused(lambda: host_only.refresh_host(np.zeros(3))) else None
    )
    borrowed = ctx.schedules.layout(slab)
    field = DistributedField.bind(
        make_storage(slab), slab, schedule=borrowed, footprint=Footprint(), name="borrowed"
    )
    out["borrowed_schedule"] = field.schedule is borrowed
    try:
        DistributedField.bind(
            make_storage(slab), slab, schedule=borrowed, footprint=Footprint(), check=True
        )
        out["borrowed_check_mismatch"] = None
    except ScheduleError:
        out["borrowed_check_mismatch"] = "ScheduleError"
    return out


def borrowed_mismatch(ctx, case):
    """Every rank binds a layout to a schedule built for a different layout of the same
    storage shape; returns the error each rank raised."""
    if case == "topology":
        built = SlabPartition((7, 3), ctx.size, halo=1, periodic=True)
        bound = SlabPartition((7, 3), ctx.size, halo=1, periodic=False)
        a = built.layout("point", (), np.float64, rank=ctx.rank)
        b = bound.layout("point", (), np.float64, rank=ctx.rank)
    elif case == "axis":
        a = SlabPartition((6, 5), ctx.size, axis=0, halo=1).layout("point", (), "f8", rank=ctx.rank)
        b = SlabPartition((5, 6), ctx.size, axis=1, halo=1).layout("point", (), "f8", rank=ctx.rank)
    elif case == "halo":
        a = SlabPartition((8, 3), ctx.size, halo=1).layout("point", (), "f8", rank=ctx.rank)
        b = SlabPartition((4, 3), ctx.size, halo=2).layout("point", (), "f8", rank=ctx.rank)
    elif case == "piece":
        first = quad_pieces()[RANK_LABELS[ctx.rank]]
        shifted = NodePartition.from_element_labels(QUADS + 100, np.array([7, 2, 5, 2]))[
            RANK_LABELS[ctx.rank]
        ]
        a = first.layout("node", (), np.float64)
        b = shifted.layout("node", (), np.float64)
    elif case == "rank":
        partition = SlabPartition((7, 3), ctx.size, halo=1)
        a = partition.layout("point", (), np.float64, rank=ctx.rank)
        b = partition.layout("point", (), np.float64, rank=(ctx.rank + 1) % ctx.size)
    elif case in ("rows", "peers", "moved"):
        a, b = (p.layout("node", (), np.float64) for p in _hand_pieces(ctx.rank, case))
    assert a.field_shape == b.field_shape, (a.field_shape, b.field_shape)
    schedule = ctx.schedules.layout(a)
    if case == "rank":
        pool = SchedulePool(ctx)
        DistributedField.bind(make_storage(a), a, schedule=pool, footprint=Footprint(), name="x")
        target = pool  # a pool hit with the wrong rank's layout
    else:
        target = schedule
    depth = 1 if b.kind == "rows" else b.halo
    try:
        DistributedField.bind(
            make_storage(b), b, schedule=target, footprint=Footprint(depth=depth), name="y"
        )
    except ScheduleError as exc:
        return str(exc)
    return None


def _hand_pieces(rank, case):
    """Two mesh pieces per rank with the same storage shape, the second sending the same
    node IDs differently.

    ``rows``: two ranks; label 0 sends node 10 to label 1, from row 0 in the first piece
    (nodes 10, 20) and from row 1 in the second (nodes 5, 10). ``peers``: three ranks;
    label 0 sends node 10 to label 1 and node 20 to label 2, and the other way round in the
    second piece. ``moved``: two ranks hold the same two pieces, swapped in the second.
    """

    def piece(label, ids, owners, owned=None, ghosts=None):
        return NodePartition(
            label=label,
            node_ids=np.array(ids),
            node_owners=np.array(owners),
            owned_rows_by_peer={k: np.array(v) for k, v in (owned or {}).items()},
            ghost_rows_by_owner={k: np.array(v) for k, v in (ghosts or {}).items()},
        )

    if case == "rows":
        if rank == 0:
            return piece(0, [10, 20], [0, 0], {1: [0]}), piece(0, [5, 10], [0, 0], {1: [1]})
        same = piece(1, [10, 30], [0, 1], ghosts={0: [0]})
        return same, same
    if case == "peers":
        if rank == 0:
            return (
                piece(0, [10, 20], [0, 0], {1: [0], 2: [1]}),
                piece(0, [10, 20], [0, 0], {1: [1], 2: [0]}),
            )
        first, second = (10, 20) if rank == 1 else (20, 10)
        return (
            piece(rank, [first, 30 + rank], [0, rank], ghosts={0: [0]}),
            piece(rank, [second, 30 + rank], [0, rank], ghosts={0: [0]}),
        )
    # moved: label 0 owns node 10, label 1 ghosts it; same row counts on both pieces
    zero = piece(0, [10, 11], [0, 0], {1: [0]})
    one = piece(1, [10, 12], [0, 1], ghosts={0: [0]})
    return (zero, one) if rank == 0 else (one, zero)


def _counting_gathers(ctx):
    """Count the transport's object gathers from now on."""
    counts = {"n": 0}
    original = ctx.transport.allgather_object

    def counting(obj, timeout=None):
        counts["n"] += 1
        return original(obj, timeout)

    ctx.transport.allgather_object = counting
    return counts


def _bind_error(call):
    try:
        call()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def collective_bind(ctx):
    """A binding refused on one rank fails every rank; a schedule found in the pool on some
    ranks only is built on all; ranks that disagree on how they bind all raise the same
    error. Returns the outcomes and the gathers each binding ran."""
    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    vec = piece.layout("node", (3,), np.float64)
    pool = SchedulePool(ctx)
    gathers = _counting_gathers(ctx)
    out = {}
    wrong = piece.layout("node", (), np.float64) if ctx.rank == 1 else vec
    built = ctx.schedules.built
    out["refused"] = _bind_error(
        lambda: DistributedField.bind(
            make_storage(wrong), vec, schedule=pool, footprint=Footprint(), name="refused"
        )
    )
    out["built_after_refusal"] = ctx.schedules.built - built
    # Rank 1 binds its first field through a slot, the others through the shared pool; the
    # second field then finds the shared schedule on ranks 0 and 2 only.
    first = pool.reserve("side") if ctx.rank == 1 else pool
    gathers["n"] = 0
    x = DistributedField.bind(
        make_storage(vec), vec, schedule=first, footprint=Footprint(), name="x"
    )
    out["cold_gathers"] = gathers["n"]
    y = DistributedField.bind(
        make_storage(vec), vec, schedule=pool, footprint=Footprint(), name="y"
    )
    out["built_total"] = ctx.schedules.built - built
    out["y_reused_x"] = y.schedule is x.schedule
    gathers["n"] = 0
    z = DistributedField.bind(
        make_storage(vec), vec, schedule=pool, footprint=Footprint(), name="z"
    )
    out["warm_gathers"] = gathers["n"]
    out["z_reused_y"] = z.schedule is y.schedule
    gids = piece.node_ids
    owned = np.array([QUAD_OWNER[int(g)] == ctx.rank for g in gids])
    values = values_of(gids, 3, 2, np.float64)
    start = values.copy()
    start[~owned] = SENTINEL  # the refresh must write every ghost
    y.storage.from_numpy(start)
    y.refresh()
    out["y_refresh"] = bool(np.array_equal(y.storage.to_numpy(), values))
    out["ghosts_were_stale"] = bool((~owned).any())

    # Disagreements: each case must fail on every rank with the same message.
    borrowed = ctx.schedules.layout(vec)
    slot_a, slot_b = pool.reserve("a"), pool.reserve("b")
    for slot in (slot_a, slot_b):
        DistributedField.bind(make_storage(vec), vec, schedule=slot, footprint=Footprint())
    status = ctx.status.step_status(promises=True)
    with_status = SchedulePool(ctx, status=status)
    no_status = SchedulePool(ctx)
    foot = Footprint(depth=1, assemble=True)
    r = ctx.rank
    built = ctx.schedules.built
    cases = {
        "borrowed_and_pooled": lambda: DistributedField.bind(
            make_storage(vec),
            vec,
            schedule=borrowed if r == 0 else pool,
            footprint=Footprint(),
            name="m",
        ),
        "different_slots": lambda: DistributedField.bind(
            make_storage(vec),
            vec,
            schedule=slot_a if r == 0 else slot_b,
            footprint=Footprint(),
            name="s",
        ),
        "check_modes": lambda: DistributedField.bind(
            make_storage(vec),
            vec,
            schedule=pool,
            footprint=Footprint(),
            check=r == 1,
            name="c",
        ),
        "status_on_some_ranks": lambda: DistributedField.bind(
            make_storage(vec),
            vec,
            schedule=no_status if r == 1 else with_status,
            footprint=foot,
            name="st",
        ),
        "unreadable_layout": lambda: DistributedField.bind(
            make_storage(vec),
            None if r == 2 else vec,
            schedule=pool,
            footprint=Footprint(),
            name="u",
        ),
        "storage_not_a_field": lambda: DistributedField.bind(
            np.zeros(3) if r == 2 else make_storage(vec),
            vec,
            schedule=pool,
            footprint=Footprint(),
            name="n",
        ),
        "footprint_operations": lambda: DistributedField.bind(
            make_storage(vec),
            vec,
            schedule=pool,
            footprint=Footprint(depth=0, assemble=True) if r == 1 else Footprint(depth=1),
            name="o",
        ),
        "storage_for_the_replay": lambda: DistributedField.bind(
            None if r == 1 else make_storage(vec),
            vec,
            schedule=with_status,
            footprint=foot,
            name="rp",
        ),
        "duplicate_name": lambda: DistributedField.bind(
            make_storage(vec), vec, schedule=pool, footprint=Footprint(), name="y"
        ),
    }
    out["disagreements"] = {name: _bind_error(case) for name, case in cases.items()}
    out["built_by_disagreements"] = ctx.schedules.built - built
    return out


def rebind_and_status(ctx):
    """A schedule method replaced after binding takes effect after ``rebind``; a borrowed
    schedule carries the status it is bound with."""
    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    layout = piece.layout("node", (3,), np.float64)
    status = ctx.status.step_status(promises=True)
    schedule = ctx.schedules.layout(layout)
    field = DistributedField.bind(
        make_storage(layout),
        layout,
        schedule=schedule,
        footprint=Footprint(depth=1, assemble=True),
        name="force",
        status=status,
    )
    calls = {"n": 0}
    original = schedule.refresh

    def counting(target, timeout=None):
        calls["n"] += 1
        return original(target, timeout)

    schedule.refresh = counting
    field.refresh()
    before = calls["n"]
    field.rebind()
    field.refresh()
    pending = field.prepare_assembly()
    promised = status.promised is pending
    field.assemble(pending=pending)
    return {
        "status_kept": field.status is status,
        "before_rebind": before,
        "after_rebind": calls["n"],
        "promised_on_borrowed": promised,
        "cleared": status.promised is None,
    }


_FORBIDDEN = {
    "_check_field",
    "_check_values",
    "_pass",
    "_maps",
    "_post",
    "_take_in_flight",
    "_complete",
    "component_shape",
    "field_dtype",
    "_nm",
    "_inner_size",
    "gather_rows",
    "scatter_rows",
    "add_rows_csr",
    "gather_planes",
    "scatter_planes",
    "_poison_source",
    "plan_signature",
    "transfer_signature",
    "check",
    "promise",
    "allgather_array",
    "allgather_object",
}

TRANSPORT_RECORDS = {"PendingExchange", "_Posted", "Message", "_Send"}
"""Objects the loopback transport still constructs for every post: its exchange handle, the
record of what was posted, a checked copy of every message, and one queue item (with its
completion event) per message to another rank."""


def _messages(schedule, name):
    """(messages, messages to other ranks) of one post of pass ``name``."""
    p, rank = schedule.plan.passes[name], schedule.plan.rank
    return len(p.sends) + len(p.recvs), sum(1 for t in p.sends if t.peer != rank)


def hot_path(ctx, rounds):
    """What tidist runs per refresh and per assembly after warm-up.

    One round: the assembly (with publication) of a node field on a status, prepared before
    the measured part, a refresh of a slab field on the same status, and a split refresh. Returns
    per round the sorted ``(file, function)`` calls made in or from tidist's source, the
    objects constructed (by class), and the identity of each in-flight record handed to the
    transport, so the test can check that rounds repeat exactly, touch no validation, lookup
    or status collective, reuse their records, and construct only the transport's own
    per-post objects.
    """
    import tidist
    from tidist.schedule import ASSEMBLE, REFRESH

    root = tidist.__file__.rsplit("/", 1)[0]
    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    nodes = piece.layout("node", (3,), np.float64)
    slab = SlabPartition((7, 3), ctx.size, halo=1, periodic=True).layout(
        "point", (2,), np.float64, rank=ctx.rank
    )
    status = ctx.status.step_status(promises=True)
    watched = SchedulePool(ctx, status=status)
    force = DistributedField.bind(
        make_storage(nodes), nodes, schedule=watched, footprint=Footprint(1, True), name="force"
    )
    phi = DistributedField.bind(
        make_storage(slab), slab, schedule=watched, footprint=Footprint(1), name="phi", check=True
    )

    def measured(pending):
        # The promised assembly first: no other exchange on the status may run before it.
        force.assemble(publish=True, pending=pending)
        phi.refresh()
        p = phi.begin_refresh()
        phi.finish_refresh(p)

    measured(force.prepare_assembly(publish=True))  # warm-up: kernels compile, maps upload
    seen, built, flights = [], [], []
    for _ in range(rounds):
        pending = force.prepare_assembly(publish=True)  # the collective promise: not measured
        calls, objects, posted = [], {}, []

        def profiler(frame, event, arg, calls=calls, objects=objects, posted=posted):
            if event != "call":
                return
            code, caller = frame.f_code, frame.f_back
            inside = code.co_filename.startswith(root)
            from_inside = caller is not None and caller.f_code.co_filename.startswith(root)
            # tidist's own functions, and generated dataclass methods it calls; not the
            # threading or queue calls of a wait, whose number depends on timing.
            if not (inside or (from_inside and code.co_filename == "<string>")):
                return
            calls.append((code.co_filename.rsplit("/", 1)[-1], code.co_name))
            if code.co_name == "__init__":
                owner = type(frame.f_locals.get("self")).__name__
                objects[owner] = objects.get(owner, 0) + 1
            if code.co_name == "post" and caller is not None and "flight" in caller.f_locals:
                posted.append(id(caller.f_locals["flight"]))

        sys.setprofile(profiler)
        try:
            measured(pending)
        finally:
            sys.setprofile(None)
        seen.append(sorted(calls))
        built.append(objects)
        flights.append(sorted(posted))
    forbidden = sorted({name for calls in seen for _, name in calls} & _FORBIDDEN)
    posts = [(force.schedule, ASSEMBLE), (force.schedule, REFRESH), *[(phi.schedule, REFRESH)] * 2]
    counts = [_messages(schedule, name) for schedule, name in posts]
    return {
        "rounds": seen,
        "forbidden": forbidden,
        "constructed": built,
        "flights": flights,
        "posts": len(posts),
        "messages": sum(m for m, _ in counts),
        "remote_sends": sum(r for _, r in counts),
        "promise_cleared": status.promised is None,
    }


def entry_rules(ctx):
    """Each preparation is consumed by exactly one assembly, field or host path; refreshed
    and assembled values are not partials; refused calls consume nothing. Returns named
    checks."""
    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    layout = piece.layout("node", (3,), np.float64)
    status = ctx.status.step_status(promises=True)
    pool = SchedulePool(ctx, status=status)
    foot = Footprint(depth=1, assemble=True)
    f = DistributedField.bind(make_storage(layout), layout, schedule=pool, footprint=foot, name="f")
    g = DistributedField.bind(
        make_storage(layout), layout, schedule=pool.reserve("g"), footprint=foot, name="g"
    )
    free = SchedulePool(ctx)  # no status
    host_only = DistributedField.bind(None, layout, schedule=free, footprint=foot, name="h")
    plain = DistributedField.bind(
        make_storage(layout), layout, schedule=free.reserve("plain"), footprint=foot, name="p"
    )
    partials = np.array(
        [[contribution(int(x), ctx.rank, c, 0) for c in range(3)] for x in piece.node_ids]
    )
    checks = {}

    p = f.prepare_assembly()
    checks["no_record_while_prepared"] = _refused(f.assemble)
    checks["host_no_record_while_prepared"] = _refused(lambda: f.assemble_host(partials.copy()))
    checks["refresh_while_prepared"] = _refused(f.refresh)
    # A malformed host array is refused before anything is consumed: the promise stays open
    # on this rank, as on its peers, and the field path still enters it.
    checks["bad_host_array_refused"] = _refused(lambda: f.assemble_host(np.zeros(3), pending=p))
    checks["bad_array_kept_the_promise"] = status.promised is p and p.active
    f.assemble(pending=p)
    checks["consumed"] = status.promised is None and not p.active

    f.refresh()
    checks["refresh_is_not_partials"] = _refused(f.assemble)
    q = f.begin_refresh()
    checks["in_flight_refused"] = _refused(f.prepare_assembly)
    f.finish_refresh(q)
    checks["finish_refresh_is_not_partials"] = _refused(f.assemble)

    p = f.prepare_assembly(publish=True)
    f.assemble_host(partials.copy(), publish=True, pending=p)
    checks["host_entered_the_preparation"] = status.promised is None and not p.active
    checks["host_consumption_ends_the_set"] = _refused(f.assemble)
    checks["storage_none_prepare_refused_with_a_status"] = _refused(
        lambda: DistributedField.bind(
            None, layout, schedule=pool.reserve("h"), footprint=foot, name="hs"
        ).prepare_assembly()
    )

    # The host path on a field without a status: one buffer reused step after step works;
    # the same values cannot be summed twice without a new preparation, whatever array or
    # view carries them.
    buffer = np.empty_like(partials)
    sums = []
    for _ in range(3):
        p = host_only.prepare_assembly()
        buffer[...] = partials
        host_only.assemble_host(buffer, pending=p)
        sums.append(buffer.copy())
    checks["scratch_buffer_reused"] = all(np.array_equal(sums[0], s) for s in sums[1:])
    a, b = partials.copy(), partials.copy()
    p = host_only.prepare_assembly()
    host_only.assemble_host(a, pending=p)
    checks["second_array_unprepared_refused"] = _refused(lambda: host_only.assemble_host(b))
    checks["first_array_again_refused"] = _refused(lambda: host_only.assemble_host(a))
    checks["view_refused"] = _refused(lambda: host_only.assemble_host(a[:]))
    p = host_only.prepare_assembly()
    host_only.assemble_host(b, pending=p)
    c = partials.copy()
    host_only.refresh_host(c)
    checks["host_refresh_ends_the_set"] = _refused(lambda: host_only.assemble_host(c))

    # Without a status: prepare, then refresh, then the prepared assembly would sum the
    # refreshed replicas; the refresh is refused and the preparation still runs.
    p = plain.prepare_assembly()
    checks["status_free_refresh_while_prepared"] = _refused(plain.refresh)
    plain.storage.from_numpy(partials)
    plain.assemble(pending=p)
    checks["status_free_consumed"] = not p.active and _refused(plain.assemble)

    r = g.begin_refresh()
    p = f.prepare_assembly()
    checks["finish_refresh_during_promise_refused"] = _refused(lambda: g.finish_refresh(r))
    f.assemble(pending=p)
    g.finish_refresh(r)
    checks["finish_after_the_promise"] = not r.active
    return checks
