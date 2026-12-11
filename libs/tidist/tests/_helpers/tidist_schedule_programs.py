"""Per-rank programs for the exchange-schedule tests.

``run_ranks`` imports these by name in the spawned ranks. Each takes the rank's
``DistributedContext`` first and returns plain data (lists, bytes, dicts of booleans) for the
test to check. Field values are float64 unless a test says otherwise.

No ``from __future__ import annotations`` here: Taichi reads kernel annotations at runtime.
"""

import numpy as np

from tidist.partition import NodePartition, SlabPartition
from tidist.schedule import ScheduleError, SequenceMismatch

# --- a 3 x 3 node grid of four quads, cut into three labelled pieces ----------------------------
#
#   6 --- 7 --- 8        e2 label 5   e3 label 2
#   |  e2 |  e3 |        e0 label 7   e1 label 2
#   3 --- 4 --- 5
#   |  e0 |  e1 |        Rank r holds label RANK_LABELS[r] (labels permuted against ranks).
#   0 --- 1 --- 2        Node 4 is owned by label 2 (rank 1) and ghosted on ranks 0 and 2.

QUADS = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
QUAD_LABELS = np.array([7, 2, 5, 2])
RANK_LABELS = (7, 2, 5)
CONTRIBUTION_BASE = (0.2, 0.7, 2.0 / 7.0)  # by rank; the order of a sum shows in its bits


def quad_pieces() -> dict:
    return NodePartition.from_element_labels(QUADS, QUAD_LABELS)


def owner_value(gid, comp, trial):
    """The value the owner of node ``gid`` holds in component ``comp`` at ``trial``."""
    return 1000.0 * trial + 10.0 * gid + comp + 0.25


def contribution(gid, rank, comp, trial):
    """What rank ``rank`` contributes to node ``gid`` before an assemble."""
    return CONTRIBUTION_BASE[rank] * (gid + 1) + 1e-3 * comp + 1e-2 * trial


def _fill(ncomp, gids, fn, *args):
    """Rows ``fn(gid, *args)`` per component: ``values[row, c] = fn(gid, ..., c, ...)``."""
    values = np.empty((len(gids), ncomp))
    for row, gid in enumerate(gids):
        for c in range(ncomp):
            values[row, c] = fn(int(gid), c, *args)
    return values


def _owner_rows(gids, ncomp, trial):
    return _fill(ncomp, gids, owner_value, trial)


def _contribution_rows(gids, ncomp, rank, trial):
    return _fill(ncomp, gids, lambda g, c: contribution(g, rank, c, trial))


def node_exchange(ctx, trials):
    """Refresh, assemble and assemble-then-refresh on the three-piece quad mesh.

    Returns, per component layout, whether every refresh landed exactly (ghosts equal the
    owner sentinel, poisoned ghosts all overwritten, owned rows untouched), and the raw bytes of
    the field after each assemble and each assemble-and-refresh, plus the same from the host
    path, for the test to compare with a serial reference.
    """
    import taichi as ti

    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    gids = piece.node_ids
    owned = piece.owned_mask
    out = {"node_ids": gids.tolist(), "owned": owned.tolist(), "layouts": {}}
    for components in ((), (3,)):
        ncomp = int(np.prod(components))
        sched = ctx.schedules.nodes(piece, components=components, check=True)
        if components:
            field = ti.Vector.field(components[0], ti.f64, shape=piece.num_nodes)
        else:
            field = ti.field(ti.f64, shape=piece.num_nodes)
        refresh_ok, assembled, synced, host_assembled = [], [], [], []
        for trial in range(trials):
            values = _owner_rows(gids, ncomp, trial)
            start = values.copy()
            start[~owned] = np.nan  # poisoned ghosts: a row that is not refreshed stays NaN
            field.from_numpy(start.reshape(piece.num_nodes, *components))
            sched.refresh(field)
            got = field.to_numpy().reshape(piece.num_nodes, ncomp)
            refresh_ok.append(bool(np.array_equal(got, values)))

            mine = _contribution_rows(gids, ncomp, ctx.rank, trial)
            field.from_numpy(mine.reshape(piece.num_nodes, *components))
            sched.assemble(field)
            assembled.append(field.to_numpy().tobytes())
            host = mine.reshape(piece.num_nodes, *components).copy()
            sched.reduce_to_owners(host)
            host_assembled.append(host.tobytes())

            field.from_numpy(mine.reshape(piece.num_nodes, *components))
            sched.assemble_and_refresh(field)
            synced.append(field.to_numpy().tobytes())
        out["layouts"][ncomp] = {
            "refresh_ok": refresh_ok,
            "assembled": assembled,
            "host_assembled": host_assembled,
            "synced": synced,
            "sequence": sched.sequence,
        }
    return out


# --- explicit row lists: out-of-order rows, unequal counts, a rank with no neighbours ---------

# Rank 0 sends owned rows [6, 1, 4] to rank 1 (not in row order) and ghosts rows [7, 0] of rank
# 1; rank 1 lists the matching rows in the same wire order. Rank 2 exchanges with nobody.
ROW_GIDS = (
    [23, 11, 12, 13, 14, 15, 16, 21],
    [11, 23, 14, 21, 20, 16],
    [30, 31, 32, 33],
)
ROW_OWNED = ({1: [6, 1, 4]}, {0: [3, 1]}, {})
ROW_GHOSTS = ({1: [7, 0]}, {0: [5, 0, 2]}, {})


def explicit_rows(ctx, trials):
    """Field and host refresh and assemble over explicit row lists, reusing the buffers.

    Returns named checks, each True when it held on every trial.
    """
    import taichi as ti

    gids = np.array(ROW_GIDS[ctx.rank])
    n = len(gids)
    owned, ghosts = ROW_OWNED[ctx.rank], ROW_GHOSTS[ctx.rank]
    ghost_rows = sorted(r for rows in ghosts.values() for r in rows)
    shared_owned = sorted({r for rows in owned.values() for r in rows})
    checks = {}
    for components in ((), (3,)):
        ncomp = int(np.prod(components))
        sched = ctx.schedules.rows(n, owned, ghosts, global_ids=gids, components=components)
        field = (
            ti.Vector.field(components[0], ti.f64, shape=n)
            if components
            else ti.field(ti.f64, shape=n)
        )
        buffers = [id(a) for name in sched.passes for a in sched.staging(name)]
        ok_refresh = ok_host = ok_assemble = ok_untouched = True
        for trial in range(trials):
            values = _owner_rows(gids, ncomp, trial)
            start = values.copy()
            start[ghost_rows] = np.nan
            field.from_numpy(start.reshape(n, *components))
            sched.refresh(field)
            got = field.to_numpy().reshape(n, ncomp)
            ok_refresh &= bool(np.array_equal(got, values))
            host = start.reshape(n, *components).copy()
            sched.refresh_ghosts(host)
            ok_host &= bool(np.array_equal(host.reshape(n, ncomp), values))

            mine = _contribution_rows(gids, ncomp, ctx.rank, trial)
            field.from_numpy(mine.reshape(n, *components))
            sched.assemble(field)
            got = field.to_numpy().reshape(n, ncomp)
            expected = mine.copy()
            for peer in sorted(owned):  # the peer's ghost of the same node, by global ID
                for row in owned[peer]:
                    g = int(gids[row])
                    for c in range(ncomp):
                        expected[row, c] = expected[row, c] + contribution(g, peer, c, trial)
            ok_assemble &= bool(np.array_equal(got, expected))
            untouched = [r for r in range(n) if r not in shared_owned]
            ok_untouched &= bool(np.array_equal(got[untouched], mine[untouched]))
        key = f"c{ncomp}"
        checks[f"{key}_refresh"] = ok_refresh
        checks[f"{key}_host_refresh"] = ok_host
        checks[f"{key}_assemble"] = ok_assemble
        checks[f"{key}_untouched"] = ok_untouched
        checks[f"{key}_buffers_reused"] = buffers == [
            id(a) for name in sched.passes for a in sched.staging(name)
        ]
        checks[f"{key}_peers"] = list(sched.peers) == sorted(owned.keys() | ghosts.keys())
    return checks


# --- slabs ------------------------------------------------------------------------------------


def plane_value(plane, j, k, comp, trial):
    """Owner sentinel of global plane ``plane`` at transverse point ``(j, k)``."""
    return 1000.0 * trial + 100.0 * plane + 10.0 * j + k + 0.125 * comp


def slab_exchange(ctx, shape, halo, periodic, trials):
    """Refresh a scalar and a 3-vector slab field; return named checks."""
    import taichi as ti

    part = SlabPartition(shape, ctx.size, axis=0, halo=halo, periodic=periodic)
    storage = part.storage_shape
    start, stop = part.owned_range(ctx.rank)
    n = stop - start
    lower, upper = part.neighbors(ctx.rank)
    checks = {}
    for components in ((), (3,)):
        ncomp = int(np.prod(components))
        sched = ctx.schedules.slab(part, components=components, check=True)
        field = (
            ti.Vector.field(ncomp, ti.f64, shape=storage)
            if components
            else ti.field(ti.f64, shape=storage)
        )
        ok_field = ok_host = True
        for trial in range(trials):
            values = np.full((*storage, ncomp), -7.0)  # padding sentinel
            values[:halo] = np.nan
            values[halo + n : 2 * halo + n] = np.nan
            for s in range(halo, halo + n):
                for j in range(storage[1]):
                    for k in range(storage[2]):
                        for c in range(ncomp):
                            values[s, j, k, c] = plane_value(s - halo + start, j, k, c, trial)
            expected = values.copy()
            for s in list(range(halo)) + list(range(halo + n, 2 * halo + n)):
                side_peer = lower if s < halo else upper
                if side_peer is None:
                    continue  # domain edge: the boundary condition's planes stay poisoned
                plane = (s - halo + start) % part.extent
                for j in range(storage[1]):
                    for k in range(storage[2]):
                        for c in range(ncomp):
                            expected[s, j, k, c] = plane_value(plane, j, k, c, trial)
            field.from_numpy(values.reshape(*storage, *components))
            sched.refresh(field)
            got = field.to_numpy().reshape(*storage, ncomp)
            ok_field &= bool(np.array_equal(got, expected, equal_nan=True))
            host = values.reshape(*storage, *components).copy()
            sched.refresh_ghosts(host)
            ok_host &= bool(np.array_equal(host.reshape(*storage, ncomp), expected, equal_nan=True))
        checks[f"c{ncomp}_field"] = ok_field
        checks[f"c{ncomp}_host"] = ok_host
        checks[f"c{ncomp}_sequence"] = sched.sequence == 2 * trials
    checks["neighbors"] = [lower, upper]
    return checks


# --- misuse and the debug sequence word ---------------------------------------------------------


def two_quads():
    """Two quads sharing an edge; label r on rank r, so rank 0 owns the shared nodes."""
    return NodePartition.from_element_labels(np.array([[0, 1, 4, 3], [1, 2, 5, 4]]), [0, 1])


def sequence_skip(ctx):
    """Rank 0 skips one assemble; the next refresh must fail on rank 1 with a sequence error.

    In the assemble pass all messages go from rank 1 (ghosts) to rank 0 (owner), so rank 1
    cannot notice the skip there. Its refresh receive then carries rank 0's smaller count.
    """
    import taichi as ti

    piece = two_quads()[ctx.rank]
    sched = ctx.schedules.nodes(piece, components=(2,), check=True)
    field = ti.Vector.field(2, ti.f64, shape=piece.num_nodes)
    field.from_numpy(np.ones((piece.num_nodes, 2)))
    report = {}
    sched.assemble_and_refresh(field)  # in step: no error
    sched.start(field, "refresh")
    try:
        sched.start(field, "refresh")
    except ScheduleError as exc:
        report["double_start"] = "in flight" in str(exc)
    sched.finish()
    if ctx.rank == 1:
        sched.assemble(field)
    try:
        sched.refresh(field)
        report["refresh"] = "no error"
    except SequenceMismatch as exc:
        report["refresh"] = str(exc)
    report["sequence"] = sched.sequence
    # Rank 0 never receives rank 1's extra assemble message; it must stay connected until
    # that send has gone out, or rank 1 sees a broken pipe.
    ctx.transport.barrier()
    return report


def planning_error_on_one_rank(ctx):
    """Rank 1 passes a component shape that raises TypeError while planning.

    Returns the exception type name and message every rank saw.
    """
    piece = two_quads()[ctx.rank]
    components = None if ctx.rank == 1 else ()
    try:
        ctx.schedules.nodes(piece, components=components)
    except ScheduleError as exc:
        return type(exc).__name__, str(exc)
    return "no error", ""


# --- summation order of the CSR add -------------------------------------------------------------


def csr_add_against_serial_sum(ctx, contributions):
    """Run ``pack.add_rows_csr`` with ``contributions`` buffer rows per target row.

    The contributions of a row are interleaved in the buffer as peer buffers would be, and
    their magnitudes are spread so that the summation order shows in the bits. Returns, per
    dtype, whether the field equals the serial sum (row value, then each contribution in list
    order) bit for bit, and whether the reversed order would have given other bits.
    """
    import taichi as ti

    from tidist import pack

    rows = 64
    rng = np.random.default_rng(2026)
    targets = np.arange(rows, dtype=np.int32)
    offsets = np.arange(0, rows * contributions + 1, contributions, dtype=np.int32)
    # Contribution j of row t sits in "peer buffer" j: position j * rows + t.
    positions = (np.arange(contributions)[None, :] * rows + targets[:, None]).reshape(-1)
    positions = positions.astype(np.int32)
    out = {}
    for np_t, ti_t in ((np.float64, ti.f64), (np.float32, ti.f32)):
        scale = 10.0 ** rng.integers(-6, 7, size=rows * contributions)
        buffer = (rng.standard_normal(rows * contributions) * scale).astype(np_t)
        base = rng.standard_normal(rows).astype(np_t)
        serial = base.copy()
        for j in range(contributions):
            serial += buffer[j * rows : (j + 1) * rows]
        backwards = base.copy()
        for j in reversed(range(contributions)):
            backwards += buffer[j * rows : (j + 1) * rows]
        field = ti.field(ti_t, shape=rows)
        field.from_numpy(base)
        pack.add_rows_csr(field, targets, offsets, positions, buffer, rows)
        key = np.dtype(np_t).name
        out[key] = {
            "serial_bitwise": field.to_numpy().tobytes() == serial.tobytes(),
            "order_visible": serial.tobytes() != backwards.tobytes(),
        }
    return out


# --- matrix fields, other dtypes, slabs cut along axes other than 0 -----------------------------

LAYOUT_CASES = (
    ("f64_matrix", "f64", (2, 2)),
    ("f32_vector", "f32", (3,)),
    ("i32_scalar", "i32", ()),
    ("i64_vector", "i64", (2,)),
)


def _taichi_field(ti, dtype, components, shape):
    if len(components) == 2:
        return ti.Matrix.field(components[0], components[1], dtype, shape=shape)
    if len(components) == 1:
        return ti.Vector.field(components[0], dtype, shape=shape)
    return ti.field(dtype, shape=shape)


def _poisoned(values):
    out = values.copy()
    return out, (np.nan if out.dtype.kind == "f" else -99)


def layouts_and_dtypes(ctx):
    """Field-path refresh and assemble of matrix, f32, i32 and i64 fields on two quads.

    The values are small integers, exact in every dtype, so the field path, the host path and
    the expected result can be compared bit for bit. Returns named checks.
    """
    import taichi as ti

    pieces = two_quads()
    piece = pieces[ctx.rank]
    peer = 1 - ctx.rank
    n, gids, owned = piece.num_nodes, piece.node_ids, piece.owned_mask
    shared = set(pieces[0].node_ids.tolist()) & set(pieces[1].node_ids.tolist())
    checks = {}
    for name, dt, components in LAYOUT_CASES:
        np_t = np.dtype(
            {"f64": np.float64, "f32": np.float32, "i32": np.int32, "i64": np.int64}[dt]
        )
        ncomp = int(np.prod(components))
        shape = (n, *components)
        sched = ctx.schedules.nodes(piece, components=components, dtype=np_t, check=True)
        field = _taichi_field(ti, getattr(ti, dt), components, n)
        comp = np.arange(ncomp)[None, :]

        values = (10 * gids[:, None] + comp + 1).astype(np_t)
        start, poison = _poisoned(values)
        start[~owned] = poison
        field.from_numpy(start.reshape(shape))
        sched.refresh(field)
        checks[f"{name}_refresh"] = bool(np.array_equal(field.to_numpy(), values.reshape(shape)))

        mine = (100 * (ctx.rank + 1) + 10 * gids[:, None] + comp).astype(np_t)
        expected = mine.copy()
        for row, gid in enumerate(gids.tolist()):
            if owned[row] and gid in shared:
                expected[row] += (100 * (peer + 1) + 10 * gid + comp[0]).astype(np_t)
        field.from_numpy(mine.reshape(shape))
        sched.assemble(field)
        host = mine.reshape(shape).copy()
        sched.reduce_to_owners(host)
        got = field.to_numpy()
        checks[f"{name}_assemble"] = bool(np.array_equal(got, expected.reshape(shape)))
        checks[f"{name}_host_equals_field"] = got.tobytes() == host.tobytes()
        checks[f"{name}_dtype"] = got.dtype == np_t
    return checks


SLAB_AXIS_CASES = (
    # axis, global shape, components, dtype; axis 1 has uneven slabs (padding on rank 1).
    (1, (3, 5, 2), (), "f64"),
    (2, (2, 3, 4), (2,), "f32"),
)


def slab_axes(ctx):
    """Periodic slab refresh along axes 1 and 2 through the field and host paths."""
    import taichi as ti

    checks = {}
    for axis, shape, components, dt in SLAB_AXIS_CASES:
        np_t = np.dtype(np.float64 if dt == "f64" else np.float32)
        ncomp = int(np.prod(components))
        part = SlabPartition(shape, ctx.size, axis=axis, halo=1, periodic=True)
        storage = part.storage_shape
        sched = ctx.schedules.slab(part, components=components, dtype=np_t, check=True)
        field = _taichi_field(ti, getattr(ti, dt), components, storage)
        h, extent = part.halo, part.extent
        start, stop = part.owned_range(ctx.rank)
        n = stop - start
        # Work with the cut axis first, then move it back into place.
        whole = np.moveaxis(
            np.arange(np.prod(shape) * ncomp, dtype=np_t).reshape(*shape, ncomp) + 0.5, axis, 0
        )
        local = np.full((part.storage_extent, *whole.shape[1:]), -7.0, dtype=np_t)
        local[h : h + n] = whole[start:stop]
        local[:h] = np.nan
        local[h + n : 2 * h + n] = np.nan
        expected = local.copy()
        expected[:h] = whole[(start - h + np.arange(h)) % extent]
        expected[h + n : 2 * h + n] = whole[(stop + np.arange(h)) % extent]
        initial = np.moveaxis(local, 0, axis).reshape(*storage, *components)
        want = np.moveaxis(expected, 0, axis).reshape(*storage, *components)
        field.from_numpy(initial)
        sched.refresh(field)
        checks[f"axis{axis}_field"] = bool(np.array_equal(field.to_numpy(), want, equal_nan=True))
        host = initial.copy()
        sched.refresh_ghosts(host)
        checks[f"axis{axis}_host"] = bool(np.array_equal(host, want, equal_nan=True))
    return checks


def profiled_slab(ctx, profile, exchanges):
    """Refresh a labelled periodic slab ``exchanges`` times with profiling ``profile``.

    Returns the factory's profiles and records. Built on a factory of its own, so the context's
    factory (and the environment) do not decide the mode.
    """
    import taichi as ti

    from tidist.schedule import ScheduleFactory

    factory = ScheduleFactory(ctx.transport, profile=profile)
    part = SlabPartition((3 * ctx.size + 1, 4, 2), ctx.size, periodic=True)
    sched = factory.slab(part, components=(3,), dtype=np.float32, check=True, label="c_i")
    field = ti.Vector.field(3, ti.f32, shape=part.storage_shape)
    field.fill(1.5)
    for _ in range(exchanges):
        sched.start(field)
        sched.finish()
    return {"profiles": factory.profiles(), "records": factory.records()}


def profile_event_order(ctx, profile, exchanges):
    """The order of device syncs, clock reads, pack kernels and transport calls in a profiled
    slab refresh, with ``device_sync`` and the schedule module's clock replaced by recorders.

    Returns one token list per exchange: ``sync``, ``clock``, ``pack``, ``post``, ``wait``,
    ``unpack`` (a run of pack or unpack kernels is one token).
    """
    import types

    import taichi as ti

    from tidist import pack
    from tidist import schedule as schedule_module
    from tidist.schedule import ScheduleFactory

    log = []

    def note(token):
        if token in ("pack", "unpack") and log and log[-1] == token:
            return
        log.append(token)

    def recorded(token, fn):
        def wrapper(*args, **kwargs):
            note(token)
            return fn(*args, **kwargs)

        return wrapper

    factory = ScheduleFactory(ctx.transport, profile=profile)
    part = SlabPartition((3 * ctx.size + 1, 4, 2), ctx.size, periodic=True)
    sched = factory.slab(part, check=False, label="phi")
    field = ti.field(ti.f64, shape=part.storage_shape)
    field.fill(1.0)
    sched.refresh(field)  # compile the kernels before recording

    real = {
        "time": schedule_module.time,
        "device_sync": schedule_module.device_sync,
        "gather_planes": pack.gather_planes,
        "scatter_planes": pack.scatter_planes,
        "post": ctx.transport.post,
        "wait": ctx.transport.wait,
    }
    schedule_module.time = types.SimpleNamespace(
        perf_counter=recorded("clock", real["time"].perf_counter)
    )
    schedule_module.device_sync = lambda: note("sync")
    pack.gather_planes = recorded("pack", real["gather_planes"])
    pack.scatter_planes = recorded("unpack", real["scatter_planes"])
    ctx.transport.post = recorded("post", real["post"])
    ctx.transport.wait = recorded("wait", real["wait"])
    per_exchange = []
    try:
        for _ in range(exchanges):
            log.clear()
            sched.refresh(field)
            per_exchange.append(list(log))
    finally:
        schedule_module.time = real["time"]
        schedule_module.device_sync = real["device_sync"]
        pack.gather_planes = real["gather_planes"]
        pack.scatter_planes = real["scatter_planes"]
        del ctx.transport.post, ctx.transport.wait
    return per_exchange
