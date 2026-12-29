"""Per-rank programs for collective admission: operators declare what they need from the
distributed layer, and every rank compares the declarations before anything is allocated.

No ``from __future__ import annotations`` here: Taichi reads kernel annotations at runtime.
"""

import numpy as np

from tidist.field import DistributedField, Footprint, SchedulePool
from tidist.partition import SlabPartition
from tidist.requirements import AdmissionError, CapabilityRequirements, ownership_of


class FivePointLaplacian:
    """A 2-D five-point Laplacian on an x-slab: reads one ghost plane on each side."""

    name = "laplacian-5pt"

    @staticmethod
    def requirements(layout):
        return CapabilityRequirements(
            footprints={"u": Footprint(depth=1)},
            ownership={"u": ownership_of(layout)},
            capabilities={"refresh"},
            exchanges=(("u", "refresh"),),
            name=FivePointLaplacian.name,
        )

    @staticmethod
    def apply(u, x, y):
        return u[x - 1, y] + u[x + 1, y] + u[x, y - 1] + u[x, y + 1] - 4.0 * u[x, y]


class SplitDifferenceLaplacian:
    """The same operator written as two second differences; the same requirements."""

    name = "laplacian-split"

    @staticmethod
    def requirements(layout):
        return CapabilityRequirements(
            footprints={"u": Footprint(depth=1)},
            ownership={"u": ownership_of(layout)},
            capabilities=["refresh"],
            exchanges=[("u", "refresh")],
            name=SplitDifferenceLaplacian.name,
        )

    @staticmethod
    def apply(u, x, y):
        dxx = (u[x + 1, y] - u[x, y]) - (u[x, y] - u[x - 1, y])
        dyy = (u[x, y + 1] - u[x, y]) - (u[x, y] - u[x, y - 1])
        return dxx + dyy


def _layout(ctx, periodic=False, dtype=np.float64):
    partition = SlabPartition((9, 5), ctx.size, halo=1, periodic=periodic)
    return partition.layout("point", (), dtype, topology=None, rank=ctx.rank)


RTOL = 1e-10
"""The f64 parity tolerance."""

GLOBAL_SHAPE = (9, 5)


def global_values(trial):
    """The field on the whole grid at ``trial``: smooth, with a trial offset."""
    g = np.arange(np.prod(GLOBAL_SHAPE)).reshape(GLOBAL_SHAPE)
    return np.sin(0.37 * g) + 0.01 * g + 3.0 * trial


def serial_laplacian(trial):
    """The five-point Laplacian of :func:`global_values` at every interior global point."""
    u = global_values(trial)
    lap = np.full(GLOBAL_SHAPE, np.nan)
    lap[1:-1, 1:-1] = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4 * u[1:-1, 1:-1]
    return lap


def parity_excess(distributed, serial):
    """The largest ratio of ``|d - s|`` to ``rtol*|s| + rtol*max|s|`` (the plan's parity
    rule); at most 1 passes."""
    bound = RTOL * np.abs(serial) + RTOL * np.max(np.abs(serial))
    return float(np.max(np.abs(distributed - serial) / bound))


def two_stencils(ctx):
    """Ranks alternate between the two implementations; admission must pass. Each rank
    applies its own implementation after a refresh, and its interior values are compared
    with a serial five-point Laplacian on the global grid, once after a proper refresh and
    once with the refresh of the second trial skipped (stale ghosts: the broken case)."""
    import taichi as ti

    layout = _layout(ctx)
    impl = (FivePointLaplacian, SplitDifferenceLaplacian)[ctx.rank % 2]
    CapabilityRequirements.check(ctx, [impl.requirements(layout)])
    storage = ti.field(ti.f64, shape=layout.field_shape)
    field = DistributedField.bind(
        storage, layout, schedule=SchedulePool(ctx), footprint=Footprint(depth=1), name="u"
    )
    lo, hi = layout.owned_storage
    start, _ = layout.owned_range
    nx = GLOBAL_SHAPE[0]

    def owned_values(trial):
        local = np.full(layout.field_shape, -7.0)
        local[lo:hi] = global_values(trial)[start : start + hi - lo]
        return local

    def compare(trial, u):
        got, want = [], []
        serial = serial_laplacian(trial)
        for s in range(lo, hi):
            g = s - lo + start
            if g in (0, nx - 1):
                continue  # no ghost beyond a bounded edge
            for y in range(1, GLOBAL_SHAPE[1] - 1):
                got.append(impl.apply(u, s, y))
                want.append(serial[g, y])
        return parity_excess(np.array(got), np.array(want)) if got else 0.0

    storage.from_numpy(owned_values(0))
    field.refresh()
    honest = compare(0, storage.to_numpy())
    # Broken: the owned planes move to trial 1 but the ghosts keep trial 0.
    stale = storage.to_numpy()
    stale[lo:hi] = owned_values(1)[lo:hi]
    broken = compare(1, stale)
    return {"implementation": impl.name, "honest": honest, "broken": broken}


def peer_mismatch(ctx, what):
    """Rank 1 declares something different (or something the context lacks); every rank
    must raise the same error, and no schedule may have been built."""
    layout = _layout(ctx)
    declared = {
        "footprints": {"u": Footprint(depth=1)},
        "ownership": {"u": ownership_of(layout)},
        "capabilities": {"refresh"},
        "exchanges": (("u", "refresh"),),
    }
    if ctx.rank == 1:
        if what == "footprint":
            declared["footprints"] = {"u": Footprint(depth=0)}
            declared["exchanges"] = ()
        elif what == "ownership":
            periodic = _layout(ctx, periodic=True)
            declared["ownership"] = {"u": ownership_of(periodic)}
        elif what == "capability":
            declared["capabilities"] = {"refresh", "split_refresh"}
        elif what == "order":
            declared["footprints"] = {"u": Footprint(depth=1), "v": Footprint(depth=1)}
            declared["ownership"] = {"u": ownership_of(layout), "v": ownership_of(layout)}
            declared["exchanges"] = (("v", "refresh"), ("u", "refresh"))
        elif what == "invalid":
            declared["exchanges"] = (("u", "assemble"),)  # no assembly declared for u
        elif what == "unknown_capability":
            declared["capabilities"] = {"refresh", "teleport"}
        elif what == "dtype":
            declared["layouts"] = {"u": _layout(ctx, dtype=np.float32)}
        elif what == "ownership_only":
            # A field the operator neither exchanges nor lays out, named only by its
            # ownership, is still part of what the ranks must agree on.
            declared["ownership"] = {**declared["ownership"], "w": "rows(one owner per node)"}
    if what == "order" and ctx.rank != 1:
        declared["footprints"] = {"u": Footprint(depth=1), "v": Footprint(depth=1)}
        declared["ownership"] = {"u": ownership_of(layout), "v": ownership_of(layout)}
        declared["exchanges"] = (("u", "refresh"), ("v", "refresh"))
    if what == "dtype" and ctx.rank != 1:
        declared["layouts"] = {"u": layout}
    if what == "device_staging":
        declared["capabilities"] = {"refresh", "device_staging"}
    built = ctx.schedules.built
    declarations = [CapabilityRequirements(**declared)]
    if what == "count" and ctx.rank == 1:
        declarations.append(CapabilityRequirements(**declared))
    try:
        CapabilityRequirements.check(ctx, declarations)
    except AdmissionError as exc:
        return {"message": str(exc), "built": ctx.schedules.built - built}
    return {"message": None, "built": ctx.schedules.built - built}


def ownership_mismatch(ctx, case):
    """Mesh pieces that are each valid but together give a node two owners, or a ghost the
    wrong owner; every rank must raise the same error before anything is allocated."""
    from tidist.partition import NodePartition

    r = ctx.rank
    if case == "two_owners":
        # Each rank owns node 42 and lists no peer for it.
        piece = NodePartition(
            label=r, node_ids=np.array([42, 100 + r]), node_owners=np.array([r, r])
        )
    elif case == "duplicate_label":
        # Both ranks hold a piece labelled 0, owning different nodes: each piece is valid
        # and no node has two owners, but no rank map can address them.
        piece = NodePartition(label=0, node_ids=np.array([r]), node_owners=np.array([0]))
    elif case == "wrong_ghost_owner":
        # Node 7 is owned by label 0; rank 1 ghosts it as owned by label 5.
        if r == 0:
            piece = NodePartition(
                label=0,
                node_ids=np.array([7]),
                node_owners=np.array([0]),
                owned_rows_by_peer={1: np.array([0])},
            )
        else:
            piece = NodePartition(
                label=1,
                node_ids=np.array([7, 8]),
                node_owners=np.array([5, 1]),
                ghost_rows_by_owner={5: np.array([0])},
            )
    else:  # consistent
        piece = NodePartition.from_element_labels(np.array([[0, 1], [1, 2]]), np.array([0, 1]))[r]
    layout = piece.layout("node", (3,), np.float64)
    declaration = CapabilityRequirements(
        footprints={"f": Footprint(depth=1, assemble=True)},
        capabilities={"reverse_sum", "publish"},
        exchanges=(("f", "assemble"), ("f", "publish")),
        layouts={"f": layout},
    )
    built = ctx.schedules.built
    try:
        CapabilityRequirements.check(ctx, [declaration])
    except AdmissionError as exc:
        return {"message": str(exc), "built": ctx.schedules.built - built}
    return {"message": None, "built": ctx.schedules.built - built}
