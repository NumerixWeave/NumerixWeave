"""Per-rank programs where one rank hands the schedule factory something it cannot read.

Every rank must leave the collective with the same ``ScheduleError``; none may wait for a
peer that already failed.
"""

import numpy as np
from _helpers.tidist_schedule_programs import RANK_LABELS, quad_pieces

from tidist.partition import SlabPartition
from tidist.schedule import ScheduleError


class _Unlabelled:
    """A piece (or node layout) whose label cannot be read."""

    kind = "rows"

    @property
    def label(self):
        raise AttributeError("this piece has no label")


def unreadable_label(ctx, via):
    """Rank 1 passes a piece whose label raises; returns the error every rank saw."""
    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    try:
        if via == "nodes":
            ctx.schedules.nodes(_Unlabelled() if ctx.rank == 1 else piece)
        else:
            layout = piece.layout("node", (), np.float64)
            if ctx.rank == 1:
                layout = _Unlabelled()
            ctx.schedules.layout(layout)
    except ScheduleError as exc:
        return {"error": str(exc), "built": ctx.schedules.built}
    return {"error": None, "built": ctx.schedules.built}


def mixed_kinds(ctx):
    """Rank 0 builds from a slab layout, the others from node layouts."""
    if ctx.rank == 0:
        layout = SlabPartition((6, 2), ctx.size, halo=1).layout("point", (), np.float64, rank=0)
    else:
        layout = quad_pieces()[RANK_LABELS[ctx.rank]].layout("node", (), np.float64)
    try:
        ctx.schedules.layout(layout)
    except ScheduleError as exc:
        return str(exc)
    return None
