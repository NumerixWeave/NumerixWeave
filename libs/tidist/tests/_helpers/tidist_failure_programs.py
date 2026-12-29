"""Per-rank programs that inject failures around a promised field assembly.

Three loopback ranks hold the three-piece quad mesh. Every step prepares the assembly of a
vector field (a collective promise), scatters partials and assembles with publication, then
meets at the step's status check. Rank ``FAILING_RANK`` fails at step ``FAILING_STEP`` at
the place ``where`` names.

No ``from __future__ import annotations`` here: Taichi reads kernel annotations at runtime.
"""

import numpy as np
from _helpers.tidist_field_programs import make_storage
from _helpers.tidist_schedule_programs import RANK_LABELS, contribution, quad_pieces

from tidist.field import DistributedField, Footprint, SchedulePool

STEPS = 3
FAILING_RANK = 2
"""Label 5: it owns node 3, ghosted on rank 0, so it adds a contribution in the reverse sum,
and it ghosts nodes 4 and 7, owned by rank 1, so it sends in the reverse sum and receives in
the publication."""
FAILING_STEP = 1


class StepFailure(RuntimeError):
    """The common failure every rank raises at the step boundary."""


def assembly_failure(ctx, where, marker_dir):
    """Run the steps; return the common failure message and how often each rank entered the
    assembly, or end the job when the failure is inside an exchange.

    ``where``: ``before_registration`` (before ``prepare_assembly``), ``after_registration``
    (between it and ``assemble``), ``two_after_registration`` (the same on two ranks),
    ``promise_mismatch`` (the failing rank promises an assembly without publication while
    its peers promise one with it), ``interrupt_before_registration`` (a ``SystemExit``
    before ``prepare_assembly``, while the peers wait in the promise's gather),
    ``inside_reverse_sum`` (in the transport's wait of the reverse sum: the messages are
    posted, nothing is added yet) or ``inside_publication`` (in the wait of the publishing
    refresh, after the sums were added).

    Each rank writes ``rank<r>-step<s>`` to ``marker_dir`` after each completed step, and
    the failing rank ``rank<r>-injected`` with the number of the wait it failed in.
    """
    from pathlib import Path

    markers = Path(marker_dir)
    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    layout = piece.layout("node", (3,), np.float64)
    failing = ctx.rank == FAILING_RANK
    armed = {"on": False, "waits": 0}
    if failing and where in ("inside_reverse_sum", "inside_publication"):
        # The field's exchanges wait through the transport object, so replacing its wait
        # puts the failure inside the exchange whether or not the field is bound yet.
        original_wait = ctx.transport.wait
        fail_at = 1 if where == "inside_reverse_sum" else 2

        def failing_wait(pending, timeout=None):
            if armed["on"]:
                armed["waits"] += 1
                if armed["waits"] == fail_at:
                    (markers / f"rank{ctx.rank}-injected").write_text(str(fail_at))
                    raise RuntimeError(f"local failure in wait {fail_at} of the assembly")
            return original_wait(pending, timeout)

        ctx.transport.wait = failing_wait
    status = ctx.status.step_status(failures={"failure": StepFailure}, promises=True)
    pool = SchedulePool(ctx, status=status)
    field = DistributedField.bind(
        make_storage(layout),
        layout,
        schedule=pool,
        footprint=Footprint(depth=1, assemble=True),
        name="force",
    )
    # Count entries into the assembly exchange itself (the replay included), not completed
    # assemblies.
    entries = {"n": 0}
    assemble_exchange = field._do_assemble

    def counted_assemble():
        entries["n"] += 1
        assemble_exchange()

    field._do_assemble = counted_assemble
    message = None
    for step in range(STEPS):
        second = where == "two_after_registration" and ctx.rank == 1
        fails_now = (failing or second) and step == FAILING_STEP
        if fails_now and where in ("inside_reverse_sum", "inside_publication"):
            armed["on"] = True
        try:
            with status.boundary():
                if fails_now and where == "before_registration":
                    raise ValueError("failure before the promise")
                if fails_now and where == "interrupt_before_registration":
                    raise SystemExit(4)
                mismatch = fails_now and where == "promise_mismatch"
                pending = field.prepare_assembly(publish=not mismatch)
                if fails_now and where in ("after_registration", "two_after_registration"):
                    raise ValueError("failure after the promise")
                partials = np.array(
                    [
                        [contribution(int(g), ctx.rank, c, step) for c in range(3)]
                        for g in piece.node_ids
                    ]
                )
                field.storage.from_numpy(partials)
                field.assemble(publish=not mismatch, pending=pending)
            status.check()
            (markers / f"rank{ctx.rank}-step{step}").write_text("done")
        except StepFailure as exc:
            message = str(exc)
            break
    return {
        "message": message,
        "step": step,
        "entries": entries["n"],
        "completed": field.counters()["calls"]["assemble"],
        "promised": status.promised is not None,
    }


RECEIVES_FROM_FAILING = 0
"""Rank 0 ghosts node 3, owned by rank ``FAILING_RANK``: its refresh must receive from it."""


def bind_failure(ctx, where, marker_dir):
    """Rank ``FAILING_RANK`` fails in a cold binding: allocating the new schedule's staging
    buffers (``where="staging"``), or making its field entry after the ranks agreed
    (``where="finish"``). The first is an error of every rank; the second must end the job
    instead of leaving its peers with a field they would exchange alone."""
    from pathlib import Path

    import tidist.schedule

    markers = Path(marker_dir)
    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    layout = piece.layout("node", (3,), np.float64)
    if ctx.rank == FAILING_RANK:

        def out_of_memory(*args, **kwargs):
            (markers / f"rank{ctx.rank}-injected").write_text(where)
            raise MemoryError(f"no room in {where}")

        if where == "staging":
            tidist.schedule._make_staging = out_of_memory
        else:
            tidist.schedule.ExchangeSchedule.bind_field = out_of_memory
    field = DistributedField.bind(
        make_storage(layout), layout, schedule=SchedulePool(ctx), footprint=Footprint(), name="u"
    )
    (markers / f"rank{ctx.rank}-bound").write_text("bound")
    field.refresh()
    (markers / f"rank{ctx.rank}-refreshed").write_text("refreshed")
    return True


def host_array_on_one_rank(ctx, checked, operation):
    """Rank ``FAILING_RANK`` passes a read-only host array, its peers a valid one.

    With ``checked`` every rank first runs ``check_host`` and records a refusal in the step
    status, so the status check raises the same failure on every rank and nobody enters the
    exchange. Without it the failing rank's ``operation`` (``"refresh"`` or ``"assemble"``)
    refuses its array while its peers wait inside the exchange. Returns the common message.
    """
    piece = quad_pieces()[RANK_LABELS[ctx.rank]]
    layout = piece.layout("node", (3,), np.float64)
    status = ctx.status.step_status(failures={"failure": StepFailure})
    pool = SchedulePool(ctx)
    field = DistributedField.bind(
        None, layout, schedule=pool, footprint=Footprint(depth=1, assemble=True), name="host"
    )
    rows = np.zeros((len(piece.node_ids), 3))
    if ctx.rank == FAILING_RANK:
        rows.flags.writeable = False
    assemble = operation == "assemble"
    try:
        if checked:
            try:
                field.check_host(rows, assemble=assemble)
            except Exception as exc:
                status.fail(exc)
        status.check()
        if assemble:
            field.assemble_host(rows, publish=True, pending=field.prepare_assembly(publish=True))
        else:
            field.refresh_host(rows)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None
