# Reductions and step status

Two services on every `DistributedContext` keep the ranks of a run in agreement:
`ctx.reductions` reduces host scalars so that every rank gets the same bits, and
`ctx.status` turns a failure on one rank into the same exception on every rank. Both are
collectives: every rank calls them, in the same program order.

!!! warning "Experimental"
    Both services are in the Experimental tier ([stability](stability.md)).

## Reductions: `ctx.reductions`

`ctx.reductions` is a `tidist.reductions.CommReductions`. Its methods match the reduction
provider protocol that tisolvers defines, so the application can pass it to a solver
(`reductions=ctx.reductions`); tidist does not import tisolvers.

| Method | Result |
|---|---|
| `world_size()` | the rank count R (not a collective) |
| `sum_floats(values)` | element-wise sum over the ranks, as a tuple of floats |
| `max_floats(values)`, `min_floats(values)` | element-wise maximum, minimum |
| `or_bits(value)` | bitwise OR of a non-negative integer below `2**63` |
| `reduce_lanes(field, lanes, op)` | reduces the first `lanes` entries of a 1-D Taichi field in place; `op` is `sum`, `min`, `max` or `or` (`or` for integer fields) |

```python
local = (float(r_dot_r), float(p_dot_q))
global_r, global_p = ctx.reductions.sum_floats(local)
```

**How the bits agree.** Each rank contributes its values to one `allgather_array`, which
returns the R rows in rank order, bitwise identical on every rank. Every rank then folds the
rows with `tidist.reductions.fold_rank_order`, the same code in the same order, in float64.
The result is reproducible for a fixed R and partition, and differs from a one-rank run only
in the last bits of a sum. An Allreduce is not used: it does not promise the same bits on
every rank.

**Fold rules.**

- `sum`: `((row0 + row1) + row2) + ...`.
- `min`, `max`: on a tie, including `0.0` against `-0.0`, the lower rank's value is kept.
- A NaN on any rank makes that element NaN, for `sum`, `min` and `max` alike.
- `or`: int64 bitwise OR.

**Edge cases.**

- An empty tuple returns `()`, and still takes part in the collective, so the ranks stay in
  step.
- Ranks passing tuples of different lengths raise `TransportError` on every rank.
- With one rank nothing is communicated: each method returns its input (as floats, or the
  integer), and `reduce_lanes` leaves the field as it is.
- `reduce_lanes` goes through the host: one copy of the field to a host array, one gather,
  one copy back. Float fields are folded in float64 and rounded once to the field's dtype;
  integer fields in int64. Entries from `lanes` on are not touched.

## Step status: `ctx.status`

A check that one rank evaluates on its own data must not raise on that rank alone: its peers
would block in the next exchange until the transport timeout. Instead the rank records the
failure in a `StepStatus` and continues to the next boundary (the end of a step, or of
setup). There every rank calls `check()`: one gather of a fixed-size record per rank, folded
identically everywhere.

```python
status = ctx.status.step_status(
    failures={"non_finite": FloatingPointError, "inversion": RuntimeError},
    scalars={"dt": "min", "k2": "max"},
)

# during the step (local, no communication)
if not finite:
    status.fail(f"non-finite value in field {name!r}", kind="non_finite")
status.contribute("dt", local_dt_bound)

# at the boundary (collective)
agreed = status.check()      # {"dt": ..., "k2": ...}, the same bits on every rank
dt = agreed["dt"]
```

- `failures` names the failure kinds and the exception type every rank raises for each (at
  most 63; default `{"error": RuntimeError}`). `fail(error, kind=None)` records one; `error` is
  a message or an exception, and `kind=None` is the first declared kind.
- `scalars` names the decision inputs and their fold, `min`, `max` or `sum`.
  `contribute(name, value)` folds a value into this rank's contribution; a scalar no rank
  contributed comes back as the op's identity (`inf`, `-inf`, `0.0`).
- `check()` clears the record for the next boundary. If any rank failed, every rank raises
  the exception type of the **lowest failing rank's first failure**, with the message
  `rank r: <message>` and ` (also failed: rank ...)` when others failed too. The exception's
  `failing_ranks` attribute lists the failing ranks. On the rank whose own exception was
  recorded, the exception is raised `from` it, so its traceback shows the cause.
- A message longer than the record's capacity (`message_bytes`, default 512 UTF-8 bytes) is
  cut at a character boundary.

### Record layout

Every rank encodes the same packed little-endian record, so a boundary is one gather of
`8 + 4 + 4 + 8n + m` bytes for n scalars and an m-byte message:

| Field | Type | Meaning |
|---|---|---|
| `failures` | int64 | bit k set: failure kind k was recorded on this rank |
| `first_kind` | int32 | kind of the rank's first failure, -1 if none |
| `length` | int32 | bytes used in `message` |
| `scalars` | float64[n] | contributions, in declaration order |
| `message` | uint8[m] | the first failure's message, UTF-8 |

## The abort backstop

What cannot reach a boundary, such as an uncaught exception, must still not leave the other
ranks waiting. Install the backstop once at startup:

```python
ctx = tidist.init()
ctx.status.install_abort_handler()      # or tidist.status.install_abort_handler(ctx.transport)
```

It replaces `sys.excepthook`. An exception reaching the top level of the main thread
(including `KeyboardInterrupt`) writes `tidist: uncaught exception on rank r of R; aborting
the job` and the traceback to stderr (or the `stream` argument), then calls
`transport.abort(errorcode)` (default 1): `MPI_Abort` of the whole job under MPI, otherwise an
immediate exit, after which the peers fail as soon as they see the connection close, or at
their transport timeout. Exceptions in other threads are not covered. With one rank nothing
is installed. The call returns a function that restores the previous hook.
