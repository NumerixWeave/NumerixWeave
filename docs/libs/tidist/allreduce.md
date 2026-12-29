# Lane allreduce

`allreduce_device` reduces a short vector of lanes over the ranks, in place, in a buffer the
transport allocated. On the `nccl` transport the lanes stay on the GPU, and so do `sum`,
`min` and `max` with `order="any"` on `nccl_native` (every op in rank order too when the
engine has `linalg.fold_ranks_into`, capability 42 or later): no copy of the lanes to the host and,
with the default `stream` fence and `check=False`, no host wait at all (a checked call waits
on the host for its agreement gather, see below). Every other case runs through the host. The normative text is the module docstring of
`tidist.transport.allreduce`.

!!! warning "Experimental"
    The lane allreduce is in the Experimental tier ([stability](stability.md)). Its device
    route passes the self-test on two and four A100, bitwise equal to the host reduction.

## Interface

```python
buf = ctx.reductions.lane_buffer(128, "float64")   # once; a CUDA tensor on nccl
# ... a kernel writes this rank's partial sums into buf[:k] ...
ctx.reductions.allreduce_device(buf, "sum", lanes=k)
# buf[:k] now holds the global sums on every rank, in the same bits
```

| Call | Meaning |
|---|---|
| `transport.allreduce_device(buffer, op, *, lanes=None, order="rank", check=True, timeout=None)` | reduce `buffer[:lanes]` in place; a collective |
| `transport.allreduce_route(op, order="rank")` | `device` or `host`: where that call runs |
| `transport.accepts_buffer(buffer)` | whether `buffer` is a writeable buffer of this transport |
| `ctx.reductions.allreduce_device(...)`, `allreduce_route(...)` | the same, through `CommReductions` |
| `ctx.reductions.lane_buffer(count, dtype)` | `transport.allocate_buffer(count, dtype)` |
| `ctx.reductions.allreduce_on_device()` | every op runs on the transport's device in rank order |
| `ctx.reductions.reduce_lanes(field, lanes, op)`, `reduce_scalars(fields, op)` | the same for Taichi fields, see [below](#reduce_lanes-and-the-device-route) |
| `tidist.transport.identity_value(op, dtype)` | the lane value of a rank with nothing to contribute |

Arguments:

- `buffer`: one-dimensional, from the transport's `allocate_buffer`: a NumPy array on the
  host transports, a Torch tensor on `nccl`, a Taichi ndarray view on `nccl_native`.
- `op`: `sum`, `min`, `max` for float32, float64, int32 and int64; `or` for int32 and int64.
  One op per call: lanes needing different ops go in separate buffers.
- `lanes`: `0 <= lanes <= min(len(buffer), 128)`; `None` is the whole buffer. Entries from
  `lanes` on are not touched. Zero lanes is valid.
- `order`: `rank` or `any`, below.
- `check`: agree on one record per rank before the collective (see
  [Agreement and failures](#agreement-and-failures)).

Arguments are checked on each rank before anything moves: `TypeError` for a buffer of the
wrong kind or dtype, `or` on floats or a non-integer lane count; `ValueError` for a buffer
that is not 1-D, an unknown op or order, or a lane count out of range. With one rank the call
raises these and otherwise returns after the checks. With more ranks and the check on, a
refusal on any rank becomes the same `TransportError` on every rank, caused on the refusing
rank by the local exception.

## What each transport does

| Transport | `order="rank"` | `order="any"` |
|---|---|---|
| `nccl` | `all_gather_into_tensor` of the lanes on the NCCL group of the exchanges, then the rank-order fold on the GPU | `all_reduce` on the same group (`or`: as `rank`; NCCL has no bitwise reduction) |
| `nccl_native` | engine at capability 42 or later: `ncclAllGather` of the lanes into an R x K ndarray on its stream, then the engine's `fold_ranks_into` on Taichi's stream after an event wait; older engines: host route | `ncclAllReduce` on its communicator and stream (`or`: as `rank`) |
| `host` (gloo, MPI), `loopback`, `serial` | host route | host route |
| `TorchTensorTransport(device="cpu")` | the `nccl` code with CPU tensors over gloo | the same |

The host route reads the lanes to the host, gathers every rank's lanes with its agreement
record in one `allgather_object`, folds in rank order, and writes the result back. On
`nccl_native` a Taichi ndarray has no partial read or write: the route reads the whole
ndarray once and writes it back with the folded lanes in place, so no device work may
write its other entries (another view with a pending receive) during the call.

On `nccl_native` the all-gather runs on the transport's own stream, a non-blocking stream
that does not synchronise with stream 0, while the engine fold launches on Taichi's
stream. The transport therefore records an event after the all-gather and makes Taichi's
stream wait on it before the fold is queued; a done event after the fold is polled
against the deadline as for every collective of that transport. The R x K rows (and, for
a view at an offset, a K-lane result copied into place) live in scratch cached per
dtype and lane count.

The Torch `nccl` transport keeps its Torch fold (`fold_rows`, R launches in float64).
The engine fold accepts Torch tensors and launches on stream 0, which is the stream that
transport requires under `fence="stream"`, so it could replace `fold_rows` with one launch
and no extra fence; it is not used there because its float32 sums treat subnormals
differently from the Torch fold, which keeps them.

Fences on `nccl` are those of the exchanges: with `stream` the collective is queued behind
the kernel that wrote the buffer and every later kernel on the default stream is queued
behind it, with no host wait; with `sync` the call synchronises the device before, polls the
collective against the timeout and synchronises after.

## What the bits promise

- **`order="rank"`, every route:** the fold of the R contributions in ascending rank order,
  in float64 for float lanes (rounded once to the buffer's dtype) and int64 for integer
  lanes (a sum wraps to the buffer's width); the reference is
  `tidist.transport.allreduce.fold_in_work_dtype`. The result is bitwise identical on every
  rank and reproducible from run to run for a fixed rank count and partition. On every lane
  with no subnormal input, partial sum or result it has the reference's bits on every
  route, and so equals `ctx.reductions.reduce_lanes` on the same values. A lane where a
  subnormal is an input, a partial sum or the result may differ between routes: the engine
  fold on CUDA (`nccl_native`) treats subnormals in float32 sums differently, and on an
  arm64 CPU `ti.init` turns on flush-to-zero for its thread, so the host fold itself, in
  that process, flushes float32 and float64 subnormals. `min`/`max` ties keep the lower rank's
  value; a NaN in any rank's lane gives NaN. Every NaN result, of any op, is written as the
  canonical quiet NaN of the buffer's dtype, because devices differ in the sign and payload
  of a NaN that arithmetic or a narrowing cast produces.
- **`order="any"`:** integers, and `min`/`max` of finite floats, are exact. A float sum is
  whatever association the library picks, at the buffer's width, so it can differ from the
  rank-order fold in rounding, and where a partial sum leaves the finite range at that
  width it can differ in kind: float32 `[M, M, -M]` with `M` the largest finite float32
  gives `M` in rank order (accumulated in float64) and `inf` if the first two are added
  first. NaN payloads and the sign of a `0.0`/`-0.0` tie are not promised. NCCL does not
  document that every rank receives the same bits; the GPU self-test reports whether they
  did.

The self-test accepts an `any` sum when, per lane, `|any - rank| <= rtol * sum_r |x_r|` with
`rtol = 1e-10` for float64 and `1e-5` for float32. These are self-test thresholds for its
finite values, not a promise: they assume every partial sum is finite at the lane width and
a small rank count (a reordered sum of R terms is off by at most about `(R - 1) u sum_r |x_r|`
with `u` the unit roundoff, well inside the thresholds for R <= 8). With two ranks a sum has
one association only, so a two-rank run cannot show a difference; three or more are needed.

A value that steers a branch (convergence, breakdown, a retry) must be the same on every
rank. Use `order="rank"` for it, or reduce the decision itself as an integer lane. The
result then reaches the host with one read of the K lanes, or stays on the device for the
next kernel.

## Agreement and failures

Every rank must pass the same op, dtype, lane count and order. With `check=True` (the
default) every rank first sends one fixed record: its local refusal if it has one (invalid
arguments, a buffer shorter than the lanes, a stream the fence cannot order, device work
that failed earlier), op, dtype, lanes, order, route, and its number of posted, un-waited
exchanges. If any rank refused, or any two records differ, every rank raises the same
`TransportError` and nothing is sent; the ranks stay in step. That gather is a host
collective, so a checked call waits on the host even under the `stream` fence. The host
route sends its record in its one gather and so always checks.

`check` must be the same on every rank. It is a precondition of the collective that the
agreement cannot test: an unchecked device call posts NCCL work while a checked one waits
in the host gather.

Preparation failures count as refusals too: an engine stream query or a device-to-host read
of the lanes that raises becomes the rank's record error, so its peers raise the same
error.

`check=False` on a device route skips the gather and gives all of this up: a refusing rank
raises alone while its peers post NCCL work, and ranks that disagree on op, dtype, lanes,
order, route or pending exchanges post mismatched work, which hangs until the NCCL watchdog
or reads the wrong count.

**Order with exchanges.** On `nccl` and `nccl_native` the allreduce runs on the same NCCL
communicator as the exchanges, and NCCL runs a communicator's work in the order each rank
issued it. Every rank must therefore issue its exchanges and allreduces in the same program
order, the rule exchanges already follow among themselves. An exchange that is posted and
not yet waited when the allreduce starts is allowed when every rank has posted it: each
rank's queue then holds the same point-to-point work ahead of the collective, and both
complete. A checked call compares the counts of posted, un-waited exchanges and refuses
when one rank has posted an exchange the others have not. This is a count check, not proof
of a matching order: an empty post and an unmatched post both count one, and a rank that
has already waited a matched exchange counts one fewer than its peer. Issuing exchanges in
the same order on every rank stays the caller's precondition.

**Failures.** A failed or timed-out allreduce raises `TransportError` or `TransportTimeout`
and leaves the lanes undefined. The collective may still complete later (a late peer), so
on `nccl` the transport closes its device route: every later `post` or allreduce raises
`TransportError`, and a checked allreduce makes every rank raise it. `nccl_native` aborts
its communicator. The host collectives keep working, so the ranks can run a collective
status check; then close the transport and build a new one, or abort the job. Under the
`stream` fence the host does not wait for the collective, so a stalled peer shows at the
next device synchronisation, and the NCCL watchdog ends the process after the transport
timeout.

**Engine stream.** The `stream` fence orders against the legacy default CUDA stream. A
checked call refuses on every rank when Torch's current stream is not its default stream,
or when the engine reports (`ti.nw.cuda_stream()`, capabilities version 8 or later) that
Taichi launches on another stream. An engine or Taichi build that cannot report its stream
is assumed to launch on the legacy default stream, as Taichi 1.7.4 does; nothing checks it.
Use `fence="sync"` where that assumption does not hold.

## The capability

`tidist.requirements.context_capabilities(ctx)` contains `device_allreduce` when every op of
the allreduce runs on the GPU in rank order: on `nccl`, and on `nccl_native` when the engine
has the rank fold. Under the `stream` fence it
rests on the engine stream rule above: checked where the engine reports its stream, assumed
otherwise. An operator that needs device
reductions declares it in its `CapabilityRequirements`, and admission refuses a context
without it on every rank. `ctx.reductions.allreduce_on_device()` answers for the transport
itself, so it is also true on the CPU stand-in.

## `reduce_lanes` and the device route

Two arguments of `CommReductions` choose the route of `reduce_lanes(field, lanes, op)` and
`reduce_scalars(fields, op)`. A context sets them from its transport: both services stay on the
device where every op of the allreduce does (`allreduce_on_device()`), and use the host elsewhere.

| `device_lanes`, `check_lanes` | Transport buffer | Taichi field |
|---|---|---|
| `False` (contexts on a host route) | host | host |
| `True`, `False` (contexts on a device route) | `allreduce_device(..., order="rank", check=False)` | a kernel copies the lanes to a kept buffer of 128 lanes, the same allreduce, a kernel copies them back |
| `True`, `True` | the same with `check=True` | host, in the gather of the agreement |

All give the same bits. The second row makes no host collective and no copy of the lanes to the
host, and gives up the agreement: ranks that differ in the op, the lanes or the kind of field may
hang (see [Agreement and failures](#agreement-and-failures)). With the check on, ranks that mix
buffers and fields, or a rank whose field fails its checks, raise the same error on every rank.
`device_lanes` and `check_lanes` must be the same on every rank. On every route a float NaN result is
written as the canonical quiet NaN. A Taichi ndarray that is no buffer of the transport goes through
the host.

A GPU transport without the rank-order allreduce (`nccl_native` with an engine below capability
42) makes the context use the host route. This is logged once, and `ctx.reduction_route` says it.

## GPU check

`python -m tidist.selftest --suite allreduce` compares every op, dtype and order of each
device transport with the host fold at six lane counts from 1 to 128 (1, 2, 8, 34, 102,
128), compares signed zeros, NaN, infinities, wrapping integer sums and `or` bits byte for
byte on every rank, checks a kernel write, the allreduce and a kernel read over many rounds
without a host synchronisation (reusing the gather scratch), an allreduce while an exchange
is posted on every rank, and a refusal on one rank followed by a valid call, and times one
call (waited per call and back to back), beside `reduce_lanes` through the host.
See [testing](testing.md).
