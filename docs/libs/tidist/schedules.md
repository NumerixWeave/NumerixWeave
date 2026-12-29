# Exchange schedules

An exchange schedule says which rows (of a node partition) or which planes (of a slab
partition) each rank sends to and receives from each peer. It is built once, validated once
across all ranks, owns its staging buffers, and then moves Taichi fields or NumPy arrays as
often as the solver needs. The normative text is the module docstring of `tidist.schedule`;
the Taichi kernels are in `tidist.pack`.

## Building

Every rank builds the same schedules in the same program order through the context's factory,
`ctx.schedules`. The n-th schedule gets `schedule_id = n` on every rank; it is part of each
message tag (see [Transport contract](transport.md#tags)).

```python
import numpy as np
import tidist
from tidist.partition import NodePartition, SlabPartition

ctx = tidist.init()

# Node partition (one piece per rank): refresh and assemble passes.
piece = NodePartition.from_element_labels(connectivity, labels)[my_label]
vec = ctx.schedules.nodes(piece, components=(3,), dtype=np.float64)
mass = ctx.schedules.nodes(piece, dtype=np.float64)

# Slab partition: halo refresh of the ghost planes.
slab = SlabPartition((nx, ny, nz), ctx.size, axis=0, halo=1, periodic=True)
phi = ctx.schedules.slab(slab, dtype=np.float64)
```

Every factory method also takes `label=`, a name for records and profiles (typically the
field the schedule moves).

| Factory method | Builds |
|---|---|
| `nodes(partition, *, rank_of_label=None, components=(), dtype=float64, check=False)` | a row schedule for a `NodePartition` piece; without `rank_of_label` the labels are gathered and mapped with `rank_of_labels` |
| `rows(num_rows, owned_rows_by_rank, ghost_rows_by_rank, *, global_ids=None, components=(), dtype=float64, check=False)` | a row schedule from explicit row lists keyed by rank, in wire order (any order, the same global IDs on both sides) |
| `slab(partition, *, components=(), dtype=float64, check=False)` | the ghost-plane refresh of a `SlabPartition` |

`components` is the per-row shape of the field: `()` scalar, `(n,)` vector, `(n, m)` matrix.
`dtype` is float32, float64, int32 or int64. Building is collective (one `allgather_object`,
two for `nodes` without `rank_of_label`); a planning error on one rank, or no room there
for the staging buffers, is reported on every rank as `ScheduleError`, so no rank is left waiting.

### What the validation checks

Once, at build time, every rank compares every rank's description:

- schedule ID, kind (`rows` or `planes`), dtype, component shape, elements per row or plane,
  the debug flag, and the passes with their operations;
- for every message, that a matching receive exists on the peer (and the reverse), with the
  same element count and the same hash of the global IDs (node IDs or global plane indices)
  in wire order.

A mismatch raises the same `ScheduleError` on every rank. Exchanges are never validated again.

## Passes

| Pass | Phase | Operation | Row schedules | Slab schedules |
|---|---|---|---|---|
| `refresh` | 0 | overwrite | owners send owned rows, ghosts are overwritten | owned planes fill the neighbours' ghost planes |
| `assemble` | 1 | add | ghosts send their rows, the owner adds them | not available |

On an assemble each owned row receives its sharers' contributions in ascending sharer rank,
on top of its own value: for a node owned by rank 1 and shared with ranks 0 and 2 the kernel
computes `(v1 + v0) + v2`. The unpack kernel walks a per-owner CSR list with one thread per
owned row, so it needs no atomics. Ghost rows keep their values; an assemble followed by a
refresh gives every copy the owner's sum.

**Summation order and `fast_math`.** The owner's sum is deterministic, and every rank ends
with the same bits after an assemble and refresh, whatever the Taichi settings. It equals the
serial rank-order sum (what `values[rows] += received` gives with the peers taken in rank
order, as `reduce_to_owners` does) bit for bit only when Taichi runs with
`ti.init(fast_math=False)`. Under the default `fast_math=True` the compiler may reassociate
the inner loop. On x64 CPUs, rows with 16 or more float64 contributions (32 or more float32)
were seen to differ in the last bits from the serial sum, while rows with 2 to 8 matched. A
test that compares the field path with a serial reference bit for bit must initialise Taichi
with `fast_math=False`.

## Exchanging

```python
vec.refresh(u)                  # owners -> ghosts
vec.assemble(f)                 # ghosts -> owners, added in ascending peer rank
vec.assemble_and_refresh(f)     # both, in that order

phi.start(field)                # pack and post the refresh ...
compute_interior()              # ... work that touches neither ghosts nor sent planes ...
phi.finish()                    # ... wait and unpack

mass.reduce_to_owners(m_host)   # host NumPy arrays, for one-time setup work
mass.refresh_ghosts(m_host)
```

- Field methods take a Taichi scalar, vector or matrix field whose shape is the row count
  (row schedules) or the slab storage shape, with the schedule's dtype and components.
  The row maps go to Taichi int32 ndarrays on the first field exchange, so Taichi must be
  initialised by then; schedules add no SNode fields.
- Host methods take a writeable NumPy array of shape `(*field_shape, *components)` and need
  no Taichi.
- One exchange per schedule may be in flight: `start` raises `ScheduleError` until `finish`
  has run. Different schedules may overlap.
- Between `start` and `finish`, do not read the rows or planes the pass writes, and do not
  write those it sends.

## Wire format

A message is its rows (or its plane block, in C order) one after the other. Within a row the
components follow `tidist.pack`: a vector's `n` components in order; a matrix's `n*m`
components row-major, `(a, b)` at `a*m + b`. That is the layout of
`field.to_numpy()[rows].reshape(-1)`.

Slab messages are keyed by the sender's side: channel 0 carries the planes a rank sends from
its lower side, channel 1 those from its upper side. At R = 2 periodic, both neighbours are
the same peer and the two faces travel on the two channels; at R = 1 periodic, the rank sends
to itself and the transport copies locally. On a non-periodic domain edge nothing is sent;
those ghost planes belong to the boundary condition.

Each pass has one send and one receive staging buffer, allocated when the schedule is built
and reused for every exchange; `schedule.staging(name)` returns them. The transport allocates
them: NumPy arrays on the host transports, Torch tensors on the GPU under `nccl`, which the
pack kernels then fill by device pointer. `schedule.staging_bytes()` and
`schedule.staging_location()` (`host`, `cuda:0`, or `cpu` for the test form) say how much
there is and where. Row indices, buffer positions and buffer lengths are int32, and a
schedule whose staging would exceed `2**31 - 1` elements is refused at build time.

## Debug checks

With `check=True` every message carries one extra trailing element, the schedule's exchange
count (both passes, field and host paths alike), and receive buffers are filled with a poison
value (NaN, or the most negative integer) before every post. Before unpacking, each receive
compares the word with its own count and raises `SequenceMismatch` (a `ScheduleError`) if they
differ.

A mismatch means the two ranks had run different numbers of exchanges of this schedule. It
catches, for example, a rank that skipped an assemble whose messages all went the other way,
caught at the next refresh, and a message left over from an earlier failed exchange. A skip
that leaves a receive with no sender at all surfaces as a `TransportTimeout` instead.

The skipped-assemble case is caught as a `SequenceMismatch` only on a transport that buffers
an unmatched send, such as loopback. On the torch.distributed transports (`host` over
gloo, and `nccl`) that send blocks, so the run fails with a `TransportTimeout`, or under
`nccl` with the `stream` fence by Torch's NCCL watchdog at the process-group timeout (see
[Stalls under the `stream` fence](transport.md#stalls-under-the-stream-fence)).

The check costs one element per message and one buffer fill per exchange; the ranks must agree
on it, which the build-time validation enforces.

## The pack kernels

`tidist.pack` holds the kernels the schedules call. They do no communication and keep no
state; buffers and maps are `ti.types.ndarray` arguments, so a NumPy array, a Taichi ndarray
or (for the device transports) a Torch CUDA tensor fit the same signatures.

| Function | Effect |
|---|---|
| `gather_rows(field, rows, positions, buffer, count)` | `buffer[positions[k]:] = field[rows[k]]` |
| `scatter_rows(field, rows, positions, buffer, count)` | `field[rows[k]] = buffer[positions[k]:]` |
| `add_rows_csr(field, targets, offsets, positions, buffer, count)` | `field[targets[t]] += ` the buffer rows at `positions[offsets[t]:offsets[t+1]]`, in that order |
| `gather_planes(field, axis, begin, count, buffer, offset)` | copy planes `[begin, begin + count)` along `axis` to `buffer[offset:]` |
| `scatter_planes(field, axis, begin, count, buffer, offset)` | the reverse |

The kernels do not check bounds; the schedules check every map once, when they are built.

## Records and profiling

`ctx.schedules.records()` lists every schedule the factory built: ID, label, kind, dtype,
components, peers, the debug flag, and the staging bytes and their location. It costs
nothing during exchanges.

Profiling is opt-in. `NW_TIDIST_PROFILE` (or `ScheduleFactory(transport, profile=...)`)
selects it for every schedule a context builds:

| Mode | Effect |
|---|---|
| unset, `0`, `off` | nothing is measured: no clock is read, no synchronisation added |
| `host` (or `1`) | host wall-clock seconds of each phase, no added synchronisation; on CUDA, `pack` and `unpack` then hold kernel launches, and device time lands in whatever synchronises next |
| `sync` | the same, with a device synchronisation before packing and before waiting, and after packing, waiting and unpacking, so each phase holds only its own device work (work queued before a phase, such as the step's compute or kernels overlapped between `start` and `finish`, is charged to no phase); this slows the step it measures |

`ctx.schedules.profiles()` returns, per schedule: the exchanges per pass; messages and bytes
sent and received to and from other ranks, and bytes copied to the rank itself, counted from
the plan (sequence words included); and the total and mean seconds of `pack` (the pack
kernels), `post` (`transport.post` without its fence), `fence`
(`PendingExchange.fence_seconds`, zero except under `nccl` with the `sync` fence), `wait`
(`transport.wait` without its fence) and `unpack`. Host-array exchanges
(`refresh_ghosts`, `reduce_to_owners`) are not profiled. The same counters run on every
transport, so host-staged and device-resident runs of one case can be compared.
