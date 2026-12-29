# Transport contract

A transport moves typed buffers between the ranks of one job and runs the small collectives
that the status check and the reductions of host values need. It knows nothing about fields or
schedules: an exchange schedule packs field rows or planes into buffers, posts them, waits,
and unpacks. The normative text is the module docstring of `tidist.transport.base`; this page
summarises it.

## Interface

```python
class Transport(Protocol):
    def name(self) -> str: ...
    def rank(self) -> int: ...
    def size(self) -> int: ...
    def default_timeout(self) -> float: ...
    def post(self, sends: Sequence[Message], recvs: Sequence[Message]) -> PendingExchange: ...
    def wait(self, pending: PendingExchange, timeout: float | None = None) -> None: ...
    def exchange(self, sends, recvs, timeout: float | None = None) -> None: ...
    def allgather_object(self, obj, timeout: float | None = None) -> list: ...
    def allgather_array(self, values: np.ndarray, timeout: float | None = None) -> np.ndarray: ...
    def barrier(self, timeout: float | None = None) -> None: ...
    def abort(self, errorcode: int = 1) -> NoReturn: ...
    def close(self) -> None: ...

@dataclass(frozen=True)
class Message:
    peer: int
    tag: int
    buffer: Any        # numpy.ndarray on the host transports, torch.Tensor on nccl
```

The protocol has methods only, so `isinstance(obj, Transport)` works. Every tidist transport
also has `allocate_buffer(count, dtype)`, which returns a zero-filled one-dimensional buffer
of the kind it takes; exchange schedules allocate their staging through it (a transport
without it gets NumPy arrays).

## Buffers

- C-contiguous NumPy arrays of float32, float64, int32, int64 or int8, of any shape; a message
  carries `buffer.size` elements. Receive buffers are writeable.
- The receive must match the send in dtype and element count. Schedules validate counts
  collectively at setup. `serial` and `loopback` detect a mismatch and raise
  `TransportError`; the host backends only where the backend does.
- Zero-element messages are valid; a transport may elide them.
- Allocated once per schedule and reused. Between `post` and the end of `wait`, do not write
  a send buffer and do not touch a receive buffer.
- The `nccl` transport takes contiguous Torch CUDA tensors on device 0 instead, under the
  same rules ([below](#the-nccl-transport)).

## Tags

A message key is `(schedule_id, channel, phase)`: `schedule_id` < 1024 assigned at setup in
program order, `channel` < 16 numbering the messages of a schedule between one rank pair by the
sender-side direction or field slot, `phase` 0 (refresh: owners overwrite ghosts) or 1
(assemble: ghosts add into owners). `tidist.transport.message_tag` packs it as
`(schedule_id << 5) | (channel << 1) | phase`, at most 32767, the smallest `MPI_TAG_UB` the MPI
standard allows. A two-rank periodic slab has the same peer on both sides; its two faces are
two channels.

Epochs are not in the tag. A schedule has at most one exchange in flight, and per-pair order
separates its successive exchanges.

## Matching and order

- A send to peer `p` with tag `t` matches a receive from this rank with tag `t` on `p`.
- Messages with the same `(peer, tag)` match in posting order: list order within one `post`,
  program order across posts. Different tags are independent.
- `post` issues sends and receives each sorted by `(peer, tag)`, so both ends of a pair issue
  in the same order; NCCL, which has no tags, depends on this. Every rank posts its exchanges
  with a given peer in the same program order.
- Under `nccl` tags are ignored altogether, also across posts: the n-th message a rank sends
  to a peer matches the n-th message that peer receives from it, whichever schedule posted
  either. Posts of different schedules must be issued in the same order on every rank, and
  the message counts between a pair must agree. A mismatch is not detected: the exchange
  hangs (until the NCCL watchdog, or the timeout under the `sync` fence, ends it; see
  [Stalls under the `stream` fence](#stalls-under-the-stream-fence)) or pairs messages of
  different schedules, rather than raising.
- A message to the rank itself is a local copy at `wait`; its receive must be in the same
  `post`. This is the R = 1 local wrap of a periodic slab.

## Completion

`post` returns a `PendingExchange`; `wait` returns when every send has left its buffer and every
receive has landed. Each pending exchange is waited exactly once. Several may be outstanding
(different schedules) and waited in any order. `exchange` is `post` then `wait`.

On a device transport "landed" is in stream order: with the `stream` fence the host may
return from `wait` before the bytes are there, and every later kernel on the default stream
sees them (see [Fences](#fences)).

## Fences

A device transport may have to order the writes that filled a send buffer before the
communication library reads it, and the received bytes before the next kernel reads them.
`post` does the first and `wait` the second, so a caller that packs, posts, waits and unpacks
needs nothing more. The time the fences blocked is `PendingExchange.fence_seconds`.

| Transport | Before posting | Before unpacking |
|---|---|---|
| `host` (gloo, MPI) | none: the pack kernel wrote a host array, and Taichi copies it back with a full synchronisation | the receive is complete when `wait` returns |
| `nccl`, fence `stream` (default) | none: the NCCL stream waits for the work already queued on the default stream, which includes Taichi's pack kernel | `work.wait()`: the default stream waits for the transfer, so the next Taichi kernel runs after it |
| `nccl`, fence `sync` | `ti.sync()` and `torch.cuda.synchronize()` | polls the transfer until it completes or times out, then `torch.cuda.synchronize()` |
| `loopback`, `serial` | none (CPU) | message received |

## Collectives

`allgather_object`, `allgather_array` and `barrier` involve every rank, called in the same
program order on all of them, and are independent of point-to-point traffic. The gathered
list or array is in rank order and identical (bitwise, for arrays) on every rank, so a fold in
rank order gives the same result everywhere. `allgather_array` requires the same shape and
dtype on every rank and raises `TransportError` on every rank otherwise.

## Errors and timeouts

| Exception | When |
|---|---|
| `TransportTimeout` (also a `TimeoutError`) | a blocking call exceeded its timeout |
| `TransportError` | a peer exited, a connection broke, a buffer did not match |
| `TransportUnavailable` | the transport cannot be selected: reserved, its package missing, or (`nccl`) a prerequisite failed on some rank |

Every blocking call takes `timeout` in seconds; `None` means `default_timeout()`
(`NW_TIDIST_TIMEOUT`, else 600 s). Nothing is retried. After an error from `wait` the
exchange is consumed, its receive buffers are undefined, and the streams to the peers involved
may be out of step: the next step is a collective status check, if the peers can still reach
it, or `abort`. `abort` ends the process at once (under MPI, `MPI_Abort` of the job); peers
waiting on it fail at their timeout, or at once where the transport sees the connection close.

## Implementations

| Name | Class | Notes |
|---|---|---|
| `serial` | `SerialTransport` | R = 1; self-messages only |
| `loopback` | `LoopbackTransport` | one duplex pipe per rank pair, a sender and a receiver thread per peer (no deadlock on large two-way messages); detects a closed peer at once |
| `host` (gloo) | `GlooTransport` | torch.distributed; joins or creates the default group, then uses two private gloo groups for exchanges and collectives |
| `host` (MPI) | `MpiTransport` | mpi4py; two duplicated communicators; checks `MPI_TAG_UB`; chunks messages above 2³⁰ elements; waits poll `Testall` so they can time out, without a sleep for the first 0.1 ms, then sleeping a tenth of the time already waited, at most 10 ms |
| `nccl` | `NcclTransport` | Torch CUDA tensors on device 0 over a private NCCL group, collectives on a private gloo group; see below |
| `nccl_native` (experimental) | `NativeNcclTransport` | Taichi CUDA ndarrays over direct NCCL calls (loadable `libnccl.so.2`), MPI for bootstrap, control collectives and abort; see [Native NCCL pilot](#native-nccl-pilot) |
| (test form of `nccl`) | `TorchTensorTransport(device="cpu")` | the `nccl` code path with CPU tensors over gloo, name `torch_gloo`; for tests without a GPU |
| `cuda_mpi` | `CudaMpiTransport` | reserved slot; construction raises `TransportUnavailable` |

The host transports over torch.distributed and `nccl` share their process-group set-up,
collectives and teardown (`tidist.transport.torchdist.TorchDistributedTransport`). Their
`allgather_object` sends a pickled object of up to 1024 bytes with its length in one gloo gather;
when any rank's object is larger, a second gather carries the objects.

## The `nccl` transport

`tidist.init("nccl")` (or `NW_TIDIST_TRANSPORT=nccl` with `transport="auto"`) builds
`NcclTransport`. It keeps halo planes and interface rows on the GPU:

- **Buffers.** The exchange schedules allocate their staging once, through
  `allocate_buffer`, as one-dimensional Torch tensors on `cuda:0`, the rank's own GPU after
  `tidist.device.bind_from_environment`. The Taichi pack and unpack kernels read and write
  them by device pointer: Taichi 1.7.4 passes a contiguous CUDA tensor to a kernel without
  staging it. Nothing is allocated per exchange.
- **Posting.** One `torch.distributed.batch_isend_irecv` per `post` on a private NCCL group:
  the receives, then the sends, each in `(peer, tag)` order. NCCL has no tags; both ends of a
  pair issue in that order, so the n-th send to a peer matches its n-th receive, and the two
  faces of a two-rank periodic slab stay apart. Zero-element messages are skipped; messages
  to the rank itself are a device copy on the default stream.
- **Host collectives** (status checks, the reductions of host values of `CommReductions`) run on a
  private gloo group and never touch the device. Reductions of field entries run on the NCCL group
  ([Lane allreduce](allreduce.md)).
- **Fences.** `stream` (default) or `sync`, from `fence=` or `NW_TIDIST_NCCL_FENCE`; see
  [Fences](#fences). `stream` relies on Taichi launching on the legacy default stream, which
  Torch also uses by default: a `post` or a `wait` inside `torch.cuda.stream(...)` raises
  `TransportError`, and a Torch build with per-thread default streams breaks the assumption
  without being detectable, so use `sync` there. Both modes move the same bytes.
- **Timeouts.** Under `sync` an exchange that does not complete in time raises
  `TransportTimeout`. Under `stream` the host does not wait on the transfer, so there is no
  `TransportTimeout`; Torch's NCCL watchdog is the backstop for a stall (see
  [Stalls under the `stream` fence](#stalls-under-the-stream-fence)).
- **Start-up is collective.** The transport joins or creates the default process group
  (torchrun's `env://`, or `NW_TIDIST_INIT_METHOD`), then every rank checks that Torch sees a
  CUDA device and has NCCL, that `taichi.__version__` is `(1, 7, 4)` (the stream and
  pointer behaviour the transport relies on; NW_Engine wheels report this version) and
  that Taichi was initialised with `arch=ti.cuda`,
  that the current stream is the default one and, under the `stream` fence, that the engine does
  not report another launch stream. The ranks also compare their GPUs. If any rank fails, or two
  ranks have the same GPU, every rank raises the same `TransportUnavailable`, naming each rank's reason, before any device buffer exists.
  Then the NCCL group is created and its communicator set up with one all-reduce.

Order in an entry point: `tidist.device.bind_from_environment()`, then
`ti.init(arch=ti.cuda)`, then `tidist.init("nccl")`. `auto` never selects `nccl` by itself:
it resolves to `serial` or `host` unless `NW_TIDIST_TRANSPORT=nccl` names it. This stays so
until TiPF x-slab runs over `nccl`, on two GPUs and on four, have matched a one-GPU run
within the comparison tolerance and the `host` transport bit for bit.

To check a machine, run the self-test on its GPUs:

```bash
torchrun --standalone --nproc_per_node=2 -m tidist.selftest --out selftest.json
torchrun --standalone --nproc_per_node=2 -m tidist.selftest --mask isolated
```

It compares `nccl` (both fences) with the host transport bit for bit on halo planes and
interface rows, runs an ordering check that would catch a missing fence, and times one
refresh per plane size (`--sizes`) with the per-phase breakdown of `tidist.profile`. Rank 0
prints the summary (and writes it to `--out`) before the transports close, so a teardown
that hangs keeps the result; the exit status is 0 when every check passed on every rank.
`--device cpu` runs it without a GPU.

`cuda_mpi` is a reserved slot: selecting it raises `TransportUnavailable`. The
device-resident exchange is `nccl`. A CUDA-aware MPI transport is not implemented; it would
also need an MPI built with CUDA support and a working MPI launcher on the machine.

### Stalls under the `stream` fence

Under `stream` the host never blocks on a transfer, so an exchange that cannot complete (a
peer that died or hangs, or ranks posting in a different order) does not raise. The rank
keeps queueing work until something synchronises the device or a host collective waits on
the stalled peer. Torch's NCCL watchdog then aborts the process once the NCCL operation has
been pending longer than the process-group timeout. Under torchrun the launcher then stops
the other ranks; elsewhere they fail at their own timeout. This is the accepted backstop
for now; if stalls show up in practice, a host-side timeout under `stream` will be
revisited. Use the `sync` fence to get a `TransportTimeout` instead.

- **The timeout** is the transport timeout: `timeout=` of `tidist.init` or
  `NcclTransport`, else `NW_TIDIST_TIMEOUT` (seconds), else 600 s. The NCCL group is created
  with it, so `NW_TIDIST_TIMEOUT=300` makes the watchdog fire after 300 s. TiPF reads only
  the environment variable.
- **Where the cause shows.** The aborted rank's stderr carries Torch's watchdog message,
  `Watchdog caught collective operation timeout: WorkNCCL(...)`, naming the operation and
  its timeout, followed by the process teardown. NCCL's own log has the communicator, the
  channels and the transport per peer (for example `via P2P/CUMEM/read`): set
  `NCCL_DEBUG=INFO`, and `NCCL_DEBUG_FILE=/path/nccl.%h.%p.log` to write one file per host
  and process.
- **Torch's error handling.** Whether the watchdog tears the process down is Torch's
  `TORCH_NCCL_ASYNC_ERROR_HANDLING`; leave it at Torch's default, which does. Setting it to
  `0` only logs the timeout and leaves the stalled ranks hanging.

### Native NCCL pilot

`nccl_native` is an explicit, opt-in transport. It does not replace `nccl`,
which still uses Torch CUDA buffers and remains the reference. The pilot keeps
one Taichi CUDA context per rank and packs into persistent contiguous Taichi
ndarrays. Transport views carry offsets; native NCCL exchanges device pointers
and never imports Torch for halo traffic. MPI supplies bootstrap, small control
collectives and job abort, not halo payloads.

Use a genuine MPI world (not independent ranks started by torchrun), one GPU per
rank, Taichi CUDA with its current legacy stream behavior and ndarray pointer
export, and loadable `libnccl.so.2`. Set `NW_TIDIST_NCCL_LIB` to an explicit
library if needed. Taichi records a pack-ready event on its legacy stream; a
separate nonblocking CUDA stream waits for it and runs grouped NCCL operations.
The host polls the completion event and the communicator's asynchronous error
state in `wait`, without a sleep for the first 2 ms, then sleeping a tenth of the
time already waited, at most 1 ms. This first version has no background watchdog, and timeout
polling does not bound blocking communicator initialization or the native
enqueue itself; keep the MPI/job wall-time guard. It does not silently fall
back to Torch. The inner field path does not copy to host; the explicitly
host-facing schedule entry point and debug sequence reads do.

For TiPF use `parallel.transport: nccl_native` and
`allow_experimental: true` (plus the normal slab configuration). First qualify
the exact target stack on both 2 and 4 GPUs, with both visible-device masks:

```sh
mpiexec -n 2 python -m mpi4py -m tidist.selftest --native --mask permuted --out native-2.json
```

Repeat with `--mask isolated` and 4 ranks, then compare against the existing
Torch NCCL reference and TiPF parity decks, not only the MPI host baseline.
Measure halo and end-to-end time against the existing stream-fenced transport
before promoting the pilot. The Torch path may still be faster when overlap
dominates.
