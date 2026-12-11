# tidist — distributed-memory building blocks for Taichi solvers

`tidist` (distribution `nw-tidist`) runs a NumerixWeave simulation as R processes, one rank per
GPU on CUDA. It owns the pieces every distributed application needs
and no physics: rank discovery, transports, exchange of halo planes and interface rows, and
the multi-process test harness.

**Status: experimental.** Every public name may change in any minor release.

The only base dependency is `numpy`. The beta bundle supplies NW_Engine, and
`tidist` imports no other workspace member (`INV-DG-1`). Transports load their
optional dependencies when selected.

| Extra | Adds | For |
|---|---|---|
| `nw-tidist[torch]` | `torch>=2.6` | the `host` transport over torch.distributed (gloo), and the `nccl` transport |
| `nw-tidist[mpi]` | `mpi4py>=4.1` | the `host` transport over MPI |
| `nw-tidist[full]` | both | |

## Entry point

```python
import tidist

ctx = tidist.init()          # rank discovery + transport selection ("auto")
ctx.rank, ctx.size, ctx.local_rank, ctx.transport_name
```

`tidist.serial_context()` is the one-rank identity. Ranks come from the launcher:
torch-style `RANK`/`WORLD_SIZE`, Open MPI `OMPI_COMM_WORLD_*`, or Slurm
`SLURM_PROCID`/`SLURM_NTASKS`. The local rank is the first of `NW_LOCAL_RANK`, `LOCAL_RANK`,
`OMPI_COMM_WORLD_LOCAL_RANK`, `SLURM_LOCALID` that is set, the same for the context, device
binding and the kernel cache.

## Transports

| Name | What |
|---|---|
| `serial` | one rank; messages to self are local copies |
| `loopback` | multiprocessing pipes on one machine; tests and macOS |
| `host` | NumPy buffers over torch.distributed gloo or mpi4py |
| `nccl` | Torch CUDA buffers on the rank's GPU over NCCL, packed by pointer; no host copy |
| `nccl_native` | experimental pilot: Taichi CUDA ndarrays over direct NCCL calls (loadable `libnccl.so.2`), with MPI (`nw-tidist[mpi]`) for bootstrap and control |
| `cuda_mpi` | reserved; refuses selection |

`nccl` is chosen by name (`tidist.init("nccl")` or `NW_TIDIST_TRANSPORT=nccl`), never by
`auto`. Check a node with `torchrun --standalone --nproc_per_node=2 -m tidist.selftest`, which
compares it with the host transport bit for bit and times both.

The transport contract (buffers, tags, ordering, completion, errors) is documented in
`tidist.transport.base` and in the [library docs](../../docs/libs/tidist/index.md).

## Reductions and step status

`ctx.reductions` (`CommReductions`) gives host SUM/MIN/MAX/bit-OR and in-place lane
reductions whose results are bitwise identical on every rank (one allgather, then a fold in
rank order); it matches the tisolvers reduction provider protocol structurally.
`ctx.status.step_status(...)` records rank-local failures and decision scalars, and its
`check()` at a step boundary raises the same exception on every rank.
`ctx.status.install_abort_handler()` makes an uncaught exception abort the whole job. See
the [library docs](../../docs/libs/tidist/collectives.md).

## Exchange schedules

`ctx.schedules.nodes(piece, components=(3,))` and `ctx.schedules.slab(partition)` build an
`ExchangeSchedule`: per-peer row maps or slab plane ranges with staging buffers allocated
once, validated across ranks once at build time. `refresh(field)` overwrites ghosts from
owners; `assemble(field)` adds ghost contributions into owners in ascending peer rank, with
the same bits on every rank (equal to the serial rank-order sum bit for bit only under
`ti.init(fast_math=False)`); `start`/`finish` split an exchange around other work. The Taichi pack kernels
are in `tidist.pack`. `NW_TIDIST_PROFILE=host` (or `sync`) records per schedule the messages
and bytes of each exchange and its pack, post, fence, wait and unpack times
(`ctx.schedules.profiles()`). See the [library docs](../../docs/libs/tidist/schedules.md).

## Testing multi-rank code

```python
from tidist.testing import run_ranks

def program(ctx, n):          # module level, so spawned ranks can import it
    ...

results = run_ranks(2, program, 16, timeout=60)   # per-rank results, rank order
```

Each rank is a spawned process with `ti.init(arch=ti.cpu, offline_cache=False,
cpu_max_num_threads=1)`. A failure in any rank stops all of them and raises `RankFailure`
with every rank's traceback. `python -m tidist.loopback -n 2 my_script.py` runs a whole
program the same way.
