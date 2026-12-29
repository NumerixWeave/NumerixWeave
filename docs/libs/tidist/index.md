# tidist

<img src="assets/logo.webp" alt="tiDist logo" class="nw-pkg-logo">

`tidist` (distribution `nw-tidist`, import `tidist`) runs a NumerixWeave simulation as R
processes, one rank per GPU on CUDA. It holds the parts of a
distributed run that carry no physics; the applications keep their fields, boundary
conditions, solvers and output layouts.

!!! warning "Experimental"
    Every public name in `tidist` is in the Experimental tier ([stability](stability.md)):
    it may change or go in any minor release without deprecation.

## Place in the workspace

`tidist` is a pure leaf library (`INV-DG-1`): its only core dependency is `numpy`, and it
imports no other workspace member. Like every member that imports Taichi it leaves the
Taichi backend to the bundle (`INV-DG-6`). `numerixweave-engine` installs NW_Engine.
The transports that need more import it lazily:

| Extra | Adds | Used by |
|---|---|---|
| `nw-tidist[torch]` | `torch>=2.6` | the `host` transport over torch.distributed gloo, and the `nccl` device transport |
| `nw-tidist[mpi]` | `mpi4py>=4.1` | the `host` transport over MPI |
| `nw-tidist[full]` | both | |

`tisolvers` never imports `tidist`, nor the reverse. Where a solver needs global reductions,
`tisolvers` defines the protocol it calls and `tidist` implements it structurally; the
application, the only member that sees both, injects the instance.

## Entry point

```python
import tidist

ctx = tidist.init()                 # transport="auto"
print(ctx.rank, ctx.size, ctx.local_rank, ctx.transport_name)
ctx.close()
```

`tidist.init(transport="auto", *, timeout=None, host_backend="auto", fence=None)` returns a
`DistributedContext` with `rank`, `size`, `local_rank` and `transport`, plus the services built
on the transport (`reductions`, `status`, `schedules`). `tidist.serial_context()` is the
one-rank identity and needs no launcher.

### Rank discovery

Rank and size are read from the launcher's environment in this order; the first source
present wins:

| Source | Rank | Size |
|---|---|---|
| torch-style (torchrun, or a job kit) | `RANK` | `WORLD_SIZE` |
| Open MPI | `OMPI_COMM_WORLD_RANK` | `OMPI_COMM_WORLD_SIZE` |
| Slurm | `SLURM_PROCID` | `SLURM_NTASKS` (or `SLURM_NPROCS`) |
| none | 0 | 1 |

The local rank has its own resolver, `tidist.device.local_rank_from_environment`, which
device binding and the per-rank kernel cache use too, so all three agree. It takes the first
variable set among `NW_LOCAL_RANK` (an explicit override), `LOCAL_RANK`,
`OMPI_COMM_WORLD_LOCAL_RANK` and `SLURM_LOCALID`, innermost launcher first, whichever source
gave the rank. With none set, the local rank is 0.

### Transport selection

| `transport=` | Result |
|---|---|
| `auto` | inside the test harness or loopback launcher: their loopback context; else the transport `NW_TIDIST_TRANSPORT` names (`serial`, `host`, `nccl` or `nccl_native`) when it is set; else R = 1: `serial`, otherwise `host`. `auto` never picks `nccl` by itself, and will not until TiPF x-slab runs over `nccl`, on two GPUs and on four, have matched a one-GPU run within the comparison tolerance and the `host` transport bit for bit ([details](transport.md#the-nccl-transport)) |
| `serial` | one rank; refused when the launcher started more |
| `host` | NumPy buffers over mpi4py when launched under MPI (and mpi4py imports), gloo otherwise; `NW_TIDIST_HOST_BACKEND=gloo` or `mpi` forces one |
| `nccl` | Torch CUDA buffers on the rank's GPU over NCCL ([details](transport.md#the-nccl-transport)); needs `nw-tidist[torch]`, the device bound and Taichi initialised with `arch=ti.cuda` first; `fence=` or `NW_TIDIST_NCCL_FENCE` chooses `stream` (default) or `sync` |
| `nccl_native` | experimental pilot: Taichi CUDA ndarrays over direct NCCL calls (loadable `libnccl.so.2`), with MPI (`nw-tidist[mpi]`) for bootstrap, control collectives and abort ([details](transport.md#native-nccl-pilot)); chosen by name or by `NW_TIDIST_TRANSPORT=nccl_native`, never by `auto` on its own |
| `loopback` | only inside `tidist.testing.run_ranks` and `python -m tidist.loopback` |
| `cuda_mpi` | reserved; refused with `TransportUnavailable` |

The gloo backend rendezvouses through `NW_TIDIST_INIT_METHOD` (for example
`file:///shared/run/rendezvous`), or through `env://` with `MASTER_ADDR` and `MASTER_PORT`.
All three are read from the `environ` passed to `tidist.init`, like the rank variables; when
that mapping names another `MASTER_ADDR`/`MASTER_PORT` than `os.environ`, the equivalent
`tcp://` address is used.

Every blocking transport call times out after `timeout` seconds, default
`NW_TIDIST_TIMEOUT` or 600 s.

### Device binding

`tidist.device` gives each rank one GPU and checks the result. Nothing in it imports Taichi
or Torch.

| Function | What it does |
|---|---|
| `bind_from_environment()` | rotates `CUDA_VISIBLE_DEVICES` so that the rank's GPU is ordinal 0 and the peers stay visible (left unchanged when each rank already sees one GPU); call it before anything creates a CUDA context |
| `cuda_device_identity(ordinal=0)` | reads `uuid`, `pci_bus_id`, `name` and `driver_version` of a CUDA ordinal through the driver library (`libcuda`), creating no context; `None` on a host without a CUDA driver or device |
| `cuda_memory_info()` | `(free, total)` bytes of the device through `cuMemGetInfo`, in the context current on the calling thread or, without one, in ordinal 0's primary context when that is already active (borrowed for the call, never created); `None` on a host without a CUDA driver or context. `free` is device-wide |
| `format_uuid(raw)` | formats the 16 bytes of a CUDA UUID as `nvidia-smi` prints it, `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` |
| `verify_rank_devices(transport, binding, identity)` | collective: gathers every rank's `(hostname, uuid)`, runs `verify_binding` on them when any rank has a UUID (two ranks on one GPU, a rank without a UUID, or a UUID mask that does not match raise `DeviceBindingError` on every rank), and returns this rank's record: `hostname`, the identity keys, `local_rank`, `binding_source`, `visible_devices`, `mask_changed`, `verified` (`false` on a CPU run, where nothing is checked) and `ranks`, the run's `[hostname, uuid]` per rank |
| `verify_binding(...)` | the check `verify_rank_devices` runs, on a list you gathered yourself |

The order in an entry point is `bind_from_environment()`, then `ti.init`, then
`tidist.init`, then `verify_rank_devices(ctx.transport, binding, cuda_device_identity())`.

## Further pages

- [Transport contract](transport.md): buffers, tags, ordering, completion and errors.
- [Exchange schedules](schedules.md): row and slab schedules, their one-time validation,
  refresh and assemble, the pack kernels and the debug sequence word.
- [Redistribution](redistribution.md): moving a whole grid between two box decompositions,
  for example the transpose of a distributed Fourier transform.
- [Reductions and step status](collectives.md): bitwise-identical host reductions, the
  collective failure check and the abort backstop.
- [Lane allreduce](allreduce.md): reducing up to 128 lanes of a transport buffer in place,
  on the GPU under `nccl`, and what each order promises about bits.
- [Sharded checkpoints](checkpoint.md): one file per rank, a manifest published last, and the
  validation before a restart.
- [Testing multi-rank code](testing.md): `run_ranks`, the loopback launcher and the GPU
  self-test.
