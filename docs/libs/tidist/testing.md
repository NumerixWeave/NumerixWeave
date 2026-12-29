# Testing multi-rank code

## `run_ranks`

```python
from tidist.testing import run_ranks

# in an importable module (spawned ranks import it by name), not in a test file
def program(ctx, count):
    ...
    return something_picklable

results = run_ranks(3, program, 16, timeout=60)   # list, rank order
```

`run_ranks(n, fn, *args, timeout=120, init_taichi=True, ti_init_kwargs=None,
transport_timeout=None)`:

- starts `n` processes with the multiprocessing `spawn` context and connects them with the
  loopback transport;
- sets `RANK`, `WORLD_SIZE` and `LOCAL_RANK` in each, and runs
  `ti.init(arch=ti.cpu, offline_cache=False, cpu_max_num_threads=1, **ti_init_kwargs)` unless
  `init_taichi=False`;
- calls `fn(ctx, *args)` with the rank's `DistributedContext`; `tidist.init()` inside the rank
  returns that same context;
- returns the per-rank results in rank order.

On failure it raises `RankFailure`, whose message holds every reported traceback and every
dumped stack:

- when a rank raises or exits without reporting, reports are collected for 0.5 s more (peers
  waiting on the failed rank see its pipe close and fail too), then every rank still running
  is stopped with `SIGTERM`, which makes it dump its Python stack;
- on `timeout`, the same, raised as `RankTimeout`.

Attributes `tracebacks`, `stacks` and `exitcodes` map rank to text or code.

Keep multi-rank tests small: each rank pays a process start, and with `init_taichi` a Taichi
import and its own kernel compiles. A run without Taichi takes well under a second.

The rank functions of the tidist suite live in `libs/tidist/tests/_helpers/`, which the
member's `conftest.py` puts on `sys.path`; spawned ranks inherit the parent's `sys.path`.

## `python -m tidist.loopback`

```bash
python -m tidist.loopback -n 2 [--timeout SECONDS] my_program.py [args ...]
python -m tidist.loopback -n 2 some.module [args ...]
```

Runs a whole program on N loopback ranks: each rank executes the script or module as
`__main__` with its arguments, and `tidist.init()` returns the loopback context. The launcher
does not initialize Taichi; the program does. Exit status 0 when every rank finishes, 1
otherwise, with the report on stderr. This is the multi-rank path on machines without MPI or a
GPU, such as macOS.

## MPI

Tests marked `mpi` run the same checks under `mpiexec -n 2 python -m mpi4py` and skip
unless mpi4py and `mpiexec` are installed. CI has neither.

## Without a GPU: the device transport's code path

`tidist.transport.TorchTensorTransport(rank, size, device="cpu", fence=..., init_method=...)`
runs the `nccl` transport's code with CPU Torch tensors over gloo: staging tensors allocated
by the transport, Taichi kernels packing into them by pointer, batched posts, both fence
modes. Wrap it with `tidist.init(transport)` and run any schedule program on it inside
`run_ranks`, with a file-store rendezvous per call (`init_method="file:///tmp/store"`); its
results must equal the loopback run's bit for bit. The suite does this for every schedule
program, and TiPF for its x-slab runs. Their three-rank cases carry the `slow` marker, so
`-m "not slow"` runs them at R <= 2, with both fences.

## GPUs

Tests marked `gpu` need Torch and two visible GPUs and skip otherwise; CI has none. They
start two ranks with `run_ranks`; each binds its GPU, initialises Taichi on CUDA and builds
the `nccl` transport, so the test process never touches CUDA itself.

On a node with GPUs, the self-test compares `nccl` with the host transport and times both:

```bash
torchrun --standalone --nproc_per_node=2 -m tidist.selftest --out selftest.json
torchrun --standalone --nproc_per_node=2 -m tidist.selftest --mask isolated --fence sync
torchrun --standalone --nproc_per_node=2 -m tidist.selftest --suite allreduce --out allreduce.json
```

Options: `--suite exchange|allreduce|all` (halo, row and redistribution exchanges, the default; the
[lane allreduce](allreduce.md) against the host fold, with its ordering check and the time
per call; or both), `--fence stream|sync|both`, `--mask permuted|isolated` (rotate the visible list, or
narrow it to the rank's own GPU as cgroup isolation would), `--sizes 128,640,1280` (plane
edges for the timing), `--repeat`, `--trials`, `--init-method`, `--device cpu`. Rank 0
prints a JSON summary of every rank (checks, environment, NCCL version, timings with the
per-phase breakdown), and writes it to `--out`, before the transports close, so a teardown
that hangs does not lose it; the exit status is 0 only when every check passed.
