# ti_diagnostics: Taichi IR diagnostics

Capture a Taichi `print_ir` dump of any script or test, then scan it for the two
Taichi 1.7.4 compiler defects found during the #909 and #934 investigations
(2026-10-22 to 2026-10-26):

| Command   | Finds | Symptom it explains |
|-----------|-------|---------------------|
| `stores`  | `local`/`global` stores whose value **shape** differs from the slot (`Tensor (6) f64` into `*f64`) | Linux LLVM backend aborts the process: `llvm::StoreInst::AssertOK ... "Ptr must be a pointer to Val type!"`, `Fatal Python error: Aborted` (#909; L494, L496). macOS compiles it, sometimes with a silently wrong value. |
| `offload` | global temporaries of the post-offload IR that are not aligned to their element size, and the tasks that store and load them | CUDA `CUDA_ERROR_MISALIGNED_ADDRESS` at the next stream synchronize, sticky for the process; x64 tolerates it (#934; L497). |

The parsers (`ir_text`, `stores`, `offload`, `capture`) are pure stdlib. Only
`witnesses` imports `taichi`, inside its functions.

## Commands

Run from the repository root (`tools/` is a namespace package):

```bash
uv run python -m tools.ti_diagnostics capture [--cfg-off] [--arch x64|cuda|...] [--env K=V] \
    [--timeout S] [--cwd DIR] DUMP -- CMD [ARG ...]
uv run python -m tools.ti_diagnostics stores DUMP [--all-stages]
uv run python -m tools.ti_diagnostics offload DUMP [--kernel TEXT] [--no-tasks] [--write-block FILE]
uv run python -m tools.ti_diagnostics witness {stores,offload,offload-nested,all} [--dump-dir DIR]
```

- **capture**: runs `CMD` in a subprocess with stdout and stderr redirected at
  file-descriptor level into `DUMP` (`> DUMP 2>&1`). It sets `TI_PRINT_IR=1`,
  `TI_OFFLINE_CACHE=0`, `TI_NUM_COMPILE_THREADS=1`, `TI_LOG_LEVEL=info` (an
  inherited `trace` or `debug` is kept) and `PYTHONUNBUFFERED=1`;
  `--cfg-off` adds `TI_CFG_OPTIMIZATION=0`, `--arch` sets `TI_ARCH`. A `*.py`
  command runs with the current interpreter; a pytest command gets `-s` unless it
  already has `-s`/`--capture`. `--timeout` kills the whole process group. It
  prints the dump size, kernel-block and stage-title counts and the exit status,
  and warns about an empty dump or an environment variable that `ti.init`
  overrode. Its exit status is the child's (124 on timeout, 128+N on signal N).
- **stores**: the checked blocks are the ones the code generator sees: the last
  block of every task (see below). `--all-stages` scans every printed stage and
  reports where each mismatch first appears. Same-shape dtype differences
  (`i32` into `*f64`, `Tensor (3) i32` into `*[Tensor (3) f64]`) are legal early
  stores that the type check casts later. They are counted as `casts` and never
  fail the scan. Pointer-valued stores are ignored. Exit 1 on a shape mismatch,
  2 when the dump has no kernel block.
- **offload**: for each kernel with offloaded tasks: the post-offload block, the
  task count by kind, every distinct `(offset, type)` global temporary with its
  size, the misaligned ones with the tasks that store and load them, and a
  per-task store/load table. Tasks are numbered from 0 in print order, which is
  Taichi's task name `<kernel>_kernel_<k>_<kind>`, the name compute-sanitizer
  prints. `--write-block` saves the selected block(s) for reading. Exit 1 when a
  temporary is misaligned, 2 when no kernel has offloaded tasks.
- **witness**: compiles a tiny kernel on the CPU through `capture` (a few seconds)
  and checks that the analysis sees the pattern. Use it to self-check a Taichi
  install or a parser change:
  - `stores`: `a, _ = scalar_pair()` then `b, _ = vector_pair()`, so a
    `Tensor (3) f64` lands in the `f64` slot of `_`. Bounded lane. On macOS the
    scanner reports it. On Linux the compile aborts (SIGABRT), which also counts
    as the pattern.
  - `offload`: a top-level body with an `i32` and a `Vector(81) f64` local used
    across two non-static loops. The result is 4 tasks and 2 global temporaries.
    It does **not** reproduce the misaligned offset: Taichi puts this tensor at
    648, a multiple of its own size.
  - `offload-nested`: the same body inside `for _ in range(1):`. No global
    temporaries: the #934 fix shape.

## Workflow

```bash
# 1. capture (bounded lane for stores; the default lane removes the dead store)
uv run python -m tools.ti_diagnostics capture --cfg-off /tmp/ir.txt -- \
    python -m pytest libs/.../test_x.py -k "case" -p no:cacheprovider
# 2. scan
uv run python -m tools.ti_diagnostics stores /tmp/ir.txt
uv run python -m tools.ti_diagnostics offload /tmp/ir.txt --kernel diagnostics_kernel
# 3. read the block that matters
uv run python -m tools.ti_diagnostics offload /tmp/ir.txt --kernel diagnostics_kernel \
    --write-block /tmp/post_offload.txt
```

Narrow a pytest target to one test (`-k`): every kernel compiled in the process
is printed, and a compile-bound file can produce several GB of IR (the hill48
`diagnostics_kernel` alone is 262 MB). The parsers stream the dump one block at
a time, so size is not a parsing problem.

## How a dump is laid out

```
[I ...] [ir_printer.cpp:operator()@993] [k_c80_0] Offloaded:          <- stderr: stage title
kernel {                                                               <- stdout: IR body
  $0 = offloaded
  body { ... <*i32> $5 = global tmp var (offset = 0 B) ... }
  $17 = offloaded range_for(0, 81) grid_dim=0 block_dim=32
  ...
}
[I ...] [ir_printer.cpp:operator()@993] [k_c80_0.simplify] die:       <- simplify sub-pass
...
[I ...] [ir_printer.cpp:operator()@993] [k_c80_0] Start offload_to_executable:
kernel {                                                               <- ONE task per block
  $0 = offloaded
  ...
```

- The title carries the kernel instance name, with a `.simplify` suffix for the
  simplify sub-passes. Both belong to the same kernel.
- From `Offloaded:` to `Simplified III:` the whole kernel is printed split into
  tasks, with its global temporaries. The **post-offload block** is the *last*
  block with the *most* `= offloaded` statements, chosen per kernel.
- After that, each task runs its own pass sequence, starting at
  `Start offload_to_executable:`, and is printed as a one-task block. The code
  generator sees the last block of **each** task, so a "last block of the
  kernel" check only looks at the final task.

## Gotchas

- **fd-level capture only.** Taichi's C++ writes the IR to the process's stdout
  file descriptor, so `contextlib.redirect_stdout` captures nothing. The first
  #934 capture came back empty this way. Use a subprocess with `2>&1` into one
  file, which `capture` does.
- **Stage titles are on stderr, at log level info.** Without the merge, or with
  `ti.init(log_level=ti.WARN)`, every block is attributed to `?`. `offload`
  still works, treating the dump as one anonymous kernel. `stores` then checks
  only the last block in the dump, because the `Start offload_to_executable`
  titles that separate the tasks are gone. Use `--all-stages` on such a dump.
  A job environment that exports a quiet `TI_LOG_LEVEL` (`error`, `warn`) drops
  the titles the same way, so `capture` sets `TI_LOG_LEVEL=info` for the child.
- **The offline cache hides the compile.** A kernel loaded from the cache prints
  no IR. `capture` sets `TI_OFFLINE_CACHE=0`.
- **pytest swallows the IR** with its own fd-level capture. `capture` appends
  `-s`. A first EOS capture without `TI_OFFLINE_CACHE=0` and `-s` produced an
  11 KB dump with zero kernel blocks.
- **An explicit `ti.init` keyword beats its `TI_*` variable.** Only `TI_ARCH`
  overrides the `arch` keyword. Taichi then logs `Environment variable TI_X=...
  overridden by ti.init argument "x"`, and `capture` repeats it as a warning.
  A script that passes `offline_cache=True`, `print_ir=False` or a log level
  above info must be edited.
- **Bounded lane.** Only `TI_CFG_OPTIMIZATION=0` keeps the dead stores of the
  #909 pattern in the printed IR (L494). The `stores` witness shows one
  mismatched store there and none in the default lane.
- **`[^>\n]*` in the type regexes is deliberate.** `[^>]*` runs across lines on a
  statement without a type prefix and pairs the wrong type with an id.
- **The store witness is macOS-only as a scan.** On Linux the compile aborts the
  process before anything useful is printed. Capture on macOS, or read the abort
  as the signal. A Linux CUDA run also reported no `print_ir` output at all from
  the Linux 1.7.4 wheel (L494). That run predates the offline-cache and pytest
  `-s` gotchas above, so it is unknown whether the wheel or the capture was at
  fault. Check a Linux capture with `witness offload` first.
- **Misalignment needs the real kernel.** In both the witnesses and most of the
  hill48 layout, Taichi 1.7.4 places a tensor temporary at a multiple of its own
  size (`i32`@0 then `Tensor (81) f64`@648; `Tensor (81) f64`@16200 after an `f64`
  at 15704). The two hill48 `Tensor (3, 3) f64` temporaries at 15556 and 15628,
  straight after an `i32` at 15552, are the exception. The few-line witnesses do
  not reach that allocation path, so the alignment check is tested on a fixture
  modelled on that layout.

## Confirming #934 on the GPU

The unwrapped reproducer ran on CUDA
under `compute-sanitizer --tool memcheck`. Its first report matched
the `offload` prediction (task 0, an 8-byte access, an address ≡ 4 mod 8):

```
Invalid __global__ write of size 8 bytes at diagnostics_kernel_c84_0_kernel_0_serial+0x26a90
Address 0x7fbbd600ccc4 is misaligned
```

The command (cluster submission is gated, see `INV-GPU-2`):

```bash
TI_ARCH=cuda compute-sanitizer --tool memcheck --print-limit 50 --show-backtrace no \
    --error-exitcode 99 python -m pytest <file> -s -k "<one case>"
```

## The #934 fix pattern (no tool)

A single-point test kernel that calls a finite-strain block or LogStrain entry at
the kernel's top level gets its inner non-static loops offloaded as separate
tasks, with cross-task values in global temporaries. Wrapping the body runs the
entry as one task with nothing crossing tasks:

```python
@ti.kernel
def diagnostics_kernel():
    # One offloaded task: a top-level call of the block entry would split its inner loops
    # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
    for _ in range(1):
        out = block.eval_pk1_state_diagnostics(state, 0.0)
        ...
```

Commit 0991904d1 applied this to 39 kernels in 9 files. It used a line-number
driven rewriter that is not shipped here, because it only handled a bare
`@ti.kernel` decorator directly above the `def`. Check a rewrite with
`offload --kernel <name>`: the wrapped hill48 kernel has 2 tasks and 0 global
temporaries.

## Related

- Issues #909 (Linux `StoreInst::AssertOK` aborts) and #934 (CUDA misaligned
  global temporaries).
- Lessons L494 (type-changing throwaway name; bounded
  lane), L496 (single-argument `ti.max`, mock gather shape), L497 (top-level entry
  offload misalignment).
- `libs/ticonstit/tests/unit/gtn/test_gtn_uni_local_store_types.py`: the
  ticonstit-side store check, kept in place. It shares the `STORE`/`DEFINITION`
  regexes **by copy**, because libs must not import `tools` (`INV-DG-1`). It
  still reports dtype-only casts and pointer stores as mismatches and checks only
  the kernel's last block; this package does not.

Tests: `uv run pytest tools/tests/test_ti_diagnostics.py -q` (fixtures in
`tools/tests/fixtures/ti_diagnostics/`; the witness tests compile on the CPU in
under a second each).
