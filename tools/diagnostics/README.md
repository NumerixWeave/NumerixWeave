# Diagnostics

Checks and measurements of compiled kernels and host-device traffic. Run them
from the workspace root.

## `fast_math_guard_check.py DUMP_DIR`

Checks that LLVM kept the tisolvers fast-math guards (the `opaque` ORs that
protect Kahan compensation) in compiled Taichi kernels, by comparing Taichi's LLVM
dumps before and after optimization task by task; names every task whose guards
all vanished. Exit 0 when none lost them, 1 when some did, 2 when no task had
guards. The module docstring has the recipe for the dumps (an empty folder, the
offline cache off, `TI_PRINT_KERNEL_LLVM_IR=1`,
`TI_PRINT_KERNEL_LLVM_IR_OPTIMIZED=1`, `TISOLVERS_TEST_FAST_MATH=1`).

Run it on every new engine build or LLVM version, and after adding an
`opaque_zero` call site.

## `transfer_guard_plugin.py` and `transfer_guard_summary.py`

A pytest plugin that wraps each test body in `tisolvers.utils.transfer_guard`'s
`TransferGuard`, prints a `GUARD` line of host crossings per test and, with
`--transfer-guard-jsonl PATH`, appends per-iteration and per-solve records.
`--transfer-guard-split` synchronizes before each blocking crossing so that
queued device work (backlog) is timed apart from the crossing.

```bash
PYTHONPATH=$PWD/libs/tisolvers/src:$PWD/tools/diagnostics python -m pytest \
    -p transfer_guard_plugin --transfer-guard-jsonl normal.jsonl \
    libs/tisolvers/tests/unit/linear libs/tisolvers/tests/unit/nonlinear
python tools/diagnostics/transfer_guard_summary.py normal.jsonl [split.jsonl]
```

The summary prints a Markdown table per file and solver: solves, iterations per
solve, steady-state host wait per iteration and per solve, backlog (split mode),
crossings and bytes per iteration by kind, and one row per section (L-BFGS
`two_loop` and `history_update`, Anderson proposal).

Expected side effects when measuring: split mode breaks the five device-diagonal
PCG no-sync tests, and on the CPU the plugin adds enough memory to fail the AMG
memory-flat test.
