#!/usr/bin/env python3
"""Check that LLVM kept the tisolvers fast-math guards in compiled Taichi kernels.

tisolvers protects Kahan and Neumaier compensation under fast math by OR-ing
each value's bits with a runtime zero (``opaque``, ``opaque_f32``,
``opaque_zero`` in ``tisolvers/utils/reductions.py``). If LLVM can prove the
zero is 0 (for example when ``opaque_zero`` gets the bound of an enclosing
loop), it removes the ORs and reassociation folds the compensation away.

The check compares Taichi's LLVM dumps before and after optimization. A kernel
task whose unoptimized IR has guards (an integer ``or`` whose result is bitcast
back to float/double, scalar or vector) but whose optimized IR has no ``or`` at
all lost its guard. A task that keeps any ``or`` is reported as kept: dead-code
removal can drop some guards legitimately (an unused correction term), so the
count after optimization is not compared with the count before.

Range-for tasks are emitted as a task function followed by an internal
``function_body``; guards in the body are credited to the task before it.

Producing the dumps (the files land in the current directory, one pair per
compiled kernel; use an empty directory and run pytest by absolute paths;
<workspace> is the folder with the workspace pyproject.toml):

    cd <empty dir> && TI_OFFLINE_CACHE=0 TI_PRINT_KERNEL_LLVM_IR=1 \
      TI_PRINT_KERNEL_LLVM_IR_OPTIMIZED=1 TISOLVERS_TEST_FAST_MATH=1 \
      PYTHONPATH=<workspace>/libs/*/src... <venv>/bin/python -m pytest \
      --rootdir <workspace> -c <workspace>/pyproject.toml <test files>

Keep ``TI_ARCH`` unset (Taichi rejects ``TI_ARCH=cpu``). The offline cache
must be off, or cached kernels are not recompiled and not dumped.

Usage: fast_math_guard_check.py <dump dir>
Exit status: 0 if no task lost its guards, 1 if any did, 2 if none had guards.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

DEFINE = re.compile(r"^define [^@]*@([A-Za-z0-9_.]+)\(")
OR = re.compile(r"^\s*(%[\w.]+) = or (?:disjoint )?(?:<\d+ x )?i(?:32|64)>? ")
BITCAST = re.compile(r"bitcast (?:<\d+ x )?i(?:32|64)>? (%[\w.]+) to (?:<\d+ x )?(?:float|double)")


def count_guards(path, any_or):
    """Guards per kernel task in one .ll file.

    With ``any_or`` every integer ``or`` counts (used on optimized IR, where a
    kept guard may be stored as an integer instead of bitcast back).
    """
    counts = defaultdict(int)
    task, ors = None, set()
    for line in path.read_text().splitlines():
        m = DEFINE.match(line)
        if m:
            if "_kernel_" in m.group(1):
                task = m.group(1)
            ors = set()
            continue
        if task is None:
            continue
        m = OR.match(line)
        if m:
            ors.add(m.group(1))
            if any_or:
                counts[task] += 1
            continue
        if not any_or:
            counts[task] += sum(1 for v in BITCAST.findall(line) if v in ors)
    return counts


def collect(directory, pattern, any_or):
    totals = defaultdict(int)
    for f in directory.glob(pattern):
        for task, n in count_guards(f, any_or).items():
            totals[task] = max(totals[task], n)
    return totals


def kernel_name(task):
    return re.sub(r"_c\d+_\d+_kernel_.*", "", task)


def main():
    if sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__)
        return
    if len(sys.argv) != 2:
        sys.exit("usage: fast_math_guard_check.py <dump dir>")
    d = Path(sys.argv[1])
    before = collect(d, "taichi_kernel_generic_llvm_ir_*.ll", any_or=False)
    after = collect(d, "taichi_kernel_cpu_llvm_ir_optimized_*.ll", any_or=True)
    guarded = sorted(t for t, n in before.items() if n > 0)
    lost = [t for t in guarded if after.get(t, 0) == 0]
    kept = [t for t in guarded if after.get(t, 0) > 0]
    print(f"tasks with guards before optimization: {len(guarded)}")
    print(f"  kept:  {len(kept)} tasks in {len({kernel_name(t) for t in kept})} kernels")
    print(f"  LOST:  {len(lost)} tasks in {len({kernel_name(t) for t in lost})} kernels")
    for t in lost:
        print(f"    LOST {t}: {before[t]} guards before, no or after")
    print("kept kernels:", ", ".join(sorted({kernel_name(t) for t in kept})) or "-")
    if not guarded:
        sys.exit(2)
    sys.exit(1 if lost else 0)


if __name__ == "__main__":
    main()
