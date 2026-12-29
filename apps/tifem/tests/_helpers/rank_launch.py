"""Rank processes that keep their compiled kernels, for the tests of implicit runs on ranks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tidist.testing import run_ranks


def launch(cache: Path, ranks: int, program, *args: Any) -> list[Any]:
    """``program(ctx, *args)`` on ``ranks`` new CPU processes; the results in the order of the ranks.

    Compiling takes most of the time of a launch, and every process would do it again: ``cache``
    keeps the compiled kernels from one launch to the next, in a folder per rank, because
    processes that run at the same time must not share one.
    """
    return run_ranks(ranks, _on_cpu, str(cache), program, *args, timeout=1800, init_taichi=False)


def _on_cpu(ctx, cache, program, *args):
    import taichi as ti

    # Bits are compared, and a sum on a GPU has no fixed order. TI_ARCH would override arch.
    os.environ.pop("TI_ARCH", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        # One thread per rank fixes the order of the atomic adds, and so every bit.
        cpu_max_num_threads=1,
        cfg_optimization=False,  # compiles several times as fast
        offline_cache=True,
        offline_cache_file_path=os.path.join(cache, f"ranks{ctx.size}_rank{ctx.rank}"),
    )
    try:
        return program(ctx, *args)
    finally:
        ti.reset()  # writes the index of the cache; a rank process ends without exit handlers
