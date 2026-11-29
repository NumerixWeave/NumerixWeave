"""Offline-cache hit assertion: does a parameter change reuse the compiled kernel?

Taichi 1.7 keys its offline cache on a hash of a kernel's frontend IR. A value baked into
the kernel as a constant changes the key and recompiles; a value read from a field or a
kernel argument does not. :func:`assert_offline_cache_hit` builds and runs a kernel with
value A, resets Taichi (which writes the cache files), builds and runs it again with value
B in the same cache directory, and compares the set of ``*.tic`` kernel files.

The cache directory must be fresh and private to the test (pytest ``tmp_path``): the
default directory is shared by every Taichi process on the machine, and concurrent writers
corrupt it (lessons L404, L230). Tests using this helper compile twice and are marked
``slow``. tifem and tifft tests load this module by file path, because the members'
``tests`` packages collide on import.
"""

import gc
from pathlib import Path

import numpy as np
import taichi as ti


def kernel_files(cache_dir):
    """The ``*.tic`` kernel files under ``cache_dir``, relative to it."""

    root = Path(cache_dir)
    return frozenset(path.relative_to(root) for path in root.rglob("*.tic"))


def run_with_offline_cache(build_and_run, value, cache_dir, **init_kwargs):
    """``ti.init`` with the offline cache in ``cache_dir``, run, then ``ti.reset``.

    ``build_and_run(value)`` must build every Taichi object it uses after this init and
    return the kernel output as an array. ``init_kwargs`` default to ``default_fp=ti.f64``.
    The runtime is reset on return; the next test re-initialises its own.
    """

    kwargs = {"default_fp": ti.f64, **init_kwargs}
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=True, offline_cache_file_path=str(cache_dir), **kwargs)
    try:
        return np.array(build_and_run(value), copy=True)
    finally:
        gc.collect()
        ti.reset()


def assert_offline_cache_hit(
    build_and_run, value_a, value_b, cache_dir, *, expect_hit=True, **init_kwargs
):
    """Assert that changing ``value_a`` to ``value_b`` adds no kernel file (or adds one).

    Both runs must write output, and the outputs must differ, which proves that run B used
    its value. With ``expect_hit=False`` the change must add at least one kernel file: use
    it as the negative control of a test. Returns ``(output_a, output_b, added_files)``.
    """

    cache_dir = Path(cache_dir)
    if kernel_files(cache_dir):
        raise AssertionError(f"{cache_dir} must start without kernel files")
    out_a = run_with_offline_cache(build_and_run, value_a, cache_dir, **init_kwargs)
    after_a = kernel_files(cache_dir)
    assert after_a, "run A wrote no kernel file; the offline cache did not take effect"
    out_b = run_with_offline_cache(build_and_run, value_b, cache_dir, **init_kwargs)
    added = kernel_files(cache_dir) - after_a
    assert not np.array_equal(out_a, out_b), "the output did not change: run B ignored its value"
    if expect_hit:
        assert not added, f"the value change recompiled: new kernel files {sorted(map(str, added))}"
    else:
        assert added, "expected the value change to recompile, but no kernel file was added"
    return out_a, out_b, added
