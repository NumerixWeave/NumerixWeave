"""Warmed production thermal steps and Python-visible transfer counts."""

import os
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import taichi as ti
from taichi.lang import impl
from taichi.lang.field import Field, ScalarField
from taichi.lang.kernel_impl import Kernel
from taichi.lang.matrix import MatrixField


def advance_thermal_step(strategy):
    strategy._step_count += 1
    result = strategy._advance()
    assert result.converged
    strategy._time = result.time
    return result


@contextmanager
def observe_thermal_step(*, callsites=False):
    """Count Python-visible field operations and scalar-returning kernel calls."""
    events = Counter()
    # The cwd may be reached through a symlinked path: os.getcwd() is the physical path while
    # co_filename follows the logical sys.path entry. Compare canonical paths on both sides,
    # ignoring case where the filesystem does (the logical spelling may differ in case).
    fold = str.lower if sys.platform in ("darwin", "win32") else str
    source_root = os.path.realpath(os.getcwd()) + os.sep
    folded_root = fold(source_root)
    relative_cache = {}

    def relative_source(filename):
        relative = relative_cache.get(filename)
        if relative is None:
            relative = real = os.path.realpath(filename)
            if fold(real).startswith(folded_root):
                relative = real[len(source_root) :]
            relative_cache[filename] = relative
        return relative

    def count(method, name):
        @wraps(method)
        def wrapped(*args, **kwargs):
            value = method(*args, **kwargs)
            if name == "kernel":
                if isinstance(value, (float, int)):
                    events[f"kernel_result:{args[0].func.__name__}"] += 1
                events["kernel"] += 1
            else:
                events[name] += 1
            if callsites and name != "kernel":
                frame = sys._getframe(1)
                while frame:
                    file = relative_source(frame.f_code.co_filename)
                    if file.startswith(("apps/tifem/src/", "libs/tisolvers/src/")):
                        events[f"site:{name}:{file}:{frame.f_lineno}:{frame.f_code.co_name}"] += 1
                        break
                    frame = frame.f_back
            return value

        return wrapped

    ti.sync()
    runtime = type(impl.get_runtime())
    with ExitStack() as stack:
        for cls, methods in (
            (ScalarField, ("to_numpy", "from_numpy", "__getitem__", "__setitem__")),
            (MatrixField, ("to_numpy", "from_numpy", "__getitem__", "__setitem__")),
            (Field, ("copy_from",)),
            (runtime, ("sync",)),
            (Kernel, ("__call__",)),
        ):
            for name in methods:
                category = "kernel" if cls is Kernel else name
                stack.enter_context(patch.object(cls, name, count(getattr(cls, name), category)))
        yield events
