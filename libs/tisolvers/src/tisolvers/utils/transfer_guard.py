"""Count host/device transfers and explicit waits made from Python scope.

``TransferGuard`` patches Taichi's Python entry points while it is active and counts, per
category and call site:

- ``field_read`` / ``field_write``: ``field[I]`` read or written from Python (a scalar
  device-to-host read waits for the device; ``x[None]`` of a 0-D field is the common case);
- ``to_numpy`` / ``from_numpy``: bulk field or ndarray transfers;
- ``to_torch`` / ``from_torch``: field copies to and from Torch tensors;
- ``copy_from``: field-to-field copies (device to device, but a launch);
- ``kernel_return``: launches of kernels that return a value (the return is read on the
  host, so the call waits for the device);
- ``sync``: ``ti.sync()``; ``torch_sync``: ``torch.cuda.synchronize()`` when Torch is
  imported.

Statements inside kernels (``x[None]`` in a kernel body is device code) and calls Taichi
makes internally (the wait inside ``to_numpy``) are not counted separately.
An optional record callback receives iteration and solve dictionaries. Iteration timings
include Python API wall time. A profiling guard also counts scalar, vector and matrix arguments staged for launch
and reads through compound field references. Guards nest and restore patches on exit.
"""

from __future__ import annotations

import functools
import os
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

from . import _iteration_transfers as iterations

CATEGORIES = (
    "field_read",
    "field_write",
    "to_numpy",
    "from_numpy",
    "to_torch",
    "from_torch",
    "copy_from",
    "kernel_return",
    "sync",
    "torch_sync",
)

_lock = threading.RLock()
_active: list[TransferGuard] = []
_restore: list[tuple[object, str, object]] = []
_profilers: list[TransferGuard] = []
_iteration_restore = []
iteration_started = None
_internal = ContextVar("transfer_internal", default=False)
_return_staging = ContextVar("return_staging", default=None)
_THIS_FILE = os.path.abspath(__file__)


def _inside_taichi(frame) -> bool:
    return f"{os.sep}taichi{os.sep}" in os.path.abspath(frame.f_code.co_filename)


def _call_site() -> str:
    frame = sys._getframe(2)
    while frame is not None:
        filename = os.path.abspath(frame.f_code.co_filename)
        if filename != _THIS_FILE and f"{os.sep}taichi{os.sep}" not in filename:
            return f"{frame.f_code.co_filename}:{frame.f_lineno}"
        frame = frame.f_back
    return "<unknown>"


def _record(category, kind, first_use_key=None):
    with _lock:
        site = _call_site()
        guards = _profilers if category in ("kernel_arg_upload", "component_read") else _active
        for guard in guards:
            name = (
                "field_read" if kind == "component_lookup" and guard.on_record is None else category
            )
            guard.counts[name] += 1
            guard.sites[(name, site)] += 1
            if guard.on_record is None:
                continue
            first = first_use_key is not None and first_use_key not in guard._seen
            if first:
                guard._seen.add(first_use_key)
            run = next((r for r in iterations.current_runs() if r.guard is guard), None)
            if run is None:
                guard.outside_run[name] += 1
            elif kind not in iterations.KINDS:
                guard.unmeasured_in_iteration[name] += 1
                iterations.count_unmeasured(run, name)
            else:
                for metric in iterations.metrics_for(run, kind):
                    metric["count"] += 1
                if first:
                    run.row["first_use_read"] = True


@contextmanager
def _internal_call():
    token = _internal.set(True)
    try:
        yield
    finally:
        _internal.reset(token)


def _drain():
    if not any(r.guard.split for r in iterations.current_runs()):
        return 0.0
    import taichi as ti

    with _internal_call():
        start = time.perf_counter()
        ti.sync()
        return time.perf_counter() - start


def _array_bytes(array):
    if isinstance(array, dict):
        return sum(_array_bytes(member) for member in array.values())
    return array.nbytes


def _return_bytes(dtype):
    from taichi._lib import core
    from taichi.lang.matrix import MatrixType
    from taichi.lang.struct import StructType
    from taichi.lang.util import cook_dtype

    if isinstance(dtype, StructType):
        return sum(_return_bytes(t) for t in dtype.members.values())
    if isinstance(dtype, MatrixType):
        return dtype.n * dtype.m * _return_bytes(dtype.dtype)
    return core.data_type_size(cook_dtype(dtype))


def _watch_getter(accessor, size):
    original = accessor.getter
    if getattr(original, "_transfer_guard", False):
        return

    def read(*indices):
        if _internal.get():
            return original(*indices)
        _record("component_read", "component_read", accessor)
        if not iterations.measuring():
            return original(*indices)
        backlog = _drain()
        start = time.perf_counter()
        value = original(*indices)
        iterations.add("component_read", time.perf_counter() - start, size, backlog)
        return value

    read._transfer_guard = True
    accessor.getter = read
    _iteration_restore.append((accessor, "getter", original))


def _watch_members(field):
    from taichi._lib import core
    from taichi.lang.struct import StructField

    if isinstance(field, StructField):
        for member in field.field_dict.values():
            _watch_members(member)
    else:
        for accessor, member in zip(field.host_accessors, field._get_field_members(), strict=True):
            _watch_getter(accessor, core.data_type_size(member.ptr.snode().data_type()))


def _measured(original, kind, args, kwargs):
    from taichi._lib import core

    backlog = _drain()
    size = 0
    if kind == "kernel_return":
        # Argument staging is also measured and must not contribute twice.
        staging = [0.0]
        token = _return_staging.set(staging)
        try:
            start = time.perf_counter()
            result = original(*args, **kwargs)
            elapsed = time.perf_counter() - start - staging[0]
        finally:
            _return_staging.reset(token)
        size = sum(_return_bytes(t) for t in args[0].return_type)
    else:
        with _internal_call():
            start = time.perf_counter()
            result = original(*args, **kwargs)
            elapsed = time.perf_counter() - start
        if kind in ("scalar_read", "indexed_read"):
            size = core.data_type_size(args[0].dtype)
        elif kind == "to_numpy":
            size = _array_bytes(result)
        elif kind == "from_numpy":
            size = _array_bytes(args[1] if len(args) > 1 else next(iter(kwargs.values())))
    iterations.add(kind, elapsed, size, backlog)
    return result


def _wrap(owner, name: str, category: str, when=None, caller_depth: int = 1) -> None:
    original = owner.__dict__.get(name)
    if original is None:
        return

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        # Calls Taichi makes internally (a sync inside to_numpy) belong to the outer call.
        if (
            not _internal.get()
            and not _inside_taichi(sys._getframe(caller_depth))
            and (when is None or when(*args, **kwargs))
        ):
            kind = category
            first_use_key = None
            if category == "field_read":
                first_use_key = args[0]
                index = args[1] if len(args) > 1 else next(iter(kwargs.values()))
                kind = "scalar_read" if index is None else "indexed_read"
            elif category in ("to_numpy", "from_numpy", "kernel_return"):
                first_use_key = (category, args[0])
            _record(category, kind, first_use_key)
            if _profilers and kind in iterations.KINDS:
                if kind == "component_lookup":
                    from taichi.lang.field import Field

                    with _internal_call():
                        result = original(*args, **kwargs)
                    if isinstance(args[0], Field):
                        _watch_members(args[0])
                    return result
                if iterations.measuring():
                    return _measured(original, kind, args, kwargs)
                if kind != "kernel_return":
                    with _internal_call():
                        result = original(*args, **kwargs)
                    return result
        return original(*args, **kwargs)

    setattr(owner, name, wrapper)
    _restore.append((owner, name, original))


def _install() -> None:
    import taichi as ti
    from taichi.lang import kernel_impl, runtime_ops
    from taichi.lang.field import Field, ScalarField
    from taichi.lang.matrix import MatrixField

    classes = [Field, ScalarField]
    compound_classes = [MatrixField]
    try:
        from taichi.lang.struct import StructField

        compound_classes.append(StructField)
    except ImportError:
        pass
    try:
        from taichi.lang._ndarray import Ndarray, ScalarNdarray
        from taichi.lang.matrix import MatrixNdarray, VectorNdarray

        classes += [Ndarray, ScalarNdarray]
        compound_classes += [MatrixNdarray, VectorNdarray]
    except ImportError:
        pass
    for cls in classes + compound_classes:
        _wrap(cls, "__getitem__", "component_lookup" if cls in compound_classes else "field_read")
        _wrap(cls, "__setitem__", "field_write")
        _wrap(cls, "to_numpy", "to_numpy")
        _wrap(cls, "from_numpy", "from_numpy")
        _wrap(cls, "to_torch", "to_torch")
        _wrap(cls, "from_torch", "from_torch")
        _wrap(cls, "copy_from", "copy_from")
    # A kernel is called through Taichi's decorator wrapper, so its caller is two frames up.
    _wrap(
        kernel_impl.Kernel,
        "__call__",
        "kernel_return",
        when=lambda self, *a, **k: bool(self.return_type),
        caller_depth=2,
    )
    _wrap(runtime_ops, "sync", "sync")
    if ti.__dict__.get("sync") is not None:
        _wrap(ti, "sync", "sync")
    torch = sys.modules.get("torch")
    if torch is not None and getattr(torch, "cuda", None) is not None:
        _wrap(torch.cuda, "synchronize", "torch_sync")


def _uninstall(patches) -> None:
    while patches:
        owner, name, original = patches.pop()
        setattr(owner, name, original)


def _install_iterations():
    from taichi._lib import core
    from taichi.lang._ndarray import Ndarray
    from taichi.lang.kernel_impl import Kernel
    from taichi.lang.matrix import MatrixType
    from taichi.lang.util import cook_dtype
    from taichi.types import primitive_types, template

    scalar_types = {*primitive_types.real_type_ids, *primitive_types.integer_type_ids}
    arg_sizes = ContextVar("kernel_arg_sizes", default=())
    launch = Kernel.launch_kernel

    @functools.wraps(launch)
    def launch_with_sizes(kernel, *args, **kwargs):
        if _internal.get():
            return launch(kernel, *args, **kwargs)
        # Template arguments specialize the kernel and occupy no launch slot.
        sizes = tuple(
            core.data_type_size(cook_dtype(dtype)) if id(dtype) in scalar_types else 0
            for arg in kernel.arguments
            if not isinstance(dtype := arg.annotation, template)
        )
        token = arg_sizes.set(sizes)
        try:
            return launch(kernel, *args, **kwargs)
        finally:
            arg_sizes.reset(token)

    def patch(owner, name, wrapper):
        original = getattr(owner, name)
        setattr(owner, name, wrapper)
        _iteration_restore.append((owner, name, original))

    def stage(setter, size, *args):
        staging = _return_staging.get()
        if staging is not None:
            staging_start = time.perf_counter()
        _record("kernel_arg_upload", "kernel_arg_upload")
        if not iterations.measuring():
            return setter(*args)
        start = time.perf_counter()
        result = setter(*args)
        iterations.add("kernel_arg_upload", time.perf_counter() - start, size, 0.0)
        if staging is not None:
            staging[0] += time.perf_counter() - staging_start
        return result

    def instrument_argument(name):
        setter = getattr(core.KernelLaunchContext, name)

        def wrapped(ctx, indices, value):
            sizes = arg_sizes.get()
            if len(indices) != 1 or indices[0] >= len(sizes) or not sizes[indices[0]]:
                return setter(ctx, indices, value)
            return stage(setter, sizes[indices[0]], ctx, indices, value)

        patch(core.KernelLaunchContext, name, wrapped)

    matrix_setter = MatrixType.set_kernel_struct_args

    def stage_matrix(dtype, value, ctx, ret_index=()):
        if _internal.get() or len(ret_index) != 1:
            return matrix_setter(dtype, value, ctx, ret_index)
        return stage(matrix_setter, _return_bytes(dtype), dtype, value, ctx, ret_index)

    initialize = Ndarray._initialize_host_accessor

    def initialize_accessor(array):
        initialize(array)
        if array.element_shape and not _internal.get():
            _watch_getter(array.host_accessor, core.data_type_size(array.dtype))

    iterations.install(patch, _profilers)
    patch(Ndarray, "_initialize_host_accessor", initialize_accessor)
    patch(Kernel, "launch_kernel", launch_with_sizes)
    patch(MatrixType, "set_kernel_struct_args", stage_matrix)
    for name in ("set_arg_float", "set_arg_int", "set_arg_uint"):
        instrument_argument(name)


class TransferGuard:
    """Context manager that counts transfers and waits (see the module docstring)."""

    def __init__(self, on_record=None, *, split=False) -> None:
        self.on_record = on_record
        self.split = split
        self.unmeasured_in_iteration = Counter()
        self.outside_run = Counter()
        self._seen = set()
        self._sequences = {}
        self.counts: Counter = Counter()
        self.sites: Counter = Counter()

    def __enter__(self) -> TransferGuard:
        global iteration_started
        with _lock:
            try:
                if not _active:
                    _install()
                if self.on_record is not None and not _profilers:
                    _install_iterations()
            except BaseException:
                if not _profilers:
                    _uninstall(_iteration_restore)
                if not _active:
                    _uninstall(_restore)
                raise
            if self.on_record is not None:
                _profilers.append(self)
                iteration_started = iterations.start_iteration
            _active.append(self)
        return self

    def __exit__(self, *exc) -> None:
        global iteration_started
        with _lock:
            if self.on_record is not None:
                _profilers.remove(self)
                if not _profilers:
                    iteration_started = None
                    _uninstall(_iteration_restore)
            _active.remove(self)
            if not _active:
                _uninstall(_restore)
        sequences, self._sequences = self._sequences, {}
        self._seen.clear()
        for run in sequences.values():
            run.finish()

    def total(self, *categories: str) -> int:
        names = categories or (CATEGORIES if self.on_record is None else self.counts)
        return sum(self.counts[name] for name in names)

    def report(self) -> str:
        lines = [
            f"{category}: {self.counts[category]}"
            for category in (CATEGORIES if self.on_record is None else self.counts)
            if self.counts[category]
        ]
        for (category, site), n in sorted(self.sites.items()):
            lines.append(f"  {category} {site} x{n}")
        return "\n".join(lines) or "no transfers"

    def assert_at_most(self, **limits: int) -> None:
        """Check legacy counts (default limit zero) and explicitly named diagnostic counts."""
        checked = list(CATEGORIES)
        if self.on_record is not None:
            checked.extend(
                k
                for k in ("kernel_arg_upload", "component_lookup", "component_read")
                if k in limits
            )
        for category in checked:
            limit = limits.get(category, 0)
            if self.counts[category] > limit:
                raise AssertionError(
                    f"{category}: {self.counts[category]} > {limit}\n{self.report()}"
                )


__all__ = ["CATEGORIES", "TransferGuard"]
