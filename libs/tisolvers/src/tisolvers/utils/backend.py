"""Backend-aware dtype and layout choices for solver reductions.

Entry points: :func:`resolve_reduce_dtype`, :func:`is_cpu_arch`, :func:`local_dtype`, :func:`as_local`,
:func:`coefficient_kernel`. Metal and Vulkan (SPIR-V) have no ``f64``, so reduction
accumulators fall back to the field dtype there; CPU and CUDA accumulate in ``f64``.
"""

import functools
import types

import taichi as ti


def _archs_without_f64() -> frozenset:
    """Arch enums without ``f64``; looked up lazily since a build may lack them."""
    archs: set = set()
    for name in ("metal", "vulkan"):
        arch = getattr(ti, name, None)
        if arch is not None:
            archs.add(arch)
    return frozenset(archs)


def is_cpu_arch() -> bool:
    """True when the active arch is a CPU backend (or Taichi is not initialised).

    Decides reduction layout: CPU uses few cache-line-padded slots to avoid
    false sharing, GPU many unpadded slots.
    """
    try:
        arch = ti.lang.impl.current_cfg().arch
    except Exception:
        return True
    cpu_archs = {
        a for a in (getattr(ti, n, None) for n in ("x64", "arm64", "cpu")) if a is not None
    }
    return arch in cpu_archs


def resolve_reduce_dtype(field_dtype):
    """Accumulator dtype: ``ti.f64``, or ``field_dtype`` on Metal/Vulkan.

    Reads the active arch, so call after ``ti.init``; returns ``ti.f64`` if
    Taichi is not initialised.
    """
    try:
        arch = ti.lang.impl.current_cfg().arch
    except Exception:
        return ti.f64
    if arch in _archs_without_f64():
        return field_dtype
    return ti.f64


def local_dtype(dtype):
    """Type of a kernel local that holds values of ``dtype``.

    A float literal (``acc = 0.0``) and a ``float`` annotation take ``default_fp``, so a
    local started from one rounds every later value to ``default_fp``. This gives
    ``ti.f64`` when ``dtype`` is ``ti.f64`` and ``default_fp`` is narrower, and
    ``default_fp`` otherwise: the only case that changes is f64 data under an f32
    default, so results under ``default_fp=ti.f64`` and all-f32 runs keep their bits.
    Call it from Python after ``ti.init``; inside a kernel use :func:`as_local`.
    """
    default_fp = ti.lang.impl.get_runtime().default_fp
    if dtype == ti.f64 and default_fp != ti.f64:
        return ti.f64
    return default_fp


def _widens(dtype):
    """True when :func:`local_dtype` of ``dtype`` is f64 but ``default_fp`` is not."""
    return dtype == ti.f64 and ti.lang.impl.get_runtime().default_fp != ti.f64


@ti.func
def as_local(value, dtype: ti.template()):
    """``value`` cast to :func:`local_dtype` of ``dtype``, for use inside kernels and funcs.

    Calling the Python helper :func:`local_dtype` in a kernel works, but Taichi warns
    about every call to a non-Taichi function at compilation. Here the choice is a
    compile-time bool (``ti.static`` takes a bool, not a dtype), so nothing is
    called at run time and nothing is printed. ``float`` is ``default_fp``.
    """
    if ti.static(_widens(dtype)):
        return ti.cast(value, ti.f64)
    else:
        return ti.cast(value, float)


def _normal_floor(value, dtype):
    """``value`` raised to the smallest normal number of ``dtype`` (f32 or f64)."""
    smallest_normal = 2.0**-126 if dtype == ti.f32 else 2.0**-1022
    return max(float(value), smallest_normal)


@ti.func
def floor_constant(value: ti.template(), dtype: ti.template()):
    """The positive floor ``value`` as a constant of ``dtype``, for kernels and funcs.

    The constant is made in f64 (``ti.f64``) and then cast, so it is the value rounded once
    to ``dtype``, never first to ``default_fp``. A floor below the smallest normal number of
    ``dtype`` is raised to it: ``1e-300`` stays ``1e-300`` in f64 and is ``2^-126`` in f32,
    where it would otherwise be 0 and guard nothing.
    """
    return ti.cast(ti.f64(ti.static(_normal_floor(value, dtype))), dtype)


def _retyped(fn, annotations):
    """A copy of ``fn`` with other annotations; the code (and so the source) is shared."""
    copy = types.FunctionType(
        fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
    )
    copy.__qualname__ = fn.__qualname__
    copy.__module__ = fn.__module__
    copy.__doc__ = fn.__doc__
    copy.__annotations__ = annotations
    return copy


def _field_dtype(value):
    """``ti.f32`` or ``ti.f64`` for a Taichi field (or an object with such a ``dtype``)."""
    dtype = getattr(value, "dtype", None)
    try:
        return dtype if dtype in (ti.f32, ti.f64) else None
    except TypeError:  # a dtype that cannot be compared with Taichi's
        return None


def coefficient_kernel(fn=None, *, dtype=None):
    """``ti.kernel`` for a kernel whose ``float`` arguments scale or combine field values.

    A ``float`` argument is rounded to ``default_fp`` at the call, so under an f32
    default a step length or coefficient for f64 fields loses its low bits, and one
    outside the f32 range becomes 0 or inf. The decorator compiles the kernel as
    written and once more with every ``float`` argument typed ``ti.f64``; a call takes
    the second only when ``default_fp`` is not f64 and the field dtype is f64. Every
    other combination runs the kernel as written, bit for bit, and Metal and Vulkan
    never compile the f64 form (they have no f64 fields). A method's ``self`` is passed
    as a template argument, which is how Taichi binds a ``data_oriented`` instance.

    The field dtype is ``dtype(self)`` when given, else ``self.dtype`` for a method, else
    that of the first field argument, passed by position or by keyword. Not "any f64
    argument": a reduction's output field is f64 for f32 data too, and must not switch
    an f32 kernel. The choice is made on the first call for each owner (``self``, or the
    first argument of a module-level kernel, which must be its destination field) and
    program, and reused.
    """
    if fn is None:
        return functools.partial(coefficient_kernel, dtype=dtype)
    annotations = dict(fn.__annotations__)
    names = fn.__code__.co_varnames[: fn.__code__.co_argcount]
    method = bool(names) and names[0] == "self"
    if method:
        annotations["self"] = ti.template()
    narrow = ti.kernel(_retyped(fn, annotations))
    wide_annotations = {k: (ti.f64 if v is float else v) for k, v in annotations.items()}
    wide = ti.kernel(_retyped(fn, wide_annotations))

    def field_dtype(args):
        if dtype is not None:
            return dtype(args[0])
        if method and _field_dtype(args[0]) is not None:
            return _field_dtype(args[0])
        # The first field argument: the destination of every module-level kernel here.
        # Output fields of a reduction come later and may be wider than the data.
        return next((d for d in map(_field_dtype, args[1:] if method else args) if d), None)

    def choose(args, kwargs, runtime):
        if runtime.default_fp == ti.f64:
            return narrow
        # Keyword arguments in signature order, so ``k(dst=d, a=a)`` picks as ``k(d, a)``.
        bound = (
            args + tuple(kwargs[n] for n in names[len(args) :] if n in kwargs) if kwargs else args
        )
        return wide if field_dtype(bound) == ti.f64 else narrow

    # The variant is resolved once per owner (``self``, or the destination field of a
    # module-level kernel) and program, and kept on the owner: reading a field's dtype
    # and comparing Taichi types costs microseconds, a launch of a small kernel tens.
    # A new program (``ti.reset`` / ``ti.init``) resolves again.
    slot = f"_coefficient_kernel_{fn.__qualname__}_{id(narrow)}"

    @functools.wraps(fn)
    def call(*args, **kwargs):
        runtime = ti.lang.impl.get_runtime()
        owner = args[0] if args else kwargs.get(names[0]) if names else None
        cache = getattr(owner, "__dict__", None)
        if cache is None:
            kernel = choose(args, kwargs, runtime)
        else:
            entry = cache.get(slot)
            if entry is None or entry[0] is not runtime:
                entry = cache[slot] = (runtime, choose(args, kwargs, runtime))
            kernel = entry[1]
        return kernel(*args, **kwargs)

    call.narrow = narrow
    call.wide = wide
    return call
