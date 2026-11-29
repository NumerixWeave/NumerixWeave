"""Kernel timing (:func:`profile_step`), field memory (:func:`trace_memory`) and JIT
recompilation counting (:class:`CompilationCounter`) for a live ``UnifiedSimManager``.

``CompilationCounter`` patches the private ``Kernel._primal_serial`` or, on Taichi 1.7.x,
``Kernel.materialize``; supported Taichi is ``>=1.7,<1.8``. ``profile_step`` never
re-inits Taichi and does not change kernel order.
"""

from __future__ import annotations

import contextlib
import io
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import taichi as ti

SUPPORTED_TAICHI_RANGE: tuple[tuple[int, int], tuple[int, int]] = ((1, 7), (1, 8))


@dataclass(frozen=True)
class KernelTiming:
    """Per-kernel timing parsed from Taichi's profiler output; times in ms."""

    name: str
    total_time: float
    n_calls: int
    min_time: float
    max_time: float
    mean_time: float


@dataclass(frozen=True)
class ProfileReport:
    """Structured summary produced by :func:`profile_step`."""

    per_kernel: dict[str, KernelTiming]
    total_time: float
    total_calls: int
    n_steps: int = 0
    raw_text: str = ""

    def to_markdown(self) -> str:
        """Render the per-kernel timings as a Markdown table, slowest first."""
        lines = [
            f"## Kernel profile ({self.n_steps} step(s))",
            "",
            f"- Total kernel time: **{self.total_time:.3f} ms**",
            f"- Total kernel calls: **{self.total_calls}**",
            f"- Distinct kernels: **{len(self.per_kernel)}**",
            "",
            "| Kernel | Calls | Total (ms) | Mean (ms) | Min (ms) | Max (ms) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        rows = sorted(self.per_kernel.values(), key=lambda k: k.total_time, reverse=True)
        for kt in rows:
            lines.append(
                f"| `{kt.name}` | {kt.n_calls} | {kt.total_time:.3f} | "
                f"{kt.mean_time:.4f} | {kt.min_time:.4f} | {kt.max_time:.4f} |"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class FieldAlloc:
    """One field's allocation record (one row in :class:`MemoryReport`)."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    bytes: int
    module: str
    purpose: str


@dataclass(frozen=True)
class MemoryReport:
    """Structured field-memory inventory produced by :func:`trace_memory`."""

    allocations: list[FieldAlloc]
    total_bytes: int
    per_module: dict[str, int]
    per_purpose: dict[str, int]
    per_dtype: dict[str, int]

    @property
    def total_mib(self) -> float:
        """Total bytes expressed in mebibytes (binary MiB)."""
        return self.total_bytes / (1024.0 * 1024.0)

    def to_markdown(self) -> str:
        """Render a Markdown summary of the per-field allocations."""
        lines = [
            "## Field-memory inventory",
            "",
            f"- Total allocations: **{len(self.allocations)}**",
            f"- Total bytes: **{self.total_bytes:,}** (~{self.total_mib:.3f} MiB)",
            "",
            "### Per-dtype",
            "",
            "| dtype | bytes |",
            "|---|---:|",
        ]
        for k, v in sorted(self.per_dtype.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{k}` | {v:,} |")
        lines += ["", "### Per-module", "", "| module | bytes |", "|---|---:|"]
        for k, v in sorted(self.per_module.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{k}` | {v:,} |")
        lines += ["", "### Per-purpose", "", "| purpose | bytes |", "|---|---:|"]
        for k, v in sorted(self.per_purpose.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{k}` | {v:,} |")
        return "\n".join(lines)


def _dtype_info(dtype: Any) -> tuple[str, int]:
    """Return ``(name, itemsize_bytes)`` for a Taichi field dtype."""
    if dtype == ti.f32:
        return "f32", 4
    if dtype == ti.f64:
        return "f64", 8
    if dtype == ti.f16:
        return "f16", 2
    if dtype == ti.i8:
        return "i8", 1
    if dtype == ti.i16:
        return "i16", 2
    if dtype == ti.i32:
        return "i32", 4
    if dtype == ti.i64:
        return "i64", 8
    if dtype == ti.u8:
        return "u8", 1
    if dtype == ti.u16:
        return "u16", 2
    if dtype == ti.u32:
        return "u32", 4
    if dtype == ti.u64:
        return "u64", 8
    # Raise rather than report 0 bytes for a dtype added later.
    raise ValueError(
        f"_dtype_info: unrecognised Taichi dtype {dtype!r}. "
        "Add it to the lookup table in kernel_profiler.py."
    )


def _field_logical_shape(field_obj: Any) -> tuple[int, ...]:
    """Element-count shape: field shape plus the vector/matrix element dims."""
    snode_shape: tuple[int, ...] = tuple(getattr(field_obj, "shape", ()) or ())

    extra_dims: list[int] = []
    n = getattr(field_obj, "n", None)
    m = getattr(field_obj, "m", None)
    if n is not None and isinstance(n, int) and n > 1:
        extra_dims.append(n)
    if m is not None and isinstance(m, int) and m > 1:
        extra_dims.append(m)

    return snode_shape + tuple(extra_dims)


def _split_qualified_name(qname: str) -> tuple[str, str]:
    """Split ``<module path>.<Class>.<attribute>`` into ``(module, purpose)`` at the last dot."""
    if "." not in qname:
        return qname, qname
    module, _, purpose = qname.rpartition(".")
    return module, purpose


def trace_memory(manager: Any) -> MemoryReport:
    """Inventory ``manager._allocated_fields``: bytes per field, module, purpose and dtype.

    Raises:
        AttributeError: the manager has no ``_allocated_fields``.
        ValueError: a field has an unknown dtype.
    """
    registry: dict[str, Any] = manager._allocated_fields

    allocations: list[FieldAlloc] = []
    per_module: dict[str, int] = {}
    per_purpose: dict[str, int] = {}
    per_dtype: dict[str, int] = {}
    total_bytes = 0

    for qname, field_obj in registry.items():
        dtype_name, itemsize = _dtype_info(field_obj.dtype)
        shape = _field_logical_shape(field_obj)
        n_elems = 1
        for dim in shape:
            n_elems *= int(dim)
        n_bytes = int(itemsize) * int(n_elems)

        module, purpose = _split_qualified_name(qname)
        allocations.append(
            FieldAlloc(
                name=qname,
                dtype=dtype_name,
                shape=tuple(int(d) for d in shape),
                bytes=n_bytes,
                module=module,
                purpose=purpose,
            )
        )
        per_module[module] = per_module.get(module, 0) + n_bytes
        per_purpose[purpose] = per_purpose.get(purpose, 0) + n_bytes
        per_dtype[dtype_name] = per_dtype.get(dtype_name, 0) + n_bytes
        total_bytes += n_bytes

    return MemoryReport(
        allocations=allocations,
        total_bytes=total_bytes,
        per_module=per_module,
        per_purpose=per_purpose,
        per_dtype=per_dtype,
    )


# The count-mode dump has two layouts. Layout A (labelled):
#   [ 23.45%] advance_phi  min 1.234 ms  avg 1.345 ms  max 1.567 ms  count 100  total 0.134 s
_PROFILER_ROW_RE = re.compile(
    r"\[\s*[\d\.]+\s*%\]\s+"
    r"(?P<name>\S+)\s+"
    r"min\s+(?P<min>[\d\.eE+-]+)\s*ms\s+"
    r"avg\s+(?P<avg>[\d\.eE+-]+)\s*ms\s+"
    r"max\s+(?P<max>[\d\.eE+-]+)\s*ms\s+"
    r"count\s+(?P<count>\d+)\s+"
    r"total\s+(?P<total>[\d\.eE+-]+)\s*(?P<total_unit>[mun]?s)"
)

# Layout B (Taichi 1.7.4 CPU/LLVM); header and summary rows do not match:
#   [  7.18%   0.017 s    248x |    0.020     0.068     0.187 ms] kernel_name
_PROFILER_ROW_RE_COUNT = re.compile(
    r"\[\s*[\d\.]+%\s+"
    r"(?P<total>[\d\.eE+-]+)\s*(?P<total_unit>[mun]?s)\s+"
    r"(?P<count>\d+)x\s*\|\s+"
    r"(?P<min>[\d\.eE+-]+)\s+(?P<avg>[\d\.eE+-]+)\s+(?P<max>[\d\.eE+-]+)\s*ms\s*\]\s+"
    r"(?P<name>\S+)"
)


def _normalise_to_ms(value: float, unit: str) -> float:
    """Convert a profiler-printed quantity to milliseconds."""
    unit = unit.strip()
    if unit == "s":
        return value * 1000.0
    if unit == "ms":
        return value
    if unit == "us":
        return value / 1000.0
    if unit == "ns":
        return value / 1.0e6
    return value


def _parse_profiler_text(text: str) -> tuple[dict[str, KernelTiming], float, int]:
    """Parse Taichi's ``count``-mode profiler dump into ``(per_kernel, total_ms, total_calls)``."""
    per_kernel: dict[str, KernelTiming] = {}
    total_time = 0.0
    total_calls = 0
    for line in text.splitlines():
        m = _PROFILER_ROW_RE.search(line)
        if m is None:
            m = _PROFILER_ROW_RE_COUNT.search(line)
        if m is None:
            continue
        name = m.group("name")
        kt_min = float(m.group("min"))
        kt_avg = float(m.group("avg"))
        kt_max = float(m.group("max"))
        kt_count = int(m.group("count"))
        kt_total = _normalise_to_ms(float(m.group("total")), m.group("total_unit"))

        per_kernel[name] = KernelTiming(
            name=name,
            total_time=kt_total,
            n_calls=kt_count,
            min_time=kt_min,
            max_time=kt_max,
            mean_time=kt_avg,
        )
        total_time += kt_total
        total_calls += kt_count
    return per_kernel, total_time, total_calls


def profile_step(manager: Any, n_steps: int = 100) -> ProfileReport:
    """Time ``n_steps`` strategy steps with Taichi's kernel profiler.

    ``ti.init(kernel_profiler=True)`` must run before the manager is built; re-initializing
    here would invalidate its fields.

    Raises:
        RuntimeError: the profiler returned no records.
    """
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0; got {n_steps!r}")

    clear = getattr(ti.profiler, "clear_kernel_profiler_info", None)
    if callable(clear):
        clear()

    ti.sync()
    for i in range(n_steps):
        manager._strategy.step(i)
    ti.sync()

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ti.profiler.print_kernel_profiler_info("count")
    text = buf.getvalue()

    per_kernel, total_time_ms, total_calls = _parse_profiler_text(text)

    if not per_kernel:
        raise RuntimeError(
            "Taichi's kernel profiler returned no records.  Initialise "
            "Taichi with kernel_profiler=True BEFORE constructing the "
            "manager:  ti.init(kernel_profiler=True). "
            "If you did enable the profiler, the textual output format "
            "may have changed in your Taichi version "
            f"(detected {ti.__version__}); update _PROFILER_ROW_RE in "
            "tipf/debug/kernel_profiler.py.  Raw profiler text was:\n"
            f"{text}"
        )

    return ProfileReport(
        per_kernel=per_kernel,
        total_time=total_time_ms,
        total_calls=total_calls,
        n_steps=n_steps,
        raw_text=text,
    )


def _detect_taichi_version() -> tuple[int, int, int]:
    """Return the running Taichi version as a ``(major, minor, patch)`` tuple."""
    raw = getattr(ti, "__version__", None)
    if isinstance(raw, tuple) and len(raw) >= 3:
        return tuple(int(x) for x in raw[:3])  # type: ignore[return-value]
    if isinstance(raw, str):
        parts = raw.split(".")
        return tuple(int(parts[i]) for i in range(3))  # type: ignore[return-value]
    raise RuntimeError(
        "Could not detect Taichi version: ti.__version__ is "
        f"{raw!r}.  This module supports Taichi "
        f">={SUPPORTED_TAICHI_RANGE[0][0]}.{SUPPORTED_TAICHI_RANGE[0][1]}, "
        f"<{SUPPORTED_TAICHI_RANGE[1][0]}.{SUPPORTED_TAICHI_RANGE[1][1]}."
    )


def _find_hook_target() -> tuple[type, str]:
    """Return ``(Kernel, name)`` of the method to wrap: ``_primal_serial``, else ``materialize``.

    ``materialize`` returns early for compiled keys, so counting its cache misses counts
    compilations.

    Raises:
        RuntimeError: neither exists (message contains ``"incompatible Taichi version"``).
    """
    try:
        from taichi.lang import kernel_impl as _ki  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover — Taichi missing entirely
        raise RuntimeError(
            "incompatible Taichi version: could not import "
            "taichi.lang.kernel_impl. CompilationCounter requires Taichi "
            f">={SUPPORTED_TAICHI_RANGE[0][0]}.{SUPPORTED_TAICHI_RANGE[0][1]}, "
            f"<{SUPPORTED_TAICHI_RANGE[1][0]}.{SUPPORTED_TAICHI_RANGE[1][1]}."
        ) from exc

    kernel_cls = getattr(_ki, "Kernel", None)
    if kernel_cls is None:
        raise RuntimeError(
            "incompatible Taichi version: "
            "taichi.lang.kernel_impl has no `Kernel` class. "
            f"Detected Taichi {ti.__version__}; supported range is "
            f">={SUPPORTED_TAICHI_RANGE[0][0]}.{SUPPORTED_TAICHI_RANGE[0][1]}, "
            f"<{SUPPORTED_TAICHI_RANGE[1][0]}.{SUPPORTED_TAICHI_RANGE[1][1]}."
        )

    for candidate in ("_primal_serial", "materialize"):
        if hasattr(kernel_cls, candidate):
            return kernel_cls, candidate

    raise RuntimeError(
        "incompatible Taichi version: neither "
        "`taichi.lang.kernel_impl.Kernel._primal_serial` nor "
        "`taichi.lang.kernel_impl.Kernel.materialize` is present on "
        f"this Taichi build (detected {ti.__version__}).  This module "
        "supports Taichi "
        f">={SUPPORTED_TAICHI_RANGE[0][0]}.{SUPPORTED_TAICHI_RANGE[0][1]}, "
        f"<{SUPPORTED_TAICHI_RANGE[1][0]}.{SUPPORTED_TAICHI_RANGE[1][1]}."
    )


@dataclass
class CompilationCounter:
    """Context manager counting new JIT kernel compilations inside its block.

    ``n_compilations`` counts cache misses; ``compiled_kernels`` lists their qualified names
    in compile order. The patched Taichi method is always restored on exit.
    """

    n_compilations: int = 0
    compiled_kernels: list[str] = field(default_factory=list)
    _target_class: type | None = field(default=None, init=False, repr=False)
    _target_name: str = field(default="", init=False, repr=False)
    _original: Callable[..., Any] | None = field(default=None, init=False, repr=False)

    def __enter__(self) -> CompilationCounter:
        target_class, target_name = _find_hook_target()
        self._target_class = target_class
        self._target_name = target_name
        self._original = getattr(target_class, target_name)

        counter = self
        original = self._original

        if target_name == "materialize":
            # Mirror materialize's early return so cache hits are not counted.
            def _wrapper(kernel_self: Any, key: Any = None, *args: Any, **kwargs: Any) -> Any:
                if key is None:
                    resolved_key = (
                        kernel_self.func,
                        0,
                        kernel_self.autodiff_mode,
                    )
                else:
                    resolved_key = key
                already = resolved_key in kernel_self.compiled_kernels
                result = original(kernel_self, key, *args, **kwargs)
                if not already:
                    counter.n_compilations += 1
                    qname = getattr(kernel_self.func, "__qualname__", None)
                    if qname is None:
                        qname = getattr(kernel_self.func, "__name__", "<unknown>")
                    counter.compiled_kernels.append(qname)
                return result

        else:

            def _wrapper(kernel_self: Any, *args: Any, **kwargs: Any) -> Any:
                result = original(kernel_self, *args, **kwargs)
                counter.n_compilations += 1
                qname = getattr(getattr(kernel_self, "func", None), "__qualname__", None)
                if qname is None:
                    qname = getattr(getattr(kernel_self, "func", None), "__name__", "<unknown>")
                counter.compiled_kernels.append(qname)
                return result

        setattr(target_class, target_name, _wrapper)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if self._target_class is not None and self._original is not None:
                setattr(self._target_class, self._target_name, self._original)
        finally:
            self._target_class = None
            self._target_name = ""
            self._original = None

    def report_markdown(self) -> str:
        """Render a Markdown summary of the JIT compilations seen."""
        lines = [
            "## JIT compilations",
            "",
            f"- Count: **{self.n_compilations}**",
            f"- Distinct kernels: **{len(set(self.compiled_kernels))}**",
            "",
        ]
        if self.compiled_kernels:
            lines += ["| # | Kernel |", "|---:|---|"]
            for i, k in enumerate(self.compiled_kernels, 1):
                lines.append(f"| {i} | `{k}` |")
        return "\n".join(lines)


__all__ = [
    "SUPPORTED_TAICHI_RANGE",
    "CompilationCounter",
    "FieldAlloc",
    "KernelTiming",
    "MemoryReport",
    "ProfileReport",
    "profile_step",
    "trace_memory",
]
