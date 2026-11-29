"""Count device-host sync calls (``to_numpy`` / ``from_numpy`` / ``copy_from``) by call site.

Enable with ``TIFEM_SYNC_AUDIT=1`` or :func:`enable_sync_audit`; read results with
:func:`get_sync_report` / :func:`get_hotspots`. Works by monkeypatching Taichi field classes.
"""

import functools
import os
import sys
import threading
import traceback
from collections import defaultdict

SYNC_AUDIT_ENV_VAR = "TIFEM_SYNC_AUDIT"

_sync_tracking_enabled = False
_sync_calls: dict[str, list[tuple[str, int]]] = defaultdict(list)
_original_methods = {}
_lock = threading.Lock()  # Thread safety for concurrent access


_THIS_FILE = os.path.abspath(__file__)


def _get_call_site() -> tuple[str, int]:
    """File and line of the first frame outside this module.

    Compared by absolute path, not by a ``"sync_audit.py" in filename`` substring: that
    also skipped ``test_sync_audit.py`` and reported pytest's own frame as the caller.
    """
    stack = traceback.extract_stack()
    for frame in reversed(stack[:-1]):
        if os.path.abspath(frame.filename) != _THIS_FILE:
            return frame.filename, frame.lineno
    return "<unknown>", 0


def _track_sync_call(method_name: str, obj):
    """Record a sync call with its location."""
    if not _sync_tracking_enabled:
        return

    filename, lineno = _get_call_site()
    call_site = f"{filename}:{lineno}"

    with _lock:
        _sync_calls[method_name].append((call_site, lineno))


def _wrap_to_numpy(original_method):
    """Wrapper for Field.to_numpy() that tracks calls."""

    @functools.wraps(original_method)
    def wrapped(self, *args, **kwargs):
        _track_sync_call("to_numpy", self)
        return original_method(self, *args, **kwargs)

    return wrapped


def _wrap_from_numpy(original_method):
    """Wrapper for Field.from_numpy() that tracks calls."""

    @functools.wraps(original_method)
    def wrapped(self, *args, **kwargs):
        _track_sync_call("from_numpy", self)
        return original_method(self, *args, **kwargs)

    return wrapped


def _wrap_copy_from(original_method):
    """Wrapper for Field.copy_from() that tracks calls."""

    @functools.wraps(original_method)
    def wrapped(self, *args, **kwargs):
        _track_sync_call("copy_from", self)
        return original_method(self, *args, **kwargs)

    return wrapped


def _wrap_ndarray_to_numpy(original_method):
    """Wrapper for ScalarNdarray.to_numpy() that tracks calls."""

    @functools.wraps(original_method)
    def wrapped(self, *args, **kwargs):
        _track_sync_call("ndarray.to_numpy", self)
        return original_method(self, *args, **kwargs)

    return wrapped


def _wrap_ndarray_from_numpy(original_method):
    """Wrapper for ScalarNdarray.from_numpy() that tracks calls."""

    @functools.wraps(original_method)
    def wrapped(self, *args, **kwargs):
        _track_sync_call("ndarray.from_numpy", self)
        return original_method(self, *args, **kwargs)

    return wrapped


def enable_sync_audit():
    """Enable sync auditing by monkeypatching Taichi field and ``ScalarNdarray`` methods (thread-safe)."""
    global _sync_tracking_enabled, _original_methods

    with _lock:
        if _sync_tracking_enabled:
            return

        _sync_tracking_enabled = True

        from taichi.lang.field import ScalarField
        from taichi.lang.matrix import MatrixField

        try:
            from taichi.lang.struct import StructField

            # StructField needs Taichi >= 1.6.0
            field_classes = [
                (ScalarField, "ScalarField"),
                (MatrixField, "MatrixField"),
                (StructField, "StructField"),
            ]
        except ImportError:
            field_classes = [(ScalarField, "ScalarField"), (MatrixField, "MatrixField")]

        for field_class, class_name in field_classes:
            if hasattr(field_class, "to_numpy"):
                key = f"{class_name}.to_numpy"
                if key not in _original_methods:
                    _original_methods[key] = field_class.to_numpy
                    field_class.to_numpy = _wrap_to_numpy(_original_methods[key])

            if hasattr(field_class, "from_numpy"):
                key = f"{class_name}.from_numpy"
                if key not in _original_methods:
                    _original_methods[key] = field_class.from_numpy
                    field_class.from_numpy = _wrap_from_numpy(_original_methods[key])

            if hasattr(field_class, "copy_from"):
                key = f"{class_name}.copy_from"
                if key not in _original_methods:
                    _original_methods[key] = field_class.copy_from
                    field_class.copy_from = _wrap_copy_from(_original_methods[key])

        try:
            from taichi._lib.core import ScalarNdarray

            if hasattr(ScalarNdarray, "to_numpy") and "ndarray.to_numpy" not in _original_methods:
                _original_methods["ndarray.to_numpy"] = ScalarNdarray.to_numpy
                ScalarNdarray.to_numpy = _wrap_ndarray_to_numpy(
                    _original_methods["ndarray.to_numpy"]
                )

            if (
                hasattr(ScalarNdarray, "from_numpy")
                and "ndarray.from_numpy" not in _original_methods
            ):
                _original_methods["ndarray.from_numpy"] = ScalarNdarray.from_numpy
                ScalarNdarray.from_numpy = _wrap_ndarray_from_numpy(
                    _original_methods["ndarray.from_numpy"]
                )
        except ImportError:
            pass


def disable_sync_audit():
    """Disable sync auditing and restore the original Taichi methods (thread-safe)."""
    global _sync_tracking_enabled, _original_methods

    with _lock:
        if not _sync_tracking_enabled:
            return

        _sync_tracking_enabled = False

        from taichi.lang.field import ScalarField
        from taichi.lang.matrix import MatrixField

        try:
            from taichi.lang.struct import StructField

            field_classes = [
                (ScalarField, "ScalarField"),
                (MatrixField, "MatrixField"),
                (StructField, "StructField"),
            ]
        except ImportError:
            field_classes = [(ScalarField, "ScalarField"), (MatrixField, "MatrixField")]

        for field_class, class_name in field_classes:
            for method_name in ["to_numpy", "from_numpy", "copy_from"]:
                key = f"{class_name}.{method_name}"
                if key in _original_methods:
                    setattr(field_class, method_name, _original_methods[key])

        try:
            from taichi._lib.core import ScalarNdarray

            if "ndarray.to_numpy" in _original_methods:
                ScalarNdarray.to_numpy = _original_methods["ndarray.to_numpy"]
            if "ndarray.from_numpy" in _original_methods:
                ScalarNdarray.from_numpy = _original_methods["ndarray.from_numpy"]
        except ImportError:
            pass

        _original_methods.clear()


def reset_sync_counts():
    """Clear all tracked sync calls. Thread-safe."""
    global _sync_calls
    with _lock:
        _sync_calls.clear()


def get_sync_counts() -> dict[str, int]:
    """Count of each type of sync call, keyed by method name."""
    return {method: len(calls) for method, calls in _sync_calls.items()}


def get_sync_report(verbose: bool = False) -> str:
    """Human-readable report of sync calls; ``verbose`` adds call sites."""
    counts = get_sync_counts()
    total = sum(counts.values())

    lines = []
    lines.append("=" * 70)
    lines.append("Taichi Device-Host Synchronization Audit Report")
    lines.append("=" * 70)
    lines.append(f"Total sync calls: {total}")
    lines.append("")

    if not counts:
        lines.append("No synchronization calls detected.")
        lines.append("=" * 70)
        return "\n".join(lines)

    lines.append("Breakdown by method:")
    for method, count in sorted(counts.items(), key=lambda x: -x[1]):
        lines.append(f"  {method:20s}: {count:5d} calls")

    if verbose:
        lines.append("")
        lines.append("Detailed call sites:")
        lines.append("-" * 70)
        for method, calls in sorted(_sync_calls.items()):
            lines.append(f"\n{method}:")
            site_counts = defaultdict(int)
            for site, _ in calls:
                site_counts[site] += 1

            for site, count in sorted(site_counts.items(), key=lambda x: -x[1]):
                lines.append(f"  [{count:4d}x] {site}")

    lines.append("=" * 70)
    return "\n".join(lines)


def get_hotspots(top_n: int = 10) -> list[tuple[str, str, int]]:
    """Top ``top_n`` ``(method, call_site, count)`` tuples, most calls first."""
    site_info = []
    for method, calls in _sync_calls.items():
        site_counts = defaultdict(int)
        for site, _ in calls:
            site_counts[site] += 1

        for site, count in site_counts.items():
            site_info.append((method, site, count))

    site_info.sort(key=lambda x: -x[2])
    return site_info[:top_n]


def _auto_enable():
    """Auto-enable sync audit if environment variable is set."""
    if os.environ.get(SYNC_AUDIT_ENV_VAR, "0") == "1":
        enable_sync_audit()
        print(f"TiFem Sync Audit: ENABLED (via {SYNC_AUDIT_ENV_VAR}=1)", file=sys.stderr)


_auto_enable()
