"""Destroy the Taichi SNode trees a test scope creates, at scope exit.

Taichi caps a session at 512 live SNode trees and segfaults on the next one;
it never frees trees by itself. Wrap a module- or function-scoped fixture in
:func:`reclaim_snode_trees` to return the trees that scope finalized.
see lesson L078
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from taichi._snode.fields_builder import FieldsBuilder as _TiFieldsBuilder

#: Parameters of the private Taichi 1.7.4 seam the shim wraps. On drift the
#: shim degrades to no-reclaim with a RuntimeWarning instead of crashing.
_FINALIZE_EXPECTED_PARAMS = ("self", "raise_warning", "compile_only")


def _flush_pending_root_fields() -> None:
    """Materialize lazily placed ``ti.root`` fields before the capture window.

    A prior module's pending root fields would otherwise finalize inside this
    window and be destroyed with it.
    """
    from taichi.lang import impl as _ti_impl

    runtime = _ti_impl.get_runtime()
    if runtime.prog is not None:
        runtime.materialize()


@contextmanager
def reclaim_snode_trees(before_destroy: Callable[[], None] | None = None) -> Iterator[None]:
    """Capture every SNode tree finalized in the block and destroy it on exit.

    ``before_destroy`` runs first (e.g. to clear caches holding fields that
    live in the captured trees).
    """
    actual = tuple(inspect.signature(_TiFieldsBuilder._finalize).parameters)
    if actual != _FINALIZE_EXPECTED_PARAMS:
        warnings.warn(
            "SNode-tree reclamation: taichi FieldsBuilder._finalize signature drifted "
            f"(expected {_FINALIZE_EXPECTED_PARAMS!r}, got {actual!r}); trees are not "
            "reclaimed (see lesson L078).",
            RuntimeWarning,
            stacklevel=3,
        )
        try:
            yield
        finally:
            if before_destroy is not None:
                before_destroy()
        return

    _flush_pending_root_fields()
    captured: list[Any] = []
    original = _TiFieldsBuilder._finalize

    def _capturing(self, raise_warning, compile_only=False):
        tree = original(self, raise_warning, compile_only)
        captured.append(tree)
        return tree

    _TiFieldsBuilder._finalize = _capturing
    try:
        yield
    finally:
        _TiFieldsBuilder._finalize = original
        if before_destroy is not None:
            before_destroy()
        for tree in captured:
            try:
                if not tree.destroyed:
                    tree.destroy()
            except Exception as exc:  # teardown stays non-fatal, never silent
                warnings.warn(
                    f"SNode-tree reclamation: destroy failed for {tree!r}: {exc!r} "
                    "(see lesson L078).",
                    RuntimeWarning,
                    stacklevel=3,
                )
