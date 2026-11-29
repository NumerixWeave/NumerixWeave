"""Test-only patch: let ``ti.reset()`` destroy the old Taichi program (Taichi 1.7.4).

What goes wrong in Taichi 1.7.4
    ``ti.reset()`` only calls ``Program.finalize()``; the C++ ``Program`` is destroyed
    when its last Python reference goes. Every ``SNodeTree`` returned by
    ``FieldsBuilder.finalize()`` stores that ``Program`` in ``.prog``. Objects that hold
    a tree usually sit in reference cycles, so the cyclic garbage collector drops the
    last reference later, while a newer program runs, and the old program's destructor
    then frees memory the live program uses: segfaults, wrong field values, failed
    bit-identity checks or hangs.

    ``ScalarNdarray.__del__`` has the mirror problem: it calls ``delete_ndarray`` on
    the *current* program with a pointer that belongs to the program that created it.

What this patch changes
    * ``SNodeTree`` stores the ``PyTaichi`` runtime instead of the ``Program``; its
      ``prog`` becomes a read-only property that returns the runtime's program, which
      is ``None`` once that runtime is reset. Nothing outside the runtime then holds
      the ``Program``, so it is destroyed inside ``ti.reset()``.
    * ``SNodeTree.destroy()`` does nothing when the tree's runtime is not the current
      one (its memory went with its program), as Taichi already intends.
    * ``ScalarNdarray`` remembers its runtime, and ``__del__`` skips the delete when
      that runtime is no longer the current one.

It applies only when ``taichi.__version__`` is 1.7.4 (it warns and does nothing on any
other version), checks the private Taichi code it replaces and raises if that code
does not look as expected, and is idempotent. Set ``NW_TAICHI_RESET_PATCH=0`` to
disable it, for example to compare runs with and without it.

The repository-root ``conftest.py`` loads this module for every test run. It must not
be imported from library or application code.
"""

from __future__ import annotations

import os
import warnings

ENV_VAR = "NW_TAICHI_RESET_PATCH"
SUPPORTED_VERSION = (1, 7, 4)
_MARK = "_nw_reset_patch_applied"

#: Set by :func:`apply`: "applied", "disabled", "unsupported-version" or "no-taichi".
status = "not-run"


def _version_tuple(version) -> tuple[int, ...]:
    if isinstance(version, str):
        return tuple(int(p) for p in version.split(".")[:3])
    return tuple(int(p) for p in version)[:3]


def _require(condition: bool, what: str) -> None:
    if not condition:
        raise RuntimeError(
            f"{__name__}: Taichi internals differ from 1.7.4 ({what}); "
            f"update the patch or set {ENV_VAR}=0"
        )


def _check_internals(snode_tree_cls, scalar_ndarray_cls, impl) -> None:
    """Fail loudly if the private code being replaced is not the code this patch expects."""
    init_names = snode_tree_cls.__init__.__code__.co_names
    _require(
        {"get_runtime", "prog", "ptr", "destroyed"} <= set(init_names),
        "SNodeTree.__init__ no longer stores prog/ptr/destroyed",
    )
    destroy_names = snode_tree_cls.destroy.__code__.co_names
    _require(
        {"destroy_snode_tree", "clear_compiled_functions"} <= set(destroy_names),
        "SNodeTree.destroy no longer calls destroy_snode_tree/clear_compiled_functions",
    )
    _require(
        "__del__" in vars(scalar_ndarray_cls)
        and "delete_ndarray" in scalar_ndarray_cls.__del__.__code__.co_names,
        "ScalarNdarray.__del__ no longer calls delete_ndarray",
    )
    _require(callable(getattr(impl, "get_runtime", None)), "impl.get_runtime is missing")
    _require(
        callable(getattr(impl.PyTaichi, "clear_compiled_functions", None)),
        "PyTaichi.clear_compiled_functions is missing",
    )


def apply() -> str:
    """Patch Taichi in place; returns and records :data:`status`."""
    global status
    if os.environ.get(ENV_VAR, "1") == "0":
        status = "disabled"
        return status
    try:
        import taichi
    except ImportError:
        status = "no-taichi"
        return status
    if _version_tuple(taichi.__version__) != SUPPORTED_VERSION:
        warnings.warn(
            f"{__name__}: written for Taichi 1.7.4, found {taichi.__version__}; not applied",
            RuntimeWarning,
            stacklevel=2,
        )
        status = "unsupported-version"
        return status

    from taichi._snode import snode_tree as snode_tree_mod
    from taichi.lang import _ndarray, impl
    from taichi.lang.exception import TaichiRuntimeError

    tree_cls = snode_tree_mod.SNodeTree
    nd_cls = _ndarray.ScalarNdarray
    if getattr(tree_cls, _MARK, False):
        status = "applied"
        return status
    _check_internals(tree_cls, nd_cls, impl)

    def tree_init(self, ptr):
        self._runtime = impl.get_runtime()
        self.ptr = ptr
        self.destroyed = False

    def tree_prog(self):
        runtime = self.__dict__.get("_runtime")
        if runtime is None:  # built before the patch: keeps Taichi's own attribute
            return self.__dict__.get("prog")
        return runtime.prog

    def tree_destroy(self):
        if self.destroyed:
            raise TaichiRuntimeError("SNode tree has been destroyed")
        runtime = impl.get_runtime()
        if self.__dict__.get("_runtime", runtime) is not runtime or runtime.prog is None:
            return  # the tree's program was reset; its memory is already gone
        self.ptr.destroy_snode_tree(runtime.prog)
        # Kernels hold SNode pointers into the tree, so every kernel is recompiled.
        runtime.clear_compiled_functions()
        self.destroyed = True

    original_nd_init = nd_cls.__init__

    def nd_init(self, *args, **kwargs):
        self._nw_runtime = impl.get_runtime()
        original_nd_init(self, *args, **kwargs)

    def nd_del(self):
        if impl is None:  # interpreter shutdown
            return
        runtime = impl.get_runtime()
        if runtime is None or runtime.prog is None or "arr" not in self.__dict__:
            return
        if self.__dict__.get("_nw_runtime", runtime) is not runtime:
            return  # created by a program that has been reset
        runtime.prog.delete_ndarray(self.arr)

    tree_cls.__init__ = tree_init
    tree_cls.prog = property(tree_prog)
    tree_cls.destroy = tree_destroy
    nd_cls.__init__ = nd_init
    nd_cls.__del__ = nd_del
    setattr(tree_cls, _MARK, True)
    status = "applied"
    return status


def pytest_report_header(config):
    return f"nw_taichi_reset_patch: {status} (set {ENV_VAR}=0 to disable)"
