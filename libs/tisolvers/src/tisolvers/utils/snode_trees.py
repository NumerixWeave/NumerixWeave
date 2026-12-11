"""SNode trees that do not keep a reset program alive, and the per-program tree budget.

:class:`OwnedFields` and :class:`TreeHandle` hold trees without keeping a reset
program alive. :func:`snode_trees_in_use` and :func:`snode_tree_budget` keep a
process from crossing Taichi's tree limit.

Plain ``ti.field(shape=...)`` lands in a root tree that is never freed, and the
LLVM runtime segfaults on its 513th tree. A ``FieldsBuilder`` tree is freed by
``SNodeTree.destroy()``, which also clears every compiled kernel of the program;
Taichi then recompiles on the next launch and keeps the old code. Destroy a tree
only when its storage is replaced, never per numeric refresh. see lesson L20261105-zh4p

Tree limit (Taichi 1.7.4, LLVM backends): every finalized tree takes the lowest
id freed by ``SNodeTree.destroy()`` (last freed first), otherwise the next new
id. The program's tree count (``Program.get_snode_tree_size()``) is the number
of ids ever handed out; it never decreases until ``ti.reset()`` sets it back to
0. The first kernel launch that touches a tree with id 512 or above segfaults,
so a program may hold at most :data:`SNODE_TREE_LIMIT` trees at once. Field
access from Python (``f[i] = v``) on such a tree does not crash, which is why
the failure appears later, at an unrelated ``from_numpy`` or kernel. See #1004.
"""

import contextlib
import warnings
import weakref

import taichi as ti

SNODE_TREE_LIMIT = 512
"""Trees one Taichi 1.7.4 program can hold before a kernel launch segfaults."""


class SNodeTreeLimitError(RuntimeError):
    """A build would take the Taichi program past :data:`SNODE_TREE_LIMIT` SNode trees."""


class SNodeTreeBudgetWarning(RuntimeWarning):
    """The Taichi program is close enough to the tree limit that the next build will not fit."""


class _FreedSlots:
    """Tree ids freed through this module that no new tree has taken yet.

    Taichi does not expose its free-id list. A freed id keeps its old root in
    ``Program.get_snode_root(id)`` until a new tree takes the id, so a recorded
    id is still free while that root's SNode id is unchanged. Trees freed by
    other code (Taichi's own ``SNodeTree.destroy()``) are not seen and count as
    in use, which can only make the budget stricter.
    """

    def __init__(self) -> None:
        self._runtime = None
        self._roots: dict[int, int] = {}

    def _bind(self, runtime) -> None:
        if self._runtime is None or self._runtime() is not runtime:
            self._runtime = weakref.ref(runtime)
            self._roots = {}

    def record(self, runtime, ptr) -> None:
        """Call before destroying ``ptr`` in ``runtime``'s live program."""
        self._bind(runtime)
        tree_id = ptr.id()
        self._roots[tree_id] = runtime.prog.get_snode_root(tree_id).id

    def count(self, runtime) -> int:
        self._bind(runtime)
        prog = runtime.prog
        self._roots = {i: r for i, r in self._roots.items() if prog.get_snode_root(i).id == r}
        return len(self._roots)


_FREED = _FreedSlots()

# Trees taken by the last completed phase of each guarded kind ("build", "run", ...)
# in this process. A tree count depends on the physics and solver options, not on
# the mesh or grid size, so it survives ti.reset() as an estimate for the next build.
_MEASURED: dict[str, dict[str, int]] = {}


def snode_trees_in_use() -> int:
    """Tree ids of the current Taichi program that a new tree cannot take.

    The program's tree count minus ids freed through :class:`OwnedFields` or
    :class:`TreeHandle` and not yet reused; 0 before ``ti.init()``. Reads host
    bookkeeping only (no kernel launch). Pending ``ti.root`` fields that are not
    materialized yet are not counted; they become one tree at the next launch.
    """
    runtime = ti.lang.impl.get_runtime()
    if runtime.prog is None:
        return 0
    return runtime.prog.get_snode_tree_size() - _FREED.count(runtime)


def _remedy() -> str:
    return (
        "Objects built earlier in this process (managers, solvers) still hold their fields: "
        "Taichi frees SNode trees only when the program is reset. Call ti.reset() and then "
        "ti.init(...) between runs (this invalidates every manager and field created before "
        "the reset), or run each case in its own process."
    )


def _expected(kind: str, phases: tuple[str, ...] | None) -> tuple[int, str | None]:
    """Trees the given phases of ``kind`` took last time, and the kind that was measured.

    ``phases=None`` sums every measured phase. A kind not measured in this process
    falls back to the largest measured kind; with no measurement at all it is 0.
    """
    candidates = [kind] if kind in _MEASURED else list(_MEASURED)
    best, source = 0, None
    for name in candidates:
        measured = _MEASURED[name]
        total = sum(n for p, n in measured.items() if phases is None or p in phases)
        if source is None or total > best:
            best, source = total, name
    return best, source


@contextlib.contextmanager
def snode_tree_budget(kind: str, phase: str = "build"):
    """Refuse a build that would take the program past :data:`SNODE_TREE_LIMIT` trees.

    Use as a context manager or decorator around one phase of an object's life
    (``"build"`` for the constructor, ``"run"`` for a run). Before the phase it
    raises :class:`SNodeTreeLimitError` if the trees in use plus the trees this
    phase took the last time it completed in this process would pass the limit;
    for ``"build"`` the bound covers every measured phase of ``kind``, so trees a
    later run allocates lazily are reserved too. A kind not yet measured is
    bounded by the largest measured kind, and with nothing measured only a
    program already past the limit is refused, so a single large model is never
    refused on a guess. After the phase it records the trees taken, raises if a
    build itself passed the limit, and warns with :class:`SNodeTreeBudgetWarning`
    when another build of the same size would not fit.
    """
    phases = None if phase == "build" else (phase,)
    before = snode_trees_in_use()
    needed, source = _expected(kind, phases)
    if before + needed > SNODE_TREE_LIMIT:
        scope = "build and run" if phase == "build" else phase
        raise SNodeTreeLimitError(
            f"{kind}: the Taichi program already uses {before} of its {SNODE_TREE_LIMIT} "
            f"SNode trees, and this {phase} needs about {needed} more (measured on the last "
            f"{source} {scope} in this process). Going past {SNODE_TREE_LIMIT} trees crashes "
            f"the process at the next kernel launch. {_remedy()}"
        )
    yield
    after = snode_trees_in_use()
    _MEASURED.setdefault(kind, {})[phase] = max(after - before, 0)
    if after > SNODE_TREE_LIMIT:
        message = (
            f"{kind}: this {phase} took the Taichi program to {after} SNode trees, past "
            f"Taichi's limit of {SNODE_TREE_LIMIT}; the next kernel launch on the newest "
            f"fields crashes the process. {_remedy()}"
        )
        if phase == "build":
            raise SNodeTreeLimitError(message)
        warnings.warn(message, SNodeTreeBudgetWarning, stacklevel=3)
        return
    pending = _MEASURED[kind].get("run", 0) if phase == "build" else 0
    next_build, _ = _expected(kind, None)
    if after + pending + next_build > SNODE_TREE_LIMIT:
        warnings.warn(
            f"{kind}: the Taichi program now uses {after} of its {SNODE_TREE_LIMIT} SNode "
            f"trees and one {kind} takes about {next_build}; the next one will be refused. "
            f"{_remedy()}",
            SNodeTreeBudgetWarning,
            stacklevel=3,
        )


class OwnedFields:
    """Collects dense 1-D / 0-D fields into one ``FieldsBuilder`` tree, released together.

    Declare with :meth:`scalar`, :meth:`vector`, :meth:`matrix`, then :meth:`finalize`
    before the first ``from_numpy`` or kernel launch.

    Only the C++ tree handle and the owning runtime are kept, never Taichi's
    ``SNodeTree`` / ``FieldsBuilder`` objects: ``SNodeTree`` holds the ``Program``,
    and when an object graph that outlives ``ti.reset()`` drops the last reference,
    the old program is destroyed under the new one and corrupts it (SIGSEGV).
    see lesson L20261105-zh4p
    """

    def __init__(self):
        self._fb = ti.FieldsBuilder()
        self._runtime = None
        self._tree_ptr = None

    def _place(self, f, n):
        if n is None:
            self._fb.place(f)
        elif isinstance(n, tuple):
            self._fb.dense(ti.axes(*range(len(n))), tuple(max(int(m), 1) for m in n)).place(f)
        else:
            self._fb.dense(ti.i, max(int(n), 1)).place(f)
        return f

    def scalar(self, dtype, n=None):
        """Scalar field of ``n`` entries (an int or a shape tuple, each at least 1), or 0-D for ``None``."""
        return self._place(ti.field(dtype), n)

    def vector(self, m: int, dtype, n: int):
        return self._place(ti.Vector.field(m, dtype), n)

    def matrix(self, m: int, k: int, dtype, n: int):
        return self._place(ti.Matrix.field(m, k, dtype), n)

    def finalize(self):
        tree = self._fb.finalize()
        self._runtime = ti.lang.impl.get_runtime()
        self._tree_ptr = tree.ptr
        self._fb = None
        return self

    def release(self) -> None:
        """Destroy the tree if it belongs to the live program (idempotent)."""
        runtime, ptr = self._runtime, self._tree_ptr
        self._runtime = self._tree_ptr = None
        if ptr is None or runtime is not ti.lang.impl.get_runtime() or runtime.prog is None:
            return  # never finalized, or its program was reset (its memory is gone)
        _FREED.record(runtime, ptr)
        ptr.destroy_snode_tree(runtime.prog)
        # Kernels hold SNode pointers into the tree: Taichi's SNodeTree.destroy() does the same.
        runtime.clear_compiled_functions()


class TreeHandle:
    """A finalized ``FieldsBuilder`` tree, held without Taichi's ``SNodeTree`` object.

    Same interface as ``SNodeTree`` (``ptr``, ``id``, ``destroyed``, ``destroy()``) but
    keeps the ``PyTaichi`` runtime instead of the ``Program``. ``ti.reset()`` sets the
    runtime's ``prog`` to ``None``, so a solver that outlives a reset no longer keeps
    the old program alive. see lesson L20261105-zh4p
    """

    __slots__ = ("_runtime", "destroyed", "ptr")

    def __init__(self, tree):
        self.ptr = tree.ptr
        self._runtime = ti.lang.impl.get_runtime()
        self.destroyed = False

    @property
    def id(self) -> int:
        if self.destroyed:
            raise ti.lang.exception.TaichiRuntimeError("SNode tree has been destroyed")
        return self.ptr.id()

    def destroy(self) -> None:
        """Free the tree; a no-op when its program was reset (Taichi does the same)."""
        if self.destroyed:
            raise ti.lang.exception.TaichiRuntimeError("SNode tree has been destroyed")
        runtime = ti.lang.impl.get_runtime()
        if self._runtime is not runtime or runtime.prog is None:
            return
        _FREED.record(runtime, self.ptr)
        self.ptr.destroy_snode_tree(runtime.prog)
        runtime.clear_compiled_functions()
        self.destroyed = True


def finalize_tree(builder) -> TreeHandle:
    """``builder.finalize()``, returning a :class:`TreeHandle` instead of an ``SNodeTree``."""
    return TreeHandle(builder.finalize())


def place_each(builder, axes, dims, fields) -> None:
    """Place every field of ``fields`` on ``builder`` under its own ``dense(axes, dims)`` node.

    One dense node per field is a structure-of-arrays layout: a kernel that streams one
    field reads only that field's bytes. Placing several fields under one dense node
    interleaves them cell by cell instead, so each pass over one field also drags the
    others through the cache. The nodes are siblings in the builder's single tree, so the
    tree count (:data:`SNODE_TREE_LIMIT`) does not grow, and the memory is the same.
    """
    for field in fields:
        builder.dense(axes, dims).place(field)
