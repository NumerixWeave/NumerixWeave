"""Path choice for element loops built on ``ti.nw.elements``.

A caller with an element loop (gather the nodes of an element, map each quadrature point,
accumulate the nodal forces, scatter once) can compile it from the engine's element
operations or from its own reference code. :func:`elements_selected_path` makes that
choice once, before the kernel is traced, by the rule of ``_nw_engine.select_path``: the
engine path when every operation the loop calls is provided for the dtype and backend and
its (operation, dtype, backend) triple is qualified, or when ``set_path_override("native")``
forces it; the reference otherwise.

``QUALIFIED`` holds every force-loop operation for f32 and f64 on CUDA and on the CPU
backends (``x64``, ``arm64``): the native path is the default wherever the engine provides
the entries, with parity against the reference checked by the caller's tests; timings are
compared afterwards. ``set_path_override("reference")`` selects the reference.

An engine older than ``MIN_CAPABILITIES_VERSION`` (engine 0.1.0 among them) or one whose
``supports`` lacks an entry takes the reference without a message. Forcing the native path
on such an engine raises ``RuntimeError``, as for the other adapters.

The choice is made in host scope, before any kernel is traced, so it cannot see whether
the kernel will be differentiated: no autodiff test is made, and a native choice holds for
a differentiated kernel too. A caller that differentiates the loop forces the reference
with ``set_path_override("reference")``.

The helper only chooses. The loop bodies, and the comparison between them (to rounding,
never bitwise), belong to the caller.
"""

import taichi as ti

from .. import _nw_engine

GATHER = "elements.element_gather"
ISOPARAMETRIC_MAP = "elements.isoparametric_map"
GATHER_GRAD = "elements.element_gather_grad"
FORCE_ACCUMULATE = "elements.element_force_accumulate"
FORCE_SCATTER = "elements.element_force_scatter"

# Every entry of a gather / map / gradient / accumulate / scatter loop; each is gated
# because the engine lists each one under its own capability key.
FORCE_LOOP_OPERATIONS = (
    GATHER,
    ISOPARAMETRIC_MAP,
    GATHER_GRAD,
    FORCE_ACCUMULATE,
    FORCE_SCATTER,
)

# (operation, dtype, backend) triples that take the native path by default: every operation
# of the force loop, both float types, CUDA and the CPU backends.
QUALIFIED = frozenset(
    (operation, dtype, arch)
    for operation in FORCE_LOOP_OPERATIONS
    for dtype in ("f32", "f64")
    for arch in ("cuda", "x64", "arm64")
)

# ti.nw.elements, element_gather_grad and element_force_accumulate included, exists from this
# engine capabilities version on; above it the engine's supports() entries decide per
# (operation, dtype, backend).
MIN_CAPABILITIES_VERSION = 24


def _engine_ready() -> bool:
    nw = _nw_engine.engine()
    return nw is not None and nw.CAPABILITIES_VERSION >= MIN_CAPABILITIES_VERSION


def elements_selected_path(dtype=ti.f64, operations=FORCE_LOOP_OPERATIONS) -> str:
    """``"native"`` when every operation of ``operations`` takes the native path for
    ``dtype`` on the current backend, else ``"reference"``.

    Call it before the kernel that uses the operations is compiled, and keep the answer
    for that kernel: a compiled kernel keeps the path it was built with. An empty
    ``operations`` is ``"reference"``.
    """
    operations = tuple(operations)
    if not operations:
        return _nw_engine.REFERENCE
    # The reference is forced, or nothing is qualified and nothing forced: the reference,
    # without the engine probe, dtype name or backend lookup that select_path would make to
    # reach the same answer.
    override = _nw_engine.path_override()
    if override == _nw_engine.REFERENCE or (override is None and not QUALIFIED):
        return _nw_engine.REFERENCE
    # An engine without ti.nw.elements decides for every operation at once.
    if not _engine_ready():
        if override == _nw_engine.NATIVE:
            raise RuntimeError(
                f"native element operations were requested but need NW_Engine capabilities "
                f"version >= {MIN_CAPABILITIES_VERSION}"
            )
        return _nw_engine.REFERENCE
    query = {"dtype": str(dtype), "arch": _nw_engine.current_arch_name()}
    native = all(
        _nw_engine.select_path(op, QUALIFIED, **query) == _nw_engine.NATIVE for op in operations
    )
    return _nw_engine.NATIVE if native else _nw_engine.REFERENCE


def use_native_elements(dtype=ti.f64, operations=FORCE_LOOP_OPERATIONS) -> bool:
    """``elements_selected_path(dtype, operations) == "native"``."""
    return elements_selected_path(dtype, operations) == _nw_engine.NATIVE


__all__ = [
    "FORCE_ACCUMULATE",
    "FORCE_LOOP_OPERATIONS",
    "FORCE_SCATTER",
    "GATHER",
    "GATHER_GRAD",
    "ISOPARAMETRIC_MAP",
    "MIN_CAPABILITIES_VERSION",
    "QUALIFIED",
    "elements_selected_path",
    "use_native_elements",
]
