"""Static routing for element stiffness. Only tensorial B matches doubled shear columns."""

import taichi as ti

from ticonstit import _nw_engine

STIFFNESS_BLOCK = "elements.stiffness_block"
STIFFNESS_COLUMN = "elements.stiffness_column"
PK1_STIFFNESS_BLOCK = "elements.pk1_stiffness_block"
MIN_CAPABILITIES_VERSION = 44
PK1_MIN_CAPABILITIES_VERSION = 46
COLUMN_MIN_CAPABILITIES_VERSION = 47
PK1_STORAGE = "flat81"
STORAGE = "voigt"

# The f64 PK1 column is unchanged. Its second stage now accumulates into a local block.
# The PK2 column in f64 on CUDA. Median ms on GB10 for the whole total-Lagrangian tangent, native
# against reference: 32,768 HEX8 4.10/4.78, 262,144 TET4 5.34/7.05, 32,768 TET10 15.8/21.7,
# 4,096 HEX20 with 8 points 15.6/26.7.
QUALIFIED = frozenset(
    [
        *((PK1_STIFFNESS_BLOCK, "f64", arch) for arch in ("x64", "arm64", "cuda")),
        (STIFFNESS_COLUMN, "f64", "cuda"),
    ]
)
# The reference loop computes one triangle of a mirrored tangent, the column both. Same sizes,
# small strain, native against reference: HEX8 4.23/3.82, TET4 6.26/6.90, TET10 16.6/13.0,
# HEX20 18.6/13.3.
MIRRORED_QUALIFIED = QUALIFIED - {(STIFFNESS_COLUMN, "f64", "cuda")}


def single_pair(dtype, nverts, *, pk1=False):
    # GB10 CUDA f32 pair/column ns per point for HEX8, HEX20 and TET10:
    # 12/22, 82/142, 19/36. PK1 also wins on TET4 (4.92/6.92).
    # No 6x6 TET4 row. In f64 even HEX20 favours column over pair (280/346),
    # though its reference loop was faster still (250).
    nodes = (4, 8, 10, 20) if pk1 else (8, 10, 20)
    return dtype == ti.f32 and nverts in nodes and _nw_engine.current_arch_name() == "cuda"


def material_operation(dtype, nverts):
    return STIFFNESS_BLOCK if single_pair(dtype, nverts) else STIFFNESS_COLUMN


def _min_version(operation: str) -> int:
    if operation == STIFFNESS_COLUMN:
        return COLUMN_MIN_CAPABILITIES_VERSION
    if operation == PK1_STIFFNESS_BLOCK:
        return PK1_MIN_CAPABILITIES_VERSION
    return MIN_CAPABILITIES_VERSION


def _engine_ready(operation: str) -> bool:
    nw = _nw_engine.engine()
    return nw is not None and _min_version(operation) <= nw.CAPABILITIES_VERSION


def selected_path(operation: str, dtype, *, mirrored: bool = False) -> str:
    """``"native"`` or ``"reference"`` for ``operation`` on ``dtype`` in the kernel being
    compiled; ``RuntimeError`` when the native path is forced on an engine older than
    the operation's minimum capabilities. ``mirrored`` is for a tangent
    whose second triangle is a copy of the first (``MIRRORED_QUALIFIED``)."""
    ready = _engine_ready(operation)
    qualified = MIRRORED_QUALIFIED if mirrored else QUALIFIED
    path = _nw_engine.select_path(
        operation,
        qualified if ready else frozenset(),
        dtype=str(dtype),
        arch=_nw_engine.current_arch_name(),
        differentiated=_nw_engine.compiling_differentiated_kernel(),
    )
    if path == _nw_engine.NATIVE and not ready:
        raise RuntimeError(
            f"native {operation} was requested but needs NW_Engine capabilities version "
            f">= {_min_version(operation)}"
        )
    return path


def use_native(operation: str, dtype, is_eng=0.5, *, mirrored: bool = False) -> bool:
    """Compile-time switch of an assembly site; ``is_eng`` is the element's shear factor."""
    if operation in (STIFFNESS_BLOCK, STIFFNESS_COLUMN) and is_eng != 0.5:
        return False
    return selected_path(operation, dtype, mirrored=mirrored) == _nw_engine.NATIVE


# Workspace of one pass of the split assembly: the gradients and weighted 9x3 columns of every
# point, 38 kB per HEX20 f64 element with 8 points and 130 kB with 27. The pass size follows
# these bytes because the fastest measured pass did. On GB10 with 4,096 elements, PK1 passes of
# 256, 1,024 and 4,096 took 9.3, 4.87 and 6.8 ms with 8 points (best at 39 MB) and 17.7, 25.1
# and 25.8 ms with 27 (best at 33 MB).
SPLIT_WORKSPACE_BYTES = 40_000_000
# Elements per pass set by hand, for tests and measurements; None follows the budget.
SPLIT_BATCH = None
SPLIT = "split"
LOOP = "loop"

_form_override = None


def set_form_override(form):
    """Force the split (``"split"``) or element-loop (``"loop"``) assembly of PK1 and PK2
    tangents on every element and backend; ``None`` restores the rule of ``split_assembly``.
    Returns the previous value. For tests and measurements, read on the host when assembly is
    set up and at each launch. It chooses the loops only: the path override still chooses
    native or reference arithmetic inside them."""
    global _form_override
    if form not in (None, SPLIT, LOOP):
        raise ValueError(f"assembly form override must be None, {SPLIT!r} or {LOOP!r}")
    previous, _form_override = _form_override, form
    return previous


def split_batch(dtype, nverts, ngp) -> int:
    """Elements per pass: the largest power of two whose workspace fits the budget, at least 1.

    HEX20 in f64 gets 1,024 with 8 points and 256 with 27.
    """
    if SPLIT_BATCH is not None:
        return SPLIT_BATCH
    # Per point and node: a gradient (3) and a 9x3 column (27).
    element_bytes = ngp * nverts * 30 * (8 if dtype == ti.f64 else 4)
    fit = max(1, SPLIT_WORKSPACE_BYTES // element_bytes)
    return 1 << (fit.bit_length() - 1)


def split_assembly(operation: str, dtype, nverts, ngp, is_eng=0.5) -> bool:
    """Whether total-Lagrangian tangents are assembled by the split form instead of one
    thread per element. ``operation`` names the point column: ``PK1_STIFFNESS_BLOCK`` for
    dP/dF tangents, ``STIFFNESS_COLUMN`` for PK2 ones (material plus geometric part).

    The split form stores gradients and weighted columns per point, then reduces each 3x3
    block over the points in its own thread. It is chosen only for HEX20 (20 nodes, 8 or 27
    points) in f64 on CUDA with the native column available; other elements and backends were
    not measured. ``ElementFactory`` builds HEX20 with 8 points for every total-Lagrangian
    configuration; 27 points need an element constructed with ``full_stiffness=True``. On GB10
    with 4,096 elements PK1 took 4.87 ms with 8 points, against 13.3 ms for the reference loop
    and 20.0 ms for the native element loop, and 17.7 ms with 27 points, against 39 to 41 ms
    and 61 ms.

    The ``"reference"`` path override selects the element loop with reference
    arithmetic for both tangents, so it stays the form every other one is compared with.

    A PK2 split needs tensorial shear rows (``is_eng`` 0.5) even when it is forced: the
    column holds the stress derivative itself, without a shear factor.
    """
    if operation == STIFFNESS_COLUMN and is_eng != 0.5:
        return False
    if _form_override is not None:
        return _form_override == SPLIT
    return (
        dtype == ti.f64
        and nverts == 20
        and ngp in (8, 27)
        and _nw_engine.current_arch_name() == "cuda"
        and use_native(operation, dtype, is_eng)
    )


@ti.func
def node_grad(dN: ti.template(), a):
    """Row ``a`` of an (nverts, 3) gradient matrix as a 3-vector.

    ``dN`` is a template because a matrix passed by value is copied whole for every node pair.
    """
    return ti.Vector([dN[a, 0], dN[a, 1], dN[a, 2]])
