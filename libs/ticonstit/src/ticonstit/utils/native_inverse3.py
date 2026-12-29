"""3x3 inverse and determinant with an NW_Engine native path and a Taichi reference path.

The path is chosen when the kernel is compiled: :func:`use_native` (``_nw_engine.select_path``)
is true for a qualified (dtype, backend) on an engine with ``ti.nw.tensors.inverse3_det``
(capabilities 43). On NW_Engine the native path is the default in f32 and f64 on x64, arm64
and CUDA (``QUALIFIED``); upstream Taichi, an older engine, a differentiated kernel and the
reference override take the reference.

Call sites branch themselves (``if ti.static(use_native(A)): ... native_inverse3_det(A)
... else: <A.inverse() and A.determinant() as the site wrote them>``), so their reference
branch is their own code and not a helper's. :func:`inverse3_det` and :func:`inverse3`
dispatch in one call; on CPU their reference path matches the site expressions bitwise,
on CUDA it can differ by one rounding in the inverse (``test_native_inverse3.py``).

Failure (status 2: a non-finite entry, determinant or reciprocal; status 19: zero
determinant). From capabilities 45 the engine is called with ``on_failure="nan"`` and
every entry of the inverse is NaN; the determinant is the engine's (zero, non-finite, or with an overflowing reciprocal).
At capabilities 43 and 44 the engine returns a zero inverse, and the inverse and the
determinant are then recomputed with the reference expressions (inf/NaN, as before
routing). The engine's zero inverse never reaches a caller. A caller that wants the
failure itself reads ``status``. On valid input the two paths agree to rounding, not bitwise;
the two failure modes give bitwise identical results on success.

``status`` on the reference path is derived from the reference determinant: 2 when it is
not finite, 19 when it is zero, 0 otherwise. It does not detect a finite determinant whose
reciprocal overflows, which the engine reports as 2.

f32 range: the engine reports 2 when the determinant of a well-conditioned matrix
overflows and 19 when it underflows, for entries above about 7e12 or below about 2e-13 in
f32. At capabilities 45 the inverse is then NaN. At 43 and 44 it is recomputed with
``A.inverse()``, which gives inf/NaN on underflow and, on overflow, a zero inverse
(``1 / inf``) as before routing.
"""

import taichi as ti

from .. import _nw_engine

OPERATION = "tensors.inverse3_det"

# The operation exists from this engine capabilities version on.
MIN_CAPABILITIES_VERSION = 43

# ``on_failure="nan"`` exists from this version on; older engines take the recompute branch.
NAN_ON_FAILURE_CAPABILITIES_VERSION = 45

STATUS_OK = 0
STATUS_NONFINITE = 2
STATUS_SINGULAR = 19

# (operation, dtype, backend) triples that take the native path by default: f32 and f64 on
# x64, arm64 and CUDA.
QUALIFIED = frozenset(
    (OPERATION, dtype, arch) for dtype in ("f32", "f64") for arch in ("x64", "arm64", "cuda")
)


def _engine_ready() -> bool:
    nw = _nw_engine.engine()
    return nw is not None and nw.CAPABILITIES_VERSION >= MIN_CAPABILITIES_VERSION


def selected_path(dtype) -> str:
    """``"native"`` or ``"reference"`` for ``dtype`` in the kernel being compiled.

    An engine older than ``MIN_CAPABILITIES_VERSION`` takes the reference, and raises
    ``RuntimeError`` when the native path is forced.
    """
    ready = _engine_ready()
    path = _nw_engine.select_path(
        OPERATION,
        QUALIFIED if ready else frozenset(),
        dtype=str(dtype),
        arch=_nw_engine.current_arch_name(),
        differentiated=_nw_engine.compiling_differentiated_kernel(),
    )
    if path == _nw_engine.NATIVE and not ready:
        raise RuntimeError(
            f"native {OPERATION} was requested but needs NW_Engine capabilities version "
            f">= {MIN_CAPABILITIES_VERSION}"
        )
    return path


def use_native(A) -> bool:
    """Compile-time switch of a call site: the native path for the 3x3 matrix ``A``."""
    return selected_path(A.element_type()) == _nw_engine.NATIVE


def nan_on_failure() -> bool:
    """Whether the engine takes ``on_failure="nan"`` (capabilities 45 or later)."""
    nw = _nw_engine.engine()
    return nw is not None and nw.CAPABILITIES_VERSION >= NAN_ON_FAILURE_CAPABILITIES_VERSION


@ti.func
def _reference_status(det):
    status = STATUS_OK
    if ti.math.isnan(det) or ti.math.isinf(det):
        status = STATUS_NONFINITE
    elif det == 0:
        status = STATUS_SINGULAR
    return status


@ti.func
def native_inverse3_det(A):
    """``(inverse, det, status)`` from the engine; call under ``ti.static(use_native(A))``.

    On failure the inverse is NaN (capabilities >= 45) or the reference values (43, 44).
    """
    if ti.static(nan_on_failure()):
        nan_inverse, nan_det, nan_status = ti.nw.tensors.inverse3_det(A, on_failure="nan")
        return nan_inverse, nan_det, nan_status
    inverse, det, status = ti.nw.tensors.inverse3_det(A)
    if status != STATUS_OK:
        inverse = A.inverse()
        det = A.determinant()
    return inverse, det, status


@ti.func
def native_inverse3(A):
    """Inverse from the engine; call under ``ti.static(use_native(A))``. Failure as in
    :func:`native_inverse3_det`."""
    if ti.static(nan_on_failure()):
        nan_inverse, _nan_det, _nan_status = ti.nw.tensors.inverse3_det(A, on_failure="nan")
        return nan_inverse
    inverse, _det, status = ti.nw.tensors.inverse3_det(A)
    if status != STATUS_OK:
        inverse = A.inverse()
    return inverse


@ti.func
def inverse3_det(A):
    """``(inverse, det, status)`` of the 3x3 matrix ``A`` on the selected path."""
    if ti.static(use_native(A)):
        return native_inverse3_det(A)
    inverse = A.inverse()
    det = A.determinant()
    status = _reference_status(det)
    return inverse, det, status


@ti.func
def inverse3(A):
    """Inverse of the 3x3 matrix ``A`` on the selected path."""
    if ti.static(use_native(A)):
        return native_inverse3(A)
    return A.inverse()


__all__ = [
    "MIN_CAPABILITIES_VERSION",
    "NAN_ON_FAILURE_CAPABILITIES_VERSION",
    "OPERATION",
    "QUALIFIED",
    "STATUS_NONFINITE",
    "STATUS_OK",
    "STATUS_SINGULAR",
    "inverse3",
    "inverse3_det",
    "nan_on_failure",
    "native_inverse3",
    "native_inverse3_det",
    "selected_path",
    "use_native",
]
