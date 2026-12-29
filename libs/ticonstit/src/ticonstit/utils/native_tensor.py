"""Four-leg tensor transform with an NW_Engine native path and a Taichi reference path.

``tensor4_transform_full(C9, A)``: ``C9`` is a 9x9 matrix in paired-index storage,
``C9[3i + j, 3k + l] = C[i, j, k, l]``; the result is the same storage of
``C'[i,j,k,l] = A[i,a] A[j,b] A[k,c] A[l,d] C[a,b,c,d]``.

``tensor4_transform_mandel(C6, A)``: ``C6`` is a 6x6 Mandel operator on Sym(3), order
xx, yy, zz, xy, xz, yz with sqrt(2)-scaled shear coordinates; the result is
``Q C6 Q^T`` with ``Q[a, b] = E_a : (A E_b A^T)`` in the orthonormal Mandel basis. It is
the Mandel form of the full transform of the minor-symmetric tensor ``C6`` represents. No
symmetrisation, determinant factor or Voigt scaling is applied: a pull-back with
``A = F^-1`` multiplies by ``J`` itself, as ``push_spatial_c_to_material_C`` does.

Both are ``ti.func`` and choose their path when the kernel is compiled
(``_nw_engine.select_path``): the native NW_Engine operation for a qualified
representation, dtype and backend, or for any backend the engine supports when the
caller passes a user opt-in (``opt_in``), else the reference below. On NW_Engine both
representations are native by default in f32 and f64 on x64, arm64 and CUDA
(``QUALIFIED`` for Mandel, ``FULL_QUALIFIED`` for the full form). Differentiated
kernels always use the reference, which Taichi's autodiff can differentiate. The
reference computes in the operands' dtype; it sums in a different order than the native
body, so the two agree to rounding, not bitwise.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import taichi as ti

from .. import _nw_engine

OPERATION = "tensors.tensor4_transform"

# (operation, dtype, backend) triples that take the native path by default, per
# representation: f32 and f64 on x64, arm64 and CUDA for both, the pairs
# ``tests/unit/utils/test_native_tensor_adapter.py`` compares with the reference. On CUDA
# f64 the native Mandel transform compiled the GTN, Plastic and PF_Plastic TL tangent
# stores 10–14× faster, ran as fast or faster and agreed to round-off (one GB10); the other
# pairs have parity evidence only, and their timings are compared separately.
QUALIFIED = frozenset(
    (OPERATION, dtype, arch) for dtype in ("f32", "f64") for arch in ("x64", "arm64", "cuda")
)
FULL_QUALIFIED = QUALIFIED

_forced = ContextVar("forced_tensor_triples", default=frozenset())


@contextmanager
def forced_native(dtype, representation="mandel"):
    """Enable native compilation for this dtype and backend in measurements and tests.

    Enter before the first compilation of each kernel specialization under measurement.
    A cached specialization keeps its path across context entry and exit. Compare paths
    with a fresh integrator per path or run each measurement in a separate process.
    """
    arch = _nw_engine.current_arch_name()
    if not _nw_engine.supports(
        OPERATION, dtype=str(dtype), arch=arch, representation=representation
    ):
        raise RuntimeError(f"Native {representation} transform unavailable for {dtype} on {arch}")
    token = _forced.set(_forced.get() | {(OPERATION, str(dtype), arch)})
    try:
        yield
    finally:
        _forced.reset(token)


_MANDEL_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def selected_path(dtype, representation: str, opt_in: bool = False) -> str:
    """``"native"`` or ``"reference"`` for the kernel being compiled.

    ``opt_in`` is a caller's user opt-in: it treats the current (dtype, backend) as
    qualified, so the native path is taken whenever the engine provides it and the
    reference otherwise. The global override of ``_nw_engine`` still takes precedence, and
    differentiated kernels still take the reference.
    """
    arch = _nw_engine.current_arch_name()
    qualified = QUALIFIED if representation == "mandel" else FULL_QUALIFIED
    if opt_in:
        qualified = qualified | {(OPERATION, str(dtype), arch)}
    return _nw_engine.select_path(
        OPERATION,
        qualified | _forced.get(),
        dtype=str(dtype),
        arch=arch,
        differentiated=_nw_engine.compiling_differentiated_kernel(),
        representation=representation,
    )


def _use_native(value, representation, opt_in=False):
    return selected_path(value.element_type(), representation, opt_in) == _nw_engine.NATIVE


def _native_transform(C, A, representation):
    return ti.nw.tensors.tensor4_transform(C, A, representation=representation)


@ti.func
def _reference_full(C9, A):
    # Four mode products, one index at a time, unrolled.
    t0 = C9 * 0
    for i, j, k, l in ti.static(ti.ndrange(3, 3, 3, 3)):
        s = C9[0, 0] * 0
        for q in ti.static(range(3)):
            s += A[i, q] * C9[3 * q + j, 3 * k + l]
        t0[3 * i + j, 3 * k + l] = s
    t1 = C9 * 0
    for i, j, k, l in ti.static(ti.ndrange(3, 3, 3, 3)):
        s = C9[0, 0] * 0
        for q in ti.static(range(3)):
            s += A[j, q] * t0[3 * i + q, 3 * k + l]
        t1[3 * i + j, 3 * k + l] = s
    for i, j, k, l in ti.static(ti.ndrange(3, 3, 3, 3)):
        s = C9[0, 0] * 0
        for q in ti.static(range(3)):
            s += A[k, q] * t1[3 * i + j, 3 * q + l]
        t0[3 * i + j, 3 * k + l] = s
    for i, j, k, l in ti.static(ti.ndrange(3, 3, 3, 3)):
        s = C9[0, 0] * 0
        for q in ti.static(range(3)):
            s += A[l, q] * t0[3 * i + j, 3 * k + q]
        t1[3 * i + j, 3 * k + l] = s
    return t1


@ti.func
def _mandel_push_operator(A, like):
    # Q[a, b] = E_a : (A E_b A^T); 1/sqrt(2) is formed in the operand dtype.
    s = ti.sqrt(like[0, 0] * 0 + 0.5)
    Q = like * 0
    for b in ti.static(range(6)):
        p, q = ti.static(_MANDEL_PAIRS[b])
        M = A * 0
        for i, j in ti.static(ti.ndrange(3, 3)):
            if ti.static(p == q):
                M[i, j] = A[i, p] * A[j, p]
            else:
                M[i, j] = (A[i, p] * A[j, q] + A[i, q] * A[j, p]) * s
        for a in ti.static(range(6)):
            r, t = ti.static(_MANDEL_PAIRS[a])
            if ti.static(r == t):
                Q[a, b] = M[r, r]
            else:
                Q[a, b] = (M[r, t] + M[t, r]) * s
    return Q


@ti.func
def _reference_mandel(C6, A):
    Q = _mandel_push_operator(A, C6)
    return Q @ C6 @ Q.transpose()


@ti.func
def tensor4_transform_full(C9, A):
    """Full four-leg transform of a 9x9 paired-index tensor (see the module docstring)."""
    result = C9 * 0
    if ti.static(_use_native(C9, "full")):
        result = _native_transform(C9, A, "full")
    else:
        result = _reference_full(C9, A)
    return result


@ti.func
def tensor4_transform_mandel(C6, A, opt_in: ti.template() = False):
    """Four-leg transform of a 6x6 Mandel operator (see the module docstring).

    ``opt_in`` is the user opt-in of :func:`selected_path`."""
    result = C6 * 0
    if ti.static(_use_native(C6, "mandel", opt_in)):
        result = _native_transform(C6, A, "mandel")
    else:
        result = _reference_mandel(C6, A)
    return result


__all__ = [
    "FULL_QUALIFIED",
    "OPERATION",
    "QUALIFIED",
    "forced_native",
    "selected_path",
    "tensor4_transform_full",
    "tensor4_transform_mandel",
]
