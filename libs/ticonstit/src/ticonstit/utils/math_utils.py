"""Taichi tensor helpers: flat rank-4 tensors (``R4``), Voigt conversions, quaternions.

Voigt order is ``(xx, yy, zz, xy, xz, yz)`` with tensorial (not engineering) shear.
``R4`` stores ``T_ijkl`` at index ``i*27 + j*9 + k*3 + l``.

``R4_contract_R2`` chooses its path when the kernel is compiled
(``_nw_engine.select_path``): the NW_Engine ``flat81_to_t4``/``tensor4_apply`` pair for a
qualified (dtype, backend), else the Taichi loops below. On NW_Engine the pair is the
default in f64 on x64, arm64 and CUDA (``CONTRACT_QUALIFIED``); a differentiated kernel
always takes the loops. The two paths sum
in a different order and agree to rounding, not bitwise.
"""

import taichi as ti
import taichi.math as tm
from taichi.lang.expr import Expr

from .. import _nw_engine
from .elastic_tensor import VOIGT_INDICES

R2 = ti.types.matrix(3, 3, ti.f64)
Voigt = ti.types.vector(6, ti.f64)
R4 = ti.types.vector(81, ti.f64)  # T_ijkl at index i*27 + j*9 + k*3 + l

CONTRACT_OPERATIONS = ("tensors.flat81_to_t4", "tensors.tensor4_apply")

# (operation, dtype, backend) triples that take the native path by default: f64 (the ``R4``
# layout) on x64, arm64 and CUDA.
CONTRACT_QUALIFIED = frozenset(
    (operation, "f64", arch)
    for operation in CONTRACT_OPERATIONS
    for arch in ("x64", "arm64", "cuda")
)

# The inline tensor helpers exist from this engine capabilities version on.
CONTRACT_MIN_CAPABILITIES_VERSION = 10


def _contract_engine_ready() -> bool:
    nw = _nw_engine.engine()
    return nw is not None and nw.CAPABILITIES_VERSION >= CONTRACT_MIN_CAPABILITIES_VERSION


def contract_selected_path(dtype) -> str:
    """``"native"`` when both helpers of ``R4_contract_R2`` take the native path, else
    ``"reference"``.

    Call it while the kernel is compiled: the choice is fixed per compilation. An engine
    older than ``CONTRACT_MIN_CAPABILITIES_VERSION`` takes the reference, and raises
    ``RuntimeError`` when the native path is forced.
    """
    ready = _contract_engine_ready()
    qualified = CONTRACT_QUALIFIED if ready else frozenset()
    query = {
        "dtype": str(dtype),
        "arch": _nw_engine.current_arch_name(),
        "differentiated": _nw_engine.compiling_differentiated_kernel(),
    }
    paths = [_nw_engine.select_path(op, qualified, **query) for op in CONTRACT_OPERATIONS]
    native = all(path == _nw_engine.NATIVE for path in paths)
    if native and not ready:
        raise RuntimeError(
            f"native R4_contract_R2 was requested but needs NW_Engine capabilities version "
            f">= {CONTRACT_MIN_CAPABILITIES_VERSION}"
        )
    return _nw_engine.NATIVE if native else _nw_engine.REFERENCE


def _use_native_contract(C):
    return contract_selected_path(Expr(C).element_type()) == _nw_engine.NATIVE


# The accumulator is declared inside the loop nest: called at kernel top level, the
# outer ti.ndrange loop becomes the kernel's parallel loop, and a variable declared
# outside it would be one temporary shared by all iterations (wrong sums on GPU).
@ti.func
def R4_contract_R2(C, a):
    # C_ijkl·a_kl, no symmetry assumed. The static branch is resolved at compile time, so
    # the reference compiles to the same loops as without it.
    if ti.static(_use_native_contract(C)):
        res = R2(0.0)
        res = ti.nw.tensors.tensor4_apply(ti.nw.tensors.flat81_to_t4(C), a)
        return res
    else:
        # ``acc`` must start as 0.0: an int 0 makes it i32 and truncates.
        n = 3
        res = R2(0.0)
        for i in ti.ndrange(3):
            for j in ti.ndrange(3):
                acc = 0.0
                for k in ti.ndrange(3):
                    for l in ti.ndrange(3):
                        index = i * n**3 + j * n**2 + k * n + l
                        acc += C[index] * a[k, l]
                res[i, j] = acc
        return res


@ti.func
def R4_ijkl_R4_ijpq(C, a):
    # C_ijpq·a_pqkl. Float-initialised accumulators (an int 0 would truncate).
    n = 3
    res = R4(0.0)
    for i in ti.ndrange(3):
        for j in ti.ndrange(3):
            for k in ti.ndrange(3):
                for l in ti.ndrange(3):
                    acc = 0.0
                    for p in ti.ndrange(3):
                        for q in ti.ndrange(3):
                            C_index = i * n**3 + j * n**2 + p * n + q
                            a_index = p * n**3 + q * n**2 + k * n + l
                            acc += C[C_index] * a[a_index]
                    res[i * n**3 + j * n**2 + k * n + l] = acc
    return res


@ti.func
def R4_rotate(C, R):
    # C_ijkl = R_im R_jn R_ko R_lp C_mnop. Float-initialised accumulators.
    N = 3
    res = R4(0.0)
    for i in ti.ndrange(3):
        for j in ti.ndrange(3):
            for k in ti.ndrange(3):
                for l in ti.ndrange(3):
                    acc = 0.0
                    for m in ti.ndrange(3):
                        for n in ti.ndrange(3):
                            for o in ti.ndrange(3):
                                for p in ti.ndrange(3):
                                    C_index = m * N**3 + n * N**2 + o * N + p
                                    acc += R[i, m] * R[j, n] * R[k, o] * R[l, p] * C[C_index]
                    res[i * N**3 + j * N**2 + k * N + l] = acc
    return res


@ti.func
def R4_innerT(C, a):
    # C_ijkl·a_ij: contracts the first index pair, leaving (k, l) free. For a C with
    # major symmetry this equals R4_contract_R2(C, a). Float-initialised accumulators.
    n = 3
    res = R2(0.0)
    for k in ti.ndrange(3):
        for l in ti.ndrange(3):
            acc = 0.0
            for i in ti.ndrange(3):
                for j in ti.ndrange(3):
                    index = i * n**3 + j * n**2 + k * n + l
                    acc += C[index] * a[i, j]
            res[k, l] = acc
    return res


def R4_to_voigt6_direct_np(C_vec):
    """NumPy form of :func:`R4_to_voigt6_direct`: flat 81-vector to 6×6 Pattern-2 Voigt matrix.

    Twin of ``tensor_spectral.r4_to_voigt6`` (kept separate to avoid a circular
    import); keep the two in sync.
    """
    import numpy as _np

    C_vec = _np.asarray(C_vec, dtype=float)
    C6 = _np.zeros((6, 6), dtype=float)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            idx = i * 27 + j * 9 + k * 3 + l
            weight = 1.0 if k == l else 2.0
            C6[a, b] = C_vec[idx] * weight
    return C6


@ti.func
def R4_to_voigt6_direct(C: R4) -> ti.types.matrix(6, 6, ti.f64):
    """Project an ``R4`` tensor to the 6×6 Pattern-2 Voigt matrix, so ``σ_v = C6 @ ε_v`` for tensorial ``ε_v``.

    Rotate the R4 tensor first (:func:`R4_rotate`); never rotate the 6×6 matrix.
    Twin of ``tensor_spectral.r4_to_voigt6``; keep the two in sync.
    """
    M = ti.types.matrix(6, 6, ti.f64)(0.0)
    for a in ti.static(range(6)):
        i = ti.static(VOIGT_INDICES[a][0])
        j = ti.static(VOIGT_INDICES[a][1])
        for b in ti.static(range(6)):
            k = ti.static(VOIGT_INDICES[b][0])
            l = ti.static(VOIGT_INDICES[b][1])
            weight = ti.static(1.0 if k == l else 2.0)
            M[a, b] = C[i * 27 + j * 9 + k * 3 + l] * weight
    return M


@ti.func
def quat_to_R(q):
    """Return the rotation matrix of the Hamilton quaternion ``q = (w, x, y, z)``, normalised here.

    ``q = 0`` gives NaN; callers must reject zero quaternions on the host.
    """
    inv_n = 1.0 / ti.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    w = q[0] * inv_n
    x = q[1] * inv_n
    y = q[2] * inv_n
    z = q[3] * inv_n
    R = R2(0.0)
    R[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[0, 1] = 2.0 * (x * y - z * w)
    R[0, 2] = 2.0 * (x * z + y * w)
    R[1, 0] = 2.0 * (x * y + z * w)
    R[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[1, 2] = 2.0 * (y * z - x * w)
    R[2, 0] = 2.0 * (x * z - y * w)
    R[2, 1] = 2.0 * (y * z + x * w)
    R[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


@ti.func
def swap_indices(A, B):
    # C_ij = B_ik S_kl B_lj in Voigt storage.
    S_mat = from_voigt(A)
    B_mat = from_voigt(B)
    C = to_voigt(B_mat @ S_mat @ B_mat)
    return C


@ti.func
def to_voigt(mat):
    return ti.Vector([mat[0, 0], mat[1, 1], mat[2, 2], mat[0, 1], mat[0, 2], mat[1, 2]])


@ti.func
def from_voigt(vec):
    return ti.Matrix(
        [[vec[0], vec[3], vec[4]], [vec[3], vec[1], vec[5]], [vec[4], vec[5], vec[2]]],
    )


@ti.func
def mult_mat_Voigt(mat: ti.template(), vec: ti.template()) -> ti.math.mat3:
    """Return ``mat @ from_voigt(vec)`` for a 3x3 ``mat`` and a Voigt 6-vector ``vec``."""
    Snom = tm.mat3(0.0)
    Snom[0, 0] = mat[0, 0] * vec[0] + mat[0, 1] * vec[3] + mat[0, 2] * vec[4]
    Snom[1, 0] = mat[1, 0] * vec[0] + mat[1, 2] * vec[4] + mat[1, 1] * vec[3]
    Snom[2, 0] = mat[2, 0] * vec[0] + mat[2, 2] * vec[4] + mat[2, 1] * vec[3]

    Snom[0, 1] = mat[0, 1] * vec[1] + mat[0, 0] * vec[3] + mat[0, 2] * vec[5]
    Snom[1, 1] = mat[1, 1] * vec[1] + mat[1, 0] * vec[3] + mat[1, 2] * vec[5]
    Snom[2, 1] = mat[2, 1] * vec[1] + mat[2, 0] * vec[3] + mat[2, 2] * vec[5]

    Snom[0, 2] = mat[0, 2] * vec[2] + mat[0, 0] * vec[4] + mat[0, 1] * vec[5]
    Snom[1, 2] = mat[1, 2] * vec[2] + mat[1, 0] * vec[4] + mat[1, 1] * vec[5]
    Snom[2, 2] = mat[2, 2] * vec[2] + mat[2, 0] * vec[4] + mat[2, 1] * vec[5]
    return Snom


@ti.func
def mult_voigt(A, B):
    # A:B for tensorial (not engineering) Voigt shear.
    return A.dot(B) + A[3:].dot(B[3:])


@ti.func
def mult_voigt_4(A, B):
    C = Voigt(0.0)
    for i in ti.static(range(6)):
        # Taichi has no A[i, :] slice.
        row_i = ti.Vector([A[i, 0], A[i, 1], A[i, 2], A[i, 3], A[i, 4], A[i, 5]], ti.f64)
        C[i] = mult_voigt(row_i, B)
    return C
