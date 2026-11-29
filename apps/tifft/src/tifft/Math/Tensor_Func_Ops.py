import taichi as ti

"""
This file contains implementations of commonly used tensor operations as taichi functions (@ti.func).
These functions are designed for small, fixed-size tensors (e.g., 3x3 matrices) and use compile-time
unrolling (`ti.static`) for high performance. They are meant to be called from within other taichi
kernels or functions.

The operations are documented using einstein summation notation for clarity.
"""


@ti.func
def T2_dot_T2(A, B):
    """C_ij = A_ik B_kj (unrolled for small fixed-size matrices)."""
    C = ti.Matrix.zero(A.dtype, A.n, B.m)
    for i in ti.static(range(A.n)):
        for j in ti.static(range(B.m)):
            for k in ti.static(range(A.m)):
                C[i, j] += A[i, k] * B[k, j]
    return C


@ti.func
def T2_dot_T2t(A, B):
    """C_ij = A_ik B_jk."""
    C = ti.Matrix.zero(A.dtype, A.n, B.n)
    for i in ti.static(range(A.n)):
        for j in ti.static(range(B.n)):
            for k in ti.static(range(A.m)):
                C[i, j] += A[i, k] * B[j, k]
    return C


@ti.func
def T1_outer_T1(A, B):
    """C_ij = a_i b_j."""
    C = ti.Matrix.zero(A.dtype, A.n, B.n)
    for i in ti.static(range(A.n)):
        for j in ti.static(range(B.n)):
            C[i, j] = A[i] * B[j]
    return C


@ti.func
def T2_dot_T1(A, B):
    """c_i = A_ij b_j."""
    C = ti.Vector.zero(A.dtype, A.n)
    for i in ti.static(range(A.n)):
        for j in ti.static(range(A.m)):
            C[i] += A[i, j] * B[j]
    return C


@ti.func
def T2_ddot_T2(A, B):
    """A_ij B_ij."""
    sum_val = 0.0
    for i in ti.static(range(A.n)):
        for j in ti.static(range(A.m)):
            sum_val += A[i, j] * B[i, j]
    return sum_val


@ti.func
def T2_inner_product(A, B):
    """A_ij B_ij (alias of T2_ddot_T2)."""
    return T2_ddot_T2(A, B)


@ti.func
def frobenius_norm(A):
    """Frobenius norm sqrt(A_ij A_ij)."""
    return ti.sqrt(T2_ddot_T2(A, A))


@ti.func
def tensor_trace(A):
    """A_ii."""
    sum_val = 0.0
    for i in ti.static(range(A.n)):
        sum_val += A[i, i]
    return sum_val
