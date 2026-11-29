# %%
import taichi as ti

# %%
"""
Here we implement commonly used tensor operations using taichi.
This file deals with taichi kernels (ti.kernel) and as such is meant for large tensors represented as fields
the file opertations_Functions is meant for small matrices/tensors and is constructed using ti.func

we document the operation using einstein summation notations since it is more concise and easier to understand.
for exmaple, the dot product of two tensors A and B is written as:
    C[i,j] = A[i,k] * B[k,j]
or in einstein summation notation:
    np.einsum('ik,kj->ij', A, B)

The implemented operations are:

| Name | Description | np.einsum equivalent |
|------|-------------|-----------------------|
| T2_dot_T2  | dot product of two rank two tensors| np.einsum('ik,kj->ij', A, B) |
| T2_dot_T2t  | dot product of A,B^T where A,B are rank 2 tensors| np.einsum('ij,ji->ij', A, B) |
| T1_outer_T1 | outer product of two vectors | np.einsum('i,j->ij', A, B) |
|T2_dot_T1| dot product of rank 2 tensor and rank 1 tensor | np.einsum('ij,j->i', A, B) |
| T2_outer_T2 | outer product of two rank 2 tensors| np.einsum('ij,kl->ijkl', A, B) |
| Tn_times_Tn | elementwise multiplication of two rank n tensors | np.einsum('i,i->i', A, B), np.einsum('ij,ij->ij', A, B) etc. |
| T2_ddot_T2 | double dot product of two rank 2 tensors | np.einsum('ij,ij->', A, B) |
|N_inner_product| Inner product of tensor with itself | np.einsum('ij,ij->', A, B) |
|frobenius_norm| Frobenius norm of a tensor | np.sqrt(np.einsum('ij,ij->', A, B)) |
|tensor_trace| Trace of a tensor | np.einsum('ii->', A) |
|T4_contract_T2| Contract a rank 4 tensor with a rank 2 tensor | np.einsum('ijkl,kl->ij', A, B) |
|T4_contract_T4| Contract a rank 4 tensor with a rank 4 tensor | np.einsum('ijkl,klmn->ijmn', A, B) |
"""


# %%
@ti.kernel
def T2_dot_T2(A: ti.template(), B: ti.template(), C: ti.template()):
    """C_ij = A_ik B_kj on fields."""
    for i, j in ti.ndrange(A.shape[0], B.shape[1]):
        sum = 0.0
        for k in range(A.shape[1]):
            sum += A[i, k] * B[k, j]
        C[i, j] = sum


@ti.kernel
def T2_dot_T2t(A: ti.template(), B: ti.template(), C: ti.template()):
    """C_ij = A_ik B_jk."""
    for i, j in ti.ndrange(A.shape[0], B.shape[0]):
        sum = 0.0
        for k in range(A.shape[1]):
            sum += A[i, k] * B[j, k]
        C[i, j] = sum


@ti.kernel
def T1_outer_T1(A: ti.template(), B: ti.template(), C: ti.template()):
    """C_ij = a_i b_j."""
    for i, j in ti.ndrange(A.shape[0], B.shape[0]):
        C[i, j] = A[i] * B[j]


@ti.kernel
def T2_dot_T1(A: ti.template(), B: ti.template(), C: ti.template()):
    """c_i = A_ij b_j."""
    for i in range(A.shape[0]):
        sum = 0.0
        for j in range(A.shape[1]):
            sum += A[i, j] * B[j]
        C[i] = sum


@ti.kernel
def T2_outer_T2(A: ti.template(), B: ti.template(), C: ti.template()):
    """C_ijkl = A_ij B_kl."""
    for i, j, k, l in ti.ndrange(A.shape[0], A.shape[1], B.shape[0], B.shape[1]):
        C[i, j, k, l] = A[i, j] * B[k, l]


@ti.kernel
def Tn_times_Tn(A: ti.template(), B: ti.template(), C: ti.template()):
    """Elementwise product C[I] = A[I] B[I] for any rank."""
    for I in ti.grouped(A):
        C[I] = A[I] * B[I]


@ti.kernel
def T2_ddot_T2(A: ti.template(), B: ti.template()) -> ti.f64:
    """A_ij B_ij."""
    sum = 0.0
    for i, j in ti.ndrange(A.shape[0], A.shape[1]):
        sum += A[i, j] * B[i, j]
    return sum


@ti.func
def _N_inner_product_func(A: ti.template(), B: ti.template()) -> ti.f64:
    """Sum over all entries of A[I] B[I]; GPU atomic reduction is nondeterministic (~1e-14)."""
    sum = 0.0
    for I in ti.grouped(A):
        sum += A[I] * B[I]
    return sum


@ti.kernel
def N_inner_product(A: ti.template(), B: ti.template()) -> ti.f64:
    """Kernel wrapper of the rank-N inner product."""
    return _N_inner_product_func(A, B)


@ti.kernel
def frobenius_norm(A: ti.template(), B: ti.template()) -> ti.f64:
    """sqrt(<A, B>); pass A twice for ||A||_F (a ti.func inside avoids kernel-calls-kernel)."""
    return ti.sqrt(_N_inner_product_func(A, B))


@ti.kernel
def tensor_trace(A: ti.template()) -> ti.f64:
    """A_ii."""
    sum = 0.0
    for i in range(A.shape[0]):
        sum += A[i, i]
    return sum


@ti.kernel
def T4_contract_T2(A: ti.template(), B: ti.template(), C: ti.template()):
    """C_ij = A_ijkl B_kl (natural kl order).

    ``SimData.Apply_C_deps`` uses de Geus's lk order (B transposed); the two agree for symmetric B.
    """
    for i, j in ti.ndrange(A.shape[0], A.shape[1]):
        sum = 0.0
        for k, l in ti.ndrange(B.shape[0], B.shape[1]):
            sum += A[i, j, k, l] * B[k, l]
        C[i, j] = sum
