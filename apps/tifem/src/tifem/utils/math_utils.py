"""Voigt and rank-4 tensor helpers used by tifem.

The rank-4 helpers and the dtype-generic Voigt products come from
``ticonstit.utils.math_utils`` and are re-exported here. ``to_voigt``,
``from_voigt`` and ``swap_indices`` stay local: they always build ``ti.f64``
values, whereas the ticonstit versions take the dtype of their input, so the
two differ when an element runs in ``ti.f32``.
"""

import taichi as ti

from ticonstit.utils.math_utils import (
    R2,
    R4,
    R4_contract_R2,
    R4_ijkl_R4_ijpq,
    R4_innerT,
    R4_rotate,
    Voigt,
    mult_mat_Voigt,
    mult_voigt,
    mult_voigt_4,
)

__all__ = [
    "R2",
    "R4",
    "R4_contract_R2",
    "R4_ijkl_R4_ijpq",
    "R4_innerT",
    "R4_rotate",
    "Voigt",
    "from_voigt",
    "mult_mat_Voigt",
    "mult_voigt",
    "mult_voigt_4",
    "swap_indices",
    "to_voigt",
]


@ti.func
def swap_indices(A, B):
    # C_ij = B_ik S_kl B_lj
    S_mat = from_voigt(A)
    B_mat = from_voigt(B)
    C = to_voigt(B_mat @ S_mat @ B_mat)

    return C


@ti.func
def to_voigt(mat):
    # Voigt order: xx yy zz xy xz yz
    return ti.Vector([mat[0, 0], mat[1, 1], mat[2, 2], mat[0, 1], mat[0, 2], mat[1, 2]], ti.f64)


@ti.func
def from_voigt(vec):
    return ti.Matrix(
        [[vec[0], vec[3], vec[4]], [vec[3], vec[1], vec[5]], [vec[4], vec[5], vec[2]]],
        ti.f64,
    )
