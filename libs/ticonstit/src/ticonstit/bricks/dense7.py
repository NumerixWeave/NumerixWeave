"""Fixed-size 7x7 Taichi dense solvers (``solve7``, ``solve7_multi6``) for coupled local systems.

Two-sided (row and column) equilibration makes the pivot test unit-invariant (a 1e11 Pa stress
block next to a strain-like multiplier); pivots must exceed a dtype-aware multiple of machine
epsilon. Returns ``(solution, success, min_scaled_pivot)``; on ``success == 0`` the finite,
partial solution must not be used.
"""

import taichi as ti

from ..utils.exact_zero import exact_zero_like

# Pivot floor multiplier applied to machine epsilon of the working dtype.
_PIVOT_EPS_MULTIPLIER = 16.0
_EPS_F32 = 1.1920929e-7
_EPS_F64 = 2.220446049250313e-16


@ti.func
def _relative_pivot_tol(sample):
    """Return ``16 eps`` of ``sample``'s dtype, detected by whether ``1 + 2**-28 == 1``."""

    # Integer literals keep the operand dtype; ``1.0`` would upcast f32 to f64.
    zero = exact_zero_like(sample)
    one = zero + 1
    scale = one
    for _doubling in ti.static(range(28)):
        scale = scale + scale
    probe = one / scale
    eps = ti.select((one + probe) == one, _EPS_F32, _EPS_F64)
    return _PIVOT_EPS_MULTIPLIER * eps


@ti.func
def solve7(J, rhs):
    """Solve one 7-by-7 system with equilibrated guarded partial pivoting."""

    tol = _relative_pivot_tol(J[0, 0])
    zero = exact_zero_like(rhs[0])
    one = zero + 1

    row_scale = exact_zero_like(rhs)
    for row in ti.static(range(7)):
        scale = ti.abs(J[row, 0])
        for col in ti.static(range(1, 7)):
            scale = ti.max(scale, ti.abs(J[row, col]))
        row_scale[row] = scale

    col_scale = exact_zero_like(rhs)
    for col in ti.static(range(7)):
        scale = zero
        for row in ti.static(range(7)):
            if row_scale[row] > zero:
                scale = ti.max(scale, ti.abs(J[row, col]) / row_scale[row])
        col_scale[col] = scale

    work = J
    rhs_work = rhs
    for row in ti.static(range(7)):
        rs = one
        if row_scale[row] > zero:
            rs = row_scale[row]
        rhs_work[row] = rhs[row] / rs
        for col in ti.static(range(7)):
            cs = one
            if col_scale[col] > zero:
                cs = col_scale[col]
            work[row, col] = J[row, col] / (rs * cs)

    eq_row_scale = exact_zero_like(rhs)
    for row in ti.static(range(7)):
        scale = ti.abs(work[row, 0])
        for col in ti.static(range(1, 7)):
            scale = ti.max(scale, ti.abs(work[row, col]))
        eq_row_scale[row] = scale

    solution = exact_zero_like(rhs)
    success = 1
    min_scaled_pivot = zero + 1

    for column in ti.static(range(7)):
        if success == 1:
            pivot_row = column
            best_ratio = zero
            for row in ti.static(range(7)):
                if row >= column:
                    ratio = zero
                    if eq_row_scale[row] > zero:
                        ratio = ti.abs(work[row, column]) / eq_row_scale[row]
                    if ratio > best_ratio:
                        best_ratio = ratio
                        pivot_row = row

            if pivot_row != column:
                for entry in ti.static(range(7)):
                    temporary = work[column, entry]
                    work[column, entry] = work[pivot_row, entry]
                    work[pivot_row, entry] = temporary
                temporary_rhs = rhs_work[column]
                rhs_work[column] = rhs_work[pivot_row]
                rhs_work[pivot_row] = temporary_rhs
                temporary_scale = eq_row_scale[column]
                eq_row_scale[column] = eq_row_scale[pivot_row]
                eq_row_scale[pivot_row] = temporary_scale

            scaled_pivot = zero
            if eq_row_scale[column] > zero:
                scaled_pivot = ti.abs(work[column, column]) / eq_row_scale[column]
            min_scaled_pivot = ti.min(min_scaled_pivot, scaled_pivot)

            if scaled_pivot <= tol:
                success = 0
            else:
                pivot = work[column, column]
                for row in ti.static(range(7)):
                    if row > column:
                        factor = work[row, column] / pivot
                        work[row, column] = zero
                        for entry in ti.static(range(7)):
                            if entry > column:
                                work[row, entry] -= factor * work[column, entry]
                        rhs_work[row] -= factor * rhs_work[column]

    for reverse_index in ti.static(range(7)):
        column = 6 - reverse_index
        if success == 1:
            diagonal = work[column, column]
            if eq_row_scale[column] <= zero or ti.abs(diagonal) <= tol * eq_row_scale[column]:
                success = 0
                min_scaled_pivot = zero
            else:
                accumulated = rhs_work[column]
                for entry in ti.static(range(7)):
                    if entry > column:
                        accumulated -= work[column, entry] * solution[entry]
                solution[column] = accumulated / diagonal

    for col in ti.static(range(7)):
        cs = one
        if col_scale[col] > zero:
            cs = col_scale[col]
        solution[col] = solution[col] / cs

    return solution, success, min_scaled_pivot


@ti.func
def solve7_multi6(J, rhs_7x6):
    """Solve six right-hand sides with one equilibrated 7-by-13 elimination."""

    tol = _relative_pivot_tol(J[0, 0])
    zero = exact_zero_like(J[0, 0])
    one = zero + 1

    row_scale = ti.Vector([zero for _ in range(7)])
    for row in ti.static(range(7)):
        scale = ti.abs(J[row, 0])
        for col in ti.static(range(1, 7)):
            scale = ti.max(scale, ti.abs(J[row, col]))
        row_scale[row] = scale

    col_scale = ti.Vector([zero for _ in range(7)])
    for col in ti.static(range(7)):
        scale = zero
        for row in ti.static(range(7)):
            if row_scale[row] > zero:
                scale = ti.max(scale, ti.abs(J[row, col]) / row_scale[row])
        col_scale[col] = scale

    augmented = ti.Matrix([[zero for _ in range(13)] for _ in range(7)])
    for row in ti.static(range(7)):
        rs = one
        if row_scale[row] > zero:
            rs = row_scale[row]
        for col in ti.static(range(7)):
            cs = one
            if col_scale[col] > zero:
                cs = col_scale[col]
            augmented[row, col] = J[row, col] / (rs * cs)
        for rhs_index in ti.static(range(6)):
            augmented[row, 7 + rhs_index] = rhs_7x6[row, rhs_index] / rs

    eq_row_scale = ti.Vector([zero for _ in range(7)])
    for row in ti.static(range(7)):
        scale = ti.abs(augmented[row, 0])
        for col in ti.static(range(1, 7)):
            scale = ti.max(scale, ti.abs(augmented[row, col]))
        eq_row_scale[row] = scale

    solution = ti.Matrix([[zero for _ in range(6)] for _ in range(7)])
    success = 1
    min_scaled_pivot = zero + 1

    for column in ti.static(range(7)):
        if success == 1:
            pivot_row = column
            best_ratio = zero
            for row in ti.static(range(7)):
                if row >= column:
                    ratio = zero
                    if eq_row_scale[row] > zero:
                        ratio = ti.abs(augmented[row, column]) / eq_row_scale[row]
                    if ratio > best_ratio:
                        best_ratio = ratio
                        pivot_row = row

            if pivot_row != column:
                for entry in ti.static(range(13)):
                    temporary = augmented[column, entry]
                    augmented[column, entry] = augmented[pivot_row, entry]
                    augmented[pivot_row, entry] = temporary
                temporary_scale = eq_row_scale[column]
                eq_row_scale[column] = eq_row_scale[pivot_row]
                eq_row_scale[pivot_row] = temporary_scale

            scaled_pivot = zero
            if eq_row_scale[column] > zero:
                scaled_pivot = ti.abs(augmented[column, column]) / eq_row_scale[column]
            min_scaled_pivot = ti.min(min_scaled_pivot, scaled_pivot)

            if scaled_pivot <= tol:
                success = 0
            else:
                pivot = augmented[column, column]
                for row in ti.static(range(7)):
                    if row > column:
                        factor = augmented[row, column] / pivot
                        augmented[row, column] = zero
                        for entry in ti.static(range(13)):
                            if entry > column:
                                augmented[row, entry] -= factor * augmented[column, entry]

    for rhs_column in ti.static(range(6)):
        for reverse_index in ti.static(range(7)):
            column = 6 - reverse_index
            if success == 1:
                diagonal = augmented[column, column]
                if eq_row_scale[column] <= zero or ti.abs(diagonal) <= tol * eq_row_scale[column]:
                    success = 0
                    min_scaled_pivot = zero
                else:
                    accumulated = augmented[column, 7 + rhs_column]
                    for entry in ti.static(range(7)):
                        if entry > column:
                            accumulated -= augmented[column, entry] * solution[entry, rhs_column]
                    solution[column, rhs_column] = accumulated / diagonal

    for col in ti.static(range(7)):
        cs = one
        if col_scale[col] > zero:
            cs = col_scale[col]
        for rhs_column in ti.static(range(6)):
            solution[col, rhs_column] = solution[col, rhs_column] / cs

    return solution, success, min_scaled_pivot


__all__ = ["solve7", "solve7_multi6"]
