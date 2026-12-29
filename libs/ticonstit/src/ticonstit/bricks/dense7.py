"""Fixed-size 7x7 Taichi dense solvers (``solve7``, ``solve7_multi6``) for coupled local systems.

Two-sided (row and column) equilibration makes the pivot test unit-invariant (a 1e11 Pa stress
block next to a strain-like multiplier); pivots must exceed a dtype-aware multiple of machine
epsilon. Returns ``(solution, success, min_scaled_pivot)``; on ``success == 0`` the finite,
partial solution must not be used.

Both functions choose their path when the kernel is compiled (``_nw_engine.select_path``):
the NW_Engine ``lu_factor``/``lu_solve`` pair for a qualified (dtype, backend), else the
Taichi reference below. On NW_Engine the native pair is the default in f32 and f64 on x64,
arm64 and CUDA (``QUALIFIED``); a differentiated kernel always takes the reference. The native factor uses the same
equilibration, pivot rule and tolerance (16 eps), so success flags agree and solutions
agree to rounding, not bitwise.

``lu7_factor`` with ``lu7_solve``/``lu7_solve_multi6`` split the reference into a factor and
its solves, for a caller that solves one matrix more than once. They are inline Taichi code
with the reference's equilibration, pivot rule, tolerance and acceptance test, and never take
the native path.
"""

import taichi as ti
from taichi.lang.expr import Expr

from .. import _nw_engine
from ..utils.exact_zero import exact_zero_like

FACTOR_OPERATION = "solvers.lu_factor"
SOLVE_OPERATION = "solvers.lu_solve"

# (operation, dtype, backend) triples that take the native path by default: f32 and f64 on
# x64, arm64 and CUDA.
QUALIFIED = frozenset(
    (operation, dtype, arch)
    for operation in (FACTOR_OPERATION, SOLVE_OPERATION)
    for dtype in ("f32", "f64")
    for arch in ("x64", "arm64", "cuda")
)

# Capabilities version 8 fixes the CUDA alignment of an f64 LU factor that is used across
# a parallel loop. The engine named the 6x6 and 9x9 adapters; solve7 has the 6x6 pattern
# (factor and solves inside one call, made from the Newton loop of a parallel kernel), so it
# takes the same gate. Earlier engines (LU of order 7 exists from 7) take the reference.
MIN_CAPABILITIES_VERSION = 8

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


def _lu_engine_ready() -> bool:
    nw = _nw_engine.engine()
    return nw is not None and nw.CAPABILITIES_VERSION >= MIN_CAPABILITIES_VERSION


def selected_path(dtype) -> str:
    """``"native"`` when the LU factor and solve both take the native path, else ``"reference"``.

    Call it while the kernel is compiled: the choice is fixed per compilation. An engine
    older than ``MIN_CAPABILITIES_VERSION`` takes the reference, and raises ``RuntimeError``
    when the native path is forced.
    """
    ready = _lu_engine_ready()
    qualified = QUALIFIED if ready else frozenset()
    query = {
        "dtype": str(dtype),
        "arch": _nw_engine.current_arch_name(),
        "differentiated": _nw_engine.compiling_differentiated_kernel(),
    }
    factor = _nw_engine.select_path(FACTOR_OPERATION, qualified, **query)
    solve = _nw_engine.select_path(SOLVE_OPERATION, qualified, **query)
    native = factor == _nw_engine.NATIVE and solve == _nw_engine.NATIVE
    if native and not ready:
        raise RuntimeError(
            f"native 7x7 LU was requested but needs NW_Engine capabilities version "
            f">= {MIN_CAPABILITIES_VERSION}"
        )
    return _nw_engine.NATIVE if native else _nw_engine.REFERENCE


def _element_type(value):
    return Expr(value).element_type()


def _use_native(J):
    return selected_path(_element_type(J)) == _nw_engine.NATIVE


@ti.func
def _native_outcome(J, factor):
    """``(success, min_scaled_pivot)`` of the reference from a native equilibrated factor.

    The reference repeats the pivot test during back substitution, as
    ``|U[k, k]| > tol * eq_row_scale[k]`` with the row maxima of the equilibrated matrix in
    pivot order, and reports a smallest pivot of zero when that test fails. The engine does
    not return those row maxima, so they are recomputed here from the factor's scales with
    the engine's own expression. After a failure the smallest pivot keeps its meaning (at or
    below the tolerance) but its value may differ from the reference's.
    """
    tol = _relative_pivot_tol(J[0, 0])
    zero = exact_zero_like(J[0, 0])
    success = 1
    min_scaled_pivot = factor.min_scaled_pivot
    if factor.status != ti.nw.solvers.STATUS_OK:
        success = 0
    else:
        eq_by_row = ti.Vector([zero for _ in range(7)])
        for row in ti.static(range(7)):
            scale = zero
            for col in ti.static(range(7)):
                scale = ti.max(
                    scale, ti.abs(J[row, col] / (factor.row_scale[row] * factor.col_scale[col]))
                )
            eq_by_row[row] = scale
        for k in ti.static(range(7)):
            eq = zero
            for row in ti.static(range(7)):
                if factor.perm[k] == row:
                    eq = eq_by_row[row]
            if not (eq > zero and ti.abs(factor.lu[k, k]) > tol * eq):
                success = 0
        if success == 0:
            min_scaled_pivot = zero
    return success, min_scaled_pivot


@ti.func
def _native_factor(J):
    # The reference's tolerance, in the matrix dtype as lu_factor requires.
    tol = ti.cast(_relative_pivot_tol(J[0, 0]), _element_type(J))
    return ti.nw.solvers.lu_factor(J, equilibrate=True, pivot_tol=tol)


@ti.func
def _solve7_native(J, rhs):
    factor = _native_factor(J)
    solution = ti.nw.solvers.lu_solve(factor, rhs)
    success, min_scaled_pivot = _native_outcome(J, factor)
    return solution, success, min_scaled_pivot


@ti.func
def _solve7_multi6_native(J, rhs_7x6):
    factor = _native_factor(J)
    solution = ti.nw.solvers.lu_solve(factor, rhs_7x6)
    success, min_scaled_pivot = _native_outcome(J, factor)
    return solution, success, min_scaled_pivot


@ti.func
def solve7(J, rhs):
    """Solve one 7-by-7 system with equilibrated guarded partial pivoting.

    After a failed factor the native path returns a zero solution where the reference returns
    a partly computed one; neither may be used.
    """
    if ti.static(_use_native(J)):
        return _solve7_native(J, rhs)
    else:
        return _solve7_reference(J, rhs)


@ti.func
def solve7_multi6(J, rhs_7x6):
    """Solve six right-hand sides of one 7-by-7 system (see :func:`solve7`)."""
    if ti.static(_use_native(J)):
        return _solve7_multi6_native(J, rhs_7x6)
    else:
        return _solve7_multi6_reference(J, rhs_7x6)


@ti.func
def _solve7_reference(J, rhs):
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

            # An unordered pivot cannot certify a nonsingular column.
            if not (scaled_pivot > tol):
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
            if not (eq_row_scale[column] > zero and ti.abs(diagonal) > tol * eq_row_scale[column]):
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
def _solve7_multi6_reference(J, rhs_7x6):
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

            # An unordered pivot cannot certify a nonsingular column.
            if not (scaled_pivot > tol):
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
                if not (
                    eq_row_scale[column] > zero and ti.abs(diagonal) > tol * eq_row_scale[column]
                ):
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


@ti.func
def lu7_factor(J):
    """Factor a 7-by-7 matrix once, for several solves with the same matrix.

    Returns ``(lu, pivots, row_scale, col_scale, success, min_scaled_pivot)``. ``lu`` holds
    the upper factor of the two-sided equilibrated, row-permuted matrix and, below the
    diagonal, the elimination multipliers; ``pivots[k]`` is the row exchanged with row ``k``
    at step ``k``; the scales have 1 where the reference skips a zero scale. ``success`` and
    ``min_scaled_pivot`` are those of :func:`solve7` for the same matrix, including the
    diagonal test the reference repeats during back substitution. On ``success == 0`` the
    factor is incomplete and must not be passed to :func:`lu7_solve` or
    :func:`lu7_solve_multi6`.
    """

    tol = _relative_pivot_tol(J[0, 0])
    zero = exact_zero_like(J[0, 0])
    one = zero + 1

    raw_row_scale = ti.Vector([zero for _ in range(7)])
    for row in ti.static(range(7)):
        scale = ti.abs(J[row, 0])
        for col in ti.static(range(1, 7)):
            scale = ti.max(scale, ti.abs(J[row, col]))
        raw_row_scale[row] = scale

    col_scale = ti.Vector([one for _ in range(7)])
    for col in ti.static(range(7)):
        scale = zero
        for row in ti.static(range(7)):
            if raw_row_scale[row] > zero:
                scale = ti.max(scale, ti.abs(J[row, col]) / raw_row_scale[row])
        if scale > zero:
            col_scale[col] = scale

    row_scale = ti.Vector([one for _ in range(7)])
    for row in ti.static(range(7)):
        if raw_row_scale[row] > zero:
            row_scale[row] = raw_row_scale[row]

    lu = J
    for row, col in ti.static(ti.ndrange(7, 7)):
        lu[row, col] = J[row, col] / (row_scale[row] * col_scale[col])

    eq_row_scale = ti.Vector([zero for _ in range(7)])
    for row in ti.static(range(7)):
        scale = ti.abs(lu[row, 0])
        for col in ti.static(range(1, 7)):
            scale = ti.max(scale, ti.abs(lu[row, col]))
        eq_row_scale[row] = scale

    # A comprehension, which Taichi unrolls when the kernel is compiled.
    pivots = ti.Vector([row for row in range(7)], dt=ti.i32)  # noqa: C416
    success = 1
    min_scaled_pivot = one

    for column in ti.static(range(7)):
        if success == 1:
            pivot_row = column
            best_ratio = zero
            for row in ti.static(range(7)):
                if row >= column:
                    ratio = zero
                    if eq_row_scale[row] > zero:
                        ratio = ti.abs(lu[row, column]) / eq_row_scale[row]
                    if ratio > best_ratio:
                        best_ratio = ratio
                        pivot_row = row

            pivots[column] = pivot_row
            if pivot_row != column:
                # Whole rows, so the multipliers stored so far move with their rows.
                for entry in ti.static(range(7)):
                    temporary = lu[column, entry]
                    lu[column, entry] = lu[pivot_row, entry]
                    lu[pivot_row, entry] = temporary
                temporary_scale = eq_row_scale[column]
                eq_row_scale[column] = eq_row_scale[pivot_row]
                eq_row_scale[pivot_row] = temporary_scale

            scaled_pivot = zero
            if eq_row_scale[column] > zero:
                scaled_pivot = ti.abs(lu[column, column]) / eq_row_scale[column]
            min_scaled_pivot = ti.min(min_scaled_pivot, scaled_pivot)

            # An unordered pivot cannot certify a nonsingular column.
            if not (scaled_pivot > tol):
                success = 0
            else:
                pivot = lu[column, column]
                for row in ti.static(range(7)):
                    if row > column:
                        factor = lu[row, column] / pivot
                        lu[row, column] = factor
                        for entry in ti.static(range(7)):
                            if entry > column:
                                lu[row, entry] -= factor * lu[column, entry]

    for column in ti.static(range(7)):
        if success == 1:
            if not (
                eq_row_scale[column] > zero
                and ti.abs(lu[column, column]) > tol * eq_row_scale[column]
            ):
                success = 0
                min_scaled_pivot = zero

    return lu, pivots, row_scale, col_scale, success, min_scaled_pivot


@ti.func
def lu7_solve(lu, pivots, row_scale, col_scale, rhs):
    """Solve one right-hand side with a successful factor of :func:`lu7_factor`.

    The result agrees with :func:`solve7` to rounding. A failed factor gives a meaningless,
    possibly non-finite result.
    """

    work = rhs
    for row in ti.static(range(7)):
        work[row] = rhs[row] / row_scale[row]
    # Every exchange first: the stored multipliers belong to the final row order.
    for column in ti.static(range(7)):
        pivot_row = pivots[column]
        if pivot_row != column:
            temporary = work[column]
            work[column] = work[pivot_row]
            work[pivot_row] = temporary
    for column in ti.static(range(7)):
        for row in ti.static(range(7)):
            if row > column:
                work[row] -= lu[row, column] * work[column]

    solution = work
    for reverse_index in ti.static(range(7)):
        column = 6 - reverse_index
        accumulated = work[column]
        for entry in ti.static(range(7)):
            if entry > column:
                accumulated -= lu[column, entry] * solution[entry]
        solution[column] = accumulated / lu[column, column]

    for col in ti.static(range(7)):
        solution[col] = solution[col] / col_scale[col]
    return solution


@ti.func
def lu7_solve_multi6(lu, pivots, row_scale, col_scale, rhs_7x6):
    """Solve six right-hand sides with a successful factor (see :func:`lu7_solve`)."""

    work = rhs_7x6
    for row, rhs_column in ti.static(ti.ndrange(7, 6)):
        work[row, rhs_column] = rhs_7x6[row, rhs_column] / row_scale[row]
    # Every exchange first: the stored multipliers belong to the final row order.
    for column in ti.static(range(7)):
        pivot_row = pivots[column]
        if pivot_row != column:
            for rhs_column in ti.static(range(6)):
                temporary = work[column, rhs_column]
                work[column, rhs_column] = work[pivot_row, rhs_column]
                work[pivot_row, rhs_column] = temporary
    for column in ti.static(range(7)):
        for row in ti.static(range(7)):
            if row > column:
                for rhs_column in ti.static(range(6)):
                    work[row, rhs_column] -= lu[row, column] * work[column, rhs_column]

    solution = work
    for rhs_column in ti.static(range(6)):
        for reverse_index in ti.static(range(7)):
            column = 6 - reverse_index
            accumulated = work[column, rhs_column]
            for entry in ti.static(range(7)):
                if entry > column:
                    accumulated -= lu[column, entry] * solution[entry, rhs_column]
            solution[column, rhs_column] = accumulated / lu[column, column]

    for col, rhs_column in ti.static(ti.ndrange(7, 6)):
        solution[col, rhs_column] = solution[col, rhs_column] / col_scale[col]
    return solution


__all__ = [
    "FACTOR_OPERATION",
    "MIN_CAPABILITIES_VERSION",
    "QUALIFIED",
    "SOLVE_OPERATION",
    "lu7_factor",
    "lu7_solve",
    "lu7_solve_multi6",
    "selected_path",
    "solve7",
    "solve7_multi6",
]
