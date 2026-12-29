"""Krylov basis capacity: GMRES and FGMRES refuse a restart that cannot be allocated.

A restart that is not an integer, not positive, or above the int32 field shape limit
raises ``ValueError`` before anything is allocated, so the program stays usable and a valid
solver can be built right after. There is no fixed ceiling at 100.
"""

import numpy as np
import pytest

from tisolvers.linear import FGMRESSolver, GMRESSolver, LayoutSpec
from tisolvers.linear.base import MAX_ALLOCATABLE_RESTART
from tisolvers.nonlinear import ArcLengthSolver, NewtonKrylov, NonlinLayout

pytestmark = pytest.mark.filterwarnings("ignore:.*restart.*:UserWarning")

SOLVERS = {"gmres": GMRESSolver, "fgmres": FGMRESSolver}

UNALLOCATABLE = {
    "huge": 10**400,
    "above_int32_shape": MAX_ALLOCATABLE_RESTART + 1,
    "zero": 0,
    "negative": -3,
    "float": 2.5,
    "integral_float": 30.0,
    "nan": float("nan"),
    "string": "8",
    "bool": True,
}


def _layout():
    return LayoutSpec(1, (4,), "scalar")


@pytest.mark.parametrize("which", sorted(SOLVERS))
@pytest.mark.parametrize("case", sorted(UNALLOCATABLE))
def test_unallocatable_restart_is_refused_before_allocation(taichi_suite_init, which, case):
    taichi_suite_init()
    cls = SOLVERS[which]
    with pytest.raises(ValueError, match="restart"):
        cls(_layout(), restart=UNALLOCATABLE[case])
    # Nothing was allocated: the fields builder is not left open, so a solver builds now.
    solver = cls(_layout(), restart=4)
    assert solver.restart == 4


@pytest.mark.parametrize("which", sorted(SOLVERS))
@pytest.mark.parametrize("case", ["huge", "above_int32_shape", "zero", "float", "string"])
def test_unallocatable_max_restart_is_refused(taichi_suite_init, which, case):
    taichi_suite_init()
    with pytest.raises(ValueError, match="max_restart"):
        SOLVERS[which](_layout(), restart=4, max_restart=UNALLOCATABLE[case])


@pytest.mark.parametrize("which", sorted(SOLVERS))
def test_no_ceiling_at_100_and_numpy_integers_accepted(taichi_suite_init, which):
    taichi_suite_init()
    solver = SOLVERS[which](_layout(), restart=np.int64(3), max_restart=150)
    assert solver.restart == 3 and isinstance(solver.restart, int)
    assert solver._max_restart == 150


@pytest.mark.parametrize("value", [10**400, MAX_ALLOCATABLE_RESTART + 1])
@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_newton_krylov_krylov_restart_reaches_the_refusal(taichi_suite_init, method, value):
    taichi_suite_init()
    layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
    with pytest.raises(ValueError, match="cannot be allocated"):
        NewtonKrylov(layout, method=method, krylov_restart=value, krylov_maxiter=50)


@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_newton_krylov_krylov_restart_max_is_clamped_not_allocated(taichi_suite_init, method):
    """``krylov_restart_max`` never reaches the inner solver unclamped: NewtonKrylov caps it
    at ``min(100, krylov_maxiter)`` (and at least ``krylov_restart``), so a huge value
    allocates a basis of that cap instead of being refused."""
    taichi_suite_init()
    layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
    solver = NewtonKrylov(
        layout, method=method, krylov_restart=4, krylov_restart_max=10**400, krylov_maxiter=50
    )
    assert solver.krylov_restart_max == 50
    assert solver.linear_solver._max_restart == 50


@pytest.mark.parametrize("option", ["krylov_restart", "krylov_restart_max"])
def test_arc_length_restart_options_reach_the_refusal(taichi_suite_init, option):
    taichi_suite_init()
    layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
    kw = {"krylov_restart": 4, option: MAX_ALLOCATABLE_RESTART + 1}
    with pytest.raises(ValueError, match="cannot be allocated"):
        solver = ArcLengthSolver(layout, method="gmres", **kw)
        u = solver.build_field("u")
        solver.place_fields(u)
        solver.finalize()
