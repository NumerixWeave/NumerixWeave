"""Shared rules for a sparse direct inner solver inside the nonlinear solvers.

A direct inner solver (:class:`~tisolvers.linear.SparseDirectSolver`, recognised by its class
attribute ``IS_DIRECT``) is injected through ``linear_solver=``: the nonlinear solvers cannot
build one themselves, because its matrix comes from an application's CSR provider. With one:

* the factorisation is refreshed once after every tangent assembly and shared by every
  solve on that tangent;
* any nonzero ``info`` is a failed inner solve whose output is never used;
* there is no preconditioner, and the Krylov-only knobs (restart, its escalation, the
  iteration cap, the stall ratio) do not apply.
"""

from typing import Any

#: ``method`` value that names an injected direct inner solver.
DIRECT_METHOD = "direct"


def is_direct_solver(linear_solver: Any) -> bool:
    """True for an inner solver that declares itself direct (``IS_DIRECT``)."""
    return bool(getattr(type(linear_solver), "IS_DIRECT", False))


def check_direct_inner(owner: str, method: str, linear_solver: Any, preconditioner: Any) -> bool:
    """Validate the method / inner solver / preconditioner combination; return whether it is direct.

    Raises:
        ValueError: ``method='direct'`` without an injected direct solver, or a direct solver
            with a preconditioner.
    """
    direct = linear_solver is not None and is_direct_solver(linear_solver)
    if method == DIRECT_METHOD and not direct:
        raise ValueError(
            f"{owner}: method='direct' needs linear_solver=SparseDirectSolver(...) with a "
            "csr_provider; the nonlinear solver cannot build the matrix itself"
        )
    if direct:
        refuse_direct_preconditioner(owner, preconditioner)
    return direct


def refuse_direct_preconditioner(owner: str, preconditioner: Any) -> None:
    """Raise if a preconditioner is attached to a direct inner solve (it would be ignored)."""
    if preconditioner is not None:
        raise ValueError(
            f"{owner}: a direct inner solver takes no preconditioner; got "
            f"{type(preconditioner).__name__}. Pass preconditioner=None."
        )
