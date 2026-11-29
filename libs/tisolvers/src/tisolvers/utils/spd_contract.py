"""Fixed-SPD preconditioner contract and Chebyshev recurrence coefficients.

Entry points: :class:`SPDContract`, :func:`qualify_spd_action`,
:class:`DeclaredSPDAction`, :func:`chebyshev_coefficients`. Plain Python with
no tisolvers imports, so both ``linear`` and ``eigen`` can use it.
"""

from dataclasses import dataclass


class SPDQualificationError(ValueError):
    """The action is not a qualified fixed symmetric positive-definite linear map."""


@dataclass(frozen=True)
class SPDContract:
    """What an action declares about itself; checked by :func:`qualify_spd_action`.

    ``fixed`` means the same map on every call of a solve; ``symmetric`` and
    ``positive_definite`` refer to the Euclidean coordinates.
    """

    name: str
    fixed: bool = True
    linear: bool = True
    symmetric: bool = True
    positive_definite: bool = True


def qualify_spd_action(action, block=False):
    """Return the action's ``apply`` (or ``apply_block`` when ``block``) if it declares a fixed SPD contract.

    Raises :class:`SPDQualificationError` for undeclared callables, solver
    objects, variable or nonlinear inner solves, and indefinite or nonsymmetric
    inverses.
    """
    contract = getattr(action, "spd_contract", None)
    if contract is None:
        if hasattr(action, "solve"):
            raise SPDQualificationError(
                "a solver object is not a preconditioner action: an inner solve to a "
                "tolerance (or for a fixed number of Krylov steps) is a nonlinear map of "
                "the residual and is not a fixed SPD LOBPCG preconditioner"
            )
        raise SPDQualificationError(
            "unqualified preconditioner action: use JacobiPreconditioner or "
            "ChebyshevPreconditioner, or wrap a caller-qualified fixed SPD kernel in "
            "DeclaredSPDAction"
        )
    if not isinstance(contract, SPDContract):
        raise SPDQualificationError("spd_contract must be an SPDContract")
    if not contract.fixed or not contract.linear:
        raise SPDQualificationError(
            f"{contract.name}: a variable or nonlinear inner solve (tolerance-terminated "
            "or fixed-iteration CG/MINRES/GMRES, whose step lengths depend on the "
            "residual) is not a fixed SPD action; flexible preconditioning is a "
            "different LOBPCG contract and is not supported"
        )
    if not contract.symmetric or not contract.positive_definite:
        raise SPDQualificationError(
            f"{contract.name}: an indefinite or nonsymmetric inverse (for example the "
            "exact inverse of an indefinite operator, or a shift-invert action) is not "
            "an SPD residual preconditioner"
        )
    if block:
        if not getattr(action, "supports_block", True):
            raise SPDQualificationError(
                f"{contract.name}: no block form; construct it with block_columns"
            )
        apply_block = getattr(action, "apply_block", None)
        if apply_block is not None:
            if not callable(apply_block):
                raise SPDQualificationError(f"{contract.name}: apply_block is not callable")
            return apply_block
    apply = getattr(action, "apply", None)
    if not callable(apply):
        raise SPDQualificationError(f"{contract.name}: action has no callable apply(out, inp)")
    return apply


def attach_spd_preconditioner(solver, action, *, block=False):
    """Qualify ``action`` and install it with ``solver.set_preconditioner(..., spd=True)``."""
    qualify_spd_action(action, block=block)
    solver.set_preconditioner(action, spd=True, block=block)
    return action


class DeclaredSPDAction:
    """A caller-qualified ``apply(out, inp)`` kernel admitted as a fixed SPD action.

    Records the caller's assertion only; qualify the kernel first.
    """

    operator_applications_per_apply = 0

    def __init__(self, apply, name="declared"):
        if not callable(apply):
            raise ValueError("DeclaredSPDAction needs a callable apply(out, inp)")
        self.apply = apply
        self.spd_contract = SPDContract(str(name))


def chebyshev_coefficients(alpha: float, beta: float, degree: int) -> tuple:
    """``(a_i, b_i)`` (step length, momentum) of preconditioned Chebyshev on ``[alpha, beta]``.

    Zero initial iterate, so the sweep is a fixed polynomial in the right-hand side.
    """
    d = 0.5 * (beta + alpha)
    c = 0.5 * (beta - alpha)
    out = []
    a_prev = 0.0
    for i in range(int(degree)):
        if i == 0:
            b = 0.0
            a = 1.0 / d
        else:
            b = (c * a_prev * 0.5) ** 2
            a = 1.0 / (d - b / a_prev)
        out.append((float(a), float(b)))
        a_prev = a
    return tuple(out)
