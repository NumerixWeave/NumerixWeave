"""Linear conjugate gradients as the oracle of Fletcher-Reeves on a quadratic function.

For ``f(x) = 0.5 x.A x - b.x`` with ``A`` symmetric and positive definite, Fletcher-Reeves with
the exact step along each direction is the linear conjugate gradient method. A restart of one is
a restart of the other.
"""

import numpy as np


def conjugate_gradients(a, b, x, *, restart, tol, max_iters):
    """The iterates of linear CG from ``x``, restarted every ``restart`` steps, until the
    residual norm is below ``tol``."""
    x, iterates = np.array(x, dtype=np.float64), []
    r = b - a @ x
    p, rr_old = np.zeros_like(r), 1.0
    for k in range(max_iters):
        rr = r @ r
        p = r if k % restart == 0 else r + rr / rr_old * p
        step = rr / (p @ a @ p)
        x = x + step * p
        r = r - step * (a @ p)
        rr_old = rr
        iterates.append(x)
        if np.linalg.norm(r) < tol:
            break
    return iterates


def take_exact_steps(solver, a, gather):
    """Replace the line search of an ``FRNCGOptimizer`` by the exact step for the matrix ``a``.

    ``gather(field)`` is the global array of a field. Returns the list that the iterates are
    appended to.
    """
    iterates = []

    def exact(f0, slope):
        d = gather(solver.d)
        alpha = -slope / float(d @ a @ d)
        solver._compose_trial(solver.x_trial, solver.x, solver.d, alpha)
        iterates.append(gather(solver.x_trial))
        f_new = f0 + 0.5 * alpha * slope
        return {"alpha": alpha, "f_new": f_new, "accepted": True, "ls_iters": 1}

    solver._armijo_line_search = exact
    return iterates
