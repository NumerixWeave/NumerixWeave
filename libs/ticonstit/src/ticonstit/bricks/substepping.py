"""Material-point local substepping: retry a failed return map on ``n`` equal sub-increments.

Entry points: :func:`apply_substepped` (generic over a ``step_fn``),
:func:`j2_substepped`, :class:`SubstepPolicy`. Each attempt restarts from the
pre-step state; ``n`` grows by ``cut_factor`` up to ``max_substeps``. Exhaustion
returns the reverted state with ``converged=False``; strong softening fails this
way by design (the only ``Δλ ≥ 0`` root has a negative flow stress).
"""

import functools
from dataclasses import dataclass

import taichi as ti

from .j2_small_strain import elastic_predictor, j2_newton_return

# Cap on the sub-increment count so n_sub *= cut_factor cannot overflow ti.i32.
_MAX_SUBSTEPS_CAP = 1 << 20


@dataclass(frozen=True)
class SubstepPolicy:
    """Host-side substepping knobs, validated here because the ``@ti.func`` cannot raise.

    Attributes:
        max_substeps: ceiling on the attempted sub-increment count; with
            ``cut_factor = 2`` the counts tried are ``1, 2, 4, …`` up to it.
        cut_factor: growth factor of the sub-increment count on failure (``≥ 2``).
        tol: Newton tolerance (stress units) forwarded to the return map.
    """

    max_substeps: int = 16
    cut_factor: int = 2
    tol: float = 1.0e-4

    def __post_init__(self):
        if self.max_substeps < 1:
            raise ValueError(f"max_substeps must be >= 1, got {self.max_substeps}")
        if self.cut_factor < 2:
            raise ValueError(
                f"cut_factor must be >= 2 for the retry loop to terminate, got {self.cut_factor}"
            )


# step_fn contract for apply_substepped:
#   step_fn(sigma_start, peeq_start, sub_delta_eps, C, mu, Dt, T, yield_scale, law,
#           max_iter, tol, armijo_max_iter, armijo_alpha) -> (sigma_out, peeq_out, converged)


@ti.func
def apply_substepped(
    step_fn: ti.template(),
    sigma_n,
    peeq_n,
    delta_eps,
    C,
    mu,
    Dt,
    T,
    yield_scale,
    law,
    max_iter,
    tol,
    armijo_max_iter,
    armijo_alpha,
    max_substeps,
    cut_factor,
):
    """Apply ``delta_eps`` through ``step_fn`` with bounded substepping.

    Each sub-step advances ``Δε/n`` over ``Dt/n``, so rate-active laws see the
    whole-step strain rate. ``cut_factor`` and ``max_substeps`` are clamped
    in-kernel to ``≥ 2`` and ``[1, 2^20]``.

    Returns:
        ``(sigma_out, peeq_out, n_used, converged)``; on exhaustion the state is
        ``(sigma_n, peeq_n)`` and ``n_used`` is the finest subdivision tried.
    """
    # Clamped here too because the raw func can be called without SubstepPolicy.
    cf = ti.max(cut_factor, 2)
    ms = ti.min(ti.max(max_substeps, 1), _MAX_SUBSTEPS_CAP)

    sigma_out = sigma_n
    peeq_out = peeq_n
    n_used = 1
    converged = False

    n_sub = 1
    while (n_sub <= ms) and (not converged):
        sigma_cur = sigma_n
        peeq_cur = peeq_n
        # see lesson L017 (split Dt with Δε to keep the strain rate)
        sub_deps = delta_eps / ti.cast(n_sub, ti.f64)
        sub_dt = Dt / ti.cast(n_sub, ti.f64)
        all_ok = True

        for _isub in range(n_sub):
            if all_ok:
                sigma_cur, peeq_cur, ok = step_fn(
                    sigma_cur,
                    peeq_cur,
                    sub_deps,
                    C,
                    mu,
                    sub_dt,
                    T,
                    yield_scale,
                    law,
                    max_iter,
                    tol,
                    armijo_max_iter,
                    armijo_alpha,
                )
                all_ok = all_ok and ok

        n_used = n_sub
        if all_ok:
            sigma_out = sigma_cur
            peeq_out = peeq_cur
            converged = True
        else:
            # Test via ms // cf so the growth check itself cannot overflow i32.
            n_sub = n_sub * cf if n_sub <= ms // cf else ms + 1

    return sigma_out, peeq_out, n_used, converged


@functools.cache
def j2_substep_fn(rel_floor: float):
    """One J2 sub-step (predictor + radial return) in the ``step_fn`` contract, for one
    compile-time ``rel_floor`` of :func:`j2_newton_return`."""

    @ti.func
    def step(
        sigma_start,
        peeq_start,
        sub_delta_eps,
        C,
        mu,
        Dt,
        T,
        yield_scale,
        law,
        max_iter,
        tol,
        armijo_max_iter,
        armijo_alpha,
    ):
        sigma_tr, sigma_eq_tr, s_tr = elastic_predictor(sigma_start, C, sub_delta_eps)
        _dl, sigma_out, peeq_out, converged = j2_newton_return(
            sigma_tr,
            sigma_eq_tr,
            s_tr,
            C,
            mu,
            peeq_start,
            Dt,
            T,
            yield_scale,
            law,
            max_iter,
            tol,
            armijo_max_iter,
            armijo_alpha,
            rel_floor,
        )
        return sigma_out, peeq_out, converged

    return step


@ti.func
def j2_substepped(
    sigma_n,
    delta_eps,
    peeq_n,
    Dt,
    T,
    yield_scale,
    law,
    C,
    mu,
    max_iter,
    tol,
    armijo_max_iter,
    armijo_alpha,
    max_substeps,
    cut_factor,
):
    """Small-strain J2 return with local substepping; returns ``(sigma_out, peeq_out, n_used, converged)``.

    The return stops at the absolute ``tol`` alone; ``J2RadialReturnBehaviour`` adds the
    precision floor of its working dtype through :func:`j2_substep_fn`.
    """
    return apply_substepped(
        ti.static(j2_substep_fn(0.0)),
        sigma_n,
        peeq_n,
        delta_eps,
        C,
        mu,
        Dt,
        T,
        yield_scale,
        law,
        max_iter,
        tol,
        armijo_max_iter,
        armijo_alpha,
        max_substeps,
        cut_factor,
    )
