"""MultiSurfJ2IsoFlow: coupled return map for parallel isotropic Mises flows (``Nf ≤ 4``).

Entry points: :func:`multiflow_return`, :func:`assemble_multiflow_residual`, the
:class:`FlowLaw` protocol and the flows :class:`J2MisesFlow`, :class:`NortonCreepFlow`.
All flows share one stress, ``σeq = σeq_tr − 3μ·Σ_b Δλ_b``, so the Jacobian has
``−3μ`` off-diagonal coupling; ``Nf = 1`` reproduces ``j2_newton_return``.
"""

from typing import Protocol, runtime_checkable

import taichi as ti

from .implicit_local import jacobian_is_singular
from .j2_small_strain import elastic_predictor


@runtime_checkable
class FlowLaw(Protocol):
    """One isotropic Mises mechanism composed by :func:`assemble_multiflow_residual`.

    ``flow_direction`` is the scalar ``∂f_a/∂σeq``, not a tensor: the deviatoric
    normal ``n̂ = 3/2·s/σeq`` is shared by all flows and built once by the driver.
    """

    def yield_residual(self, sigma_eq, dlam, p_n, T, Dt):
        """Per-flow consistency residual ``f_a(σeq, Δλ_a, p_a_n, T, Δt)``."""
        ...

    def flow_direction(self, sigma_eq, dlam, p_n, T, Dt):
        """``∂f_a/∂σeq`` — coupling to the shared von Mises equivalent stress."""
        ...

    def hardening_rate(self, sigma_eq, dlam, p_n, T, Dt):
        """``∂f_a/∂Δλ_a`` — the flow's own (diagonal) hardening slope."""
        ...

    def static_yield(self, p_n, T):
        """Rate-free trial threshold and slope ``(R_a·Q_a, dR_a)`` at ``edot = 0``."""
        ...


@ti.data_oriented
class J2MisesFlow:
    """J2 Mises flow ``f = σeq − R(p_n+Δλ)·H(Δλ/Δt)·Q(T)`` over a plasticity carrier.

    ``law`` exposes ``eval_components(peeq, edot, T, yield_scale)``; ``yield_scale``
    is fixed at 1.
    """

    def __init__(self, law):
        self.law = law

    @ti.func
    def yield_residual(self, sigma_eq, dlam, p_n, T, Dt):
        """``f = σeq − R(p_n+Δλ)·H(Δλ/Δt)·Q(T)``; the ``−3μ·Δλ`` shrink lives in the shared ``σeq``.

        The hardening argument is floored at 0: the active-set solve may drive
        ``Δλ < −p_n``, where a ``ti.pow(base<0, n<1)`` law would return NaN. The
        unclamped negative ``Δλ`` still reaches the deactivation test.
        """
        edot = dlam / Dt
        peeq = ti.max(p_n + dlam, 0.0)
        R, rate, thermal, _dR, _drate, _dth = self.law.eval_components(peeq, edot, T, 1.0)
        return sigma_eq - R * rate * thermal

    @ti.func
    def flow_direction(self, sigma_eq, dlam, p_n, T, Dt):
        """``∂f/∂σeq ≡ 1`` for an associated Mises flow."""
        return 1.0

    @ti.func
    def hardening_rate(self, sigma_eq, dlam, p_n, T, Dt):
        """``∂f/∂Δλ = −(dR·H + R·(dH/dedot)/Δt)·Q``, the exact slope (``edot = Δλ/Δt``).

        Uses the same floored argument as :meth:`yield_residual`; in the floored
        region the slope is inconsistent, which is harmless because such a flow is
        only read for the sign of ``Δλ``.
        """
        edot = dlam / Dt
        peeq = ti.max(p_n + dlam, 0.0)
        R, rate, thermal, dR, drate, _dth = self.law.eval_components(peeq, edot, T, 1.0)
        return -(dR * rate * thermal + R * (drate / Dt) * thermal)

    @ti.func
    def static_yield(self, p_n, T):
        """Rate-free gate and seed slope ``(R0·Q0, dR0)``; ``H(edot=0)`` is excluded."""
        peeq = ti.max(p_n, 0.0)
        R0, _rate0, thermal0, dR0, _drate0, _dth0 = self.law.eval_components(peeq, 0.0, T, 1.0)
        return R0 * thermal0, dR0


@ti.data_oriented
class NortonCreepFlow:
    """Norton creep flow ``ε̇ = A·σeq^n`` in stress form ``f_c = σeq − (B·Δλ_c)^(1/n)``, ``B = 1/(Δt·A)``.

    The stress form keeps both rows of a coupled plasticity+creep system in stress
    units; the strain form ``Δλ_c − Δt·A·σeq^n`` has the same root but is badly
    row-scaled. Creep has no yield threshold, so :meth:`static_yield` returns
    ``(0, seed_slope)``; a large ``seed_slope`` seeds ``Δλ_c ≈ 0``, since seeding at
    the trial creep rate overshoots for a stiff exponent.
    """

    def __init__(self, A, n, seed_slope):
        self.A = float(A)
        self.n = float(n)
        self.inv_n = 1.0 / float(n)
        self.seed_slope = float(seed_slope)

    @ti.func
    def yield_residual(self, sigma_eq, dlam, p_n, T, Dt):
        """``f_c = σeq − (B·Δλ_c)^(1/n)``; the base is floored at 0 to keep ``ti.pow`` finite."""
        B = 1.0 / (Dt * self.A)
        base = ti.max(B * dlam, 0.0)
        return sigma_eq - ti.pow(base, self.inv_n)

    @ti.func
    def flow_direction(self, sigma_eq, dlam, p_n, T, Dt):
        """``∂f_c/∂σeq ≡ 1``."""
        return 1.0

    @ti.func
    def hardening_rate(self, sigma_eq, dlam, p_n, T, Dt):
        """``∂f_c/∂Δλ_c = −(1/n)·B·(B·Δλ_c)^(1/n−1)``, set to 0 for ``Δλ_c ≤ 0``."""
        B = 1.0 / (Dt * self.A)
        base = B * dlam
        arg = ti.max(base, 1e-30)  # keep ti.pow in-domain; value discarded when base<=0
        slope = -self.inv_n * B * ti.pow(arg, self.inv_n - 1.0)
        return ti.select(base > 0.0, slope, 0.0)

    @ti.func
    def static_yield(self, p_n, T):
        """``(0, seed_slope)``: creep is active whenever loaded."""
        return 0.0, self.seed_slope


@ti.func
def assemble_multiflow_residual(dY, flows, sigma_eq_tr, mu, peeq_n, T, Dt, active):
    """Active-masked coupled residual ``F(ΔY)`` and exact Jacobian ``∂F/∂ΔY``; returns ``(F, J)``.

    With mask ``m`` (0.0/1.0 per flow) and ``σeq = σeq_tr − 3μ·Σ_b m_b·Δλ_b``:
    active rows are ``F_a = f_a`` with ``J_ab = (∂f_a/∂σeq)·(−3μ·m_b) + δ_ab·∂f_a/∂Δλ_a``;
    inactive rows are the identity ``F_a = Δλ_a``, pinning ``Δλ_a = 0``. Rows are
    blended branchlessly; an all-ones mask gives the plain coupled system.

    Args:
        flows: compile-time tuple of ``Nf`` :class:`FlowLaw` objects.
        peeq_n, dY, active: ``ti.Vector`` of length ``Nf``.
    """
    nf = ti.static(len(flows))
    F = ti.Vector.zero(ti.f64, nf)
    J = ti.Matrix.zero(ti.f64, nf, nf)

    dlam_sum = 0.0
    for b in ti.static(range(nf)):
        dlam_sum += active[b] * dY[b]
    sigma_eq = sigma_eq_tr - 3.0 * mu * dlam_sum

    dsigeq_ddlam = -3.0 * mu

    for a in ti.static(range(nf)):
        m_a = active[a]
        f_a = flows[a].yield_residual(sigma_eq, dY[a], peeq_n[a], T, Dt)
        dfa_dseq = flows[a].flow_direction(sigma_eq, dY[a], peeq_n[a], T, Dt)
        dfa_ddlam = flows[a].hardening_rate(sigma_eq, dY[a], peeq_n[a], T, Dt)
        F[a] = m_a * f_a + (1.0 - m_a) * dY[a]
        for b in ti.static(range(nf)):
            coupled = dfa_dseq * dsigeq_ddlam * active[b]
            ident = 1.0 if a == b else 0.0  # a, b are compile-time indices
            J[a, b] = m_a * coupled + (1.0 - m_a) * ident
        J[a, a] = J[a, a] + m_a * dfa_ddlam

    return F, J


@ti.func
def _multiflow_newton(
    dY0,
    flows,
    sigma_eq_tr,
    mu,
    peeq_n,
    T,
    Dt,
    active,
    tol,
    max_iter,
    ls_max_iter,
    ls_alpha,
):
    """Masked coupled Newton on ``ΔY``; returns ``(dY, res_norm, converged, iters)``.

    Same loop as ``newton_system``, but ``F``/``J`` are assembled inline because
    ``newton_system``'s ``residual_fn(x)`` cannot receive the compile-time flow
    tuple or per-point trial state without racy module-level scratch. ``tol`` is
    absolute, in stress units, on ``‖F‖``.
    """
    dY = dY0

    F, J = assemble_multiflow_residual(dY, flows, sigma_eq_tr, mu, peeq_n, T, Dt, active)
    res_norm = ti.sqrt(F.dot(F))
    converged = res_norm < tol
    iters = 0

    # The `if` skips the loop for a converged seed and keeps the range-for off the
    # kernel's outermost (parallel) level, where Taichi forbids `break`.
    if not converged:
        for _itr in range(max_iter):
            iters += 1

            # Row-equilibrated guard: a creep row ~1e-3 next to a stress row ~1e11
            # must not count as singular. Solve stays on the original J.
            if jacobian_is_singular(J):
                break

            dx = -(J.inverse() @ F)

            alpha = 1.0
            for _a in range(ls_max_iter):
                dY_try = dY + alpha * dx
                F_try, _J_try = assemble_multiflow_residual(
                    dY_try, flows, sigma_eq_tr, mu, peeq_n, T, Dt, active
                )
                if ti.sqrt(F_try.dot(F_try)) <= res_norm * (1.0 - ls_alpha * alpha):
                    break
                alpha = 0.5 * alpha

            dY = dY + alpha * dx

            F, J = assemble_multiflow_residual(dY, flows, sigma_eq_tr, mu, peeq_n, T, Dt, active)
            res_norm = ti.sqrt(F.dot(F))
            if res_norm < tol:
                converged = True
                break

    return dY, res_norm, converged, iters


@ti.func
def multiflow_return(
    sigma_n,
    delta_eps,
    peeq_n,
    flows,
    C,
    mu,
    Dt,
    T,
    tol,
    max_iter,
    ls_max_iter,
    ls_alpha,
):
    """Coupled multi-flow return map over the increment ``Δε`` with an active-set loop.

    A flow starts active when its rate-free overstress ``σeq_tr − R_a0·Q_a0 ≥ tol``
    and is dropped when its solved ``Δλ_a < 0``; the set settles in ``≤ Nf``
    passes. Then ``σ = σ_tr − (Σ_a Δλ_a)·C·n̂`` and ``p_a = p_a_n + Δλ_a``. On
    non-convergence the last iterate is applied and ``converged=False``.

    Args:
        peeq_n: per-flow accumulated plastic strain, ``ti.Vector`` of length ``Nf``.
        flows: compile-time tuple of ``Nf ≤ 4`` :class:`FlowLaw` objects.
        tol: absolute tolerance in stress units on ``‖F‖`` and on the activity
            gate; a dimensionless value such as ``1e-10`` never converges.

    Returns:
        ``(sigma_updated, peeq_updated, dlam, converged)``; ``converged`` is
        ``True`` for an elastic step.
    """
    nf = ti.static(len(flows))

    sigma_tr, sigma_eq_tr, s_tr = elastic_predictor(sigma_n, C, delta_eps)

    dlam = ti.Vector.zero(ti.f64, nf)
    sigma_updated = sigma_tr
    peeq_updated = peeq_n
    converged = True

    dY0 = ti.Vector.zero(ti.f64, nf)
    active = ti.Vector.zero(ti.f64, nf)
    n_active = 0
    for a in ti.static(range(nf)):
        threshold, slope = flows[a].static_yield(peeq_n[a], T)
        f_a0 = sigma_eq_tr - threshold
        active[a] = ti.cast(f_a0 >= tol, ti.f64)
        n_active += ti.cast(f_a0 >= tol, ti.i32)
        seed_denom = 3.0 * mu + slope
        if ti.abs(seed_denom) >= 1e-12 * (3.0 * mu):
            dY0[a] = ti.max(0.0, f_a0 / seed_denom)

    dY = ti.Vector.zero(ti.f64, nf)
    if n_active >= 1:
        # Nested under the `if`, so this is a serial loop; each pass drops ≥ 1 flow.
        settled = False
        for _pass in range(nf):
            if not settled:
                seed = ti.Vector.zero(ti.f64, nf)
                for a in ti.static(range(nf)):
                    seed[a] = active[a] * dY0[a]

                # A single pass's flag is not trusted: an all-inactive pass
                # converges trivially. Convergence is judged after the loop.
                dY, _res_norm, _conv, _iters = _multiflow_newton(
                    seed,
                    flows,
                    sigma_eq_tr,
                    mu,
                    peeq_n,
                    T,
                    Dt,
                    active,
                    tol,
                    max_iter,
                    ls_max_iter,
                    ls_alpha,
                )

                changed = 0
                for a in ti.static(range(nf)):
                    keep = ti.cast(dY[a] >= 0.0, ti.f64)
                    nm = active[a] * keep
                    changed += ti.cast(nm != active[a], ti.i32)
                    active[a] = nm
                settled = changed == 0

        for a in ti.static(range(nf)):
            dY[a] = active[a] * dY[a]
        dlam = dY

        # Converged only if the final masked residual is finite and < tol, every
        # Δλ is finite, and the active set is non-empty (an emptied set on a
        # yielding trial is a failure, not an elastic step). |x| < 1e300 rejects
        # NaN and ±Inf; an x == x test folds to true under fast_math.
        F_fin, _J_fin = assemble_multiflow_residual(
            dY, flows, sigma_eq_tr, mu, peeq_n, T, Dt, active
        )
        res_fin = ti.sqrt(F_fin.dot(F_fin))
        res_ok = ti.cast(ti.abs(res_fin) < 1e300, ti.i32) * ti.cast(res_fin < tol, ti.i32)
        n_active_fin = 0
        dY_finite = 1
        for a in ti.static(range(nf)):
            n_active_fin += ti.cast(active[a] > 0.5, ti.i32)
            dY_finite *= ti.cast(ti.abs(dY[a]) < 1e300, ti.i32)
        converged = (res_ok * dY_finite * ti.cast(n_active_fin >= 1, ti.i32)) == 1

        sigma_eq_tr_safe = ti.max(sigma_eq_tr, 1e-30)
        normal = 1.5 * s_tr / sigma_eq_tr_safe
        dlam_sum = 0.0
        for a in ti.static(range(nf)):
            dlam_sum += dY[a]
        sigma_updated = sigma_tr - dlam_sum * (C @ normal)
        peeq_updated = peeq_n + dY

    return sigma_updated, peeq_updated, dlam, converged
