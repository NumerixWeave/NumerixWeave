"""Classical RK4 brick ``rk4_step``: accuracy, state shapes and the return-map guard.

``rk4_step`` is for smooth laws only; a ``mark_return_map``-flagged rhs is refused on
the host (``assert_smooth_rhs``) and at kernel compilation (``ti.static_assert``).
"""

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.rk import (
    assert_smooth_rhs,
    is_return_map,
    mark_return_map,
    rk4_step,
)

_RTOL = 1.0e-3  # loose smoke band; the order test is the rigorous check


# --------------------------------------------------------------------------- #
# Module-scope smooth rhs + kernel drivers (compiled once) + lazy fields
# --------------------------------------------------------------------------- #
@ti.func
def _rhs_linear(y, t, ctx):
    """Smooth linear ODE rhs ``ẏ = ctx·y`` (the RK4 rhs contract, no return map).

    Uniform over scalar and vector state: for a ``ti.f64`` scalar ``ctx`` is the
    rate ``a`` and ``ctx * y`` is ``a·y``; for a ``ti.Vector`` ``ctx`` holds the
    per-component rates and ``ctx * y`` is the element-wise ``aᵢ·yᵢ``. ``t`` is
    part of the contract signature but this autonomous rhs does not use it.
    """
    return ctx * y


@ti.kernel
def _rk4_vector_step(dt: ti.f64, t: ti.f64, rates: ti.template(), state: ti.template()):
    """One vector RK4 step of ``ẏ = rates ⊙ y`` threading ``state[None]``."""
    state[None] = rk4_step(state[None], t, dt, _rhs_linear, rates[None])


@ti.func
def _rhs_cos_t(y, t, ctx):
    """Non-autonomous smooth rhs ``ẏ = cos(t)`` — exercises the RK4 *time* nodes.

    The linear ``ẏ = ctx·y`` rhs is autonomous, so it never reads ``t`` and a wrong
    half-step node (``_RK4_C_MID``) would pass it. This rhs depends only on ``t``
    (``y`` unused, ``ctx`` unused), so the integrated result ``y(T) = y₀ + sin(T)``
    is sensitive to the stage times ``c2 = c3 = ½``, ``c4 = 1``.
    """
    return ti.cos(t)


@ti.kernel
def _rk4_cos_step(dt: ti.f64, t: ti.f64, state: ti.template()):
    """One scalar RK4 step of ``ẏ = cos(t)`` threading ``state[None]`` in place."""
    state[None] = rk4_step(state[None], t, dt, _rhs_cos_t, 0.0)


# A smooth rhs flagged as a return map: feeding it to rk4_step must abort kernel
# compilation. The kernel only compiles when first launched, so import is safe.
@ti.func
def _rhs_marked_return_map(y, t, ctx):
    """A smooth linear rhs flagged as a return map — the compile-time guard target."""
    return ctx * y


mark_return_map(_rhs_marked_return_map)


@ti.kernel
def _rk4_marked_step(dt: ti.f64, t: ti.f64, state: ti.template()):
    """Drive rk4_step with a marked return-map rhs — must fail to compile."""
    state[None] = rk4_step(state[None], t, dt, _rhs_marked_return_map, -0.5)


_FIELDS: dict = {}


def _fields():
    if not _FIELDS:
        _FIELDS["scal"] = ti.field(ti.f64, shape=())
        _FIELDS["vec"] = ti.Vector.field(3, ti.f64, shape=())
        _FIELDS["rates"] = ti.Vector.field(3, ti.f64, shape=())
    return _FIELDS


def _integrate_vector(rates_np, y0_np, dt, nsteps):
    f = _fields()
    f["rates"].from_numpy(np.ascontiguousarray(rates_np, dtype=np.float64).reshape(3))
    f["vec"].from_numpy(np.ascontiguousarray(y0_np, dtype=np.float64).reshape(3))
    for i in range(nsteps):
        _rk4_vector_step(float(dt), float(i * dt), f["rates"], f["vec"])
    return f["vec"].to_numpy().reshape(3)


def _integrate_cos(y0, dt, nsteps):
    """Run ``nsteps`` serial RK4 launches of ``ẏ = cos(t)`` (scalar state)."""
    f = _fields()
    f["scal"][None] = float(y0)
    for i in range(nsteps):
        _rk4_cos_step(float(dt), float(i * dt), f["scal"])
    return float(f["scal"][None])


# Whole serial marches inside one kernel (``serialize=True`` keeps the stateful
# one-step integrator sequential); ``nsteps``/``dt`` are runtime arguments.
@ti.kernel
def _integrate_linear_to_T(a: ti.f64, y0: ti.f64, dt: ti.f64, nsteps: ti.i32) -> ti.f64:
    """Serial RK4 march of ``ẏ = a·y`` from ``t = 0``; returns ``y(T)``, ``T = nsteps·dt``."""
    y = y0
    ti.loop_config(serialize=True)
    for i in range(nsteps):
        y = rk4_step(y, ti.cast(i, ti.f64) * dt, dt, _rhs_linear, a)
    return y


@ti.func
def _rhs_hardening_creep(y, t, ctx):
    """Strain-hardening (primary) creep ``ẏ = C·(ε+ε₀)^(−p)``. ``ctx = [C, ε₀, p]``, ``y = ε``.

    NONLINEAR in the state ``y`` (= ε): the creep rate decays as accumulated strain
    grows. The four RK4 stages evaluate this rhs at DISTINCT intermediate strains
    (``y``, ``y + ½Δt·k1``, ``y + ½Δt·k2``, ``y + Δt·k3``), so the stage nodes and
    weights genuinely enter the answer. Separable (``u = ε+ε₀``, ``u^p du = C dt``) with the closed form
    ``ε(t) = [ (p+1)·C·t + ε₀^(p+1) ]^(1/(p+1)) − ε₀`` (verified numerically in the
    test). ``ε+ε₀ > 0`` throughout, so the fractional power is well-defined.
    """
    C = ctx[0]
    eps0 = ctx[1]
    p = ctx[2]
    return C * ti.pow(y + eps0, -p)


@ti.kernel
def _integrate_hardening_creep(
    C: ti.f64, eps0: ti.f64, p: ti.f64, y0: ti.f64, dt: ti.f64, nsteps: ti.i32
) -> ti.f64:
    """Serial RK4 march of ``ẏ = C·(ε+ε₀)^(−p)``; returns ``ε(T)``, ``T = nsteps·dt``."""
    y = y0
    ctx = ti.Vector([C, eps0, p])
    ti.loop_config(serialize=True)
    for i in range(nsteps):
        y = rk4_step(y, ti.cast(i, ti.f64) * dt, dt, _rhs_hardening_creep, ctx)
    return y


class TestRK4Step:
    """``rk4_step`` on vector and non-autonomous problems."""

    def test_rk4_step_vector_state(self, skip_if_no_taichi):
        """Per-component rates: each component follows its own ``y0_i exp(a_i T)``."""
        rates = np.array([-0.5, 0.3, -1.0])
        y0 = np.array([1.0, 2.0, -1.5])
        dt, nsteps = 0.02, 10
        y_num = _integrate_vector(rates, y0, dt, nsteps)
        np.testing.assert_allclose(y_num, y0 * np.exp(rates * dt * nsteps), rtol=_RTOL)

    def test_rk4_step_nonautonomous_time_nodes(self, skip_if_no_taichi):
        """``y' = cos(t)`` pins the stage times c2 = c3 = 1/2, c4 = 1."""
        y0, dt, nsteps = 1.0, 0.05, 20
        y_num = _integrate_cos(y0, dt, nsteps)
        assert y_num == pytest.approx(y0 + np.sin(dt * nsteps), rel=1.0e-6)


class TestRK4ReturnMapGuard:
    """``rk4_step`` refuses an active-yield return-map rhs on the host and at compile time."""

    def test_mark_and_is_return_map_roundtrip(self):
        def smooth(y, t, ctx):
            return ctx * y

        assert is_return_map(smooth) is False
        assert mark_return_map(smooth) is smooth
        assert is_return_map(smooth) is True

    def test_mark_return_map_fails_loud_on_unmarkable(self):
        with pytest.raises(TypeError, match="cannot flag"):
            mark_return_map(object())

    def test_assert_smooth_rhs_accepts_smooth_and_rejects_return_map(self):
        def smooth(y, t, ctx):
            return ctx * y

        assert assert_smooth_rhs(smooth) is None

        @mark_return_map
        def fake_return_map(y, t, ctx):
            return ctx * y

        with pytest.raises(ValueError, match="active-yield return map"):
            assert_smooth_rhs(fake_return_map)

    def test_static_assert_rejects_marked_rhs_at_compile(self, skip_if_no_taichi):
        f = _fields()
        f["scal"][None] = 2.0
        with pytest.raises(ti.TaichiCompilationError) as excinfo:
            _rk4_marked_step(0.05, 0.0, f["scal"])
        assert "SMOOTH laws only" in str(excinfo.value)


class TestRK4Accuracy:
    """Fourth-order convergence and a nonlinear creep law against its closed form."""

    def test_rk4_order_of_accuracy(self, skip_if_no_taichi):
        """Global error of ``y' = a y`` scales as dt^4: log-log slope in [3.8, 4.2]."""
        a, y0, T = -1.0, 1.0, 2.0
        nsteps_seq = [20, 40, 80, 160]
        dts = np.array([T / n for n in nsteps_seq])
        y_exact = y0 * np.exp(a * T)
        errs = np.array(
            [
                abs(_integrate_linear_to_T(float(a), float(y0), float(dt), int(n)) - y_exact)
                for n, dt in zip(nsteps_seq, dts)
            ]
        )
        # Every level must sit above the f64 floor and below O(1) for the slope to mean anything.
        assert np.all(errs > 1e-13), f"error hit the roundoff floor: {errs}"
        assert np.all(errs < 1e-2), f"error not yet in the asymptotic regime: {errs}"
        slope = float(np.polyfit(np.log(dts), np.log(errs), 1)[0])
        assert 3.8 <= slope <= 4.2, f"RK4 convergence slope {slope:.4f} not in [3.8, 4.2]"

    def test_rk4_creep_analytic_hardening(self, skip_if_no_taichi):
        """Strain-hardening creep ``y' = C (y + eps0)^-p`` matches its closed form at rtol 1e-5."""
        C, eps0, p = 1.0, 1.0, 0.5
        T, nsteps = 1.0, 40
        dt = T / nsteps
        eps_num = _integrate_hardening_creep(C, eps0, p, 0.0, dt, nsteps)
        eps_exact = ((p + 1.0) * C * T + eps0 ** (p + 1.0)) ** (1.0 / (p + 1.0)) - eps0
        assert eps_num == pytest.approx(eps_exact, rel=1.0e-5)
