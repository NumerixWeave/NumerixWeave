"""Incremental dissipation of the bilinear / B-K cohesive law (``CohesiveLaw.dissipation``)."""

import math

import numpy as np
import pytest
import taichi as ti


def _params(**over):
    p = {
        "sigma_n": 30.0e6,
        "sigma_s": 60.0e6,
        "G_Ic": 280.0,
        "G_IIc": 800.0,
        "K_n": 1.0e14,
        "K_s": 1.0e14,
        "bk_eta": 1.45,
        "eta_visc": 0.0,
    }
    p.update(over)
    return p


def _law(law_kind="bk", **over):
    from ticonstit.Cohesive import CohesiveLaw

    return CohesiveLaw(_params(**over), law_kind=law_kind, ti_type=ti.f64)


_CAP = 20000


def _batch(law):
    """``run(dn, ds, d0, ..., start_n, start_s) -> dict`` of ``dissipation`` and ``update`` per
    sample (one launch), and ``run.walk(path) -> (total, m per step, final damage)`` with the
    damage and the start opening threaded step to step (one serial launch). Kernels compile
    once per law."""
    from ticonstit.Cohesive import CohesiveInput

    f_in = ti.field(ti.f64, shape=(_CAP, 5))
    f_out = ti.field(ti.f64, shape=(_CAP, 7))

    @ti.func
    def _eval(i, d0, dt, eta, n0, s0):
        inp = CohesiveInput(
            delta_n=f_in[i, 0], delta_s=f_in[i, 1], delta_max_in=0.0, damage_in=d0, dt=dt, eta=eta
        )
        r = law.dissipation(inp, n0, s0)
        u = law.update(inp)
        f_out[i, 0] = r.m
        f_out[i, 1] = r.dm_dn
        f_out[i, 2] = r.dm_ds
        f_out[i, 3] = r.damage_out
        f_out[i, 4] = u.damage_out
        f_out[i, 5] = r.dm_dstart_n
        f_out[i, 6] = r.dm_dstart_s
        return r.damage_out

    @ti.kernel
    def k_batch(n: ti.i32, dt: ti.f64, eta: ti.f64):
        for i in range(n):
            _eval(i, f_in[i, 2], dt, eta, f_in[i, 3], f_in[i, 4])

    @ti.kernel
    def k_walk(n: ti.i32, dt: ti.f64):
        ti.loop_config(serialize=True)
        d = ti.f64(0.0)
        n0 = ti.f64(0.0)
        s0 = ti.f64(0.0)
        for i in range(n):
            d = _eval(i, d, dt, ti.f64(0.0), n0, s0)
            n0 = f_in[i, 0]
            s0 = f_in[i, 1]

    def _load(dn, ds, d0, start_n=0.0, start_s=0.0):
        dn = np.asarray(dn, np.float64).ravel()
        n = dn.size
        assert n <= _CAP
        buf = np.zeros((_CAP, 5))
        buf[:n, 0] = dn
        for column, value in ((1, ds), (2, d0), (3, start_n), (4, start_s)):
            buf[:n, column] = np.broadcast_to(np.asarray(value, np.float64).ravel(), (n,))
        f_in.from_numpy(buf)
        return n

    def _read(n):
        o = f_out.to_numpy()[:n]
        return {
            "m": o[:, 0],
            "dm_dn": o[:, 1],
            "dm_ds": o[:, 2],
            "d": o[:, 3],
            "d_update": o[:, 4],
            "dm_dstart_n": o[:, 5],
            "dm_dstart_s": o[:, 6],
        }

    def run(dn, ds, d0, dt=1.0, eta=0.0, start_n=0.0, start_s=0.0):
        n = _load(dn, ds, d0, start_n, start_s)
        k_batch(n, dt, eta)
        return _read(n)

    def walk(path, dt=1.0):
        path = np.asarray(path, np.float64)
        n = _load(path[:, 0], path[:, 1], 0.0)
        k_walk(n, dt)
        r = _read(n)
        _batch.last = r
        return float(r["m"].sum()), r["m"], float(r["d"][-1])

    run.walk = walk
    return run


def _walk(run, path):
    return run.walk(path)


def _gc(p, B, law_kind="bk"):
    w = B ** p["bk_eta"] if law_kind == "bk" else B
    return p["G_Ic"] * (1 - w) + p["G_IIc"] * w


def _delta_f(p, B, law_kind="bk"):
    dn0, ds0 = p["sigma_n"] / p["K_n"], p["sigma_s"] / p["K_s"]
    A = (1 - B) / dn0**2 + B / ds0**2
    K_eff = (1 - B) * p["K_n"] + B * p["K_s"]
    return 2 * _gc(p, B, law_kind) * math.sqrt(A) / K_eff, 1 / math.sqrt(A)


@pytest.fixture(autouse=True)
def _ti(bit_identity_init_kwargs):
    ti.init(arch=ti.cpu, default_fp=ti.f64, **bit_identity_init_kwargs)
    yield
    ti.reset()


# ----------------------------------------------------------------------------- consistency


@pytest.mark.parametrize("law_kind", ["bk", "bilinear"])
def test_trial_damage_is_the_damage_of_update_bit_for_bit(law_kind):
    run = _batch(_law(law_kind))
    rng = np.random.default_rng(0)
    n = 4000
    dn = rng.uniform(-2e-6, 2e-5, n)
    ds = rng.uniform(0.0, 3e-5, n)
    ds[:200] = 0.0
    dn[200:400] = 0.0
    d0 = np.where(rng.random(n) < 0.5, 0.0, rng.random(n))
    r = run(dn, ds, d0)
    assert np.array_equal(r["d"], r["d_update"])
    assert (r["m"] >= 0.0).all()
    frozen = r["d"] <= d0
    assert (
        (r["m"][frozen] == 0.0).all()
        and (r["dm_dn"][frozen] == 0.0).all()
        and (r["dm_ds"][frozen] == 0.0).all()
    )
    assert (r["m"][~frozen] > 0.0).all()


# ----------------------------------------------------------------------------- pure modes


@pytest.mark.parametrize("mode", ["I", "II"])
@pytest.mark.parametrize("n_steps", [1, 2, 3, 7, 40, 333])
def test_complete_pure_mode_separation_dissipates_the_toughness_for_any_step(mode, n_steps):
    """The rule is exact at fixed mixity: any number of equal steps from 0 to past the final
    opening (onset and saturation inside steps) dissipates G_Ic / G_IIc to rounding."""
    p = _params()
    law = _law()
    run = _batch(law)
    B = 0.0 if mode == "I" else 1.0
    delta_f, _ = _delta_f(p, B)
    x = np.linspace(0.0, 1.3 * delta_f, n_steps + 1)[1:]
    path = np.stack([x, 0 * x], 1) if mode == "I" else np.stack([0 * x, x], 1)
    total, _, d_end = _walk(run, path)
    G = p["G_Ic"] if mode == "I" else p["G_IIc"]
    assert d_end == 1.0
    assert total == pytest.approx(G, rel=1e-12)


def test_backward_endpoint_rule_is_first_order_and_the_implemented_rule_exact():
    """The plan's backward-endpoint rule ``Y_1 (d_1 - d_0)`` converges at first order in the step
    (measured on the same damage sequence); the implemented rule has no step error."""
    p = _params()
    run = _batch(_law())
    delta_f, _ = _delta_f(p, 0.0)
    errs_bw, errs_impl = [], []
    for n in (40, 80, 160, 320, 640):
        x = np.linspace(0.0, delta_f, n + 1)[
            1:
        ]  # end at the final opening: no saturation overshoot
        d0 = np.concatenate([[0.0], run(x, 0 * x, 0 * x)["d"][:-1]])
        r = run(x, 0 * x, d0)
        Y1 = 0.5 * p["K_n"] * x * x
        errs_bw.append(abs((Y1 * (r["d"] - d0)).sum() - p["G_Ic"]) / p["G_Ic"])
        errs_impl.append(abs(r["m"].sum() - p["G_Ic"]) / p["G_Ic"])
    orders = np.log2(np.array(errs_bw[:-1]) / np.array(errs_bw[1:]))
    assert np.all((orders > 0.85) & (orders < 1.25)), orders
    assert max(errs_impl) < 5e-12


@pytest.mark.parametrize("law_kind", ["bk", "bilinear"])
@pytest.mark.parametrize("B", [0.2, 0.5, 0.9])
def test_proportional_mixed_mode_separation_dissipates_gc_of_the_mixity(law_kind, B):
    p = _params()
    run = _batch(_law(law_kind))
    delta_f, _ = _delta_f(p, B, law_kind)
    t = np.linspace(0.0, 1.1 * delta_f, 17)[1:]
    path = np.stack([t * math.sqrt(1 - B), t * math.sqrt(B)], 1)
    total, _, _ = _walk(run, path)
    assert total == pytest.approx(_gc(p, B, law_kind), rel=1e-10)


def test_one_step_across_onset_is_the_exact_partial_integral():
    """From below onset to inside the softening line in one step: ``1/2 K rho delta_0 (x - delta_0)``."""
    p = _params()
    run = _batch(_law())
    delta_f, delta_0 = _delta_f(p, 0.0)
    rho = 1.0 / (1.0 - delta_0 / delta_f)
    for x in (1.5 * delta_0, 0.3 * delta_f, 0.99 * delta_f):
        r = run(np.array([x]), np.array([0.0]), np.array([0.0]))
        assert r["m"][0] == pytest.approx(0.5 * p["K_n"] * rho * delta_0 * (x - delta_0), rel=1e-12)
    # Saturation: from a partly damaged state to past the final opening releases the rest.
    x_a = 0.4 * delta_f
    d_a = rho * (1 - delta_0 / x_a)
    r = run(np.array([2.0 * delta_f]), np.array([0.0]), np.array([d_a]))
    assert r["d"][0] == 1.0
    assert r["m"][0] == pytest.approx(0.5 * p["K_n"] * rho * delta_0 * (delta_f - x_a), rel=1e-11)


# ----------------------------------------------------------------------------- frozen damage


def test_unloading_reloading_and_contact_dissipate_nothing():
    p = _params()
    run = _batch(_law())
    delta_f, _ = _delta_f(p, 0.0)
    x = np.array([0.5 * delta_f])
    d_a = run(x, 0 * x, 0 * x)["d"][0]
    assert 0.0 < d_a < 1.0
    # Unload, reload up to (not past) the damaged state, compress, and open a failed point.
    dn = np.array([0.3 * delta_f, 0.0, 0.5 * delta_f, -1e-6, -1e-6, 2.0 * delta_f])
    ds = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    d0 = np.array([d_a, d_a, d_a, d_a, 0.0, 1.0])
    r = run(dn, ds, d0)
    assert np.array_equal(r["m"], np.zeros(6))
    assert np.array_equal(r["dm_dn"], np.zeros(6)) and np.array_equal(r["dm_ds"], np.zeros(6))
    # A load-unload-reload cycle dissipates the same as monotone opening.
    path = [
        (0.5 * delta_f, 0),
        (0.2 * delta_f, 0),
        (0.0, 0),
        (0.5 * delta_f, 0),
        (1.2 * delta_f, 0),
    ]
    total, ms, _ = _walk(run, np.array(path, dtype=float))
    assert ms[1] == ms[2] == ms[3] == 0.0
    assert total == pytest.approx(p["G_Ic"], rel=1e-12)


# ----------------------------------------------------------------------------- derivative


def _fd_check(run, dn, ds, d0, rel_h=1e-6):
    r = run(dn, ds, d0)
    out = []
    for comp in ("dm_dn", "dm_ds"):
        h = rel_h * np.maximum(np.hypot(dn, ds), 1e-12)
        e = np.array([1.0, 0.0]) if comp == "dm_dn" else np.array([0.0, 1.0])
        rp = run(dn + e[0] * h, ds + e[1] * h, d0)["m"]
        rm = run(dn - e[0] * h, ds - e[1] * h, d0)["m"]
        out.append((r[comp], (rp - rm) / (2 * h)))
    return r, out


@pytest.mark.parametrize("law_kind", ["bk", "bilinear"])
def test_derivative_matches_central_differences_on_smooth_branches(law_kind):
    """Loading points away from the switches: unsaturated and saturated, fresh (d_0 = 0) and with
    a damage committed at another mixity (rotating mixity), with directional differences too."""
    p = _params(K_s=0.6e14)  # unequal stiffnesses: K_eff varies with the mixity
    law = _law(law_kind, K_s=0.6e14)
    run = _batch(law)
    rng = np.random.default_rng(3)
    rows = []
    for _ in range(3000):
        B = rng.uniform(0.05, 0.95)
        delta_f, delta_0 = _delta_f(p, B, law_kind)
        kind = rng.integers(3)
        if kind == 0:  # unsaturated, fresh
            t, d0 = rng.uniform(1.05 * delta_0, 0.95 * delta_f), 0.0
        elif kind == 1:  # unsaturated, damage from another mixity below the trial damage
            t = rng.uniform(0.2 * delta_f, 0.95 * delta_f)
            d_t = (1 - delta_0 / t) / (1 - delta_0 / delta_f)
            d0 = rng.uniform(0.0, 0.9) * d_t
        else:  # saturated
            t, d0 = rng.uniform(1.05 * delta_f, 3 * delta_f), rng.uniform(0.0, 0.95)
        rows.append((t * math.sqrt(1 - B), t * math.sqrt(B), d0))
    dn, ds, d0 = map(np.array, zip(*rows))
    r, checks = _fd_check(run, dn, ds, d0)
    ok = r["d"] > d0
    assert ok.mean() > 0.95
    for analytic, fd in checks:
        scale = np.abs(fd[ok]) + 1e-6 * np.abs(r["m"][ok] / np.hypot(dn[ok], ds[ok]))
        assert np.max(np.abs(analytic[ok] - fd[ok]) / scale) < 2e-4
    # Directional difference along a random direction equals the gradient projection.
    v = rng.normal(size=(dn.size, 2))
    v /= np.linalg.norm(v, axis=1)[:, None]
    h = 1e-6 * np.hypot(dn, ds)
    mp = run(np.maximum(dn + h * v[:, 0], 0), np.abs(ds + h * v[:, 1]), d0)["m"]
    mm = run(np.maximum(dn - h * v[:, 0], 0), np.abs(ds - h * v[:, 1]), d0)["m"]
    proj = r["dm_dn"] * v[:, 0] + r["dm_ds"] * v[:, 1]
    fd = (mp - mm) / (2 * h)
    sel = ok & (dn > 2 * h) & (ds > 2 * h)
    assert (
        np.max(
            np.abs(proj[sel] - fd[sel])
            / (np.abs(fd[sel]) + 1e-6 * r["m"][sel] / np.hypot(dn[sel], ds[sel]))
        )
        < 2e-4
    )


def test_brittle_mixity_dissipates_the_onset_energy():
    """Parameters with no softening branch in mode I (2 G_Ic K_n < sigma_n^2): a step past onset
    releases the elastic energy at onset, with a mixity derivative matching differences."""
    p = _params(G_Ic=2.0, sigma_n=30e6, K_n=1e14)
    with pytest.warns(UserWarning, match="no softening"):
        law = _law(**{k: p[k] for k in ("G_Ic",)})
    run = _batch(law)
    delta_0 = p["sigma_n"] / p["K_n"]
    r = run(np.array([2 * delta_0]), np.array([0.0]), np.array([0.0]))
    assert r["d"][0] == 1.0
    assert r["m"][0] == pytest.approx(0.5 * p["K_n"] * delta_0**2, rel=1e-12)
    # Slightly mixed: derivative against differences in ds.
    dn, ds = np.array([2 * delta_0]), np.array([0.05 * delta_0])
    r, checks = _fd_check(run, dn, ds, np.array([0.3]))
    for analytic, fd in checks:
        assert analytic[0] == pytest.approx(fd[0], rel=1e-4, abs=1e-6 * r["m"][0] / delta_0)


# ----------------------------------------------------------------------------- rotating mixity


def _rotating_path(p, n):
    """Mode I to mode II at constant opening growth: angle 0 -> pi/2 while |delta| -> 1.5 delta_f(II)."""
    delta_f2, _ = _delta_f(p, 1.0)
    s = np.linspace(0.0, 1.0, n + 1)[1:]
    t = 1.5 * delta_f2 * s
    a = 0.5 * math.pi * s
    return np.stack([t * np.cos(a), t * np.sin(a)], 1)


def test_rotating_mixity_converges_under_step_refinement():
    """Under mixity rotating within each step the rule evaluates the step at the trial mixity, an
    approximation that converges as the step shrinks; every step dissipates m >= 0."""
    p = _params()
    run = _batch(_law())
    totals = []
    for n in (25, 50, 100, 200, 400, 1600):
        total, ms, d_end = _walk(run, _rotating_path(p, n))
        assert (ms >= 0).all() and d_end == 1.0
        totals.append(total)
    ref = totals[-1]
    errs = np.abs(np.array(totals[:-1]) - ref)
    orders = np.log2(errs[:-1] / errs[1:])
    assert np.all(errs[1:] < errs[:-1])
    assert np.median(orders) > 0.8, orders
    assert p["G_Ic"] < ref < 1.2 * p["G_IIc"]


def _rotating_reference(p, n_fine):
    """``int Y dd`` along the continuous rotating path, independent of the implementation:
    the damage of the law written out in NumPy (running maximum of the trial damage),
    ``Y = 1/2 (K_n <dn>^2 + K_s ds^2)`` at interval midpoints times the damage increments
    (a Riemann-Stieltjes sum, second order in the interval)."""
    delta_f2, _ = _delta_f(p, 1.0)
    tau = np.linspace(0.0, 1.0, n_fine + 1)
    t = 1.5 * delta_f2 * tau
    a = 0.5 * math.pi * tau
    dn, ds = t * np.cos(a), t * np.sin(a)
    n_pos = np.maximum(dn, 0.0)
    dm = np.hypot(n_pos, ds)
    B = np.divide(ds**2, dm**2, out=np.zeros_like(dm), where=dm > 0)
    dn0, ds0 = p["sigma_n"] / p["K_n"], p["sigma_s"] / p["K_s"]
    A = (1 - B) / dn0**2 + B / ds0**2
    G_c = p["G_Ic"] + (p["G_IIc"] - p["G_Ic"]) * B ** p["bk_eta"]
    K_eff = (1 - B) * p["K_n"] + B * p["K_s"]
    r_f = 2 * G_c * A / K_eff
    assert (r_f > 1).all()
    x = dm * np.sqrt(A)
    with np.errstate(divide="ignore"):
        rho = 1 / (1 - 1 / r_f)
        d_tr = np.where(x <= 1, 0.0, np.where(x < r_f, np.minimum(rho * (1 - 1 / x), 1.0), 1.0))
    d = np.maximum.accumulate(d_tr)
    Y = 0.5 * (p["K_n"] * n_pos**2 + p["K_s"] * ds**2)
    return float(np.sum(0.5 * (Y[1:] + Y[:-1]) * np.diff(d))), float(d[-1])


def test_rotating_mixity_converges_to_an_independent_integral_of_y_dd():
    """The step-wise dissipation under rotating mixity converges at first order to ``int Y dd``
    computed by quadrature of the continuous path, not to a finer run of the same rule."""
    p = _params()
    ref, d_end = _rotating_reference(p, 2_000_000)
    ref2, _ = _rotating_reference(p, 1_000_000)
    assert d_end == 1.0
    assert abs(ref - ref2) <= 1e-9 * ref  # the quadrature is converged
    assert p["G_Ic"] < ref < p["G_IIc"]
    run = _batch(_law())
    ns = (50, 100, 200, 400, 800, 1600)
    errs = np.array([abs(_walk(run, _rotating_path(p, n))[0] - ref) for n in ns])
    orders = np.log2(errs[:-1] / errs[1:])
    assert np.all(errs[1:] < errs[:-1]), errs
    assert np.all((orders > 0.8) & (orders < 1.2)), orders
    assert errs[-1] < 2e-3 * ref


# ----------------------------------------------------------------------------- refusals


def test_supported_laws_and_refusals_by_name():
    from ticonstit.Cohesive import (
        DISSIPATION_UNSUPPORTED_LAWS,
        CohesiveLaw,
        require_incremental_dissipation,
    )

    law = _law()
    assert require_incremental_dissipation(law) is law
    viscous = CohesiveLaw(_params(eta_visc=1.0), law_kind="bk", ti_type=ti.f64)
    assert require_incremental_dissipation(viscous) is viscous
    assert DISSIPATION_UNSUPPORTED_LAWS == ("Chen2021Law", "VariationalInterfaceLaw", "PlaneLaw")
    for name in DISSIPATION_UNSUPPORTED_LAWS:
        with pytest.raises(NotImplementedError, match=name):
            require_incremental_dissipation(type(name, (), {})())
    with pytest.raises(TypeError, match="object"):
        require_incremental_dissipation(object())


@pytest.mark.parametrize("kind", ["bk", "bilinear"])
@pytest.mark.parametrize("dt", [0.4 / 19, 1.0, 7.6], ids=["w05", "w71", "w95"])
def test_viscous_gradient_and_damage(kind, dt):
    """Both local components at fixed history, away from the branch switches."""
    p = _params(K_s=0.6e14, eta_visc=0.4)
    run = _batch(_law(kind, **p))
    for B in (0.0, 0.1, 0.5, 0.9, 1.0 - 1e-6, 1.0):
        xf, x0 = _delta_f(p, B, kind)
        # Each ray holds both the committed damage and the time step fixed.
        ray = np.linspace(0.0, 1.5 * xf, 501)
        m = run(ray * math.sqrt(1 - B), ray * math.sqrt(B), 0.2, dt)["m"]
        assert m[0] == 0 and m[-1] > 0 and np.all(np.diff(m) >= 0)

        # Elastic, two softening points, unloading, saturated target, already failed.
        x = np.array([0.7 * x0, 2 * x0, 7.25 * x0, 2 * x0, 1.2 * xf, 1.2 * xf])
        d0 = np.array([0.0, 0.2, 0.2, 0.8, 0.3, 1.0])
        dn, ds = x * math.sqrt(1 - B), x * math.sqrt(B)
        if B == 1.0:
            dn = -0.1 * x  # pure slip inside contact, away from the normal switch
        r = run(dn, ds, d0, dt)
        assert np.array_equal(r["d"], r["d_update"])
        assert np.all(r["m"] >= 0)
        assert np.array_equal(r["m"] > 0, [False, True, True, False, True, False])
        h = (1e-5 if 0.99 < B < 1 else 2e-6) * x
        errors = []
        for component, en, es in (("dm_dn", h, 0), ("dm_ds", 0, h)):
            plus = run(dn + en, np.abs(ds + es), d0, dt)["m"]
            minus = run(dn - en, np.abs(ds - es), d0, dt)["m"]
            fd = (plus - minus) / (2 * h)
            # The floor bounds the rounding of the central difference, about eps |m| / h. With
            # |m| below max|slope| x on these rays and h = 2e-6 x it is at most eps / 2e-6 =
            # 1.1e-10 times the largest slope of the row. It matters only at the saturated
            # point, whose slope is the small mixity term of the clipped envelope (about 1e-6
            # of the row); every other entry is held to rtol 1e-7.
            np.testing.assert_allclose(r[component], fd, rtol=1e-7, atol=1e-10 * np.max(abs(fd)))
            active = abs(fd) > 1e-6 * np.max(abs(fd))
            errors.extend(abs(r[component][active] / fd[active] - 1))
        print(f"{kind} {dt=:g} B={B:g} max relative error {max(errors):.3e}")


def test_viscous_one_sided_slopes_at_onset_and_saturation():
    """Unit stiffness and strength give exactly representable switches at 1 and 2."""
    run = _batch(_law(sigma_n=1, K_n=1, G_Ic=1, sigma_s=1, K_s=1, G_IIc=1, eta_visc=1))
    h = 1e-5
    x = np.array([1.0, 2.0])
    for dt in (1 / 19, 2.5, 19.0):
        at = run(x, 0, 0, dt)
        # At onset the tie selects the frozen side. From saturation on, a point with
        # no start lag books the clipped envelope, which no longer varies.
        assert at["dm_dn"][0] == 0
        assert at["dm_dn"][1] == 0
        for sign in (-1, 1):
            dx = sign * h
            near = run(x + dx, 0, 0, dt)
            far = run(x + 2 * dx, 0, 0, dt)
            slope = (-3 * at["m"] + 4 * near["m"] - far["m"]) / (2 * dx)
            # Extrapolate the gradient from inside each smooth branch.
            limit = 2 * near["dm_dn"] - far["dm_dn"]
            # Past saturation the work is constant up to rounding.
            np.testing.assert_allclose(limit, slope, rtol=1e-7, atol=1e-11)
            i = 0 if sign < 0 else 1
            assert at["dm_dn"][i] == pytest.approx(slope[i], rel=1e-7, abs=1e-11)
            if sign > 0:
                assert slope[0] > 0


def test_clamped_reloading_gap_gives_zero_work_and_slope():
    run = _batch(_law(sigma_n=1, K_n=1, G_Ic=1, sigma_s=1, K_s=1, G_IIc=1, eta_visc=1))
    x = 1.25
    # One ulp below the target, the inferred reloading opening rounds to x.
    target = 2 * (1 - 1 / x)
    d0 = np.nextafter(target, 0.0)
    assert 2 / (2 - d0) == x
    result = run([x], 0, d0, dt=3.0)
    assert result["d"][0] > d0
    assert result["m"][0] == 0 and result["dm_dn"][0] == 0


def test_partial_unloading_can_still_relax_viscous_damage():
    run = _batch(_law(eta_visc=1.0))
    peak = run([1.5e-6], 0.0, 0.0)["d"][0]
    assert run([1.5e-6], 0.0, peak)["m"][0] > 0  # relaxation at the step start
    # Both openings are below the peak. Only the first target exceeds stored damage.
    r = run([0.9e-6, 0.4e-6], 0.0, peak)
    assert np.array_equal(r["d"], r["d_update"])
    assert r["d"][0] > peak and r["m"][0] > 0
    assert r["d"][1] == peak and r["m"][1] == 0


def test_viscous_time_limits_and_call_override():
    p = _params(K_s=0.6e14)
    run = _batch(_law(K_s=p["K_s"], eta_visc=0.3))
    args = ([1e-6, 2e-6, 5e-5], [0, 2e-6, 1e-5], [0.0, 0.25, 0.5])
    frozen = run(*args, dt=0.0)
    for key in ("m", "dm_dn", "dm_ds"):
        assert np.all(frozen[key] == 0)
    assert np.array_equal(frozen["d"], args[2])
    ri = _batch(_law(**p))(*args)
    limit = run(*args, eta=1e-20)
    for key in ri:
        assert np.array_equal(limit[key], ri[key])
    r = run(*args, dt=0.2, eta=0.8)
    w = 0.2
    # A start at zero opening has no lag: the envelope integral, scaled by w.
    np.testing.assert_allclose(r["m"], w * ri["m"], rtol=1e-13)
    assert np.array_equal(r["d"], r["d_update"])


def _balance_defect(p, path, run, n):
    """Endpoint traction trapezoid less store change less booked work over a walked path."""
    path = np.vstack((np.zeros(2), np.asarray(path, np.float64)))
    r = run.walk(path[1:], dt=1 / n)
    _, m, _ = r
    d = np.concatenate(([0.0], _batch.last["d"]))
    k = np.array([p["K_n"], p["K_s"]])
    traction = (1 - d)[:, None] * k * path
    store = 0.5 * np.sum(traction * path, axis=1)
    work = 0.5 * np.sum((traction[1:] + traction[:-1]) * np.diff(path, axis=0), axis=1)
    return float(np.sum(work - np.diff(store) - m))


def test_viscous_work_less_stored_energy_converges():
    """Choose the opening so d_ri = a t, giving a closed-form continuous viscous damage.

    The booked work balances the discrete traction work at second order. Against the
    continuous integral the error stays first order: the backward-Euler damage is.
    """
    eta, a, B = 0.1, 0.8, 0.5
    p = _params(K_s=0.6e14, eta_visc=eta)
    xf, x0 = _delta_f(p, B)
    k = (1 - B) * p["K_n"] + B * p["K_s"]
    b = a * (1 - x0 / xf)

    def opening(t):
        return x0 / (1 - b * t)

    def damage(t):
        return a * (t - eta * (1 - np.exp(-t / eta)))

    # Start at onset with zero damage. Integrate traction times opening rate.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    t = (nodes + 1) / 2
    rate = x0 * b / (1 - b * t) ** 2
    work = weights @ ((1 - damage(t)) * k * opening(t) * rate) / 2
    stored_change = 0.5 * k * ((1 - damage(1)) * opening(1) ** 2 - x0**2)
    reference = work - stored_change
    run = _batch(_law(**p))
    errors = []
    defects = []
    for n in (256, 512, 1024, 2048, 4096):
        x = opening(np.arange(1, n + 1) / n)
        path = np.column_stack((x * math.sqrt(1 - B), x * math.sqrt(B)))
        total, increments, _ = run.walk(path, dt=1 / n)
        assert np.all(increments >= 0)
        errors.append(abs(total / reference - 1))
        defects.append(_balance_defect(p, path, run, n) / total)
        print(f"{n=} {reference=:.9g} {total=:.9g} C={n * errors[-1]:.6g} {defects[-1]=:.3e}")
    orders = np.log2(np.abs(np.array(defects[:-1]) / defects[1:]))
    assert np.all((orders > 1.9) & (orders < 2.1)), orders
    # The first-order rule before 0.20 had relative error / dt 0.445 on this ramp.
    assert np.all(np.array(errors) * [256, 512, 1024, 2048, 4096] < 0.1)


@pytest.mark.parametrize(
    ("rotating", "constant"), [(True, 1.541), (False, 1.370)], ids=["rotating", "load_hold_unload"]
)
def test_viscous_work_on_nonproportional_and_interrupted_paths(rotating, constant):
    """Prescribe a piecewise linear target and invert the softening law for the opening."""
    eta = 0.1
    p = _params(K_s=0.6e14, eta_visc=eta)

    def path(t):
        if rotating:
            B, target = 0.1 + 0.8 * t, 0.8 * t
        else:
            B, target = 0.5, np.minimum(np.minimum(1.6 * t, 0.8), 3.2 * (1 - t))
        k = (1 - B) * p["K_n"] + B * p["K_s"]
        A = (1 - B) * (p["K_n"] / p["sigma_n"]) ** 2 + B * (p["K_s"] / p["sigma_s"]) ** 2
        inv_rho = 1 - k / (2 * A * _gc(p, B))
        x = 1 / (np.sqrt(A) * (1 - target * inv_rho))
        return np.column_stack((x * np.sqrt(1 - B), x * np.sqrt(B)))

    # T dot opening_rate - stored_energy_rate = Y damage_rate. On a segment
    # with target slope s, the continuous damage rate relaxes exponentially
    # toward s until it reaches zero, then irreversibility freezes damage.
    segments = [(0, 1, 0.8)] if rotating else [(0, 0.5, 1.6), (0.5, 0.75, 0), (0.75, 1, -3.2)]
    nodes, weights = np.polynomial.legendre.leggauss(64)
    reference = rate0 = 0.0
    for start, end, slope in segments:
        if slope < 0:
            end = min(end, start + eta * np.log1p(-rate0 / slope))
        span = end - start
        t = start + (nodes + 1) * span / 2
        dn, ds = path(t).T
        Y = 0.5 * (p["K_n"] * dn**2 + p["K_s"] * ds**2)
        rate = slope + (rate0 - slope) * np.exp(-(t - start) / eta)
        reference += span / 2 * (weights @ (Y * rate))
        rate0 = slope + (rate0 - slope) * np.exp(-span / eta)

    run = _batch(_law(**p))
    errors = []
    defects = []
    sizes = (256, 512, 1024, 2048, 4096, 8192)
    for n in sizes:
        points = path(np.arange(1, n + 1) / n)
        total, increments, _ = run.walk(points, dt=1 / n)
        assert np.all(increments >= 0)
        if not rotating:
            assert np.all(increments[n // 2 : 3 * n // 4] > 0)
            assert increments[3 * n // 4] > 0 and increments[-1] == 0
        errors.append(abs(total / reference - 1))
        defects.append(_balance_defect(p, points, run, n) / total)
        print(
            f"{rotating=} {n=} {reference=:.10g} {total=:.10g} C={n * errors[-1]:.6g} "
            f"{defects[-1]=:.3e}"
        )
    orders = np.log2(np.abs(np.array(defects[:-1]) / defects[1:]))
    assert np.all((orders > 1.8) & (orders < 2.2)), orders
    # Error / dt of the first-order rule before 0.20 on these paths.
    assert np.all(np.array(errors) * sizes < constant)


@pytest.mark.parametrize("eta_visc", [0.0, 0.4])
def test_f32_law_compiles_and_matches_f64(eta_visc):
    from ticonstit.Cohesive import CohesiveLaw

    law32 = CohesiveLaw(_params(eta_visc=eta_visc), law_kind="bk", ti_type=ti.f32)
    run32, run64 = _batch(law32), _batch(_law(eta_visc=eta_visc))
    p = _params()
    delta_f, _ = _delta_f(p, 0.5)
    t = np.linspace(0.1, 1.2, 12) * delta_f
    dn, ds = t * math.sqrt(0.5), t * math.sqrt(0.5)
    for dt in (0.4 / 19, 1.0, 7.6) if eta_visc else (1.0,):
        a, b = run32(dn, ds, 0 * t, dt), run64(dn, ds, 0 * t, dt)
        assert np.array_equal(a["d"], a["d_update"])
        for key in ("m", "dm_dn", "dm_ds"):
            np.testing.assert_allclose(a[key], b[key], rtol=2e-4, atol=1e-6 * np.max(abs(b[key])))


# ----------------------------------------------------------------------------- near pure mode I
# B = s^2 / (n^2 + s^2) ~ (s / n)^2, so dG_c/ds = (G_IIc - G_Ic) eta B^(eta - 1) dB/ds
# ~ s^(2 eta - 1): zero for eta > 1/2, a finite one-sided limit at eta = 1/2, unbounded below.
# The shear opening s = |delta_s| is a magnitude, so the derivative at s = 0 is the s -> 0+ one.

_NEAR_I = [(5.0e-6, 0.0), (5.0e-6, 0.5), (2.0e-5, 0.0), (2.0e-5, 0.5)]  # softening, saturated


@pytest.mark.parametrize(("dn", "d0"), _NEAR_I)
def test_bk_eta_half_shear_slope_at_pure_mode_one_is_the_one_sided_limit(dn, d0):
    """bk_eta = 1/2 with G_Ic != G_IIc: m is linear in s at s = 0+, with a slope of order
    (G_IIc - G_Ic) / n. ``dm_ds`` at s = 0 and at a tiny positive B (s / n = 1e-18, B = 1e-36)
    is that slope, measured by a one-sided difference of ``m`` alone."""
    run = _batch(_law(bk_eta=0.5))
    h = 1.0e-5 * dn
    fd = run([dn, dn, dn], [0.0, h, 2.0 * h], [d0, d0, d0])
    # Second-order one-sided difference (the first-order one is off by O(h / n)).
    slope = (-3.0 * fd["m"][0] + 4.0 * fd["m"][1] - fd["m"][2]) / (2.0 * h)
    assert abs(slope) > 1e-3 * (800.0 - 280.0) / dn  # the limit is not zero
    r = run([dn, dn, dn], [0.0, 1.0e-18 * dn, 1.0e-6 * dn], [d0, d0, d0])
    assert r["d"].min() > d0  # loading: the slope is the loading one
    assert r["dm_ds"][0] == pytest.approx(slope, rel=1e-6)
    assert r["dm_ds"][1] == r["dm_ds"][0]  # B = 1e-36: the same limit
    assert r["dm_ds"][2] == pytest.approx(slope, rel=1e-3)  # continuous on the way in


@pytest.mark.parametrize(("dn", "d0"), _NEAR_I)
def test_bk_eta_between_half_and_one_shear_slope_follows_its_power_law(dn, d0):
    """bk_eta = 0.6: dm_ds ~ c s^(2 eta - 1) = c s^0.2 as s -> 0. Where B is below 1e-30 the
    ratio of two slopes is (s1 / s2)^0.2 (6.31 for a factor 1e4), not s1 / s2."""
    run = _batch(_law(bk_eta=0.6))
    r = run([dn, dn, dn], [1.0e-16 * dn, 1.0e-20 * dn, 0.0], [d0, d0, d0])
    assert r["dm_ds"][1] != 0.0
    assert r["dm_ds"][0] / r["dm_ds"][1] == pytest.approx(1.0e4**0.2, rel=1e-6)
    assert r["dm_ds"][2] == 0.0  # the s -> 0+ limit


@pytest.mark.parametrize("eta_visc", [0.0, 0.4])
def test_bk_eta_at_or_below_half_is_refused_for_the_dissipation(eta_visc):
    """Below 1/2 the shear slope at pure mode I is unbounded. At exactly 1/2 it is a finite
    one-sided limit c > 0 in every shear direction, so m ~ m0 + c |delta_s| is a cone with no
    single gradient at zero shear (the assembled row there is zero): refused for a
    gradient-based constraint. Equal toughnesses have no mixity term and pass."""
    from ticonstit.Cohesive import require_incremental_dissipation

    with pytest.raises(NotImplementedError, match="bk_eta"):
        require_incremental_dissipation(_law(eta_visc=eta_visc, bk_eta=0.4))
    with pytest.raises(NotImplementedError, match=r"bk_eta = 0\.5 and"):
        require_incremental_dissipation(_law(eta_visc=eta_visc, bk_eta=0.5))
    assert require_incremental_dissipation(_law(eta_visc=eta_visc, bk_eta=0.5000001)) is not None
    assert (
        require_incremental_dissipation(_law(eta_visc=eta_visc, bk_eta=0.4, G_IIc=280.0))
        is not None
    )
    assert (
        require_incremental_dissipation(_law(eta_visc=eta_visc, bk_eta=0.5, G_IIc=280.0))
        is not None
    )


# ----------------------------------------------------------------------------- viscous rule


def test_held_open_relaxing_points_balance_at_second_order():
    """Past the failure opening the target is 1 at both ends and the damage lags behind it."""
    eta, B = 0.1, 0.3
    p = _params(K_s=0.6e14, eta_visc=eta)
    xf, _ = _delta_f(p, B)
    run = _batch(_law(**p))
    k = np.array([p["K_n"], p["K_s"]])
    defects = []
    for n in (128, 256, 512, 1024, 2048):
        x = 2 * xf * np.arange(n + 1) / n
        path = np.column_stack((x * math.sqrt(1 - B), x * math.sqrt(B)))
        _, m, _ = run.walk(path[1:], dt=1 / n)
        d = np.concatenate(([0.0], _batch.last["d"]))
        traction = (1 - d)[:, None] * k * path
        store = 0.5 * np.sum(traction * path, axis=1)
        work = 0.5 * np.sum((traction[1:] + traction[:-1]) * np.diff(path, axis=0), axis=1)
        held = x[:-1] > xf * (1 + 1e-12)
        defects.append(np.sum((work - np.diff(store) - m)[held]) / np.sum(m[held]))
    ratios = np.array(defects[:-1]) / defects[1:]
    print(f"{defects=} {ratios=}")
    np.testing.assert_allclose(ratios, 4.0, rtol=0.05)


def test_hold_books_the_driving_force_times_the_damage_increment():
    p = _params(K_s=0.6e14, eta_visc=0.4)
    run = _batch(_law(**p))
    xf, x0 = _delta_f(p, 0.5)
    x = np.array([2 * x0, 0.5 * (x0 + xf), 1.5 * xf])
    dn, ds = x * math.sqrt(0.5), x * math.sqrt(0.5)
    d0 = np.array([0.05, 0.1, 0.3])
    for dt in (0.01, 0.4, 7.0):
        r = run(dn, ds, d0, dt, start_n=dn, start_s=ds)
        y = 0.5 * (p["K_n"] * dn**2 + p["K_s"] * ds**2)
        np.testing.assert_allclose(r["m"], y * (r["d"] - d0), rtol=1e-13)


def test_step_balance_defect_vanishes_only_on_a_hold_or_a_lagless_envelope_start():
    """Over one step on an open interface the traction trapezoid less the store change is
    1/2 delta_0^T K delta_1 (d_1 - d_0). The booked work equals it at a held opening and on a
    fixed-mixity step from an envelope start without lag; a lagging start does not."""
    p = _params(K_s=0.6e14, eta_visc=0.4)
    run, ri = _batch(_law(**p)), _batch(_law(**dict(p, eta_visc=0.0)))
    k = np.array([p["K_n"], p["K_s"]])
    B = 0.4
    c, s = math.sqrt(1 - B), math.sqrt(B)
    xf, x0 = _delta_f(p, B)
    xs = np.array([2 * x0, 0.3 * xf, 0.6 * xf])
    x1 = np.array([2 * x0, 0.4 * xf, 0.9 * xf])
    start, end = np.column_stack((xs * c, xs * s)), np.column_stack((x1 * c, x1 * s))

    def defect(d0, dt):
        r = run(end[:, 0], end[:, 1], d0, dt, start_n=start[:, 0], start_s=start[:, 1])
        d = np.column_stack((d0, r["d"]))
        traction = (1 - d)[:, :, None] * k * np.stack((start, end), 1)
        work = 0.5 * np.sum((traction[:, 0] + traction[:, 1]) * (end - start), axis=1)
        store = 0.5 * np.sum(traction * np.stack((start, end), 1), axis=2)
        balance = work - (store[:, 1] - store[:, 0])
        np.testing.assert_allclose(
            balance, 0.5 * np.sum(start * k * end, axis=1) * (r["d"] - d0), rtol=1e-9
        )
        y1 = 0.5 * np.sum(end * k * end, axis=1)
        return (balance - r["m"]) / y1

    lagless = ri(start[:, 0], start[:, 1], 0.0)["d"]
    lagging = 0.5 * lagless
    for dt in (0.04, 0.4, 4.0):
        assert np.all(np.abs(defect(lagless, dt)) < 1e-14)
        e = defect(lagging, dt)
        assert abs(e[0]) < 1e-14  # held opening
        assert np.all(np.abs(e[1:]) > 1e-4)


@pytest.mark.parametrize("law_kind", ["bk", "bilinear"])
@pytest.mark.parametrize("B", [0.0, 0.4, 1.0])
def test_vanishing_viscosity_with_a_consistent_start_is_rate_independent(law_kind, B):
    p = _params(K_s=0.6e14)
    ri = _batch(_law(law_kind, **p))
    viscous = _batch(_law(law_kind, **dict(p, eta_visc=0.3)))
    xf, x0 = _delta_f(p, B, law_kind)
    c, s = math.sqrt(1 - B), math.sqrt(B)
    # Onset and failure in one step from the undamaged state, then two softening steps whose
    # start damage is the rate-independent damage of the start opening.
    start = np.array([0.0, 1.5 * x0, 0.5 * (x0 + xf)])
    end = np.array([1.5 * xf, 0.5 * (x0 + xf), 0.9 * xf])
    d0 = np.concatenate(([0.0], ri(start[1:] * c, start[1:] * s, 0.0)["d"]))
    expected = ri(end * c, end * s, d0)
    limit = viscous(end * c, end * s, d0, eta=1e-20, start_n=start * c, start_s=start * s)
    for key in ("m", "dm_dn", "dm_ds"):
        assert np.array_equal(limit[key], expected[key]), key
    # d_0 + w (d - d_0) at w = 1 can round the stored damage by one ulp.
    np.testing.assert_allclose(limit["d"], expected["d"], rtol=1e-15, atol=0)
    assert expected["m"][0] == pytest.approx(_gc(p, B, law_kind), rel=1e-12)


@pytest.mark.parametrize("B", [0.0, 0.5, 1.0])
def test_dissipation_to_full_failure_is_bounded_by_the_toughness(B):
    p = _params(K_s=0.6e14, eta_visc=0.4)
    run = _batch(_law(**p))
    xf, _ = _delta_f(p, B)
    c, s = math.sqrt(1 - B), math.sqrt(B)
    gc = _gc(p, B)
    # One step from the undamaged state past failure books w G_c, whatever the opening.
    for dt in (0.04, 0.4, 4.0):
        r = run(
            np.array([1.01, 3.0, 100.0]) * xf * c, np.array([1.01, 3.0, 100.0]) * xf * s, 0.0, dt
        )
        np.testing.assert_allclose(r["m"], dt / (dt + 0.4) * gc, rtol=1e-12)
    # The viscous excess over G_c on a ramp just past failure vanishes with the viscosity.
    excess = []
    for eta in (0.04, 0.02, 0.01):
        slow = _batch(_law(**_params(K_s=0.6e14, eta_visc=eta)))
        x = 1.05 * xf * np.arange(1, 4001) / 4000
        total, increments, _ = slow.walk(np.column_stack((x * c, x * s)), dt=1 / 4000)
        assert np.all(increments >= 0)
        excess.append(total / gc - 1)
    assert 0 < excess[2] < excess[1] < excess[0], excess
    assert excess[2] < 0.25 * excess[0], excess


@pytest.mark.parametrize("kind", ["bk", "bilinear"])
@pytest.mark.parametrize("dt", [0.4 / 19, 1.0, 7.6], ids=["w05", "w71", "w95"])
def test_viscous_gradients_with_a_lagging_start(kind, dt):
    """Trial and start derivatives on both branches: target above and below the start lag."""
    p = _params(K_s=0.6e14, eta_visc=0.4)
    run = _batch(_law(kind, **p))
    for B0, B1 in ((0.2, 0.3), (0.5, 0.5), (0.9, 0.6)):
        xf, x0 = _delta_f(p, B1, kind)
        xs = np.array([3 * x0, 3 * x0, 3 * x0, 0.6 * xf])
        x1 = np.array([4 * x0, 2.6 * x0, 1.5 * xf, 1.3 * xf])
        d0 = np.array([0.1, 0.1, 0.2, 0.3])
        n0, s0 = xs * math.sqrt(1 - B0), xs * math.sqrt(B0)
        n1, s1 = x1 * math.sqrt(1 - B1), x1 * math.sqrt(B1)
        r = run(n1, s1, d0, dt, start_n=n0, start_s=s0)
        assert np.all(r["m"] > 0)
        for name, base, args in (
            ("dm_dn", n1, lambda e: (n1 + e, s1, n0, s0)),
            ("dm_ds", s1, lambda e: (n1, s1 + e, n0, s0)),
            ("dm_dstart_n", n0, lambda e: (n1, s1, n0 + e, s0)),
            ("dm_dstart_s", s0, lambda e: (n1, s1, n0, s0 + e)),
        ):
            h = 1e-6 * np.maximum(abs(base), x0)
            a, b, c, e = args(h)
            plus = run(a, b, d0, dt, start_n=c, start_s=e)["m"]
            a, b, c, e = args(-h)
            minus = run(a, b, d0, dt, start_n=c, start_s=e)["m"]
            fd = (plus - minus) / (2 * h)
            np.testing.assert_allclose(r[name], fd, rtol=1e-7, atol=0)


def test_unloading_from_a_lagging_start_relaxes_only_toward_the_lower_target():
    p = _params(K_s=0.6e14, eta_visc=0.4)
    run = _batch(_law(**p))
    _, x0 = _delta_f(p, 0.0)
    start, d0, dt = 4 * x0, 0.1, 0.4
    lower = np.array([3 * x0, 1.2 * x0, 0.5 * x0])
    r = run(lower, 0.0, d0, dt, start_n=start)
    w = 0.5
    kappa = 1.0
    theta = 1 / kappa - 1 / math.expm1(kappa)
    target = np.maximum(ri_target := _batch(_law(**_params(K_s=0.6e14)))(lower, 0.0, d0)["d"], d0)
    assert np.array_equal(target, ri_target)
    y0, y1 = 0.5 * p["K_n"] * start**2, 0.5 * p["K_n"] * lower**2
    expected = w * ((1 - theta) * y0 + theta * y1) * (target - d0)
    np.testing.assert_allclose(r["m"], expected, rtol=1e-13)
    assert r["m"][2] == 0 and r["d"][2] == d0


def _reload_force(p, B, s):
    """Driving force at which the envelope of mixity ``B`` reaches damage ``s``."""
    dn0, ds0 = p["sigma_n"] / p["K_n"], p["sigma_s"] / p["K_s"]
    A = (1 - B) / dn0**2 + B / ds0**2
    K_eff = (1 - B) * p["K_n"] + B * p["K_s"]
    r_f = 2 * _gc(p, B) * A / K_eff
    assert np.all(r_f > 1)
    rho = 1 / (1 - 1 / r_f)
    return 0.5 * K_eff / A * (rho / (rho - s)) ** 2


def test_mixity_change_within_a_step_bounds_the_envelope_mean():
    """The envelope share is integrated at the end mixity B1 from s = d0 + min(h0, h1). Its
    mean driving force lies between Y_a(B1, s), where that envelope reaches s, and Y1. The
    start force is at most Y_a(B0, s). So the mean falls below min(Y0, Y1) by at most
    Y_a(B0, s) - Y_a(B1, s): the change of the reloading force with the mixity across the
    step, zero at fixed mixity."""
    eta, dt = 0.4, 0.4
    p = _params(K_s=0.6e14, eta_visc=eta)
    run, ri = _batch(_law(**p)), _batch(_law(**dict(p, eta_visc=0.0)))
    w = dt / (dt + eta)
    theta = 1 - 1 / math.expm1(1.0)

    def envelope_mean(n0, s0, n1, s1, d0):
        r = run(n1, s1, d0, dt, start_n=n0, start_s=s0)
        h0 = ri(n0, s0, d0)["d"] - d0
        h1 = ri(n1, s1, d0)["d"] - d0
        y0 = 0.5 * (p["K_n"] * np.maximum(n0, 0) ** 2 + p["K_s"] * s0**2)
        y1 = 0.5 * (p["K_n"] * np.maximum(n1, 0) ** 2 + p["K_s"] * s1**2)
        lag = np.minimum(h0, h1)
        driven = r["m"] / w - ((1 - theta) * y0 + theta * y1) * lag
        grows = h1 > h0
        mean = np.divide(driven, h1 - lag, out=np.zeros_like(driven), where=grows)
        return mean, y0, y1, d0 + lag, grows

    # Mode II at 25/30 of its onset force to mode I at the same force, undamaged: the mode I
    # envelope reloads at 4.5, the mean is sqrt(4.5 * 25) = 10.6, below the minimum 12.5 of Y
    # along the straight opening path.
    y = 25.0
    n1, s0 = math.sqrt(2 * y / p["K_n"]), math.sqrt(2 * y / p["K_s"])
    mean, *_ = envelope_mean(np.zeros(1), np.full(1, s0), np.full(1, n1), np.zeros(1), 0.0)
    path = np.linspace(0, 1, 1001)
    y_path = 0.5 * (p["K_n"] * (path * n1) ** 2 + p["K_s"] * ((1 - path) * s0) ** 2)
    assert mean[0] == pytest.approx(math.sqrt(_reload_force(p, 0.0, 0.0) * y), rel=1e-12)
    assert mean[0] < 0.85 * y_path.min()

    rng = np.random.default_rng(7)
    n = 4000
    B0, B1 = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    B1[: n // 4] = B0[: n // 4]
    d0 = rng.uniform(0, 0.6, n) * (rng.uniform(size=n) < 0.8)
    _, x0s = np.vectorize(lambda b: _delta_f(p, b))(B0)
    xf1, x01 = np.vectorize(lambda b: _delta_f(p, b))(B1)
    xs = x0s * rng.uniform(0.5, 4.0, n)
    x1 = x01 + (xf1 - x01) * rng.uniform(0.0, 1.1, n)
    mean, y0, y1, s, grows = envelope_mean(
        xs * np.sqrt(1 - B0), xs * np.sqrt(B0), x1 * np.sqrt(1 - B1), x1 * np.sqrt(B1), d0
    )
    assert grows.sum() > n // 4
    mean, y0, y1, s = mean[grows], y0[grows], y1[grows], s[grows]
    lower, start = _reload_force(p, B1[grows], s), _reload_force(p, B0[grows], s)
    tol = 1e-9
    assert np.all(mean >= lower * (1 - tol)) and np.all(mean <= y1 * (1 + tol))
    assert np.all(y0 <= start * (1 + tol))
    shortfall = np.minimum(y0, y1) - mean
    assert np.all(shortfall <= np.maximum(start - lower, 0) + tol * y1)
    same = (B0 == B1)[grows]
    assert same.sum() > 100 and np.all(shortfall[same] <= tol * y1[same])
    assert np.any(shortfall[~same] > 0.1 * y1[~same])


def _theta_of_law(kappa):
    """The law's relaxation time weight at ``kappa = dt / eta`` (eta = 1 by call override)."""
    from ticonstit.Cohesive import CohesiveInput

    law = _law(eta_visc=0.4)
    kappa = np.asarray(kappa, np.float64)
    f_k = ti.field(ti.f64, shape=kappa.size)
    f_t = ti.field(ti.f64, shape=kappa.size)
    f_k.from_numpy(kappa)

    @ti.kernel
    def weight():
        for i in range(kappa.size):
            inp = CohesiveInput(
                delta_n=0.0, delta_s=0.0, delta_max_in=0.0, damage_in=0.0, dt=f_k[i], eta=1.0
            )
            f_t[i] = law._relaxation_time_weight(inp)

    weight()
    return f_t.to_numpy()


def test_relaxation_time_weight_is_accurate_to_a_few_ulp():
    """theta = 1/kappa - 1/expm1(kappa) against 50-digit values over the whole range."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    named = [1e-8, 1e-4, 0.1, 0.5, 1.0, 10.0, 700.0]
    near = [np.nextafter(1.0, 0.0), np.nextafter(1.0, 2.0), np.nextafter(60.0, 0.0), 60.0]
    kappa = np.unique(np.concatenate((np.logspace(-8, np.log10(700.0), 1201), named, near)))
    exact = np.array([float(1 / mp.mpf(k) - 1 / mp.expm1(mp.mpf(k))) for k in kappa])
    got = _theta_of_law(kappa)
    ulps = abs(got - exact) / (exact * np.finfo(np.float64).eps)
    print(f"max {ulps.max():.2f} ulp at kappa = {kappa[ulps.argmax()]:.6g}")
    assert ulps.max() <= 4.0
    # The slope has no step at the switch to the closed form (theta itself enters no gradient).
    for k in (0.5, 1.0 - 1e-3, 1.0, 1.0 + 1e-3, 2.0, 59.0):
        h = 1e-5 * k
        fd = (_theta_of_law([k + h])[0] - _theta_of_law([k - h])[0]) / (2 * h)
        slope = float(-1 / mp.mpf(k) ** 2 + mp.exp(k) / mp.expm1(mp.mpf(k)) ** 2)
        assert fd == pytest.approx(slope, rel=1e-6), k
