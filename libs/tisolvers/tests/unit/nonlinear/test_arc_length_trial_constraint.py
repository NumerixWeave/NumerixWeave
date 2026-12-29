"""``ArcLengthSolver.set_trial_constraint``: a provider constraint ``M(u, lambda) = ds``.

Unit problem: a unit-area bilinear damage interface (penalty ``K``, strength ``SIG``,
toughness ``G``) in series with an elastic bar of stiffness ``KB`` (``N_EL`` springs of
``N_EL KB``), the free end driven to ``lambda``. ``KB`` is below the softening slope, so the
load path snaps back. On monotone opening ``s``: ``P = T(s)``, ``lambda = s + T(s) / KB`` and
``D(s) = int_0^s T dq - T(s) s / 2``. The provider is the energy the interface dissipates from
the committed damage (the exact bilinear rule of ``ticonstit.CohesiveLaw.dissipation``,
written out here for one mode). Before and after the energy control the path follows the
existing indirect control on the opening, ``c . Du = ds`` with ``c = e_s`` (a one-point
bilinear peak is a corner that the spherical constraint does not pass under the residual
guard).
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import LayoutSpec, NpCSR, SparseDirectSolver
from tisolvers.nonlinear import ArcLengthSolver, NonlinLayout

pytestmark = pytest.mark.filterwarnings("ignore:.*restart=.*:UserWarning")

K, SIG, G = 100.0, 1.0, 0.5
D0 = SIG / K  # onset opening
DF = 2.0 * G / SIG  # final opening
RHO = DF / (DF - D0)
KB = 0.5  # < SIG / (DF - D0) = 1.0101: snap-back
N_EL = 4
KE = N_EL * KB
TOL = 1e-10


def t_of(s):
    """Traction of monotone opening ``s``."""
    s = np.asarray(s, float)
    d = np.clip(np.where(s > D0, RHO * (1.0 - D0 / np.maximum(s, 1e-300)), 0.0), 0.0, 1.0)
    return (1.0 - d) * K * s


def lam_of(s):
    return s + t_of(s) / KB


def d_of(s):
    """Dissipated energy at monotone opening ``s``: ``int T - T s / 2``."""
    s = np.asarray(s, float)
    return np.where(s > D0, 0.5 * K * RHO * D0 * (np.minimum(s, DF) - D0), 0.0)


@pytest.fixture(autouse=True)
def _ti():
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    ti.reset()


def make(direct=False, scalar_fields=False, grad_scale=1.0, **kw):
    """The problem, its solver, transaction and provider."""
    n = N_EL
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    linear_solver = None
    calls = {"csr": 0, "assemble": 0, "provider": 0}
    holder = {}
    if direct:

        def csr():
            calls["csr"] += 1
            return holder["csr"]()

        linear_solver = SparseDirectSolver(
            LayoutSpec(ndim=1, dims=(n,), kind="scalar"), ti.f64, csr_provider=csr
        )
    kw.setdefault("psi", 0.005)
    kw.setdefault("predictor", "secant")
    kw.setdefault("krylov_rtol", 1e-13)
    solver = ArcLengthSolver(layout, linear_solver=linear_solver, **kw)
    u = solver.build_field("u")
    R = solver.build_field("R")
    grad = solver.build_field("grad")
    c = solver.build_field("c")
    solver.place_fields(u, R, grad, c)
    solver.finalize()
    lam = solver.lam
    dc = ti.field(ti.f64, shape=())  # committed damage
    pm = ti.field(ti.f64, shape=())
    pml = ti.field(ti.f64, shape=())
    u.fill(0.0)
    grad.fill(0.0)
    c_np = np.zeros(n)
    c_np[-1] = 1.0
    c.from_numpy(c_np)

    @ti.func
    def trial(s):
        d_tr = 0.0
        if s > D0:
            d_tr = ti.min(RHO * (1.0 - D0 / s), 1.0)
        return d_tr

    @ti.func
    def kt(s):
        d_tr = trial(s)
        k = K
        if s > 0.0:
            if d_tr > dc[None]:
                k = 0.0
                if d_tr < 1.0:
                    k = (1.0 - d_tr) * K - K * RHO * D0 / s
            else:
                k = (1.0 - dc[None]) * K
        return k

    @ti.kernel
    def residual():
        for i in range(n):
            left = lam[None]
            if i > 0:
                left = u[i - 1]
            r = KE * (u[i] - left)
            if i < n - 1:
                r -= KE * (u[i + 1] - u[i])
            else:
                s = u[i]
                d = ti.max(dc[None], trial(s))
                if s <= 0.0:
                    d = 0.0
                r += (1.0 - d) * K * s
            R[i] = r

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in range(n):
            left = 0.0
            if i > 0:
                left = v[i - 1]
            r = KE * (v[i] - left)
            if i < n - 1:
                r -= KE * (v[i + 1] - v[i])
            else:
                r += kt(u[i]) * v[i]
            out[i] = r

    @ti.kernel
    def dR(out: ti.template()):
        for i in out:
            out[i] = 0.0
        out[0] = -KE

    @ti.kernel
    def commit():
        dc[None] = ti.max(dc[None], trial(u[n - 1]))

    @ti.kernel
    def provider_kernel(scale: ti.f64):
        s = u[n - 1]
        d_tr = trial(s)
        m = 0.0
        g = 0.0
        if s > 0.0 and d_tr > dc[None]:
            s_a = D0 * RHO / (RHO - dc[None])
            m = 0.5 * K * RHO * D0 * (ti.min(s, DF) - s_a)
            if s < DF:
                g = 0.5 * K * RHO * D0
        pm[None] = m
        pml[None] = 0.0
        for i in range(n):
            grad[i] = 0.0
        grad[n - 1] = scale * g

    def provider():
        calls["provider"] += 1
        provider_kernel(grad_scale)
        if scalar_fields:
            return pm, grad, pml
        return float(pm[None]), grad, 0.0

    def assemble():
        calls["assemble"] += 1

    def tridiag():
        uu = u.to_numpy()
        rows, cols, vals = [], [], []
        for i in range(n):
            diag = KE + (KE if i < n - 1 else 0.0)
            rows.append(i), cols.append(i), vals.append(diag)
            if i > 0:
                rows.append(i), cols.append(i - 1), vals.append(-KE)
            if i < n - 1:
                rows.append(i), cols.append(i + 1), vals.append(-KE)
        d_c = float(dc[None])
        s = uu[-1]
        d_tr = 0.0 if s <= D0 else min(RHO * (1 - D0 / s), 1.0)
        if s <= 0:
            k = K
        elif d_tr > d_c:
            k = 0.0 if d_tr >= 1.0 else (1 - d_tr) * K - K * RHO * D0 / s
        else:
            k = (1 - d_c) * K
        vals[rows.index(n - 1)] += k  # first entry of row n-1 is its diagonal
        return NpCSR((np.array(vals), (np.array(rows), np.array(cols))), shape=(n, n))

    holder["csr"] = tridiag

    class Tx:
        def __init__(self):
            self.rollbacks = 0
            self.commits = 0

        def begin(self):
            return None

        def check(self, record):
            return None

        def rollback(self, record):
            self.rollbacks += 1

        def commit(self, record):
            self.commits += 1
            commit()

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    solver.set_load_derivative(dR)
    solver.set_tangent_assembler(assemble)
    p = SimpleNamespace(
        solver=solver, u=u, R=R, c=c, dc=dc, grad=grad, provider=provider, tx=Tx(), calls=calls
    )
    p.indirect = lambda: solver.set_linear_constraint(c, 0.0)
    p.indirect()
    p.s = lambda: float(u.to_numpy()[-1])
    p.P = lambda: float(KE * (lam[None] - u.to_numpy()[0]))
    p.D = lambda: float(d_of(p.s()))  # monotone opening in every test path
    return p


def step(p, ds, k, **kw):
    return p.solver.step(
        p.u, p.R, ds, tol=TOL, tol_constraint=1e-10, step_idx=k, transaction=p.tx, **kw
    )


def secant_dissipates(p):
    """The plan's entry test: the provider's M at the base plus the last accepted increment
    (the continuing secant) is positive. At the base itself the gradient is zero (frozen
    damage at the tie), so the test evaluates the predicted state, then restores the base."""
    solver = p.solver
    u0, lam0 = p.u.to_numpy().copy(), float(solver.lam[None])
    try:
        p.u.from_numpy(u0 + solver.du_prev.to_numpy())
        solver.lam[None] = lam0 + float(solver.dlam_prev[None])
        m, _, _ = p.provider()
        m = float(m[None]) if hasattr(m, "to_numpy") else float(m)
    finally:
        p.u.from_numpy(u0)
        solver.lam[None] = lam0
    return m > 0.0


def trace(p, lam_end=1.4, max_steps=400, r_in=0.05, r_out=0.01):
    """The plan's switching: indirect control, energy control from an accepted step with
    ``dD / |dW| >= r_in``, back to indirect after one with ``dD / |dW| < r_out`` or when an
    energy step fails (fresh indirect attempt from the same base, its last accepted ds)."""
    solver = p.solver
    rows, events = [], []
    ds_sph, ds_sph_max, ds_sph_min = 1e-3, 5e-2, 1e-9
    ds = ds_sph
    energy = False
    e_floor = 1e-8 * G
    prev = (0.0, 0.0, 0.0)  # lam, P, D
    ds_entry = None
    for k in range(max_steps):
        rec = step(p, ds, k)
        if not rec["accepted"]:
            if energy:
                events.append(("back_after_failure", k, rec["failure"]))
                p.indirect()
                energy = False
                ds = ds_sph
                rec = step(p, ds, k)
            assert rec["accepted"], rec
        lam, P, D = float(solver.lam[None]), p.P(), p.D()
        dW = 0.5 * (prev[1] + P) * (lam - prev[0])
        dD = D - prev[2]
        r = dD / max(abs(dW), e_floor)
        rows.append(
            {
                "k": k,
                "lam": lam,
                "s": p.s(),
                "P": P,
                "D": D,
                "dD": dD,
                "r": r,
                "energy": energy,
                "rec": rec,
            }
        )
        prev = (lam, P, D)
        if energy:
            ds = solver.next_ds(rec, rec["ds"], ds_min=0.01 * ds_entry, ds_max=8.0 * ds_entry)
            if r < r_out:
                events.append(("back", k, r))
                p.indirect()
                energy = False
                ds = ds_sph
        else:
            ds_sph = solver.next_ds(rec, rec["ds"], ds_min=ds_sph_min, ds_max=ds_sph_max)
            ds = ds_sph
            if r >= r_in and dD > e_floor and dW != 0.0 and secant_dissipates(p):
                events.append(("in", k, r))
                solver.set_trial_constraint(p.provider, previous_measure=dD, units="J/m^2")
                energy = True
                ds = ds_entry = dD
        if lam >= lam_end and p.s() > DF:
            break
    return rows, events


# ----------------------------------------------------------------------------- the snap-back


@pytest.mark.parametrize("direct", [False, True], ids=["gmres", "direct"])
def test_snap_back_is_traced_under_dissipation_control_and_matches_the_analytic_path(direct):
    p = make(direct=direct)
    rows, events = trace(p)
    kinds = [e[0] for e in events]
    assert kinds[0] == "in" and kinds.count("in") == 1
    assert len(kinds) == 2 and kinds[1] in ("back", "back_after_failure")
    k_in = events[0][1]
    energy_rows = [r for r in rows if r["energy"]]
    assert len(energy_rows) >= 10
    # Every accepted state is on the analytic path lambda = s + T(s) / KB.
    s = np.array([r["s"] for r in rows])
    lam = np.array([r["lam"] for r in rows])
    np.testing.assert_allclose(lam, lam_of(s), rtol=0, atol=1e-9)
    assert np.all(np.diff(s) > -1e-12)  # opening never runs back: no branch jump
    # The energy steps traverse the snap-back: lambda falls from the peak (2.01) to near DF.
    lam_e = np.array([r["lam"] for r in energy_rows])
    assert np.all(np.diff(lam_e) < 0)
    assert lam_e[0] > 1.9 and lam_e.min() < 1.0 + 0.05
    # Each energy step dissipates its arc length; the sum is the analytic D(s).
    for r in energy_rows:
        rec = r["rec"]
        assert rec["constraint_measure"] == pytest.approx(rec["ds"], rel=1e-9)
        assert r["dD"] == pytest.approx(rec["ds"], rel=1e-8, abs=1e-12)
    d_in = rows[k_in]["D"]
    total = d_in + sum(r["rec"]["constraint_measure"] for r in energy_rows)
    assert total == pytest.approx(float(d_of(energy_rows[-1]["s"])), rel=1e-8)
    # After the switch back the path continues to the fully separated branch (lambda = s).
    assert rows[-1]["s"] > DF and rows[-1]["lam"] >= 1.4
    assert rows[-1]["D"] == pytest.approx(G, rel=1e-9)
    if direct:
        # One factorisation per tangent assembly, shared by the a and b solves.
        assert p.solver.direct_refreshes == p.calls["assemble"] == p.calls["csr"]


def test_gmres_and_direct_trace_the_same_path():
    a, b = make(direct=False), make(direct=True)
    ra, ea = trace(a)
    rb, eb = trace(b)
    assert [e[:2] for e in ea] == [e[:2] for e in eb]
    np.testing.assert_allclose([r["lam"] for r in ra], [r["lam"] for r in rb], rtol=0, atol=1e-9)


def test_host_and_field_scalars_give_the_same_path_bit_for_bit():
    ra, _ = trace(make(scalar_fields=False))
    rb, _ = trace(make(scalar_fields=True))
    assert [r["lam"] for r in ra] == [r["lam"] for r in rb]
    assert [r["s"] for r in ra] == [r["s"] for r in rb]


# ----------------------------------------------------------------------------- the contract


def _to_energy(p, n_steps=None):
    """Indirect steps until the plan's switch-in; returns the next step index and the seed ds."""
    solver = p.solver
    prev = (0.0, 0.0, 0.0)
    ds = 1e-3
    for k in range(200):
        rec = step(p, ds, k)
        assert rec["accepted"], rec
        lam, P, D = float(solver.lam[None]), p.P(), p.D()
        dW = 0.5 * (prev[1] + P) * (lam - prev[0])
        dD = D - prev[2]
        prev = (lam, P, D)
        ds = solver.next_ds(rec, rec["ds"], ds_min=1e-9, ds_max=5e-2)
        if dD > 1e-8 * G and dD / abs(dW) >= 0.05:
            solver.set_trial_constraint(p.provider, previous_measure=dD, units="J/m^2")
            return k + 1, dD
    raise AssertionError("no switch")


def _state(p):
    return p.u.to_numpy().copy(), float(p.solver.lam[None]), float(p.dc[None])


def test_corrector_converges_on_the_actual_measure_with_an_inexact_gradient():
    """The convergence test is the actual M - ds: a gradient 15 % short costs iterations
    (linear convergence, factor 0.18), not accuracy."""
    exact, rough = make(), make(grad_scale=0.85)
    k, ds = _to_energy(exact)
    k2, ds2 = _to_energy(rough)
    assert (k, ds) == (k2, ds2)
    # A secant scaled by half the target (previous_measure twice the true one) so the
    # predictor misses M = ds and the corrector has to work.
    for q in (exact, rough):
        q.solver.set_trial_constraint(q.provider, previous_measure=2.0 * ds)
    for j in range(3):
        ra, rb = step(exact, ds, k + j), step(rough, ds, k + j)
        assert ra["accepted"] and rb["accepted"]
        assert abs(rb["constraint_measure"] - ds) <= 1e-10 * ds
        if j == 0:
            assert ra["corrector_iters"] >= 1
            assert rb["corrector_iters"] > ra["corrector_iters"]
        np.testing.assert_allclose(_state(exact)[0], _state(rough)[0], rtol=1e-8)


def test_first_step_under_a_trial_constraint_fails_untouched():
    p = make()
    p.solver.set_trial_constraint(p.provider)
    before = _state(p)
    rec = step(p, 1e-3, 0)
    assert not rec["accepted"]
    assert rec["failure"] == "predictor_failed:trial_needs_secant" and rec["cutbacks"] == 0
    after = _state(p)
    assert np.array_equal(before[0], after[0]) and before[1:] == after[1:]
    assert p.calls["provider"] == 0


def test_the_constraint_changes_only_between_steps():
    p = make()
    k, ds = _to_energy(p)
    base = _state(p)
    inner = p.provider

    def switching():
        p.indirect()
        return inner()

    p.solver.set_trial_constraint(switching, previous_measure=ds)
    with pytest.raises(RuntimeError, match="inside a step"):
        step(p, ds, k)
    after = _state(p)
    assert np.array_equal(base[0], after[0]) and base[1:] == after[1:]
    assert p.solver.constraint_kind == "trial"

    def resetting():
        p.solver.set_trial_constraint(inner)
        return inner()

    p.solver.set_trial_constraint(resetting, previous_measure=ds)
    with pytest.raises(RuntimeError, match="inside a step"):
        step(p, ds, k)
    p.solver.set_trial_constraint(inner, previous_measure=ds)
    assert step(p, ds, k)["accepted"]
    p.indirect()
    assert p.solver.constraint_kind == "linear"
    p.solver.set_linear_constraint(None, 0.0)
    assert p.solver.constraint_kind == "spherical"


def test_guards_under_a_trial_constraint():
    """No measure reversal; step growth from the second step under the same provider and units
    (and again after a units change); the residual guard is recorded."""
    p = make()
    k, ds = _to_energy(p)
    recs = []
    for j in range(4):
        rec = step(p, ds, k + j)
        assert rec["accepted"]
        recs.append(rec)
    assert all(r["measure_reversal"] is None for r in recs)
    assert recs[0]["step_growth"] is None
    assert all(r["step_growth"] == pytest.approx(1.0, rel=1e-6) for r in recs[1:])
    assert all(r["residual_growth"] >= 1.0 for r in recs)
    p.solver.set_trial_constraint(p.provider, previous_measure=ds, units="other")
    rec = step(p, ds, k + 4)
    assert rec["accepted"] and rec["step_growth"] is None
    # The growth guard compares and refuses under the trial constraint (a limit below the
    # ratio ~1 of these steps), every cut-back alike; the base is kept.
    q = make()
    k, ds = _to_energy(q)
    assert step(q, ds, k)["accepted"]
    q.solver.max_step_growth = 0.5
    base = _state(q)
    rec = step(q, ds, k + 1)
    assert not rec["accepted"] and rec["failure"] == "step_rejected:step_growth"
    after = _state(q)
    assert np.array_equal(base[0], after[0]) and base[1:] == after[1:]


def test_admissibility_refusal_is_cut_back_and_replayed_bit_for_bit():
    """A refused attempt goes back to the base exactly: the step then equals a step taken with
    the cut-back arc length from the start."""
    a, b = make(), make()
    ka, ds = _to_energy(a)
    kb, _ = _to_energy(b)
    seen = []

    def admissible(record):
        seen.append(record["constraint_measure"])
        return "nose_lifted" if len(seen) == 1 else None

    a.solver.set_trial_constraint(a.provider, previous_measure=ds, admissible=admissible)
    b.solver.set_trial_constraint(b.provider, previous_measure=ds)
    ra = step(a, 2.0 * ds, ka)
    rb = step(b, a.solver.ds_shrink * 2.0 * ds, kb)
    assert ra["accepted"] and rb["accepted"] and ra["cutbacks"] == 1
    assert a.tx.rollbacks == 1 and b.tx.rollbacks == 0
    assert seen[0] == pytest.approx(2.0 * ds, rel=1e-9)
    sa, sb = _state(a), _state(b)
    assert np.array_equal(sa[0], sb[0]) and sa[1:] == sb[1:]
    assert ra["lam"] == rb["lam"]


def test_a_trial_step_that_cannot_reach_its_target_rolls_back_and_indirect_control_resumes():
    """Past full separation no positive dissipation is attainable: the energy step exhausts its
    cut-backs, the state is the base bit for bit, and an indirect step continues from it."""
    p = make(max_cutbacks=3)
    k, _ = _to_energy(p)
    remaining = G - p.D()
    while remaining > 1e-6:
        rec = step(p, min(0.5 * remaining, 0.02), k)
        assert rec["accepted"], rec
        k += 1
        remaining = G - p.D()
    base = _state(p)
    rec = step(p, 10.0 * remaining + 1e-3, k)
    assert not rec["accepted"] and rec["cutbacks"] == 3
    assert rec["failure"].startswith("corrector_failed:")
    after = _state(p)
    assert np.array_equal(base[0], after[0]) and base[1:] == after[1:]
    p.indirect()
    rec = step(p, 2e-3, k)
    assert rec["accepted"] and float(p.solver.lam[None]) != base[1]
    assert rec["measure_reversal"] is not None  # the indirect guard applies again


def test_previous_measure_scales_the_first_secant():
    """With ``previous_measure`` the first energy trial is the last increment scaled by
    ``ds / previous_measure``; its predictor measure is then close to ``ds``."""
    p = make()
    k, ds = _to_energy(p)
    rec = step(p, 0.5 * ds, k)
    assert rec["accepted"]
    assert rec["dlam_pred"] == pytest.approx(rec["dlam"], rel=0.2)
    with pytest.raises(ValueError):
        p.solver.set_trial_constraint(p.provider, previous_measure=0.0)
    with pytest.raises(TypeError):
        p.solver.set_trial_constraint(object())
    assert math.isfinite(rec["lam"])


# ----------------------------------------------------------------------------- second review


def test_without_previous_measure_cut_back_retries_scale_the_secant():
    """Without ``previous_measure`` the first attempt predicts by the whole last increment
    (scale 1); a cut-back retry predicts by that increment times ds_retry / ds_first, so a
    cut-back shrinks the prediction (it used to repeat the scale 1 on every retry)."""
    p = make(max_cutbacks=4)
    k, ds = _to_energy(p)
    solver = p.solver
    dlam_prev = float(solver.dlam_prev[None])
    refused = {"n": 0}

    def refuse_first(record):
        refused["n"] += 1
        return "first_attempt" if refused["n"] == 1 else None

    solver.set_trial_constraint(p.provider, admissible=refuse_first, units="J/m^2")
    rec = step(p, ds, k)
    assert rec["accepted"] and rec["cutbacks"] == 1 and refused["n"] == 2
    assert rec["ds"] < ds
    assert rec["dlam_pred"] == pytest.approx(dlam_prev * rec["ds"] / ds, rel=1e-12)
    assert abs(rec["constraint_measure"] - rec["ds"]) <= 1e-10 * rec["ds"]


def test_without_previous_measure_the_first_attempt_is_unchanged():
    """No cut-back: the first attempt's scale is 1, as before."""
    p = make()
    k, ds = _to_energy(p)
    dlam_prev = float(p.solver.dlam_prev[None])
    p.solver.set_trial_constraint(p.provider, units="J/m^2")
    rec = step(p, ds, k)
    assert rec["accepted"] and rec["cutbacks"] == 0
    assert rec["dlam_pred"] == pytest.approx(dlam_prev, rel=1e-12)


# A provider with dM/dlambda != 0: M2 = D(u) - D(base) + alpha (lambda - lambda_base). On the
# softening line T(s) = SIG (DF - s) / (DF - D0), so dlambda/ds = 1 - SIG / ((DF - D0) KB) and
# the pivot grad M . b + dM/dlambda = (dD/ds + alpha dlambda/ds) ds/dlambda is constant: alpha
# sets its cancellation exactly.
_DLAM_DS = 1.0 - SIG / ((DF - D0) * KB)
_G_SOFT = 0.5 * K * RHO * D0  # dD/ds on the softening line
_ALPHA_CANCEL = -_G_SOFT / _DLAM_DS  # pivot zero


def _lambda_provider(p, alpha, base, report_dlam=True):
    def provider():
        m, grad, _ = p.provider()
        lam = float(p.solver.lam[None])
        return m + alpha * (lam - base["lam"]), grad, alpha if report_dlam else 0.0

    return provider


def _m2_reference(s0, lam0, alpha, ds):
    """Opening where M2 = ds on the analytic path, by bisection (not the solver's algebra)."""

    def f(s):
        return float(d_of(s) - d_of(s0)) + alpha * (float(lam_of(s)) - lam0) - ds

    lo, hi = s0, DF
    assert f(lo) < 0.0 < f(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        lo, hi = (mid, hi) if f(mid) < 0.0 else (lo, mid)
    return 0.5 * (lo + hi)


def _softening_base(p):
    k, _ = _to_energy(p)
    s0 = p.s()
    assert D0 < s0 < 0.5 * DF
    return k, s0, float(p.solver.lam[None])


@pytest.mark.parametrize(
    ("alpha", "tol_c"),
    [(0.3, 1e-10), (-0.4, 1e-10), (_ALPHA_CANCEL * (1.0 - 1e-6), 1e-7)],
    ids=["positive", "negative", "pivot_cancelled_to_1e-6"],
)
def test_provider_with_a_load_derivative_meets_m_on_the_path(alpha, tol_c):
    """dM/dlambda = alpha enters the bordered pivot: moderate values of either sign and a pivot
    cancelled to a relative 1e-6 converge to the opening where M2 = ds on the analytic path.
    Cancelled, ds is about 1e-8 while M is a difference of O(1) terms (rounding about 1e-16),
    so the constraint tolerance there is 1e-7."""
    p = make()
    k, s0, lam0 = _softening_base(p)
    slope = _G_SOFT + alpha * _DLAM_DS  # dM2/ds > 0 in every case
    assert slope > 0.0
    ds = slope * 0.05 * (DF - s0)  # a target 5 % of the way to DF
    p.solver.set_trial_constraint(_lambda_provider(p, alpha, {"lam": lam0}), units="mixed")
    rec = p.solver.step(p.u, p.R, ds, tol=TOL, tol_constraint=tol_c, step_idx=k, transaction=p.tx)
    assert rec["accepted"], rec
    s_ref = _m2_reference(s0, lam0, alpha, ds)
    # Conditioning: an error e in M moves s by e / slope.
    assert p.s() == pytest.approx(s_ref, rel=1e-8, abs=10.0 * tol_c * ds / slope)
    assert float(p.solver.lam[None]) == pytest.approx(float(lam_of(s_ref)), abs=1e-8)
    assert rec["constraint_measure"] == pytest.approx(ds, rel=tol_c)
    assert rec["corrector_iters"] <= 3  # linear on the softening line: Newton is exact


def test_provider_load_derivative_is_used_not_dropped():
    """The same M2 reported with dM/dlambda = 0 is an inexact border: it needs more corrector
    iterations, or fails, where the exact one converges at once."""
    exact, dropped = make(), make()
    k, s0, lam0 = _softening_base(exact)
    _softening_base(dropped)
    alpha = 0.3
    ds = (_G_SOFT + alpha * _DLAM_DS) * 0.05 * (DF - s0)
    exact.solver.set_trial_constraint(_lambda_provider(exact, alpha, {"lam": lam0}))
    dropped.solver.set_trial_constraint(
        _lambda_provider(dropped, alpha, {"lam": lam0}, report_dlam=False)
    )
    ra, rb = step(exact, ds, k), step(dropped, ds, k)
    assert ra["accepted"]
    assert (not rb["accepted"]) or rb["corrector_iters"] > ra["corrector_iters"]


def test_cancelled_provider_pivot_is_refused_and_leaves_the_base():
    """A pivot cancelled below the floor is a singular bordered system: the attempt fails by
    name before any correction and the base (u, lambda, committed damage) is untouched."""
    p = make(pivot_floor=1e-10)
    k, _, lam0 = _softening_base(p)
    before = _state(p)
    alpha = _ALPHA_CANCEL * (1.0 - 1e-13)
    p.solver.set_trial_constraint(_lambda_provider(p, alpha, {"lam": lam0}), units="mixed")
    rec = step(p, 1e-6, k)
    assert not rec["accepted"]
    assert "singular_bordered_pivot" in (rec.get("last_failure") or rec["failure"])
    u, lam, dc = _state(p)
    assert np.array_equal(u, before[0]) and lam == before[1] and dc == before[2]


# ----------------------------------------------------------------------------- secant_state


def test_secant_state_is_the_secant_prediction_and_restores_the_base_bit_for_bit():
    """Inside ``secant_state`` the state is base + last increment; on exit the base is back
    to the last bit and the next step is the step of a run that never entered it."""
    clean, probe = make(), make()
    for q in (clean, probe):
        for k in range(3):
            assert step(q, 1e-3, k)["accepted"]
    s = probe.solver
    u0, lam0 = probe.u.to_numpy().copy(), float(s.lam[None])
    du, dlam = s.du_prev.to_numpy().copy(), float(s.dlam_prev[None])
    with s.secant_state(probe.u):
        assert np.array_equal(probe.u.to_numpy(), u0 + du)
        assert float(s.lam[None]) == lam0 + dlam
        probe.provider()  # a measure evaluated there
    assert np.array_equal(probe.u.to_numpy(), u0) and float(s.lam[None]) == lam0
    ra, rb = step(clean, 1e-3, 3), step(probe, 1e-3, 3)
    assert ra["lam"] == rb["lam"] and np.array_equal(clean.u.to_numpy(), probe.u.to_numpy())


def test_secant_state_is_refused_before_an_increment_and_inside_a_step():
    p = make()
    with pytest.raises(RuntimeError, match="accepted increment"), p.solver.secant_state(p.u):
        pass
    assert step(p, 1e-3, 0)["accepted"]
    seen = {}

    def nested(record):
        try:
            with p.solver.secant_state(p.u):
                pass
        except RuntimeError as exc:
            seen["error"] = str(exc)
        return None

    p.tx.check = nested
    assert step(p, 1e-3, 1)["accepted"]
    assert "between steps" in seen["error"]


def test_secant_state_refuses_nesting_and_a_step_inside_it_and_keeps_the_base():
    """Nested probes would share the start-state backups (the inner one overwrites them with
    the predicted state, so the outer exit would restore the wrong base), and a step taken
    inside a probe would start from the prediction and overwrite the same buffers. Both are
    refused; the base is restored bit for bit and the solver is usable after the refusals."""
    clean, p = make(), make()
    for q in (clean, p):
        for k in range(2):
            assert step(q, 1e-3, k)["accepted"]
    s = p.solver
    u0, lam0 = p.u.to_numpy().copy(), float(s.lam[None])
    with s.secant_state(p.u):
        with pytest.raises(RuntimeError, match="nest"), s.secant_state(p.u):
            pass
        with pytest.raises(RuntimeError, match="secant_state"):
            step(p, 1e-3, 2)
    assert np.array_equal(p.u.to_numpy(), u0) and float(s.lam[None]) == lam0
    ra, rb = step(clean, 1e-3, 2), step(p, 1e-3, 2)
    assert ra["lam"] == rb["lam"] and np.array_equal(clean.u.to_numpy(), p.u.to_numpy())


def test_secant_state_restores_the_base_when_the_body_raises():
    """A measure that raises inside the probe leaves the base as it was, and the probe can
    be entered again."""
    p = make()
    for k in range(2):
        assert step(p, 1e-3, k)["accepted"]
    s = p.solver
    u0, lam0 = p.u.to_numpy().copy(), float(s.lam[None])
    with pytest.raises(ZeroDivisionError), s.secant_state(p.u):
        raise ZeroDivisionError("measure failed")
    assert np.array_equal(p.u.to_numpy(), u0) and float(s.lam[None]) == lam0
    with s.secant_state(p.u):
        pass
    assert np.array_equal(p.u.to_numpy(), u0) and float(s.lam[None]) == lam0
