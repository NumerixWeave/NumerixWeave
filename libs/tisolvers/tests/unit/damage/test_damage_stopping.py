"""Stopping and reductions shared by the constrained damage solvers: state-aware absolute
stopping, gradient-unit certification, the compensated projected-gradient and masked-dot
reductions, and the backend reduction-dtype policy of the device scalars.
"""

# NOTE: no ``from __future__ import annotations`` (Taichi annotation gotcha).
import math

import numpy as np
import pytest
import taichi as ti

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels below.
from tisolvers.damage import (
    DamageLayout,
    FISTASolver,
    HybridDamageSolver,
    PDASCGSolver,
    PDASVISolver,
)
from tisolvers.utils.layout import Layout

N = 65


RHS_VALUE = 1.5e-3  # puts the unconstrained peak just past the ub, so the box bites


LB_VALUE = 0.3


LIPSCHITZ = 4.0  # Gershgorin bound of the unscaled 1D Laplacian


@ti.kernel
def _apply_unscaled_laplacian(y: ti.template(), x: ti.template()):
    """``y = -x'' `` with Dirichlet rows replaced by identity (unscaled)."""
    for i in range(N):
        if i == 0 or i == N - 1:
            y[i] = x[i]
        else:
            y[i] = 2.0 * x[i] - x[i - 1] - x[i + 1]


def _laplacian_operator_matrix():
    """Dense form of :func:`_apply_unscaled_laplacian` (numpy reference)."""
    a = np.zeros((N, N))
    a[0, 0] = 1.0
    a[N - 1, N - 1] = 1.0
    for i in range(1, N - 1):
        a[i, i - 1] = -1.0
        a[i, i] = 2.0
        a[i, i + 1] = -1.0
    return a


def _build_fista(name, reduction_mode="kahan"):
    layout = DamageLayout(ndim=1, dims=(N,), kind="scalar")
    solver = FISTASolver(layout, dtype=ti.f64, reduction_mode=reduction_mode, name=name)
    solver.finalize()
    d = ti.field(ti.f64, shape=(N,))
    lb = ti.field(ti.f64, shape=(N,))
    rhs = ti.field(ti.f64, shape=(N,))
    rhs.from_numpy(np.full(N, RHS_VALUE))
    lb.from_numpy(np.full(N, LB_VALUE))
    solver.set_operator(_apply_unscaled_laplacian)
    solver.set_rhs(rhs)
    return solver, d, lb


def _build_pdas(name="pdas", inner_method="cg"):
    layout = DamageLayout(ndim=1, dims=(N,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f64, inner_method=inner_method)
    solver.finalize()
    d = ti.field(ti.f64, shape=(N,))
    lb = ti.field(ti.f64, shape=(N,))
    rhs = ti.field(ti.f64, shape=(N,))
    rhs.from_numpy(np.full(N, RHS_VALUE))
    lb.from_numpy(np.full(N, LB_VALUE))
    solver.set_operator(_apply_unscaled_laplacian)
    solver.set_rhs(rhs)
    return solver, d, lb


def _converged_reference():
    """A deeply converged FISTA iterate, used as the "right answer"."""
    solver, d, lb = _build_fista("gold")
    solver.solve(d, lb, lipschitz=LIPSCHITZ, max_iter=20_000, tol=1e-13, verbose=0)
    return d.to_numpy()


def _expected_stats(d_np, g_np, lb_np, ub, step):
    """numpy reference for ``r = d - clamp(d - step*g, lb, ub)``."""
    r = d_np - np.clip(d_np - step * g_np, lb_np, ub)
    return float(np.linalg.norm(r)), int(np.count_nonzero(r)), float(np.max(np.abs(r)))


# --------------------------------------------------------------------------
# (a) criterion math on synthetic residual fields
# --------------------------------------------------------------------------


def test_projected_grad_stats_matches_numpy_reference():
    """L2 / active-count / L_inf agree with a hand-computed numpy residual."""
    solver, d, lb = _build_fista("stats")
    g = ti.field(ti.f64, shape=(N,))

    d_np = np.full(N, LB_VALUE)  # sitting exactly on the lower bound
    lb_np = np.full(N, LB_VALUE)
    g_np = _laplacian_operator_matrix() @ d_np - np.full(N, RHS_VALUE)
    d.from_numpy(d_np)
    g.from_numpy(g_np)

    step = 1.0 / LIPSCHITZ
    l2, n_active, linf = solver.projected_grad_stats(d, g, lb, 1.0, step)
    exp_l2, exp_n, exp_inf = _expected_stats(d_np, g_np, lb_np, 1.0, step)

    assert n_active == exp_n
    # Both Dirichlet rows are pinned: there ``g = d - rhs = 0.2985 > 0`` pushes
    # the iterate below its lower bound, the projection clamps it straight back
    # and the residual is EXACTLY zero. Every interior row has ``A d = 0`` for a
    # constant ``d``, so ``g = -rhs < 0`` and the row moves.
    assert n_active == N - 2
    assert l2 == pytest.approx(exp_l2, rel=1e-12)
    assert linf == pytest.approx(exp_inf, rel=1e-12)


def test_state_aware_residual_is_min_of_linf_and_rms():
    """The scalar criterion is exactly ``min(L_inf, L2/sqrt(N_active))``."""
    f = FISTASolver.state_aware_residual
    # Flat residual: RMS == L_inf, so the min is that common value.
    assert f(np.sqrt(100) * 1e-3, 100, 1e-3) == pytest.approx(1e-3)
    # One hot voxel among many: RMS is far below L_inf and wins.
    assert f(1e-3, 10_000, 1e-3) == pytest.approx(1e-5)
    # A single active voxel: RMS == L2 == L_inf.
    assert f(7.0, 1, 7.0) == pytest.approx(7.0)
    # Fully pinned: no component may move, so the point IS stationary.
    assert f(0.0, 0, 0.0) == 0.0


def test_state_aware_criterion_is_grid_size_independent():
    """Refining the grid at fixed per-voxel residual must not move the metric."""
    per_voxel = 3.0e-4
    metrics, l2_norms = [], []
    for n_active in (100, 10_000, 1_000_000):
        l2 = per_voxel * np.sqrt(n_active)
        l2_norms.append(l2)
        metrics.append(FISTASolver.state_aware_residual(l2, n_active, per_voxel))
    assert l2_norms[-1] / l2_norms[0] == pytest.approx(100.0)
    assert metrics == pytest.approx([per_voxel] * 3)


def test_pairwise_and_kahan_stats_agree():
    """The legacy single-atomic reduction path reports the same statistics."""
    d_np = np.full(N, LB_VALUE)
    g_np = _laplacian_operator_matrix() @ d_np - np.full(N, RHS_VALUE)
    step = 1.0 / LIPSCHITZ
    exp = _expected_stats(d_np, g_np, np.full(N, LB_VALUE), 1.0, step)

    for mode in ("kahan", "pairwise"):
        solver, d, lb = _build_fista(f"red_{mode}", reduction_mode=mode)
        g = ti.field(ti.f64, shape=(N,))
        d.from_numpy(d_np)
        g.from_numpy(g_np)
        l2, n_active, linf = solver.projected_grad_stats(d, g, lb, 1.0, step)
        assert n_active == exp[1]
        assert l2 == pytest.approx(exp[0], rel=1e-12)
        assert linf == pytest.approx(exp[2], rel=1e-12)


# --------------------------------------------------------------------------
# (b) a plateauing solve terminates under the new criteria
#
# This group pins ``adaptive_restart=False``. The plateau these tests document
# is the UN-RESTARTED Nesterov orbit, which is what the solver did when the
# state-aware knobs were designed; the O'Donoghue-Candès gradient restart
# (the default) removes it on this problem outright — see ``test_fista.py``. Pinning the flag keeps
# these tests measuring the STOPPING CRITERIA rather than the momentum scheme.
# --------------------------------------------------------------------------

_NO_RESTART = {"adaptive_restart": False}


def test_legacy_absolute_test_plateaus_on_this_problem():
    """Baseline for the two tests below: 2000 iterations, still not converged."""
    solver, d, lb = _build_fista("plateau_base")
    res = solver.solve(
        d, lb, lipschitz=LIPSCHITZ, max_iter=2000, tol=1e-9, verbose=0, **_NO_RESTART
    )
    assert res["converged"] is False
    assert res["iterations"] == 2000
    # Flat-ish plateau well above the requested tolerance — exactly the campaign
    # signature, at this problem's scale.
    assert res["residual_norm"] > 1e-9


def test_dtol_cuts_the_plateau_and_lands_near_the_converged_iterate():
    """``dtol`` stops the plateau burn early, at a physically usable iterate."""
    gold = _converged_reference()

    solver, d, lb = _build_fista("plateau_dtol")
    res = solver.solve(
        d, lb, lipschitz=LIPSCHITZ, max_iter=2000, tol=1e-9, dtol=1e-5, verbose=0, **_NO_RESTART
    )

    assert res["converged"] is True
    assert res["stop_reason"] == "dtol"
    assert res["iterations"] < 2000
    assert res["delta_inf"] < 1e-5
    # The saved iterations are the tail crawl, not the solution: the stopped
    # iterate is within 1e-3 of the converged one on a field whose peak is 1.0.
    assert np.max(np.abs(d.to_numpy() - gold)) < 1e-3


def test_atol_state_converges_a_plateauing_solve():
    """``atol_state`` accepts a per-voxel-converged plateau the L2 test rejects."""
    gold = _converged_reference()

    solver, d, lb = _build_fista("plateau_state")
    res = solver.solve(
        d,
        lb,
        lipschitz=LIPSCHITZ,
        max_iter=2000,
        tol=1e-9,
        atol_state=1e-7,
        verbose=0,
        **_NO_RESTART,
    )

    assert res["converged"] is True
    assert res["stop_reason"] == "atol_state"
    assert res["iterations"] < 2000
    assert res["state_residual"] < 1e-7
    # The reported evidence is internally consistent...
    assert res["state_residual"] == pytest.approx(
        FISTASolver.state_aware_residual(res["residual_norm"], res["n_active"], res["pg_inf_norm"]),
        rel=1e-12,
    )
    # ...and the state-aware metric is genuinely LOOSER than the raw L2 norm
    # here — that is the mechanism, not a coincidence of tolerances. On this
    # problem ~60 of 65 rows are free, so the RMS branch wins by ~sqrt(60).
    assert res["n_active"] > 1
    assert res["state_residual"] < res["residual_norm"]
    assert np.max(np.abs(d.to_numpy() - gold)) < 1e-3


@pytest.mark.parametrize(
    ("relief", "value", "reason"),
    [
        ("atol_state", 1.0, "atol_state_uncertified"),
        ("dtol", 1.0, "dtol_uncertified"),
    ],
)
def test_relief_thresholds_cannot_bypass_a_natural_map_certificate(relief, value, reason):
    """A work-limit threshold may return progress, but cannot certify the box QP."""
    solver, d, lb = _build_fista(f"uncertified_{relief}")
    result = solver.solve(
        d,
        lb,
        lipschitz=LIPSCHITZ,
        max_iter=20,
        check_interval=10,
        tol=1e-30,
        stop_units="gradient",
        certificate_scale=1.0,
        certificate_tol=1e-12,
        verbose=0,
        **{relief: value},
    )

    assert result["converged"] is False
    assert result["stop_reason"] == reason
    assert result["iterations"] == 10
    assert result["projected_residual_inf"] > result["certificate_tol"]


def test_new_criteria_agree_with_the_legacy_test_where_it_converges():
    """Where the legacy test does converge, the new knobs pick the same answer."""
    solver_a, d_a, lb_a = _build_fista("agree_a")
    res_a = solver_a.solve(d_a, lb_a, lipschitz=LIPSCHITZ, max_iter=20_000, tol=1e-11, verbose=0)
    assert res_a["converged"] is True
    assert res_a["stop_reason"] == "pg_norm"

    solver_b, d_b, lb_b = _build_fista("agree_b")
    res_b = solver_b.solve(
        d_b,
        lb_b,
        lipschitz=LIPSCHITZ,
        max_iter=20_000,
        tol=1e-11,
        atol_state=1e-13,
        dtol=1e-15,
        verbose=0,
    )
    assert res_b["converged"] is True
    assert np.max(np.abs(d_a.to_numpy() - d_b.to_numpy())) < 1e-8


# --------------------------------------------------------------------------
# (c) backward compatibility
# --------------------------------------------------------------------------


def test_knobs_off_leave_the_iteration_trace_untouched():
    """Neutralised knobs must not perturb the iterate by a single bit."""
    solver_a, d_a, lb_a = _build_fista("compat_a")
    res_a = solver_a.solve(d_a, lb_a, lipschitz=LIPSCHITZ, max_iter=400, tol=1e-9, verbose=0)

    solver_b, d_b, lb_b = _build_fista("compat_b")
    res_b = solver_b.solve(
        d_b,
        lb_b,
        lipschitz=LIPSCHITZ,
        max_iter=400,
        tol=1e-9,
        atol_state=0.0,
        dtol=0.0,
        verbose=0,
    )

    assert res_a["iterations"] == res_b["iterations"]
    assert res_a["converged"] == res_b["converged"]
    assert res_a["residual_norm"] == res_b["residual_norm"]
    assert np.array_equal(d_a.to_numpy(), d_b.to_numpy())


# --------------------------------------------------------------------------
# PDAS-VI outer test
# --------------------------------------------------------------------------


def test_pdas_vi_atol_state_uses_the_state_aware_metric():
    """PDAS-VI's outer pg test switches to ``min(L_inf, RMS-active)``."""
    solver, d, lb = _build_pdas("pdas_state")
    res = solver.solve(
        d,
        lb,
        max_pdas_iter=25,
        inner_maxiter=500,
        tol_pdas=1e-30,  # unreachable, and deliberately bypassed by atol_state
        atol_state=1e-8,
        verbose=0,
    )
    assert res["status"] == "converged"
    assert res["atol_state"] == 1e-8
    assert res["pg_metric"] <= 1e-8
    assert res["pg_n_active"] > 1
    assert res["pg_metric"] == pytest.approx(
        PDASVISolver.state_aware_residual(res["pg_norm"], res["pg_n_active"], res["pg_inf_norm"]),
        rel=1e-12,
    )


def test_pdas_vi_default_path_reports_raw_l2_metric():
    """Without ``atol_state`` the outer test is the historical ``||pg||_2``."""
    solver, d, lb = _build_pdas("pdas_default")
    res = solver.solve(d, lb, max_pdas_iter=25, inner_maxiter=500, tol_pdas=1e-7, verbose=0)
    assert res["atol_state"] is None
    assert res["pg_metric"] == res["pg_norm"]
    assert res["pg_n_active"] == -1


def test_active_frac_cap_exits_unconverged_and_keeps_progress():
    """Owner relief valve (2026-08-21): broad nucleation exits UNCONVERGED."""
    solver, d, lb = _build_fista("active_cap")
    d.from_numpy(np.full(N, LB_VALUE))
    solver.solve(
        d,
        lb,
        lipschitz=LIPSCHITZ,
        max_iter=500,
        tol=1e-12,
        atol_state=1e-12,
        active_frac_cap=1e-6,
        verbose=0,
    )
    diag = solver.diagnostics
    assert diag["converged"] is False
    assert diag["stop_reason"] == "active_frac_cap"
    assert diag["iterations"] < 500
    moved = np.abs(d.to_numpy() - np.full(N, LB_VALUE)).max()
    assert moved > 0.0


RHS_PHYS = 1.5e-3  # puts the unconstrained peak past ub = 1, so the box bites


N_SMALL = 65


H_SMALL = 1.0 / (N_SMALL - 1)


INV_H2_SMALL = 1.0 / (H_SMALL * H_SMALL)


N_BIG = 2049


H_BIG = 1.0 / (N_BIG - 1)


INV_H2_BIG = 1.0 / (H_BIG * H_BIG)


@ti.kernel
def _apply_small(y: ti.template(), x: ti.template()):
    for i in range(N_SMALL):
        if i == 0 or i == N_SMALL - 1:
            y[i] = x[i] * INV_H2_SMALL
        else:
            y[i] = (2.0 * x[i] - x[i - 1] - x[i + 1]) * INV_H2_SMALL


@ti.kernel
def _apply_big(y: ti.template(), x: ti.template()):
    for i in range(N_BIG):
        if i == 0 or i == N_BIG - 1:
            y[i] = x[i] * INV_H2_BIG
        else:
            y[i] = (2.0 * x[i] - x[i - 1] - x[i + 1]) * INV_H2_BIG


class Vehicle:
    def __init__(self, n: int, inv_h2: float, apply):
        self.n, self.inv_h2, self.apply = n, inv_h2, apply
        self.lipschitz = 4.0 * inv_h2
        self.b = np.full(n, RHS_PHYS * inv_h2)
        self.lb = np.full(n, LB_VALUE)
        a = np.zeros((n, n))
        a[0, 0] = a[n - 1, n - 1] = inv_h2
        for i in range(1, n - 1):
            a[i, i - 1] = a[i, i + 1] = -inv_h2
            a[i, i] = 2.0 * inv_h2
        self.A = a

    def build(self, cls, **kw):
        layout = DamageLayout(ndim=1, dims=(self.n,), kind="scalar")
        solver = cls(layout, dtype=ti.f64, **kw)
        if hasattr(solver, "finalize"):
            solver.finalize()
        d = ti.field(ti.f64, shape=(self.n,))
        lb = ti.field(ti.f64, shape=(self.n,))
        rhs = ti.field(ti.f64, shape=(self.n,))
        rhs.from_numpy(self.b)
        lb.from_numpy(self.lb)
        d.from_numpy(self.lb)
        solver.set_operator(self.apply)
        solver.set_rhs(rhs)
        return solver, d, lb

    def pg_inf(self, x):
        """KKT residual in gradient units: ``||x - P(x - grad)||_inf``."""
        g = self.A @ x - self.b
        return float(np.max(np.abs(x - np.clip(x - g, self.lb, 1.0))))

    def reference(self):
        """A tightly converged solution (gradient-unit PDAS-CG)."""
        solver, d, lb = self.build(PDASCGSolver, name="ref")
        diag = solver.solve(
            d,
            lb,
            max_pdas_iter=50,
            max_cg_iter=20000,
            tol_pdas=1e-6,
            tol_cg=1e-12,
            atol_state=1e-7,
            inner_atol=1e-8,
            verbose=0,
        )
        assert diag["converged"], diag
        x = d.to_numpy()
        assert self.pg_inf(x) < 1e-6  # gradients are O(1e3) on the big vehicle: f64 floor ~1e-9
        assert x.max() > LB_VALUE + 0.1  # the box bites: not a trivial problem
        return x


def _small():
    return Vehicle(N_SMALL, INV_H2_SMALL, _apply_small)


def _big():
    return Vehicle(N_BIG, INV_H2_BIG, _apply_big)


# --------------------------------------------------------------------------
# FISTA
# --------------------------------------------------------------------------
def test_step_units_certify_a_far_iterate_on_a_stiff_operator():
    v = _small()
    x_ref = v.reference()
    solver, d, lb = v.build(FISTASolver, name="fista_step")
    diag = solver.solve(
        d, lb, lipschitz=v.lipschitz, max_iter=20000, tol=1e-6, atol_state=1e-6, verbose=0
    )
    x = d.to_numpy()
    assert diag["converged"] and diag["stop_units"] == "step"
    # its own residual is the gradient / L: "1e-6" here is a gradient of ~1e-2
    assert diag["projected_residual_inf"] < 1e-5
    assert v.pg_inf(x) > 1e-3
    assert v.pg_inf(x) / diag["projected_residual_inf"] > 1e3
    assert np.max(np.abs(x - x_ref)) > 1e-5


def test_gradient_units_certify_the_kkt_residual():
    v = _small()
    x_ref = v.reference()
    solver, d, lb = v.build(FISTASolver, name="fista_grad")
    diag = solver.solve(
        d,
        lb,
        lipschitz=v.lipschitz,
        max_iter=200000,
        tol=1e-7,
        atol_state=1e-6,
        stop_units="gradient",
        verbose=0,
    )
    x = d.to_numpy()
    assert diag["converged"] and diag["stop_units"] == "gradient"
    assert diag["stop_reason"] in ("pg_norm", "atol_state")
    # the certified residual IS the KKT residual
    assert diag["projected_residual_inf"] == pytest.approx(v.pg_inf(x), rel=1e-6, abs=1e-12)
    assert v.pg_inf(x) < 1e-5
    assert np.max(np.abs(x - x_ref)) < 1e-6


def test_gradient_units_do_not_change_the_iteration_itself():
    """Only the certification differs: the iterates stay bit-identical across checks."""
    v = _small()
    a, da, lba = v.build(FISTASolver, name="a")
    b, db, lbb = v.build(FISTASolver, name="b")
    a.solve(da, lba, lipschitz=v.lipschitz, max_iter=50, tol=1e-30, verbose=0)
    b.solve(
        db, lbb, lipschitz=v.lipschitz, max_iter=50, tol=1e-30, stop_units="gradient", verbose=0
    )
    np.testing.assert_array_equal(da.to_numpy(), db.to_numpy())


def test_fista_rejects_unknown_stop_units():
    v = _small()
    solver, d, lb = v.build(FISTASolver, name="bad")
    with pytest.raises(ValueError, match="stop_units"):
        solver.solve(d, lb, lipschitz=v.lipschitz, max_iter=10, stop_units="phi", verbose=0)


# --------------------------------------------------------------------------
# PDAS-CG and hybrid (large vehicle: CG cannot terminate exactly)
# --------------------------------------------------------------------------
def test_pdas_cg_legacy_test_never_converges_and_gradient_test_does():
    v = _big()
    x_ref = v.reference()
    legacy, d1, lb1 = v.build(PDASCGSolver, name="pdas_legacy")
    diag1 = legacy.solve(
        d1, lb1, max_pdas_iter=30, max_cg_iter=300, tol_pdas=1e-6, tol_cg=1e-6, verbose=0
    )
    # the ||b||-relative CG stop leaves an absolute residual far above tol_pdas
    assert not diag1["converged"] and diag1["iterations"] == 30
    assert diag1["stop_units"] == "step"

    fixed, d2, lb2 = v.build(PDASCGSolver, name="pdas_grad")
    diag2 = fixed.solve(
        d2,
        lb2,
        max_pdas_iter=50,
        max_cg_iter=5000,
        tol_pdas=1e-6,
        tol_cg=1e-8,  # the inner stop is max(inner_atol, tol_cg * r0): r0 ~ ||b|| on the first solve
        atol_state=1e-6,
        inner_atol=1e-7,
        verbose=0,
    )
    x = d2.to_numpy()
    assert diag2["converged"] and diag2["stop_units"] == "gradient"
    assert diag2["iterations"] < 50  # a stable active set is not re-solved
    assert diag2["state_residual"] < 1e-6
    assert v.pg_inf(x) < 1e-5
    assert np.max(np.abs(x - x_ref)) < 1e-6


def test_pdas_cg_reports_why_it_stopped_and_the_last_outer_test():
    v = _big()
    capped, d1, lb1 = v.build(PDASCGSolver, name="pdas_capped")
    diag1 = capped.solve(
        d1, lb1, max_pdas_iter=3, max_cg_iter=300, tol_pdas=1e-6, tol_cg=1e-6, verbose=0
    )
    assert not diag1["converged"] and diag1["stop_reason"] == "maxiter"
    assert diag1["iterations"] == 3
    assert diag1["outer_tolerance"] == 1e-6
    # the cap was reached with some part of the outer test still failing
    assert (
        diag1["outer_residual"] >= diag1["outer_tolerance"]
        or diag1["outer_active_set_changes"] != 0
        or diag1["outer_violations"] != 0
    )

    solved, d2, lb2 = v.build(PDASCGSolver, name="pdas_solved")
    diag2 = solved.solve(
        d2,
        lb2,
        max_pdas_iter=50,
        max_cg_iter=5000,
        tol_pdas=1e-6,
        tol_cg=1e-8,
        atol_state=1e-6,
        inner_atol=1e-7,
        verbose=0,
    )
    assert diag2["converged"] and diag2["stop_reason"] == "converged"
    assert diag2["outer_tolerance"] == 1e-6
    assert diag2["outer_residual"] == diag2["state_residual"] < 1e-6
    assert diag2["outer_active_set_changes"] == 0 and diag2["outer_violations"] == 0


def test_pdas_vi_tests_the_iterate_left_by_its_last_solve():
    """A solve that meets the tolerance on its last allowed iteration is converged."""
    probe, d0, lb0 = _build_pdas("pdas_probe")
    full = probe.solve(d0, lb0, max_pdas_iter=25, inner_maxiter=500, tol_pdas=1e-7, verbose=0)
    assert full["status"] == "converged"
    solves = full["pdas_iters"] - 1  # the converging test follows the last solve
    assert solves >= 1

    exact, d1, lb1 = _build_pdas("pdas_exact")
    res = exact.solve(d1, lb1, max_pdas_iter=solves, inner_maxiter=500, tol_pdas=1e-7, verbose=0)
    assert res["status"] == "converged"
    assert res["pdas_iters"] == solves
    assert res["pg_metric"] <= res["pg_thresh"] == 1e-7
    np.testing.assert_allclose(d1.to_numpy(), d0.to_numpy(), rtol=0, atol=1e-14)

    if solves >= 2:
        short, d2, lb2 = _build_pdas("pdas_short")
        res2 = short.solve(
            d2, lb2, max_pdas_iter=solves - 1, inner_maxiter=500, tol_pdas=1e-7, verbose=0
        )
        assert res2["status"] == "max_iters"
        assert res2["pdas_iters"] == solves - 1
        assert res2["pg_thresh"] == 1e-7


def test_hybrid_skip_decision_uses_the_same_units_as_the_pdas_stage():
    v = _big()
    x_ref = v.reference()
    # what FISTA's STEP-scaled residual is after the warm-up (a gradient / L)
    probe, d0, lb0 = v.build(FISTASolver, name="probe")
    r_step = probe.solve(d0, lb0, lipschitz=v.lipschitz, max_iter=50, tol=1e-30, verbose=0)[
        "residual_norm"
    ]
    assert v.pg_inf(d0.to_numpy()) > 1e-2  # ... while the KKT residual is still O(1)
    # legacy: the skip decision compares that step-scaled number with the absolute
    # pdas_tol; any pdas_tol above it skips the PDAS stage and returns the far iterate
    legacy, d1, lb1 = v.build(HybridDamageSolver, name="hyb_legacy")
    diag1 = legacy.solve(
        d1,
        lb1,
        fista_iters=50,
        fista_lipschitz=v.lipschitz,
        pdas_max_iter=50,
        pdas_tol=2.0 * r_step,
        cg_max_iter=5000,
        cg_tol=1e-8,
        verbose=0,
    )
    assert diag1.get("pdas_iterations", 0) == 0 and not diag1["converged"]
    assert v.pg_inf(d1.to_numpy()) > 1e-2

    fixed, d2, lb2 = v.build(HybridDamageSolver, name="hyb_grad")
    diag2 = fixed.solve(
        d2,
        lb2,
        fista_iters=50,
        fista_lipschitz=v.lipschitz,
        pdas_max_iter=50,
        pdas_tol=2.0 * r_step,
        cg_max_iter=5000,
        cg_tol=1e-8,
        atol_state=1e-6,
        inner_atol=1e-7,
        stop_units="gradient",
        verbose=0,
    )
    x = d2.to_numpy()
    assert diag2["converged"] and diag2["pdas_iterations"] >= 1
    assert v.pg_inf(x) < 1e-5
    assert np.max(np.abs(x - x_ref)) < 1e-6


def test_hybrid_counts_belong_to_the_current_solve():
    """A solve that skips the PDAS stage reports no PDAS iterations from an earlier solve."""
    v = _big()
    solver, d, lb = v.build(HybridDamageSolver, name="hyb_counts")
    first = solver.solve(
        d, lb, fista_iters=5, fista_lipschitz=v.lipschitz, pdas_max_iter=3, verbose=0
    )
    assert first["pdas_iterations"] >= 1
    d.from_numpy(v.lb)
    second = solver.solve(
        d, lb, fista_iters=5, fista_lipschitz=v.lipschitz, skip_pdas=True, verbose=0
    )
    assert second["fista_iterations"] == 5
    assert second["pdas_iterations"] == 0
    assert second["total_cg_iterations"] == 0


MODES = ("pairwise", "kahan")


def _fields(solver, names):
    fs = [solver.build_field(n) for n in names]
    solver.place_fields(*fs)
    solver.finalize()
    return fs


@pytest.mark.parametrize("mode", MODES)
def test_projected_grad_norm_matches_reference(mode):
    """||d - proj_[lb,ub](d - step*g)||, the FISTA stopping criterion."""
    n = 200_000
    layout = Layout(ndim=1, dims=(n,), kind="scalar")
    solver = FISTASolver(layout, dtype=ti.f64, reduction_mode=mode)
    d, g, lb = _fields(solver, ["dd", "gg", "lb"])

    rng = np.random.default_rng(31)
    d_np = rng.uniform(0.0, 1.0, n)
    g_np = rng.standard_normal(n) * 10.0
    lb_np = rng.uniform(0.0, 0.5, n)
    d_np = np.maximum(d_np, lb_np)  # feasible start
    d.from_numpy(d_np)
    g.from_numpy(g_np)
    lb.from_numpy(lb_np)

    step, ub = 0.37, 1.0
    got = solver.projected_grad_norm(d, g, lb, ub, step)

    z = d_np - step * g_np
    proj = np.clip(z, lb_np, ub)
    diff = d_np - proj
    truth = math.sqrt(math.fsum((diff * diff).tolist()))
    assert abs(got - truth) <= 1e-12 * max(truth, 1.0)


@pytest.mark.parametrize("mode", MODES)
def test_pdas_masked_dot_matches_reference(mode):
    """<x, y> restricted to the free set (mask == 1)."""
    n = 200_000
    layout = Layout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASCGSolver(layout, dtype=ti.f64, reduction_mode=mode)
    x, y = _fields(solver, ["xx", "yy"])
    mask = ti.field(dtype=ti.i32, shape=(n,))

    rng = np.random.default_rng(32)
    xn = rng.standard_normal(n)
    yn = rng.standard_normal(n)
    mask_np = (rng.random(n) < 0.6).astype(np.int32)
    x.from_numpy(xn)
    y.from_numpy(yn)
    mask.from_numpy(mask_np)

    got = solver.masked_dot(x, y, mask)
    truth = math.fsum((xn * yn * mask_np).tolist())
    assert abs(got - truth) <= 1e-12 * max(abs(truth), 1.0)

    # The mask must actually restrict: the full dot is a different number.
    full = math.fsum((xn * yn).tolist())
    assert abs(full - truth) > 1e-6


@pytest.mark.parametrize("mode", MODES)
def test_pdas_vi_projected_gradient_norm2_matches_reference(mode):
    """||P(d, g)||^2 with the box-active-set projection."""
    n = 100_000
    layout = Layout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f64, reduction_mode=mode)
    d, g, lb = _fields(solver, ["dd", "gg", "lb"])

    rng = np.random.default_rng(33)
    lb_np = rng.uniform(0.0, 0.4, n)
    ub_scalar = 1.0
    eps_x = 1e-6
    # Mix of free, at-lower and at-upper points so all three branches fire.
    d_np = rng.choice([0.0, 1.0, 0.5], size=n) * 0.0 + rng.uniform(0.0, 1.0, n)
    at_lower = rng.random(n) < 0.3
    at_upper = rng.random(n) < 0.3
    d_np[at_lower] = lb_np[at_lower]
    d_np[at_upper] = ub_scalar
    g_np = rng.standard_normal(n)

    d.from_numpy(d_np)
    g.from_numpy(g_np)
    lb.from_numpy(lb_np)

    solver._compute_projected_gradient_norm2(solver.pg_norm2_field, d, g, lb, ub_scalar, eps_x)
    got = float(solver.pg_norm2_field[None])

    pg = g_np.copy()
    lower = d_np <= lb_np + eps_x
    pg[lower] = np.minimum(g_np[lower], 0.0)
    upper = d_np >= ub_scalar - eps_x
    pg[upper] = np.maximum(g_np[upper], 0.0)
    truth = math.fsum((pg * pg).tolist())

    assert abs(got - truth) <= 1e-12 * max(truth, 1.0)
    # Non-trivial: the active-set projection must have changed something.
    assert abs(truth - math.fsum((g_np * g_np).tolist())) > 1.0


def test_damage_reductions_run_at_the_f32_default_dtype():
    """The damage default is ti.f32 fields with an f64 accumulator."""
    n = 50_000
    layout = Layout(ndim=1, dims=(n,), kind="scalar")
    solver = FISTASolver(layout)  # dtype defaults to ti.f32
    d, g, lb = _fields(solver, ["dd", "gg", "lb"])

    rng = np.random.default_rng(34)
    d_np = rng.uniform(0.5, 1.0, n).astype(np.float32)
    g_np = rng.standard_normal(n).astype(np.float32)
    lb_np = np.zeros(n, dtype=np.float32)
    d.from_numpy(d_np)
    g.from_numpy(g_np)
    lb.from_numpy(lb_np)

    got = solver.projected_grad_norm(d, g, lb, 1.0, 1.0)
    z = d_np.astype(np.float64) - g_np.astype(np.float64)
    proj = np.clip(z, lb_np.astype(np.float64), 1.0)
    truth = math.sqrt(math.fsum(((d_np.astype(np.float64) - proj) ** 2).tolist()))
    assert abs(got - truth) <= 1e-5 * max(truth, 1.0)


def _layout() -> DamageLayout:
    return DamageLayout(ndim=1, dims=(8,), kind="scalar")


def test_forced_f32_reduce_policy_reaches_the_new_device_scalars(monkeypatch):
    """Simulate a no-f64 backend ON CPU so the regression is catchable anywhere."""
    import tisolvers.damage.base as damage_base

    monkeypatch.setattr(damage_base, "resolve_reduce_dtype", lambda field_dtype: ti.f32)

    fista = FISTASolver(_layout(), dtype=ti.f32, name="FISTA_f32policy")
    assert fista._reduce_dtype == ti.f32
    assert fista._t_scalar.dtype == ti.f32

    pdas = PDASCGSolver(_layout(), dtype=ti.f32, name="PDAS_f32policy")
    assert pdas._reduce_dtype == ti.f32
    assert pdas._cg_check.dtype == ti.f32
    assert pdas._rz_dev.dtype == ti.f32
    assert pdas._rz_new_dev.dtype == ti.f32
    assert pdas._pAp_dev.dtype == ti.f32
