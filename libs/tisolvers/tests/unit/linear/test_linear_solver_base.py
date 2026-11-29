"""``LinearSolverBase``: the stopping rule, the partitioned compensated dot and fused-update
reductions of every Krylov kernel, and the device stopping decision.
"""

# NOTE: no ``from __future__ import annotations`` here on purpose — it turns
# ``ti.template()`` kernel annotations into strings and Taichi rejects them.
import gc
import math
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.krylov_problems import (
    advection_diffusion_operator,
    new_fields,
)

# NOTE: no ``from __future__ import annotations`` — it stringifies
# ``ti.template()`` annotations and Taichi rejects them.
from tisolvers.linear import (
    BiCGSTABSolver,
    CGPCGSolver,
    FGMRESSolver,
    GMRESSolver,
    GMRESSolverFused,
    LayoutSpec,
    MINRESSolver,
)
from tisolvers.linear.base import LinearSolverBase

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

MODES = ("pairwise", "kahan")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _adversarial_pair(n: int, seed: int = 20260820) -> tuple[np.ndarray, np.ndarray]:
    """Two vectors whose element products span 1e-16..1e16 and alternate sign.

    Log-uniform magnitudes over 1e-8..1e8 with alternating signs: the running
    sum grows to ~1e16 while individual terms reach down to 1e-16, so a naive
    length-n accumulation silently drops the small terms (catastrophic
    cancellation against a large partial sum).
    """
    rng = np.random.default_rng(seed)
    mag_x = 10.0 ** rng.uniform(-8.0, 8.0, n)
    mag_y = 10.0 ** rng.uniform(-8.0, 8.0, n)
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    return (sign * mag_x).astype(np.float64), mag_y.astype(np.float64)


def _solver_with_fields(n: int, names, mode="kahan"):
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    solver = CGPCGSolver(layout, dtype=ti.f64, reduction_mode=mode)
    fields = [solver.build_field(name) for name in names]
    solver.place_fields(*fields)
    solver.finalize()
    return solver, fields


def test_partial_bank_is_well_formed():
    """Every element maps into an existing, in-range partials slot."""
    for dims in ((1000,), (30, 20), (12, 10, 8), (64, 64, 64)):
        layout = LayoutSpec(ndim=len(dims), dims=dims, kind="scalar")
        s = CGPCGSolver(layout, dtype=ti.f64)
        p, stride, chunk = s._num_partials, s._partial_stride, s._partial_chunk
        assert p & (p - 1) == 0, "partial count must be a power of two"
        assert p * chunk >= s._total_elements, "chunk mapping must cover the grid"
        # highest slot actually reachable stays inside the placed field
        assert (s._total_elements - 1) // chunk < p
        assert s.acc_partials.shape == (s._partial_lanes, p * stride)


# ----------------------------------------------------------------------------
# Deliverable 1: dot() accuracy
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("n", [100_000, 1_000_000])
def test_dot_matches_fsum_reference(n):
    """Two-phase dot stays within 1e-14 of the correctly-rounded sum."""
    xn, yn = _adversarial_pair(n)
    truth = math.fsum((xn * yn).tolist())

    solver, (x, y) = _solver_with_fields(n, ["x", "y"])
    x.from_numpy(xn)
    y.from_numpy(yn)
    got = solver.dot(x, y)
    assert abs(got - truth) <= 1e-14 * abs(truth)


def test_dot_two_phase_is_not_worse_than_naive():
    """Accuracy ordering: two-phase error <= single-scalar-atomic error."""
    n = 1_000_000
    xn, yn = _adversarial_pair(n)
    truth = math.fsum((xn * yn).tolist())

    solver, (x, y) = _solver_with_fields(n, ["x", "y"])
    x.from_numpy(xn)
    y.from_numpy(yn)

    errs = {}
    for mode in MODES:
        solver.reduction_mode = mode
        errs[mode] = abs(solver.dot(x, y) - truth)

    assert errs["kahan"] <= errs["pairwise"]
    assert errs["kahan"] <= 1e-14 * abs(truth)


@pytest.mark.parametrize("mode", MODES)
def test_dot_all_layout_kinds_match_fsum(mode):
    """scalar / vector / matrix unknowns all reduce to the same reference."""
    for kind, dims in (("scalar", (9_973,)), ("vector", (91, 73)), ("matrix", (23, 19, 13))):
        layout = LayoutSpec(ndim=len(dims), dims=dims, kind=kind, vec_dim=3, mat_dim=3)
        solver = CGPCGSolver(layout, dtype=ti.f64, reduction_mode=mode)
        x, y = (solver.build_field(nm) for nm in ("x", "y"))
        solver.place_fields(x, y)
        solver.finalize()

        rng = np.random.default_rng(41)
        shape = x.to_numpy().shape
        xn, yn = rng.standard_normal(shape), rng.standard_normal(shape)
        x.from_numpy(xn)
        y.from_numpy(yn)

        truth = math.fsum((xn * yn).ravel().tolist())
        assert abs(solver.dot(x, y) - truth) <= 1e-13 * max(abs(truth), 1.0)
        # norm2 rides on dot; a sum of squares has no cancellation, so this is
        # the tighter check of the two.
        n2_truth = math.sqrt(math.fsum((xn * xn).ravel().tolist()))
        assert abs(solver.norm2(x) - n2_truth) <= 1e-14 * n2_truth


def test_dot_uses_the_shared_partials_bank():
    """The two-phase dot must go through the bank, not a private workspace."""
    n = 10_000
    solver, (x, y) = _solver_with_fields(n, ["x", "y"])
    x.from_numpy(np.ones(n))
    y.from_numpy(np.full(n, 2.0))

    assert not hasattr(solver, "partial_sum"), "old serial-chunk workspace is back"
    assert not hasattr(solver, "_num_partitions"), "old partition count is back"

    solver.acc_partials.fill(-1.0)  # poison; phase 1 must zero what it uses
    assert abs(solver.dot(x, y) - 2.0 * n) <= 1e-9

    lane0 = solver.acc_partials.to_numpy()[0]
    stride = solver._partial_stride
    used = lane0[::stride]
    assert abs(float(used.sum()) - 2.0 * n) <= 1e-6, "lane 0 must hold the partials"
    if stride > 1:
        # The padding columns exist only to keep each live slot on its own
        # cache line — nothing may read or write them, so the poison survives.
        pad = np.delete(lane0, np.arange(0, lane0.size, stride))
        assert np.all(pad == -1.0), "padding columns must never be touched"


# ----------------------------------------------------------------------------
# Deliverable 2: the fused update
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", [100_000, 1_000_000])
def test_fused_update_matches_numpy_reference(mode, n):
    """x, r and ||r||^2 all agree with a float64 numpy/fsum reference."""
    rng = np.random.default_rng(7)
    xn = rng.standard_normal(n)
    rn = rng.standard_normal(n)
    pn = rng.standard_normal(n)
    apn = rng.standard_normal(n)
    alpha = 0.3701

    solver, (x, r, p, ap) = _solver_with_fields(n, ["x", "r", "p", "ap"], mode=mode)
    x.from_numpy(xn)
    r.from_numpy(rn)
    p.from_numpy(pn)
    ap.from_numpy(apn)

    solver._update_x_r_and_r2(x, r, alpha, p, ap, solver.dot_acc)
    got_r2 = float(solver.dot_acc[None])

    r_ref = rn - alpha * apn
    np.testing.assert_allclose(x.to_numpy(), xn + alpha * pn, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(r.to_numpy(), r_ref, rtol=0.0, atol=1e-15)

    truth = math.fsum((r_ref * r_ref).tolist())
    if mode == "kahan":
        assert abs(got_r2 - truth) <= 1e-14 * truth
    else:
        # "pairwise" is one atomic_add chain over n positive terms in
        # nondeterministic order (not pairwise summation, see
        # LinearSolverBase.__init__). Its rounding error grows like
        # sqrt(n) u sum(r^2) (Higham & Mary 2019 probabilistic bound, u = eps/2;
        # lambda = 4 makes a miss astronomically unlikely). The fixed 1e-14 was
        # met by the arm64 thread split but not on the x86-64 CI runner
        # (1.25e-14 at n = 1e6).
        u = np.finfo(np.float64).eps / 2.0
        assert abs(got_r2 - truth) <= 4.0 * math.sqrt(n) * u * truth


def test_fused_update_two_phase_is_not_worse_than_naive():
    n = 1_000_000
    rn, _ = _adversarial_pair(n)  # magnitudes 1e-8..1e8 -> squares 1e-16..1e16
    zeros = np.zeros(n)
    truth = math.fsum((rn * rn).tolist())

    errs = {}
    for mode in MODES:
        solver, (x, r, p, ap) = _solver_with_fields(n, ["x", "r", "p", "ap"], mode=mode)
        x.from_numpy(zeros)
        r.from_numpy(rn)
        p.from_numpy(zeros)
        ap.from_numpy(zeros)
        solver._update_x_r_and_r2(x, r, 0.0, p, ap, solver.dot_acc)
        errs[mode] = abs(float(solver.dot_acc[None]) - truth)

    assert errs["kahan"] <= errs["pairwise"]
    assert errs["kahan"] <= 1e-14 * truth


@pytest.mark.parametrize("mode", MODES)
def test_fused_update_layout_kinds_agree_with_numpy(mode):
    """Scalar / vector / matrix unknowns all reduce correctly."""
    for kind, dims in (("scalar", (997,)), ("vector", (31, 23)), ("matrix", (13, 11, 7))):
        layout = LayoutSpec(ndim=len(dims), dims=dims, kind=kind, vec_dim=3, mat_dim=3)
        solver = CGPCGSolver(layout, dtype=ti.f64, reduction_mode=mode)
        fields = [solver.build_field(nm) for nm in ("x", "r", "p", "ap")]
        solver.place_fields(*fields)
        solver.finalize()
        x, r, p, ap = fields

        rng = np.random.default_rng(11)
        shape = x.to_numpy().shape
        xn, rn, pn, apn = (rng.standard_normal(shape) for _ in range(4))
        for f, arr in zip(fields, (xn, rn, pn, apn), strict=True):
            f.from_numpy(arr)

        alpha = -0.913
        solver._update_x_r_and_r2(x, r, alpha, p, ap, solver.dot_acc)
        r_ref = rn - alpha * apn
        np.testing.assert_allclose(x.to_numpy(), xn + alpha * pn, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(r.to_numpy(), r_ref, rtol=0.0, atol=1e-14)
        truth = math.fsum((r_ref * r_ref).ravel().tolist())
        assert abs(float(solver.dot_acc[None]) - truth) <= 1e-13 * truth


def _fields(solver, names):
    fs = [solver.build_field(n) for n in names]
    solver.place_fields(*fs)
    solver.finalize()
    return fs


# ---------------------------------------------------------------------------
# BiCGSTAB fused kernels
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_bicgstab_update_p_and_dot(mode):
    n = 200_000
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = BiCGSTABSolver(layout, dtype=ti.f64, reduction_mode=mode)
    p, r, v, r_hat = _fields(s, ["pp", "rr", "vv", "rh"])

    rng = np.random.default_rng(5)
    pn, rn, vn, rhn = (rng.standard_normal(n) for _ in range(4))
    for f, a in zip((p, r, v, r_hat), (pn, rn, vn, rhn), strict=True):
        f.from_numpy(a)

    beta, omega = 0.83, 0.29
    s._update_p_and_dot(p, r, beta, omega, v, r_hat, s.dot_acc)

    np.testing.assert_allclose(p.to_numpy(), rn + beta * (pn - omega * vn), rtol=0.0, atol=1e-14)
    truth = math.fsum((rn * rhn).tolist())
    assert abs(float(s.dot_acc[None]) - truth) <= 1e-12 * max(abs(truth), 1.0)


@pytest.mark.parametrize("mode", MODES)
def test_bicgstab_r_from_s_t_and_two_dots(mode):
    n = 200_000
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = BiCGSTABSolver(layout, dtype=ti.f64, reduction_mode=mode)
    r, sf, t, r_hat = _fields(s, ["rr", "sf", "tt", "rh"])

    rng = np.random.default_rng(6)
    sn, tn, rhn = (rng.standard_normal(n) for _ in range(3))
    sf.from_numpy(sn)
    t.from_numpy(tn)
    r_hat.from_numpy(rhn)
    r.from_numpy(np.zeros(n))

    omega = 0.41
    s._r_from_s_t_and_dot(r, sf, t, omega, r_hat, s.dot_acc, s.tt_acc)

    r_ref = sn - omega * tn
    np.testing.assert_allclose(r.to_numpy(), r_ref, rtol=0.0, atol=1e-14)
    rho_truth = math.fsum((r_ref * rhn).tolist())
    r2_truth = math.fsum((r_ref * r_ref).tolist())
    assert abs(float(s.dot_acc[None]) - rho_truth) <= 1e-12 * max(abs(rho_truth), 1.0)
    assert abs(float(s.tt_acc[None]) - r2_truth) <= 1e-13 * r2_truth


@pytest.mark.parametrize("mode", MODES)
def test_bicgstab_compute_omega(mode):
    n = 200_000
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = BiCGSTABSolver(layout, dtype=ti.f64, reduction_mode=mode)
    t, sf = _fields(s, ["tt", "sf"])

    rng = np.random.default_rng(7)
    tn, sn = rng.standard_normal(n), rng.standard_normal(n)
    t.from_numpy(tn)
    sf.from_numpy(sn)

    s._compute_omega(t, sf, s.dot_acc, s.tt_acc)
    ts_truth = math.fsum((tn * sn).tolist())
    tt_truth = math.fsum((tn * tn).tolist())
    assert abs(float(s.dot_acc[None]) - ts_truth) <= 1e-12 * max(abs(ts_truth), 1.0)
    assert abs(float(s.tt_acc[None]) - tt_truth) <= 1e-13 * tt_truth


def test_bicgstab_two_phase_lanes_do_not_alias():
    """Lane 0 and lane 1 must carry DIFFERENT quantities, not the same one."""
    n = 50_000
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = BiCGSTABSolver(layout, dtype=ti.f64)
    t, sf = _fields(s, ["tt", "sf"])
    rng = np.random.default_rng(8)
    tn = rng.standard_normal(n)
    sn = rng.standard_normal(n)
    t.from_numpy(tn)
    sf.from_numpy(sn)

    s._compute_omega(t, sf, s.dot_acc, s.tt_acc)
    assert float(s.tt_acc[None]) > 0.0  # (t·t) is a norm
    assert abs(float(s.dot_acc[None]) - float(s.tt_acc[None])) > 1.0


# ---------------------------------------------------------------------------
# MINRES fused kernel (currently uncalled by solve() — see its docstring)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_minres_axpby_and_dot(mode):
    n = 200_000
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = MINRESSolver(layout, dtype=ti.f64, reduction_mode=mode)
    p, v, w = _fields(s, ["pp", "vv", "ww"])

    rng = np.random.default_rng(9)
    pn, vn, wn = (rng.standard_normal(n) for _ in range(3))
    p.from_numpy(pn)
    v.from_numpy(vn)
    w.from_numpy(wn)

    a, b = 0.77, -1.3
    s._axpby_and_dot(p, v, a, b, w, s.dot_acc)

    p_ref = a * pn + b * vn
    np.testing.assert_allclose(p.to_numpy(), p_ref, rtol=0.0, atol=1e-13)
    truth = math.fsum((p_ref * wn).tolist())
    assert abs(float(s.dot_acc[None]) - truth) <= 1e-12 * max(abs(truth), 1.0)


# ---------------------------------------------------------------------------
# GMRES block Arnoldi dot (one lane per coefficient)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_gmres_arnoldi_block_dot_matches_reference(mode):
    """``h[i] = V[:, i] · w`` for every i in [0, j], against numpy."""
    n = 20_000
    restart = 8
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = GMRESSolver(layout, dtype=ti.f64, restart=restart, reduction_mode=mode)
    (w,) = _fields(s, ["ww"])

    rng = np.random.default_rng(11)
    v_np = rng.standard_normal((n, restart + 1))
    w_np = rng.standard_normal(n)
    s.V.from_numpy(v_np)
    w.from_numpy(w_np)

    j = restart - 1
    s._arnoldi_block_dot(j, w)
    got = s.h_device.to_numpy()[: j + 1]
    truth = np.array([math.fsum((v_np[:, i] * w_np).tolist()) for i in range(j + 1)])
    np.testing.assert_allclose(got, truth, rtol=1e-12, atol=1e-10)


def test_gmres_lane_budget_covers_max_restart():
    layout = LayoutSpec(ndim=1, dims=(1000,), kind="scalar")
    s = GMRESSolver(layout, dtype=ti.f64, restart=8, max_restart=16)
    assert s._partial_lanes >= s._max_restart + 1
    assert s.acc_partials.shape == (s._partial_lanes, s._num_partials * s._partial_stride)


# ----------------------------
# Helpers: build fields, simple manufactured solutions, and operators
# ----------------------------


def test_stopping_threshold_has_no_dimensional_unit_floor():
    threshold, scale = LinearSolverBase.stopping_threshold(
        r0_norm=4.6e-4,
        b_norm=4.6e-4,
        rtol=1e-6,
        atol=1e-10,
    )

    assert scale == pytest.approx(4.6e-4)
    assert threshold == pytest.approx(4.6e-10)
    assert not LinearSolverBase.stopping(1e-6, 4.6e-4, 4.6e-4, 1e-6, 1e-10)
    assert LinearSolverBase.stopping(4e-10, 4.6e-4, 4.6e-4, 1e-6, 1e-10)


def test_stopping_threshold_keeps_explicit_absolute_tolerance():
    threshold, scale = LinearSolverBase.stopping_threshold(
        r0_norm=1e-8,
        b_norm=1e-8,
        rtol=1e-6,
        atol=2e-9,
    )

    assert scale == pytest.approx(1e-8)
    assert threshold == pytest.approx(2e-9)


@pytest.mark.parametrize(
    "make_solver",
    [
        lambda layout: BiCGSTABSolver(layout),
        lambda layout: GMRESSolver(layout, restart=10),
        lambda layout: GMRESSolverFused(layout, restart=10),
    ],
    ids=["bicgstab", "gmres", "gmres_fused"],
)
def test_maxiter_stopping(small_layout_scalar2d, make_solver):
    """Solvers return ``info == 1`` when the iteration cap, not the tolerance, stops them."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.1, adv=(2.0, 1.5))

    solver = make_solver(layout)
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    b.from_numpy(np.random.default_rng(1234).standard_normal(b.shape))

    rtol, atol, maxiter = 1e-12, 1e-14, 5
    info, iters, rnorm = solver.solve(b, x, rtol=rtol, atol=atol, maxiter=maxiter)
    print(f"Maxiter test: info={info}, iters={iters}, rnorm={rnorm}")

    # x starts at zero, so r0 = b and the stopping scale is ||b||.
    b_norm = solver.norm2(b)
    threshold, _ = LinearSolverBase.stopping_threshold(b_norm, b_norm, rtol, atol)
    # Vacuity guard: the cap must be what stopped the solve.
    assert rnorm > threshold, f"problem converged within the cap: rnorm={rnorm:.3e}"
    assert iters <= maxiter, "Should not exceed maxiter"
    assert info == 1, f"Should return info=1 when maxiter is reached, got info={info}"


pytestmark = pytest.mark.unit


N = 8


@pytest.fixture(params=[False, True], ids=["strict", "fast_math"])
def fast_math(request):
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=request.param, **_TI_CACHE)
    assert bool(ti.lang.impl.current_cfg().fast_math) is request.param
    yield request.param
    gc.collect()
    ti.reset()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_device_stopping_decision_rejects_nonfinite_or_negative_r2(fast_math, value):
    solver = FGMRESSolver(LayoutSpec.scalar(1, (N,)), restart=2)
    solver.dot_acc[None] = value
    assert solver._stopping_from_dot_f64(1.0e300, 1) == 0
    assert solver._stopping_from_dot_f32(3.0e38, 1) == 0
    solver.dot_acc[None] = 4.0
    assert solver._stopping_from_dot_f64(2.0, 1) == 1
    assert solver._stopping_from_dot_f32(2.0, 1) == 1
