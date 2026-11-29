"""tifem drives the real tisolvers NewtonKrylov, CGPCGSolver and FISTASolver through their public contract."""

import os

import numpy as np
import pytest
import taichi as ti

from tisolvers.damage.base import DamageLayout
from tisolvers.damage.fista import FISTASolver
from tisolvers.linear import CGPCGSolver, LayoutSpec
from tisolvers.nonlinear import NewtonKrylov
from tisolvers.nonlinear.base import NonlinLayout

# Module-level marker: every test in this file is part of the integration
# (contract) tier. Fast unit-test runs filter these out via `-m "not integration"`.


# ---------------------------------------------------------------------------
# Session-scoped Taichi init fixture
# ---------------------------------------------------------------------------
# ``tests/conftest.py`` already provides a session-scoped autouse
# ``taichi_initialized`` fixture that calls ``ti.init(default_fp=ti.f64,
# arch=ti.cpu)`` once per session. The fixture below is a thin local shim
# that respects the ``TI_BACKEND`` env override while still piggy-backing
# on the session-level fixture for determinism (single init per session).
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def ti_init(taichi_initialized):
    """Session-scoped handle that surfaces the requested backend.

    The heavy lifting (actual ``ti.init``) is performed once per session by
    the conftest fixture. This wrapper simply yields the resolved backend
    name so individual tests can inspect or skip as needed.
    """
    backend = os.environ.get("TI_BACKEND", "cpu")
    yield backend


# ===========================================================================
# Test 1 — NewtonKrylov mechanical contract
# ===========================================================================


def test_contract_newton_krylov_mechanical() -> None:
    """Real ``tisolvers.nonlinear.NewtonKrylov`` against a synthetic linear elastic system."""
    n = 4

    # Build the solver and its fields in one go — the solver owns its own
    # FieldsBuilder, which we finalize via solve() internally.
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    nk = NewtonKrylov(
        layout,
        dtype=ti.f64,
        method="gmres",
        line_search=False,
        krylov_maxiter=50,
    )

    x = nk.build_field("x")
    F = nk.build_field("F")
    k_diag_f = nk.build_field("k_diag")
    b_f = nk.build_field("b")
    nk.place_fields(x, F, k_diag_f, b_f)
    nk.finalize()

    k_diag_np = np.arange(1, n + 1, dtype=np.float64)
    b_np = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float64)

    k_diag_f.from_numpy(k_diag_np)
    b_f.from_numpy(b_np)
    x.from_numpy(np.zeros(n, dtype=np.float64))  # initial guess

    @ti.kernel
    def eval_residual():
        # F(x) = K*x - b  (diagonal K)
        for i in x:
            F[i] = k_diag_f[i] * x[i] - b_f[i]

    @ti.kernel
    def apply_J(out: ti.template(), v: ti.template()):
        # J(x)*v = K*v  (linear system — Jacobian is constant)
        for i in v:
            out[i] = k_diag_f[i] * v[i]

    nk.set_residual(eval_residual)
    nk.set_jacobian_vector_product(apply_J)

    result = nk.solve(x, F, max_iters=20, tol=1e-10, verbose=False)

    # --- Contract: result dict has the documented keys ---
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"
    for key in ("status", "iters", "F_norm"):
        assert key in result, f"Missing required result key: {key!r}"

    # --- Contract: converged status on a trivially well-posed linear system ---
    assert result["status"] == "converged", (
        f"Linear SPD system must converge; got status={result['status']!r}, "
        f"F_norm={result['F_norm']:.3e}"
    )
    assert isinstance(result["iters"], int) and result["iters"] >= 1
    assert result["F_norm"] < 1e-8

    # --- Numerical: x = b / K within solver tolerance ---
    x_np = x.to_numpy()
    expected = b_np / k_diag_np
    np.testing.assert_allclose(x_np, expected, rtol=1e-6, atol=1e-8)


# ===========================================================================
# Test 2 — CGPCGSolver thermal contract
# ===========================================================================


def test_contract_linear_thermal() -> None:
    """Real ``tisolvers.linear.CGPCGSolver`` against a tiny SPD diagonal system."""
    n = 4

    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    cg = CGPCGSolver(layout, dtype=ti.f64)

    # Place all problem fields through the solver's FieldsBuilder so the
    # finalize() call below activates everything atomically.
    x_f = cg.build_field("x")
    b_f = cg.build_field("b")
    k_diag_f = cg.build_field("k_diag")
    cg.place_fields(x_f, b_f, k_diag_f)
    cg.finalize()

    k_diag_np = np.arange(1, n + 1, dtype=np.float64)  # SPD diagonal
    b_np = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float64)

    k_diag_f.from_numpy(k_diag_np)
    b_f.from_numpy(b_np)
    x_f.from_numpy(np.zeros(n, dtype=np.float64))

    @ti.kernel
    def matvec(y: ti.template(), v: ti.template()):
        for i in range(n):
            y[i] = k_diag_f[i] * v[i]

    cg.set_operator(matvec)

    # Positional call — the canonical thermal-path contract.
    info, iters, res_norm = cg.solve(b_f, x_f, 1e-10, 1e-12, 200)

    # --- Contract: documented return shape ---
    assert isinstance(info, int), f"info must be int, got {type(info)}"
    assert isinstance(iters, int), f"iters must be int, got {type(iters)}"
    assert isinstance(res_norm, float), f"res_norm must be float, got {type(res_norm)}"

    # --- Contract: info == 0 on convergence ---
    assert info == 0, f"Expected info=0 (converged); got info={info}, res_norm={res_norm:.3e}"
    assert iters >= 1
    assert res_norm < 1e-8

    # --- Numerical: K * x ≈ b ---
    x_np = x_f.to_numpy()
    expected = b_np / k_diag_np
    np.testing.assert_allclose(x_np, expected, rtol=1e-8, atol=1e-10)

    # --- Kwarg-drift guard --------------------------------------------------
    # Exercise the named-kwarg call form of ``CGPCGSolver.solve``. The
    # upstream signature (thirdparty/tisolvers/src/tisolvers/linear/cg_pcg.py:151-169)
    # accepts ``rtol=``, ``atol=``, ``maxiter=`` as named parameters. Any
    # future rename of those keywords in tisolvers would surface here as a
    # TypeError at call-time — making this assertion our fail-fast guard
    # against silent parameter drift.
    x_f.from_numpy(np.zeros(n, dtype=np.float64))  # reset state after positional call
    info_kw, iters_kw, res_norm_kw = cg.solve(b_f, x_f, rtol=1e-10, atol=1e-12, maxiter=200)

    assert isinstance(info_kw, int), f"info_kw must be int, got {type(info_kw)}"
    assert info_kw == 0, (
        f"Kwarg call must converge; got info_kw={info_kw}, res_norm={res_norm_kw:.3e}"
    )
    assert iters_kw >= 1
    assert res_norm_kw < 1e-8

    # Must match the positional-call solution within the same tolerances.
    np.testing.assert_allclose(x_f.to_numpy(), expected, rtol=1e-8, atol=1e-10)


# ===========================================================================
# Test 3 — FISTASolver phase-field contract
# ===========================================================================


def test_contract_phase_field() -> None:
    """Real ``tisolvers.damage.FISTASolver`` against a tiny constrained damage problem."""
    n = 4

    # Damage defaults to ti.f32 on GPU for memory, but our conftest pins
    # ti.init(default_fp=ti.f64) — use f64 so the solver's reduction
    # workspace dtype matches and we avoid mixed-precision noise.
    dlayout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    fista = FISTASolver(dlayout, dtype=ti.f64)

    d = fista.build_field("d")
    d_old = fista.build_field("d_old")
    b_f = fista.build_field("b")
    k_diag_f = fista.build_field("k_diag")
    fista.place_fields(d, d_old, b_f, k_diag_f)
    fista.finalize()

    # Problem: min 0.5 d^T K d - b^T d, s.t. d_old <= d <= 1.
    # Unconstrained minimizer is d* = b / K. Choose b, K so the
    # unconstrained minimum is interior for some indices and below
    # d_old at others, so the lower-bound projection bites.
    k_diag_np = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    b_np = np.array([0.1, 0.7, 0.3, 0.9], dtype=np.float64)
    d_old_np = np.array([0.0, 0.2, 0.5, 0.8], dtype=np.float64)  # forces d[2] up
    d0_np = np.array([0.0, 0.2, 0.5, 0.8], dtype=np.float64)  # start at lower bound

    k_diag_f.from_numpy(k_diag_np)
    b_f.from_numpy(b_np)
    d_old.from_numpy(d_old_np)
    d.from_numpy(d0_np)

    @ti.kernel
    def apply_A(y: ti.template(), x: ti.template()):
        for i in range(n):
            y[i] = k_diag_f[i] * x[i]

    fista.set_operator(apply_A)
    fista.set_rhs(b_f)

    d_old_snapshot = d_old.to_numpy().copy()

    # Lipschitz = max(k_diag) = 1.0 exactly (diagonal SPD).
    result = fista.solve(
        d,
        d_old,
        lipschitz=1.0,
        max_iter=200,
        tol=1e-8,
        ub_scalar=1.0,
        adaptive_restart=True,
        verbose=0,
    )

    # --- Contract: documented diagnostics dict ---
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"
    for key in ("converged", "iterations"):
        assert key in result, f"Missing required diagnostics key: {key!r}"
    assert isinstance(result["iterations"], int)

    # --- Contract: lower-bound projection (the key PFF invariant) ---
    d_after = d.to_numpy()
    assert np.all(d_after >= d_old_snapshot - 1e-12), (
        f"Lower-bound projection violated: d dropped below d_old. "
        f"d={d_after}, d_old={d_old_snapshot}"
    )

    # --- Contract: upper bound respected ---
    assert np.all(d_after <= 1.0 + 1e-12), f"Upper bound violated: d exceeded 1.0. d={d_after}"
