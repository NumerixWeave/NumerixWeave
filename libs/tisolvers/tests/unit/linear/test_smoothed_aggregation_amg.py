"""``SmoothedAggregationAMGPreconditioner``: per-Newton numeric refresh through the CSR
provider and swappable backends, revision-gated and frozen hierarchy reuse, the constrained-
DOF selection seam, and O(nnz) setup helpers on operators too large to densify.
"""

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
import taichi as ti

from tisolvers.linear import (
    CGPCGSolver,
    HostScipyNumericRefresh,
    LayoutSpec,
    NumericRefreshBackend,
    SmoothedAggregationAMGPreconditioner,
)
from tisolvers.linear._csr import NpCSR
from tisolvers.linear.multigrid_vcycle import _block_gershgorin_lambda_max
from tisolvers.linear.smoothed_aggregation import _block_frobenius_csr


def _to_scipy(M):
    """Coerce a CSR-like (the scipy-free NpCSR the AMG levels expose, or a
    scipy CSR) to a scipy CSR, so this test's scipy reference algebra
    (``R @ (A @ P)`` + ``sp.linalg.norm``) keeps working after scipy left the
    *source*.  Tests may still use scipy; only the AMG source must be scipy-free.
    """
    M = M.tocsr()
    M.sort_indices()
    if isinstance(M, sp.spmatrix):
        return M
    return sp.csr_matrix((M.data, M.indices, M.indptr), shape=tuple(M.shape))


# ---------------------------------------------------------------------------
# SPD 2-D 5-point Laplacian harness.  A scalar
# diffusion coefficient `scale` lets us change the OPERATOR NUMBERS while keeping
# the sparsity PATTERN fixed (pseudo-Newton: same stencil, scaled tangent).
# ---------------------------------------------------------------------------
def _spd_diffusion_2d(m, scale=1.0):
    """2-D variable-coefficient 5-point Laplacian on an m x m grid (SPD).

    n = m*m DOFs, ~5 nonzeros/row.  ``scale`` multiplies the constant diffusion
    coefficient: two operators with different ``scale`` share the EXACT sparsity
    pattern but carry different numbers — the per-Newton refresh fixture.
    """

    def idx(i, j):
        return i * m + j

    n = m * m
    rows, cols, vals = [], [], []
    for i in range(m):
        for j in range(m):
            c = idx(i, j)
            diag = 1.0e-3
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < m and 0 <= jj < m:
                    rows.append(c)
                    cols.append(idx(ii, jj))
                    vals.append(-scale)
                    diag += scale
            rows.append(c)
            cols.append(c)
            vals.append(diag)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    A = 0.5 * (A + A.T)  # exactly symmetric
    A = A.tocsr()
    A.sort_indices()
    return A


# ---------------------------------------------------------------------------
# MODULE-LEVEL CSR operator (NOT a nested @ti.kernel closure).  A nested
# @ti.kernel per call trips a Taichi-arm64 inspect.getsource
# JIT flake; staging through this module-level class keeps the kernel source
# stable.  Mirrors the on-device SpMV the preconditioner itself uses.
# ---------------------------------------------------------------------------
@ti.data_oriented
class _CSROperator:
    """Matrix-free A@x for a fixed scipy CSR, staged into ti.fields once."""

    def __init__(self, A_csr):
        A = A_csr.tocsr()
        A.sort_indices()
        self.n = int(A.shape[0])
        self._indptr = ti.field(ti.i32, shape=(self.n + 1,))
        self._indices = ti.field(ti.i32, shape=(max(A.nnz, 1),))
        self._data = ti.field(ti.f64, shape=(max(A.nnz, 1),))
        self._indptr.from_numpy(np.ascontiguousarray(A.indptr, dtype=np.int32))
        if A.nnz > 0:
            self._indices.from_numpy(np.ascontiguousarray(A.indices, dtype=np.int32))
            self._data.from_numpy(np.ascontiguousarray(A.data, dtype=np.float64))

    @ti.kernel
    def _spmv(
        self,
        out: ti.template(),
        x: ti.template(),
        indptr: ti.template(),
        indices: ti.template(),
        data: ti.template(),
        n: ti.i32,
    ):
        for i in range(n):
            acc = 0.0
            for k in range(indptr[i], indptr[i + 1]):
                acc += data[k] * x[indices[k]]
            out[i] = acc

    def apply(self, out, x):
        self._spmv(out, x, self._indptr, self._indices, self._data, self.n)


def _solve_with(A_csr, precond, rtol=1e-9, maxiter=2000, seed=0):
    """PCG-solve A x = b with manufactured x*; return (x_host, b_host, sol_err)."""
    n = A_csr.shape[0]
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
    b = s.build_field("b")
    x = s.build_field("x")
    s.place_fields(b, x)
    s.finalize()
    op = _CSROperator(A_csr)
    s.set_operator(op.apply)

    rng = np.random.default_rng(seed)
    xs = rng.standard_normal(n)
    b_host = A_csr @ xs
    b.from_numpy(b_host)
    x.from_numpy(np.zeros(n))
    s.solve(b, x, rtol=rtol, atol=1e-14, maxiter=maxiter, precond=precond)
    x_host = x.to_numpy()
    sol_err = np.linalg.norm(x_host - xs) / np.linalg.norm(xs)
    # keep the staged operator alive for the duration of the solve
    s._keep_alive = op
    return x_host, b_host, sol_err


def _probe_minv(precond, n):
    """Assemble M^{-1} column-by-column via canonical basis vectors (test-only)."""
    z = ti.field(ti.f64, shape=(n,))
    r = ti.field(ti.f64, shape=(n,))
    Minv = np.zeros((n, n))
    e = np.zeros(n)
    for j in range(n):
        e[:] = 0.0
        e[j] = 1.0
        r.from_numpy(e)
        precond.apply(z, r)
        Minv[:, j] = z.to_numpy()
    return Minv


def _make_prec(A1, provider=None, **kw):
    layout = LayoutSpec(ndim=1, dims=(A1.shape[0],), kind="scalar")
    prec = SmoothedAggregationAMGPreconditioner(
        layout, num_levels=10, smoother_steps=2, max_coarse=16, csr_provider=provider, **kw
    )
    return prec


class TestPreconditionerResetupGlue:
    """Per-Newton re-setup glue on PreconditionerBase (SmoothedAggregationAMGPreconditioner)."""

    def test_provider_refresh_solve_uses_updated_operator(self):
        A_old = _spd_diffusion_2d(16, scale=1.0)
        A_new = _spd_diffusion_2d(16, scale=4.0)  # same pattern, very different numbers

        holder = {"A": A_old}
        prec = _make_prec(A_old, provider=lambda: holder["A"])
        prec.assemble()  # builds the hierarchy from A_old

        # Now the tangent changes: the provider hands back A_new (same pattern).
        holder["A"] = A_new
        prec.assemble()  # refresh -> the preconditioner must now track A_new

        # The refreshed hierarchy's fine operator must be A_new, not A_old.
        assert np.allclose(prec.levels[0].A_csr.toarray(), A_new.toarray()), (
            "fine operator did not refresh to the new tangent"
        )

        # A PCG solve against A_new with the refreshed preconditioner converges:
        # the residual r = b - A_new x is driven down (precond tracks A_new).
        x_host, b_host, sol_err = _solve_with(A_new, prec)
        assert sol_err < 1e-5, f"solve with refreshed precond did not converge: {sol_err:.2e}"
        resid = np.linalg.norm(A_new @ x_host - b_host) / np.linalg.norm(b_host)
        assert resid < 1e-7, f"residual reflects the wrong operator: {resid:.2e}"

        # Latent-correctness guard (the cross-phase lesson): the refreshed M^-1
        # must be a *better* preconditioner for A_new than the STALE M^-1 built
        # from A_old would be — i.e. the refresh genuinely tracked the new A and
        # would FAIL had assemble() been a no-op.  Compare V-cycle residual
        # reduction on A_new: A (M_new^-1 r) vs A (M_old^-1 r).
        stale = _make_prec(A_old)
        stale.setup(A_old)  # built from the OLD operator, never refreshed
        n = A_new.shape[0]
        rng = np.random.default_rng(1)
        r_host = rng.standard_normal(n)
        r = ti.field(ti.f64, shape=(n,))
        z = ti.field(ti.f64, shape=(n,))
        r.from_numpy(r_host)
        prec.apply(z, r)
        resid_new = np.linalg.norm(A_new @ z.to_numpy() - r_host)
        stale.apply(z, r)
        resid_stale = np.linalg.norm(A_new @ z.to_numpy() - r_host)
        assert resid_new < resid_stale, (
            "refreshed M^-1 is no better on A_new than the stale one — assemble() "
            f"did not track the new operator (new={resid_new:.3e}, stale={resid_stale:.3e})"
        )

    def test_symbolic_topology_reuse_pattern_unchanged(self):
        A1 = _spd_diffusion_2d(24, scale=1.0)
        holder = {"A": A1}
        prec = _make_prec(A1, provider=lambda: holder["A"])
        prec.assemble()  # first build

        # Snapshot the transfers from the FIRST refresh (deep copy so a later
        # in-place change could not vacuously pass an identity compare).
        P_first = [p.copy() for p in prec._cached_P]
        assert len(P_first) >= 1, "hierarchy must coarsen at least once"
        A_fine_first = prec.levels[0].A_csr.copy()

        # Two more refreshes with genuinely DIFFERENT numbers (same pattern).
        for scale in (3.7, 0.21):
            holder["A"] = _spd_diffusion_2d(24, scale=scale)
            prec.assemble()

            # Every prolongator P_l is byte-identical to the first build —
            # both the index structure AND the data array (not just shape).
            P_now = prec._cached_P
            assert len(P_now) == len(P_first), "level count changed (topology not reused)"
            for li, (Pa, Pb) in enumerate(zip(P_first, P_now)):
                assert Pa.shape == Pb.shape, f"level {li}: P shape changed"
                assert np.array_equal(Pa.indptr, Pb.indptr), f"level {li}: P indptr changed"
                assert np.array_equal(Pa.indices, Pb.indices), f"level {li}: P indices changed"
                assert np.array_equal(Pa.data, Pb.data), (
                    f"level {li}: P data changed (re-smoothed?)"
                )
                # R_l must remain the exact structural transpose of P_l.
                R = prec.levels[li].R_csr
                asym = (R - Pb.T).tocsr()
                asym.eliminate_zeros()
                assert asym.nnz == 0, f"level {li}: R_l is not P_l^T after refresh"

            # The NUMBERS, however, must have changed: the fine Galerkin operator
            # tracks the new tangent (so this is a genuine refresh, not a no-op).
            A_fine_now = prec.levels[0].A_csr
            assert not np.allclose(A_fine_now.toarray(), A_fine_first.toarray()), (
                "numeric Galerkin did not refresh — assemble() was a no-op"
            )
            assert np.allclose(A_fine_now.toarray(), holder["A"].toarray()), (
                "fine operator does not match the refreshed tangent"
            )

    def test_no_provider_assemble_safe_noop_backward_compat(self):
        A1 = _spd_diffusion_2d(20, scale=1.0)

        # Eager setup, NO provider (the eager construction path).
        prec = SmoothedAggregationAMGPreconditioner(
            LayoutSpec(ndim=1, dims=(A1.shape[0],), kind="scalar"),
            num_levels=10,
            smoother_steps=2,
            fine_operator=A1,
            max_coarse=16,
        )
        assert prec.levels is not None
        levels_id_before = [id(lvl) for lvl in prec.levels]
        A_before = prec.levels[0].A_csr.copy()

        # assemble() with no provider must be a pure no-op: it must not raise,
        # not rebuild, and not perturb the existing hierarchy at all.
        prec.assemble()
        prec.assemble()
        assert [id(lvl) for lvl in prec.levels] == levels_id_before, (
            "no-provider assemble() rebuilt the hierarchy (should be a no-op)"
        )
        assert np.array_equal(prec.levels[0].A_csr.toarray(), A_before.toarray())

        # The preconditioner is still usable end-to-end (eager-setup behaviour intact).
        _x, _b, sol_err = _solve_with(A1, prec)
        assert sol_err < 1e-5, f"no-provider precond no longer solves: {sol_err:.2e}"

    def test_pseudo_newton_refresh_loop_converges_spd_preserved(self):
        m = 16
        n = m * m
        # Pseudo-Newton: the "tangent" is scaled each step (same pattern).
        scales = (1.0, 2.5, 0.4)
        holder = {"A": _spd_diffusion_2d(m, scale=scales[0])}
        prec = _make_prec(holder["A"], provider=lambda: holder["A"])

        for step, scale in enumerate(scales):
            holder["A"] = _spd_diffusion_2d(m, scale=scale)
            prec.assemble()  # the NewtonKrylov-driven per-step refresh

            # Each refreshed M^-1 must stay SPD (symmetric + positive-definite),
            # else CG stalls.  Probe the dense action and check it column-wise.
            Minv = _probe_minv(prec, n)
            asym = np.abs(Minv - Minv.T).max()
            scale_amp = np.abs(Minv).max()
            assert asym <= 1e-10 * scale_amp, (
                f"step {step}: M^-1 not symmetric (max|M-M^T|={asym:.2e})"
            )
            evals = np.linalg.eigvalsh(0.5 * (Minv + Minv.T))
            assert evals.min() > 0.0, f"step {step}: M^-1 not SPD (min eig {evals.min():.2e})"

            # And PCG converges against the current tangent with this refresh.
            _x, _b, sol_err = _solve_with(holder["A"], prec)
            assert sol_err < 1e-5, f"step {step}: pseudo-Newton solve diverged ({sol_err:.2e})"

    def test_csr_provider_contract_mismatch_raises(self):
        A1 = _spd_diffusion_2d(16, scale=1.0)
        holder = {"A": A1}
        prec = _make_prec(A1, provider=lambda: holder["A"])
        prec.assemble()

        # (a) wrong dtype, SAME pattern (f32 instead of f64) -> clear ValueError.
        A_f32 = A1.astype(np.float32)
        holder["A"] = A_f32
        with pytest.raises(ValueError, match="float64"):
            prec.assemble()

        # (b) returning the wrong python type -> clear TypeError (the _as_csr guard).
        holder["A"] = object()
        with pytest.raises(TypeError, match=r"SparseA1Operator|scipy"):
            prec.assemble()

        # (c) same fingerprint but a hand-corrupted pattern via the guard directly:
        # an operator with matching shape & nnz but a different column index must
        # be caught by the exact-pattern compare (rules out a hash collision).
        prec2 = _make_prec(A1)
        prec2.setup(A1)
        bad = A1.copy()
        # move one off-diagonal nonzero to a new column without changing nnz/shape
        # (forces the exact indices compare, not just the fingerprint, to fire).
        k = bad.indptr[1]  # first stored entry of row 1
        # find an entry in row 0 we can repoint; corrupt one index in-place
        bad.indices[k] = (bad.indices[k] + 5) % bad.shape[1]
        bad.sort_indices()
        # The fingerprint/nnz may still match the cached pattern; the exact
        # indices compare must reject it with a clear message.
        with pytest.raises(ValueError, match=r"pattern|nnz|rebuild"):
            prec2._guard_contract(bad)

    def test_sparsity_pattern_change_triggers_full_rebuild(self):
        A_small = _spd_diffusion_2d(16, scale=1.0)  # 256 DOF
        holder = {"A": A_small}
        prec = _make_prec(A_small, provider=lambda: holder["A"])
        prec.assemble()

        P_before = [p.copy() for p in prec._cached_P]
        fp_before = prec._pattern_fp
        ndof_before = prec.levels[0].ndof
        assert ndof_before == 256

        # Genuinely PERTURB the pattern: a larger grid -> different shape, nnz,
        # and index structure.  assemble() must NOT reuse the (now invalid)
        # topology — it must re-derive the whole symbolic hierarchy.
        A_big = _spd_diffusion_2d(20, scale=1.0)  # 400 DOF, different pattern
        holder["A"] = A_big
        prec.assemble()

        assert prec.levels[0].ndof == 400, "pattern change did not trigger a rebuild"
        assert prec._pattern_fp != fp_before, "pattern fingerprint not updated after rebuild"
        # The transfers are a genuinely new topology (different shapes), not the
        # old cached ones reused.
        P_after = prec._cached_P
        assert P_after[0].shape[0] == 400, "fine prolongator not rebuilt for the new pattern"
        assert P_after[0].shape != P_before[0].shape, (
            "aggregation/transfer structure unchanged after a pattern change"
        )
        # And the rebuilt hierarchy is correct: A_{l+1} = R_l A_l P_l holds.
        for li in range(len(prec.levels) - 1):
            A_l = _to_scipy(prec.levels[li].A_csr)
            P_l = _to_scipy(prec.levels[li].P_csr)
            R_l = _to_scipy(prec.levels[li].R_csr)
            triple = (R_l @ (A_l @ P_l)).tocsr()
            A_next = _to_scipy(prec.levels[li + 1].A_csr)
            rel = sp.linalg.norm((triple - A_next).tocsr()) / max(sp.linalg.norm(A_next), 1.0)
            assert rel < 1e-10, f"rebuilt level {li}: Galerkin identity violated ({rel:.2e})"

        # A same-pattern refresh afterwards must again reuse the NEW topology.
        holder["A"] = _spd_diffusion_2d(20, scale=2.0)
        prec.assemble()
        for Pa, Pb in zip(P_after, prec._cached_P):
            assert np.array_equal(Pa.data, Pb.data), "same-pattern refresh did not reuse topology"

    def test_numeric_refresh_seam_swappable_backend_substitutable(self):
        A1 = _spd_diffusion_2d(16, scale=1.0)
        holder = {"A": A1}

        # A spy backend wrapping the host scipy refresh: it records that the seam
        # was hit and that it received the cached transfers + a CSR-shaped input,
        # then delegates.  Substituted via set_numeric_backend WITHOUT touching
        # assemble() or the csr_provider contract (the swap surface).
        class SpyBackend(NumericRefreshBackend):
            def __init__(self):
                self.calls = 0
                self.last_cached_P_len = None
                self.last_shape = None

            def refresh(self, A_fine_csr, cached_P, dtype):
                self.calls += 1
                self.last_cached_P_len = len(cached_P)
                self.last_shape = tuple(A_fine_csr.shape)
                # Delegate to the real host backend — proves the seam is a true
                # drop-in (an on-device backend would replace exactly this).
                return HostScipyNumericRefresh().refresh(A_fine_csr, cached_P, dtype)

        prec = _make_prec(A1, provider=lambda: holder["A"])
        spy = SpyBackend()
        prec.set_numeric_backend(spy)

        prec.assemble()  # first build (full setup, not via the numeric seam)
        assert spy.calls == 0, "first build should go through setup(), not the refresh seam"

        # A same-pattern refresh must route through the swapped backend.
        holder["A"] = _spd_diffusion_2d(16, scale=3.0)
        prec.assemble()
        assert spy.calls == 1, "numeric refresh did not delegate to the swapped backend"
        assert spy.last_cached_P_len == len(prec._cached_P), (
            "backend did not receive the cached symbolic transfers"
        )
        assert spy.last_shape == A1.shape

        # The refreshed precond still works (the seam swap preserved correctness).
        _x, _b, sol_err = _solve_with(holder["A"], prec)
        assert sol_err < 1e-5, f"swapped-backend refresh broke the solve: {sol_err:.2e}"

        # Backend-agnostic public surface: the seam takes a duck-typed CSR
        # and the cached transfers — no scipy type is hard-wired into the
        # NumericRefreshBackend contract.  A pure-stub backend that ignores scipy
        # entirely can be injected and assemble() still delegates to it.
        sentinel_levels = prec.levels  # keep a usable hierarchy

        class InertStub(NumericRefreshBackend):
            def __init__(self):
                self.calls = 0

            def refresh(self, A_fine_csr, cached_P, dtype):
                self.calls += 1
                return sentinel_levels  # returns without invoking scipy at all

        stub = InertStub()
        prec.set_numeric_backend(stub)
        holder["A"] = _spd_diffusion_2d(16, scale=5.0)
        prec.assemble()
        assert stub.calls == 1, "assemble() did not delegate to the stub backend"
        assert prec.levels is sentinel_levels, "stub backend's return was not adopted"

        # The contract method's signature is duck-typed (no scipy.sparse import
        # is required to implement a backend) — the stub above never imported it.
        import inspect

        sig = inspect.signature(NumericRefreshBackend.refresh)
        assert list(sig.parameters) == ["self", "A_fine_csr", "cached_P", "dtype"], (
            "numeric-refresh seam signature changed (backend contract is load-bearing)"
        )

    # ------------------------------------------------------------------
    # Failure-route hardening (uncovered paths found in dry-run analysis).
    # These strengthen the ACs above; they do not introduce new ACs.
    # ------------------------------------------------------------------
    def test_provider_set_before_any_setup_first_assemble_builds(self):
        A1 = _spd_diffusion_2d(16, scale=1.0)
        holder = {"A": A1}
        # No fine_operator passed -> levels is None until the first assemble().
        prec = _make_prec(A1, provider=lambda: holder["A"])
        assert prec.levels is None and prec._cached_P is None

        prec.assemble()  # first call: must build from the provider (full setup)
        assert prec.levels is not None and prec._cached_P is not None
        P_built = [p.copy() for p in prec._cached_P]

        # Subsequent same-pattern assemble() refreshes numerically (reuse topo).
        holder["A"] = _spd_diffusion_2d(16, scale=2.0)
        prec.assemble()
        for Pa, Pb in zip(P_built, prec._cached_P):
            assert np.array_equal(Pa.data, Pb.data), "topology not reused after first build"
        _x, _b, sol_err = _solve_with(holder["A"], prec)
        assert sol_err < 1e-5, f"provider-first-build precond did not converge: {sol_err:.2e}"

    def test_numeric_refresh_preserves_galerkin_identity(self):
        A1 = _spd_diffusion_2d(24, scale=1.0)
        holder = {"A": A1}
        prec = _make_prec(A1, provider=lambda: holder["A"])
        prec.assemble()

        holder["A"] = _spd_diffusion_2d(24, scale=2.9)
        prec.assemble()  # numeric refresh over the cached topology

        assert len(prec.levels) >= 2
        for li in range(len(prec.levels) - 1):
            A_l = _to_scipy(prec.levels[li].A_csr)
            P_l = _to_scipy(prec.levels[li].P_csr)
            R_l = _to_scipy(prec.levels[li].R_csr)
            triple = (R_l @ (A_l @ P_l)).tocsr()
            A_next = _to_scipy(prec.levels[li + 1].A_csr)
            rel = sp.linalg.norm((triple - A_next).tocsr()) / max(sp.linalg.norm(A_next), 1.0)
            assert rel < 1e-10, (
                f"refreshed level {li}: A_{{l+1}} != R_l A_l P_l ({rel:.2e}) — "
                "numeric refresh did not recompute the coarse Galerkin operator"
            )

    def test_guard_contract_shape_mismatch_raises(self):
        A1 = _spd_diffusion_2d(16, scale=1.0)
        prec = _make_prec(A1)
        prec.setup(A1)
        wrong_shape = _spd_diffusion_2d(20, scale=1.0)  # 400x400, not 256x256
        with pytest.raises(ValueError, match="shape"):
            prec._guard_contract(wrong_shape)


def _selection_field(free_mask: np.ndarray):
    """Stage a (n,) numpy free-mask (1.0 free / 0.0 constrained) into a ti.field."""
    n = int(free_mask.shape[0])
    sel = ti.field(ti.f64, shape=(n,))
    sel.from_numpy(np.ascontiguousarray(free_mask, dtype=np.float64))
    return sel


def _apply_to_dense_rhs(precond, r_host: np.ndarray) -> np.ndarray:
    """Apply ``z = M^{-1} r`` once for a numpy ``r``; return ``z`` as numpy."""
    n = int(r_host.shape[0])
    r = ti.field(ti.f64, shape=(n,))
    z = ti.field(ti.f64, shape=(n,))
    r.from_numpy(np.ascontiguousarray(r_host, dtype=np.float64))
    z.fill(0.0)
    precond.apply(z, r)
    return z.to_numpy()


def _build_precond(A_csr, *, selection=None):
    layout = LayoutSpec(ndim=1, dims=(A_csr.shape[0],), kind="scalar")
    return SmoothedAggregationAMGPreconditioner(
        layout,
        num_levels=10,
        smoother_steps=2,
        fine_operator=A_csr,
        theta=0.08,
        max_coarse=8,
        selection=selection,
    )


# ---------------------------------------------------------------------------
# AC-sel-1 + AC-sel-2: NON-VACUOUS — selection leaves constrained DOFs at zero,
# and the no-selection apply does NOT (so the test cannot pass vacuously).
# ---------------------------------------------------------------------------
def test_selection_leaves_constrained_dofs_untouched():
    m = 12
    A = _spd_diffusion_2d(m, scale=1.0)
    n = A.shape[0]

    # Non-trivial selection: constrain a strict, non-empty, non-full subset of
    # DOFs (a boundary-ish band).  free = 1, constrained = 0.
    free = np.ones(n, dtype=np.float64)
    constrained_idx = np.arange(0, n, 7)  # scattered, ~1/7 of DOFs
    free[constrained_idx] = 0.0
    assert 0 < constrained_idx.size < n  # genuinely a mix of 0/1

    rng = np.random.default_rng(3)
    r = rng.standard_normal(n)

    # --- WITH selection: constrained DOFs must come out exactly zero ---------
    prec_sel = _build_precond(A, selection=_selection_field(free))
    z_sel = _apply_to_dense_rhs(prec_sel, r)
    assert np.allclose(z_sel[constrained_idx], 0.0, atol=1e-14), (
        "constrained DOFs received a correction despite selection==0 there"
    )

    # --- WITHOUT selection: the SAME DOFs are NOT zero (non-vacuity guard) ----
    prec_none = _build_precond(A, selection=None)
    z_none = _apply_to_dense_rhs(prec_none, r)
    assert not np.allclose(z_none[constrained_idx], 0.0, atol=1e-12), (
        "no-selection apply happened to leave the constrained DOFs at zero — "
        "the selection assertion would pass vacuously"
    )


def test_all_ones_selection_is_equivalent_to_none():
    m = 10
    A = _spd_diffusion_2d(m, scale=1.0)
    n = A.shape[0]

    rng = np.random.default_rng(5)
    r = rng.standard_normal(n)

    z_ones = _apply_to_dense_rhs(_build_precond(A, selection=_selection_field(np.ones(n))), r)
    z_none = _apply_to_dense_rhs(_build_precond(A, selection=None), r)
    # All-ones selection masks nothing -> identical to no selection.
    assert np.allclose(z_ones, z_none, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# AC-sel-3: set_selection() post-construction parity with construction-time arg.
# ---------------------------------------------------------------------------
def test_set_selection_matches_constructor():
    m = 11
    A = _spd_diffusion_2d(m, scale=1.0)
    n = A.shape[0]
    free = np.ones(n, dtype=np.float64)
    free[np.arange(0, n, 5)] = 0.0

    rng = np.random.default_rng(7)
    r = rng.standard_normal(n)

    # Construction-time selection.
    z_ctor = _apply_to_dense_rhs(_build_precond(A, selection=_selection_field(free)), r)

    # Post-construction set_selection (mirrors set_csr_provider wiring on the
    # tifem side).  Set BEFORE the first apply so the lazy V-cycle picks it up.
    prec = _build_precond(A, selection=None)
    prec.set_selection(_selection_field(free))
    z_setter = _apply_to_dense_rhs(prec, r)

    assert np.allclose(z_ctor, z_setter, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# AC-sel-4: M^{-1} stays SPD with a non-trivial selection in play.
# ---------------------------------------------------------------------------
def test_minv_spd_with_selection():
    m = 9
    A = _spd_diffusion_2d(m, scale=1.0)
    n = A.shape[0]
    free = np.ones(n, dtype=np.float64)
    free[np.arange(0, n, 6)] = 0.0
    free_idx = np.flatnonzero(free > 0.5)

    prec = _build_precond(A, selection=_selection_field(free))

    # Build the dense M^{-1} by applying to unit vectors.
    Minv = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        Minv[:, j] = _apply_to_dense_rhs(prec, e)

    # Restrict to the FREE subspace (the constrained rows/cols are identically
    # zero under the selection mask, so the full M^{-1} is singular by design).
    Mfree = Minv[np.ix_(free_idx, free_idx)]

    # Symmetric.
    sym_err = np.linalg.norm(Mfree - Mfree.T) / max(np.linalg.norm(Mfree), 1e-300)
    assert sym_err <= 1e-10, f"M^-1 not symmetric on free subspace: {sym_err}"

    # Positive-definite on the free subspace.
    eigs = np.linalg.eigvalsh(0.5 * (Mfree + Mfree.T))
    assert eigs.min() > 0.0, f"M^-1 not SPD on free subspace; min eig {eigs.min()}"


def _spd_block(nn, b, seed, dirichlet_row=None, shuffle=False):
    rng = np.random.default_rng(seed)
    M = sp.random(
        nn * b, nn * b, density=0.08, random_state=int(rng.integers(1 << 30)), format="csr"
    )
    A = (M @ M.T + 0.5 * sp.eye(nn * b)).tocsr()
    if (
        dirichlet_row is not None
    ):  # identity row / column (a constrained DOF, as tifem's CSR provider emits)
        A = A.tolil()
        A[dirichlet_row, :] = 0.0
        A[:, dirichlet_row] = 0.0
        A[dirichlet_row, dirichlet_row] = 1.0
        A = A.tocsr()
    A.sort_indices()
    if shuffle:  # unsorted columns inside each row
        A = A.copy()
        for i in range(A.shape[0]):
            s, e = A.indptr[i], A.indptr[i + 1]
            p = rng.permutation(e - s)
            A.indices[s:e] = A.indices[s:e][p]
            A.data[s:e] = A.data[s:e][p]
        A.has_sorted_indices = False
    return A


def _dense_block_frobenius(A, b):
    D = A.toarray()
    nn = D.shape[0] // b
    return np.sqrt((D.reshape(nn, b, nn, b) ** 2).sum(axis=(1, 3)))


def _block_tridiagonal(nn, b=3):
    """Large SPD block-tridiagonal operator (a 1-D chain of b-DOF nodes)."""
    rng = np.random.default_rng(7)
    off = -0.3 * np.abs(rng.standard_normal((nn - 1, b, b)))
    blocks = {}
    for i in range(nn):
        blocks[(i, i)] = 4.0 * np.eye(b) + 0.1
    for i in range(nn - 1):
        blocks[(i, i + 1)] = off[i]
        blocks[(i + 1, i)] = off[i].T
    rows, cols, vals = [], [], []
    for (I, J), B in blocks.items():
        r, c = np.meshgrid(np.arange(b), np.arange(b), indexing="ij")
        rows.append((I * b + r).ravel())
        cols.append((J * b + c).ravel())
        vals.append(B.ravel())
    A = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nn * b, nn * b)
    )
    A.sort_indices()
    return A


def _np(A):
    return NpCSR((A.data, A.indices, A.indptr), shape=A.shape)


# --- O(nnz) setup helpers (issue #899) ---


@pytest.mark.parametrize("b", [2, 3, 4])
@pytest.mark.parametrize("variant", ["plain", "dirichlet", "unsorted"])
def test_block_frobenius_matches_dense_definition(b, variant):
    A = _spd_block(
        30,
        b,
        seed=b,
        dirichlet_row=4 if variant == "dirichlet" else None,
        shuffle=variant == "unsorted",
    )
    ref = _dense_block_frobenius(A, b)
    got = _block_frobenius_csr(A.indptr, A.indices, A.data, b, 30, ti.f64)
    assert got.shape == (30, 30)
    np.testing.assert_allclose(got.toarray(), ref, rtol=1e-13, atol=0.0)
    assert got.nnz == np.count_nonzero(ref)
    assert np.all(np.diff(got.indices[got.indptr[0] : got.indptr[1]]) > 0)  # sorted, no duplicates


def test_block_frobenius_large_operator_is_sparse():
    nn = 60_000
    A = _block_tridiagonal(nn)
    got = _block_frobenius_csr(A.indptr, A.indices, A.data, 3, nn, ti.f64)
    assert got.shape == (nn, nn) and got.nnz == 3 * nn - 2
    D = A[:6, :6].toarray()
    assert got.indices[:2].tolist() == [0, 1]
    np.testing.assert_allclose(
        got.data[:2],
        [np.sqrt((D[:3, :3] ** 2).sum()), np.sqrt((D[:3, 3:6] ** 2).sum())],
        rtol=1e-14,
    )


def test_block_gershgorin_large_operator_is_sparse():
    nn = 60_000
    A = _block_tridiagonal(nn)
    got = _block_gershgorin_lambda_max(_np(A), 3)
    # all diagonal blocks are equal (4 I + 0.1): one R for every node
    G = A[:3, :3].toarray()
    eps = 1e-10 * np.trace(G) / 3
    w, V = np.linalg.eigh(G + eps * np.eye(3))
    R1 = V @ np.diag(w**-0.5) @ V.T
    R = sp.kron(sp.eye(nn), R1, format="csr")
    ref = float(abs(R @ A @ R).sum(axis=1).max())
    assert got == pytest.approx(ref, rel=1e-12)


# ------------------------------------------------------------------------------------------ hierarchy reuse


def _laplace2d(m, scale=1.0, edge_weight=None):
    """2-D graph Laplacian + 1e-3 I, assembled edge by edge: K = sum_e w_e k_e + 1e-3 I with k_e >= 0, so scaling
    the edge weights by factors in [a, 1] gives a K0 <= K <= K0 (the plate's element Loewner bracket)."""
    n = m * m
    rows, cols, vals = list(range(n)), list(range(n)), [1e-3] * n
    for i in range(m):
        for j in range(m):
            c = i * m + j
            for ii, jj in ((i + 1, j), (i, j + 1)):
                if ii < m and jj < m:
                    cc = ii * m + jj
                    w = scale * (edge_weight(c, cc) if edge_weight else 1.0)
                    rows += [c, cc, c, cc]
                    cols += [c, cc, cc, c]
                    vals += [w, w, -w, -w]
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    A.sort_indices()
    return A


class _Provider:
    def __init__(self, A):
        self.A, self.calls, self.revision = A, 0, 0

    def __call__(self):
        self.calls += 1
        return self.A


def _prec(provider, **kw):
    layout = LayoutSpec(ndim=1, dims=(provider.A.shape[0],), kind="scalar")
    return SmoothedAggregationAMGPreconditioner(layout, num_levels=10, smoother_steps=2, max_coarse=16,
                                                csr_provider=provider, **kw)  # fmt: skip


def test_revision_gate_skips_unchanged_operator():
    prov = _Provider(_laplace2d(16))
    prec = _prec(prov, revision_provider=lambda: prov.revision)
    prec.assemble()
    prec.assemble()
    prec.assemble()
    assert (prov.calls, prec.n_builds, prec.n_refreshes, prec.n_skipped) == (1, 1, 0, 2)
    prov.A, prov.revision = _laplace2d(16, scale=3.0), 1
    prec.assemble()
    assert (prov.calls, prec.n_builds, prec.n_refreshes) == (2, 1, 1)
    np.testing.assert_allclose(prec.levels[0].A_csr.toarray(), prov.A.toarray())
    prec.invalidate()  # forced re-pull at an unchanged revision
    prec.assemble()
    assert prov.calls == 3


def test_no_revision_provider_keeps_refresh_every_assemble():
    prov = _Provider(_laplace2d(12))
    prec = _prec(prov)
    for _ in range(3):
        prec.assemble()
    assert (prov.calls, prec.n_builds, prec.n_refreshes, prec.n_skipped) == (3, 1, 2, 0)


def _pcg_iterations(A, prec, seed=0):
    n = A.shape[0]
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
    b = s.build_field("b")
    x = s.build_field("x")
    s.place_fields(b, x)
    s.finalize()
    Af = _np(A)
    from tisolvers.linear.smoothed_aggregation import AMGLevel

    op = AMGLevel(Af, None)
    s.set_operator(op.matvec)
    xs = np.random.default_rng(seed).standard_normal(n)
    b.from_numpy(A @ xs)
    x.from_numpy(np.zeros(n))
    info, it, _ = s.solve(b, x, rtol=1e-10, atol=0.0, maxiter=2000, precond=prec)
    return info, it, float(np.linalg.norm(x.to_numpy() - xs) / np.linalg.norm(xs))


def test_frozen_reference_hierarchy_preconditions_a_spectrally_equivalent_family():
    m = 24
    K0 = _laplace2d(m)
    rng = np.random.default_rng(3)
    fac = rng.uniform(0.54, 1.0, m * m)
    band = lambda c: m // 3 <= c // m < m // 2  # noqa: E731  (a band of grid rows is "damaged")
    K = _laplace2d(m, edge_weight=lambda c, cc: fac[c] if band(c) and band(cc) else 1.0)
    lam = sla.eigh(K.toarray(), K0.toarray(), eigvals_only=True)
    assert (
        lam.min() >= 0.54 - 1e-12 and lam.max() <= 1.0 + 1e-12 and lam.min() < 0.99
    )  # bracketed, not trivial

    prov = _Provider(K0)
    prec = _prec(prov, frozen=True)
    prec.assemble()  # built on K0
    info0, it0, err0 = _pcg_iterations(K0, prec)
    prov.A = K
    prec.assemble()  # frozen: not pulled
    assert prov.calls == 1 and prec.n_skipped == 1
    np.testing.assert_allclose(prec.levels[0].A_csr.toarray(), K0.toarray())
    info1, it1, err1 = _pcg_iterations(K, prec)
    assert info0 == 0 and info1 == 0 and err0 < 1e-7 and err1 < 1e-7
    assert it1 <= int(np.ceil(it0 * np.sqrt(1 / lam.min()) * 1.25)) + 2
    prec.invalidate()
    prec.assemble()  # re-anchored on K
    assert prov.calls == 2
    np.testing.assert_allclose(prec.levels[0].A_csr.toarray(), K.toarray())


# ------------------------------------------------------------------------------------------ rebuild memory


def _hex8_ke(nu=0.3):
    """Unit-cube HEX8 isotropic-elasticity stiffness (E = 1, 2x2x2 Gauss)."""
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1.0 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = mu * np.eye(3)
    xi = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                   [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)  # fmt: skip
    Ke = np.zeros((24, 24))
    for gp in xi / np.sqrt(3.0):
        dN = (
            0.25
            * xi
            * np.prod(1 + xi[:, None, :] * gp[None, None, :] * (1 - np.eye(3))[None], axis=2)
        )
        Bm = np.zeros((6, 24))
        for a, (dx, dy, dz) in enumerate(dN):
            Bm[[0, 3, 5], 3 * a] = dx, dy, dz
            Bm[[1, 3, 4], 3 * a + 1] = dy, dx, dz
            Bm[[2, 4, 5], 3 * a + 2] = dz, dy, dx
        Ke += Bm.T @ D @ Bm / 8.0
    return Ke


def _hex8_block(ne):
    """Element connectivity, nodal coordinates and Dirichlet mask (z = 0 face) of an ne^3 block."""
    nn = ne + 1
    I, J, K = np.meshgrid(np.arange(ne), np.arange(ne), np.arange(ne), indexing="ij")
    base = ((I * nn + J) * nn + K).ravel()
    off = np.array([0, nn * nn, nn * nn + nn, nn, 1, nn * nn + 1, nn * nn + nn + 1, nn + 1])
    X = np.stack(np.meshgrid(*(np.arange(nn),) * 3, indexing="ij"), -1).reshape(-1, 3)
    fixed = np.repeat(X[:, 2] == 0, 3)
    return base[:, None] + off[None, :], X.astype(np.float64), fixed


def _hex8_tangent(conn, nnodes, scale, Ke, fixed):
    """K = sum_e scale_e Ke with Dirichlet rows/columns zeroed (pattern kept) and a unit diagonal."""
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), 24)
    vals = (scale[:, None, None] * Ke).ravel()
    rows, cols = np.repeat(dofs, 24, axis=1).ravel(), np.tile(dofs, (1, 24)).ravel()
    K = sp.csr_matrix((vals, (rows, cols)), shape=(3 * nnodes, 3 * nnodes))
    K.sum_duplicates()
    K.sort_indices()
    r = np.repeat(np.arange(K.shape[0]), np.diff(K.indptr))
    kill = fixed[r] | fixed[K.indices]
    K.data[kill] = 0.0
    K.data[kill & (r == K.indices)] = 1.0
    return K


def _device_state():
    """(SNode trees, compiled kernels, peak RSS in MiB) of this process."""
    import resource
    import sys

    runtime = ti.lang.impl.get_runtime()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / 2**20 if sys.platform == "darwin" else peak / 2**10
    return runtime.prog.get_snode_tree_size(), runtime.get_num_compiled_functions(), peak_mib


def _vector_amg(holder, coords, fixed, **kw):
    """The tifem hp_multigrid configuration: BSR fine level, block smoother, rigid-body modes."""
    nnodes = coords.shape[0]
    sel = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    sel.from_numpy((1.0 - fixed.reshape(nnodes, 3)).astype(np.float64))
    prec = SmoothedAggregationAMGPreconditioner(
        LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=3), num_levels=25,
        smoother_steps=3, max_coarse=32, block_size=3, use_bsr_fine=True,
        use_block_smoother=True, coords=coords, selection=sel,
        csr_provider=lambda: holder["K"], revision_provider=lambda: holder["rev"], **kw,
    )  # fmt: skip
    return prec, sel


class _VectorApply:
    """``z = M^-1 r`` on one pair of vector fields, allocated once (a root field per call
    would add an SNode tree per call and hide the count under test)."""

    def __init__(self, r_host):
        n = r_host.shape[0]
        self.r = ti.Vector.field(3, ti.f64, shape=(n,))
        self.z = ti.Vector.field(3, ti.f64, shape=(n,))
        self.r.from_numpy(r_host)

    def __call__(self, prec):
        prec.apply(self.z, self.r)
        return self.z.to_numpy()


def test_same_pattern_refresh_reuses_device_storage_and_memory_stays_flat():
    """Ten numeric refreshes (new revision, same pattern): no new SNode tree, no recompile,
    the same V-cycle and fields, bounded peak RSS, and the cycle of a freshly built V-cycle."""
    conn, X, fixed = _hex8_block(10)
    Ke = _hex8_ke()
    rng = np.random.default_rng(5)
    holder = {"rev": 0, "K": _hex8_tangent(conn, len(X), np.ones(len(conn)), Ke, fixed)}
    prec, _sel = _vector_amg(holder, X, fixed)
    apply = _VectorApply(rng.standard_normal((len(X), 3)))

    def refresh(rev):
        scale = rng.uniform(0.5, 1.5, len(conn))
        holder["rev"], holder["K"] = rev, _hex8_tangent(conn, len(X), scale, Ke, fixed)
        prec.assemble()
        return apply(prec)

    prec.assemble()
    apply(prec)
    built_cycle = prec._vcycle
    # The uniform first tangent has exact-zero coarse entries that the scaled ones fill
    # in. The Galerkin products keep those zeros stored, so the coarse patterns are
    # fixed from the build on and no refresh rebuilds the cycle.
    refresh(1)
    refresh(2)
    assert prec._vcycle is built_cycle and prec.n_vcycle_builds == 1
    cycle, bsr, n_cycles = prec._vcycle, prec._bsr_fine, prec.n_vcycle_builds
    fields = (
        cycle._x[0],
        cycle._b[-1],
        cycle.smoothers[0].Rblk,
        cycle.coarse_solver._Ainv,
        bsr._block_data,
    )
    trees0, compiled0, peak0 = _device_state()

    for rev in range(3, 13):
        z = refresh(rev)

    trees, compiled, peak = _device_state()
    assert (prec.n_builds, prec.n_refreshes, prec.n_vcycle_builds) == (1, 12, n_cycles)
    assert prec._vcycle is cycle and prec._bsr_fine is bsr
    now = (
        cycle._x[0],
        cycle._b[-1],
        cycle.smoothers[0].Rblk,
        cycle.coarse_solver._Ainv,
        bsr._block_data,
    )
    assert all(a is b for a, b in zip(fields, now, strict=True))
    assert trees == trees0, f"refreshes allocated SNode trees ({trees0} -> {trees})"
    assert compiled == compiled0, f"refreshes recompiled kernels ({compiled0} -> {compiled})"
    assert peak - peak0 < 64.0, f"peak RSS grew {peak - peak0:.0f} MiB over 10 refreshes"

    # In place == rebuilt: a V-cycle built from scratch on the refreshed levels gives the same z.
    prec._release_vcycle()
    np.testing.assert_allclose(apply(prec), z, rtol=1e-12, atol=1e-14)
    assert prec.n_vcycle_builds == n_cycles + 1


def test_pattern_change_destroys_the_replaced_hierarchy():
    """Alternating sparsity patterns rebuild every time; the replaced trees are destroyed, so
    the tree count stays flat and the old V-cycle's and levels' storage is released."""
    conn, X, fixed = _hex8_block(6)
    Ke = _hex8_ke()
    keep = np.ones(len(conn), bool)
    keep[:6] = False  # a missing row of elements: a different pattern
    mass = 1e-6 * sp.eye(3 * len(X), format="csr")  # every row keeps a diagonal

    def tangent(rev):
        c = conn if rev % 2 == 0 else conn[keep]
        return (_hex8_tangent(c, len(X), np.ones(len(c)), Ke, fixed) + mass).tocsr()

    holder = {"rev": 0, "K": tangent(0)}
    prec, _sel = _vector_amg(holder, X, fixed)
    apply = _VectorApply(np.random.default_rng(1).standard_normal((len(X), 3)))
    prec.assemble()
    apply(prec)
    trees = []
    for rev in range(1, 7):
        old_cycle, old_bsr, old_levels = prec._vcycle, prec._bsr_fine, prec.levels
        holder["rev"], holder["K"] = rev, tangent(rev)
        prec.assemble()
        z = apply(prec)
        assert prec._vcycle is not old_cycle
        assert old_cycle._owned._tree_ptr is None and old_bsr._owned._tree_ptr is None
        assert all(lvl._owned is None for lvl in old_levels)
        trees.append(_device_state()[0])
        assert np.all(np.isfinite(z))
    assert prec.n_builds == 7
    assert max(trees) == trees[0], f"SNode trees grew across rebuilds: {trees}"


def test_release_frees_everything_and_assemble_rebuilds():
    conn, X, fixed = _hex8_block(4)
    holder = {"rev": 0, "K": _hex8_tangent(conn, len(X), np.ones(len(conn)), _hex8_ke(), fixed)}
    prec, _sel = _vector_amg(holder, X, fixed)
    apply = _VectorApply(np.random.default_rng(2).standard_normal((len(X), 3)))
    prec.assemble()
    z0 = apply(prec)
    cycle = prec._vcycle
    prec.release()
    assert prec.levels is None and prec._vcycle is None and cycle._owned._tree_ptr is None
    prec.assemble()  # same revision, but the hierarchy is gone: rebuilt
    np.testing.assert_allclose(apply(prec), z0, rtol=1e-12, atol=1e-14)
    assert prec.n_builds == 2
