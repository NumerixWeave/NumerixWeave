"""``MonolithicBlockNewton`` against dense blocks: the block action and Newton step, active-set
rows, the diagonal and triangular block preconditioners with Neumann Schur degree, the
Chebyshev strain block, the local weight, deflation of the percolating band, and extra
damage-like fields.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels in the
# module under test.

import gc
import itertools
import math

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear.base import PreconditionerBase

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels in the
# module under test.
from tisolvers.nonlinear.monolithic_block import (
    DamageBlock,
    MonolithicBlockNewton,
    MonolithicBlockOperator,
)
from tisolvers.nonlinear.reduced_schur import ReducedSchurOps, TrialOutcome
from tisolvers.utils.layout import Layout

N = 5  # sites


M = 2  # mat_dim: 4 mechanical components per site


NX = N * M * M


ND = N


@pytest.fixture(autouse=True)
def _ti():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()


def _scalar(n):
    b = ti.FieldsBuilder()
    f = ti.field(ti.f64)
    b.dense(ti.i, n).place(f)
    b.finalize()
    return f


def _matrix(n):
    b = ti.FieldsBuilder()
    f = ti.Matrix.field(M, M, dtype=ti.f64)
    b.dense(ti.i, n).place(f)
    b.finalize()
    return f


class _Dense:
    def __init__(self, seed=3, mask=None, n=N):
        rng = np.random.default_rng(seed)
        self.n, self.nx, self.nd = n, n * M * M, n
        nx, nd = self.nx, self.nd
        self.A = rng.normal(size=(nx, nx)) + 4.0 * nx * np.eye(nx)
        self.B = 3.0 * rng.normal(size=(nx, nd))
        self.C = 3.0 * rng.normal(size=(nd, nx))
        self.D = rng.normal(size=(nd, nd)) + 3.0 * nd * np.eye(nd)
        self.calls = {"A": 0, "B": 0, "C": 0, "D": 0, "solve_A": 0}
        self.mask = mask

    def make_x(self):
        return _matrix(self.n)

    def make_d(self):
        return _scalar(self.n)

    def apply_A(self, out, v):
        self.calls["A"] += 1
        out.from_numpy((self.A @ v.to_numpy().reshape(self.nx)).reshape(self.n, M, M))

    def solve_A(self, rhs, out, tol):
        self.calls["solve_A"] += 1
        out.from_numpy(
            np.linalg.solve(self.A, rhs.to_numpy().reshape(self.nx)).reshape(self.n, M, M)
        )
        return {"certified": True}

    def apply_B(self, out, v):
        self.calls["B"] += 1
        out.from_numpy((self.B @ v.to_numpy()).reshape(self.n, M, M))

    def apply_C(self, out, v):
        self.calls["C"] += 1
        out.from_numpy(self.C @ v.to_numpy().reshape(self.nx))

    def apply_D(self, out, v):
        self.calls["D"] += 1
        out.from_numpy(self.D @ v.to_numpy())

    def ops(self):
        free = None
        if self.mask is not None:
            free = _scalar(self.n)
            free.from_numpy(self.mask.astype(np.float64))
        return ReducedSchurOps(
            apply_A=self.apply_A,
            solve_A=self.solve_A,
            apply_B=self.apply_B,
            apply_C=self.apply_C,
            apply_D=self.apply_D,
            free_mask=free,
        )

    def jacobian(self):
        """The dense block Jacobian with active damage rows/cols as identity."""
        nx = self.nx
        J = np.block([[self.A, self.B], [self.C, self.D]])
        if self.mask is not None:
            m = self.mask.astype(float)
            Pm = np.diag(m)
            J[nx:, :] = Pm @ J[nx:, :]
            J[:, nx:] = J[:, nx:] @ Pm
            J[nx:, nx:] += np.diag(1.0 - m)
        return J


def _newton(dense, **kw):
    return MonolithicBlockNewton(
        dense.ops(),
        Layout.scalar(ndim=1, dims=(dense.n,)),
        make_x_field=dense.make_x,
        make_d_field=dense.make_d,
        mat_dim=M,
        restart=20,
        krylov_maxiter=400,
        krylov_rtol=1.0e-12,
        **kw,
    )


def _packed(nk, x_np, d_np):
    x, d = _matrix(N), _scalar(N)
    x.from_numpy(x_np.reshape(N, M, M))
    d.from_numpy(d_np)
    v = nk._make_v()
    nk.operator.pack(v, x, d)
    return v


def _unpacked(nk, v):
    x, d = _matrix(N), _scalar(N)
    nk.operator.unpack(v, x, d)
    return np.concatenate([x.to_numpy().reshape(NX), d.to_numpy()])


# ---------------------------------------------------------------------------


def test_the_block_action_is_the_dense_block_matvec():
    dense = _Dense()
    nk = _newton(dense)
    rng = np.random.default_rng(1)
    v = rng.normal(size=NX + ND)
    out = nk._make_v()
    nk.operator.apply(out, _packed(nk, v[:NX], v[NX:]))
    assert np.allclose(_unpacked(nk, out), dense.jacobian() @ v, rtol=1.0e-12, atol=1.0e-12)


def test_active_damage_rows_are_identity_and_active_columns_are_dropped():
    mask = np.array([1, 0, 1, 1, 0])
    dense = _Dense(mask=mask)
    nk = _newton(dense)
    rng = np.random.default_rng(2)
    v = rng.normal(size=NX + ND)
    out = nk._make_v()
    nk.operator.apply(out, _packed(nk, v[:NX], v[NX:]))
    got = _unpacked(nk, out)
    assert np.allclose(got, dense.jacobian() @ v, rtol=1.0e-12, atol=1.0e-12)
    # the active rows return their own input, untouched by the blocks
    assert np.allclose(got[NX:][mask == 0], v[NX:][mask == 0])


def test_the_step_is_the_dense_newton_step_and_needs_no_sensitivity_solve():
    dense = _Dense()
    nk = _newton(dense, trust_radius=1.0e9)
    rng = np.random.default_rng(4)
    rd_np, rm_np = rng.normal(size=ND), rng.normal(size=NX)
    rd, rm = _scalar(N), _matrix(N)
    rd.from_numpy(rd_np)
    rm.from_numpy(rm_np.reshape(N, M, M))
    want = np.linalg.solve(dense.jacobian(), -np.concatenate([rm_np, rd_np]))
    seen = {}

    def evaluate(alpha, dd, dx):
        seen.update(alpha=alpha, dd=dd.to_numpy(), dx=dx.to_numpy().reshape(NX))
        return TrialOutcome(gate=0.1)

    rec = nk.step(rd, rm, evaluate, base_gate=1.0)
    assert rec["accepted"], rec
    assert seen["alpha"] == 1.0
    assert np.allclose(seen["dx"], want[:NX], rtol=1.0e-8, atol=1.0e-10)
    assert np.allclose(seen["dd"], want[NX:], rtol=1.0e-8, atol=1.0e-10)
    cert = rec["linear_certificate"]
    assert cert["eta_d"] < 1.0e-9 and cert["eta_m"] < 1.0e-9
    # THE cost claim: no nested solve, about one A application per Krylov iteration.
    assert dense.calls["solve_A"] == 0
    assert dense.calls["A"] <= rec["krylov_iterations"] + 4, dense.calls
    assert dense.calls["A"] == dense.calls["B"] == dense.calls["C"] == dense.calls["D"]
    assert nk.work()["block_apply_count"] == rec["krylov_iterations"] + (
        dense.calls["A"] - rec["krylov_iterations"] - 1
    )


def test_the_step_with_an_active_set_leaves_active_damage_unmoved():
    mask = np.array([1, 1, 0, 1, 0])
    dense = _Dense(mask=mask)
    nk = _newton(dense, trust_radius=1.0e9)
    rng = np.random.default_rng(5)
    rd, rm = _scalar(N), _matrix(N)
    rd_np, rm_np = rng.normal(size=ND), rng.normal(size=NX)
    rd.from_numpy(rd_np)
    rm.from_numpy(rm_np.reshape(N, M, M))
    seen = {}
    rec = nk.step(
        rd,
        rm,
        lambda a, dd, dx: (
            seen.update(dd=dd.to_numpy(), dx=dx.to_numpy().reshape(NX)) or TrialOutcome(gate=0.1)
        ),
        1.0,
    )
    assert rec["accepted"]
    assert np.allclose(seen["dd"][mask == 0], 0.0, atol=1.0e-14)
    # and on the free set the pair solves the masked block system exactly
    want = np.linalg.solve(dense.jacobian(), -np.concatenate([rm_np, rd_np * mask]))
    assert np.allclose(seen["dx"], want[:NX], rtol=1.0e-8, atol=1.0e-10)
    assert np.allclose(seen["dd"], want[NX:], rtol=1.0e-8, atol=1.0e-10)


class _ExactInverse(PreconditionerBase):
    def __init__(self, A):
        self.Ainv = np.linalg.inv(A)
        self.calls = 0

    def apply(self, z, r):
        self.calls += 1
        r_np = r.to_numpy()
        z.from_numpy((self.Ainv @ r_np.reshape(-1)).reshape(r_np.shape))


def test_the_block_preconditioner_reaches_gmres_and_keeps_the_answer():
    dense = _Dense(seed=8)
    plain = _newton(dense, trust_radius=1.0e9)
    px = _ExactInverse(dense.A)
    diag = _scalar(N)
    diag.from_numpy(np.diag(dense.D).copy())
    pre = _newton(dense, trust_radius=1.0e9, precond_x=px, diag_d=diag)
    rng = np.random.default_rng(9)
    rd_np, rm_np = rng.normal(size=ND), rng.normal(size=NX)
    got = {}
    for tag, nk in (("plain", plain), ("pre", pre)):
        rd, rm = _scalar(N), _matrix(N)
        rd.from_numpy(rd_np)
        rm.from_numpy(rm_np.reshape(N, M, M))
        seen = {}

        def evaluate(alpha, dd, dx, _seen=seen):
            _seen.update(dd=dd.to_numpy(), dx=dx.to_numpy().reshape(NX))
            return TrialOutcome(gate=0.1)

        rec = nk.step(rd, rm, evaluate, 1.0)
        assert rec["accepted"], rec
        got[tag] = (seen["dd"], seen["dx"], rec["krylov_iterations"])
    assert np.allclose(got["plain"][0], got["pre"][0], rtol=1.0e-7, atol=1.0e-9)
    assert np.allclose(got["plain"][1], got["pre"][1], rtol=1.0e-7, atol=1.0e-9)
    assert px.calls >= 1 and pre.work()["block_precond_applications"] >= 1
    assert got["pre"][2] <= got["plain"][2]


def test_a_missing_mechanical_residual_is_refused():
    dense = _Dense()
    nk = _newton(dense)
    rd = _scalar(N)
    with pytest.raises(ValueError, match="mechanical residual"):
        nk.step(rd, None, lambda *a: TrialOutcome(gate=0.1), 1.0)


def test_a_trial_that_never_decreases_the_gate_is_refused_on_the_ladder():
    dense = _Dense()
    nk = _newton(dense, trust_radius=1.0e9, alpha_min=0.25)
    rng = np.random.default_rng(6)
    rd, rm = _scalar(N), _matrix(N)
    rd.from_numpy(rng.normal(size=ND))
    rm.from_numpy(rng.normal(size=(N, M, M)))
    alphas = []
    rec = nk.step(
        rd, rm, lambda a, dd, dx: alphas.append(a) or TrialOutcome(gate=5.0), base_gate=1.0
    )
    assert not rec["accepted"]
    assert rec["termination_reason"] == "block_globalization_failure"
    assert alphas == [1.0, 0.5, 0.25]


# ---------------------------------------------------------------------------
# The block-triangular form and the approximate Schur complement on d.


class _ExactSchurInverse(PreconditionerBase):
    """``S^-1`` of the dense masked Schur complement (identity on the active rows)."""

    def __init__(self, dense):
        J = dense.jacobian()
        A, B, C, D = J[:NX, :NX], J[:NX, NX:], J[NX:, :NX], J[NX:, NX:]
        self.Sinv = np.linalg.inv(D - C @ np.linalg.solve(A, B))
        self.calls = 0

    def apply(self, z, r):
        self.calls += 1
        z.from_numpy(self.Sinv @ r.to_numpy())


def _apply_block_precond(nk, r_np):
    r = _packed(nk, r_np[:NX], r_np[NX:])
    z = nk._make_v()
    nk.preconditioner.apply(z, r)
    return _unpacked(nk, z)


def _numpy_block_precond(dense, r_np, *, form, degree, pd_diag):
    """The reference algebra of ``MonolithicBlockPreconditioner`` on the dense blocks."""
    m = np.ones(ND) if dense.mask is None else dense.mask.astype(float)
    J = dense.jacobian()
    B, C = J[:NX, NX:], J[NX:, :NX]  # already masked by jacobian()
    Ainv = np.linalg.inv(dense.A)
    PDinv = np.diag(1.0 / pd_diag)
    z_x = Ainv @ r_np[:NX]
    y = m * r_np[NX:]
    if form == "triangular":
        y = y - m * (C @ z_x)
    N = PDinv @ np.diag(m) @ C @ Ainv @ B @ np.diag(m)
    z_d = PDinv @ y
    term = z_d.copy()
    for _ in range(degree):
        term = N @ term
        z_d = z_d + term
    z_d = m * z_d + (1.0 - m) * r_np[NX:]
    return np.concatenate([z_x, z_d])


@pytest.mark.parametrize("mask", [None, np.array([1, 0, 1, 1, 0])])
def test_the_triangular_form_with_exact_blocks_converges_in_two_iterations(mask):
    """P = [[A, 0], [C, S]] left-preconditions J to [[I, A^-1 B], [0, I]]: minimal polynomial degree 2."""
    dense = _Dense(seed=11, mask=mask)
    nk = _newton(
        dense,
        trust_radius=1.0e9,
        precond_x=_ExactInverse(dense.A),
        precond_d=_ExactSchurInverse(dense),
        block_precond_form="triangular",
    )
    rng = np.random.default_rng(12)
    rd_np, rm_np = rng.normal(size=ND), rng.normal(size=NX)
    rd, rm = _scalar(N), _matrix(N)
    rd.from_numpy(rd_np)
    rm.from_numpy(rm_np.reshape(N, M, M))
    seen = {}
    rec = nk.step(
        rd,
        rm,
        lambda a, dd, dx: (
            seen.update(dd=dd.to_numpy(), dx=dx.to_numpy().reshape(NX)) or TrialOutcome(gate=0.1)
        ),
        1.0,
    )
    assert rec["accepted"], rec
    assert rec["krylov_iterations"] <= 3, rec["krylov_iterations"]
    m = np.ones(ND) if mask is None else mask.astype(float)
    want = np.linalg.solve(dense.jacobian(), -np.concatenate([rm_np, rd_np * m]))
    assert np.allclose(seen["dx"], want[:NX], rtol=1.0e-8, atol=1.0e-10)
    assert np.allclose(seen["dd"], want[NX:], rtol=1.0e-8, atol=1.0e-10)
    # the triangular form spends one C application per preconditioner application
    w = nk.work()
    assert w["block_precond_C_applications"] == w["block_precond_applications"]
    assert w["block_precond_B_applications"] == 0


@pytest.mark.parametrize("form", ["diagonal", "triangular"])
@pytest.mark.parametrize("degree", [0, 1, 3])
@pytest.mark.parametrize("mask", [None, np.array([1, 1, 0, 1, 0])])
def test_the_preconditioner_is_the_documented_polynomial(form, degree, mask):
    """``z = M^-1 r`` matches the numpy transcription of the docstring, mask included."""
    dense = _Dense(seed=21, mask=mask)
    pd_diag = np.diag(dense.D).copy()
    diag = _scalar(N)
    diag.from_numpy(pd_diag)
    nk = _newton(
        dense,
        precond_x=_ExactInverse(dense.A),
        diag_d=diag,
        block_precond_form=form,
        schur_degree=degree,
    )
    rng = np.random.default_rng(22)
    r_np = rng.normal(size=NX + ND)
    got = _apply_block_precond(nk, r_np)
    want = _numpy_block_precond(dense, r_np, form=form, degree=degree, pd_diag=pd_diag)
    assert np.allclose(got, want, rtol=1.0e-12, atol=1.0e-12)
    w = nk.work()
    assert w["block_precond_applications"] == 1
    assert w["block_precond_B_applications"] == degree
    assert w["block_precond_C_applications"] == degree + (1 if form == "triangular" else 0)
    assert w["block_precond_x_applications"] == 1 + degree


def test_the_neumann_degree_buys_iterations_when_the_series_converges():
    """With P_D = D and rho(N) < 1, N = D^-1 C A^-1 B, more degree means fewer Krylov iterations."""
    n = 40
    dense = _Dense(seed=31, n=n)
    rng = np.random.default_rng(32)
    dense.D = np.diag(3.0 * dense.nd + rng.normal(size=dense.nd))
    dense.B *= 7.0
    dense.C *= 7.0
    pd_diag = np.diag(dense.D).copy()
    N_mat = np.diag(1.0 / pd_diag) @ dense.C @ np.linalg.solve(dense.A, dense.B)
    rho = np.max(np.abs(np.linalg.eigvals(N_mat)))
    assert 0.2 < rho < 1.0, rho  # a coupling worth approximating, and a convergent series
    rd_np, rm_np = rng.normal(size=dense.nd), rng.normal(size=dense.nx)
    counts = {}
    answers = {}
    for degree in (0, 1, 4):
        diag = _scalar(n)
        diag.from_numpy(pd_diag)
        nk = _newton(
            dense,
            trust_radius=1.0e9,
            precond_x=_ExactInverse(dense.A),
            diag_d=diag,
            block_precond_form="triangular",
            schur_degree=degree,
        )
        rd, rm = _scalar(n), _matrix(n)
        rd.from_numpy(rd_np)
        rm.from_numpy(rm_np.reshape(n, M, M))
        seen = {}

        def evaluate(alpha, dd, dx, _seen=seen):
            _seen.update(dd=dd.to_numpy(), dx=dx.to_numpy().reshape(dense.nx))
            return TrialOutcome(gate=0.1)

        rec = nk.step(rd, rm, evaluate, 1.0)
        assert rec["accepted"], rec
        counts[degree] = rec["krylov_iterations"]
        answers[degree] = np.concatenate([seen["dx"], seen["dd"]])
    want = np.linalg.solve(dense.jacobian(), -np.concatenate([rm_np, rd_np]))
    for degree, got in answers.items():
        assert np.allclose(got, want, rtol=1.0e-7, atol=1.0e-9), degree
    assert counts[4] <= counts[1] <= counts[0], counts
    assert counts[4] < counts[0], counts


def test_the_preconditioner_refuses_what_it_cannot_build():
    dense = _Dense(seed=51)
    with pytest.raises(ValueError, match="form"):
        _newton(dense, block_precond_form="upper")
    with pytest.raises(ValueError, match="schur_degree"):
        _newton(dense, schur_degree=-1)
    diag = _scalar(N)
    diag.from_numpy(np.diag(dense.D).copy())
    with pytest.raises(ValueError, match="not both"):
        _newton(dense, diag_d=diag, precond_d=_ExactSchurInverse(dense))
    # a Schur degree without an A^-1 approximation is refused when applied, not silently identity
    nk = _newton(dense, diag_d=diag, schur_degree=1)
    rd, rm = _scalar(N), _matrix(N)
    rng = np.random.default_rng(52)
    rd.from_numpy(rng.normal(size=ND))
    rm.from_numpy(rng.normal(size=(N, M, M)))
    with pytest.raises(ValueError, match="precond_x"):
        nk.step(rd, rm, lambda *a: TrialOutcome(gate=0.1), 1.0)


# ---------------------------------------------------------------------------
# The Chebyshev strain block: P_x as a fixed-degree polynomial in Gamma0 A.


class _Jacobi(PreconditionerBase):
    """``diag(A)^-1``: an INEXACT single-application P_x, which is the point.

    Against ``_ExactInverse`` a polynomial in ``Gamma0 A`` has nothing to buy
    -- the preconditioned operator is already the identity. The production
    ``Gamma0`` is not ``A^-1`` either, and the whole claim of the Chebyshev
    mode is about that gap.
    """

    def __init__(self, A):
        self.dinv = 1.0 / np.diag(A)
        self.calls = 0

    def apply(self, z, r):
        self.calls += 1
        r_np = r.to_numpy()
        z.from_numpy((self.dinv * r_np.reshape(-1)).reshape(r_np.shape))


def _cheb_newton(dense, precond_x, *, degree, lower, **kw):
    nk = _newton(
        dense,
        precond_x=precond_x,
        precond_x_mode="chebyshev",
        precond_x_degree=degree,
        precond_x_lower_fraction=lower,
        **kw,
    )
    nk.refresh_precond_x()
    return nk


def _px_matrix(nk, n, nx):
    """``P_x`` as a dense matrix, one column per unit vector."""
    cols = []
    e, z = _matrix(n), _matrix(n)
    for j in range(nx):
        v = np.zeros(nx)
        v[j] = 1.0
        e.from_numpy(v.reshape(n, M, M))
        nk.preconditioner._apply_x(z, e)
        cols.append(z.to_numpy().reshape(nx))
    return np.stack(cols, axis=1)


def _gamma0_spectrum(A, dinv):
    lam = np.linalg.eigvals(np.diag(dinv) @ A).real
    return float(lam.min()), float(lam.max())


def _spread_A(dense, seed, cond):
    """Replace ``dense.A`` with an SPD matrix whose spectrum spans ``cond``.

    ``_Dense`` builds ``A = noise + 4 nx I``, which is so diagonally dominant
    that ``diag(A)^-1 A`` has a condition number near one: a Jacobi ``Gamma0``
    is already almost ``A^-1`` there and a polynomial in it has nothing left to
    approximate. The strain block this exists for is the opposite case -- job
    156903 measured ``A^-1`` at 215-355 Gamma0-CG iterations -- so the tests
    that judge the polynomial use an operator with the spread to judge it on.
    """
    rng = np.random.default_rng(seed)
    nx = dense.nx
    Q, _ = np.linalg.qr(rng.normal(size=(nx, nx)))
    lam = np.logspace(0.0, np.log10(cond), nx)
    dense.A = (Q * lam) @ Q.T
    dense.A = 0.5 * (dense.A + dense.A.T)  # symmetric to the last bit
    return dense


def _symmetrized_error_norm(P, A):
    """``max_i |1 - lambda_i p_k(lambda_i)|`` over the spectrum of ``Gamma0 A``.

    ``I - P_x A`` is a polynomial in the NON-symmetric ``Gamma0 A``, so its
    Euclidean norm carries a factor of ``kappa(Gamma0^{1/2})`` that has nothing
    to do with the polynomial. Conjugating by ``diag(A)^{1/2}`` -- the
    similarity that makes ``Gamma0 A`` symmetric -- removes it and leaves
    exactly the quantity the Chebyshev bound is about.
    """
    s = np.sqrt(np.diag(A))
    E = np.eye(A.shape[0]) - P @ A
    return float(np.linalg.norm((s[:, None] * E) / s[None, :], 2))


def test_the_chebyshev_strain_block_converges_to_the_inverse_with_degree():
    """``||I - P_x A||`` falls with the degree and reaches the exact inverse."""
    dense = _spread_A(_Dense(seed=61), seed=610, cond=1.0e2)
    jac = _Jacobi(dense.A)
    lo, hi = _gamma0_spectrum(dense.A, jac.dinv)
    lower = lo / (1.1 * hi)  # alpha = lambda_min, beta = 1.1 lambda_max
    errors = {}
    for degree in (1, 2, 4, 8, 16, 32, 64):
        nk = _cheb_newton(dense, jac, degree=degree, lower=lower)
        report = nk.preconditioner._chebyshev.last_report
        # A power iteration converges to lambda_max FROM BELOW; the inflation
        # is what has to make the window cover the spectrum anyway, and a
        # window that does not is the defect this whole mode has to avoid.
        assert report["lambda_max"] <= hi * (1.0 + 1.0e-12), report
        assert report["lambda_max"] == pytest.approx(hi, rel=1.0e-2), report
        assert report["beta"] > hi, report
        assert report["beta"] == pytest.approx(1.1 * report["lambda_max"], rel=1.0e-12)
        assert report["alpha"] == pytest.approx(lower * report["beta"], rel=1.0e-12)
        errors[degree] = _symmetrized_error_norm(_px_matrix(nk, N, NX), dense.A)
    degrees = sorted(errors)
    assert all(errors[b] < errors[a] for a, b in itertools.pairwise(degrees)), errors
    # Measured on this model (kappa(Gamma0 A) ~ 91): degree 1 / 2 / 4 / 8 / 16
    # / 32 / 64 -> 0.980, 0.948, 0.855, 0.612, 0.225, 1.72e-2, 5.23e-5. Degree
    # 1 is Gamma0 scaled, which is why it starts at ~1.
    assert errors[1] > 0.9 and errors[64] < 1.0e-3, errors
    # at high degree it IS the inverse, to the tolerance the band allows
    P_exact = _px_matrix(_newton(dense, precond_x=_ExactInverse(dense.A)), N, NX)
    P_cheb = _px_matrix(_cheb_newton(dense, jac, degree=96, lower=lower), N, NX)
    assert np.allclose(P_cheb, P_exact, rtol=1.0e-6, atol=1.0e-6 * np.abs(P_exact).max())


def test_the_chebyshev_strain_block_is_a_fixed_linear_operator():
    """Same input, same output, and additive: a non-flexible GMRES needs both."""
    dense = _Dense(seed=62)
    jac = _Jacobi(dense.A)
    nk = _cheb_newton(dense, jac, degree=8, lower=0.05)
    rng = np.random.default_rng(63)
    a, b = rng.normal(size=NX), rng.normal(size=NX)
    e, z = _matrix(N), _matrix(N)

    def px(v):
        e.from_numpy(v.reshape(N, M, M))
        nk.preconditioner._apply_x(z, e)
        return z.to_numpy().reshape(NX)

    first = px(a)
    assert np.array_equal(px(a), first)  # bitwise, not merely close
    assert np.allclose(px(a + 2.0 * b), first + 2.0 * px(b), rtol=1.0e-11, atol=1.0e-12)


def test_the_chebyshev_strain_block_buys_krylov_iterations_over_one_application():
    """Same seeded system as the Neumann-benefit test, P_x the only difference."""
    n = 40
    dense = _spread_A(_Dense(seed=31, n=n), seed=310, cond=1.0e2)
    rng = np.random.default_rng(32)
    dense.D = np.diag(3.0 * dense.nd + rng.normal(size=dense.nd))
    pd_diag = np.diag(dense.D).copy()

    def _rho():
        N_mat = np.diag(1.0 / pd_diag) @ dense.C @ np.linalg.solve(dense.A, dense.B)
        return float(np.max(np.abs(np.linalg.eigvals(N_mat))))

    # The spread A has a much larger inverse than the dominant one, so the
    # coupling is scaled TO the target rather than by a constant carried over
    # from a different operator (rho ~ |B||C|, so the factor is a square root).
    scale = math.sqrt(0.5 / _rho())
    dense.B *= scale
    dense.C *= scale
    rho = _rho()
    assert 0.2 < rho < 1.0, rho
    jac = _Jacobi(dense.A)
    lo, hi = _gamma0_spectrum(dense.A, jac.dinv)
    lower = lo / (1.1 * hi)
    rd_np, rm_np = rng.normal(size=dense.nd), rng.normal(size=dense.nx)
    want = np.linalg.solve(dense.jacobian(), -np.concatenate([rm_np, rd_np]))
    counts, inner = {}, {}
    for tag, degree in (("gamma0", None), ("cheb8", 8), ("cheb16", 16)):
        diag = _scalar(n)
        diag.from_numpy(pd_diag)
        kw = {
            "trust_radius": 1.0e9,
            "diag_d": diag,
            "block_precond_form": "triangular",
        }
        if degree is None:
            nk = _newton(dense, precond_x=jac, **kw)
        else:
            nk = _cheb_newton(dense, jac, degree=degree, lower=lower, **kw)
        rd, rm = _scalar(n), _matrix(n)
        rd.from_numpy(rd_np)
        rm.from_numpy(rm_np.reshape(n, M, M))
        seen = {}

        def evaluate(alpha, dd, dx, _seen=seen):
            _seen.update(dd=dd.to_numpy(), dx=dx.to_numpy().reshape(dense.nx))
            return TrialOutcome(gate=0.1)

        rec = nk.step(rd, rm, evaluate, 1.0)
        assert rec["accepted"], (tag, rec)
        # Every arm must have SOLVED, or the counts below compare a solve
        # with a cap and say nothing about the preconditioner.
        assert rec["krylov_converged"], (tag, rec["krylov_iterations"])
        got = np.concatenate([seen["dx"], seen["dd"]])
        assert np.allclose(got, want, rtol=1.0e-6, atol=1.0e-8), tag
        counts[tag] = rec["krylov_iterations"]
        inner[tag] = nk.work()["block_precond_x_inner_applications"]
    # Measured on this model: gamma0 220 iterations, cheb8 and cheb16 40 --
    # bought with 318 and 654 inner A applications against 0, so the
    # iteration count is the claim and `block_precond_x_inner_applications`
    # is the bill. Which wins is a measurement on the real operator, where
    # one A application is not one dense matvec.
    assert counts["cheb8"] < counts["gamma0"], counts
    assert counts["cheb16"] <= counts["cheb8"], counts
    # and it is not free: the iterations were bought with A applications
    assert inner["gamma0"] == 0
    assert inner["cheb8"] > 0 and inner["cheb16"] > inner["cheb8"], inner


def test_the_chebyshev_strain_block_composes_with_the_neumann_schur_degree():
    """Every place that applies P_x uses it: the Neumann series spends it too."""
    dense = _Dense(seed=64)
    jac = _Jacobi(dense.A)
    diag = _scalar(N)
    diag.from_numpy(np.diag(dense.D).copy())
    degree, p = 6, 2
    nk = _cheb_newton(
        dense,
        jac,
        degree=degree,
        lower=0.05,
        diag_d=diag,
        block_precond_form="triangular",
        schur_degree=p,
    )
    rng = np.random.default_rng(65)
    before = nk.preconditioner._chebyshev.A_applications
    _apply_block_precond(nk, rng.normal(size=NX + ND))
    w = nk.work()
    # one P_x for the x half plus one per Neumann degree, each a whole polynomial
    assert w["block_precond_x_applications"] == 1 + p
    assert nk.preconditioner._chebyshev.A_applications - before == (1 + p) * (degree - 1)
    assert w["block_precond_x_inner_precond_applications"] > 0
    assert jac.calls >= (1 + p) * degree


def test_the_chebyshev_strain_block_is_the_a_inverse_the_neumann_series_needs():
    """``schur_degree > 0`` with ``precond_x=None`` is legal in chebyshev mode, not in gamma0."""
    dense = _Dense(seed=67)
    diag = _scalar(N)
    diag.from_numpy(np.diag(dense.D).copy())
    rng = np.random.default_rng(68)
    r_np = rng.normal(size=NX + ND)
    p = 1

    cheb = _cheb_newton(
        dense,
        None,  # no single-application P_x: the polynomial is built on A itself
        degree=6,
        lower=0.05,
        diag_d=diag,
        schur_degree=p,
    )
    assert cheb.preconditioner.precond_x is None
    assert cheb.preconditioner.has_precond_x
    got = _apply_block_precond(cheb, r_np)
    assert np.all(np.isfinite(got))
    assert cheb.work()["block_precond_x_applications"] == 1 + p

    gamma0 = _newton(dense, diag_d=diag, schur_degree=p)
    assert not gamma0.preconditioner.has_precond_x
    with pytest.raises(ValueError, match="precond_x"):
        _apply_block_precond(gamma0, r_np)


def test_the_chebyshev_strain_block_refuses_what_it_cannot_build():
    dense = _Dense(seed=67)
    jac = _Jacobi(dense.A)
    with pytest.raises(ValueError, match="degree"):
        _newton(dense, precond_x=jac, precond_x_mode="chebyshev", precond_x_degree=0)
    with pytest.raises(ValueError, match="lower_fraction"):
        _newton(dense, precond_x=jac, precond_x_mode="chebyshev", precond_x_lower_fraction=0.0)
    with pytest.raises(ValueError, match="lower_fraction"):
        _newton(dense, precond_x=jac, precond_x_mode="chebyshev", precond_x_lower_fraction=1.0)
    with pytest.raises(ValueError, match="mode"):
        _newton(dense, precond_x=jac, precond_x_mode="neumann")
    # and an interval that was never estimated is refused, not guessed
    nk = _newton(dense, precond_x=jac, precond_x_mode="chebyshev")
    rd, rm = _scalar(N), _matrix(N)
    rng = np.random.default_rng(68)
    rd.from_numpy(rng.normal(size=ND))
    rm.from_numpy(rng.normal(size=(N, M, M)))
    with pytest.raises(ValueError, match="estimate"):
        nk.step(rd, rm, lambda *a: TrialOutcome(gate=0.1), 1.0)


# ---------------------------------------------------------------------------
# The strain block's REFERENCE: a homogeneous one, and the same one conjugated
# by a per-site weight.
#
# A homogeneous reference medium cannot be tuned out of the strain block's
# problem: ``Gamma0`` scales as ``C_ref^-1``, so replacing one homogeneous
# reference by another multiplies ``Gamma0 A`` by a scalar and moves no
# eigenvalue ratio at all. The driver's option is therefore a per-voxel weight
# conjugating the SAME ``Gamma0``, and these are the tests of that composition
# against the block route.

NREF = 16


CHEB_BAND = 0.05


def _per_site_modulus_system(kappa=1.0e-3, cond=1.0e2, stiff=4.0, rho_target=0.5, seed=61, band=4):
    """``A = D A0 D``: one homogeneous operator and a per-site modulus field.

    The algebraic shape of the strain block past the wall. ``A0`` is the
    homogeneous operator a reference-medium preconditioner is exact for and
    ``D = diag(sqrt(c))`` is the modulus field a localising crack writes into
    the tangent, so ``P_x = A0^-1`` stands in for exactly what ``Gamma0`` is on
    the real problem: the inverse of an operator the current one is no longer.
    ``B`` and ``C`` are rescaled to a coupling worth preconditioning, for the
    same reason the Neumann and Chebyshev benefit tests do it -- otherwise the
    counts below would be about the damage block.
    """
    dense = _Dense(seed=seed, n=NREF)
    rng = np.random.default_rng(seed + 1)
    nx, n = dense.nx, dense.n
    Q, _ = np.linalg.qr(rng.normal(size=(nx, nx)))
    A0 = (Q * np.logspace(0.0, np.log10(cond), nx)) @ Q.T
    A0 = 0.5 * (A0 + A0.T)
    c = np.ones(n)
    c[: n // 6] = stiff
    c[n // 2 - band // 2 : n // 2 + (band + 1) // 2] = kappa  # the localised weak band
    d = np.sqrt(np.repeat(c, M * M))
    A = (d[:, None] * A0) * d[None, :]
    dense.A = 0.5 * (A + A.T)
    dense.D = np.diag(3.0 * dense.nd + rng.normal(size=dense.nd))
    pd_diag = np.diag(dense.D).copy()

    def _rho():
        N_mat = np.diag(1.0 / pd_diag) @ dense.C @ np.linalg.solve(dense.A, dense.B)
        return float(np.max(np.abs(np.linalg.eigvals(N_mat))))

    scale = math.sqrt(rho_target / _rho())
    dense.B *= scale
    dense.C *= scale
    assert 0.2 < _rho() < 1.0, _rho()
    # The weight the driver builds is taken from the MEASURED local stiffness
    # -- the site diagonal of the current tangent -- not from a damage
    # variable the preconditioner would have to be told about.
    s = np.diag(dense.A).reshape(n, M * M).mean(axis=1)
    return dense, A0, s, pd_diag


def _scaled_px(dense, base, s, floor):
    """``W Gamma0 W`` with the driver's weight, and the weight itself."""
    from tisolvers.linear.scaled_preconditioner import SymmetricallyScaledPreconditioner

    s_ref = float(s.mean())
    w = np.sqrt(s_ref / np.maximum(s, floor * s_ref))
    weight = _scalar(dense.n)
    weight.from_numpy(np.ascontiguousarray(w))
    return SymmetricallyScaledPreconditioner(base, weight, make_field=dense.make_x), w


def _ref_newton(dense, precond_x, pd_diag, *, maxiter=1500, **kw):
    diag = _scalar(dense.n)
    diag.from_numpy(pd_diag)
    return MonolithicBlockNewton(
        dense.ops(),
        Layout.scalar(ndim=1, dims=(dense.n,)),
        make_x_field=dense.make_x,
        make_d_field=dense.make_d,
        mat_dim=M,
        restart=20,
        krylov_maxiter=maxiter,
        krylov_rtol=1.0e-10,
        trust_radius=1.0e9,
        precond_x=precond_x,
        diag_d=diag,
        block_precond_form="triangular",
        **kw,
    )


def _ref_step(nk, dense):
    """One block Newton step on a fixed right-hand side; the record and the step."""
    rng = np.random.default_rng(99)
    rd_np, rm_np = rng.normal(size=dense.nd), rng.normal(size=dense.nx)
    rd, rm = _scalar(dense.n), _matrix(dense.n)
    rd.from_numpy(rd_np)
    rm.from_numpy(rm_np.reshape(dense.n, M, M))
    seen = {}

    def evaluate(alpha, dd, dx, _seen=seen):
        _seen.update(dd=dd.to_numpy(), dx=dx.to_numpy().reshape(dense.nx))
        return TrialOutcome(gate=0.1)

    rec = nk.step(rd, rm, evaluate, 1.0)
    assert rec["accepted"], rec
    want = np.linalg.solve(dense.jacobian(), -np.concatenate([rm_np, rd_np]))
    return rec, np.concatenate([seen["dx"], seen["dd"]]), want


def test_the_local_weight_on_p_x_buys_krylov_iterations_over_the_homogeneous_reference():
    """The claim the per-site weight exists for, on the operator shape it targets."""
    dense, A0, s, pd_diag = _per_site_modulus_system()
    bare_rec, bare_step, want = _ref_step(_ref_newton(dense, _ExactInverse(A0), pd_diag), dense)
    scaled, _ = _scaled_px(dense, _ExactInverse(A0), s, floor=1.0e-6)
    nk = _ref_newton(dense, scaled, pd_diag)
    fine_rec, fine_step, _ = _ref_step(nk, dense)
    assert bare_rec["krylov_converged"] and fine_rec["krylov_converged"]
    assert fine_rec["krylov_iterations"] < bare_rec["krylov_iterations"] // 4, (
        bare_rec["krylov_iterations"],
        fine_rec["krylov_iterations"],
    )
    for tag, got in (("bare", bare_step), ("scaled", fine_step)):
        assert np.allclose(got, want, rtol=1.0e-5, atol=1.0e-7), tag
    assert nk.preconditioner.describe()["x"] == "SymmetricallyScaledPreconditioner"


def test_the_floor_bounds_the_weight_and_is_paid_for_in_iterations():
    """``w <= 1/sqrt(floor)`` exactly, and a higher floor is a weaker preconditioner."""
    dense, A0, s, pd_diag = _per_site_modulus_system()
    counts = {}
    for floor in (1.0e-6, 1.0e-2, 1.0e-1):
        scaled, w = _scaled_px(dense, _ExactInverse(A0), s, floor=floor)
        assert w.max() <= 1.0 / math.sqrt(floor) * (1.0 + 1.0e-12)
        rec, _, _ = _ref_step(_ref_newton(dense, scaled, pd_diag), dense)
        assert rec["krylov_converged"], (floor, rec["krylov_iterations"])
        counts[floor] = rec["krylov_iterations"]
    floors = sorted(counts)
    assert all(counts[a] < counts[b] for a, b in itertools.pairwise(floors)), counts


def test_the_local_weight_composes_with_the_chebyshev_strain_block():
    """Every ``A^-1`` approximation above it goes through the scaled operator."""
    dense, A0, s, pd_diag = _per_site_modulus_system()
    scaled, _ = _scaled_px(dense, _ExactInverse(A0), s, floor=1.0e-2)
    degree, p = 6, 2
    nk = _ref_newton(
        dense,
        scaled,
        pd_diag,
        precond_x_mode="chebyshev",
        precond_x_degree=degree,
        precond_x_lower_fraction=CHEB_BAND,
        schur_degree=p,
    )
    report = nk.refresh_precond_x()
    assert report["beta"] > report["lambda_max"] > report["alpha"] > 0.0
    before = scaled.apply_calls
    r = np.random.default_rng(65).normal(size=dense.nx + dense.nd)
    x, d = _matrix(dense.n), _scalar(dense.n)
    x.from_numpy(r[: dense.nx].reshape(dense.n, M, M))
    d.from_numpy(r[dense.nx :])
    v, z = nk._make_v(), nk._make_v()
    nk.operator.pack(v, x, d)
    nk.preconditioner.apply(z, v)
    w = nk.work()
    assert w["block_precond_x_applications"] == 1 + p
    # one scaled application per inner application of the polynomial
    assert scaled.apply_calls - before == (1 + p) * degree
    # every inner application of the polynomial went through the wrapper,
    # the window's own power iteration included
    assert w["block_precond_x_inner_precond_applications"] == scaled.apply_calls
    assert nk.preconditioner.describe()["x"] == "SymmetricallyScaledPreconditioner"


def test_a_refreshed_weight_moves_the_window_it_was_estimated_against():
    """A window taken before the weight moved is the defect the refresh order avoids."""
    dense, A0, s, pd_diag = _per_site_modulus_system()
    scaled, _ = _scaled_px(dense, _ExactInverse(A0), s, floor=1.0e-2)
    scaled.weight.from_numpy(np.ones(dense.n))  # start from w == 1 everywhere
    nk = _ref_newton(
        dense,
        scaled,
        pd_diag,
        precond_x_mode="chebyshev",
        precond_x_degree=4,
        precond_x_lower_fraction=CHEB_BAND,
    )
    first = nk.refresh_precond_x()["lambda_max"]
    scaled.weight.from_numpy(np.full(dense.n, 2.0))
    second = nk.refresh_precond_x()["lambda_max"]
    assert second == pytest.approx(4.0 * first, rel=1.0e-6)


# ---------------------------------------------------------------------------
# DEFLATION: a coarse space on the near-null modes the polynomial cannot reach.
#
# The wall these exist for: with the band weak enough, the strain block has a
# cluster of eigenvalues near zero that no ``P_x`` applied once per iteration
# touches, so GMRES pays roughly one iteration per such mode. The dense model
# below reproduces it -- ``A = D A0 D`` with ``D`` a per-site modulus field and
# a WIDE weak band, so the near-null space is exactly the band sites' own
# directions and can be written down.


def _band_sites(n, width):
    """The indices of the weak band ``_per_site_modulus_system`` writes."""
    return list(range(n // 2 - width // 2, n // 2 + (width + 1) // 2))


def _fill_band_columns(coarse, sites):
    """One coarse column per (band site, component): the indicator coarse space.

    On this model that IS the near-null space of ``A`` -- ``A = D A0 D`` is a
    per-site scaling of one homogeneous operator, so the band's own coordinate
    directions carry all of it. On the Galerkin-FFT operator the same idea
    needs the compatibility projection first, which is what
    ``tifft.Sim_managers.wiring.crack_band_coarse_space`` adds.
    """
    column = 0
    for site in sites:
        for component in range(M * M):
            vector = np.zeros((NREF, M, M))
            vector[site, component // M, component % M] = 1.0
            coarse.column(column).from_numpy(np.ascontiguousarray(vector))
            column += 1
    return column


def _deflated_newton(dense, precond_x, pd_diag, coarse, *, form="hybrid", **kw):
    return _ref_newton(
        dense,
        precond_x,
        pd_diag,
        precond_x_deflation=coarse,
        precond_x_deflation_form=form,
        **kw,
    )


def _coarse(dense, max_dim):
    from tisolvers.linear.deflation import CoarseSpace

    return CoarseSpace(apply_A=dense.apply_A, make_field=dense.make_x, max_dim=max_dim)


def test_the_coarse_space_matches_the_dense_z_e_inverse_z_transpose():
    dense, _A0, _s, _pd_diag = _per_site_modulus_system(kappa=1.0e-6)
    sites = _band_sites(NREF, 4)
    coarse = _coarse(dense, len(sites) * M * M)
    count = _fill_band_columns(coarse, sites)
    coarse.assemble(count)
    Z = np.stack([coarse.column(k).to_numpy().reshape(dense.nx) for k in range(count)], axis=1)
    Q = Z @ np.linalg.solve(Z.T @ dense.A @ Z, Z.T)
    rng = np.random.default_rng(77)
    r_np = rng.normal(size=dense.nx)
    r, y = _matrix(NREF), _matrix(NREF)
    r.from_numpy(r_np.reshape(NREF, M, M))
    coarse.apply(y, r)
    want = Q @ r_np
    assert np.allclose(
        y.to_numpy().reshape(dense.nx),
        want,
        rtol=1.0e-7,
        atol=1.0e-9 * max(np.abs(want).max(), 1.0),
    )


@pytest.mark.parametrize("form", ["hybrid", "additive"])
def test_the_deflated_preconditioner_is_the_documented_composition(form):
    """``y + P(r - A y)`` and ``P r + Q r``, against the dense compositions."""
    from tisolvers.linear.deflation import DeflatedPreconditioner

    dense, A0, _s, _pd_diag = _per_site_modulus_system(kappa=1.0e-6)
    sites = _band_sites(NREF, 4)
    coarse = _coarse(dense, len(sites) * M * M)
    count = _fill_band_columns(coarse, sites)
    coarse.assemble(count)
    base = _ExactInverse(A0)
    deflated = DeflatedPreconditioner(
        base.apply,
        apply_A=dense.apply_A,
        coarse=coarse,
        make_field=dense.make_x,
        form=form,
    )
    Z = np.stack([coarse.column(k).to_numpy().reshape(dense.nx) for k in range(count)], axis=1)
    Q = Z @ np.linalg.solve(Z.T @ dense.A @ Z, Z.T)
    P = np.linalg.inv(A0)
    eye = np.eye(dense.nx)
    want_matrix = P + Q if form == "additive" else Q + P @ (eye - dense.A @ Q)
    rng = np.random.default_rng(78)
    r_np = rng.normal(size=dense.nx)
    r, z = _matrix(NREF), _matrix(NREF)
    r.from_numpy(r_np.reshape(NREF, M, M))
    deflated.apply(z, r)
    want = want_matrix @ r_np
    assert np.allclose(
        z.to_numpy().reshape(dense.nx),
        want,
        rtol=1.0e-7,
        atol=1.0e-9 * max(np.abs(want).max(), 1.0),
    )
    work = deflated.work()
    assert work["deflation_applications"] == 1
    assert work["deflation_A_applications"] == (1 if form == "hybrid" else 0)


def test_the_deflated_preconditioner_is_a_fixed_linear_operator():
    """Same input, same output, bitwise; and additive in the input."""
    from tisolvers.linear.deflation import DeflatedPreconditioner

    dense, A0, _s, _pd_diag = _per_site_modulus_system(kappa=1.0e-6)
    coarse = _coarse(dense, 4 * M * M)
    count = _fill_band_columns(coarse, _band_sites(NREF, 4))
    coarse.assemble(count)
    base = _ExactInverse(A0)
    deflated = DeflatedPreconditioner(
        base.apply, apply_A=dense.apply_A, coarse=coarse, make_field=dense.make_x
    )
    rng = np.random.default_rng(79)
    a, b = rng.normal(size=dense.nx), rng.normal(size=dense.nx)
    e, z = _matrix(NREF), _matrix(NREF)

    def px(v):
        e.from_numpy(v.reshape(NREF, M, M))
        deflated.apply(z, e)
        return z.to_numpy().reshape(dense.nx)

    first = px(a)
    assert np.array_equal(px(a), first)
    assert np.allclose(px(a + 2.0 * b), first + 2.0 * px(b), rtol=1.0e-9, atol=1.0e-12)


def test_deflating_the_percolating_band_buys_the_krylov_iterations():
    """The wall, and the coarse space that removes it, on one model."""
    dense, A0, _s, pd_diag = _per_site_modulus_system(kappa=1.0e-9, band=8)
    base = _ExactInverse(A0)
    bare = _ref_newton(
        dense,
        base,
        pd_diag,
        precond_x_mode="chebyshev",
        precond_x_degree=8,
        precond_x_lower_fraction=CHEB_BAND,
    )
    bare.refresh_precond_x()
    bare_rec, _, want = _ref_step(bare, dense)
    assert not bare_rec["krylov_converged"], bare_rec["krylov_iterations"]
    assert bare_rec["krylov_iterations"] >= 1500
    sites = _band_sites(NREF, 8)
    coarse = _coarse(dense, len(sites) * M * M)
    count = _fill_band_columns(coarse, sites)
    coarse.assemble(count)
    deflated = _deflated_newton(
        dense,
        base,
        pd_diag,
        coarse,
        precond_x_mode="chebyshev",
        precond_x_degree=8,
        precond_x_lower_fraction=CHEB_BAND,
    )
    deflated.refresh_precond_x()
    rec, step, _ = _ref_step(deflated, dense)
    assert rec["krylov_converged"], rec["krylov_iterations"]
    assert rec["krylov_iterations"] <= bare_rec["krylov_iterations"] // 10, (
        bare_rec["krylov_iterations"],
        rec["krylov_iterations"],
    )
    assert np.allclose(step, want, rtol=1.0e-4, atol=1.0e-5)
    work = deflated.work()
    assert work["block_precond_x_deflation_applications"] > 0
    # the coarse energy cost `count` A applications, once, at assembly
    assert work["block_precond_x_coarse_A_applications"] == count


def test_the_coarse_space_composes_with_the_triangular_form_and_the_neumann_degree():
    """Every place that applies ``P_x`` goes through the coarse correction."""
    dense, A0, _s, pd_diag = _per_site_modulus_system(kappa=1.0e-6)
    coarse = _coarse(dense, 4 * M * M)
    count = _fill_band_columns(coarse, _band_sites(NREF, 4))
    coarse.assemble(count)
    degree, p = 6, 2
    nk = _deflated_newton(
        dense,
        _ExactInverse(A0),
        pd_diag,
        coarse,
        precond_x_mode="chebyshev",
        precond_x_degree=degree,
        precond_x_lower_fraction=CHEB_BAND,
        schur_degree=p,
    )
    nk.refresh_precond_x()
    before = coarse.apply_calls
    rng = np.random.default_rng(80)
    r = rng.normal(size=dense.nx + dense.nd)
    x, d = _matrix(dense.n), _scalar(dense.n)
    x.from_numpy(r[: dense.nx].reshape(dense.n, M, M))
    d.from_numpy(r[dense.nx :])
    v, z = nk._make_v(), nk._make_v()
    nk.operator.pack(v, x, d)
    nk.preconditioner.apply(z, v)
    assert coarse.apply_calls - before == 1 + p
    work = nk.work()
    assert work["block_precond_x_deflation_applications"] == 1 + p
    assert work["block_precond_x_deflation_A_applications"] == 1 + p
    assert nk.preconditioner.describe()["x_deflation"]["form"] == "hybrid"
    assert nk.preconditioner.describe()["x_deflation"]["coarse_dimension"] == count


def test_the_deflation_refuses_what_it_cannot_build():
    from tisolvers.linear.deflation import (
        CoarseSpace,
        DeflatedPreconditioner,
        RitzCoarseSpaceBuilder,
    )

    dense, _A0, _s, _pd_diag = _per_site_modulus_system(kappa=1.0e-6)
    with pytest.raises(ValueError, match="coarse dimension"):
        CoarseSpace(apply_A=dense.apply_A, make_field=dense.make_x, max_dim=0)
    with pytest.raises(ValueError, match="apply_A"):
        CoarseSpace(apply_A=None, make_field=dense.make_x, max_dim=4)
    coarse = _coarse(dense, 12)
    with pytest.raises(IndexError):
        coarse.column(12)
    with pytest.raises(ValueError, match="at most"):
        coarse.assemble(13)
    # a column a builder never wrote has no energy and cannot be inverted:
    # refused, rather than scaled by a reciprocal of zero
    assert _fill_band_columns(coarse, _band_sites(NREF, 2)) == 8
    with pytest.raises(ValueError, match="non-positive energy"):
        coarse.assemble(12)
    with pytest.raises(ValueError, match="form"):
        DeflatedPreconditioner(
            lambda z, r: None,
            apply_A=dense.apply_A,
            coarse=coarse,
            make_field=dense.make_x,
            form="multiplicative",
        )
    with pytest.raises(ValueError, match="base_apply"):
        DeflatedPreconditioner(None, apply_A=dense.apply_A, coarse=coarse, make_field=dense.make_x)
    with pytest.raises(ValueError, match="steps"):
        RitzCoarseSpaceBuilder(apply_operator=lambda out, v: None, make_field=dense.make_x, steps=1)
    builder = RitzCoarseSpaceBuilder(
        apply_operator=lambda out, v: None, make_field=dense.make_x, steps=4
    )
    with pytest.raises(ValueError, match="Arnoldi"):
        builder.build(_coarse(dense, 8), 8)


MM = M * M


def _scalar_from(values):
    f = _scalar(len(values))
    f.from_numpy(np.asarray(values, dtype=np.float64))
    return f


class _DenseInverse(PreconditionerBase):
    """``z = P r`` for a dense matrix ``P``, on whatever field shape it is handed."""

    def __init__(self, P):
        self.P = np.asarray(P)
        self.calls = 0

    def apply(self, z, r):
        self.calls += 1
        r_np = r.to_numpy()
        z.from_numpy((self.P @ r_np.reshape(-1)).reshape(r_np.shape))


class _Multi:
    """Dense ``A, B, C, D`` for ``d`` plus ``(B_k, C_k, D_k, m_k)`` per extra field."""

    def __init__(self, n=5, n_extra=2, seed=3, mask=None, extra_masks=None):
        rng = np.random.default_rng(seed)
        self.n, self.nx, self.nd = n, n * MM, n
        nx, nd = self.nx, self.nd
        self.A = rng.normal(size=(nx, nx)) + 4.0 * nx * np.eye(nx)
        self.B = 3.0 * rng.normal(size=(nx, nd))
        self.C = 3.0 * rng.normal(size=(nd, nx))
        self.D = rng.normal(size=(nd, nd)) + 3.0 * nd * np.eye(nd)
        self.mask = np.ones(n) if mask is None else np.asarray(mask, dtype=float)
        self.has_mask = mask is not None
        self.extra = []
        for k in range(n_extra):
            m_k = np.ones(n) if extra_masks is None else np.asarray(extra_masks[k], dtype=float)
            self.extra.append(
                {
                    "B": 2.0 * rng.normal(size=(nx, nd)),
                    "C": 2.0 * rng.normal(size=(nd, nx)),
                    "D": rng.normal(size=(nd, nd)) + 3.0 * nd * np.eye(nd),
                    "m": m_k,
                }
            )
        self.calls = {"A": 0, "B": 0, "C": 0, "D": 0, "solve_A": 0}
        self.extra_calls = [{"B": 0, "C": 0, "D": 0} for _ in range(n_extra)]

    def make_x(self):
        return _matrix(self.n)

    def make_d(self):
        return _scalar(self.n)

    # -- the first damage field, through ReducedSchurOps ------------------------

    def _x(self, v):
        return v.to_numpy().reshape(self.nx)

    def apply_A(self, out, v):
        self.calls["A"] += 1
        out.from_numpy((self.A @ self._x(v)).reshape(self.n, M, M))

    def solve_A(self, rhs, out, tol):
        self.calls["solve_A"] += 1
        out.from_numpy(np.linalg.solve(self.A, self._x(rhs)).reshape(self.n, M, M))
        return {"certified": True}

    def apply_B(self, out, v):
        self.calls["B"] += 1
        out.from_numpy((self.B @ v.to_numpy()).reshape(self.n, M, M))

    def apply_C(self, out, v):
        self.calls["C"] += 1
        out.from_numpy(self.C @ self._x(v))

    def apply_D(self, out, v):
        self.calls["D"] += 1
        out.from_numpy(self.D @ v.to_numpy())

    def ops(self):
        return ReducedSchurOps(
            apply_A=self.apply_A,
            solve_A=self.solve_A,
            apply_B=self.apply_B,
            apply_C=self.apply_C,
            apply_D=self.apply_D,
            free_mask=_scalar_from(self.mask) if self.has_mask else None,
        )

    # -- the extra fields --------------------------------------------------------

    def blocks(self, preconds=None):
        out = []
        for k, e in enumerate(self.extra):
            calls = self.extra_calls[k]

            def apply_B(o, v, e=e, calls=calls):
                calls["B"] += 1
                o.from_numpy((e["B"] @ v.to_numpy()).reshape(self.n, M, M))

            def apply_C(o, v, e=e, calls=calls):
                calls["C"] += 1
                o.from_numpy(e["C"] @ self._x(v))

            def apply_D(o, v, e=e, calls=calls):
                calls["D"] += 1
                o.from_numpy(e["D"] @ v.to_numpy())

            out.append(
                DamageBlock(
                    f"e{k}",
                    apply_B=apply_B,
                    apply_C=apply_C,
                    apply_D=apply_D,
                    free_mask=_scalar_from(e["m"]),
                    precond=None if preconds is None else preconds[k],
                )
            )
        return out

    # -- the dense reference -----------------------------------------------------

    @property
    def sizes(self):
        return [self.nx, self.nd] + [self.nd] * len(self.extra)

    def jacobian(self):
        """Every field's active rows are identity rows and its active columns are dropped."""
        nd = self.nd
        masks = [self.mask] + [e["m"] for e in self.extra]
        Bs = [self.B] + [e["B"] for e in self.extra]
        Cs = [self.C] + [e["C"] for e in self.extra]
        Ds = [self.D] + [e["D"] for e in self.extra]
        nf = len(masks)
        rows = [[self.A] + [Bs[k] @ np.diag(masks[k]) for k in range(nf)]]
        for k in range(nf):
            Pm = np.diag(masks[k])
            row = [Pm @ Cs[k]]
            for j in range(nf):
                if j == k:
                    row.append(Pm @ Ds[k] @ Pm + np.diag(1.0 - masks[k]))
                else:
                    row.append(np.zeros((nd, nd)))
            rows.append(row)
        return np.block(rows)

    def split(self, v):
        return np.split(v, np.cumsum(self.sizes)[:-1])


def _multi_newton(dense, *, extra=True, preconds=None, **kw):
    kw.setdefault("restart", 40)
    kw.setdefault("krylov_maxiter", 400)
    kw.setdefault("krylov_rtol", 1.0e-12)
    if extra:
        kw["extra_blocks"] = dense.blocks(preconds)
    return MonolithicBlockNewton(
        dense.ops(),
        Layout.scalar(ndim=1, dims=(dense.n,)),
        make_x_field=dense.make_x,
        make_d_field=dense.make_d,
        mat_dim=M,
        **kw,
    )


def _pack(nk, dense, v_np):
    parts = dense.split(v_np)
    x, d = dense.make_x(), dense.make_d()
    x.from_numpy(parts[0].reshape(dense.n, M, M))
    d.from_numpy(parts[1])
    extra = []
    for p in parts[2:]:
        e = dense.make_d()
        e.from_numpy(p)
        extra.append(e)
    v = nk._make_v()
    nk.operator.pack(v, x, d, extra)
    return v


def _unpack(nk, dense, v):
    x, d = dense.make_x(), dense.make_d()
    extra = [dense.make_d() for _ in dense.extra]
    nk.operator.unpack(v, x, d, extra)
    return np.concatenate(
        [x.to_numpy().reshape(dense.nx), d.to_numpy()] + [e.to_numpy() for e in extra]
    )


def _residuals(dense, rng):
    rm_np = rng.normal(size=dense.nx)
    rd_np = rng.normal(size=dense.nd)
    re_np = [rng.normal(size=dense.nd) for _ in dense.extra]
    rm, rd = dense.make_x(), dense.make_d()
    rm.from_numpy(rm_np.reshape(dense.n, M, M))
    rd.from_numpy(rd_np)
    re = []
    for r in re_np:
        f = dense.make_d()
        f.from_numpy(r)
        re.append(f)
    return (rm_np, rd_np, re_np), (rm, rd, re)


def _masked_rhs(dense, rm_np, rd_np, re_np):
    return -np.concatenate(
        [rm_np, rd_np * dense.mask] + [r * e["m"] for r, e in zip(re_np, dense.extra, strict=True)]
    )


MASKS = {
    "none": (None, None),
    "masked": (
        np.array([1, 0, 1, 1, 0]),
        [np.array([0, 1, 1, 0, 1]), np.array([1, 1, 0, 1, 0])],
    ),
}


# ---------------------------------------------------------------------------
# The operator.


@pytest.mark.parametrize("case", sorted(MASKS))
def test_the_multifield_action_is_the_dense_block_matvec(case):
    mask, extra_masks = MASKS[case]
    dense = _Multi(seed=1, mask=mask, extra_masks=extra_masks)
    nk = _multi_newton(dense)
    assert nk.vec_dim == MM + 1 + 2 == nk.operator.vec_dim
    rng = np.random.default_rng(2)
    J = dense.jacobian()
    for _ in range(3):
        v = rng.normal(size=J.shape[0])
        out = nk._make_v()
        nk.operator.apply(out, _pack(nk, dense, v))
        got = _unpack(nk, dense, out)
        assert np.allclose(got, J @ v, rtol=1.0e-12, atol=1.0e-12)
    # every held row of every field returns its own input
    parts, v_parts = dense.split(got), dense.split(v)
    for k, m in enumerate([dense.mask] + [e["m"] for e in dense.extra]):
        assert np.array_equal(parts[1 + k][m == 0], v_parts[1 + k][m == 0])
    # one application of every block per operator application
    assert all(c == {"B": 3, "C": 3, "D": 3} for c in dense.extra_calls), dense.extra_calls


def test_pack_and_unpack_round_trip_every_slot_and_the_three_arg_form_still_works():
    dense = _Multi(seed=4)
    nk = _multi_newton(dense)
    rng = np.random.default_rng(5)
    v = rng.normal(size=sum(dense.sizes))
    assert np.array_equal(_unpack(nk, dense, _pack(nk, dense, v)), v)
    plain = _multi_newton(dense, extra=False)
    x, d = dense.make_x(), dense.make_d()
    x.from_numpy(v[: dense.nx].reshape(dense.n, M, M))
    d.from_numpy(v[dense.nx : dense.nx + dense.nd])
    pv = plain._make_v()
    plain.operator.pack(pv, x, d)
    x2, d2 = dense.make_x(), dense.make_d()
    plain.operator.unpack(pv, x2, d2)
    assert np.array_equal(x2.to_numpy(), x.to_numpy())
    assert np.array_equal(d2.to_numpy(), d.to_numpy())
    # an extra-slot count that does not match is refused, not silently truncated
    with pytest.raises(ValueError, match="extra damage fields"):
        nk.operator.pack(nk._make_v(), x, d, [])


def test_without_extra_blocks_the_operator_and_the_step_are_bitwise_the_two_field_ones():
    mask = np.array([1, 0, 1, 1, 0])
    dense = _Multi(seed=6, n_extra=0, mask=mask)
    ops = dense.ops()
    kw = {"make_x_field": dense.make_x, "make_d_field": dense.make_d, "mat_dim": M}
    a = MonolithicBlockOperator(ops, **kw)
    b = MonolithicBlockOperator(ops, extra_blocks=(), **kw)
    assert a.vec_dim == b.vec_dim == MM + 1
    nk = _multi_newton(dense, extra=False)
    rng = np.random.default_rng(7)
    v_np = rng.normal(size=(dense.n, MM + 1))
    v = nk._make_v()
    v.from_numpy(v_np)
    oa, ob = nk._make_v(), nk._make_v()
    a.apply(oa, v)
    b.apply(ob, v)
    assert np.array_equal(oa.to_numpy(), ob.to_numpy())
    # and the whole Newton step, built with and without the kwarg
    _, (rm, rd, _) = _residuals(dense, np.random.default_rng(8))
    got = []
    for nk_ in (
        _multi_newton(dense, extra=False),
        _multi_newton(dense, extra_blocks=(), extra=False),
    ):
        seen = {}
        rec = nk_.step(
            rd,
            rm,
            lambda a_, dd, dx, _s=seen: (
                _s.update(dd=dd.to_numpy(), dx=dx.to_numpy()) or TrialOutcome(gate=0.1)
            ),
            1.0,
        )
        assert rec["accepted"] and "step_inf_by_field" not in rec
        assert "block_precond_extra" not in nk_.work()
        assert "extra_blocks" not in nk_.preconditioner.describe()
        got.append((seen["dd"], seen["dx"], rec["linear_certificate"]))
    assert np.array_equal(got[0][0], got[1][0]) and np.array_equal(got[0][1], got[1][1])
    assert got[0][2] == got[1][2]
    assert not any(k.startswith("eta_e") for k in got[0][2])


# ---------------------------------------------------------------------------
# The preconditioner.


def _spd(rng, n, shift):
    G = rng.normal(size=(n, n))
    return G @ G.T + shift * np.eye(n)


@pytest.mark.parametrize("form", ["diagonal", "triangular"])
@pytest.mark.parametrize("case", sorted(MASKS))
@pytest.mark.parametrize("with_precond", [True, False])
def test_the_multifield_preconditioner_is_its_dense_formula(form, case, with_precond):
    mask, extra_masks = MASKS[case]
    dense = _Multi(seed=21, mask=mask, extra_masks=extra_masks)
    rng = np.random.default_rng(22)
    Px = np.linalg.inv(dense.A)
    Pd = np.linalg.inv(_spd(rng, dense.nd, 2.0))
    Pk = [np.linalg.inv(_spd(rng, dense.nd, 2.0)) for _ in dense.extra]
    preconds = [_DenseInverse(P) for P in Pk] if with_precond else None
    nk = _multi_newton(
        dense,
        preconds=preconds,
        precond_x=_DenseInverse(Px),
        precond_d=_DenseInverse(Pd),
        block_precond_form=form,
    )
    r = rng.normal(size=sum(dense.sizes))
    z_v = nk._make_v()
    nk.preconditioner.apply(z_v, _pack(nk, dense, r))
    got = _unpack(nk, dense, z_v)

    parts = dense.split(r)
    z_x = Px @ parts[0]
    fields = [(dense.C, dense.mask, Pd)] + [
        (e["C"], e["m"], Pk[k] if with_precond else np.eye(dense.nd))
        for k, e in enumerate(dense.extra)
    ]
    want = [z_x]
    for (C, m, P), r_k in zip(fields, parts[1:], strict=True):
        y = m * r_k
        if form == "triangular":
            y = y - m * (C @ z_x)
        want.append(m * (P @ y) + (1.0 - m) * r_k)
    assert np.allclose(got, np.concatenate(want), rtol=1.0e-12, atol=1.0e-12)

    w = nk.work()
    per = w["block_precond_extra"]
    assert set(per) == {"e0", "e1"}
    for name in per:
        assert per[name] == {
            "precond_applications": 1 if with_precond else 0,
            "C_applications": 1 if form == "triangular" else 0,
        }
    d = nk.preconditioner.describe()
    assert d["extra_blocks"] == [
        {"name": "e0", "precond": "_DenseInverse" if with_precond else None},
        {"name": "e1", "precond": "_DenseInverse" if with_precond else None},
    ]


def _decoupled(masked):
    """Pointwise ``A`` and fields coupled to disjoint site sets.

    ``A`` is block-diagonal per site, ``d`` couples only to sites {0, 1},
    ``e0`` to {2, 3} and ``e1`` to {4, 5}. Then ``C_i A^-1 B_j = 0`` for
    ``i != j`` and the Schur complement of the mechanics is block-diagonal
    over the fields, so a per-field exact Schur inverse IS the exact Schur
    inverse and the triangular form is exact.
    """
    n = 6
    extra_masks = None
    mask = None
    if masked:
        mask = np.array([1, 0, 1, 1, 0, 1])
        extra_masks = [np.array([1, 1, 0, 1, 1, 0]), np.array([0, 1, 1, 1, 1, 1])]
    dense = _Multi(n=n, seed=31, mask=mask, extra_masks=extra_masks)
    rng = np.random.default_rng(32)
    A = np.zeros((dense.nx, dense.nx))
    for s in range(n):
        A[s * MM : (s + 1) * MM, s * MM : (s + 1) * MM] = _spd(rng, MM, 3.0)
    dense.A = A
    sites = [(0, 1), (2, 3), (4, 5)]
    xs = [np.zeros(dense.nx, dtype=bool) for _ in sites]
    for k, ss in enumerate(sites):
        for s in ss:
            xs[k][s * MM : (s + 1) * MM] = True
    dense.B = dense.B * xs[0][:, None]
    dense.C = dense.C * xs[0][None, :]
    for k, e in enumerate(dense.extra):
        e["B"] = e["B"] * xs[k + 1][:, None]
        e["C"] = e["C"] * xs[k + 1][None, :]
    return dense


@pytest.mark.parametrize("masked", [False, True])
def test_the_triangular_form_with_extra_fields_converges_in_two_iterations(masked):
    """``P = [[A, 0], [C, S]]`` left-preconditions J to ``[[I, A^-1 B], [0, I]]``."""
    dense = _decoupled(masked)
    J = dense.jacobian()
    nx, nd = dense.nx, dense.nd
    Ainv = np.linalg.inv(dense.A)
    schur = []
    for k in range(1 + len(dense.extra)):
        lo = nx + k * nd
        Jkx, Jxk, Jkk = J[lo : lo + nd, :nx], J[:nx, lo : lo + nd], J[lo : lo + nd, lo : lo + nd]
        schur.append(_DenseInverse(np.linalg.inv(Jkk - Jkx @ Ainv @ Jxk)))
    # the full Schur complement is block-diagonal over the fields: the claim the model is built on
    S_full = J[nx:, nx:] - J[nx:, :nx] @ Ainv @ J[:nx, nx:]
    for i in range(3):
        for j in range(3):
            if i != j:
                assert np.allclose(S_full[i * nd : (i + 1) * nd, j * nd : (j + 1) * nd], 0.0)
    nk = _multi_newton(
        dense,
        preconds=schur[1:],
        trust_radius=1.0e9,
        precond_x=_DenseInverse(Ainv),
        precond_d=schur[0],
        block_precond_form="triangular",
    )
    rng = np.random.default_rng(33)
    (rm_np, rd_np, re_np), (rm, rd, re) = _residuals(dense, rng)
    seen = {}

    def evaluate(alpha, dd, dx, de):
        seen.update(dd=dd.to_numpy(), dx=dx.to_numpy().reshape(nx), de=[e.to_numpy() for e in de])
        return TrialOutcome(gate=0.1)

    rec = nk.step(rd, rm, evaluate, 1.0, residual_extra=re)
    assert rec["accepted"], rec
    assert rec["krylov_iterations"] <= 2, rec["krylov_iterations"]
    want = dense.split(np.linalg.solve(J, _masked_rhs(dense, rm_np, rd_np, re_np)))
    assert np.allclose(seen["dx"], want[0], rtol=1.0e-8, atol=1.0e-10)
    assert np.allclose(seen["dd"], want[1], rtol=1.0e-8, atol=1.0e-10)
    for got, w in zip(seen["de"], want[2:], strict=True):
        assert np.allclose(got, w, rtol=1.0e-8, atol=1.0e-10)


# ---------------------------------------------------------------------------
# Refusals.


def test_a_schur_degree_with_extra_blocks_is_refused():
    dense = _Multi(seed=41)
    diag = _scalar_from(np.diag(dense.D).copy())
    with pytest.raises(ValueError, match="multi-field Neumann series"):
        _multi_newton(dense, diag_d=diag, precond_x=_DenseInverse(np.eye(dense.nx)), schur_degree=1)
    # degree 0 is the legal configuration
    _multi_newton(dense, diag_d=diag, schur_degree=0)


def test_residual_extra_is_required_iff_there_are_extra_blocks():
    dense = _Multi(seed=42)
    nk = _multi_newton(dense)
    _, (rm, rd, re) = _residuals(dense, np.random.default_rng(43))
    ok = lambda *a: TrialOutcome(gate=0.1)  # noqa: E731
    with pytest.raises(ValueError, match="residual_extra"):
        nk.step(rd, rm, ok, 1.0)
    with pytest.raises(ValueError, match="residual_extra"):
        nk.step(rd, rm, ok, 1.0, residual_extra=re[:1])
    plain = _multi_newton(dense, extra=False)
    with pytest.raises(ValueError, match="residual_extra"):
        plain.step(rd, rm, ok, 1.0, residual_extra=re)


def test_a_damage_block_refuses_what_it_cannot_describe():
    dense = _Multi(seed=44, n_extra=1)
    blk = dense.blocks()[0]
    fns = {"apply_B": blk.apply_B, "apply_C": blk.apply_C, "apply_D": blk.apply_D}
    for bad in ("d", "m", ""):
        with pytest.raises(ValueError, match="name"):
            DamageBlock(bad, free_mask=blk.free_mask, **fns)
    with pytest.raises(ValueError, match="free_mask"):
        DamageBlock("e", free_mask=None, **fns)
    with pytest.raises(ValueError, match="apply_C"):
        DamageBlock("e", free_mask=blk.free_mask, **{**fns, "apply_C": None})
    with pytest.raises(ValueError, match="unique"):
        _multi_newton(dense, extra=False, extra_blocks=[blk, blk])


# ---------------------------------------------------------------------------
# The Newton step.


def test_the_step_is_the_dense_newton_step_with_a_four_arg_trial_and_per_field_records():
    mask, extra_masks = MASKS["masked"]
    dense = _Multi(seed=51, mask=mask, extra_masks=extra_masks)
    nk = _multi_newton(dense, trust_radius=1.0e9)
    rng = np.random.default_rng(52)
    (rm_np, rd_np, re_np), (rm, rd, re) = _residuals(dense, rng)
    want = dense.split(np.linalg.solve(dense.jacobian(), _masked_rhs(dense, rm_np, rd_np, re_np)))
    seen = {}

    def evaluate(alpha, dd, dx, de):
        assert isinstance(de, tuple) and de is nk.delta_extra
        seen.update(
            alpha=alpha,
            dd=dd.to_numpy(),
            dx=dx.to_numpy().reshape(dense.nx),
            de=[e.to_numpy() for e in de],
        )
        return TrialOutcome(gate=0.1)

    rec = nk.step(rd, rm, evaluate, 1.0, residual_extra=re)
    assert rec["accepted"], rec
    assert seen["alpha"] == 1.0
    assert np.allclose(seen["dx"], want[0], rtol=1.0e-8, atol=1.0e-10)
    assert np.allclose(seen["dd"], want[1], rtol=1.0e-8, atol=1.0e-10)
    for k, (got, w) in enumerate(zip(seen["de"], want[2:], strict=True)):
        assert np.allclose(got, w, rtol=1.0e-8, atol=1.0e-10)
        assert np.all(got[dense.extra[k]["m"] == 0] == 0.0)  # held entries do not move
    by_field = rec["step_inf_by_field"]
    assert set(by_field) == {"d", "e0", "e1"}
    assert by_field["d"] == pytest.approx(np.abs(want[1]).max(), rel=1.0e-8)
    for k in range(2):
        assert by_field[f"e{k}"] == pytest.approx(np.abs(want[2 + k]).max(), rel=1.0e-8)
    assert rec["step_inf"] == max(by_field.values())
    cert = rec["linear_certificate"]
    for key in ("eta_m", "eta_d", "eta_e0", "eta_e1"):
        assert cert[key] < 1.0e-9, (key, cert)
    for k in range(2):
        m = dense.extra[k]["m"]
        assert cert[f"R_e{k}"] == pytest.approx(np.linalg.norm(m * re_np[k]), rel=1.0e-12)
        assert cert[f"r_e{k}_lin"] >= 0.0
    # the certificate application is not counted as a Krylov iteration
    assert nk.work()["block_apply_count"] == dense.calls["A"] - 1


def test_the_trust_radius_is_shared_and_set_by_the_largest_field():
    dense = _Multi(seed=61)
    # scale one extra field's residual so its correction dominates every other one
    rng = np.random.default_rng(62)
    (_, _, re_np), (rm, rd, re) = _residuals(dense, rng)
    re[1].from_numpy(1.0e3 * re_np[1])
    radius = 1.0e-3
    nk = _multi_newton(dense, trust_radius=radius)
    alphas = []
    rec = nk.step(
        rd,
        rm,
        lambda a, dd, dx, de: alphas.append(a) or TrialOutcome(gate=0.1),
        1.0,
        residual_extra=re,
    )
    assert rec["accepted"], rec
    by_field = rec["step_inf_by_field"]
    assert by_field["e1"] == max(by_field.values()) > by_field["d"]
    assert rec["step_inf"] == by_field["e1"]
    assert rec["alpha_trust"] == pytest.approx(radius / by_field["e1"], rel=1.0e-15)
    assert alphas == [rec["alpha_trust"]]


def test_an_empty_reference_residual_reports_eta_none():
    dense = _Multi(seed=71)
    nk = _multi_newton(dense, trust_radius=1.0e9)
    _, (rm, rd, re) = _residuals(dense, np.random.default_rng(72))
    re[0].fill(0.0)
    rec = nk.step(rd, rm, lambda *a: TrialOutcome(gate=0.1), 1.0, residual_extra=re)
    assert rec["accepted"], rec
    cert = rec["linear_certificate"]
    assert cert["R_e0"] == 0.0 and cert["eta_e0"] is None
    assert cert["eta_e1"] is not None
