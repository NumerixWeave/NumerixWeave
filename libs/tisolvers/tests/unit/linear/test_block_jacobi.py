"""Block-Jacobi preconditioners: the closed-form ``BlockJacobiPreconditioner`` (block-size
detection, inverse, regularisation, dtype-aware floor) and the on-device nodal Cholesky
``BlockJacobiCholesky`` (positive pivots, lifted BCs, symmetry, fewer PCG iterations than
scalar Jacobi).
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import (
    BlockJacobiCholesky,
    CGPCGSolver,
    DiagonalPreconditioner,
    LayoutSpec,
)
from tisolvers.linear.block_jacobi import (
    _DET_FLOOR_BY_DTYPE,
    BlockJacobiPreconditioner,
    _resolve_det_floor,
)
from tisolvers.utils.layout import Layout

# ---------------------------------------------------------------------------
# Local fixtures
# ---------------------------------------------------------------------------
#
# We use scope="function" so each test gets a fresh layout AFTER the
# autouse `_taichi_clean` fixture in conftest.py has reset the runtime.
# (Module-scope fixtures from test_linear_solvers.py are safe because
# Layout is a plain dataclass and carries no taichi field state — but we
# build small per-test layouts here for clarity.)


@pytest.fixture
def small_layout_scalar2d():
    return Layout(ndim=2, dims=(8, 6), kind="scalar")


@pytest.fixture
def small_layout_vec2d():
    # 3-D mechanics use case: vec_dim=3 so auto-detection lands on B=3.
    return Layout(ndim=2, dims=(8, 6), kind="vector", vec_dim=3)


# ---------------------------------------------------------------------------
# Constructor and auto block-size
# ---------------------------------------------------------------------------


def test_constructor_auto_detects_b3_from_vec_dim_3(small_layout_vec2d):
    pre = BlockJacobiPreconditioner(small_layout_vec2d, block_size=None)
    assert pre.B == 3
    # Per-node buffer is a 3x3 Matrix.field
    assert pre.M.n == 3 and pre.M.m == 3


def test_constructor_explicit_block_size_overrides_auto(small_layout_vec2d):
    assert small_layout_vec2d.vec_dim == 3
    pre = BlockJacobiPreconditioner(small_layout_vec2d, block_size=1)
    assert pre.B == 1


def test_constructor_rejects_unsupported_block_size(small_layout_vec2d):
    with pytest.raises(ValueError):
        BlockJacobiPreconditioner(small_layout_vec2d, block_size=2)
    # 6, 0, and -1 should also fail
    with pytest.raises(ValueError):
        BlockJacobiPreconditioner(small_layout_vec2d, block_size=6)
    with pytest.raises(ValueError):
        BlockJacobiPreconditioner(small_layout_vec2d, block_size=0)


# ---------------------------------------------------------------------------
# Assemble pipeline
# ---------------------------------------------------------------------------


def test_assemble_noop_produces_finite_inverse(small_layout_vec2d):
    pre = BlockJacobiPreconditioner(small_layout_vec2d, block_size=None)
    assert pre.B == 3

    def noop_assembler(M_buffer):
        # intentionally writes nothing; M_buffer remains zero
        pass

    pre.set_assembler(noop_assembler)
    pre.assemble()

    M_np = pre.M.to_numpy()
    # to_numpy() on a Matrix.field(3,3) over a 2D grid yields shape
    # (dims[0], dims[1], 3, 3) — finite check is shape-agnostic.
    assert np.all(np.isfinite(M_np)), (
        "BlockJacobi M[a] contains non-finite entries after no-op assemble; "
        "regularization path failed."
    )
    # With D[a] = 0, tr(D[a]) = 0, so eps_a = max(eps_rel * 0 / 3, eps_abs)
    # = eps_abs = 1e-30, and inv(eps_abs * I_3) = (1/eps_abs) * I_3
    # = 1e30 * I_3.  Each diagonal entry must match this within rtol=1e-6.
    expected_diag = 1.0 / 1e-30  # = 1e30
    rtol_diag = 1e-6
    for k in range(3):
        np.testing.assert_allclose(
            M_np[..., k, k],
            expected_diag,
            rtol=rtol_diag,
            err_msg=f"M[..., {k}, {k}] not within rtol={rtol_diag} of 1/eps_abs",
        )


# ---------------------------------------------------------------------------
# Apply correctness
# ---------------------------------------------------------------------------


def test_apply_b1_matches_diagonal_preconditioner(small_layout_scalar2d):
    layout = small_layout_scalar2d

    # Reference: a positive scalar diagonal (Laplacian 5-point stencil leaves
    # 4.0 on the diagonal of a 2D Laplacian with unit spacing).
    diag = ti.field(dtype=ti.f64)
    r = ti.field(dtype=ti.f64)
    z_diag = ti.field(dtype=ti.f64)
    z_bj = ti.field(dtype=ti.f64)
    ti.root.dense(layout.axes(), layout.dims).place(diag, r, z_diag, z_bj)

    @ti.kernel
    def init_fields():
        for I in ti.grouped(diag):
            diag[I] = 4.0
            # arbitrary nontrivial RHS
            r[I] = 1.0 + 0.5 * ti.cast(I[0], ti.f64) - 0.25 * ti.cast(I[1], ti.f64)

    init_fields()

    # Reference path: DiagonalPreconditioner
    diag_pre = DiagonalPreconditioner(layout, diag, eps=1e-30)
    diag_pre.apply(z_diag, r)

    # Test path: BlockJacobi with B=1, fed by an assembler that writes
    # the same diagonal into M[a][0,0].  We use eps_rel=0 so there is no
    # regularization shift to worry about (diag is well-conditioned).
    #
    # Eps semantics: BlockJacobi(B=1) computes
    # 1 / (d + eps_a) — additive regularization that always shifts d up
    # — while DiagonalPreconditioner computes 1 / max(d, eps) — a floor
    # that only kicks in when d < eps.  The two are semantically
    # different but numerically equivalent at our test tolerances here
    # because both eps_a (= eps_abs = 1e-300, since eps_rel = 0) and
    # DiagonalPreconditioner's eps (= 1e-30 default) are << d (= 4.0).
    bj = BlockJacobiPreconditioner(layout, block_size=None, eps_rel=0.0, eps_abs=1e-300)
    assert bj.B == 1

    @ti.kernel
    def scatter_diag(M: ti.template()):
        for I in ti.grouped(M):
            M[I][0, 0] = diag[I]

    bj.set_assembler(scatter_diag)
    bj.assemble()
    bj.apply(z_bj, r)

    z_ref = z_diag.to_numpy()
    z_got = z_bj.to_numpy()
    err = np.max(np.abs(z_got - z_ref))
    ref_scale = max(1.0, float(np.max(np.abs(z_ref))))
    assert err <= 1e-12 * ref_scale, (
        f"BlockJacobi(B=1) deviates from DiagonalPreconditioner: "
        f"max|diff|={err:.3e}, ref_scale={ref_scale:.3e}"
    )


def test_apply_b3_inverse_on_spd_block(small_layout_vec2d):
    layout = small_layout_vec2d
    assert layout.vec_dim == 3

    # SPD reference block.  trace = 6.
    A_np = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]], dtype=np.float64)
    rhs_np = A_np @ np.ones(3, dtype=np.float64)  # = [3, 4, 3]

    r = ti.Vector.field(3, dtype=ti.f64)
    z = ti.Vector.field(3, dtype=ti.f64)
    ti.root.dense(layout.axes(), layout.dims).place(r, z)

    rhs0, rhs1, rhs2 = float(rhs_np[0]), float(rhs_np[1]), float(rhs_np[2])

    @ti.kernel
    def init_r():
        for I in ti.grouped(r):
            r[I] = ti.Vector([rhs0, rhs1, rhs2])

    init_r()

    # Use eps_rel small enough that the regularization shift on a tr=6
    # block is negligible vs. ti.f64 round-off (1e-12 * 6 / 3 = 2e-12,
    # well under our 1e-10 tolerance).
    bj = BlockJacobiPreconditioner(layout, block_size=None, eps_rel=1e-14, eps_abs=1e-30)
    assert bj.B == 3

    a00, a01, a02 = float(A_np[0, 0]), float(A_np[0, 1]), float(A_np[0, 2])
    a10, a11, a12 = float(A_np[1, 0]), float(A_np[1, 1]), float(A_np[1, 2])
    a20, a21, a22 = float(A_np[2, 0]), float(A_np[2, 1]), float(A_np[2, 2])

    @ti.kernel
    def scatter_block(M: ti.template()):
        for I in ti.grouped(M):
            M[I] = ti.Matrix([[a00, a01, a02], [a10, a11, a12], [a20, a21, a22]])

    bj.set_assembler(scatter_block)
    bj.assemble()
    bj.apply(z, r)

    z_np = z.to_numpy()  # shape (8, 6, 3)
    err = np.max(np.abs(z_np - 1.0))
    assert err <= 1e-10, (
        f"BlockJacobi(B=3) inverse-times-rhs deviates from ones: max|z-1|={err:.3e}"
    )


# ---------------------------------------------------------------------------
# Regularization + in-place safety
# ---------------------------------------------------------------------------


def test_regularization_handles_singular_block(small_layout_vec2d):
    layout = small_layout_vec2d
    assert layout.vec_dim == 3

    # Rank-1 SPD-like outer product u u^T with u = [1, 1, 1].
    #   u u^T = [[1, 1, 1],
    #            [1, 1, 1],
    #            [1, 1, 1]]
    # eigenvalues are {3, 0, 0} so the block is exactly singular without
    # the regularization shift.  trace = 3 → eps_a = eps_rel * 3 / 3
    # = eps_rel = 1e-10 (with default eps_rel).
    test_node = (2, 3)
    ti0, tj0 = test_node

    bj = BlockJacobiPreconditioner(layout, block_size=None)
    assert bj.B == 3

    @ti.kernel
    def scatter_singular(M: ti.template()):
        for I in ti.grouped(M):
            if I[0] == ti0 and I[1] == tj0:
                # u u^T for u = [1, 1, 1]
                M[I] = ti.Matrix([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])

    bj.set_assembler(scatter_singular)
    bj.assemble()  # must not raise

    M_np = bj.M.to_numpy()
    assert np.all(np.isfinite(M_np)), (
        "BlockJacobi M[a] contains non-finite entries after singular-block assemble; "
        "regularization eps_a failed to stabilize the inverse."
    )

    # Apply against a unit r at the test node and confirm finite output.
    r = ti.Vector.field(3, dtype=ti.f64)
    z = ti.Vector.field(3, dtype=ti.f64)
    ti.root.dense(layout.axes(), layout.dims).place(r, z)

    @ti.kernel
    def init_r():
        for I in ti.grouped(r):
            if I[0] == ti0 and I[1] == tj0:
                r[I] = ti.Vector([1.0, 0.0, 0.0])
            else:
                r[I] = ti.Vector([0.0, 0.0, 0.0])

    init_r()
    bj.apply(z, r)

    z_np = z.to_numpy()
    assert np.all(np.isfinite(z_np)), (
        "apply() produced non-finite z on a singular regularized block."
    )
    # Sanity: at the test node z must be finite (and in particular nonzero
    # since r[test_node] is nonzero and M[test_node] is the regularized
    # inverse of the rank-1 block — which is finite).
    assert np.all(np.isfinite(z_np[ti0, tj0])), (
        f"z[{test_node}] is not finite after apply on regularized singular block."
    )


def test_in_place_reassembly_no_contamination(small_layout_vec2d):
    layout = small_layout_vec2d
    assert layout.vec_dim == 3

    test_node = (2, 3)
    ti0, tj0 = test_node

    # Use default eps_rel = 1e-10, eps_abs = 1e-30.
    bj = BlockJacobiPreconditioner(layout, block_size=None)
    assert bj.B == 3

    # First assembly: block_A = SPD reference [[2,1,0],[1,2,1],[0,1,2]] (det=4).
    @ti.kernel
    def assembler_A(M: ti.template()):
        for I in ti.grouped(M):
            if I[0] == ti0 and I[1] == tj0:
                M[I] = ti.Matrix([[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]])

    bj.set_assembler(assembler_A)
    bj.assemble()
    M_after_A = bj.M.to_numpy().copy()

    # Second assembly with the SAME preconditioner: block_B = 3 * I_3.
    # tr(B) = 9, eps_a = max(eps_rel * 9 / 3, eps_abs) = 3 * 1e-10 = 3e-10.
    # B + eps_a I = (3 + 3e-10) * I, inv ≈ (1/3) I within rtol=1e-9.
    @ti.kernel
    def assembler_B(M: ti.template()):
        for I in ti.grouped(M):
            if I[0] == ti0 and I[1] == tj0:
                M[I] = ti.Matrix([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]])

    bj.set_assembler(assembler_B)
    bj.assemble()
    M_after_B = bj.M.to_numpy()

    expected_inv_B = (1.0 / 3.0) * np.eye(3)
    np.testing.assert_allclose(
        M_after_B[ti0, tj0],
        expected_inv_B,
        rtol=1e-9,
        err_msg=(
            "M[test_node] after second assembly does not match the analytic "
            "inv(block_B + eps_a I) — in-place pipeline corrupted the buffer."
        ),
    )

    # Critically: M_after_B must NOT match M_after_A at the test node.
    # If the zero-pass were broken, the inverse would be applied to
    # (block_A + block_B) and we'd see leftover structure from block_A.
    diff_at_node = np.max(np.abs(M_after_B[ti0, tj0] - M_after_A[ti0, tj0]))
    # block_A inverse is non-trivial (det=4, inv ≈ [[3/4,-1/2,1/4],[-1/2,1,-1/2],[1/4,-1/2,3/4]]),
    # so |inv_A - (1/3)I|_inf is well above 0.1.  Use a robust threshold.
    assert diff_at_node > 1e-2, (
        f"M_after_B equals M_after_A at the test node (max|diff|={diff_at_node:.3e}); "
        "second assemble() failed to overwrite the first — residual contamination."
    )


def test_b1_tiny_negative_diagonal_uses_signed_floor(small_layout_scalar2d):
    layout = small_layout_scalar2d
    test_node = (2, 3)
    ti0, tj0 = test_node

    bj = BlockJacobiPreconditioner(layout, block_size=None, eps_rel=0.0, eps_abs=0.0)
    assert bj.B == 1

    @ti.kernel
    def scatter_tiny_negative(M: ti.template()):
        for I in ti.grouped(M):
            if I[0] == ti0 and I[1] == tj0:
                M[I][0, 0] = -1e-301

    bj.set_assembler(scatter_tiny_negative)
    bj.assemble()

    M_np = bj.M.to_numpy()
    assert np.all(np.isfinite(M_np)), "B=1 signed floor produced non-finite inverse entries"

    guarded_inv = float(np.asarray(M_np[ti0, tj0]).reshape(-1)[0])
    assert guarded_inv < 0.0, "tiny negative diagonal should keep a negative reciprocal"
    assert 1e299 <= abs(guarded_inv) <= 1e301, (
        "signed floor should clamp the reciprocal magnitude near 1e300 for tiny denominators"
    )


# ---------------------------------------------------------------------------
# dtype-aware determinant / denominator floor
# ---------------------------------------------------------------------------


def test_resolve_det_floor_known_dtypes():
    assert _resolve_det_floor(ti.f64) == 1e-300
    assert _resolve_det_floor(ti.f32) == 1e-30
    for dtype, expected in _DET_FLOOR_BY_DTYPE.items():
        assert _resolve_det_floor(dtype) == expected


def test_resolve_det_floor_unknown_dtype_raises():
    with pytest.raises(TypeError, match="determinant floor"):
        _resolve_det_floor(ti.i32)


# ---------------------------------------------------------------------------
# Manufactured m=3 SPD operator
# ---------------------------------------------------------------------------
#
# A 1-D chain of ``n`` nodes, 3 displacement components per node. Each diagonal
# nodal block is a dense SPD 3x3 ``D`` with off-diagonal (intra-node) coupling
# — exactly the structure a 3x3 block-Jacobi captures but scalar Jacobi (which
# only sees the 1x1 component diagonals) throws away. Adjacent nodes couple
# through ``-c I_3`` (tridiagonal in node-space). The block diagonal dominates
# the neighbour coupling, so the global ``3n x 3n`` operator is SPD.

# Intra-node SPD block: symmetric, diagonally dominant, with real off-diagonal
# coupling between the three components.
_D_BLOCK = np.array(
    [
        [4.0, 1.0, 0.5],
        [1.0, 5.0, 1.0],
        [0.5, 1.0, 6.0],
    ],
    dtype=np.float64,
)


# Inter-node (neighbour) coupling strength: -_C on the 3x3 identity.
_C = 1.0


def _dense_operator(n):
    """Return the dense ``(3n, 3n)`` SPD matrix for the manufactured operator."""
    A = np.zeros((3 * n, 3 * n), dtype=np.float64)
    for a in range(n):
        A[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] += _D_BLOCK
        if a + 1 < n:
            # symmetric neighbour coupling -c I_3
            A[3 * a : 3 * a + 3, 3 * (a + 1) : 3 * (a + 1) + 3] += -_C * np.eye(3)
            A[3 * (a + 1) : 3 * (a + 1) + 3, 3 * a : 3 * a + 3] += -_C * np.eye(3)
    return A


def _make_vector_layout(n):
    return LayoutSpec(ndim=1, dims=(n,), kind="vector", vec_dim=3)


def _build_pcg(n):
    """A CGPCGSolver wired to the manufactured m=3 operator, plus b/x fields."""
    layout = _make_vector_layout(n)
    s = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
    b = s.build_field("b")
    x = s.build_field("x")
    s.place_fields(b, x)
    s.finalize()

    @ti.kernel
    def apply_A(out: ti.template(), v: ti.template()):
        for a in range(n):
            # diagonal nodal block D @ v[a]
            for i in ti.static(range(3)):
                acc = 0.0
                for j in ti.static(range(3)):
                    acc += _D_BLOCK[i, j] * v[a][j]
                out[a][i] = acc
            # neighbour coupling -c (v[a-1] + v[a+1])
            if a - 1 >= 0:
                for i in ti.static(range(3)):
                    out[a][i] += -_C * v[a - 1][i]
            if a + 1 < n:
                for i in ti.static(range(3)):
                    out[a][i] += -_C * v[a + 1][i]

    s.set_operator(apply_A)
    return s, layout, b, x


def _scatter_diag_block_assembler():
    """Assembler that writes the diagonal nodal block ``D`` into every node."""
    d00, d01, d02 = _D_BLOCK[0]
    d10, d11, d12 = _D_BLOCK[1]
    d20, d21, d22 = _D_BLOCK[2]

    @ti.kernel
    def scatter(M: ti.template()):
        for I in ti.grouped(M):
            M[I] = ti.Matrix(
                [
                    [d00, d01, d02],
                    [d10, d11, d12],
                    [d20, d21, d22],
                ]
            )

    return scatter


class TestBlockJacobiNodalCholesky:
    """Block-Jacobi smoother with m x m nodal on-device Cholesky factorization."""

    # -----------------------------------------------------------------------
    # Cholesky positivity + on-device kernel (no host transfer)
    # -----------------------------------------------------------------------

    def test_cholesky_positivity(self):
        n = 4
        layout = _make_vector_layout(n)

        # SPD path: factor the manufactured diagonal block at every node.
        bj = BlockJacobiCholesky(layout, block_size=None, eps_rel=1e-14, eps_abs=1e-30)
        assert bj.B == 3
        bj.set_assembler(_scatter_diag_block_assembler())
        bj.assemble()

        L = bj.M.to_numpy()  # shape (n, 3, 3) lower-triangular factors
        assert np.all(np.isfinite(L)), "Cholesky factor has non-finite entries"

        for a in range(n):
            La = L[a]
            # All pivots (diagonal of L) strictly positive.
            diag = np.diag(La)
            assert np.all(diag > 0.0), f"node {a}: non-positive Cholesky pivot {diag}"
            # L must be lower-triangular (strict upper part untouched / zero on a
            # fresh SPD factor — _chol3 only writes the lower triangle).
            assert np.allclose(np.triu(La, k=1), 0.0, atol=1e-14), (
                f"node {a}: Cholesky factor is not lower-triangular"
            )
            # L L^T reconstructs D within f64 tolerance (eps_rel negligible).
            recon = La @ La.T
            np.testing.assert_allclose(
                recon,
                _D_BLOCK,
                rtol=1e-10,
                atol=1e-12,
                err_msg=f"node {a}: L L^T != D",
            )

        # Regularization: a rank-deficient block (u u^T, eigenvalues {3,0,0})
        # must still factor without NaN/Inf.
        bj_sing = BlockJacobiCholesky(layout, block_size=None)
        assert bj_sing.B == 3

        @ti.kernel
        def scatter_singular(M: ti.template()):
            for I in ti.grouped(M):
                M[I] = ti.Matrix([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])

        bj_sing.set_assembler(scatter_singular)
        bj_sing.assemble()  # must not raise / produce NaN
        Ls = bj_sing.M.to_numpy()
        assert np.all(np.isfinite(Ls)), "regularized singular block produced non-finite L"
        for a in range(n):
            assert np.all(np.diag(Ls[a]) > 0.0), (
                f"node {a}: regularization failed to keep pivots positive"
            )

    # -----------------------------------------------------------------------
    # Lifted-BC support (constrained components -> identity rows/cols)
    # -----------------------------------------------------------------------

    def test_lifted_bc_identity_rows(self):
        n = 3
        layout = _make_vector_layout(n)
        test_node = 1

        # Selection mask: free everywhere except component 1 of the test node.
        selection = ti.Vector.field(3, dtype=ti.f64)
        ti.root.dense(layout.axes(), layout.dims).place(selection)

        @ti.kernel
        def init_sel():
            for I in ti.grouped(selection):
                selection[I] = ti.Vector([1.0, 1.0, 1.0])
            selection[test_node] = ti.Vector([1.0, 0.0, 1.0])  # constrain comp 1

        init_sel()

        bj = BlockJacobiCholesky(layout, block_size=None, selection=selection, eps_rel=1e-14)
        bj.set_assembler(_scatter_diag_block_assembler())
        bj.assemble()

        # Build the 3x3 M^-1 block at the test node by applying to e_0,e_1,e_2.
        r = ti.Vector.field(3, dtype=ti.f64)
        z = ti.Vector.field(3, dtype=ti.f64)
        ti.root.dense(layout.axes(), layout.dims).place(r, z)
        Minv_block = np.zeros((3, 3))
        for col in range(3):
            e = np.zeros((n, 3))
            e[test_node, col] = 1.0
            r.from_numpy(e)
            bj.apply(z, r)
            Minv_block[:, col] = z.to_numpy()[test_node]

        # Constrained component 1 -> identity row/col: M^-1[1,:] == M^-1[:,1] == e_1.
        np.testing.assert_allclose(
            Minv_block[1, :],
            [0.0, 1.0, 0.0],
            atol=1e-12,
            err_msg="constrained row is not e_1 (identity row missing)",
        )
        np.testing.assert_allclose(
            Minv_block[:, 1],
            [0.0, 1.0, 0.0],
            atol=1e-12,
            err_msg="constrained col is not e_1 (identity col missing)",
        )
        # The 2x2 free sub-block (components 0,2) must equal inv of the
        # corresponding 2x2 sub-block of D (decoupled from the constrained DOF).
        free = [0, 2]
        D_free = _D_BLOCK[np.ix_(free, free)]
        Minv_free = Minv_block[np.ix_(free, free)]
        np.testing.assert_allclose(
            Minv_free,
            np.linalg.inv(D_free),
            rtol=1e-9,
            atol=1e-12,
            err_msg="free sub-block is not the decoupled inverse",
        )

    # -----------------------------------------------------------------------
    # PCG iteration reduction vs scalar Jacobi on m=3 SPD
    # -----------------------------------------------------------------------

    def test_m3_fewer_iters_vs_jacobi(self):
        n = 256
        A = _dense_operator(n)
        rng = np.random.default_rng(0)
        x_exact = rng.standard_normal(3 * n)
        b_np = (A @ x_exact).reshape(n, 3)
        x_exact_grid = x_exact.reshape(n, 3)

        # --- scalar-Jacobi baseline ---
        s_j, layout, b_j, x_j = _build_pcg(n)
        diag = ti.Vector.field(3, dtype=ti.f64)
        ti.root.dense(layout.axes(), layout.dims).place(diag)
        # scalar Jacobi sees only the per-component diagonal of D.
        dvals = np.tile(np.diag(_D_BLOCK), (n, 1))
        diag.from_numpy(dvals)
        b_j.from_numpy(b_np)
        x_j.from_numpy(np.zeros((n, 3)))
        _info_j, it_j, _rn_j = s_j.solve(
            b_j,
            x_j,
            rtol=1e-10,
            atol=1e-14,
            maxiter=5000,
            precond=DiagonalPreconditioner(layout, diag),
        )
        err_j = np.linalg.norm(x_j.to_numpy() - x_exact_grid) / np.linalg.norm(x_exact_grid)

        # --- block-Jacobi (Cholesky) ---
        s_b, layout_b, b_b, x_b = _build_pcg(n)
        bj = BlockJacobiCholesky(layout_b, block_size=None, eps_rel=1e-14)
        bj.set_assembler(_scatter_diag_block_assembler())
        bj.assemble()
        b_b.from_numpy(b_np)
        x_b.from_numpy(np.zeros((n, 3)))
        _info_b, it_b, _rn_b = s_b.solve(b_b, x_b, rtol=1e-10, atol=1e-14, maxiter=5000, precond=bj)
        err_b = np.linalg.norm(x_b.to_numpy() - x_exact_grid) / np.linalg.norm(x_exact_grid)

        assert err_j < 1e-6, f"scalar-Jacobi PCG converged to wrong solution: {err_j:.2e}"
        assert err_b < 1e-6, f"block-Jacobi PCG converged to wrong solution: {err_b:.2e}"
        assert it_b < it_j, (
            f"block-Jacobi must use fewer iters than scalar Jacobi; got block={it_b}, scalar={it_j}"
        )

    # -----------------------------------------------------------------------
    # M^-1 symmetry (required for CG convergence)
    # -----------------------------------------------------------------------

    def test_m3_preconditioner_is_symmetric(self):
        n = 8
        layout = _make_vector_layout(n)
        ndof = 3 * n

        bj = BlockJacobiCholesky(layout, block_size=None, eps_rel=1e-14)
        bj.set_assembler(_scatter_diag_block_assembler())
        bj.assemble()

        r = ti.Vector.field(3, dtype=ti.f64)
        z = ti.Vector.field(3, dtype=ti.f64)
        ti.root.dense(layout.axes(), layout.dims).place(r, z)

        Minv = np.zeros((ndof, ndof))
        for j in range(ndof):
            e = np.zeros(ndof)
            e[j] = 1.0
            r.from_numpy(e.reshape(n, 3))
            bj.apply(z, r)
            Minv[:, j] = z.to_numpy().reshape(ndof)

        asym = np.abs(Minv - Minv.T).max()
        scale = np.abs(Minv).max()
        assert asym <= 1e-10 * scale, (
            f"M^-1 not symmetric: max|M-M^T|={asym:.2e} (scale {scale:.2e})"
        )
        # Sanity: block-diagonal M^-1 should reconstruct inv(D) on each diagonal
        # block and be zero off the nodal blocks.
        for a in range(n):
            blk = Minv[3 * a : 3 * a + 3, 3 * a : 3 * a + 3]
            np.testing.assert_allclose(
                blk,
                np.linalg.inv(_D_BLOCK),
                rtol=1e-9,
                atol=1e-12,
                err_msg=f"node {a}: M^-1 diagonal block != inv(D)",
            )
