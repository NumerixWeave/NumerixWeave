"""``MultigridVCyclePreconditioner`` and the fixed multicycles: layout-aware fine-level apply
on scalar and vector fields, block multicycle algebra equal to the scalar one, and the
shared CSR row-dot SpMV kernels.
"""

import gc
import os

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti
from scipy.sparse import csr_matrix

from tisolvers.linear import build_vcycle_preconditioner
from tisolvers.linear.block_multicycle import BlockFixedMulticycle
from tisolvers.linear.fixed_multicycle import CholeskyCoarseSolve, FixedMulticycle
from tisolvers.linear.multigrid_vcycle import (
    MultigridVCyclePreconditioner,
    _layout_from_block_size,
    _TransferOp,
    default_chebyshev_smoother_factory,
)
from tisolvers.linear.p_a1_assembly import SparseA1Operator
from tisolvers.linear.smoothed_aggregation import AMGLevel
from tisolvers.utils.layout import Layout

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


# ---------------------------------------------------------------------------
# Harnesses
# ---------------------------------------------------------------------------
def _n_csr(n, contrast=50.0):
    """1-D variable-coefficient diffusion (SPD tridiagonal) — the shared scalar
    AMG harness."""
    grid = np.linspace(0.0, 1.0, n + 1)
    k = 1.0 + contrast * np.exp(-80.0 * (grid - 0.37) ** 2)
    diag = np.empty(n)
    diag[0] = k[0] + k[1]
    diag[-1] = k[-2] + k[-1]
    diag[1:-1] = k[1:-2] + k[2:-1]
    diag = diag + 1.0e-3
    off = -k[1:n]
    A = sp.diags([off, diag, off], offsets=[-1, 0, 1], shape=(n, n), format="csr")
    return A.tocsr()


def _block_spd_csr(nnodes, dim, density=0.06, seed=1):
    """A sparse SPD operator on ``nnodes*dim`` DOFs in node-major x dim layout.

    Cheap stand-in for a vector (elasticity-shaped) fine operator: it is SPD and
    its DOFs are node-major x dim, which is all the V-cycle apply boundary needs
    to exercise the scalar<->vector reinterpretation.  (The genuine elasticity
    near-nullspace fixture lives in test_bsr3_operator_spmv.py; here we only need a vector-shaped
    SPD operator to compare flat vs vector apply.)
    """
    rng = np.random.default_rng(seed)
    n = nnodes * dim
    M = sp.random(
        n, n, density=density, random_state=rng, data_rvs=lambda s: rng.standard_normal(s)
    ).tocsr()
    A = (M @ M.T + sp.eye(n) * n).tocsr()  # SPD (diagonally dominant)
    A = 0.5 * (A + A.T)
    A.sort_indices()
    return A.tocsr()


def _probe_minv(precond, n):
    """Assemble M^{-1} column-by-column via canonical basis vectors (scalar)."""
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


class TestLayoutAwareVCycleCore:
    """Layout-aware V-cycle core: vector-native fine-level apply boundary."""

    def test_vector_field_into_flat_scalar_hierarchy(self):
        nnodes, dim = 24, 3
        n = nnodes * dim
        A = _block_spd_csr(nnodes, dim)

        # --- (1) the scalar-layout shape mismatch a vector field would hit ---
        # A SCALAR-layout V-cycle (the historical default) owns a FLAT scalar
        # fine rhs _b[0] with `n` slots.  CG running an elasticity solve hands
        # apply() a ti.Vector.field(dim) with only `nnodes` outer slots, each
        # holding a dim-vector.  The pre-fix apply did `_copy(self._b[0], r)`
        # = `for i in src: dst[i] = src[i]`, iterating i in [0, nnodes) and
        # writing src[i] (a dim-vector) into dst[i] (a single scalar slot) ->
        # out-of-bounds write -> SIGBUS (the observed exit -1).
        scalar_prec = build_vcycle_preconditioner(
            A, block_size=dim, max_coarse=12, num_pre=1, num_post=1
        )
        assert scalar_prec.layout.kind == "scalar"
        assert isinstance(scalar_prec._b[0], ti.ScalarField), (
            "scalar V-cycle fine rhs must be a flat scalar field"
        )
        assert scalar_prec._b[0].shape == (n,), (
            "flat scalar _b[0] has n scalar DOF slots (node-major x dim)"
        )
        # The vector field CG would pass: nnodes outer slots, each a dim-vector.
        r_vec = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
        assert isinstance(r_vec, ti.MatrixField)
        # THE mechanism: the flat rhs expects `n` scalar entries, but the vector
        # field iterates over only `nnodes` outer indices -> a scalar slot would
        # receive a dim-vector.  This shape/type incompatibility is exactly what
        # the pre-fix flat _copy hit.
        assert scalar_prec._b[0].shape[0] == nnodes * dim
        assert r_vec.shape[0] == nnodes
        assert scalar_prec._b[0].shape[0] != r_vec.shape[0], (
            "the flat scalar fine rhs and the vector r have incompatible outer "
            "extents (the SIGBUS shape mismatch)"
        )

        # --- (2) the layout-aware vector V-cycle runs cleanly ----------------
        vlayout = Layout(ndim=1, dims=(nnodes,), kind="vector", vec_dim=dim)
        vec_prec = build_vcycle_preconditioner(
            A, block_size=dim, layout=vlayout, max_coarse=12, num_pre=1, num_post=1
        )
        assert vec_prec.layout.kind == "vector" and vec_prec._is_vector
        z_vec = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
        rng = np.random.default_rng(3)
        r_host = rng.standard_normal(n)
        r_vec.from_numpy(r_host.reshape(nnodes, dim))

        # Pre-fix: SIGBUS here.  Post-fix: a clean, finite M^{-1} action.
        vec_prec.apply(z_vec, r_vec)

        z_host = z_vec.to_numpy().reshape(-1)
        assert np.all(np.isfinite(z_host)), "vector V-cycle produced non-finite output"
        assert np.linalg.norm(z_host) > 0.0, "vector V-cycle did no work"
        # caller's r is read-only.
        np.testing.assert_array_equal(
            r_vec.to_numpy().reshape(-1), r_host, err_msg="apply() mutated the caller's r"
        )
        # One V-cycle is already a decent approximate solve of A z = r.
        resid = np.linalg.norm(A @ z_host - r_host) / np.linalg.norm(r_host)
        assert resid < 1.0, f"vector V-cycle did not reduce the residual (resid={resid:.3f})"

    def test_vector_vcycle_matches_flat_reference(self):
        nnodes, dim = 40, 3
        n = nnodes * dim
        A = _block_spd_csr(nnodes, dim)

        # Flat-scalar reference V-cycle (block_size=dim aggregation, scalar apply).
        prec_flat = build_vcycle_preconditioner(
            A, block_size=dim, max_coarse=24, num_pre=2, num_post=2
        )
        # Vector V-cycle — SAME aggregation, vector apply boundary.
        vlayout = Layout(ndim=1, dims=(nnodes,), kind="vector", vec_dim=dim)
        prec_vec = build_vcycle_preconditioner(
            A, block_size=dim, layout=vlayout, max_coarse=24, num_pre=2, num_post=2
        )

        rng = np.random.default_rng(7)
        for trial in range(5):
            r_host = rng.standard_normal(n)

            zf = ti.field(ti.f64, shape=(n,))
            rf = ti.field(ti.f64, shape=(n,))
            rf.from_numpy(r_host)
            prec_flat.apply(zf, rf)
            zf_host = zf.to_numpy()

            zv = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
            rv = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
            rv.from_numpy(r_host.reshape(nnodes, dim))
            prec_vec.apply(zv, rv)
            zv_host = zv.to_numpy().reshape(-1)

            rel = np.linalg.norm(zv_host - zf_host) / max(np.linalg.norm(zf_host), 1e-300)
            assert rel < 1e-10, (
                f"trial {trial}: vector M^-1 r != flat-scalar reference (rel={rel:.2e})"
            )

    @pytest.mark.bit_identity
    def test_scalar_path_byte_for_byte_and_symmetry(self):
        n = 256
        A = _n_csr(n)

        # The default build (no layout / block_size=1) must resolve to a scalar
        # fine layout with the flat work vectors as the I/O fields.
        prec = build_vcycle_preconditioner(A, max_coarse=32, num_pre=2, num_post=2)
        assert prec.layout.kind == "scalar"
        assert prec._is_vector is False
        assert isinstance(prec._b[0], ti.ScalarField)

        # Byte-for-byte: a second identical scalar build apply()s bit-identically
        # (the scalar path is the unchanged flat _copy into _b[0] / out of _x[0]).
        prec2 = build_vcycle_preconditioner(A, max_coarse=32, num_pre=2, num_post=2)
        rng = np.random.default_rng(5)
        r_host = rng.standard_normal(n)
        z1 = ti.field(ti.f64, shape=(n,))
        z2 = ti.field(ti.f64, shape=(n,))
        r1 = ti.field(ti.f64, shape=(n,))
        r1.from_numpy(r_host)
        prec.apply(z1, r1)
        prec2.apply(z2, r1)
        np.testing.assert_array_equal(
            z1.to_numpy(),
            z2.to_numpy(),
            err_msg="scalar V-cycle is not deterministic byte-for-byte",
        )

        # M^{-1} symmetric + SPD (the load-bearing symmetry invariant).
        Minv = _probe_minv(prec, n)
        asym = np.abs(Minv - Minv.T).max()
        scale = np.abs(Minv).max()
        assert asym <= 1e-10 * scale, (
            f"M^-1 not symmetric: max|M-M^T|={asym:.2e} (scale {scale:.2e})"
        )
        evals = np.linalg.eigvalsh(0.5 * (Minv + Minv.T))
        assert evals.min() > 0.0, f"M^-1 not SPD: min eigenvalue {evals.min():.2e}"

        # The num_pre != num_post symmetry guard is still enforced (unchanged).
        from tisolvers.linear import build_hierarchy

        levels = build_hierarchy(A, max_coarse=32)
        with pytest.raises(ValueError, match="symmetric"):
            MultigridVCyclePreconditioner(levels, num_pre=2, num_post=1)

    def test_block_size_layout_shim(self):
        # block_size=1 -> scalar layout of `ndof`.
        s = _layout_from_block_size(1, 60)
        assert s.kind == "scalar" and s.total_dof() == 60
        # block_size=3 -> vector layout vec_dim=3 over nnodes=20.
        v = _layout_from_block_size(3, 60)
        assert v.kind == "vector" and v.vec_dim == 3 and v.dims == (20,)
        assert v.total_dof() == 60
        # non-divisible ndof -> error.
        with pytest.raises(ValueError, match="multiple of block_size"):
            _layout_from_block_size(3, 61)

        # A layout whose total_dof disagrees with the fine operator is rejected.
        A = _block_spd_csr(20, 3)
        bad = Layout(ndim=1, dims=(19,), kind="vector", vec_dim=3)  # 57 != 60
        from tisolvers.linear import build_hierarchy

        levels = build_hierarchy(A, block_size=3, max_coarse=12)
        with pytest.raises(ValueError, match="does not match the fine"):
            MultigridVCyclePreconditioner(levels, layout=bad, num_pre=1, num_post=1)


def make_actions(cycles=3):
    rng = np.random.default_rng(192)
    a = rng.normal(size=(12, 12))
    a = a.T @ a + 3 * np.eye(12)
    a[0, :] = 0
    a[:, 0] = 0
    a[0, 0] = 1  # lifted, uncoupled constrained row
    p, _ = np.linalg.qr(rng.normal(size=(12, 4)))
    levels = [AMGLevel(csr_matrix(a), csr_matrix(p)), AMGLevel(csr_matrix(p.T @ a @ p), None)]
    cycle = MultigridVCyclePreconditioner(
        levels,
        default_chebyshev_smoother_factory(7),
        num_pre=2,
        num_post=2,
        coarse_solver_factory=CholeskyCoarseSolve,
    )
    return a, p, FixedMulticycle(cycle, cycles=cycles), BlockFixedMulticycle(cycle, cycles=cycles)


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_same_math_width_zero_start_and_allocation(width, monkeypatch):
    _, _, scalar, block = make_actions()
    inp, out = (ti.field(ti.f64, shape=(12, 10)) for _ in range(2))
    v, z = (ti.field(ti.f64, shape=12) for _ in range(2))
    data = np.random.default_rng(7).normal(size=(12, 10))
    if width > 1:
        data[:, 1] = data[:, 0] + 1e-12 * data[:, 1]
    if width > 2:
        data[:, 2] = 0
    inp.from_numpy(data)
    expected = []
    for c in range(width):
        v.from_numpy(data[:, c].copy())
        scalar.apply(z, v)
        expected.append(z.to_numpy())
    out.fill(97)
    monkeypatch.setattr(ti, "field", lambda *a, **k: pytest.fail("per-apply allocation"))
    block.apply_block(out, inp, width)
    np.testing.assert_allclose(
        out.to_numpy()[:, :width], np.array(expected).T, rtol=2e-12, atol=2e-13
    )
    assert np.all(out.to_numpy()[:, width:] == 97)
    first = out.to_numpy()
    block.apply_block(out, inp, width)
    np.testing.assert_array_equal(first, out.to_numpy())
    block.apply_block(inp, inp, width)  # input/output alias is supported by initial staging
    np.testing.assert_allclose(inp.to_numpy()[:, :width], first[:, :width], atol=2e-13)
    assert block.counters["csr_column_products"] == width * block.counters["csr_traversals"]
    assert block.counters["coarse_traversals"] == 9
    assert block.workspace_bytes == 8 * 8 * (10 * 16 + 3 * 12) + 5 * 12 * 8


@pytest.mark.parametrize("cycles", [1, 3])
def test_explicit_spd_action_and_adjoint_transfers(cycles):
    a, p, _, block = make_actions(cycles)
    inp, out = (ti.field(ti.f64, shape=(12, 8)) for _ in range(2))
    action = np.zeros((12, 12))
    for start in (0, 8):
        width = min(8, 12 - start)
        data = np.zeros((12, 8))
        data[start : start + width, :width] = np.eye(width)
        inp.from_numpy(data)
        block.apply_block(out, inp, width)
        action[:, start : start + width] = out.to_numpy()[:, :width]
    np.testing.assert_allclose(action, action.T, atol=2e-13)
    assert np.linalg.eigvalsh(action).min() > 0
    # Construction check: smoother error propagator is an A-norm contraction.
    values = np.linalg.eigvalsh(np.linalg.cholesky(a).T @ action @ np.linalg.cholesky(a))
    assert values.min() > 0
    assert values.max() < 1 + 2e-12
    coarse = ti.field(ti.f64, shape=(4, 8))
    fine = np.random.default_rng(19).normal(size=(12, 8))
    inp.from_numpy(fine)
    block._product(coarse, inp, block.cycle._restrict[0], 4, 8)
    np.testing.assert_allclose(coarse.to_numpy(), p.T @ fine, atol=2e-14)
    c = np.random.default_rng(21).normal(size=(4, 8))
    coarse.from_numpy(c)
    block._product(out, coarse, block.cycle._prolong[0], 12, 8)
    np.testing.assert_allclose(out.to_numpy(), p @ c, atol=2e-14)
    np.testing.assert_allclose(np.sum(fine * out.to_numpy()), np.sum((p.T @ fine) * c), atol=3e-14)
    block.apply_block(out, inp, 8)
    np.testing.assert_allclose(out.to_numpy(), action @ fine, atol=3e-13)


def test_validation_empty_width_and_independent_scratch():
    _, _, scalar, block = make_actions()
    other = BlockFixedMulticycle(scalar.cycle)
    assert all(x is not y for wx, wy in zip(block.work, other.work) for x, y in zip(wx, wy))
    inp, out = (ti.field(ti.f64, shape=(12, 8)) for _ in range(2))
    out.fill(12)
    block.apply_block(out, inp, 0)
    assert np.all(out.to_numpy() == 12)
    for width in (-1, 9, True, 1.5):
        with pytest.raises(ValueError):
            block.apply_block(out, inp, width)
    with pytest.raises(ValueError):
        block.apply_block(out, np.zeros((12, 8))[:, ::2], 4)
    with pytest.raises(ValueError, match="alias"):
        block.apply_block(block.total, inp, 1)
    scalar.cycle.smoothers[0].degree = 3
    with pytest.raises(ValueError, match="coefficients changed"):
        block.apply_block(out, inp, 1)


def test_existing_scalar_control_reuses_fields_and_rejects_mismatch(monkeypatch):
    _, _, scalar, _ = make_actions()
    scalar_fields = (scalar.b, scalar.x, scalar.r, scalar.image, scalar.correction)
    original_field = ti.field
    allocations = []

    def record_field(*args, **kwargs):
        allocations.append(kwargs.get("shape"))
        return original_field(*args, **kwargs)

    monkeypatch.setattr(ti, "field", record_field)
    block = BlockFixedMulticycle(scalar.cycle, scalar_control=scalar)
    assert block.scalar_control is scalar
    assert all(len(shape) == 2 for shape in allocations)  # no duplicate scalar scratch
    assert len(allocations) == 10 * len(scalar.cycle.levels) + 3
    assert scalar_fields == (scalar.b, scalar.x, scalar.r, scalar.image, scalar.correction)
    before = len(allocations)
    with pytest.raises(ValueError, match="same cycle"):
        BlockFixedMulticycle(scalar.cycle, cycles=1, scalar_control=scalar)
    with pytest.raises(ValueError, match="same cycle"):
        BlockFixedMulticycle(scalar.cycle, scalar_control=object())
    assert len(allocations) == before
    inp, out = (original_field(ti.f64, shape=(12, 8)) for _ in range(2))
    v, z = (original_field(ti.f64, shape=12) for _ in range(2))
    data = np.random.default_rng(13).normal(size=(12, 8))
    inp.from_numpy(data)
    block.apply_block(out, inp, 4)
    expected = []
    for c in range(4):
        v.from_numpy(data[:, c].copy())
        block.apply(z, v)
        expected.append(z.to_numpy())
    np.testing.assert_allclose(out.to_numpy()[:, :4], np.array(expected).T, atol=2e-13)

    scalar.cycles = 1
    with pytest.raises(ValueError, match="coefficients changed"):
        block.apply_block(out, inp, 4)


pytestmark = pytest.mark.unit


KERNELS = (("transfer", _TransferOp), ("amg", AMGLevel), ("a1", SparseA1Operator))


def _matrix(n, np_dtype, seed):
    rng = np.random.default_rng(seed)
    a = sp.random(n, n, density=0.08, random_state=rng, format="csr") + sp.identity(n)
    return a.tocsr().astype(np_dtype), rng.standard_normal(n).astype(np_dtype)


def _run(cls, dtype, a, x):
    n = a.shape[0]
    indptr = ti.field(ti.i32, shape=a.indptr.size)
    indices = ti.field(ti.i32, shape=a.indices.size)
    data = ti.field(dtype, shape=a.data.size)
    indptr.from_numpy(a.indptr.astype(np.int32))
    indices.from_numpy(a.indices.astype(np.int32))
    data.from_numpy(a.data)
    xf = ti.field(dtype, shape=n)
    xf.from_numpy(x)
    out = ti.field(dtype, shape=n)
    # The kernels read only ``self.dtype`` (and ``coarse_dof`` for the A1 operator).
    owner = object.__new__(cls)
    owner.dtype = dtype
    owner.coarse_dof = n
    if cls is SparseA1Operator:
        owner._spmv(out, xf, indptr, indices, data)
    else:
        owner._spmv(out, xf, indptr, indices, data, n)
    return out.to_numpy()


def _host_sequential(a, x, np_dtype):
    out = np.empty(a.shape[0], dtype=np_dtype)
    for i in range(a.shape[0]):
        acc = np_dtype(0.0)
        for k in range(a.indptr[i], a.indptr[i + 1]):
            acc = np_dtype(acc + np_dtype(a.data[k] * x[a.indices[k]]))
        out[i] = acc
    return out


def _contraction_budget(a, x, np_dtype):
    """Per-row bound on a fused-multiply-add row dot against the unfused sequential one.

    Fusing ``acc + a * x`` drops the product's rounding (at most ``eps / 2`` of
    ``|a x|``) and every later partial sum then rounds differently, so the two
    results differ by at most ``nnz_row * eps * sum_k |a_ik x_k|``.
    """
    nnz = np.diff(a.indptr).astype(np_dtype)
    magnitude = abs(a).astype(np_dtype) @ np.abs(x)
    return nnz * np.finfo(np_dtype).eps * magnitude


@pytest.mark.parametrize(("dtype", "np_dtype"), [(ti.f64, np.float64), (ti.f32, np.float32)])
@pytest.mark.parametrize("n", [37, 301])
def test_strict_math_matches_the_host_sequential_row_dot(dtype, np_dtype, n):
    """Strict math on the CPU reproduces the sequential row dot bit for bit.

    ``TI_ARCH`` overrides the ``arch`` passed to ``ti.init``. CUDA contracts
    multiply-adds into FMAs even with ``fast_math=False``, so there the rows are
    held to the contraction budget instead of the bits.
    """
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=False, **_TI_CACHE)
    a, x = _matrix(n, np_dtype, seed=20261006 + n)
    expected = _host_sequential(a, x, np_dtype)
    on_cpu = ti.lang.impl.current_cfg().arch == ti.cpu
    budget = _contraction_budget(a, x, np_dtype)
    for name, cls in KERNELS:
        got = _run(cls, dtype, a, x)
        if on_cpu:
            assert got.tobytes() == expected.tobytes(), name
        else:
            assert np.all(np.abs(got - expected) <= budget), name


@pytest.mark.parametrize(("dtype", "np_dtype"), [(ti.f64, np.float64), (ti.f32, np.float32)])
@pytest.mark.bit_identity
def test_row_dot_kernels_agree_bitwise(dtype, np_dtype):
    a, x = _matrix(301, np_dtype, seed=5)
    results = [_run(cls, dtype, a, x).tobytes() for _, cls in KERNELS]
    assert results[0] == results[1] == results[2]
