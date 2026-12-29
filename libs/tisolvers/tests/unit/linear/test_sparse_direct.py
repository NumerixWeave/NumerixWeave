"""``SparseDirectSolver``: LU/AMD on CPU against dense NumPy solves.

SPD, symmetric indefinite and unsymmetric matrices; refactorisation with new values on the
analysed pattern; repeated right-hand sides; near-singular and singular reporting; the
residual check catching a stale matrix; f32; scalar, vector and matrix layouts; Dirichlet
identity rows; and the refusals (non-CPU arch, more than one rank, CollectiveSpace, no
provider, non-square, pattern change).

Under ``TI_ARCH=cuda`` with NW Engine's cuDSS solver, ``backend="auto"`` takes the engine
and most tests run on it unchanged. Tests of the Taichi LU itself (its subclasses, f32) run on
a CPU program (``cpu_program``); f32 off the CPU is checked to be refused. cuDSS factorises
an exactly singular matrix (a zero row) with status 0, so there the singular tests check
that the solve is not certified instead of a failed factorisation.
"""

import numpy as np
import pytest
import taichi as ti

import tisolvers.linear.sparse_direct as sd
from tisolvers.linear import (
    LayoutSpec,
    NpCSR,
    SparseDirectSolver,
    SparseDirectUnsupported,
    constrain_coo,
)
from tisolvers.utils.collective import DistributedReductionsUnsupported

RTOL64 = 1e-10


@pytest.fixture
def cpu_program(monkeypatch, taichi_suite_init):
    """Run the test on a CPU program whatever ``TI_ARCH`` the lane sets.

    ``TI_ARCH`` overrides the arch given to ``ti.init``, so it is cleared first.
    """
    if sd._current_arch() not in sd._cpu_archs():
        monkeypatch.delenv("TI_ARCH", raising=False)
        taichi_suite_init(arch=ti.cpu)
    assert sd._current_arch() in sd._cpu_archs()


def _cudss(solver) -> bool:
    """Whether the solver runs NW Engine's solver (cuDSS on CUDA) rather than the Taichi LU."""
    return isinstance(solver.backend, sd.EngineDirectBackend)


def _assert_singular_not_certified(solver, b, x):
    """cuDSS route: an exactly singular matrix may factorise; its solve must not be accepted."""
    solver.factorize()
    info, _, _ = solver.solve(b, x)
    assert info in (sd.DIRECT_NO_SOLUTION, sd.DIRECT_UNCERTIFIED)
    assert not solver.last_solve_certified


def _pattern(n, density, seed):
    rng = np.random.default_rng(seed)
    pat = rng.random((n, n)) < density
    pat = pat | pat.T | np.eye(n, dtype=bool)
    return pat


def _values(pat, seed, *, symmetric=False, shift=0.0):
    rng = np.random.default_rng(seed)
    n = pat.shape[0]
    M = np.where(pat, rng.standard_normal((n, n)), 0.0)
    if symmetric:
        M = 0.5 * (M + M.T)
    return M + shift * np.eye(n)


def _csr(M, pat=None):
    """CSR of ``M`` storing every entry of ``pat`` (zeros included)."""
    pat = M != 0 if pat is None else pat
    rows, cols = np.nonzero(pat)
    return NpCSR((M[rows, cols], (rows, cols)), shape=M.shape)


def _field(layout, dtype):
    if layout.kind == "scalar":
        return ti.field(dtype, shape=layout.dims)
    if layout.kind == "vector":
        return ti.Vector.field(layout.vec_dim, dtype, shape=layout.dims)
    return ti.Matrix.field(layout.mat_dim, layout.mat_dim, dtype, shape=layout.dims)


def _flat(f):
    return f.to_numpy().reshape(-1).astype(np.float64)


def _put(f, v):
    f.from_numpy(np.asarray(v).reshape(f.shape + f.to_numpy().shape[len(f.shape) :]))


def _operator(M, x_like):
    """Host operator ``y = M x`` on fields (the test's 'supplied operator')."""

    def apply(y, x):
        _put(y, (M @ _flat(x)).astype(y.to_numpy().dtype))

    return apply


def _rel(x, ref):
    return np.linalg.norm(x - ref) / np.linalg.norm(ref)


def _scalar1d(n):
    return LayoutSpec(ndim=1, dims=(n,), kind="scalar")


def _setup(M, layout=None, dtype=ti.f64, **kw):
    n = M.shape[0]
    layout = layout or _scalar1d(n)
    A = _csr(M, kw.pop("pat", None))
    solver = SparseDirectSolver(layout, dtype, csr_provider=lambda: A, **kw)
    b, x = _field(layout, dtype), _field(layout, dtype)
    if solver.residual_check == "operator":  # the default
        solver.set_operator(_operator(M, x))
    return solver, b, x


@pytest.mark.parametrize("kind", ["spd", "indefinite", "unsymmetric"])
def test_matches_dense_solve(kind):
    n = 80
    pat = _pattern(n, 0.06, 1)
    if kind == "spd":
        G = _values(pat, 2)
        M = np.where(pat, G @ G.T, 0.0) + n * np.eye(n)
        M = 0.5 * (M + M.T)
    elif kind == "indefinite":
        M = _values(pat, 3, symmetric=True)
    else:
        M = _values(pat, 4, shift=3.0)
    if kind == "indefinite":
        eig = np.linalg.eigvalsh(M)
        assert (eig < 0).sum() >= 3 and (eig > 0).sum() >= 3
    solver, b, x = _setup(M)
    rhs = np.random.default_rng(5).standard_normal(n)
    _put(b, rhs)
    info, iters, res = solver.solve(b, x)
    assert (info, iters) == (0, 1)
    assert _rel(_flat(x), np.linalg.solve(M, rhs)) < RTOL64
    assert res <= 1e-8 * np.linalg.norm(rhs)
    assert solver.last_solve_diagnostics["residual_check"] == "operator"
    assert solver.last_solve_certified is True


def test_refactorisation_with_new_values_reuses_the_analysis():
    n = 70
    pat = _pattern(n, 0.08, 7)
    state = {"M": _values(pat, 8, shift=2.0)}
    solver = SparseDirectSolver(
        _scalar1d(n), csr_provider=lambda: _csr(state["M"], pat), residual_check="matrix"
    )
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    rhs = np.random.default_rng(9).standard_normal(n)
    _put(b, rhs)
    for k in range(6):
        M = _values(pat, 20 + k, symmetric=k % 2 == 0)
        if k == 3:  # stored entries passing through zero keep the pattern
            M[pat & (np.arange(n)[:, None] != np.arange(n)[None, :])] *= np.where(
                np.random.default_rng(k).random(pat.sum() - n) < 0.3, 0.0, 1.0
            )
        state["M"] = M
        assert solver.factorize()
        assert solver.solve(b, x)[0] == 0
        assert _rel(_flat(x), np.linalg.solve(M, rhs)) < RTOL64
    assert solver.n_analyses == 1
    assert solver.n_factorizations == 6


def test_repeated_right_hand_sides_on_one_factorisation():
    n = 60
    M = _values(_pattern(n, 0.1, 11), 12, symmetric=True)
    solver, b, x = _setup(M)
    rng = np.random.default_rng(13)
    for _ in range(5):
        rhs = rng.standard_normal(n)
        _put(b, rhs)
        assert solver.solve(b, x)[0] == 0
        assert _rel(_flat(x), np.linalg.solve(M, rhs)) < RTOL64
    assert solver.n_factorizations == 1 and solver.n_solves == 5


def test_near_singular_status_matches_the_residual_of_the_stored_x():
    """Whatever LU returns for a near-singular matrix, success means a small true residual."""
    n = 30
    rng = np.random.default_rng(14)
    U, S, Vt = np.linalg.svd(rng.standard_normal((n, n)))
    S[-1] = 1e-15 * S[0]
    M = (U * S) @ Vt
    solver, b, x = _setup(M, pat=np.ones((n, n), dtype=bool))
    rhs = rng.standard_normal(n)
    _put(b, rhs)
    info, iters, res = solver.solve(b, x, rtol=1e-10, atol=0.0)
    if _cudss(solver) and info == sd.DIRECT_NO_SOLUTION:
        # cuDSS may report the factorisation singular (status 19): no solution, not certified.
        assert iters == 0 and not solver.last_solve_certified
        return
    assert iters == 1 and info in (0, sd.DIRECT_UNCERTIFIED)
    true_res = np.linalg.norm(rhs - M @ _flat(x))
    assert res == pytest.approx(true_res, rel=1e-6, abs=1e-12)
    threshold = 1e-10 * np.linalg.norm(rhs)
    assert (info == 0) == (true_res <= threshold * (1 + 1e-9))
    assert solver.last_solve_certified == (info == 0)


def test_singular_factorisation_fails_cleanly_and_recovers():
    n = 40
    pat = _pattern(n, 0.1, 15)
    M = _values(pat, 16, shift=3.0)
    Ms = M.copy()
    Ms[7, :] = 0.0
    state = {"M": Ms}
    solver = SparseDirectSolver(
        _scalar1d(n), csr_provider=lambda: _csr(state["M"], pat), residual_check="matrix"
    )
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    rhs = np.random.default_rng(17).standard_normal(n)
    _put(b, rhs)
    _put(x, np.full(n, 42.0))
    if _cudss(solver):
        _assert_singular_not_certified(solver, b, x)
    else:
        assert solver.factorize() is False
        assert not solver.is_factorized
        info, iters, res = solver.solve(b, x)
        assert (info, iters) == (2, 0) and np.isnan(res)
        assert np.all(_flat(x) == 42.0)  # untouched
    state["M"] = M
    assert solver.factorize()
    assert solver.solve(b, x)[0] == 0
    assert _rel(_flat(x), np.linalg.solve(M, rhs)) < RTOL64


def test_non_finite_values_fail_the_factorisation():
    n = 20
    M = _values(_pattern(n, 0.2, 18), 19, shift=3.0)
    M[3, 3] = np.nan
    solver, b, x = _setup(M)
    assert solver.factorize() is False
    assert solver.solve(b, x)[0] == 2


def test_residual_check_catches_a_stale_matrix():
    n = 50
    pat = _pattern(n, 0.1, 21)
    M_old = _values(pat, 22, shift=2.0)
    M_new = _values(pat, 23, shift=2.0)
    solver, b, x = _setup(M_old)
    _put(b, np.random.default_rng(24).standard_normal(n))
    assert solver.factorize()
    solver.set_operator(_operator(M_new, x))  # the caller's operator moved on
    info, _, res = solver.solve(b, x)
    assert info == sd.DIRECT_UNCERTIFIED
    assert solver.last_solve_diagnostics["residual_check"] == "operator"
    assert res > solver.last_solve_diagnostics["threshold"]
    solver.set_operator(_operator(M_old, x))
    assert solver.solve(b, x)[0] == 0
    # The matrix check cannot see staleness (documented): it certifies the factorised CSR.
    matrix_only = SparseDirectSolver(
        _scalar1d(n), csr_provider=lambda: _csr(M_old, pat), residual_check="matrix"
    )
    matrix_only.set_operator(_operator(M_new, x))
    assert matrix_only.solve(b, x)[0] == 0


def test_residual_check_none_trusts_the_factorisation():
    n = 30
    M = _values(_pattern(n, 0.1, 25), 26, shift=3.0)
    solver, b, x = _setup(M, residual_check="none")
    rhs = np.random.default_rng(27).standard_normal(n)
    _put(b, rhs)
    info, iters, res = solver.solve(b, x)
    assert (info, iters) == (0, 1) and np.isnan(res)
    assert _rel(_flat(x), np.linalg.solve(M, rhs)) < RTOL64


def test_operator_check_requires_an_operator():
    n = 10
    M = _values(_pattern(n, 0.3, 28), 29, shift=3.0)
    solver = SparseDirectSolver(_scalar1d(n), csr_provider=lambda: _csr(M))
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    with pytest.raises(RuntimeError, match="set_operator"):
        solver.solve(b, x)


def test_f32_off_the_cpu_is_refused_by_name():
    """No f32 backend off the CPU: the engine solve is f64 only, Taichi's CUDA solver unused."""
    if sd._current_arch() in sd._cpu_archs():
        pytest.skip("checks a non-CPU program (TI_ARCH)")
    with pytest.raises(sd.SparseDirectUnsupported, match="f32"):
        SparseDirectSolver(_scalar1d(4), ti.f32)


def test_f32(cpu_program):
    n = 60
    M = _values(_pattern(n, 0.1, 30), 31, symmetric=True, shift=0.5)
    solver, b, x = _setup(M, dtype=ti.f32)
    rhs = np.random.default_rng(32).standard_normal(n)
    _put(b, rhs.astype(np.float32))
    info, iters, _ = solver.solve(b, x, rtol=1e-4, atol=0.0)
    assert (info, iters) == (0, 1)
    assert x.dtype == ti.f32
    cond = np.linalg.cond(M)
    assert _rel(_flat(x), np.linalg.solve(M, rhs)) < 1e-6 * cond


@pytest.mark.parametrize(
    "layout",
    [
        LayoutSpec(ndim=1, dims=(25,), kind="vector", vec_dim=3),
        LayoutSpec(ndim=2, dims=(6, 5), kind="vector", vec_dim=2),
        LayoutSpec(ndim=2, dims=(7, 6), kind="scalar"),
        LayoutSpec(ndim=1, dims=(9,), kind="matrix", mat_dim=2),
    ],
    ids=["vec1d", "vec2d", "scalar2d", "mat1d"],
)
def test_layouts_follow_point_major_dof_order(layout):
    n = layout.total_dof()
    M = _values(_pattern(n, 0.08, 33), 34, symmetric=True, shift=1.0)
    solver, b, x = _setup(M, layout=layout)
    solver.set_operator(_operator(M, x))
    rhs = np.random.default_rng(35).standard_normal(n)
    _put(b, rhs)
    assert solver.solve(b, x)[0] == 0
    # DOF k = point * ncomp + component, point row-major: the field's own NumPy order.
    assert _rel(_flat(x), np.linalg.solve(M, rhs)) < RTOL64


def test_dirichlet_identity_rows_as_delivered():
    nnodes, dim = 20, 3
    n = nnodes * dim
    pat = _pattern(n, 0.1, 36)
    M = _values(pat, 37, symmetric=True, shift=4.0)
    rows, cols = np.nonzero(pat)
    held = np.zeros(n, dtype=bool)
    held[[0, 1, 2, 31, 59]] = True
    r, c, v = constrain_coo(rows, cols, M[rows, cols], held)
    A = NpCSR((v, (r, c)), shape=(n, n))
    layout = LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=dim)
    solver = SparseDirectSolver(layout, csr_provider=lambda: A, residual_check="matrix")
    b, x = _field(layout, ti.f64), _field(layout, ti.f64)
    rhs = np.random.default_rng(38).standard_normal(n)
    _put(b, rhs)
    assert solver.solve(b, x)[0] == 0
    sol = _flat(x)
    assert np.allclose(sol[held], rhs[held], rtol=0, atol=1e-14)
    assert _rel(sol, np.linalg.solve(A.toarray(), rhs)) < RTOL64


def test_revision_gating_and_invalidate():
    n = 20
    pat = _pattern(n, 0.2, 39)
    state = {"rev": 0, "pulls": 0}
    M = _values(pat, 40, shift=3.0)

    def provider():
        state["pulls"] += 1
        return _csr(M, pat)

    solver = SparseDirectSolver(
        _scalar1d(n), csr_provider=provider, revision_provider=lambda: state["rev"]
    )
    solver.assemble()
    solver.assemble()
    assert (state["pulls"], solver.n_skipped) == (1, 1)
    state["rev"] = 1
    solver.assemble()
    assert state["pulls"] == 2
    solver.invalidate()
    solver.assemble()
    assert state["pulls"] == 3 and solver.n_factorizations == 3


def test_pattern_change_is_refused_until_release():
    n = 30
    pat = _pattern(n, 0.1, 41)
    M = _values(pat, 42, shift=3.0)
    solver = SparseDirectSolver(_scalar1d(n))
    assert solver.factorize(_csr(M, pat))
    pat2 = pat.copy()
    pat2[0, n - 1] = pat2[n - 1, 0] = not pat[0, n - 1]
    M2 = _values(pat2, 43, shift=3.0)
    with pytest.raises(ValueError, match="pattern changed"):
        solver.factorize(_csr(M2, pat2))
    solver.release()
    assert solver.factorize(_csr(M2, pat2)) and solver.n_analyses == 2


def _cuda_without_the_engine(monkeypatch):
    """A CUDA arch where the engine does not provide sparse.direct_solver: "auto" refuses.

    (With the operation, "auto" takes the engine backend; see test_sparse_direct_engine.py.)
    """
    monkeypatch.setattr(sd, "_current_arch", lambda: ti.cuda)
    monkeypatch.setattr(sd._nw_engine, "supports", lambda *a, **k: False)


def test_refusals_by_name(monkeypatch):
    layout = _scalar1d(4)
    with pytest.raises(RuntimeError, match="no matrix"):
        SparseDirectSolver(layout).factorize()
    with pytest.raises(RuntimeError, match="no matrix"):
        SparseDirectSolver(layout, residual_check="matrix").solve(
            _field(layout, ti.f64), _field(layout, ti.f64)
        )
    with pytest.raises(ValueError, match="square"):
        SparseDirectSolver(layout).factorize(NpCSR(np.ones((4, 3))))
    with pytest.raises(ValueError, match="layout has 4 DOFs"):
        SparseDirectSolver(layout).factorize(NpCSR(np.eye(5)))

    class TwoRanks:
        def world_size(self):
            return 2

    with pytest.raises(DistributedReductionsUnsupported, match="whole matrix on one rank"):
        SparseDirectSolver(layout, reductions=TwoRanks())
    with pytest.raises(DistributedReductionsUnsupported, match="CollectiveSpace"):
        SparseDirectSolver(layout, space=object())
    with pytest.raises(ValueError, match="residual_check"):
        SparseDirectSolver(layout, residual_check="sometimes")
    with pytest.raises(ValueError, match="backend"):
        SparseDirectSolver(layout, backend="cudss")

    _cuda_without_the_engine(monkeypatch)
    with pytest.raises(SparseDirectUnsupported, match="CPU only"):
        SparseDirectSolver(layout)
    with pytest.raises(SparseDirectUnsupported, match="CPU only"):
        sd.TaichiLUBackend(ti.f64)


def test_scipy_csr_from_the_provider():
    sp = pytest.importorskip("scipy.sparse")
    n = 40
    M = _values(_pattern(n, 0.1, 44), 45, shift=2.0)
    A = sp.csr_matrix(M)
    solver = SparseDirectSolver(_scalar1d(n), csr_provider=lambda: A, residual_check="matrix")
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    rhs = np.random.default_rng(46).standard_normal(n)
    _put(b, rhs)
    assert solver.solve(b, x)[0] == 0
    assert _rel(_flat(x), np.linalg.solve(M, rhs)) < RTOL64


# ---------------------------------------------------------------- review 1 regressions
# R1..R7 are the rows of the first external review; each test failed on fe53fb746.


def _eye_solver(n=6, scale=1.0, **kw):
    state = {"M": scale * np.eye(n), "rev": 0, "raise": None}

    def provider():
        if state["raise"] is not None:
            raise state["raise"]
        return _csr(state["M"], np.eye(n, dtype=bool))

    kw.setdefault("residual_check", "matrix")
    solver = SparseDirectSolver(_scalar1d(n), csr_provider=provider, **kw)
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    b.fill(1.0)
    return solver, b, x, state


def test_r1_new_provider_is_used_by_the_next_solve():
    n = 6
    solver, b, x, _ = _eye_solver(n)
    assert solver.factorize()
    solver.set_csr_provider(lambda: _csr(2.0 * np.eye(n)))
    info, _, _ = solver.solve(b, x)
    assert info == 0
    assert np.allclose(_flat(x), 0.5)


def test_r1_invalidate_refreshes_on_the_next_solve():
    solver, b, x, state = _eye_solver()
    assert solver.factorize()
    state["M"] = 4.0 * np.eye(6)
    solver.invalidate()
    assert solver.solve(b, x)[0] == 0
    assert np.allclose(_flat(x), 0.25)


def test_r1_changed_revision_refreshes_on_solve_and_gives_the_new_answer():
    n = 40
    pat = _pattern(n, 0.1, 50)
    state = {"rev": 0, "M": _values(pat, 51, shift=3.0)}
    solver = SparseDirectSolver(
        _scalar1d(n),
        csr_provider=lambda: _csr(state["M"], pat),
        revision_provider=lambda: state["rev"],
        residual_check="matrix",
    )
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    rhs = np.random.default_rng(52).standard_normal(n)
    _put(b, rhs)
    assert solver.solve(b, x)[0] == 0
    assert _rel(_flat(x), np.linalg.solve(state["M"], rhs)) < RTOL64
    state["M"] = _values(pat, 53, symmetric=True)
    state["rev"] = 1
    assert solver.solve(b, x)[0] == 0  # no explicit factorize: the revision moved
    assert _rel(_flat(x), np.linalg.solve(state["M"], rhs)) < RTOL64
    assert solver.n_factorizations == 2
    assert solver.solve(b, x)[0] == 0  # same revision: factors reused
    assert solver.n_factorizations == 2


@pytest.mark.parametrize("failure", ["provider", "pattern", "revision", "backend"])
def test_r2_failed_refresh_after_a_good_factorisation_blocks_the_old_factors(cpu_program, failure):
    n = 6
    calls = {"n": 0}

    class FlakyLU(sd.TaichiLUBackend):
        fail = False

        def factorize(self, data):
            if self.fail:
                raise MemoryError("backend out of memory")
            return super().factorize(data)

    backend = FlakyLU(ti.f64)
    state = {"M": np.eye(n), "rev": 0, "raise": None, "pat": np.eye(n, dtype=bool)}

    def provider():
        if state["raise"] is not None:
            raise state["raise"]
        return _csr(state["M"], state["pat"])

    def revision():
        calls["n"] += 1
        if failure == "revision" and state["raise"] is not None:
            raise state["raise"]
        return state["rev"]

    solver = SparseDirectSolver(
        _scalar1d(n),
        csr_provider=provider,
        revision_provider=revision,
        backend=backend,
        residual_check="matrix",
    )
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    b.fill(1.0)
    assert solver.factorize()
    state["M"] = 2.0 * np.eye(n)
    state["rev"] = 1
    if failure in ("provider", "revision"):
        state["raise"] = RuntimeError("assembly failed")
        expected = RuntimeError
    elif failure == "pattern":
        state["pat"] = np.ones((n, n), dtype=bool)
        expected = ValueError
    else:
        backend.fail = True
        expected = MemoryError
    with pytest.raises(expected):
        solver.factorize()
    assert not solver.is_factorized
    # The previous (identity) factors must never certify a solve now.
    with pytest.raises(expected):
        solver.solve(b, x)
    state["raise"] = None
    state["pat"] = np.eye(n, dtype=bool)
    backend.fail = False
    assert solver.solve(b, x)[0] == 0
    assert np.allclose(_flat(x), 0.5)


@pytest.mark.parametrize(
    "case",
    ["x_f32", "b_f32", "b_short", "x_vec_dim", "scalar_for_vector"],
)
def test_r3_fields_are_validated_before_gathering(case):
    layout = LayoutSpec(ndim=1, dims=(4,), kind="vector", vec_dim=2)
    solver = SparseDirectSolver(
        layout, csr_provider=lambda: NpCSR(np.eye(8)), residual_check="matrix"
    )
    b = ti.Vector.field(2, ti.f64, shape=(4,))
    x = ti.Vector.field(2, ti.f64, shape=(4,))
    if case == "x_f32":
        x = ti.Vector.field(2, ti.f32, shape=(4,))
    elif case == "b_f32":
        b = ti.Vector.field(2, ti.f32, shape=(4,))
    elif case == "b_short":
        b = ti.Vector.field(2, ti.f64, shape=(3,))
    elif case == "x_vec_dim":
        x = ti.Vector.field(3, ti.f64, shape=(4,))
    else:
        x = ti.field(ti.f64, shape=(4,))
    b.fill(1e40)
    with pytest.raises(ValueError, match="field"):
        solver.solve(b, x)


def test_r3_matrix_check_certifies_the_stored_x():
    """The matrix check reads the caller's fields back, not the backend's buffers."""
    n = 5

    solver, b, x, _ = _eye_solver(n, scale=1.0)
    rhs = np.arange(1.0, n + 1)
    _put(b, rhs)
    original = sd._scatter

    def spoiling_scatter(f, src, kind):
        original(f, src, kind)
        f[0] = 1e6  # what is stored differs from the backend's answer

    sd._scatter = spoiling_scatter
    # On the engine's field operand route (capability 49) no scatter runs: the engine writes
    # x itself, so the stored value is spoiled right after that instead.
    solve_fields = solver.backend.solve_fields

    def spoiling_solve_fields(bf, xf):
        ran = solve_fields(bf, xf)
        if ran:
            xf[0] = 1e6
        return ran

    solver.backend.solve_fields = spoiling_solve_fields
    try:
        info, _, res = solver.solve(b, x)
    finally:
        sd._scatter = original
    assert info == sd.DIRECT_UNCERTIFIED
    assert res > 1e5


def test_r4_failed_certification_is_not_an_iteration_cap(cpu_program):
    n = 20

    class Wrong(sd.TaichiLUBackend):
        def solve(self):
            out = super().solve()
            out.from_numpy(1.5 * out.to_numpy())
            return out

    M = _values(_pattern(n, 0.2, 54), 55, shift=3.0)
    solver = SparseDirectSolver(_scalar1d(n), csr_provider=lambda: _csr(M), backend=Wrong(ti.f64))
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    _put(b, np.random.default_rng(56).standard_normal(n))
    solver.set_operator(_operator(M, x))
    info, iters, _ = solver.solve(b, x)
    assert info == sd.DIRECT_UNCERTIFIED and info != 1 and iters == 1
    assert solver.last_solve_certified is False


def test_r4_default_check_is_the_operator_and_none_is_not_certified():
    n = 6
    solver = SparseDirectSolver(_scalar1d(n), csr_provider=lambda: NpCSR(np.eye(n)))
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    b.fill(1.0)
    with pytest.raises(RuntimeError, match="set_operator"):
        solver.solve(b, x)  # no silent fallback to the matrix check
    solver.residual_check = "none"
    assert solver.solve(b, x)[0] == 0
    assert solver.last_solve_certified is False
    solver.set_operator(_operator(np.eye(n), x))
    solver.residual_check = "operator"
    assert solver.solve(b, x)[0] == 0
    assert solver.last_solve_certified is True


def test_r5_values_that_overflow_the_factorisation_precision_fail_it(cpu_program):
    n = 4
    M = np.eye(n)
    M[0, 0] = 1e40  # finite in f64, infinite in f32
    solver = SparseDirectSolver(
        _scalar1d(n), ti.f32, csr_provider=lambda: NpCSR(M), residual_check="matrix"
    )
    assert solver.factorize() is False


def test_r5_non_finite_rhs_never_reaches_the_native_solve(cpu_program):
    n = 6
    calls = {"solve": 0}

    class Counting(sd.TaichiLUBackend):
        def solve(self):
            calls["solve"] += 1
            return super().solve()

    solver = SparseDirectSolver(
        _scalar1d(n),
        csr_provider=lambda: NpCSR(np.eye(n)),
        backend=Counting(ti.f64),
        residual_check="matrix",
    )
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    rhs = np.ones(n)
    rhs[2] = np.nan
    _put(b, rhs)
    info, iters, _ = solver.solve(b, x)
    assert info == 2 and iters == 0
    assert calls["solve"] == 0


def test_r6_matrix_check_uses_a_snapshot_of_the_factorised_csr():
    n = 8
    A = NpCSR(np.eye(n) * 2.0)
    solver = SparseDirectSolver(_scalar1d(n), csr_provider=lambda: A, residual_check="matrix")
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    b.fill(1.0)
    assert solver.factorize()
    A.data *= 3.0  # the assembler reuses its buffer in place
    info, _, res = solver.solve(b, x)
    assert info == 0 and res < 1e-14  # certified against the matrix that was factorised
    assert np.allclose(_flat(x), 0.5)


def test_r7_injected_backend_decides_the_arch(monkeypatch):
    layout = _scalar1d(4)

    class AnyArch(sd.SparseDirectBackend):
        name = "test_any_arch"

    _cuda_without_the_engine(monkeypatch)
    solver = SparseDirectSolver(layout, backend=AnyArch())
    assert solver.backend.name == "test_any_arch"
    with pytest.raises(SparseDirectUnsupported, match="CPU only"):
        SparseDirectSolver(layout)


def test_r7_a_new_taichi_runtime_is_refused_before_cached_resources(taichi_suite_init):
    n = 6
    solver = SparseDirectSolver(
        _scalar1d(n), csr_provider=lambda: NpCSR(np.eye(n)), residual_check="matrix"
    )
    assert solver.factorize()
    taichi_suite_init()  # same arch, new runtime
    b, x = _field(_scalar1d(n), ti.f64), _field(_scalar1d(n), ti.f64)
    b.fill(1.0)
    with pytest.raises(RuntimeError, match="runtime"):
        solver.solve(b, x)
    with pytest.raises(RuntimeError, match="runtime"):
        solver.factorize()


def test_good_then_singular_then_solve():
    n = 6
    solver, b, x, state = _eye_solver(n)
    assert solver.solve(b, x)[0] == 0
    state["M"] = np.diag([1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    solver.invalidate()
    if _cudss(solver):
        _assert_singular_not_certified(solver, b, x)
        return
    assert solver.factorize() is False
    x.fill(42.0)
    info, iters, res = solver.solve(b, x)
    assert (info, iters) == (2, 0) and np.isnan(res)
    assert np.all(_flat(x) == 42.0)


def test_zero_diagonal_needs_pivoting():
    M = np.array([[0.0, 1.0], [1.0, 0.0]])
    solver = SparseDirectSolver(
        _scalar1d(2), csr_provider=lambda: _csr(M, np.ones((2, 2), dtype=bool))
    )
    b, x = _field(_scalar1d(2), ti.f64), _field(_scalar1d(2), ti.f64)
    _put(b, np.array([3.0, 7.0]))
    solver.set_operator(_operator(M, x))
    assert solver.solve(b, x)[0] == 0
    assert np.allclose(_flat(x), [7.0, 3.0], rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    ("default_fp", "dtype"),
    [(ti.f32, ti.f64), (ti.f64, ti.f32), (ti.f32, ti.f32)],
    ids=["f64_fields_default_f32", "f32_fields_default_f64", "f32_fields_default_f32"],
)
def test_field_dtype_independent_of_default_fp(taichi_suite_init, monkeypatch, default_fp, dtype):
    if dtype == ti.f32 and sd._current_arch() not in sd._cpu_archs():
        # f32 runs on the Taichi LU only (refused off the CPU, see above).
        monkeypatch.delenv("TI_ARCH", raising=False)
        taichi_suite_init(default_fp=default_fp, arch=ti.cpu)
    else:
        taichi_suite_init(default_fp=default_fp)
    n = 30
    M = _values(_pattern(n, 0.15, 57), 58, symmetric=True, shift=2.0)
    solver, b, x = _setup(M, dtype=dtype)
    solver.set_operator(_operator(M, x))
    rhs = np.random.default_rng(59).standard_normal(n)
    _put(b, rhs.astype(np.float64 if dtype == ti.f64 else np.float32))
    tol = 1e-10 if dtype == ti.f64 else 1e-4
    info, _, res = solver.solve(b, x, rtol=tol, atol=0.0)
    assert info == 0 and solver.last_solve_certified
    assert res <= tol * np.linalg.norm(rhs) * 1.01
    assert x.dtype == dtype and solver.backend.dtype == dtype
    stored = _flat(x)
    assert np.linalg.norm(rhs - M @ stored) <= 10 * tol * np.linalg.norm(rhs)
    assert _rel(stored, np.linalg.solve(M, rhs)) < (1e-9 if dtype == ti.f64 else 1e-3)


# Second review (H3): aliased right-hand side and solution; is_factorized after invalidation.


@pytest.mark.parametrize("check", ["operator", "matrix"])
def test_aliased_rhs_and_solution_are_refused_before_anything_runs(check):
    """``solve(b, b)`` would scatter over ``b`` and then certify ``x`` against itself: with
    factors of 2I, the operator I and ``b = 2`` the stale ``x = 1`` passed the check."""
    n = 6
    solver, b, _, _ = _eye_solver(n, scale=2.0, residual_check=check)
    if check == "operator":
        solver.set_operator(_operator(np.eye(n), b))
    assert solver.factorize()
    b.fill(2.0)
    solves, factorizations = solver.n_solves, solver.n_factorizations
    with pytest.raises(ValueError, match="alias"):
        solver.solve(b, b)
    assert np.array_equal(_flat(b), np.full(n, 2.0))
    assert (solver.n_solves, solver.n_factorizations) == (solves, factorizations)
    assert not solver.last_solve_certified


def test_is_factorized_is_false_once_the_factors_are_out_of_date():
    n = 6
    solver, b, x, _ = _eye_solver(n)
    assert solver.factorize() and solver.is_factorized
    solver.invalidate()
    assert not solver.is_factorized
    assert solver.factorize() and solver.is_factorized
    solver.set_csr_provider(lambda: _csr(2.0 * np.eye(n)))
    assert not solver.is_factorized
    assert solver.solve(b, x)[0] == 0 and solver.is_factorized
    assert np.allclose(_flat(x), 0.5)
