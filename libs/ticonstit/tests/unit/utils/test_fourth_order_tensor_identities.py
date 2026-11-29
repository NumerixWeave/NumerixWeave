"""``tensor_spectral`` fourth-order identity tensors, dyads, R4 composition and
the R4 <-> Voigt6 projection (GooseFFT layout, CPU f64)."""

import gc

import numpy as np
import pytest
import taichi as ti

# Oracle: the production Voigt projection we must match byte-for-byte.
from ticonstit.HyperElastic import _tensor4_to_voigt
from ticonstit.utils.math_utils import R4_contract_R2, R4_ijkl_R4_ijpq
from ticonstit.utils.tensor_spectral import (
    I4,
    II,
    I4rt,
    I4s,
    dyad11,
    dyad22,
    r4_to_voigt6,
    voigt6_to_r4,
)

TOL = 1e-13  # CPU f64; these are exact integer/half-integer constructions


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    """Initialize Taichi (CPU f64) and allocate the read-back fields.

    Fields must be created *after* ti.init(), so they are allocated here (the
    kernels below reference these module globals, which Taichi resolves lazily
    on first call — after this fixture has run).
    """
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _r4_field, _mat3_field, _mat6_field, _A_in, _M_in
    _r4_field = ti.field(ti.f64, shape=81)
    _mat3_field = ti.field(ti.f64, shape=(3, 3))
    _mat6_field = ti.field(ti.f64, shape=(6, 6))
    _A_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _M_in = ti.field(ti.f64, shape=(6, 6))
    yield
    gc.collect()
    ti.reset()


# ---------------------------------------------------------------------------
# numpy oracles
# ---------------------------------------------------------------------------


def _flat_idx(i, j, k, l):
    """Flat R4 index for element ijkl (i*27 + j*9 + k*3 + l)."""
    return i * 27 + j * 9 + k * 3 + l


def _r4_to_dense(vec81):
    """Reshape an 81-vector R4 into a dense 3x3x3x3 numpy array."""
    return np.asarray(vec81, dtype=float).reshape(3, 3, 3, 3)


def _np_I4():
    C = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    C[i, j, k, l] = float((i == l) and (j == k))
    return C


def _np_I4rt():
    C = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    C[i, j, k, l] = float((i == k) and (j == l))
    return C


def _np_II():
    C = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    C[i, j, k, l] = float((i == j) and (k == l))
    return C


# ---------------------------------------------------------------------------
# Taichi kernel harnesses
# ---------------------------------------------------------------------------

# Read-back fields are allocated in the init_taichi fixture (after ti.init()).
_r4_field = None
_mat3_field = None
_mat6_field = None
_A_in = None
_M_in = None


@ti.kernel
def _k_I4():
    C = I4()
    for n in range(81):
        _r4_field[n] = C[n]


@ti.kernel
def _k_I4rt():
    C = I4rt()
    for n in range(81):
        _r4_field[n] = C[n]


@ti.kernel
def _k_I4s():
    C = I4s()
    for n in range(81):
        _r4_field[n] = C[n]


@ti.kernel
def _k_II():
    C = II()
    for n in range(81):
        _r4_field[n] = C[n]


@ti.kernel
def _k_contract_I4():
    res = R4_contract_R2(I4(), _A_in[None])
    for i, j in ti.ndrange(3, 3):
        _mat3_field[i, j] = res[i, j]


@ti.kernel
def _k_contract_I4rt():
    res = R4_contract_R2(I4rt(), _A_in[None])
    for i, j in ti.ndrange(3, 3):
        _mat3_field[i, j] = res[i, j]


@ti.kernel
def _k_contract_I4s():
    res = R4_contract_R2(I4s(), _A_in[None])
    for i, j in ti.ndrange(3, 3):
        _mat3_field[i, j] = res[i, j]


@ti.kernel
def _k_contract_II():
    res = R4_contract_R2(II(), _A_in[None])
    for i, j in ti.ndrange(3, 3):
        _mat3_field[i, j] = res[i, j]


@ti.kernel
def _k_dyad22(B: ti.types.matrix(3, 3, ti.f64)):
    C = dyad22(_A_in[None], B)
    for n in range(81):
        _r4_field[n] = C[n]


@ti.kernel
def _k_dyad11(a: ti.types.vector(3, ti.f64), b: ti.types.vector(3, ti.f64)):
    C = dyad11(a, b)
    for i, j in ti.ndrange(3, 3):
        _mat3_field[i, j] = C[i, j]


@ti.kernel
def _k_compose_I4s_I4rt():
    # I4s : I4rt -> I4s   (I4rt is the right-identity for R4_ijkl_R4_ijpq).
    C = R4_ijkl_R4_ijpq(I4s(), I4rt())
    for n in range(81):
        _r4_field[n] = C[n]


@ti.kernel
def _k_compose_I4s_I4s():
    # I4s : I4s -> I4s   (the symmetriser is an idempotent projector).
    C = R4_ijkl_R4_ijpq(I4s(), I4s())
    for n in range(81):
        _r4_field[n] = C[n]


@ti.kernel
def _k_r4_to_voigt6_of_dyad22(B: ti.types.matrix(3, 3, ti.f64)):
    # dyad22(A, B) is minor-symmetric only if A and B are symmetric.
    M = r4_to_voigt6(dyad22(_A_in[None], B))
    for a, b in ti.ndrange(6, 6):
        _mat6_field[a, b] = M[a, b]


@ti.kernel
def _k_voigt6_roundtrip():
    # M (sym 6x6) -> R4 -> back to 6x6; store the recovered matrix.
    M = ti.types.matrix(6, 6, ti.f64)(0.0)
    for a, b in ti.ndrange(6, 6):
        M[a, b] = _M_in[a, b]
    out = r4_to_voigt6(voigt6_to_r4(M))
    for a, b in ti.ndrange(6, 6):
        _mat6_field[a, b] = out[a, b]


def _read_r4():
    return _r4_field.to_numpy()


def _read_mat3():
    return _mat3_field.to_numpy()


def _read_mat6():
    return _mat6_field.to_numpy()


# ---------------------------------------------------------------------------
# GooseFFT index-convention spot checks (exact stored layout)
# ---------------------------------------------------------------------------


@ti.data_oriented
class TestIndexConvention:
    """Stored R4 layout matches GooseFFT."""

    def test_I4_layout_delta_il_delta_jk(self):
        """I4_ijkl == delta_il * delta_jk on the full 81-vector."""
        _k_I4()
        got = _read_r4()
        want = _np_I4().reshape(81)
        np.testing.assert_allclose(got, want, atol=TOL)
        # Spot checks at the flat indices.
        assert got[_flat_idx(0, 1, 1, 0)] == pytest.approx(1.0)  # i=l=0, j=k=1
        assert got[_flat_idx(2, 0, 0, 2)] == pytest.approx(1.0)  # i=l=2, j=k=0
        assert got[_flat_idx(0, 0, 0, 0)] == pytest.approx(1.0)
        assert got[_flat_idx(0, 1, 0, 1)] == pytest.approx(0.0)  # this is I4rt

    def test_I4rt_layout_delta_ik_delta_jl(self):
        """I4rt_ijkl == delta_ik * delta_jl on the full 81-vector."""
        _k_I4rt()
        got = _read_r4()
        want = _np_I4rt().reshape(81)
        np.testing.assert_allclose(got, want, atol=TOL)
        assert got[_flat_idx(0, 1, 0, 1)] == pytest.approx(1.0)  # i=k=0, j=l=1
        assert got[_flat_idx(2, 0, 2, 0)] == pytest.approx(1.0)  # i=k=2, j=l=0
        assert got[_flat_idx(0, 1, 1, 0)] == pytest.approx(0.0)  # this is I4

    def test_II_layout_delta_ij_delta_kl(self):
        """II_ijkl == delta_ij * delta_kl on the full 81-vector."""
        _k_II()
        got = _read_r4()
        want = _np_II().reshape(81)
        np.testing.assert_allclose(got, want, atol=TOL)
        assert got[_flat_idx(0, 0, 1, 1)] == pytest.approx(1.0)
        assert got[_flat_idx(2, 2, 0, 0)] == pytest.approx(1.0)
        assert got[_flat_idx(0, 1, 0, 1)] == pytest.approx(0.0)

    def test_I4s_is_average_of_I4_and_I4rt(self):
        """I4s == (I4 + I4rt) / 2 on the full 81-vector."""
        _k_I4s()
        got = _read_r4()
        want = 0.5 * (_np_I4() + _np_I4rt()).reshape(81)
        np.testing.assert_allclose(got, want, atol=TOL)


# ---------------------------------------------------------------------------
# Contraction identities
# ---------------------------------------------------------------------------


@ti.data_oriented
class TestContractionIdentities:
    """Identity-tensor contractions through R4_contract_R2."""

    # A generic (non-symmetric) test tensor.
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=float)

    def _set_A(self, A):
        _A_in[None] = A

    def test_I4_contraction_is_transpose(self):
        """GooseFFT I4 contracts to the transpose under the last-pair contraction."""
        self._set_A(self.A)
        _k_contract_I4()
        np.testing.assert_allclose(_read_mat3(), self.A.T, atol=TOL)

    def test_I4rt_contraction_is_identity(self):
        """R4_contract_R2(I4rt, A) == A."""
        self._set_A(self.A)
        _k_contract_I4rt()
        np.testing.assert_allclose(_read_mat3(), self.A, atol=TOL)

    def test_I4s_contraction_is_sym(self):
        """R4_contract_R2(I4s, A) == 0.5 (A + A^T)."""
        self._set_A(self.A)
        _k_contract_I4s()
        np.testing.assert_allclose(_read_mat3(), 0.5 * (self.A + self.A.T), atol=TOL)

    def test_II_contraction_is_trace_times_identity(self):
        """R4_contract_R2(II, A) == tr(A) * I."""
        self._set_A(self.A)
        _k_contract_II()
        want = np.trace(self.A) * np.eye(3)
        np.testing.assert_allclose(_read_mat3(), want, atol=TOL)


# ---------------------------------------------------------------------------
# Dyad helpers
# ---------------------------------------------------------------------------


@ti.data_oriented
class TestDyads:
    """dyad22 / dyad11 emit the R4 / 3x3 layout."""

    def test_dyad22_layout(self):
        """dyad22(A, B)_ijkl == A_ij B_kl, in R4 flat layout."""
        A = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [5.0, 0.0, 6.0]])
        B = np.array([[7.0, 0.0, 8.0], [9.0, 1.0, 0.0], [0.0, 2.0, 3.0]])
        _A_in[None] = A
        _k_dyad22(ti.math.mat3(B))
        got = _r4_to_dense(_read_r4())
        want = np.einsum("ij,kl->ijkl", A, B)
        np.testing.assert_allclose(got, want, atol=TOL)

    def test_dyad11_layout(self):
        """dyad11(a, b)_ij == a_i b_j."""
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        _k_dyad11(ti.math.vec3(a), ti.math.vec3(b))
        np.testing.assert_allclose(_read_mat3(), np.outer(a, b), atol=TOL)


# ---------------------------------------------------------------------------
# Composition operator: R4_ijkl_R4_ijpq must preserve half-integer entries.
# ---------------------------------------------------------------------------


@ti.data_oriented
class TestComposition:
    """R4_ijkl_R4_ijpq (C_ijpq a_pqkl) keeps half-integer entries: composing the
    symmetriser I4s exercises the path an integer accumulator would truncate."""

    def test_compose_I4s_with_I4rt_is_I4s(self):
        """I4s : I4rt == I4s (I4rt is the right identity); the half-integer
        entries of I4s must survive the contraction intact."""
        _k_compose_I4s_I4rt()
        got = _read_r4()
        want = 0.5 * (_np_I4() + _np_I4rt()).reshape(81)
        np.testing.assert_allclose(got, want, atol=TOL)
        # The bug truncated 0.5 -> {0, 1}; assert the half-integer entry is exact.
        assert got[_flat_idx(0, 1, 0, 1)] == pytest.approx(0.5)
        assert got[_flat_idx(0, 1, 1, 0)] == pytest.approx(0.5)

    def test_compose_I4s_with_I4s_is_idempotent(self):
        """I4s : I4s == I4s (the symmetriser is an idempotent projector)."""
        _k_compose_I4s_I4s()
        got = _read_r4()
        want = 0.5 * (_np_I4() + _np_I4rt()).reshape(81)
        np.testing.assert_allclose(got, want, atol=TOL)


# ---------------------------------------------------------------------------
# R4 <-> Voigt6 projection
# ---------------------------------------------------------------------------


@ti.data_oriented
class TestVoigtProjection:
    """r4_to_voigt6 matches HyperElastic and round-trips with voigt6_to_r4."""

    def test_r4_to_voigt6_matches_hyperelastic_oracle(self):
        """r4_to_voigt6 of a minor-symmetric R4 equals _tensor4_to_voigt of the
        same dense 4-tensor (built in numpy)."""
        # Build a minor-symmetric 4-tensor C = dyad22(S, S) with S symmetric;
        # dyad22(S, S)_ijkl = S_ij S_kl is symmetric in ij and in kl.
        S = np.array([[2.0, 1.0, 0.5], [1.0, 3.0, -0.5], [0.5, -0.5, 4.0]])
        assert np.allclose(S, S.T)
        _A_in[None] = S
        _k_r4_to_voigt6_of_dyad22(ti.math.mat3(S))
        got = _read_mat6()

        C_dense = np.einsum("ij,kl->ijkl", S, S)  # minor-symmetric oracle 4-tensor
        want = _tensor4_to_voigt(C_dense)
        np.testing.assert_allclose(got, want, atol=TOL)

    def test_voigt6_to_r4_round_trip_on_symmetric(self):
        """r4_to_voigt6(voigt6_to_r4(M)) == M for any symmetric 6x6 M."""
        rng = np.random.default_rng(0xC0FFEE)
        Msym = rng.standard_normal((6, 6))
        Msym = 0.5 * (Msym + Msym.T)
        for a in range(6):
            for b in range(6):
                _M_in[a, b] = Msym[a, b]
        _k_voigt6_roundtrip()
        np.testing.assert_allclose(_read_mat6(), Msym, atol=1e-12)

    def test_voigt6_to_r4_yields_minor_symmetric_r4(self):
        """voigt6_to_r4(M) is minor-symmetric: C_ijkl == C_jikl == C_ijlk."""
        rng = np.random.default_rng(7)
        Msym = rng.standard_normal((6, 6))
        Msym = 0.5 * (Msym + Msym.T)
        for a in range(6):
            for b in range(6):
                _M_in[a, b] = Msym[a, b]

        @ti.kernel
        def _build():
            C = voigt6_to_r4(_load_M())
            for n in range(81):
                _r4_field[n] = C[n]

        @ti.func
        def _load_M():
            M = ti.types.matrix(6, 6, ti.f64)(0.0)
            for a, b in ti.ndrange(6, 6):
                M[a, b] = _M_in[a, b]
            return M

        _build()
        C = _r4_to_dense(_read_r4())
        np.testing.assert_allclose(C, np.swapaxes(C, 0, 1), atol=TOL)  # ij<->ji
        np.testing.assert_allclose(C, np.swapaxes(C, 2, 3), atol=TOL)  # kl<->lk
