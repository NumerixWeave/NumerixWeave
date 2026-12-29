"""The Taichi SpGEMM and Galerkin RAP: CSR products match dense references, and every coarse
operator of the hierarchy matches the frozen scipy RAP golden (values to rtol 1e-10,
patterns exactly) and is symmetric.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from tisolvers.linear.smoothed_aggregation import build_hierarchy
from tisolvers.linear.spgemm import galerkin_rap, spgemm_csr, spgemm_product

# ---------------------------------------------------------------------------
# Deterministic fixed operator (reproduce exactly the golden-capture builder)
# ---------------------------------------------------------------------------
_GOLD_N = 60  # fine DOFs of the _spd_1d operator the golden was captured on
_GOLD_MAX_COARSE = 6  # build_hierarchy stopping size used for the golden capture
_GOLD_THETA = 0.08
_GOLD_OMEGA_FACTOR = 4.0 / 3.0
_GOLD_MIN_COARSENING = 0.9
_GOLD_MAX_LEVELS = 25


def _spd_1d(n, contrast=8.0, seed=0):
    """Variable-coefficient 1-D Laplacian (SPD, tridiagonal), node-major scalar.

    A deterministic SPD operator that coarsens through several SA-AMG levels
    (deep enough to exercise the RAP down a 3-level hierarchy).  Reproduced here
    verbatim so the captured golden is regenerable from this file alone.
    """
    rng = np.random.default_rng(seed)
    k = 1.0 + contrast * np.abs(rng.standard_normal(n))
    rows, cols, vals = [], [], []
    for i in range(n):
        diag = 1.0e-3
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                kc = 0.5 * (k[i] + k[j])
                rows.append(i)
                cols.append(j)
                vals.append(-kc)
                diag += kc
        rows.append(i)
        cols.append(i)
        vals.append(diag)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    A = 0.5 * (A + A.T)
    A.sort_indices()
    return A.tocsr()


def _scipy_rap_golden_recipe(A, P):
    """The original scipy Galerkin recipe, reproduced for regeneration.

    ``R = P^T``; ``A_c = R @ (A @ P)``; symmetrise; ``eliminate_zeros``. ``galerkin_rap``
    keeps exact zeros, so the two patterns agree only on fixtures without exact
    cancellation, which random values do not produce.  This is
    the exact recipe the frozen golden below was captured from, kept so the
    golden is regenerable.  NOT used in the asserting tests (those compare the
    live SpGEMM path against the frozen literals).
    """
    R = P.T.tocsr()
    A_coarse = (R @ (A @ P)).tocsr()
    A_coarse.sort_indices()
    A_coarse = (0.5 * (A_coarse + A_coarse.T)).tocsr()
    A_coarse.eliminate_zeros()
    A_coarse.sort_indices()
    return A_coarse


# ---------------------------------------------------------------------------
# Frozen scipy RAP golden (captured pre-swap on _spd_1d(60), max_coarse=6).
# Each coarse level's sorted-CSR (indptr/indices/data); patterns asserted exact,
# values to rtol 1e-10.  See _regenerate_golden() to recapture.
# ---------------------------------------------------------------------------
_GOLD_NLEVELS = 3  # number of COARSE operators (levels[1:]) in the hierarchy

_GOLD_L1_SHAPE = (20, 20)
_GOLD_L1_INDPTR = [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47, 50, 53, 56, 58]
_GOLD_L1_INDICES = [
    0,
    1,
    0,
    1,
    2,
    1,
    2,
    3,
    2,
    3,
    4,
    3,
    4,
    5,
    4,
    5,
    6,
    5,
    6,
    7,
    6,
    7,
    8,
    7,
    8,
    9,
    8,
    9,
    10,
    9,
    10,
    11,
    10,
    11,
    12,
    11,
    12,
    13,
    12,
    13,
    14,
    13,
    14,
    15,
    14,
    15,
    16,
    15,
    16,
    17,
    16,
    17,
    18,
    17,
    18,
    19,
    18,
    19,
]
_GOLD_L1_DATA = [
    1.050346750529899,
    -1.0486688964722037,
    -1.0486688964722037,
    2.675990656722215,
    -1.6242142598282714,
    -1.6242142598282714,
    4.5399921380306,
    -2.9125427651445133,
    -2.9125427651445133,
    5.009319362828045,
    -2.093844536786083,
    -2.093844536786083,
    4.993440640655458,
    -2.896474756916257,
    -2.896474756916257,
    4.46279473136692,
    -1.5632877963954261,
    -1.5632877963954261,
    3.7155981102221447,
    -2.1494662385793815,
    -2.1494662385793815,
    4.28750471326417,
    -2.1348815404956767,
    -2.1348815404956767,
    3.93805168869047,
    -1.8003794644960585,
    -1.8003794644960585,
    3.5073745182610514,
    -1.7038646356135663,
    -1.7038646356135663,
    2.9185117658018958,
    -1.2115728081895298,
    -1.2115728081895298,
    2.5508359580339333,
    -1.3364253867252494,
    -1.3364253867252494,
    3.188397581612787,
    -1.849150130810224,
    -1.849150130810224,
    5.911109176259086,
    -4.058731393170063,
    -4.058731393170063,
    5.800172250760364,
    -1.7381968964891596,
    -1.7381968964891596,
    5.791263336661622,
    -4.050542489844965,
    -4.050542489844965,
    7.021136289386724,
    -2.967170771908613,
    -2.967170771908613,
    4.784750442541305,
    -1.8148540811948464,
    -1.8148540811948464,
    3.674253589326022,
    -1.856238262026096,
    -1.856238262026096,
    1.860163447438575,
]

_GOLD_L2_SHAPE = (7, 7)
_GOLD_L2_INDPTR = [0, 2, 5, 8, 11, 14, 17, 19]
_GOLD_L2_INDICES = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 6, 5, 6]
_GOLD_L2_DATA = [
    0.5460160657368693,
    -0.5420796962980567,
    -0.5420796962980567,
    1.2507778337194977,
    -0.698392677774383,
    -0.698392677774383,
    1.377939903132882,
    -0.6706922806266351,
    -0.6706922806266351,
    1.1426810536353003,
    -0.4629650566140934,
    -0.4629650566140934,
    1.2588526415869987,
    -0.7872829823153117,
    -0.7872829823153117,
    1.7024287509423337,
    -0.9053446363287561,
    -0.9053446363287561,
    0.914744652404988,
]

_GOLD_L3_SHAPE = (3, 3)
_GOLD_L3_INDPTR = [0, 2, 5, 7]
_GOLD_L3_INDICES = [0, 1, 0, 1, 2, 1, 2]
_GOLD_L3_DATA = [
    0.2173942940484624,
    -0.20401770414815945,
    -0.20401770414815945,
    0.45005427204836634,
    -0.2190929510890467,
    -0.2190929510890467,
    0.23810528287440796,
]

_GOLDS = [
    (_GOLD_L1_SHAPE, _GOLD_L1_INDPTR, _GOLD_L1_INDICES, _GOLD_L1_DATA),
    (_GOLD_L2_SHAPE, _GOLD_L2_INDPTR, _GOLD_L2_INDICES, _GOLD_L2_DATA),
    (_GOLD_L3_SHAPE, _GOLD_L3_INDPTR, _GOLD_L3_INDICES, _GOLD_L3_DATA),
]


def _build_golden_hierarchy():
    """Live hierarchy via the SpGEMM-backed ``build_hierarchy`` on ``_spd_1d``."""
    A1 = _spd_1d(_GOLD_N)
    return build_hierarchy(
        A1,
        theta=_GOLD_THETA,
        omega_factor=_GOLD_OMEGA_FACTOR,
        max_coarse=_GOLD_MAX_COARSE,
        max_levels=_GOLD_MAX_LEVELS,
        min_coarsening=_GOLD_MIN_COARSENING,
        block_size=1,
    )


def _regenerate_golden():  # pragma: no cover - developer helper, not a test
    """Recapture the frozen golden from the original scipy RAP recipe.

    Call this helper after a deliberate change to the deterministic builder.  Prints the literal arrays to paste above.
    """
    from tisolvers.linear.smoothed_aggregation import (
        aggregate,
        smooth_prolongator,
        strength_of_connection,
        tentative_prolongator,
    )

    A = _spd_1d(_GOLD_N).tocsr().copy()
    A.sort_indices()
    ops = []
    while True:
        n = A.shape[0]
        if n <= _GOLD_MAX_COARSE or len(ops) >= _GOLD_MAX_LEVELS - 1:
            break
        S = strength_of_connection(A, _GOLD_THETA)
        agg = aggregate(S)
        T = tentative_prolongator(agg)
        n_coarse = T.shape[1]
        if n_coarse >= int(_GOLD_MIN_COARSENING * n) or n_coarse <= 1:
            break
        P = smooth_prolongator(A, S, T, _GOLD_OMEGA_FACTOR, block_size=1)
        A = _scipy_rap_golden_recipe(A, P)
        ops.append(A)
    for li, Ac in enumerate(ops, start=1):
        Ac = Ac.tocsr()
        Ac.sort_indices()
        print(f"_GOLD_L{li}_SHAPE = {tuple(int(s) for s in Ac.shape)}")
        print(f"_GOLD_L{li}_INDPTR = {Ac.indptr.tolist()!r}")
        print(f"_GOLD_L{li}_INDICES = {Ac.indices.tolist()!r}")
        print(f"_GOLD_L{li}_DATA = {[float(x) for x in Ac.data]!r}")
    print(f"_GOLD_NLEVELS = {len(ops)}")


class TestGalerkinRapSpgemm:
    """Hand-rolled Taichi SpGEMM for the Galerkin RAP."""

    def test_spgemm_csr_times_csr_random_pattern_and_values(self):
        rng = np.random.default_rng(20260623)
        # Several random rectangular shapes / densities, incl. shapes that exercise
        # empty rows and a non-square coarse-like product (A @ P).
        shapes = [(17, 23, 11), (31, 31, 7), (40, 12, 40), (5, 50, 6), (1, 4, 9)]
        for m, k, n in shapes:
            A = sp.random(m, k, density=0.3, random_state=rng, format="csr")
            A.data = rng.standard_normal(A.nnz)
            B = sp.random(k, n, density=0.3, random_state=rng, format="csr")
            B.data = rng.standard_normal(B.nnz)
            A.sort_indices()
            B.sort_indices()

            # Independent dense reference (NOT scipy's SpGEMM) for the values.
            C_dense_ref = A.toarray() @ B.toarray()
            # scipy SpGEMM only for the canonical sorted *pattern* reference.
            C_pat = (A @ B).tocsr()
            C_pat.sort_indices()

            c_indptr, c_indices, c_data = spgemm_csr(
                A.indptr, A.indices, A.data, B.indptr, B.indices, B.data, m, n
            )
            C = sp.csr_matrix((c_data, c_indices, c_indptr), shape=(m, n))
            C.sort_indices()

            # Pattern exact (symbolic-pass correctness — the classic failure mode).
            assert np.array_equal(C.indptr, C_pat.indptr), f"indptr mismatch {(m, k, n)}"
            assert np.array_equal(C.indices, C_pat.indices), f"indices mismatch {(m, k, n)}"
            assert C.nnz == C_pat.nnz
            # Values vs the independent dense reference, rtol 1e-10 (f64).
            np.testing.assert_allclose(
                C.toarray(), C_dense_ref, rtol=1e-10, atol=1e-12, err_msg=f"values {(m, k, n)}"
            )
            assert np.all(np.isfinite(C.data))

        # The scipy-CSR convenience wrapper must agree with the dense reference too.
        A = sp.random(13, 19, density=0.4, random_state=rng, format="csr")
        A.data = rng.standard_normal(A.nnz)
        B = sp.random(19, 9, density=0.4, random_state=rng, format="csr")
        B.data = rng.standard_normal(B.nnz)
        C = spgemm_product(A, B)
        np.testing.assert_allclose(C.toarray(), A.toarray() @ B.toarray(), rtol=1e-10, atol=1e-12)

    def test_per_level_galerkin_matches_scipy_rap_reference(self):
        levels = _build_golden_hierarchy()
        # levels[0] is the fine operator; levels[1:] are the COARSE Galerkin ops.
        coarse = levels[1:]
        assert len(coarse) == _GOLD_NLEVELS, (
            f"hierarchy depth changed: {len(coarse)} coarse levels vs golden {_GOLD_NLEVELS}"
        )

        for li, (lvl, (shape, indptr, indices, data)) in enumerate(
            zip(coarse, _GOLDS, strict=True), start=1
        ):
            Ac = lvl.A_csr.tocsr()
            Ac.sort_indices()
            # Pattern EXACT (symbolic-pass / triple-product topology).
            assert tuple(Ac.shape) == shape, f"level {li} shape {Ac.shape} != {shape}"
            assert np.array_equal(Ac.indptr, np.array(indptr, dtype=Ac.indptr.dtype)), (
                f"level {li} indptr pattern drift"
            )
            assert np.array_equal(Ac.indices, np.array(indices, dtype=Ac.indices.dtype)), (
                f"level {li} indices pattern drift"
            )
            assert Ac.nnz == len(data), f"level {li} nnz {Ac.nnz} != {len(data)}"
            # Values to rtol 1e-10 vs the frozen scipy RAP golden.
            np.testing.assert_allclose(
                Ac.data,
                np.array(data, dtype=np.float64),
                rtol=1e-10,
                atol=1e-12,
                err_msg=f"level {li} value drift vs frozen scipy RAP golden",
            )
            assert np.all(np.isfinite(Ac.data))

    def test_coarse_operator_symmetry_and_pattern(self):
        levels = _build_golden_hierarchy()
        coarse = levels[1:]
        assert len(coarse) == _GOLD_NLEVELS

        # Symmetry on every coarse level of the REAL multi-level hierarchy (a single
        # degenerate fixture can hide asymmetry).
        for li, lvl in enumerate(coarse, start=1):
            Ac = lvl.A_csr.tocsr()
            Ac.sort_indices()
            asym = Ac - Ac.T
            num = float(np.sqrt((asym.data**2).sum())) if asym.nnz else 0.0
            den = float(np.sqrt((Ac.data**2).sum()))
            rel_asym = num / den if den > 0.0 else 0.0
            assert rel_asym <= 1e-10, f"level {li} not symmetric: ||A-A^T||/||A|| = {rel_asym}"

        # Pattern of each coarse level matches the frozen reference exactly.
        for lvl, (shape, indptr, indices, _data) in zip(coarse, _GOLDS, strict=True):
            Ac = lvl.A_csr.tocsr()
            Ac.sort_indices()
            assert tuple(Ac.shape) == shape
            assert np.array_equal(Ac.indptr, np.array(indptr, dtype=Ac.indptr.dtype))
            assert np.array_equal(Ac.indices, np.array(indices, dtype=Ac.indices.dtype))

    def test_galerkin_rap_helper_matches_scipy_recipe_directly(self):
        # A BSR-structured fine operator (node-major x dim, block_size=3): the
        # RAP interface consumes it via its scalar-CSR view and EMITS scalar CSR.
        rng = np.random.default_rng(11)
        nnodes, b = 9, 3
        n = nnodes * b
        A = sp.random(n, n, density=0.35, random_state=rng, format="csr")
        A.data = rng.standard_normal(A.nnz)
        A = (0.5 * (A + A.T)).tocsr()
        A.sort_indices()
        # A random sparse prolongator (n x n_coarse); its random values never cancel to
        # an exact zero, so the zero-dropping reference has the same pattern.
        n_coarse = 4
        P = sp.random(n, n_coarse, density=0.5, random_state=rng, format="csr")
        P.data = rng.standard_normal(P.nnz)
        P.sort_indices()

        Ac_ref = _scipy_rap_golden_recipe(A, P)
        Ac = galerkin_rap(A, P)
        Ac.sort_indices()

        # scalar-CSR coarse output (NOT BSR), pattern exact, values rtol 1e-10.
        assert tuple(Ac.shape) == (n_coarse, n_coarse)
        assert np.array_equal(Ac.indptr, Ac_ref.indptr)
        assert np.array_equal(Ac.indices, Ac_ref.indices)
        np.testing.assert_allclose(Ac.data, Ac_ref.data, rtol=1e-10, atol=1e-12)
        # Symmetric to machine precision.
        asym = Ac - Ac.T
        num = float(np.sqrt((asym.data**2).sum())) if asym.nnz else 0.0
        den = float(np.sqrt((Ac.data**2).sum()))
        assert (num / den if den > 0 else 0.0) <= 1e-10

    def test_galerkin_rap_keeps_exact_zeros(self):
        # The coupling between the two aggregates is a[1, 2] + a[0, 3]. When it
        # cancels to exactly zero the coarse entry stays stored, so the coarse
        # pattern depends on the patterns of A and P only, not on their values.
        P = sp.csr_matrix(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]))

        def fine(a03):
            A = np.diag([4.0, 4.0, 4.0, 4.0])
            A[0, 1] = A[1, 0] = A[2, 3] = A[3, 2] = -1.0
            A[1, 2] = A[2, 1] = 1.0
            A[0, 3] = A[3, 0] = a03
            return sp.csr_matrix(A)

        Ac = galerkin_rap(fine(-0.5), P)
        Ac0 = galerkin_rap(fine(-1.0), P)
        Ac.sort_indices()
        Ac0.sort_indices()
        np.testing.assert_allclose(Ac.toarray(), [[6.0, 0.5], [0.5, 6.0]], rtol=1e-12)
        np.testing.assert_allclose(Ac0.toarray(), [[6.0, 0.0], [0.0, 6.0]], rtol=1e-12)
        assert Ac0.nnz == 4
        assert np.array_equal(Ac0.indptr, Ac.indptr)
        assert np.array_equal(Ac0.indices, Ac.indices)

    def test_spgemm_edge_cases(self):
        # 1) Zero-row output (n_rows == 0) -> valid empty CSR.
        c_indptr, c_indices, c_data = spgemm_csr(
            np.array([0], dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0),
            np.array([0, 0], dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0),
            0,
            1,
        )
        assert c_indptr.tolist() == [0] and c_indices.size == 0 and c_data.size == 0

        # 2) All-zero product (B has no nonzeros) -> c_nnz == 0 early return.
        A = sp.random(6, 6, density=0.4, random_state=1, format="csr")
        A.data = np.random.default_rng(0).standard_normal(A.nnz)
        B = sp.csr_matrix((6, 5))  # structurally empty
        ci, cj, cd = spgemm_csr(A.indptr, A.indices, A.data, B.indptr, B.indices, B.data, 6, 5)
        assert int(ci[-1]) == 0 and cj.size == 0 and cd.size == 0

        # 3) A matrix with a structurally empty row in the MIDDLE must give a
        #    0-nnz output row at the same position (symbolic-pass row offsets).
        # Row 2 of A is empty.
        rows = [0, 0, 1, 3]
        cols = [0, 2, 1, 0]
        data = [1.5, -2.0, 3.0, 0.5]
        A = sp.csr_matrix((data, (rows, cols)), shape=(4, 4))
        A.sort_indices()
        B = sp.eye(4, format="csr") * 2.0
        C = spgemm_product(A, B)
        C.sort_indices()
        C_ref = (A @ B).tocsr()
        C_ref.sort_indices()
        assert np.array_equal(C.indptr, C_ref.indptr)
        assert C.indptr[3] == C.indptr[2], "empty middle row should stay 0-nnz"
        np.testing.assert_allclose(C.toarray(), A.toarray() @ B.toarray(), rtol=1e-10, atol=1e-12)

        # 4) Wide product that forces the memory-budget worker cap (n_cols large
        #    relative to the budget) — exercises n_workers reduction; result still
        #    bit-matches the dense reference.
        import tisolvers.linear.spgemm as _spg

        old_budget = _spg._SPGEMM_WORKSPACE_BUDGET_CELLS
        try:
            _spg._SPGEMM_WORKSPACE_BUDGET_CELLS = 64  # force a small worker count
            A = sp.random(50, 40, density=0.3, random_state=3, format="csr")
            A.data = np.random.default_rng(5).standard_normal(A.nnz)
            B = sp.random(40, 200, density=0.2, random_state=4, format="csr")
            B.data = np.random.default_rng(6).standard_normal(B.nnz)
            A.sort_indices()
            B.sort_indices()
            C = spgemm_product(A, B)
            np.testing.assert_allclose(
                C.toarray(), A.toarray() @ B.toarray(), rtol=1e-10, atol=1e-12
            )
        finally:
            _spg._SPGEMM_WORKSPACE_BUDGET_CELLS = old_budget

    def test_spgemm_rejects_inner_dimension_mismatch(self):
        # spgemm_product: A is (3x4), B is (5x2) -> A.shape[1]=4 != B.shape[0]=5.
        A = sp.random(3, 4, density=0.5, random_state=11, format="csr")
        A.data = np.random.default_rng(11).standard_normal(A.nnz)
        B = sp.random(5, 2, density=0.5, random_state=12, format="csr")
        B.data = np.random.default_rng(12).standard_normal(B.nnz)
        with pytest.raises(ValueError, match="shape mismatch"):
            spgemm_product(A, B)

        # spgemm_csr (array level): A carries a column index >= B's row count K.
        # A is 1x1 with column index 3; B has only K=2 rows -> out of range.
        with pytest.raises(ValueError, match="inner-dimension mismatch"):
            spgemm_csr(
                np.array([0, 1], dtype=np.int32),  # one row, one entry
                np.array([3], dtype=np.int32),  # column 3 ...
                np.array([1.0]),
                np.array([0, 1, 2], dtype=np.int32),  # B has K=2 rows
                np.array([0, 0], dtype=np.int32),
                np.array([1.0, 1.0]),
                1,
                1,
            )

        # galerkin_rap: non-square A, and A.shape[1] != P.shape[0].
        with pytest.raises(ValueError, match="must be square"):
            galerkin_rap(
                sp.random(3, 4, density=0.5, random_state=13, format="csr"),
                sp.eye(4, 2, format="csr"),
            )
        with pytest.raises(ValueError, match="incompatible shapes"):
            galerkin_rap(sp.eye(4, format="csr"), sp.eye(5, 2, format="csr"))

    def test_spgemm_keeps_then_eliminates_exact_cancellation_zero(self):
        A = sp.csr_matrix(np.array([[1.0, 1.0]]))
        B = sp.csr_matrix(np.array([[1.0], [-1.0]]))
        C = spgemm_product(A, B)
        # Our SpGEMM keeps the cancelled entry as an explicit (stored) zero.
        assert C.nnz == 1, "exact cancellation must remain a structural (stored) zero"
        assert C.toarray()[0, 0] == 0.0
        # Values match the dense product regardless of the kept zero.
        np.testing.assert_allclose(C.toarray(), A.toarray() @ B.toarray(), atol=1e-14)
        # eliminate_zeros() (the smooth_prolongator boundary) drops it; after
        # pruning we match scipy's own pruned product exactly — parity restored.
        C.eliminate_zeros()
        C_ref = (A @ B).tocsr()
        C_ref.eliminate_zeros()
        assert C.nnz == C_ref.nnz == 0

    def test_repeated_rap_allocates_no_snode_tree_and_compiles_once(self):
        """Transient SpGEMM buffers are ndarrays: no SNode tree per call (the LLVM runtime
        segfaults on its 513th) and no destroy, which would clear every compiled kernel."""
        import taichi as ti

        A = _spd_1d(_GOLD_N)
        P = build_hierarchy(A, max_coarse=_GOLD_MAX_COARSE)[0].P_csr
        galerkin_rap(A, P)  # compile once
        runtime = ti.lang.impl.get_runtime()
        trees, compiled = runtime.prog.get_snode_tree_size(), runtime.get_num_compiled_functions()
        for scale in (2.0, 0.5, 3.0):
            A_c = galerkin_rap(A * scale, P)
        assert runtime.prog.get_snode_tree_size() == trees
        assert runtime.get_num_compiled_functions() == compiled
        ref = _scipy_rap_golden_recipe(sp.csr_matrix(A) * 3.0, sp.csr_matrix(P.toarray()))
        np.testing.assert_allclose(A_c.toarray(), ref.toarray(), rtol=1e-10, atol=1e-12)
