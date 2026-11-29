"""``SparseA1Operator`` assembles ``A1 = P_p^T A0 P_p`` once from the matrix-free p-coarse
operator: equal to the on-the-fly RAP, symmetric, within the linear stencil bound, a pure-
Taichi matvec, and refreshed on reassembly.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import PRapCoarseOperator, SparseA1Operator, get_p_vector_form

# Taichi must be initialized once per process; use CPU for unit/integration tests.
ti.init(arch=ti.cpu, default_fp=ti.f64)


def _make_spd(n: int, seed: int, alpha: float = 0.5) -> np.ndarray:
    """Manufactured SPD matrix A0 = B^T B + alpha*I (n x n), float64."""
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, n))
    return B.T @ B + alpha * np.eye(n, dtype=np.float64)


def _make_matvec(M_host: np.ndarray):
    """Stage M into a device field and return a matrix-free matvec callback.

    The returned callback computes ``out = M in`` purely on device (one Taichi
    kernel over the staged matrix field). M need not be symmetric (used for the
    non-symmetric-rejection test too).
    """
    n = M_host.shape[0]
    M_dev = ti.field(ti.f64, shape=(n, n))
    M_dev.from_numpy(np.ascontiguousarray(M_host, dtype=np.float64))

    @ti.kernel
    def _matvec(out_f: ti.template(), in_f: ti.template(), M: ti.template()):
        for i in range(n):
            acc = 0.0
            for j in range(n):
                acc += M[i, j] * in_f[j]
            out_f[i] = acc

    def apply(out_f, in_f):
        _matvec(out_f, in_f, M_dev)

    return apply


def _make_operators(elem_type, ndof, seed=1234, alpha=0.7):
    """Build (RAP reference, assembled SparseA1Operator, dense A1 reference)."""
    P = get_p_vector_form(elem_type, ndof)  # (fine_dof, coarse_dof)
    fine_dof = P.shape[0]
    A0_host = _make_spd(fine_dof, seed=seed, alpha=alpha)
    rap = PRapCoarseOperator(elem_type, _make_matvec(A0_host), ndof=ndof)
    a1 = SparseA1Operator(rap)
    a1.assemble()
    A1_ref = P.T @ A0_host @ P
    return rap, a1, A1_ref


class TestSparseA1Operator:
    """Assembled A1 vs on-the-fly RAP, symmetry, nnz bound, and host-side assembly with an on-device matvec."""

    @pytest.mark.parametrize(
        ("elem_type", "ndof"),
        [("HEX20", 1), ("HEX20", 3), ("Tet10", 1)],
    )
    def test_assembled_a1_matches_onthefly_rap(self, elem_type, ndof):
        rap, a1, _ = _make_operators(elem_type, ndof, seed=11, alpha=0.6)
        nc = a1.coarse_dof

        x = ti.field(ti.f64, shape=(nc,))
        y_rap = ti.field(ti.f64, shape=(nc,))
        y_a1 = ti.field(ti.f64, shape=(nc,))

        rng = np.random.default_rng(7)
        for _ in range(6):
            xh = rng.standard_normal(nc)
            x.from_numpy(xh)
            rap.apply(y_rap, x)  # on-the-fly RAP
            a1.apply(y_a1, x)  # assembled sparse CSR SpMV
            np.testing.assert_allclose(y_a1.to_numpy(), y_rap.to_numpy(), rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize(
        ("elem_type", "ndof"),
        [("HEX20", 1), ("HEX20", 3), ("Tet10", 1)],
    )
    def test_a1_symmetric(self, elem_type, ndof):
        _, a1, A1_ref = _make_operators(elem_type, ndof, seed=2024, alpha=0.3)
        A1 = a1.A1_csr.toarray()

        nrm = np.linalg.norm(A1, "fro")
        asym = np.linalg.norm(A1 - A1.T, "fro")
        assert asym / nrm <= 1e-10, f"{elem_type} ndof={ndof}: rel asym {asym / nrm:.3e}"

        # Pre-symmetrisation round-off asymmetry was tiny (probe was clean).
        assert a1.asymmetry_ratio <= 1e-10

        # And the assembled A1 equals the dense RAP reference P^T A0 P.
        np.testing.assert_allclose(A1, A1_ref, rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize(
        ("elem_type", "ndof"),
        [("HEX20", 1), ("HEX20", 3), ("Tet10", 1)],
    )
    def test_csr_nnz_within_linear_stencil_bound(self, elem_type, ndof):
        _, a1, _ = _make_operators(elem_type, ndof, seed=99, alpha=0.5)
        bound = a1.dense_stencil_nnz_bound()  # coarse_dof**2 (fully coupled element)
        assert a1.nnz <= bound, f"nnz {a1.nnz} exceeds linear-stencil bound {bound}"
        # CSR shape and consistency sanity.
        assert a1.A1_csr.shape == (a1.coarse_dof, a1.coarse_dof)
        assert a1.A1_csr.nnz == a1.nnz

    def test_matvec_is_pure_taichi_on_device(self):
        elem_type, ndof = "HEX20", 1
        _, a1, A1_ref = _make_operators(elem_type, ndof, seed=314, alpha=0.4)
        nc = a1.coarse_dof

        # The CSR triple is staged into Taichi fields (device), not host arrays.
        assert isinstance(a1._indptr, ti.Field)
        assert isinstance(a1._indices, ti.Field)
        assert isinstance(a1._data, ti.Field)
        assert a1._indptr.shape == (nc + 1,)

        # The mat-vec reads only the staged device fields. Drop the host CSR and
        # the source RAP/A0 reference, then prove apply still produces the right
        # answer purely from the staged ti.fields.
        a1.A1_csr = None
        a1._rap = None

        x = ti.field(ti.f64, shape=(nc,))
        y = ti.field(ti.f64, shape=(nc,))
        rng = np.random.default_rng(271)
        for _ in range(4):
            xh = rng.standard_normal(nc)
            x.from_numpy(xh)
            a1.apply(y, x)
            np.testing.assert_allclose(y.to_numpy(), A1_ref @ xh, rtol=1e-10, atol=1e-12)

    def test_apply_does_not_mutate_input(self):
        """Regression: apply() must NOT mutate the caller's input buffer."""
        elem_type, ndof = "HEX20", 1
        _, a1, A1_ref = _make_operators(elem_type, ndof, seed=4242, alpha=0.4)
        nc = a1.coarse_dof

        rng = np.random.default_rng(13)
        xh = rng.standard_normal(nc) + 1.0
        x = ti.field(ti.f64, shape=(nc,))
        y = ti.field(ti.f64, shape=(nc,))
        x.from_numpy(np.ascontiguousarray(xh, dtype=np.float64))

        before = x.to_numpy().copy()
        a1.apply(y, x)
        y1 = y.to_numpy().copy()
        a1.apply(y, x)  # second apply with the SAME input buffer
        y2 = y.to_numpy()
        after = x.to_numpy()

        # Input buffer left exactly as passed (byte-identical).
        np.testing.assert_array_equal(after, before)
        # Repeated apply on the unchanged input gives the identical result.
        np.testing.assert_array_equal(y1, y2)
        # And it is the correct product.
        np.testing.assert_allclose(y1, A1_ref @ before, rtol=1e-10, atol=1e-12)

    def test_apply_before_assemble_raises(self):
        """Failure route: calling apply() before assemble() must raise a clear RuntimeError rather than dereference unallocated CSR fields."""
        elem_type, ndof = "HEX20", 1
        P = get_p_vector_form(elem_type, ndof)
        fine_dof = P.shape[0]
        rap = PRapCoarseOperator(elem_type, _make_matvec(_make_spd(fine_dof, 1)), ndof=ndof)
        a1 = SparseA1Operator(rap)  # NOT assembled

        nc = a1.coarse_dof
        x = ti.field(ti.f64, shape=(nc,))
        y = ti.field(ti.f64, shape=(nc,))
        with pytest.raises(RuntimeError, match="before assemble"):
            a1.apply(y, x)

    def test_degenerate_zero_operator_assembles_and_matvecs_to_zero(self):
        elem_type, ndof = "HEX20", 1
        P = get_p_vector_form(elem_type, ndof)
        fine_dof = P.shape[0]
        nc = P.shape[1]

        # selection mask = all zeros -> A1 = S P^T A0 P S = 0.
        sel = ti.field(ti.f64, shape=(nc,))
        sel.from_numpy(np.zeros(nc, dtype=np.float64))
        rap = PRapCoarseOperator(
            elem_type, _make_matvec(_make_spd(fine_dof, 7)), ndof=ndof, selection=sel
        )
        a1 = SparseA1Operator(rap)
        a1.assemble()

        assert a1.nnz == 0
        assert a1.asymmetry_ratio == 0.0  # 0 matrix is trivially symmetric

        x = ti.field(ti.f64, shape=(nc,))
        y = ti.field(ti.f64, shape=(nc,))
        x.from_numpy(np.random.default_rng(5).standard_normal(nc))
        a1.apply(y, x)
        np.testing.assert_array_equal(y.to_numpy(), np.zeros(nc))

    def test_nonsymmetric_a0_rejected_at_assembly(self):
        elem_type, ndof = "HEX20", 1
        P = get_p_vector_form(elem_type, ndof)
        fine_dof = P.shape[0]

        # Strongly non-symmetric A0.
        rng = np.random.default_rng(123)
        A0 = rng.standard_normal((fine_dof, fine_dof))
        A0 = A0 + 2.0 * np.triu(A0, 1)  # break symmetry hard
        rap = PRapCoarseOperator(elem_type, _make_matvec(A0), ndof=ndof)
        a1 = SparseA1Operator(rap)
        with pytest.raises(ValueError, match="non-symmetric"):
            a1.assemble()

    def test_reassemble_refreshes_numbers(self):
        elem_type, ndof = "HEX20", 1
        P = get_p_vector_form(elem_type, ndof)
        fine_dof = P.shape[0]
        nc = P.shape[1]

        A0_a = _make_spd(fine_dof, seed=1, alpha=0.5)
        rap = PRapCoarseOperator(elem_type, _make_matvec(A0_a), ndof=ndof)
        a1 = SparseA1Operator(rap)
        a1.assemble()

        x = ti.field(ti.f64, shape=(nc,))
        y = ti.field(ti.f64, shape=(nc,))
        xh = np.random.default_rng(2).standard_normal(nc)
        x.from_numpy(xh)
        a1.apply(y, x)
        np.testing.assert_allclose(y.to_numpy(), (P.T @ A0_a @ P) @ xh, rtol=1e-10, atol=1e-12)

        # Re-linearise: point the RAP at a different A0 and re-assemble.
        A0_b = _make_spd(fine_dof, seed=2, alpha=0.9)
        rap.set_operator(_make_matvec(A0_b))
        a1.assemble()
        a1.apply(y, x)
        np.testing.assert_allclose(y.to_numpy(), (P.T @ A0_b @ P) @ xh, rtol=1e-10, atol=1e-12)
