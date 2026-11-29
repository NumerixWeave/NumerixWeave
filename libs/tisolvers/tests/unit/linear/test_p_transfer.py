"""p-coarsening transfers: the Q2-to-Q1 ``PTransferRegistry`` tables (partition of unity,
corner and mid-edge rows, restriction = transpose, name lookup) and the matrix-free
``PRapCoarseOperator`` (RAP energy identity, symmetry, lifted-BC masking).
"""

import warnings

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import PRapCoarseOperator
from tisolvers.linear.p_transfer import (
    PTransferRegistry,
    get_p_table,
    get_p_vector_form,
    get_r_table,
)

# Tolerance for floating-point comparisons (f64, machine-precision sums).
_RTOL = 1e-14


_ATOL = 1e-14


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def registry():
    return PTransferRegistry()


@pytest.fixture(scope="module")
def P_hex20():
    return get_p_table("HEX20")


@pytest.fixture(scope="module")
def P_tet10():
    return get_p_table("Tet10")


# ---------------------------------------------------------------------------
# Table properties: partition of unity, shapes, identity, vector form
# ---------------------------------------------------------------------------


class TestPTransferTables:
    """Per-element-type p-transfer tables (Q2->Q1): partition of unity, shapes, identity, vector form."""

    def test_partition_of_unity_hex20_to_hex8(self):
        P = get_p_table("HEX20")
        row_sums = P.sum(axis=1)
        np.testing.assert_allclose(
            row_sums,
            np.ones(20),
            rtol=_RTOL,
            atol=_ATOL,
            err_msg="HEX20->HEX8: row sums are not all 1.0 (partition of unity violated)",
        )

    def test_partition_of_unity_tet10_to_tet4(self):
        P = get_p_table("Tet10")
        row_sums = P.sum(axis=1)
        np.testing.assert_allclose(
            row_sums,
            np.ones(10),
            rtol=_RTOL,
            atol=_ATOL,
            err_msg="Tet10->Tet4: row sums are not all 1.0 (partition of unity violated)",
        )

    def test_identity_transfer_hex8(self):
        P = get_p_table("HEX8")
        assert P.shape == (8, 8), f"Expected (8, 8), got {P.shape}"
        np.testing.assert_allclose(
            P,
            np.eye(8),
            rtol=_RTOL,
            atol=_ATOL,
            err_msg="HEX8 p-transfer should be 8x8 identity",
        )

    def test_identity_transfer_tet4(self):
        P = get_p_table("Tet4")
        assert P.shape == (4, 4), f"Expected (4, 4), got {P.shape}"
        np.testing.assert_allclose(
            P,
            np.eye(4),
            rtol=_RTOL,
            atol=_ATOL,
            err_msg="Tet4 p-transfer should be 4x4 identity",
        )

    def test_vector_form_kronecker_product(self):
        P = get_p_table("HEX20")
        P_u = get_p_vector_form("HEX20", ndof=3)
        expected = np.kron(P, np.eye(3, dtype=np.float64))
        assert P_u.shape == (60, 24), f"Expected (60, 24), got {P_u.shape}"
        np.testing.assert_allclose(
            P_u,
            expected,
            rtol=_RTOL,
            atol=_ATOL,
            err_msg="HEX20 vector form P_u != kron(P, I_3)",
        )


# ---------------------------------------------------------------------------
# Structural correctness tests (beyond PoU — guard against wrong orderings)
# ---------------------------------------------------------------------------


class TestHEX20StructuralCorrectness:
    """Verify the internal structure of the HEX20->HEX8 table."""

    def test_corner_rows_are_identity_hex20(self):
        """Nodes 0-7 of HEX20 are corners, identical to HEX8 corners."""
        P = get_p_table("HEX20")
        for k in range(8):
            expected = np.zeros(8)
            expected[k] = 1.0
            np.testing.assert_allclose(
                P[k],
                expected,
                rtol=_RTOL,
                atol=_ATOL,
                err_msg=f"HEX20 corner row {k} is not an identity row (got {P[k]})",
            )

    def test_midpoint_rows_have_two_half_entries_hex20(self):
        """Each edge-midpoint row of P (rows 8-19) must have exactly two 0.5 entries on the two endpoint corners, and zeros elsewhere."""
        # Maps fine-node index -> (corner_a, corner_b)
        MIDPOINT_TO_CORNERS = {
            8: (0, 1),
            9: (1, 2),
            10: (2, 3),
            11: (3, 0),
            12: (4, 5),
            13: (5, 6),
            14: (6, 7),
            15: (7, 4),
            16: (0, 4),
            17: (1, 5),
            18: (2, 6),
            19: (3, 7),
        }
        P = get_p_table("HEX20")
        for node_idx, (ca, cb) in MIDPOINT_TO_CORNERS.items():
            row = P[node_idx]
            # The two endpoint corners must each have weight 0.5.
            assert abs(row[ca] - 0.5) < _ATOL, (
                f"HEX20 midpoint node {node_idx} (mid({ca},{cb})): "
                f"corner {ca} weight = {row[ca]}, expected 0.5"
            )
            assert abs(row[cb] - 0.5) < _ATOL, (
                f"HEX20 midpoint node {node_idx} (mid({ca},{cb})): "
                f"corner {cb} weight = {row[cb]}, expected 0.5"
            )
            # All other corners must have weight 0.
            for j in range(8):
                if j not in (ca, cb):
                    assert abs(row[j]) < _ATOL, (
                        f"HEX20 midpoint node {node_idx} (mid({ca},{cb})): "
                        f"unexpected non-zero at corner {j}: {row[j]}"
                    )
            # Exactly two non-zero entries.
            nnz = int(np.sum(np.abs(row) > _ATOL))
            assert nnz == 2, (
                f"HEX20 midpoint node {node_idx}: expected 2 non-zero entries, got {nnz}"
            )


class TestTet10StructuralCorrectness:
    """Verify the internal structure of the Tet10->Tet4 table."""

    def test_corner_rows_are_identity_tet10(self):
        """Nodes 0-3 of Tet10 are corners, identical to Tet4 corners."""
        P = get_p_table("Tet10")
        for k in range(4):
            expected = np.zeros(4)
            expected[k] = 1.0
            np.testing.assert_allclose(
                P[k],
                expected,
                rtol=_RTOL,
                atol=_ATOL,
                err_msg=f"Tet10 corner row {k} is not an identity row (got {P[k]})",
            )

    def test_midpoint_rows_have_two_half_entries_tet10(self):
        """Each edge-midpoint row of P (rows 4-9) must have exactly two 0.5 entries on the two endpoint corners, and zeros elsewhere."""
        MIDPOINT_TO_CORNERS = {
            4: (0, 1),
            5: (1, 2),
            6: (0, 2),
            7: (0, 3),
            8: (1, 3),
            9: (2, 3),
        }
        P = get_p_table("Tet10")
        for node_idx, (ca, cb) in MIDPOINT_TO_CORNERS.items():
            row = P[node_idx]
            assert abs(row[ca] - 0.5) < _ATOL, (
                f"Tet10 midpoint node {node_idx} (mid({ca},{cb})): "
                f"corner {ca} weight = {row[ca]}, expected 0.5"
            )
            assert abs(row[cb] - 0.5) < _ATOL, (
                f"Tet10 midpoint node {node_idx} (mid({ca},{cb})): "
                f"corner {cb} weight = {row[cb]}, expected 0.5"
            )
            for j in range(4):
                if j not in (ca, cb):
                    assert abs(row[j]) < _ATOL, (
                        f"Tet10 midpoint node {node_idx} (mid({ca},{cb})): "
                        f"unexpected non-zero at corner {j}: {row[j]}"
                    )
            nnz = int(np.sum(np.abs(row) > _ATOL))
            assert nnz == 2, (
                f"Tet10 midpoint node {node_idx}: expected 2 non-zero entries, got {nnz}"
            )


class TestRestrictionAndRegistry:
    """Tests for restriction (R = P^T) and the registry class."""

    def test_restriction_is_transpose_hex20(self):
        """R_p = P_p^T for HEX20."""
        P = get_p_table("HEX20")
        R = get_r_table("HEX20")
        assert R.shape == (8, 20), f"Expected (8, 20), got {R.shape}"
        np.testing.assert_allclose(
            R,
            P.T,
            rtol=_RTOL,
            atol=_ATOL,
            err_msg="HEX20 restriction R != P^T",
        )

    def test_restriction_is_transpose_tet10(self):
        """R_p = P_p^T for Tet10."""
        P = get_p_table("Tet10")
        R = get_r_table("Tet10")
        assert R.shape == (4, 10), f"Expected (4, 10), got {R.shape}"
        np.testing.assert_allclose(
            R,
            P.T,
            rtol=_RTOL,
            atol=_ATOL,
            err_msg="Tet10 restriction R != P^T",
        )

    def test_unknown_element_type_resolves_to_identity(self):
        """Unknown element type returns 8x8 identity with a RuntimeWarning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            P = get_p_table("UNKNOWN_ELEM_42")
        # Must have issued a RuntimeWarning.
        assert any(issubclass(w.category, RuntimeWarning) for w in caught), (
            "Expected a RuntimeWarning for unknown element type"
        )
        # Must return 8x8 identity.
        assert P.shape == (8, 8), f"Expected (8, 8) fallback identity, got {P.shape}"
        np.testing.assert_allclose(
            P,
            np.eye(8),
            rtol=_RTOL,
            atol=_ATOL,
            err_msg="Unknown element type should return 8x8 identity",
        )

    def test_registry_class_returns_same_tables(self):
        """PTransferRegistry.get_p / get_r / get_p_vector match module-level functions."""
        registry = PTransferRegistry()
        for etype in ("HEX20", "Tet10", "HEX8", "Tet4"):
            np.testing.assert_array_equal(
                registry.get_p(etype),
                get_p_table(etype),
                err_msg=f"Registry.get_p({etype!r}) differs from get_p_table",
            )
            np.testing.assert_array_equal(
                registry.get_r(etype),
                get_r_table(etype),
                err_msg=f"Registry.get_r({etype!r}) differs from get_r_table",
            )
            np.testing.assert_array_equal(
                registry.get_p_vector(etype, ndof=3),
                get_p_vector_form(etype, ndof=3),
                err_msg=f"Registry.get_p_vector({etype!r}) differs from get_p_vector_form",
            )

    def test_case_insensitive_lookup(self):
        """Element type lookup is case-insensitive."""
        P_upper = get_p_table("HEX20")
        P_lower = get_p_table("hex20")
        P_mixed = get_p_table("Hex20")
        np.testing.assert_array_equal(P_upper, P_lower)
        np.testing.assert_array_equal(P_upper, P_mixed)

    def test_alternate_abaqus_names(self):
        """C3D20 / C3D20R resolve to same 20x8 table; C3D10 to 10x4; C3D8 to 8x8 identity."""
        P_hex20 = get_p_table("HEX20")
        np.testing.assert_array_equal(get_p_table("C3D20"), P_hex20)
        np.testing.assert_array_equal(get_p_table("C3D20R"), P_hex20)

        P_tet10 = get_p_table("Tet10")
        np.testing.assert_array_equal(get_p_table("C3D10"), P_tet10)

        np.testing.assert_array_equal(get_p_table("C3D8"), np.eye(8))
        np.testing.assert_array_equal(get_p_table("C3D4"), np.eye(4))

    def test_vector_form_tet10(self):
        """Tet10 vector form: shape (30, 12) = kron(10x4, I_3)."""
        P = get_p_table("Tet10")
        P_u = get_p_vector_form("Tet10", ndof=3)
        expected = np.kron(P, np.eye(3, dtype=np.float64))
        assert P_u.shape == (30, 12), f"Expected (30, 12), got {P_u.shape}"
        np.testing.assert_allclose(P_u, expected, rtol=_RTOL, atol=_ATOL)

    def test_entries_non_negative_and_bounded(self):
        """All P entries must be in [0, 1] (they are shape-function values)."""
        for etype in ("HEX20", "Tet10", "HEX8", "Tet4"):
            P = get_p_table(etype)
            assert np.all(P >= -_ATOL), f"{etype}: negative entry found: min={P.min()}"
            assert np.all(P <= 1.0 + _ATOL), f"{etype}: entry > 1 found: max={P.max()}"


def _make_spd(n: int, seed: int, alpha: float = 0.5) -> np.ndarray:
    """Manufactured SPD matrix A0 = B^T B + alpha*I (n x n), float64."""
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, n))
    return B.T @ B + alpha * np.eye(n, dtype=np.float64)


def _make_a0_matvec(A0_host: np.ndarray):
    """Stage A0 into a device field and return a matrix-free matvec callback.

    The returned callback ``a0_apply(out_f, in_f)`` computes ``out_f = A0 in_f``
    purely on device (one Taichi kernel over the staged matrix field).
    """
    n = A0_host.shape[0]
    A0_dev = ti.field(ti.f64, shape=(n, n))
    A0_dev.from_numpy(np.ascontiguousarray(A0_host, dtype=np.float64))

    @ti.kernel
    def _matvec(out_f: ti.template(), in_f: ti.template(), A: ti.template()):
        for i in range(n):
            acc = 0.0
            for j in range(n):
                acc += A[i, j] * in_f[j]
            out_f[i] = acc

    def a0_apply(out_f, in_f):
        _matvec(out_f, in_f, A0_dev)

    return a0_apply


def _assemble_dense_A1(op: "PRapCoarseOperator") -> np.ndarray:
    """Assemble A1 densely by applying the on-device coarse operator to unit
    coarse vectors. Used by the symmetry test (column-by-column)."""
    nc = op.coarse_dof
    xc = ti.field(ti.f64, shape=(nc,))
    yc = ti.field(ti.f64, shape=(nc,))
    A1 = np.zeros((nc, nc), dtype=np.float64)
    e = np.zeros(nc, dtype=np.float64)
    for j in range(nc):
        e[:] = 0.0
        e[j] = 1.0
        xc.from_numpy(e)
        op.apply(yc, xc)
        A1[:, j] = yc.to_numpy()
    return A1


def _coarse_energy(op: "PRapCoarseOperator", xc_host: np.ndarray) -> float:
    """x_c^T (A1 x_c) computed via the on-device coarse operator."""
    nc = op.coarse_dof
    xc = ti.field(ti.f64, shape=(nc,))
    yc = ti.field(ti.f64, shape=(nc,))
    xc.from_numpy(np.ascontiguousarray(xc_host, dtype=np.float64))
    op.apply(yc, xc)
    return float(xc_host @ yc.to_numpy())


class TestRapPCoarseApply:
    """On-the-fly matrix-free RAP p-coarse apply: energy identity, transpose, symmetry."""

    @pytest.mark.parametrize(
        ("elem_type", "ndof"),
        [("HEX20", 1), ("HEX20", 3), ("Tet10", 1)],
    )
    def test_rap_energy_identity_random_xc(self, elem_type, ndof):
        P = get_p_vector_form(elem_type, ndof)  # (fine_dof, coarse_dof)
        fine_dof = P.shape[0]
        A0_host = _make_spd(fine_dof, seed=1234, alpha=0.7)
        op = PRapCoarseOperator(elem_type, _make_a0_matvec(A0_host), ndof=ndof)

        rng = np.random.default_rng(7)
        for trial in range(5):
            xc = rng.standard_normal(op.coarse_dof)
            # Left side: on-device coarse energy x_c^T A1 x_c.
            lhs = _coarse_energy(op, xc)
            # Right side: (P x_c)^T A0 (P x_c) with the dense reference P, A0.
            Pxc = P @ xc
            rhs = float(Pxc @ (A0_host @ Pxc))
            assert lhs == pytest.approx(rhs, rel=1e-10, abs=1e-12), (
                f"{elem_type} ndof={ndof} trial={trial}: lhs={lhs!r} rhs={rhs!r}"
            )

    @pytest.mark.parametrize(
        ("elem_type", "ndof"),
        [("HEX20", 1), ("HEX20", 3), ("Tet10", 1)],
    )
    def test_transpose_consistency_rp_equals_pp_transpose(self, elem_type, ndof):
        P = get_p_vector_form(elem_type, ndof)
        fine_dof = P.shape[0]
        # A0 is irrelevant for the transfer-only check; use identity-style stub.
        op = PRapCoarseOperator(elem_type, _make_a0_matvec(np.eye(fine_dof)), ndof=ndof)

        rng = np.random.default_rng(99)

        # (a) restrict(y) == P^T @ y for random fine y.
        yf_field = ti.field(ti.f64, shape=(op.fine_dof,))
        yc_field = ti.field(ti.f64, shape=(op.coarse_dof,))
        for _ in range(4):
            yf = rng.standard_normal(op.fine_dof)
            yf_field.from_numpy(yf)
            op.restrict(yc_field, yf_field)
            np.testing.assert_allclose(yc_field.to_numpy(), P.T @ yf, rtol=1e-10, atol=1e-12)

        # (b) prolong(x) == P @ x for random coarse x.
        xc_field = ti.field(ti.f64, shape=(op.coarse_dof,))
        xf_field = ti.field(ti.f64, shape=(op.fine_dof,))
        for _ in range(4):
            xc = rng.standard_normal(op.coarse_dof)
            xc_field.from_numpy(xc)
            op.prolong(xf_field, xc_field)
            np.testing.assert_allclose(xf_field.to_numpy(), P @ xc, rtol=1e-10, atol=1e-12)

        # (c) defining adjoint identity: <restrict(y), x_c> == <y, prolong(x_c)>
        #     This is the on-device transpose check that directly guards the
        #     CG-stall gotcha (R_p and P_p are exact adjoints).
        for _ in range(4):
            yf = rng.standard_normal(op.fine_dof)
            xc = rng.standard_normal(op.coarse_dof)
            yf_field.from_numpy(yf)
            xc_field.from_numpy(xc)
            op.restrict(yc_field, yf_field)
            op.prolong(xf_field, xc_field)
            lhs = float(yc_field.to_numpy() @ xc)  # <R y, x_c>
            rhs = float(yf @ xf_field.to_numpy())  # <y, P x_c>
            assert lhs == pytest.approx(rhs, rel=1e-10, abs=1e-12)

    @pytest.mark.parametrize(
        ("elem_type", "ndof"),
        [("HEX20", 1), ("HEX20", 3), ("Tet10", 1)],
    )
    def test_symmetry_coarse_operator_is_symmetric(self, elem_type, ndof):
        P = get_p_vector_form(elem_type, ndof)
        fine_dof = P.shape[0]
        A0_host = _make_spd(fine_dof, seed=2024, alpha=0.3)
        op = PRapCoarseOperator(elem_type, _make_a0_matvec(A0_host), ndof=ndof)

        # Assemble A1 densely from the on-device operator and check symmetry.
        A1 = _assemble_dense_A1(op)
        asym = np.linalg.norm(A1 - A1.T, "fro")
        nrm = np.linalg.norm(A1, "fro")
        assert asym / nrm <= 1e-10, f"{elem_type} ndof={ndof}: rel asym {asym / nrm:.3e}"

        # Cross-check against the dense RAP reference A1 == P^T A0 P.
        A1_ref = P.T @ A0_host @ P
        np.testing.assert_allclose(A1, A1_ref, rtol=1e-10, atol=1e-12)

        # Bilinear symmetry on random vectors: x·(A1 y) == y·(A1 x).
        rng = np.random.default_rng(55)
        xc = ti.field(ti.f64, shape=(op.coarse_dof,))
        yc = ti.field(ti.f64, shape=(op.coarse_dof,))
        out = ti.field(ti.f64, shape=(op.coarse_dof,))
        for _ in range(4):
            xh = rng.standard_normal(op.coarse_dof)
            yh = rng.standard_normal(op.coarse_dof)
            xc.from_numpy(xh)
            yc.from_numpy(yh)
            op.apply(out, yc)  # out = A1 y
            lhs = float(xh @ out.to_numpy())  # x·(A1 y)
            op.apply(out, xc)  # out = A1 x
            rhs = float(yh @ out.to_numpy())  # y·(A1 x)
            assert lhs == pytest.approx(rhs, rel=1e-10, abs=1e-12)

    def test_lifted_bc_selection_mask_zeros_constrained_dofs(self):
        """Extra: a coarse selection mask zeroes constrained coarse DOFs on output and the masked A1 stays symmetric on the free block."""
        elem_type, ndof = "HEX20", 1
        P = get_p_vector_form(elem_type, ndof)
        fine_dof = P.shape[0]
        A0_host = _make_spd(fine_dof, seed=321, alpha=0.4)

        # Constrain coarse DOFs 0 and 3 (free = 1.0, constrained = 0.0).
        nc = P.shape[1]
        sel_host = np.ones(nc, dtype=np.float64)
        sel_host[0] = 0.0
        sel_host[3] = 0.0
        sel = ti.field(ti.f64, shape=(nc,))
        sel.from_numpy(sel_host)

        op = PRapCoarseOperator(elem_type, _make_a0_matvec(A0_host), ndof=ndof, selection=sel)
        A1 = _assemble_dense_A1(op)

        # Constrained rows/cols are zeroed by the input+output masking.
        assert np.allclose(A1[0, :], 0.0) and np.allclose(A1[:, 0], 0.0)
        assert np.allclose(A1[3, :], 0.0) and np.allclose(A1[:, 3], 0.0)
        # Still symmetric (S A1 S is symmetric whenever A1 is).
        assert np.linalg.norm(A1 - A1.T, "fro") <= 1e-10 * (np.linalg.norm(A1, "fro") + 1e-30)

    def test_apply_does_not_mutate_input_xc_with_selection(self):
        """Regression: apply() must NOT mutate the caller's x_c buffer."""
        elem_type, ndof = "HEX20", 1
        P = get_p_vector_form(elem_type, ndof)
        fine_dof = P.shape[0]
        A0_host = _make_spd(fine_dof, seed=4242, alpha=0.4)

        nc = P.shape[1]
        sel_host = np.ones(nc, dtype=np.float64)
        sel_host[0] = 0.0
        sel_host[3] = 0.0
        sel = ti.field(ti.f64, shape=(nc,))
        sel.from_numpy(sel_host)

        op = PRapCoarseOperator(elem_type, _make_a0_matvec(A0_host), ndof=ndof, selection=sel)

        rng = np.random.default_rng(13)
        # Deliberately put NONZERO values on the constrained DOFs so an in-place
        # mask would visibly corrupt them.
        xc_host = rng.standard_normal(nc) + 1.0
        xc = ti.field(ti.f64, shape=(nc,))
        yc = ti.field(ti.f64, shape=(nc,))
        xc.from_numpy(np.ascontiguousarray(xc_host, dtype=np.float64))

        before = xc.to_numpy().copy()
        op.apply(yc, xc)
        after = xc.to_numpy()

        # Input buffer is left EXACTLY as the caller passed it (including the
        # nonzero constrained entries 0 and 3).
        np.testing.assert_array_equal(after, before)
        assert after[0] != 0.0 and after[3] != 0.0

        # And the result is still the correctly masked RAP product:
        # y_c = S P^T A0 P S x_c, computed against the dense reference.
        S = np.diag(sel_host)
        A1_ref = S @ P.T @ A0_host @ P @ S
        np.testing.assert_allclose(yc.to_numpy(), A1_ref @ before, rtol=1e-10, atol=1e-12)
