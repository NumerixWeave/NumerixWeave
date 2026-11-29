"""Block-Jacobi nodal scatter: per-node diagonal 3x3 blocks (and the scalar 1D
variant) accumulate from element matrices over shared nodes."""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from tifem.FE_integrators._block_jacobi_assembly import (
    assemble_nodal_diagonal_blocks_1d,
    assemble_nodal_diagonal_blocks_3d,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# HEX8 geometry: two elements sharing a face.
#
# Element 0 occupies x in [0,1], element 1 occupies x in [1,2]; both share
# the y-z face at x=1.  Node numbering (global):
#
#   Elem 0 local → global:  [0,1,2,3, 4,5,6,7]
#   Elem 1 local → global:  [4,5,6,7, 8,9,10,11]
#
# Nodes 4..7 are shared (the x=1 face).
_ICON_2ELM = np.array(
    [
        [0, 1, 2, 3, 4, 5, 6, 7],  # element 0
        [4, 5, 6, 7, 8, 9, 10, 11],  # element 1
    ],
    dtype=np.int32,
)
_NELM_2 = 2
_NVERTS = 8
_NNODES_2 = 12
_NDOF_E = _NVERTS * 3  # 24


def _make_icon_field(icon_np: np.ndarray) -> ti.field:
    f = ti.field(dtype=ti.i32, shape=icon_np.shape)
    f.from_numpy(icon_np)
    return f


def _make_ktangent_field(k_np: np.ndarray) -> ti.field:
    f = ti.field(dtype=ti.f64, shape=k_np.shape)
    f.from_numpy(k_np)
    return f


def _make_kelem_field(k_np: np.ndarray) -> ti.field:
    f = ti.field(dtype=ti.f64, shape=k_np.shape)
    f.from_numpy(k_np)
    return f


def _make_d_3d(nnodes: int) -> ti.MatrixField:
    d = ti.Matrix.field(3, 3, dtype=ti.f64, shape=(nnodes,))
    d.fill(0.0)
    return d


def _make_d_1d(nnodes: int) -> ti.field:
    d = ti.field(dtype=ti.f64, shape=(nnodes,))
    d.fill(0.0)
    return d


# ---------------------------------------------------------------------------


class TestBlockJacobiNodalScatter:
    @pytest.mark.taichi
    def test_3d_shared_node_block_accumulation_two_element_mesh(self):
        # Build deterministic Ktangent: element e, local-node i block is
        # (e+1) * (i+1) * identity_3x3 so each 3x3 diagonal block has a
        # known value.
        k_np = np.zeros((_NELM_2, _NDOF_E, _NDOF_E), dtype=np.float64)
        for e in range(_NELM_2):
            for i in range(_NVERTS):
                val = float((e + 1) * (i + 1))
                for c in range(3):
                    k_np[e, 3 * i + c, 3 * i + c] = val

        Ktangent = _make_ktangent_field(k_np)
        ICON = _make_icon_field(_ICON_2ELM)
        D = _make_d_3d(_NNODES_2)

        assemble_nodal_diagonal_blocks_3d(Ktangent, ICON, _NELM_2, _NVERTS, D)
        d_np = D.to_numpy()  # shape (NNODES, 3, 3)

        # Unshared nodes of element 0 (global 0..3): only element 0 contributes.
        for i in range(4):
            global_node = _ICON_2ELM[0, i]
            expected_val = float((0 + 1) * (i + 1))
            expected_block = np.eye(3) * expected_val
            np.testing.assert_allclose(d_np[global_node], expected_block, rtol=1e-12)

        # Shared nodes (global 4..7 = local 4..7 in elem0, local 0..3 in elem1).
        for local_i_e0 in range(4, 8):
            local_i_e1 = local_i_e0 - 4
            global_node = _ICON_2ELM[0, local_i_e0]
            # Contribution from element 0: (1) * (local_i_e0 + 1) * I
            contrib_e0 = float((0 + 1) * (local_i_e0 + 1))
            # Contribution from element 1: (2) * (local_i_e1 + 1) * I
            contrib_e1 = float((1 + 1) * (local_i_e1 + 1))
            expected_block = np.eye(3) * (contrib_e0 + contrib_e1)
            np.testing.assert_allclose(d_np[global_node], expected_block, rtol=1e-12)

        # Unshared nodes of element 1 (global 8..11): only element 1 contributes.
        for local_i_e1 in range(4, 8):
            global_node = _ICON_2ELM[1, local_i_e1]
            expected_val = float((1 + 1) * (local_i_e1 + 1))
            expected_block = np.eye(3) * expected_val
            np.testing.assert_allclose(d_np[global_node], expected_block, rtol=1e-12)

    @pytest.mark.taichi
    def test_3d_single_element_block_extraction_correctness(self):
        nelm = 1
        nnodes = _NVERTS
        icon_np = np.arange(_NVERTS, dtype=np.int32).reshape(1, _NVERTS)

        # Dense 24×24 Ktangent with unique values everywhere.
        rng = np.random.default_rng(42)
        k_np = rng.random((nelm, _NDOF_E, _NDOF_E))

        Ktangent = _make_ktangent_field(k_np)
        ICON = _make_icon_field(icon_np)
        D = _make_d_3d(nnodes)

        assemble_nodal_diagonal_blocks_3d(Ktangent, ICON, nelm, _NVERTS, D)
        d_np = D.to_numpy()

        for i in range(_NVERTS):
            expected = k_np[0, 3 * i : 3 * i + 3, 3 * i : 3 * i + 3]
            np.testing.assert_allclose(d_np[i], expected, atol=1e-14)

    @pytest.mark.taichi
    def test_1d_scalar_variant_multi_element_accumulation(self):
        k_np = np.zeros((_NELM_2, _NVERTS, _NVERTS), dtype=np.float64)
        for e in range(_NELM_2):
            for i in range(_NVERTS):
                k_np[e, i, i] = float((e + 1) * (i + 1))

        Kelem = _make_kelem_field(k_np)
        ICON = _make_icon_field(_ICON_2ELM)
        D = _make_d_1d(_NNODES_2)

        assemble_nodal_diagonal_blocks_1d(Kelem, ICON, _NELM_2, _NVERTS, D)
        d_np = D.to_numpy()

        # Unshared nodes of element 0.
        for i in range(4):
            gn = _ICON_2ELM[0, i]
            assert d_np[gn] == pytest.approx(float(1 * (i + 1)), rel=1e-12)

        # Shared nodes (local 4..7 in elem0, local 0..3 in elem1).
        for local_i_e0 in range(4, 8):
            local_i_e1 = local_i_e0 - 4
            gn = _ICON_2ELM[0, local_i_e0]
            expected = float(1 * (local_i_e0 + 1)) + float(2 * (local_i_e1 + 1))
            assert d_np[gn] == pytest.approx(expected, rel=1e-12)

        # Unshared nodes of element 1.
        for local_i_e1 in range(4, 8):
            gn = _ICON_2ELM[1, local_i_e1]
            assert d_np[gn] == pytest.approx(float(2 * (local_i_e1 + 1)), rel=1e-12)

    @pytest.mark.taichi
    def test_3d_scatter_accumulates_into_existing_values(self):
        nelm = 1
        nnodes = _NVERTS
        icon_np = np.arange(_NVERTS, dtype=np.int32).reshape(1, _NVERTS)
        k_np = np.ones((nelm, _NDOF_E, _NDOF_E), dtype=np.float64)

        Ktangent = _make_ktangent_field(k_np)
        ICON = _make_icon_field(icon_np)

        # First call: D starts from zero (as documented contract).
        D = _make_d_3d(nnodes)
        assemble_nodal_diagonal_blocks_3d(Ktangent, ICON, nelm, _NVERTS, D)
        d_first = D.to_numpy().copy()

        # Second call on a FRESHLY ZEROED field must give the same result.
        D.fill(0.0)
        assemble_nodal_diagonal_blocks_3d(Ktangent, ICON, nelm, _NVERTS, D)
        d_second = D.to_numpy().copy()

        np.testing.assert_array_equal(d_first, d_second)

        # If D is NOT zeroed, accumulated value is double — verifying that the
        # contract matters.
        assemble_nodal_diagonal_blocks_3d(Ktangent, ICON, nelm, _NVERTS, D)
        d_double = D.to_numpy()
        np.testing.assert_allclose(d_double, 2.0 * d_first, atol=1e-14)
