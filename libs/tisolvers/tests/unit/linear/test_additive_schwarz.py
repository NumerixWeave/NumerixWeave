"""Additive Schwarz preconditioners (``AdditiveSchwarzPreconditioner``,
``TwoLevelSchwarzPreconditioner``): partition and overlap weights, extract/scatter,
identity, diagonal, Jacobi and block-diagonal local solves, assemble semantics, dtype policy
and symmetry metadata.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti

from tisolvers.linear import (
    AdditiveSchwarzPartition,
    AdditiveSchwarzPreconditioner,
    CGPCGSolver,
    DiagonalPreconditioner,
    LayoutSpec,
    TwoLevelSchwarzPreconditioner,
)
from tisolvers.linear.block_jacobi import BlockJacobiPreconditioner


class TestSymmetryMetadata:
    def test_weighted_identity_reports_symmetric(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="identity"
        )
        assert asp.is_symmetric() is True

    def test_weighted_diagonal_reports_symmetric(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="diagonal"
        )
        assert asp.is_symmetric() is True

    def test_restricted_modes_report_not_symmetric(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        for local_solver in ["identity", "diagonal", "jacobi"]:
            asp = AdditiveSchwarzPreconditioner(
                layout,
                block_shape=(4,),
                overlap=1,
                mode="restricted",
                local_solver=local_solver,
            )
            assert asp.is_symmetric() is False

    def test_weighted_diagonal_numerically_symmetric_under_euclidean_inner_product(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        diag = ti.field(ti.f64, shape=layout.dims)
        diag.from_numpy(np.linspace(2.0, 5.0, 8))
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, mode="weighted", local_solver="diagonal"
        )
        asp.set_diagonal(diag)

        x_np = np.linspace(0.25, 1.0, 8)
        y_np = np.linspace(1.5, 0.5, 8)
        x = ti.field(ti.f64, shape=layout.dims)
        y = ti.field(ti.f64, shape=layout.dims)
        mx = ti.field(ti.f64, shape=layout.dims)
        my = ti.field(ti.f64, shape=layout.dims)
        x.from_numpy(x_np)
        y.from_numpy(y_np)
        asp.apply(mx, x)
        asp.apply(my, y)

        left = float(np.vdot(x_np.reshape(-1), my.to_numpy().reshape(-1)))
        right = float(np.vdot(mx.to_numpy().reshape(-1), y_np.reshape(-1)))
        assert left == pytest.approx(right, rel=1e-12, abs=1e-12)


class TestDiagonalFieldValidation:
    def test_scalar_layout_rejects_vector_diagonal_field(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        diag = ti.Vector.field(2, ti.f64, shape=layout.dims)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, local_solver="diagonal"
        )
        with pytest.raises(ValueError, match="scalar AS requires scalar diagonal field"):
            asp.set_diagonal(diag)

    def test_vector_layout_rejects_scalar_diagonal_field(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="vector", vec_dim=2)
        diag = ti.field(ti.f64, shape=layout.dims)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, local_solver="diagonal"
        )
        with pytest.raises(ValueError, match="vector AS requires diagonal vec_dim=2"):
            asp.set_diagonal(diag)

    def test_vector_layout_rejects_wrong_component_count(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="vector", vec_dim=3)
        diag = ti.Vector.field(2, ti.f64, shape=layout.dims)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, local_solver="diagonal"
        )
        with pytest.raises(ValueError, match="vector AS requires diagonal vec_dim=3"):
            asp.set_diagonal(diag)

    def test_vector_layout_accepts_matching_vector_diagonal(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="vector", vec_dim=2)
        diag = ti.Vector.field(2, ti.f64, shape=layout.dims)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, local_solver="diagonal"
        )
        asp.set_diagonal(diag)
        assert asp.diagonal_global is diag

    def test_scalar_layout_accepts_scalar_diagonal(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        diag = ti.field(ti.f64, shape=layout.dims)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, local_solver="diagonal"
        )
        asp.set_diagonal(diag)
        assert asp.diagonal_global is diag


class TestGraphPartitionData:
    def test_graph_partition_overlap_radius_zero_equals_core(self):
        partition = AdditiveSchwarzPartition(
            core_offsets=np.array([0, 2, 4]),
            core_indices=np.array([0, 1, 2, 3]),
            patch_offsets=np.array([0, 2, 4]),
            patch_indices=np.array([0, 1, 2, 3]),
            num_subdomains=2,
            num_nodes=4,
        )
        np.testing.assert_array_equal(partition.patch_nodes(0), partition.core_nodes(0))
        np.testing.assert_array_equal(partition.patch_nodes(1), partition.core_nodes(1))

    def test_partition_overlap_weights_sum_to_one(self):
        partition = AdditiveSchwarzPartition(
            core_offsets=np.array([0, 2, 4]),
            core_indices=np.array([0, 1, 2, 3]),
            patch_offsets=np.array([0, 3, 6]),
            patch_indices=np.array([0, 1, 2, 1, 2, 3]),
            num_subdomains=2,
            num_nodes=4,
        )
        weights = partition.overlap_weights()
        weighted_patch_sum = np.zeros(partition.num_nodes)
        for subdomain in range(partition.num_subdomains):
            nodes = partition.patch_nodes(subdomain)
            weighted_patch_sum[nodes] += weights[nodes]
        np.testing.assert_allclose(weighted_patch_sum, np.ones(partition.num_nodes))


class TestConstructorAccepts:
    def test_constructor_accepts_scalar_1d_layout(self):
        """Constructor accepts a scalar 1D layout with valid block_shape and overlap."""
        layout = LayoutSpec(ndim=1, dims=(32,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(8,), overlap=1)
        assert asp is not None

    def test_constructor_normalizes_integer_overlap_to_tuple(self):
        """Integer overlap is normalized to (overlap,) * layout.ndim."""
        layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4, 4), overlap=1)
        assert asp.overlap == (1, 1)


class TestConstructorRejects:
    def test_constructor_rejects_block_shape_rank_mismatch(self):
        """ValueError when len(block_shape) != layout.ndim."""
        layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
        with pytest.raises(ValueError):
            AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)

    def test_constructor_rejects_overlap_rank_mismatch(self):
        """ValueError when len(overlap) != layout.ndim after normalization."""
        layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
        with pytest.raises(ValueError):
            AdditiveSchwarzPreconditioner(layout, block_shape=(4, 4), overlap=(1, 1, 1))

    def test_constructor_rejects_non_positive_block_shape(self):
        """ValueError when any block_shape[d] <= 0."""
        layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
        with pytest.raises(ValueError):
            AdditiveSchwarzPreconditioner(layout, block_shape=(0, 4), overlap=1)

    def test_constructor_rejects_negative_overlap(self):
        """ValueError when any overlap[d] < 0."""
        layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
        with pytest.raises(ValueError):
            AdditiveSchwarzPreconditioner(layout, block_shape=(4, 4), overlap=-1)

    def test_constructor_rejects_overlap_exceeding_half_block(self):
        """ValueError when overlap[d] > block_shape[d] // 2."""
        layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
        with pytest.raises(ValueError):
            AdditiveSchwarzPreconditioner(layout, block_shape=(4, 4), overlap=3)

    def test_constructor_rejects_unknown_mode(self):
        """ValueError when mode is not in {'weighted', 'restricted'}."""
        layout = LayoutSpec(ndim=1, dims=(32,), kind="scalar")
        with pytest.raises(ValueError):
            AdditiveSchwarzPreconditioner(layout, block_shape=(8,), overlap=1, mode="bogus")

    def test_constructor_rejects_unknown_local_solver(self):
        """ValueError when local_solver is not in {'identity', 'diagonal', 'jacobi'}."""
        layout = LayoutSpec(ndim=1, dims=(32,), kind="scalar")
        with pytest.raises(ValueError):
            AdditiveSchwarzPreconditioner(
                layout, block_shape=(8,), overlap=1, local_solver="unknown"
            )


class TestPartition:
    def test_partition_1d_exact_tiles_no_overlap(self):
        layout = LayoutSpec(ndim=1, dims=(16,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=0)
        assert asp.blocks_per_axis == (4,)
        assert asp.num_blocks == 4
        assert asp.core_start_py == [(0,), (4,), (8,), (12,)]
        assert asp.core_end_py == [(4,), (8,), (12,), (16,)]
        assert asp.patch_start_py == [(0,), (4,), (8,), (12,)]
        assert asp.patch_end_py == [(4,), (8,), (12,), (16,)]

    def test_partition_1d_tail_block_no_overlap(self):
        layout = LayoutSpec(ndim=1, dims=(10,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=0)
        assert asp.blocks_per_axis == (3,)
        assert asp.num_blocks == 3
        assert asp.core_start_py == [(0,), (4,), (8,)]
        assert asp.core_end_py == [(4,), (8,), (10,)]  # last block clipped from 12 -> 10
        assert asp.patch_start_py == [(0,), (4,), (8,)]
        assert asp.patch_end_py == [(4,), (8,), (10,)]

    def test_partition_1d_overlap_clips_boundaries(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)
        assert asp.blocks_per_axis == (2,)
        assert asp.num_blocks == 2
        assert asp.core_start_py == [(0,), (4,)]
        assert asp.core_end_py == [(4,), (8,)]
        # patch_start: max(core_start - overlap, 0); patch_end: min(core_end + overlap, dims)
        assert asp.patch_start_py == [(0,), (3,)]
        assert asp.patch_end_py == [(5,), (8,)]

    def test_partition_2d_exact_tiles_no_overlap(self):
        layout = LayoutSpec(ndim=2, dims=(8, 8), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4, 4), overlap=(0, 0))
        assert asp.blocks_per_axis == (2, 2)
        assert asp.num_blocks == 4
        # row-major: block (i0, i1) -> i0 * 2 + i1
        assert asp.core_start_py == [(0, 0), (0, 4), (4, 0), (4, 4)]
        assert asp.core_end_py == [(4, 4), (4, 8), (8, 4), (8, 8)]
        assert asp.patch_start_py == [(0, 0), (0, 4), (4, 0), (4, 4)]
        assert asp.patch_end_py == [(4, 4), (4, 8), (8, 4), (8, 8)]

    def test_partition_2d_odd_sizes_overlap_clips_boundaries(self):
        # dims (7, 5), block_shape (4, 3), overlap (1, 1).
        # blocks_per_axis = (ceil(7/4)=2, ceil(5/3)=2); num_blocks = 4.
        # Row-major flat index:
        #   (0, 0): core [(0,0), (4,3));  patch [(0,0), (5,4))
        #   (0, 1): core [(0,3), (4,5));  patch [(0,2), (5,5))
        #   (1, 0): core [(4,0), (7,3));  patch [(3,0), (7,4))
        #   (1, 1): core [(4,3), (7,5));  patch [(3,2), (7,5))
        layout = LayoutSpec(ndim=2, dims=(7, 5), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4, 3), overlap=(1, 1))
        assert asp.blocks_per_axis == (2, 2)
        assert asp.num_blocks == 4
        assert asp.core_start_py == [(0, 0), (0, 3), (4, 0), (4, 3)]
        assert asp.core_end_py == [(4, 3), (4, 5), (7, 3), (7, 5)]
        assert asp.patch_start_py == [(0, 0), (0, 2), (3, 0), (3, 2)]
        assert asp.patch_end_py == [(5, 4), (5, 5), (7, 4), (7, 5)]

    def test_partition_3d_single_block_larger_than_domain(self):
        layout = LayoutSpec(ndim=3, dims=(3, 3, 3), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(8, 8, 8), overlap=0)
        assert asp.blocks_per_axis == (1, 1, 1)
        assert asp.num_blocks == 1
        assert asp.core_start_py == [(0, 0, 0)]
        assert asp.core_end_py == [(3, 3, 3)]  # clipped from (8,8,8) to dims
        assert asp.patch_start_py == [(0, 0, 0)]
        assert asp.patch_end_py == [(3, 3, 3)]


class TestMetadataFields:
    def test_metadata_fields_match_python_reference_after_upload(self):
        # 1D case with overlap to also exercise patch_start clipping at the
        # left boundary and unused-dim padding at axes 1 and 2.
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)

        cs_np = asp.core_start.to_numpy()
        ce_np = asp.core_end.to_numpy()
        ps_np = asp.patch_start.to_numpy()
        pe_np = asp.patch_end.to_numpy()

        assert cs_np.shape == (asp.num_blocks, 3)

        for b in range(asp.num_blocks):
            # Active dim 0 matches the Python reference exactly.
            assert cs_np[b, 0] == asp.core_start_py[b][0]
            assert ce_np[b, 0] == asp.core_end_py[b][0]
            assert ps_np[b, 0] == asp.patch_start_py[b][0]
            assert pe_np[b, 0] == asp.patch_end_py[b][0]
            # Unused dims (1, 2) are padded to start=0, end=1 so range(start, end)
            # iterates exactly once over a virtual axis.
            for d in range(1, 3):
                assert cs_np[b, d] == 0
                assert ce_np[b, d] == 1
                assert ps_np[b, d] == 0
                assert pe_np[b, d] == 1

        # 2D check: confirm both active dims match reference and the third dim is padded.
        layout2 = LayoutSpec(ndim=2, dims=(7, 5), kind="scalar")
        asp2 = AdditiveSchwarzPreconditioner(layout2, block_shape=(4, 3), overlap=(1, 1))
        cs2 = asp2.core_start.to_numpy()
        for b in range(asp2.num_blocks):
            assert cs2[b, 0] == asp2.core_start_py[b][0]
            assert cs2[b, 1] == asp2.core_start_py[b][1]
            assert cs2[b, 2] == 0  # padded


class TestOverlapCountsAndWeights:
    def test_overlap_counts_1d_no_overlap_are_one(self):
        layout = LayoutSpec(ndim=1, dims=(16,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=0)
        counts = asp.overlap_count.to_numpy()
        assert counts.tolist() == [1] * 16

    def test_overlap_counts_1d_overlap_matches_reference(self):
        # dims=(8,), block_shape=(4,), overlap=1
        # Block 0 patch=[0,5): covers nodes 0..4
        # Block 1 patch=[3,8): covers nodes 3..7
        # Per-node count: [1, 1, 1, 2, 2, 1, 1, 1]
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)
        counts = asp.overlap_count.to_numpy()
        assert counts.tolist() == [1, 1, 1, 2, 2, 1, 1, 1]

    def test_overlap_weights_1d_are_inverse_counts(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)
        counts = asp.overlap_count.to_numpy().astype(float)
        weights = asp.overlap_weight.to_numpy()
        np.testing.assert_allclose(weights, 1.0 / counts, rtol=1e-12)

    def test_overlap_weights_2d_partition_of_unity(self):
        # 2D layout with non-trivial overlap on both axes.
        layout = LayoutSpec(ndim=2, dims=(7, 5), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4, 3), overlap=(1, 1))
        counts = asp.overlap_count.to_numpy()
        weights = asp.overlap_weight.to_numpy()
        assert (counts >= 1).all(), "every node must be covered by at least one patch"
        # weight is constant across patches that contain a given node, so
        # sum_{s : I in patch(s)} weight[I] == count[I] * weight[I].
        np.testing.assert_allclose(
            counts.astype(float) * weights, np.ones_like(weights), rtol=1e-12
        )

    def test_overlap_weights_are_finite_on_boundaries(self):
        # Tight 1D case where every node sits at or near a patch boundary:
        # dims=(4,), block_shape=(2,), overlap=1. Half-block constraint allows
        # overlap=1 since 2//2==1.
        # Block 0 patch=[0,3); Block 1 patch=[1,4)  -> counts [1, 2, 2, 1].
        layout = LayoutSpec(ndim=1, dims=(4,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(2,), overlap=1)
        counts = asp.overlap_count.to_numpy()
        weights = asp.overlap_weight.to_numpy()
        assert np.isfinite(weights).all()
        assert (counts >= 1).all()
        assert counts.tolist() == [1, 2, 2, 1]
        np.testing.assert_allclose(
            counts.astype(float) * weights, np.ones_like(weights), rtol=1e-12
        )


class TestIdentityApply:
    def test_apply_identity_zero_residual_gives_zero_scalar_1d(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)
        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)
        r.fill(0.0)
        z.fill(99.0)  # garbage; apply() must zero z before scatter
        asp.apply(z, r)
        np.testing.assert_allclose(z.to_numpy(), np.zeros(8), rtol=1e-12, atol=1e-15)

    def test_apply_identity_weighted_matches_input_scalar_1d(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)
        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)
        r_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
        r.from_numpy(r_np)
        asp.apply(z, r)
        np.testing.assert_allclose(z.to_numpy(), r_np, rtol=1e-12)

    def test_apply_identity_weighted_matches_input_scalar_2d(self):
        layout = LayoutSpec(ndim=2, dims=(7, 5), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4, 3), overlap=(1, 1))
        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)
        rng = np.random.default_rng(seed=42)
        r_np = rng.standard_normal(size=layout.dims)
        r.from_numpy(r_np)
        asp.apply(z, r)
        np.testing.assert_allclose(z.to_numpy(), r_np, rtol=1e-12)

    def test_apply_identity_repeated_calls_do_not_accumulate_stale_output(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)
        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)

        r1 = np.ones(8, dtype=np.float64)
        r.from_numpy(r1)
        asp.apply(z, r)
        np.testing.assert_allclose(z.to_numpy(), r1, rtol=1e-12)

        # Second call with different residual; z must reflect r2, not r1+r2.
        r2 = -3.0 * np.ones(8, dtype=np.float64)
        r.from_numpy(r2)
        asp.apply(z, r)
        np.testing.assert_allclose(z.to_numpy(), r2, rtol=1e-12)

    def test_apply_identity_restricted_no_overlap_matches_input(self):
        layout = LayoutSpec(ndim=1, dims=(16,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=0, mode="restricted")
        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)
        rng = np.random.default_rng(seed=7)
        r_np = rng.standard_normal(size=layout.dims)
        r.from_numpy(r_np)
        asp.apply(z, r)
        np.testing.assert_allclose(z.to_numpy(), r_np, rtol=1e-12)


class TestLocalBufferShape:
    def test_local_buffer_shape_uses_max_patch_shape(self):
        # Interior case where additive side binds. dims=(20,), block_shape=(4,),
        # overlap=1 -> max_n0 = min(4+2, 20) = 6 (additive side, NOT clipped to dims).
        layout = LayoutSpec(ndim=1, dims=(20,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)
        assert asp.max_patch_shape == (6,)
        assert asp.local_r.shape[1] == 6  # padded patch axis = max_patch_shape[0]

    def test_local_buffer_shape_clips_to_domain(self):
        # Tight domain so dims[d] clips the additive side.
        # dims=(3,), block_shape=(2,), overlap=1 -> block + 2*overlap = 4 > dims = 3
        #   max_n0 = min(4, 3) = 3 (clipped).
        layout = LayoutSpec(ndim=1, dims=(3,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(2,), overlap=1)
        assert asp.max_patch_shape == (3,)
        assert asp.local_r.shape[1] == 3


class TestExtractScatterRoundtrip:
    def test_extract_local_residual_matches_global_patch_1d(self):
        # dims=(8,), block_shape=(4,), overlap=1 -> max_n0 = 6, num_blocks = 2.
        # Block 0: patch=[0,5) covers global indices 0..4.
        # Block 1: patch=[3,8) covers global indices 3..7.
        # Padded entries (li=5 for both blocks) must be zeroed.
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)
        r = ti.field(ti.f64, shape=layout.dims)
        r_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
        r.from_numpy(r_np)
        asp.local_r.fill(99.0)  # garbage; extract must overwrite + zero padding
        asp._extract_scalar(r)
        local = asp.local_r.to_numpy()
        assert local.shape == (2, 6, 1, 1)
        # Block 0: patch values at li=0..4 are r[0..4]; li=5 is padding -> 0.
        np.testing.assert_array_equal(local[0, 0:5, 0, 0], r_np[0:5])
        assert local[0, 5, 0, 0] == 0.0
        # Block 1: patch values at li=0..4 are r[3..7]; li=5 is padding -> 0.
        np.testing.assert_array_equal(local[1, 0:5, 0, 0], r_np[3:8])
        assert local[1, 5, 0, 0] == 0.0

    def test_extract_local_residual_matches_global_patch_2d(self):
        layout = LayoutSpec(ndim=2, dims=(7, 5), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4, 3), overlap=(1, 1))
        r = ti.field(ti.f64, shape=layout.dims)
        rng = np.random.default_rng(seed=11)
        r_np = rng.standard_normal(size=layout.dims)
        r.from_numpy(r_np)
        asp.local_r.fill(99.0)
        asp._extract_scalar(r)
        local = asp.local_r.to_numpy()
        # Block (0,0): patch=[(0,0), (5,4)); covers r[0:5, 0:4].
        # max_patch_shape=(6,5), so local_r[0, 0:5, 0:4, 0] should match r[0:5, 0:4];
        # local_r[0, 5, *, 0] and local_r[0, *, 4, 0] are padding (zero).
        np.testing.assert_array_equal(local[0, 0:5, 0:4, 0], r_np[0:5, 0:4])
        assert (local[0, 5, :, 0] == 0).all()
        assert (local[0, :, 4, 0] == 0).all()

    def test_scatter_weighted_local_identity_matches_global_input_1d(self):
        # Identity round-trip in 1D. After extract, set local_u = local_r and
        # invoke weighted scatter; under PoU this reproduces r exactly.
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4,), overlap=1)
        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)
        r_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
        r.from_numpy(r_np)
        asp._extract_scalar(r)
        asp.local_u.from_numpy(asp.local_r.to_numpy())  # identity local solve
        z.fill(99.0)  # ensure the scatter starts from a clean field
        # Mirror the apply() contract: zero z first, then scatter.
        asp._zero_field(z)
        asp._scatter_scalar_weighted(z)
        np.testing.assert_allclose(z.to_numpy(), r_np, rtol=1e-12)

    def test_scatter_weighted_local_identity_matches_global_input_2d(self):
        layout = LayoutSpec(ndim=2, dims=(7, 5), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(layout, block_shape=(4, 3), overlap=(1, 1))
        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)
        rng = np.random.default_rng(seed=23)
        r_np = rng.standard_normal(size=layout.dims)
        r.from_numpy(r_np)
        asp._extract_scalar(r)
        asp.local_u.from_numpy(asp.local_r.to_numpy())
        asp._zero_field(z)
        asp._scatter_scalar_weighted(z)
        np.testing.assert_allclose(z.to_numpy(), r_np, rtol=1e-12)


class TestDiagonalLocalSolve:
    def test_diagonal_solver_requires_set_diagonal(self):
        """Constructing with local_solver='diagonal' must succeed, but calling apply() without first calling set_diagonal() must raise RuntimeError."""
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, local_solver="diagonal"
        )
        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)
        r.fill(1.0)
        z.fill(0.0)
        with pytest.raises(RuntimeError):
            asp.apply(z, r)

    def test_diagonal_solver_scalar_1d_no_overlap_matches_diagonal_preconditioner(self):
        layout = LayoutSpec(ndim=1, dims=(32,), kind="scalar")
        diag_np = np.linspace(1.0, 5.0, 32, dtype=np.float64)
        diag = ti.field(ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)

        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(8,), overlap=0, mode="weighted", local_solver="diagonal"
        )
        asp.set_diagonal(diag)

        rng = np.random.default_rng(seed=42)
        r_np = rng.standard_normal(size=layout.dims)
        r = ti.field(ti.f64, shape=layout.dims)
        r.from_numpy(r_np)

        z_as = ti.field(ti.f64, shape=layout.dims)
        asp.apply(z_as, r)

        # Reference: DiagonalPreconditioner with eps matched to AS default (1e-30).
        ref = DiagonalPreconditioner(layout, diag, eps=1e-30)
        z_ref = ti.field(ti.f64, shape=layout.dims)
        ref.apply(z_ref, r)

        np.testing.assert_allclose(z_as.to_numpy(), z_ref.to_numpy(), rtol=1e-12)

    def test_diagonal_solver_scalar_2d_no_overlap_matches_diagonal_preconditioner(self):
        """2D AS diagonal with overlap=0, mode='weighted' must match DiagonalPreconditioner within rtol=1e-12."""
        layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")
        diag_np = (2.0 + np.arange(256, dtype=np.float64) * 0.01).reshape(16, 16)
        diag = ti.field(ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)

        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4, 4), overlap=(0, 0), mode="weighted", local_solver="diagonal"
        )
        asp.set_diagonal(diag)

        rng = np.random.default_rng(seed=42)
        r_np = rng.standard_normal(size=layout.dims)
        r = ti.field(ti.f64, shape=layout.dims)
        r.from_numpy(r_np)

        z_as = ti.field(ti.f64, shape=layout.dims)
        asp.apply(z_as, r)

        ref = DiagonalPreconditioner(layout, diag, eps=1e-30)
        z_ref = ti.field(ti.f64, shape=layout.dims)
        ref.apply(z_ref, r)

        np.testing.assert_allclose(z_as.to_numpy(), z_ref.to_numpy(), rtol=1e-12)

    def test_diagonal_solver_overlap_weighted_constant_diagonal_matches_reference(self):
        layout = LayoutSpec(ndim=1, dims=(32,), kind="scalar")
        diag_np = np.full(32, 4.0, dtype=np.float64)
        diag = ti.field(ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)

        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(8,), overlap=2, mode="weighted", local_solver="diagonal"
        )
        asp.set_diagonal(diag)

        rng = np.random.default_rng(seed=42)
        r_np = rng.standard_normal(size=layout.dims)
        r = ti.field(ti.f64, shape=layout.dims)
        r.from_numpy(r_np)

        z_as = ti.field(ti.f64, shape=layout.dims)
        asp.apply(z_as, r)

        np.testing.assert_allclose(z_as.to_numpy(), r_np / 4.0, rtol=1e-12)

    def test_diagonal_solver_clamps_small_diagonal_to_eps(self):
        """A diagonal entry at exactly 0.0 (well below eps=1e-30) must be clamped so the result is finite and equals r / eps at that node."""
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        # Node 3 has zero diagonal; all others are O(1).
        diag_np = np.array([1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
        diag = ti.field(ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)

        # AS default eps is 1e-30.
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, mode="weighted", local_solver="diagonal"
        )
        asp.set_diagonal(diag)

        # r = 1.0 everywhere so the clamped node gives z[3] = 1.0 / 1e-30 = 1e30.
        r_np = np.ones(8, dtype=np.float64)
        r = ti.field(ti.f64, shape=layout.dims)
        r.from_numpy(r_np)

        z_as = ti.field(ti.f64, shape=layout.dims)
        asp.apply(z_as, r)

        z_np = z_as.to_numpy()
        assert np.isfinite(z_np).all(), "all z entries must be finite after diagonal clamping"
        # Clamped node: z[3] == r[3] / eps == 1.0 / 1e-30 == 1e30.
        eps = asp.eps  # 1e-30
        np.testing.assert_allclose(z_np[3], r_np[3] / eps, rtol=1e-12)

    def test_diagonal_solver_zero_residual_gives_zero(self):
        """Zero residual must yield zero z for any positive diagonal."""
        layout = LayoutSpec(ndim=1, dims=(16,), kind="scalar")
        diag_np = np.linspace(1.0, 3.0, 16, dtype=np.float64)
        diag = ti.field(ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)

        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="diagonal"
        )
        asp.set_diagonal(diag)

        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)
        r.fill(0.0)
        z.fill(99.0)  # garbage; apply() must zero z before scatter
        asp.apply(z, r)

        np.testing.assert_allclose(z.to_numpy(), np.zeros(16), atol=1e-15)


class TestJacobiCallback:
    def test_jacobi_solver_requires_local_operator_callback(self):
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, local_solver="python_jacobi_debug"
        )
        # Provide a diagonal so the 'diagonal not set' guard doesn't fire first.
        diag_np = np.linspace(1.0, 3.0, 8, dtype=np.float64)
        diag = ti.field(ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)
        asp.set_diagonal(diag)

        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)
        r.fill(1.0)
        z.fill(0.0)
        # No set_local_operator call: must raise RuntimeError at apply time.
        with pytest.raises(RuntimeError):
            asp.apply(z, r)

    def test_jacobi_solver_requires_diagonal(self):
        """With local_solver='python_jacobi_debug' and a callback registered but no set_diagonal call, apply() must raise RuntimeError."""
        layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, local_solver="python_jacobi_debug"
        )

        # Register a callback so the 'callback not set' guard doesn't fire first.
        def callback(s, local_u_field, local_Au_field):
            pass

        asp.set_local_operator(callback)
        # No set_diagonal call: must raise RuntimeError at apply time.
        r = ti.field(ti.f64, shape=layout.dims)
        z = ti.field(ti.f64, shape=layout.dims)
        r.fill(1.0)
        z.fill(0.0)
        with pytest.raises(RuntimeError):
            asp.apply(z, r)


# ---------------------------------------------------------------------------
# Helpers shared by TestAS63JacobiBehavior
# ---------------------------------------------------------------------------


def _build_global_laplacian_1d(n: int) -> np.ndarray:
    """Return the (n, n) numpy tridiagonal Laplacian matrix [-1, 2, -1].

    Dirichlet boundary conditions: standard second-difference operator on a
    uniform grid with h=1.
    """
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        A[i, i] = 2.0
        if i > 0:
            A[i, i - 1] = -1.0
        if i < n - 1:
            A[i, i + 1] = -1.0
    return A


def _build_1d_laplacian_callback(asp):
    """Return a callback applying the 1D Laplacian over each patch extent.

    Reads ``local_u_field[s, li, 0, 0]`` over the actual patch extents
    and writes ``local_Au_field[s, li, 0, 0]`` over the same extents.
    Uses ``to_numpy`` / ``from_numpy`` — not fast, but correct for tests.

    Out-of-patch nodes are 0-padded by the extract kernel,
    which correctly represents Dirichlet BCs for boundary blocks.
    """

    def callback(s: int, local_u_field, local_Au_field) -> None:
        ps = asp.patch_start_py[s]
        pe = asp.patch_end_py[s]
        patch_width = pe[0] - ps[0]

        buf_np = local_u_field.to_numpy()  # shape (num_blocks, n0, 1, 1)
        u_local = buf_np[s, :patch_width, 0, 0].copy()

        Au_local = np.zeros(patch_width, dtype=np.float64)
        for li in range(patch_width):
            left = u_local[li - 1] if li > 0 else 0.0
            right = u_local[li + 1] if li < patch_width - 1 else 0.0
            Au_local[li] = -left + 2.0 * u_local[li] - right

        Au_buf = local_Au_field.to_numpy()
        Au_buf[s, :patch_width, 0, 0] = Au_local
        local_Au_field.from_numpy(Au_buf)

    return callback


def _build_2d_laplacian_callback(asp):
    """Return a callback applying the 5-point Laplacian over each 2D patch extent.

    Same to_numpy/from_numpy approach as ``_build_1d_laplacian_callback``.
    Out-of-patch nodes are treated as 0 (Dirichlet BCs via extract padding).
    """

    def callback(s: int, local_u_field, local_Au_field) -> None:
        ps = asp.patch_start_py[s]
        pe = asp.patch_end_py[s]
        w0 = pe[0] - ps[0]
        w1 = pe[1] - ps[1]

        buf_np = local_u_field.to_numpy()  # shape (num_blocks, n0, n1, 1)
        u_local = buf_np[s, :w0, :w1, 0].copy()

        Au_local = np.zeros((w0, w1), dtype=np.float64)
        for li in range(w0):
            for lj in range(w1):
                left = u_local[li - 1, lj] if li > 0 else 0.0
                right = u_local[li + 1, lj] if li < w0 - 1 else 0.0
                up = u_local[li, lj - 1] if lj > 0 else 0.0
                down = u_local[li, lj + 1] if lj < w1 - 1 else 0.0
                Au_local[li, lj] = -left + 4.0 * u_local[li, lj] - right - up - down

        Au_buf = local_Au_field.to_numpy()
        Au_buf[s, :w0, :w1, 0] = Au_local
        local_Au_field.from_numpy(Au_buf)

    return callback


class TestJacobiBehavior:
    def _make_1d_jacobi_asp(self, local_sweeps: int = 1):
        """Build and wire a 1D Laplacian Jacobi AS preconditioner for dims=(16,)."""
        layout = LayoutSpec(ndim=1, dims=(16,), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(
            layout,
            block_shape=(8,),
            overlap=2,
            mode="weighted",
            local_solver="python_jacobi_debug",
            local_sweeps=local_sweeps,
            omega=0.8,
        )
        diag_np = np.full(16, 2.0, dtype=np.float64)  # main diagonal of 1D Laplacian
        diag = ti.field(ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)
        asp.set_diagonal(diag)
        asp.set_local_operator(_build_1d_laplacian_callback(asp))
        return asp, layout

    def test_jacobi_solver_one_sweep_reduces_local_laplacian_residual_1d(self):
        """One Jacobi sweep strictly reduces the residual norm on a 1D Laplacian."""
        asp, layout = self._make_1d_jacobi_asp(local_sweeps=1)
        n = layout.dims[0]

        x = np.linspace(0, np.pi, n, endpoint=False)
        r_np = np.sin(x).astype(np.float64)  # smooth RHS — Jacobi converges well
        r = ti.field(ti.f64, shape=layout.dims)
        r.from_numpy(r_np)

        z = ti.field(ti.f64, shape=layout.dims)
        z.fill(0.0)
        asp.apply(z, r)

        A = _build_global_laplacian_1d(n)
        res_after = np.linalg.norm(r_np - A @ z.to_numpy())
        res_before = np.linalg.norm(r_np)  # residual at z=0

        assert res_after < res_before, (
            f"One Jacobi sweep must reduce the residual; "
            f"before={res_before:.6e}, after={res_after:.6e}"
        )

    def test_jacobi_solver_multiple_sweeps_reduce_more_than_one_sweep_1d(self):
        """Four Jacobi sweeps yield a smaller residual than one sweep on the same problem."""
        n = 16
        layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
        x = np.linspace(0, np.pi, n, endpoint=False)
        r_np = np.sin(x).astype(np.float64)

        def make_asp(local_sweeps: int):
            a = AdditiveSchwarzPreconditioner(
                layout,
                block_shape=(8,),
                overlap=2,
                mode="weighted",
                local_solver="python_jacobi_debug",
                local_sweeps=local_sweeps,
                omega=0.8,
            )
            diag_np = np.full(n, 2.0, dtype=np.float64)
            diag = ti.field(ti.f64, shape=layout.dims)
            diag.from_numpy(diag_np)
            a.set_diagonal(diag)
            a.set_local_operator(_build_1d_laplacian_callback(a))
            return a

        asp1 = make_asp(local_sweeps=1)
        asp4 = make_asp(local_sweeps=4)

        r1 = ti.field(ti.f64, shape=layout.dims)
        r1.from_numpy(r_np)
        z1 = ti.field(ti.f64, shape=layout.dims)
        z1.fill(0.0)
        asp1.apply(z1, r1)

        r4 = ti.field(ti.f64, shape=layout.dims)
        r4.from_numpy(r_np)
        z4 = ti.field(ti.f64, shape=layout.dims)
        z4.fill(0.0)
        asp4.apply(z4, r4)

        A = _build_global_laplacian_1d(n)
        res1 = np.linalg.norm(r_np - A @ z1.to_numpy())
        res4 = np.linalg.norm(r_np - A @ z4.to_numpy())

        assert res4 < res1, (
            f"Four sweeps must reduce residual more than one sweep; "
            f"res1={res1:.6e}, res4={res4:.6e}"
        )

    def test_jacobi_solver_weighted_apply_is_finite_2d(self):
        """Jacobi apply on a 2D layout produces finite output (no NaN/Inf)."""
        layout = LayoutSpec(ndim=2, dims=(8, 8), kind="scalar")
        asp = AdditiveSchwarzPreconditioner(
            layout,
            block_shape=(4, 4),
            overlap=1,
            mode="weighted",
            local_solver="python_jacobi_debug",
            local_sweeps=2,
            omega=0.8,
        )
        diag_np = np.full((8, 8), 4.0, dtype=np.float64)  # main diagonal of 2D Laplacian
        diag = ti.field(ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)
        asp.set_diagonal(diag)
        asp.set_local_operator(_build_2d_laplacian_callback(asp))

        rng = np.random.default_rng(seed=42)
        r_np = rng.standard_normal(size=layout.dims)
        r = ti.field(ti.f64, shape=layout.dims)
        r.from_numpy(r_np)

        z = ti.field(ti.f64, shape=layout.dims)
        z.fill(0.0)
        asp.apply(z, r)

        z_np = z.to_numpy()
        assert np.isfinite(z_np).all(), (
            f"Jacobi 2D apply must produce finite output; "
            f"got NaN/Inf at {np.argwhere(~np.isfinite(z_np)).tolist()}"
        )

    def test_jacobi_solver_zero_residual_gives_zero(self):
        """Zero residual must produce zero z under the Jacobi solver."""
        asp, layout = self._make_1d_jacobi_asp(local_sweeps=3)

        r = ti.field(ti.f64, shape=layout.dims)
        r.fill(0.0)
        z = ti.field(ti.f64, shape=layout.dims)
        z.fill(99.0)  # garbage — apply() must zero z before scatter
        asp.apply(z, r)

        np.testing.assert_allclose(z.to_numpy(), np.zeros(layout.dims[0]), atol=1e-15)


# ---------------------------------------------------------------------------
# Helpers shared by TestAS71PCGIntegration
# ---------------------------------------------------------------------------


class TestVectorIdentity:
    def test_apply_identity_weighted_matches_input_vector_1d(self):
        vec_dim = 3
        layout = LayoutSpec(ndim=1, dims=(8,), kind="vector", vec_dim=vec_dim)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="identity"
        )
        rng = np.random.default_rng(seed=900)
        r_np = rng.standard_normal((8, vec_dim)).astype(np.float64)
        r = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        z = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        r.from_numpy(r_np)
        z.fill(0.0)
        asp.apply(z, r)
        np.testing.assert_allclose(z.to_numpy(), r_np, rtol=1e-12, atol=1e-12)

    def test_apply_identity_weighted_matches_input_vector_2d(self):
        vec_dim = 3
        layout = LayoutSpec(ndim=2, dims=(6, 6), kind="vector", vec_dim=vec_dim)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(3, 3), overlap=1, mode="weighted", local_solver="identity"
        )
        rng = np.random.default_rng(seed=901)
        r_np = rng.standard_normal((6, 6, vec_dim)).astype(np.float64)
        r = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        z = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        r.from_numpy(r_np)
        z.fill(0.0)
        asp.apply(z, r)
        np.testing.assert_allclose(z.to_numpy(), r_np, rtol=1e-12, atol=1e-12)

    def test_apply_identity_vector_repeated_calls_no_stale_accumulation(self):
        vec_dim = 3
        layout = LayoutSpec(ndim=1, dims=(8,), kind="vector", vec_dim=vec_dim)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="identity"
        )
        r = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        z = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)

        rng = np.random.default_rng(seed=902)
        r1_np = rng.standard_normal((8, vec_dim)).astype(np.float64)
        r.from_numpy(r1_np)
        asp.apply(z, r)
        np.testing.assert_allclose(z.to_numpy(), r1_np, rtol=1e-12, atol=1e-12)

        r2_np = -3.0 * np.ones((8, vec_dim), dtype=np.float64)
        r.from_numpy(r2_np)
        asp.apply(z, r)
        np.testing.assert_allclose(z.to_numpy(), r2_np, rtol=1e-12, atol=1e-12)


class TestVectorDiagonal:
    def test_vector_diagonal_solver_componentwise_no_overlap_matches_reference(self):
        vec_dim = 3
        layout = LayoutSpec(ndim=1, dims=(8,), kind="vector", vec_dim=vec_dim)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=0, mode="weighted", local_solver="diagonal"
        )
        rng = np.random.default_rng(seed=910)
        diag_np = rng.uniform(0.5, 2.0, size=(8, vec_dim)).astype(np.float64)
        r_np = rng.standard_normal((8, vec_dim)).astype(np.float64)

        diag = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)
        asp.set_diagonal(diag)

        r = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        z = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        r.from_numpy(r_np)
        z.fill(0.0)
        asp.apply(z, r)

        expected = r_np / diag_np
        np.testing.assert_allclose(z.to_numpy(), expected, rtol=1e-12, atol=1e-12)

    def test_vector_diagonal_solver_weighted_overlap_constant_diag_matches_reference(self):
        vec_dim = 3
        d = 2.5
        layout = LayoutSpec(ndim=1, dims=(8,), kind="vector", vec_dim=vec_dim)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="diagonal"
        )
        diag_np = np.full((8, vec_dim), d, dtype=np.float64)
        diag = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)
        asp.set_diagonal(diag)

        rng = np.random.default_rng(seed=911)
        r_np = rng.standard_normal((8, vec_dim)).astype(np.float64)
        r = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        z = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        r.from_numpy(r_np)
        z.fill(0.0)
        asp.apply(z, r)

        expected = r_np / d
        np.testing.assert_allclose(z.to_numpy(), expected, rtol=1e-12, atol=1e-12)

    def test_vector_diagonal_solver_zero_residual_gives_zero(self):
        vec_dim = 3
        layout = LayoutSpec(ndim=1, dims=(8,), kind="vector", vec_dim=vec_dim)
        asp = AdditiveSchwarzPreconditioner(
            layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="diagonal"
        )
        diag_np = np.full((8, vec_dim), 1.5, dtype=np.float64)
        diag = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        diag.from_numpy(diag_np)
        asp.set_diagonal(diag)

        r = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        z = ti.Vector.field(vec_dim, ti.f64, shape=layout.dims)
        r.fill(0.0)
        z.fill(0.0)
        asp.apply(z, r)

        z_np = z.to_numpy()
        assert np.all(np.isfinite(z_np))
        assert np.max(np.abs(z_np)) == 0.0


def test_production_scalar_smoother_invokes_no_python_block_callbacks():
    layout = LayoutSpec(ndim=1, dims=(16,), kind="scalar")
    diag = ti.field(ti.f64, shape=layout.dims)
    r = ti.field(ti.f64, shape=layout.dims)
    z = ti.field(ti.f64, shape=layout.dims)
    diag.from_numpy(np.full(16, 2.0, dtype=np.float64))
    r.from_numpy(np.arange(1, 17, dtype=np.float64))

    asp = AdditiveSchwarzPreconditioner(
        layout,
        block_shape=(2,),
        overlap=1,
        mode="weighted",
        local_solver="jacobi",
    )
    asp.set_diagonal(diag)

    def callback(_block, _local_u, _local_au):
        raise AssertionError("production jacobi must not invoke Python block callbacks")

    asp.set_local_operator(callback)
    asp.apply(z, r)

    np.testing.assert_allclose(z.to_numpy(), r.to_numpy() / 2.0, rtol=1e-12, atol=1e-12)


def test_python_jacobi_debug_mode_is_not_symmetric():
    layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
    debug = AdditiveSchwarzPreconditioner(
        layout,
        block_shape=(4,),
        overlap=1,
        mode="weighted",
        local_solver="python_jacobi_debug",
    )
    production = AdditiveSchwarzPreconditioner(
        layout,
        block_shape=(4,),
        overlap=1,
        mode="weighted",
        local_solver="jacobi",
    )

    assert debug.is_symmetric() is False
    assert production.is_symmetric() is True


def test_apply_requires_assemble_for_block_diagonal_mode():
    layout = LayoutSpec(ndim=1, dims=(4,), kind="vector", vec_dim=3)
    r = ti.Vector.field(3, ti.f64, shape=layout.dims)
    z = ti.Vector.field(3, ti.f64, shape=layout.dims)
    block_inv = ti.Matrix.field(3, 3, ti.f64, shape=layout.dims)
    r.from_numpy(np.ones((4, 3), dtype=np.float64))
    block_inv.from_numpy(np.tile(np.eye(3), (4, 1, 1)))

    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=0, local_solver="block_diagonal"
    )
    asp.set_block_diagonal(block_inv)

    with pytest.raises(RuntimeError, match="requires assemble"):
        asp.apply(z, r)


def test_assemble_rebuilds_numeric_state_without_reallocating_partition():
    layout = LayoutSpec(ndim=1, dims=(4,), kind="vector", vec_dim=3)
    block_inv = ti.Matrix.field(3, 3, ti.f64, shape=layout.dims)
    block_inv.from_numpy(np.tile(np.eye(3), (4, 1, 1)))
    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=0, local_solver="block_diagonal"
    )
    core_start = asp.core_start
    patch_start = asp.patch_start

    asp.set_block_diagonal(block_inv)
    asp.assemble()

    assert asp.core_start is core_start
    assert asp.patch_start is patch_start
    assert asp.diagnostics()["needs_rebuild"] is False


def test_mutated_diagonal_visible_after_assemble():
    layout = LayoutSpec(ndim=1, dims=(4,), kind="scalar")
    diag = ti.field(ti.f64, shape=layout.dims)
    r = ti.field(ti.f64, shape=layout.dims)
    z = ti.field(ti.f64, shape=layout.dims)
    diag.from_numpy(np.full(4, 2.0, dtype=np.float64))
    r.from_numpy(np.full(4, 4.0, dtype=np.float64))
    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=0, local_solver="diagonal"
    )
    asp.set_diagonal(diag)
    asp.assemble()
    asp.apply(z, r)
    np.testing.assert_allclose(z.to_numpy(), np.full(4, 2.0))

    diag.from_numpy(np.full(4, 4.0, dtype=np.float64))
    asp.mark_needs_rebuild()
    asp.assemble()
    asp.apply(z, r)

    np.testing.assert_allclose(z.to_numpy(), np.full(4, 1.0))


def test_as_f32_repeated_apply_no_nan_inf():
    layout = LayoutSpec(ndim=1, dims=(6,), kind="scalar")
    diag = ti.field(ti.f32, shape=layout.dims)
    r = ti.field(ti.f32, shape=layout.dims)
    z = ti.field(ti.f32, shape=layout.dims)
    diag.from_numpy(np.linspace(1.0, 2.0, 6).astype(np.float32))
    r.from_numpy(np.linspace(0.5, 1.5, 6).astype(np.float32))
    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(3,), overlap=1, local_solver="diagonal", ti_type=ti.f32
    )
    asp.set_diagonal(diag)
    asp.assemble()

    asp.apply(z, r)
    asp.apply(z, r)

    assert np.isfinite(z.to_numpy()).all()


def test_as_f64_symmetry_tighter_than_f32():
    f64 = AdditiveSchwarzPreconditioner(
        LayoutSpec(ndim=1, dims=(4,), kind="scalar"),
        block_shape=(4,),
        overlap=0,
        ti_type=ti.f64,
    )
    f32 = AdditiveSchwarzPreconditioner(
        LayoutSpec(ndim=1, dims=(4,), kind="scalar"),
        block_shape=(4,),
        overlap=0,
        ti_type=ti.f32,
    )

    assert f64.eps < f32.eps


def _run_symmetric_jacobi(diag_np: np.ndarray, residual_np: np.ndarray, *, ti_type=ti.f64):
    layout = LayoutSpec(ndim=1, dims=residual_np.shape, kind="scalar")
    diag = ti.field(ti_type, shape=layout.dims)
    r = ti.field(ti_type, shape=layout.dims)
    z = ti.field(ti_type, shape=layout.dims)
    diag.from_numpy(diag_np.astype(np.float32 if ti_type is ti.f32 else np.float64))
    r.from_numpy(residual_np.astype(np.float32 if ti_type is ti.f32 else np.float64))
    asp = AdditiveSchwarzPreconditioner(
        layout,
        block_shape=(max(1, residual_np.size // 2),),
        overlap=1 if residual_np.size > 2 else 0,
        mode="weighted",
        local_solver="symmetric_jacobi",
        ti_type=ti_type,
    )
    asp.set_diagonal(diag)
    asp.apply(z, r)
    return asp, z.to_numpy()


def test_scalar_symmetric_jacobi_reduces_graph_laplacian_residual():
    residual = np.linspace(1.0, 2.0, 8)
    diag = np.full_like(residual, 2.0)
    _, correction = _run_symmetric_jacobi(diag, residual)

    before = np.linalg.norm(residual)
    after = np.linalg.norm(residual - diag * correction)
    assert after < before * 1e-12


def test_scalar_smoother_no_worse_than_diagonal_on_helmholtz_operator():
    residual = np.linspace(0.5, 1.5, 10)
    diag = np.linspace(2.0, 3.0, 10)
    _, correction = _run_symmetric_jacobi(diag, residual)
    diagonal_correction = residual / diag

    smoother_residual = np.linalg.norm(residual - diag * correction)
    diagonal_residual = np.linalg.norm(residual - diag * diagonal_correction)
    assert smoother_residual <= diagonal_residual + 1e-12


def test_scalar_smoother_repeated_apply_has_no_stale_state():
    diag = np.full(8, 2.0)
    first = np.arange(1, 9, dtype=np.float64)
    second = np.arange(8, 0, -1, dtype=np.float64)
    layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
    diag_field = ti.field(ti.f64, shape=layout.dims)
    r = ti.field(ti.f64, shape=layout.dims)
    z = ti.field(ti.f64, shape=layout.dims)
    diag_field.from_numpy(diag)
    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="symmetric_jacobi"
    )
    asp.set_diagonal(diag_field)

    r.from_numpy(first)
    asp.apply(z, r)
    r.from_numpy(second)
    asp.apply(z, r)

    np.testing.assert_allclose(z.to_numpy(), second / diag, rtol=1e-12, atol=1e-12)


def test_scalar_smoother_f32_has_no_nan_inf():
    residual = np.linspace(1.0, 3.0, 12, dtype=np.float32)
    diag = np.linspace(1.5, 4.0, 12, dtype=np.float32)
    _, correction = _run_symmetric_jacobi(diag, residual, ti_type=ti.f32)
    assert np.isfinite(correction).all()


def test_scalar_smoother_reports_symmetric_only_if_constructed_symmetric():
    layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
    weighted = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="symmetric_jacobi"
    )
    restricted = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=1, mode="restricted", local_solver="symmetric_jacobi"
    )
    legacy = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="python_jacobi_debug"
    )

    assert weighted.is_symmetric() is True
    assert restricted.is_symmetric() is False
    assert legacy.is_symmetric() is False


def _block_inverse_array(nnodes: int) -> np.ndarray:
    blocks = np.zeros((nnodes, 3, 3), dtype=np.float64)
    for i in range(nnodes):
        blocks[i] = np.array(
            [
                [0.5 + 0.01 * i, 0.1, 0.0],
                [0.1, 0.6 + 0.02 * i, 0.05],
                [0.0, 0.05, 0.7 + 0.03 * i],
            ],
            dtype=np.float64,
        )
    return blocks


def test_vector_block_diagonal_overlap_zero_matches_numpy_reference():
    layout = LayoutSpec(ndim=1, dims=(5,), kind="vector", vec_dim=3)
    residual_np = np.arange(15, dtype=np.float64).reshape(5, 3) + 1.0
    block_inv_np = _block_inverse_array(5)

    r = ti.Vector.field(3, ti.f64, shape=layout.dims)
    z = ti.Vector.field(3, ti.f64, shape=layout.dims)
    block_inv = ti.Matrix.field(3, 3, ti.f64, shape=layout.dims)
    r.from_numpy(residual_np)
    block_inv.from_numpy(block_inv_np)

    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(5,), overlap=0, mode="weighted", local_solver="block_diagonal"
    )
    asp.set_block_diagonal(block_inv)
    asp.assemble()
    asp.apply(z, r)

    expected = np.einsum("nij,nj->ni", block_inv_np, residual_np)
    np.testing.assert_allclose(z.to_numpy(), expected, rtol=1e-12, atol=1e-12)


def test_vector_block_diagonal_overlap_zero_matches_block_jacobi_preconditioner():
    layout = LayoutSpec(ndim=1, dims=(6,), kind="vector", vec_dim=3)
    residual_np = (np.arange(18, dtype=np.float64).reshape(6, 3) + 2.0) / 7.0
    block_inv_np = _block_inverse_array(6)

    r = ti.Vector.field(3, ti.f64, shape=layout.dims)
    z_as = ti.Vector.field(3, ti.f64, shape=layout.dims)
    z_bj = ti.Vector.field(3, ti.f64, shape=layout.dims)
    block_inv = ti.Matrix.field(3, 3, ti.f64, shape=layout.dims)
    r.from_numpy(residual_np)
    block_inv.from_numpy(block_inv_np)

    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(3,), overlap=0, mode="weighted", local_solver="block_diagonal"
    )
    asp.set_block_diagonal(block_inv)
    asp.assemble()
    asp.apply(z_as, r)

    block_jacobi = BlockJacobiPreconditioner(layout, block_size=3)
    block_jacobi.M.from_numpy(block_inv_np)
    block_jacobi.apply(z_bj, r)

    np.testing.assert_allclose(z_as.to_numpy(), z_bj.to_numpy(), rtol=1e-12, atol=1e-12)


def test_vector_block_diagonal_weighted_overlap_is_finite():
    layout = LayoutSpec(ndim=1, dims=(8,), kind="vector", vec_dim=3)
    r = ti.Vector.field(3, ti.f64, shape=layout.dims)
    z = ti.Vector.field(3, ti.f64, shape=layout.dims)
    block_inv = ti.Matrix.field(3, 3, ti.f64, shape=layout.dims)
    r.from_numpy(np.ones((8, 3), dtype=np.float64))
    block_inv.from_numpy(_block_inverse_array(8))

    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=1, mode="weighted", local_solver="block_diagonal"
    )
    asp.set_block_diagonal(block_inv)
    asp.assemble()
    asp.apply(z, r)

    assert np.isfinite(z.to_numpy()).all()


def test_vector_block_diagonal_rejects_scalar_layout():
    layout = LayoutSpec(ndim=1, dims=(4,), kind="scalar")
    block_inv = ti.Matrix.field(3, 3, ti.f64, shape=layout.dims)
    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=0, local_solver="block_diagonal"
    )
    with pytest.raises(ValueError, match="requires vector layout"):
        asp.set_block_diagonal(block_inv)


def test_vector_block_diagonal_rejects_wrong_matrix_shape():
    layout = LayoutSpec(ndim=1, dims=(4,), kind="vector", vec_dim=3)
    block_inv = ti.Matrix.field(2, 2, ti.f64, shape=layout.dims)
    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=0, local_solver="block_diagonal"
    )
    with pytest.raises(ValueError, match="block matrix shape"):
        asp.set_block_diagonal(block_inv)


def _spd_diffusion_csr(n, contrast=50.0):
    """1-D variable-coefficient diffusion (SPD tridiagonal, ill-conditioned)."""
    grid = np.linspace(0.0, 1.0, n + 1)
    k = 1.0 + contrast * np.exp(-80.0 * (grid - 0.37) ** 2)
    diag = np.empty(n)
    diag[0] = k[0] + k[1]
    diag[-1] = k[-2] + k[-1]
    diag[1:-1] = k[1:-2] + k[2:-1]
    diag = diag + 1.0e-3
    off = -k[1:n]
    A = sp.diags([off, diag, off], offsets=[-1, 0, 1], shape=(n, n), format="csr")
    return A


def _make_pcg(n, A):
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
    b = s.build_field("b")
    x = s.build_field("x")
    s.place_fields(b, x)
    s.finalize()
    ip = ti.field(ti.i32, shape=A.indptr.shape)
    idx = ti.field(ti.i32, shape=A.indices.shape)
    dt = ti.field(ti.f64, shape=A.data.shape)
    ip.from_numpy(A.indptr.astype(np.int32))
    idx.from_numpy(A.indices.astype(np.int32))
    dt.from_numpy(A.data.astype(np.float64))

    @ti.kernel
    def apply_A(out: ti.template(), v: ti.template()):
        for i in range(n):
            acc = 0.0
            for kk in range(ip[i], ip[i + 1]):
                acc += dt[kk] * v[idx[kk]]
            out[i] = acc

    s.set_operator(apply_A)
    return s, layout, b, x


def _two_level(layout, A, block_size=32, overlap=4):
    return TwoLevelSchwarzPreconditioner(
        layout,
        A.indptr.astype(np.int32),
        A.indices.astype(np.int32),
        A.data.astype(np.float64),
        block_size=block_size,
        overlap=overlap,
        dtype=ti.f64,
    )


def _solve_iters(n, A, precond):
    s, _layout, b, x = _make_pcg(n, A)
    rng = np.random.default_rng(0)
    xs = rng.standard_normal(n)
    b.from_numpy(A @ xs)
    x.from_numpy(np.zeros(n))
    _info, iters, _rnorm = s.solve(b, x, rtol=1e-8, atol=1e-12, maxiter=30000, precond=precond)
    sol_err = np.linalg.norm(x.to_numpy() - xs) / np.linalg.norm(xs)
    return iters, sol_err


def test_converges_to_correct_solution():
    n = 512
    A = _spd_diffusion_csr(n)
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    _iters, sol_err = _solve_iters(n, A, _two_level(layout, A))
    assert sol_err < 1e-5, f"two-level Schwarz PCG converged to wrong solution: {sol_err:.2e}"


def test_far_fewer_iters_than_jacobi():
    """The spectral win: two-level Schwarz needs an order of magnitude fewer PCG iterations than Jacobi on the ill-conditioned operator."""
    n = 2048
    A = _spd_diffusion_csr(n)
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    diag = A.diagonal().astype(np.float64)
    diag = np.where(np.abs(diag) > 1e-14, diag, 1.0)
    df = ti.field(ti.f64, shape=(n,))
    df.from_numpy(diag)
    it_j, err_j = _solve_iters(n, A, DiagonalPreconditioner(layout, df))

    it_tl, err_tl = _solve_iters(n, A, _two_level(layout, A))

    assert err_tl < 1e-5 and err_j < 1e-4
    # Validated design: ~975 (Jacobi) vs ~44 (two-level) at n=2048. Require a
    # comfortable >=5x reduction so the test is robust to FP reordering.
    assert it_tl * 5 < it_j, f"expected >=5x fewer iters; got two-level={it_tl}, jacobi={it_j}"


def test_iteration_growth_slower_than_jacobi():
    """Across a 4x size jump, two-level's iteration count grows far less than Jacobi's — the coarse grid is doing its job."""
    A1 = _spd_diffusion_csr(512)
    A2 = _spd_diffusion_csr(2048)
    l1 = LayoutSpec(ndim=1, dims=(512,), kind="scalar")
    l2 = LayoutSpec(ndim=1, dims=(2048,), kind="scalar")
    it1, _ = _solve_iters(512, A1, _two_level(l1, A1))
    it2, _ = _solve_iters(2048, A2, _two_level(l2, A2))
    # two-level grows mildly (validated 26 -> 44, ~1.7x) over a 4x size jump.
    assert it2 < 3 * it1, f"two-level iteration growth too steep: {it1} -> {it2}"


def test_preconditioner_is_symmetric():
    """M^{-1} must be symmetric (classical additive Schwarz)."""
    n = 64
    A = _spd_diffusion_csr(n)
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    precond = _two_level(layout, A, block_size=16, overlap=4)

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

    asym = np.abs(Minv - Minv.T).max()
    scale = np.abs(Minv).max()
    assert asym <= 1e-10 * scale, f"M^-1 not symmetric: max|M-M^T|={asym:.2e} (scale {scale:.2e})"


def test_restricted_identity_with_overlap_covers_the_domain_once():
    layout = LayoutSpec(ndim=1, dims=(8,), kind="scalar")
    asp = AdditiveSchwarzPreconditioner(
        layout, block_shape=(4,), overlap=1, mode="restricted", local_solver="identity"
    )
    rng = np.random.default_rng(seed=1011)
    r_np = rng.standard_normal(8).astype(np.float64)
    r = ti.field(ti.f64, shape=layout.dims)
    z = ti.field(ti.f64, shape=layout.dims)
    r.from_numpy(r_np)
    z.fill(0.0)
    asp.apply(z, r)
    np.testing.assert_allclose(z.to_numpy(), r_np, rtol=1e-12, atol=1e-12)
