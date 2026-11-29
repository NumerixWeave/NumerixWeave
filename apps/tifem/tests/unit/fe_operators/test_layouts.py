"""LayoutSpec/BlockLayout field construction and the gather/scatter kernels."""

import numpy as np
import pytest
import taichi as ti

from tifem.fe_operators.layouts import (
    BlockLayout,
    LayoutSpec,
    gather_kernel,
    scatter_add_kernel,
    scatter_set_kernel,
)


@pytest.mark.taichi
class TestGatherScatterKernels:
    def test_gather_kernel_extracts_block(self):
        global_vec = ti.field(dtype=ti.f64, shape=(100,))
        global_vec.from_numpy(np.arange(100, dtype=np.float64))
        out_block = ti.field(dtype=ti.f64, shape=(10,))

        gather_kernel(global_vec, offset=20, out_block=out_block)

        np.testing.assert_array_equal(out_block.to_numpy(), np.arange(20, 30, dtype=np.float64))

    def test_scatter_set_kernel_writes_only_the_block(self):
        in_block = ti.field(dtype=ti.f64, shape=(10,))
        in_block.fill(99.0)
        global_vec = ti.field(dtype=ti.f64, shape=(100,))
        global_vec.fill(0.0)

        scatter_set_kernel(in_block, offset=20, global_vec=global_vec)

        result = global_vec.to_numpy()
        assert np.allclose(result[20:30], 99.0)
        assert np.allclose(result[:20], 0.0)
        assert np.allclose(result[30:], 0.0)

    def test_scatter_add_kernel_accumulates_overlapping_blocks(self):
        global_vec = ti.field(dtype=ti.f64, shape=(20,))
        global_vec.fill(10.0)
        block1 = ti.field(dtype=ti.f64, shape=(5,))
        block2 = ti.field(dtype=ti.f64, shape=(5,))
        block1.fill(3.0)
        block2.fill(7.0)

        scatter_add_kernel(block1, offset=5, global_vec=global_vec)
        scatter_add_kernel(block2, offset=5, global_vec=global_vec)

        vec_np = global_vec.to_numpy()
        assert np.allclose(vec_np[5:10], 20.0)
        assert np.allclose(vec_np[0:5], 10.0)
        assert np.allclose(vec_np[10:], 10.0)

    def test_scatter_add_assembly_is_deterministic(self):
        blocks = [ti.field(dtype=ti.f64, shape=(5,)) for _ in range(4)]
        for i, blk in enumerate(blocks):
            blk.fill(float(i + 1))
        offsets = [0, 3, 5, 8]

        results = []
        for _trial in range(3):
            global_vec = ti.field(dtype=ti.f64, shape=(15,))
            global_vec.fill(0.0)
            for blk, off in zip(blocks, offsets):
                scatter_add_kernel(blk, offset=off, global_vec=global_vec)
            results.append(global_vec.to_numpy().copy())

        for result in results[1:]:
            np.testing.assert_array_equal(results[0], result)


@pytest.mark.taichi
class TestBlockLayout:
    def test_from_fields_preserves_order_and_kinds(self):
        layout = BlockLayout.from_fields(
            {
                "u": LayoutSpec(ndim=1, dims=(10,), kind="vector", vec_dim=3),
                "d": LayoutSpec(ndim=1, dims=(10,), kind="scalar"),
            }
        )

        assert layout.field_names() == ["u", "d"]
        assert layout.layout("u").kind == "vector"
        assert layout.layout("d").kind == "scalar"

    def test_build_fields_allocates_each_block(self):
        layout = BlockLayout.from_fields(
            {
                "u": LayoutSpec(ndim=1, dims=(5,), kind="vector", vec_dim=2),
                "d": LayoutSpec(ndim=1, dims=(5,), kind="scalar"),
            }
        )

        fields = layout.build_fields()
        assert fields["u"].shape == (5,)
        assert fields["d"].shape == (5,)


@pytest.mark.taichi
class TestLayoutSpec:
    def test_scalar_layout_axes(self):
        layout = LayoutSpec(ndim=2, dims=(4, 5), kind="scalar")
        assert layout.axes() == ti.ij

    def test_vector_layout_build_field(self):
        field = LayoutSpec(ndim=1, dims=(8,), kind="vector", vec_dim=3).build_field(dtype=ti.f64)
        assert field.shape == (8,)
        assert field.n == 3

    def test_matrix_layout_build_field(self):
        layout = LayoutSpec(ndim=1, dims=(6,), kind="matrix", mat_n=2, mat_m=2)
        field = layout.build_field(dtype=ti.f64)
        assert field.shape == (6,)
        assert (field.n, field.m) == (2, 2)

    def test_invalid_layout_dimension_rejected(self):
        with pytest.raises(ValueError, match="ndim must be 1, 2, or 3"):
            LayoutSpec(ndim=4, dims=(1, 1, 1, 1), kind="scalar")

    def test_invalid_layout_kind_rejected(self):
        with pytest.raises(ValueError, match="kind must be"):
            LayoutSpec(ndim=1, dims=(1,), kind="tensor")
