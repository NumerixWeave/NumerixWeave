"""BCHandler masks constrained nodes and zeros or prescribes their DOFs."""

import numpy as np
import pytest
import taichi as ti

from tifem.fe_operators.bc import BCHandler
from tifem.fe_operators.layouts import LayoutSpec


@pytest.mark.taichi
class TestBCHandler:
    @pytest.fixture
    def bc_handler(self):
        layout = LayoutSpec(ndim=1, dims=(100,), kind="vector", vec_dim=3)
        bc_nodes = [0, 1, 99]  # First two and last node
        return BCHandler(layout=layout, bc_nodes=bc_nodes)

    def test_bc_mask_creation(self, bc_handler):
        bc_mask_np = bc_handler.bc_mask.to_numpy()

        # Check constrained nodes are marked
        assert bc_mask_np[0] == 1
        assert bc_mask_np[1] == 1
        assert bc_mask_np[99] == 1

        # Check free node
        assert bc_mask_np[50] == 0

    def test_bc_mask_validates_node_range(self):
        layout = LayoutSpec(ndim=1, dims=(100,), kind="vector", vec_dim=3)

        with pytest.raises(ValueError, match="out of range"):
            BCHandler(layout=layout, bc_nodes=[0, 150])

    def test_apply_bc_state_zeros_constrained_dofs(self, bc_handler):
        vec = ti.Vector.field(3, dtype=ti.f64, shape=(100,))
        vec.fill(5.0)

        bc_handler.apply_bc_state(vec)

        vec_np = vec.to_numpy()

        assert np.allclose(vec_np[0], 0.0)
        assert np.allclose(vec_np[1], 0.0)
        assert np.allclose(vec_np[99], 0.0)
        assert np.allclose(vec_np[50], 5.0)

    def test_apply_bc_prescribed(self, bc_handler):
        vec = ti.Vector.field(3, dtype=ti.f64, shape=(100,))
        vec.fill(0.0)

        # Set prescribed values
        prescribed_dict = {
            0: [10.0, 20.0, 30.0],
            1: [40.0, 50.0, 60.0],
        }
        bc_handler.set_prescribed_values(prescribed_dict)

        # Apply prescribed BCs
        bc_handler.apply_bc_prescribed(vec)

        vec_np = vec.to_numpy()

        # Check prescribed values are set
        assert np.allclose(vec_np[0], [10.0, 20.0, 30.0])
        assert np.allclose(vec_np[1], [40.0, 50.0, 60.0])

        # Free nodes should remain zero
        assert np.allclose(vec_np[50], 0.0)

    def test_apply_bc_prescribed_scalar_nd(self):
        layout = LayoutSpec(ndim=2, dims=(4, 4), kind="scalar")
        bc_nodes = [(0, 0), (2, 3)]
        bc_handler = BCHandler(layout=layout, bc_nodes=bc_nodes)

        vec = ti.field(dtype=ti.f64, shape=(4, 4))
        vec.fill(0.0)

        prescribed_dict = {(0, 0): 1.25, (2, 3): 3.75}
        bc_handler.set_prescribed_values(prescribed_dict)
        bc_handler.apply_bc_prescribed(vec)

        vec_np = vec.to_numpy()
        assert vec_np[0, 0] == 1.25
        assert vec_np[2, 3] == 3.75
        assert vec_np[1, 1] == 0.0

    def test_apply_bc_prescribed_vector_nd(self):
        layout = LayoutSpec(ndim=2, dims=(3, 3), kind="vector", vec_dim=2)
        bc_nodes = [(0, 1), (2, 2)]
        bc_handler = BCHandler(layout=layout, bc_nodes=bc_nodes)

        vec = ti.Vector.field(2, dtype=ti.f64, shape=(3, 3))
        vec.fill(0.0)

        prescribed_dict = {(0, 1): [1.0, 2.0], (2, 2): [3.0, 4.0]}
        bc_handler.set_prescribed_values(prescribed_dict)
        bc_handler.apply_bc_prescribed(vec)

        vec_np = vec.to_numpy()
        assert np.allclose(vec_np[0, 1], [1.0, 2.0])
        assert np.allclose(vec_np[2, 2], [3.0, 4.0])
        assert np.allclose(vec_np[1, 1], [0.0, 0.0])

    def test_apply_bc_prescribed_without_values_raises(self, bc_handler):
        vec = ti.Vector.field(3, dtype=ti.f64, shape=(100,))

        with pytest.raises(RuntimeError, match="Prescribed BC values not set"):
            bc_handler.apply_bc_prescribed(vec)

    def test_bc_handler_with_single_dof_per_node(self):
        layout = LayoutSpec(ndim=1, dims=(10,), kind="scalar")
        bc_handler = BCHandler(layout=layout, bc_nodes=[0, 9])

        vec = ti.field(dtype=ti.f64, shape=(10,))
        vec.fill(5.0)

        bc_handler.apply_bc_state(vec)

        vec_np = vec.to_numpy()

        assert vec_np[0] == 0.0
        assert vec_np[9] == 0.0
        assert vec_np[5] == 5.0

    def test_bc_handler_empty_bc_nodes(self):
        layout = LayoutSpec(ndim=1, dims=(10,), kind="vector", vec_dim=3)
        bc_handler = BCHandler(layout=layout, bc_nodes=[])

        vec = ti.Vector.field(3, dtype=ti.f64, shape=(10,))
        vec.fill(5.0)

        # Should not modify anything
        bc_handler.apply_bc_state(vec)

        vec_np = vec.to_numpy()
        assert np.allclose(vec_np, 5.0)
