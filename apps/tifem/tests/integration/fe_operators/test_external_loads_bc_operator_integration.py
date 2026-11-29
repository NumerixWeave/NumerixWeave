"""``FEOperatorBase`` subtracts BCContext nodal loads (scalar and vector) from the internal force."""

import numpy as np
import pytest
import taichi as ti

# Import bc_loads
from tifem.bc_loads import (
    BCContext,
    IdentityConstraints,
    NodalLoadScalar,
    NodalLoadVector,
)
from tifem.fe_operators.base import FEOperatorBase


class MockState:
    """Mock state object for testing."""

    def __init__(self):
        self.time = 0.0


@ti.data_oriented
class SimpleMockOperator(FEOperatorBase):
    """Simple mock operator for testing external load integration."""

    def __init__(self, ndof: int, vec_dim: int = 1):
        super().__init__()
        self._ndof = ndof
        self.vec_dim = vec_dim

        # Create fields for testing
        if vec_dim == 1:
            # Scalar field
            self.f_int = ti.field(dtype=ti.f64, shape=(ndof,))
            self.K_int_diag = ti.field(dtype=ti.f64, shape=(ndof,))
        else:
            # Vector field
            self.f_int = ti.Vector.field(vec_dim, dtype=ti.f64, shape=(ndof,))
            self.K_int_diag = ti.Vector.field(vec_dim, dtype=ti.f64, shape=(ndof,))

    def ndof(self) -> int:
        return self._ndof

    def assemble_residual(self, x, state, out_r) -> None:
        """Simple residual: r = f_int - f_ext"""
        # Copy f_int to out_r
        out_r.copy_from(self.f_int)

        # Subtract external loads
        if self.bc_context and self.bc_context.loads:
            # Create temp field for f_ext
            f_ext = self._make_field_like(out_r)
            self.assemble_external_loads(state, f_ext, add=False)
            # Subtract: out_r = f_int - f_ext
            self._subtract_fields(out_r, f_ext, out_r)

    def apply_A(self, v, state, out_y) -> None:
        """Simple matvec: y = K_int_diag * v - K_ext * v"""
        # Apply diagonal internal tangent
        if self.vec_dim == 1:
            self._apply_diagonal_scalar(v, out_y)
        else:
            self._apply_diagonal_vector(v, out_y)

        # Subtract external tangent if present
        if self.bc_context:
            K_ext_v = self._make_field_like(out_y)
            self.apply_external_tangent(v, state, K_ext_v, add=False)
            # Subtract: out_y -= K_ext * v
            self._subtract_fields(out_y, K_ext_v, out_y)

    @ti.kernel
    def _apply_diagonal_scalar(self, v: ti.template(), out: ti.template()):
        for i in range(self._ndof):
            out[i] = self.K_int_diag[i] * v[i]

    @ti.kernel
    def _apply_diagonal_vector(self, v: ti.template(), out: ti.template()):
        for i in range(self._ndof):
            for d in ti.static(range(self.vec_dim)):
                out[i][d] = self.K_int_diag[i][d] * v[i][d]

    @ti.kernel
    def _subtract_fields(self, a: ti.template(), b: ti.template(), out: ti.template()):
        """Compute out = a - b"""
        for I in ti.grouped(a):
            out[I] = a[I] - b[I]

    def _make_field_like(self, ref):
        """Create field with same structure as ref."""
        if self.vec_dim == 1:
            return ti.field(dtype=ti.f64, shape=(self._ndof,))
        else:
            return ti.Vector.field(self.vec_dim, dtype=ti.f64, shape=(self._ndof,))


@pytest.mark.taichi
class TestExternalLoadsIntegration:
    """Test external loads integration with FE operators."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Initialize Taichi."""
        """Setup for tests."""
        yield
        # No explicit cleanup needed

    def test_nodal_load_scalar_in_residual(self):
        """Test that nodal scalar loads are correctly included in residual."""
        ndof = 10
        op = SimpleMockOperator(ndof, vec_dim=1)

        # Set up internal forces: f_int = [1, 1, 1, ...]
        op.f_int.fill(1.0)

        # Create external load: f_ext[5] = 2.0
        idx = ti.Vector.field(1, ti.i32, shape=(1,))
        vals = ti.field(ti.f64, shape=(1,))
        idx[0] = [5]
        vals[0] = 2.0

        load = NodalLoadScalar(idx, vals)
        op.bc_context = BCContext(loads=[load])

        # Assemble residual
        state = MockState()
        x = ti.field(ti.f64, shape=(ndof,))
        r = ti.field(ti.f64, shape=(ndof,))

        op.assemble_residual(x, state, r)

        # Check: r = f_int - f_ext
        # r should be [1, 1, 1, 1, 1, -1, 1, 1, 1, 1]
        #                            ^
        #                         index 5
        r_np = r.to_numpy()
        expected = np.ones(ndof)
        expected[5] = 1.0 - 2.0  # f_int - f_ext = 1 - 2 = -1

        assert np.allclose(r_np, expected), f"Expected {expected}, got {r_np}"

    def test_nodal_load_vector_in_residual(self):
        """Test that nodal vector loads are correctly included in residual."""
        ndof = 5
        vec_dim = 3
        op = SimpleMockOperator(ndof, vec_dim=vec_dim)

        # Set up internal forces: f_int = [[1,2,3], [1,2,3], ...]
        f_int_np = np.tile([1.0, 2.0, 3.0], (ndof, 1))
        op.f_int.from_numpy(f_int_np)

        # Create external load: f_ext[2] = [5, -1, 0]
        idx = ti.Vector.field(1, ti.i32, shape=(1,))
        vals = ti.Vector.field(vec_dim, ti.f64, shape=(1,))
        idx[0] = [2]
        vals[0] = [5.0, -1.0, 0.0]

        load = NodalLoadVector(idx, vals)
        op.bc_context = BCContext(loads=[load])

        # Assemble residual
        state = MockState()
        x = ti.Vector.field(vec_dim, ti.f64, shape=(ndof,))
        r = ti.Vector.field(vec_dim, ti.f64, shape=(ndof,))

        op.assemble_residual(x, state, r)

        # Check: r = f_int - f_ext
        r_np = r.to_numpy()
        expected = f_int_np.copy()
        expected[2] = [1.0 - 5.0, 2.0 - (-1.0), 3.0 - 0.0]  # f_int - f_ext

        assert np.allclose(r_np, expected), f"Expected {expected}, got {r_np}"

    def test_multiple_loads_accumulate(self):
        """Test that multiple external loads accumulate correctly."""
        ndof = 10
        op = SimpleMockOperator(ndof, vec_dim=1)
        op.f_int.fill(10.0)

        # Create two loads
        idx1 = ti.Vector.field(1, ti.i32, shape=(1,))
        vals1 = ti.field(ti.f64, shape=(1,))
        idx1[0] = [3]
        vals1[0] = 2.0
        load1 = NodalLoadScalar(idx1, vals1)

        idx2 = ti.Vector.field(1, ti.i32, shape=(1,))
        vals2 = ti.field(ti.f64, shape=(1,))
        idx2[0] = [7]
        vals2[0] = 5.0
        load2 = NodalLoadScalar(idx2, vals2)

        op.bc_context = BCContext(loads=[load1, load2])

        # Assemble residual
        state = MockState()
        x = ti.field(ti.f64, shape=(ndof,))
        r = ti.field(ti.f64, shape=(ndof,))

        op.assemble_residual(x, state, r)

        # Check
        r_np = r.to_numpy()
        expected = np.full(ndof, 10.0)
        expected[3] = 10.0 - 2.0
        expected[7] = 10.0 - 5.0

        assert np.allclose(r_np, expected)

    def test_no_loads_no_error(self):
        """Test that operator works correctly with no external loads."""
        ndof = 10
        op = SimpleMockOperator(ndof, vec_dim=1)
        op.f_int.fill(5.0)

        # No bc_context set
        assert op.bc_context is None

        # Should still work
        state = MockState()
        x = ti.field(ti.f64, shape=(ndof,))
        r = ti.field(ti.f64, shape=(ndof,))

        op.assemble_residual(x, state, r)

        # r should equal f_int since no external loads
        assert np.allclose(r.to_numpy(), 5.0)

    def test_bc_context_with_constraints_and_loads(self):
        """Test that BCContext works with both constraints and loads."""
        ndof = 10
        op = SimpleMockOperator(ndof, vec_dim=1)
        op.f_int.fill(1.0)

        # Create load
        idx = ti.Vector.field(1, ti.i32, shape=(1,))
        vals = ti.field(ti.f64, shape=(1,))
        idx[0] = [5]
        vals[0] = 3.0
        load = NodalLoadScalar(idx, vals)

        # Create identity constraints (no actual constraints)
        constraints = IdentityConstraints()

        # Set bc_context with both
        op.bc_context = BCContext(constraints=constraints, loads=[load])

        # Assemble residual
        state = MockState()
        x = ti.field(ti.f64, shape=(ndof,))
        r = ti.field(ti.f64, shape=(ndof,))

        op.assemble_residual(x, state, r)

        # Check residual
        r_np = r.to_numpy()
        expected = np.ones(ndof)
        expected[5] = 1.0 - 3.0

        assert np.allclose(r_np, expected)
