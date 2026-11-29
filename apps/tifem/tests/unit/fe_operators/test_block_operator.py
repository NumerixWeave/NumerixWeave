"""BlockOperator: coupled block apply/residual/preconditioner, active-row and
active-coupling selection, and the FEOperatorBase flat-vector surface."""

import numpy as np
import pytest
import taichi as ti

from tifem.fe_operators.base import FEOperatorBase
from tifem.fe_operators.block import BlockOperator, zero_kernel
from tifem.fe_operators.couplings import CouplingOperatorBase


class MockDiagonalOperator(FEOperatorBase):
    """Diagonal block: r = x - 1, A = 2 I, M^-1 = 0.5 I."""

    def __init__(self, ndof_val: int, field_name: str):
        super().__init__()
        self._ndof_val = ndof_val
        self.field_name = field_name
        self.residual_call_count = 0
        self.matvec_call_count = 0
        self.update_call_count = 0
        self.precond_call_count = 0

    def ndof(self) -> int:
        return self._ndof_val

    def assemble_residual(self, x, state, out_r) -> None:
        self.residual_call_count += 1

        # Simple residual: r = x - 1
        @ti.kernel
        def compute():
            for i in range(out_r.shape[0]):
                out_r[i] = x[i] - 1.0

        compute()

    def apply_A(self, v, state, out_y) -> None:
        self.matvec_call_count += 1

        # Simple operator: y = 2 * v (diagonal with value 2)
        @ti.kernel
        def compute():
            for i in range(out_y.shape[0]):
                out_y[i] = 2.0 * v[i]

        compute()

    def update_operator(self, state, policy=None):
        self.update_call_count += 1
        super().update_operator(state, policy)

    def apply_precond(self, r, state, out_z):
        self.precond_call_count += 1

        # Simple preconditioner: z = 0.5 * r (inverse of diagonal)
        @ti.kernel
        def compute():
            for i in range(out_z.shape[0]):
                out_z[i] = 0.5 * r[i]

        compute()


class MockCouplingOperator(CouplingOperatorBase):
    def __init__(self, row: str, col: str, scale: float = 1.0):
        super().__init__(row, col)
        self.scale = scale
        self.apply_call_count = 0

    def apply(self, v_j, state, out_y_i) -> None:
        self.apply_call_count += 1

        @ti.kernel
        def couple():
            for i in range(min(out_y_i.shape[0], v_j.shape[0])):
                out_y_i[i] += self.scale * v_j[i]

        couple()


@pytest.mark.taichi
class TestZeroKernel:
    def test_zero_kernel_clears_vector(self):
        vec = ti.field(dtype=ti.f64, shape=(10,))
        vec.fill(99.0)

        zero_kernel(vec)

        assert np.allclose(vec.to_numpy(), 0.0)


@pytest.mark.taichi
class TestBlockOperator:
    def test_block_operator_creation(self):
        diag_ops = {
            "u": MockDiagonalOperator(30, "u"),
            "d": MockDiagonalOperator(10, "d"),
        }

        block_op = BlockOperator(diag_ops)

        assert block_op.fields() == ["u", "d"]
        assert block_op.ndof("u") == 30
        assert block_op.ndof("d") == 10
        assert block_op.total_ndof() == 40

    def test_block_operator_validates_coupling_fields(self):
        diag_ops = {
            "u": MockDiagonalOperator(10, "u"),
        }

        # Coupling references non-existent field 'd'
        couplings = {
            ("u", "d"): MockCouplingOperator("u", "d"),
        }

        with pytest.raises(ValueError, match="Coupling col field 'd' not in diag_ops"):
            BlockOperator(diag_ops, couplings)

    def test_apply_A_blocks_full_system(self):
        # Create 2x2 block system:
        # [2  0.5] [v_u]   [y_u]
        # [-0.5 2] [v_d] = [y_d]

        diag_ops = {
            "u": MockDiagonalOperator(10, "u"),
            "d": MockDiagonalOperator(10, "d"),
        }

        couplings = {
            ("u", "d"): MockCouplingOperator("u", "d", scale=0.5),  # d affects u
            ("d", "u"): MockCouplingOperator("d", "u", scale=-0.5),  # u affects d
        }

        block_op = BlockOperator(diag_ops, couplings)

        # Create input vectors
        v_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }
        v_blocks["u"].fill(2.0)
        v_blocks["d"].fill(4.0)

        # Create output vectors
        y_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }

        # Apply full block operator
        block_op.apply_A_blocks(v_blocks, state=None, y_blocks=y_blocks)

        # Verify:
        # y_u = 2*v_u + 0.5*v_d = 2*2 + 0.5*4 = 6.0
        # y_d = -0.5*v_u + 2*v_d = -0.5*2 + 2*4 = 7.0
        assert np.allclose(y_blocks["u"].to_numpy(), 6.0)
        assert np.allclose(y_blocks["d"].to_numpy(), 7.0)

    def test_apply_A_blocks_staggered_single_row(self):
        diag_ops = {
            "u": MockDiagonalOperator(10, "u"),
            "d": MockDiagonalOperator(10, "d"),
        }

        couplings = {
            ("u", "d"): MockCouplingOperator("u", "d", scale=0.5),
            ("d", "u"): MockCouplingOperator("d", "u", scale=-0.5),
        }

        block_op = BlockOperator(diag_ops, couplings)

        v_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }
        v_blocks["u"].fill(2.0)
        v_blocks["d"].fill(4.0)

        y_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }
        y_blocks["d"].fill(99.0)  # Sentinel value

        # Compute only 'u' row block
        block_op.apply_A_blocks(v_blocks, state=None, y_blocks=y_blocks, active_row_blocks={"u"})

        # Verify:
        # y_u computed: 2*2 + 0.5*4 = 6.0
        # y_d unchanged: 99.0
        assert np.allclose(y_blocks["u"].to_numpy(), 6.0)
        assert np.allclose(y_blocks["d"].to_numpy(), 99.0)

    def test_apply_A_blocks_zero_then_accumulate(self):
        diag_ops = {
            "u": MockDiagonalOperator(10, "u"),
        }

        couplings = {}

        block_op = BlockOperator(diag_ops, couplings)

        v_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
        }
        v_blocks["u"].fill(5.0)

        y_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
        }
        y_blocks["u"].fill(999.0)  # Pre-existing garbage value

        # Apply operator
        block_op.apply_A_blocks(v_blocks, state=None, y_blocks=y_blocks)

        # Verify: y_u should be 2*5 = 10.0 (not 999 + 10)
        assert np.allclose(y_blocks["u"].to_numpy(), 10.0)

    def test_apply_A_blocks_selective_couplings(self):
        diag_ops = {
            "u": MockDiagonalOperator(10, "u"),
            "d": MockDiagonalOperator(10, "d"),
        }

        couplings = {
            ("u", "d"): MockCouplingOperator("u", "d", scale=0.5),
            ("d", "u"): MockCouplingOperator("d", "u", scale=-0.5),
        }

        block_op = BlockOperator(diag_ops, couplings)

        v_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }
        v_blocks["u"].fill(2.0)
        v_blocks["d"].fill(4.0)

        y_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }

        # Compute with only ('u', 'd') coupling active
        block_op.apply_A_blocks(
            v_blocks, state=None, y_blocks=y_blocks, active_couplings={("u", "d")}
        )

        # Verify:
        # y_u = 2*v_u + 0.5*v_d = 6.0 (coupling active)
        # y_d = 2*v_d = 8.0 (coupling ('d', 'u') not active)
        assert np.allclose(y_blocks["u"].to_numpy(), 6.0)
        assert np.allclose(y_blocks["d"].to_numpy(), 8.0)

    def test_assemble_residual_blocks(self):
        diag_ops = {
            "u": MockDiagonalOperator(10, "u"),
            "d": MockDiagonalOperator(10, "d"),
        }

        block_op = BlockOperator(diag_ops)

        x_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }
        x_blocks["u"].fill(5.0)
        x_blocks["d"].fill(3.0)

        r_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }

        # Assemble residual
        block_op.assemble_residual_blocks(x_blocks, state=None, r_blocks=r_blocks)

        # Verify: r = x - 1
        assert np.allclose(r_blocks["u"].to_numpy(), 4.0)
        assert np.allclose(r_blocks["d"].to_numpy(), 2.0)

    def test_assemble_residual_blocks_staggered(self):
        diag_ops = {
            "u": MockDiagonalOperator(10, "u"),
            "d": MockDiagonalOperator(10, "d"),
        }

        block_op = BlockOperator(diag_ops)

        x_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }
        x_blocks["u"].fill(5.0)
        x_blocks["d"].fill(3.0)

        r_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }
        r_blocks["d"].fill(999.0)  # Sentinel

        # Assemble only 'u' block
        block_op.assemble_residual_blocks(
            x_blocks, state=None, r_blocks=r_blocks, active_row_blocks={"u"}
        )

        # Verify
        assert np.allclose(r_blocks["u"].to_numpy(), 4.0)
        assert np.allclose(r_blocks["d"].to_numpy(), 999.0)  # Unchanged

    def test_update_operator_blocks(self):
        u_op = MockDiagonalOperator(10, "u")
        d_op = MockDiagonalOperator(10, "d")

        diag_ops = {"u": u_op, "d": d_op}
        block_op = BlockOperator(diag_ops)

        assert u_op.update_call_count == 0
        assert d_op.update_call_count == 0

        # Update all blocks
        block_op.update_operator_blocks(state=None)

        assert u_op.update_call_count == 1
        assert d_op.update_call_count == 1

    def test_apply_precond_blocks(self):
        diag_ops = {
            "u": MockDiagonalOperator(10, "u"),
            "d": MockDiagonalOperator(10, "d"),
        }

        block_op = BlockOperator(diag_ops)

        r_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }
        r_blocks["u"].fill(4.0)
        r_blocks["d"].fill(6.0)

        z_blocks = {
            "u": ti.field(dtype=ti.f64, shape=(10,)),
            "d": ti.field(dtype=ti.f64, shape=(10,)),
        }

        # Apply preconditioner
        block_op.apply_precond_blocks(r_blocks, state=None, z_blocks=z_blocks)

        # Verify: z = 0.5 * r (block diagonal, independent)
        assert np.allclose(z_blocks["u"].to_numpy(), 2.0)
        assert np.allclose(z_blocks["d"].to_numpy(), 3.0)

    def test_stats_collection(self):
        u_op = MockDiagonalOperator(10, "u")
        d_op = MockDiagonalOperator(10, "d")

        diag_ops = {"u": u_op, "d": d_op}
        block_op = BlockOperator(diag_ops)

        # Trigger some calls
        x_u = ti.field(dtype=ti.f64, shape=(10,))
        r_u = ti.field(dtype=ti.f64, shape=(10,))
        u_op.assemble_residual(x_u, None, r_u)

        # Collect stats
        stats = block_op.stats()

        # Check field-prefixed keys
        assert "u.n_residual_evals" in stats
        assert "u.n_matvec_evals" in stats
        assert "d.n_residual_evals" in stats
        assert "d.n_matvec_evals" in stats

        # All values should be ints
        for _k, v in stats.items():
            assert isinstance(v, int)


def _two_field_block_op() -> BlockOperator:
    return BlockOperator({"u": MockDiagonalOperator(30, "u"), "d": MockDiagonalOperator(10, "d")})


def test_block_operator_is_an_fe_operator_with_total_ndof():
    block_op = _two_field_block_op()
    assert isinstance(block_op, FEOperatorBase)
    assert block_op.ndof() == 40


@pytest.mark.parametrize(
    ("method", "hint"),
    [
        ("assemble_residual", "assemble_residual_blocks"),
        ("apply_A", "apply_A_blocks"),
        ("apply_precond", "apply_precond_blocks"),
    ],
)
def test_flat_vector_methods_point_to_block_api(method, hint):
    with pytest.raises(NotImplementedError, match=hint):
        getattr(_two_field_block_op(), method)(None, None, None)


def test_update_operator_delegates_to_blocks_and_counts():
    block_op = _two_field_block_op()
    block_op.update_operator(state=None)
    block_op.update_operator(state=None)
    assert block_op.diag_ops["u"].update_call_count == 2
    assert block_op.diag_ops["d"].update_call_count == 2
    assert block_op._stats["n_operator_updates"] == 2
