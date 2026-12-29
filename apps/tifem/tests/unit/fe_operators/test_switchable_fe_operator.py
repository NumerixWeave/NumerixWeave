"""SwitchableFEOperator forwards to the active partial/matrix-free backend and
keeps wrapper plus per-backend stats."""

import numpy as np
import pytest
import taichi as ti

from tifem.fe_operators.base import FEOperatorBase
from tifem.fe_operators.switchable import SwitchableFEOperator


class MockOperator(FEOperatorBase):
    """Residual fills the call count; A scales by 2 (partial) or 3 (mf)."""

    def __init__(self, ndof_val: int, name: str = "mock"):
        super().__init__()
        self._ndof_val = ndof_val
        self.name = name
        self.residual_call_count = 0
        self.matvec_call_count = 0
        self.update_call_count = 0

    def ndof(self) -> int:
        return self._ndof_val

    def assemble_residual(self, x, state, out_r) -> None:
        self.residual_call_count += 1
        out_r.fill(float(self.residual_call_count))

    def apply_A(self, v, state, out_y) -> None:
        self.matvec_call_count += 1
        out_y.copy_from(v)
        # Multiply by 2 for partial, by 3 for mf to distinguish them
        scale = 2.0 if self.name == "partial" else 3.0

        @ti.kernel
        def scale_op():
            for i in range(out_y.shape[0]):
                out_y[i] *= scale

        scale_op()

    def update_operator(self, state, policy=None):
        self.update_call_count += 1
        super().update_operator(state, policy)


@pytest.mark.taichi
class TestSwitchableFEOperator:
    def test_init_with_valid_mode(self):
        partial_op = MockOperator(100, "partial")
        mf_op = MockOperator(100, "mf")

        # Test default mode
        sw = SwitchableFEOperator(partial_op, mf_op)
        assert sw.mode == "mf"
        assert sw.ndof() == 100

        # Test explicit mode
        sw_partial = SwitchableFEOperator(partial_op, mf_op, mode="partial")
        assert sw_partial.mode == "partial"

    def test_init_validates_mode(self):
        partial_op = MockOperator(100, "partial")
        mf_op = MockOperator(100, "mf")

        # Invalid mode should raise ValueError
        with pytest.raises(ValueError, match="Unknown mode"):
            SwitchableFEOperator(partial_op, mf_op, mode="invalid")

    def test_init_checks_ndof_mismatch(self):
        partial_op = MockOperator(100, "partial")
        mf_op = MockOperator(200, "mf")  # Different DOF count

        with pytest.raises(AssertionError, match="DOF mismatch"):
            SwitchableFEOperator(partial_op, mf_op)

    def test_set_mode_validates(self):
        partial_op = MockOperator(100, "partial")
        mf_op = MockOperator(100, "mf")
        sw = SwitchableFEOperator(partial_op, mf_op)

        with pytest.raises(ValueError, match="Unknown mode"):
            sw.set_mode("invalid_mode")

    def test_assemble_residual_forwards_to_active(self):
        partial_op = MockOperator(10, "partial")
        mf_op = MockOperator(10, "mf")
        sw = SwitchableFEOperator(partial_op, mf_op, mode="mf")

        x = ti.field(dtype=ti.f64, shape=(10,))
        r = ti.field(dtype=ti.f64, shape=(10,))

        # Call with mf mode
        sw.assemble_residual(x, state=None, out_r=r)
        assert mf_op.residual_call_count == 1
        assert partial_op.residual_call_count == 0

        # Switch to partial
        sw.set_mode("partial")
        sw.assemble_residual(x, state=None, out_r=r)
        assert partial_op.residual_call_count == 1
        assert mf_op.residual_call_count == 1

    def test_apply_A_forwards_to_active(self):
        partial_op = MockOperator(10, "partial")
        mf_op = MockOperator(10, "mf")
        sw = SwitchableFEOperator(partial_op, mf_op, mode="partial")

        v = ti.field(dtype=ti.f64, shape=(10,))
        y = ti.field(dtype=ti.f64, shape=(10,))
        v.fill(1.0)

        # Call with partial mode (scale by 2)
        sw.apply_A(v, state=None, out_y=y)
        assert partial_op.matvec_call_count == 1
        assert mf_op.matvec_call_count == 0
        assert np.allclose(y.to_numpy(), 2.0)

        # Switch to mf mode (scale by 3)
        sw.set_mode("mf")
        sw.apply_A(v, state=None, out_y=y)
        assert mf_op.matvec_call_count == 1
        assert partial_op.matvec_call_count == 1
        assert np.allclose(y.to_numpy(), 3.0)

    def test_update_operator_updates_both_backends(self):
        partial_op = MockOperator(10, "partial")
        mf_op = MockOperator(10, "mf")
        sw = SwitchableFEOperator(partial_op, mf_op)

        # Initial state
        assert partial_op.update_call_count == 0
        assert mf_op.update_call_count == 0

        # Call update_operator
        sw.update_operator(state=None)

        # Both backends should be updated
        assert partial_op.update_call_count == 1
        assert mf_op.update_call_count == 1

        # Call again
        sw.update_operator(state=None, policy={"force": True})
        assert partial_op.update_call_count == 2
        assert mf_op.update_call_count == 2

    def test_update_operator_can_skip_inactive_backend(self):
        partial_op = MockOperator(10, "partial")
        mf_op = MockOperator(10, "mf")
        sw = SwitchableFEOperator(partial_op, mf_op, mode="mf")

        sw.update_operator(state=None, policy={"update_inactive": False})
        assert partial_op.update_call_count == 0
        assert mf_op.update_call_count == 1

        sw.set_mode("partial")
        sw.update_operator(state=None, policy={"update_inactive": False})
        assert partial_op.update_call_count == 1
        assert mf_op.update_call_count == 1

    def test_stats_returns_flat_dict_with_prefixes(self):
        partial_op = MockOperator(10, "partial")
        mf_op = MockOperator(10, "mf")
        sw = SwitchableFEOperator(partial_op, mf_op, mode="mf")

        stats = sw.stats()

        # Check structure: flat dict with prefixed keys
        assert "partial.n_residual_evals" in stats
        assert "partial.n_matvec_evals" in stats
        assert "partial.n_operator_updates" in stats
        assert "mf.n_residual_evals" in stats
        assert "mf.n_matvec_evals" in stats
        assert "mf.n_operator_updates" in stats
        assert "n_operator_updates" in stats
        assert "mode_is_partial" in stats

        # All values should be ints
        for k, v in stats.items():
            assert isinstance(v, int), f"Stat {k} is not int: {type(v)}"

    def test_stats_mode_indicator(self):
        partial_op = MockOperator(10, "partial")
        mf_op = MockOperator(10, "mf")
        sw = SwitchableFEOperator(partial_op, mf_op, mode="mf")

        stats = sw.stats()
        assert stats["mode_is_partial"] == 0  # mf mode

        sw.set_mode("partial")
        stats = sw.stats()
        assert stats["mode_is_partial"] == 1  # partial mode

    def test_wrapper_stats_count_calls_across_mode_switches(self):
        sw = SwitchableFEOperator(MockOperator(10, "partial"), MockOperator(10, "mf"), mode="mf")
        x = ti.field(dtype=ti.f64, shape=(10,))
        out = ti.field(dtype=ti.f64, shape=(10,))

        sw.assemble_residual(x, state=None, out_r=out)
        sw.apply_A(x, state=None, out_y=out)
        sw.set_mode("partial")
        sw.assemble_residual(x, state=None, out_r=out)
        sw.apply_A(x, state=None, out_y=out)
        sw.update_operator(state=None)

        stats = sw.stats()
        assert stats["n_residual_evals"] == 2
        assert stats["n_matvec_evals"] == 2
        assert stats["n_operator_updates"] == 1

    def test_apply_precond_forwards_to_active(self):
        partial_op = MockOperator(10, "partial")
        mf_op = MockOperator(10, "mf")
        sw = SwitchableFEOperator(partial_op, mf_op, mode="mf")

        r = ti.field(dtype=ti.f64, shape=(10,))
        z = ti.field(dtype=ti.f64, shape=(10,))
        r.fill(5.0)

        # Default preconditioner is identity
        sw.apply_precond(r, state=None, out_z=z)
        assert np.allclose(z.to_numpy(), 5.0)

    def test_constraint_aware_methods_forward(self):
        partial_op = MockOperator(10, "partial")
        mf_op = MockOperator(10, "mf")
        sw = SwitchableFEOperator(partial_op, mf_op, mode="mf")

        u_hat = ti.field(dtype=ti.f64, shape=(10,))
        r_free = ti.field(dtype=ti.f64, shape=(10,))

        # No constraints: should forward directly
        sw.assemble_residual_free(u_hat, state=None, out_r_free=r_free)
        assert mf_op.residual_call_count == 1

        # Switch mode and test apply_A_free
        v_hat = ti.field(dtype=ti.f64, shape=(10,))
        y_free = ti.field(dtype=ti.f64, shape=(10,))

        sw.set_mode("partial")
        sw.apply_A_free(v_hat, state=None, out_y_free=y_free)
        assert partial_op.matvec_call_count == 1


class _CohesiveMock(MockOperator):
    """Backend with a cohesive part and a tangent revision."""

    def __init__(self, ndof_val, name):
        super().__init__(ndof_val, name)
        self.tangent_revision = 0

    def cohesive_element_tangents(self):
        return (self.name, "tangents")


@pytest.mark.taichi
class TestSwitchableMultigridSeam:
    """The two attributes hp_multigrid reads from the mechanical operator are forwarded."""

    def test_cohesive_tangents_come_from_the_active_backend(self):
        sw = SwitchableFEOperator(_CohesiveMock(6, "partial"), _CohesiveMock(6, "mf"), mode="mf")
        assert sw.cohesive_element_tangents() == ("mf", "tangents")
        sw.set_mode("partial")
        assert sw.cohesive_element_tangents() == ("partial", "tangents")

    def test_backend_without_cohesive_part_gives_none(self):
        sw = SwitchableFEOperator(MockOperator(6, "partial"), MockOperator(6, "mf"))
        assert sw.cohesive_element_tangents() is None

    def test_revision_follows_the_active_backend_and_the_mode(self):
        partial, mf = _CohesiveMock(6, "partial"), _CohesiveMock(6, "mf")
        sw = SwitchableFEOperator(partial, mf, mode="mf")
        first = sw.tangent_revision
        assert sw.tangent_revision == first  # stable while nothing changes
        mf.tangent_revision += 1
        second = sw.tangent_revision
        assert second != first
        sw.set_mode("partial")  # same count on the other backend is still a new key
        partial.tangent_revision = mf.tangent_revision
        assert sw.tangent_revision != second

    def test_revision_without_backend_revision_changes_on_update(self):
        sw = SwitchableFEOperator(MockOperator(6, "partial"), MockOperator(6, "mf"))
        before = sw.tangent_revision
        assert before is not None
        sw.update_operator(None)
        assert sw.tangent_revision != before

    def test_revision_without_backend_revision_changes_on_mode_switch(self):
        sw = SwitchableFEOperator(MockOperator(6, "partial"), MockOperator(6, "mf"), mode="mf")
        before = sw.tangent_revision
        sw.set_mode("partial")
        assert sw.tangent_revision != before
        sw.set_mode("mf")
        assert sw.tangent_revision == before
