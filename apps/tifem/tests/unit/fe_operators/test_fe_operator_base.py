"""FEOperatorBase defaults (identity preconditioner, stats counters, free-DOF
forwarding without constraints) and FEOpWork scratch buffers."""

import numpy as np
import pytest
import taichi as ti


@pytest.mark.taichi
class TestFEOperatorBase:
    def test_cannot_instantiate_abstract_base(self):
        from tifem.fe_operators.base import FEOperatorBase

        with pytest.raises(TypeError):
            FEOperatorBase()

    def test_optional_methods_have_defaults(self):
        from tifem.fe_operators.base import FEOperatorBase

        class MinimalOperator(FEOperatorBase):
            def ndof(self):
                return 10

            def assemble_residual(self, x, state, out_r):
                out_r.fill(1.0)

            def apply_A(self, v, state, out_y):
                out_y.fill(2.0)

        op = MinimalOperator()

        # Test update_operator (should not raise)
        op.update_operator(state=None, policy=None)

        # Test apply_precond (default: identity)
        r = ti.field(dtype=ti.f64, shape=(10,))
        out_z = ti.field(dtype=ti.f64, shape=(10,))
        r.fill(1.0)
        op.apply_precond(r=r, state=None, out_z=out_z)
        assert np.allclose(out_z.to_numpy(), r.to_numpy())

        # Test energy (should return None or float)
        energy = op.energy(x=None, state=None)
        assert energy is None or isinstance(energy, float)

        # Test stats (should return dict of ints)
        stats = op.stats()
        assert isinstance(stats, dict)
        for _k, v in stats.items():
            assert isinstance(v, int)

    def test_stats_counting(self):
        from tifem.fe_operators.base import FEOperatorBase

        class CountingOperator(FEOperatorBase):
            def ndof(self):
                return 10

            def assemble_residual(self, x, state, out_r):
                out_r.fill(1.0)

            def apply_A(self, v, state, out_y):
                out_y.fill(2.0)

        op = CountingOperator()

        # Initial stats
        stats = op.stats()
        assert stats["n_residual_evals"] == 0
        assert stats["n_matvec_evals"] == 0
        assert stats["n_operator_updates"] == 0

        # Call update_operator
        op.update_operator(state=None)
        stats = op.stats()
        assert stats["n_operator_updates"] == 1


@pytest.mark.taichi
class TestFEOpWork:
    def test_work_buffer_creation(self):
        from tifem.fe_operators.base import FEOpWork

        work = FEOpWork.make(ndof=100)

        assert work.tmp0 is not None
        assert work.tmp1 is not None
        assert work.tmp0.shape == (100,)
        assert work.tmp1.shape == (100,)

    def test_work_buffer_from_layout(self):
        from tifem.fe_operators.base import FEOpWork
        from tifem.fe_operators.layouts import LayoutSpec

        layout = LayoutSpec(ndim=1, dims=(12,), kind="vector", vec_dim=2)
        work = FEOpWork.make_from_layout(layout)

        assert work.tmp0.shape == (12,)
        assert work.tmp1.shape == (12,)
        assert work.tmp0.n == 2
        assert work.tmp1.n == 2


@pytest.mark.taichi
class TestConstraintInterface:
    def test_assemble_residual_free_without_constraints(self):
        from tifem.fe_operators.base import FEOperatorBase

        class SimpleOperator(FEOperatorBase):
            def ndof(self):
                return 10

            def assemble_residual(self, x, state, out_r):
                # Simple residual: r = x - 1
                @ti.kernel
                def compute():
                    for i in range(10):
                        out_r[i] = x[i] - 1.0

                compute()

            def apply_A(self, v, state, out_y):
                out_y.copy_from(v)

        op = SimpleOperator()
        x = ti.field(dtype=ti.f64, shape=(10,))
        r = ti.field(dtype=ti.f64, shape=(10,))
        x.fill(2.0)

        # Without constraints, should just call assemble_residual
        op.assemble_residual_free(x, state=None, out_r_free=r)

        assert np.allclose(r.to_numpy(), 1.0)

    def test_apply_A_free_without_constraints(self):
        from tifem.fe_operators.base import FEOperatorBase

        class SimpleOperator(FEOperatorBase):
            def ndof(self):
                return 10

            def assemble_residual(self, x, state, out_r):
                pass

            def apply_A(self, v, state, out_y):
                # Simple operator: y = 2 * v
                @ti.kernel
                def compute():
                    for i in range(10):
                        out_y[i] = 2.0 * v[i]

                compute()

        op = SimpleOperator()
        v = ti.field(dtype=ti.f64, shape=(10,))
        y = ti.field(dtype=ti.f64, shape=(10,))
        v.fill(1.0)

        # Without constraints, should just call apply_A
        op.apply_A_free(v, state=None, out_y_free=y)

        assert np.allclose(y.to_numpy(), 2.0)

    def test_stats_counting_for_free_methods(self):
        from tifem.fe_operators.base import FEOperatorBase

        class SimpleOperator(FEOperatorBase):
            def ndof(self):
                return 10

            def assemble_residual(self, x, state, out_r):
                out_r.fill(1.0)

            def apply_A(self, v, state, out_y):
                out_y.copy_from(v)

        op = SimpleOperator()
        x = ti.field(dtype=ti.f64, shape=(10,))
        r = ti.field(dtype=ti.f64, shape=(10,))
        v = ti.field(dtype=ti.f64, shape=(10,))
        y = ti.field(dtype=ti.f64, shape=(10,))

        # Call free methods
        op.assemble_residual_free(x, state=None, out_r_free=r)
        op.apply_A_free(v, state=None, out_y_free=y)

        stats = op.stats()
        assert stats["n_residual_evals"] == 1
        assert stats["n_matvec_evals"] == 1
