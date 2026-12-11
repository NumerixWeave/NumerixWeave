"""DirichletApplicator: component-aware writeback, free-space projection and recovery,
no allocation or writes for policies without Dirichlet faces, and full-size lifting state
only once a lifted solve asks for it."""

import numpy as np
import pytest


def _grid_config(dims: int) -> dict[str, object]:
    domains = {2: (4.0, 6.0), 3: (3.0, 4.0, 5.0)}
    return {
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": domains[dims],
        "stencil": 3,
    }


def _policy(dims: int, value: list[float], constrained: tuple[str, ...]):
    from tipf.bcs.schema import FieldBCConfig

    names = ["x_min", "x_max", "y_min", "y_max"]
    if dims == 3:
        names += ["z_min", "z_max"]
    faces = {name: {"kind": "neumann"} for name in names}
    for name in constrained:
        faces[name] = {"kind": "dirichlet", "value": value}
    return FieldBCConfig.model_validate(faces)


class TestDirichletApplicator:
    @pytest.mark.unit
    @pytest.mark.taichi
    def test_scalar_and_vector_writeback_is_exact_in_2d_and_3d(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """Scalar/vector slabs are exact and interiors remain unchanged."""
        import taichi as ti

        from tipf.bcs.apply import DirichletApplicator
        from tipf.grid import grid_2D, grid_3D

        @ti.kernel
        def fill_scalar(field: ti.template()):
            for index in ti.grouped(field):
                field[index] = 9.0

        @ti.kernel
        def fill_vector(field: ti.template()):
            for index in ti.grouped(field):
                field[index] = ti.Vector([9.0, 8.0, 7.0])

        for dims, grid_type in ((2, grid_2D), (3, grid_3D)):
            grid = grid_type(_grid_config(dims))
            constrained = ("x_min", "y_min") if dims == 2 else ("x_min", "y_min", "z_min")

            scalar = ti.field(dtype=ti.f64, shape=grid.d_size)

            fill_scalar(scalar)
            scalar_app = DirichletApplicator(
                _policy(dims, [1.25], constrained), grid, {"scalar": scalar}
            )
            scalar_app.apply()
            scalar_values = scalar.to_numpy()
            assert np.all(scalar_values[0, ...] == 1.25)
            assert np.all(scalar_values[:, 0, ...] == 1.25)
            if dims == 3:
                assert np.all(scalar_values[:, :, 0] == 1.25)
            assert scalar_values[(1,) * dims] == 9.0
            # The unconstrained (Neumann) x_max face is left untouched.
            assert np.all(scalar_values[(-1,) + (slice(1, None),) * (dims - 1)] == 9.0)

            vector = ti.Vector.field(3, dtype=ti.f64, shape=grid.d_size)

            fill_vector(vector)
            prescribed = [0.125, 0.25, 0.625]
            vector_app = DirichletApplicator(
                _policy(dims, prescribed, constrained), grid, {"vector": vector}
            )
            vector_app.apply()
            vector_values = vector.to_numpy()
            assert np.array_equal(vector_values[(0,) * dims], prescribed)
            assert np.all(vector_values[0, ...] == prescribed)
            assert np.all(vector_values[:, 0, ...] == prescribed)
            if dims == 3:
                assert np.all(vector_values[:, :, 0, :] == prescribed)
            assert np.array_equal(vector_values[(1,) * dims], [9.0, 8.0, 7.0])
            # The writeback reads the face values only; g and the mask come on request.
            assert vector_app.g is None and vector_app.free_mask is None
            vector_app.ensure_lift_state()
            g_values = vector_app.g.to_numpy()
            assert np.array_equal(g_values[(1,) * dims], [0.0, 0.0, 0.0])
            assert np.array_equal(g_values[(0,) * dims], prescribed)
            assert vector_app.free_mask.to_numpy()[(1,) * dims] == 1
            assert vector_app.free_mask.to_numpy()[(0,) * dims] == 0
            with pytest.raises(ValueError, match="expected 3"):
                DirichletApplicator(_policy(dims, [1.0], constrained), grid, {"vector": vector})

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_all_periodic_policy_allocates_nothing_and_apply_is_noop(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """No Dirichlet face: no new SNode tree and a bitwise no-op apply. One Dirichlet face:
        construction and writeback add no tree either; ``ensure_lift_state`` co-places g
        and the free mask in one new tree, once."""
        import taichi as ti
        from taichi.lang.impl import get_runtime

        from tipf.bcs.apply import DirichletApplicator
        from tipf.bcs.schema import BCConfig
        from tipf.grid import grid_2D

        grid = grid_2D(_grid_config(2))
        target = ti.field(dtype=ti.f64, shape=grid.d_size)

        @ti.kernel
        def init_pattern():
            for i, j in target:
                target[i, j] = float(7 * i + 13 * j + 1)

        init_pattern()  # also finalizes pending fields so the tree count is stable
        snapshot = target.to_numpy().copy()
        prog = get_runtime().prog
        baseline = prog.get_snode_tree_size()

        app = DirichletApplicator(BCConfig(), grid, {"phi": target})
        assert prog.get_snode_tree_size() == baseline
        app.apply()
        assert np.array_equal(target.to_numpy(), snapshot)

        dirichlet = DirichletApplicator(_policy(2, [0.5], ("x_min",)), grid, {"phi": target})
        dirichlet.apply()
        assert prog.get_snode_tree_size() == baseline
        assert not dirichlet.lift_state_allocated and dirichlet.g is None
        assert np.all(target.to_numpy()[0, :] == 0.5)

        before = prog.get_snode_tree_size()
        dirichlet.ensure_lift_state()
        assert dirichlet.lift_state_allocated
        # Freed tree ids are recycled after a suite-budget teardown, so the slot
        # count may stay flat (0) instead of growing by one.
        # see lesson L079
        assert prog.get_snode_tree_size() - before in (0, 1)
        g_field = dirichlet.g
        dirichlet.ensure_lift_state()
        assert dirichlet.g is g_field
        g_tree = dirichlet.g.snode._snode_tree_id
        assert g_tree == dirichlet.free_mask.snode._snode_tree_id
        assert g_tree != target.snode._snode_tree_id

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_corner_values_are_independent_of_configured_face_order(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """Equivalent reversed input mappings produce bitwise-identical corners."""
        import taichi as ti

        from tipf.bcs.apply import DirichletApplicator
        from tipf.bcs.schema import FieldBCConfig
        from tipf.grid import grid_3D

        grid = grid_3D(_grid_config(3))
        value = [0.2, 0.3, 0.5]
        items = [
            ("x_min", {"kind": "dirichlet", "value": value}),
            ("x_max", {"kind": "neumann"}),
            ("y_min", {"kind": "dirichlet", "value": value}),
            ("y_max", {"kind": "neumann"}),
            ("z_min", {"kind": "dirichlet", "value": value}),
            ("z_max", {"kind": "neumann"}),
        ]
        forward = FieldBCConfig.model_validate(dict(items))
        reverse = FieldBCConfig.model_validate(dict(reversed(items)))
        left = ti.Vector.field(3, dtype=ti.f64, shape=grid.d_size)
        right = ti.Vector.field(3, dtype=ti.f64, shape=grid.d_size)

        DirichletApplicator(forward, grid, {"state": left}).apply()
        DirichletApplicator(reverse, grid, {"state": right}).apply()

        left_values = left.to_numpy()
        right_values = right.to_numpy()
        assert np.array_equal(left_values, right_values)
        assert np.array_equal(left_values[0, 0, 0], value)
        assert np.array_equal(left_values[0, 0, 2], value)

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_projection_and_recovery_obey_complementary_mask_algebra(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """Projection zeros constrained vectors and recovery adds lifting g."""
        import taichi as ti

        from tipf.bcs.apply import DirichletApplicator
        from tipf.grid import grid_2D

        grid = grid_2D(_grid_config(2))
        source = ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size)
        projected = ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size)
        recovered = ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size)
        residue_recovered = ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size)

        @ti.kernel
        def initialize_source():
            for i, j in source:
                source[i, j] = ti.Vector([float(10 + i + 2 * j), float(20 + 3 * i - j)])

        initialize_source()
        prescribed = [0.4, 0.6]
        app = DirichletApplicator(
            _policy(2, prescribed, ("x_min", "y_min")), grid, {"state": source}
        )
        app.project_free(source, projected)
        app.recover(projected, recovered)
        app.recover(source, residue_recovered)

        source_values = source.to_numpy()
        projected_values = projected.to_numpy()
        recovered_values = recovered.to_numpy()
        residue_recovered_values = residue_recovered.to_numpy()
        g_values = app.g.to_numpy()
        mask = app.free_mask.to_numpy()

        assert mask.shape == grid.d_size
        assert np.array_equal(g_values[mask == 1], np.zeros((int(mask.sum()), 2)))
        assert np.array_equal(projected_values[mask == 0], np.zeros((int((mask == 0).sum()), 2)))
        assert np.array_equal(projected_values[mask == 1], source_values[mask == 1])
        assert np.array_equal(recovered_values[mask == 0], g_values[mask == 0])
        assert np.array_equal(recovered_values[mask == 1], source_values[mask == 1])
        assert np.array_equal(residue_recovered_values[mask == 0], g_values[mask == 0])
        assert np.array_equal(residue_recovered_values[mask == 1], source_values[mask == 1])

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_device_scalar_vector_sync_avoids_host_and_per_face_step_loops(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """Component synchronization and fused writeback remain device-side."""
        import taichi as ti

        from tipf.bcs.apply import DirichletApplicator
        from tipf.grid import grid_2D

        grid = grid_2D(_grid_config(2))
        scalar = ti.field(dtype=ti.f64, shape=grid.d_size)
        vector = ti.Vector.field(3, dtype=ti.f64, shape=grid.d_size)

        @ti.kernel
        def initialize():
            for i, j in scalar:
                scalar[i, j] = float(10 * i + j)
                vector[i, j] = ti.Vector([-1.0, -2.0, -3.0])

        @ti.kernel
        def change_component():
            for i, j in vector:
                vector[i, j][1] = float(100 + 10 * i + j)

        initialize()
        app = DirichletApplicator(
            _policy(2, [1.0, 2.0, 3.0], ("x_min", "y_min")),
            grid,
            {"state": vector},
        )
        app.sync_scalar_to_vector(scalar, vector, component=1)
        vector_values = vector.to_numpy()
        assert np.array_equal(vector_values[..., 1], scalar.to_numpy())
        assert np.all(vector_values[..., 0] == -1.0)
        assert np.all(vector_values[..., 2] == -3.0)

        change_component()
        app.sync_vector_to_scalar(vector, scalar, component=1)
        expected = np.fromfunction(lambda i, j: 100 + 10 * i + j, grid.d_size)
        assert np.array_equal(scalar.to_numpy(), expected)
        with pytest.raises(ValueError, match="component"):
            app.sync_scalar_to_vector(scalar, vector, component=3)

        assert app.writeback_launches_per_field == 1
