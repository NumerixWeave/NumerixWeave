"""BoundaryPlan compile/bind: frozen compiled state, bind validation, lifting state
allocated on first lifted use, field-scoped lifted operators, precision registry and
public per-field accessors."""

import gc
import math
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest


def _grid_config() -> dict[str, object]:
    return {
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (4.0, 6.0),
        "stencil": 3,
    }


def _bc(*, c_kind: str = "periodic", dirichlet: bool = False):
    from tipf.bcs.schema import BCConfig, FieldBCConfig

    phis = FieldBCConfig.uniform("periodic", 2)
    if dirichlet:
        phis = FieldBCConfig.model_validate(
            {
                "x_min": {"kind": "dirichlet", "value": [0.25, 0.75]},
                "x_max": {"kind": "neumann"},
                "y_min": {"kind": "neumann"},
                "y_max": {"kind": "neumann"},
            }
        )
    return BCConfig(fields={"phis": phis, "c": FieldBCConfig.uniform(c_kind, 2)})


def _specs():
    from tipf.Models.registry import BoundaryFieldSpec

    return (BoundaryFieldSpec("phis", 2), BoundaryFieldSpec("c", 1))


def _two_dirichlet_fields_bc():
    from tipf.bcs.schema import BCConfig, FieldBCConfig

    phis = FieldBCConfig.model_validate(
        {
            "x_min": {"kind": "dirichlet", "value": [0.25, 0.75]},
            "x_max": {"kind": "neumann"},
            "y_min": {"kind": "neumann"},
            "y_max": {"kind": "neumann"},
        }
    )
    c = FieldBCConfig.model_validate(
        {
            "x_min": {"kind": "neumann"},
            "x_max": {"kind": "neumann"},
            "y_min": {"kind": "neumann"},
            "y_max": {"kind": "dirichlet", "value": [0.6]},
        }
    )
    return BCConfig(fields={"phis": phis, "c": c})


class TestBoundaryPlanRuntime:
    """Compile a BoundaryPlan, then bind it to concrete fields."""

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_compile_precedes_allocation_and_bind_preserves_compiled_plan(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """Compilation has no model fields and binding cannot mutate it."""
        import taichi as ti

        from tipf.bcs.runtime import BoundaryPlan, BoundBoundaryPlan
        from tipf.grid import grid_2D

        grid = grid_2D(_grid_config())
        plan = BoundaryPlan.compile(_bc(dirichlet=True), _specs(), grid, ti.f64)
        compiled_snapshot = plan.compiled_fields
        with pytest.raises(FrozenInstanceError):
            plan.dtype = ti.f32

        fields = {
            "phis": ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size),
            "c": ti.field(dtype=ti.f64, shape=grid.d_size),
        }
        bound = plan.bind(fields)

        assert isinstance(bound, BoundBoundaryPlan)
        assert bound.plan is plan
        assert plan.compiled_fields is compiled_snapshot
        assert dict(bound.fields) == fields

        strategy_state = ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size)
        strategy_state.fill(9.0)
        bound.writeback(strategy_state)
        assert np.array_equal(strategy_state.to_numpy()[0, 1], [0.25, 0.75])
        assert np.array_equal(strategy_state.to_numpy()[1, 1], [9.0, 9.0])

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_bind_rejects_field_name_shape_component_and_dtype_mismatches(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """Every mismatch is rejected before Dirichlet state can write."""
        import taichi as ti

        from tipf.bcs.runtime import BoundaryPlan
        from tipf.grid import grid_2D

        grid = grid_2D(_grid_config())
        plan = BoundaryPlan.compile(_bc(dirichlet=True), _specs(), grid, ti.f64)
        phis = ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size)
        c = ti.field(dtype=ti.f64, shape=grid.d_size)
        phis.fill(9.0)
        c.fill(8.0)

        cases = (
            ({"phis": phis}, "field names"),
            ({"phis": phis, "c": c, "extra": c}, "field names"),
            (
                {
                    "phis": ti.Vector.field(2, dtype=ti.f64, shape=(3, 4)),
                    "c": c,
                },
                "shape",
            ),
            (
                {
                    "phis": ti.Vector.field(3, dtype=ti.f64, shape=grid.d_size),
                    "c": c,
                },
                "components",
            ),
            (
                {
                    "phis": ti.Vector.field(2, dtype=ti.f32, shape=grid.d_size),
                    "c": c,
                },
                "dtype",
            ),
        )
        for fields, message in cases:
            with pytest.raises((TypeError, ValueError), match=message):
                plan.bind(fields)

        assert np.all(phis.to_numpy() == 9.0)
        assert np.all(c.to_numpy() == 8.0)

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_no_dirichlet_plan_has_zero_lifting_state_and_identity_operator(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """The periodic/Neumann fast path allocates and schedules no lifting."""
        import taichi as ti

        from tipf.bcs.runtime import BoundaryPlan
        from tipf.grid import grid_2D

        grid = grid_2D(_grid_config())
        plan = BoundaryPlan.compile(_bc(c_kind="neumann"), _specs(), grid, ti.f64)
        phis = ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size)
        c = ti.field(dtype=ti.f64, shape=grid.d_size)
        phis.fill(4.0)
        c.fill(3.0)
        bound = plan.bind({"phis": phis, "c": c})

        for name in ("phis", "c"):
            assert bound.prescribed_field(name) is None
            assert bound.free_mask(name) is None
            assert bound.lift_scratch(name) is None
        base_operator = object()
        assert (
            bound.lifted_operator(base_operator, factory=lambda *_: pytest.fail()) is base_operator
        )
        bound.initial_writeback()
        bound.final_writeback()
        assert bound.scheduled_writeback_launches == 0
        assert np.all(phis.to_numpy() == 4.0)
        assert np.all(c.to_numpy() == 3.0)

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_lifted_operator_callbacks_are_bound_to_requested_field(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """A factory for ``c`` cannot silently project or recover through ``phis``."""
        import taichi as ti

        from tipf.bcs.runtime import BoundaryPlan
        from tipf.grid import grid_2D

        grid = grid_2D(_grid_config())
        plan = BoundaryPlan.compile(_two_dirichlet_fields_bc(), _specs(), grid, ti.f64)
        bound = plan.bind(
            {
                "phis": ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size),
                "c": ti.field(dtype=ti.f64, shape=grid.d_size),
            }
        )
        source = ti.field(dtype=ti.f64, shape=grid.d_size)
        projected = ti.field(dtype=ti.f64, shape=grid.d_size)
        recovered = ti.field(dtype=ti.f64, shape=grid.d_size)
        source.fill(4.0)
        base_operator = object()

        def capture(base, project_free, recover, scratch):
            assert base is base_operator
            assert scratch is bound.lift_scratch("c")
            project_free(source, projected)
            recover(source, recovered)
            return "c-lifted"

        result = bound.lifted_operator(base_operator, field_name="c", factory=capture)

        assert result == "c-lifted"
        last_y = grid.d_size[1] - 1
        assert projected.to_numpy()[0, last_y] == 0.0
        assert projected.to_numpy()[0, 1] == 4.0
        assert recovered.to_numpy()[0, last_y] == 0.6
        assert recovered.to_numpy()[0, 1] == 4.0

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_floating_fields_exposes_all_plan_owned_precision_state(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """All floating lifting state enters the manager precision registry."""
        import taichi as ti

        from tipf.bcs.runtime import BoundaryPlan
        from tipf.grid import grid_2D
        from tipf.Sim_managers.precision import PrecisionInvariantError, assert_precision_invariant

        grid = grid_2D(_grid_config())
        plan = BoundaryPlan.compile(_bc(dirichlet=True), _specs(), grid, ti.f64)
        bound = plan.bind(
            {
                "phis": ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size),
                "c": ti.field(dtype=ti.f64, shape=grid.d_size),
            }
        )
        # Nothing is listed (or allocated) before a lifted solve asks for the state.
        assert bound.floating_fields() == {}
        assert not bound.lift_state_allocated("phis")
        bound.lift_scratch("phis")
        floating = bound.floating_fields()

        assert set(floating) == {
            "tipf.bcs.runtime.BoundBoundaryPlan.phis.g",
            "tipf.bcs.runtime.BoundBoundaryPlan.phis.lift_scratch",
        }
        assert all(field.dtype == ti.f64 for field in floating.values())
        assert all(field is not bound.neighbor_map("phis").field for field in floating.values())
        assert bound.free_mask("phis") not in floating.values()
        assert bound.prescribed_field("c") is None

        assert_precision_invariant(
            SimpleNamespace(optimization=SimpleNamespace(ti_type="f64")), floating
        )
        with pytest.raises(PrecisionInvariantError, match=r"2 field\(s\)"):
            assert_precision_invariant(
                SimpleNamespace(optimization=SimpleNamespace(ti_type="f32")), floating
            )

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_lifting_state_is_allocated_on_first_lifted_use_only(
        self, skip_if_no_taichi, taichi_initialized
    ):
        """bind and writeback allocate nothing at the grid size; the first accessor call
        allocates g, the free mask and the lift scratch of that field in one SNode tree."""
        import taichi as ti
        from taichi.lang.impl import get_runtime

        from tipf.bcs.runtime import BoundaryPlan
        from tipf.grid import grid_2D

        grid = grid_2D(_grid_config())
        plan = BoundaryPlan.compile(_two_dirichlet_fields_bc(), _specs(), grid, ti.f64)
        phis = ti.Vector.field(2, dtype=ti.f64, shape=grid.d_size)
        c = ti.field(dtype=ti.f64, shape=grid.d_size)
        phis.fill(9.0)  # materializes the model fields
        prog = get_runtime().prog

        def tree_bytes() -> int:
            # Cell bytes, not tree ids or counts: a freed tree's id is reused (see lesson L079).
            return sum(
                int(prog.get_snode_root(t).cell_size_bytes)
                for t in range(prog.get_snode_tree_size())
            )

        # Trees of earlier tests are released by the collector; settle it before each read so
        # the process-wide total cannot move for any reason but this plan.
        gc.collect()
        baseline = tree_bytes()

        bound = plan.bind({"phis": phis, "c": c})
        bound.initial_writeback()
        bound.final_writeback()
        gc.collect()
        assert tree_bytes() == baseline
        assert np.array_equal(phis.to_numpy()[0, 1], [0.25, 0.75])
        assert np.array_equal(phis.to_numpy()[1, 1], [9.0, 9.0])
        for name in ("phis", "c"):
            assert bound.has_dirichlet(name)
            assert not bound.lift_state_allocated(name)

        mask = bound.free_mask("c")
        assert bound.lift_state_allocated("c") and not bound.lift_state_allocated("phis")
        # g (f64), the int32 free mask and the scratch (f64) of one scalar field: 20 B a cell,
        # plus the tree's own alignment padding.
        # Read from the lifting state's own tree: a difference of the process-wide total also
        # moves when unrelated trees are freed.
        trees = {
            f.snode._snode_tree_id
            for f in (bound.prescribed_field("c"), mask, bound.lift_scratch("c"))
        }
        assert len(trees) == 1
        (tree_id,) = trees
        added = int(prog.get_snode_root(tree_id).cell_size_bytes)
        assert 20 * math.prod(grid.d_size) <= added <= 20 * math.prod(grid.d_size) + 16
        assert bound.free_mask("c") is mask
        last_y = grid.d_size[1] - 1
        assert mask.to_numpy()[1, last_y] == 0 and mask.to_numpy()[1, 1] == 1
        assert bound.prescribed_field("c").to_numpy()[1, last_y] == 0.6
        assert not bound.lift_state_allocated("phis")

    @pytest.mark.unit
    @pytest.mark.taichi
    def test_face_codes_and_policy_accessors_expose_compiled_policy(
        self, skip_if_no_taichi, taichi_initialized
    ):
        import taichi as ti

        from tipf.bcs.runtime import BoundaryPlan
        from tipf.grid import grid_2D

        plan = BoundaryPlan.compile(_bc(dirichlet=True), _specs(), grid_2D(_grid_config()), ti.f64)
        assert plan.face_codes("phis") == ("dirichlet", "neumann", "neumann", "neumann")
        assert plan.face_codes("c") == ("periodic",) * 4
        policy = plan.policy("phis")
        assert policy.x_min.kind == "dirichlet"
        assert policy.x_min.value == [0.25, 0.75]
        with pytest.raises(KeyError, match="nope"):
            plan.face_codes("nope")
        with pytest.raises(KeyError, match="nope"):
            plan.policy("nope")
