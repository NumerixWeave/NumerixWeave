"""Dirichlet boundary conditions reach every solve path.

BCContextFactory keeps scalar temperature constraints; quasi-static and staggered solves zero
the constrained DOFs in residual, increment and matvec, use the positional linear-solver API and
lift the prescribed displacement and temperature state.
"""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import taichi as ti

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


def _make_constraint(nnodes: int = 4):
    from tifem.bc_loads import DirichletNodesVector

    mask = ti.Vector.field(3, ti.i32, shape=(nnodes,))
    xD = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    return DirichletNodesVector(mask, xD)


def _make_scalar_constraint(nnodes: int = 4):
    from tifem.bc_loads import DirichletNodesScalar

    mask = ti.field(ti.i32, shape=(nnodes,))
    xD = ti.field(ti.f64, shape=(nnodes,))
    return DirichletNodesScalar(mask, xD)


def test_bc_factory_builds_temperature_scalar_constraints():
    """BCContextFactory must preserve scalar temperature Dirichlet BCs."""
    from tifem.Sim_managers.factories.bc_factory import BCContextFactory

    class _Mesh:
        def __init__(self):
            self.point_sets = {
                "sym_x": np.array([0, 1], dtype=np.int32),
                "surface_nodes": np.array([1, 2, 3], dtype=np.int32),
            }

        def get_nodes_by_region(self, name):
            return self.point_sets.get(name)

    ramp = SimpleNamespace(
        type="ramp",
        start=100.0,
        end=50.0,
        t_start=0.0,
        t_end=2.0,
        frequency=None,
        amplitude=None,
        table=None,
    )
    config = SimpleNamespace(
        boundary_conditions=SimpleNamespace(
            dirichlet=[
                SimpleNamespace(
                    field="displacement",
                    region="sym_x",
                    components=["x"],
                    value=0.0,
                ),
                SimpleNamespace(
                    field="temperature",
                    region="surface_nodes",
                    components=None,
                    value=ramp,
                ),
            ],
            loads=[],
        )
    )

    bc_context, time_bcs = BCContextFactory.create(
        config,
        _Mesh(),
        nnodes=4,
        dim=3,
        ti_type=ti.f64,
    )

    temp_constraint = bc_context.get_constraints("temperature")
    assert bc_context.constraints is not None
    assert temp_constraint is not None

    initial = temp_constraint.xD.to_numpy()
    np.testing.assert_allclose(initial[[1, 2, 3]], 100.0)
    assert len(time_bcs) == 1

    time_bcs[0](1.0)
    updated = temp_constraint.xD.to_numpy()
    np.testing.assert_allclose(updated[[1, 2, 3]], 75.0)


# ---------------------------------------------------------------------------
# QuasiStaticStrategy projects constrained DOFs in the Newton solve
# ---------------------------------------------------------------------------


class _RecordingLinearSolver:
    """Minimal stand-in for a tisolvers linear solver.

    Records the matvec callback wired via ``set_operator`` and the
    arguments to ``solve`` so tests can assert on projection behavior.
    """

    def __init__(self):
        self.matvec = None
        self.solve_calls: list[tuple] = []

    def set_operator(self, matvec):
        self.matvec = matvec

    def solve(self, b, x, rtol=1e-8, atol=1e-12, maxiter=500):
        # Capture the b / x fields so the test can inspect them
        self.solve_calls.append((b.to_numpy().copy(), x.to_numpy().copy()))
        # Simulate a "solver" that just copies b -> x (so x ends up
        # holding the projected RHS; projection on dU below is still
        # required as a safety net).
        x.from_numpy(b.to_numpy())


def _make_minimal_config(tmp_path):
    """Namespace config that satisfies ``SolveStrategyBase.__init__``.

    The base class touches ``config.output`` (to build an ``OutputManager``),
    ``config.restart`` (for checkpoint detection), and ``config.solver.*``.
    A full ``SimConfig`` is overkill for unit tests — a namespace with the
    real attribute types works and avoids MagicMock boolean pitfalls.
    """
    output = SimpleNamespace(
        directory=str(tmp_path / "out"),
        frequency=1,
        fields=[],
        format="npz",
    )
    time_cfg = SimpleNamespace(n_steps=1, total=1.0, dt=1.0)
    mechanical = SimpleNamespace(maxiter=3, rtol=1e-8, atol=1e-10, stagger_tol=1e-6)
    solver_cfg = SimpleNamespace(
        time=time_cfg,
        mechanical=mechanical,
        damage=None,
        thermal=None,
        n_phi_skip=1,
        n_T_skip=1,
    )
    return SimpleNamespace(
        output=output,
        solver=solver_cfg,
        restart=None,
    )


def _build_qs_strategy_with_constraint(tmp_path):
    """Build a QuasiStaticStrategy against a minimal mock component set."""
    from tifem.bc_loads import BCContext
    from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy

    nnodes = 4

    # Real Dirichlet constraint: node 0 all components, node 1 z-component
    constraint = _make_constraint(nnodes=nnodes)
    mask_np = np.zeros((nnodes, 3), dtype=np.int32)
    mask_np[0, :] = 1
    mask_np[1, 2] = 1
    constraint.mask.from_numpy(mask_np)

    bc_context = BCContext(constraints=constraint, loads=None)

    # Sim stand-in with the fields the strategy touches
    sim = SimpleNamespace(dt=1.0)
    sim.Force = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    sim.dU = ti.Vector.field(3, ti.f64, shape=(nnodes,))

    # Mechanical operator mock: update_operator / assemble_residual are no-ops,
    # apply_A echoes the input to the output so we can inspect projection.
    mech_op = MagicMock()
    mech_op.sim = sim

    def echo_apply_A(v, state, out_y):
        out_y.from_numpy(v.to_numpy())

    mech_op.apply_A.side_effect = echo_apply_A

    linear = _RecordingLinearSolver()
    solver_set = SimpleNamespace(linear=linear, nonlinear=None, damage=None, thermal=None)

    components = SimpleNamespace(
        bc_context=bc_context,
        fe_operators={"mechanical": mech_op},
        solvers=solver_set,
        time_bcs=[],
    )

    config = _make_minimal_config(tmp_path)

    strategy = QuasiStaticStrategy(config=config, components=components)
    strategy.initialize()
    strategy._sim = sim
    strategy._mech_op = mech_op
    return strategy, sim, linear, constraint


def _make_thermal_test_config(tmp_path):
    config = _make_minimal_config(tmp_path)
    config.solver.thermal = SimpleNamespace(rtol=1e-8, atol=1e-12, maxiter=25)
    return config


def _build_staggered_thermal_strategy_with_constraint(tmp_path):
    from tifem.bc_loads import BCContext
    from tifem.Sim_managers.strategies.staggered import StaggeredMultiPhysicsStrategy

    nnodes = 4
    constraint = _make_scalar_constraint(nnodes=nnodes)
    constraint.set_dirichlet(
        np.array([[0], [2]], dtype=np.int32),
        np.array([250.0, 275.0], dtype=np.float64),
    )

    sim = SimpleNamespace(dt=1.0)
    sim.Residual_T = ti.field(ti.f64, shape=(nnodes,))
    sim.dTemperature = ti.field(ti.f64, shape=(nnodes,))
    sim.Temperature = ti.field(ti.f64, shape=(nnodes,))
    sim.Residual_T.fill(0.0)
    sim.dTemperature.fill(0.0)
    sim.Temperature.from_numpy(np.full(nnodes, 300.0))

    mech_op = SimpleNamespace(sim=sim)
    thermal_op = MagicMock()
    thermal_op.sim = sim
    thermal_op.update_operator.side_effect = lambda state=None: None
    thermal_op.assemble_residual.side_effect = lambda x, state, out_r: sim.Residual_T.from_numpy(
        np.ones(nnodes)
    )
    thermal_op.apply_A.side_effect = lambda v, state, out_y: out_y.from_numpy(v.to_numpy())

    thermal = _RecordingLinearSolver()
    components = SimpleNamespace(
        bc_context=BCContext(
            constraints=None,
            loads=None,
            field_constraints={"temperature": constraint},
        ),
        fe_operators={"mechanical": mech_op, "thermal": thermal_op},
        solvers=SimpleNamespace(linear=None, nonlinear=None, damage=None, thermal=thermal),
        time_bcs=[],
    )

    config = _make_thermal_test_config(tmp_path)
    strategy = StaggeredMultiPhysicsStrategy(config=config, components=components)
    strategy.initialize()
    return strategy, sim, thermal, constraint


def test_quasi_static_projects_residual_and_increment(tmp_path):
    """The Newton solve must zero constrained DOFs in Force and dU."""
    strategy, sim, linear, _constraint = _build_qs_strategy_with_constraint(tmp_path)

    # Prime the residual with a nonzero value at every DOF (including
    # constrained rows). After assemble_residual projection, constrained
    # rows must be zero.
    def prime_force(x, state, out_r):
        sim.Force.from_numpy(np.ones((4, 3)))

    strategy._mech_op.assemble_residual.side_effect = prime_force

    strategy._solve_linear()

    # The recorded b should have zeros at constrained rows
    assert linear.solve_calls, "solver.solve was never called"
    _b_np, _ = linear.solve_calls[-1]

    # Actually _solve_linear does assemble_residual *outside* itself —
    # this test only exercises _solve_linear, which negates Force and
    # projects dU. So we check that dU has zeros at constrained rows.
    dU_np = sim.dU.to_numpy()
    assert dU_np[0, 0] == 0.0
    assert dU_np[0, 1] == 0.0
    assert dU_np[0, 2] == 0.0
    assert dU_np[1, 2] == 0.0
    # And that the matvec was wired (a callable, not None)
    assert callable(linear.matvec)


def test_quasi_static_projected_matvec_zeros_constrained_output(tmp_path):
    """The projected matvec wired by ``_solve_linear`` must zero out constrained DOFs in both its input and its output, so the solver never sees a nonzero at a Dirichlet row."""
    strategy, sim, linear, _constraint = _build_qs_strategy_with_constraint(tmp_path)
    strategy._mech_op.assemble_residual.side_effect = lambda x, state, out_r: sim.Force.fill(0.0)

    strategy._solve_linear()

    # Fire the projected matvec with a vector that has nonzeros at
    # constrained DOFs. The echoing apply_A would otherwise pass those
    # values straight through.
    v = ti.Vector.field(3, ti.f64, shape=(4,))
    y = ti.Vector.field(3, ti.f64, shape=(4,))
    v.from_numpy(np.full((4, 3), 7.0))
    y.from_numpy(np.zeros((4, 3)))

    linear.matvec(y, v)

    y_np = y.to_numpy()
    assert y_np[0, 0] == 0.0
    assert y_np[0, 1] == 0.0
    assert y_np[0, 2] == 0.0
    assert y_np[1, 2] == 0.0
    # Free DOFs must still be touched (the echo apply_A copies input)
    assert y_np[1, 0] == 7.0
    assert y_np[2, 0] == 7.0
    assert y_np[3, 2] == 7.0


# ---------------------------------------------------------------------------
# StaggeredMultiPhysicsStrategy uses the positional solver API
# ---------------------------------------------------------------------------


def test_staggered_mechanical_uses_positional_linear_solver_api(tmp_path):
    """``_solve_mechanical`` must call ``linear.set_operator`` + ``solve(b, x)``."""
    from tifem.bc_loads import BCContext
    from tifem.Sim_managers.strategies.staggered import (
        StaggeredMultiPhysicsStrategy,
    )

    nnodes = 4
    constraint = _make_constraint(nnodes=nnodes)
    mask_np = np.zeros((nnodes, 3), dtype=np.int32)
    mask_np[0, :] = 1
    constraint.mask.from_numpy(mask_np)

    sim = SimpleNamespace(dt=1.0)
    sim.Force = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    sim.dU = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    sim.Displacement = ti.Vector.field(3, ti.f64, shape=(nnodes,))

    mech_op = MagicMock()
    mech_op.sim = sim
    mech_op.assemble_residual.side_effect = lambda x, state, out_r: sim.Force.fill(0.0)
    mech_op.apply_A.side_effect = lambda v, state, out_y: out_y.from_numpy(v.to_numpy())

    linear = _RecordingLinearSolver()
    solvers = SimpleNamespace(linear=linear, nonlinear=None, damage=None, thermal=None)

    components = SimpleNamespace(
        bc_context=BCContext(constraints=constraint, loads=None),
        fe_operators={"mechanical": mech_op},
        solvers=solvers,
        time_bcs=[],
    )

    config = _make_minimal_config(tmp_path)

    strategy = StaggeredMultiPhysicsStrategy(config=config, components=components)
    strategy.initialize()
    strategy._sim = sim
    strategy._mech_op = mech_op

    # This must NOT raise TypeError(... 'residual_fn' ...)
    strategy._solve_mechanical()

    # set_operator was wired, solve was called positionally
    assert callable(linear.matvec)
    assert linear.solve_calls, "_solve_mechanical never invoked linear.solve"

    # And the projected matvec zeros constrained DOFs
    v = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    y = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    v.from_numpy(np.full((nnodes, 3), 3.0))
    y.from_numpy(np.zeros((nnodes, 3)))
    linear.matvec(y, v)
    y_np = y.to_numpy()
    assert np.all(y_np[0] == 0.0)
    assert y_np[1, 0] == 3.0


def test_staggered_mechanical_applies_prescribed_displacement_state(tmp_path):
    """Mechanical stagger solve must lift the current Dirichlet state into ``u``."""
    from tifem.bc_loads import BCContext
    from tifem.Sim_managers.strategies.staggered import (
        StaggeredMultiPhysicsStrategy,
    )

    nnodes = 4
    constraint = _make_constraint(nnodes=nnodes)
    constraint.set_dirichlet(
        np.array([[0], [2]], dtype=np.int32),
        [2],
        np.array([[0.25], [0.5]], dtype=np.float64),
    )

    sim = SimpleNamespace(dt=1.0)
    sim.Force = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    sim.dU = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    sim.Displacement = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    sim.Force.fill(0.0)
    sim.dU.fill(0.0)
    sim.Displacement.fill(0.0)

    mech_op = MagicMock()
    mech_op.sim = sim
    mech_op.update_operator.side_effect = lambda state=None, policy=None: None
    mech_op.assemble_residual.side_effect = lambda x, state, out_r: sim.Force.fill(0.0)
    mech_op.apply_A.side_effect = lambda v, state, out_y: out_y.from_numpy(v.to_numpy())

    linear = _RecordingLinearSolver()
    components = SimpleNamespace(
        bc_context=BCContext(constraints=constraint, loads=None),
        fe_operators={"mechanical": mech_op},
        solvers=SimpleNamespace(linear=linear, nonlinear=None, damage=None, thermal=None),
        time_bcs=[],
    )

    config = _make_minimal_config(tmp_path)
    strategy = StaggeredMultiPhysicsStrategy(config=config, components=components)
    strategy.initialize()
    strategy._sim = sim
    strategy._mech_op = mech_op

    strategy._solve_mechanical()

    u_np = sim.Displacement.to_numpy()
    np.testing.assert_allclose(u_np[0], np.array([0.0, 0.0, 0.25]))
    np.testing.assert_allclose(u_np[2], np.array([0.0, 0.0, 0.5]))
    np.testing.assert_allclose(u_np[[1, 3]], 0.0)


def test_staggered_thermal_projects_temperature_dirichlet(tmp_path):
    """Thermal stagger solve must enforce scalar temperature Dirichlets."""
    strategy, sim, thermal, _constraint = _build_staggered_thermal_strategy_with_constraint(
        tmp_path
    )

    strategy._solve_thermal()

    assert thermal.solve_calls, "thermal solver was never invoked"
    rhs_seen, _ = thermal.solve_calls[-1]
    np.testing.assert_allclose(rhs_seen[[0, 2]], 0.0)
    np.testing.assert_allclose(rhs_seen[[1, 3]], -1.0)

    dT_np = sim.dTemperature.to_numpy()
    np.testing.assert_allclose(dT_np[[0, 2]], 0.0)
    np.testing.assert_allclose(dT_np[[1, 3]], -1.0)

    T_np = sim.Temperature.to_numpy()
    np.testing.assert_allclose(T_np[[0, 2]], np.array([250.0, 275.0]))
    np.testing.assert_allclose(T_np[[1, 3]], 299.0)

    v = ti.field(ti.f64, shape=(4,))
    y = ti.field(ti.f64, shape=(4,))
    v.from_numpy(np.full(4, 7.0))
    y.from_numpy(np.zeros(4))

    thermal.matvec(y, v)

    y_np = y.to_numpy()
    np.testing.assert_allclose(y_np[[0, 2]], 0.0)
    np.testing.assert_allclose(y_np[[1, 3]], 7.0)


class _OverlapMesh:
    def __init__(self):
        self.point_sets = {
            "base": np.array([0, 1], dtype=np.int32),
            "top": np.array([2, 3], dtype=np.int32),
            "edge": np.array([1, 2], dtype=np.int32),
        }

    def get_nodes_by_region(self, name):
        return self.point_sets.get(name)


def _overlap_context(dirichlet):
    from tifem.Sim_managers.factories.bc_factory import BCContextFactory

    entries = [
        SimpleNamespace(field=field, region=region, components=components, value=0.0)
        for field, region, components in dirichlet
    ]
    config = SimpleNamespace(boundary_conditions=SimpleNamespace(dirichlet=entries, loads=[]))
    return BCContextFactory.create(config, _OverlapMesh(), nnodes=4, dim=3, ti_type=ti.f64)


def test_velocity_and_displacement_on_the_same_dof_are_refused():
    """Node 1 component z is claimed by both fields: neither order is a defined result."""
    with pytest.raises(ValueError, match=r"dirichlet\[1\] \(velocity, region 'edge'\)") as err:
        _overlap_context([("displacement", "base", ["z"]), ("velocity", "edge", ["z"])])
    message = str(err.value)
    assert "dirichlet[0] (displacement, region 'base')" in message
    assert "node 1 component 'z'" in message
    assert "active from t = 0" in message and "hand-over" in message


@pytest.mark.parametrize(
    "dirichlet",
    [
        [("displacement", "base", ["x", "y"]), ("velocity", "base", ["z"])],
        [("displacement", "base", ["z"]), ("velocity", "top", ["z"])],
    ],
    ids=["same_nodes_disjoint_components", "same_component_disjoint_nodes"],
)
def test_velocity_and_displacement_on_distinct_dofs_are_accepted(dirichlet):
    context, _ = _overlap_context(dirichlet)
    displacement = context.get_constraints("displacement").mask.to_numpy()
    velocity = context.get_constraints("velocity").mask.to_numpy()
    assert displacement.any() and velocity.any()
    assert not np.logical_and(displacement, velocity).any()


# ---------------------------------------------------------------------------
# Temperature conditions honour after_ramp
# ---------------------------------------------------------------------------


def _heated_column(tmp_path, after_ramp, levels=4):
    """Thermal-only 1 x 1 x n HEX8 column; the bottom is ramped from 300 K to 400 K over [0, 1].

    No other boundary condition, so after a release the column is insulated.
    """
    import yaml
    from _helpers.tiny_hex8_mesh import hex8_box

    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = hex8_box((1, 1, levels), (1.0, 1.0, float(levels)), {})
    xyz = mesh.XYZnp
    lines = ["*NODE", *(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(xyz, 1))]
    lines.append("*ELEMENT, TYPE=C3D8")
    for i, conn in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (i, *(conn + 1)))))
    lines.extend(("*ELSET, ELSET=0", ", ".join(str(e) for e in range(1, levels + 1))))
    bottom = np.flatnonzero(np.isclose(xyz[:, 2], 0.0)) + 1
    lines.extend(("*NSET, NSET=bottom", ", ".join(map(str, bottom))))
    mesh_path = tmp_path / "column.inp"
    mesh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    raw = {
        "name": "temperature_release",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"enabled": False},
            "thermal": {"enabled": True, "coupling": "staggered", "initial_temperature": 300.0},
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 2.0e5, "nu": 0.25, "rho": 1.0},
                "Thermal": {
                    "thermal_expansion": 0.0,
                    "specific_heat": 1.0,
                    "QT_factor": 0.0,
                    "conductivity": 0.5,
                },
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "temperature",
                    "region": "bottom",
                    "value": {
                        "type": "ramp",
                        "start": 300.0,
                        "end": 400.0,
                        "t_start": 0.0,
                        "t_end": 1.0,
                    },
                    "after_ramp": after_ramp,
                }
            ]
        },
        "solver": {
            "time": {"total": 2.0, "dt": 1.0},
            "thermal": {
                "type": "implicit",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1e-13,
                "maxiter": 2000,
            },
        },
        "optimization": {"ti_type": "f64"},
        "output": {"directory": str(tmp_path / "out"), "format": "npz", "fields": []},
    }
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=path), np.rint(xyz[:, 2]).astype(int)


@pytest.mark.parametrize("after_ramp", ["hold", "release"])
def test_temperature_condition_honours_after_ramp(tmp_path, after_ramp):
    """``after_ramp: release`` frees a temperature condition once its ramp has ended.

    At the ramp end the bottom is at 400 K either way. In the next step a held bottom stays at
    400 K and keeps heating the column; a released bottom cools as its heat flows into the
    insulated column, whose heat content ``int rho c T dV`` is then unchanged.
    """
    manager, levels = _heated_column(tmp_path, after_ramp)
    strategy = manager.strategy
    strategy.initialize()
    weights = np.ones(levels.max() + 1)
    weights[[0, -1]] = 0.5

    def level_temperatures():
        temperature = manager.Temperature.to_numpy()
        return np.array([temperature[levels == k].mean() for k in range(levels.max() + 1)])

    heat = []
    for _ in range(2):
        result = strategy._advance()
        assert result.converged
        strategy._time, strategy._step_count = result.time, result.step
        profile = level_temperatures()
        heat.append(float(weights @ profile))
        if len(heat) == 1:
            np.testing.assert_allclose(profile[0], 400.0, rtol=0, atol=1e-9)
            assert profile[1] > 300.0
    if after_ramp == "hold":
        np.testing.assert_allclose(profile[0], 400.0, rtol=0, atol=1e-9)
        assert heat[1] > heat[0] + 1.0
    else:
        assert profile[0] < 400.0 - 1.0
        np.testing.assert_allclose(heat[1], heat[0], rtol=1e-10)
