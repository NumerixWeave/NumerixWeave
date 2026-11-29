"""Mechanical, thermal and phase-field sub-solvers on mock operators and small Taichi fields.

Each analysis type steps and swaps state; implicit dynamics publishes dt, refreshes the tangent
and applies constraints; the thermal sub-solver drives a real CG positionally; PFFSubSolver
binds the SPALL or SHEAR triplet, skips history when disabled and restores the RHS on failure.
"""

import gc
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import taichi as ti

from tifem.bc_loads import BCContext, DirichletNodesVector
from tifem.Sim_managers.config.schema import (
    BCConfig,
    DamageConfig,
    ElasticParams,
    GTNParams,
    MaterialConfig,
    MechanicalSolverConfig,
    MechanicsConfig,
    MeshConfig,
    PhysicalParams,
    PhysicsConfig,
    PowerLawSimpleParams,
    SimConfig,
    SolverConfig,
    ThermalConfig,
    ThermalSolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.strategies._pf_helper import SHEAR, SPALL, FieldTriplet
from tifem.Sim_managers.strategies.sub_solvers import SubSolveResult
from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver
from tifem.Sim_managers.strategies.sub_solvers.phase_field import PFFSubSolver
from tifem.Sim_managers.strategies.sub_solvers.thermal import ThermalSubSolver
from tisolvers.linear import CGPCGSolver, LayoutSpec

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------
def _make_field(shape, fill=0.0):
    """Allocate a real Taichi field matching the requested shape.

    Tier-C tests used to wrap numpy arrays in SimpleNamespace adapters here,
    which forced the mechanical sub-solver to keep a numpy-oriented Newton
    fallback alive alongside the canonical Taichi-field path.  Phase 2 of
    april_fix removes that split: the fallback is now Taichi-native only,
    and test fixtures allocate real ``ti.Vector.field`` / ``ti.field``
    backing storage.  The session-scoped ``taichi_initialized`` fixture in
    ``tests/conftest.py`` already calls ``ti.init(arch=ti.cpu)`` so these
    allocations succeed without a GPU.
    """
    import taichi as ti

    if len(shape) == 2:
        nnodes, dim = shape
        f = ti.Vector.field(dim, dtype=ti.f64, shape=(nnodes,))
    elif len(shape) == 1:
        (nnodes,) = shape
        f = ti.field(dtype=ti.f64, shape=(nnodes,))
    else:
        raise ValueError(f"_make_field: unsupported shape {shape!r}")
    if fill != 0.0:
        f.fill(fill)
    return f


def _make_mock_sim(nnodes=10, dim=3):
    """Create a minimal mock sim with numpy-backed fields."""
    return SimpleNamespace(
        Displacement=_make_field((nnodes, dim)),
        Displacement0=_make_field((nnodes, dim)),
        Velocity=_make_field((nnodes, dim)),
        Velocity0=_make_field((nnodes, dim)),
        Acceleration=_make_field((nnodes, dim)),
        Force=_make_field((nnodes, dim)),
        Temperature=_make_field((nnodes,), fill=293.15),
        Temperature0=_make_field((nnodes,), fill=293.15),
        dTemperature=_make_field((nnodes,)),
        Residual_T=_make_field((nnodes,)),
        Phi=_make_field((nnodes,)),
        Phi0=_make_field((nnodes,)),
        dPhi=_make_field((nnodes,)),
        Force_phi=_make_field((nnodes,)),
        History=_make_field((nnodes,)),
        VoidFraction=_make_field((nnodes,)),
        ElementActive=_make_field((nnodes,), fill=1.0),
        PEEQ=_make_field((nnodes,)),
        PEEQ0=_make_field((nnodes,)),
        EPrate=_make_field((nnodes,)),
        EPrate0=_make_field((nnodes,)),
        El_Temp=_make_field((nnodes,)),
        El_Temp0=_make_field((nnodes,)),
    )


def _make_mock_operator():
    """Create a mock FE operator.

    The operator callables match the FEOperatorBase signature used by
    MechanicalSubSolver bridge methods and the ``ThermalOperatorPartial``
    adapter contract:
      assemble_residual(x, state, out_r)
      apply_A(v, state, out_y)

    Param names match the real operator so callers can use kwargs
    (``x=sim.Temperature, state=sim, out_r=rhs_field``).
    """

    def _assemble_residual(x, state=None, out_r=None):
        """Zero residual — system is always at equilibrium."""
        if hasattr(x, "to_numpy"):
            shape = x.to_numpy().shape
            result = np.zeros(shape)
        else:
            result = np.zeros_like(x)
        if out_r is not None:
            out_r.from_numpy(result)
        return result

    def _apply_A(v, state=None, out_y=None):
        """Identity tangent: K*v = v."""
        result = v.to_numpy().copy() if hasattr(v, "to_numpy") else v.copy()
        if out_y is not None:
            out_y.from_numpy(result)
        return result

    return SimpleNamespace(
        assemble_residual=_assemble_residual,
        apply_A=_apply_A,
        apply_bcs=lambda t, dt: None,
        apply_velocity_bcs=lambda t: None,
        update_stress_and_forces=lambda t, dt: None,
        update_operator=lambda state=None, policy=None: None,
        compute_lumped_mass=lambda: np.ones(30),  # 10 nodes * 3 dim
        compute_dt_cfl=lambda: 1e-5,
        update_history=lambda: None,
    )


def _make_mock_solver():
    """Create a mock solver compatible with the canonical Taichi contract.

    Implements ``set_operator(fn)`` / ``set_rhs(rhs)`` / ``solve(*args)``
    where ``solve`` accepts either the linear positional form
    ``solve(b, x, rtol=..., atol=..., maxiter=...)`` or the constrained
    damage form ``solve(d, d_old, verbose=...)``.  In both cases it
    leaves the output field untouched (zero increment) so tests that
    only check wiring still pass.
    """
    state: dict[str, Any] = {"operator": None, "rhs": None, "calls": []}

    def set_operator(fn):
        state["operator"] = fn

    def set_rhs(rhs):
        state["rhs"] = rhs

    def solve(*args, **kwargs):
        state["calls"].append({"args": args, "kwargs": kwargs})
        # Identity no-op: leave the solution field (arg 1 for linear;
        # arg 0 for damage) at its incoming value.
        return {"converged": True, "iterations": 0, "residual_norm": 0.0}

    def norm2(x):
        """Euclidean norm mimicking ``LinearSolverBase.norm2``.

        Real solvers delegate to a Taichi-side pairwise / Kahan reduction;
        the mock just routes through numpy for simplicity.  Returns a
        Python float so callers can compare against atol/rtol directly.
        """
        import numpy as np

        arr = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
        return float(np.linalg.norm(arr))

    return SimpleNamespace(
        set_operator=set_operator,
        set_rhs=set_rhs,
        solve=solve,
        norm2=norm2,
        _state=state,
    )


def _make_mock_solver_set(with_thermal=False, with_damage=False):
    """Create a mock SolverSet."""
    return SimpleNamespace(
        linear=_make_mock_solver(),
        nonlinear=None,
        damage=_make_mock_solver() if with_damage else None,
        thermal=_make_mock_solver() if with_thermal else None,
        preconditioner=None,
        layouts={},
    )


def _make_mock_nonlinear_solver():
    """Create a mock nonlinear solver using the NewtonKrylov contract."""
    state: dict[str, Any] = {
        "residual": None,
        "jvp": None,
        "tangent": None,
        "calls": [],
    }

    def set_residual(fn):
        state["residual"] = fn

    def set_jacobian_vector_product(fn):
        state["jvp"] = fn

    def set_tangent_assembler(fn):
        state["tangent"] = fn

    def solve(x, F, max_iters=50, tol=1e-8, verbose=False):
        state["calls"].append(
            {
                "x": x,
                "F": F,
                "max_iters": max_iters,
                "tol": tol,
                "verbose": verbose,
            }
        )
        if state["tangent"] is not None:
            state["tangent"]()
        if state["residual"] is not None:
            state["residual"]()
        return {"status": "converged", "iters": 1, "F_norm": 0.0}

    def norm2(x):
        arr = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
        return float(np.linalg.norm(arr))

    return SimpleNamespace(
        set_residual=set_residual,
        set_jacobian_vector_product=set_jacobian_vector_product,
        set_tangent_assembler=set_tangent_assembler,
        solve=solve,
        norm2=norm2,
        _state=state,
    )


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------
def _make_qs_config():
    """Minimal quasi-static config."""
    return SimConfig(
        name="test_qs",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True,
                analysis_type="quasi_static",
            ),
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.01),
            mechanical=MechanicalSolverConfig(type="newton_krylov"),
        ),
    )


def _make_explicit_config():
    """Minimal explicit dynamic config."""
    return SimConfig(
        name="test_explicit",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True,
                analysis_type="explicit_dynamic",
            ),
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt="auto"),
            mechanical=MechanicalSolverConfig(type="explicit_central_diff"),
        ),
    )


def _make_implicit_dynamic_config():
    """Minimal implicit dynamic config."""
    return SimConfig(
        name="test_implicit_dyn",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True,
                analysis_type="implicit_dynamic",
            ),
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.001),
            mechanical=MechanicalSolverConfig(type="newton_krylov"),
        ),
    )


def _make_implicit_dynamic_plastic_config():
    """Minimal implicit dynamic config with plastic material history."""
    config = _make_implicit_dynamic_config()
    return config.model_copy(
        update={
            "materials": [
                MaterialConfig(
                    id=0,
                    regions=[1],
                    type="PowerLawSimp",
                    Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
                    Plastic=PowerLawSimpleParams(sigma0=200.0, K=1000.0, n=0.2),
                )
            ]
        }
    )


def _make_thermal_config(solver_type="implicit"):
    """Minimal thermal config."""
    return SimConfig(
        name="test_thermal",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=False),
            thermal=ThermalConfig(enabled=True),
            coupling_mode="single_physics",
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.01),
            thermal=ThermalSolverConfig(type=solver_type),
        ),
    )


def _make_pff_config(solver_approach="history"):
    """Minimal PFF config."""
    config_dict = {
        "name": "test_pff",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"enabled": True, "analysis_type": "explicit_dynamic"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "solver_approach": solver_approach,
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
            }
        ],
        "boundary_conditions": {},
        "solver": {
            "time": {"total": 1.0, "dt": "auto"},
            "mechanical": {"type": "explicit_central_diff"},
        },
    }
    if solver_approach == "damage_solver":
        config_dict["solver"]["damage"] = {"type": "staggered_iteration"}
    return SimConfig.model_validate(config_dict)


def _make_gtn_config():
    """Minimal GTN config."""
    return SimConfig(
        name="test_gtn",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True,
                analysis_type="explicit_dynamic",
            ),
            damage=DamageConfig(enabled=True, model="gtn"),
            coupling_mode="single_physics",
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="JohnsonCook",
                Physical=PhysicalParams(rho=7850.0, cp=460.0),
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
                GTN=GTNParams(fc=0.1, ff=0.3),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt="auto"),
            mechanical=MechanicalSolverConfig(type="explicit_central_diff"),
        ),
    )


# ---------------------------------------------------------------------------
# Test: MechanicalSubSolver
# ---------------------------------------------------------------------------
class TestMechanicalSubSolverQS:
    def test_quasi_static_step_converges(self):
        config = _make_qs_config()
        sim = _make_mock_sim()
        op = _make_mock_operator()
        solvers = _make_mock_solver_set()

        sub = MechanicalSubSolver(op, solvers, config, sim)
        result = sub.step(0.0, 0.01)

        assert isinstance(result, SubSolveResult)
        assert result.converged is True


class TestMechanicalSubSolverExplicit:
    def test_explicit_dynamics_needs_the_run_components(self):
        """The explicit step is the explicit strategy's, which reads the run's BCs and loads."""
        config = _make_explicit_config()
        sub = MechanicalSubSolver(
            _make_mock_operator(), _make_mock_solver_set(), config, _make_mock_sim()
        )
        assert sub.advances_time_bcs is False
        with pytest.raises(RuntimeError, match="needs the run's components"):
            sub.initialize()

    def test_swap_state(self):
        config = _make_explicit_config()
        sim = _make_mock_sim()
        sub = MechanicalSubSolver(
            _make_mock_operator(),
            _make_mock_solver_set(),
            config,
            sim,
        )

        # Set displacement to non-zero
        sim.Displacement.from_numpy(np.ones((10, 3)))
        sub.swap_state()

        # Displacement0 should now match Displacement
        np.testing.assert_array_equal(
            sim.Displacement0.to_numpy(),
            np.ones((10, 3)),
        )


class TestMechanicalSubSolverImplicit:
    def test_implicit_dynamic_step(self):
        config = _make_implicit_dynamic_config()
        sim = _make_mock_sim()
        op = _make_mock_operator()
        solvers = _make_mock_solver_set()

        sub = MechanicalSubSolver(op, solvers, config, sim)
        sub.initialize()
        result = sub.step(0.0, 0.001)

        assert isinstance(result, SubSolveResult)
        assert result.converged is True

    def test_implicit_dynamic_publishes_dt_before_operator_assembly(self):
        config = _make_implicit_dynamic_config()
        sim = _make_mock_sim()
        op = _make_mock_operator()
        observed_dt: list[float] = []

        def _capture_dt(state=None):
            _ = state
            observed_dt.append(sim.dt)

        op.update_operator = _capture_dt

        sub = MechanicalSubSolver(op, _make_mock_solver_set(), config, sim)
        sub.initialize()
        result = sub.step(0.0, 0.001)

        assert result.converged is True
        assert observed_dt == [pytest.approx(0.001)]

    def test_implicit_dynamic_emits_history_rows_metadata(self):
        config = _make_implicit_dynamic_config()
        sim = _make_mock_sim()
        op = _make_mock_operator()

        sub = MechanicalSubSolver(op, _make_mock_solver_set(), config, sim)
        sub.initialize()
        result = sub.step(0.0, 0.001)

        rows = result.metadata.get("history_rows", [])
        assert rows
        assert rows[0]["iter"] == 1
        assert "residual_norm" in rows[0]
        assert "status" in rows[0]

    def test_implicit_dynamic_uses_configured_nonlinear_solver_when_available(self):
        config = _make_implicit_dynamic_config()
        sim = _make_mock_sim()
        op = _make_mock_operator()
        op.assemble_residual = lambda x, state=None, out_r=None: out_r.fill(1.0)
        solvers = _make_mock_solver_set()
        solvers.nonlinear = _make_mock_nonlinear_solver()

        sub = MechanicalSubSolver(op, solvers, config, sim)
        sub.initialize()
        result = sub.step(0.0, 0.001)

        assert result.converged is True
        assert len(solvers.nonlinear._state["calls"]) == 1
        assert callable(solvers.nonlinear._state["residual"])
        assert callable(solvers.nonlinear._state["jvp"])
        assert callable(solvers.nonlinear._state["tangent"])

    def test_implicit_dynamic_refreshes_tangent_each_newton_iteration(self):
        config = _make_implicit_dynamic_config()
        sim = _make_mock_sim()
        op = _make_mock_operator()
        update_calls: list[int] = []
        residual_calls = {"count": 0}

        def _update_operator(state=None, policy=None):
            _ = (state, policy)
            update_calls.append(1)

        def _assemble_residual(x, state=None, out_r=None):
            _ = (x, state)
            residual_calls["count"] += 1
            value = 1.0 if residual_calls["count"] == 1 else 0.0
            out_r.fill(value)

        op.update_operator = _update_operator
        op.assemble_residual = _assemble_residual

        sub = MechanicalSubSolver(op, _make_mock_solver_set(), config, sim)
        sub.initialize()
        result = sub.step(0.0, 0.001)

        assert result.converged is True
        assert residual_calls["count"] == 2
        assert len(update_calls) == 2

    def test_implicit_dynamic_falls_back_to_linear_solver_without_nonlinear(self):
        config = _make_implicit_dynamic_config()
        sim = _make_mock_sim()
        op = _make_mock_operator()
        solvers = _make_mock_solver_set()

        sub = MechanicalSubSolver(op, solvers, config, sim)
        sub.initialize()
        result = sub.step(0.0, 0.001)

        assert result.converged is True
        assert callable(solvers.linear._state["operator"])

    def test_implicit_dynamic_applies_displacement_constraints(self):
        import taichi as ti

        config = _make_implicit_dynamic_config()
        sim = _make_mock_sim()
        op = _make_mock_operator()

        mask = ti.Vector.field(3, dtype=ti.i32, shape=(10,))
        xD = ti.Vector.field(3, dtype=ti.f64, shape=(10,))
        constraint = DirichletNodesVector(mask, xD)
        constraint.set_dirichlet(
            np.asarray([[0], [3]], dtype=np.int32),
            [2],
            np.asarray([[0.2], [0.4]], dtype=np.float64),
        )
        op.bc_context = BCContext(constraints=constraint, loads=None)

        sub = MechanicalSubSolver(op, _make_mock_solver_set(), config, sim)
        sub.initialize()
        result = sub.step(0.0, 0.001)

        assert result.converged is True
        u = sim.Displacement.to_numpy()
        v = sim.Velocity.to_numpy()
        a = sim.Acceleration.to_numpy()

        np.testing.assert_allclose(u[0, 2], 0.2)
        np.testing.assert_allclose(u[3, 2], 0.4)
        np.testing.assert_allclose(u[[1, 2, 4, 5, 6, 7, 8, 9], 2], 0.0)
        assert v[0, 2] == pytest.approx(400.0)
        assert v[3, 2] == pytest.approx(800.0)
        assert a[0, 2] == pytest.approx(8.0e5)
        assert a[3, 2] == pytest.approx(1.6e6)

    def test_implicit_dynamic_swap_state_copies_plastic_history(self):
        config = _make_implicit_dynamic_plastic_config()
        sim = _make_mock_sim()
        sim.PEEQ.fill(0.2)
        sim.EPrate.fill(0.03)
        sim.El_Temp.fill(325.0)
        sub = MechanicalSubSolver(
            _make_mock_operator(),
            _make_mock_solver_set(),
            config,
            sim,
        )

        sub.swap_state()

        np.testing.assert_allclose(sim.PEEQ0.to_numpy(), 0.2)
        np.testing.assert_allclose(sim.EPrate0.to_numpy(), 0.03)
        np.testing.assert_allclose(sim.El_Temp0.to_numpy(), 325.0)

    def test_implicit_acceptance_copies_native_pairs_without_full_swap(self, monkeypatch):
        config = _make_implicit_dynamic_plastic_config()
        config.physics = config.physics.model_copy(update={"thermal": ThermalConfig(enabled=True)})
        sim = _make_mock_sim()
        sim.Swap = MagicMock()
        sim.Velocity0 = sim.Velocity
        sim.Temperature.fill(400.0)
        sim.Temperature0.fill(300.0)
        native = np.arange(20, dtype=np.float64).reshape(10, 2)[::-1].copy()
        sim.PEEQ = ti.field(ti.f64, shape=native.shape)
        sim.PEEQ0 = ti.field(ti.f64, shape=native.shape)
        sim.PEEQ.from_numpy(native)
        operator = _make_mock_operator()
        operator.commit_step = MagicMock()
        sub = MechanicalSubSolver(operator, _make_mock_solver_set(), config, sim)

        def forbid_copy(*args, **kwargs):
            pytest.fail("Acceptance attempted a host transfer or an in-place archive copy")

        with monkeypatch.context() as patch:
            patch.setattr(sim.PEEQ, "to_numpy", forbid_copy)
            patch.setattr(sim.PEEQ0, "from_numpy", forbid_copy)
            patch.setattr(sim.Velocity, "copy_from", forbid_copy)
            sub.swap_state()

        np.testing.assert_array_equal(sim.PEEQ0.to_numpy(), native)
        np.testing.assert_array_equal(sim.Temperature0.to_numpy(), 300.0)
        sim.Swap.assert_not_called()
        operator.commit_step.assert_called_once_with(sim)


class TestMechanicalSubSolverGTN:
    def test_gtn_post_processing(self):
        """Quasi-static and implicit GTN steps deactivate elements past ``ff`` afterwards; the
        explicit GTN step runs the explicit strategy's own element-failure pass instead."""
        config = _make_gtn_config()
        config.physics.mechanics.analysis_type = "quasi_static"
        sim = _make_mock_sim()
        op = _make_mock_operator()
        solvers = _make_mock_solver_set()

        # Set void fraction above failure threshold for some elements
        vf = np.zeros(10)
        vf[3] = 0.5  # above ff=0.3
        vf[7] = 0.4  # above ff=0.3
        sim.VoidFraction.from_numpy(vf)

        sub = MechanicalSubSolver(op, solvers, config, sim)
        sub.initialize()
        sub.step(0.0, 1e-5)

        # Check element active flags
        active = sim.ElementActive.to_numpy()
        assert active[3] == 0.0  # failed
        assert active[7] == 0.0  # failed
        assert active[0] == 1.0  # active


# ---------------------------------------------------------------------------
# Test: ThermalSubSolver
# ---------------------------------------------------------------------------
class TestThermalSubSolverImplicit:
    def test_implicit_thermal_step(self):
        config = _make_thermal_config("implicit")
        sim = _make_mock_sim()
        op = _make_mock_operator()
        solvers = _make_mock_solver_set(with_thermal=True)

        sub = ThermalSubSolver(op, solvers, config, sim)
        result = sub.step(0.0, 0.01)

        assert isinstance(result, SubSolveResult)
        assert result.converged is True


class TestThermalSubSolverExplicit:
    def test_explicit_thermal_without_integrator_kernels_raises_at_setup(self):
        """No capacity / stable-step kernels: setup raises instead of unit capacity and dt=1e-6."""
        config = _make_thermal_config("explicit")
        sub = ThermalSubSolver(
            _make_mock_operator(),
            _make_mock_solver_set(with_thermal=True),
            config,
            _make_mock_sim(),
        )
        with pytest.raises(TypeError, match="explicit"):
            sub.initialize()

    def test_explicit_step_before_initialize_raises(self):
        config = _make_thermal_config("explicit")
        sub = ThermalSubSolver(
            _make_mock_operator(),
            _make_mock_solver_set(with_thermal=True),
            config,
            _make_mock_sim(),
        )
        with pytest.raises(RuntimeError, match="before initialize"):
            sub.step(0.0, 1e-3)

    def test_swap_state(self):
        config = _make_thermal_config("implicit")
        sim = _make_mock_sim()
        sub = ThermalSubSolver(
            _make_mock_operator(),
            _make_mock_solver_set(with_thermal=True),
            config,
            sim,
        )

        sim.Temperature.from_numpy(np.full(10, 500.0))
        sub.swap_state()

        np.testing.assert_array_equal(
            sim.Temperature0.to_numpy(),
            np.full(10, 500.0),
        )


# ---------------------------------------------------------------------------
# Test: PFFSubSolver
# ---------------------------------------------------------------------------
class TestPFFSubSolverHistory:
    def test_history_step(self):
        config = _make_pff_config("history")
        sim = _make_mock_sim()
        op = _make_mock_operator()
        solvers = _make_mock_solver_set(with_damage=True)

        sub = PFFSubSolver(op, solvers, config, sim)
        result = sub.step(0.0, 1e-5)

        assert isinstance(result, SubSolveResult)
        assert result.converged is True

    def test_history_step_with_box_solver_takes_the_constrained_path(self, monkeypatch):
        """A box damage solver (``set_rhs``) under ``history`` goes through ``solve_phase_field``."""
        import tifem.Sim_managers.strategies.sub_solvers.phase_field as pf_mod

        calls = []

        def fake_solve(sim, damage_solver, op, **kwargs):
            calls.append((damage_solver, kwargs["fields"]))
            return 0.25, 3.0

        monkeypatch.setattr(pf_mod, "solve_phase_field", fake_solve)
        box = SimpleNamespace(set_operator=None, set_rhs=None, solve=None)
        solvers = SimpleNamespace(damage=box, linear=None, layouts={})
        sub = PFFSubSolver(
            _make_mock_operator(), solvers, _make_pff_config("history"), _make_mock_sim()
        )
        result = sub.step(0.0, 1e-5)

        assert calls and calls[0][0] is box
        assert (result.field_change, result.residual_norm) == (0.25, 3.0)


class TestPFFSubSolverDamageSolver:
    def test_damage_solver_step(self):
        config = _make_pff_config("damage_solver")
        sim = _make_mock_sim()
        op = _make_mock_operator()
        solvers = _make_mock_solver_set(with_damage=True)

        sub = PFFSubSolver(op, solvers, config, sim)
        result = sub.step(0.0, 1e-5)

        assert isinstance(result, SubSolveResult)

    def test_damage_solver_missing_raises(self):
        config = _make_pff_config("damage_solver")
        sim = _make_mock_sim()
        op = _make_mock_operator()
        solvers = _make_mock_solver_set(with_damage=False)

        sub = PFFSubSolver(op, solvers, config, sim)
        with pytest.raises(RuntimeError, match="damage solver"):
            sub.step(0.0, 1e-5)

    def test_damage_solver_restores_rhs_after_in_place_failure(self):
        config = _make_pff_config("damage_solver")
        sim = _make_mock_sim()
        del sim.dPhi
        rhs_before = np.array([2.0, -4.0, 1.5, 0.0, -3.0, 5.0, 7.0, -2.5, 1.0, 9.0])

        class _ExplodingDamageSolver:
            def __init__(self) -> None:
                self.rhs = None

            def set_operator(self, fn):
                self.operator = fn

            def set_rhs(self, rhs):
                self.rhs = rhs

            def solve(self, d, d_old, verbose=0):
                mutated = np.full_like(self.rhs.to_numpy(), 123.0)
                self.rhs.from_numpy(mutated)
                raise RuntimeError("boom")

        op = _make_mock_operator()
        op.assemble_residual = lambda x, state=None, out_r=None: out_r.from_numpy(rhs_before)
        solvers = SimpleNamespace(damage=_ExplodingDamageSolver())

        sub = PFFSubSolver(op, solvers, config, sim)
        with pytest.raises(RuntimeError, match="boom"):
            sub._damage_solver_step(0.0, 1e-5)

        assert solvers.damage.rhs is sim.Force_phi
        np.testing.assert_allclose(sim.Force_phi.to_numpy(), rhs_before)


class TestPFFIrreversibility:
    def test_enforce_irreversibility(self):
        config = _make_pff_config("history")
        sim = _make_mock_sim()
        op = _make_mock_operator()
        solvers = _make_mock_solver_set(with_damage=True)

        # Set initial phi values
        phi_old = np.array([0.0, 0.2, 0.5, 0.8, 1.0, 0.3, 0.0, 0.1, 0.4, 0.6])
        sim.Phi0.from_numpy(phi_old)
        sim.Phi.from_numpy(phi_old)

        sub = PFFSubSolver(op, solvers, config, sim)
        sub.step(0.0, 1e-5)

        # After step, phi should be >= phi_old everywhere
        phi_new = sim.Phi.to_numpy()
        assert np.all(phi_new >= phi_old - 1e-15)

    def test_swap_state(self):
        config = _make_pff_config("history")
        sim = _make_mock_sim()
        sub = PFFSubSolver(
            _make_mock_operator(),
            _make_mock_solver_set(with_damage=True),
            config,
            sim,
        )

        sim.Phi.from_numpy(np.full(10, 0.5))
        sub.swap_state()

        np.testing.assert_array_equal(
            sim.Phi0.to_numpy(),
            np.full(10, 0.5),
        )


# ---------------------------------------------------------------------------
# Test: ImplicitDynamicStrategy (GAP-02, TASK-04)
# ---------------------------------------------------------------------------
class TestImplicitDynamicStrategy:
    def test_strategy_creation(self):
        """Orchestrator creates ImplicitDynamicStrategy for implicit_dynamic."""
        from tifem.Sim_managers.strategies import (
            ImplicitDynamicStrategy,
            SolveStrategyOrchestrator,
        )

        config = _make_implicit_dynamic_config()
        components = SimpleNamespace(
            fe_operators={
                "mechanical": SimpleNamespace(
                    sim=_make_mock_sim(),
                    integrator=None,
                )
            },
            solver_set=_make_mock_solver_set(),
            materials={},
            time_bcs=[],
        )
        strategy = SolveStrategyOrchestrator.create(config, components)
        assert isinstance(strategy, ImplicitDynamicStrategy)

    def test_strategy_does_not_swap_unconverged_substep(self):
        """Implicit dynamic commits old state only after a converged substep."""
        from tifem.Sim_managers.strategies.implicit_dynamic import (
            ImplicitDynamicStrategy,
        )

        class FakeMechanicalSub:
            def __init__(self):
                self.swapped = False

            def step(self, _t, _dt):
                return SubSolveResult(
                    converged=False,
                    iterations=3,
                    residual_norm=1.0,
                    field_change=0.0,
                )

            def swap_state(self):
                self.swapped = True

        fake_sub = FakeMechanicalSub()
        strategy = ImplicitDynamicStrategy(
            _make_implicit_dynamic_config(),
            SimpleNamespace(time_bcs=[]),
        )
        strategy.dt = 0.001
        strategy._mech_sub = fake_sub

        result = strategy._step()

        assert result.converged is False
        assert fake_sub.swapped is False


# ---------------------------------------------------------------------------
# Fixtures: real Taichi-field sim with both SPALL and SHEAR triplets.
# Mirrors the ``_make_mock_sim`` helper in test_sub_solvers.py but
# extends it with the shear field group.  Session-scoped
# Taichi init lives in ``apps/tifem/tests/conftest.py``.
# ---------------------------------------------------------------------------
def _make_field_pff(shape, fill=0.0):
    import taichi as ti

    if len(shape) == 2:
        nnodes, dim = shape
        f = ti.Vector.field(dim, dtype=ti.f64, shape=(nnodes,))
    elif len(shape) == 1:
        (nnodes,) = shape
        f = ti.field(dtype=ti.f64, shape=(nnodes,))
    else:
        raise ValueError(f"_make_field_pff: unsupported shape {shape!r}")
    if fill != 0.0:
        f.fill(fill)
    return f


def _make_coupled_sim(nnodes: int = 10) -> SimpleNamespace:
    """Build a sim with both SPALL and SHEAR phase-field triplets."""
    return SimpleNamespace(
        # SPALL triplet (canonical names)
        Phi=_make_field_pff((nnodes,)),
        Phi0=_make_field_pff((nnodes,)),
        dPhi=_make_field_pff((nnodes,)),
        Force_phi=_make_field_pff((nnodes,)),
        History=_make_field_pff((nnodes,)),
        # SHEAR triplet (parallel field group)
        Phi_shear=_make_field_pff((nnodes,)),
        Phi0_shear=_make_field_pff((nnodes,)),
        dPhi_shear=_make_field_pff((nnodes,)),
        Force_phi_shear=_make_field_pff((nnodes,)),
        History_shear=_make_field_pff((nnodes,)),
    )


def _make_mock_operator_pff():
    def _assemble_residual(x, state=None, out_r=None):
        shape = x.to_numpy().shape if hasattr(x, "to_numpy") else np.asarray(x).shape
        result = np.zeros(shape)
        if out_r is not None:
            out_r.from_numpy(result)
        return result

    def _apply_A(v, state=None, out_y=None):
        result = v.to_numpy().copy() if hasattr(v, "to_numpy") else np.asarray(v).copy()
        if out_y is not None:
            out_y.from_numpy(result)
        return result

    return SimpleNamespace(
        assemble_residual=_assemble_residual,
        apply_A=_apply_A,
        update_operator=lambda state=None, policy=None: None,
        update_history=lambda: None,
    )


def _make_mock_solver_pff():
    state: dict[str, Any] = {"operator": None, "rhs": None, "calls": []}

    def set_operator(fn):
        state["operator"] = fn

    def set_rhs(rhs):
        state["rhs"] = rhs

    def solve(*args, **kwargs):
        state["calls"].append({"args": args, "kwargs": kwargs})
        return {"converged": True, "iterations": 0, "residual_norm": 0.0}

    def norm2(x):
        arr = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
        return float(np.linalg.norm(arr))

    return SimpleNamespace(
        set_operator=set_operator,
        set_rhs=set_rhs,
        solve=solve,
        norm2=norm2,
        _state=state,
    )


def _make_solver_set(with_damage: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        linear=_make_mock_solver_pff(),
        nonlinear=None,
        damage=_make_mock_solver_pff() if with_damage else None,
        thermal=None,
        preconditioner=None,
        layouts={},
    )


def _make_pff_config_pff(solver_approach: str = "history") -> SimConfig:
    """Mirror of ``test_sub_solvers._make_pff_config``."""
    config_dict: dict[str, Any] = {
        "name": "pff_sub_solver",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"enabled": True, "analysis_type": "explicit_dynamic"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "solver_approach": solver_approach,
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
            }
        ],
        "boundary_conditions": {},
        "solver": {
            "time": {"total": 1.0, "dt": "auto"},
            "mechanical": {"type": "explicit_central_diff"},
        },
    }
    if solver_approach == "damage_solver":
        config_dict["solver"]["damage"] = {"type": "staggered_iteration"}
    return SimConfig.model_validate(config_dict)


# ---------------------------------------------------------------------------
# Test class: unit tests for fields= parameter
# ---------------------------------------------------------------------------
class TestPFFSubSolverFields:
    """Unit tests for PFFSubSolver fields= parameter and _uses_history flag."""

    def test_default_construction_binds_spall_triplet(self):
        """Default-constructed PFFSubSolver drives SPALL triplet."""
        config = _make_pff_config_pff("history")
        sim = _make_coupled_sim()
        sub = PFFSubSolver(_make_mock_operator_pff(), _make_solver_set(), config, sim)

        assert sub.fields == SPALL
        assert sub.fields.phi == "Phi"
        assert sub.fields.phi0 == "Phi0"
        assert sub.fields.dphi == "dPhi"
        assert sub.fields.force == "Force_phi"
        assert sub.fields.history == "History"
        # Default damage config (solver_approach="history") implies
        # uses_history == True (matches the operator_factory gate).
        assert sub.uses_history is True

    def test_fields_shear_routes_step_to_shear_field_attrs(self):
        """PFFSubSolver(fields=SHEAR) drives only shear fields."""
        config = _make_pff_config_pff("history")

        # MagicMock sim — every getattr returns a fresh sub-mock with a
        # numpy-backed to_numpy() so the step body's Taichi-field path
        # exercises end-to-end without crashing.
        sim = MagicMock(
            spec=[
                "Phi_shear",
                "Phi0_shear",
                "dPhi_shear",
                "Force_phi_shear",
                "History_shear",
            ]
        )
        for name in (
            "Phi_shear",
            "Phi0_shear",
            "dPhi_shear",
            "Force_phi_shear",
            "History_shear",
        ):
            mock_field = MagicMock()
            mock_field.to_numpy.return_value = np.zeros(10)
            mock_field.from_numpy = MagicMock()
            mock_field.fill = MagicMock()
            setattr(sim, name, mock_field)

        sub = PFFSubSolver(
            _make_mock_operator_pff(),
            _make_solver_set(),
            config,
            sim,
            fields=SHEAR,
        )
        sub.step(0.0, 1e-5)

        # `spec=[...]` constrains MagicMock so any access to a SPALL name
        # would raise AttributeError. The step succeeding means the body
        # never reached for ``sim.Phi``/``sim.Phi0``/``sim.History``.
        for spall_name in ("Phi", "Phi0", "dPhi", "Force_phi", "History"):
            with pytest.raises(AttributeError):
                getattr(sim, spall_name)
        # And the SHEAR fields were touched (sanity check on routing).
        sim.Phi_shear.to_numpy.assert_called()

    def test_uses_history_false_skips_history_update_branch(self):
        """_uses_history=False skips history update branch."""
        config = _make_pff_config_pff("damage_solver")
        sim = _make_coupled_sim()

        sub = PFFSubSolver(
            _make_mock_operator_pff(),
            _make_solver_set(with_damage=True),
            config,
            sim,
            uses_history=False,
        )

        assert sub.uses_history is False

        # Replace the operator's update_history with a tripwire that
        # would scribble into sim.History if invoked.
        tripwire_invoked = {"hit": False}

        def _tripwire():
            tripwire_invoked["hit"] = True
            sim.History.from_numpy(np.full(10, 99.0))

        sub._operator.update_history = _tripwire

        # Pre-populate History with a sentinel; after step() it must
        # remain untouched.
        sim.History.from_numpy(np.full(10, 7.0))

        sub.step(0.0, 1e-5)

        assert tripwire_invoked["hit"] is False
        np.testing.assert_array_equal(sim.History.to_numpy(), np.full(10, 7.0))


# ---------------------------------------------------------------------------
# Test class: integration tests for coupled stagger loops
# ---------------------------------------------------------------------------
class TestPFFSubSolverCoupledStagger:
    """Integration tests for coupled-mode staggered phase-field solves."""

    @pytest.mark.parametrize(
        "solver_approach,fields_tag",
        [
            ("history", "spall"),
            ("history", "shear"),
            ("damage_solver", "spall"),
            ("damage_solver", "shear"),
        ],
        ids=[
            "spall-history",
            "shear-history",
            "spall-damage_solver",
            "shear-damage_solver",
        ],
    )
    def test_end_to_end_step_under_history_solver_with_both_triplets(
        self, solver_approach: str, fields_tag: str
    ):
        """End-to-end coupled stagger loops (4 parametrized cases)."""
        fields: FieldTriplet = SPALL if fields_tag == "spall" else SHEAR
        other: FieldTriplet = SHEAR if fields_tag == "spall" else SPALL

        config = _make_pff_config_pff(solver_approach)
        sim = _make_coupled_sim()
        op = _make_mock_operator_pff()
        solvers = _make_solver_set(with_damage=True)

        # Seed the "other" triplet's fields with sentinel values; assert
        # they remain untouched after step() on the bound triplet.
        sentinel = 0.42
        getattr(sim, other.phi).from_numpy(np.full(10, sentinel))
        getattr(sim, other.phi0).from_numpy(np.full(10, sentinel))
        getattr(sim, other.dphi).from_numpy(np.full(10, sentinel))
        getattr(sim, other.force).from_numpy(np.full(10, sentinel))
        getattr(sim, other.history).from_numpy(np.full(10, sentinel))

        sub = PFFSubSolver(op, solvers, config, sim, fields=fields)
        result = sub.step(0.0, 1e-5)

        # The bound sub-solver returns a SubSolveResult.
        assert result is not None
        # The OTHER triplet's fields are byte-identical to their seed.
        for slot in ("phi", "phi0", "dphi", "force", "history"):
            other_name = getattr(other, slot)
            np.testing.assert_array_equal(
                getattr(sim, other_name).to_numpy(),
                np.full(10, sentinel),
                err_msg=(
                    f"sub-solver with fields={fields_tag} touched the "
                    f"other-triplet field '{other_name}'"
                ),
            )


_N = 4


@pytest.fixture
def fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


class _SpyingLinearSolver:
    """Wraps a real linear solver, records call shape for assertions.

    The spy only exposes the canonical contract methods
    (``set_operator``, ``solve``) — if the sub-solver ever attempts
    the legacy ``matvec_fn=`` kwarg path, the call will raise
    ``TypeError`` and surface the contract violation immediately.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.set_operator_calls: int = 0
        self.solve_calls: list[dict[str, Any]] = []

    def set_operator(self, fn):
        self.set_operator_calls += 1
        return self._inner.set_operator(fn)

    def solve(self, b, x, rtol=1e-8, atol=1e-12, maxiter=500):
        self.solve_calls.append(
            {
                "b_snapshot": b.to_numpy().copy(),
                "x_before": x.to_numpy().copy(),
                "rtol": rtol,
                "atol": atol,
                "maxiter": maxiter,
            }
        )
        return self._inner.solve(b, x, rtol, atol, maxiter)


def _make_cg_solver() -> CGPCGSolver:
    layout = LayoutSpec(ndim=1, dims=(_N,), kind="scalar")
    return CGPCGSolver(layout, dtype=ti.f64)


def _make_thermal_fixture(r_np: np.ndarray):
    """Build Taichi fields + a real-CG-backed spy solver for the thermal path."""
    cg = _make_cg_solver()

    residual = cg.build_field("Residual_T")
    dT = cg.build_field("dTemperature")
    T = cg.build_field("Temperature")
    k_diag = cg.build_field("k_diag")
    cg.place_fields(residual, dT, T, k_diag)
    cg.finalize()

    residual.from_numpy(r_np)
    dT.from_numpy(np.zeros(_N, dtype=np.float64))
    T.from_numpy(np.full(_N, 300.0, dtype=np.float64))
    k_diag.from_numpy(np.arange(1, _N + 1, dtype=np.float64))

    @ti.kernel
    def _apply_A(y: ti.template(), x: ti.template()):
        for i in range(_N):
            y[i] = k_diag[i] * x[i]

    thermal_op = MagicMock()
    thermal_op.apply_bcs.return_value = None
    # assemble_residual writes the residual into out (here: Residual_T).
    # Return None so the sub-solver reads from the Taichi field directly.
    thermal_op.assemble_residual.side_effect = lambda x, state, out_r=None: None
    thermal_op.apply_A.side_effect = lambda v, state, y: _apply_A(y, v)

    sim = SimpleNamespace(
        Temperature=T,
        Temperature0=T,  # unused in this path; placeholder
        Residual_T=residual,
        dTemperature=dT,
    )

    return _SpyingLinearSolver(cg), sim, thermal_op


def _thermal_config() -> SimConfig:
    return SimConfig(
        name="thermal_contract",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=False, analysis_type="quasi_static"),
            thermal=ThermalConfig(enabled=True),
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.01),
            mechanical=MechanicalSolverConfig(type="newton_krylov"),
            thermal=ThermalSolverConfig(type="implicit", rtol=1e-9, maxiter=200),
        ),
    )


class TestThermalSubSolverPositionalContract:
    """ThermalSubSolver drives its solver positionally with Taichi fields."""

    # ------------------------------------------------------------------
    # Thermal sub-solver — positional linear contract
    # ------------------------------------------------------------------
    def test_thermal_sub_solver_positional_contract(self, fresh_taichi) -> None:
        """``ThermalSubSolver`` drives a real CG solver positionally."""
        r_np = np.array([2.0, -4.0, 6.0, -8.0], dtype=np.float64)
        spy_solver, sim, thermal_op = _make_thermal_fixture(r_np)

        sub = ThermalSubSolver(
            thermal_op,
            SimpleNamespace(thermal=spy_solver),
            _thermal_config(),
            sim,
        )
        sub._implicit_step(0.0, 0.01)

        # Canonical contract: one set_operator, one solve.
        assert spy_solver.set_operator_calls == 1
        assert len(spy_solver.solve_calls) == 1

        # RHS passed positionally was -r (Newton negation).
        call = spy_solver.solve_calls[0]
        np.testing.assert_allclose(call["b_snapshot"], -r_np, atol=1e-12)

        # Residual_T is restored to +r after the solve.
        np.testing.assert_allclose(sim.Residual_T.to_numpy(), r_np, atol=1e-12)

        # K*dT = -r on the diagonal K we wired in the fixture.
        k_diag = np.arange(1, _N + 1, dtype=np.float64)
        expected_dT = -r_np / k_diag
        np.testing.assert_allclose(sim.dTemperature.to_numpy(), expected_dT, rtol=1e-6)
