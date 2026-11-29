"""``SinglePhysicsStrategy`` drives one sub-solver (mechanics in any analysis type, thermal, PFF or GTN).

It steps and reports time, keeps state on an unconverged sub-solve, sets the CFL dt for explicit
runs, collects output fields and raises when no physics is active.
"""

from types import SimpleNamespace

import numpy as np
import pytest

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
    SimConfig,
    SolverConfig,
    ThermalConfig,
    ThermalSolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.strategies.base import StepResult
from tifem.Sim_managers.strategies.single_physics import (
    SinglePhysicsStrategy,
    _collect_output_fields,
    _get_sim,
)


# ---------------------------------------------------------------------------
# Mock helpers (reusable patterns from test_unified_sub_solvers)
# ---------------------------------------------------------------------------
def _make_field(shape, fill=0.0):
    """Allocate a real Taichi field matching the requested shape.

    The session-scoped ``taichi_initialized`` fixture in ``tests/conftest.py``
    calls ``ti.init(arch=ti.cpu)`` once per run, so these allocations succeed
    without a GPU.  Returning real Taichi fields lets Tier-C tests exercise
    the canonical sub-solver Newton path (no numpy-adapter side branch).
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
        Phi=_make_field((nnodes,)),
        Phi0=_make_field((nnodes,)),
        History=_make_field((nnodes,)),
        VoidFraction=_make_field((nnodes,)),
        ElementActive=_make_field((nnodes,), fill=1.0),
    )


def _make_mock_operator(sim=None):
    """Create a mock FE operator that matches the canonical Taichi contract.

    The sub-solver invokes ``assemble_residual(u_field, sim, out_field)`` and
    ``apply_A(v_field, sim, out_field)`` on the operator.  The mocks here
    produce zero residual / identity tangent, matching the behaviour of the
    ``test_unified_sub_solvers.py`` mocks so both files drive the same
    Taichi-field Newton fallback path.
    """

    def _assemble_residual(
        u_field=None,
        sim=None,
        out_field=None,
        *,
        x=None,
        state=None,
        out_r=None,
    ):
        _ = (u_field, sim, x, state)
        target = out_field if out_field is not None else out_r
        if target is not None and hasattr(target, "fill"):
            target.fill(0)
        return None

    def _apply_A(v_field, sim=None, out_field=None):
        if out_field is not None and hasattr(v_field, "to_numpy"):
            out_field.from_numpy(v_field.to_numpy())
        return None

    op = SimpleNamespace(
        assemble_residual=_assemble_residual,
        apply_A=_apply_A,
        apply_bcs=lambda t, dt: None,
        apply_velocity_bcs=lambda t: None,
        update_stress_and_forces=lambda t, dt: None,
        update_operator=lambda state=None, policy=None: None,
        compute_lumped_mass=lambda: np.ones(30),
        compute_dt_cfl=lambda: 1e-5,
        update_history=lambda: None,
    )
    if sim is not None:
        op.sim = sim
    return op


def _make_mock_solver():
    """Create a mock linear solver matching the canonical Taichi contract.

    The new QS Newton fallback calls ``set_operator(matvec)`` + positional
    ``solve(b, x, rtol, atol, maxiter)``.  The mock captures the matvec and
    leaves the output field at its incoming value (identity increment) so
    fixture-only tests that only check wiring still pass.
    """
    state = {"operator": None, "calls": []}

    def set_operator(fn):
        state["operator"] = fn

    def set_rhs(rhs):
        state["rhs"] = rhs

    def solve(*args, **kwargs):
        state["calls"].append({"args": args, "kwargs": kwargs})
        return {"converged": True, "iterations": 0, "residual_norm": 0.0}

    def norm2(x):
        """Euclidean norm matching ``LinearSolverBase.norm2``."""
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


def _make_components(sim, physics_keys=None, with_thermal=False, with_damage=False):
    """Create a mock ComponentSet.

    Parameters
    ----------
    sim : SimpleNamespace
        Mock sim object.
    physics_keys : list[str] | None
        Keys for fe_operators dict (e.g. ["mechanical", "phase_field"]).
    """
    if physics_keys is None:
        physics_keys = ["mechanical"]

    ops = {}
    for key in physics_keys:
        ops[key] = _make_mock_operator(sim=sim)

    return SimpleNamespace(
        fe_operators=ops,
        solvers=_make_mock_solver_set(with_thermal=with_thermal, with_damage=with_damage),
        fields=sim,
        element=None,
        mesh=None,
        materials={},
        bc_context=None,
        time_bcs=[],
    )


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------
def _make_mech_config(analysis_type="quasi_static"):
    return SimConfig(
        name="test_single_mech",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=True, analysis_type=analysis_type),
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


def _make_thermal_only_config(solver_type="implicit"):
    return SimConfig(
        name="test_single_thermal",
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


def _make_pff_only_config():
    """PFF-only benchmark: mechanics disabled, damage enabled."""
    return SimConfig(
        name="test_single_pff",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=False),
            damage=DamageConfig(enabled=True, model="phase_field", solver_approach="history"),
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
        ),
    )


def _make_gtn_config():
    return SimConfig(
        name="test_single_gtn",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=True, analysis_type="explicit_dynamic"),
            damage=DamageConfig(enabled=True, model="gtn"),
            coupling_mode="single_physics",
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="JohnsonCook",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
                Physical=PhysicalParams(cp=460.0),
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
# Test: _get_sim helper
# ---------------------------------------------------------------------------
class TestGetSim:
    def test_from_operator(self):
        sim = _make_mock_sim()
        comp = _make_components(sim, ["mechanical"])
        assert _get_sim(comp) is sim

    def test_fallback_to_fields(self):
        sim = _make_mock_sim()
        # Operators without .sim attribute
        comp = SimpleNamespace(
            fe_operators={"mechanical": SimpleNamespace()},
            fields=sim,
        )
        assert _get_sim(comp) is sim

    def test_raises_when_no_sim(self):
        comp = SimpleNamespace(
            fe_operators={"mechanical": SimpleNamespace()},
            fields=None,
        )
        with pytest.raises(RuntimeError, match="Cannot find simulation state"):
            _get_sim(comp)


# ---------------------------------------------------------------------------
# Test: _collect_output_fields helper
# ---------------------------------------------------------------------------
class TestCollectOutputFields:
    def test_collects_available_fields(self):
        sim = _make_mock_sim()
        fields = _collect_output_fields(sim)
        assert "Displacement" in fields
        assert "Temperature" in fields
        assert "Phi" in fields

    def test_none_sim_returns_empty(self):
        assert _collect_output_fields(None) == {}


# ---------------------------------------------------------------------------
# Test: SinglePhysicsStrategy — mechanics
# ---------------------------------------------------------------------------
class TestSinglePhysicsMechanics:
    def test_qs_step_returns_step_result(self):
        config = _make_mech_config("quasi_static")
        sim = _make_mock_sim()
        comp = _make_components(sim, ["mechanical"])

        strategy = SinglePhysicsStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert isinstance(result, StepResult)
        assert result.converged is True
        assert result.time == pytest.approx(0.01)

    def test_step_does_not_swap_unconverged_subsolver_result(self):
        config = _make_mech_config("quasi_static")
        sim = _make_mock_sim()
        comp = _make_components(sim, ["mechanical"])

        class FakeSubSolver:
            def __init__(self):
                self.swapped = False

            def step(self, _t, _dt):
                return SimpleNamespace(
                    converged=False,
                    iterations=2,
                    residual_norm=1.0,
                )

            def swap_state(self):
                self.swapped = True

        strategy = SinglePhysicsStrategy(config, comp)
        strategy.initialize()
        fake = FakeSubSolver()
        strategy._sub_solver = fake

        result = strategy._step()

        assert result.converged is False
        assert fake.swapped is False

    def test_explicit_dynamic_sets_cfl_dt(self, monkeypatch):
        """The sub-solver gets the run's components and its stable step becomes dt.

        The explicit stepper itself needs a real run (``test_initial_velocity_routes.py``
        drives this strategy end to end); here it is replaced by its returned step.
        """
        from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

        monkeypatch.setattr(MechanicalSubSolver, "_initialize_explicit", lambda self: 1.0e-5)
        config = _make_mech_config("explicit_dynamic")
        sim = _make_mock_sim()
        comp = _make_components(sim, ["mechanical"])

        strategy = SinglePhysicsStrategy(config, comp)
        strategy.initialize()

        assert strategy._sub_solver._components is comp
        assert strategy.dt == 1.0e-5

    @pytest.mark.parametrize("mechanics", [{"analysis_type": "quasi_static"}, {"enabled": False}])
    def test_initial_velocity_without_inertia_is_refused(self, mechanics):
        """Mirrors ``SimConfig._validate_initial_velocity_dynamic`` for a config changed after
        validation."""
        from tifem.Sim_managers.config.schema import InitialVelocityConfig

        config = _make_mech_config("quasi_static")
        for key, value in mechanics.items():
            setattr(config.physics.mechanics, key, value)
        config.boundary_conditions.initial_velocity = [InitialVelocityConfig(value=1.0)]
        strategy = SinglePhysicsStrategy(config, _make_components(_make_mock_sim()))
        with pytest.raises(ValueError, match=r"initial_velocity .* requires physics\.mechanics"):
            strategy.initialize()

    def test_implicit_dynamic(self):
        config = _make_mech_config("implicit_dynamic")
        sim = _make_mock_sim()
        comp = _make_components(sim, ["mechanical"])

        strategy = SinglePhysicsStrategy(config, comp)
        strategy.initialize()

        assert strategy._sub_solver.analysis_type == "implicit_dynamic"
        result = strategy._step()
        assert result.converged is True


# ---------------------------------------------------------------------------
# Test: SinglePhysicsStrategy — thermal only
# ---------------------------------------------------------------------------
class TestSinglePhysicsThermal:
    def test_thermal_implicit(self):
        config = _make_thermal_only_config("implicit")
        sim = _make_mock_sim()
        comp = _make_components(sim, ["thermal"], with_thermal=True)

        strategy = SinglePhysicsStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert result.converged is True
        assert result.time == pytest.approx(0.01)

    def test_thermal_explicit_sets_cfl_dt(self):
        config = _make_thermal_only_config("explicit")
        sim = _make_mock_sim()
        comp = _make_components(sim, ["thermal"], with_thermal=True)
        # The explicit route drives the thermal integrator's device kernels.
        comp.fe_operators["thermal"].integrator = SimpleNamespace(
            assemble_capacity_matrix=lambda: None,
            min_lumped_capacity=lambda: 1.0,
            compute_lumped_capacity_inverse=lambda: None,
            assemble_conductivity_matrix=lambda: None,
            compute_dt_cfl_thermal=lambda: 1.0e-4,
            explicit_update=lambda dt, r: 0.0,
        )

        strategy = SinglePhysicsStrategy(config, comp)
        strategy.initialize()

        assert strategy.dt == pytest.approx(config.solver.time.cfl_factor * 1.0e-4)


# ---------------------------------------------------------------------------
# Test: SinglePhysicsStrategy — PFF only
# ---------------------------------------------------------------------------
class TestSinglePhysicsPFF:
    def test_pff_only(self):
        config = _make_pff_only_config()
        sim = _make_mock_sim()
        comp = _make_components(sim, ["phase_field"], with_damage=True)

        strategy = SinglePhysicsStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert result.converged is True


# ---------------------------------------------------------------------------
# Test: SinglePhysicsStrategy — GTN through mechanics
# ---------------------------------------------------------------------------
class TestSinglePhysicsGTN:
    def test_gtn_uses_mechanical_subsolver(self, monkeypatch):
        from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

        monkeypatch.setattr(MechanicalSubSolver, "_initialize_explicit", lambda self: 1.0e-5)
        config = _make_gtn_config()
        sim = _make_mock_sim()
        comp = _make_components(sim, ["mechanical"])

        strategy = SinglePhysicsStrategy(config, comp)
        strategy.initialize()

        # GTN is handled through MechanicalSubSolver, not a separate strategy
        from tifem.Sim_managers.strategies.sub_solvers.mechanical import (
            MechanicalSubSolver,
        )

        assert isinstance(strategy._sub_solver, MechanicalSubSolver)
        assert strategy._sub_solver.analysis_type == "explicit_dynamic"


# ---------------------------------------------------------------------------
# Test: SinglePhysicsStrategy — errors
# ---------------------------------------------------------------------------
class TestSinglePhysicsErrors:
    def test_no_active_physics_raises(self):
        config = SimConfig(
            name="test_empty",
            mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
            physics=PhysicsConfig(
                mechanics=MechanicsConfig(enabled=False),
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
            solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01)),
        )
        sim = _make_mock_sim()
        comp = _make_components(sim, [])

        strategy = SinglePhysicsStrategy(config, comp)
        with pytest.raises(ValueError, match="No active physics"):
            strategy.initialize()


# ---------------------------------------------------------------------------
# Test: Output fields
# ---------------------------------------------------------------------------
class TestSinglePhysicsOutput:
    def test_get_output_fields(self):
        config = _make_mech_config("quasi_static")
        sim = _make_mock_sim()
        comp = _make_components(sim, ["mechanical"])

        strategy = SinglePhysicsStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()
        assert isinstance(fields, dict)
        assert "Displacement" in fields
        assert isinstance(fields["Displacement"], np.ndarray)
