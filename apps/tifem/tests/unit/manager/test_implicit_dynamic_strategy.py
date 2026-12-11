"""ImplicitDynamicStrategy hands ``components.solvers`` to MechanicalSubSolver and initializes
it, whose implicit-dynamic setup takes lumped mass only from the operator contract and does
not rescan it inside the Newmark step."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import (
    BCConfig,
    ElasticParams,
    MaterialConfig,
    MechanicalSolverConfig,
    MechanicsConfig,
    MeshConfig,
    NewmarkConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver


def _make_field(shape, fill=0.0):
    """Create a mock field with to_numpy/from_numpy/fill methods."""
    data = np.full(shape, fill, dtype=np.float64)

    def to_numpy():
        return data.copy()

    def from_numpy(arr):
        data[:] = arr

    def fill_val(v):
        data[:] = v

    return SimpleNamespace(to_numpy=to_numpy, from_numpy=from_numpy, fill=fill_val, _data=data)


def _make_mock_sim(nnodes=10, dim=3):
    """Create a minimal mock sim with numpy-backed fields."""
    return SimpleNamespace(
        Displacement=_make_field((nnodes, dim)),
        Displacement0=_make_field((nnodes, dim)),
        Velocity=_make_field((nnodes, dim)),
        Velocity0=_make_field((nnodes, dim)),
        Acceleration=_make_field((nnodes, dim)),
        Force=_make_field((nnodes, dim)),
    )


def _make_mock_operator():
    """Create a mock FE operator."""
    return SimpleNamespace(
        sim=_make_mock_sim(),
        assemble_residual=lambda x: np.zeros_like(x),
        apply_bcs=lambda t, dt: None,
        apply_velocity_bcs=lambda t: None,
        update_stress_and_forces=lambda t, dt: None,
        _eval_residual=lambda u: np.zeros_like(u),
        _eval_matvec=lambda v: v.copy(),
    )


def _make_mock_solver_set():
    """Create a mock solver set."""
    return SimpleNamespace(
        linear=SimpleNamespace(solve=lambda matvec_fn, b: np.zeros_like(b)),
        nonlinear=SimpleNamespace(solve=lambda f: None),
    )


def _make_implicit_dynamic_config():
    """Create a minimal valid SimConfig for implicit_dynamic."""
    return SimConfig(
        name="test_implicit_dynamic",
        mesh=MeshConfig(file="dummy.msh", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                analysis_type="implicit_dynamic",
            ),
        ),
        solver=SolverConfig(
            time=TimeConfig(dt=1e-4, n_steps=10, total=1e-3),
            mechanical=MechanicalSolverConfig(),
            newmark=NewmarkConfig(beta=0.25, gamma=0.5),
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=1e5, nu=0.3, rho=7800.0),
            )
        ],
        boundary_conditions=BCConfig(),
    )


def _make_mock_components():
    return SimpleNamespace(
        fe_operators={"mechanical": _make_mock_operator()},
        solvers=_make_mock_solver_set(),
        time_bcs=[],
    )


def test_initialize_hands_components_solvers_to_the_mechanical_sub_solver():
    from tifem.Sim_managers.strategies.implicit_dynamic import ImplicitDynamicStrategy

    config = _make_implicit_dynamic_config()
    components = _make_mock_components()

    # initialize() imports MechanicalSubSolver locally, so patch it at its source module.
    with patch(
        "tifem.Sim_managers.strategies.sub_solvers.mechanical.MechanicalSubSolver"
    ) as MockMechSub:
        MockMechSub.return_value = MagicMock()
        ImplicitDynamicStrategy(config=config, components=components).initialize()

    MockMechSub.assert_called_once()
    call = MockMechSub.call_args
    assert (call.kwargs.get("solver_set") or call.args[1]) is components.solvers


def test_initialize_loads_the_lumped_mass_through_the_sub_solver():
    """initialize() runs the sub-solver's own initialize, which loads the Newmark mass mirror."""
    from tifem.Sim_managers.strategies.implicit_dynamic import ImplicitDynamicStrategy

    config = _make_implicit_dynamic_config()
    components = _make_mock_components()
    with patch(
        "tifem.Sim_managers.strategies.sub_solvers.mechanical.MechanicalSubSolver"
    ) as MockMechSub:
        sub = MagicMock()
        MockMechSub.return_value = sub
        ImplicitDynamicStrategy(config=config, components=components).initialize()

    sub.initialize.assert_called_once_with()


def test_missing_operator_mass_contract_fails_before_newmark_setup():
    sub_solver = object.__new__(MechanicalSubSolver)
    sub_solver._operator = SimpleNamespace()
    sub_solver._sim = SimpleNamespace(Displacement=_make_field((2, 3)))
    sub_solver._lumped_mass_ti = None

    with pytest.raises(RuntimeError, match="compute_lumped_mass"):
        sub_solver._initialize_implicit()


def test_newmark_step_does_not_revalidate_mass_on_the_hot_path():
    sub_solver = object.__new__(MechanicalSubSolver)
    sub_solver._sim = SimpleNamespace()
    sub_solver._solver_set = SimpleNamespace(linear=None, nonlinear=None)
    sub_solver._config = SimpleNamespace(
        solver=SimpleNamespace(newmark=SimpleNamespace(beta=0.25, gamma=0.5))
    )
    sub_solver._get_constraints = lambda _field: None
    sub_solver._lumped_mass = None
    sub_solver._u_pred_field = None
    sub_solver._v_pred_field = None
    sub_solver._du_total_field = None
    sub_solver._work_du = None
    sub_solver._lumped_mass_ti = None

    with pytest.raises(RuntimeError, match="Implicit-dynamic Taichi fallback requires"):
        sub_solver._implicit_dynamic_step(t=0.0, dt=1.0e-3)


@pytest.mark.parametrize(
    ("converged", "status", "committed", "failed"),
    [
        (True, "converged", True, False),
        (False, "stagnated", True, False),  # kept without a cut-back, so committed
        (False, "failed", False, True),
    ],
)
def test_a_kept_step_is_committed_and_a_failed_one_is_not(converged, status, committed, failed):
    from tifem.Sim_managers.strategies.implicit_dynamic import ImplicitDynamicStrategy
    from tifem.Sim_managers.strategies.sub_solvers._result import SubSolveResult

    strategy = ImplicitDynamicStrategy(
        config=_make_implicit_dynamic_config(), components=_make_mock_components()
    )
    strategy._mech_sub = MagicMock()
    strategy._mech_sub.step.return_value = SubSolveResult(
        converged=converged,
        iterations=3,
        residual_norm=1e-9,
        metadata={"status": status, "reason": "why", "tol": 1e-10},
    )
    strategy._step_count = 1
    result = strategy._step()

    assert strategy._mech_sub.swap_state.called is committed
    assert result.solver_failed is failed
    assert result.converged is converged
    assert result.metadata["newton"]["status"] == status
