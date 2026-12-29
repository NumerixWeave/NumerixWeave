"""Two HEX8 blocks bonded by a cohesive interface, built through the real mesh loader.

Route selection with one or several bulk cards beside the cohesive block, the analytic load
derivative of path following against differences of the projected residual, the refusal of a
driven node on a cohesive face, and (with the path-following API of tisolvers) the
config-to-manager run of ``solver.path: arc_length`` through a cohesive snap-back.
"""

import inspect

import numpy as np
import pytest
import taichi as ti
from _helpers.cohesive_two_blocks import (
    G_IC,
    K_N,
    LOWER,
    SIGMA_N,
    TOP,
    TOP_BLOCK,
    UPPER,
    E,
)
from _helpers.cohesive_two_blocks import build_two_block_manager as _manager
from _helpers.cohesive_two_blocks import cohesive_card as _cohesive
from _helpers.cohesive_two_blocks import two_block_raw as _raw
from _helpers.roller_decks import elastic, fixed, mechanical, ramp, roller, sim_of


def _messages(error):
    """Messages of an exception and of everything it was raised from."""
    out, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        out.append(str(error))
        error = error.__cause__ or error.__context__
    return " | ".join(out)


# ----------------------------------------------------------------------------- route


def test_one_bulk_card_beside_the_cohesive_block_builds(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    manager = _manager(_raw(tmp_path, materials=[elastic(0, [1, 2], E, nu=0.0), _cohesive()]))
    assert type(mechanical(manager)).__name__ == "MechanicalOperatorPartial"
    assert sim_of(manager).cohesive_element is not None


@pytest.mark.parametrize("second_modulus", [E, 0.5 * E], ids=["equal", "distinct"])
def test_two_active_bulk_cards_beside_the_cohesive_block_are_refused(
    fresh_taichi_cpu_runtime_per_test, tmp_path, second_modulus
):
    """Cards with equal parameters share one constitutive row; they are still two cards."""
    materials = [elastic(0, [1], E, nu=0.0), elastic(2, [2], second_modulus, nu=0.0), _cohesive()]
    with pytest.raises(Exception) as info:
        _manager(_raw(tmp_path, materials=materials))
    text = _messages(info.value)
    assert "runs with one bulk material card only" in text
    assert "id 0 (Elastic)" in text and "id 2 (Elastic)" in text


# ----------------------------------------------------------------------------- dR/dlambda

_D = (0.0, 0.0, -1.0e-3)
_RADIUS = 2.0


def _nose():
    return roller(
        "nose",
        "top",
        axis=(0.0, 1.0, 0.0),
        radius=_RADIUS,
        center=(0.5, 0.5, 1.0 + _RADIUS + 0.1),
        penalty=1.0e13,
        travel=_D,
    )


_CASES = {
    "roller": {"rollers": [_nose()], "dirichlet": [fixed("bottom")]},
    "ramp": {
        "rollers": None,
        "dirichlet": [fixed("bottom"), fixed("top", ("z",), ramp(0.0, 1e-4))],
    },
    "both": {
        "rollers": [_nose()],
        "dirichlet": [fixed("bottom"), fixed("top", ("x",), ramp(0.0, 1e-4))],
    },
}


@pytest.mark.parametrize("case", list(_CASES))
def test_load_derivative_matches_differences_of_the_projected_residual(
    fresh_taichi_cpu_runtime_per_test, tmp_path, case
):
    """``LambdaDrive.dR_dlam`` against a central difference in lambda at fixed free displacement
    and committed history, with the interface carrying a traction."""
    from tifem.bc_loads.lambda_drive import LambdaDrive
    from tifem.Sim_managers.factories.bc_factory import BCContextFactory
    from tifem.Sim_managers.strategies._path_following import find_rollers

    raw = _raw(tmp_path, materials=[elastic(0, [1, 2], E, nu=0.0), _cohesive()], **_CASES[case])
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    sim = sim_of(manager)
    op = mechanical(manager)
    constraints = strategy._get_constraints()
    rollers = find_rollers(op.bc_context)
    assert (rollers is not None) == (case != "ramp")
    pairs, v0, v1, _ = BCContextFactory.driven_displacement_pairs(
        manager.config, manager.components.mesh, int(sim.Nnodes)
    )
    assert (pairs.shape[0] > 0) == (case != "roller")
    drive = LambdaDrive(constraints, pairs, v0, v1, rollers, sim.Displacement)

    # A loaded interface: the upper block lifted by half the onset opening.
    u = np.zeros((int(sim.Nnodes), 3))
    u[TOP_BLOCK, 2] = 0.5 * SIGMA_N / K_N
    sim.Displacement.from_numpy(u)

    lam = ti.field(sim.Displacement.dtype, shape=())
    assemble_tangent, eval_residual, _ = strategy._newton_callbacks(constraints)

    def residual(value):
        lam[None] = value
        drive.apply(lam)
        constraints.apply_state(sim.Displacement, None)
        eval_residual()
        return np.asarray(sim.Force.to_numpy(), dtype=np.float64).copy()

    lam0 = 0.5
    r0 = residual(lam0)
    if rollers is not None:
        assert rollers.diagnostics()["n_active"].tolist() == [4]
    # The cohesive traction is on.
    assert np.abs(r0).max() > 0.0
    assemble_tangent()
    column = ti.Vector.field(3, sim.Force.dtype, shape=sim.Force.shape)
    drive.dR_dlam(column, op, sim)
    analytic = column.to_numpy()

    h = 1.0e-6 * _RADIUS / np.linalg.norm(_D) if rollers is not None else 1.0e-3
    fd = (residual(lam0 + h) - residual(lam0 - h)) / (2.0 * h)
    assert np.linalg.norm(analytic) > 0.0
    assert np.linalg.norm(fd - analytic) <= 1.0e-6 * np.linalg.norm(analytic)


def test_a_driven_node_on_a_cohesive_face_is_refused_by_name(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    from tifem.Sim_managers.factories.bc_factory import BCContextFactory
    from tifem.Sim_managers.strategies._path_following import (
        _refuse_driven_nodes_on_cohesive_faces,
    )

    dirichlet = [fixed("bottom"), fixed("iface_upper", ("z",), ramp(0.0, 1e-6))]
    manager = _manager(
        _raw(tmp_path, materials=[elastic(0, [1, 2], E), _cohesive()], dirichlet=dirichlet)
    )
    sim = sim_of(manager)
    _, _, _, regions = BCContextFactory.driven_displacement_pairs(
        manager.config, manager.components.mesh, int(sim.Nnodes)
    )
    with pytest.raises(ValueError, match="iface_upper"):
        _refuse_driven_nodes_on_cohesive_faces(sim, regions)
    # A driven face away from the interface passes.
    _refuse_driven_nodes_on_cohesive_faces(sim, {"top": TOP})


# ----------------------------------------------------------------------------- path following


def _path_api_available() -> bool:
    try:
        import tisolvers.nonlinear as nonlinear
    except ImportError:
        return False
    arc = getattr(nonlinear, "ArcLengthSolver", None)
    return (
        hasattr(nonlinear, "PathRecorder")
        and arc is not None
        and hasattr(arc, "set_linear_constraint")
        and "transaction" in inspect.signature(arc.step).parameters
    )


def _traction(delta):
    """Bilinear mode-I envelope under monotonic opening."""
    delta0 = SIGMA_N / K_N
    delta_f = 2.0 * G_IC / SIGMA_N
    if delta <= delta0:
        return K_N * delta
    return max(SIGMA_N * (delta_f - delta) / (delta_f - delta0), 0.0)


@pytest.mark.skipif(not _path_api_available(), reason="needs the path-following API of tisolvers")
def test_arc_length_follows_a_cohesive_snap_back(fresh_taichi_cpu_runtime_per_test, tmp_path):
    """Config to manager for ``solver.path: arc_length``: a named ramp and named control sets
    pass setup, and every accepted state lies on ``U = delta + T(delta) L / E``, ``F = T A``,
    through the branch where lambda decreases."""
    stroke = 4.0e-4
    raw = _raw(
        tmp_path,
        materials=[elastic(0, [1, 2], E, nu=0.0), _cohesive()],
        dirichlet=[fixed("bottom"), fixed("top", ("z",), ramp(0.0, stroke))],
        rtol=1.0e-10,
        atol=1.0e-14,
    )
    raw["solver"]["path"] = "arc_length"
    raw["solver"]["arc_length"] = {
        "dlam0": 0.05,
        "max_steps": 80,
        "lam_max": 1.0,
        "control": {
            "type": "indirect",
            "plus": "iface_upper",
            "minus": "iface_lower",
            "direction": [0.0, 0.0, 1.0],
            "lambda_weight": 5.0e-6,
        },
        "predictor": "secant",
        "step_control": "iterations",
        "max_cutbacks": 8,
        "ds_max_factor": 4.0,
        "krylov_rtol": 1.0e-10,
        "tol_constraint": 1.0e-10,
    }
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    sim = sim_of(manager)

    length, area = 2.0, 1.0
    delta_f = 2.0 * G_IC / SIGMA_N
    lams, deltas = [], []
    for step in range(raw["solver"]["arc_length"]["max_steps"]):
        if strategy._stop_requested:
            break
        result = strategy._advance_execution_step(step)
        assert result.converged
        u = np.asarray(sim.Displacement.to_numpy(), dtype=np.float64)
        delta = u[UPPER, 2].mean() - u[LOWER, 2].mean()
        U = u[TOP, 2].mean()
        lam = float(result.metadata["lam"])
        assert pytest.approx(lam * stroke, rel=1e-12, abs=1e-18) == U
        _, eval_residual, _ = strategy._newton_callbacks(None)
        eval_residual()
        F = float(np.asarray(sim.Force.to_numpy())[TOP, 2].sum())
        T = _traction(delta)
        assert abs(F - T * area) <= 1.0e-6 * SIGMA_N * area
        assert abs(U - (delta + T * length / E)) <= 1.0e-6 * delta_f
        lams.append(lam)
        deltas.append(delta)
        if delta >= 0.9 * delta_f:
            break

    assert max(deltas) > SIGMA_N / K_N  # past onset
    assert np.any(np.diff(lams) < 0.0)  # the snap-back branch was followed


# One small set (a corner node pair) and one large set (the whole interface) for the indirect
# measure, and plain load control: the three controls of the roller demos.
_CONTROLS = {
    "load_factor": {"type": "load_factor"},
    "point": {
        "type": "indirect",
        "plus": "corner_upper",
        "minus": "corner_lower",
        "direction": [0.0, 0.0, 1.0],
        "lambda_weight": 5.0e-6,
    },
    "interface_mean": {
        "type": "indirect",
        "plus": "iface_upper",
        "minus": "iface_lower",
        "direction": [0.0, 0.0, 1.0],
        "lambda_weight": 5.0e-6,
    },
}


def _path_deck(tmp_path, control, stroke):
    raw = _raw(
        tmp_path,
        materials=[elastic(0, [1, 2], E, nu=0.0), _cohesive()],
        dirichlet=[fixed("bottom"), fixed("top", ("z",), ramp(0.0, stroke))],
        rtol=1.0e-10,
        atol=1.0e-14,
    )
    raw["solver"]["path"] = "arc_length"
    raw["solver"]["arc_length"] = {
        "dlam0": 0.05,
        "max_steps": 3,
        "lam_max": 1.0,
        "control": dict(_CONTROLS[control]),
        "predictor": "secant",
        "step_control": "iterations",
        "max_cutbacks": 8,
        "ds_max_factor": 4.0,
        "krylov_rtol": 1.0e-10,
        "tol_constraint": 1.0e-10,
    }
    return raw


@pytest.mark.skipif(not _path_api_available(), reason="needs the path-following API of tisolvers")
@pytest.mark.parametrize("control", list(_CONTROLS))
def test_each_arc_length_control_builds_and_steps(
    fresh_taichi_cpu_runtime_per_test, tmp_path, control
):
    """Config to manager for each control: three accepted steps on the elastic branch, each
    on ``U = delta + T(delta) L / E`` and each with the arc length its constraint defines."""
    stroke = 4.0e-4
    raw = _path_deck(tmp_path, control, stroke)
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    sim = sim_of(manager)
    spec = _CONTROLS[control]

    lam_prev, measure_prev = 0.0, 0.0
    for step in range(3):
        result = strategy._advance_execution_step(step)
        assert result.converged
        u = np.asarray(sim.Displacement.to_numpy(), dtype=np.float64)
        lam = float(result.metadata["lam"])
        ds = float(result.metadata["arc_length"]["ds"])
        delta = u[UPPER, 2].mean() - u[LOWER, 2].mean()
        assert pytest.approx(lam * stroke, rel=1e-12, abs=1e-18) == u[TOP, 2].mean()
        assert abs(u[TOP, 2].mean() - (delta + _traction(delta) * 2.0 / E)) <= 1e-6 * stroke
        if spec["type"] == "load_factor":
            assert lam - lam_prev == pytest.approx(ds, rel=1e-8)
        else:
            measure = u[8, 2] - u[4, 2] if control == "point" else delta
            arc = spec["lambda_weight"] * (lam - lam_prev) + (measure - measure_prev)
            assert arc == pytest.approx(ds, rel=1e-6)
            measure_prev = measure
        assert lam > lam_prev
        lam_prev = lam
    if spec["type"] == "load_factor":
        assert strategy._path_follower.ds0 == pytest.approx(0.05)


@pytest.mark.skipif(not _path_api_available(), reason="needs the path-following API of tisolvers")
def test_load_factor_control_stops_at_the_limit_point(fresh_taichi_cpu_runtime_per_test, tmp_path):
    """Under ``load_factor`` lambda only grows: the path reaches the limit point of the
    cohesive snap-back (``U = delta_0 + sigma_n L / E``) and the next step fails with a
    message that names the control and points at an indirect measure."""
    stroke = 4.0e-4
    raw = _path_deck(tmp_path, "load_factor", stroke)
    raw["solver"]["arc_length"]["max_steps"] = 80
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    lam_limit = (SIGMA_N / K_N + SIGMA_N * 2.0 / E) / stroke

    lam = 0.0
    with pytest.raises(RuntimeError) as error:
        for step in range(80):
            lam = float(strategy._advance_execution_step(step).metadata["lam"])
    assert lam == pytest.approx(lam_limit, rel=1e-4)
    message = str(error.value)
    assert "ds_below_min" in message
    assert "'load_factor'" in message and "limit point" in message
    assert "'indirect'" in message


def _path_state(manager):
    f = manager.strategy._path_follower
    coh = sim_of(manager).cohesive_element
    return {
        "u": sim_of(manager).Displacement.to_numpy().copy(),
        "lam": float(f.arc.lam[None]),
        "damage": coh.damage.to_numpy().copy(),
        "max_delta": coh.max_delta.to_numpy().copy(),
        "du_prev": f.arc.du_prev.to_numpy().copy(),
        "dlam_prev": float(f.arc.dlam_prev[None]),
    }


def _same_state(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key


@pytest.mark.skipif(not _path_api_available(), reason="needs the path-following API of tisolvers")
@pytest.mark.parametrize("eta", [0.0, 1e-5])
def test_backtracked_attempts_leave_the_committed_history_untouched(
    fresh_taichi_cpu_runtime_per_test, tmp_path, eta
):
    """Towards the limit point under ``load_factor`` the full corrector cycles; with
    ``line_search: armijo_on_cycle`` the search then evaluates the residual at trial states
    (backtracks) in attempts that fail and are cut back. The step that a cut-back attempt
    finally accepts equals a clean run from the same base that starts with the accepted arc
    length, bit for bit (displacement, load factor, cohesive history, secant), and so does
    the next step: no trial state reached the committed history."""

    def build(name):
        (tmp_path / name).mkdir()
        raw = _path_deck(tmp_path / name, "load_factor", 4.0e-4)
        raw["materials"][1]["Cohesive"]["eta_visc"] = eta
        raw["solver"]["arc_length"]["max_steps"] = 80
        raw["solver"]["arc_length"]["line_search"] = "armijo_on_cycle"
        manager = _manager(raw)
        manager.strategy.initialize()
        return manager

    run, clean = build("run"), build("clean")
    follower = run.strategy._path_follower
    arc = follower.arc
    assemble = follower.mech_op.assemble_residual

    def checked_residual(*args, **kwargs):
        if eta:
            assert follower.mech_op._time_increment == follower.attempt_dt > 0.0
        return assemble(*args, **kwargs)

    follower.mech_op.assemble_residual = checked_residual
    for step in range(40):
        base, backtracks = _path_state(run), arc.line_search_backtracks
        meta = run.strategy._advance_execution_step(step).metadata["arc_length"]
        if meta["cutbacks"] >= 1 and arc.line_search_backtracks > backtracks:
            break
        clean.strategy._advance_execution_step(step)
    else:
        pytest.fail("no cut-back attempt with backtracks before the limit point")
    _same_state(_path_state(clean), base)
    clean.strategy._path_follower.ds = meta["ds"]
    clean.strategy._advance_execution_step(step)
    _same_state(_path_state(clean), _path_state(run))
    clean.strategy._advance_execution_step(step + 1)
    run.strategy._advance_execution_step(step + 1)
    _same_state(_path_state(clean), _path_state(run))


@pytest.mark.skipif(not _path_api_available(), reason="needs the path-following API of tisolvers")
def test_a_failed_first_load_factor_step_has_no_limit_point_hint(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """A first step that fails (here a refused predictor solve) has another cause than a limit
    point, so its message carries no hint."""
    manager = _manager(_path_deck(tmp_path, "load_factor", 4.0e-4))
    strategy = manager.strategy
    strategy.initialize()

    def failing_step(*args, **kwargs):
        return {"accepted": False, "failure": "predictor_failed:inner_solve"}

    strategy._path_follower.arc.step = failing_step
    with pytest.raises(RuntimeError) as error:
        strategy._advance_execution_step(0)
    assert "predictor_failed:inner_solve" in str(error.value)
    assert "limit point" not in str(error.value)
