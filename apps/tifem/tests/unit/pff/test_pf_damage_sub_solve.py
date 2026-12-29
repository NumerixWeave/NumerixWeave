"""Phase-field solve paths: PFFSubSolver damage-solver step and the linear-history PF solve."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tifem.Sim_managers.strategies._pf_helper import (
    PhaseFieldSolveError,
    _linear_history_pf_solve,
    run_box_solve,
    solve_phase_field,
)
from tifem.Sim_managers.strategies.sub_solvers import SubSolveResult
from tifem.Sim_managers.strategies.sub_solvers.phase_field import PFFSubSolver


def _make_field(shape, fill: float = 0.0):
    """Create a numpy-backed mock field compatible with the sub-solver."""
    data = np.full(shape, fill, dtype=np.float64)

    def to_numpy():
        return data.copy()

    def from_numpy(arr):
        data[:] = np.asarray(arr).reshape(data.shape)

    def fill_val(v):
        data[:] = v

    return SimpleNamespace(
        to_numpy=to_numpy,
        from_numpy=from_numpy,
        fill=fill_val,
        _data=data,
    )


def _make_mock_sim(nnodes: int = 10):
    """Minimal sim with the scalar fields touched by _damage_solver_step."""
    return SimpleNamespace(
        Phi=_make_field((nnodes,)),
        Phi0=_make_field((nnodes,)),
        dPhi=_make_field((nnodes,)),
        Force_phi=_make_field((nnodes,)),
        History=_make_field((nnodes,)),
    )


def _make_mock_operator(sim=None, residual=None):
    """Minimal FE operator (``A = I``) exposing the calls used by the PFF sub-solver.

    ``assemble_residual`` writes ``residual`` (zero by default) into ``sim.Force_phi``, as the
    real operator writes its bound force field.
    """

    def _assemble_residual(*args, **kwargs):
        if sim is None:
            return None
        r = np.zeros_like(sim.Force_phi.to_numpy()) if residual is None else residual
        sim.Force_phi.from_numpy(np.asarray(r, dtype=np.float64))
        return None

    def _apply_A(v_field, sim_=None, out_field=None):
        result = v_field.to_numpy().copy() if hasattr(v_field, "to_numpy") else v_field.copy()
        if out_field is not None:
            out_field.from_numpy(result)
        return result

    return SimpleNamespace(
        assemble_residual=_assemble_residual,
        apply_A=_apply_A,
        update_operator=lambda **kwargs: None,
        update_history=lambda: None,
    )


def _make_constrained_api_mock_solver():
    """Mock damage solver implementing the constrained ``solve(d, d_old)`` API."""
    state: dict[str, Any] = {"operator": None, "rhs": None, "calls": []}

    def set_operator(fn):
        state["operator"] = fn

    def set_rhs(rhs):
        state["rhs"] = rhs
        state["rhs_values"] = rhs.to_numpy().copy()

    def solve(*args, **kwargs):
        state["calls"].append({"args": args, "kwargs": kwargs})
        return {"converged": True, "iterations": 0, "residual_norm": 0.0}

    return SimpleNamespace(
        set_operator=set_operator,
        set_rhs=set_rhs,
        solve=solve,
        _state=state,
    )


def _make_pff_solver_set():
    """SolverSet-shaped namespace with a constrained-API damage solver."""
    return SimpleNamespace(
        linear=_make_constrained_api_mock_solver(),
        nonlinear=None,
        damage=_make_constrained_api_mock_solver(),
        thermal=None,
        preconditioner=None,
        layouts={},
    )


def _make_pff_config_for_damage_solver():
    """Validated SimConfig wired for the damage_solver approach."""
    from tifem.Sim_managers.config.schema import SimConfig

    return SimConfig.model_validate(
        {
            "name": "pff_damage_solver",
            "mesh": {"file": "mesh.inp", "element_type": "hex8"},
            "physics": {
                "mechanics": {"enabled": True, "analysis_type": "explicit_dynamic"},
                "damage": {
                    "enabled": True,
                    "model": "phase_field",
                    "solver_approach": "damage_solver",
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
                "damage": {"type": "staggered_iteration"},
            },
        }
    )


def test_damage_solver_step_wires_constrained_api():
    config = _make_pff_config_for_damage_solver()
    sim = _make_mock_sim()
    op = _make_mock_operator(sim)
    solvers = _make_pff_solver_set()

    sub = PFFSubSolver(op, solvers, config, sim)
    result = sub._damage_solver_step(t=0.0, dt=1e-5)

    assert isinstance(result, SubSolveResult)
    assert result.converged is True
    calls = solvers.damage._state
    assert calls["operator"] is not None, "set_operator was never called"
    # The load is staged in dPhi; Force_phi itself is untouched.
    assert calls["rhs"] is sim.dPhi
    assert len(calls["calls"]) == 1, "solve() was not invoked exactly once"


def test_damage_solver_step_load_is_a_phi_minus_r_from_a_nonzero_field():
    """The box solve's load is ``b = A Phi - R(Phi)``: ``-R`` is right only at ``Phi = 0``."""
    config = _make_pff_config_for_damage_solver()
    sim = _make_mock_sim(nnodes=4)
    phi = np.array([0.2, 0.4, 0.6, 0.8])
    sim.Phi.from_numpy(phi)
    sim.Phi0.from_numpy(phi)
    r = np.array([0.5, -0.25, 0.125, 0.0])
    solvers = _make_pff_solver_set()

    PFFSubSolver(_make_mock_operator(sim, r), solvers, config, sim)._damage_solver_step(
        t=0.0, dt=1e-5
    )

    # A = I, so b = Phi - R.
    np.testing.assert_allclose(solvers.damage._state["rhs_values"], phi - r, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(sim.Force_phi.to_numpy(), r)


class _Field:
    def __init__(self, value=0.0):
        self.value = float(value)

    def fill(self, value):
        self.value = float(value)

    def to_numpy(self):
        return np.asarray([self.value], dtype=float)

    def from_numpy(self, arr):
        self.value = float(arr[0])


class _LinearSolver:
    def __init__(self, accepts_precond=True):
        self.accepts_precond = accepts_precond
        self.calls = []

    def set_operator(self, op):
        self.op = op

    def solve(self, b, x, **kwargs):
        if "precond" in kwargs and not self.accepts_precond:
            raise TypeError("no precond")
        self.calls.append(kwargs)
        x.fill(-b.to_numpy()[0])

    def axpy(self, y, alpha, x):
        y.fill(y.to_numpy()[0] + alpha * x.to_numpy()[0])


def _pf_sim():
    return SimpleNamespace(Phi=_Field(1.0), dPhi=_Field(0.0), Force_phi=_Field(2.0))


def test_linear_history_pf_solve_passes_preconditioner_and_restores_force():
    sim = _pf_sim()
    solver = _LinearSolver(accepts_precond=True)
    precond = object()
    _linear_history_pf_solve(sim, solver, lambda out, vec: None, preconditioner=precond)
    assert solver.calls[0]["precond"] is precond
    assert sim.Force_phi.to_numpy()[0] == 2.0


def test_linear_history_pf_solve_preserves_old_signature_fallback():
    solver = _LinearSolver(accepts_precond=False)
    _linear_history_pf_solve(_pf_sim(), solver, lambda out, vec: None, preconditioner=object())
    assert solver.calls[0] == {}


def test_damage_solver_step_passes_the_phi_solver_keywords():
    config = _make_pff_config_for_damage_solver()
    solvers = _make_pff_solver_set()
    solvers.damage_solve_kwargs = {"rtol": 1e-5, "max_iter": 300}
    sim = _make_mock_sim()
    PFFSubSolver(_make_mock_operator(sim), solvers, config, sim)._damage_solver_step(t=0.0, dt=1e-5)
    assert solvers.damage._state["calls"][0]["kwargs"] == {
        "verbose": 0,
        "rtol": 1e-5,
        "max_iter": 300,
    }


def test_history_cg_keywords_come_from_phi_solver():
    """``phi_solver.rtol`` / ``maxiter`` reach the linear history CG (not DamageSolverConfig)."""
    config = _make_pff_config_for_damage_solver()
    config.solver.damage.phi_solver.rtol = 1e-6
    config.solver.damage.phi_solver.maxiter = 77
    sub = PFFSubSolver(_make_mock_operator(), _make_pff_solver_set(), config, _make_mock_sim())
    assert sub._linear_solve_kwargs() == {"rtol": 1e-6, "atol": 1e-12, "maxiter": 77}


def _failing_box_solver():
    """Box solver stub that writes 0.7 into the iterate and never converges."""
    starts: list[np.ndarray] = []

    def solve(d, d_old, **kwargs):
        starts.append(d.to_numpy().copy())
        d.fill(0.7)
        return {"converged": False, "iterations": 5}

    return SimpleNamespace(
        set_operator=lambda fn: None, set_rhs=lambda rhs: None, solve=solve, starts=starts
    )


def test_failed_single_box_solve_leaves_phi_as_on_entry():
    sim = _make_mock_sim(nnodes=4)
    with pytest.raises(PhaseFieldSolveError):
        solve_phase_field(sim, _failing_box_solver(), _make_mock_operator(sim))
    np.testing.assert_array_equal(sim.Phi.to_numpy(), 0.0)


def test_single_box_retry_starts_from_the_same_seeded_field():
    sim = _make_mock_sim(nnodes=4)
    solver = _failing_box_solver()
    with pytest.raises(PhaseFieldSolveError):
        solve_phase_field(sim, solver, _make_mock_operator(sim))
    assert len(solver.starts) == 2
    np.testing.assert_array_equal(solver.starts[0], 1e-10)
    np.testing.assert_array_equal(solver.starts[1], solver.starts[0])


def test_a_piece_without_damage_starts_and_reports_as_the_whole_mesh():
    """This rank holds no damage while another one does: its zero start is kept, as in a serial
    run, the change is that of the whole mesh, and the solved field is published."""
    sim = _make_mock_sim(nnodes=4)
    starts, published = [], []

    class Piece(SimpleNamespace):
        publishes_phase = True

        def largest(self, value):
            return max(value, 0.5)

        def publish_phase(self, phi):
            published.append(phi.to_numpy().copy())

    def solve(d, d_old, **kwargs):
        starts.append(d.to_numpy().copy())
        d.fill(0.2)
        return {"converged": True, "iterations": 1}

    solver = SimpleNamespace(set_operator=lambda fn: None, set_rhs=lambda rhs: None, solve=solve)
    piece = Piece(**vars(_make_mock_operator(sim)))
    change = solve_phase_field(sim, solver, piece, return_phi_change=True)
    np.testing.assert_array_equal(starts, np.zeros((1, 4)))
    np.testing.assert_array_equal(published, np.full((1, 4), 0.2))
    assert change == 0.5


def test_failure_in_the_change_norm_restores_phi():
    """An invalid history-CG result is rejected by the change check; Phi goes back to entry."""
    sim = _make_mock_sim(nnodes=4)
    sim.Phi.from_numpy(np.full(4, 0.25))

    def solve(b, x, **kwargs):
        x.fill(5.0)
        return 0, 1, 0.0

    solver = SimpleNamespace(set_operator=lambda fn: None, solve=solve)
    with pytest.raises(PhaseFieldSolveError, match="invalid phase field"):
        solve_phase_field(
            sim,
            solver,
            _make_mock_operator(sim),
            return_phi_change=True,
            require_converged_history=True,
        )
    np.testing.assert_array_equal(sim.Phi.to_numpy(), 0.25)


def _identity_history_solver():
    """History-path CG stub for ``A = I``: ``x = b`` (``K dPhi = -R`` gives ``dPhi = -R``)."""

    def solve(b, x, **kwargs):
        x.from_numpy(b.to_numpy())
        return 0, 1, 0.0

    return SimpleNamespace(set_operator=lambda fn: None, solve=solve)


def _history_stagger_pass(phi0, residual, phi=None):
    """One history-path PF pass from ``phi`` (default ``phi0``); return (change, Phi after)."""
    sim = _make_mock_sim(nnodes=len(phi0))
    sim.Phi0.from_numpy(np.asarray(phi0, dtype=float))
    sim.Phi.from_numpy(np.asarray(phi0 if phi is None else phi, dtype=float))
    change = solve_phase_field(
        sim,
        _identity_history_solver(),
        _make_mock_operator(sim, np.asarray(residual, dtype=float)),
        return_phi_change=True,
    )
    return change, sim.Phi.to_numpy()


def test_history_increment_undone_by_the_bounds_is_zero_stagger_change():
    """The stagger measure is the change of the bounded field, not the raw CG increment.

    Every node is pushed out of ``[Phi0, 1]`` (below ``Phi0`` or above 1), so the bounds undo
    the whole increment and the pass reports no change.
    """
    phi0 = [0.3, 0.5, 1.0, 0.0]
    change, phi = _history_stagger_pass(phi0, residual=[0.2, 0.1, -0.5, 0.4])
    np.testing.assert_array_equal(phi, phi0)
    assert change == 0.0


def test_history_stagger_change_counts_only_what_the_bounds_keep():
    phi0 = np.array([0.2, 0.6, 0.9])
    # dPhi = -R = [-0.1, 0.25, 0.3]: the first node goes back to Phi0, the last stops at 1.
    change, phi = _history_stagger_pass(phi0, residual=[0.1, -0.25, -0.3])
    np.testing.assert_allclose(phi, [0.2, 0.85, 1.0], rtol=0, atol=1e-15)
    assert change == pytest.approx(0.25, abs=1e-15)


def test_history_path_clamps_phi_at_one():
    """A history increment that would take a node past full damage stops at 1."""
    change, phi = _history_stagger_pass([0.0, 0.0], residual=[-1.5, -0.4], phi=[0.0, 0.0])
    np.testing.assert_allclose(phi, [1.0, 0.4], rtol=0, atol=1e-15)
    assert change == pytest.approx(1.0, abs=1e-15)


def _scripted_box_solver(results):
    """Box solver stub returning the given result dicts in turn."""
    queue = list(results)
    return SimpleNamespace(
        set_operator=lambda fn: None,
        set_rhs=lambda rhs: None,
        solve=lambda d, d_old, **kwargs: queue.pop(0),
    )


def test_hybrid_box_solve_reports_both_stage_counts():
    config = _make_pff_config_for_damage_solver()
    sim = _make_mock_sim()
    solvers = _make_pff_solver_set()
    solvers.damage = _scripted_box_solver(
        [{"converged": True, "fista_iterations": 7, "pdas_iterations": 3}]
    )
    result = PFFSubSolver(_make_mock_operator(sim), solvers, config, sim)._damage_solver_step(
        t=0.0, dt=1e-5
    )
    assert result.iterations == 10


def test_box_solve_count_includes_the_retry_and_a_zero_count_stays_zero():
    config = _make_pff_config_for_damage_solver()
    sim = _make_mock_sim()
    solvers = _make_pff_solver_set()
    solvers.damage = _scripted_box_solver(
        [{"converged": False, "iterations": 5}, {"converged": True, "iterations": 8}]
    )
    sub = PFFSubSolver(_make_mock_operator(sim), solvers, config, sim)
    assert sub._damage_solver_step(t=0.0, dt=1e-5).iterations == 13

    solvers.damage = _scripted_box_solver([{"converged": True, "iterations": 0}])
    assert sub._damage_solver_step(t=0.0, dt=1e-5).iterations == 0


class _EnergyOperator(SimpleNamespace):
    """Mock operator with the energy report hooks; ``change`` is what each solve measures."""

    reports_energy_change = True

    def __init__(self, sim, change, scale=1.0):
        base = _make_mock_operator(sim)
        super().__init__(**vars(base))
        self.change, self.scale, self.references = change, scale, []

    def energy_reference(self, phi):
        self.references.append(phi.to_numpy().copy())
        return "reference"

    def energy_change(self, phi_new, reference):
        assert reference == "reference"
        return {"change": self.change, "scale": self.scale, "nonfinite": 0}


def _box_solver_setting(value):
    def solve(d, d_old, **kwargs):
        d.fill(value)
        return {"converged": True, "iterations": 3}

    return SimpleNamespace(set_operator=lambda fn: None, set_rhs=lambda rhs: None, solve=solve)


def test_energy_rise_of_a_box_solve_is_reported_and_kept(caplog):
    """A rise above round-off is logged at WARNING on occurrences 1, 10, 100; Phi is kept."""
    import logging

    from tifem.Sim_managers.strategies import _pf_helper

    _pf_helper._energy_rise_counts.pop("Phi", None)
    sim = _make_mock_sim(nnodes=4)
    sim.Phi.from_numpy(np.full(4, 0.25))
    op = _EnergyOperator(sim, change=1e-3)
    report: dict[str, Any] = {}
    with caplog.at_level(logging.WARNING):
        for _ in range(10):
            solve_phase_field(sim, _box_solver_setting(0.5), op, seed=False, report=report)
    import re

    rises = [
        re.search(r"occurrence (\d+)", r.getMessage()).group(1)
        for r in caplog.records
        if "raised the phase-field energy" in r.getMessage()
    ]
    assert rises == ["1", "10"]
    np.testing.assert_array_equal(sim.Phi.to_numpy(), 0.5)
    np.testing.assert_array_equal(op.references[0], 0.25)  # taken before the solve
    assert report["energy_change"] == 1e-3 and report["energy_roundoff"] > 0.0
    _pf_helper._energy_rise_counts.pop("Phi", None)


@pytest.mark.parametrize("change", [-1e-3, 1e-15])
def test_energy_decrease_or_round_off_rise_is_not_reported(caplog, change):
    import logging

    from tifem.Sim_managers.strategies import _pf_helper

    _pf_helper._energy_rise_counts.pop("Phi", None)
    sim = _make_mock_sim(nnodes=4)
    op = _EnergyOperator(sim, change=change, scale=1.0)
    with caplog.at_level(logging.WARNING):
        solve_phase_field(sim, _box_solver_setting(0.5), op, seed=False)
    assert not [r for r in caplog.records if "raised the phase-field energy" in r.getMessage()]
    assert "Phi" not in _pf_helper._energy_rise_counts


def test_operator_without_the_declared_hooks_is_not_asked_for_an_energy():
    """A stand-in whose attributes all exist (``MagicMock``) does not declare the report."""
    from unittest.mock import MagicMock

    sim = _make_mock_sim(nnodes=4)
    base = _make_mock_operator(sim)
    op = MagicMock()
    op.apply_A.side_effect = base.apply_A
    op.assemble_residual.side_effect = base.assemble_residual
    report: dict[str, Any] = {}
    solve_phase_field(sim, _box_solver_setting(0.5), op, seed=False, report=report)
    assert "energy_change" not in report
    op.energy_reference.assert_not_called()


@pytest.mark.parametrize(
    "report",
    [
        {"converged": False, "stop_reason": "nonfinite", "iterations": 0},
        {"status": "nonfinite", "pdas_iters": 0},
    ],
    ids=["fista", "pdas_vi"],
)
def test_nonfinite_box_solve_fails_without_retry_and_restores_phi(report):
    """A non-finite report is a failed solve; a retry from the same state cannot cure it."""
    sim = _make_mock_sim(nnodes=4)
    sim.Phi.from_numpy(np.full(4, 0.25))
    calls = []

    def solve(d, d_old, **kwargs):
        calls.append(kwargs)
        d.fill(1.0)
        return dict(report)

    solver = SimpleNamespace(set_operator=lambda fn: None, set_rhs=lambda rhs: None, solve=solve)
    with pytest.raises(PhaseFieldSolveError, match="non-finite"):
        solve_phase_field(sim, solver, _make_mock_operator(sim))
    assert len(calls) == 1
    np.testing.assert_array_equal(sim.Phi.to_numpy(), 0.25)


def test_fista_nan_in_the_lower_bound_fails_the_box_solve_and_leaves_phi():
    """Real FISTA: a NaN in Phi0 is reported, not projected away into a converged solve."""
    import taichi as ti

    from tisolvers.damage import DamageLayout, FISTASolver

    n = 8
    phi, phi0, rhs = (ti.field(ti.f64, shape=n) for _ in range(3))
    start = np.full(n, 0.1)
    lower = np.zeros(n)
    lower[3] = np.nan
    phi.from_numpy(start)
    phi0.from_numpy(lower)
    rhs.fill(0.5)
    solver = FISTASolver(DamageLayout(ndim=1, dims=(n,), kind="scalar"), dtype=ti.f64)
    solver.finalize()
    solver.set_operator(solver.copy)  # A = I: the solution is 0.5 everywhere
    solver.set_rhs(rhs)
    attempts: list = []
    with pytest.raises(PhaseFieldSolveError, match="non-finite"):
        run_box_solve(solver, phi, phi0, {"max_iter": 50}, attempts=attempts)
    assert [a["stop_reason"] for a in attempts] == ["nonfinite"]
    np.testing.assert_array_equal(phi.to_numpy(), start)
