"""``StaggeredMultiPhysicsStrategy`` on mocked sims: mechanics, phase field and thermal staggers.

Each physics solves and archives in order, subcycling skips fields, irreversibility holds, the
stagger converges only when every active field meets its own tolerance, coupled spall/shear
sub-solvers run in order with per-field history, and two real-compile coupled steps run.
"""

from __future__ import annotations

import gc
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tifem.Sim_managers.strategies._pf_helper import SHEAR, SPALL, solve_phase_field
from tifem.Sim_managers.strategies.base import StepResult
from tifem.Sim_managers.strategies.staggered import (
    StaggeredMultiPhysicsStrategy,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_config(
    *,
    n_steps: int = 10,
    total: float = 1.0,
    max_stagger: int = 5,
    stagger_tol: float = 1e-6,
    n_phi_skip: int = 1,
    n_T_skip: int = 1,
    has_damage: bool = True,
    plastic: bool = False,
    analysis_type: str = "quasi_static",
    on_stagger_failure: str = "raise",
) -> SimpleNamespace:
    dt_val = total / max(n_steps, 1)

    damage_solver = None
    if has_damage:
        damage_solver = SimpleNamespace(
            max_stagger=max_stagger,
            stagger_tol=stagger_tol,
        )

    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=total,
                dt=dt_val,
                n_steps=n_steps,
                adaptive=False,
                cfl_factor=0.9,
            ),
            mechanical=SimpleNamespace(
                type="newton_krylov",
                rtol=1e-8,
                atol=1e-10,
                maxiter=25,
            ),
            damage=damage_solver,
            thermal=SimpleNamespace(
                type="implicit",
                rtol=1e-8,
                atol=1e-10,
                maxiter=50,
                on_stagger_failure=on_stagger_failure,
            ),
            newmark=SimpleNamespace(beta=0.25, gamma=0.5),
            n_phi_skip=n_phi_skip,
            n_T_skip=n_T_skip,
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(
                enabled=True,
                analysis_type=analysis_type,
                formulation="finite_strain",
            ),
            damage=SimpleNamespace(
                enabled=True,
                model="phase_field",
                # Mirror DamageConfig defaults so compute_required_fields can
                # read the same surface as the real schema (history/coupled
                # field gates: solver_approach / initial_damage / pf_type).
                solver_approach="history",
                initial_damage=None,
                pf_type=None,
            ),
            thermal=SimpleNamespace(enabled=True),
        ),
        output=SimpleNamespace(
            directory="/tmp/test_stagger",
            frequency=100,
            fields=["displacement", "phi", "temperature"],
            format="npy",
        ),
        materials=[SimpleNamespace(Plastic=object() if plastic else None)],
    )


def _make_sim(*, n_nodes: int = 8, dim: int = 3) -> MagicMock:
    sim = MagicMock()

    # Mechanical fields
    for name in [
        "Displacement",
        "Displacement0",
        "Velocity",
        "Velocity0",
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
    ]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Fields touched by Taichi field_ops kernels need real Taichi backing.
    import taichi as ti

    sim.Force = ti.Vector.field(dim, dtype=ti.f64, shape=(n_nodes,))
    sim.dU = ti.Vector.field(dim, dtype=ti.f64, shape=(n_nodes,))

    # Phase-field fields
    phi = MagicMock()
    phi.to_numpy.return_value = np.zeros(n_nodes)
    sim.Phi = phi

    phi0 = MagicMock()
    phi0.to_numpy.return_value = np.zeros(n_nodes)
    sim.Phi0 = phi0

    dphi = MagicMock()
    dphi.to_numpy.return_value = np.zeros(n_nodes)
    sim.dPhi = dphi

    sim.Force_phi = MagicMock()

    # History
    history = MagicMock()
    history.to_numpy.return_value = np.zeros(n_nodes)
    sim.History = history

    psi_plus = MagicMock()
    psi_plus.to_numpy.return_value = np.zeros(n_nodes)
    sim.Psi_plus = psi_plus

    # Thermal fields
    temp = MagicMock()
    temp.to_numpy.return_value = np.ones(n_nodes) * 300.0
    sim.Temperature = temp

    temp0 = MagicMock()
    temp0.to_numpy.return_value = np.ones(n_nodes) * 300.0
    sim.Temperature0 = temp0

    sim.dTemperature = ti.field(dtype=ti.f64, shape=(n_nodes,))
    sim.Residual_T = ti.field(dtype=ti.f64, shape=(n_nodes,))

    sim.Force_T = MagicMock()

    # Swap kernel
    sim.Swap = MagicMock()

    # update_displacement kernel
    sim.update_displacement = MagicMock()

    return sim


def _make_components(
    sim: MagicMock,
    *,
    has_pf: bool = True,
    has_thermal: bool = True,
) -> SimpleNamespace:
    mech_op = MagicMock()
    mech_op.sim = sim

    fe_ops = {"mechanical": mech_op}

    pf_op = MagicMock() if has_pf else None
    if pf_op:
        fe_ops["phase_field"] = pf_op

    thermal_op = MagicMock() if has_thermal else None
    if thermal_op:
        fe_ops["thermal"] = thermal_op

    return SimpleNamespace(
        fe_operators=fe_ops,
        time_bcs=[MagicMock()],
        solvers=SimpleNamespace(
            linear=MagicMock(),
            nonlinear=MagicMock(),
            damage=MagicMock() if has_pf else None,
            thermal=MagicMock() if has_thermal else None,
        ),
        bc_context=None,
    )


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------
class TestStaggeredInit:
    def test_dt_from_n_steps(self):
        config = _make_config(n_steps=20, total=2.0)
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()
        assert strategy.dt == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Stagger convergence
# ---------------------------------------------------------------------------
class TestStaggerConvergence:
    def test_no_pf_converges_immediately(self):
        config = _make_config(has_damage=False)
        sim = _make_sim()
        del sim.Phi  # no phi field
        comp = _make_components(sim, has_pf=False)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        assert strategy._check_stagger_convergence({}, {}) is True

    def test_identical_phi_converges(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        phi = np.zeros(8)
        disp = np.zeros((8, 3))
        new_snap = {"phi": phi, "displacement": disp}
        old_snap = {"phi": phi.copy(), "displacement": disp.copy()}
        assert strategy._check_stagger_convergence(new_snap, old_snap) is True

    def test_large_change_not_converged(self):
        config = _make_config(stagger_tol=1e-6)
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        disp = np.zeros((8, 3))
        phi_old = np.zeros(8)
        phi_new = np.ones(8) * 0.1
        new_snap = {"phi": phi_new, "displacement": disp}
        old_snap = {"phi": phi_old, "displacement": disp.copy()}
        assert strategy._check_stagger_convergence(new_snap, old_snap) is False


# ---------------------------------------------------------------------------
# Mechanical solve
# ---------------------------------------------------------------------------
class TestMechanicalSolve:
    def test_calls_operator_and_solver(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        strategy._solve_mechanical()

        mech_op = comp.fe_operators["mechanical"]
        mech_op.update_operator.assert_called_once()
        mech_op.assemble_residual.assert_called()
        comp.solvers.linear.solve.assert_called_once()

    def test_updates_displacement(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        strategy._solve_mechanical()
        sim.update_displacement.assert_called_once()


# ---------------------------------------------------------------------------
# Phase-field solve
# ---------------------------------------------------------------------------
class TestPFSolve:
    def test_assembles_and_solves(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim, has_pf=True)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        strategy._solve_phase_field()

        pf_op = comp.fe_operators["phase_field"]
        pf_op.update_operator.assert_called_once()
        pf_op.assemble_residual.assert_called_once()
        comp.solvers.damage.solve.assert_called_once()

    def test_constrained_solver_receives_negative_residual_rhs(self):
        class ArrayField:
            def __init__(self, values):
                self.values = np.asarray(values, dtype=float)

            def to_numpy(self):
                return self.values.copy()

            def from_numpy(self, values):
                self.values = np.asarray(values, dtype=float).copy()

            def fill(self, value):
                self.values.fill(value)

        class FakeDamageSolver:
            def __init__(self):
                self.rhs = None
                self.rhs_snapshot = None

            def copy(self, dst, src):
                dst.from_numpy(src.to_numpy())

            def scale(self, dst, scalar):
                dst.from_numpy(dst.to_numpy() * scalar)

            def set_operator(self, _fn):
                return None

            def set_rhs(self, rhs):
                self.rhs = rhs
                self.rhs_snapshot = rhs.to_numpy()

            def solve(self, _phi, _phi0, verbose=0):
                _ = verbose
                return {"lipschitz_clamped": False}

        sim = SimpleNamespace(
            Phi=ArrayField([0.0, 0.0]),
            Phi0=ArrayField([0.0, 0.0]),
            Force_phi=ArrayField([2.0, -4.0]),
            dPhi=ArrayField([99.0, 99.0]),
        )
        pf_op = MagicMock()
        damage_solver = FakeDamageSolver()

        solve_phase_field(
            sim,
            damage_solver,
            pf_op,
            return_phi_change=True,
            seed=False,
        )

        pf_op.update_operator.assert_called_once()
        pf_op.assemble_residual.assert_called_once()
        assert damage_solver.rhs is sim.dPhi
        np.testing.assert_allclose(damage_solver.rhs_snapshot, [-2.0, 4.0])
        np.testing.assert_allclose(sim.Force_phi.to_numpy(), [2.0, -4.0])


# ---------------------------------------------------------------------------
# Thermal solve
# ---------------------------------------------------------------------------
class TestThermalSolve:
    def test_assembles_and_solves(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim, has_thermal=True)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        strategy._solve_thermal()

        thermal_op = comp.fe_operators["thermal"]
        thermal_op.update_operator.assert_called_once()
        thermal_op.assemble_residual.assert_called_once()
        comp.solvers.thermal.solve.assert_called_once()


# ---------------------------------------------------------------------------
# Full step
# ---------------------------------------------------------------------------
class TestStaggeredStep:
    def test_step_returns_result(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert isinstance(result, StepResult)
        assert result.step == 1
        assert result.converged is True

    def test_step_calls_all_physics(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim, has_pf=True, has_thermal=True)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        strategy._step()

        # All operators should be called
        comp.fe_operators["mechanical"].update_operator.assert_called()
        comp.fe_operators["phase_field"].update_operator.assert_called()
        comp.fe_operators["thermal"].update_operator.assert_called()

    def test_step_archives_state(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        strategy._step()
        sim.Swap.assert_called_once()

    def test_implicit_dynamic_uses_single_mechanical_advance(self):
        config = _make_config(has_damage=False, analysis_type="implicit_dynamic")
        sim = _make_sim()
        comp = _make_components(sim, has_pf=False, has_thermal=True)
        # The implicit mechanical sub-solver checks the operator's lumped-mass contract.
        comp.fe_operators["mechanical"].compute_lumped_mass.return_value = np.ones(24)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        class FakeMechanicalSubSolver:
            def __init__(self) -> None:
                self.calls: list[tuple[float, float]] = []

            def step(self, t: float, dt: float) -> SimpleNamespace:
                self.calls.append((t, dt))
                return SimpleNamespace(
                    converged=True,
                    iterations=3,
                    residual_norm=1.25,
                )

        fake_sub = FakeMechanicalSubSolver()
        strategy._mech_sub = fake_sub

        result = strategy._step()

        assert fake_sub.calls == [(strategy._dt, strategy._dt)]
        comp.solvers.linear.solve.assert_not_called()
        comp.fe_operators["mechanical"].update_operator.assert_not_called()
        comp.solvers.thermal.solve.assert_called_once()
        assert "thermal" in result.metadata["solver_diagnostics"]
        phase_timings = result.metadata["solver_diagnostics"]["phase_timings"]
        assert "mechanical_s" in phase_timings
        assert "thermal_s" in phase_timings
        assert "archive_state_s" in phase_timings
        assert result.converged is True
        assert result.iterations == 3
        assert result.residual_norm == pytest.approx(1.25)

    def test_transient_step_exposes_solver_diagnostics_metadata(self):
        config = _make_config(has_damage=False, analysis_type="implicit_dynamic")
        sim = _make_sim()
        comp = _make_components(sim, has_pf=False, has_thermal=False)
        # The implicit mechanical sub-solver checks the operator's lumped-mass contract.
        comp.fe_operators["mechanical"].compute_lumped_mass.return_value = np.ones(24)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        class FakeMechanicalSubSolver:
            def step(self, t: float, dt: float) -> SimpleNamespace:
                _ = (t, dt)
                return SimpleNamespace(
                    converged=True,
                    iterations=2,
                    residual_norm=2.5e-4,
                    metadata={
                        "history_rows": [
                            {
                                "iter": 1,
                                "residual_norm": 1.0,
                                "relative_residual": 1.0,
                                "field_change": 0.1,
                                "status": "continue",
                            },
                            {
                                "iter": 2,
                                "residual_norm": 2.5e-4,
                                "relative_residual": 2.5e-4,
                                "field_change": 0.0,
                                "status": "converged_atol",
                            },
                        ]
                    },
                )

        strategy._mech_sub = FakeMechanicalSubSolver()
        result = strategy._step()

        mech_diag = result.metadata["solver_diagnostics"]["mechanical"]
        phase_timings = result.metadata["solver_diagnostics"]["phase_timings"]
        assert len(mech_diag["history_rows"]) == 2
        assert mech_diag["history_rows"][1]["status"] == "converged_atol"
        assert "mechanical_s" in phase_timings
        assert "archive_state_s" in phase_timings

    @pytest.mark.parametrize(("status", "archived"), [("stagnated", True), ("failed", False)])
    def test_transient_step_archives_a_kept_stagnated_solve_only(self, status, archived):
        """A 'stagnated' mechanical solve is kept without a cut-back, so it is committed."""
        config = _make_config(has_damage=False, analysis_type="implicit_dynamic")
        sim = _make_sim()
        comp = _make_components(sim, has_pf=False, has_thermal=False)
        comp.fe_operators["mechanical"].compute_lumped_mass.return_value = np.ones(24)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()
        strategy._mech_sub = SimpleNamespace(
            step=lambda t, dt: SimpleNamespace(
                converged=False,
                iterations=4,
                residual_norm=1e-9,
                metadata={"status": status, "reason": "why", "tol": 1e-10},
            )
        )
        archive = MagicMock()
        strategy._archive_state = archive

        result = strategy._step()

        assert result.converged is False
        assert result.solver_failed is (not archived)
        assert archive.called is archived

    @staticmethod
    def _exhausting_strategy(policy: str, linear_outcome: Any = None):
        """One pass per step whose displacement moves: the stagger runs out of passes."""
        config = _make_config(max_stagger=1, stagger_tol=1e-12, on_stagger_failure=policy)
        sim = _make_sim()
        sim.Displacement.to_numpy.side_effect = [
            np.zeros((8, 3)),
            np.ones((8, 3)),
        ]
        comp = _make_components(sim)
        comp.solvers.linear.solve.return_value = linear_outcome
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()
        return strategy, sim

    def test_exhausted_stagger_raises_and_commits_nothing(self):
        strategy, sim = self._exhausting_strategy("raise")

        with pytest.raises(RuntimeError, match=r"step 1 .* after 1 passes") as info:
            strategy._step()

        assert "displacement 1.000e+00 (tol 1.0e-06, solver.mechanical.stagger_tol)" in str(
            info.value
        )
        assert "solver.thermal.on_stagger_failure: accept_last" in str(info.value)
        assert "without stiffness" not in str(info.value)
        sim.Swap.assert_not_called()
        strategy._mech_op.commit_step.assert_not_called()

    def test_exhausted_stagger_under_direct_names_a_mode_without_stiffness(self):
        strategy, _ = self._exhausting_strategy("raise")
        strategy.components.solvers.direct = True

        with pytest.raises(RuntimeError, match=r"a mode without stiffness .* HEX20"):
            strategy._step()

    def test_accept_last_commits_the_kept_pass(self):
        strategy, sim = self._exhausting_strategy("accept_last")

        result = strategy._step()

        assert result.converged is False
        assert result.solver_failed is False
        assert result.metadata["stagger"]["passes"] == 1
        sim.Swap.assert_called_once()
        strategy._mech_op.commit_step.assert_called_once_with(sim)

    def test_accept_last_does_not_commit_a_failed_mechanical_solve(self):
        strategy, sim = self._exhausting_strategy("accept_last", linear_outcome=(1, 25, 1.0))

        result = strategy._step()

        assert result.converged is False
        assert result.solver_failed is True
        sim.Swap.assert_not_called()
        strategy._mech_op.commit_step.assert_not_called()

    @staticmethod
    def _resting_strategy(policy: str, *, mechanical=(0, 3, 0.0), phase=(0, 3, 0.0)):
        """No field moves, so every pass meets the tolerances; the linear solves return the given
        outcomes (a list gives one outcome per pass)."""

        def returns(outcome):
            side_effect = outcome if isinstance(outcome, list) else None
            return MagicMock(return_value=outcome, side_effect=side_effect)

        sim = _make_sim()
        sim.Force_phi.to_numpy.return_value = np.zeros(8)
        comp = _make_components(sim)
        comp.solvers.linear.solve = returns(mechanical)
        # No set_rhs: the linear history route.
        comp.solvers.damage = SimpleNamespace(set_operator=MagicMock(), solve=returns(phase))
        config = _make_config(max_stagger=3, on_stagger_failure=policy)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()
        return strategy, sim

    @pytest.mark.parametrize("solve", ["mechanical", "phase"])
    def test_a_pass_with_a_failed_linear_solve_is_not_converged(self, solve):
        """The stagger goes on to the next pass, and that one is committed once."""
        outcomes = [(1, 500, 1.0), (0, 3, 0.0)]
        strategy, sim = self._resting_strategy("raise", **{solve: outcomes})

        result = strategy._step()

        assert result.converged is True and result.iterations == 2
        sim.Swap.assert_called_once()
        strategy._mech_op.commit_step.assert_called_once_with(sim)

    @pytest.mark.parametrize(
        ("solve", "name"), [("mechanical", "mechanical"), ("phase", "phase-field")]
    )
    def test_a_failed_last_linear_solve_follows_the_policy(self, solve, name, caplog):
        strategy, sim = self._resting_strategy("raise", **{solve: (1, 500, 1.0)})
        with pytest.raises(RuntimeError, match=f"the last {name} linear solve failed"):
            strategy._step()

        strategy._on_stagger_failure = "accept_last"
        with caplog.at_level(logging.WARNING):
            result = strategy._step()

        assert result.converged is False and result.solver_failed is True
        assert f"the last {name} linear solve failed" in caplog.text
        sim.Swap.assert_not_called()
        strategy._mech_op.commit_step.assert_not_called()

    def test_converged_solves_stop_at_the_first_pass(self):
        strategy, sim = self._resting_strategy("raise")

        result = strategy._step()

        assert result.converged is True and result.iterations == 1
        sim.Swap.assert_called_once()

    def test_transient_step_reports_a_failed_phase_field_solve(self, caplog):
        """The single pass does not read the policy: the step is reported as not converged."""
        config = _make_config(analysis_type="implicit_dynamic")
        sim = _make_sim()
        sim.Force_phi.to_numpy.return_value = np.zeros(8)
        comp = _make_components(sim, has_thermal=False)
        comp.fe_operators["mechanical"].compute_lumped_mass.return_value = np.ones(24)
        comp.solvers.damage = SimpleNamespace(
            set_operator=MagicMock(), solve=MagicMock(return_value=(1, 1, 0.5))
        )
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()
        strategy._mech_sub = SimpleNamespace(
            step=lambda t, dt: SimpleNamespace(converged=True, iterations=1, residual_norm=0.0)
        )

        with caplog.at_level(logging.WARNING):
            result = strategy._step()

        assert result.converged is False and result.solver_failed is False
        assert "phase-field linear solve failed at step 1" in caplog.text

        # With the cut-back on the trial is rejected and not archived.
        config.solver.time.cutback = SimpleNamespace(enabled=True)
        strategy._archive_state = MagicMock()
        result = strategy._step()
        assert result.converged is False and result.solver_failed is True
        assert "phase-field linear solve failed" in result.metadata["coupled_failure"]
        strategy._archive_state.assert_not_called()

    @pytest.mark.parametrize(("explicit", "commits"), [(False, 1), (True, 0)])
    def test_archive_commits_the_element_history_once(self, explicit, commits):
        """The explicit stepper commits it inside its own step, implicit dynamics does not."""
        sim = _make_sim()
        strategy = StaggeredMultiPhysicsStrategy(_make_config(), _make_components(sim))
        strategy.initialize()
        strategy._mech_sub = SimpleNamespace(chooses_explicit_dt=explicit)

        strategy._archive_state()

        assert strategy._mech_op.commit_step.call_count == commits

    def test_accept_last_does_not_commit_a_pass_the_material_trial_restores(self):
        """Without cut-back, _run_material_trial restores an unconverged mixed-element step, so
        the archive test (_keeps_step) does not commit it; the step is not a failed solve."""
        strategy, sim = self._exhausting_strategy("accept_last")
        sim.element_blocks = {8: object()}

        result = strategy._step()

        assert result.converged is False
        assert result.solver_failed is False
        sim.Swap.assert_not_called()

    def test_archive_state_copies_implicit_plastic_fields(self):
        config = _make_config(plastic=True)
        sim = _make_sim()
        del sim.Swap

        for name, value in [
            ("PEEQ", 0.2),
            ("EPrate", 0.03),
            ("El_Temp", 325.0),
        ]:
            field = MagicMock()
            field.to_numpy.return_value = np.ones((2, 3)) * value
            setattr(sim, name, field)

            old_field = MagicMock()
            old_field.to_numpy.return_value = np.zeros((2, 3))
            setattr(sim, f"{name}0", old_field)

        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        strategy._archive_state()

        sim.PEEQ0.from_numpy.assert_called_once()
        np.testing.assert_allclose(sim.PEEQ0.from_numpy.call_args[0][0], 0.2)
        sim.EPrate0.from_numpy.assert_called_once()
        np.testing.assert_allclose(sim.EPrate0.from_numpy.call_args[0][0], 0.03)
        sim.El_Temp0.from_numpy.assert_called_once()
        np.testing.assert_allclose(sim.El_Temp0.from_numpy.call_args[0][0], 325.0)


# ---------------------------------------------------------------------------
# Subcycling
# ---------------------------------------------------------------------------
class TestSubcycling:
    def test_phi_skip(self):
        config = _make_config(n_phi_skip=3)
        sim = _make_sim()
        comp = _make_components(sim, has_pf=True)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        # Step 1: 1 % 3 != 0, PF should NOT be called
        strategy._step()
        pf_op = comp.fe_operators["phase_field"]
        pf_op.update_operator.assert_not_called()

    def test_phi_runs_on_skip_step(self):
        config = _make_config(n_phi_skip=3)
        sim = _make_sim()
        comp = _make_components(sim, has_pf=True)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        # Run 3 steps to reach step 3 (which is divisible by 3).
        # Direct ``_step()`` calls now interpret ``_step_count`` as the
        # physical 1-based step number, matching ``execute()``.
        strategy._step()  # step 1
        strategy._step_count = 2
        strategy._time = strategy._dt
        strategy._step()  # step 2
        strategy._step_count = 3
        strategy._time = 2 * strategy._dt
        strategy._step()  # step 3

        pf_op = comp.fe_operators["phase_field"]
        # PF should be called at step 3
        assert pf_op.update_operator.call_count >= 1


# ---------------------------------------------------------------------------
# Irreversibility
# ---------------------------------------------------------------------------
class TestStaggeredIrreversibility:
    def test_enforces_phi_monotonicity(self):
        config = _make_config()
        sim = _make_sim()

        phi_new = np.array([0.3, 0.1, 0.8, 0.0, 0.5, 0.2, 0.7, 0.4])
        phi_old = np.array([0.5, 0.0, 0.7, 0.1, 0.3, 0.6, 0.6, 0.3])
        import taichi as ti

        sim.Phi = ti.field(dtype=ti.f64, shape=(8,))
        sim.Phi0 = ti.field(dtype=ti.f64, shape=(8,))
        sim.Phi.from_numpy(phi_new.copy())
        sim.Phi0.from_numpy(phi_old)
        del sim.Enforce_Phi_Irreversibility

        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()
        strategy._enforce_irreversibility()

        expected = np.maximum(phi_new, phi_old)
        np.testing.assert_allclose(sim.Phi.to_numpy(), expected)


# ---------------------------------------------------------------------------
# Output fields
# ---------------------------------------------------------------------------
class TestStaggeredOutputFields:
    def test_includes_all_physics(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()
        assert "displacement" in fields
        assert "phi" in fields
        assert "temperature" in fields
        assert "stress" in fields

    def test_handles_no_sim(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim, has_pf=False, has_thermal=False)
        # Remove mechanical too to test no-sim path
        del comp.fe_operators["mechanical"]
        comp.fe_operators["mechanical"] = None

        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        # Can't initialize normally since mech_op is None
        strategy._sim = None
        strategy._dt = 0.1

        fields = strategy._get_output_fields()
        assert fields == {}

    def test_emits_plasticity_fields_when_allocated(self):
        """PEEQ / EPrate / Acceleration / El_Temp must reach the output dict."""
        config = _make_config()
        sim = _make_sim()
        # Attach the four extra fields with realistic to_numpy returns.
        # MagicMock would make them implicitly truthy via hasattr already,
        # but explicit numpy returns make the test assertions sharp.
        n_gp_scalar = 8
        for name, val in [
            ("PEEQ", 0.15),
            ("EPrate", 0.01),
            ("El_Temp", 12.5),
        ]:
            field = MagicMock()
            field.to_numpy.return_value = np.full(n_gp_scalar, val, dtype=np.float64)
            setattr(sim, name, field)
        accel = MagicMock()
        accel.to_numpy.return_value = np.zeros((8, 3), dtype=np.float64)
        sim.Acceleration = accel

        comp = _make_components(sim)
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()

        # Aliases the user's YAML output.fields list can request -- must be
        # populated whenever the corresponding sim attribute is allocated.
        assert "peeq" in fields, "PEEQ dropped from staggered output (regression)"
        assert "eprate" in fields, "EPrate dropped from staggered output"
        assert "acceleration" in fields, "Acceleration dropped from staggered output"
        assert "el_temp" in fields, "El_Temp dropped from staggered output"
        # Sanity on the values, not just presence
        np.testing.assert_allclose(fields["peeq"], 0.15)
        np.testing.assert_allclose(fields["eprate"], 0.01)
        np.testing.assert_allclose(fields["el_temp"], 12.5)
        # And confirm `temperature` (global nodal) still maps cleanly and is
        # NOT shadowed by the El_Temp emission
        assert "temperature" in fields
        np.testing.assert_allclose(fields["temperature"], 300.0)


def _make_config_coupled(
    *,
    n_steps: int = 10,
    total: float = 1.0,
    max_stagger: int = 3,
    stagger_tol: float = 1e-6,
    n_phi_skip: int = 1,
    n_T_skip: int = 1,
    has_damage: bool = True,
    coupled_pf: bool = False,
    solver_approach: str = "damage_solver",
    plastic: bool = False,
    analysis_type: str = "quasi_static",
    has_thermal: bool = False,
) -> SimpleNamespace:
    """Build a minimal config namespace mimicking SimConfig.

    Args:
        coupled_pf: Sets ``physics.damage.pf_type = 'coupled'`` (the locked
                    flag that ``initialize()`` reads to cache
                    ``self._coupled_pf``).
        solver_approach: ``'history'`` or ``'damage_solver'`` — drives
                    ``_uses_history`` the same way the operator factory does
                    (history mode is the only setting that allocates / updates
                    the History field; see P4-2 / P1-2 gating).
    """
    dt_val = total / max(n_steps, 1)

    damage_solver = None
    damage = None
    if has_damage:
        damage_solver = SimpleNamespace(
            max_stagger=max_stagger,
            stagger_tol=stagger_tol,
            rtol=1e-8,
            atol=1e-12,
            maxiter=500,
        )
        damage = SimpleNamespace(
            enabled=True,
            model="phase_field",
            coupling="staggered",
            pf_type="coupled" if coupled_pf else "spall",
            solver_approach=solver_approach,
            initial_damage=None,
            pf_viscosity=0.0,
        )

    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=total,
                dt=dt_val,
                n_steps=n_steps,
                adaptive=False,
                cfl_factor=0.9,
            ),
            mechanical=SimpleNamespace(
                type="newton_krylov",
                rtol=1e-8,
                atol=1e-10,
                maxiter=25,
            ),
            damage=damage_solver,
            thermal=SimpleNamespace(
                type="implicit",
                rtol=1e-8,
                atol=1e-10,
                maxiter=50,
            ),
            newmark=SimpleNamespace(beta=0.25, gamma=0.5),
            n_phi_skip=n_phi_skip,
            n_T_skip=n_T_skip,
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(
                enabled=True,
                analysis_type=analysis_type,
                formulation="finite_strain",
            ),
            damage=damage,
            thermal=SimpleNamespace(enabled=True) if has_thermal else None,
        ),
        output=SimpleNamespace(
            directory="/tmp/test_stagger_coupled",
            frequency=100,
            fields=["displacement", "phi", "temperature"],
            format="npy",
        ),
        materials=[SimpleNamespace(Plastic=object() if plastic else None)],
    )


def _make_sim_coupled(*, n_nodes: int = 8, dim: int = 3, coupled: bool = False) -> MagicMock:
    """Create a mock sim object with Taichi-like field interface.

    Args:
        coupled: If True, also attaches the shear PF group (``Phi_shear``,
                ``Phi0_shear``, ``dPhi_shear``, ``Force_phi_shear``,
                ``History_shear``).
    """
    sim = MagicMock()

    # Mechanical fields (snapshotted by convergence check)
    for name in [
        "Displacement",
        "Displacement0",
        "Velocity",
        "Velocity0",
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
    ]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Force / dU left as numpy-backed mocks; the mechanical solve mocks the
    # underlying linear solver so we never actually call into Taichi here.
    for name in ["Force", "dU"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Phase-field group (spall driver — always allocated when PF enabled)
    for name in ["Phi", "Phi0", "dPhi", "Force_phi"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros(n_nodes)
        setattr(sim, name, field)

    history = MagicMock()
    history.to_numpy.return_value = np.zeros(n_nodes)
    sim.History = history

    psi_plus = MagicMock()
    psi_plus.to_numpy.return_value = np.zeros(n_nodes)
    sim.Psi_plus = psi_plus

    # Thermal stubs (so _get_field_snapshots and _get_output_fields stay happy
    # even when no thermal operator is registered)
    temp = MagicMock()
    temp.to_numpy.return_value = np.ones(n_nodes) * 300.0
    sim.Temperature = temp

    # Shear PF group (coupled mode only)
    if coupled:
        for name in [
            "Phi_shear",
            "Phi0_shear",
            "dPhi_shear",
            "Force_phi_shear",
        ]:
            field = MagicMock()
            field.to_numpy.return_value = np.zeros(n_nodes)
            setattr(sim, name, field)

        history_shear = MagicMock()
        history_shear.to_numpy.return_value = np.zeros(n_nodes)
        sim.History_shear = history_shear

    sim.Swap = MagicMock()
    sim.update_displacement = MagicMock()
    return sim


def _make_components_coupled(
    sim: MagicMock,
    *,
    has_pf: bool = True,
    has_pf_shear: bool = False,
    has_thermal: bool = False,
) -> SimpleNamespace:
    """Build mock components namespace.

    Args:
        has_pf: Register the ``phase_field`` operator.
        has_pf_shear: Register the ``phase_field_shear`` operator (only
                      meaningful with ``has_pf=True``; mirrors P4-2 coupled
                      operator factory contract).
        has_thermal: Register the ``thermal`` operator.
    """
    mech_op = MagicMock()
    mech_op.sim = sim

    fe_ops: dict[str, Any] = {"mechanical": mech_op}

    if has_pf:
        fe_ops["phase_field"] = MagicMock()
        if has_pf_shear:
            fe_ops["phase_field_shear"] = MagicMock()

    if has_thermal:
        fe_ops["thermal"] = MagicMock()

    return SimpleNamespace(
        fe_operators=fe_ops,
        bc_context=None,
        time_bcs=[MagicMock()],
        solvers=SimpleNamespace(
            linear=MagicMock(),
            nonlinear=MagicMock(),
            damage=MagicMock() if has_pf else None,
            thermal=MagicMock() if has_thermal else None,
        ),
        materials={0: SimpleNamespace(E=210000.0, nu=0.3, rho=7850.0)},
    )


_HELPER_PATCH = "tifem.Sim_managers.strategies.staggered.solve_phase_field"


def _build_coupled_strategy(
    *,
    max_stagger: int = 1,
    stagger_tol: float = 1e-6,
    solver_approach: str = "damage_solver",
    has_thermal: bool = False,
) -> tuple[StaggeredMultiPhysicsStrategy, MagicMock, SimpleNamespace]:
    """Build a coupled-mode strategy already through ``initialize()``."""
    config = _make_config_coupled(
        has_damage=True,
        max_stagger=max_stagger,
        stagger_tol=stagger_tol,
        coupled_pf=True,
        solver_approach=solver_approach,
        has_thermal=has_thermal,
    )
    sim = _make_sim_coupled(coupled=True)
    comp = _make_components_coupled(sim, has_pf=True, has_pf_shear=True, has_thermal=has_thermal)
    strategy = StaggeredMultiPhysicsStrategy(config, comp)
    strategy.initialize()
    assert strategy._coupled_pf is True
    return strategy, sim, comp


def _build_single_strategy(
    *,
    has_pf: bool = True,
    max_stagger: int = 1,
    stagger_tol: float = 1e-6,
    solver_approach: str = "damage_solver",
) -> tuple[StaggeredMultiPhysicsStrategy, MagicMock, SimpleNamespace]:
    """Build a single-mode strategy already through ``initialize()``."""
    config = _make_config_coupled(
        has_damage=has_pf,
        max_stagger=max_stagger,
        stagger_tol=stagger_tol,
        coupled_pf=False,
        solver_approach=solver_approach,
    )
    sim = _make_sim_coupled(coupled=False)
    comp = _make_components_coupled(sim, has_pf=has_pf, has_pf_shear=False)
    strategy = StaggeredMultiPhysicsStrategy(config, comp)
    strategy.initialize()
    assert strategy._coupled_pf is False
    return strategy, sim, comp


class TestStaggeredCoupled:
    """Coupled stagger in StaggeredMultiPhysicsStrategy."""

    def test_coupled_initialize_creates_two_pff_sub_solvers(self):
        """``initialize()`` builds ``_pff_sub_spall`` AND ``_pff_sub_shear`` with distinct ``FieldTriplet`` bindings under coupled config."""
        strategy, _sim, comp = _build_coupled_strategy()
        assert strategy._pff_sub_spall is not None
        assert strategy._pff_sub_shear is not None
        # Distinct FieldTriplets (spall vs shear) on the two instances.
        assert strategy._pff_sub_spall.fields is SPALL
        assert strategy._pff_sub_shear.fields is SHEAR
        # Each sub-solver is bound to the matching operator from the factory.
        assert strategy._pff_sub_spall._operator is comp.fe_operators["phase_field"]
        assert strategy._pff_sub_shear._operator is comp.fe_operators["phase_field_shear"]

    def test_single_mode_initialize_creates_only_one_pff_sub_solver(self):
        """Single mode: ``_pff_sub_shear`` is ``None``."""
        strategy, _sim, _comp = _build_single_strategy()
        assert strategy._pff_sub_shear is None
        # The spall sub-solver is also unallocated in single mode (the
        # legacy helper path is still the byte-identical driver).
        assert strategy._pff_sub_spall is None

    def test_coupled_step_calls_spall_then_shear_pff_sub_solver(self):
        """Per stagger iter the two sub-solvers fire in spall→shear order."""
        strategy, _sim, _comp = _build_coupled_strategy(max_stagger=1)
        order: list[str] = []

        def _spall_step(_t: float, _dt: float):
            order.append("spall")
            return SimpleNamespace(
                converged=True, iterations=1, residual_norm=0.0, field_change=0.0
            )

        def _shear_step(_t: float, _dt: float):
            order.append("shear")
            return SimpleNamespace(
                converged=True, iterations=1, residual_norm=0.0, field_change=0.0
            )

        strategy._pff_sub_spall.step = _spall_step  # type: ignore[assignment]
        strategy._pff_sub_shear.step = _shear_step  # type: ignore[assignment]

        # Stub out the mechanical solve so the test focuses on the PF leg.
        strategy._solve_mechanical = MagicMock()  # type: ignore[assignment]

        strategy._step()

        assert order == ["spall", "shear"]

    def test_coupled_update_history_is_per_field(self):
        """In coupled+history mode the two ``PFFSubSolver._update_history`` calls execute once per stagger iter — first on the spall driver, then on the shear driver — and they address the correct history slots via the bound :class:`FieldTriplet`."""
        strategy, sim, _comp = _build_coupled_strategy(max_stagger=1, solver_approach="history")
        assert strategy._uses_history is True

        # Remove the kernel so the numpy fallback fires for the spall driver
        # (the legacy kernel only addresses the spall pair anyway).
        if hasattr(sim, "Update_History"):
            del sim.Update_History

        # Spy on each sub-solver's _update_history method.
        calls: list[str] = []
        original_spall_update = strategy._pff_sub_spall._update_history
        original_shear_update = strategy._pff_sub_shear._update_history

        def _spy_spall():
            calls.append("spall")
            return original_spall_update()

        def _spy_shear():
            calls.append("shear")
            return original_shear_update()

        strategy._pff_sub_spall._update_history = _spy_spall  # type: ignore[assignment]
        strategy._pff_sub_shear._update_history = _spy_shear  # type: ignore[assignment]

        # Make the sub-solver bodies no-ops after history update so we can
        # observe ordering without touching the constrained solver path.
        strategy._pff_sub_spall._damage_solver_step = MagicMock(  # type: ignore[assignment]
            return_value=SimpleNamespace(
                converged=True, iterations=1, residual_norm=0.0, field_change=0.0
            )
        )
        strategy._pff_sub_shear._damage_solver_step = MagicMock(  # type: ignore[assignment]
            return_value=SimpleNamespace(
                converged=True, iterations=1, residual_norm=0.0, field_change=0.0
            )
        )
        strategy._pff_sub_spall._enforce_irreversibility = MagicMock()  # type: ignore[assignment]
        strategy._pff_sub_shear._enforce_irreversibility = MagicMock()  # type: ignore[assignment]
        strategy._solve_mechanical = MagicMock()  # type: ignore[assignment]

        strategy._step()
        assert calls == ["spall", "shear"]

    def test_combined_max_stagger_convergence_in_coupled_mode(self):
        """Coupled convergence uses ``max(dphi_s, dphi_sh)`` against ``stagger_tol``."""
        strategy, _sim, _comp = _build_coupled_strategy(max_stagger=3, stagger_tol=1e-3)

        n = 8
        phi_small = np.zeros(n)
        phi_above_tol = np.ones(n) * 1e-2  # ||delta|| ~ 0.028 > 1e-3
        zero_disp = np.zeros((n, 3))

        # Case 1: spall converged, shear above tol → NOT converged.
        new_a = {
            "displacement": zero_disp.copy(),
            "phi": phi_small.copy(),
            "phi_shear": phi_above_tol.copy(),
        }
        old_a = {
            "displacement": zero_disp.copy(),
            "phi": phi_small.copy(),
            "phi_shear": phi_small.copy(),
        }
        assert strategy._check_stagger_convergence(new_a, old_a) is False

        # Case 2: spall above tol, shear converged → still NOT converged.
        new_b = {
            "displacement": zero_disp.copy(),
            "phi": phi_above_tol.copy(),
            "phi_shear": phi_small.copy(),
        }
        old_b = {
            "displacement": zero_disp.copy(),
            "phi": phi_small.copy(),
            "phi_shear": phi_small.copy(),
        }
        assert strategy._check_stagger_convergence(new_b, old_b) is False

        # Case 3: both under tol → CONVERGED.
        new_c = {
            "displacement": zero_disp.copy(),
            "phi": phi_small.copy(),
            "phi_shear": phi_small.copy(),
        }
        assert strategy._check_stagger_convergence(new_c, old_a) is True  # both deltas = 0

    def test_coupled_output_emits_phi_spall_phi_shear_history_spall_history_shear(
        self,
    ):
        """Coupled-mode output keys match the spec: ``phi_spall``, ``phi_shear``, ``history_spall``, ``history_shear`` — no ``phi_total`` / ``phi`` / ``phase_field`` alias."""
        strategy, _sim, _comp = _build_coupled_strategy(solver_approach="history")
        fields = strategy._get_output_fields()
        assert "phi_spall" in fields
        assert "phi_shear" in fields
        assert "history_spall" in fields
        assert "history_shear" in fields
        # No legacy aliases.
        assert "phi" not in fields
        assert "phi_total" not in fields
        assert "phase_field" not in fields
        assert "history" not in fields

    def test_single_mode_output_unchanged_emits_phi_phase_field(self):
        """Single-mode output: ``phi`` + ``phase_field`` aliases preserved."""
        strategy, _sim, _comp = _build_single_strategy()
        fields = strategy._get_output_fields()
        assert "phi" in fields
        assert "phase_field" in fields
        # Same underlying data behind both aliases.
        assert fields["phi"] is fields["phase_field"]
        # No coupled-mode keys.
        assert "phi_spall" not in fields
        assert "phi_shear" not in fields

    def test_initialize_logs_coupled_stagger_config_line(self, caplog):
        """``initialize()`` emits a log line with ``coupled=`` and ``max_stagger=`` / ``stagger_tol=`` for diagnostics."""
        with caplog.at_level(logging.INFO, logger="tifem.Sim_managers.strategies.staggered"):
            _build_coupled_strategy(max_stagger=4, stagger_tol=2.5e-4)

        text = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "coupled=True" in text
        assert "max_stagger=4" in text
        # tol formatted scientific: 2.50e-04
        assert "stagger_tol=2.50e-04" in text


class TestStaggeredSingleModeRegression:
    """Verify single-mode staggered behavior unchanged by."""

    def test_single_mode_step_drives_legacy_solve_phase_field(self):
        """Single-mode ``_step()`` calls ``solve_phase_field`` once per stagger iter (the legacy direct-helper path)."""
        strategy, _sim, _comp = _build_single_strategy(max_stagger=1, stagger_tol=1e-3)
        strategy._solve_mechanical = MagicMock()  # type: ignore[assignment]
        with patch(_HELPER_PATCH, return_value=0.0) as mock_solve:
            strategy._step()
        # Single solve call (single-driver path).
        assert mock_solve.call_count == 1
        # Default field tag is SPALL.
        assert mock_solve.call_args.kwargs.get("fields") is SPALL

    def test_single_mode_convergence_check_ignores_phi_shear(self):
        """Single mode: ``_get_field_snapshots`` does not produce a ``phi_shear`` key, so convergence depends on ``phi`` only."""
        strategy, _sim, _comp = _build_single_strategy()
        snap = strategy._get_field_snapshots()
        assert "phi" in snap
        assert "phi_shear" not in snap


class TestPerFieldIrreversibilityAndHistory:
    """Verify per-field enforcement of irreversibility / history."""

    @staticmethod
    def _scalar_field(values):
        import taichi as ti

        field = ti.field(dtype=ti.f64, shape=(len(values),))
        field.from_numpy(np.asarray(values, dtype=np.float64))
        return field

    def test_enforce_irreversibility_spall_uses_phi_phi0(self):
        """``_enforce_irreversibility(SPALL)`` operates on Phi vs Phi0."""
        strategy, sim, _comp = _build_coupled_strategy()
        if hasattr(sim, "Enforce_Phi_Irreversibility"):
            del sim.Enforce_Phi_Irreversibility  # force fallback path

        sim.Phi = self._scalar_field([0.3, 0.1, 0.8])
        sim.Phi0 = self._scalar_field([0.5, 0.0, 0.7])
        sim.Phi_shear = self._scalar_field([0.2, 0.4, 0.1])
        sim.Phi0_shear = self._scalar_field([0.3, 0.3, 0.2])

        strategy._enforce_irreversibility(SPALL)

        np.testing.assert_array_equal(sim.Phi.to_numpy(), [0.5, 0.1, 0.8])
        # The shear pair is not touched.
        np.testing.assert_array_equal(sim.Phi_shear.to_numpy(), [0.2, 0.4, 0.1])

    def test_enforce_irreversibility_shear_uses_phi_shear_phi0_shear(self):
        """``_enforce_irreversibility(SHEAR)`` operates on Phi_shear vs Phi0_shear."""
        strategy, sim, _comp = _build_coupled_strategy()

        sim.Phi = self._scalar_field([0.3, 0.1, 0.8])
        sim.Phi0 = self._scalar_field([0.5, 0.0, 0.7])
        sim.Phi_shear = self._scalar_field([0.2, 0.4, 0.1])
        sim.Phi0_shear = self._scalar_field([0.3, 0.3, 0.2])

        strategy._enforce_irreversibility(SHEAR)

        np.testing.assert_array_equal(sim.Phi_shear.to_numpy(), [0.3, 0.4, 0.2])
        # The spall pair is not touched.
        np.testing.assert_array_equal(sim.Phi.to_numpy(), [0.3, 0.1, 0.8])

    def test_update_history_spall_runs_the_spall_operator_kernel(self):
        """``_update_history(SPALL)`` runs the spall PF operator's device history update only."""
        strategy, _sim, comp = _build_coupled_strategy(solver_approach="history")
        assert strategy._uses_history is True

        strategy._update_history(SPALL)

        comp.fe_operators["phase_field"].update_history.assert_called_once_with()
        comp.fe_operators["phase_field_shear"].update_history.assert_not_called()

    def test_update_history_shear_runs_the_shear_operator_kernel(self):
        """``_update_history(SHEAR)`` runs the shear PF operator's device history update only."""
        strategy, _sim, comp = _build_coupled_strategy(solver_approach="history")

        strategy._update_history(SHEAR)

        comp.fe_operators["phase_field_shear"].update_history.assert_called_once_with()
        comp.fe_operators["phase_field"].update_history.assert_not_called()

    def test_update_history_skipped_when_uses_history_false(self):
        """When ``_uses_history`` is False, ``_update_history`` is a no-op."""
        strategy, sim, _comp = _build_coupled_strategy(solver_approach="damage_solver")
        assert strategy._uses_history is False

        # No kernel → numpy fallback path; should still no-op.
        if hasattr(sim, "Update_History"):
            del sim.Update_History
        sim.History.from_numpy.reset_mock()
        sim.History_shear.from_numpy.reset_mock()

        strategy._update_history(SPALL)
        strategy._update_history(SHEAR)

        sim.History.from_numpy.assert_not_called()
        sim.History_shear.from_numpy.assert_not_called()


class TestCoupledRealCompile:
    """Integration tests with real Taichi compilation (minimal scope)."""

    def test_coupled_real_compile_history_solver_history_and_history_shear_diverge(
        self,
    ):
        """Under solver_approach='history' + coupled, ``History`` and ``History_shear`` evolve independently when their PsiPlus drivers differ."""
        ti = pytest.importorskip("taichi")
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        n_nodes = 4
        dim = 3

        sim = MagicMock()
        # Mechanical fields stay numpy-mocked (mechanical solve mocked out).
        for name in [
            "Displacement",
            "Displacement0",
            "Velocity",
            "Velocity0",
            "Stress",
            "Stress0",
            "Strain",
            "Strain0",
            "Force",
            "dU",
        ]:
            field = MagicMock()
            field.to_numpy.return_value = np.zeros((n_nodes, dim))
            setattr(sim, name, field)

        def _scalar_field():
            return ti.field(dtype=ti.f64, shape=(n_nodes,))

        sim.Phi = _scalar_field()
        sim.Phi0 = _scalar_field()
        sim.dPhi = _scalar_field()
        sim.Force_phi = _scalar_field()
        sim.History = _scalar_field()
        sim.Phi_shear = _scalar_field()
        sim.Phi0_shear = _scalar_field()
        sim.dPhi_shear = _scalar_field()
        sim.Force_phi_shear = _scalar_field()
        sim.History_shear = _scalar_field()
        # PsiPlus is the driver consumed by PFFSubSolver._update_history's
        # numpy fallback (the operator-driven update_history is absent on
        # the mock op below, so the fallback is exercised).
        sim.PsiPlus = _scalar_field()

        # Seed PsiPlus to a positive value; History / History_shear start at
        # zero so the max() update raises both to the same psi value, but
        # then we manually perturb History_shear post-step to verify the
        # two fields can carry distinct trajectories.
        sim.PsiPlus.from_numpy(np.array([0.4, 0.5, 0.6, 0.7], dtype=np.float64))

        # Update_History kernel intentionally absent so the per-driver
        # numpy fallback in PFFSubSolver._update_history fires.
        sim.update_displacement = MagicMock()
        sim.Swap = MagicMock()

        config = _make_config_coupled(
            has_damage=True,
            max_stagger=1,
            stagger_tol=1e-3,
            coupled_pf=True,
            solver_approach="history",
        )
        comp = _make_components_coupled(sim, has_pf=True, has_pf_shear=True)
        # Damage solver mocked to a no-op linear path; the constrained
        # solve is exercised in manager/test_sub_solvers.py.
        comp.solvers.damage = None

        # Stub the mechanical solve to bypass the constrained linear path
        # which expects a real bc_context / Taichi-backed Force.
        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()
        strategy._solve_mechanical = MagicMock()  # type: ignore[assignment]

        assert strategy._coupled_pf is True
        assert strategy._pff_sub_spall is not None
        assert strategy._pff_sub_shear is not None

        # Drive History_shear to a distinct value post-construction so we
        # can prove the two fields evolve independently (the spall driver
        # leaves Phi/History untouched in this no-op damage_solver path).
        sim.History_shear.from_numpy(np.array([1.5, 1.5, 1.5, 1.5], dtype=np.float64))

        # Run one step (mechanical mocked, PF solves are no-ops because
        # damage_solver=None, so this just exercises the wiring).
        result = strategy._step()
        assert isinstance(result, StepResult)

        # History fields remain distinct.
        h = sim.History.to_numpy()
        h_sh = sim.History_shear.to_numpy()
        assert float(np.max(np.abs(h - h_sh))) > 1e-6

    def test_coupled_real_compile_damage_solver_two_solves_no_history(self):
        """Under solver_approach='damage_solver' + coupled, two damage solves per stagger iter, and History (per allocator gating) is not consumed (``_uses_history`` is False)."""
        ti = pytest.importorskip("taichi")
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        n_nodes = 4
        dim = 3

        sim = MagicMock()
        for name in [
            "Displacement",
            "Displacement0",
            "Velocity",
            "Velocity0",
            "Stress",
            "Stress0",
            "Strain",
            "Strain0",
            "Force",
            "dU",
        ]:
            field = MagicMock()
            field.to_numpy.return_value = np.zeros((n_nodes, dim))
            setattr(sim, name, field)

        def _scalar_field():
            return ti.field(dtype=ti.f64, shape=(n_nodes,))

        sim.Phi = _scalar_field()
        sim.Phi0 = _scalar_field()
        sim.dPhi = _scalar_field()
        sim.Force_phi = _scalar_field()
        sim.Phi_shear = _scalar_field()
        sim.Phi0_shear = _scalar_field()
        sim.dPhi_shear = _scalar_field()
        sim.Force_phi_shear = _scalar_field()
        # damage_solver mode does NOT allocate History — leave the attr off
        # entirely so the per-driver gating in PFFSubSolver._update_history
        # short-circuits before any to_numpy call.
        sim.update_displacement = MagicMock()
        sim.Swap = MagicMock()

        config = _make_config_coupled(
            has_damage=True,
            max_stagger=1,
            stagger_tol=1e-3,
            coupled_pf=True,
            solver_approach="damage_solver",
        )
        comp = _make_components_coupled(sim, has_pf=True, has_pf_shear=True)

        # Bind a damage solver that counts solve() calls.
        damage_solver = MagicMock()
        damage_solver.set_operator = MagicMock()
        damage_solver.set_rhs = MagicMock()
        damage_solver.copy = MagicMock(side_effect=lambda dst, src: None)
        damage_solver.scale = MagicMock(side_effect=lambda x, s: None)
        damage_solver.solve = MagicMock(return_value={"converged": True, "iterations": 1})
        comp.solvers.damage = damage_solver

        strategy = StaggeredMultiPhysicsStrategy(config, comp)
        strategy.initialize()
        strategy._solve_mechanical = MagicMock()  # type: ignore[assignment]
        assert strategy._uses_history is False

        # Confirm the PFFSubSolver instances see ``uses_history=False`` so
        # their ``_update_history`` short-circuits.
        assert strategy._pff_sub_spall.uses_history is False
        assert strategy._pff_sub_shear.uses_history is False

        strategy._step()

        # Two solves per stagger iter (one per driver).
        assert damage_solver.solve.call_count == 2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_config_conv(
    *,
    n_steps: int = 10,
    total: float = 1.0,
    max_stagger: int = 5,
    stagger_tol: float = 1e-6,
    thermal_tol: float = 1e-5,
    n_phi_skip: int = 1,
    n_T_skip: int = 1,
    has_damage: bool = True,
    has_thermal: bool = True,
) -> SimpleNamespace:
    """Build config with multi-physics tolerances."""
    dt_val = total / max(n_steps, 1)

    damage_solver = None
    if has_damage:
        damage_solver = SimpleNamespace(
            max_stagger=max_stagger,
            stagger_tol=stagger_tol,
        )

    thermal_solver = None
    if has_thermal:
        thermal_solver = SimpleNamespace(
            type="implicit",
            rtol=1e-8,
            stagger_tol=thermal_tol,
        )

    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=total,
                dt=dt_val,
                n_steps=n_steps,
                adaptive=False,
            ),
            mechanical=SimpleNamespace(type="newton_krylov"),
            damage=damage_solver,
            thermal=thermal_solver,
            n_phi_skip=n_phi_skip,
            n_T_skip=n_T_skip,
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(enabled=True, analysis_type="quasi_static"),
            damage=SimpleNamespace(enabled=True, model="phase_field") if has_damage else None,
            thermal=SimpleNamespace(enabled=True) if has_thermal else None,
        ),
        output=SimpleNamespace(
            directory="/tmp/test_stagger_503",
            frequency=100,
            fields=["displacement", "phi", "temperature"]
            if (has_damage and has_thermal)
            else ["displacement"],
            format="npy",
        ),
    )


def _make_sim_conv(*, n_nodes: int = 8, dim: int = 3) -> MagicMock:
    """Create a mock sim with multi-physics fields."""
    sim = MagicMock()

    # Mechanical fields
    for name in [
        "Displacement",
        "Displacement0",
        "Velocity",
        "Velocity0",
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
    ]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Force and dU
    force = MagicMock()
    force.to_numpy.return_value = np.zeros((n_nodes, dim))
    sim.Force = force

    du = MagicMock()
    du.to_numpy.return_value = np.zeros((n_nodes, dim))
    sim.dU = du

    # Phase-field fields
    phi = MagicMock()
    phi.to_numpy.return_value = np.zeros(n_nodes)
    sim.Phi = phi

    phi0 = MagicMock()
    phi0.to_numpy.return_value = np.zeros(n_nodes)
    sim.Phi0 = phi0

    dphi = MagicMock()
    dphi.to_numpy.return_value = np.zeros(n_nodes)
    sim.dPhi = dphi

    sim.Force_phi = MagicMock()

    # History
    history = MagicMock()
    history.to_numpy.return_value = np.zeros(n_nodes)
    sim.History = history

    psi_plus = MagicMock()
    psi_plus.to_numpy.return_value = np.zeros(n_nodes)
    sim.Psi_plus = psi_plus

    # Thermal fields
    temp = MagicMock()
    temp.to_numpy.return_value = np.ones(n_nodes) * 300.0
    sim.Temperature = temp

    temp0 = MagicMock()
    temp0.to_numpy.return_value = np.ones(n_nodes) * 300.0
    sim.Temperature0 = temp0

    dT = MagicMock()
    dT.to_numpy.return_value = np.zeros(n_nodes)
    sim.dT = dT

    sim.Force_T = MagicMock()

    # Swap kernel
    sim.Swap = MagicMock()

    # update_displacement kernel
    sim.update_displacement = MagicMock()

    return sim


def _make_components_conv(
    sim: MagicMock,
    *,
    has_pf: bool = True,
    has_thermal: bool = True,
) -> SimpleNamespace:
    """Build mock components namespace."""
    mech_op = MagicMock()
    mech_op.sim = sim

    fe_ops = {"mechanical": mech_op}

    pf_op = MagicMock() if has_pf else None
    if pf_op:
        fe_ops["phase_field"] = pf_op

    thermal_op = MagicMock() if has_thermal else None
    if thermal_op:
        fe_ops["thermal"] = thermal_op

    return SimpleNamespace(
        fe_operators=fe_ops,
        bc_context=SimpleNamespace(
            constraints=None,
            field_constraints={},
            get_constraints=lambda _field: None,
        ),
        time_bcs=[MagicMock()],
        solvers=SimpleNamespace(
            linear=MagicMock(),
            nonlinear=MagicMock(),
            damage=MagicMock() if has_pf else None,
            thermal=MagicMock() if has_thermal else None,
        ),
    )


def _build_strategy(
    *,
    has_pf: bool = True,
    has_thermal: bool = True,
    has_damage: bool = True,
    stagger_tol: float = 1e-6,
    thermal_tol: float = 1e-5,
    max_stagger: int = 5,
) -> tuple[StaggeredMultiPhysicsStrategy, MagicMock]:
    """Build an initialized strategy with a mock sim."""
    config = _make_config_conv(
        has_damage=has_damage and has_pf,
        has_thermal=has_thermal,
        stagger_tol=stagger_tol,
        thermal_tol=thermal_tol,
        max_stagger=max_stagger,
    )
    sim = _make_sim_conv()
    if not has_pf:
        del sim.Phi
        del sim.Phi0
        del sim.dPhi
    comp = _make_components_conv(sim, has_pf=has_pf, has_thermal=has_thermal)
    strategy = StaggeredMultiPhysicsStrategy(config, comp)
    strategy.initialize()
    return strategy, sim


# ---------------------------------------------------------------------------
# Test case 1: Convergence requires all active fields to converge
# ---------------------------------------------------------------------------
class TestMultiFieldConvergence:
    """Convergence checks all active physics field residuals."""

    def test_convergence_requires_phi_and_mechanical_both_converged(self):
        """Stagger must check mechanical AND phase-field residuals."""
        strategy, _sim = _build_strategy(has_pf=True, has_thermal=False)

        n = 8
        disp_converged = np.zeros((n, 3))
        phi_converged = np.zeros(n)

        # Both converged: should return True
        new_snap = {"displacement": disp_converged, "phi": phi_converged}
        old_snap = {"displacement": disp_converged.copy(), "phi": phi_converged.copy()}
        assert strategy._check_stagger_convergence(new_snap, old_snap) is True

        # Phi NOT converged (large change), mech converged: should return False
        phi_changed = np.ones(n) * 0.5
        new_snap_phi_bad = {"displacement": disp_converged, "phi": phi_changed}
        assert strategy._check_stagger_convergence(new_snap_phi_bad, old_snap) is False

        # Mech NOT converged (large change), phi converged: should return False
        disp_changed = np.ones((n, 3)) * 10.0
        new_snap_mech_bad = {"displacement": disp_changed, "phi": phi_converged}
        assert strategy._check_stagger_convergence(new_snap_mech_bad, old_snap) is False

    def test_convergence_requires_thermal_and_mechanical_both_converged(self):
        """Stagger must check mechanical AND thermal residuals."""
        strategy, _sim = _build_strategy(has_pf=False, has_thermal=True)

        n = 8
        disp = np.zeros((n, 3))
        temp = np.ones(n) * 300.0

        # Both converged
        new_snap = {"displacement": disp, "temperature": temp}
        old_snap = {"displacement": disp.copy(), "temperature": temp.copy()}
        assert strategy._check_stagger_convergence(new_snap, old_snap) is True

        # Thermal NOT converged
        temp_changed = temp + 50.0
        new_snap_t_bad = {"displacement": disp, "temperature": temp_changed}
        assert strategy._check_stagger_convergence(new_snap_t_bad, old_snap) is False

        # Mech NOT converged
        disp_changed = np.ones((n, 3)) * 10.0
        new_snap_m_bad = {"displacement": disp_changed, "temperature": temp}
        assert strategy._check_stagger_convergence(new_snap_m_bad, old_snap) is False

    def test_convergence_requires_all_three_fields_converged(self):
        """Stagger must check mechanical, thermal, AND phase-field residuals."""
        strategy, _sim = _build_strategy(has_pf=True, has_thermal=True)

        n = 8
        disp = np.zeros((n, 3))
        phi = np.zeros(n)
        temp = np.ones(n) * 300.0

        old_snap = {
            "displacement": disp.copy(),
            "phi": phi.copy(),
            "temperature": temp.copy(),
        }

        # All converged
        new_snap_ok = {"displacement": disp, "phi": phi, "temperature": temp}
        assert strategy._check_stagger_convergence(new_snap_ok, old_snap) is True

        # Only phi not converged
        new_snap_phi_bad = {
            "displacement": disp,
            "phi": np.ones(n) * 0.5,
            "temperature": temp,
        }
        assert strategy._check_stagger_convergence(new_snap_phi_bad, old_snap) is False

        # Only thermal not converged
        new_snap_t_bad = {
            "displacement": disp,
            "phi": phi,
            "temperature": temp + 100.0,
        }
        assert strategy._check_stagger_convergence(new_snap_t_bad, old_snap) is False

        # Only mech not converged
        new_snap_m_bad = {
            "displacement": np.ones((n, 3)) * 10.0,
            "phi": phi,
            "temperature": temp,
        }
        assert strategy._check_stagger_convergence(new_snap_m_bad, old_snap) is False

    def test_each_field_uses_own_tolerance(self):
        """Each physics field is checked against its own tolerance."""
        # Use very different tolerances to distinguish them
        phi_tol = 1e-3
        thermal_tol = 1e-1

        strategy, _sim = _build_strategy(
            has_pf=True,
            has_thermal=True,
            stagger_tol=phi_tol,  # phi + mech fallback
            thermal_tol=thermal_tol,
        )

        n = 8
        disp = np.zeros((n, 3))
        phi = np.zeros(n)
        temp = np.ones(n) * 300.0
        old_snap = {
            "displacement": disp.copy(),
            "phi": phi.copy(),
            "temperature": temp.copy(),
        }

        # Relative thermal change ~0.049 (below thermal_tol=0.1 but above phi_tol=1e-3)
        # Should converge because thermal uses its own tolerance
        temp_small_change = temp.copy()
        temp_small_change[0] += 0.05 * np.linalg.norm(temp)
        new_snap = {"displacement": disp, "phi": phi, "temperature": temp_small_change}
        assert strategy._check_stagger_convergence(new_snap, old_snap) is True

        # Phi change = 0.01 (above phi_tol=1e-3)
        # Should NOT converge because phi uses its own stricter tolerance
        phi_small_change = phi.copy()
        phi_small_change[0] += 0.01
        new_snap_phi = {
            "displacement": disp,
            "phi": phi_small_change,
            "temperature": temp,
        }
        assert strategy._check_stagger_convergence(new_snap_phi, old_snap) is False


# ---------------------------------------------------------------------------
# Test case 2: Single-field convergence does not prematurely terminate
# ---------------------------------------------------------------------------
class TestSingleFieldConvergenceDoesNotTerminate:
    """One converged field doesn't terminate stagger loop prematurely."""

    def test_phi_converged_but_thermal_not_continues_iteration(self):
        """Phase-field converged while thermal has not -> continue stagger loop."""
        strategy, _sim = _build_strategy(has_pf=True, has_thermal=True)

        n = 8
        disp = np.zeros((n, 3))
        phi = np.zeros(n)
        temp = np.ones(n) * 300.0

        old_snap = {
            "displacement": disp.copy(),
            "phi": phi.copy(),
            "temperature": temp.copy(),
        }

        # Phi identical (converged), thermal changed (not converged)
        new_snap = {
            "displacement": disp,
            "phi": phi,
            "temperature": temp + 100.0,
        }
        result = strategy._check_stagger_convergence(new_snap, old_snap)
        assert result is False

    def test_mechanical_converged_but_phi_not_continues_iteration(self):
        """Mechanical converged while phase-field has not -> continue iteration."""
        strategy, _sim = _build_strategy(has_pf=True, has_thermal=False)

        n = 8
        disp = np.zeros((n, 3))
        phi = np.zeros(n)

        old_snap = {"displacement": disp.copy(), "phi": phi.copy()}

        # Mechanical identical (converged), phi changed (not converged)
        new_snap = {
            "displacement": disp,
            "phi": np.ones(n) * 0.5,
        }
        result = strategy._check_stagger_convergence(new_snap, old_snap)
        assert result is False


# ---------------------------------------------------------------------------
# Test case 3: _get_field_snapshots captures correct fields
# ---------------------------------------------------------------------------
class TestFieldSnapshots:
    """Verify _get_field_snapshots returns the right fields per config."""

    def test_snapshots_include_displacement_always(self):
        """Displacement is always included when sim has it."""
        strategy, _sim = _build_strategy(has_pf=False, has_thermal=False, has_damage=False)
        snapshots = strategy._get_field_snapshots()
        assert "displacement" in snapshots
        assert snapshots["displacement"].shape == (8, 3)

    def test_snapshots_include_phi_when_pf_active(self):
        """Phi snapshot only included when PF operator is active."""
        strategy_pf, _ = _build_strategy(has_pf=True, has_thermal=False)
        snapshots = strategy_pf._get_field_snapshots()
        assert "phi" in snapshots

        strategy_no_pf, _ = _build_strategy(has_pf=False, has_thermal=False, has_damage=False)
        snapshots_no_pf = strategy_no_pf._get_field_snapshots()
        assert "phi" not in snapshots_no_pf

    def test_snapshots_include_temperature_when_thermal_active(self):
        """Temperature snapshot only included when thermal operator is active."""
        strategy_t, _ = _build_strategy(has_pf=False, has_thermal=True, has_damage=False)
        snapshots = strategy_t._get_field_snapshots()
        assert "temperature" in snapshots

        strategy_no_t, _ = _build_strategy(has_pf=False, has_thermal=False, has_damage=False)
        snapshots_no_t = strategy_no_t._get_field_snapshots()
        assert "temperature" not in snapshots_no_t

    def test_snapshots_are_copies(self):
        """Snapshots must be copies, not references to live fields."""
        strategy, sim = _build_strategy(has_pf=True, has_thermal=True)
        snapshots = strategy._get_field_snapshots()

        # Modify the returned snapshot; original sim field should be unaffected
        orig_phi = sim.Phi.to_numpy().copy()
        snapshots["phi"][:] = 999.0
        # The sim field should still return zeros
        np.testing.assert_array_equal(sim.Phi.to_numpy(), orig_phi)

    def test_all_three_fields_for_full_coupling(self):
        """Full thermo-mechanical-damage coupling has all three fields."""
        strategy, _ = _build_strategy(has_pf=True, has_thermal=True)
        snapshots = strategy._get_field_snapshots()
        assert set(snapshots.keys()) == {"displacement", "phi", "temperature"}


# ---------------------------------------------------------------------------
# Test case 4: Convergence logging
# ---------------------------------------------------------------------------
class TestConvergenceLogging:
    """Convergence check emits per-field debug logging."""

    def test_logging_includes_field_name_and_status(self, caplog):
        """Log messages include field name, norm, tolerance, and status."""
        import logging

        strategy, _ = _build_strategy(has_pf=True, has_thermal=True)

        n = 8
        disp = np.zeros((n, 3))
        phi = np.zeros(n)
        temp = np.ones(n) * 300.0
        old_snap = {
            "displacement": disp.copy(),
            "phi": phi.copy(),
            "temperature": temp.copy(),
        }

        # Make phi not converged, others converged
        new_snap = {
            "displacement": disp,
            "phi": np.ones(n) * 0.5,
            "temperature": temp,
        }

        with caplog.at_level(logging.DEBUG, logger="tifem.Sim_managers.strategies.staggered"):
            strategy._check_stagger_convergence(new_snap, old_snap)

        log_text = caplog.text
        assert "displacement" in log_text
        assert "phi" in log_text
        assert "temperature" in log_text
        assert "CONVERGED" in log_text
        assert "NOT converged" in log_text


# ---------------------------------------------------------------------------
# Test case 5: Mechanical-only simulation
# ---------------------------------------------------------------------------
class TestMechanicalOnlySimulation:
    """Mechanical-only (no PF, no thermal) works correctly."""

    def test_mechanical_only_converges_with_zero_change(self):
        """With only mechanical field, zero change converges."""
        strategy, _ = _build_strategy(has_pf=False, has_thermal=False, has_damage=False)

        n = 8
        disp = np.zeros((n, 3))
        new_snap = {"displacement": disp}
        old_snap = {"displacement": disp.copy()}
        assert strategy._check_stagger_convergence(new_snap, old_snap) is True

    def test_mechanical_only_large_change_not_converged(self):
        """With only mechanical field, large displacement change does not converge."""
        strategy, _ = _build_strategy(has_pf=False, has_thermal=False, has_damage=False)

        n = 8
        old_snap = {"displacement": np.zeros((n, 3))}
        new_snap = {"displacement": np.ones((n, 3)) * 10.0}
        assert strategy._check_stagger_convergence(new_snap, old_snap) is False


# ---------------------------------------------------------------------------
# Test case 6: Per-field tolerance initialization
# ---------------------------------------------------------------------------
class TestToleranceInitialization:
    """Per-field tolerances are correctly read from config."""

    def test_phi_tolerance_from_damage_config(self):
        """Phi tolerance comes from damage solver stagger_tol."""
        strategy, _ = _build_strategy(stagger_tol=1e-4)
        assert strategy._stagger_tol == pytest.approx(1e-4)

    def test_thermal_tolerance_from_thermal_config(self):
        """Thermal tolerance comes from solver.thermal.stagger_tol, not the linear rtol."""
        strategy, _ = _build_strategy(thermal_tol=1e-3)
        assert strategy._thermal_tol == pytest.approx(1e-3)

    def test_mech_tolerance_is_independent_of_the_damage_tolerance(self):
        """Without solver.mechanical.stagger_tol the displacement check uses 1e-6, not phi's."""
        strategy, _ = _build_strategy(stagger_tol=1e-4)
        assert strategy._mech_tol == pytest.approx(1e-6)

    def test_mech_tolerance_from_mechanical_config(self):
        """Displacement tolerance comes from solver.mechanical.stagger_tol."""
        config = _make_config_conv(stagger_tol=1e-4)
        config.solver.mechanical.stagger_tol = 3e-9
        strategy = StaggeredMultiPhysicsStrategy(
            config, _make_components_conv(_make_sim_conv(), has_pf=True, has_thermal=True)
        )
        strategy.initialize()
        assert strategy._mech_tol == pytest.approx(3e-9)
        assert strategy._stagger_tol == pytest.approx(1e-4)
