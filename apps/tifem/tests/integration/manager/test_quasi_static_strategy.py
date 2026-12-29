"""``QuasiStaticStrategy`` on mocked sims: Newton loop, PF stagger and output, single and coupled.

dt from the time block, Newton convergence/divergence, BCs and archive only on converged steps,
solver diagnostics, per-field irreversibility and history, coupled spall/shear stagger with
max(dphi) convergence, output aliases and one real-compile coupled step.
"""

from __future__ import annotations

import csv
import gc
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tifem.Sim_managers.strategies._pf_helper import SHEAR, SPALL
from tifem.Sim_managers.strategies.base import StepResult
from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_config(
    *,
    n_steps: int = 10,
    total: float = 1.0,
    max_newton: int = 50,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    damage_enabled: bool = False,
    max_stagger: int = 3,
    stagger_tol: float = 1e-6,
    plastic: bool = False,
) -> SimpleNamespace:
    """Build a minimal config namespace mimicking SimConfig."""
    damage = None
    damage_solver = None
    if damage_enabled:
        # Mirror the real ``DamageConfig`` schema defaults: the field allocator
        # (``compute_required_fields``) reads ``solver_approach`` / ``pf_type`` /
        # ``initial_damage`` directly, and every production phase-field config
        # carries them (Pydantic defaults). Omitting them here makes the mock
        # under-specified and raises AttributeError in the allocator (issue #443).
        damage = SimpleNamespace(
            enabled=True,
            model="phase_field",
            coupling="staggered",
            solver_approach="history",
            pf_type=None,
            initial_damage=None,
        )
        damage_solver = SimpleNamespace(
            max_stagger=max_stagger,
            stagger_tol=stagger_tol,
        )

    dt_val = total / max(n_steps, 1) if n_steps is not None else total / 100

    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=total,
                dt=dt_val,
                n_steps=n_steps,
                adaptive=False,
            ),
            mechanical=SimpleNamespace(
                type="newton_krylov",
                maxiter=max_newton,
                rtol=rtol,
                atol=atol,
            ),
            damage=damage_solver,
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(
                enabled=True,
                analysis_type="quasi_static",
            ),
            damage=damage,
            thermal=None,
        ),
        output=SimpleNamespace(
            directory="/tmp/test_qs",
            frequency=100,
            fields=["displacement"],
            format="npy",
        ),
        materials=[SimpleNamespace(Plastic=object() if plastic else None)],
    )


def _make_sim(*, dim: int = 3, n_nodes: int = 8) -> MagicMock:
    """Create a mock sim object with Taichi-like field interface."""
    sim = MagicMock()

    # Force field: returns small residual (converged on first iter)
    force_data = np.zeros((n_nodes, dim))
    force_field = MagicMock()
    force_field.to_numpy.return_value = force_data
    sim.Force = force_field

    # dU field
    du_data = np.zeros((n_nodes, dim))
    du_field = MagicMock()
    du_field.to_numpy.return_value = du_data
    sim.dU = du_field

    # Displacement field
    disp_data = np.zeros((n_nodes, dim))
    disp_field = MagicMock()
    disp_field.to_numpy.return_value = disp_data
    sim.Displacement = disp_field

    # Displacement0, Stress, Stress0, Strain, Strain0
    for name in ["Displacement0", "Stress", "Stress0", "Strain", "Strain0"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Swap kernel
    sim.Swap = MagicMock()

    # update_displacement kernel
    sim.update_displacement = MagicMock()

    return sim


def _make_components(
    sim: MagicMock,
    *,
    has_pf: bool = False,
) -> SimpleNamespace:
    """Build mock components namespace."""
    mech_op = MagicMock()
    mech_op.sim = sim

    fe_ops = {"mechanical": mech_op}

    pf_op = None
    if has_pf:
        pf_op = MagicMock()
        fe_ops["phase_field"] = pf_op

    linear_solver = MagicMock()
    nonlinear_solver = MagicMock()

    return SimpleNamespace(
        fe_operators=fe_ops,
        bc_context=SimpleNamespace(),
        time_bcs=[MagicMock()],
        solvers=SimpleNamespace(
            linear=linear_solver,
            nonlinear=nonlinear_solver,
            damage=MagicMock() if has_pf else None,
        ),
        materials={0: SimpleNamespace(E=210000.0, nu=0.3, rho=7850.0)},
    )


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------
class TestQuasiStaticInit:
    def test_dt_from_n_steps(self):
        config = _make_config(n_steps=20, total=2.0)
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()
        assert strategy.dt == pytest.approx(0.1, abs=1e-12)

    def test_dt_from_dt_field(self):
        config = _make_config(n_steps=None, total=1.0)
        config.solver.time.n_steps = None
        config.solver.time.dt = 0.05
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()
        assert strategy.dt == pytest.approx(0.05)

    def test_dt_fallback(self):
        config = _make_config(n_steps=None, total=5.0)
        config.solver.time.n_steps = None
        config.solver.time.dt = "auto"
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()
        assert strategy.dt == pytest.approx(0.05)  # total/100


# ---------------------------------------------------------------------------
# Newton-Raphson iteration
# ---------------------------------------------------------------------------
class TestNewtonSolve:
    def test_converges_first_iter_zero_residual(self):
        """Zero residual → converged in zero iterations, without calling the solver."""
        config = _make_config(atol=1e-10)
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        converged, iters, r_norm = strategy._newton_solve()
        assert converged is True
        assert iters == 0
        comp.solvers.nonlinear.solve.assert_not_called()
        assert r_norm < 1e-10

    def test_converges_relative_tolerance(self):
        """Residual drops below rtol after a few iterations."""
        config = _make_config(rtol=0.1, atol=0.0, max_newton=10)
        sim = _make_sim()

        # Simulate decreasing residual across iterations
        residuals = [np.full((8, 3), 10.0)]  # iter 0: r0=~138
        residuals.append(np.full((8, 3), 1.0))  # iter 1: r=~13.8 → ratio 0.1
        residuals.append(np.full((8, 3), 0.01))  # iter 2: r=~0.138
        call_count = [0]

        def side_effect():
            idx = min(call_count[0], len(residuals) - 1)
            call_count[0] += 1
            return residuals[idx]

        sim.Force.to_numpy.side_effect = side_effect

        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        converged, iters, _ = strategy._newton_solve()
        assert converged is True
        assert iters <= 3

    def test_diverges_max_iters(self):
        """Non-decreasing residual → max iterations reached."""
        config = _make_config(rtol=1e-15, atol=1e-15, max_newton=3)
        sim = _make_sim()
        # Force always returns large residual
        sim.Force.to_numpy.return_value = np.full((8, 3), 100.0)

        comp = _make_components(sim)
        comp.solvers.nonlinear.solve.return_value = {
            "status": "max_iters",
            "iters": 3,
            "F_norm": float(np.linalg.norm(np.full((8, 3), 100.0).ravel())),
        }
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        converged, iters, r_norm = strategy._newton_solve()
        assert converged is False
        assert iters == 3
        assert r_norm > 0

    def test_calls_operator_methods(self):
        """Each Newton iter calls update_operator, assemble_residual, solve."""
        config = _make_config(max_newton=5, atol=1e-10)
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        strategy._newton_solve()

        # Should call update_operator and assemble_residual at least once
        comp.fe_operators["mechanical"].update_operator.assert_called()
        comp.fe_operators["mechanical"].assemble_residual.assert_called()


# ---------------------------------------------------------------------------
# Single step
# ---------------------------------------------------------------------------
class TestQuasiStaticStep:
    def test_step_returns_step_result(self):
        config = _make_config(n_steps=5, total=1.0)
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert isinstance(result, StepResult)
        assert result.step == 1
        assert result.converged is True

    def test_step_calls_bcs(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        strategy._step()
        comp.time_bcs[0].assert_called_once()

    def test_step_calls_archive(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        strategy._step()
        sim.Swap.assert_called_once()

    def test_step_does_not_archive_failed_newton_result(self):
        config = _make_config(max_newton=1, atol=1e-15, rtol=1e-15)
        sim = _make_sim()
        sim.Force.to_numpy.return_value = np.ones((8, 3))

        comp = _make_components(sim)
        comp.solvers.nonlinear.solve.return_value = {
            "status": "max_iters",
            "iters": 1,
            "F_norm": 1.0,
        }
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()

        assert result.converged is False
        sim.Swap.assert_not_called()

    def test_step_writes_solver_diagnostics_csv(self, tmp_path):
        class FakeNonlinearSolver:
            def __init__(self):
                self._eval_residual = None
                self._tangent_assembler = None

            def set_residual(self, fn):
                self._eval_residual = fn

            def set_jacobian_vector_product(self, _fn):
                return None

            def set_tangent_assembler(self, fn):
                self._tangent_assembler = fn

            def step(self, _x, _F, iter_idx=0, step_idx=0):
                assert step_idx == 0
                return {
                    "F_norm_old": 20.0 / (iter_idx + 1),
                    "F_norm": 10.0 / (iter_idx + 1),
                    "krylov_res": 1.0 / (iter_idx + 1),
                    "krylov_iters": iter_idx + 2,
                    "krylov_info": 0,
                }

            def solve(self, x, F, max_iters, tol, verbose):
                _ = (x, F, max_iters, tol, verbose)
                total_krylov = 0
                last = None
                for iter_idx in range(2):
                    last = self.step(x, F, iter_idx=iter_idx, step_idx=0)
                    total_krylov += last["krylov_iters"]
                return {
                    "status": "converged",
                    "iters": 2,
                    "F_norm": last["F_norm"],
                    "total_krylov_iters": total_krylov,
                }

        config = _make_config()
        sim = _make_sim()
        sim.Force.to_numpy.return_value = np.full((8, 3), 2.0)
        sim.PEEQ = MagicMock()
        sim.PEEQ.to_numpy.return_value = np.array([[0.1], [0.3], [0.2]])
        sim.Phi = MagicMock()
        sim.Phi.to_numpy.return_value = np.array([[0.0], [0.4], [0.2]])
        sim.Stress = MagicMock()
        sim.Stress.to_numpy.return_value = np.array(
            [
                [100.0, 90.0, 80.0, 5.0, 4.0, 3.0],
                [120.0, 100.0, 95.0, 6.0, 2.0, 1.0],
            ]
        )
        sim.debug = SimpleNamespace(
            solver_iteration_csv=tmp_path / "solver_diag.csv",
            print_solver_diagnostics=False,
        )

        comp = _make_components(sim)
        comp.solvers.nonlinear = FakeNonlinearSolver()
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        strategy._step()

        csv_path = tmp_path / "solver_diag.csv"
        assert csv_path.exists()
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == 2
        assert rows[0]["step"] == "1"
        assert rows[0]["newton_iter"] == "1"
        assert rows[0]["newton_iters_total"] == "2"
        assert rows[0]["nk_initial_norm"] == "20.0"
        assert rows[0]["linear_initial_norm"] == "20.0"
        assert rows[0]["linear_iters"] == "2"
        assert rows[0]["nk_exit_flag"] == "converged"
        assert rows[0]["linear_exit_flag"] == "0"
        assert rows[0]["phi_min"] == "0.0"
        assert rows[0]["phi_max"] == "0.4"
        assert rows[1]["linear_iters"] == "3"

    def test_step_prints_solver_diagnostics(self, capsys):
        class FakeNonlinearSolver:
            def set_residual(self, _fn):
                return None

            def set_jacobian_vector_product(self, _fn):
                return None

            def set_tangent_assembler(self, _fn):
                return None

            def step(self, _x, _F, iter_idx=0, step_idx=0):
                _ = step_idx
                return {
                    "F_norm_old": 10.0 / (iter_idx + 1),
                    "F_norm": 5.0 / (iter_idx + 1),
                    "krylov_res": 0.5 / (iter_idx + 1),
                    "krylov_iters": iter_idx + 1,
                    "krylov_info": 0,
                }

            def solve(self, x, F, max_iters, tol, verbose):
                _ = (x, F, max_iters, tol, verbose)
                last = self.step(x, F, iter_idx=0, step_idx=0)
                return {
                    "status": "converged",
                    "iters": 1,
                    "F_norm": last["F_norm"],
                    "total_krylov_iters": last["krylov_iters"],
                }

        config = _make_config()
        sim = _make_sim()
        sim.Force.to_numpy.return_value = np.full((8, 3), 1.0)
        sim.PEEQ = MagicMock()
        sim.PEEQ.to_numpy.return_value = np.array([[0.05], [0.1]])
        sim.Phi = MagicMock()
        sim.Phi.to_numpy.return_value = np.array([[0.0], [0.25]])
        sim.Stress = MagicMock()
        sim.Stress.to_numpy.return_value = np.array([[10.0, 9.0, 8.0, 1.0, 0.5, 0.25]])
        sim.debug = SimpleNamespace(print_solver_diagnostics=True)

        comp = _make_components(sim)
        comp.solvers.nonlinear = FakeNonlinearSolver()
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        strategy._step()

        captured = capsys.readouterr()
        assert "[solver diagnostics] step 1" in captured.out
        assert "lin_iters=001" in captured.out
        assert "nk0=1.000000e+01" in captured.out
        assert "nk_flag=converged" in captured.out
        assert "lin_flag=0" in captured.out
        assert "phi=[0.000000e+00, 2.500000e-01]" in captured.out


# ---------------------------------------------------------------------------
# Phase-field stagger
# ---------------------------------------------------------------------------
class TestPhaseFieldStagger:
    def test_no_stagger_without_pf(self):
        config = _make_config(damage_enabled=False)
        sim = _make_sim()
        comp = _make_components(sim, has_pf=False)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert result.converged is True
        # No phase-field operator should be called
        assert strategy._pf_op is None

    def test_stagger_with_pf(self):
        config = _make_config(damage_enabled=True, max_stagger=2)
        sim = _make_sim()
        # Add Phi fields
        phi_data = np.zeros(8)
        phi_field = MagicMock()
        phi_field.to_numpy.return_value = phi_data.copy()
        sim.Phi = phi_field

        dphi_field = MagicMock()
        dphi_field.to_numpy.return_value = np.zeros(8)
        sim.dPhi = dphi_field

        sim.Force_phi = MagicMock()

        # Phi0 for archive
        phi0_field = MagicMock()
        phi0_field.to_numpy.return_value = np.zeros(8)
        sim.Phi0 = phi0_field

        comp = _make_components(sim, has_pf=True)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert isinstance(result, StepResult)

        # Phase-field operator should be called
        comp.fe_operators["phase_field"].update_operator.assert_called()
        comp.fe_operators["phase_field"].assemble_residual.assert_called()


# ---------------------------------------------------------------------------
# Displacement update
# ---------------------------------------------------------------------------
class TestDisplacementUpdate:
    def test_uses_taichi_kernel(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        strategy._update_displacement()
        sim.update_displacement.assert_called_once()

    def test_numpy_fallback(self):
        config = _make_config()
        sim = _make_sim()
        del sim.update_displacement  # force numpy fallback

        u = np.ones((8, 3)) * 2.0
        du = np.ones((8, 3)) * 0.5
        sim.Displacement.to_numpy.return_value = u
        sim.dU.to_numpy.return_value = du

        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        strategy._update_displacement()
        # Should call from_numpy with u + du = 2.5
        call_args = sim.Displacement.from_numpy.call_args[0][0]
        np.testing.assert_allclose(call_args, 2.5)


# ---------------------------------------------------------------------------
# State archival
# ---------------------------------------------------------------------------
class TestArchiveState:
    def test_uses_swap_kernel(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        strategy._archive_state()
        sim.Swap.assert_called_once()

    def test_numpy_fallback_copies_fields(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Swap  # force numpy fallback

        disp_data = np.ones((8, 3)) * 3.0
        sim.Displacement.to_numpy.return_value = disp_data
        stress_data = np.ones((8, 6)) * 100.0
        sim.Stress.to_numpy.return_value = stress_data

        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        strategy._archive_state()

        # Should copy Displacement → Displacement0
        sim.Displacement0.from_numpy.assert_called_once()
        np.testing.assert_allclose(sim.Displacement0.from_numpy.call_args[0][0], 3.0)
        # Should copy Stress → Stress0
        sim.Stress0.from_numpy.assert_called_once()
        np.testing.assert_allclose(sim.Stress0.from_numpy.call_args[0][0], 100.0)

    def test_numpy_fallback_copies_implicit_plastic_old_state_fields(self):
        config = _make_config(plastic=True)
        sim = _make_sim()
        del sim.Swap  # force numpy fallback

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
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        strategy._archive_state()

        sim.PEEQ0.from_numpy.assert_called_once()
        np.testing.assert_allclose(sim.PEEQ0.from_numpy.call_args[0][0], 0.2)
        sim.EPrate0.from_numpy.assert_called_once()
        np.testing.assert_allclose(sim.EPrate0.from_numpy.call_args[0][0], 0.03)
        sim.El_Temp0.from_numpy.assert_called_once()
        np.testing.assert_allclose(sim.El_Temp0.from_numpy.call_args[0][0], 325.0)


# ---------------------------------------------------------------------------
# Residual norm
# ---------------------------------------------------------------------------
class TestResidualNorm:
    def test_computes_l2_norm(self):
        config = _make_config()
        sim = _make_sim()
        sim.Force.to_numpy.return_value = np.array([[3.0, 4.0, 0.0]])
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        norm = strategy._compute_residual_norm()
        assert norm == pytest.approx(5.0)

    def test_zero_force(self):
        config = _make_config()
        sim = _make_sim()
        sim.Force.to_numpy.return_value = np.zeros((8, 3))
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        norm = strategy._compute_residual_norm()
        assert norm == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Output fields
# ---------------------------------------------------------------------------
class TestOutputFields:
    def test_extracts_available_fields(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()
        assert "displacement" in fields
        assert "stress" in fields
        assert "strain" in fields

    def test_extracts_phase_field_and_peeq_output_names(self):
        config = _make_config(damage_enabled=True)
        sim = _make_sim()
        sim.Phi = MagicMock()
        sim.Phi.to_numpy.return_value = np.full((8,), 0.25)
        sim.PEEQ = MagicMock()
        sim.PEEQ.to_numpy.return_value = np.full((4, 1), 0.125)
        comp = _make_components(sim, has_pf=True)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()

        assert "phase_field" in fields
        assert "peeq" in fields
        np.testing.assert_array_equal(fields["phase_field"], np.full((8,), 0.25))
        np.testing.assert_array_equal(fields["peeq"], np.full((4, 1), 0.125))

    def test_missing_field_skipped(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Phi  # no phi field
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()
        assert "phi" not in fields


def _make_config_coupled(
    *,
    n_steps: int = 10,
    total: float = 1.0,
    max_newton: int = 50,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    damage_enabled: bool = False,
    max_stagger: int = 3,
    stagger_tol: float = 1e-6,
    coupled_pf: bool = False,
    solver_approach: str = "damage_solver",
    plastic: bool = False,
) -> SimpleNamespace:
    """Build a minimal config namespace mimicking SimConfig.

    Args:
        coupled_pf: If True, sets ``physics.damage.pf_type = 'coupled'``
                    (the locked flag that ``initialize()`` reads to cache
                    ``self._coupled_pf``, matching P5-2).
        solver_approach: ``"damage_solver"`` or ``"history"``. Drives the
                    cached ``self._uses_history`` flag the same way the
                    operator factory consumes it (history mode is the only
                    setting that allocates / updates the History field —
                    see P4-2 / P1-2 gating).
    """
    damage = None
    damage_solver = None
    if damage_enabled:
        damage = SimpleNamespace(
            enabled=True,
            model="phase_field",
            coupling="staggered",
            pf_type="coupled" if coupled_pf else "spall",
            solver_approach=solver_approach,
            initial_damage=None,
        )
        damage_solver = SimpleNamespace(
            max_stagger=max_stagger,
            stagger_tol=stagger_tol,
        )

    dt_val = total / max(n_steps, 1) if n_steps is not None else total / 100

    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=total,
                dt=dt_val,
                n_steps=n_steps,
                adaptive=False,
            ),
            mechanical=SimpleNamespace(
                type="newton_krylov",
                maxiter=max_newton,
                rtol=rtol,
                atol=atol,
            ),
            damage=damage_solver,
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(
                enabled=True,
                analysis_type="quasi_static",
            ),
            damage=damage,
            thermal=None,
        ),
        output=SimpleNamespace(
            directory="/tmp/test_qs",
            frequency=100,
            fields=["displacement"],
            format="npy",
        ),
        materials=[SimpleNamespace(Plastic=object() if plastic else None)],
    )


def _make_sim_coupled(*, dim: int = 3, n_nodes: int = 8, coupled: bool = False) -> MagicMock:
    """Create a mock sim object with Taichi-like field interface.

    Args:
        coupled: If True, also attaches the shear PF group (``Phi_shear``,
                ``Phi0_shear``, ``dPhi_shear``, ``Force_phi_shear``,
                ``History_shear``).
    """
    sim = MagicMock()

    # Force field
    force_data = np.zeros((n_nodes, dim))
    force_field = MagicMock()
    force_field.to_numpy.return_value = force_data
    sim.Force = force_field

    # dU field
    du_field = MagicMock()
    du_field.to_numpy.return_value = np.zeros((n_nodes, dim))
    sim.dU = du_field

    # Displacement field
    disp_field = MagicMock()
    disp_field.to_numpy.return_value = np.zeros((n_nodes, dim))
    sim.Displacement = disp_field

    # Displacement0, Stress, Stress0, Strain, Strain0
    for name in ["Displacement0", "Stress", "Stress0", "Strain", "Strain0"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Phase-field group (spall driver — always allocated when PF enabled)
    for name in ["Phi", "Phi0", "dPhi", "Force_phi"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros(n_nodes)
        setattr(sim, name, field)

    # History
    history = MagicMock()
    history.to_numpy.return_value = np.zeros(n_nodes)
    sim.History = history

    psi_plus = MagicMock()
    psi_plus.to_numpy.return_value = np.zeros(n_nodes)
    sim.Psi_plus = psi_plus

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
    has_pf: bool = False,
    has_pf_shear: bool = False,
) -> SimpleNamespace:
    """Build mock components namespace.

    Args:
        has_pf: If True, registers ``phase_field`` operator.
        has_pf_shear: If True, registers ``phase_field_shear`` operator
                     (only meaningful with ``has_pf=True``; mirrors P4-2
                     coupled-mode operator factory contract).
    """
    mech_op = MagicMock()
    mech_op.sim = sim

    fe_ops: dict[str, Any] = {"mechanical": mech_op}

    if has_pf:
        fe_ops["phase_field"] = MagicMock()
        if has_pf_shear:
            fe_ops["phase_field_shear"] = MagicMock()

    linear_solver = MagicMock()
    nonlinear_solver = MagicMock()

    # The nonlinear solver returns a dict-shaped result mimicking
    # NewtonKrylov.solve so the strategy's Newton wrapper converges in one
    # iteration and the test focuses on the PF stagger branch.
    nonlinear_solver.solve.return_value = {
        "F_norm": 0.0,
        "iters": 1,
        "status": "converged",
        "total_krylov_iters": 0,
    }

    return SimpleNamespace(
        fe_operators=fe_ops,
        bc_context=SimpleNamespace(),
        time_bcs=[MagicMock()],
        solvers=SimpleNamespace(
            linear=linear_solver,
            nonlinear=nonlinear_solver,
            damage=MagicMock() if has_pf else None,
        ),
        materials={0: SimpleNamespace(E=210000.0, nu=0.3, rho=7850.0)},
    )


_HELPER_PATCH = "tifem.Sim_managers.strategies.quasi_static.solve_phase_field"


def _build_coupled_strategy(
    *,
    max_stagger: int = 1,
    stagger_tol: float = 1e-6,
    solver_approach: str = "damage_solver",
) -> tuple[QuasiStaticStrategy, MagicMock, SimpleNamespace]:
    """Helper: build a coupled-mode strategy already through ``initialize()``."""
    config = _make_config_coupled(
        damage_enabled=True,
        max_stagger=max_stagger,
        stagger_tol=stagger_tol,
        coupled_pf=True,
        solver_approach=solver_approach,
    )
    sim = _make_sim_coupled(coupled=True)
    comp = _make_components_coupled(sim, has_pf=True, has_pf_shear=True)
    strategy = QuasiStaticStrategy(config, comp)
    strategy.initialize()
    assert strategy._coupled_pf is True
    return strategy, sim, comp


def _build_single_strategy(
    *,
    has_pf: bool = True,
    max_stagger: int = 1,
    stagger_tol: float = 1e-6,
    solver_approach: str = "damage_solver",
) -> tuple[QuasiStaticStrategy, MagicMock, SimpleNamespace]:
    """Helper: build a single-mode strategy already through ``initialize()``."""
    config = _make_config_coupled(
        damage_enabled=has_pf,
        max_stagger=max_stagger,
        stagger_tol=stagger_tol,
        coupled_pf=False,
        solver_approach=solver_approach,
    )
    sim = _make_sim_coupled(coupled=False)
    comp = _make_components_coupled(sim, has_pf=has_pf, has_pf_shear=False)
    strategy = QuasiStaticStrategy(config, comp)
    strategy.initialize()
    assert strategy._coupled_pf is False
    return strategy, sim, comp


class TestQuasiStaticCoupled:
    """Coupled stagger loop in QuasiStaticStrategy."""

    def test_initialize_caches_pf_op_shear_when_coupled(self):
        """initialize() reads phase_field_shear into self._pf_op_shear."""
        strategy, _sim, comp = _build_coupled_strategy()
        assert strategy._pf_op_shear is comp.fe_operators["phase_field_shear"]
        assert strategy._pf_op is comp.fe_operators["phase_field"]

    def test_initialize_caches_pf_op_shear_is_none_in_single_mode(self):
        """Single mode: self._pf_op_shear is None (the .get default)."""
        strategy, _sim, _comp = _build_single_strategy()
        assert strategy._pf_op_shear is None
        assert strategy._coupled_pf is False

    def test_coupled_step_invokes_solve_phase_field_twice_per_stagger_iter(self):
        """Coupled: ``_step()`` calls ``solve_phase_field`` once per driver per stagger iter — SPALL then SHEAR."""
        strategy, _sim, _comp = _build_coupled_strategy(max_stagger=1)
        # Above stagger_tol so the full iteration runs.
        with patch(_HELPER_PATCH, return_value=1.0) as mock_solve:
            strategy._step()

        assert mock_solve.call_count == 2
        seen_fields = [c.kwargs["fields"] for c in mock_solve.call_args_list]
        assert seen_fields == [SPALL, SHEAR]

    def test_solve_phase_field_forwards_fields_kwarg(self):
        """``_solve_phase_field(field_tag)`` forwards ``fields=`` to the helper and picks the matching operator."""
        strategy, _sim, comp = _build_coupled_strategy()

        with patch(_HELPER_PATCH, return_value=0.0) as mock_solve:
            strategy._solve_phase_field(SPALL)
            strategy._solve_phase_field(SHEAR)

        assert mock_solve.call_count == 2
        # First call: SPALL → phase_field op
        first = mock_solve.call_args_list[0]
        assert first.kwargs["fields"] is SPALL
        assert first.args[2] is comp.fe_operators["phase_field"]
        # Second call: SHEAR → phase_field_shear op
        second = mock_solve.call_args_list[1]
        assert second.kwargs["fields"] is SHEAR
        assert second.args[2] is comp.fe_operators["phase_field_shear"]

    def test_stagger_convergence_uses_max_dphi_in_coupled_mode(self):
        """Coupled: convergence uses ``max(dphi_s, dphi_sh) < stagger_tol``."""
        strategy, _sim, _comp = _build_coupled_strategy(max_stagger=3, stagger_tol=1e-3)

        # Per iter: small spall (would converge alone) + large shear (blocks).
        # 2 calls per iter * 3 iters = 6 calls.
        with patch(
            _HELPER_PATCH,
            side_effect=[1e-9, 1.0, 1e-9, 1.0, 1e-9, 1.0],
        ) as mock_solve:
            result = strategy._step()

        assert result.converged is False
        assert mock_solve.call_count == 6

        # Flip shear under tol → convergence on first iter.
        strategy_b, _, _ = _build_coupled_strategy(max_stagger=3, stagger_tol=1e-3)
        with patch(_HELPER_PATCH, side_effect=[1e-9, 1e-9]) as mock_solve2:
            result_b = strategy_b._step()
        assert result_b.converged is True
        assert mock_solve2.call_count == 2

    def test_exhausted_stagger_warns_or_raises_per_policy(self, caplog):
        """An exhausted stagger logs max|dphi|; ``on_stagger_failure='raise'`` stops the run."""
        strategy, _sim, _comp = _build_coupled_strategy(max_stagger=2, stagger_tol=1e-3)
        with caplog.at_level(logging.WARNING), patch(_HELPER_PATCH, return_value=0.5):
            assert strategy._step().converged is False
        assert "max|dphi| = 5.000e-01" in caplog.text
        # The number of the other step messages: the first step is step 1.
        assert "Step 1: PF stagger did not converge" in caplog.text

        strategy_r, sim_r, _ = _build_coupled_strategy(max_stagger=2, stagger_tol=1e-3)
        strategy_r.config.solver.damage.on_stagger_failure = "raise"
        with (
            patch(_HELPER_PATCH, return_value=0.5),
            pytest.raises(RuntimeError, match=r"^Step 1: PF stagger .*'raise'$"),
        ):
            strategy_r._step()
        sim_r.Swap.assert_not_called()

    @pytest.mark.parametrize(
        ("policy", "max_stagger"),
        [("accept_best", 2), ("accept_last", 2), ("raise", 1)],
    )
    def test_kept_unconverged_stagger_step_is_archived(self, policy, max_stagger):
        """A step kept after an exhausted stagger (or a single pass) is archived, reported unconverged."""
        strategy, sim, _comp = _build_coupled_strategy(max_stagger=max_stagger, stagger_tol=1e-3)
        strategy.config.solver.damage.on_stagger_failure = policy
        with patch(_HELPER_PATCH, return_value=0.5):
            result = strategy._step()
        assert result.converged is False
        assert result.solver_failed is False
        sim.Swap.assert_called_once()

    @pytest.mark.parametrize("predictor_ref", [None, 50.0])
    def test_every_stagger_pass_uses_the_load_step_reference(self, predictor_ref):
        """A later pass that starts below rtol * r_ref converges in zero iterations.

        Pass 1 starts at ||R|| = 10 and Newton brings it to 3e-6; the phase field then asks for
        a second pass, which starts there. Judged against its own start, rtol * 3e-6 = 3e-12
        sits below atol = 1e-10, the solver is called again and stagnates at the round-off
        floor; judged against the load-step reference it is already converged.
        """
        strategy, _sim, comp = _build_single_strategy(max_stagger=3, stagger_tol=1e-3)
        strategy._rtol, strategy._atol = 1e-6, 1e-10
        state = {"r": 10.0}
        strategy._compute_residual_norm = lambda: state["r"]
        strategy._predict_load_step = lambda: predictor_ref

        def nk_solve(*_args, **_kwargs):
            if comp.solvers.nonlinear.solve.call_count == 1:
                state["r"] = 3e-6
                return {"F_norm": 3e-6, "iters": 4, "status": "converged"}
            return {
                "F_norm": 3e-6,
                "iters": 1,
                "status": "stagnated",
                "reason": "stagnated: round-off floor",
            }

        comp.solvers.nonlinear.solve.side_effect = nk_solve
        real_newton = strategy._newton_solve
        seen: list[tuple[Any, Any]] = []

        def newton(r_ref=None):
            out = real_newton(r_ref=r_ref)
            seen.append((r_ref, strategy._last_newton_diagnostics.get("reference_norm")))
            return out

        strategy._newton_solve = newton
        with patch(_HELPER_PATCH, side_effect=[0.5, 1e-9]):
            result = strategy._step()

        assert result.converged is True
        assert result.solver_failed is False
        assert comp.solvers.nonlinear.solve.call_count == 1
        assert result.iterations == 4  # pass 2 took zero iterations
        step_ref = 10.0 if predictor_ref is None else predictor_ref
        assert seen == [(predictor_ref, step_ref), (step_ref, step_ref)]
        assert strategy._last_newton_diagnostics["tol"] == pytest.approx(1e-6 * step_ref)

    def test_unconverged_pass_reports_newton_status_reason_and_tolerance(self, caplog):
        strategy, _sim, comp = _build_single_strategy(max_stagger=2, stagger_tol=1e-3)
        strategy._rtol, strategy._atol = 1e-6, 1e-10
        strategy._compute_residual_norm = lambda: 2.0
        comp.solvers.nonlinear.solve.return_value = {
            "F_norm": 0.25,
            "iters": 3,
            "status": "failed",
            "reason": "line search failed to reduce ||F||",
        }
        with caplog.at_level(logging.WARNING), patch(_HELPER_PATCH, return_value=0.5):
            result = strategy._step()
        assert result.solver_failed is True
        assert result.metadata.get("newton") == {
            "status": "failed",
            "reason": "line search failed to reduce ||F||",
            "iterations": 3,
            "residual_norm": 0.25,
            "tol": pytest.approx(2e-6),
        }
        assert (
            "Newton status 'failed' (line search failed to reduce ||F||) after 3 iterations, "
            "||R|| = 2.500000e-01, tol = 2.000000e-06"
        ) in caplog.text

    def test_failed_newton_with_phase_field_is_not_archived(self):
        strategy, sim, comp = _build_coupled_strategy(max_stagger=2, stagger_tol=1e-3)
        comp.solvers.nonlinear.solve.return_value = {
            "F_norm": 1.0,
            "iters": 1,
            "status": "max_iters",
            "total_krylov_iters": 0,
        }
        sim.Force.to_numpy.return_value = np.ones((8, 3))
        with patch(_HELPER_PATCH, return_value=0.5):
            result = strategy._step()
        assert result.converged is False
        sim.Swap.assert_not_called()

    def test_unconverged_step_the_material_trial_restores_is_not_archived(self):
        """Without cut-back, _run_material_trial restores an unconverged mixed-element step
        (here an exhausted stagger), so the kept-step archive does not commit it."""
        strategy, sim, comp = _build_coupled_strategy(max_stagger=2, stagger_tol=1e-3)
        sim.element_blocks = {8: object()}
        comp.solvers.nonlinear.solve.return_value = {
            "F_norm": 0.0,
            "iters": 1,
            "status": "converged",
            "total_krylov_iters": 0,
        }
        sim.Force.to_numpy.return_value = np.ones((8, 3))
        with patch(_HELPER_PATCH, return_value=0.5):
            result = strategy._step()
        assert result.converged is False
        assert result.solver_failed is False
        sim.Swap.assert_not_called()

    def test_coupled_output_emits_phi_spall_phi_shear(self):
        """``_get_output_fields`` (coupled) returns ``phi_spall`` + ``phi_shear``."""
        strategy, _sim, _comp = _build_coupled_strategy()
        fields = strategy._get_output_fields()
        assert "phi_spall" in fields
        assert "phi_shear" in fields
        assert "phi" not in fields
        assert "phase_field" not in fields
        assert "phi_total" not in fields

    def test_initialize_logs_coupled_stagger_config_line(self, caplog):
        """initialize() emits a log line containing coupled flag + stagger params."""
        with caplog.at_level(logging.INFO, logger="tifem.Sim_managers.strategies.quasi_static"):
            _build_coupled_strategy(max_stagger=4, stagger_tol=2.5e-4)

        text = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "coupled=True" in text
        assert "max_stagger=4" in text
        # tol formatted scientific: 2.50e-04
        assert "stagger_tol=2.50e-04" in text


@pytest.mark.parametrize(
    ("solver_failed", "cutback", "mixed", "converged", "kept"),
    [
        (True, False, False, False, False),  # a failed solve is never archived
        (True, True, True, True, False),
        (False, False, False, False, True),  # stagnated or exhausted stagger: kept
        (False, True, True, False, True),  # with cut-back on, no material-trial restore
        (False, False, True, False, False),  # restored by _run_material_trial
        (False, False, True, True, True),
    ],
)
def test_keeps_step_is_the_owner_of_the_step_predicate(
    solver_failed, cutback, mixed, converged, kept
):
    strategy, sim, _comp = _build_single_strategy(has_pf=False)
    if cutback:
        strategy.config.solver.time.cutback = SimpleNamespace(enabled=True)
    sim.element_blocks = {8: object()} if mixed else {}
    assert strategy._keeps_step(solver_failed=solver_failed, converged=converged) is kept


class TestQuasiStaticSingleModeRegression:
    """Verify single-mode quasi-static behavior unchanged by."""

    def test_single_mode_step_produces_identical_output(self):
        """Single-mode output keys match baseline."""
        strategy, _sim, _comp = _build_single_strategy()
        fields = strategy._get_output_fields()
        # Pre-P5-3 keys (subset since sim has all of them mocked):
        for k in ("displacement", "stress", "strain", "phi", "phase_field"):
            assert k in fields
        # No coupled keys.
        assert "phi_spall" not in fields
        assert "phi_shear" not in fields

    def test_single_mode_convergence_check_uses_dphi_only(self):
        """Single mode: convergence depends only on dphi_s — shear is ignored."""
        strategy, _sim, _comp = _build_single_strategy(max_stagger=3, stagger_tol=1e-3)

        # One PF call per iter; tiny dphi → converges on first iter.
        with patch(_HELPER_PATCH, return_value=1e-9) as mock_solve:
            result = strategy._step()

        assert result.converged is True
        # Only ONE PF call (single mode → one solve per iter).
        assert mock_solve.call_count == 1
        # And the fields kwarg must be SPALL.
        assert mock_solve.call_args.kwargs["fields"] is SPALL


class TestPerFieldIrreversibilityAndHistory:
    """Verify per-field enforcement of irreversibility and history updates."""

    def test_enforce_irreversibility_spall_uses_phi_phi0(self):
        """``_enforce_irreversibility(SPALL)`` operates on Phi vs Phi0."""
        strategy, sim, _comp = _build_coupled_strategy()
        del sim.Enforce_Phi_Irreversibility  # force fallback path

        phi_new = np.array([0.3, 0.1, 0.8])
        phi_old = np.array([0.5, 0.0, 0.7])
        sim.Phi.to_numpy.return_value = phi_new.copy()
        sim.Phi0.to_numpy.return_value = phi_old

        strategy._enforce_irreversibility(SPALL)

        sim.Phi.from_numpy.assert_called_once()
        call_args = sim.Phi.from_numpy.call_args[0][0]
        np.testing.assert_allclose(call_args, [0.5, 0.1, 0.8])
        # Shear pair must NOT be touched.
        sim.Phi_shear.from_numpy.assert_not_called()

    def test_enforce_irreversibility_shear_uses_phi_shear_phi0_shear(self):
        """``_enforce_irreversibility(SHEAR)`` operates on Phi_shear vs Phi0_shear."""
        strategy, sim, _comp = _build_coupled_strategy()

        phi_new = np.array([0.2, 0.4, 0.1])
        phi_old = np.array([0.3, 0.3, 0.2])
        sim.Phi_shear.to_numpy.return_value = phi_new.copy()
        sim.Phi0_shear.to_numpy.return_value = phi_old

        strategy._enforce_irreversibility(SHEAR)

        sim.Phi_shear.from_numpy.assert_called_once()
        call_args = sim.Phi_shear.from_numpy.call_args[0][0]
        np.testing.assert_allclose(call_args, [0.3, 0.4, 0.2])
        # Spall pair must NOT be touched via from_numpy.
        sim.Phi.from_numpy.assert_not_called()

    def test_update_history_spall_runs_the_spall_operator_kernel(self):
        """``_update_history(SPALL)`` runs the spall PF operator's device history update only."""
        strategy, _sim, comp = _build_coupled_strategy(solver_approach="history")

        strategy._update_history(SPALL)

        comp.fe_operators["phase_field"].update_history.assert_called_once_with()
        comp.fe_operators["phase_field_shear"].update_history.assert_not_called()

    def test_update_history_shear_runs_the_shear_operator_kernel(self):
        """``_update_history(SHEAR)`` runs the shear PF operator's device history update only."""
        strategy, _sim, comp = _build_coupled_strategy(solver_approach="history")

        strategy._update_history(SHEAR)

        comp.fe_operators["phase_field_shear"].update_history.assert_called_once_with()
        comp.fe_operators["phase_field"].update_history.assert_not_called()

    def test_update_history_without_history_field_raises(self):
        """A history route whose sim lacks the History field raises instead of skipping."""
        strategy, sim, _comp = _build_coupled_strategy(solver_approach="history")
        sim.History = None

        with pytest.raises(RuntimeError, match="no 'History' field"):
            strategy._update_history(SPALL)

    def test_update_history_skipped_when_uses_history_false(self):
        """When ``_uses_history`` is False, ``_step()`` never calls history update."""
        strategy, _sim, _comp = _build_coupled_strategy(solver_approach="damage_solver")
        assert strategy._uses_history is False

        # Spy on the helper so we can observe whether _step() calls it.
        calls: list = []
        original_update = strategy._update_history

        def _spy(field_tag=SPALL):
            calls.append(field_tag)
            return original_update(field_tag)

        strategy._update_history = _spy  # type: ignore[assignment]

        with patch(_HELPER_PATCH, return_value=0.0):
            strategy._step()

        assert calls == []


class TestOutputEmission:
    """Verify output emission rules match spec."""

    def test_single_mode_output_fields_phi_and_phase_field(self):
        """Single mode emits 'phi' and 'phase_field' aliases."""
        strategy, _sim, _comp = _build_single_strategy()
        fields = strategy._get_output_fields()
        assert "phi" in fields
        assert "phase_field" in fields
        # Same underlying data behind both aliases.
        assert fields["phi"] is fields["phase_field"]

    def test_single_mode_output_includes_history_when_allocated(self):
        """Single mode includes 'history' if History field is on sim."""
        strategy, _sim, _comp = _build_single_strategy()
        fields = strategy._get_output_fields()
        assert "history" in fields
        assert "history_spall" not in fields
        assert "history_shear" not in fields

    def test_coupled_output_includes_history_spall_and_history_shear(self):
        """Coupled mode includes 'history_spall' and 'history_shear' if allocated."""
        strategy, _sim, _comp = _build_coupled_strategy(solver_approach="history")
        fields = strategy._get_output_fields()
        assert "history_spall" in fields
        assert "history_shear" in fields
        assert "history" not in fields


class TestCoupledLogging:
    """Verify logging of coupled configuration."""

    def test_initialize_logs_coupled_false_in_single_mode(self, caplog):
        """Single mode logs 'coupled=False'."""
        with caplog.at_level(logging.INFO, logger="tifem.Sim_managers.strategies.quasi_static"):
            _build_single_strategy()
        text = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "coupled=False" in text


class TestCoupledRealCompile:
    """Integration tests with real Taichi compilation (minimal scope)."""

    def test_coupled_step_one_iteration_tiny_mesh(self):
        """One coupled ``_step()`` runs end-to-end on a tiny scalar mesh."""
        ti = pytest.importorskip("taichi")
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        n_nodes = 4
        dim = 3

        sim = MagicMock()
        # Mechanical fields stay numpy-mocked (Newton wrapper is mocked).
        for name in [
            "Displacement",
            "Displacement0",
            "Stress",
            "Stress0",
            "Strain",
            "Strain0",
            "dU",
            "Force",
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
        sim.Psi_plus = _scalar_field()

        sim.update_displacement = MagicMock()
        sim.Swap = MagicMock()

        config = _make_config_coupled(
            damage_enabled=True,
            max_stagger=1,
            stagger_tol=1e-3,
            coupled_pf=True,
            solver_approach="damage_solver",
        )
        comp = _make_components_coupled(sim, has_pf=True, has_pf_shear=True)
        # Drive helper through with damage_solver=None → no-op solve, but the
        # SHEAR getattr chain still resolves against real ti.fields.
        comp.solvers.damage = None

        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()
        assert strategy._coupled_pf is True
        assert strategy._pf_op_shear is comp.fe_operators["phase_field_shear"]

        # One full _step() must complete without raising.
        result = strategy._step()
        assert isinstance(result, StepResult)
        # damage_solver=None → dphi_s = dphi_sh = 0 → converges first iter.
        assert result.converged is True
