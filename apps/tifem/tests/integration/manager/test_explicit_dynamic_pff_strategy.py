"""``ExplicitDynamicPFFStrategy`` and ``ExplicitForwardEulerPFFStrategy``.

History update, irreversibility, PF solve and stagger loop (single and coupled spall/shear
drivers) on mocked sims, plus one forward-Euler nodal damage sweep per step that matches the
analytic update, stays in [0, 1] and never heals; a nonfinite damage residual, drive or
internal force stops the step.
"""

from __future__ import annotations

import gc
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tifem.Sim_managers.strategies._forward_euler_pff_kernel import (
    forward_euler_damage_kernel as _forward_euler_damage_kernel,
)
from tifem.Sim_managers.strategies._pf_helper import SHEAR, SPALL
from tifem.Sim_managers.strategies.base import StepResult
from tifem.Sim_managers.strategies.explicit_dynamic_pff import (
    ExplicitDynamicPFFStrategy,
)
from tifem.Sim_managers.strategies.explicit_forward_euler_pff import (
    ExplicitForwardEulerPFFStrategy,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_config(
    *,
    cfl_factor: float = 0.8,
    max_stagger: int = 3,
    stagger_tol: float = 1e-6,
    coupled: bool = False,
    solver_approach: str = "damage_solver",
) -> SimpleNamespace:
    """Build a SimpleNamespace config view of the same shape `_make_sim`
    consumes.

    ``coupled=True`` flips ``physics.damage.pf_type`` to ``"coupled"``
    (which is what the strategy's `initialize()` reads to cache
    ``_coupled_pf``).  ``solver_approach`` controls the strategy's
    ``_uses_history`` flag the same way the operator factory consumes it
    (history mode is the only setting that allocates / updates the
    History field — see P4-2 / P1-2 gating).
    """
    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=1.0,
                dt="auto",
                n_steps=None,
                cfl_factor=cfl_factor,
                adaptive=False,
            ),
            mechanical=SimpleNamespace(type="explicit_central_diff"),
            damage=SimpleNamespace(
                max_stagger=max_stagger,
                stagger_tol=stagger_tol,
            ),
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(analysis_type="explicit_dynamic"),
            damage=SimpleNamespace(
                enabled=True,
                model="phase_field",
                coupling="staggered",
                pf_type="coupled" if coupled else "spall",
                solver_approach=solver_approach,
                initial_damage=None,
            ),
        ),
        output=SimpleNamespace(
            directory="/tmp/test_pff",
            frequency=100,
            fields=["displacement", "phi"],
            format="npy",
        ),
    )


def _make_sim(*, n_nodes: int = 8, dim: int = 3, coupled: bool = False) -> MagicMock:
    """Build a MagicMock Sim fixture.

    ``coupled=True`` additionally attaches the shear PF field group
    (``Phi_shear`` / ``Phi0_shear`` / ``dPhi_shear`` / ``Force_phi_shear``
    / ``KPF_shear`` / ``PF_PreC_shear`` / ``History_shear``) so the
    strategy's coupled stagger branch can resolve them via the SHEAR
    field triplet.  Default ``coupled=False`` preserves the single-mode
    fixture shape used by every existing test.
    """
    sim = MagicMock()
    sim.h_min = 0.01
    sim.compute_dt_CFL.return_value = 1e-5
    sim.lumped_mass_matrix = MagicMock()

    # Mechanical fields
    for name in [
        "Displacement",
        "Displacement0",
        "Velocity",
        "Velocity0",
        "Acceleration",
        "Stress",
        "Strain",
    ]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Force
    force = MagicMock()
    force.to_numpy.return_value = np.zeros((n_nodes, dim))
    force.fill = MagicMock()
    sim.Force = force

    # Mass
    mass = MagicMock()
    mass.to_numpy.return_value = np.ones(n_nodes)
    sim.Mass = mass

    # Phase-field fields (spall driver — always allocated)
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
    sim.Force_phi.to_numpy.return_value = np.zeros(n_nodes)

    # History variable
    history = MagicMock()
    history.to_numpy.return_value = np.zeros(n_nodes)
    sim.History = history

    psi_plus = MagicMock()
    psi_plus.to_numpy.return_value = np.zeros(n_nodes)
    sim.Psi_plus = psi_plus

    # Shear driver fields (coupled mode only).
    if coupled:
        phi_shear = MagicMock()
        phi_shear.to_numpy.return_value = np.zeros(n_nodes)
        sim.Phi_shear = phi_shear

        phi0_shear = MagicMock()
        phi0_shear.to_numpy.return_value = np.zeros(n_nodes)
        sim.Phi0_shear = phi0_shear

        dphi_shear = MagicMock()
        dphi_shear.to_numpy.return_value = np.zeros(n_nodes)
        sim.dPhi_shear = dphi_shear

        force_phi_shear = MagicMock()
        force_phi_shear.to_numpy.return_value = np.zeros(n_nodes)
        sim.Force_phi_shear = force_phi_shear

        sim.KPF_shear = MagicMock()
        sim.PF_PreC_shear = MagicMock()

        history_shear = MagicMock()
        history_shear.to_numpy.return_value = np.zeros(n_nodes)
        sim.History_shear = history_shear

    # Kernels
    sim.Update_Displacement = MagicMock()
    sim.Apply_Disp = MagicMock()
    sim.Update = MagicMock()
    sim.Force_update = MagicMock()
    sim.Update_Acc_Vel = MagicMock()
    sim.Apply_Vel = MagicMock()
    sim.Swap = MagicMock()

    return sim


def _make_components(
    sim: MagicMock, *, has_pf: bool = True, coupled: bool = False
) -> SimpleNamespace:
    """Build a Components view with optional ``phase_field_shear`` op.

    ``coupled=True`` mirrors the operator-factory contract from P4-2:
    a second ``PhaseFieldOperatorPartial`` is registered under
    ``"phase_field_shear"`` only when ``physics.damage.pf_type ==
    "coupled"``.
    """
    mech_op = MagicMock()
    mech_op.sim = sim
    mech_op.integrator = MagicMock()
    mech_op.compute_lumped_mass.side_effect = lambda: np.ones(sim.Displacement.to_numpy().size)

    fe_ops: dict[str, Any] = {"mechanical": mech_op}
    pf_op = MagicMock() if has_pf else None
    if pf_op:
        fe_ops["phase_field"] = pf_op
        if coupled:
            fe_ops["phase_field_shear"] = MagicMock()

    return SimpleNamespace(
        fe_operators=fe_ops,
        time_bcs=[MagicMock()],
        solvers=SimpleNamespace(
            linear=MagicMock(),
            nonlinear=None,
            damage=MagicMock() if has_pf else None,
        ),
        materials={0: SimpleNamespace(E=210000.0, nu=0.3, rho=7850.0)},
    )


# ---------------------------------------------------------------------------
# History update
# ---------------------------------------------------------------------------
class TestHistoryUpdate:
    def test_runs_the_pf_operator_kernel(self):
        """The history update is the PF operator's device kernel (no host max)."""
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()
        strategy._update_history()
        comp.fe_operators["phase_field"].update_history.assert_called_once_with()
        sim.History.from_numpy.assert_not_called()

    def test_missing_history_field_raises(self):
        config = _make_config()
        sim = _make_sim()
        sim.History = None
        comp = _make_components(sim)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()
        with pytest.raises(RuntimeError, match="no 'History' field"):
            strategy._update_history()


# ---------------------------------------------------------------------------
# Irreversibility enforcement
# ---------------------------------------------------------------------------
class TestIrreversibility:
    def test_uses_kernel(self):
        config = _make_config()
        sim = _make_sim()
        sim.Enforce_Phi_Irreversibility = MagicMock()
        comp = _make_components(sim)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()
        strategy._enforce_irreversibility()
        sim.Enforce_Phi_Irreversibility.assert_called_once()

    def test_numpy_fallback_enforces_monotonicity(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Enforce_Phi_Irreversibility

        phi_new = np.array([0.3, 0.1, 0.8])
        phi_old = np.array([0.5, 0.0, 0.7])
        sim.Phi.to_numpy.return_value = phi_new.copy()
        sim.Phi0.to_numpy.return_value = phi_old

        comp = _make_components(sim)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()
        strategy._enforce_irreversibility()

        # phi must be >= phi_old everywhere
        call_args = sim.Phi.from_numpy.call_args[0][0]
        np.testing.assert_allclose(call_args, [0.5, 0.1, 0.8])


# ---------------------------------------------------------------------------
# Phase-field solve
# ---------------------------------------------------------------------------
class TestPhaseFieldSolve:
    def test_assembles_and_solves(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim, has_pf=True)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        strategy._solve_phase_field()

        pf_op = comp.fe_operators["phase_field"]
        pf_op.update_operator.assert_called_once()
        pf_op.assemble_residual.assert_called_once()
        comp.solvers.damage.solve.assert_called_once()

    def test_returns_max_phi_change(self):
        config = _make_config()
        sim = _make_sim()

        # Simulate phi changing from 0 to 0.1 at node 2
        phi_before = np.zeros(8)
        phi_after = np.zeros(8)
        phi_after[2] = 0.1
        call_count = [0]

        def phi_to_numpy():
            call_count[0] += 1
            if call_count[0] <= 1:
                return phi_before.copy()
            return phi_after.copy()

        sim.Phi.to_numpy.side_effect = phi_to_numpy

        comp = _make_components(sim, has_pf=True)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        change = strategy._solve_phase_field()
        assert change == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Full step
# ---------------------------------------------------------------------------
class TestPFFStep:
    def test_step_returns_result(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim, has_pf=True)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert isinstance(result, StepResult)
        assert result.step == 1
        assert result.converged is True

    def test_no_pf_converges_immediately(self):
        config = _make_config()
        config.solver.damage = None
        sim = _make_sim()
        comp = _make_components(sim, has_pf=False)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        result = strategy._step()
        assert result.converged is True
        assert result.iterations == 1

    def test_stagger_calls_pf(self):
        config = _make_config(max_stagger=2)
        sim = _make_sim()
        comp = _make_components(sim, has_pf=True)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        strategy._step()

        # PF operator should be called at least once
        pf_op = comp.fe_operators["phase_field"]
        pf_op.update_operator.assert_called()

    def test_mechanical_step_applies_predictor_velocity_bcs_first(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim, has_pf=True)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        call_order: list[str] = []
        strategy._apply_predictor_velocity_bcs = MagicMock(
            side_effect=lambda: call_order.append("predictor_vel_bc")
        )
        strategy._update_displacement = MagicMock(
            side_effect=lambda: call_order.append("predictor")
        )
        strategy._apply_displacement_bcs = MagicMock(
            side_effect=lambda: call_order.append("apply_disp")
        )
        strategy._update_stress = MagicMock(side_effect=lambda: call_order.append("stress"))
        strategy._assemble_internal_forces = MagicMock(
            side_effect=lambda: call_order.append("force")
        )
        strategy._update_acceleration_velocity = MagicMock(
            side_effect=lambda: call_order.append("corrector")
        )
        strategy._apply_velocity_bcs = MagicMock(side_effect=lambda: call_order.append("apply_vel"))

        strategy._mechanical_step()

        assert call_order == [
            "predictor_vel_bc",
            "predictor",
            "apply_disp",
            "stress",
            "force",
            "corrector",
            "apply_vel",
        ]


class _ArrayField:
    """In-memory stand-in for a Taichi field (``to_numpy`` / ``from_numpy`` copy)."""

    def __init__(self, data: np.ndarray) -> None:
        self.data = np.array(data, dtype=float)

    def to_numpy(self) -> np.ndarray:
        return self.data.copy()

    def from_numpy(self, arr: np.ndarray) -> None:
        self.data = np.array(arr, dtype=float)


class TestStaggerRestartsFromStepStart:
    """Every stagger iteration re-runs the explicit step from the start-of-step state.

    The explicit pass reads Velocity / Acceleration and the live plastic history (PEEQ,
    El_Temp) and overwrites them, so a repeated pass without a restore advances the step
    again: demo 12 compounded velocity, plastic strain and heating 3x per step under
    max_stagger = 3 and diverged.
    """

    @staticmethod
    def _run_step(max_stagger: int) -> tuple[Any, SimpleNamespace]:
        config = _make_config(max_stagger=max_stagger, stagger_tol=1e-6)
        sim = _make_sim()
        sim.Velocity = _ArrayField(np.full((8, 3), 2.0))
        sim.Acceleration = _ArrayField(np.full((8, 3), 5.0))
        sim.PEEQ = _ArrayField(np.full((4, 8), 0.1))
        sim.El_Temp = _ArrayField(np.full((4, 8), 300.0))
        comp = _make_components(sim, has_pf=True)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        calls = {"n": 0}

        def live_pass() -> None:
            # A pass that, like the real one, advances from whatever is live.
            calls["n"] += 1
            sim.Velocity.from_numpy(sim.Velocity.to_numpy() + sim.Acceleration.to_numpy())
            sim.Acceleration.from_numpy(sim.Acceleration.to_numpy() + 1.0)
            sim.PEEQ.from_numpy(sim.PEEQ.to_numpy() + 0.05)
            sim.El_Temp.from_numpy(sim.El_Temp.to_numpy() + 1.0)

        strategy._mechanical_step = live_pass
        # The PF never converges, so all max_stagger passes run.
        with patch(_HELPER_PATCH, return_value=1.0):
            result = strategy._step()
        return result, SimpleNamespace(sim=sim, calls=calls["n"])

    def test_repeated_passes_match_a_single_pass(self):
        result_3, run_3 = self._run_step(max_stagger=3)
        _result_1, run_1 = self._run_step(max_stagger=1)

        assert result_3.iterations == 3
        assert run_3.calls == 3
        assert run_1.calls == 1
        for name in ("Velocity", "Acceleration", "PEEQ", "El_Temp"):
            np.testing.assert_array_equal(
                getattr(run_3.sim, name).to_numpy(), getattr(run_1.sim, name).to_numpy()
            )
        # One advance from the step start: v = 2 + 5, PEEQ = 0.1 + 0.05.
        np.testing.assert_allclose(run_3.sim.Velocity.to_numpy(), 7.0)
        np.testing.assert_allclose(run_3.sim.PEEQ.to_numpy(), 0.15)

    def test_in_place_archive_is_refused(self):
        """A repeated pass needs its separate archives; an aliased one (forward-Euler) raises."""
        config = _make_config(max_stagger=3, stagger_tol=1e-6)
        sim = _make_sim()
        sim.Velocity = _ArrayField(np.full((8, 3), 2.0))
        sim.Velocity0 = sim.Velocity
        strategy = ExplicitDynamicPFFStrategy(config, _make_components(sim, has_pf=True))
        strategy.initialize()
        with pytest.raises(RuntimeError, match="separate Velocity0 archive"):
            strategy._capture_stagger_state()


class TestStaggerFailurePolicy:
    """``solver.damage.on_stagger_failure`` when max_stagger iterations miss stagger_tol.

    The fake PF solve writes iterate ``k``'s damage ``phi_k = 10 (k + 1)`` and reports the
    residuals ``0.5, 0.1, 0.3``; the fake mechanical pass records the damage it read and
    writes it into ``Velocity``, so the accepted mechanical state names its input iterate.
    """

    _RESIDUALS = (0.5, 0.1, 0.3)

    def _run_step(self, policy: str | None) -> tuple[Any, Any, SimpleNamespace]:
        config = _make_config(max_stagger=3, stagger_tol=1e-6)
        if policy is not None:
            config.solver.damage.on_stagger_failure = policy
        sim = _make_sim()
        sim.Phi = _ArrayField(np.zeros(8))
        sim.Velocity = _ArrayField(np.zeros((8, 3)))
        comp = _make_components(sim, has_pf=True)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()
        seen: list[float] = []

        def mech_pass() -> None:
            phi_in = float(sim.Phi.to_numpy()[0])
            seen.append(phi_in)
            sim.Velocity.from_numpy(np.full((8, 3), phi_in))

        k = {"n": 0}

        def pf_solve(*_args: Any, **_kwargs: Any) -> float:
            i = k["n"]
            k["n"] += 1
            sim.Phi.from_numpy(np.full(8, 10.0 * (i + 1)))
            return self._RESIDUALS[i]

        strategy._mechanical_step = mech_pass
        strategy._enforce_irreversibility = lambda *_a, **_k: None
        with patch(_HELPER_PATCH, side_effect=pf_solve):
            result = strategy._step()
        return result, strategy, SimpleNamespace(sim=sim, seen=seen)

    def test_default_is_accept_best(self):
        result, _strategy, run = self._run_step(None)
        assert not result.converged
        # Iterate 2 (residual 0.1) is rebuilt: its pass re-run with its input phi_1 = 10.
        assert run.seen == [0.0, 10.0, 20.0, 10.0]
        np.testing.assert_allclose(run.sim.Velocity.to_numpy(), 10.0)
        np.testing.assert_allclose(run.sim.Phi.to_numpy(), 20.0)
        assert result.metadata["stagger_residual"] == pytest.approx(0.1)
        assert result.metadata["stagger_residual_last"] == pytest.approx(0.3)

    def test_accept_last_keeps_the_last_iterate(self):
        result, _strategy, run = self._run_step("accept_last")
        assert run.seen == [0.0, 10.0, 20.0]
        np.testing.assert_allclose(run.sim.Velocity.to_numpy(), 20.0)
        np.testing.assert_allclose(run.sim.Phi.to_numpy(), 30.0)
        assert result.metadata["stagger_residual"] == pytest.approx(0.3)

    def test_raise_stops_the_run(self):
        with pytest.raises(RuntimeError, match="on_stagger_failure='raise'"):
            self._run_step("raise")

    def test_unconverged_steps_are_counted(self, caplog):
        _result, strategy, _run = self._run_step("accept_best")
        assert strategy._stagger_failures == 1
        assert strategy._stagger_residual_max == pytest.approx(0.1)
        strategy._step_count = 1
        with caplog.at_level("WARNING"):
            strategy.finalize()
        assert "1 of 1 steps hit max_stagger=3" in caplog.text

    def test_schema_default_and_choices(self):
        from tifem.Sim_managers.config.schema import DamageSolverConfig

        assert DamageSolverConfig().on_stagger_failure == "accept_best"
        with pytest.raises(ValueError):
            DamageSolverConfig(on_stagger_failure="ignore")


# ---------------------------------------------------------------------------
# Output fields
# ---------------------------------------------------------------------------
class TestPFFOutputFields:
    def test_includes_phi_and_history(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()
        assert "phi" in fields
        assert "history" in fields
        assert "displacement" in fields


# ---------------------------------------------------------------------------
# State swap
# ---------------------------------------------------------------------------
class TestPFFSwap:
    def test_uses_swap_kernel(self):
        config = _make_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()
        strategy._swap_state()
        sim.Swap.assert_called_once()

    def test_numpy_fallback_includes_phi(self):
        config = _make_config()
        sim = _make_sim()
        del sim.Swap
        sim.Phi.to_numpy.return_value = np.ones(8) * 0.5
        comp = _make_components(sim)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()
        strategy._swap_state()

        sim.Phi0.from_numpy.assert_called_once()
        np.testing.assert_allclose(sim.Phi0.from_numpy.call_args[0][0], 0.5)


# ---------------------------------------------------------------------------
# Coupled stagger loop (P5-2)
# ---------------------------------------------------------------------------
_HELPER_PATCH = "tifem.Sim_managers.strategies.explicit_dynamic_pff.solve_phase_field"


def _build_coupled_strategy(
    *, max_stagger: int = 1, stagger_tol: float = 1e-6
) -> tuple[ExplicitDynamicPFFStrategy, MagicMock, SimpleNamespace]:
    """Helper: build a coupled-mode strategy already through ``initialize()``."""
    config = _make_config(
        max_stagger=max_stagger,
        stagger_tol=stagger_tol,
        coupled=True,
        solver_approach="damage_solver",
    )
    sim = _make_sim(coupled=True)
    comp = _make_components(sim, has_pf=True, coupled=True)
    strategy = ExplicitDynamicPFFStrategy(config, comp)
    strategy.initialize()
    assert strategy._coupled_pf is True
    return strategy, sim, comp


class TestPFFCoupledStep:
    """Coupled-mode stagger loop."""

    def test_coupled_step_invokes_two_solve_phase_field_calls_per_stagger_iter(self):
        """Coupled: ``_step()`` invokes ``solve_phase_field`` twice per stagger iter — once with ``fields=SPALL`` then once with ``fields=SHEAR``."""
        strategy, _sim, _comp = _build_coupled_strategy(max_stagger=1)

        # Return a phi-change well above stagger_tol so the loop runs the
        # full configured max_stagger range and we measure the
        # per-iteration call count cleanly.
        with patch(_HELPER_PATCH, return_value=1.0) as mock_solve:
            strategy._step()

        assert mock_solve.call_count == 2
        seen_fields = [c.kwargs["fields"] for c in mock_solve.call_args_list]
        assert seen_fields == [SPALL, SHEAR]

    def test_coupled_step_calls_enforce_irreversibility_twice_per_iter(self):
        """Coupled: ``_enforce_irreversibility`` fires once per driver per stagger iter, in SPALL-then-SHEAR order."""
        strategy, _sim, _comp = _build_coupled_strategy(max_stagger=1)

        seen_tags: list = []
        original = strategy._enforce_irreversibility

        def _tracked(field_tag=SPALL):
            seen_tags.append(field_tag)
            return original(field_tag)

        strategy._enforce_irreversibility = _tracked  # type: ignore[assignment]

        with patch(_HELPER_PATCH, return_value=1.0):
            strategy._step()

        assert seen_tags == [SPALL, SHEAR]

    def test_coupled_combined_max_convergence_check(self):
        """Coupled: stagger convergence uses ``max(dphi_s, dphi_sh)``."""
        strategy, _sim, _comp = _build_coupled_strategy(max_stagger=3, stagger_tol=1e-3)

        # Cycle: small spall (would converge alone) + large shear (must
        # block convergence). Two values per iter → two iters needed.
        with patch(
            _HELPER_PATCH,
            side_effect=[1e-9, 1.0, 1e-9, 1.0, 1e-9, 1.0],
        ) as mock_solve:
            result = strategy._step()

        assert result.converged is False
        assert result.iterations == 3
        assert mock_solve.call_count == 6  # 2 per iter * 3 iters

        # Now flip shear under tol and confirm convergence on first iter.
        strategy_b, _, _ = _build_coupled_strategy(max_stagger=3, stagger_tol=1e-3)
        with patch(_HELPER_PATCH, side_effect=[1e-9, 1e-9]) as mock_solve2:
            result_b = strategy_b._step()
        assert result_b.converged is True
        assert result_b.iterations == 1
        assert mock_solve2.call_count == 2

    def test_coupled_step_real_compile_end_to_end(self):
        """Real-compile coupled ``_step()`` — guards against unallocated ``Phi_shear`` JIT crashes."""
        ti = pytest.importorskip("taichi")
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        n_nodes = 4

        # Build a sim with real Taichi 1-D scalar fields for every PF
        # quadruple the coupled path resolves.
        sim = MagicMock()
        sim.h_min = 0.01
        sim.compute_dt_CFL.return_value = 1e-5
        sim.lumped_mass_matrix = MagicMock()
        # Mechanical mocks unchanged (numpy-backed)
        for name in [
            "Displacement",
            "Displacement0",
            "Velocity",
            "Velocity0",
            "Acceleration",
            "Stress",
            "Strain",
        ]:
            field = MagicMock()
            field.to_numpy.return_value = np.zeros((n_nodes, 3))
            setattr(sim, name, field)
        force = MagicMock()
        force.to_numpy.return_value = np.zeros((n_nodes, 3))
        sim.Force = force
        sim.Mass = MagicMock()
        sim.Mass.to_numpy.return_value = np.ones(n_nodes)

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

        sim.Update_Displacement = MagicMock()
        sim.Apply_Disp = MagicMock()
        sim.Update = MagicMock()
        sim.Force_update = MagicMock()
        sim.Update_Acc_Vel = MagicMock()
        sim.Apply_Vel = MagicMock()
        sim.Swap = MagicMock()

        # PF op mock — assemble + matvec are no-ops; A is identity-ish
        # via a placeholder (the helper's ``set_operator`` callback is
        # only called by a real ConstrainedDamageBase; here damage solver
        # is a MagicMock too).
        config = _make_config(
            max_stagger=1,
            stagger_tol=1e-3,
            coupled=True,
            solver_approach="damage_solver",
        )
        comp = _make_components(sim, has_pf=True, coupled=True)
        # Patch the damage solver away from a MagicMock-with-set_rhs to a
        # bare object so the helper's constrained path is short-circuited
        # by ``set_rhs`` falsy/no-op semantics. Easier: drive it through
        # the helper but set the damage_solver to None so the inner solve
        # is a no-op while we still exercise the full assembly /
        # delta-phi codepath end-to-end.
        comp.solvers.damage = None

        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()
        assert strategy._coupled_pf is True
        assert strategy._pf_op_shear is comp.fe_operators["phase_field_shear"]

        # One full _step() must complete without raising — the safeguard
        # against an unallocated Phi_shear JIT-attribute crash.
        result = strategy._step()
        assert isinstance(result, StepResult)
        # damage_solver=None means dphi_s == dphi_sh == 0 → converged True.
        assert result.converged is True


# ---------------------------------------------------------------------------
# Coupled output emission (P5-2)
# ---------------------------------------------------------------------------
class TestPFFCoupledOutput:
    """Output emission."""

    def test_coupled_output_emits_phi_spall_and_phi_shear(self):
        """Coupled output dict has ``phi_spall`` and ``phi_shear`` keys and *no* ``phi_total`` alias."""
        config = _make_config(coupled=True, solver_approach="damage_solver")
        sim = _make_sim(coupled=True)
        comp = _make_components(sim, has_pf=True, coupled=True)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()

        assert "phi_spall" in fields
        assert "phi_shear" in fields
        assert "phi_total" not in fields
        # Single-mode aliases must NOT leak into coupled output.
        assert "phi" not in fields
        assert "phase_field" not in fields

    def test_coupled_output_includes_history_spall_history_shear_when_allocated(self):
        """Coupled mode with ``solver_approach='history'`` (or ``initial_damage`` set) emits both ``history_spall`` and ``history_shear``."""
        # History mode → both history fields emitted.
        config_hist = _make_config(coupled=True, solver_approach="history")
        sim = _make_sim(coupled=True)
        comp = _make_components(sim, has_pf=True, coupled=True)
        strategy = ExplicitDynamicPFFStrategy(config_hist, comp)
        strategy.initialize()
        fields_hist = strategy._get_output_fields()
        assert "history_spall" in fields_hist
        assert "history_shear" in fields_hist
        # Old single-mode key must not leak through.
        assert "history" not in fields_hist

    def test_single_mode_output_unchanged_emits_phi_phase_field(self):
        """Single mode emits ``phi`` + ``phase_field`` alias (legacy keys) and no coupled ``phi_spall`` / ``phi_shear``."""
        config = _make_config(coupled=False, solver_approach="damage_solver")
        sim = _make_sim(coupled=False)
        comp = _make_components(sim, has_pf=True, coupled=False)
        strategy = ExplicitDynamicPFFStrategy(config, comp)
        strategy.initialize()

        fields = strategy._get_output_fields()

        assert "phi" in fields
        assert "phase_field" in fields
        assert "phi_spall" not in fields
        assert "phi_shear" not in fields
        assert "phi_total" not in fields


ti = pytest.importorskip("taichi")


_NN = 8  # single hex8 element → 8 nodes


@pytest.fixture(scope="module", autouse=True)
def _ti_init():
    """Initialise Taichi with f64 (reference path) once for this module."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, random_seed=0)
    yield


def _real_fields(n: int = _NN):
    """Allocate real f64 Taichi scalar fields for the nodal PF state."""
    phi = ti.field(ti.f64, shape=n)
    phi0 = ti.field(ti.f64, shape=n)
    force = ti.field(ti.f64, shape=n)
    mass = ti.field(ti.f64, shape=n)
    return phi, phi0, force, mass


def _make_strategy_with_fields(
    *,
    R: np.ndarray,
    mass: np.ndarray,
    phi0: np.ndarray,
    dt: float,
):
    """Build a strategy wired to real Taichi fields and a stub PF operator.

    The stub PF operator's ``assemble_residual`` writes the prescribed
    constant residual ``R`` into ``sim.Force_phi`` (mimicking ``PF_R``),
    so the forward-Euler sweep operates on a known, controllable driver.
    Returns ``(strategy, sim)``.
    """
    phi_f, phi0_f, force_f, mass_f = _real_fields(len(R))
    phi_f.from_numpy(phi0.astype(np.float64))  # phi starts at phi0
    phi0_f.from_numpy(phi0.astype(np.float64))
    mass_f.from_numpy(mass.astype(np.float64))
    force_f.fill(0.0)

    R64 = R.astype(np.float64)

    def _assemble_residual(x=None, state=None, out_r=None):
        # Mimic PFIntegratorBase.PF_R: write R = +∂Π/∂φ into Force_phi.
        force_f.from_numpy(R64)

    sim = SimpleNamespace(
        Phi=phi_f,
        Phi0=phi0_f,
        Force_phi=force_f,
        Mass_phi=mass_f,
    )
    pf_op = SimpleNamespace(
        integrator=SimpleNamespace(),
        update_operator=MagicMock(),
        assemble_residual=MagicMock(side_effect=_assemble_residual),
    )

    # Construct without running the full initialize(): set just what the
    # forward-Euler sweep / _step touch.
    strategy = ExplicitForwardEulerPFFStrategy.__new__(ExplicitForwardEulerPFFStrategy)
    strategy._sim = sim
    strategy._pf_op = pf_op
    strategy._pf_op_shear = None
    strategy._coupled_pf = False
    strategy._uses_history = False
    strategy._dt = dt
    strategy._time = 0.0
    strategy._step_count = 0
    return strategy, sim


# ---------------------------------------------------------------------------
# single-element forward-Euler matches analytic update
# ---------------------------------------------------------------------------
def test_single_element_forward_euler_matches_analytic():
    """One forward-Euler step matches φ₀ − dt·R/Mass_phi (rtol=1e-10)."""
    n = _NN
    phi0 = np.full(n, 0.2)
    R = np.full(n, 0.5)  # positive driver
    mass = np.full(n, 2.0)
    dt = 0.1

    strategy, sim = _make_strategy_with_fields(R=R, mass=mass, phi0=phi0, dt=dt)
    strategy._forward_euler_damage(SPALL)

    expected = phi0 - dt * (R / mass)  # MINUS sign
    # phi0=0.2 - 0.1*(0.5/2.0)=0.2-0.025=0.175 ; >0, <phi0? no: 0.175<0.2 so
    # irreversibility clamps it back UP to phi0. So expected_after_irrev:
    expected_irrev = np.maximum(expected, phi0)
    got = sim.Phi.to_numpy()
    np.testing.assert_allclose(got, expected_irrev, rtol=1e-10)


def test_single_element_forward_euler_grows_when_driver_negative():
    """A NEGATIVE R drives φ UP (φ₀ − dt·R increases φ)."""
    n = _NN
    phi0 = np.full(n, 0.2)
    R = np.full(n, -4.0)  # negative → φ grows
    mass = np.full(n, 2.0)
    dt = 0.1

    strategy, sim = _make_strategy_with_fields(R=R, mass=mass, phi0=phi0, dt=dt)
    strategy._forward_euler_damage(SPALL)

    expected = phi0 - dt * (R / mass)  # 0.2 - 0.1*(-2.0) = 0.4
    expected = np.minimum(np.maximum(expected, phi0), 1.0)
    got = sim.Phi.to_numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-10)
    assert np.all(got > phi0)  # damage grew


# ---------------------------------------------------------------------------
# φ bounded [0,1] across many steps
# ---------------------------------------------------------------------------
def test_phi_bounded_zero_one_over_multiple_steps():
    """φ stays in [0,1] across N steps with varying R and dt."""
    n = _NN
    rng = np.random.default_rng(0)
    phi0 = np.zeros(n)
    mass = np.full(n, 1.0)

    strategy, sim = _make_strategy_with_fields(R=np.zeros(n), mass=mass, phi0=phi0, dt=0.1)

    for _ in range(100):
        # Snapshot current φ as the new φ₀ (irreversibility baseline).
        cur = sim.Phi.to_numpy()
        sim.Phi0.from_numpy(cur)
        # Random driver (can be large + or large −) and random dt.
        R = rng.uniform(-50.0, 50.0, size=n)
        strategy._dt = float(rng.uniform(1e-3, 1.0))
        strategy._pf_op.assemble_residual.side_effect = (
            lambda x=None, state=None, out_r=None, _R=R.astype(np.float64): (
                sim.Force_phi.from_numpy(_R)
            )
        )
        strategy._forward_euler_damage(SPALL)
        phi = sim.Phi.to_numpy()
        assert np.all(phi >= 0.0 - 1e-12), f"phi underflow: {phi.min()}"
        assert np.all(phi <= 1.0 + 1e-12), f"phi overflow: {phi.max()}"


# ---------------------------------------------------------------------------
# irreversibility: φ monotonic non-decreasing
# ---------------------------------------------------------------------------
def test_irreversibility_phi_monotonic_nondecreasing():
    """φ never decreases across steps, even with healing-direction R."""
    n = _NN
    rng = np.random.default_rng(1)
    phi0 = np.full(n, 0.3)
    mass = np.full(n, 1.0)

    strategy, sim = _make_strategy_with_fields(R=np.zeros(n), mass=mass, phi0=phi0, dt=0.05)

    prev = sim.Phi.to_numpy().copy()
    for _ in range(50):
        sim.Phi0.from_numpy(prev)  # irreversibility baseline = last φ
        # Cycle driver sign so some steps want to heal (R>0 → φ down).
        R = rng.uniform(-5.0, 5.0, size=n)
        strategy._pf_op.assemble_residual.side_effect = (
            lambda x=None, state=None, out_r=None, _R=R.astype(np.float64): (
                sim.Force_phi.from_numpy(_R)
            )
        )
        strategy._forward_euler_damage(SPALL)
        new = sim.Phi.to_numpy()
        assert np.all(new >= prev - 1e-12), "φ backslid (irreversibility broken)"
        prev = new.copy()


# ---------------------------------------------------------------------------
# SIGN GUARD: tensile driver (R>0) grows damage (φ decreases pre-clamp)
# ---------------------------------------------------------------------------
def test_sign_guard_tensile_driver_does_not_heal():
    """Tensile driver R>0 must NOT raise φ above φ₀."""
    n = _NN
    phi0 = np.full(n, 0.5)
    R = np.full(n, 1.0)  # tensile / positive ∂Π/∂φ
    mass = np.full(n, 1.0)
    dt = 0.1

    phi_f, phi0_f, force_f, mass_f = _real_fields(n)
    phi_f.from_numpy(phi0)
    phi0_f.from_numpy(phi0)  # φ₀ is the irreversibility baseline
    force_f.from_numpy(R.astype(np.float64))
    mass_f.from_numpy(mass)

    _forward_euler_damage_kernel(phi_f, phi0_f, force_f, mass_f, dt)
    got = phi_f.to_numpy()

    # Correct MINUS sign: raw step downward → irreversibility pins φ at φ₀.
    np.testing.assert_allclose(got, phi0, rtol=1e-10)
    # The plus-sign bug would have produced φ₀ + dt·R/m = 0.6 — assert we
    # are NOWHERE near it (the sign guard).
    flipped = phi0 + dt * (R / mass)  # 0.6 — what a sign flip would yield
    assert np.all(got < flipped - 1e-6), (
        f"SIGN ERROR: φ rose toward the plus-sign value {flipped.tolist()!r} (healing!); a "
        f"flipped (+) sign is masked by clamp+irreversibility. Got φ={got.tolist()!r}"
    )


def test_sign_guard_compressive_driver_grows_damage():
    """A NEGATIVE driver R<0 GROWS φ (φ₀ − dt·R, R<0 ⇒ up)."""
    n = _NN
    phi0 = np.full(n, 0.4)
    R = np.full(n, -2.0)  # compressive / negative driver
    mass = np.full(n, 1.0)
    dt = 0.1

    phi_f, phi0_f, force_f, mass_f = _real_fields(n)
    phi_f.from_numpy(phi0)
    phi0_f.from_numpy(phi0)
    force_f.from_numpy(R.astype(np.float64))
    mass_f.from_numpy(mass)

    _forward_euler_damage_kernel(phi_f, phi0_f, force_f, mass_f, dt)
    got = phi_f.to_numpy()

    expected = np.minimum(np.maximum(phi0 - dt * (R / mass), phi0), 1.0)  # 0.6
    np.testing.assert_allclose(got, expected, rtol=1e-10)
    assert np.all(got > phi0), "negative driver failed to grow φ (sign flip!)"


def test_sign_guard_full_sweep_irreversibility_holds_under_tensile():
    """Under tensile R, φ never increases (no healing)."""
    n = _NN
    phi0 = np.full(n, 0.5)
    R = np.full(n, 1.0)
    mass = np.full(n, 1.0)
    strategy, sim = _make_strategy_with_fields(R=R, mass=mass, phi0=phi0, dt=0.1)
    strategy._forward_euler_damage(SPALL)
    got = sim.Phi.to_numpy()
    # Correct sign: raw step is downward → irreversibility pins φ at φ₀.
    np.testing.assert_allclose(got, phi0, rtol=1e-10)
    assert np.all(got <= phi0 + 1e-12), "tensile R healed the crack (sign flip!)"


# ---------------------------------------------------------------------------
# no inner solve; iterations == 1
# ---------------------------------------------------------------------------
def test_no_inner_solve_iterations_equals_one():
    """_step takes one forward-Euler sweep, never an inner PF solve."""
    n = _NN
    phi0 = np.zeros(n)
    R = np.full(n, 0.5)
    mass = np.full(n, 1.0)
    strategy, _sim = _make_strategy_with_fields(R=R, mass=mass, phi0=phi0, dt=0.1)

    # Stub the inherited side-effecting steps so _step runs without a real
    # mechanical operator / BC / swap stack.
    strategy._resolve_explicit_dt = MagicMock(return_value=0.1)
    strategy._update_bcs = MagicMock()
    strategy._mechanical_step = MagicMock()
    strategy._update_history = MagicMock()
    strategy._enforce_irreversibility = MagicMock()
    strategy._apply_damage_dirichlet = MagicMock()
    strategy._swap_state = MagicMock()

    # Tripwires: any inner-solve entry point must NOT be called.
    strategy._solve_phase_field = MagicMock(
        side_effect=AssertionError("_solve_phase_field must NOT be called")
    )
    damage_solver = MagicMock()
    damage_solver.solve.side_effect = AssertionError("damage solver must NOT solve")
    strategy._components = SimpleNamespace(solvers=SimpleNamespace(damage=damage_solver))

    result = strategy._step()

    assert isinstance(result, StepResult)
    assert result.iterations == 1
    assert result.converged is True
    strategy._solve_phase_field.assert_not_called()
    damage_solver.solve.assert_not_called()
    # Exactly one residual assembly (the forward-Euler driver), no solve loop.
    assert strategy._pf_op.assemble_residual.call_count == 1


def test_step_advances_damage_via_forward_euler():
    """_step actually moves φ via the forward-Euler sweep (end-to-end)."""
    n = _NN
    phi0 = np.zeros(n)
    R = np.full(n, -3.0)  # negative → φ grows from 0
    mass = np.full(n, 1.0)
    strategy, sim = _make_strategy_with_fields(R=R, mass=mass, phi0=phi0, dt=0.1)

    strategy._resolve_explicit_dt = MagicMock(return_value=0.1)
    strategy._update_bcs = MagicMock()
    strategy._mechanical_step = MagicMock()
    strategy._update_history = MagicMock()
    strategy._enforce_irreversibility = MagicMock()
    strategy._apply_damage_dirichlet = MagicMock()
    strategy._swap_state = MagicMock()

    strategy._step()
    got = sim.Phi.to_numpy()
    expected = np.minimum(np.maximum(phi0 - 0.1 * (R / mass), 0.0), 1.0)  # 0.3
    np.testing.assert_allclose(got, expected, rtol=1e-10)


# ---------------------------------------------------------------------------
# nonfinite values stop the step
# ---------------------------------------------------------------------------
def _stub_step(strategy) -> None:
    """Leave only the damage update of ``_step`` real."""
    strategy._resolve_explicit_dt = MagicMock(return_value=strategy._dt)
    for name in (
        "_update_bcs",
        "_mechanical_step",
        "_update_history",
        "_enforce_irreversibility",
        "_apply_damage_dirichlet",
        "_swap_state",
    ):
        setattr(strategy, name, MagicMock())


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "minus_inf"])
@pytest.mark.parametrize("driver", ["spall", "shear"])
def test_nonfinite_residual_stops_the_forward_euler_step(driver, invalid):
    """Either driver's residual, NaN or infinite, raises before the state is accepted."""
    n = _NN
    phi0, mass = np.full(n, 0.2), np.full(n, 1.0)
    clean = np.full(n, -1.0)
    bad = clean.copy()
    bad[3] = invalid
    strategy, sim = _make_strategy_with_fields(
        R=bad if driver == "spall" else clean, mass=mass, phi0=phi0, dt=0.1
    )
    other, shear = _make_strategy_with_fields(
        R=bad if driver == "shear" else clean, mass=mass, phi0=phi0, dt=0.1
    )
    sim.Phi_shear, sim.Phi0_shear = shear.Phi, shear.Phi0
    sim.Force_phi_shear, sim.Mass_phi_shear = shear.Force_phi, shear.Mass_phi
    strategy._pf_op_shear, strategy._coupled_pf = other._pf_op, True
    _stub_step(strategy)

    named, clean_name = "Phi (Force_phi)", "Phi_shear (Force_phi_shear)"
    if driver == "shear":
        named, clean_name = clean_name, named
    with pytest.raises(RuntimeError, match="nonfinite") as error:
        strategy._step()
    assert named in str(error.value) and clean_name not in str(error.value)
    strategy._swap_state.assert_not_called()


def test_nonfinite_residual_stops_the_staggered_step():
    """The staggered solve leaves its residual in ``Force_phi``, where the same check reads it."""
    n = _NN
    residual = np.zeros(n)
    residual[3] = np.nan
    forward_euler, _sim = _make_strategy_with_fields(
        R=residual, mass=np.ones(n), phi0=np.zeros(n), dt=0.1
    )
    strategy = ExplicitDynamicPFFStrategy.__new__(ExplicitDynamicPFFStrategy)
    strategy.__dict__.update(forward_euler.__dict__)
    strategy._max_stagger, strategy._stagger_tol = 1, 1.0e-6
    strategy._on_stagger_failure = "accept_last"
    strategy._solve_phase_field = lambda _tag: strategy._pf_op.assemble_residual() or 0.0
    _stub_step(strategy)
    with pytest.raises(RuntimeError, match=r"nonfinite.*Phi \(Force_phi\)"):
        strategy._step()


def test_nonfinite_drive_is_read_behind_the_history_maximum():
    """``max(H, H0)`` drops a NaN drive, so the history route checks the accumulated drives.

    Eroded elements are left out, as in the residual assembly.
    """
    n = _NN
    strategy, sim = _make_strategy_with_fields(
        R=np.zeros(n), mass=np.ones(n), phi0=np.zeros(n), dt=0.1
    )
    sim.W_p_dev = ti.field(ti.f64, shape=(2, 8))
    sim.W_p_dev[1, 5] = np.nan
    strategy._uses_history = True
    _stub_step(strategy)
    with pytest.raises(RuntimeError, match=r"nonfinite.*damage drive \(W_p_dev\)"):
        strategy._step()

    eroded = ti.field(ti.i8, shape=2)
    eroded[1] = 1
    strategy._pf_op.integrator._erosion = True
    strategy._pf_op.integrator._f_eroded = eroded
    strategy._step()
