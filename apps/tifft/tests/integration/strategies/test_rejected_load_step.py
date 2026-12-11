"""Rejected load steps are whole-step atomic: mechanics, PFF and caller-owned rejections roll back.

A rejected F- or strain-controlled step restores every committed field, cache
and solver carrier, yields nothing and stops the schedule; ``step_accept_fn``
runs once per step after the stagger loop and can reject through the same
rollback.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tifft.Sim_managers.config.schema import DamageSolverConfig, PhiSolverConfig, SimConfig
from tifft.Sim_managers.strategies import (
    MacroDeformationGradientStrategy,
    MacroStrainStrategy,
)
from tifft.Sim_managers.unified_manager import UnifiedSimManager


class _RejectFirstBridgeBoundary:
    """Transactional stand-in for the production strategy/bridge callback seam."""

    def __init__(self, initial_macro: np.ndarray) -> None:
        self.committed_macro = initial_macro.copy()
        self.committed_field = np.full((2, 2, 2), 3.0)
        self.committed_history = np.full((2,), 7.0)
        self.calls: list[tuple[int, np.ndarray, float]] = []

    def mech_step(self, step_idx: int, increment: np.ndarray, dt: float) -> dict:
        """Reject step zero without mutating committed bridge-owned state."""
        increment = np.asarray(increment, dtype=np.float64)
        self.calls.append((step_idx, increment.copy(), dt))
        if step_idx == 0:
            return {
                "converged": False,
                "newton_iterations": 4,
                "residual": 2.5e-3,
                "applied_strain_norm": float(np.linalg.norm(increment)),
            }

        self.committed_macro += increment
        self.committed_field += 1.0
        self.committed_history += 1.0
        return {
            "converged": True,
            "newton_iterations": 2,
            "residual": 1.0e-12,
            "applied_strain_norm": float(np.linalg.norm(increment)),
        }


class _MutatingPFF:
    """Deterministic PFF stand-in that mutates the live bridge phi field."""

    def __init__(self, phi_increment: float = 0.05) -> None:
        self.phi_increment = float(phi_increment)
        self.calls: list[dict[str, Any]] = []

    def solve(self, **state: Any) -> dict[str, Any]:
        self.calls.append(state)
        phi = state["phi"]
        phi_np = np.asarray(phi.to_numpy()).copy()
        phi_np += self.phi_increment
        phi.from_numpy(phi_np)
        return {"converged": True}


class _RaisingPFF(_MutatingPFF):
    """Mutate live damage, then raise to exercise exception rollback."""

    def solve(self, **state: Any) -> dict[str, Any]:
        super().solve(**state)
        raise RuntimeError("hostile PFF exception after mutation")


class _OutputSpy:
    """Record strategy emissions without writing output files."""

    def __init__(self) -> None:
        self.dumps: list[tuple[int, float]] = []

    @staticmethod
    def should_dump(step: int, time: float) -> bool:
        return True

    def dump(self, *, step: int, fields: dict, grid: Any, time: float) -> None:
        self.dumps.append((step, time))


class _OverridePFFBoundary:
    """Own all mutable state and atomic hooks for a damage override path."""

    def __init__(self) -> None:
        self.macro_xx = 0.0
        self.phi = np.zeros(4, dtype=np.float64)
        self.phi_prev = np.zeros(4, dtype=np.float64)
        self.mech_calls = 0
        self.loading_calls: list[int] = []
        self.field_calls: list[int] = []
        self._snapshot: tuple[float, np.ndarray, np.ndarray] | None = None

    def loading_fn(self, step_idx: int) -> np.ndarray:
        self.loading_calls.append(step_idx)
        return np.diag([0.01, 0.0, 0.0])

    def mech_step(self, step_idx: int, increment: np.ndarray, dt: float) -> dict:
        self.mech_calls += 1
        self.macro_xx += float(np.asarray(increment)[0, 0])
        return {"converged": self.mech_calls == 1}

    def mech_reequilibrate(self, step_idx: int, dt: float) -> dict:
        self.mech_calls += 1
        return {"converged": False}

    def pff_state_provider(self, step_idx: int) -> dict[str, Any]:
        return {
            "stress": None,
            "strain": None,
            "phi": self.phi,
            "phi_prev": self.phi_prev,
        }

    @staticmethod
    def pff_operator_builder(stress: Any, strain: Any, phi: Any) -> Any:
        return lambda y, x: None

    @staticmethod
    def pff_rhs_builder(stress: Any, strain: Any, phi: Any) -> Any:
        return phi

    def field_provider(self, step_idx: int) -> dict[str, Any]:
        self.field_calls.append(step_idx)
        return {}

    def begin(self) -> None:
        assert self._snapshot is None
        self._snapshot = (self.macro_xx, self.phi.copy(), self.phi_prev.copy())

    def rollback(self) -> None:
        assert self._snapshot is not None
        self.macro_xx, phi, phi_prev = self._snapshot
        np.copyto(self.phi, phi)
        np.copyto(self.phi_prev, phi_prev)
        self._snapshot = None

    def commit(self) -> None:
        assert self._snapshot is not None
        self._snapshot = None


class _ArrayMutatingPFF:
    """Mutate an override-owned NumPy damage carrier in place."""

    def __init__(self) -> None:
        self.calls = 0

    def solve(self, **state: Any) -> dict[str, Any]:
        self.calls += 1
        state["phi"] += 0.2
        return {"converged": True}


def _damage_manager(tmp_path: Any, **overrides: Any) -> UnifiedSimManager:
    """Build a live 4^3 elastic-PFF manager with two outer staggers."""
    cfg = SimConfig.model_validate(
        {
            "version": "1.0",
            "name": "rejected_load_step_pff_transaction",
            # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
            "allow_pfczm_nonconvex_onset": True,
            "grid": {"dims": (4, 4, 4), "spacing": 0.25, "periodic": True},
            "physics": {
                "mechanics": {"enabled": True, "analysis_type": "quasi_static"},
                "damage": {
                    "enabled": True,
                    "model": "phase_field",
                    "coupling": "staggered",
                },
            },
            "materials": [
                {
                    "id": 0,
                    "type": "Elastic",
                    "Elastic": {"K": 10.0, "G": 4.0},
                    "PF_model": {
                        "pf_type": "spall",
                        "params": {"Gc": 1.0, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0},
                    },
                },
                {
                    "id": 1,
                    "type": "Elastic",
                    "Elastic": {"K": 20.0, "G": 8.0},
                },
            ],
            "microstructure": {
                "type": "random_spheres",
                "params": {
                    "nphases": 2,
                    "volume_fraction": 0.05,
                    "r_min": 1.0,
                    "r_max": 1.5,
                    "seed": 0,
                },
            },
            "loading": {
                "control": "strain",
                "components": [
                    {"field": "eps_xx", "value": 0.01},
                    {"field": "eps_yy", "value": 0.0},
                    {"field": "eps_zz", "value": 0.0},
                    {"field": "eps_xy", "value": 0.0},
                    {"field": "eps_yz", "value": 0.0},
                    {"field": "eps_zx", "value": 0.0},
                ],
            },
            "solver": {
                "time": {"total": 0.5, "n_steps": 1, "dt": 0.5},
                "fft": {"backend": "pytorch"},
                "mechanical": {
                    "linear_solver": "cg",
                    "rtol": 1.0e-8,
                    "maxiter": 50,
                },
                "damage": {
                    "type": "staggered_iteration",
                    "max_stagger": 2,
                    "stagger_tol": 1.0e-300,
                    "phi_solver": {
                        "type": "fista",
                        "rtol": 1.0e-6,
                        "maxiter": 20,
                        "preconditioner": "none",
                    },
                },
            },
            "output": {
                "directory": str(tmp_path),
                "format": "npz",
                "fields": ["stress", "strain", "damage_full"],
                "frequency": 1,
                "mode": "step_count",
            },
        }
    )
    return UnifiedSimManager(config=cfg, **overrides)


def _prepare_solver_carriers(bridge: Any) -> None:
    """Allocate and seed every SimManager/NewtonKrylov Taichi carrier."""
    manager = bridge._sim_manager
    assert manager is not None
    manager._ensure_nk()
    assert manager._nk is not None
    assert manager._nk_F is not None
    sentinel = 0.125
    for owner in (manager, manager._nk):
        for value in vars(owner).values():
            if hasattr(value, "to_numpy") and hasattr(value, "fill"):
                value.fill(sentinel)
                sentinel += 0.125


def _bridge_state(bridge: Any) -> dict[str, Any]:
    """Capture physical, tensor, diagnostic, and solver transaction state."""
    sd = bridge.sim_data
    manager = bridge._sim_manager
    assert manager is not None
    nk = manager._nk
    fields = {
        "strain": sd.strain,
        "strain_nr": sd.strain_nr,
        "stress": sd.stress,
        "damage": sd.damage,
        "History": sd.History,
        "strain_t": sd.strain_t,
        "stress_t": sd.stress_t,
        "stress_new": sd.stress_new,
        "peeq": sd.peeq,
        "peeq_new": sd.peeq_new,
        "temperature": sd.El_Temp,
        "temperature_new": sd.temperature_new,
        "Cep_cache": sd.Cep_cache,
        "damage_prev": bridge.damage_prev,
        "history_prev": bridge.history_prev,
        "damage_full": bridge.damage_full,
        "damage_prev_full": bridge.damage_prev_full,
    }
    state: dict[str, Any] = {
        name: np.asarray(field.to_numpy()).copy() for name, field in fields.items()
    }
    for tensor_name, tensor in (("res1", sd.res1), ("res2", sd.res2)):
        state[f"tensor.{tensor_name}"] = tensor.detach().cpu().numpy().copy()
    owners = [("manager", manager)]
    if nk is not None:
        owners.append(("nk", nk))
    for owner_name, owner in owners:
        for field_name, field in vars(owner).items():
            if hasattr(field, "to_numpy"):
                state[f"{owner_name}.{field_name}"] = np.asarray(field.to_numpy()).copy()
    required_carriers = {
        "manager._correction",
        "manager._strain_step_start",
        "manager._strain_nr_step_start",
    }
    if nk is not None:
        required_carriers.update(
            {
                "manager._nk_F",
                "nk.tmp",
                "nk.tmp2",
                "nk.delta",
                "nk.F_temp",
                "nk.x_temp",
                "nk.x_trial",
                "nk.F_trial",
            }
        )
    assert required_carriers <= state.keys()
    for name in ("_converged", "_last_newton_iters", "_last_residual"):
        state[f"manager.{name}.exists"] = hasattr(manager, name)
        if hasattr(manager, name):
            state[f"manager.{name}.value"] = getattr(manager, name)
    state["manager._nk.is_none"] = manager._nk is None
    state["manager._nk_F.is_none"] = manager._nk_F is None
    if nk is not None:
        state["manager._nk.identity"] = id(manager._nk)
        for name in (
            "_step_idx",
            "x",
            "F",
            "_F_norm_old",
            "_eta_old",
            "_tol_current",
            "_F_history",
            "armijo_c1",
        ):
            state[f"nk.{name}.exists"] = hasattr(nk, name)
            if hasattr(nk, name):
                value = getattr(nk, name)
                if isinstance(value, list):
                    value = list(value)
                elif value is not None and hasattr(value, "to_numpy"):
                    value = id(value)
                state[f"nk.{name}.value"] = value
    return state


def _assert_bridge_state_equal(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert actual.keys() == expected.keys()
    for name in expected:
        if isinstance(expected[name], np.ndarray):
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
        else:
            assert actual[name] == expected[name], name


def test_f_control_rejection_stops_before_advancing_barf_or_later_target() -> None:
    """A rejected F target restores committed F/fields/history and stops the schedule."""
    targets = [np.diag([1.1, 1.0, 1.0]), np.diag([1.2, 1.0, 1.0])]
    bridge = _RejectFirstBridgeBoundary(np.eye(3))
    loading_calls: list[int] = []
    field_calls: list[int] = []

    def loading_fn(step_idx: int) -> np.ndarray:
        loading_calls.append(step_idx)
        return targets[step_idx]

    strategy = MacroDeformationGradientStrategy(
        n_steps=2,
        loading_fn=loading_fn,
        mech_step=bridge.mech_step,
        field_provider=lambda step_idx: field_calls.append(step_idx) or {},
        dt=0.25,
    )

    with pytest.raises(RuntimeError, match=r"step 0.*did not converge"):
        list(strategy.execute())

    assert loading_calls == [0]
    assert field_calls == []
    assert len(bridge.calls) == 1
    step_idx, increment, dt = bridge.calls[0]
    assert step_idx == 0
    assert dt == pytest.approx(0.25)
    np.testing.assert_allclose(increment, targets[0] - np.eye(3), atol=0.0)
    np.testing.assert_array_equal(bridge.committed_macro, np.eye(3))
    np.testing.assert_array_equal(bridge.committed_field, np.full((2, 2, 2), 3.0))
    np.testing.assert_array_equal(bridge.committed_history, np.full((2,), 7.0))


def test_strain_pff_fixed_load_and_rejections_are_whole_step_atomic(tmp_path) -> None:
    """Accepted, first-, late- and exception-rejected strain/PFF load steps on a live manager."""
    # Accepted two-stagger fixed-load case: mechanics is solved twice, but the
    # one scheduled 0.01 increment is accumulated exactly once.
    accepted = _damage_manager(tmp_path / "accepted")
    accepted_bridge = accepted._bridge
    assert accepted_bridge is not None
    assert accepted_bridge.irreversibility_mode == "bounds"
    assert accepted_bridge.irreversibility_via_bounds is True
    accepted_pff = _MutatingPFF()
    accepted.strategy.pff_subsolver = accepted_pff
    accepted_output = _OutputSpy()
    accepted.strategy.output_manager = accepted_output
    first_calls: list[tuple[int, np.ndarray, float]] = []
    reequil_calls: list[tuple[int, float]] = []
    real_first = accepted.strategy.mech_step

    def record_first(step_idx: int, increment: np.ndarray, dt: float) -> dict:
        first_calls.append((step_idx, np.asarray(increment).copy(), dt))
        return real_first(step_idx, increment, dt)

    accepted.strategy.mech_step = record_first
    real_reequilibrate = accepted_bridge.mech_reequilibrate

    def record_reequilibrate(step_idx: int, dt: float) -> dict:
        reequil_calls.append((step_idx, dt))
        return real_reequilibrate(step_idx, dt)

    accepted.strategy.mech_reequilibrate = record_reequilibrate
    accepted_results = list(accepted.strategy.execute())

    assert len(first_calls) == 1
    assert len(reequil_calls) == 1
    np.testing.assert_array_equal(first_calls[0][1], np.diag([0.01, 0.0, 0.0]))
    assert first_calls[0][2] == pytest.approx(0.5)
    assert reequil_calls == [(0, pytest.approx(0.5))]
    assert len(accepted_pff.calls) == 2
    assert len(accepted_results) == 1
    assert accepted_results[0].time == pytest.approx(0.5)
    assert accepted_output.dumps == [(0, pytest.approx(0.5))]
    eps_after = accepted_bridge.sim_data.strain.to_numpy()
    assert float(np.mean(eps_after[..., 0, 0])) == pytest.approx(0.01, abs=1.0e-12)

    # First-stagger rejection after a real bridge mechanics mutation must restore
    # the pre-load transaction and stop before PFF, fields, output, or step one.
    first_reject = _damage_manager(tmp_path / "first_reject")
    first_bridge = first_reject._bridge
    assert first_bridge is not None
    first_before = _bridge_state(first_bridge)
    first_pff = _MutatingPFF()
    first_reject.strategy.pff_subsolver = first_pff
    first_output = _OutputSpy()
    first_reject.strategy.output_manager = first_output
    first_load_calls: list[int] = []
    first_field_calls: list[int] = []
    real_loading = first_reject.strategy.loading_fn
    real_field_provider = first_reject.strategy.field_provider
    real_mech = first_reject.strategy.mech_step

    def first_loading(step_idx: int) -> np.ndarray:
        first_load_calls.append(step_idx)
        return real_loading(step_idx)

    def first_fields(step_idx: int) -> dict:
        first_field_calls.append(step_idx)
        return real_field_provider(step_idx)

    def reject_first(step_idx: int, increment: np.ndarray, dt: float) -> dict:
        diagnostics = dict(real_mech(step_idx, increment, dt))
        diagnostics["converged"] = False
        return diagnostics

    first_reject.strategy.n_steps = 2
    first_reject.strategy.loading_fn = first_loading
    first_reject.strategy.field_provider = first_fields
    first_reject.strategy.mech_step = reject_first

    with pytest.raises(RuntimeError, match=r"step 0.*stagger 1"):
        list(first_reject.strategy.execute())

    assert first_load_calls == [0]
    assert first_field_calls == []
    assert first_output.dumps == []
    assert first_pff.calls == []
    _assert_bridge_state_equal(_bridge_state(first_bridge), first_before)

    # Late rejection: stagger one commits mechanics and gathers mutated damage;
    # stagger two re-solves at fixed load, then reports rejection after further
    # active/candidate/cache mutations. The whole load-step snapshot must win.
    late_reject = _damage_manager(tmp_path / "late_reject")
    late_bridge = late_reject._bridge
    assert late_bridge is not None
    _prepare_solver_carriers(late_bridge)
    late_before = _bridge_state(late_bridge)
    late_pff = _MutatingPFF()
    late_reject.strategy.pff_subsolver = late_pff
    late_output = _OutputSpy()
    late_reject.strategy.output_manager = late_output
    late_load_calls: list[int] = []
    late_field_calls: list[int] = []
    real_late_loading = late_reject.strategy.loading_fn
    real_late_fields = late_reject.strategy.field_provider
    real_late_reequilibrate = late_bridge.mech_reequilibrate

    def late_loading(step_idx: int) -> np.ndarray:
        late_load_calls.append(step_idx)
        return real_late_loading(step_idx)

    def late_fields(step_idx: int) -> dict:
        late_field_calls.append(step_idx)
        return real_late_fields(step_idx)

    def reject_late(step_idx: int, dt: float) -> dict:
        diagnostics = dict(real_late_reequilibrate(step_idx, dt))
        sd = late_bridge.sim_data
        sd.strain.fill(9.0)
        sd.strain_nr.fill(8.0)
        sd.stress.fill(7.0)
        sd.stress_new.fill(6.0)
        sd.Cep_cache.fill(5.0)
        sd.damage.fill(0.9)
        sd.History.fill(4.0)
        late_bridge.damage_prev.fill(0.8)
        late_bridge.history_prev.fill(0.85)
        late_bridge.damage_full.fill(0.7)
        late_bridge.damage_prev_full.fill(0.6)
        diagnostics["converged"] = False
        return diagnostics

    late_reject.strategy.n_steps = 2
    late_reject.strategy.loading_fn = late_loading
    late_reject.strategy.field_provider = late_fields
    late_reject.strategy.mech_reequilibrate = reject_late

    with pytest.raises(RuntimeError, match=r"step 0.*stagger 2"):
        list(late_reject.strategy.execute())

    assert late_load_calls == [0]
    assert late_field_calls == []
    assert late_output.dumps == []
    assert len(late_pff.calls) == 1
    _assert_bridge_state_equal(_bridge_state(late_bridge), late_before)

    # Exceptions after actual mechanics and PFF mutation use the same atomic
    # rollback path as explicit non-convergence.
    raised = _damage_manager(tmp_path / "raised")
    raised_bridge = raised._bridge
    assert raised_bridge is not None
    _prepare_solver_carriers(raised_bridge)
    raised_before = _bridge_state(raised_bridge)
    raised_pff = _RaisingPFF()
    raised.strategy.pff_subsolver = raised_pff
    raised_output = _OutputSpy()
    raised.strategy.output_manager = raised_output

    with pytest.raises(RuntimeError, match="hostile PFF exception after mutation"):
        list(raised.strategy.execute())

    assert len(raised_pff.calls) == 1
    assert raised_output.dumps == []
    _assert_bridge_state_equal(_bridge_state(raised_bridge), raised_before)

    # Supported UnifiedSimManager damage overrides must provide the same
    # fixed-load and whole-step atomicity as the production bridge. This is a
    # real caller-owned transaction, not a non-mutating rejection stand-in.
    override = _OverridePFFBoundary()
    override_manager = _damage_manager(
        tmp_path / "override",
        loading_fn=override.loading_fn,
        mech_step=override.mech_step,
        mech_reequilibrate=override.mech_reequilibrate,
        pff_operator_builder=override.pff_operator_builder,
        pff_rhs_builder=override.pff_rhs_builder,
        pff_state_provider=override.pff_state_provider,
        field_provider=override.field_provider,
        begin_load_step_fn=override.begin,
        rollback_load_step_fn=override.rollback,
        commit_load_step_fn=override.commit,
    )
    assert override_manager._bridge is None
    override_manager.strategy.n_steps = 2
    override_pff = _ArrayMutatingPFF()
    override_manager.strategy.pff_subsolver = override_pff
    override_output = _OutputSpy()
    override_manager.strategy.output_manager = override_output

    with pytest.raises(RuntimeError, match=r"step 0.*stagger 2"):
        list(override_manager.strategy.execute())

    assert override.mech_calls == 2
    assert override_pff.calls == 1
    assert override.loading_calls == [0]
    assert override.field_calls == []
    assert override_output.dumps == []
    assert override.macro_xx == pytest.approx(0.0)
    np.testing.assert_array_equal(override.phi, np.zeros(4))
    np.testing.assert_array_equal(override.phi_prev, np.zeros(4))
    assert override._snapshot is None


# ---------------------------------------------------------------------------
# step_accept_fn: the caller-owned acceptance gate
# ---------------------------------------------------------------------------
class _Rejected(RuntimeError):
    """Driver-owned rejection, as a substepping harness would raise it."""


class _CountingPFF:
    def __init__(self, phi_step: float) -> None:
        self.phi_step = float(phi_step)
        self.calls = 0

    def solve(self, *, stress, strain, phi, phi_prev):
        self.calls += 1
        np.add(phi, self.phi_step, out=phi)
        np.maximum(phi, phi_prev, out=phi)
        return {"converged": True, "fista_diagnostics": [{"converged": True, "iterations": 7}]}


class _CountingTransaction:
    def __init__(self, *arrays: np.ndarray) -> None:
        self._arrays = arrays
        self._snapshot: list[np.ndarray] | None = None
        self.rollbacks = 0
        self.commits = 0

    def begin(self) -> None:
        assert self._snapshot is None, "nested transaction"
        self._snapshot = [a.copy() for a in self._arrays]

    def rollback(self) -> None:
        assert self._snapshot is not None
        for array, snap in zip(self._arrays, self._snapshot, strict=True):
            np.copyto(array, snap)
        self._snapshot = None
        self.rollbacks += 1

    def commit(self) -> None:
        assert self._snapshot is not None
        self._snapshot = None
        self.commits += 1


def _gated_strategy(accept_fn):
    """Two load steps whose staggers always run to the cap of three (0.05 > tol)."""
    phi = np.zeros(4)
    phi_prev = np.zeros(4)
    pff = _CountingPFF(phi_step=0.05)
    txn = _CountingTransaction(phi, phi_prev)

    def mech(step_idx, applied_strain, dt):
        return {"converged": True, "newton_iterations": 2, "residual": 1e-12}

    strategy = MacroStrainStrategy(
        damage_model="phase_field",
        n_steps=2,
        loading_fn=lambda i: np.eye(3) * 1e-3,
        mech_step=mech,
        mech_reequilibrate=lambda step_idx, dt: mech(step_idx, np.zeros((3, 3)), dt),
        pff_subsolver=pff,
        pff_state_provider=lambda i: {
            "stress": f"s{i}",
            "strain": np.zeros((2, 3, 3)),
            "phi": phi,
            "phi_prev": phi_prev,
        },
        damage_solver_config=DamageSolverConfig(
            type="staggered_iteration",
            max_stagger=3,
            stagger_tol=1e-3,
            phi_solver=PhiSolverConfig(),
        ),
        begin_load_step_fn=txn.begin,
        rollback_load_step_fn=txn.rollback,
        commit_load_step_fn=txn.commit,
        step_accept_fn=accept_fn,
    )
    return strategy, txn, pff, phi


def test_accept_gate_runs_once_per_step_after_the_stagger_loop():
    seen: list[tuple[int, dict]] = []
    strategy, txn, pff, _phi = _gated_strategy(lambda idx, diag: seen.append((idx, diag)))
    assert len(list(strategy.execute())) == 2
    assert [idx for idx, _ in seen] == [0, 1]
    assert (txn.commits, txn.rollbacks) == (2, 0)
    for _idx, diag in seen:
        assert diag["stagger_iterations"] == 3
        assert diag["mech"]["converged"] is True
        assert diag["pff"]["fista_diagnostics"][0]["iterations"] == 7
        assert diag["phi_delta"] == pytest.approx(0.05)
    assert pff.calls == 6


def test_accept_gate_rejection_rolls_the_step_back_and_stops_the_schedule():
    def reject_second(step_idx, diag):
        if step_idx == 1:
            raise _Rejected("driver rejected the step")

    strategy, txn, _pff, phi = _gated_strategy(reject_second)
    produced = []
    with pytest.raises(_Rejected):
        for result in strategy.execute():
            produced.append(result)
    assert [r.step for r in produced] == [0]
    assert (txn.commits, txn.rollbacks) == (1, 1)
    # Step 0 advanced phi by 3 x 0.05; step 1's staggers were undone in full.
    assert phi == pytest.approx(np.full(4, 0.15))


def test_unset_accept_gate_is_a_no_op():
    strategy, txn, _pff, phi = _gated_strategy(None)
    assert len(list(strategy.execute())) == 2
    assert (txn.commits, txn.rollbacks) == (2, 0)
    assert phi == pytest.approx(np.full(4, 0.30))
