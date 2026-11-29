"""``MacroStrainStrategy`` load steps with injected mechanics, PFF and transaction hooks.

One ``StepResult`` per step reaches the output manager; with damage on, the
outer mechanics/PFF stagger runs to the phase/strain tolerances or
``max_stagger`` inside one load-step transaction, firing the seed/gather/
secondary-channel hooks once per stagger and reporting its convergence metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import DamageSolverConfig, PhiSolverConfig
from tifft.Sim_managers.strategies import MacroStrainStrategy
from tifft.Sim_managers.strategies.base import StepResult


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------
class _PFF:
    """PFFSubSolver stand-in: records calls, bumps phi in place, keeps phi >= phi_prev."""

    def __init__(self, phi_step: float | None = 0.0, *, converged: bool = True) -> None:
        self.phi_step = phi_step
        self.converged = converged
        self.calls: list[dict[str, Any]] = []

    def solve(self, **state: Any) -> dict[str, Any]:
        self.calls.append(state)
        if self.phi_step is not None:
            phi = state["phi"]
            phi += self._step()
            np.maximum(phi, state["phi_prev"], out=phi)
        return {
            "converged": self.converged,
            "solver_converged": self.converged,
            "stagger_converged": self.converged,
        }

    def _step(self) -> float:
        return float(self.phi_step)


class _Mech:
    def __init__(self, strain: np.ndarray | None = None, increment: float = 0.0, ok: bool = True):
        self.strain = strain
        self.increment = increment
        self.ok = ok
        self.calls: list[tuple[int, Any]] = []

    def __call__(self, step_idx, applied_strain, dt) -> dict:
        self.calls.append((int(step_idx), applied_strain))
        if self.strain is not None:
            self.strain[...] += self.increment
        return {"converged": self.ok, "newton_iterations": 3}


class _Transaction:
    def __init__(self, *arrays: np.ndarray) -> None:
        self.arrays = arrays
        self.snapshot: list[np.ndarray] | None = None
        self.commits = 0
        self.rollbacks = 0

    def begin(self) -> None:
        assert self.snapshot is None, "nested transaction"
        self.snapshot = [a.copy() for a in self.arrays]

    def rollback(self) -> None:
        assert self.snapshot is not None
        for current, accepted in zip(self.arrays, self.snapshot, strict=True):
            np.copyto(current, accepted)
        self.snapshot = None
        self.rollbacks += 1

    def commit(self) -> None:
        assert self.snapshot is not None
        self.snapshot = None
        self.commits += 1


def _cfg(**kwargs) -> DamageSolverConfig:
    kwargs.setdefault("max_stagger", 2)
    return DamageSolverConfig(type="staggered_iteration", phi_solver=PhiSolverConfig(), **kwargs)


def _damage_strategy(
    pff,
    cfg,
    *,
    n_voxels: int = 4,
    phi: np.ndarray | None = None,
    phi_prev: np.ndarray | None = None,
    strain: np.ndarray | None = None,
    mech: _Mech | None = None,
    n_steps: int = 1,
    load: float = 1e-3,
    **kwargs,
):
    """A phase-field strategy over NumPy carriers with real transaction hooks."""
    phi = np.zeros(n_voxels) if phi is None else phi
    phi_prev = np.zeros_like(phi) if phi_prev is None else phi_prev
    strain = np.zeros((2, 3, 3)) if strain is None else strain
    mech = _Mech() if mech is None else mech
    tx = _Transaction(phi, phi_prev, strain)
    strategy = MacroStrainStrategy(
        damage_model="phase_field",
        n_steps=n_steps,
        loading_fn=lambda i: np.eye(3) * load,
        mech_step=mech,
        mech_reequilibrate=lambda step, dt: mech(step, np.zeros((3, 3)), dt),
        pff_subsolver=pff,
        pff_state_provider=lambda i: {
            "stress": np.zeros_like(strain),
            "strain": strain,
            "phi": phi,
            "phi_prev": phi_prev,
        },
        damage_solver_config=cfg,
        begin_load_step_fn=tx.begin,
        rollback_load_step_fn=tx.rollback,
        commit_load_step_fn=tx.commit,
        **kwargs,
    )
    return strategy, tx, phi, phi_prev, mech


# ---------------------------------------------------------------------------
# Step loop
# ---------------------------------------------------------------------------
class _RecordingOutputManager:
    def __init__(self) -> None:
        self.dumps: list[dict[str, Any]] = []

    @staticmethod
    def should_dump(step: int, time: float) -> bool:
        return True

    def dump(self, *, step: int, fields: dict, grid: Any = None, time: float = 0.0) -> None:
        self.dumps.append({"step": step, "fields": fields, "time": time})


def test_step_loop_yields_one_result_per_step_and_forwards_it_to_output():
    loading = [np.diag([0.001, 0.0, 0.0]), np.diag([0.002, 0.0, 0.0])]
    mech = _Mech()
    out = _RecordingOutputManager()
    strat = MacroStrainStrategy(
        analysis_type="quasi_static",
        damage_model="none",
        n_steps=2,
        loading_fn=lambda i: loading[i],
        mech_step=mech,
        field_provider=lambda i: {"stress": np.full((4, 4, 4), i, dtype=np.float64)},
        dt=0.5,
        output_manager=out,
    )

    results = list(strat.execute())

    assert all(isinstance(r, StepResult) for r in results)
    assert [r.step for r in results] == [0, 1]
    assert [r.time for r in results] == [0.5, 1.0]
    assert [step for step, _ in mech.calls] == [0, 1]
    for (_, applied), expected in zip(mech.calls, loading, strict=True):
        np.testing.assert_array_equal(applied, expected)
    np.testing.assert_array_equal(results[0].fields["stress"], np.zeros((4, 4, 4)))
    assert "mech" in results[0].diagnostics
    assert "pff" not in results[0].diagnostics
    assert [d["step"] for d in out.dumps] == [0, 1]
    for r, d in zip(results, out.dumps, strict=True):
        assert d["fields"] is r.fields


def test_pff_runs_only_when_damage_is_enabled():
    pff = _PFF(phi_step=None)
    no_damage = MacroStrainStrategy(
        damage_model="none",
        n_steps=3,
        loading_fn=lambda i: np.zeros((3, 3)),
        mech_step=_Mech(),
        pff_subsolver=pff,
        pff_state_provider=lambda i: {"stress": None, "strain": None, "phi": None},
    )
    list(no_damage.execute())
    assert pff.calls == []

    strategy, tx, phi, phi_prev, _mech = _damage_strategy(pff, _cfg(max_stagger=1), n_steps=3)
    results = list(strategy.execute())
    assert len(pff.calls) == 3
    for call in pff.calls:
        assert call["phi"] is phi and call["phi_prev"] is phi_prev
    assert all("pff" in r.diagnostics for r in results)
    assert tx.commits == 3


def test_routing_only_construction_raises_at_execute():
    strat = MacroStrainStrategy(analysis_type="quasi_static", damage_model="none")
    assert strat.damage_enabled is False
    with pytest.raises(RuntimeError, match="UnifiedSimManager"):
        list(strat.execute())


def test_damage_enabled_requires_pff_and_atomic_hooks():
    strat = MacroStrainStrategy(
        damage_model="phase_field",
        n_steps=1,
        loading_fn=lambda i: np.zeros((3, 3)),
        mech_step=lambda i, eps, dt: {},
    )
    with pytest.raises(RuntimeError, match="pff_subsolver"):
        list(strat.execute())

    missing_atomic = MacroStrainStrategy(
        damage_model="phase_field",
        n_steps=1,
        loading_fn=lambda i: np.zeros((3, 3)),
        mech_step=lambda i, eps, dt: {"converged": True},
        pff_subsolver=_PFF(phi_step=None),
        pff_state_provider=lambda i: {"stress": None, "strain": None, "phi": None},
    )
    with pytest.raises(RuntimeError, match="fixed-load re-equilibration"):
        list(missing_atomic.execute())


# ---------------------------------------------------------------------------
# Outer stagger loop
# ---------------------------------------------------------------------------
def test_stagger_iterates_until_phi_change_is_below_tol():
    class _DiminishingPFF(_PFF):
        def _step(self) -> float:  # 0.5, 0.05, 0.005, ...
            return self.phi_step / (10.0 ** len(self.calls))

    pff = _DiminishingPFF(phi_step=5.0)
    cfg = _cfg(max_stagger=10, stagger_tol=0.01)
    strategy, _tx, _phi, _phi_prev, mech = _damage_strategy(pff, cfg)

    results = list(strategy.execute())

    assert 1 < len(pff.calls) < cfg.max_stagger
    assert len(mech.calls) == len(pff.calls)
    diag = results[0].diagnostics["pff"]
    assert diag["stagger_iterations"] == len(pff.calls)
    assert diag["phi_delta"] < cfg.stagger_tol


def test_stagger_caps_at_max_stagger():
    pff = _PFF(phi_step=0.1)
    cfg = _cfg(max_stagger=4, stagger_tol=1e-300)  # schema rejects tol <= 0
    strategy, _tx, _phi, _phi_prev, mech = _damage_strategy(pff, cfg)

    results = list(strategy.execute())

    assert len(pff.calls) == len(mech.calls) == cfg.max_stagger
    diag = results[0].diagnostics["pff"]
    assert diag["stagger_iterations"] == cfg.max_stagger
    assert diag["phi_delta"] > cfg.stagger_tol


def test_stagger_never_mutates_phi_prev():
    rng = np.random.default_rng(seed=11)
    phi = rng.uniform(0.0, 0.2, size=16)
    phi_prev = rng.uniform(0.0, 0.2, size=16)
    phi[:4] = phi_prev[:4] - 0.05
    baseline = phi_prev.copy()
    strategy, *_ = _damage_strategy(
        _PFF(phi_step=0.01), _cfg(max_stagger=3, stagger_tol=1e-12), phi=phi, phi_prev=phi_prev
    )
    list(strategy.execute())
    np.testing.assert_array_equal(phi_prev, baseline)
    assert (phi >= baseline - 1e-15).all()


@pytest.mark.parametrize("phi_step, expected", [(0.1, [1, 2, 3]), (0.0, [])])
def test_coupled_correction_requires_a_subsequent_certifying_pass(phi_step, expected):
    calls: list[int] = []
    strategy, *_ = _damage_strategy(
        _PFF(phi_step=phi_step),
        _cfg(max_stagger=4, stagger_tol=1e-10),
        coupled_correction_fn=lambda step, iteration: calls.append(iteration),
    )
    list(strategy.execute())
    assert calls == expected


def test_phi_seed_and_gather_hooks_fire_once_per_stagger():
    seed_calls: list[int] = []
    gather_calls: list[int] = []
    pff = _PFF(phi_step=0.0)  # converges in one stagger per load step
    strategy, *_ = _damage_strategy(
        pff,
        _cfg(max_stagger=5, stagger_tol=1e-12),
        n_steps=3,
        phi_seed_fn=lambda: seed_calls.append(len(seed_calls)),
        gather_damage_fn=lambda: gather_calls.append(len(gather_calls)),
    )
    list(strategy.execute())
    assert len(pff.calls) == len(seed_calls) == len(gather_calls) == 3


def test_secondary_damage_channels_run_after_the_primary_and_gate_convergence():
    order: list[str] = []
    secondary_calls: list[int] = []

    def secondary(step_idx: int) -> dict:
        order.append("secondary")
        secondary_calls.append(step_idx)
        moving = secondary_calls.count(step_idx) <= 2  # moves twice per load step
        delta = 0.5 if moving else 0.0
        return {"max_abs": delta, "relative_l2": delta, "converged": True, "channels": {}}

    pff = _PFF(phi_step=0.0)  # primary converged from the first stagger
    strategy, *_ = _damage_strategy(
        pff,
        _cfg(max_stagger=6, stagger_tol=1e-6),
        n_steps=2,
        gather_damage_fn=lambda: order.append("gather"),
        secondary_damage_solve_fn=secondary,
    )
    assert len(list(strategy.execute())) == 2
    assert len(pff.calls) == 6
    assert secondary_calls == [0, 0, 0, 1, 1, 1]
    assert order == ["gather", "secondary"] * 6


# ---------------------------------------------------------------------------
# Stagger convergence criteria
# ---------------------------------------------------------------------------
def _run(cfg, *, phi_increment=0.0, strain_increment=0.0, pff_converged=True):
    strain = np.zeros((2, 3, 3))
    strategy, tx, *_ = _damage_strategy(
        _PFF(phi_step=phi_increment, converged=pff_converged),
        cfg,
        strain=strain,
        mech=_Mech(strain, strain_increment),
    )
    results = list(strategy.execute())
    return results[0].diagnostics["pff"], tx


def test_legacy_stagger_tol_sets_both_tolerances_and_conflicts_fail_closed():
    legacy = _cfg(stagger_tol=2.5e-4)
    assert legacy.stagger_phi_tol == pytest.approx(2.5e-4)
    assert legacy.stagger_strain_tol == pytest.approx(2.5e-4)
    with pytest.raises(ValueError, match=r"stagger_tol.*stagger_phi_tol"):
        _cfg(stagger_tol=1e-4, stagger_phi_tol=2e-4)


def test_zero_change_converges_with_the_zero_norm_floor_in_both_mode():
    diag, tx = _run(_cfg(stagger_phi_tol=1e-6, stagger_strain_tol=1e-6, stagger_norm="both"))
    assert tx.commits == 1
    assert diag["stagger_converged"] is True
    assert diag["strain_relative_l2"] == pytest.approx(0.0)
    assert diag["phi_relative_l2"] == pytest.approx(0.0)
    assert diag["phi_max_abs_delta"] == pytest.approx(0.0)
    assert diag["max_stagger_exhausted"] is False


def test_taichi_metrics_reduce_scalar_phi_and_tensor_strain_on_device():
    phi = ti.field(dtype=ti.f64, shape=(2, 2, 1))
    strain = ti.Matrix.field(3, 3, dtype=ti.f64, shape=(2, 2, 1))
    phi.from_numpy(np.zeros((2, 2, 1)))
    strain.from_numpy(np.zeros((2, 2, 1, 3, 3)))
    strategy = MacroStrainStrategy(damage_model="none")
    phi_before = strategy._snapshot_phi(phi)
    strain_before = strategy._snapshot_strain(strain)
    assert not isinstance(phi_before, np.ndarray)

    phi.from_numpy(np.full((2, 2, 1), 0.25))
    strain_after = np.zeros((2, 2, 1, 3, 3))
    strain_after[..., 0, 0] = 0.5
    strain.from_numpy(strain_after)

    phi_relative_l2, phi_max_abs = strategy._phi_stagger_metrics(phi, phi_before)
    assert phi_relative_l2 == pytest.approx(1.0)
    assert phi_max_abs == pytest.approx(0.25)
    assert strategy._strain_relative_l2(strain, strain_before) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("mode", "expected"), [("max_abs", True), ("relative_l2", False), ("both", True)]
)
def test_phase_norm_mode_selects_max_abs_relative_l2_or_both(mode, expected):
    # A uniform 1e-8 increment from zero: max_abs passes 1e-6, relative L2 is O(1).
    cfg = _cfg(stagger_phi_tol=1e-6, stagger_strain_tol=1e6, stagger_norm=mode)
    diag, _tx = _run(cfg, phi_increment=1e-8)
    assert diag["phase_converged"] is expected


def test_strain_and_phase_rejections_are_independent():
    strain_diag, _ = _run(
        _cfg(stagger_phi_tol=1.0, stagger_strain_tol=1e-6, stagger_norm="max_abs"),
        strain_increment=1.0,
    )
    assert strain_diag["strain_converged"] is False
    assert strain_diag["phase_converged"] is True
    assert strain_diag["max_stagger_exhausted"] is True

    phase_diag, _ = _run(
        _cfg(stagger_phi_tol=1e-8, stagger_strain_tol=1e6, stagger_norm="max_abs"),
        phi_increment=1.0,
    )
    assert phase_diag["strain_converged"] is True
    assert phase_diag["phase_converged"] is False


def test_inner_phase_failure_is_observable_and_gated_only_when_requested():
    strict, _ = _run(_cfg(require_inner_convergence=True, stagger_norm="both"), pff_converged=False)
    assert strict["phase_inner_converged"] is False
    assert strict["stagger_converged"] is False

    permissive, _ = _run(
        _cfg(require_inner_convergence=False, stagger_norm="both"), pff_converged=False
    )
    assert permissive["phase_inner_converged"] is False
    assert permissive["stagger_converged"] is True


def test_missing_override_strain_is_explicitly_unavailable_and_neutral():
    phi = np.zeros(4)
    phi_prev = np.zeros_like(phi)
    tx = _Transaction(phi, phi_prev)
    strategy = MacroStrainStrategy(
        damage_model="phase_field",
        n_steps=1,
        loading_fn=lambda _i: np.eye(3),
        mech_step=lambda _step, _applied, _dt: {"converged": True},
        mech_reequilibrate=lambda _step, _dt: {"converged": True},
        pff_subsolver=_PFF(0.0),
        pff_state_provider=lambda _i: {
            "stress": None,
            "strain": None,
            "phi": phi,
            "phi_prev": phi_prev,
        },
        damage_solver_config=_cfg(stagger_norm="both"),
        begin_load_step_fn=tx.begin,
        rollback_load_step_fn=tx.rollback,
        commit_load_step_fn=tx.commit,
    )
    diag = next(strategy.execute()).diagnostics["pff"]
    assert tx.commits == 1
    assert diag["stagger_converged"] is True
    assert diag["strain_relative_l2"] is None
    assert diag["strain_converged"] is None
    assert diag["strain_metric_available"] is False
    assert diag["strain_criterion_satisfied"] is True
    assert "caller-owned" in diag["strain_metric_reason"]


def test_energy_provider_reports_values_and_integrates_accepted_external_work():
    def energy(step_idx):
        return {
            "elastic_energy": 10.0 + step_idx,
            "fracture_energy": 2.0,
            "total_energy": 12.0 + step_idx,
            "macro_stress": np.eye(3) * (step_idx + 1.0),
            "volume": 2.0,
            "available": True,
            "model": "test_homogeneous",
        }

    strain = np.zeros((1, 3, 3))
    strategy, *_ = _damage_strategy(
        _PFF(0.0),
        _cfg(),
        strain=strain,
        n_steps=2,
        load=0.1,
        energy_diagnostics_provider=energy,
    )
    results = list(strategy.execute())
    first = results[0].diagnostics["pff"]["energy_diagnostics"]
    second = results[1].diagnostics["pff"]["energy_diagnostics"]
    assert first["available"] is True
    assert first["total_energy"] == pytest.approx(12.0)
    assert first["external_work_increment"] == pytest.approx(0.3)
    assert first["external_work"] == pytest.approx(0.3)
    assert second["external_work_increment"] == pytest.approx(0.9)
    assert second["external_work"] == pytest.approx(1.2)
