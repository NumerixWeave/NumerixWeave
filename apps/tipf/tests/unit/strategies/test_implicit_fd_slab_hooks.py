"""``ImplicitFDStrategy`` exchange order and the refusal of incomplete distributed hooks."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import taichi as ti

from ticonstit.Microstructure.anisotropy import CubicAnisotropy
from tipf.grid.slab_grid import SlabGrid
from tipf.Models.contracts import ExplicitFDStepPlan
from tipf.parallel.implicit import SlabImplicitOps
from tipf.parallel.slab import check_basis_capacity
from tipf.Sim_managers.factories import StrategyFactory
from tipf.Sim_managers.strategies import ImplicitFDStrategy


class _LoggedModel:
    """A model at rest whose stages log their order; ``coef`` is sent by the rate stage."""

    n_species = 0

    def __init__(self, log: list[str]) -> None:
        self.dt = ti.field(ti.f64, shape=())
        self.dt[None] = 0.5
        self.phis = ti.Vector.field(1, ti.f64, shape=(4, 4))
        self.phis_rates = ti.Vector.field(1, ti.f64, shape=(4, 4))
        self._log = log

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        def stage(name: str) -> Any:
            return lambda: self._log.append(name)

        return ExplicitFDStepPlan(
            pre_advance=(stage("rate"),),
            advance=stage("advance"),
            post_advance=(stage("post"),),
            pre_advance_halos=(("phis",),),
            pre_advance_sends=(("coef",),),
            post_advance_halos=(("coef",),),
        )


def test_every_evaluation_refreshes_and_only_the_accepted_state_posts(taichi_initialized) -> None:
    log: list[str] = []
    strategy = ImplicitFDStrategy(_LoggedModel(log))
    strategy.ops.refresh = lambda name: log.append(f"refresh {name}")
    strategy.ops.post = lambda name: log.append(f"post {name}")
    strategy.step(0)
    # The accepted state: posted once, and completed before the stage that reads it.
    assert log[-6:] == ["refresh phis", "rate", "post coef", "advance", "refresh coef", "post"]
    trials = log[:-6]
    assert trials and trials == ["refresh phis", "rate"] * (len(trials) // 2)


class _GatedModel(_LoggedModel):
    """The logged model with a gate frozen at the step start."""

    def compute_phi_rate(self) -> None:
        self._log.append("live rate")

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        return replace(super().explicit_fd_step_plan(), pre_advance=(self.compute_phi_rate,))

    def freeze_phi_gate(self) -> None:
        self._log.append("freeze")

    def phi_rate_stage(self, *, frozen_gate: bool, lagged_prefactor: bool) -> Any:
        assert frozen_gate and lagged_prefactor
        return lambda: self._log.append("rate")


def test_the_gate_is_frozen_after_a_refresh_of_phis(taichi_initialized) -> None:
    log: list[str] = []
    strategy = ImplicitFDStrategy(_GatedModel(log))
    strategy.ops.refresh = lambda name: log.append(f"refresh {name}")
    for step in range(2):
        log.clear()
        strategy.step(step)
        assert log[:4] == ["refresh phis", "freeze", "refresh phis", "rate"]
        assert log.count("freeze") == 1 and "live rate" not in log


class _StagedModel(_GatedModel):
    """The gated model with a residual stage of its own."""

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        live = self.phi_rate_stage(frozen_gate=True, lagged_prefactor=True, rates_only=True)
        return replace(super().explicit_fd_step_plan(), residual_stages=(live,))

    def phi_rate_stage(
        self, *, frozen_gate: bool, lagged_prefactor: bool, rates_only: bool = False
    ) -> Any:
        return lambda: self._log.append("rates only" if rates_only else "rate")


def test_the_residual_runs_its_own_stages_and_the_accepted_state_the_full_ones(
    taichi_initialized,
) -> None:
    log: list[str] = []
    strategy = ImplicitFDStrategy(_StagedModel(log))
    strategy.ops.refresh = lambda name: log.append(f"refresh {name}")
    strategy.ops.post = lambda name: log.append(f"post {name}")
    strategy.step(0)
    assert log[:2] == ["refresh phis", "freeze"]
    assert log[-6:] == ["refresh phis", "rate", "post coef", "advance", "refresh coef", "post"]
    trials = log[2:-6]
    assert trials and trials == ["refresh phis", "rates only"] * (len(trials) // 2)


def test_a_plan_refuses_residual_stages_that_do_not_match_its_stages() -> None:
    with pytest.raises(ValueError, match="residual_stages has 1 entries for 2 stages"):
        ExplicitFDStepPlan(pre_advance=(print, print), advance=print, residual_stages=(print,))


@pytest.mark.parametrize("given", ["context", "halo_exchange", "step_boundary"])
def test_distributed_hooks_come_together(given: str) -> None:
    with pytest.raises(ValueError, match="together"):
        ImplicitFDStrategy(object(), **{given: object()})
    config = SimpleNamespace(solver=SimpleNamespace(kind="implicit_fd", implicit=None))
    with pytest.raises(ValueError, match="no distributed implementation with these hooks"):
        StrategyFactory.create(config, object(), **{given: object()})


def _slab_model(**attributes: Any) -> SimpleNamespace:
    """A model on a bare slab grid: enough for the checks made before any field is touched."""
    return SimpleNamespace(grid=object.__new__(SlabGrid), **attributes)


def test_a_slab_model_without_the_hooks_is_refused() -> None:
    config = SimpleNamespace(solver=SimpleNamespace(kind="implicit_fd", implicit=None))
    with pytest.raises(ValueError, match="needs context, halo_exchange and step_boundary"):
        ImplicitFDStrategy(_slab_model())
    with pytest.raises(ValueError, match="needs context, halo_exchange and step_boundary"):
        StrategyFactory.create(config, _slab_model())


@pytest.mark.parametrize(
    ("model", "options", "error", "text"),
    [
        (SimpleNamespace(grid=object()), {}, TypeError, "built on a SlabGrid"),
        (_slab_model(), {"krylov": "cg"}, ValueError, "'gmres' and 'fgmres' only.*'cg'"),
        (_slab_model(), {"krylov": "bicgstab"}, ValueError, "'gmres' and 'fgmres' only"),
        (_slab_model(), {"dtype": ti.f32}, ValueError, "in f64 only"),
    ],
    ids=["serial_grid", "cg", "bicgstab", "f32"],
)
def test_slab_operations_refuse_what_is_not_distributed(model, options, error, text) -> None:
    arguments = {"krylov": "gmres", "max_restart": 60, "dtype": ti.f64, **options}
    with pytest.raises(error, match=text):
        SlabImplicitOps(None, model, None, None, None, **arguments)


@pytest.mark.parametrize("option", ["frozen_gate", "lagged_prefactor"])
def test_a_distributed_run_needs_the_frozen_gate_and_the_lagged_prefactor(
    option: str, taichi_initialized
) -> None:
    hooks = {"context": object(), "halo_exchange": object(), "step_boundary": object()}
    with pytest.raises(ValueError, match="needs frozen_gate=True and lagged_prefactor=True"):
        ImplicitFDStrategy(_GatedModel([]), **hooks, **{option: False})


def test_a_distributed_run_refuses_cubic_anisotropy(taichi_initialized) -> None:
    hooks = {"context": object(), "halo_exchange": object(), "step_boundary": object()}
    model = _GatedModel([])
    model.anisotropy = object.__new__(CubicAnisotropy)
    with pytest.raises(ValueError, match="isotropic only; cubic anisotropy"):
        ImplicitFDStrategy(model, **hooks)


def test_basis_capacity_counts_every_vector() -> None:
    # 61 vectors of 327 x 328 x 328 points stay below 2**31 entries; one more plane does not.
    check_basis_capacity("GMRES", 60, (327, 328, 328))
    with pytest.raises(ValueError, match="GMRES: a Krylov basis of 61 vectors"):
        check_basis_capacity("GMRES", 60, (328, 328, 328))
