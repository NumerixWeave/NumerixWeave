"""Explicit/implicit FD strategies drive any model through its ``explicit_fd_step_plan``.

Species-free models run without KKS-only kernels or phantom concentration fields (issue #666).
see lesson L061
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import taichi as ti

from tipf.grid import grid_2D
from tipf.Models.binary_ac import BinaryAllenCahn
from tipf.Models.contracts import ExplicitFDStepPlan
from tipf.Sim_managers.strategies import ExplicitFDStrategy, ImplicitFDStrategy


def _base_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "dimensions": 2,
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (31.0, 3.0),
        "stencil": 3,
        "number_of_cells_in_the_interface": 8,
        "interface_energy_01": 1.0,
        "mobility_01": 1.0,
        "Boundary_conditions": "neumann",
    }
    data.update(overrides)
    return data


def _build(tmp_path: Path, name: str, plan: Any) -> BinaryAllenCahn:
    config = _base_dict()
    grid = grid_2D(config)
    return BinaryAllenCahn(
        config,
        grid,
        str(tmp_path / name),
        dtype=ti.f64,
        boundary_plan=plan(grid),
    )


class _CaptureViz:
    """Minimal output manager that records fields offered to ``dump``."""

    def __init__(self) -> None:
        self.dumps: list[dict[str, object]] = []

    def should_dump(self, step: int, t: float) -> bool:
        return True

    def dump(self, *, step: int, t: float, fields: dict[str, object]) -> None:
        self.dumps.append(fields)


class _PlanlessModel:
    """Structurally step-shaped model lacking ``explicit_fd_step_plan``."""

    def __init__(self) -> None:
        self.n_phases = 1
        self.n_species = 0
        self.phis = ti.Vector.field(1, ti.f64, shape=(4, 4))
        self.phis_rates = ti.Vector.field(1, ti.f64, shape=(4, 4))
        self.dt = ti.field(ti.f64, shape=())


@ti.data_oriented
class _ThermalRelaxModel:
    """Species-free model with a real temperature field."""

    def __init__(self, dims: tuple[int, int]) -> None:
        self.n_phases = 1
        self.n_species = 0
        self.dtype = ti.f64
        self.phis = ti.Vector.field(1, ti.f64, shape=dims)
        self.phis_rates = ti.Vector.field(1, ti.f64, shape=dims)
        self.T = ti.field(ti.f64, shape=dims)
        self.dt = ti.field(ti.f64, shape=())
        self.dt[None] = 1.0e-3
        self.phis.fill(1.0)
        self.T.fill(300.0)

    @ti.kernel
    def compute_phi_rate(self):
        for I in ti.grouped(self.phis):
            self.phis_rates[I][0] = -self.phis[I][0]

    @ti.kernel
    def advance_phi(self):
        for I in ti.grouped(self.phis):
            # Plain store, not `self.phis[I][0] +=`: see lesson L502.
            self.phis[I][0] = self.phis[I][0] + self.dt[None] * self.phis_rates[I][0]

    @ti.kernel
    def cool(self):
        for I in ti.grouped(self.T):
            self.T[I] -= 1.0

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        return ExplicitFDStepPlan(
            pre_advance=(self.compute_phi_rate,),
            advance=self.advance_phi,
            post_advance=(self.cool,),
        )


def test_species_free_model_uses_real_stages_and_dumps_only_phis(
    tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan: Any
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    model = _build(tmp_path, "model_agnostic_step", uniform_boundary_plan)
    plan = model.explicit_fd_step_plan()

    assert model.n_species == 0
    assert not hasattr(model, "c")
    assert not hasattr(model, "T")
    assert len(plan.pre_advance) == 1
    assert not plan.post_advance

    viz = _CaptureViz()
    result = ExplicitFDStrategy(model, output_managers=(viz,)).step(0)

    assert result.dt > 0.0
    assert len(viz.dumps) == 1
    assert set(viz.dumps[0]) == {"phis"}


def test_none_viz_slot_is_skipped(
    tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan: Any
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    model = _build(tmp_path, "none_viz_slot", uniform_boundary_plan)
    result = ExplicitFDStrategy(model, output_managers=(None, None)).step(0)
    assert result.dt > 0.0


def test_species_free_thermal_model_still_dumps_temperature(
    taichi_initialized: Any,
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    model = _ThermalRelaxModel((8, 8))
    viz = _CaptureViz()
    ExplicitFDStrategy(model, output_managers=(viz,)).step(0)

    assert len(viz.dumps) == 1
    assert set(viz.dumps[0]) == {"phis", "T"}
    assert np.allclose(viz.dumps[0]["T"], 299.0)


@pytest.mark.parametrize("strategy_cls", [ExplicitFDStrategy, ImplicitFDStrategy])
def test_planless_model_rejected_at_construction(
    strategy_cls: type, taichi_initialized: Any
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    with pytest.raises(TypeError, match=r"explicit_fd_step_plan"):
        strategy_cls(_PlanlessModel())


def test_implicit_strategy_drives_species_free_binary_ac(
    tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan: Any
) -> None:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    model = _build(tmp_path, "implicit_binary_ac", uniform_boundary_plan)
    phi_before = model.phis.to_numpy()

    viz = _CaptureViz()
    strategy = ImplicitFDStrategy(
        model,
        newton_max_iter=20,
        krylov="gmres",
        newton_tol=1e-10,
        output_managers=(viz,),
    )
    result = strategy.step(0)

    assert result.linear_converged
    phi_after = model.phis.to_numpy()
    assert np.all(np.isfinite(phi_after))
    assert not np.allclose(phi_after, phi_before)
    assert len(viz.dumps) == 1
    assert set(viz.dumps[0]) == {"phis"}


class _LoggedModel:
    """Python stages that log their order; the plan declares one halo read per stage."""

    n_species = 0

    def __init__(self, log: list[str], halos: bool = True) -> None:
        self.dt = ti.field(ti.f64, shape=())
        self.dt[None] = 0.5
        self.phis = ti.Vector.field(1, ti.f64, shape=(4, 4))
        self._log = log
        self._halos = halos

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        stage = lambda name: lambda: self._log.append(name)  # noqa: E731
        if not self._halos:
            return ExplicitFDStepPlan(pre_advance=(stage("rate"),), advance=stage("advance"))
        return ExplicitFDStepPlan(
            pre_advance=(stage("rate"),),
            advance=stage("advance"),
            post_advance=(stage("post"),),
            pre_advance_halos=(("phis",),),
            post_advance_halos=(("phis", "c"),),
        )


class _LoggedHalo:
    def __init__(self, log: list[str]) -> None:
        self._log = log

    def refresh(self, name: str) -> None:
        self._log.append(f"refresh {name}")


class _LoggedBoundary:
    def __init__(self, log: list[str]) -> None:
        self._log = log

    def check(self, step_index: int) -> None:
        self._log.append(f"status {step_index}")


def test_halo_reads_are_refreshed_before_their_stage_and_status_ends_the_step(
    taichi_initialized: Any,
) -> None:
    log: list[str] = []
    viz = _CaptureViz()
    strategy = ExplicitFDStrategy(
        _LoggedModel(log),
        output_managers=(viz,),
        halo_exchange=_LoggedHalo(log),
        step_boundary=_LoggedBoundary(log),
    )
    strategy.step(3)
    assert log == [
        "refresh phis",
        "rate",
        "advance",
        "refresh phis",
        "refresh c",
        "post",
        "status 3",
    ]
    assert len(viz.dumps) == 1


def test_serial_strategy_ignores_declared_halos(taichi_initialized: Any) -> None:
    log: list[str] = []
    ExplicitFDStrategy(_LoggedModel(log)).step(0)
    assert log == ["rate", "advance", "post"]


def test_distributed_strategy_needs_declared_halos(taichi_initialized: Any) -> None:
    with pytest.raises(ValueError, match="declare"):
        ExplicitFDStrategy(_LoggedModel([], halos=False), halo_exchange=_LoggedHalo([]))


def test_halo_declarations_match_the_stages() -> None:
    with pytest.raises(ValueError, match="pre_advance_halos has 2 entries for 1"):
        ExplicitFDStepPlan(
            pre_advance=(print,), advance=print, pre_advance_halos=(("phis",), ("phis",))
        )


def test_binary_model_declares_its_phis_read(
    tmp_path: Path, taichi_initialized: Any, uniform_boundary_plan: Any
) -> None:
    plan = _build(tmp_path, "halo_declaration", uniform_boundary_plan).explicit_fd_step_plan()
    assert plan.pre_advance_halos == (("phis",),)
    assert plan.declares_halos


class _SendingModel(_LoggedModel):
    """Stage 1 produces a field that the post-advance stage reads at a neighbour."""

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        stage = lambda name: lambda: self._log.append(name)  # noqa: E731
        return ExplicitFDStepPlan(
            pre_advance=(stage("primary"), stage("rate")),
            advance=stage("advance"),
            post_advance=(stage("post"),),
            pre_advance_halos=((), ("phis",)),
            pre_advance_sends=(("coef",), ()),
            post_advance_halos=(("coef",),),
        )


class _LoggedStartHalo(_LoggedHalo):
    def start(self, name: str) -> None:
        self._log.append(f"start {name}")


def test_sends_are_posted_after_their_stage_and_completed_before_the_reader(
    taichi_initialized: Any,
) -> None:
    log: list[str] = []
    strategy = ExplicitFDStrategy(
        _SendingModel(log), halo_exchange=_LoggedStartHalo(log), step_boundary=_LoggedBoundary(log)
    )
    strategy.step(0)
    assert log == [
        "primary",
        "start coef",
        "refresh phis",
        "rate",
        "advance",
        "refresh coef",
        "post",
        "status 0",
    ]


def test_a_sent_field_needs_a_later_reader() -> None:
    with pytest.raises(ValueError, match="no later stage reads"):
        ExplicitFDStepPlan(
            pre_advance=(print, print),
            advance=print,
            pre_advance_halos=((), ("phis",)),
            pre_advance_sends=((), ("coef",)),
        )


def test_halo_fields_must_describe_every_exchanged_field() -> None:
    with pytest.raises(ValueError, match=r"halo_fields does not describe .*'c'"):
        ExplicitFDStepPlan(
            pre_advance=(print,),
            advance=print,
            pre_advance_halos=(("phis", "c"),),
            halo_fields={"phis": (None, "phis")},
        )


def test_kks_model_declares_its_stage_schedule(tmp_path: Path, taichi_initialized: Any) -> None:
    from kks_fixture import build_kks, kks_dict

    model = build_kks(kks_dict(), tmp_path / "kks_plan")
    plan = model.explicit_fd_step_plan()
    intermediates = ("D_phi_i", "c_i", "antitrapping_current")
    assert plan.declares_halos
    assert plan.pre_advance_halos == ((), ("phis",))
    assert plan.pre_advance_sends == (("D_phi_i", "c_i"), ("antitrapping_current",))
    assert plan.post_advance_halos == (intermediates,)
    assert {name: topo for name, (_, topo) in plan.halo_fields.items()} == {
        "phis": "phis",
        **dict.fromkeys(intermediates, "c"),
    }
    assert plan.halo_fields["D_phi_i"][0] is model.D_phi_i


def test_cubic_kks_model_declares_the_reads_of_its_kernel(
    tmp_path: Path, taichi_initialized: Any
) -> None:
    """Stage 1 reads phis at neighbours, and stage 2 the two pair fields stage 1 wrote."""
    from kks_fixture import build_kks, kks_dict

    from ticonstit.Microstructure.anisotropy import CubicAnisotropy

    kernel = CubicAnisotropy(zeta=(0.05,) * 3, angle_deg=(17.0,) * 3, cool_temperature=False)
    model = build_kks(kks_dict(), tmp_path / "kks_cubic_plan", anisotropy=kernel)
    plan = model.explicit_fd_step_plan()
    pair = ("anisotropy", "anisotropy_term")
    intermediates = ("D_phi_i", "c_i", "antitrapping_current")
    assert plan.declares_halos
    assert plan.pre_advance_halos == (("phis",), pair)
    assert plan.pre_advance_sends == (("D_phi_i", "c_i"), ("antitrapping_current",))
    assert plan.post_advance_halos == (intermediates,)
    assert {name: topo for name, (_, topo) in plan.halo_fields.items()} == {
        "phis": "phis",
        **dict.fromkeys(pair, "phis"),
        **dict.fromkeys(intermediates, "c"),
    }
    assert plan.halo_fields["anisotropy"][0] is kernel.anisotropy
    assert plan.halo_fields["anisotropy_term"][0] is kernel.anisotropy_term
    assert set(pair) <= set(model.storage_fields())

    # The reads of a kernel the model does not know are not declared, so a slab run refuses it.
    model.anisotropy = object()
    assert not model.explicit_fd_step_plan().declares_halos
    assert not set(pair) & set(model.storage_fields())


class _RecordingStatus:
    def __init__(self) -> None:
        self.failures: list[tuple[str, str | None]] = []

    def fail(self, error: Any, kind: str | None = None) -> None:
        self.failures.append((str(error), kind))


class _RecordingBoundary:
    def __init__(self) -> None:
        self.status = _RecordingStatus()
        self.checked: list[int] = []

    def check(self, step_index: int) -> None:
        self.checked.append(step_index)


def test_distributed_dt_violation_is_recorded_for_the_step_boundary(
    tmp_path: Path, taichi_initialized: Any
) -> None:
    from kks_fixture import build_kks, kks_dict

    model = build_kks(kks_dict(), tmp_path / "kks_dt")
    model.dt[None] = 2.0 * model.dt_c
    with pytest.raises(ValueError, match="dt must be <= dt_c"):
        ExplicitFDStrategy(model).step(0)

    model = build_kks(kks_dict(), tmp_path / "kks_dt_slab")
    model.dt[None] = 2.0 * model.dt_c
    boundary = _RecordingBoundary()
    ExplicitFDStrategy(model, step_boundary=boundary).step(0)
    assert boundary.checked == [0]
    assert len(boundary.status.failures) == 1
    message, kind = boundary.status.failures[0]
    assert kind == "value" and "dt must be <= dt_c" in message
