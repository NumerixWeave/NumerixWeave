"""``PFFSubSolver`` dispatch: per-solver kwargs and diagnostics, stagger convergence,
state-tolerance units, the FISTA Lipschitz policy, and the coefficient-refresh hook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from tifft.Sim_managers.config.schema import DamageSolverConfig, PhiSolverConfig
from tifft.Sim_managers.factories.solver_factory import SolverBundle
from tifft.Sim_managers.strategies.sub_solvers.phase_field import PFFSubSolver


class _Field:
    def __init__(self, values: np.ndarray) -> None:
        self.values = np.asarray(values, dtype=np.float64).copy()

    def to_numpy(self) -> np.ndarray:
        return self.values.copy()

    def assign(self, values: np.ndarray) -> None:
        self.values = np.asarray(values, dtype=np.float64).copy()


@dataclass
class _BoundedSolver:
    result: dict[str, Any]
    step: float = 0.0
    operator: Any = None
    rhs: Any = None
    calls: list[tuple[Any, Any, dict[str, Any]]] = field(default_factory=list)

    def set_operator(self, operator: Any) -> None:
        self.operator = operator

    def set_rhs(self, rhs: Any) -> None:
        self.rhs = rhs

    def solve(self, phi: _Field, phi_prev: _Field, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((phi, phi_prev, dict(kwargs)))
        phi.assign(phi.to_numpy() + self.step)
        return dict(self.result)


@dataclass
class _LinearSolver:
    result: tuple[int, int, float]
    step: float = 0.0
    operator: Any = None
    calls: list[tuple[Any, Any, dict[str, Any]]] = field(default_factory=list)

    def set_operator(self, operator: Any) -> None:
        self.operator = operator

    def solve(self, rhs: Any, phi: _Field, **kwargs: Any) -> tuple[int, int, float]:
        self.calls.append((rhs, phi, dict(kwargs)))
        phi.assign(phi.to_numpy() + self.step)
        return self.result


def _build(
    solver: Any,
    *,
    kind: str,
    lhs_mode: str = "picard",
    max_stagger: int = 5,
    newton_inner_maxiter: int = 1,
    newton_inner_tol: float | None = None,
    bundle_kwargs: dict[str, Any] | None = None,
    phi_kwargs: dict[str, Any] | None = None,
) -> tuple[PFFSubSolver, object]:
    cfg = DamageSolverConfig(
        pff_lhs_mode=lhs_mode,
        max_stagger=max_stagger,
        newton_inner_maxiter=newton_inner_maxiter,
        stagger_tol=1e-12,
        phi_solver=PhiSolverConfig(type=kind, rtol=2e-7, maxiter=37, **(phi_kwargs or {})),
        **({} if newton_inner_tol is None else {"newton_inner_tol": newton_inner_tol}),
    )
    bundle = SolverBundle(
        solver=solver,
        solver_kind=kind,
        preconditioner_choice="none",
        solve_kwargs={"rtol": 2e-7, "maxiter": 37, **(bundle_kwargs or {})},
    )
    rhs = object()
    sub = PFFSubSolver(bundle, cfg)
    sub.set_operator_builder(lambda stress, strain, phi: lambda y, x: None)
    sub.set_rhs_builder(lambda stress, strain, phi: rhs)
    return sub, rhs


@pytest.mark.parametrize("kind", ["fista", "pdas_cg", "pdas_vi", "hybrid"])
def test_bounded_solvers_receive_phi_previous_and_rhs(kind: str) -> None:
    raw = {"converged": True, "iterations": 4, "residual_norm": 3e-9}
    solver = _BoundedSolver(raw)
    sub, rhs = _build(solver, kind=kind)
    phi = _Field(np.zeros(4))
    phi_prev = _Field(np.full(4, 0.2))

    diagnostics = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)

    assert len(solver.calls) == 1
    assert solver.calls[0][0] is phi
    assert solver.calls[0][1] is phi_prev
    assert solver.rhs is rhs
    assert diagnostics["solver_kind"] == kind
    assert diagnostics["converged"] is True
    assert diagnostics["iterations"] == 4
    assert diagnostics["residual_norm"] == pytest.approx(3e-9)
    assert diagnostics["kkt_residual"] == pytest.approx(3e-9)
    assert diagnostics["linear_residual"] is None
    assert diagnostics["stop_reason"] == "converged"
    assert diagnostics["solver_diagnostics"][0]["solver_kind"] == kind
    assert diagnostics["fista_diagnostics"] == [raw]


def test_pdas_vi_status_diagnostics_are_normalized() -> None:
    raw = {"status": "converged", "pdas_iters": 5, "pg_norm": 4e-8}
    solver = _BoundedSolver(raw)
    sub, _ = _build(solver, kind="pdas_vi")

    diagnostics = sub.solve(
        stress=None,
        strain=None,
        phi=_Field(np.zeros(2)),
        phi_prev=_Field(np.zeros(2)),
    )

    assert diagnostics["converged"] is True
    assert diagnostics["iterations"] == 5
    assert diagnostics["kkt_residual"] == pytest.approx(4e-8)
    assert diagnostics["stop_reason"] == "converged"


def test_hybrid_real_diagnostics_sum_warmup_and_pdas_iterations() -> None:
    """HybridDamageSolver exposes separate stage counts, not ``iterations``."""
    raw = {
        "converged": True,
        "fista_iterations": 11,
        "pdas_iterations": 4,
        "residual_norm": 2e-9,
    }
    solver = _BoundedSolver(raw)
    sub, _ = _build(solver, kind="hybrid")

    diagnostics = sub.solve(
        stress=None,
        strain=None,
        phi=_Field(np.zeros(2)),
        phi_prev=_Field(np.zeros(2)),
    )

    assert diagnostics["iterations"] == 15
    assert diagnostics["solver_diagnostics"][0]["iterations"] == 15


def test_cg_uses_linear_signature_without_phi_previous_or_set_rhs() -> None:
    preconditioner = object()
    solver = _LinearSolver((0, 6, 8e-10), step=0.25)
    sub, rhs = _build(
        solver,
        kind="cg",
        bundle_kwargs={"atol": 4e-12, "precond": preconditioner},
    )
    phi = _Field(np.zeros(4))
    phi_prev = _Field(np.full(4, 0.7))

    diagnostics = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)

    assert len(solver.calls) == 1
    called_rhs, called_phi, kwargs = solver.calls[0]
    assert called_rhs is rhs
    assert called_phi is phi
    assert kwargs == {
        "rtol": pytest.approx(2e-7),
        "atol": pytest.approx(4e-12),
        "maxiter": 37,
        "precond": preconditioner,
    }
    assert diagnostics["solver_kind"] == "cg"
    assert diagnostics["solver_converged"] is True
    assert diagnostics["stagger_converged"] is False
    assert diagnostics["converged"] is False
    assert diagnostics["iterations"] == 6
    assert diagnostics["residual_norm"] == pytest.approx(8e-10)
    assert diagnostics["kkt_residual"] is None
    assert diagnostics["linear_residual"] == pytest.approx(8e-10)
    assert diagnostics["stop_reason"] == "stagger_not_converged"


@pytest.mark.parametrize(
    ("info", "expected_converged", "expected_reason"),
    [(1, False, "maxiter"), (2, False, "breakdown"), (-1, False, "operator_not_set")],
)
def test_cg_info_is_normalized(info: int, expected_converged: bool, expected_reason: str) -> None:
    solver = _LinearSolver((info, 37, 1.5))
    sub, _ = _build(solver, kind="cg")

    diagnostics = sub.solve(
        stress=None,
        strain=None,
        phi=_Field(np.zeros(2)),
        phi_prev=_Field(np.ones(2)),
    )

    assert diagnostics["converged"] is expected_converged
    assert diagnostics["stop_reason"] == expected_reason


def test_picard_runs_one_phase_solve_per_mechanical_pff_stagger() -> None:
    solver = _BoundedSolver(
        {"converged": True, "iterations": 2, "residual_norm": 0.0},
        step=0.1,
    )
    sub, _ = _build(solver, kind="fista", lhs_mode="picard", max_stagger=9)

    diagnostics = sub.solve(
        stress=None,
        strain=None,
        phi=_Field(np.zeros(3)),
        phi_prev=_Field(np.zeros(3)),
    )

    assert len(solver.calls) == 1
    assert diagnostics["stagger_iterations"] == 1
    assert diagnostics["solver_converged"] is True
    assert diagnostics["stagger_converged"] is False
    assert diagnostics["converged"] is False


def test_overall_convergence_requires_inner_and_stagger_convergence() -> None:
    """The top-level result is successful only when both meanings are true."""
    solver = _BoundedSolver(
        {"converged": False, "iterations": 2, "residual_norm": 1.0},
        step=0.0,
    )
    sub, _ = _build(solver, kind="fista")

    diagnostics = sub.solve(
        stress=None,
        strain=None,
        phi=_Field(np.zeros(2)),
        phi_prev=_Field(np.zeros(2)),
    )

    assert diagnostics["solver_converged"] is False
    assert diagnostics["stagger_converged"] is True
    assert diagnostics["converged"] is False
    assert diagnostics["stop_reason"] == "maxiter"


def test_cg_never_runs_nonlinear_relinearization() -> None:
    solver = _LinearSolver((0, 1, 0.0), step=0.1)
    sub, _ = _build(solver, kind="cg", lhs_mode="newton", max_stagger=7)

    diagnostics = sub.solve(
        stress=None,
        strain=None,
        phi=_Field(np.zeros(3)),
        phi_prev=_Field(np.zeros(3)),
    )

    assert len(solver.calls) == 1
    assert diagnostics["stagger_iterations"] == 1


def test_newton_loop_is_one_bounded_loop_per_call_not_max_stagger_times() -> None:
    """``max_stagger`` caps the strategy's stagger; a channel call runs at most
    ``newton_inner_maxiter`` builds."""
    solver = _BoundedSolver(
        {"converged": True, "iterations": 1, "residual_norm": 0.0},
        step=0.1,
    )
    sub, _ = _build(solver, kind="fista", lhs_mode="newton", max_stagger=3)

    diagnostics = sub.solve(
        stress=None,
        strain=None,
        phi=_Field(np.zeros(3)),
        phi_prev=_Field(np.zeros(3)),
    )

    assert len(solver.calls) == 1  # newton_inner_maxiter=1 in _build
    assert diagnostics["stagger_iterations"] == 1
    assert diagnostics["stagger_converged"] is False


@pytest.mark.parametrize(
    ("kind", "phi_kwargs", "expected", "absent"),
    [
        (
            "fista",
            {"stop_units": "gradient"},
            {"max_iter": 37, "tol": 2e-7, "stop_units": "gradient"},
            (),
        ),
        ("fista", {}, {"max_iter": 37, "tol": 2e-7}, ("stop_units",)),
        (
            "pdas_vi",
            {},
            {"max_pdas_iter": 37, "inner_maxiter": 37, "tol_pdas": 2e-7, "inner_rtol": 2e-7},
            ("inner_atol",),
        ),
        (
            "pdas_cg",
            {"inner_maxiter": 7, "inner_rtol": 3e-9, "inner_atol": 1e-7},
            {
                "max_pdas_iter": 37,
                "max_cg_iter": 7,
                "tol_pdas": 2e-7,
                "tol_cg": 3e-9,
                "inner_atol": 1e-7,
            },
            (),
        ),
        (
            "pdas_cg",
            {},
            {"max_pdas_iter": 37, "max_cg_iter": 37, "tol_pdas": 2e-7, "tol_cg": 2e-7},
            ("inner_atol",),
        ),
        (
            "pdas_vi",
            {"inner_maxiter": 9, "inner_rtol": 5e-9, "inner_atol": 2e-7},
            {"max_pdas_iter": 37, "inner_maxiter": 9, "inner_rtol": 5e-9, "inner_atol": 2e-7},
            (),
        ),
        (
            "hybrid",
            {
                "warmup_iters": 5,
                "inner_maxiter": 11,
                "inner_rtol": 1e-9,
                "inner_atol": 1e-8,
                "stop_units": "gradient",
                "atol_state": 1e-5,
            },
            {
                "fista_iters": 5,
                "pdas_max_iter": 37,
                "pdas_tol": 2e-7,
                "cg_max_iter": 11,
                "cg_tol": 1e-9,
                "inner_atol": 1e-8,
                "stop_units": "gradient",
            },
            (),
        ),
        (
            "hybrid",
            {},
            {
                "fista_iters": 37,
                "pdas_max_iter": 37,
                "pdas_tol": 2e-7,
                "cg_max_iter": 37,
                "cg_tol": 2e-7,
            },
            ("stop_units", "inner_atol"),
        ),
    ],
)
def test_stop_unit_and_inner_knobs_reach_each_solver_only_when_set(
    kind: str, phi_kwargs: dict[str, Any], expected: dict[str, Any], absent: tuple[str, ...]
) -> None:
    """Unset knobs leave each solver's default kwargs untouched."""
    solver = _BoundedSolver({"converged": True, "iterations": 1, "residual_norm": 0.0})
    sub, _ = _build(solver, kind=kind, phi_kwargs=phi_kwargs)
    sub.solve(stress=None, strain=None, phi=_Field(np.zeros(2)), phi_prev=_Field(np.zeros(2)))
    kwargs = solver.calls[0][2]
    for name, value in expected.items():
        assert kwargs[name] == (pytest.approx(value) if isinstance(value, float) else value), name
    for name in absent:
        assert name not in kwargs


@pytest.mark.parametrize(
    ("kind", "bundle_kwargs", "scaled"),
    [
        ("fista", {"atol_state": 1e-5}, {"atol_state": 2.5e-5}),
        ("pdas_cg", {"atol_state": 1e-5}, {"atol_state": 2.5e-5, "inner_atol": 2.5e-6}),
        ("hybrid", {"atol_state": 4e-5}, {"atol_state": 1e-4, "inner_atol": 2.5e-6}),
    ],
)
def test_a0_units_scale_the_state_tolerances_by_the_residual_scale(
    kind: str, bundle_kwargs: dict[str, Any], scaled: dict[str, Any]
) -> None:
    """``atol_state_units='a0'``: atol_state and inner_atol are multiplied by the owner's a0."""
    solver = _BoundedSolver({"converged": True, "iterations": 1, "residual_norm": 0.0})
    phi_kwargs: dict[str, Any] = {
        "atol_state_units": "a0",
        "atol_state": bundle_kwargs["atol_state"],
    }
    if "inner_atol" in scaled:
        phi_kwargs["inner_atol"] = 1e-6
    sub, _ = _build(solver, kind=kind, bundle_kwargs=bundle_kwargs, phi_kwargs=phi_kwargs)
    sub.set_residual_scale_provider(lambda stress, strain, phi: 2.5)
    sub.solve(stress=None, strain=None, phi=_Field(np.zeros(2)), phi_prev=_Field(np.zeros(2)))
    kwargs = solver.calls[0][2]
    for name, value in scaled.items():
        assert kwargs[name] == pytest.approx(value), name
    assert sub._last_residual_scale == pytest.approx(2.5)


def test_fista_certificate_keeps_a0_state_tolerance_dimensionless() -> None:
    """The certificate already uses step 1/a0, so atol_state needs no second a0 factor."""
    solver = _BoundedSolver({"converged": False, "iterations": 1, "residual_norm": 1.0})
    sub, _ = _build(
        solver,
        kind="fista",
        bundle_kwargs={"atol_state": 1e-5},
        phi_kwargs={"atol_state_units": "a0", "atol_state": 1e-5},
    )
    sub._cfg = sub._cfg.model_copy(update={"kkt_tol": 1e-4})
    sub.set_residual_scale_provider(lambda stress, strain, phi: 2.5)

    phi = _Field(np.zeros(2))
    kwargs = sub._solve_kwargs_for_call(
        sub._solve_kwargs_for_inner(), stress=None, strain=None, phi=phi
    )
    assert kwargs["certificate_scale"] == pytest.approx(2.5)
    assert kwargs["certificate_tol"] == pytest.approx(2.5e-6)
    assert kwargs["atol_state"] == pytest.approx(1e-5)


def test_a0_units_without_a_provider_fail_closed() -> None:
    solver = _BoundedSolver({"converged": True, "iterations": 1, "residual_norm": 0.0})
    sub, _ = _build(
        solver,
        kind="fista",
        bundle_kwargs={"atol_state": 1e-5},
        phi_kwargs={"atol_state_units": "a0", "atol_state": 1e-5},
    )
    with pytest.raises(RuntimeError, match="set_residual_scale_provider"):
        sub.solve(stress=None, strain=None, phi=_Field(np.zeros(2)), phi_prev=_Field(np.zeros(2)))


def test_absolute_units_leave_the_state_tolerances_untouched() -> None:
    solver = _BoundedSolver({"converged": True, "iterations": 1, "residual_norm": 0.0})
    sub, _ = _build(
        solver, kind="fista", bundle_kwargs={"atol_state": 1e-5}, phi_kwargs={"atol_state": 1e-5}
    )
    sub.set_residual_scale_provider(lambda stress, strain, phi: 2.5)  # registered but not consumed
    sub.solve(stress=None, strain=None, phi=_Field(np.zeros(2)), phi_prev=_Field(np.zeros(2)))
    assert solver.calls[0][2]["atol_state"] == pytest.approx(1e-5)
    assert sub._last_residual_scale is None


# ---------------------------------------------------------------------------
# Device-resident stagger delta: real Taichi fields take the on-device
# snapshot/max-abs path; nonfinite deltas must propagate as NaN (atomic_max
# follows IEEE maxNum and silently drops NaN).
# ---------------------------------------------------------------------------


@dataclass
class _TaichiFieldSolver:
    """Bounded-solver stub that mutates a real Taichi phi field."""

    values: Any
    result: dict[str, Any] = field(
        default_factory=lambda: {"converged": True, "iterations": 1, "residual_norm": 0.0}
    )

    def set_operator(self, operator: Any) -> None:
        pass

    def set_rhs(self, rhs: Any) -> None:
        pass

    def solve(self, phi: Any, phi_prev: Any, **kwargs: Any) -> dict[str, Any]:
        phi.from_numpy(np.asarray(self.values, dtype=np.float64))
        return dict(self.result)


def test_device_delta_measures_final_delta_on_taichi_fields() -> None:
    import taichi as ti

    solver = _TaichiFieldSolver(values=[0.25, 0.0, 0.1, 0.0])
    sub, _ = _build(solver, kind="fista")
    phi = ti.field(ti.f64, shape=(4,))
    phi.fill(0.0)
    phi_prev = ti.field(ti.f64, shape=(4,))
    phi_prev.fill(0.0)

    diagnostics = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)

    # The device path was actually taken and measured max |delta| exactly.
    assert sub._phi_snapshot_field is not None
    assert diagnostics["final_delta"] == pytest.approx(0.25)


def test_device_delta_propagates_nan_and_blocks_stagger_convergence() -> None:
    import math

    import taichi as ti

    # [NaN, 0, 0, 0] against a zero snapshot: atomic_max alone reports 0.0 and
    # would falsely satisfy stagger_phi_tol.
    solver = _TaichiFieldSolver(values=[float("nan"), 0.0, 0.0, 0.0])
    sub, _ = _build(solver, kind="fista")
    phi = ti.field(ti.f64, shape=(4,))
    phi.fill(0.0)
    phi_prev = ti.field(ti.f64, shape=(4,))
    phi_prev.fill(0.0)

    diagnostics = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)

    assert math.isnan(diagnostics["final_delta"])
    assert diagnostics["stagger_converged"] is False
    assert diagnostics["converged"] is False


# ---------------------------------------------------------------------------
# FISTA Lipschitz policy
# ---------------------------------------------------------------------------


def _fista(lipschitz_mode: str, **kw: Any) -> tuple[PFFSubSolver, _BoundedSolver]:
    solver = _BoundedSolver({"converged": True, "iterations": 1, "residual_norm": 0.0})
    sub, _ = _build(solver, kind="fista", phi_kwargs={"lipschitz_mode": lipschitz_mode, **kw})
    return sub, solver


def _solve(sub: PFFSubSolver, phi: _Field | None = None) -> dict[str, Any]:
    return sub.solve(
        stress="stress",
        strain="strain",
        phi=phi or _Field(np.zeros(4)),
        phi_prev=_Field(np.zeros(4)),
    )


def test_analytic_policy_calls_provider_and_forwards_bound() -> None:
    sub, solver = _fista("analytic")
    seen: list[tuple[Any, Any, Any]] = []

    def provider(stress: Any, strain: Any, phi: Any) -> float:
        seen.append((stress, strain, phi))
        return 12.5

    sub.set_lipschitz_provider(provider)
    phi = _Field(np.zeros(4))
    result = _solve(sub, phi)

    assert seen == [("stress", "strain", phi)]
    assert solver.calls[0][2]["lipschitz"] == pytest.approx(12.5)
    assert result["solve_kwargs"]["lipschitz"] == pytest.approx(12.5)


def test_power_policy_passes_none_without_calling_provider() -> None:
    sub, solver = _fista("power")
    sub.set_lipschitz_provider(lambda *_: pytest.fail("power mode must not call provider"))
    _solve(sub)
    assert solver.calls[0][2]["lipschitz"] is None


def test_fixed_policy_forwards_configured_constant_without_provider() -> None:
    sub, solver = _fista("fixed", lipschitz_value=7.25)
    _solve(sub)
    assert solver.calls[0][2]["lipschitz"] == pytest.approx(7.25)


def test_analytic_policy_requires_provider() -> None:
    sub, _ = _fista("analytic")
    with pytest.raises(RuntimeError, match="set_lipschitz_provider"):
        _solve(sub)


@pytest.mark.parametrize("value", [0.0, float("nan")])
def test_analytic_provider_must_return_finite_positive_bound(value: float) -> None:
    sub, _ = _fista("analytic")
    sub.set_lipschitz_provider(lambda *_: value)
    with pytest.raises(ValueError, match="finite positive"):
        _solve(sub)


def test_newton_relinearization_recomputes_analytic_bound_from_live_phi() -> None:
    solver = _BoundedSolver({"converged": True, "iterations": 1, "residual_norm": 0.0}, step=0.1)
    sub, _ = _build(
        solver,
        kind="fista",
        lhs_mode="newton",
        newton_inner_maxiter=3,
        newton_inner_tol=1e-14,
        phi_kwargs={"lipschitz_mode": "analytic"},
    )
    seen_phi: list[float] = []

    def provider(stress: Any, strain: Any, phi: _Field) -> float:
        value = float(phi.to_numpy()[0])
        seen_phi.append(value)
        return 10.0 + value

    sub.set_lipschitz_provider(provider)
    _solve(sub)

    assert seen_phi == pytest.approx([0.0, 0.1, 0.2])
    assert [call[2]["lipschitz"] for call in solver.calls] == pytest.approx([10.0, 10.1, 10.2])


# ---------------------------------------------------------------------------
# Coefficient refresh
# ---------------------------------------------------------------------------


def test_coefficient_refresh_runs_once_per_relinearisation_before_the_builders() -> None:
    solver = _BoundedSolver({"converged": True, "iterations": 1, "residual_norm": 0.0}, step=0.1)
    sub, _ = _build(
        solver, kind="fista", lhs_mode="newton", newton_inner_maxiter=3, newton_inner_tol=1e-14
    )
    calls: list[str] = []

    def operator(stress, strain, phi):
        calls.append("operator")
        return lambda y, x: None

    def rhs(stress, strain, phi):
        calls.append("rhs")
        return object()

    sub.set_operator_builder(operator)
    sub.set_rhs_builder(rhs)
    sub.set_coefficient_refresh(lambda: calls.append("refresh"))
    _solve(sub)

    assert len(solver.calls) == 3
    assert calls == ["refresh", "operator", "rhs"] * 3

    sub.set_coefficient_refresh(None)
    calls.clear()
    _solve(sub)
    assert calls == ["operator", "rhs"] * 3


def test_coefficient_refresh_rejects_a_non_callable() -> None:
    sub, _ = _build(_BoundedSolver({"converged": True}), kind="fista")
    with pytest.raises(TypeError, match="callable or None"):
        sub.set_coefficient_refresh("update_history_for_domain")


# A failed phase solve: what each solver reports at its cap, and what the strategy reads.


@pytest.mark.parametrize(
    ("kind", "raw", "residual", "tolerance"),
    [
        (
            "fista",
            {"converged": False, "iterations": 37, "residual_norm": 3e-3, "stop_thresh": 2e-7},
            3e-3,
            2e-7,
        ),
        (
            "fista",
            {
                "converged": False,
                "iterations": 37,
                "residual_norm": 3e-3,
                "atol_state": 1e-6,
                "state_residual": 4e-4,
            },
            4e-4,
            1e-6,
        ),
        (
            "pdas_cg",
            {
                "converged": False,
                "stop_reason": "maxiter",
                "iterations": 37,
                "residual_norm": 5e-2,
                "outer_residual": 2e-3,
                "outer_tolerance": 2e-7,
            },
            2e-3,
            2e-7,
        ),
        (
            "pdas_vi",
            {"status": "max_iters", "pdas_iters": 37, "pg_metric": 7e-4, "pg_thresh": 2e-7},
            7e-4,
            2e-7,
        ),
        (
            "hybrid",
            {
                "converged": False,
                "fista_iterations": 37,
                "pdas_iterations": 37,
                "residual_norm": 6e-3,
            },
            6e-3,
            2e-7,
        ),
    ],
)
def test_a_bounded_solve_at_its_cap_is_a_failed_phase_solve(
    kind: str, raw: dict[str, Any], residual: float, tolerance: float
) -> None:
    sub, _ = _build(_BoundedSolver(raw), kind=kind)

    diagnostics = _solve(sub)

    assert diagnostics["phase_solve_converged"] is False
    failure = diagnostics["phase_solve_failure"]
    assert failure["solver"] == kind
    assert failure["stop_reason"] in ("maxiter", "max_iters")
    assert failure["maxiter"] == 37
    assert failure["residual"] == pytest.approx(residual)
    assert failure["tolerance"] == pytest.approx(tolerance)


@pytest.mark.parametrize("status", ["inner_failed", "infeasible"])
def test_pdas_vi_breakdowns_fail_the_phase_solve(status: str) -> None:
    raw = {"status": status, "pdas_iters": 3, "pg_metric": 1.0, "pg_thresh": 2e-7}
    sub, _ = _build(_BoundedSolver(raw), kind="pdas_vi")
    failure = _solve(sub)["phase_solve_failure"]
    assert failure["stop_reason"] == status


@pytest.mark.parametrize("kind", ["fista", "pdas_cg", "pdas_vi", "hybrid"])
def test_a_converged_bounded_solve_is_not_a_failure(kind: str) -> None:
    raw = {"converged": True, "status": "converged", "iterations": 37, "residual_norm": 1e-9}
    sub, _ = _build(_BoundedSolver(raw), kind=kind)
    diagnostics = _solve(sub)
    assert diagnostics["phase_solve_converged"] is True
    assert diagnostics["phase_solve_failure"] is None


@pytest.mark.parametrize(
    "reason", ["active_frac_cap", "dtol_uncertified", "atol_state_uncertified"]
)
def test_relief_exits_a_deck_opts_into_do_not_fail_the_phase_solve(reason: str) -> None:
    raw = {"converged": False, "iterations": 12, "residual_norm": 1e-2, "stop_reason": reason}
    sub, _ = _build(_BoundedSolver(raw), kind="fista")
    diagnostics = _solve(sub)
    assert diagnostics["solver_converged"] is False
    assert diagnostics["phase_solve_converged"] is True


@pytest.mark.parametrize(
    ("info", "failed"), [(0, False), (1, True), (2, True)], ids=["ok", "maxiter", "breakdown"]
)
def test_linear_cg_phase_solve_fails_unless_cg_converged(info: int, failed: bool) -> None:
    sub, _ = _build(_LinearSolver((info, 37, 1.5)), kind="cg")
    diagnostics = _solve(sub)
    assert diagnostics["phase_solve_converged"] is (not failed)
    if failed:
        assert diagnostics["phase_solve_failure"]["iterations"] == 37
        assert diagnostics["phase_solve_failure"]["residual"] == pytest.approx(1.5)


def test_newton_loop_out_of_builds_fails_the_phase_solve() -> None:
    solver = _BoundedSolver({"converged": True, "iterations": 1, "residual_norm": 0.0}, step=0.1)
    sub, _ = _build(
        solver, kind="fista", lhs_mode="newton", newton_inner_maxiter=3, newton_inner_tol=1e-3
    )
    failure = _solve(sub)["phase_solve_failure"]
    assert len(solver.calls) == 3
    assert failure["stop_reason"] == "newton_inner_maxiter"


def test_newton_loop_that_settles_or_runs_one_build_does_not_fail() -> None:
    settled = _BoundedSolver({"converged": True, "iterations": 1, "residual_norm": 0.0})
    sub, _ = _build(
        settled, kind="fista", lhs_mode="newton", newton_inner_maxiter=3, newton_inner_tol=1e-3
    )
    assert _solve(sub)["phase_solve_converged"] is True
    assert len(settled.calls) == 1

    single = _BoundedSolver({"converged": True, "iterations": 1, "residual_norm": 0.0}, step=0.1)
    sub, _ = _build(single, kind="fista", lhs_mode="newton", newton_inner_maxiter=1)
    assert _solve(sub)["phase_solve_converged"] is True
