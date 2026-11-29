"""``PFFSubSolver`` natural-map KKT certificate, residual-chain telemetry and Armijo line search.

NumPy doubles on a tiny bounded quadratic ``1/2 <d, A d> - <b, d>`` on ``[lb, 1]``
(diagonal ``A``, so the exact QP solution is a clip); the bounded-solver double
returns that solution, or a damped / overshooting version of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from tifft.Sim_managers.config.schema import DamageSolverConfig, PhiSolverConfig
from tifft.Sim_managers.factories.solver_factory import SolverBundle
from tifft.Sim_managers.strategies.sub_solvers import PFFSubSolver
from tifft.Sim_managers.strategies.sub_solvers.phase_field import (
    _kkt_certificate_satisfied,
    _kkt_certificate_verdict,
)


class _Field:
    def __init__(self, values: np.ndarray) -> None:
        self.values = np.asarray(values, dtype=np.float64).copy()

    def to_numpy(self) -> np.ndarray:
        return self.values.copy()

    def assign(self, values: np.ndarray) -> None:
        self.values = np.asarray(values, dtype=np.float64).copy()

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape


@dataclass
class _ExactBoxQP:
    """``argmin 1/2 <d, A d> - <b, d>`` on ``[lb, 1]`` for diagonal ``A`` (a clip), scaled."""

    A: np.ndarray
    b: np.ndarray
    overshoot: float = 1.0  # 1 = exact; >1 overshoots along the step; <1 damps it
    calls: list[dict[str, Any]] = field(default_factory=list)

    def set_operator(self, operator: Any) -> None:
        self.operator = operator

    def set_rhs(self, rhs: Any) -> None:
        self.rhs = rhs

    def solve(self, phi: _Field, phi_prev: _Field, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(dict(kwargs))
        d = phi.to_numpy()
        lb = phi_prev.to_numpy()
        exact = np.clip(self.b / self.A, lb, 1.0)
        # a real bounded solver never leaves the box: clip the scaled step
        phi.assign(np.clip(d + self.overshoot * (exact - d), lb, 1.0))
        return {"converged": True, "iterations": 3, "residual_norm": 0.0}


def _build(
    A: np.ndarray,
    b: np.ndarray,
    *,
    overshoot: float = 1.0,
    a0: float = 2.0,
    diagonal_preconditioner: bool = False,
    **cfg_over: Any,
) -> tuple[PFFSubSolver, _ExactBoxQP]:
    solver = _ExactBoxQP(A=A, b=b, overshoot=overshoot)
    phi_solver_kwargs: dict[str, Any] = {"type": "fista", "rtol": 1e-8, "maxiter": 10}
    if diagonal_preconditioner:
        phi_solver_kwargs.update(
            diagonal_preconditioner=True,
            lipschitz_mode="analytic",
            stop_units="gradient",
        )
    cfg = DamageSolverConfig(
        phi_solver=PhiSolverConfig(**phi_solver_kwargs),
        stagger_phi_tol=1e-12,
        **cfg_over,
    )
    bundle = SolverBundle(
        solver=solver,
        solver_kind="fista",
        preconditioner_choice="none",
        solve_kwargs={"rtol": 1e-8, "maxiter": 10},
    )
    sub = PFFSubSolver(bundle, cfg)

    def apply_A(y: np.ndarray, x: np.ndarray) -> None:
        y[...] = A * x

    sub.set_operator_builder(lambda stress, strain, phi: apply_A)
    sub.set_rhs_builder(lambda stress, strain, phi: b)
    sub.set_residual_scale_provider(lambda stress, strain, phi: a0)
    if diagonal_preconditioner:
        sub.set_lipschitz_provider(lambda stress, strain, phi: float(np.max(A)))
    # local energy of the quadratic model: -<b, d> (the mass 1/2 <d, A d> is
    # added by the sub-solver from the operator); nothing to subtract since
    # the operator carries no separate "mass" here beyond A itself
    sub.set_local_energy_provider(lambda stress, strain, phi: -float(np.dot(b, phi.to_numpy())))
    return sub, solver


def _natural_map(d, lb, A, b, a0):
    return np.max(np.abs(d - np.clip(d - (A * d - b) / a0, lb, 1.0)))


A = np.array([4.0, 2.0, 1.0])
B = np.array([2.0, 3.0, -1.0])  # exact minimiser on [0, 1]: (0.5, 1.0, 0.0)


class _ReportingBoxQP(_ExactBoxQP):
    """:class:`_ExactBoxQP` that also reports FISTA's natural-map exit norms."""

    exit_inf: float = 4.0e-7
    exit_rms: float = 5.0e-8
    exit_l2: float = 8.9e-6  # FISTA's ``pg_norm``: an L2, NOT the certificate

    def solve(self, phi: _Field, phi_prev: _Field, **kwargs: Any) -> dict[str, Any]:
        out = super().solve(phi, phi_prev, **kwargs)
        out.update(
            residual_norm=self.exit_l2,
            projected_residual_inf=self.exit_inf,
            projected_residual_rms=self.exit_rms,
            projected_residual_l2=self.exit_l2,
            stop_reason="kkt_certificate",
        )
        return out


def _build_reporting(
    *,
    overshoot: float = 1.0,
    a0: float = 2.0,
    bundle_kwargs: dict[str, Any] | None = None,
    **cfg_over: Any,
) -> tuple[PFFSubSolver, _ReportingBoxQP]:
    solver = _ReportingBoxQP(A=A, b=B, overshoot=overshoot)
    cfg = DamageSolverConfig(
        phi_solver=PhiSolverConfig(type="fista", rtol=1e-8, maxiter=10),
        stagger_phi_tol=1e-12,
        **cfg_over,
    )
    bundle = SolverBundle(
        solver=solver,
        solver_kind="fista",
        preconditioner_choice="none",
        solve_kwargs={"rtol": 1e-8, "maxiter": 10, **(bundle_kwargs or {})},
    )
    sub = PFFSubSolver(bundle, cfg)
    sub.set_operator_builder(lambda stress, strain, phi: lambda y, x: y.__setitem__(..., A * x))
    sub.set_rhs_builder(lambda stress, strain, phi: B)
    sub.set_residual_scale_provider(lambda stress, strain, phi: a0)
    sub.set_local_energy_provider(lambda stress, strain, phi: -float(np.dot(B, phi.to_numpy())))
    return sub, solver


def _gate(sub: PFFSubSolver, *, maximum: float, rms: float) -> None:
    """Inject the acceptance gate exactly as ``install_strict_gates`` does."""
    original = sub._natural_map

    def natural_map(phi, *args, **kwargs):
        result = original(phi, *args, **kwargs)
        ndof = np.asarray(phi.to_numpy()).size
        result.update(
            kkt_max_tolerance=maximum,
            kkt_rms_tolerance=rms,
            kkt_rms_over_a0=result["kkt_l2_over_a0"] / np.sqrt(ndof),
        )
        return result

    sub._natural_map = natural_map


def _solve(sub: PFFSubSolver, phi: np.ndarray, lb: np.ndarray | None = None) -> dict[str, Any]:
    return sub.solve(
        stress=None,
        strain=None,
        phi=_Field(np.asarray(phi, dtype=float)),
        phi_prev=_Field(np.zeros(3) if lb is None else np.asarray(lb, dtype=float)),
    )


# ---------------------------------------------------------------------------
class TestCertificate:
    @pytest.mark.parametrize("diagonal_preconditioner", [False, True])
    def test_every_fista_route_receives_the_strict_inner_certificate(self, diagonal_preconditioner):
        sub, _solver = _build(
            A,
            B,
            kkt_tol=1e-4,
            diagonal_preconditioner=diagonal_preconditioner,
        )
        phi = _Field(np.array([0.1, 0.2, 0.3]))
        kwargs = sub._solve_kwargs_for_call(
            sub._solve_kwargs_for_inner(), stress=None, strain=None, phi=phi
        )

        assert sub._cfg.phi_inner_gate_ratio == pytest.approx(0.025)
        assert kwargs["certificate_scale"] == pytest.approx(2.0)
        assert kwargs["certificate_tol"] == pytest.approx(2.5e-6)

    @pytest.mark.parametrize("ratio", [0.0, 1.0])
    def test_inner_gate_ratio_must_be_strict(self, ratio):
        with pytest.raises(ValueError, match="phi_inner_gate_ratio"):
            DamageSolverConfig(phi_inner_gate_ratio=ratio)

    def test_entry_state_below_tol_is_not_solved_and_reports_the_certificate(self):
        sub, solver = _build(A, B, kkt_tol=1e-9)
        d_star = _Field(np.array([0.5, 1.0, 0.0]))
        out = sub.solve(stress=None, strain=None, phi=d_star, phi_prev=_Field(np.zeros(3)))
        assert solver.calls == []
        assert out["stop_reason"] == "kkt_converged"
        assert out["iterations"] == 0 and out["converged"] is True
        assert out["kkt_converged_at_start"] is True and out["kkt_converged"] is True
        assert out["kkt_start_over_a0"] == 0.0 and out["bounded_solves"] == 0
        assert out["relinearisations"] == 1
        np.testing.assert_array_equal(d_star.to_numpy(), [0.5, 1.0, 0.0])

    def test_evaluate_kkt_rebuilds_residual_without_solving(self):
        sub, solver = _build(A, B, kkt_tol=1e-9)
        d0 = _Field(np.array([0.1, 0.2, 0.3]))
        lb = _Field(np.zeros(3))
        before = d0.to_numpy().copy()
        out = sub.evaluate_kkt(stress=None, strain=None, phi=d0, phi_prev=lb)
        assert solver.calls == []
        assert out["bounded_solves"] == 0
        assert out["iterations"] == 0
        assert out["kkt_over_a0"] == pytest.approx(_natural_map(before, lb.to_numpy(), A, B, 2.0))
        np.testing.assert_array_equal(d0.to_numpy(), before)

    def test_entry_state_above_tol_is_solved_and_the_residual_is_the_natural_map(self):
        sub, solver = _build(A, B, kkt_tol=1e-9)
        d0 = np.array([0.1, 0.2, 0.3])
        lb = np.zeros(3)
        out = sub.solve(stress=None, strain=None, phi=_Field(d0), phi_prev=_Field(lb))
        assert len(solver.calls) == 1
        assert out["kkt_converged_at_start"] is False
        assert out["kkt_start_over_a0"] == pytest.approx(_natural_map(d0, lb, A, B, 2.0))
        # picard: one build, one solve — no certificate of the solved state
        assert out["relinearisations"] == 1 and out["bounded_solves"] == 1
        assert out["kkt_end_over_a0"] == out["kkt_start_over_a0"]

    def test_committed_lower_bound_enters_the_natural_map(self):
        """A dof pinned at its lower bound with R > 0 is a KKT point; the same
        state with the bound released is not."""
        sub, _ = _build(A, B, kkt_tol=1e-9)
        d = np.array([0.5, 1.0, 0.4])  # dof 2: R = A d - b = 0.4 + 1 > 0
        pinned = sub.solve(
            stress=None, strain=None, phi=_Field(d), phi_prev=_Field(np.array([0.0, 0.0, 0.4]))
        )
        assert pinned["kkt_converged_at_start"] is True
        sub2, _ = _build(A, B, kkt_tol=1e-9)
        free = sub2.solve(stress=None, strain=None, phi=_Field(d), phi_prev=_Field(np.zeros(3)))
        assert free["kkt_converged_at_start"] is False
        assert free["kkt_start_over_a0"] == pytest.approx(0.4)  # clipped at the bound 0

    def test_nan_residual_never_certifies(self):
        sub, _ = _build(A, B, kkt_tol=1e9)
        out = sub.solve(
            stress=None,
            strain=None,
            phi=_Field(np.array([np.nan, 0.0, 0.0])),
            phi_prev=_Field(np.zeros(3)),
        )
        assert out["kkt_converged_at_start"] is False
        assert np.isnan(out["kkt_start_over_a0"])

    def test_kkt_tol_requires_a_residual_scale_provider(self):
        sub, _ = _build(A, B, kkt_tol=1e-9)
        sub._residual_scale_provider = None
        with pytest.raises(RuntimeError, match="residual_scale"):
            sub.solve(
                stress=None, strain=None, phi=_Field(np.zeros(3)), phi_prev=_Field(np.zeros(3))
            )


# ---------------------------------------------------------------------------
class TestInnerLoop:
    @pytest.mark.parametrize("rebuilt_rhs", [1e-4, 2e-4, np.nan])
    def test_small_update_rebuilds_installed_state_before_stall(self, rebuilt_rhs):
        """A small last-budget update must be certified on the synchronized equation."""
        sub, solver = _build(
            np.array([1.0]),
            np.array([1e-4]),
            a0=1.0,
            pff_lhs_mode="newton",
            newton_inner_maxiter=1,
            newton_inner_tol=1e-3,
            kkt_tol=1e-8,
        )
        phi = _Field(np.zeros(1))
        compact = np.zeros(1)
        seen = []

        def sync():
            compact[:] = phi.to_numpy()

        def build_operator(stress, strain, phi):
            seen.append(("operator", float(compact[0])))
            return lambda y, x: y.__setitem__(..., x)

        def build_rhs(stress, strain, phi):
            seen.append(("rhs", float(compact[0])))
            return np.array([1e-4 if compact[0] == 0.0 else rebuilt_rhs])

        sub.set_sync_fn(sync)
        sub.set_operator_builder(build_operator)
        sub.set_rhs_builder(build_rhs)
        out = sub.solve(stress=None, strain=None, phi=phi, phi_prev=_Field(np.zeros(1)))
        assert seen == [("operator", 0.0), ("rhs", 0.0), ("operator", 1e-4), ("rhs", 1e-4)]
        assert len(solver.calls) == out["bounded_solves"] == 1
        assert out["relinearisations"] == len(out["kkt_history"]) == 2
        assert out["iterations"] == 3
        assert out["kkt_start_over_a0"] == pytest.approx(1e-4)
        assert out["kkt_converged_at_start"] is False
        passes = bool(rebuilt_rhs == 1e-4)
        assert out["converged"] is passes
        assert out["kkt_converged"] is passes
        assert out["kkt_stalled"] is not passes
        assert out["stop_reason"] == ("converged" if passes else "kkt_stalled")
        expected = abs(1e-4 - rebuilt_rhs)
        if np.isfinite(expected):
            assert out["kkt_end_over_a0"] == pytest.approx(expected)
        else:
            assert np.isnan(out["kkt_end_over_a0"])
        np.testing.assert_array_equal(phi.to_numpy(), [1e-4])

    def test_nonfinite_small_update_never_certifies(self):
        sub, solver = _build(
            A,
            B,
            overshoot=np.nan,
            pff_lhs_mode="newton",
            newton_inner_maxiter=1,
            kkt_tol=1e-8,
        )
        out = sub.solve(
            stress=None, strain=None, phi=_Field(np.zeros(3)), phi_prev=_Field(np.zeros(3))
        )
        assert len(solver.calls) == 1
        assert out["relinearisations"] == 2
        assert np.isnan(out["kkt_end_over_a0"])
        assert out["kkt_converged"] is False
        assert out["converged"] is False
        assert out["stop_reason"] == "kkt_stalled"

    def test_small_update_final_certificate_retains_observer_rms_gate(self):
        sub, solver = _build(
            np.ones(1),
            np.array([1e-4]),
            a0=1.0,
            pff_lhs_mode="newton",
            newton_inner_maxiter=1,
            newton_inner_tol=1e-3,
            kkt_tol=1e-8,
        )
        natural_map = sub._natural_map

        def with_rms(*args):
            result = natural_map(*args)
            # An observer can enforce its own active-support normalization.
            return dict(
                result, kkt_max_tolerance=1e-8, kkt_rms_tolerance=1e-10, kkt_rms_over_a0=1e-9
            )

        sub._natural_map = with_rms
        out = sub.solve(
            stress=None, strain=None, phi=_Field(np.zeros(1)), phi_prev=_Field(np.zeros(1))
        )
        assert len(solver.calls) == 1
        assert out["kkt_end_over_a0"] == 0.0
        assert out["kkt_history"][-1]["kkt_rms_over_a0"] == 1e-9
        assert out["kkt_converged"] is False
        assert out["stop_reason"] == "kkt_stalled"

    def test_newton_loop_stops_on_the_certificate_not_the_increment(self):
        sub, solver = _build(A, B, pff_lhs_mode="newton", newton_inner_maxiter=10, kkt_tol=1e-9)
        out = sub.solve(
            stress=None,
            strain=None,
            phi=_Field(np.array([0.1, 0.2, 0.3])),
            phi_prev=_Field(np.zeros(3)),
        )
        # exact QP: one solve lands on the minimiser, the next build certifies it
        assert len(solver.calls) == 1
        assert out["relinearisations"] == 2 and out["bounded_solves"] == 1
        assert out["kkt_converged"] is True and out["kkt_converged_at_start"] is False
        assert out["kkt_end_over_a0"] == 0.0
        assert out["stagger_converged"] is True and out["stop_reason"] == "converged"

    def test_damped_solver_is_not_certified_by_small_increments(self):
        """Tiny increments with a large residual pass an increment test and fail the certificate."""
        sub, solver = _build(
            A,
            B,
            overshoot=1e-3,
            pff_lhs_mode="newton",
            max_stagger=1,
            newton_inner_maxiter=4,
            newton_inner_tol=1e-2,  # the damped increment (~1e-3) passes it at once
            kkt_tol=1e-9,
        )
        out = sub.solve(
            stress=None,
            strain=None,
            phi=_Field(np.array([0.1, 0.2, 0.3])),
            phi_prev=_Field(np.zeros(3)),
        )
        # the iterate stopped moving (below newton_inner_tol) WITHOUT
        # certifying: that is stagnation, reported as such — never success
        assert len(solver.calls) == 1
        assert out["kkt_converged"] is False and out["kkt_stalled"] is True
        assert out["kkt_end_over_a0"] > 0.1
        assert out["converged"] is False and out["stagger_converged"] is False
        assert out["stop_reason"] == "kkt_stalled"

    def test_budget_exhaustion_is_reported_and_never_converges(self):
        # halving the distance every solve: never certified, never stalled
        sub, solver = _build(
            A, B, overshoot=0.5, pff_lhs_mode="newton", newton_inner_maxiter=4, kkt_tol=1e-9
        )
        out = sub.solve(
            stress=None,
            strain=None,
            phi=_Field(np.array([0.1, 0.2, 0.3])),
            phi_prev=_Field(np.zeros(3)),
        )
        assert len(solver.calls) == 4 and out["relinearisations"] == 4
        assert out["kkt_converged"] is False and out["kkt_stalled"] is False
        assert out["converged"] is False and out["stop_reason"] == "kkt_budget"
        assert out["stagger_iterations"] == 4

    def test_budget_is_not_multiplied_by_max_stagger(self):
        sub, solver = _build(
            A,
            B,
            overshoot=0.5,
            pff_lhs_mode="newton",
            max_stagger=20,
            newton_inner_maxiter=3,
            kkt_tol=1e-9,
        )
        sub.solve(
            stress=None,
            strain=None,
            phi=_Field(np.array([0.1, 0.2, 0.3])),
            phi_prev=_Field(np.zeros(3)),
        )
        assert len(solver.calls) == 3

    def test_a_dtol_stop_is_subordinate_to_the_certificate(self):
        """A dtol stop has not solved the QP; under kkt_tol it never counts as a converged solve."""

        class _DtolSolver(_ExactBoxQP):
            def solve(self, phi, phi_prev, **kwargs):
                out = super().solve(phi, phi_prev, **kwargs)
                return {**out, "converged": True, "stop_reason": "dtol"}

        def build(**over):
            solver = _DtolSolver(A=A, b=B, overshoot=0.5)
            cfg = DamageSolverConfig(
                phi_solver=PhiSolverConfig(type="fista", rtol=1e-8, maxiter=10), **over
            )
            bundle = SolverBundle(
                solver=solver,
                solver_kind="fista",
                preconditioner_choice="none",
                solve_kwargs={"rtol": 1e-8, "maxiter": 10},
            )
            sub = PFFSubSolver(bundle, cfg)
            sub.set_operator_builder(lambda s, e, p: lambda y, x: y.__setitem__(..., A * x))
            sub.set_rhs_builder(lambda s, e, p: B)
            sub.set_residual_scale_provider(lambda s, e, p: 2.0)
            return sub

        with_probe = build(kkt_tol=1e-9).solve(
            stress=None,
            strain=None,
            phi=_Field(np.array([0.1, 0.2, 0.3])),
            phi_prev=_Field(np.zeros(3)),
        )
        assert with_probe["solver_converged"] is False
        assert with_probe["solver_diagnostics"][0]["stop_reason"] == "dtol_uncertified"
        assert with_probe["stop_reason"] == "dtol_uncertified"
        legacy = build().solve(
            stress=None,
            strain=None,
            phi=_Field(np.array([0.1, 0.2, 0.3])),
            phi_prev=_Field(np.zeros(3)),
        )
        assert legacy["solver_converged"] is True  # unchanged without the knob
        assert legacy["solver_diagnostics"][0]["stop_reason"] == "dtol"

    def test_an_atol_state_stop_is_subordinate_to_the_certificate(self):
        class _StateSolver(_ExactBoxQP):
            def solve(self, phi, phi_prev, **kwargs):
                out = super().solve(phi, phi_prev, **kwargs)
                return {**out, "converged": True, "stop_reason": "atol_state"}

        solver = _StateSolver(A=A, b=B, overshoot=0.5)
        cfg = DamageSolverConfig(
            phi_solver=PhiSolverConfig(type="fista", rtol=1e-8, maxiter=10),
            kkt_tol=1e-9,
        )
        bundle = SolverBundle(
            solver=solver,
            solver_kind="fista",
            preconditioner_choice="none",
            solve_kwargs={"rtol": 1e-8, "maxiter": 10},
        )
        sub = PFFSubSolver(bundle, cfg)
        sub.set_operator_builder(lambda s, e, p: lambda y, x: y.__setitem__(..., A * x))
        sub.set_rhs_builder(lambda s, e, p: B)
        sub.set_residual_scale_provider(lambda s, e, p: 2.0)

        out = sub.solve(
            stress=None,
            strain=None,
            phi=_Field(np.array([0.1, 0.2, 0.3])),
            phi_prev=_Field(np.zeros(3)),
        )
        assert out["solver_converged"] is False
        assert out["solver_diagnostics"][0]["stop_reason"] == "atol_state_uncertified"

    def test_device_accumulating_energy_provider_protocol(self):
        """``provider(stress, strain, phi, out, slot)`` adds into ``out[slot]`` (host array
        on the NumPy path) and the legacy float form still works."""
        seen: list[Any] = []

        def accumulating(stress, strain, phi, out, slot):
            seen.append((type(out).__name__, slot))
            out[slot] += -float(np.dot(B, phi.to_numpy()))

        sub, _ = _build(A, B, line_search="armijo")
        sub.set_local_energy_provider(accumulating)
        d0 = np.array([0.1, 0.2, 0.3])
        out = sub.solve(stress=None, strain=None, phi=_Field(d0), phi_prev=_Field(np.zeros(3)))
        (ls,) = out["line_search_history"]
        assert seen and seen[0] == ("ndarray", 2)
        e0 = -np.dot(B, d0) + 0.5 * np.dot(d0, A * d0)
        assert ls["energy_before"] == pytest.approx(e0)
        assert ls["accepted"] is True

    def test_picard_with_the_probe_never_claims_convergence_after_a_solve(self):
        sub, solver = _build(A, B, kkt_tol=1e-9)  # exact QP, one solve
        out = sub.solve(
            stress=None,
            strain=None,
            phi=_Field(np.array([0.1, 0.2, 0.3])),
            phi_prev=_Field(np.zeros(3)),
        )
        assert len(solver.calls) == 1 and out["solver_converged"] is True
        # the solved state was not re-certified: no convergence claim
        assert out["stagger_converged"] is False and out["converged"] is False
        assert out["stop_reason"] == "kkt_unverified"

    def test_sync_hook_runs_after_every_accepted_update(self):
        sub, _ = _build(A, B, pff_lhs_mode="newton", newton_inner_maxiter=10, kkt_tol=1e-9)
        calls: list[str] = []
        sub.set_sync_fn(lambda: calls.append("sync"))
        sub.solve(
            stress=None,
            strain=None,
            phi=_Field(np.array([0.1, 0.2, 0.3])),
            phi_prev=_Field(np.zeros(3)),
        )
        assert calls == ["sync"]


# ---------------------------------------------------------------------------
class TestLineSearch:
    def test_exact_step_is_accepted_at_theta_one(self):
        sub, _ = _build(A, B, line_search="armijo")
        d0 = np.array([0.1, 0.2, 0.3])
        phi = _Field(d0)
        out = sub.solve(stress=None, strain=None, phi=phi, phi_prev=_Field(np.zeros(3)))
        (ls,) = out["line_search_history"]
        assert ls["accepted"] is True and ls["theta"] == 1.0 and ls["halvings"] == 0
        assert ls["descent_direction"] is True
        assert ls["energy_after"] < ls["energy_before"]
        assert out["line_search_failures"] == 0 and out["line_search_theta_min"] == 1.0
        np.testing.assert_allclose(phi.to_numpy(), [0.5, 1.0, 0.0])

    def test_overshooting_trial_is_backtracked_on_the_energy(self):
        # 6x overshoot along the exact step (clipped to the box): dof 0 lands
        # at 1 where its energy 2 d^2 - 2 d is 0 > -0.48 — the full step
        # increases the energy
        sub, _ = _build(A, B, overshoot=6.0, line_search="armijo")
        d0 = np.array([0.4, 0.9, 0.05])
        phi = _Field(d0)
        out = sub.solve(stress=None, strain=None, phi=phi, phi_prev=_Field(np.zeros(3)))
        (ls,) = out["line_search_history"]
        assert ls["accepted"] is True and 0.0 < ls["theta"] < 1.0 and ls["halvings"] >= 1
        assert (
            ls["energy_after"]
            <= ls["energy_before"] + 1e-4 * ls["theta"] * ls["directional_derivative"]
        )
        # accepted point = base + theta * (trial - base)
        trial = np.clip(d0 + 6.0 * (np.array([0.5, 1.0, 0.0]) - d0), 0.0, 1.0)
        np.testing.assert_allclose(phi.to_numpy(), d0 + ls["theta"] * (trial - d0))

    def test_non_decreasing_direction_is_reverted_and_reported(self):
        # a "solver" that moves AWAY from the minimiser
        sub, _ = _build(A, B, overshoot=-1.0, line_search="armijo", line_search_max_halvings=3)
        d0 = np.array([0.4, 0.9, 0.05])
        phi = _Field(d0)
        out = sub.solve(stress=None, strain=None, phi=phi, phi_prev=_Field(np.zeros(3)))
        (ls,) = out["line_search_history"]
        # a non-descent direction is reverted OUTRIGHT: Armijo's threshold
        # would admit an energy increase, so no theta is even tried
        assert ls["accepted"] is False and ls["theta"] == 0.0 and ls["halvings"] == 0
        assert ls["descent_direction"] is False and ls["reason"] == "not_descent"
        assert out["line_search_failures"] == 1 and out["line_search_theta_min"] is None
        np.testing.assert_array_equal(phi.to_numpy(), d0)

    def test_a_positive_slope_full_step_is_never_accepted(self):
        """``E(d) = d - (1 - 5e-5) d^2`` on [0, 1], base 0, trial 1: the full step
        raises the energy by 5e-5 but ``E(0) + c1 * <R, s> = 1e-4`` would have
        admitted it — the descent guard is what refuses it."""
        A1 = np.array([-2.0 * (1.0 - 5e-5)])  # E = 1/2 A d^2 - b d with b = -1
        B1 = np.array([-1.0])

        class _ToOne:
            def set_operator(self, op):
                pass

            def set_rhs(self, rhs):
                pass

            def solve(self, phi, phi_prev, **kw):
                phi.assign(np.array([1.0]))
                return {"converged": True, "iterations": 1, "residual_norm": 0.0}

        cfg = DamageSolverConfig(
            phi_solver=PhiSolverConfig(type="fista", rtol=1e-8, maxiter=10),
            line_search="armijo",
        )
        bundle = SolverBundle(
            solver=_ToOne(),
            solver_kind="fista",
            preconditioner_choice="none",
            solve_kwargs={"rtol": 1e-8, "maxiter": 10},
        )
        sub = PFFSubSolver(bundle, cfg)
        sub.set_operator_builder(lambda s, e, p: lambda y, x: y.__setitem__(..., A1 * x))
        sub.set_rhs_builder(lambda s, e, p: B1)
        sub.set_local_energy_provider(lambda s, e, p: -float(np.dot(B1, p.to_numpy())))
        phi = _Field(np.array([0.0]))
        out = sub.solve(stress=None, strain=None, phi=phi, phi_prev=_Field(np.zeros(1)))
        (ls,) = out["line_search_history"]
        assert ls["directional_derivative"] == pytest.approx(1.0)  # R(0) = -b = 1 > 0
        assert ls["accepted"] is False and ls["reason"] == "not_descent"
        assert ls["energy_after"] == ls["energy_before"] == 0.0
        np.testing.assert_array_equal(phi.to_numpy(), [0.0])

    def test_line_search_requires_an_energy_provider(self):
        sub, _ = _build(A, B, line_search="armijo")
        sub._local_energy_provider = None
        with pytest.raises(RuntimeError, match="local_energy"):
            sub.solve(
                stress=None, strain=None, phi=_Field(np.zeros(3)), phi_prev=_Field(np.zeros(3))
            )

    def test_step_anchor_adds_the_proximal_energy_and_reports_the_unregularised_residual(self):
        """With a step anchor the assembled system is A d = b + mu d_n ... here the
        double's ``A``/``b`` already ARE the regularised system; the provider only
        tells the sub-solver which part is proximal."""
        mu = 0.5
        anchor = _Field(np.array([0.0, 0.0, 0.0]))
        sub, _ = _build(A, B, kkt_tol=1e-9, line_search="armijo")
        sub.set_proximal_term_provider(lambda: (mu, anchor))
        d0 = np.array([0.1, 0.2, 0.3])
        out = sub.solve(stress=None, strain=None, phi=_Field(d0), phi_prev=_Field(np.zeros(3)))
        lb = np.zeros(3)
        assert out["kkt_start_over_a0"] == pytest.approx(_natural_map(d0, lb, A, B, 2.0))
        r_unreg = A * d0 - B - mu * (d0 - anchor.to_numpy())
        n_unreg = np.max(np.abs(d0 - np.clip(d0 - r_unreg / 2.0, lb, 1.0)))
        assert out["kkt_unreg_start_over_a0"] == pytest.approx(n_unreg)
        (ls,) = out["line_search_history"]
        e0 = -np.dot(B, d0) + 0.5 * np.dot(d0, A * d0) + 0.5 * mu * np.dot(d0, d0)
        assert ls["energy_before"] == pytest.approx(e0)


# ---------------------------------------------------------------------------
class TestVerdictIsTheDecision:
    """The verdict helper must not change what ``_kkt_certificate_satisfied`` says."""

    @pytest.mark.parametrize(
        "probe,tol",
        [
            (None, 1e-6),
            ({"kkt_over_a0": 1e-7}, None),
            ({"kkt_over_a0": 1e-7}, 1e-6),
            ({"kkt_over_a0": 1e-5}, 1e-6),
            ({"kkt_over_a0": -1.0}, 1e-6),
            ({"kkt_over_a0": float("nan")}, 1e-6),
            ({"kkt_over_a0": 5e-6, "kkt_max_tolerance": 1e-5}, 1e-6),
            (
                {
                    "kkt_over_a0": 5e-6,
                    "kkt_max_tolerance": 1e-5,
                    "kkt_rms_over_a0": 1e-8,
                    "kkt_rms_tolerance": 1e-7,
                },
                1e-6,
            ),
            (
                {
                    "kkt_over_a0": 5e-6,
                    "kkt_max_tolerance": 1e-5,
                    "kkt_rms_over_a0": 1e-6,
                    "kkt_rms_tolerance": 1e-7,
                },
                1e-6,
            ),
            (
                {
                    "kkt_over_a0": float("nan"),
                    "kkt_max_tolerance": 1e-5,
                    "kkt_rms_over_a0": 1e-8,
                    "kkt_rms_tolerance": 1e-7,
                },
                1e-6,
            ),
        ],
    )
    def test_verdict_satisfied_matches_the_boolean_helper(self, probe, tol):
        assert _kkt_certificate_verdict(probe, tol)["satisfied"] == _kkt_certificate_satisfied(
            probe, tol
        )

    def test_combined_verdict_names_the_injected_gate_not_the_requested_tolerance(self):
        probe = {
            "kkt_over_a0": 5e-6,
            "kkt_max_tolerance": 1e-5,
            "kkt_rms_over_a0": 1e-8,
            "kkt_rms_tolerance": 1e-7,
        }
        verdict = _kkt_certificate_verdict(probe, 1e-6)
        assert verdict["satisfied"] is True
        assert verdict["policy"] == "combined"
        # the number that DECIDED, and the number that was asked for
        assert verdict["max_tolerance"] == 1e-5
        assert verdict["requested"] == 1e-6


# ---------------------------------------------------------------------------
class TestChainPerRelinearisation:
    def test_every_build_carries_its_certificate_and_the_solve_that_followed(self):
        # a damped solver never certifies, so the newton loop spends its budget
        sub, solver = _build_reporting(
            overshoot=0.25,
            kkt_tol=1e-9,
            pff_lhs_mode="newton",
            newton_inner_maxiter=3,
            newton_inner_tol=1e-14,
            bundle_kwargs={"atol_state": 3e-7},
        )
        out = _solve(sub, [0.0, 0.0, 0.0])
        history = out["kkt_history"]
        assert len(history) == out["relinearisations"] == 3
        assert len(solver.calls) == out["bounded_solves"] == 3
        for i, entry in enumerate(history, start=1):
            assert entry["relinearisation"] == i
            assert entry["probe_kind"] == "build"
            assert entry["certified"] is False
            assert entry["certificate_policy"] == "scalar"
            assert entry["certificate_tolerance"] == entry["requested_kkt_tol"] == 1e-9
            # the frozen subproblem that followed THIS build
            # the inner solve is gated strictly below the requested tolerance
            assert entry["solve_certificate_tol"] == pytest.approx(
                sub._cfg.phi_inner_gate_ratio * 1e-9
            )
            assert entry["solve_atol_state"] == 3e-7
            assert entry["exit_kkt_over_a0"] == solver.exit_inf
            assert entry["exit_kkt_rms_over_a0"] == solver.exit_rms
            assert entry["exit_stop_reason"] == "kkt_certificate"
            assert entry["exit_converged"] is True
        assert out["ended_by"] == "inner_budget"
        assert out["ended_by_decision"] == 1

    def test_the_certifying_build_has_no_solve_attached(self):
        sub, solver = _build_reporting(kkt_tol=1e-9)
        out = _solve(sub, [0.5, 1.0, 0.0])  # the exact minimiser
        assert solver.calls == [] and out["stop_reason"] == "kkt_converged"
        (entry,) = out["kkt_history"]
        assert entry["certified"] is True and entry["probe_kind"] == "build"
        assert "exit_kkt_over_a0" not in entry
        assert out["ended_by"] == "entry_certificate"
        assert out["ended_by_decision"] == 2

    def test_a_solve_then_a_certificate_reads_as_the_channel_decision(self):
        sub, solver = _build_reporting(
            kkt_tol=1e-9, pff_lhs_mode="newton", newton_inner_maxiter=4, newton_inner_tol=1e-14
        )
        out = _solve(sub, [0.0, 0.0, 0.0])
        assert len(solver.calls) == 1  # exact solver: one step reaches the minimiser
        assert out["ended_by"] == "channel_certificate"
        assert out["ended_by_decision"] == 2
        assert out["kkt_history"][-1]["certified"] is True
        assert out["kkt_exit_over_a0"] == solver.exit_inf

    def test_exit_residual_is_the_maximum_not_the_reported_l2(self):
        sub, solver = _build_reporting(kkt_tol=1e-9, pff_lhs_mode="newton", newton_inner_maxiter=2)
        out = _solve(sub, [0.0, 0.0, 0.0])
        # solver_diagnostics' residual_norm is FISTA's pg_norm (an L2) and is
        # NOT the quantity certificate_tol gates; the chain records both.
        assert out["solver_diagnostics"][0]["residual_norm"] == solver.exit_l2
        assert out["kkt_exit_over_a0"] == solver.exit_inf != solver.exit_l2


# ---------------------------------------------------------------------------
class TestBindingGateIsReported:
    def test_a_gate_looser_than_the_requested_tolerance_is_reported_as_binding(self):
        sub, solver = _build_reporting(kkt_tol=1e-6)
        _gate(sub, maximum=1e-5, rms=1e-2)
        # entry at the exact minimiser: the rebuilt residual is 0 there, so
        # nudge it with a probe that reports a value inside the band instead
        original = sub._natural_map
        sub._natural_map = lambda *a, **k: {**original(*a, **k), "kkt_over_a0": 5e-6}
        out = _solve(sub, [0.5, 1.0, 0.0])
        assert solver.calls == []  # the gate certified it: decision unchanged
        assert out["kkt_decision2_binding"] is True
        assert out["decision_tolerances"]["policy"] == "combined"
        assert out["decision_tolerances"]["acceptance_gate_injected"] is True
        assert out["decision_tolerances"]["channel_max"] == 1e-5
        assert out["decision_tolerances"]["requested_kkt_tol"] == 1e-6
        assert out["kkt_gate_ratio"] == pytest.approx(0.5)
        assert out["kkt_tol_ratio"] == pytest.approx(5.0)

    def test_a_state_inside_the_requested_tolerance_is_not_binding(self):
        sub, _ = _build_reporting(kkt_tol=1e-6)
        _gate(sub, maximum=1e-5, rms=1e-2)
        original = sub._natural_map
        sub._natural_map = lambda *a, **k: {**original(*a, **k), "kkt_over_a0": 5e-7}
        out = _solve(sub, [0.5, 1.0, 0.0])
        assert out["kkt_decision2_binding"] is False
        assert out["kkt_tol_ratio"] == pytest.approx(0.5)

    def test_without_an_injected_gate_nothing_is_binding(self):
        sub, _ = _build_reporting(kkt_tol=1e-9)
        out = _solve(sub, [0.5, 1.0, 0.0])
        assert out["kkt_decision2_binding"] is False
        assert out["decision_tolerances"]["acceptance_gate_injected"] is False
        assert out["decision_tolerances"]["policy"] == "scalar"


# ---------------------------------------------------------------------------
class TestAcceptanceAndIdentity:
    def test_acceptance_eligible_mirrors_the_strategy_predicate(self):
        """``_damage_kkt_status``: certified at entry AND zero iterations."""
        sub, _ = _build_reporting(kkt_tol=1e-9)
        certified = _solve(sub, [0.5, 1.0, 0.0])
        assert certified["acceptance_eligible"] is True
        assert certified["kkt_converged_at_start"] is True and certified["iterations"] == 0

        worked, _ = _build_reporting(kkt_tol=1e-9, pff_lhs_mode="newton", newton_inner_maxiter=4)
        out = _solve(worked, [0.0, 0.0, 0.0])
        assert out["iterations"] > 0
        assert out["acceptance_eligible"] is False

    def test_identity_tags_reach_solve_and_evaluate_kkt(self):
        sub, _ = _build_reporting(kkt_tol=1e-9)
        untagged = _solve(sub, [0.5, 1.0, 0.0])
        assert untagged["channel"] is None and untagged["material"] is None
        sub.set_identity(channel="fiber_m2", material=2)
        assert sub.identity == {"channel": "fiber_m2", "material": 2}
        out = _solve(sub, [0.5, 1.0, 0.0])
        assert out["channel"] == "fiber_m2" and out["material"] == 2
        probe = sub.evaluate_kkt(
            stress=None, strain=None, phi=_Field(np.zeros(3)), phi_prev=_Field(np.zeros(3))
        )
        assert probe["channel"] == "fiber_m2" and probe["material"] == 2
        assert probe["certificate_policy"] == "scalar"
        assert probe["requested_kkt_tol"] == 1e-9

    def test_evaluate_kkt_reports_the_injected_gate(self):
        sub, _ = _build_reporting(kkt_tol=1e-6)
        _gate(sub, maximum=1e-5, rms=1e-2)
        probe = sub.evaluate_kkt(
            stress=None, strain=None, phi=_Field(np.zeros(3)), phi_prev=_Field(np.zeros(3))
        )
        assert probe["certificate_policy"] == "combined"
        assert probe["certificate_tolerance"] == 1e-5
        assert probe["requested_kkt_tol"] == 1e-6


# ---------------------------------------------------------------------------
class TestMechanicsRefreshLink:
    def test_the_next_solve_links_back_to_the_previous_exit(self):
        sub, _ = _build_reporting(kkt_tol=1e-9)
        first = _solve(sub, [0.5, 1.0, 0.0])
        assert first["solve_serial"] == 1
        assert first["kkt_previous_exit_over_a0"] is None
        assert first["kkt_mechanics_growth"] is None
        assert first["kkt_end_over_a0"] == pytest.approx(0.0)

        # a state away from the minimiser stands in for "the mechanics moved"
        second = _solve(sub, [0.5, 1.0, 0.0])
        assert second["solve_serial"] == 2
        assert second["kkt_previous_exit_over_a0"] == pytest.approx(first["kkt_end_over_a0"])

    def test_growth_is_the_entry_over_the_previous_exit(self):
        sub, _ = _build_reporting(kkt_tol=1e-6, pff_lhs_mode="newton", newton_inner_maxiter=2)
        values = iter([2e-6, 2e-7, 8e-7])
        original = sub._natural_map
        sub._natural_map = lambda *a, **k: {**original(*a, **k), "kkt_over_a0": next(values)}
        first = _solve(sub, [0.0, 0.0, 0.0])
        assert first["kkt_end_over_a0"] == pytest.approx(2e-7)
        second = _solve(sub, [0.0, 0.0, 0.0])
        assert second["kkt_start_over_a0"] == pytest.approx(8e-7)
        assert second["kkt_previous_exit_over_a0"] == pytest.approx(2e-7)
        assert second["kkt_mechanics_growth"] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
class TestLegacyPayloadUnchanged:
    def test_the_chain_keys_are_absent_without_the_knobs(self):
        sub, _ = _build_reporting()
        out = _solve(sub, [0.0, 0.0, 0.0])
        for key in (
            "ended_by",
            "ended_by_decision",
            "decision_tolerances",
            "kkt_decision2_binding",
            "channel",
            "material",
            "solve_serial",
            "relinearisations",
            "bounded_solves",
            "kkt_history",
        ):
            assert key not in out
        assert not any(k.startswith("kkt_") and k != "kkt_residual" for k in out)
        assert not any(k.startswith("line_search") for k in out)

    def test_a_picard_solve_without_a_certificate_reads_as_uncertified(self):
        sub, solver = _build_reporting(kkt_tol=1e-12, overshoot=0.5)
        out = _solve(sub, [0.0, 0.0, 0.0])
        assert len(solver.calls) == 1 and out["stagger_converged"] is False
        assert out["ended_by"] == "uncertified"
        assert out["ended_by_decision"] == 1
        assert out["acceptance_eligible"] is False


# ---------------------------------------------------------------------------
# Combined (max + RMS) entry policy and channel-loop narrowing
# ---------------------------------------------------------------------------
GATE_MAX, GATE_RMS, REQUESTED = 1e-5, 1e-6, 1e-6


def _gated_probe(maximum, rms=1e-9):
    """A natural-map probe carrying an injected acceptance gate."""
    return {
        "kkt_over_a0": maximum,
        "kkt_rms_over_a0": rms,
        "kkt_max_tolerance": GATE_MAX,
        "kkt_rms_tolerance": GATE_RMS,
    }


@pytest.mark.parametrize(
    "maximum,rms,accepted",
    [
        (5e-6, 5e-8, True),
        (2e-5, 5e-8, False),
        (5e-6, 2e-7, False),
        (1e-5, 5e-8, False),
        (5e-6, 1e-7, False),
        (float("nan"), 5e-8, False),
        (5e-6, None, False),
    ],
)
def test_combined_policy_controls_entry_and_report(maximum, rms, accepted):
    sub, solver = _build(A, B, kkt_tol=1e-6)
    original = sub._natural_map

    def probe(*args, **kwargs):
        result = original(*args, **kwargs)
        result.update(
            kkt_over_a0=maximum, kkt_rms_over_a0=rms, kkt_max_tolerance=1e-5, kkt_rms_tolerance=1e-7
        )
        return result

    sub._natural_map = probe
    out = sub.solve(
        stress=None,
        strain=None,
        phi=_Field(np.array([0.5, 1.0, 0.0])),
        phi_prev=_Field(np.zeros(3)),
    )
    assert out["kkt_converged_at_start"] is accepted
    assert out["kkt_converged"] is accepted
    assert out["converged"] is accepted
    assert len(solver.calls) == (0 if accepted else 1)
    if np.isfinite(maximum):
        assert out["kkt_start_over_a0"] == maximum


@pytest.mark.parametrize("maximum", [1.1e-6, 9.9996e-6])
def test_the_channel_loop_does_not_stop_in_the_band_between_request_and_gate(maximum):
    # The entry certificate keeps the injected gate ...
    entry = _kkt_certificate_verdict(_gated_probe(maximum), REQUESTED)
    assert entry["satisfied"] is True
    assert entry["max_tolerance"] == GATE_MAX
    assert _kkt_certificate_satisfied(_gated_probe(maximum), REQUESTED) is True
    # ... while the channel loop narrows its max leg to the request.
    tightened = _kkt_certificate_verdict(
        _gated_probe(maximum), REQUESTED, tighten_max_to_requested=True
    )
    assert tightened["satisfied"] is False
    assert tightened["max_tolerance"] == REQUESTED
    assert tightened["max_tolerance_injected"] == GATE_MAX


def test_a_solve_tighter_than_the_request_still_certifies():
    verdict = _kkt_certificate_verdict(
        _gated_probe(7.16e-7), REQUESTED, tighten_max_to_requested=True
    )
    assert verdict["satisfied"] is True


def test_narrowing_never_loosens():
    p = _gated_probe(5e-7)
    p["kkt_max_tolerance"] = 1e-7
    for flag in (False, True):
        v = _kkt_certificate_verdict(p, REQUESTED, tighten_max_to_requested=flag)
        assert v["max_tolerance"] == 1e-7
        assert v["satisfied"] is False


def test_narrowing_leaves_the_rms_leg_untouched():
    v = _kkt_certificate_verdict(
        _gated_probe(5e-7, rms=2e-6), REQUESTED, tighten_max_to_requested=True
    )
    assert v["rms_tolerance"] == GATE_RMS
    assert v["satisfied"] is False


def test_scalar_policy_names_the_requested_tolerance_and_is_not_narrowed():
    plain = {"kkt_over_a0": 5e-6}
    for flag in (False, True):
        v = _kkt_certificate_verdict(plain, REQUESTED, tighten_max_to_requested=flag)
        assert v["policy"] == "scalar"
        assert v["max_tolerance"] == v["requested"] == REQUESTED
        assert v["satisfied"] is False


def test_nonfinite_and_missing_probes_still_refuse_when_narrowed():
    for bad in (float("nan"), float("inf")):
        verdict = _kkt_certificate_verdict(
            _gated_probe(bad), REQUESTED, tighten_max_to_requested=True
        )
        assert verdict["satisfied"] is False
    assert (
        _kkt_certificate_verdict(None, REQUESTED, tighten_max_to_requested=True)["satisfied"]
        is False
    )
