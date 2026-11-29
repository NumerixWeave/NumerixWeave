"""``PFFSubSolver`` staggered loop against a fake FISTA solver.

``solve`` runs one stagger pass per call (the strategy owns ``max_stagger``);
a no-op inner solve converges in that pass with phi untouched.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from tifft.Sim_managers.config.schema import DamageSolverConfig, PhiSolverConfig
from tifft.Sim_managers.factories.solver_factory import SolverBundle
from tifft.Sim_managers.strategies.sub_solvers import PFFSubSolver


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------
class _FakeField:
    """Minimal taichi-field stand-in backed by a numpy array."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float64).copy()

    def to_numpy(self) -> np.ndarray:
        return self._arr.copy()

    def from_numpy(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float64).copy()

    @property
    def raw(self) -> np.ndarray:
        return self._arr

    def assign(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float64).copy()


@dataclass
class _FakeFISTACall:
    apply_A: Callable[[Any, Any], None] | None
    rhs: Any
    d_initial: np.ndarray
    d_old: np.ndarray
    kwargs: dict[str, Any]


@dataclass
class _FakeFISTASolver:
    """No-op FISTA stand-in that records its calls."""

    calls: list[_FakeFISTACall] = field(default_factory=list)
    _operator: Callable[[Any, Any], None] | None = None
    _rhs: Any = None

    def set_operator(self, apply_A: Callable[[Any, Any], None]) -> None:
        self._operator = apply_A

    def set_rhs(self, rhs: Any) -> None:
        self._rhs = rhs

    def solve(self, d: _FakeField, d_old: _FakeField, **kwargs: Any) -> dict[str, Any]:
        d_initial = d.to_numpy()
        d_old_snapshot = d_old.to_numpy()
        self.calls.append(
            _FakeFISTACall(
                apply_A=self._operator,
                rhs=self._rhs,
                d_initial=d_initial,
                d_old=d_old_snapshot,
                kwargs=dict(kwargs),
            )
        )
        return {
            "converged": True,
            "iterations": 1,
            "residual_norm": 0.0,
            "wall_time": 0.0,
        }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _make_cfg(**overrides: Any) -> DamageSolverConfig:
    base = {
        "stagger_tol": 1e-6,
        "max_stagger": 5,
        "phi_solver": PhiSolverConfig(type="fista", rtol=2e-7, maxiter=123),
    }
    base.update(overrides)
    return DamageSolverConfig(**base)


def _make_bundle(solver: _FakeFISTASolver, cfg: DamageSolverConfig) -> SolverBundle:
    return SolverBundle(
        solver=solver,
        solver_kind=cfg.phi_solver.type,
        preconditioner_choice=cfg.phi_solver.preconditioner,
        solve_kwargs={"rtol": cfg.phi_solver.rtol, "maxiter": cfg.phi_solver.maxiter},
    )


def _build_subsolver(
    cfg: DamageSolverConfig,
    solver: _FakeFISTASolver,
) -> PFFSubSolver:
    bundle = _make_bundle(solver, cfg)
    sub = PFFSubSolver(bundle, cfg)
    sub.set_operator_builder(lambda s, e, p: lambda y, x: None)
    sub.set_rhs_builder(lambda s, e, p: object())
    return sub


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestPFFSubSolverStaggeredLoop:
    """PFFSubSolver staggered loop."""

    def test_noop_inner_solve_converges_in_one_stagger_and_leaves_phi_unchanged(self) -> None:
        """A no-op inner solve converges in one stagger and leaves phi bit-identical."""
        cfg = _make_cfg(stagger_tol=1e-6, max_stagger=10)
        solver = _FakeFISTASolver()
        sub = _build_subsolver(cfg, solver)

        rng = np.random.default_rng(0)
        phi_initial = rng.uniform(0.0, 0.5, size=(4, 4, 4))
        phi = _FakeField(phi_initial)
        phi_prev = _FakeField(np.zeros_like(phi_initial))
        stress = object()
        strain = object()

        diagnostics = sub.solve(stress=stress, strain=strain, phi=phi, phi_prev=phi_prev)

        assert diagnostics["solver_converged"] is True
        assert diagnostics["stagger_converged"] is True
        assert diagnostics["converged"] is True
        assert diagnostics["stagger_iterations"] == 1
        assert diagnostics["final_delta"] < cfg.stagger_tol
        np.testing.assert_array_equal(phi.to_numpy(), phi_initial)
        assert sub.diagnostics is diagnostics


class TestPFFSubSolverContract:
    """Contract checks complementing the staggered-loop tests."""

    def test_solve_requires_builders(self) -> None:
        cfg = _make_cfg()
        solver = _FakeFISTASolver()
        sub = PFFSubSolver(_make_bundle(solver, cfg), cfg)
        # No builders registered.
        with pytest.raises(RuntimeError, match="set_operator_builder"):
            sub.solve(
                stress=None,
                strain=None,
                phi=_FakeField(np.zeros((2, 2, 2))),
                phi_prev=_FakeField(np.zeros((2, 2, 2))),
            )

    def test_bundle_kind_must_match_cfg(self) -> None:
        cfg = _make_cfg(phi_solver=PhiSolverConfig(type="fista"))
        bundle = SolverBundle(
            solver=_FakeFISTASolver(),
            solver_kind="cg",  # mismatched on purpose
            preconditioner_choice="diagonal",
            solve_kwargs={},
        )
        with pytest.raises(ValueError, match="does not match"):
            PFFSubSolver(bundle, cfg)
