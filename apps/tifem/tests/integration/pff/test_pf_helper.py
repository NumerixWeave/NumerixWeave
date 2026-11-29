"""``_pf_helper.solve_phase_field``: field triplets, solver branches, seeding and residual return.

``fields=SHEAR`` touches only the shear fields and the default equals SPALL for all four solver
kinds; the default seed lifts an all-zero Phi and ``return_residual`` reports the pre-solve
residual norm.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from tifem.Sim_managers.strategies._pf_helper import (
    SHEAR,
    SPALL,
    FieldTriplet,
    solve_phase_field,
)

# ---------------------------------------------------------------------------
# Lightweight stand-ins. The helper only touches ``.to_numpy``, ``.from_numpy``,
# and ``.fill`` on each "field" — a numpy-backed wrapper is sufficient and lets
# us drive every solver branch without a real Taichi kernel.
# ---------------------------------------------------------------------------


class _NumpyField:
    """Minimal stand-in for a Taichi 1-D scalar field, numpy-backed."""

    def __init__(self, n: int) -> None:
        self._buf = np.zeros(n, dtype=np.float64)

    def to_numpy(self) -> np.ndarray:
        return self._buf.copy()

    def from_numpy(self, arr: np.ndarray) -> None:
        self._buf[:] = np.asarray(arr, dtype=np.float64)

    def fill(self, value: float) -> None:
        self._buf[:] = float(value)


def _make_sim(n: int = 4, *, with_shear: bool = False, with_history: bool = False):
    """Build a stand-in sim object exposing the requested PF field groups."""
    sim = MagicMock(spec=[])  # spec=[] = no auto-attrs; we add them explicitly
    sim.Phi = _NumpyField(n)
    sim.Phi0 = _NumpyField(n)
    sim.dPhi = _NumpyField(n)
    sim.Force_phi = _NumpyField(n)
    if with_history:
        sim.History = _NumpyField(n)
    if with_shear:
        sim.Phi_shear = _NumpyField(n)
        sim.Phi0_shear = _NumpyField(n)
        sim.dPhi_shear = _NumpyField(n)
        sim.Force_phi_shear = _NumpyField(n)
        if with_history:
            sim.History_shear = _NumpyField(n)
    return sim


class _FakePFOp:
    """Minimal PF operator stand-in for the helper's call surface."""

    def __init__(self, n: int = 4, residual_value: float = 1.0) -> None:
        self.n = n
        self.residual_value = residual_value
        self.last_apply_v: np.ndarray | None = None

    def update_operator(self, state=None, policy=None) -> None:
        pass

    def assemble_residual(self, x=None, state=None, out_r=None) -> None:
        # No-op: we set Force_phi (or its alias) externally before calling the
        # helper in tests that care about residual snapshots.
        pass

    def apply_A(self, v, state, out_y) -> None:
        # out = 2 * v  (cheap SPD-like matvec stand-in).
        v_np = v.to_numpy()
        out_y.from_numpy(2.0 * v_np)
        self.last_apply_v = v_np


# ---------------------------------------------------------------------------
# Fake damage solvers, one per branch. Each tracks which fields the helper
# handed it so the SHEAR-isolation test can assert no SPALL accesses leak.
# ---------------------------------------------------------------------------


class _FakeConstrainedSolver:
    """Stands in for FISTA / PDAS / hybrid (all have set_rhs)."""

    def __init__(self, name: str = "fista") -> None:
        self.name = name
        self.captured_phi: _NumpyField | None = None
        self.captured_phi0: _NumpyField | None = None
        self.captured_rhs: _NumpyField | None = None

    def set_operator(self, op) -> None:
        pass

    def set_rhs(self, b) -> None:
        self.captured_rhs = b

    def axpy(self, y, a, x) -> None:
        y.from_numpy(y.to_numpy() + a * x.to_numpy())

    def solve(self, phi, phi0, verbose: int = 0) -> dict:
        self.captured_phi = phi
        self.captured_phi0 = phi0
        # Move Phi a tiny amount so phi_change is observable.
        phi.from_numpy(phi.to_numpy() + 1e-3)
        return {"lipschitz_clamped": False}


class _FakeLinearSolver:
    """Stands in for the linear-history path (no set_rhs)."""

    def __init__(self) -> None:
        self.captured_b: _NumpyField | None = None
        self.captured_x: _NumpyField | None = None

    def set_operator(self, op) -> None:
        pass

    def axpy(self, y, a, x) -> None:
        y.from_numpy(y.to_numpy() + a * x.to_numpy())

    def solve(self, b, x, **kwargs) -> None:
        self.captured_b = b
        self.captured_x = x
        # Mimic a linear solve by writing a small step into x.
        x.from_numpy(np.ones_like(x.to_numpy()) * 1e-3)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPFHelperFields:
    """_pf_helper.solve_phase_field ``fields=`` FieldTriplet parameter."""

    def test_default_fields_equivalent_to_spall(self):
        """solve_phase_field(sim, solver, op) and solve_phase_field(sim, solver, op, fields=SPALL) produce identical Phi snapshots."""
        # Two sims with identical initial state.
        sim_default = _make_sim(n=4)
        sim_explicit = _make_sim(n=4)
        # Seed Phi with the same non-zero pattern in both.
        seed = np.array([0.1, 0.2, 0.3, 0.4])
        sim_default.Phi.from_numpy(seed.copy())
        sim_explicit.Phi.from_numpy(seed.copy())

        solver_default = _FakeConstrainedSolver()
        solver_explicit = _FakeConstrainedSolver()
        op_default = _FakePFOp(n=4)
        op_explicit = _FakePFOp(n=4)

        out_default = solve_phase_field(
            sim_default,
            solver_default,
            op_default,
            return_phi_change=True,
        )
        out_explicit = solve_phase_field(
            sim_explicit,
            solver_explicit,
            op_explicit,
            return_phi_change=True,
            fields=SPALL,
        )

        np.testing.assert_array_equal(sim_default.Phi.to_numpy(), sim_explicit.Phi.to_numpy())
        np.testing.assert_array_equal(sim_default.dPhi.to_numpy(), sim_explicit.dPhi.to_numpy())
        np.testing.assert_array_equal(
            sim_default.Force_phi.to_numpy(), sim_explicit.Force_phi.to_numpy()
        )
        assert out_default == out_explicit

    def test_fields_shear_reads_only_shear_field_attrs(self):
        """solve_phase_field(..., fields=SHEAR) accesses only Phi_shear/Phi0_shear/dPhi_shear/Force_phi_shear/History_shear attrs."""
        sim = _make_sim(n=4, with_shear=True)

        # Wrap the sim in an access-tracker. We rely on the helper reading
        # field attributes through ``getattr(sim, fields.X)`` — the spec for
        # the SHEAR triplet is the only one that should fire.
        accessed: list[str] = []

        class _Tracker:
            def __init__(self, inner) -> None:
                object.__setattr__(self, "_inner", inner)

            def __getattr__(self, name):
                accessed.append(name)
                return getattr(self._inner, name)

        tracked = _Tracker(sim)
        solver = _FakeConstrainedSolver()
        op = _FakePFOp(n=4)

        solve_phase_field(tracked, solver, op, fields=SHEAR, seed=False)

        # No SPALL field name may appear in the access log.
        forbidden = {"Phi", "Phi0", "dPhi", "Force_phi", "History"}
        leaked = [name for name in accessed if name in forbidden]
        assert not leaked, f"SHEAR call leaked SPALL accesses: {leaked}"

        # All shear-attr names from the triplet must appear at least once.
        for shear_name in (
            SHEAR.phi,
            SHEAR.phi0,
            SHEAR.dphi,
            SHEAR.force,
        ):
            assert shear_name in accessed, (
                f"expected SHEAR access for {shear_name!r}; got {accessed!r}"
            )

    @pytest.mark.parametrize(
        "solver_kind",
        ["fista", "pdas", "hybrid", "linear_history"],
    )
    @pytest.mark.parametrize(
        "triplet",
        [SPALL, SHEAR],
        ids=["spall", "shear"],
    )
    def test_all_four_solver_types_work_with_both_triplets(
        self, solver_kind: str, triplet: FieldTriplet
    ):
        """FISTA, PDAS+CG, hybrid, and linear-history solvers all complete a PF solve successfully with fields=SPALL and fields=SHEAR."""
        sim = _make_sim(n=4, with_shear=True, with_history=True)
        # Seed the addressed phi with a tiny non-zero pattern so phi_change
        # is well-defined on the SPALL path too.
        phi_field = getattr(sim, triplet.phi)
        phi_field.from_numpy(np.array([0.05, 0.05, 0.05, 0.05]))

        if solver_kind in ("fista", "pdas", "hybrid"):
            solver = _FakeConstrainedSolver(name=solver_kind)
        else:
            solver = _FakeLinearSolver()

        op = _FakePFOp(n=4)
        phi_change = solve_phase_field(
            sim,
            solver,
            op,
            return_phi_change=True,
            seed=False,
            fields=triplet,
        )

        # Result is a finite float.
        assert isinstance(phi_change, float)
        assert np.isfinite(phi_change)

        # The solver received the addressed triplet's fields, not the other.
        addressed_phi = getattr(sim, triplet.phi)
        if solver_kind in ("fista", "pdas", "hybrid"):
            assert solver.captured_phi is addressed_phi, (
                f"{solver_kind} should have received the {triplet.phi} field"
            )
            assert solver.captured_phi0 is getattr(sim, triplet.phi0)
            assert solver.captured_rhs is getattr(sim, triplet.dphi)
        else:
            # Linear-history path solves for dphi as the unknown; the RHS is
            # the negated force field (which is restored on exit).
            assert solver.captured_x is getattr(sim, triplet.dphi)
            assert solver.captured_b is getattr(sim, triplet.force)


def test_return_residual_reports_change_and_pre_solve_residual_norm():
    sim = _make_sim(n=4)
    sim.Force_phi.from_numpy(np.array([3.0, 4.0, 0.0, 0.0]))
    phi_change, r_norm = solve_phase_field(
        sim, _FakeConstrainedSolver(), _FakePFOp(n=4), return_phi_change=True, return_residual=True
    )
    assert r_norm == pytest.approx(5.0)
    assert phi_change == pytest.approx(1e-3, rel=1e-6)
    assert isinstance(
        solve_phase_field(_make_sim(n=4), _FakeConstrainedSolver(), _FakePFOp()), float
    )


def test_default_seed_lifts_all_zero_phi_before_constrained_solve():
    seeded, unseeded = _make_sim(n=4), _make_sim(n=4)
    solve_phase_field(seeded, _FakeConstrainedSolver(), _FakePFOp(n=4))
    solve_phase_field(unseeded, _FakeConstrainedSolver(), _FakePFOp(n=4), seed=False)
    np.testing.assert_allclose(seeded.Phi.to_numpy() - unseeded.Phi.to_numpy(), 1e-10, rtol=1e-6)


# ---------------------------------------------------------------------------
# phi_solver rtol / maxiter pass-through and the box-solve retry policy (D17)
# ---------------------------------------------------------------------------


class FISTASolver:
    """Scripted box solver named like tisolvers' FISTA (``damage_solve_kwargs`` keys on it).

    Each ``solve`` writes ``outcomes``' next entry into Phi (a garbage iterate on failure) and
    records its keywords and the Phi it started from.
    """

    def __init__(self, converged: list[bool]) -> None:
        self.converged = list(converged)
        self.calls: list[dict] = []
        self.starts: list[np.ndarray] = []
        self.lipschitz_seeds: list[np.ndarray] = []

    def set_operator(self, op) -> None:
        pass

    def set_rhs(self, b) -> None:
        pass

    def axpy(self, y, a, x) -> None:
        y.from_numpy(y.to_numpy() + a * x.to_numpy())

    def estimate_lipschitz(self, d_seed, num_iter=10, safety_factor=1.1, rtol=1e-6) -> float:
        self.lipschitz_seeds.append(d_seed.to_numpy())
        return 2.0 * safety_factor

    def solve(self, phi, phi0, verbose: int = 0, **kwargs) -> dict:
        self.calls.append(kwargs)
        self.starts.append(phi.to_numpy())
        ok = self.converged.pop(0)
        phi.from_numpy(np.full_like(phi.to_numpy(), 0.25 if ok else 1.0))
        return {"converged": ok, "iterations": kwargs.get("max_iter", 100), "residual_norm": 1.0}


class PDASVISolver(FISTASolver):
    """PDAS-VI reports ``status`` instead of ``converged``."""

    def solve(self, phi, phi0, verbose: int = 0, **kwargs) -> dict:
        result = super().solve(phi, phi0, verbose, **kwargs)
        return {"status": "converged" if result.pop("converged") else "max_iters"}


def _phi_cfg(rtol: float = 1e-5, maxiter: int = 500):
    from types import SimpleNamespace

    return SimpleNamespace(phi_solver=SimpleNamespace(rtol=rtol, maxiter=maxiter))


def test_damage_solve_kwargs_spell_rtol_and_maxiter_per_solver():
    from tifem.Sim_managers.factories.solver_factory import damage_solve_kwargs

    cfg = _phi_cfg(1e-5, 300)
    assert damage_solve_kwargs(cfg, FISTASolver([])) == {"rtol": 1e-5, "max_iter": 300}
    assert damage_solve_kwargs(cfg, PDASVISolver([])) == {
        "inner_rtol": 1e-5,
        "inner_maxiter": 300,
    }
    assert damage_solve_kwargs(cfg, _FakeLinearSolver()) == {"rtol": 1e-5, "maxiter": 300}
    assert damage_solve_kwargs(None, FISTASolver([])) == {}
    assert damage_solve_kwargs(cfg, None) == {}


def test_solve_phase_field_passes_the_solve_keywords():
    sim = _make_sim(n=4)
    solver = FISTASolver([True])
    solve_phase_field(sim, solver, _FakePFOp(n=4), seed=False, solve_kwargs={"max_iter": 300})
    assert solver.calls == [{"max_iter": 300}]


def test_failed_box_solve_retries_once_from_the_start_iterate(caplog):
    sim = _make_sim(n=4)
    sim.Phi.from_numpy(np.full(4, 0.1))
    solver = FISTASolver([False, True])
    with caplog.at_level("WARNING"):
        solve_phase_field(
            sim, solver, _FakePFOp(n=4), seed=False, solve_kwargs={"rtol": 1e-5, "max_iter": 300}
        )
    assert len(solver.calls) == 2
    # The retry restarts from the iterate the first attempt began from, not its garbage.
    np.testing.assert_allclose(solver.starts[1], 0.1)
    np.testing.assert_allclose(solver.lipschitz_seeds[0], 0.1)
    assert solver.calls[1]["max_iter"] == 600
    assert solver.calls[1]["rtol"] == 1e-5
    assert solver.calls[1]["lipschitz"] == pytest.approx(2.2)  # fresh estimate
    np.testing.assert_allclose(sim.Phi.to_numpy(), 0.25)
    assert "retrying from the start iterate" in caplog.text


def test_box_solve_that_fails_its_retry_raises():
    from tifem.Sim_managers.strategies._pf_helper import PhaseFieldSolveError

    solver = FISTASolver([False, False])
    with pytest.raises(PhaseFieldSolveError, match="did not converge on its retry"):
        solve_phase_field(_make_sim(n=4), solver, _FakePFOp(n=4), seed=False)
    assert len(solver.calls) == 2


def test_pdas_vi_status_counts_as_convergence():
    from tifem.Sim_managers.strategies._pf_helper import PhaseFieldSolveError

    ok = PDASVISolver([True])
    solve_phase_field(_make_sim(n=4), ok, _FakePFOp(n=4), seed=False)
    assert len(ok.calls) == 1
    bad = PDASVISolver([False, False])
    with pytest.raises(PhaseFieldSolveError):
        solve_phase_field(
            _make_sim(n=4), bad, _FakePFOp(n=4), seed=False, solve_kwargs={"inner_maxiter": 50}
        )
    assert bad.calls[1] == {"inner_maxiter": 100}
