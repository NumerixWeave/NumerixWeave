"""``_pf_helper.solve_phase_field`` builds the right linear system for each solver kind.

A constrained damage solver (``set_rhs``) receives the constrained-Newton load
``b = A Phi - R(Phi)`` assembled at the clean state Phi (issue #322); a plain
linear solver (no ``set_rhs``) takes the Newton increment ``K_phi dPhi = -R``
(issue #321). Fake operators fix A and R exactly so the formula is checked
directly.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifem.Sim_managers.strategies._pf_helper import solve_phase_field
from tisolvers.linear import CGPCGSolver, LayoutSpec

A_MATRIX = np.array([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]])
N = A_MATRIX.shape[0]
B_TRUE = np.array([1.0, 2.0, 3.0])


def _affine_residual(phi):
    """``R(Phi) = A Phi - b``, the variational residual of ``0.5 d^T A d - b^T d``."""
    return A_MATRIX @ phi - B_TRUE


def _make_sim(phi_values):
    def _field(values):
        f = ti.field(dtype=ti.f64, shape=N)
        f.from_numpy(np.asarray(values, dtype=np.float64))
        return f

    zeros = np.zeros(N)
    return SimpleNamespace(
        Phi=_field(phi_values), Phi0=_field(zeros), dPhi=_field(zeros), Force_phi=_field(zeros)
    )


class FakePFOperator:
    """``apply_A`` is ``A @ v``; ``assemble_residual`` writes ``R(Phi)`` and records the Phi it saw."""

    def __init__(self, sim, residual_fn):
        self._sim = sim
        self._residual_fn = residual_fn
        self.assembled_at_phi = None

    def update_operator(self, state=None):
        pass

    def assemble_residual(self, x=None, state=None, out_r=None):
        phi = self._sim.Phi.to_numpy()
        self.assembled_at_phi = phi.copy()
        self._sim.Force_phi.from_numpy(self._residual_fn(phi))

    def apply_A(self, v, state, out_y):
        out_y.from_numpy(A_MATRIX @ v.to_numpy())


class SpyDamageSolver:
    """Constrained-damage solver surface; records the RHS handed to ``set_rhs``."""

    def __init__(self):
        self.captured_rhs = None

    def set_operator(self, apply_A):
        pass

    def axpy(self, y, a, x):
        y.from_numpy(y.to_numpy() + a * x.to_numpy())

    def set_rhs(self, rhs):
        self.captured_rhs = rhs.to_numpy().copy()

    def solve(self, d, d_old, **kwargs):
        return {"converged": True, "iterations": 0, "lipschitz_clamped": False}


class HistorySolverStub:
    """Linear-solver surface without ``set_rhs``; records ``solve(b, x)`` inputs."""

    def __init__(self):
        self.set_operator_called = False
        self.solve_rhs = None
        self.solve_dphi_at_entry = None

    def set_operator(self, apply_A):
        self.set_operator_called = True

    def axpy(self, y, a, x):
        y.from_numpy(y.to_numpy() + a * x.to_numpy())

    def solve(self, b, x, **kwargs):
        self.solve_rhs = b.to_numpy().copy()
        self.solve_dphi_at_entry = x.to_numpy().copy()


def test_constrained_rhs_is_the_load_at_cold_and_warm_phi():
    """Affine R: the RHS equals b at Phi = 0 and at Phi != 0 (``-R(Phi)`` would differ)."""
    sim_cold = _make_sim(np.zeros(N))
    spy_cold = SpyDamageSolver()
    solve_phase_field(sim_cold, spy_cold, FakePFOperator(sim_cold, _affine_residual), seed=False)
    np.testing.assert_allclose(spy_cold.captured_rhs, B_TRUE, rtol=1e-12, atol=1e-12)

    phi_warm = np.array([0.3, -0.7, 0.5])
    sim_warm = _make_sim(phi_warm)
    op_warm = FakePFOperator(sim_warm, _affine_residual)
    spy_warm = SpyDamageSolver()
    solve_phase_field(sim_warm, spy_warm, op_warm, seed=False)
    np.testing.assert_allclose(spy_warm.captured_rhs, B_TRUE, rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(-_affine_residual(phi_warm) - B_TRUE)) > 1e-1

    np.testing.assert_allclose(op_warm.assembled_at_phi, phi_warm, rtol=1e-12)
    np.testing.assert_allclose(
        sim_warm.Force_phi.to_numpy(), _affine_residual(phi_warm), rtol=1e-12, atol=1e-12
    )


def test_constrained_rhs_nonaffine_is_constrained_newton_load():
    """Non-affine R: RHS = A Phi - R(Phi), so the solver's initial gradient A Phi - RHS is R(Phi)."""

    def nonaffine_residual(phi):
        return A_MATRIX @ phi - B_TRUE + 0.5 * phi**3

    phi = np.array([0.4, -0.2, 0.6])
    sim = _make_sim(phi)
    spy = SpyDamageSolver()
    solve_phase_field(sim, spy, FakePFOperator(sim, nonaffine_residual), seed=False)

    r_phi = nonaffine_residual(phi)
    np.testing.assert_allclose(spy.captured_rhs, A_MATRIX @ phi - r_phi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sim.Force_phi.to_numpy(), r_phi, rtol=1e-12, atol=1e-12)


def test_history_solver_takes_newton_increment_from_zeroed_dphi():
    phi = np.array([0.3, -0.7, 0.5])
    sim = _make_sim(phi)
    sim.dPhi.from_numpy(np.full(N, 9.0))  # stale increment must be cleared
    stub = HistorySolverStub()

    solve_phase_field(sim, stub, FakePFOperator(sim, _affine_residual), seed=False)

    assert stub.set_operator_called
    np.testing.assert_allclose(stub.solve_rhs, -_affine_residual(phi), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(stub.solve_dphi_at_entry, np.zeros(N), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        sim.Force_phi.to_numpy(), _affine_residual(phi), rtol=1e-12, atol=1e-12
    )


N_CG = 16


@ti.data_oriented
class _CGFakeSim:
    def __init__(self) -> None:
        self.Nnodes = N_CG
        self.Phi = ti.field(ti.f64, shape=N_CG)
        self.Phi0 = ti.field(ti.f64, shape=N_CG)
        self.dPhi = ti.field(ti.f64, shape=N_CG)
        self.Force_phi = ti.field(ti.f64, shape=N_CG)
        for f in (self.Phi, self.Phi0, self.dPhi, self.Force_phi):
            f.fill(0.0)


@ti.data_oriented
class _TridiagPFOp:
    """``K_phi = tridiag(-1, 3, -1)`` (SPD) with ``R = K_phi Phi - b``."""

    def __init__(self, sim: _CGFakeSim, b_np: np.ndarray) -> None:
        self.sim = sim
        self.b = ti.field(ti.f64, shape=N_CG)
        self.b.from_numpy(np.ascontiguousarray(b_np, dtype=np.float64))

    @ti.kernel
    def _matvec(self, v: ti.template(), out: ti.template()):
        for i in range(N_CG):
            acc = 3.0 * v[i]
            if i > 0:
                acc -= v[i - 1]
            if i < N_CG - 1:
                acc -= v[i + 1]
            out[i] = acc

    @ti.kernel
    def _residual(self, phi: ti.template(), b: ti.template(), out: ti.template()):
        for i in range(N_CG):
            acc = 3.0 * phi[i]
            if i > 0:
                acc -= phi[i - 1]
            if i < N_CG - 1:
                acc -= phi[i + 1]
            out[i] = acc - b[i]

    def apply_A(self, v, state, out_y):
        self._matvec(v, out_y)

    def assemble_residual(self, x, state, out_r):
        self._residual(self.sim.Phi, self.b, self.sim.Force_phi)
        if out_r is not None and out_r is not self.sim.Force_phi:
            out_r.copy_from(self.sim.Force_phi)

    def update_operator(self, state, policy=None):
        pass


def test_history_cg_solver_solves_K_phi_eq_b_at_cold_start(skip_if_no_taichi) -> None:
    """A ``CGPCGSolver`` (no ``set_rhs``) runs without AttributeError and yields ``K_phi Phi = b``."""
    solver = CGPCGSolver(LayoutSpec(ndim=1, dims=(N_CG,), kind="scalar"), dtype=ti.f64)
    solver.finalize()  # close its FieldsBuilder before the fakes allocate fields
    assert not hasattr(solver, "set_rhs")

    sim = _CGFakeSim()
    b = 0.5 * np.sin(np.linspace(0.0, np.pi, N_CG))
    phi_change, residual_norm = solve_phase_field(
        sim, solver, _TridiagPFOp(sim, b), return_phi_change=True, seed=False, return_residual=True
    )

    assert phi_change > 0.0
    assert residual_norm == pytest.approx(float(np.linalg.norm(b)), rel=1e-6)  # ||R(0)|| = ||b||
    K = 3.0 * np.eye(N_CG) - np.eye(N_CG, k=1) - np.eye(N_CG, k=-1)
    np.testing.assert_allclose(K @ sim.Phi.to_numpy(), b, rtol=1e-6, atol=1e-9)
    # Force_phi is restored to R(0) = -b after the temporary in-place negation.
    np.testing.assert_allclose(sim.Force_phi.to_numpy(), -b, rtol=1e-6, atol=1e-9)
