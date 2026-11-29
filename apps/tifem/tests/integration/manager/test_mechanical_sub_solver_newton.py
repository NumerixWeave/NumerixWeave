"""``MechanicalSubSolver`` Newton paths: the Taichi fallback loop, K_eff and the NewtonKrylov contract.

With ``nonlinear=None`` the fallback converges quasi-static and Newmark single-mass problems,
restores the force sign on max-iter exit and never re-syncs the lumped mass per step; implicit
dynamics solves with K_eff = K + M/(beta dt^2); a real NewtonKrylov is driven through
``set_residual`` / ``set_jacobian_vector_product`` / ``set_tangent_assembler``.
"""

from __future__ import annotations

import gc
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import taichi as ti

from tifem.Sim_managers.config.schema import (
    BCConfig,
    ElasticParams,
    MaterialConfig,
    MechanicalSolverConfig,
    MechanicsConfig,
    MeshConfig,
    NewmarkConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.strategies.sub_solvers import SubSolveResult
from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------


def _make_qs_config() -> SimConfig:
    """Minimal quasi-static config with a tight absolute tolerance so a
    converged residual triggers the break clause reliably."""
    return SimConfig(
        name="quasi_static_newton",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=True, analysis_type="quasi_static"),
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.01),
            mechanical=MechanicalSolverConfig(
                type="newton_krylov", rtol=1e-10, atol=1e-10, maxiter=50
            ),
        ),
    )


def _make_taichi_sim(nnodes: int) -> SimpleNamespace:
    """Build a Sim-like namespace backed by real Taichi vector fields.

    Only Displacement and Force are needed for the QS fallback path.  The
    other attributes are present as zero-filled placeholders so swap_state
    / GTN checks do not blow up on hasattr() lookups (they are not reached
    in these tests, but keeping the shape parallel to _make_mock_sim in
    tests/test_unified_sub_solvers.py avoids accidental divergence).
    """
    Displacement = ti.Vector.field(3, dtype=ti.f64, shape=(nnodes,))
    Force = ti.Vector.field(3, dtype=ti.f64, shape=(nnodes,))
    return SimpleNamespace(Displacement=Displacement, Force=Force)


def _make_diagonal_linear_solver(K_diag: np.ndarray) -> SimpleNamespace:
    """Build a mock linear solver that actually solves a diagonal system.

    The solver honours the canonical contract: ``set_operator(fn)`` /
    ``solve(b, x, rtol, atol, maxiter)``.  The operator is not consulted
    (the diagonal K is baked in via ``K_diag``) — the solver simply
    writes ``x[i] = b[i] / K_diag[i]`` so Newton converges in one step
    on a linear problem.

    Records every ``solve`` call in ``_state['calls']`` so tests can
    introspect the call signature.
    """
    state: dict[str, Any] = {"operator": None, "calls": []}

    def set_operator(fn):
        state["operator"] = fn

    def solve(*args, **kwargs):
        state["calls"].append({"args": args, "kwargs": kwargs})
        # Canonical contract: solve(b, x, rtol, atol, maxiter)
        b_field = args[0]
        x_field = args[1]
        b_np = b_field.to_numpy()
        # Solve diagonal K * x = b → x[i] = b[i] / K_diag[i]
        shape = b_np.shape
        # K_diag is per-scalar-dof (length = nnodes*3); reshape to (nnodes,3)
        inv_K = (1.0 / K_diag).reshape(shape)
        x_field.from_numpy(b_np * inv_K)
        return {"converged": True, "iterations": 1, "residual_norm": 0.0}

    def norm2(x):
        """Mirror LinearSolverBase.norm2 (Euclidean norm, Python float)."""
        arr = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
        return float(np.linalg.norm(arr))

    return SimpleNamespace(
        set_operator=set_operator,
        solve=solve,
        norm2=norm2,
        _state=state,
    )


def _make_linear_op(K_diag: np.ndarray, b_ext_flat: np.ndarray) -> SimpleNamespace:
    """Build a synthetic FE operator for a linear diagonal problem.

    Models the system  K u = b_ext  where K = diag(K_diag).
    ``assemble_residual`` writes  r = K*u - b_ext  into ``sim.Force``.
    ``apply_A`` writes  K*v  into the output field.

    Includes ``apply_bcs`` / ``update_operator`` stubs so the sub-solver
    does not short-circuit on hasattr() checks.
    """

    def assemble_residual(u_field, sim=None, out_field=None):
        u_np = u_field.to_numpy()
        r = (K_diag.reshape(u_np.shape) * u_np) - b_ext_flat.reshape(u_np.shape)
        out_field.from_numpy(r)

    def apply_A(v_field, sim=None, out_field=None):
        v_np = v_field.to_numpy()
        y = K_diag.reshape(v_np.shape) * v_np
        out_field.from_numpy(y)

    return SimpleNamespace(
        assemble_residual=assemble_residual,
        apply_A=apply_A,
        apply_bcs=lambda t, dt: None,
        update_operator=lambda state=None, policy=None: None,
    )


def _make_solver_set(linear) -> SimpleNamespace:
    """Minimal SolverSet with nonlinear=None so the fallback path is taken."""
    return SimpleNamespace(
        linear=linear,
        nonlinear=None,
        damage=None,
        thermal=None,
        preconditioner=None,
        layouts={},
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestQuasiStaticNewtonFallback:
    """Quasi-static Newton fallback on Taichi fields."""

    def test_synthetic_1dof_newton_fallback_converges(self):
        """Fallback Newton loop (nonlinear=None) converges on a 1-DOF synthetic problem where residual r = K*u - b and apply_A returns K (identity matrix)."""
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        # One node, 3 DOFs → effectively 1 scalar DOF per axis.  Use
        # K = 4, b = (8, 0, 0) so the exact solution is u = (2, 0, 0).
        nnodes = 1
        K_diag = np.full(nnodes * 3, 4.0, dtype=np.float64)
        b_ext = np.zeros((nnodes, 3), dtype=np.float64)
        b_ext[0, 0] = 8.0

        sim = _make_taichi_sim(nnodes)
        op = _make_linear_op(K_diag, b_ext.ravel())
        linear = _make_diagonal_linear_solver(K_diag)
        solvers = _make_solver_set(linear)
        config = _make_qs_config()

        sub = MechanicalSubSolver(op, solvers, config, sim)
        result = sub.step(0.0, 0.01)

        assert result.converged is True
        u = sim.Displacement.to_numpy()
        np.testing.assert_allclose(u[0], [2.0, 0.0, 0.0], atol=1e-10, rtol=1e-12)

    def test_synthetic_2dof_newton_fallback_uses_taichi_fields(self):
        """The fallback Newton loop converges on a 2-DOF diagonal problem through the sim's Taichi fields."""
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        # Two nodes → 6 scalar DOFs.  Diagonal K with distinct entries
        # exercises per-component arithmetic (not just a scalar K).
        nnodes = 2
        K_diag = np.array([3.0, 5.0, 2.0, 7.0, 4.0, 6.0], dtype=np.float64)
        b_ext = np.array([[6.0, 10.0, 4.0], [14.0, 8.0, 12.0]], dtype=np.float64)
        expected_u = (b_ext.ravel() / K_diag).reshape(nnodes, 3)

        sim = _make_taichi_sim(nnodes)
        op = _make_linear_op(K_diag, b_ext.ravel())
        linear = _make_diagonal_linear_solver(K_diag)
        solvers = _make_solver_set(linear)
        config = _make_qs_config()

        sub = MechanicalSubSolver(op, solvers, config, sim)
        result = sub.step(0.0, 0.01)

        assert result.converged is True
        u = sim.Displacement.to_numpy()
        np.testing.assert_allclose(u, expected_u, atol=1e-10, rtol=1e-12)

    def test_fallback_newton_uses_canonical_linear_contract(self):
        """The fallback Newton loop wires the linear solver using the canonical contract: linear.set_operator(fn) + linear.solve(b, x, ...)."""
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        nnodes = 1
        K_diag = np.full(nnodes * 3, 4.0, dtype=np.float64)
        b_ext = np.zeros((nnodes, 3), dtype=np.float64)
        b_ext[0, 0] = 8.0

        sim = _make_taichi_sim(nnodes)
        op = _make_linear_op(K_diag, b_ext.ravel())
        linear = _make_diagonal_linear_solver(K_diag)
        solvers = _make_solver_set(linear)
        config = _make_qs_config()

        sub = MechanicalSubSolver(op, solvers, config, sim)
        _ = sub.step(0.0, 0.01)

        calls = linear._state["calls"]
        assert len(calls) >= 1, "linear.solve was never called"

        first = calls[0]
        # Canonical contract: 5 positional args, no legacy kwargs.
        assert len(first["args"]) == 5, (
            f"Expected 5 positional args (b, x, rtol, atol, maxiter); "
            f"got {len(first['args'])}: types="
            f"{[type(a).__name__ for a in first['args']]}"
        )
        assert first["kwargs"] == {}, (
            f"linear.solve must be called positionally; got kwargs={first['kwargs']}"
        )

        # Validate argument types/values roughly:
        # args[0] = RHS (Taichi field, the negated sim.Force), args[1] =
        # du work field, args[2..4] = scalar tolerances / maxiter.
        assert hasattr(first["args"][0], "to_numpy"), "arg 0 must be a Taichi field"
        assert hasattr(first["args"][1], "to_numpy"), "arg 1 must be a Taichi field"
        assert isinstance(first["args"][2], float)
        assert isinstance(first["args"][3], float)
        assert isinstance(first["args"][4], int)

        # set_operator must have been wired with a (out, v) -> None callable.
        assert callable(linear._state["operator"]), "set_operator was never called"

    def test_max_iter_exit_reports_nonzero_field_change_and_restores_force_sign(self):
        """When Newton hits ``max_newton`` without converging, the fallback loop returns ``converged=False`` with a real (non-zero) ``field_change``, ``residual_norm > atol``, and ``sim.Force`` left holding ``r`` (not ``-r``) on return — i.e. the sign is flipped back on the max-iter exit path so callers see a consistent exit-state convention."""
        nnodes = 2
        # Non-singular diagonal tangent.  The fallback Krylov mock solves
        # exactly, but capping max_newton at 1 forces the loop to exit
        # before re-evaluating the residual.
        K_diag = np.array([4.0, 4.0, 4.0, 4.0, 4.0, 4.0], dtype=np.float64)
        b_ext = np.array([[8.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float64)

        sim = _make_taichi_sim(nnodes)
        op = _make_linear_op(K_diag, b_ext.ravel())
        linear = _make_diagonal_linear_solver(K_diag)
        solvers = _make_solver_set(linear)

        # max_newton = 1 means: one residual evaluation, one solve, one
        # AXPY, then exit WITHOUT re-checking convergence.  The loop ends
        # with converged=False even though the linear solve was exact.
        config = _make_qs_config()
        config.solver.mechanical.maxiter = 1
        config.solver.mechanical.atol = 1e-30  # unreachable for this problem

        sub = MechanicalSubSolver(op, solvers, config, sim)
        result = sub.step(0.0, 0.01)

        # Max-iter exit path: converged is False, one iteration consumed.
        assert result.converged is False, f"Expected converged=False on max-iter exit, got {result}"
        assert result.iterations == 1, (
            f"Expected iterations=1 on max-iter exit, got {result.iterations}"
        )

        # field_change must reflect the non-zero Newton step just applied.
        # For this problem: du = K^{-1} * b = [2, 0, 0, 1, 0, 0], so
        # ||du|| = sqrt(4 + 1) = sqrt(5) ≈ 2.2360679...
        assert result.field_change > 0.0, (
            f"field_change must be > 0 on max-iter exit with a real solve; "
            f"got {result.field_change}"
        )
        np.testing.assert_allclose(result.field_change, np.sqrt(5.0), rtol=1e-10)

        # residual_norm comes from the pre-solve residual at iter 1:
        # r = K*0 - b_ext = -b_ext → ||r|| = ||b_ext|| = sqrt(8^2 + 4^2) = sqrt(80).
        expected_residual_norm = np.sqrt(8.0**2 + 4.0**2)
        np.testing.assert_allclose(result.residual_norm, expected_residual_norm, rtol=1e-10)
        assert result.residual_norm > config.solver.mechanical.atol

        # sim.Force exit-state contract: on BOTH exit paths sim.Force ends
        # up holding the residual r = f_int - f_ext from the final
        # evaluation inside the loop (pre-update).  For this test that is
        # the iter-1 residual at u = 0:  r_1 = K*0 - b_ext = -b_ext.
        # Without the post-loop sign flip the max-iter path would return
        # -r_1 = +b_ext instead.  Guard against that regression.
        force_np = sim.Force.to_numpy()
        np.testing.assert_allclose(force_np, -b_ext, atol=1e-10)


def _make_implicit_config(beta: float = 0.25, gamma: float = 0.5) -> SimConfig:
    """Minimal implicit-dynamic config with tight tolerances."""
    return SimConfig(
        name="implicit_dynamic_newton",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=True, analysis_type="implicit_dynamic"),
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.1),
            mechanical=MechanicalSolverConfig(
                type="newton_krylov", rtol=1e-12, atol=1e-12, maxiter=50
            ),
            newmark=NewmarkConfig(beta=beta, gamma=gamma),
        ),
    )


def _make_taichi_sim_impl(nnodes: int) -> SimpleNamespace:
    """Sim-like namespace backed by real Taichi vector fields.

    Includes Displacement, Velocity, Acceleration, Force — all the fields
    touched by the implicit-dynamic Newmark path.
    """
    return SimpleNamespace(
        Displacement=ti.Vector.field(3, dtype=ti.f64, shape=(nnodes,)),
        Velocity=ti.Vector.field(3, dtype=ti.f64, shape=(nnodes,)),
        Acceleration=ti.Vector.field(3, dtype=ti.f64, shape=(nnodes,)),
        Force=ti.Vector.field(3, dtype=ti.f64, shape=(nnodes,)),
    )


def _make_linear_op_impl(K_diag: np.ndarray, f_ext_flat: np.ndarray) -> SimpleNamespace:
    """Synthetic FE operator for a linear diagonal problem.

    * ``assemble_residual`` writes ``r_static = f_int - f_ext = K*u - f_ext``
      into ``out_field``.
    * ``apply_A`` writes ``K * v`` into the output field.
    """

    def assemble_residual(u_field, sim=None, out_field=None):
        u_np = u_field.to_numpy()
        r = (K_diag.reshape(u_np.shape) * u_np) - f_ext_flat.reshape(u_np.shape)
        out_field.from_numpy(r)

    def apply_A(v_field, sim=None, out_field=None):
        v_np = v_field.to_numpy()
        y = K_diag.reshape(v_np.shape) * v_np
        out_field.from_numpy(y)

    return SimpleNamespace(
        assemble_residual=assemble_residual,
        apply_A=apply_A,
        apply_bcs=lambda t, dt: None,
        update_operator=lambda state=None, policy=None: None,
        compute_lumped_mass=lambda: None,  # populated from outside
    )


def _make_newmark_linear_solver(
    K_diag: np.ndarray, mass_diag: np.ndarray, inv_beta_dt2: float
) -> SimpleNamespace:
    """Mock linear solver that analytically inverts the K_eff system.

    K_eff_diag[i] = K_diag[i] + (1/(β·dt²)) * mass_diag[i]

    Honours the canonical contract ``set_operator(fn)`` /
    ``solve(b, x, rtol, atol, maxiter)`` — the operator isn't consulted;
    the closed-form diagonal inverse is baked into the mock.
    """
    K_eff = K_diag + inv_beta_dt2 * mass_diag
    state: dict[str, Any] = {"operator": None, "calls": []}

    def set_operator(fn):
        state["operator"] = fn

    def solve(*args, **kwargs):
        state["calls"].append({"args": args, "kwargs": kwargs})
        b_field = args[0]
        x_field = args[1]
        b_np = b_field.to_numpy()
        inv = (1.0 / K_eff).reshape(b_np.shape)
        x_field.from_numpy(b_np * inv)
        return {"converged": True, "iterations": 1, "residual_norm": 0.0}

    def norm2(x):
        arr = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
        return float(np.linalg.norm(arr))

    return SimpleNamespace(
        set_operator=set_operator,
        solve=solve,
        norm2=norm2,
        _state=state,
    )


def _make_solver_set_impl(linear) -> SimpleNamespace:
    """Minimal SolverSet with nonlinear=None so the fallback is taken."""
    return SimpleNamespace(
        linear=linear,
        nonlinear=None,
        damage=None,
        thermal=None,
        preconditioner=None,
        layouts={},
    )


class TestImplicitDynamicNewtonFallback:
    """Implicit-dynamic Newton fallback on Taichi fields."""

    def test_single_mass_newmark_analytical_step(self):
        """1-DOF undamped mass-spring matches the analytic Newmark step."""
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        nnodes = 1
        m = 1.0
        k_val = 4.0 * np.pi**2
        dt = 0.1
        beta, gamma = 0.25, 0.5

        # Stiffness: only the x-component acts as the spring; y/z
        # components are stiff in inertia alone (K_yz = 0 so K_eff_yz is
        # just the mass term).  Since v₀, a₀ are zero on y/z everything
        # there stays zero — the test reduces to a true 1-DOF problem.
        K_diag = np.array([k_val, 0.0, 0.0], dtype=np.float64)
        mass_diag = np.full(3, m, dtype=np.float64)
        f_ext = np.zeros((nnodes, 3), dtype=np.float64)
        inv_beta_dt2 = 1.0 / (beta * dt * dt)

        sim = _make_taichi_sim_impl(nnodes)
        sim.Displacement.from_numpy(np.array([[1.0, 0.0, 0.0]], dtype=np.float64))
        sim.Velocity.from_numpy(np.zeros((nnodes, 3), dtype=np.float64))
        # a_0 = -K u / m componentwise.  Only x is non-zero.
        a0 = np.array([[-k_val / m, 0.0, 0.0]], dtype=np.float64)
        sim.Acceleration.from_numpy(a0)

        op = _make_linear_op_impl(K_diag, f_ext.ravel())
        # Wire compute_lumped_mass so _initialize_implicit does something.
        op.compute_lumped_mass = lambda: mass_diag.copy()
        linear = _make_newmark_linear_solver(K_diag, mass_diag, inv_beta_dt2)
        solvers = _make_solver_set_impl(linear)
        config = _make_implicit_config(beta=beta, gamma=gamma)

        sub = MechanicalSubSolver(op, solvers, config, sim)
        sub.initialize()  # populates _lumped_mass_ti from compute_lumped_mass

        result = sub.step(0.0, dt)

        # Reference Newmark step (closed form for linear, undamped, 1-DOF).
        u0, v0 = 1.0, 0.0
        a0_x = -k_val / m
        u_pred_x = u0 + dt * v0 + 0.5 * (1.0 - 2.0 * beta) * dt**2 * a0_x
        v_pred_x = v0 + (1.0 - gamma) * dt * a0_x
        K_eff_x = k_val + m * inv_beta_dt2
        # r_eff(u_pred) = K * u_pred - f_ext = k * u_pred_x.
        # du = -r_eff / K_eff,  u_new = u_pred + du.
        r_eff_x = k_val * u_pred_x
        du_x = -r_eff_x / K_eff_x
        u_new_x = u_pred_x + du_x
        a_new_x = inv_beta_dt2 * (u_new_x - u_pred_x)
        v_new_x = v_pred_x + gamma * dt * a_new_x

        assert result.converged is True, (
            f"Newton must converge on a linear 1-DOF problem; got {result}"
        )

        u_got = sim.Displacement.to_numpy()[0]
        v_got = sim.Velocity.to_numpy()[0]
        a_got = sim.Acceleration.to_numpy()[0]

        # Stash the expected-vs-observed triple on the test so failures are
        # easy to triage; these are the values the task report cites.
        self._expected = (u_new_x, v_new_x, a_new_x)
        self._observed = (float(u_got[0]), float(v_got[0]), float(a_got[0]))

        np.testing.assert_allclose(u_got[0], u_new_x, atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose(v_got[0], v_new_x, atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose(a_got[0], a_new_x, atol=1e-10, rtol=1e-12)
        # y/z components must remain zero — the problem decouples.
        np.testing.assert_allclose(u_got[1:], 0.0, atol=1e-12)
        np.testing.assert_allclose(v_got[1:], 0.0, atol=1e-12)
        np.testing.assert_allclose(a_got[1:], 0.0, atol=1e-12)

    def test_max_iter_exit_restores_force_sign(self):
        """Optional guard — max-iter exit leaves sim.Force = +r_eff."""
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        nnodes = 1
        m = 1.0
        k_val = 100.0
        dt = 0.1
        beta, gamma = 0.25, 0.5
        inv_beta_dt2 = 1.0 / (beta * dt * dt)

        K_diag = np.array([k_val, 0.0, 0.0], dtype=np.float64)
        mass_diag = np.full(3, m, dtype=np.float64)
        # Non-zero external load on x so r_eff(u_pred) ≠ 0.
        f_ext = np.array([[50.0, 0.0, 0.0]], dtype=np.float64)

        sim = _make_taichi_sim_impl(nnodes)
        sim.Displacement.from_numpy(np.array([[0.1, 0.0, 0.0]], dtype=np.float64))
        sim.Velocity.from_numpy(np.zeros((nnodes, 3)))
        sim.Acceleration.from_numpy(np.zeros((nnodes, 3)))

        op = _make_linear_op_impl(K_diag, f_ext.ravel())
        op.compute_lumped_mass = lambda: mass_diag.copy()
        linear = _make_newmark_linear_solver(K_diag, mass_diag, inv_beta_dt2)
        solvers = _make_solver_set_impl(linear)

        config = _make_implicit_config(beta=beta, gamma=gamma)
        # Force max-iter exit: one iteration then stop, unreachable atol.
        config.solver.mechanical.maxiter = 1
        config.solver.mechanical.atol = 1e-30
        config.solver.mechanical.rtol = 1e-30

        sub = MechanicalSubSolver(op, solvers, config, sim)
        sub.initialize()

        # Snapshot u_pred from the Newmark predictor closed form — the
        # first residual (r_eff(u_pred)) is what sim.Force must hold on
        # return (positive sign).
        u0 = 0.1
        v0 = 0.0
        a0 = 0.0
        u_pred_x = u0 + dt * v0 + 0.5 * (1.0 - 2.0 * beta) * dt**2 * a0

        result = sub.step(0.0, dt)

        assert result.converged is False, f"Expected converged=False on max-iter exit; got {result}"
        assert result.iterations == 1

        # At iter 1 the residual is r_static(u_pred) + 0 (u == u_pred
        # so the inertia delta is zero).  That is r_eff_x = K*u_pred - f_ext_x.
        expected_r_eff_x = k_val * u_pred_x - f_ext[0, 0]
        force_np = sim.Force.to_numpy()
        np.testing.assert_allclose(force_np[0, 0], expected_r_eff_x, atol=1e-10)
        # y/z decouple — stay zero.
        np.testing.assert_allclose(force_np[0, 1:], 0.0, atol=1e-12)

        assert result.field_change > 0.0
        assert result.residual_norm > config.solver.mechanical.atol

    def test_lumped_mass_sync_not_called_per_step(self):
        """Regression — the mass-sync path must not run every step."""
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f64)

        nnodes = 1
        m = 1.0
        k_val = 4.0 * np.pi**2
        dt = 0.01
        beta, gamma = 0.25, 0.5
        inv_beta_dt2 = 1.0 / (beta * dt * dt)

        K_diag = np.array([k_val, 0.0, 0.0], dtype=np.float64)
        mass_diag = np.full(3, m, dtype=np.float64)
        f_ext = np.zeros((nnodes, 3), dtype=np.float64)

        sim = _make_taichi_sim_impl(nnodes)
        sim.Displacement.from_numpy(np.array([[1.0, 0.0, 0.0]], dtype=np.float64))
        sim.Velocity.from_numpy(np.zeros((nnodes, 3), dtype=np.float64))
        sim.Acceleration.from_numpy(np.array([[-k_val / m, 0.0, 0.0]], dtype=np.float64))

        op = _make_linear_op_impl(K_diag, f_ext.ravel())
        op.compute_lumped_mass = lambda: mass_diag.copy()
        linear = _make_newmark_linear_solver(K_diag, mass_diag, inv_beta_dt2)
        solvers = _make_solver_set_impl(linear)
        config = _make_implicit_config(beta=beta, gamma=gamma)

        sub = MechanicalSubSolver(op, solvers, config, sim)
        sub.initialize()  # one-shot dirty-flag sync happens here

        # ── Layer 1: count calls to _sync_lumped_mass_field itself. ─────
        # Wrap *after* initialize() so setup-path calls do not count —
        # the assertion is specifically about the per-step hot path.
        sync_call_count = {"n": 0}
        original_sync = sub._sync_lumped_mass_field

        def _counting_sync(*args, **kwargs):
            sync_call_count["n"] += 1
            return original_sync(*args, **kwargs)

        sub._sync_lumped_mass_field = _counting_sync  # type: ignore[method-assign]

        # ── Layer 2: also guard against the pre-fix shape-via-to_numpy
        # pattern ever creeping back in via some other path.  Count
        # ``sim.Displacement.to_numpy`` calls *inside* the sync method
        # only (by checking the dirty flag stays False).
        dirty_during_steps = {"ever_true": False}

        def _check_dirty(sub_ref):
            if sub_ref._lumped_mass_ti_dirty:
                dirty_during_steps["ever_true"] = True

        try:
            for _ in range(5):
                _check_dirty(sub)
                sub.step(0.0, dt)
                _check_dirty(sub)
        finally:
            sub._sync_lumped_mass_field = original_sync  # type: ignore[method-assign]

        assert sync_call_count["n"] == 0, (
            f"_sync_lumped_mass_field was called {sync_call_count['n']} "
            "times across 5 implicit-dynamic steps; post-fix the sync "
            "must run only from writers of self._lumped_mass, not from "
            "the hot path.  Pre-fix expected value: 5 (one per step). "
            "Post-fix expected value: 0."
        )
        assert not dirty_during_steps["ever_true"], (
            "self._lumped_mass_ti_dirty was True during step execution; "
            "the dirty flag should only be True between a writer setting "
            "it and the immediately-following sync call."
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_field(shape, fill=0.0):
    """Create a real Taichi field matching the requested shape."""
    import taichi as ti

    if len(shape) == 2:
        nnodes, dim = shape
        field = ti.Vector.field(dim, dtype=ti.f64, shape=(nnodes,))
    elif len(shape) == 1:
        (nnodes,) = shape
        field = ti.field(dtype=ti.f64, shape=(nnodes,))
    else:
        raise ValueError(f"Unsupported field shape: {shape!r}")
    if fill != 0.0:
        field.fill(fill)
    return field


def _make_mock_sim(nnodes=4, dim=3):
    """Create a minimal mock sim with Taichi-backed fields."""
    return SimpleNamespace(
        Displacement=_make_field((nnodes, dim)),
        Displacement0=_make_field((nnodes, dim)),
        Velocity=_make_field((nnodes, dim)),
        Velocity0=_make_field((nnodes, dim)),
        Acceleration=_make_field((nnodes, dim)),
        Force=_make_field((nnodes, dim)),
    )


def _make_implicit_config_keff(beta=0.25, gamma=0.5, rtol=1e-8, atol=1e-10, maxiter=50):
    """Create implicit dynamic config with specified Newmark params."""
    return SimConfig(
        name="implicit_newton_keff_tangent",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True,
                analysis_type="implicit_dynamic",
            ),
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.001),
            mechanical=MechanicalSolverConfig(
                type="newton_krylov",
                rtol=rtol,
                atol=atol,
                maxiter=maxiter,
            ),
            newmark=NewmarkConfig(beta=beta, gamma=gamma),
        ),
    )


class _SpringOperator:
    """Mock FE operator representing a diagonal spring system K = diag(k).

    assemble_residual returns r = K*u - f_ext (written into sim.Force).
    apply_A returns K*v (written into sim.Force).
    """

    def __init__(self, stiffness: np.ndarray, f_ext: np.ndarray, nnodes: int = 4, dim: int = 3):
        self._K_diag = stiffness  # shape (nnodes*dim,)
        self._f_ext = f_ext  # shape (nnodes*dim,)
        self._nnodes = nnodes
        self._dim = dim

    def assemble_residual(self, u_field, sim, out_field):
        """r = K*u - f_ext"""
        u = u_field.to_numpy().ravel()
        r = self._K_diag * u - self._f_ext
        out_field.from_numpy(r.reshape(self._nnodes, self._dim))

    def apply_A(self, v_field, sim, out_field):
        """y = K*v"""
        v = v_field.to_numpy().ravel()
        y = self._K_diag * v
        out_field.from_numpy(y.reshape(self._nnodes, self._dim))

    def apply_bcs(self, t, dt):
        pass

    def update_operator(self, state=None, policy=None):
        pass

    def compute_lumped_mass(self):
        """Return unit lumped mass vector."""
        return np.ones(self._nnodes * self._dim)


class _TrackingLinearSolver:
    """Linear solver that tracks calls and solves diagonal systems exactly."""

    def __init__(self):
        self._operator = None
        self.calls = []

    def set_operator(self, fn):
        self._operator = fn

    def solve(self, b_field, x_field, rtol, atol, maxiter):
        """Solve A*x = b by probing the diagonal through the canonical operator."""
        import taichi as ti

        if self._operator is None:
            raise RuntimeError("Linear operator was not set before solve()")

        b = b_field.to_numpy().ravel()
        nnodes = int(b_field.shape[0])
        vec_dim = int(b_field.to_numpy().shape[1])

        def matvec_fn(v_np: np.ndarray) -> np.ndarray:
            v_field = ti.Vector.field(vec_dim, dtype=ti.f64, shape=(nnodes,))
            out_field = ti.Vector.field(vec_dim, dtype=ti.f64, shape=(nnodes,))
            v_field.from_numpy(v_np.reshape(nnodes, vec_dim))
            out_field.fill(0.0)
            self._operator(out_field, v_field)
            return out_field.to_numpy().ravel()

        self.calls.append(
            {
                "matvec_fn": matvec_fn,
                "b": b.copy(),
                "rtol": rtol,
                "atol": atol,
                "maxiter": maxiter,
            }
        )

        n = b.size
        # Probe diagonal: A*e_i gives column i
        diag = np.zeros(n)
        for i in range(n):
            e = np.zeros(n)
            e[i] = 1.0
            diag[i] = matvec_fn(e)[i]
        # Solve: x = b / diag(A)
        diag_safe = np.where(np.abs(diag) > 1e-30, diag, 1.0)
        x_field.from_numpy((b / diag_safe).reshape(nnodes, vec_dim))
        return {"converged": True, "iterations": 1, "residual_norm": 0.0}

    def norm2(self, x):
        arr = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
        return float(np.linalg.norm(arr))


def _make_solver_set_keff(linear_solver):
    return SimpleNamespace(
        linear=linear_solver,
        nonlinear=None,
        damage=None,
        thermal=None,
        preconditioner=None,
        layouts={},
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_implicit_dynamic_newton_uses_tangent_matvec():
    """Implicit dynamic Newton iteration uses K_eff tangent via _eval_matvec."""
    nnodes, dim = 4, 3
    ndof = nnodes * dim

    # Spring system: K = 100*I, f_ext = 100 (so u_eq = 1.0)
    k = 100.0
    K_diag = np.full(ndof, k)
    f_ext = np.full(ndof, k)  # equilibrium at u=1

    op = _SpringOperator(K_diag, f_ext, nnodes, dim)
    tracker = _TrackingLinearSolver()
    config = _make_implicit_config_keff(atol=1e-6, maxiter=50)
    sim = _make_mock_sim(nnodes, dim)
    solvers = _make_solver_set_keff(tracker)

    sub = MechanicalSubSolver(op, solvers, config, sim)
    sub.initialize()
    sub.step(0.0, 0.001)

    # The linear solver must have been called (not du = -r)
    assert len(tracker.calls) > 0, "Linear solver was never called — still using du = -r identity"

    # The matvec function passed should be K_eff, not just K.
    # Probe it: K_eff(e) should include both mass and stiffness contributions.
    K_eff_fn = tracker.calls[0]["matvec_fn"]
    e = np.zeros(ndof)
    e[0] = 1.0
    K_eff_e = K_eff_fn(e)

    # K_eff = (1/(beta*dt^2))*M + K
    # With beta=0.25, dt=0.001, M=I: 1/(0.25*1e-6) = 4e6
    # K_eff[0] should be 4e6 + 100 = 4000100
    beta, dt = 0.25, 0.001
    expected_diag = 1.0 / (beta * dt**2) + k
    assert abs(K_eff_e[0] - expected_diag) < 1.0, (
        f"K_eff diagonal {K_eff_e[0]} != expected {expected_diag}"
    )


def test_implicit_dynamic_convergence_with_nontrivial_stiffness():
    """Newton iteration converges for implicit dynamics with K_eff stiffness."""
    nnodes, dim = 4, 3
    ndof = nnodes * dim

    # Simple spring: K*u = f_ext, f_ext = 50
    k = 200.0
    K_diag = np.full(ndof, k)
    f_ext = np.full(ndof, 50.0)

    op = _SpringOperator(K_diag, f_ext, nnodes, dim)
    tracker = _TrackingLinearSolver()
    config = _make_implicit_config_keff(atol=1e-8, maxiter=100)
    sim = _make_mock_sim(nnodes, dim)
    solvers = _make_solver_set_keff(tracker)

    sub = MechanicalSubSolver(op, solvers, config, sim)
    sub.initialize()
    result = sub.step(0.0, 0.001)

    assert isinstance(result, SubSolveResult)
    assert result.converged is True, (
        f"Newton did not converge: {result.iterations} iters, residual_norm={result.residual_norm}"
    )
    # Should converge in very few iterations (linear system -> 1 Newton step)
    assert result.iterations <= 3, f"Too many iterations: {result.iterations}"


def test_implicit_dynamic_k_eff_scales_with_newmark_params():
    """K_eff incorporates mass and stiffness via Newmark parameters."""
    nnodes, dim = 4, 3
    ndof = nnodes * dim
    dt = 0.001
    k = 500.0

    K_diag = np.full(ndof, k)
    f_ext = np.full(ndof, k)  # equilibrium at u=1

    # --- beta = 0.25 (average acceleration) ---
    tracker1 = _TrackingLinearSolver()
    config1 = _make_implicit_config_keff(beta=0.25, gamma=0.5, atol=1e-6, maxiter=50)
    sim1 = _make_mock_sim(nnodes, dim)
    op1 = _SpringOperator(K_diag.copy(), f_ext.copy(), nnodes, dim)
    sub1 = MechanicalSubSolver(op1, _make_solver_set_keff(tracker1), config1, sim1)
    sub1.initialize()
    sub1.step(0.0, dt)

    # --- beta = 0.3025 (Hilber-Hughes-Taylor) ---
    tracker2 = _TrackingLinearSolver()
    config2 = _make_implicit_config_keff(beta=0.3025, gamma=0.6, atol=1e-6, maxiter=50)
    sim2 = _make_mock_sim(nnodes, dim)
    op2 = _SpringOperator(K_diag.copy(), f_ext.copy(), nnodes, dim)
    sub2 = MechanicalSubSolver(op2, _make_solver_set_keff(tracker2), config2, sim2)
    sub2.initialize()
    sub2.step(0.0, dt)

    # Both should have called the solver
    assert len(tracker1.calls) > 0
    assert len(tracker2.calls) > 0

    # Probe K_eff diagonal for each
    e = np.zeros(ndof)
    e[0] = 1.0

    K_eff_1 = tracker1.calls[0]["matvec_fn"](e)[0]
    K_eff_2 = tracker2.calls[0]["matvec_fn"](e)[0]

    # Expected: K_eff = 1/(beta*dt^2)*M_ii + K_ii (M_ii = 1 from compute_lumped_mass)
    expected_1 = 1.0 / (0.25 * dt**2) + k
    expected_2 = 1.0 / (0.3025 * dt**2) + k

    assert abs(K_eff_1 - expected_1) < 1.0, f"beta=0.25: K_eff={K_eff_1}, expected={expected_1}"
    assert abs(K_eff_2 - expected_2) < 1.0, f"beta=0.3025: K_eff={K_eff_2}, expected={expected_2}"

    # The two should differ (different beta values)
    assert abs(K_eff_1 - K_eff_2) > 100.0, (
        f"K_eff values should differ for different beta: {K_eff_1} vs {K_eff_2}"
    )


def test_implicit_dynamic_relative_tolerance():
    """Newton iteration respects relative tolerance (rtol)."""
    nnodes, dim = 4, 3
    ndof = nnodes * dim

    # Large stiffness and force -> large initial residual
    k = 1e6
    K_diag = np.full(ndof, k)
    f_ext = np.full(ndof, 1e6)

    op = _SpringOperator(K_diag, f_ext, nnodes, dim)
    tracker = _TrackingLinearSolver()
    # Very tight atol that won't be met, but generous rtol
    config = _make_implicit_config_keff(atol=1e-30, rtol=1e-4, maxiter=50)
    sim = _make_mock_sim(nnodes, dim)
    solvers = _make_solver_set_keff(tracker)

    sub = MechanicalSubSolver(op, solvers, config, sim)
    sub.initialize()
    result = sub.step(0.0, 0.001)

    # Should converge via relative tolerance
    assert result.converged is True, (
        f"Should converge via rtol: {result.iterations} iters, residual_norm={result.residual_norm}"
    )


def _make_ti_sim(nnodes: int = 2, dim: int = 3):
    """Create a minimal sim namespace backed by real Taichi vector fields.

    The Taichi session is initialized by the session-scoped
    ``taichi_initialized`` fixture in ``tests/conftest.py``; fields created
    here are placed on the global root and survive for the test's duration.
    """
    import taichi as ti

    displacement = ti.Vector.field(dim, dtype=ti.f64, shape=(nnodes,))
    force = ti.Vector.field(dim, dtype=ti.f64, shape=(nnodes,))
    velocity = ti.Vector.field(dim, dtype=ti.f64, shape=(nnodes,))
    velocity0 = ti.Vector.field(dim, dtype=ti.f64, shape=(nnodes,))
    acceleration = ti.Vector.field(dim, dtype=ti.f64, shape=(nnodes,))
    displacement.fill(0.0)
    force.fill(0.0)
    velocity.fill(0.0)
    velocity0.fill(0.0)
    acceleration.fill(0.0)

    return SimpleNamespace(
        Displacement=displacement,
        Force=force,
        # Dynamics fields (not used in QS path but kept for interface compat)
        Velocity=velocity,
        Velocity0=velocity0,
        Acceleration=acceleration,
    )


def _make_zero_residual_operator(n_dofs: int = 6):
    """Mock FE operator with zero residual and identity tangent.

    assemble_residual writes zeros into out_field (system is at equilibrium).
    apply_A writes v into out_field (identity stiffness).
    """

    def assemble_residual(u_field, sim, out_field):
        shape = u_field.to_numpy().shape
        out_field.from_numpy(np.zeros(shape))

    def apply_A(v_field, sim, out_field):
        out_field.from_numpy(v_field.to_numpy().copy())

    return SimpleNamespace(
        assemble_residual=assemble_residual,
        apply_A=apply_A,
        apply_bcs=lambda t, dt: None,
        update_operator=lambda state=None, policy=None: None,
        compute_lumped_mass=lambda: np.ones(n_dofs),
    )


def _make_mock_linear_solver():
    """Mock linear solver exposing the canonical implicit-dynamic contract."""

    state = {"operator": None, "calls": []}

    def set_operator(fn):
        state["operator"] = fn

    def solve(b, x, rtol, atol, maxiter):
        state["calls"].append(
            {
                "shape": getattr(b, "shape", None),
                "rtol": rtol,
                "atol": atol,
                "maxiter": maxiter,
            }
        )
        x.fill(0.0)
        return {"converged": True, "iterations": 0, "residual_norm": 0.0}

    def norm2(x):
        arr = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
        return float(np.linalg.norm(arr))

    return SimpleNamespace(
        set_operator=set_operator,
        solve=solve,
        norm2=norm2,
        _state=state,
    )


def _make_qs_config_nk():
    """Minimal quasi-static SimConfig."""
    from tifem.Sim_managers.config.schema import (
        BCConfig,
        ElasticParams,
        MaterialConfig,
        MechanicalSolverConfig,
        MechanicsConfig,
        MeshConfig,
        PhysicsConfig,
        SimConfig,
        SolverConfig,
        TimeConfig,
    )

    return SimConfig(
        name="test_nk_qs",
        mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(enabled=True, analysis_type="quasi_static"),
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.1),
            mechanical=MechanicalSolverConfig(type="newton_krylov"),
        ),
    )


def _make_real_nk(nnodes: int = 2, dim: int = 3):
    """Build a real NewtonKrylov instance with a matching layout."""
    import taichi as ti

    from tisolvers.nonlinear import NewtonKrylov
    from tisolvers.nonlinear.base import NonlinLayout

    layout = NonlinLayout(ndim=1, dims=(nnodes,), kind="vector", vec_dim=dim)
    nk = NewtonKrylov(layout, dtype=ti.f64, method="gmres", line_search=False)
    return nk


def _make_solver_set_nk(nonlinear, linear=None):
    """Create a minimal SolverSet-like namespace."""
    return SimpleNamespace(
        linear=linear,
        nonlinear=nonlinear,
        damage=None,
        thermal=None,
        preconditioner=None,
        layouts={},
    )


class TestMechanicalSubSolverNewtonKrylov:
    """Contract tests for MechanicalSubSolver -> NewtonKrylov."""

    # ------------------------------------------------------------------
    # Case 1 — drive a small mechanical problem through the NK contract
    # ------------------------------------------------------------------
    def test_mechanical_sub_solver_nk_contract(self, taichi_initialized) -> None:
        """MechanicalSubSolver must drive a real ``NewtonKrylov`` instance via the canonical ``solve(x, F, max_iters, tol, verbose)`` signature."""
        if taichi_initialized is None:
            pytest.skip("Taichi not available")

        from tifem.Sim_managers.strategies.sub_solvers import SubSolveResult
        from tifem.Sim_managers.strategies.sub_solvers.mechanical import (
            MechanicalSubSolver,
        )

        # --- build real Taichi fields (sim must have real fields for NK) ---
        nnodes, dim = 2, 3
        sim = _make_ti_sim(nnodes=nnodes, dim=dim)

        # --- real NewtonKrylov ---
        nk = _make_real_nk(nnodes=nnodes, dim=dim)

        # --- mock operator with zero residual (always at equilibrium) ---
        op = _make_zero_residual_operator()

        # --- config + sub-solver ---
        config = _make_qs_config_nk()
        solver_set = _make_solver_set_nk(nonlinear=nk)

        sub = MechanicalSubSolver(
            operator=op,
            solver_set=solver_set,
            config=config,
            sim=sim,
        )

        # --- run one quasi-static step: must not raise TypeError ---
        result = sub.step(t=0.0, dt=0.1)

        # --- assertions ---
        assert isinstance(result, SubSolveResult), f"Expected SubSolveResult, got {type(result)}"
        assert result.converged is True, (
            f"Expected converged=True for zero-residual system, got {result.converged}"
        )
        assert isinstance(result.iterations, int) and result.iterations >= 0, (
            f"Expected non-negative iterations, got {result.iterations}"
        )
        assert result.residual_norm >= 0.0, (
            f"residual_norm must be non-negative, got {result.residual_norm}"
        )

    # ------------------------------------------------------------------
    # Case 2 — ImplicitDynamicStrategy end-to-end on the new contract
    # ------------------------------------------------------------------
    def test_implicit_dynamic_uses_new_contract(self, taichi_initialized) -> None:
        """``ImplicitDynamicStrategy`` runs a step through the positional NewtonKrylov contract."""
        if taichi_initialized is None:
            pytest.skip("Taichi not available")

        from tifem.Sim_managers.config.schema import (
            BCConfig,
            ElasticParams,
            MaterialConfig,
            MechanicalSolverConfig,
            MechanicsConfig,
            MeshConfig,
            NewmarkConfig,
            PhysicsConfig,
            SimConfig,
            SolverConfig,
            TimeConfig,
        )
        from tifem.Sim_managers.strategies.sub_solvers import SubSolveResult
        from tifem.Sim_managers.strategies.sub_solvers.mechanical import (
            MechanicalSubSolver,
        )

        # Implicit-dynamic config with Newmark params
        config = SimConfig(
            name="test_nk_implicit",
            mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
            physics=PhysicsConfig(
                mechanics=MechanicsConfig(enabled=True, analysis_type="implicit_dynamic"),
            ),
            materials=[
                MaterialConfig(
                    id=0,
                    regions=[1],
                    type="Elastic",
                    Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
                )
            ],
            boundary_conditions=BCConfig(),
            solver=SolverConfig(
                time=TimeConfig(total=1.0, dt=0.001),
                mechanical=MechanicalSolverConfig(type="newton_krylov"),
                newmark=NewmarkConfig(beta=0.25, gamma=0.5),
            ),
        )

        solver_set = _make_solver_set_nk(
            nonlinear=_make_real_nk(nnodes=10, dim=3),
            linear=_make_mock_linear_solver(),
        )

        nnodes, dim = 10, 3
        sim = _make_ti_sim(nnodes=nnodes, dim=dim)

        def assemble_residual(u_field, sim, out_field):
            out_field.from_numpy(u_field.to_numpy().copy())

        def apply_A(v_field, sim, out_field):
            out_field.from_numpy(v_field.to_numpy().copy())

        op = SimpleNamespace(
            assemble_residual=assemble_residual,
            apply_A=apply_A,
            apply_bcs=lambda t, dt: None,
            update_operator=lambda state=None, policy=None: None,
            compute_lumped_mass=lambda: np.ones(nnodes * dim),
        )

        # Seed a non-zero initial state so the implicit-dynamic path has to
        # invoke NewtonKrylov instead of exiting on an already-zero residual.
        sim.Displacement.from_numpy(np.full((nnodes, dim), 0.1, dtype=np.float64))

        sub = MechanicalSubSolver(
            operator=op,
            solver_set=solver_set,
            config=config,
            sim=sim,
        )

        nk = solver_set.nonlinear
        wrapped_calls = {"n": 0}
        original_set_residual = nk.set_residual
        original_set_jvp = nk.set_jacobian_vector_product
        original_set_tangent = nk.set_tangent_assembler

        def counting_set_residual(fn):
            wrapped_calls["n"] += 1
            return original_set_residual(fn)

        def counting_set_jvp(fn):
            wrapped_calls["n"] += 1
            return original_set_jvp(fn)

        def counting_set_tangent(fn):
            wrapped_calls["n"] += 1
            return original_set_tangent(fn)

        nk.set_residual = counting_set_residual
        nk.set_jacobian_vector_product = counting_set_jvp
        nk.set_tangent_assembler = counting_set_tangent

        # Initialize lumped mass (required for implicit_dynamic)
        sub._initialize_implicit()

        # One implicit-dynamic step must complete without raising
        result = sub.step(t=0.0, dt=0.001)

        assert isinstance(result, SubSolveResult)
        assert result.converged is True, "Implicit dynamic step with zero residual must converge"
        assert wrapped_calls["n"] >= 3, (
            "Implicit-dynamic step must wire residual, J*v, and tangent callbacks "
            "onto the configured nonlinear solver"
        )
