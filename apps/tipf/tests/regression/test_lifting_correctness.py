"""Exact matrix-free Dirichlet lift ``P H P + (I - P)`` against independent dense references.

References are assembled in NumPy from the stencil and face-folding rules, with
Dirichlet DOFs eliminated by hand; nonzero coefficients and nonzero ``g`` pin the
sign of the ``H(g)`` coupling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from dense_boundary_reference import (
    assemble_dense_helmholtz,
    dense_dirichlet_elimination,
    face_kinds,
    numpy_g_and_mask,
)


def _bound_scalar_plan(ti: Any, dtype: Any, ndim: int, face_specs: dict[str, tuple[str, Any]]):
    """Compile+bind a scalar ``phis`` runtime for the given per-face policy."""
    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig, FieldBCConfig
    from tipf.grid import grid_2D, grid_3D
    from tipf.Models.registry import BoundaryFieldSpec

    domain = (5.0, 4.0) if ndim == 2 else (3.0, 4.0, 5.0)
    grid = (grid_2D if ndim == 2 else grid_3D)(
        {"space_step": 1.0, "length_factor": 1.0, "physical_domain": domain, "stencil": 3}
    )
    policy = FieldBCConfig.model_validate(
        {
            face: ({"kind": kind, "value": list(value)} if kind == "dirichlet" else {"kind": kind})
            for face, (kind, value) in face_specs.items()
        }
    )
    compiled = BoundaryPlan.compile(
        BCConfig(fields={"phis": policy}), (BoundaryFieldSpec("phis", 1),), grid, dtype
    )
    state = ti.field(dtype=dtype, shape=grid.d_size)
    return compiled.bind({"phis": state}), state, grid


def _mixed_scalar_faces(ndim: int) -> dict[str, tuple[str, Any]]:
    """Nonzero-``g`` mixed policy: two Dirichlet faces, plus Neumann/periodic."""
    specs: dict[str, tuple[str, Any]] = {
        "x_min": ("dirichlet", [1.25]),
        "x_max": ("neumann", None),
        "y_min": ("neumann", None),
        "y_max": ("dirichlet", [-0.5]),
    }
    if ndim == 3:
        specs["z_min"] = ("periodic", None)
        specs["z_max"] = ("periodic", None)
    return specs


@pytest.mark.regression
@pytest.mark.taichi
@pytest.mark.parametrize("ndim", [2, 3])
def test_lifted_imex_solve_matches_dense_elimination(
    skip_if_no_taichi, taichi_initialized, ndim: int
) -> None:
    """A lifted IMEX step equals the hand-eliminated dense solve, not its sign-flipped twin."""
    from tipf.integrators import IMEXIntegrator

    ti = taichi_initialized
    face_specs = _mixed_scalar_faces(ndim)
    bound, state, grid = _bound_scalar_plan(ti, ti.f64, ndim, face_specs)
    dims = tuple(state.shape)
    dx = float(grid.dx)

    rng = np.random.default_rng(4040 + ndim)
    phi_n = rng.standard_normal(dims)
    state.from_numpy(phi_n)
    rate_np = rng.standard_normal(dims)
    rate = ti.field(dtype=ti.f64, shape=dims)
    rate.from_numpy(rate_np)

    dt, stiff_coeff = 0.4, 0.75
    integrator = IMEXIntegrator(
        dims,
        dx,
        stiff_coeff=stiff_coeff,
        boundary_plan=bound,
        rtol=1.0e-13,
        atol=1.0e-16,
        maxiter=1000,
    )
    returned = integrator.step(state, lambda _s: rate, dt)
    assert returned is state
    assert integrator.last_result.converged

    h_mat = assemble_dense_helmholtz(dims, dx, dt * stiff_coeff, face_kinds(face_specs))
    g_np, free_np = numpy_g_and_mask(dims, 1, face_specs)
    b_flat = (phi_n + dt * rate_np).reshape(-1)
    free_flat, g_flat = free_np.reshape(-1), g_np.reshape(-1)
    phi_ref = dense_dirichlet_elimination(h_mat, b_flat, free_flat, g_flat)
    phi_wrong = dense_dirichlet_elimination(h_mat, b_flat, free_flat, g_flat, hg_sign=+1.0)

    actual = state.to_numpy()
    np.testing.assert_allclose(actual.reshape(-1), phi_ref, rtol=1.0e-9, atol=1.0e-10)
    assert np.linalg.norm(actual.reshape(-1) - phi_wrong) > 1.0e-3

    # Constrained nodes are exact and equal the runtime's own g.
    prescribed = bound.prescribed_field("phis").to_numpy()
    np.testing.assert_array_equal(actual[free_np == 0], prescribed[free_np == 0])
    np.testing.assert_array_equal(prescribed[free_np == 0], g_np[free_np == 0])

    # Free-node residual of the reduced system meets the solver tolerance.
    free = free_flat == 1
    rhs = b_flat[free] - h_mat[np.ix_(free, ~free)] @ g_flat[~free]
    residual = h_mat[np.ix_(free, free)] @ actual.reshape(-1)[free] - rhs
    assert np.linalg.norm(residual) <= 1.0e-8 * (np.linalg.norm(rhs) + 1.0)


@pytest.mark.regression
@pytest.mark.taichi
def test_lifted_helmholtz_is_symmetric_positive_definite_without_penalties(
    skip_if_no_taichi, taichi_initialized
) -> None:
    """The lifted operator equals P H P + (I - P): symmetric, SPD, identity rows, no penalty."""
    from tipf.integrators.operators import (
        HelmholtzOperator,
        LiftedDirichletOperator,
        StencilLaplacianOperator2D,
    )

    ti = taichi_initialized
    face_specs = _mixed_scalar_faces(2)
    bound, state, grid = _bound_scalar_plan(ti, ti.f64, 2, face_specs)
    dims = tuple(state.shape)
    dx = float(grid.dx)
    coeff = 0.35

    lap = StencilLaplacianOperator2D(dims, dx, sign=-1.0, stencil=3, bc="periodic", dtype=ti.f64)
    lap.neighbor_map = bound.neighbor_map("phis")
    helm = HelmholtzOperator(lap, coeff=coeff)
    lifted = bound.lifted_operator(helm, field_name="phis", factory=LiftedDirichletOperator)
    assert isinstance(lifted, LiftedDirichletOperator)

    # Preallocate every scratch field once (never place SNodes inside a loop).
    x_in = ti.field(dtype=ti.f64, shape=dims)
    y_out = ti.field(dtype=ti.f64, shape=dims)

    def apply(vec: np.ndarray) -> np.ndarray:
        x_in.from_numpy(vec)
        lifted.apply_A(y_out, x_in)
        return y_out.to_numpy()

    # Dot-product symmetry on random vectors: <x, L z> == <L x, z>.
    rng = np.random.default_rng(31415)
    for _ in range(4):
        x = rng.standard_normal(dims)
        z = rng.standard_normal(dims)
        lx = apply(x)
        lz = apply(z)
        np.testing.assert_allclose(np.vdot(x, lz), np.vdot(lx, z), rtol=1.0e-11, atol=1.0e-11)
        # Positive definiteness: x·(L x) > 0 for every nonzero probe.
        assert np.vdot(x, lx) > 0.0

    # Probe the full dense lifted matrix column by column and compare to the
    # independently assembled P H P + (I - P).
    n_total = int(np.prod(dims))
    l_probe = np.zeros((n_total, n_total), dtype=np.float64)
    unit = np.zeros(dims, dtype=np.float64)
    for q in range(n_total):
        unit.reshape(-1)[:] = 0.0
        unit.reshape(-1)[q] = 1.0
        l_probe[:, q] = apply(unit).reshape(-1)

    h_mat = assemble_dense_helmholtz(dims, dx, coeff, face_kinds(face_specs))
    _g_np, free_np = numpy_g_and_mask(dims, 1, face_specs)
    p_diag = np.diag(free_np.reshape(-1).astype(np.float64))
    identity = np.eye(n_total)
    l_ref = p_diag @ h_mat @ p_diag + (identity - p_diag)
    np.testing.assert_allclose(l_probe, l_ref, rtol=1.0e-10, atol=1.0e-12)

    # Symmetry of the assembled operator matrix.
    np.testing.assert_allclose(l_probe, l_probe.T, rtol=1.0e-10, atol=1.0e-12)

    # No penalties: constrained rows/cols are EXACT identity — diagonal 1.0,
    # zero coupling — never a large penalty coefficient.
    con = free_np.reshape(-1) == 0
    con_idx = np.flatnonzero(con)
    for c in con_idx:
        assert l_probe[c, c] == 1.0
        off_row = np.delete(l_probe[c, :], c)
        off_col = np.delete(l_probe[:, c], c)
        assert np.all(off_row == 0.0)
        assert np.all(off_col == 0.0)

    # SPD proven by Cholesky of the free-free block and of the full lifted matrix
    # (block-diagonal H_FF ⊕ I), both without any penalty term.
    free = free_np.reshape(-1) == 1
    np.linalg.cholesky(h_mat[np.ix_(free, free)])
    np.linalg.cholesky(l_probe)


@pytest.mark.regression
@pytest.mark.taichi
def test_projected_nonlinear_residual_and_jvp_match_dense_references(
    skip_if_no_taichi, taichi_initialized
) -> None:
    """The implicit strategy's projected residual and FD JVP match closed-form references."""
    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig, FieldBCConfig
    from tipf.grid import grid_2D
    from tipf.Models.contracts import ExplicitFDStepPlan
    from tipf.Models.registry import BoundaryFieldSpec
    from tipf.Sim_managers.strategies import ImplicitFDStrategy

    ti = taichi_initialized

    # Affine, per-component-local rate so the projected residual is closed form:
    #   rate[I][c] = a_c · phis[I][c] + b_c.
    rate_a = (0.3, -0.2)
    rate_b = (0.1, 0.25)

    @ti.data_oriented
    class _LinearRateModel:
        def __init__(self, dims: tuple[int, int], dtype: Any) -> None:
            self.dtype = dtype
            self.n_phases = 2
            self.n_species = 0
            self.phis = ti.Vector.field(2, dtype, shape=dims)
            self.phis_rates = ti.Vector.field(2, dtype, shape=dims)
            self.dt = ti.field(dtype, shape=())
            self.dt[None] = 0.2
            self.boundary = None

        def boundary_state_fields(self) -> dict[str, Any]:
            return {"phis": self.phis}

        def explicit_fd_step_plan(self):
            return ExplicitFDStepPlan(pre_advance=(self.compute_rate,), advance=self._noop)

        def compute_rate(self) -> None:
            self._compute_rate()

        @ti.kernel
        def _compute_rate(self):
            for index in ti.grouped(self.phis):
                for comp in ti.static(range(2)):
                    self.phis_rates[index][comp] = ti.static(rate_a[comp]) * self.phis[index][
                        comp
                    ] + ti.static(rate_b[comp])

        def _noop(self) -> None:
            return None

    grid = grid_2D(
        {"space_step": 1.0, "length_factor": 1.0, "physical_domain": (5.0, 4.0), "stencil": 3}
    )
    dims = tuple(grid.d_size)
    face_specs: dict[str, tuple[str, Any]] = {
        "x_min": ("dirichlet", [0.2, 0.8]),
        "x_max": ("neumann", None),
        "y_min": ("neumann", None),
        "y_max": ("dirichlet", [0.3, -0.4]),
    }
    policy = FieldBCConfig.model_validate(
        {
            face: ({"kind": k, "value": list(v)} if k == "dirichlet" else {"kind": k})
            for face, (k, v) in face_specs.items()
        }
    )
    compiled = BoundaryPlan.compile(
        BCConfig(fields={"phis": policy}),
        (BoundaryFieldSpec("phis", 2),),
        grid,
        ti.f64,
    )
    model = _LinearRateModel(dims, ti.f64)
    model.boundary = compiled.bind({"phis": model.phis})

    rng = np.random.default_rng(4444)
    phi_old = rng.standard_normal((*dims, 2))
    model.phis.from_numpy(phi_old)

    strategy = ImplicitFDStrategy(model, dtype=ti.f64)
    strategy._copy(strategy._phi_old, model.phis)
    strategy._dt_cur = float(model.dt[None])
    dt = strategy._dt_cur

    g_np, free_np = numpy_g_and_mask(dims, 2, face_specs)
    mask = free_np[..., None].astype(np.float64)
    a_vec = np.asarray(rate_a)
    b_vec = np.asarray(rate_b)

    def dense_residual(correction: np.ndarray) -> np.ndarray:
        candidate = g_np + mask * correction
        rate = a_vec * candidate + b_vec
        return mask * (candidate - phi_old - dt * rate) + (1.0 - mask) * correction

    def projected_residual(correction: np.ndarray) -> np.ndarray:
        """Evaluate the strategy's registered residual callable at ``correction``.

        This is the exact callback handed to ``NewtonKrylov.set_residual``,
        driven through the strategy's own unknown/residual fields — no
        tisolvers internals are touched.
        """
        strategy._x.from_numpy(correction)
        strategy._eval_residual()
        return strategy._F.to_numpy()

    # --- Residual reference at a random correction w ---
    w = rng.standard_normal((*dims, 2))
    np.testing.assert_allclose(projected_residual(w), dense_residual(w), rtol=1.0e-12, atol=1.0e-13)
    # Residual evaluation is side-effect free: phis restored to φⁿ.
    np.testing.assert_array_equal(model.phis.to_numpy(), phi_old)
    # Repeatability.
    first = projected_residual(w).copy()
    strategy._eval_residual()
    np.testing.assert_array_equal(strategy._F.to_numpy(), first)

    # --- Finite-difference JVP reference ---
    # Forward difference through the residual callable, replicating the
    # tisolvers convention (J·v ≈ [R(w + ε·v) - R(w)]/ε with ε = ε₀/‖v‖ and
    # ε₀ = finite_diff_epsilon = 1e-7, the strategy default). The residual is
    # affine, so the FD product must match the analytic diagonal Jacobian
    # J v = (1 - dt·a_c)·(P v) + (I - P) v up to floating-point cancellation.
    v = rng.standard_normal((*dims, 2))
    eps = 1.0e-7 / np.linalg.norm(v.reshape(-1))
    r_base = projected_residual(w)
    r_perturbed = projected_residual(w + eps * v)
    jv_fd = (r_perturbed - r_base) / eps

    jac_diag = mask * (1.0 - dt * a_vec) + (1.0 - mask)
    jv_ref = jac_diag * v
    np.testing.assert_allclose(jv_fd, jv_ref, rtol=1.0e-6, atol=1.0e-7)
    # JVP evaluation is also side-effect free on the model state.
    np.testing.assert_array_equal(model.phis.to_numpy(), phi_old)
