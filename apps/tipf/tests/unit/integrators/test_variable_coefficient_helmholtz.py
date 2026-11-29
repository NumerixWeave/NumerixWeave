"""``VariableCoefficientHelmholtzOperator``: SPD, conservative, consistent with the species stencil.

``H = I + coeff·(−∇·(D ∇·))`` on the KKS face-flux stencils is symmetric, positive definite with
smallest eigenvalue 1, sums to the identity over the grid (periodic and Neumann), reduces to the
identity at ``coeff = 0``, and its divergence equals the matrix-indexed ``D_phi_i``/``c_i`` form
of ``compute_c`` when a single phase carries the coefficient.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from tipf.grid.neighbor_map import NeighborMap2D, NeighborMap3D
from tipf.integrators import VariableCoefficientHelmholtzOperator
from tipf.stencils.iso_divergence import (
    iso_divergence_on_gradient_19pt_3d,
    iso_divergence_on_gradient_compact_karma,
)


def _neighbor_map(dims, bc):
    nm = NeighborMap2D(dims, 3) if len(dims) == 2 else NeighborMap3D(dims, 3)

    @ti.kernel
    def fill():
        if ti.static(bc == "periodic"):
            nm.set_neighbors_periodic()
        else:
            nm.set_neighbors_newman()

    fill()
    return nm


def _random_fields(dims, rng):
    D = ti.field(ti.f64, shape=dims)
    D.from_numpy(rng.uniform(0.2, 1.0, dims))
    return D


@pytest.fixture
def ti_cpu(taichi_initialized):
    if taichi_initialized is None:
        pytest.skip("taichi not installed")


@pytest.mark.parametrize(
    "dims,bc", [((8, 6), "periodic"), ((8, 6), "neumann"), ((5, 4, 4), "periodic")]
)
def test_symmetric_positive_definite_and_conservative(ti_cpu, dims, bc):
    if len(dims) == 3 and bc == "neumann":
        pytest.skip("3-D Neumann neighbour builder is the boundary-plan path")
    rng = np.random.default_rng(7)
    D = _random_fields(dims, rng)
    op = VariableCoefficientHelmholtzOperator(
        dims, 0.7, coefficient=D, neighbor_map=_neighbor_map(dims, bc).field
    )
    op.set_coeff(3.0)
    x = ti.field(ti.f64, shape=dims)
    y = ti.field(ti.f64, shape=dims)
    hx = ti.field(ti.f64, shape=dims)
    hy = ti.field(ti.f64, shape=dims)
    xv, yv = rng.standard_normal(dims), rng.standard_normal(dims)
    x.from_numpy(xv)
    y.from_numpy(yv)
    op.apply_A(hx, x)
    op.apply_A(hy, y)
    Hx, Hy = hx.to_numpy(), hy.to_numpy()
    # symmetry
    assert abs(np.sum(Hx * yv) - np.sum(xv * Hy)) <= 1e-12 * (np.abs(Hx * yv).sum() + 1.0)
    # positive definite with smallest eigenvalue 1: <Hx, x> >= ||x||^2
    assert np.sum(Hx * xv) >= np.sum(xv * xv) * (1.0 - 1e-13)
    # conservative: the operator sums to the identity
    assert abs(np.sum(Hx - xv)) <= 1e-12 * np.abs(Hx).sum()
    # coeff = 0 is the identity
    op.set_coeff(0.0)
    op.apply_A(hx, x)
    np.testing.assert_array_equal(hx.to_numpy(), xv)


def test_scalar_stencil_matches_matrix_indexed_species_form(ti_cpu):
    """One active phase: the scalar ``∇·(D ∇u)`` equals ``iso_divergence_on_gradient_*`` on
    ``D_phi_i`` / ``c_i`` with that phase's coefficient, in 2-D and 3-D."""
    rng = np.random.default_rng(11)
    for dims, fn in (
        ((7, 5), iso_divergence_on_gradient_compact_karma),
        ((4, 5, 3), iso_divergence_on_gradient_19pt_3d),
    ):
        ndim = len(dims)
        nm = _neighbor_map(dims, "periodic")
        D = ti.field(ti.f64, shape=dims)
        u = ti.field(ti.f64, shape=dims)
        Dv, uv = rng.uniform(0.1, 1.0, dims), rng.standard_normal(dims)
        D.from_numpy(Dv)
        u.from_numpy(uv)
        # Matrix-indexed layout of KKSModel: A[I, alpha][i, k], B[I][alpha, k]; one phase, one species.
        A = ti.Matrix.field(1, 1, ti.f64)
        root = ti.root.dense(ti.ij if ndim == 2 else ti.ijk, dims)
        root.dense(ti.l, 1).place(A)
        B = ti.Matrix.field(1, 1, ti.f64, shape=dims)
        A.from_numpy(Dv.reshape(*dims, 1, 1, 1))
        B.from_numpy(uv.reshape(*dims, 1, 1))
        ref = ti.field(ti.f64, shape=dims)

        @ti.kernel
        def reference():
            for I in ti.grouped(ref):
                ref[I] = fn(A, B, I, nm.field, 0.5, 0, 0, 0)

        reference()
        op = VariableCoefficientHelmholtzOperator(dims, 0.5, coefficient=D, neighbor_map=nm.field)
        op.set_coeff(1.0)
        out = ti.field(ti.f64, shape=dims)
        op.apply_A(out, u)
        # H u = u - div(D grad u)  ->  div = u - H u
        np.testing.assert_allclose(uv - out.to_numpy(), ref.to_numpy(), rtol=1e-13, atol=1e-13)


def test_operand_validation(ti_cpu):
    dims = (6, 6)
    D = ti.field(ti.f64, shape=dims)
    op = VariableCoefficientHelmholtzOperator(
        dims, 1.0, coefficient=D, neighbor_map=_neighbor_map(dims, "periodic").field
    )
    x = ti.field(ti.f64, shape=dims)
    with pytest.raises(ValueError):
        op.apply_A(x, x)
    with pytest.raises(ValueError):
        op.set_coeff(-1.0)
    with pytest.raises(TypeError):
        VariableCoefficientHelmholtzOperator(
            dims, 1.0, coefficient=ti.field(ti.f32, shape=dims), neighbor_map=None
        )
