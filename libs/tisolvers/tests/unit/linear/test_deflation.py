"""Deflation: ``CoarseSpace`` is the A-orthogonal projector on its columns, the hybrid
composition has eigenvalue one there, the Ritz builder harvests the near-null space, and
hybrid deflation cuts the GMRES iteration count.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels in the
# module under test take ``ti.template()`` arguments.

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import GMRESSolver, LayoutSpec
from tisolvers.linear.base import PreconditionerBase
from tisolvers.linear.deflation import (
    CoarseSpace,
    DeflatedPreconditioner,
    RitzCoarseSpaceBuilder,
)

N = 32
SMALL = (1.0e-6, 2.0e-6, 3.0e-6)  # the "band": four decades below the rest
SHIFT = 1.0e-2  # the base preconditioner's regularisation


def _make_field():
    return ti.field(ti.f64, shape=(N,))


def _spd(eigenvalues, seed=7):
    """``Q diag(w) Q^T`` -- SPD with EXACTLY the requested spectrum."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((N, N)))
    return (q * np.asarray(eigenvalues, dtype=float)) @ q.T, q


def _well_conditioned():
    return _spd(np.linspace(1.0, 10.0, N))


def _banded():
    """Three near-null directions, the rest a benign [1, 10] spectrum."""
    return _spd(np.concatenate([np.asarray(SMALL), np.linspace(1.0, 10.0, N - len(SMALL))]))


def _apply(matrix):
    def apply_A(out, v):
        out.from_numpy(np.ascontiguousarray(matrix @ v.to_numpy()))

    return apply_A


class _ShiftedInverse(PreconditionerBase):
    """``P = (A + shift I)^-1``: a real preconditioner that cannot see the band.

    Its spectrum on ``P A`` is ``lam / (lam + shift)`` -- within a percent of
    one on the bulk and about ``1e-4`` on the three small directions, which is
    exactly the separation deflation is meant to remove.
    """

    def __init__(self, matrix, shift=SHIFT):
        self.inverse = np.linalg.inv(matrix + shift * np.eye(N))
        self.calls = 0

    def apply(self, z, r):
        self.calls += 1
        z.from_numpy(np.ascontiguousarray(self.inverse @ r.to_numpy()))


def _fill(coarse, columns):
    for k, column in enumerate(columns.T):
        coarse.column(k).from_numpy(np.ascontiguousarray(column))
    return columns.shape[1]


def _coarse(matrix, max_dim):
    return CoarseSpace(apply_A=_apply(matrix), make_field=_make_field, max_dim=max_dim)


@pytest.mark.unit
def test_the_coarse_space_is_the_a_orthogonal_projector_on_its_own_columns():
    """``Q A z = z`` for every column of ``Z`` -- the whole contract of ``E``."""
    matrix, _ = _well_conditioned()
    columns = np.random.default_rng(21).standard_normal((N, 4))
    coarse = _coarse(matrix, 4)
    count = _fill(coarse, columns)
    report = coarse.assemble(count)
    assert report["dimension"] == count
    assert report["numerical_rank"] == count
    assert report["kept"] == count
    assert report["symmetry_error"] < 1.0e-12

    apply_A = _apply(matrix)
    w, y = _make_field(), _make_field()
    for index in range(count):
        apply_A(w, coarse.column(index))
        coarse.apply(y, w)
        np.testing.assert_allclose(y.to_numpy(), columns[:, index], rtol=1.0e-10, atol=1.0e-10)
    assert coarse.work()["coarse_A_applications"] == count


@pytest.mark.unit
def test_dependent_columns_are_whitened_and_reported_in_the_numerical_rank():
    matrix, _ = _well_conditioned()
    columns = np.random.default_rng(23).standard_normal((N, 4))
    columns[:, 3] = columns[:, 0]  # an exact duplicate
    coarse = _coarse(matrix, 4)
    count = _fill(coarse, columns)
    report = coarse.assemble(count)

    assert count == 4
    assert report["numerical_rank"] == 3, report
    assert report["kept"] == 3, report

    # And the projector is still the A-orthogonal one onto the 3-D span.
    independent = columns[:, :3]
    apply_A = _apply(matrix)
    w, y = _make_field(), _make_field()
    for index in range(3):
        apply_A(w, coarse.column(index))
        coarse.apply(y, w)
        np.testing.assert_allclose(y.to_numpy(), independent[:, index], rtol=1.0e-9, atol=1.0e-9)


@pytest.mark.unit
def test_columns_of_unequal_energy_are_independent():
    """Nine decades between the energies of two orthogonal columns do not make them dependent."""
    matrix = np.diag(np.where(np.arange(N) == 0, 1.0e-9, 1.0))
    coarse = _coarse(matrix, 2)
    report = coarse.assemble(_fill(coarse, np.eye(N)[:, :2]))
    assert report["numerical_rank"] == report["kept"] == 2, report


@pytest.mark.unit
def test_the_hybrid_form_has_eigenvalue_one_on_the_coarse_space_and_additive_does_not():
    """``M A z = z`` exactly for ``z`` in ``range(Z)`` is what the extra ``A`` application buys; the additive form returns ``z + P A z`` instead."""
    matrix, _ = _well_conditioned()
    columns = np.random.default_rng(29).standard_normal((N, 4))
    apply_A = _apply(matrix)
    base = _ShiftedInverse(matrix)

    results = {}
    for form in ("hybrid", "additive"):
        coarse = _coarse(matrix, 4)
        count = _fill(coarse, columns)
        coarse.assemble(count)
        deflated = DeflatedPreconditioner(
            base.apply, apply_A=apply_A, coarse=coarse, make_field=_make_field, form=form
        )
        z_np = columns @ np.array([1.0, -2.0, 0.5, 3.0])
        rhs, out = _make_field(), _make_field()
        apply_A(rhs, _vector(z_np))
        deflated.apply(out, rhs)
        results[form] = out.to_numpy()
        assert deflated.work()["deflation_A_applications"] == (1 if form == "hybrid" else 0)

    z_np = columns @ np.array([1.0, -2.0, 0.5, 3.0])
    np.testing.assert_allclose(results["hybrid"], z_np, rtol=1.0e-10, atol=1.0e-10)
    departure = np.linalg.norm(results["additive"] - z_np) / np.linalg.norm(z_np)
    assert departure > 1.0e-3, (
        f"the additive form departed from z by only {departure:.3e} -- the "
        "fixture cannot tell the two compositions apart"
    )


def _vector(values):
    f = _make_field()
    f.from_numpy(np.ascontiguousarray(values))
    return f


@pytest.mark.unit
def test_a_coarse_space_that_is_not_ready_applies_the_base_preconditioner_exactly():
    matrix, _ = _well_conditioned()
    base = _ShiftedInverse(matrix)
    r = _vector(np.random.default_rng(31).standard_normal(N))
    want = _make_field()
    base.apply(want, r)

    for stand_down in (False, True):
        coarse = _coarse(matrix, 4)
        if stand_down:
            _fill(coarse, np.random.default_rng(32).standard_normal((N, 4)))
            coarse.assemble(4)
            assert coarse.disable() == {"dimension": 0, "disabled": True}
        assert not coarse.ready
        deflated = DeflatedPreconditioner(
            base.apply, apply_A=_apply(matrix), coarse=coarse, make_field=_make_field
        )
        got = _make_field()
        deflated.apply(got, r)
        assert np.array_equal(got.to_numpy(), want.to_numpy()), stand_down
        assert deflated.work()["deflation_A_applications"] == 0
    with pytest.raises(ValueError, match="no S"):
        _coarse(matrix, 4).apply(_make_field(), r)


@pytest.mark.unit
def test_the_ritz_builder_harvests_the_near_null_eigenspace():
    """The generic builder knows no physics, only ``v -> P(A v)``; what makes a short Arnoldi run resolve the bottom is the SEPARATION, not smallness."""
    matrix, eigenvectors = _banded()
    apply_A = _apply(matrix)
    base = _ShiftedInverse(matrix)
    scratch = _make_field()

    def operator(out, v):
        apply_A(scratch, v)
        base.apply(out, scratch)

    coarse = _coarse(matrix, 4)
    builder = RitzCoarseSpaceBuilder(apply_operator=operator, make_field=_make_field, steps=20)
    report = builder.build(coarse, 4)
    assert report["harvested"] == 4
    assert report["arnoldi_steps_used"] <= 20
    assert report["ritz_min"] < 1.0e-2 * report["ritz_max"], report

    harvested = np.stack([coarse.column(k).to_numpy() for k in range(4)], axis=1)
    basis, _ = np.linalg.qr(harvested)
    truth = eigenvectors[:, : len(SMALL)]
    residual = np.linalg.norm(truth - basis @ (basis.T @ truth), ord=2)
    assert residual < 1.0e-3, (
        f"largest principal-angle sine {residual:.3e}: the harvested columns "
        "do not span the near-null eigenspace"
    )
    coarse.assemble(4)  # and what it built is invertible on range(Z)


def _constrained():
    """``A = G C G`` in miniature: SPD on a "compatible" subspace, ZERO off it.

    Four of the 32 directions play the incompatible strain fields the Galerkin
    projector annihilates; the three near-null band modes live inside the
    compatible subspace, as the crack band's do. The preconditioner maps into
    the compatible subspace too, as ``Gamma0`` does.
    """
    basis, _ = np.linalg.qr(np.random.default_rng(11).standard_normal((N, N)))
    null = 4
    compat, incompat = basis[:, : N - null], basis[:, N - null :]
    w = np.concatenate([np.asarray(SMALL), np.linspace(1.0, 10.0, N - null - len(SMALL))])
    matrix = (compat * w) @ compat.T
    precond = (compat / (w + SHIFT)) @ compat.T
    return matrix, precond, compat, incompat


def _ritz_on_constrained(**safeguards):
    matrix, precond, compat, incompat = _constrained()
    scratch = _make_field()
    apply_A = _apply(matrix)

    def operator(out, v):
        apply_A(scratch, v)
        out.from_numpy(np.ascontiguousarray(precond @ scratch.to_numpy()))

    coarse = _coarse(matrix, 4)
    builder = RitzCoarseSpaceBuilder(
        apply_operator=operator,
        make_field=_make_field,
        steps=20,
        **safeguards,
    )
    report = builder.build(coarse, 4)
    harvested = np.stack([coarse.column(k).to_numpy() for k in range(report["harvested"])], axis=1)
    off_range = np.linalg.norm(incompat.T @ harvested, axis=0) / np.linalg.norm(harvested, axis=0)
    return coarse, report, harvested, compat, float(off_range.max())


@pytest.mark.unit
def test_a_raw_random_start_harvests_the_operators_exact_null_space():
    _coarse_space, _report, _harvested, _compat, off_range = _ritz_on_constrained(
        seed_through_operator=False, null_floor=0.0, polish=False
    )
    assert off_range > 0.5, off_range


@pytest.mark.unit
def test_seeding_alone_does_not_survive_rounding_on_a_clustered_spectrum():
    _coarse_space, _report, _harvested, _compat, off_range = _ritz_on_constrained(
        seed_through_operator=True, null_floor=0.0, polish=False
    )
    assert off_range > 0.5, off_range


@pytest.mark.unit
def test_the_default_builder_keeps_the_harvest_in_the_operators_range():
    coarse, report, harvested, compat, off_range = _ritz_on_constrained()
    assert report["seed_through_operator"] is True
    assert report["polished"] is True
    assert report["ritz_dropped_below_floor"] >= 1, report
    assert report["harvested"] == 4
    assert off_range < 1.0e-8, off_range
    basis, _ = np.linalg.qr(harvested)
    truth = compat[:, : len(SMALL)]
    residual = np.linalg.norm(truth - basis @ (basis.T @ truth), ord=2)
    assert residual < 1.0e-3, residual
    assembled = coarse.assemble(report["harvested"])
    assert assembled["kept"] == 4, assembled


def _gmres_iterations(matrix, precond, *, maxiter=400):
    layout = LayoutSpec(ndim=1, dims=(N,), kind="scalar")
    # restart = N: the full space, so neither arm is restarted and the
    # iteration counts compare a single Arnoldi run against a single one.
    solver = GMRESSolver(layout, restart=N)
    solver.set_operator(_apply(matrix))
    b, x = solver.build_field("b"), solver.build_field("x")
    solver.place_fields(b, x)
    solver.finalize()
    b.from_numpy(np.ascontiguousarray(np.random.default_rng(37).standard_normal(N)))
    info, iterations, _rnorm = solver.solve(
        b, x, rtol=1.0e-10, atol=1.0e-30, maxiter=maxiter, precond=precond
    )
    return info, iterations, x.to_numpy(), b.to_numpy()


@pytest.mark.unit
def test_hybrid_deflation_cuts_the_gmres_iteration_count():
    """The cost claim, on a converged solve at each end."""
    matrix, eigenvectors = _banded()
    base = _ShiftedInverse(matrix)
    bare_info, bare_iterations, bare_x, rhs = _gmres_iterations(matrix, base)
    assert bare_info == 0, bare_info

    coarse = _coarse(matrix, len(SMALL))
    _fill(coarse, eigenvectors[:, : len(SMALL)])
    coarse.assemble(len(SMALL))
    deflated = DeflatedPreconditioner(
        base.apply, apply_A=_apply(matrix), coarse=coarse, make_field=_make_field
    )
    info, iterations, x, _ = _gmres_iterations(matrix, deflated)

    assert info == 0, info
    assert iterations < bare_iterations, (bare_iterations, iterations)
    exact = np.linalg.solve(matrix, rhs)
    for label, solution in (("bare", bare_x), ("deflated", x)):
        residual = np.linalg.norm(matrix @ solution - rhs) / np.linalg.norm(rhs)
        assert residual < 1.0e-8, (label, residual)
    np.testing.assert_allclose(x, exact, rtol=1.0e-4, atol=1.0e-6)
