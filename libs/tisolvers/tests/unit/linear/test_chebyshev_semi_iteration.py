"""Chebyshev polynomial inverses: ``PreconditionedChebyshevSemiIteration`` and the masked N-D
scalar adapter ``MaskedScalarChebyshevInverse`` are fixed linear SPD maps whose error
against the true inverse falls with degree, with a bracketing lambda-max estimate and fail-
closed masks.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels in the
# module under test take ``ti.template()`` arguments.

import gc
import itertools
import os

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear.chebyshev_semi_iteration import (
    PreconditionedChebyshevSemiIteration,
    chebyshev_coefficients,
)
from tisolvers.linear.masked_chebyshev import MaskedScalarChebyshevInverse

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

N = 24


def _make_field():
    return ti.field(ti.f64, shape=(N,))


def _field(values):
    f = _make_field()
    f.from_numpy(np.ascontiguousarray(values))
    return f


def _spd(eigenvalues, seed=5):
    """A dense SPD matrix with EXACTLY the requested spectrum."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((N, N)))
    return (q * np.asarray(eigenvalues, dtype=float)) @ q.T


def _apply(matrix):
    def apply_A(out, v):
        out.from_numpy(np.ascontiguousarray(matrix @ v.to_numpy()))

    return apply_A


def _build(matrix, *, degree=8, lower_fraction=0.2, inflate=1.05, estimate_steps=200):
    return PreconditionedChebyshevSemiIteration(
        _apply(matrix),
        make_field=_make_field,
        degree=degree,
        lower_fraction=lower_fraction,
        inflate=inflate,
        estimate_steps=estimate_steps,
    )


# The spectrum every band test is built on: contained in [1, 4], so a window
# of [0.2 * 1.05 * 4, 1.05 * 4] = [0.84, 4.2] brackets it on both ends.
BAND_EIGENVALUES = np.linspace(1.0, 4.0, N)


@pytest.mark.unit
def test_chebyshev_coefficients_match_the_reference_recurrence():
    """``a_i``/``b_i`` are functions of the interval alone -- that is the whole reason this preconditioner is a FIXED linear operator."""
    for alpha, beta, degree in ((0.84, 4.2, 8), (1.0e-3, 7.5, 12), (2.0, 2.5, 1)):
        d = 0.5 * (beta + alpha)
        c = 0.5 * (beta - alpha)
        want = []
        a_prev = 0.0
        for i in range(degree):
            b = 0.0 if i == 0 else (c * a_prev * 0.5) ** 2
            a = 1.0 / d if i == 0 else 1.0 / (d - b / a_prev)
            want.append((a, b))
            a_prev = a
        got = chebyshev_coefficients(alpha, beta, degree)
        assert len(got) == degree
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1.0e-10, atol=0.0)


@pytest.mark.unit
def test_applying_before_estimating_refuses_instead_of_guessing_a_band():
    """No interval means no coefficients; running on a guessed one is the defect the class exists to avoid, so it must raise."""
    precond = _build(_spd(BAND_EIGENVALUES))
    z, r = _make_field(), _make_field()
    with pytest.raises(ValueError, match="no interval"):
        precond.apply(z, r)


@pytest.mark.unit
def test_the_semi_iteration_is_a_linear_map():
    """``z(a r1 + b r2) == a z(r1) + b z(r2)``, to round-off."""
    precond = _build(_spd(BAND_EIGENVALUES), degree=6)
    precond.estimate()
    rng = np.random.default_rng(11)
    a, b = 2.5, -0.75
    r1_np, r2_np = rng.standard_normal(N), rng.standard_normal(N)
    z1, z2, zm = _make_field(), _make_field(), _make_field()
    precond.apply(z1, _field(r1_np))
    precond.apply(z2, _field(r2_np))
    precond.apply(zm, _field(a * r1_np + b * r2_np))
    want = a * z1.to_numpy() + b * z2.to_numpy()
    np.testing.assert_allclose(zm.to_numpy(), want, rtol=1.0e-10, atol=1.0e-14)


@pytest.mark.unit
def test_degree_one_is_the_inner_preconditioner_scaled_by_two_over_alpha_plus_beta():
    """Degree 1 is ``(2/(alpha+beta)) M^-1 r`` -- a scaling of ``M^-1``, which GMRES cannot tell from ``M^-1`` itself."""
    matrix = _spd(BAND_EIGENVALUES)
    diagonal = np.diag(matrix).copy()

    def inner_apply(z, r):
        z.from_numpy(np.ascontiguousarray(r.to_numpy() / diagonal))

    precond = PreconditionedChebyshevSemiIteration(
        _apply(matrix),
        make_field=_make_field,
        inner_apply=inner_apply,
        degree=1,
        lower_fraction=0.2,
        inflate=1.05,
        estimate_steps=200,
    )
    precond.estimate()
    rng = np.random.default_rng(13)
    r_np = rng.standard_normal(N)
    z = _make_field()
    precond.apply(z, _field(r_np))
    want = (2.0 / (precond.alpha + precond.beta)) * (r_np / diagonal)
    np.testing.assert_allclose(z.to_numpy(), want, rtol=1.0e-10, atol=1.0e-14)


@pytest.mark.unit
def test_the_error_against_the_true_inverse_falls_monotonically_with_degree():
    matrix = _spd(BAND_EIGENVALUES)
    rng = np.random.default_rng(17)
    r_np = rng.standard_normal(N)
    exact = np.linalg.solve(matrix, r_np)

    errors = []
    for degree in (1, 2, 4, 8, 16):
        precond = _build(matrix, degree=degree)
        precond.estimate()
        assert precond.alpha <= BAND_EIGENVALUES.min(), (precond.alpha, precond.beta)
        assert precond.beta >= BAND_EIGENVALUES.max(), (precond.alpha, precond.beta)
        z = _make_field()
        precond.apply(z, _field(r_np))
        errors.append(float(np.linalg.norm(z.to_numpy() - exact) / np.linalg.norm(exact)))

    assert all(b < a for a, b in itertools.pairwise(errors)), errors
    assert errors[-1] < 1.0e-3, errors


@pytest.mark.unit
def test_the_estimate_brackets_lambda_max_and_reports_its_own_convergence():
    matrix = _spd(BAND_EIGENVALUES)
    diagonal = np.diag(matrix).copy()

    def inner_apply(z, r):
        z.from_numpy(np.ascontiguousarray(r.to_numpy() / diagonal))

    truth = float(np.abs(np.linalg.eigvals(np.diag(1.0 / diagonal) @ matrix)).max())
    precond = PreconditionedChebyshevSemiIteration(
        _apply(matrix),
        make_field=_make_field,
        inner_apply=inner_apply,
        degree=8,
        lower_fraction=0.2,
        inflate=1.05,
        estimate_steps=200,
    )
    report = precond.estimate()

    assert report["lambda_max"] == pytest.approx(truth, rel=1.0e-6)
    assert report["beta"] >= truth, (report["beta"], truth)
    assert report["beta"] == pytest.approx(1.05 * truth, rel=1.0e-6)
    assert report["alpha"] == pytest.approx(0.2 * report["beta"], rel=1.0e-12)
    assert report["band_condition"] == pytest.approx(1.0 / 0.2, rel=1.0e-12)
    assert report["estimate_steps_taken"] == 200
    assert report["estimate_relative_change"] is not None
    assert report["estimate_relative_change"] < 1.0e-6, report["estimate_relative_change"]
    assert len(report["estimate_history"]) == 200

    # A two-step estimate on the same operator has NOT converged, and the
    # report is what says so -- the number alone looks healthy either way.
    short = PreconditionedChebyshevSemiIteration(
        _apply(matrix),
        make_field=_make_field,
        inner_apply=inner_apply,
        degree=8,
        estimate_steps=2,
    )
    short_report = short.estimate()
    assert short_report["lambda_max"] < report["lambda_max"]
    assert short_report["estimate_relative_change"] > report["estimate_relative_change"]


@pytest.mark.unit
def test_work_counts_k_minus_one_operator_applications_and_k_inner_ones():
    """The cost claim, counted: degree ``k`` is ``k - 1`` applications of ``A`` and ``k`` of the inner preconditioner per application."""
    matrix = _spd(BAND_EIGENVALUES)
    degree, steps = 7, 12
    precond = _build(matrix, degree=degree, estimate_steps=steps)
    precond.estimate()

    after_estimate = precond.work()
    assert after_estimate["applications"] == 0
    assert after_estimate["A_applications"] == steps
    assert after_estimate["estimate_A_applications"] == steps
    # inner_apply is None here, so the identity still counts as an application
    assert after_estimate["inner_applications"] == steps

    z = _make_field()
    precond.apply(z, _field(np.ones(N)))
    work = precond.work()
    assert work["applications"] == 1
    assert work["A_applications"] - after_estimate["A_applications"] == degree - 1
    assert work["inner_applications"] - after_estimate["inner_applications"] == degree
    assert work["estimate_A_applications"] == steps

    precond.apply(z, _field(np.ones(N)))
    again = precond.work()
    assert again["applications"] == 2
    assert again["A_applications"] - work["A_applications"] == degree - 1
    assert again["inner_applications"] - work["inner_applications"] == degree


DIMS = (6, 6, 6)


MASS = 0.5


@pytest.fixture
def cpu_f64():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


def _periodic_laplacian(dims, mass):
    """7-point periodic Laplacian plus a mass term: symmetric positive definite."""
    nx, ny, nz = dims

    @ti.kernel
    def apply_op(out: ti.template(), v: ti.template()):
        for i, j, k in v:
            neighbours = (
                v[(i + 1) % nx, j, k]
                + v[(i - 1 + nx) % nx, j, k]
                + v[i, (j + 1) % ny, k]
                + v[i, (j - 1 + ny) % ny, k]
                + v[i, j, (k + 1) % nz]
                + v[i, j, (k - 1 + nz) % nz]
            )
            out[i, j, k] = (6.0 + mass) * v[i, j, k] - neighbours

    return apply_op


def _build_masked(degree=20, masked=False):
    diagonal = ti.field(ti.f64, shape=DIMS)
    diagonal.fill(6.0 + MASS)
    mask = None
    if masked:
        mask = ti.field(ti.f64, shape=DIMS)
        held = np.ones(DIMS)
        held[0, :, :] = 0.0
        held[:, 2, 3] = 0.0
        mask.from_numpy(held)
    precond = MaskedScalarChebyshevInverse(
        DIMS,
        _periodic_laplacian(DIMS, MASS),
        diagonal,
        free_mask=mask,
        degree=degree,
    )
    precond.assemble()
    return precond, mask


def _field_masked(values):
    f = ti.field(ti.f64, shape=DIMS)
    f.from_numpy(np.ascontiguousarray(values))
    return f


@pytest.mark.unit
def test_it_is_a_linear_map(cpu_f64):
    """M^-1(a r1 + b r2) == a M^-1 r1 + b M^-1 r2, to round-off."""
    precond, _ = _build_masked()
    rng = np.random.default_rng(3)
    a, b = 2.5, -0.75
    r1_np, r2_np = rng.normal(size=DIMS), rng.normal(size=DIMS)

    r1, r2, mixed = _field_masked(r1_np), _field_masked(r2_np), _field_masked(a * r1_np + b * r2_np)
    z1, z2, zm = (ti.field(ti.f64, shape=DIMS) for _ in range(3))

    precond.apply(z1, r1)
    precond.apply(z2, r2)
    precond.apply(zm, mixed)

    want = a * z1.to_numpy() + b * z2.to_numpy()
    got = zm.to_numpy()
    assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1.0e-12


@pytest.mark.unit
def test_it_is_symmetric(cpu_f64):
    """<x, M^-1 y> == <M^-1 x, y> -- required for MINRES/CG to stay valid."""
    precond, _ = _build_masked()
    rng = np.random.default_rng(5)
    x_np, y_np = rng.normal(size=DIMS), rng.normal(size=DIMS)
    x, y = _field_masked(x_np), _field_masked(y_np)
    mx, my = ti.field(ti.f64, shape=DIMS), ti.field(ti.f64, shape=DIMS)
    precond.apply(mx, x)
    precond.apply(my, y)
    left = float(np.sum(x_np * my.to_numpy()))
    right = float(np.sum(mx.to_numpy() * y_np))
    assert abs(left - right) / max(abs(left), 1.0e-30) < 1.0e-12


@pytest.mark.unit
def test_it_actually_approximates_the_inverse_and_improves_with_degree(cpu_f64):
    """Higher degree buys a closer inverse at a strictly linear price."""
    rng = np.random.default_rng(7)
    r_np = rng.normal(size=DIMS)
    operator = _periodic_laplacian(DIMS, MASS)

    residuals = {}
    for degree in (4, 20):
        precond, _ = _build_masked(degree=degree)
        r, z, az = (_field_masked(r_np), ti.field(ti.f64, shape=DIMS), ti.field(ti.f64, shape=DIMS))
        precond.apply(z, r)
        operator(az, z)
        residuals[degree] = float(np.linalg.norm(az.to_numpy() - r_np)) / float(
            np.linalg.norm(r_np)
        )

    assert residuals[20] < residuals[4], residuals
    assert residuals[20] < 0.5, (
        f"degree-20 polynomial left {residuals[20]:.3e} relative residual -- "
        "it is not approximating the inverse at all"
    )


@pytest.mark.unit
def test_the_free_mask_holds_the_constrained_entries_at_zero(cpu_f64):
    precond, mask = _build_masked(masked=True)
    rng = np.random.default_rng(11)
    r = _field_masked(rng.normal(size=DIMS))
    z = ti.field(ti.f64, shape=DIMS)
    precond.apply(z, r)
    held = mask.to_numpy() == 0.0
    assert held.any(), "the fixture pinned nothing -- the test proves nothing"
    assert np.max(np.abs(z.to_numpy()[held])) == 0.0, (
        "the preconditioner produced a correction on held entries"
    )


@pytest.mark.unit
def test_applying_before_assembling_fails_closed(cpu_f64):
    diagonal = ti.field(ti.f64, shape=DIMS)
    diagonal.fill(6.0 + MASS)
    precond = MaskedScalarChebyshevInverse(
        DIMS, _periodic_laplacian(DIMS, MASS), diagonal, degree=4
    )
    z, r = ti.field(ti.f64, shape=DIMS), ti.field(ti.f64, shape=DIMS)
    with pytest.raises(RuntimeError, match="assemble"):
        precond.apply(z, r)


@pytest.mark.unit
def test_the_flat_bridge_round_trips_every_entry(cpu_f64):
    """A wrong index map would silently permute the field, not raise."""
    precond, _ = _build_masked(degree=4)
    rng = np.random.default_rng(13)
    values = rng.normal(size=DIMS)
    nd = _field_masked(values)
    precond._flatten(precond._flat_in, nd)
    back = ti.field(ti.f64, shape=DIMS)
    precond._unflatten(back, precond._flat_in)
    np.testing.assert_array_equal(back.to_numpy(), values)
    # And the flat image is row-major, so it must match numpy's own ravel.
    np.testing.assert_array_equal(precond._flat_in.to_numpy(), values.ravel(order="C"))


# ---------------------------------------------------------------------------
# Targeting the whole spectrum instead of a smoother's band
# ---------------------------------------------------------------------------


def _mass_plus_laplacian(dims, mass_values):
    """``P = diag(m) + L`` with ``L`` the PSD periodic Laplacian.

    The scaled operator is then ``B = m^-1/2 P m^-1/2 = I + m^-1/2 L m^-1/2``,
    so ``B >= I`` with equality on ``L``'s null space (the constant mode).
    ``lambda_min(B)`` is exactly 1 -- verified numerically below by a dense
    eigendecomposition, not merely argued.
    """
    nx, ny, nz = dims
    mass = ti.field(ti.f64, shape=dims)
    mass.from_numpy(np.ascontiguousarray(mass_values))
    grad = ti.field(ti.f64, shape=dims)

    @ti.kernel
    def laplacian(out: ti.template(), v: ti.template()):
        for i, j, k in v:
            out[i, j, k] = 6.0 * v[i, j, k] - (
                v[(i + 1) % nx, j, k]
                + v[(i - 1 + nx) % nx, j, k]
                + v[i, (j + 1) % ny, k]
                + v[i, (j - 1 + ny) % ny, k]
                + v[i, j, (k + 1) % nz]
                + v[i, j, (k - 1 + nz) % nz]
            )

    @ti.kernel
    def combine(out: ti.template(), v: ti.template(), g: ti.template()):
        for I in ti.grouped(out):
            out[I] = mass[I] * v[I] + g[I]

    def apply_P(out, v):
        laplacian(grad, v)
        combine(out, v, grad)

    return apply_P, mass


@pytest.mark.unit
def test_a_known_lower_edge_beats_the_smoother_band_on_an_I_plus_psd_operator(cpu_f64):
    """``rho = 0.1`` is a SMOOTHER's band and is the wrong target here."""
    rng = np.random.default_rng(2)
    mass_values = np.abs(rng.normal(loc=4.0, scale=3.0, size=DIMS)) + 1.0e-2
    apply_P, mass = _mass_plus_laplacian(DIMS, mass_values)

    # The claim about lambda_min, checked rather than asserted.
    n = int(np.prod(DIMS))
    dense = np.zeros((n, n))
    unit, out = ti.field(ti.f64, shape=DIMS), ti.field(ti.f64, shape=DIMS)
    for column in range(n):
        basis = np.zeros(n)
        basis[column] = 1.0
        unit.from_numpy(np.ascontiguousarray(basis.reshape(DIMS)))
        apply_P(out, unit)
        dense[:, column] = out.to_numpy().ravel()
    scale = 1.0 / np.sqrt(mass_values.ravel())
    eigenvalues = np.linalg.eigvalsh((scale[:, None] * dense) * scale[None, :])
    assert eigenvalues.min() == pytest.approx(1.0, abs=1.0e-9), (
        f"lambda_min(B) = {eigenvalues.min()!r}, so lower_edge=1.0 would be "
        "ABOVE the true minimum -- which is the unsafe direction"
    )

    r_np = rng.normal(size=DIMS)
    residuals = {}
    for label, lower_edge in (("band", None), ("edge", 1.0)):
        precond = MaskedScalarChebyshevInverse(
            DIMS, apply_P, mass, degree=20, lower_edge=lower_edge
        )
        precond.assemble()
        r, z, pz = (_field_masked(r_np), ti.field(ti.f64, shape=DIMS), ti.field(ti.f64, shape=DIMS))
        precond.apply(z, r)
        apply_P(pz, z)
        residuals[label] = float(np.linalg.norm(pz.to_numpy() - r_np)) / float(np.linalg.norm(r_np))

    assert residuals["edge"] < 0.5 * residuals["band"], residuals


@pytest.mark.unit
def test_a_mask_that_moved_after_assemble_is_honoured_on_the_next_apply(cpu_f64):
    """Both transitions: entries freed after assemble get a correction, entries held after assemble get none."""
    precond, mask = _build_masked(masked=True)
    before = mask.to_numpy()
    freed = before == 0.0
    assert freed.any()
    # The moved mask: free everything that was held, hold a line that was free
    # (a whole plane would cut the x=0 plane the fixture holds).
    after = np.ones(DIMS)
    after[3, 4, :] = 0.0
    assert (freed & (after == 0.0)).sum() == 0, "no overlap, or the transitions blur"
    mask.from_numpy(after)

    rng = np.random.default_rng(5)
    r = _field_masked(rng.normal(size=DIMS))
    z = ti.field(ti.f64, shape=DIMS)
    precond.apply(z, r)
    z_h = z.to_numpy()

    assert np.max(np.abs(z_h[after == 0.0])) == 0.0, "newly held entries still corrected"
    assert np.min(np.abs(z_h[freed])) > 0.0, "newly freed entries received no correction"


# ---------------------------------------------------------------------------
# The spectral window: what the polynomial is evaluated ON
# ---------------------------------------------------------------------------

# A grid the SHIPPED estimate (3 cycles x 6 power steps, and an off-by-one that
# made that 5) could not do: 6x6x6 -- everything above used it -- lands within
# 1 % of lambda_max and hides the defect completely, because the eigenvalue
# density of a 3-D Laplacian only thins out at the top edge as the grid grows.
# On 32x32x8 with the spectral symbol the old schedule reaches est/true = 0.665
# (report) / 0.745 (this fixture's heterogeneous mass), inflate=1.1 does not
# cover that, and the degree-20 polynomial is then evaluated ~20 % OUTSIDE its
# band, where it grows like cosh(20 acosh x): it returns ~-1e5 times the true
# inverse on the Nyquist-corner modes.
BIG_DIMS = (32, 32, 8)


_SPACING = 0.025


_K_B = 0.00195


def _spectral_mass_plus_laplacian(dims, mass_values):
    """``P = diag(m) + K_b D* D`` with the STANDARD spectral symbol ``D = i q``.

    A numpy-FFT callback rather than a Taichi kernel, deliberately: this is the
    symbol the tifft phase operator applies (``SimData.PF_Grad_Form_Het``), and
    it is its spectrum -- flat, with a vanishing density at the top edge --
    that breaks a short power iteration. A 7-point Laplacian on the same grid
    does not (measured est/true 0.978), so it would not test anything.
    """
    q_sq = sum(
        np.meshgrid(
            *[(np.fft.fftfreq(n, d=_SPACING) * 2.0 * np.pi) ** 2 for n in dims], indexing="ij"
        )
    )
    mass = ti.field(ti.f64, shape=dims)
    mass.from_numpy(np.ascontiguousarray(mass_values))

    def apply_P_np(v):
        return mass_values * v + np.fft.ifftn(_K_B * q_sq * np.fft.fftn(v)).real

    def apply_P(out, v):
        out.from_numpy(np.ascontiguousarray(apply_P_np(v.to_numpy())))

    return apply_P, apply_P_np, mass


def _true_lambda_max(apply_P_np, mass_values, dims, iterations=400):
    """``lambda_max(m^-1/2 P m^-1/2)`` by a long power iteration."""
    scale = 1.0 / np.sqrt(mass_values)
    v = np.random.default_rng(3).standard_normal(dims)
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iterations):
        w = scale * apply_P_np(scale * v)
        lam = float(np.vdot(v, w))
        v = w / np.linalg.norm(w)
    return lam


@pytest.mark.unit
def test_the_estimate_brackets_lambda_max_on_a_grid_that_exposed_the_old_one(cpu_f64):
    """The default estimate must land within a few percent, and the window report must say so -- on a grid big enough for the defect to exist."""
    rng = np.random.default_rng(0)
    mass_values = 1.5 + 0.6 * np.abs(rng.standard_normal(BIG_DIMS))
    apply_P, apply_P_np, mass = _spectral_mass_plus_laplacian(BIG_DIMS, mass_values)
    truth = _true_lambda_max(apply_P_np, mass_values, BIG_DIMS)

    precond = MaskedScalarChebyshevInverse(BIG_DIMS, apply_P, mass, degree=20, lower_edge=1.0)
    precond.assemble()
    report = precond.window_report()

    assert report["lambda_max"] == pytest.approx(truth, rel=0.05), (
        f"estimate {report['lambda_max']!r} against true {truth!r} -- "
        "more than 5 % off is the failure this test exists for"
    )
    assert report["beta"] >= truth, (
        f"beta = {report['beta']!r} does not bracket lambda_max = {truth!r}: the "
        "polynomial is being evaluated outside its own band"
    )
    assert 0.9 <= report["checkerboard_ratio"] <= 1.1, report

    # And the grid IS discriminating: the shipped schedule fails both checks
    # here, so a future regression of the default cannot pass this file.
    old = MaskedScalarChebyshevInverse(
        BIG_DIMS, apply_P, mass, degree=20, lower_edge=1.0, power_steps=6
    )
    old.assemble()
    old_report = old.window_report()
    assert old_report["lambda_max"] < 0.9 * truth, old_report
    assert abs(old_report["checkerboard_ratio"]) > 100.0, (
        "the 3 x 6 power schedule is supposed to blow the window open here; "
        f"got {old_report!r} -- the fixture is no longer discriminating"
    )


@pytest.mark.unit
def test_the_estimate_length_is_a_constructor_parameter(cpu_f64):
    """A caller must be able to buy a tighter window, and to ask for either method by name."""
    rng = np.random.default_rng(0)
    mass_values = 1.5 + 0.6 * np.abs(rng.standard_normal(BIG_DIMS))
    apply_P, apply_P_np, mass = _spectral_mass_plus_laplacian(BIG_DIMS, mass_values)
    truth = _true_lambda_max(apply_P_np, mass_values, BIG_DIMS)

    estimates = {}
    for label, kwargs in (
        ("short", {"estimate_steps": 2}),
        ("default", {}),
        ("power", {"estimate_method": "power", "estimate_steps": 24}),
    ):
        precond = MaskedScalarChebyshevInverse(
            BIG_DIMS, apply_P, mass, degree=20, lower_edge=1.0, **kwargs
        )
        precond.assemble()
        estimates[label] = precond._chebyshev.lambda_max
        assert precond._chebyshev.estimate_steps == kwargs.get("estimate_steps", 20), (
            precond._chebyshev.estimate_steps
        )

    assert estimates["short"] < estimates["default"], estimates
    assert estimates["default"] == pytest.approx(truth, rel=0.05)
    assert estimates["power"] == pytest.approx(truth, rel=0.05)


@pytest.mark.unit
def test_the_polynomial_inverts_the_FREE_block_not_the_relaxed_one(cpu_f64):
    """``(A_FF)^-1``, held rows PINNED -- not ``(A^-1)_FF``, held rows relaxed."""
    rng = np.random.default_rng(17)
    mass_values = np.abs(rng.normal(loc=4.0, scale=3.0, size=DIMS)) + 1.0e-2
    apply_P, mass = _mass_plus_laplacian(DIMS, mass_values)
    held = (rng.uniform(size=DIMS) < 0.5).astype(np.float64)
    mask = ti.field(ti.f64, shape=DIMS)
    mask.from_numpy(np.ascontiguousarray(held))

    n = int(np.prod(DIMS))
    dense = np.zeros((n, n))
    unit, out = ti.field(ti.f64, shape=DIMS), ti.field(ti.f64, shape=DIMS)
    for column in range(n):
        basis = np.zeros(n)
        basis[column] = 1.0
        unit.from_numpy(np.ascontiguousarray(basis.reshape(DIMS)))
        apply_P(out, unit)
        dense[:, column] = out.to_numpy().ravel()

    free = held.ravel() > 0.0
    assert free.any() and (~free).any(), "the fixture holds nothing, or everything"
    r_np = rng.normal(size=DIMS) * held
    # (A_FF)^-1 r: the held rows PINNED (what a masked GMRES inverts).
    pinned = np.zeros(n)
    pinned[free] = np.linalg.solve(dense[np.ix_(free, free)], r_np.ravel()[free])
    # (A^-1)_FF r: the held rows RELAXED (what the input/output masking gives).
    relaxed = np.zeros(n)
    relaxed[free] = np.linalg.solve(dense, r_np.ravel())[free]
    difference = np.linalg.norm(pinned - relaxed) / np.linalg.norm(pinned)
    assert difference > 0.05, (
        f"the two inverses differ by only {difference:.1%} on this fixture -- "
        "it cannot tell them apart, so the test proves nothing"
    )

    # Degree high enough that the polynomial error is far below that gap.
    precond = MaskedScalarChebyshevInverse(
        DIMS, apply_P, mass, free_mask=mask, degree=60, lower_edge=1.0
    )
    precond.assemble()
    r, z = _field_masked(r_np), ti.field(ti.f64, shape=DIMS)
    precond.apply(z, r)
    got = z.to_numpy().ravel()

    to_pinned = np.linalg.norm(got - pinned) / np.linalg.norm(pinned)
    to_relaxed = np.linalg.norm(got - relaxed) / np.linalg.norm(relaxed)
    assert to_pinned < 0.25 * to_relaxed, (
        f"distance to (A_FF)^-1 r = {to_pinned:.3g}, to (A^-1)_FF r = "
        f"{to_relaxed:.3g}: the polynomial is still inverting the relaxed block"
    )
    assert np.max(np.abs(got[~free])) == 0.0, "a held entry received a correction"


@pytest.mark.unit
def test_an_empty_free_set_reports_itself_instead_of_nan(cpu_f64):
    """No free rows: the corner mode restricted to the free set is zero and there is no window to measure."""
    rng = np.random.default_rng(3)
    mass_values = 1.5 + 0.6 * np.abs(rng.standard_normal(DIMS))
    apply_P, _, mass = _spectral_mass_plus_laplacian(DIMS, mass_values)
    free = ti.field(ti.f64, shape=DIMS)
    free.fill(0.0)
    precond = MaskedScalarChebyshevInverse(
        DIMS, apply_P, mass, free_mask=free, degree=20, lower_edge=1.0
    )
    precond.assemble()
    report = precond.window_report()
    assert report["free_set_empty"] is True
    assert report["checkerboard_ratio"] is None
    assert report["corner_mode_norm2"] == 0.0
    assert report["lambda_max"] == pytest.approx(1.0, rel=1e-9)


def _checkerboard(dims):
    return np.where(np.indices(dims).sum(axis=0) % 2 == 0, 1.0, -1.0)


def _build_with_corner(corner_mode, masked):
    diagonal = ti.field(ti.f64, shape=DIMS)
    diagonal.fill(6.0 + MASS)
    mask = None
    if masked:
        mask = ti.field(ti.f64, shape=DIMS)
        held = np.ones(DIMS)
        held[0, :, :] = 0.0
        held[:, 2, 3] = 0.0
        mask.from_numpy(held)
    precond = MaskedScalarChebyshevInverse(
        DIMS,
        _periodic_laplacian(DIMS, MASS),
        diagonal,
        free_mask=mask,
        degree=12,
        corner_mode=corner_mode,
    )
    precond.assemble()
    return precond


def _assert_reports_agree(got, want):
    """Same keys; floats equal to round-off, everything else exactly.

    Each report comes from its own power-iteration estimate and atomic reductions, whose
    summation order (and multiply-add contraction) differs between builds on a GPU.
    """
    assert got.keys() == want.keys()
    for key, value in want.items():
        if isinstance(value, float):
            assert got[key] == pytest.approx(value, rel=1.0e-12, abs=0.0), key
        else:
            assert got[key] == value, key


@pytest.mark.unit
@pytest.mark.parametrize("masked", [False, True])
def test_a_caller_supplied_corner_mode_is_the_probe_the_window_is_measured_on(cpu_f64, masked):
    """``corner_mode=None`` keeps the built checkerboard; a supplied probe replaces it."""
    default = _build_with_corner(None, masked)
    report = default.window_report()
    # None is the pre-existing path: the report on the flat (-1)^(i+j+k) probe.
    flat = ti.field(ti.f64, shape=default.n)
    flat.from_numpy(_checkerboard(DIMS).reshape(-1))
    _assert_reports_agree(report, default._chebyshev.window_report(flat))
    assert report["checkerboard_ratio"] == pytest.approx(1.0, abs=0.5)

    same = _build_with_corner(_field_masked(_checkerboard(DIMS)), masked)
    _assert_reports_agree(same.window_report(), report)

    probe = _field_masked(np.random.default_rng(7).standard_normal(DIMS))
    other = _build_with_corner(probe, masked)
    other_report = other.window_report()
    assert other_report["corner_mode_norm2"] != report["corner_mode_norm2"]
    assert other_report["checkerboard_ratio"] != report["checkerboard_ratio"]
    # the field is read at every report, so an in-place refill is honoured
    probe.from_numpy(_checkerboard(DIMS))
    _assert_reports_agree(other.window_report(), report)
