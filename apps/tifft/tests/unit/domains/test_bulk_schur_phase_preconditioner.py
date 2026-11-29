"""The outer Schur preconditioner's coefficient policy and operator wiring.

``P_D = diag(m~) + D_h* K_b D_h``. The two device seams it reads --
``_unfloored_diagonal_action`` and ``apply_gradient`` -- are covered where
they live; what is new here, and what these pin, is the policy on top of
them: that the unfloored diagonal is recovered exactly, that it is taken by
MAGNITUDE with a RELATIVE floor rather than the FISTA absolute one, and that
the assembled operator is the SPD thing the polynomial requires.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from tifft.domains.composite_bulk_pf_schur import BulkSchurPhasePreconditioner

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

DIMS = (6, 6, 6)


@pytest.fixture
def cpu_f64():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


@ti.data_oriented
class _FakeClosure:
    """``out = jac * v``: a pure per-voxel multiply, as the real one is."""

    def __init__(self, jac_values):
        self.jac = ti.field(ti.f64, shape=DIMS)
        self.jac.from_numpy(np.ascontiguousarray(jac_values))
        self.calls = 0

    @ti.kernel
    def _act(self, out: ti.template(), v: ti.template()):
        for I in ti.grouped(out):
            out[I] = self.jac[I] * v[I]

    def _unfloored_diagonal_action(self, d, drive, drive_derivative, v, out):
        self.calls += 1
        self._act(out, v)


@ti.data_oriented
class _FakeOperator:
    """A periodic 7-point Laplacian standing in for the gradient leg (PSD)."""

    @ti.kernel
    def apply_gradient(self, out: ti.template(), v: ti.template()):
        nx, ny, nz = ti.static(DIMS)
        for i, j, k in v:
            out[i, j, k] = 6.0 * v[i, j, k] - (
                v[(i + 1) % nx, j, k]
                + v[(i - 1 + nx) % nx, j, k]
                + v[i, (j + 1) % ny, k]
                + v[i, (j - 1 + ny) % ny, k]
                + v[i, j, (k + 1) % nz]
                + v[i, j, (k - 1 + nz) % nz]
            )


def _signed_diagonal(seed=2):
    """A diagonal that changes SIGN, which is the whole post-peak difficulty."""
    rng = np.random.default_rng(seed)
    jac = rng.normal(loc=4.0, scale=3.0, size=DIMS)
    jac.reshape(-1)[:40] = -np.abs(jac.reshape(-1)[:40])  # a softening band
    jac.reshape(-1)[40] = 0.0  # and one exact zero crossing
    return jac


def _build(relative_floor=1.0e-3, degree=12, jac=None):
    jac = _signed_diagonal() if jac is None else jac
    closure = _FakeClosure(jac)
    precond = BulkSchurPhasePreconditioner(
        closure,
        _FakeOperator(),
        DIMS,
        ti.f64,
        relative_floor=relative_floor,
        degree=degree,
    )
    d = ti.field(ti.f64, shape=DIMS)
    report = precond.refresh(d, d, d)
    return precond, closure, jac, report


def _field(values):
    f = ti.field(ti.f64, shape=DIMS)
    f.from_numpy(np.ascontiguousarray(values))
    return f


@pytest.mark.unit
def test_the_unfloored_diagonal_is_recovered_in_one_probe(cpu_f64):
    """One call with a ones field, because the action is a per-voxel multiply."""
    # relative_floor=0 isolates the PROBE from the floor policy, which the
    # next test covers: with no floor the mass must be |jac| to the last bit.
    precond, closure, jac, _ = _build(relative_floor=0.0)
    assert closure.calls == 1, f"{closure.calls} probes for a diagonal operator"
    np.testing.assert_array_equal(precond.mass.to_numpy(), np.abs(jac))


@pytest.mark.unit
def test_the_mass_is_magnitude_with_a_relative_floor_not_the_fista_floor(cpu_f64):
    """K_MASS_FLOOR is 1e-10 absolute; using it here is the bug this avoids.

    ``P_D^-1 (D - P_D)`` would then carry entries of order |D_loc|/1e-10 on
    precisely the softening voxels the route exists to represent.
    """
    jac = _signed_diagonal()
    precond, _closure, _jac, report = _build(relative_floor=1.0e-3, jac=jac)
    mass = precond.mass.to_numpy()
    peak = np.abs(jac).max()

    assert mass.min() == pytest.approx(1.0e-3 * peak, rel=1e-12)
    assert mass.max() == pytest.approx(peak, rel=1e-12)
    assert (mass > 0.0).all(), "the polynomial requires an SPD operator"
    # Entries comfortably above the floor keep their physical magnitude.
    big = np.abs(jac) > 1.0e-3 * peak
    np.testing.assert_allclose(mass[big], np.abs(jac)[big], rtol=1e-12)
    # 1e-10 * peak would be ~7 orders smaller than the relative floor here.
    assert mass.min() > 1.0e-6 * peak

    assert report["mass_signed_min"] < 0.0, "the fixture has no sign change to report"
    assert report["mass_negative_fraction"] > 0.0
    assert report["mass_peak"] == pytest.approx(peak, rel=1e-12)


@pytest.mark.unit
def test_the_assembled_operator_is_symmetric_and_positive(cpu_f64):
    """SPD is not decoration: the Chebyshev polynomial is invalid without it."""
    precond, _c, _j, _r = _build()
    rng = np.random.default_rng(9)
    x_np, y_np = rng.normal(size=DIMS), rng.normal(size=DIMS)
    x, y = _field(x_np), _field(y_np)
    px, py = ti.field(ti.f64, shape=DIMS), ti.field(ti.f64, shape=DIMS)
    precond.apply_P(px, x)
    precond.apply_P(py, y)

    left = float(np.sum(x_np * py.to_numpy()))
    right = float(np.sum(px.to_numpy() * y_np))
    assert abs(left - right) / abs(left) < 1.0e-12, "P_D is not symmetric"
    assert float(np.sum(x_np * px.to_numpy())) > 0.0, "P_D is not positive"


@pytest.mark.unit
def test_apply_P_is_the_mass_plus_the_gradient_leg(cpu_f64):
    precond, _c, _jac, _r = _build()
    rng = np.random.default_rng(15)
    v_np = rng.normal(size=DIMS)
    v, out, grad = _field(v_np), ti.field(ti.f64, shape=DIMS), ti.field(ti.f64, shape=DIMS)
    precond.apply_P(out, v)
    _FakeOperator().apply_gradient(grad, v)
    want = precond.mass.to_numpy() * v_np + grad.to_numpy()
    np.testing.assert_allclose(out.to_numpy(), want, rtol=1e-12, atol=0.0)


@pytest.mark.unit
def test_the_exposed_preconditioner_approximately_inverts_P_D(cpu_f64):
    """End to end: the object handed to ReducedSchurNewton does its job."""
    precond, _c, _j, _r = _build(degree=20)
    rng = np.random.default_rng(21)
    r_np = rng.normal(size=DIMS)
    r, z, pz = (_field(r_np), ti.field(ti.f64, shape=DIMS), ti.field(ti.f64, shape=DIMS))

    precond.preconditioner.apply(z, r)
    precond.apply_P(pz, z)
    relative = float(np.linalg.norm(pz.to_numpy() - r_np)) / float(np.linalg.norm(r_np))
    # The smoother band the library would otherwise use leaves ~0.7.
    assert relative < 0.3, (
        f"P_D M^-1 r left {relative:.3e} relative residual -- the exposed "
        "preconditioner is not approximating P_D^-1"
    )


# ---------------------------------------------------------------------------
# The spectral window, and the quasi-static scaling
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_the_refresh_report_carries_the_spectral_window(cpu_f64):
    """Every refresh records the window it built.

    An undershooting ``lambda_max`` makes the polynomial an amplifier with the
    wrong sign on the Nyquist-corner modes; ``checkerboard_ratio`` is 1 for a
    sane inverse and the driver refuses a run outside [0.5, 2].
    """
    precond, _c, _j, report = _build(degree=20)
    for key in ("lambda_max", "beta", "alpha", "checkerboard_ratio"):
        assert key in report, report
    assert report["beta"] == pytest.approx(1.1 * report["lambda_max"], rel=1e-12)
    assert 0.5 <= report["checkerboard_ratio"] <= 2.0, report
    for key in ("lambda_max", "beta", "alpha", "checkerboard_ratio"):
        assert precond.window[key] == report[key]
    assert precond.window["free_set_empty"] is False
    assert report["free_set_empty"] is False


@pytest.mark.unit
def test_the_estimate_knobs_reach_the_library_polynomial(cpu_f64):
    """An arm that asks for a longer estimate must get one."""
    closure = _FakeClosure(_signed_diagonal())
    precond = BulkSchurPhasePreconditioner(
        closure,
        _FakeOperator(),
        DIMS,
        ti.f64,
        degree=8,
        estimate_method="power",
        estimate_steps=12,
    )
    d = ti.field(ti.f64, shape=DIMS)
    report = precond.refresh(d, d, d)
    assert precond._inverse._chebyshev.estimate_method == "power"
    assert precond._inverse._chebyshev.estimate_steps == 12
    assert report["estimate_method"] == "power"
    assert report["estimate_steps"] == 12


@ti.data_oriented
class _FakeFrequencies:
    """The live phase symbol, as ``GOps.phase_frequency`` supplies it.

    ``D = i q`` with ``q`` the natural-ordering FFT wavenumber on a uniform
    grid -- the Standard scheme, which is what the ply1 runs configure.
    """

    def __init__(self, spacing):
        self.spacing = float(spacing)

    @ti.func
    def phase_frequency(self, x: ti.i32, y: ti.i32, z: ti.i32):
        real = ti.Vector([0.0, 0.0, 0.0])
        imag = ti.Vector([0.0, 0.0, 0.0])
        index = ti.Vector([x, y, z])
        for axis in ti.static(range(3)):
            n = ti.static(DIMS)[axis]
            wave = index[axis]
            if wave > n // 2:
                wave -= n
            imag[axis] = 2.0 * np.pi * wave / (n * self.spacing)
        return real, imag


@ti.data_oriented
class _FakeSimData:
    """The two seams the exact-diagonal scaling reads: the symbol and K_b."""

    def __init__(self, spacing=0.025, k_b=0.00195):
        self.Xis = ti.Vector.field(3, ti.f64, shape=DIMS)
        self.GOps = _FakeFrequencies(spacing)
        self._pf_bulk_k = ti.field(ti.f64, shape=DIMS)
        self._pf_bulk_k.fill(k_b)
        self.k_b = float(k_b)
        self.spacing = float(spacing)


@ti.data_oriented
class _FakeSpectralOperator:
    """The gradient leg as ``D* K_b D`` on the same symbol, via numpy FFT."""

    def __init__(self, sim_data):
        self.sim_data = sim_data
        q_sq = sum(
            np.meshgrid(
                *[(np.fft.fftfreq(n, d=sim_data.spacing) * 2.0 * np.pi) ** 2 for n in DIMS],
                indexing="ij",
            )
        )
        self._symbol = sim_data.k_b * q_sq

    def apply_gradient(self, out, v):
        out.from_numpy(
            np.ascontiguousarray(np.fft.ifftn(self._symbol * np.fft.fftn(v.to_numpy())).real)
        )


@pytest.mark.unit
def test_the_exact_diagonal_scaling_uses_the_live_symbol_and_moves_the_lower_edge(cpu_f64):
    """Quasi-static arms: the floored mass is not the right scaling.

    With ``eta = 0`` most voxels sit on the ``1e-3 * peak`` floor, so the
    scaling spans three decades. Scaling by the operator's exact diagonal
    instead collapses THAT contrast, and the lower edge is then the proved
    ``min m~/(m~ + K_b <|q|^2>)``, not 1. ``<|q|^2>`` is REDUCED from the live
    symbol, so a scheme or spacing change follows automatically instead of
    drifting from a pasted formula.

    What this does NOT do, and the test says so rather than pretending
    otherwise: collapse ``cond(B)``. The gradient leg annihilates the constant
    mode, so the bottom of the spectrum is the floored mass however the
    diagonal is scaled. The cure for a quasi-static P_D is the viscous mass, not this.
    """
    sim_data = _FakeSimData()
    operator = _FakeSpectralOperator(sim_data)
    # A quasi-static diagonal: almost everything on the floor.
    rng = np.random.default_rng(31)
    jac = np.where(rng.uniform(size=DIMS) < 0.9, 0.0, rng.uniform(0.1, 1.53, size=DIMS))
    jac.reshape(-1)[0] = 1.53
    closure = _FakeClosure(jac)
    precond = BulkSchurPhasePreconditioner(
        closure,
        operator,
        DIMS,
        ti.f64,
        degree=20,
        exact_diagonal_scaling=True,
    )
    d = ti.field(ti.f64, shape=DIMS)
    report = precond.refresh(d, d, d)

    # <|q|^2> reduced off the symbol, against its analytic value on this grid.
    q_sq = sum(
        np.meshgrid(
            *[(np.fft.fftfreq(n, d=sim_data.spacing) * 2.0 * np.pi) ** 2 for n in DIMS],
            indexing="ij",
        )
    )
    assert precond.mean_phase_symbol_sq == pytest.approx(float(q_sq.mean()), rel=1e-10)
    gradient_diagonal = sim_data.k_b * float(q_sq.mean())
    np.testing.assert_allclose(precond._gradient_diagonal.to_numpy(), gradient_diagonal, rtol=1e-10)
    np.testing.assert_allclose(
        precond._scaling.to_numpy(),
        precond.mass.to_numpy() + gradient_diagonal,
        rtol=1e-12,
    )

    mass = precond.mass.to_numpy()
    want_edge = float((mass / (mass + gradient_diagonal)).min())
    assert report["lower_edge"] == pytest.approx(want_edge, rel=1e-10)
    assert report["lower_edge"] < 1.0e-2, (
        "with a floored quasi-static mass the lower edge must be far below 1; "
        f"got {report['lower_edge']!r}"
    )
    assert report["exact_diagonal_scaling"] is True

    # The scaling's own contrast is what collapses: 1e3 -> ~1.
    contrast_floored = mass.max() / mass.min()
    contrast_exact = (mass + gradient_diagonal).max() / (mass + gradient_diagonal).min()
    assert contrast_floored > 100.0, contrast_floored
    assert contrast_exact < 2.0, contrast_exact

    # The window is honest about the rest: on a band this wide a degree-20
    # polynomial is a PARTIAL inverse (ratio well below 1), never an amplifier
    # (ratio >> 1, wrong sign), which is the failure the ratio exists to catch.
    assert 0.0 < report["checkerboard_ratio"] < 1.1, report


@pytest.mark.unit
def test_the_exact_diagonal_scaling_refuses_an_operator_without_the_symbol(cpu_f64):
    """Fail closed: a silently-wrong diagonal is a preconditioner nobody can debug."""
    closure = _FakeClosure(_signed_diagonal())
    precond = BulkSchurPhasePreconditioner(
        closure, _FakeOperator(), DIMS, ti.f64, degree=4, exact_diagonal_scaling=True
    )
    d = ti.field(ti.f64, shape=DIMS)
    with pytest.raises(TypeError, match="exact_diagonal_scaling"):
        precond.refresh(d, d, d)
