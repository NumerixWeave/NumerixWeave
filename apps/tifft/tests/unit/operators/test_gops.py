"""``GOps``: the small-strain and finite-strain Green projectors, the wave-vector
fill they consume, and the spectral Laplacian ``Lap_F``.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernel annotations below.

import numpy as np
import pytest
import taichi as ti

from tifft.Operators.GOps import GOps

DIMS = (8, 8, 8)
DX = 0.1
SCHEMES = ["Standard", "Rotated", "FD", "Central"]
RECT = (0.25, 0.4, 0.89)


def _xi_fields(gops):
    xr = ti.Vector.field(4, dtype=ti.f64, shape=gops.dims)
    xi = ti.Vector.field(4, dtype=ti.f64, shape=gops.dims)
    gops.fill_Xi_complex(xr, xi)
    return xr, xi


def _projector(gops, *, finite=False):
    """Return ``apply(field)`` applying the voxel-wise projector to a complex (*dims, 3, 3) array."""
    xr, xi = _xi_fields(gops)
    out_r = ti.Matrix.field(3, 3, dtype=ti.f64, shape=gops.dims)
    out_i = ti.Matrix.field(3, 3, dtype=ti.f64, shape=gops.dims)

    @ti.kernel
    def run(Fr: ti.types.ndarray(), Fi: ti.types.ndarray()):
        for x, y, z in out_r:
            Br = ti.Matrix.zero(ti.f64, 3, 3)
            Bi = ti.Matrix.zero(ti.f64, 3, 3)
            for i, j in ti.static(ti.ndrange(3, 3)):
                Br[i, j] = Fr[x, y, z, i, j]
                Bi[i, j] = Fi[x, y, z, i, j]
            if ti.static(finite):
                out_r[x, y, z], out_i[x, y, z] = gops.Apply_Glocal2(
                    xr[x, y, z], xi[x, y, z], Br, Bi
                )
            else:
                out_r[x, y, z], out_i[x, y, z] = gops.Apply_Glocal(xr[x, y, z], xi[x, y, z], Br, Bi)

    def apply(field):
        field = np.asarray(field, dtype=np.complex128)
        run(np.ascontiguousarray(field.real), np.ascontiguousarray(field.imag))
        return out_r.to_numpy() + 1j * out_i.to_numpy()

    return apply


@pytest.mark.parametrize("freq_type", SCHEMES)
def test_fill_xi_masks_dc_and_stores_reciprocal_norms(freq_type):
    """DC carries xi = 0; elsewhere slot 3 holds 1/|xi|^2 (real) and |xi|^2 >= 0 (imag)."""
    gops = GOps(DIMS, 2, DX, freq=freq_type, ndim=3, default_fp=ti.f64)
    xr, xi = (f.to_numpy() for f in _xi_fields(gops))
    assert np.all(xr[0, 0, 0, :3] == 0.0) and np.all(xi[0, 0, 0, :3] == 0.0)
    norm_sq = xi[..., 3]
    assert np.all(norm_sq >= -1e-14)
    live = norm_sq > 1e-14
    assert live.sum() > 0
    np.testing.assert_allclose(xr[..., 3][live] * norm_sq[live], 1.0, atol=1e-10)


@pytest.mark.parametrize("dims", [(8, 8, 16), (7, 5, 9)])
def test_fill_xi_is_hermitian_on_anisotropic_grids(dims):
    gops = GOps(dims, nphases=2, dx=(0.25, 0.25, 0.89), freq="Standard", default_fp=ti.f64)
    _, xi = _xi_fields(gops)
    for k in (1, 2):
        plus = xi[k, 0, 0]
        minus = xi[dims[0] - k, 0, 0]
        np.testing.assert_allclose(
            [plus[0], plus[1], plus[2]], [-minus[0], -minus[1], -minus[2]], atol=1e-12
        )
        assert plus[3] == pytest.approx(minus[3], rel=1e-12)


@pytest.mark.parametrize(
    ("freq_type", "dims", "spacing"),
    [(s, DIMS, DX) for s in SCHEMES] + [("Rotated", (7, 9, 11), RECT)],
)
def test_small_strain_projector_is_idempotent(freq_type, dims, spacing):
    gops = GOps(dims, 2, spacing, freq=freq_type, ndim=3, default_fp=ti.f64)
    apply = _projector(gops)
    rng = np.random.default_rng(42)
    B = rng.standard_normal((*dims, 3, 3))
    B = 0.5 * (B + B.swapaxes(-1, -2))
    once = apply(B)
    np.testing.assert_allclose(apply(once), once, atol=1e-10)


def test_rotated_rectangular_compatible_mode_is_a_fixed_point():
    """A compatible gradient mode ``a (x) D`` is unchanged by the Rotated projector."""
    dims = (7, 9, 11)
    mode = (1, 2, 3)
    gops = GOps(dims, 2, RECT, freq="Rotated", ndim=3, default_fp=ti.f64)
    xr, xi = (f.to_numpy() for f in _xi_fields(gops))
    direction = xr[mode][:3] + 1j * xi[mode][:3]
    field = np.zeros((*dims, 3, 3), dtype=np.complex128)
    field[mode] = np.outer([0.3, -0.7, 1.1], direction)
    out = _projector(gops)(field)
    np.testing.assert_allclose(out[mode], field[mode], atol=1e-10)


@pytest.mark.parametrize("nyquist", ["component", "plane"])
def test_rotated_rectangular_nyquist_is_finite_and_obeys_convention(nyquist):
    dims = (8, 10, 12)
    gops = GOps(dims, nphases=2, dx=RECT, freq="Rotated", default_fp=ti.f64, nyquist=nyquist)
    xr, xi = (f.to_numpy() for f in _xi_fields(gops))
    assert np.all(np.isfinite(xr)) and np.all(np.isfinite(xi))
    hx = dims[0] // 2
    if nyquist == "plane":
        assert np.all(xr[hx, :, :, :3] == 0.0) and np.all(xi[hx, :, :, :3] == 0.0)
    else:
        assert np.any(np.abs(xr[hx, 1, 1, :3]) + np.abs(xi[hx, 1, 1, :3]) > 0.0)


def test_rotated_projected_spd_quadratic_form_is_positive():
    """For a homogeneous positive stiffness, ``<G eps, G C eps>`` is real and positive."""
    dims = (7, 8, 9)
    gops = GOps(dims, 2, RECT, freq="Rotated", default_fp=ti.f64)
    apply = _projector(gops)
    rng = np.random.default_rng(41)
    eps = apply(rng.standard_normal((*dims, 3, 3)) + 1j * rng.standard_normal((*dims, 3, 3)))
    moduli = np.array([[2.0, 1.3, 1.7], [1.3, 2.4, 1.1], [1.7, 1.1, 2.8]])
    quadratic = np.vdot(eps, apply(eps * moduli))
    assert abs(quadratic.imag) < 1e-10
    assert quadratic.real > 1e-10


@pytest.mark.parametrize("dims", [(8, 10, 12), (7, 9, 11)])
def test_rotated_projection_keeps_real_fields_real(dims):
    gops = GOps(dims, 2, RECT, freq="Rotated", default_fp=ti.f64)
    physical = np.random.default_rng(91).standard_normal((*dims, 3, 3))
    projected = _projector(gops)(np.fft.fftn(physical, axes=(0, 1, 2)))
    recovered = np.fft.ifftn(projected, axes=(0, 1, 2))
    assert np.all(np.isfinite(recovered))
    assert np.max(np.abs(recovered.imag)) < 1e-10


def test_formulation_selects_the_projector():
    gops_ss = GOps(DIMS, 2, DX, freq="Rotated", ndim=3, default_fp=ti.f64)
    assert gops_ss.formulation == "small_strain"
    assert gops_ss.apply_green == gops_ss.Apply_Glocal
    gops_fs = GOps(DIMS, 2, DX, freq="Rotated", default_fp=ti.f64, formulation="finite_strain")
    assert gops_fs.apply_green == gops_fs.Apply_Glocal2


def test_invalid_formulation_rejected():
    with pytest.raises(ValueError, match="formulation"):
        GOps(DIMS, 2, DX, freq="Standard", ndim=3, default_fp=ti.f64, formulation="big_strain")


@pytest.mark.parametrize("freq_type", SCHEMES)
def test_finite_strain_projector_is_the_conjugated_goose_form(freq_type):
    """``Apply_Glocal2`` is ``G_ijlm = delta_im xi_j conj(xi_l) / |xi|^2`` on the full 9-component F.

    It matches that form built from the stored wave vectors (DC annihilated),
    is idempotent on a complex non-symmetric F, distinguishes F from F^T, and
    on the complex schemes differs from the non-idempotent no-conjugate form.
    On Standard/Central it reduces to the real-q GooseFFT outer product.
    """
    gops = GOps(DIMS, 2, DX, freq=freq_type, default_fp=ti.f64, formulation="finite_strain")
    xr, xi = (f.to_numpy() for f in _xi_fields(gops))
    xi_vec = xr[..., :3] + 1j * xi[..., :3]
    inv = xr[..., 3]
    apply = _projector(gops, finite=True)

    def analytic(F, conj=True):
        leg = np.conj(xi_vec) if conj else xi_vec
        R = np.einsum("...l,...il->...i", leg, F)
        return inv[..., None, None] * xi_vec[..., None, :] * R[..., :, None]

    rng = np.random.default_rng(99)
    F = rng.standard_normal((*DIMS, 3, 3)) + 1j * rng.standard_normal((*DIMS, 3, 3))
    F[..., :, :] += np.outer([2.0, -1.0, 0.5], [0.0, 3.0, -2.0])

    got = apply(F)
    np.testing.assert_allclose(got, analytic(F), rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(got[0, 0, 0])) < 1e-14
    np.testing.assert_allclose(apply(got), got, atol=1e-10)

    if freq_type in ("Rotated", "FD"):
        noconj = analytic(F, conj=False)
        assert not np.allclose(got, noconj, rtol=1e-6, atol=1e-9)
        assert np.max(np.abs(analytic(noconj, conj=False) - noconj)) > 1e-6
    else:
        F_real = F.real.copy()
        got_real = apply(F_real)
        q = xi[..., :3]
        Rq = np.einsum("...l,...il->...i", q, F_real)
        T_realq = inv[..., None, None] * q[..., None, :] * Rq[..., :, None]
        np.testing.assert_allclose(got_real.real, T_realq, rtol=1e-10, atol=1e-12)
        assert np.max(np.abs(got_real.imag)) < 1e-12

    F_asym = np.zeros((*DIMS, 3, 3), dtype=np.complex128)
    F_asym[..., 0, 1] = 1.0
    out_asym = apply(F_asym)
    out_asym_T = apply(np.swapaxes(F_asym, -1, -2))
    assert np.max(np.abs(out_asym - out_asym_T)) > 1e-6


def test_lap_f_is_real_and_equals_the_phase_symbol_norm():
    gops = GOps(DIMS, 2, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    imag_err = ti.field(dtype=ti.f64, shape=())
    norm_err = ti.field(dtype=ti.f64, shape=())

    @ti.kernel
    def compare():
        for x, y, z in ti.ndrange(*DIMS):
            if x == 0 and y == 0 and z == 0:
                continue
            lap_r, lap_i = gops.Lap_F(x, y, z)
            D_r, D_i = gops.Freq.xi2(x, y, z)
            norm_sq = D_r.dot(D_r) + D_i.dot(D_i)
            ti.atomic_max(imag_err[None], ti.abs(lap_i))
            ti.atomic_max(norm_err[None], ti.abs(lap_r - norm_sq) / ti.max(norm_sq, 1.0))

    compare()
    assert imag_err[None] < 1e-10
    assert norm_err[None] < 1e-10


def test_zero_guard_is_dtype_aware_and_masks_the_f32_nyquist_residue():
    """f64 keeps the legacy 1e-14 guard; the f32 guard exceeds the f32 cos(pi/2) residue."""
    h = 1.0 / 8.0
    g64 = GOps(DIMS, 1, h, freq="Rotated", Lap_freq="Standard", nyquist="native")
    assert g64.zero_guard == GOps._ZERO_GUARD_LEGACY

    probe = GOps.__new__(GOps)
    probe.default_fp = ti.f32
    probe.Freq = g64.Freq
    guard32 = GOps._dtype_zero_guard(probe)
    assert guard32 > GOps._ZERO_GUARD_LEGACY

    theta = np.float32(np.pi / 2.0)
    residue_component = np.float32(2.0 / h) * np.abs(np.cos(theta, dtype=np.float32))
    residue_sq = float(2.0 * residue_component**2)
    assert residue_sq > GOps._ZERO_GUARD_LEGACY, "premise: legacy guard misses it"
    assert guard32 > residue_sq


@pytest.mark.parametrize(
    ("lap_freq", "phase_symbol"), [("Standard", "xi_F"), (None, "xi_F"), ("FD", "xi_FD")]
)
def test_phase_symbol_is_selected_independently_of_the_mechanical_one(lap_freq, phase_symbol):
    """Rotated mechanics keeps its symbol; every phase callback derives from ``xi2``."""
    kwargs = {} if lap_freq is None else {"Lap_freq": lap_freq}
    gops = GOps(
        dims=(7, 5, 9), nphases=1, dx=(0.25, 0.4, 0.89), freq="Rotated", default_fp=ti.f64, **kwargs
    )
    if lap_freq is None:
        assert gops.laplacian_scheme == "Standard"
    assert gops.mechanical_frequency.__name__ == "xi_Rotated"
    assert gops.Freq.xi2.__name__ == phase_symbol
    assert gops.Freq.get_phase_frequency.__name__ == phase_symbol
    assert gops.Freq.phase_frequency.__name__ == phase_symbol
    assert gops.phase_frequency.__name__ == phase_symbol
    assert gops.phase_gradient_frequency.__name__ == phase_symbol


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("scheme", "nyquist"),
    [(s, "component") for s in SCHEMES]
    + [(s, "plane") for s in SCHEMES]
    + [("FD", "native"), ("Rotated", "native")],
)
@pytest.mark.parametrize("finite", [False, True])
def test_cufft_packed_projector_matches_full_spectrum(require_cufft, scheme, nyquist, finite):
    """Compare the packed Hermitian projector with the full-spectrum reference."""
    from types import SimpleNamespace

    from tifft.Math.cufft_fields import MechanicalFieldProjector

    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    dims = (5, 6, 4)
    gops = GOps(
        dims,
        1,
        RECT,
        freq=scheme,
        ndim=3,
        default_fp=ti.f64,
        nyquist=nyquist,
        formulation="finite_strain" if finite else "small_strain",
    )
    xr, xi = _xi_fields(gops)
    oracle = _projector(gops, finite=finite)
    physical = np.random.default_rng(130).normal(size=(*dims, 3, 3))
    if not finite:
        physical = 0.5 * (physical + physical.swapaxes(-1, -2))
    full = np.fft.ifftn(oracle(np.fft.fftn(physical, axes=(0, 1, 2))), axes=(0, 1, 2))
    np.testing.assert_allclose(full.imag, 0, atol=2e-12)

    sd = SimpleNamespace(dims=dims, Xis=xr, Xis_imag=xi, GOps=gops, xi_flag=False)
    result = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    p = MechanicalFieldProjector(sd)
    try:
        p.stress.from_numpy(physical)
        p.apply(result)
        np.testing.assert_allclose(result.to_numpy(), full.real, rtol=2e-12, atol=2e-12)
    finally:
        p.close()
