"""``Frequencies``: wavenumbers, the four derivative symbols, the even-grid
Nyquist conventions, and the complex-algebra helpers, on cubic and
rectangular voxels.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernel annotations below.

import numpy as np
import pytest
import taichi as ti

from tifft.Operators.Frequencies import Frequencies
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import FFTSolverConfig

ANISO = (0.25, 0.25, 0.89)
RECT = (0.25, 0.4, 0.89)


def _q_kernel(freq):
    @ti.kernel
    def q_at(i: ti.i32, j: ti.i32, k: ti.i32) -> ti.types.vector(3, ti.f64):
        return freq.get_q(i, j, k)

    return q_at


def _rotated_kernel(freq):
    @ti.kernel
    def rotated_at(i: ti.i32, j: ti.i32, k: ti.i32) -> ti.types.vector(6, ti.f64):
        xr, xim = freq.xi_Rotated(i, j, k)
        return ti.Vector([xr[0], xr[1], xr[2], xim[0], xim[1], xim[2]])

    def complex_at(*index):
        split = np.asarray(rotated_at(*index))
        return split[:3] + 1j * split[3:]

    return complex_at


def _axis_wavenumber(N: int, dx: float) -> np.ndarray:
    """``2*pi*fftfreq(N, dx)`` with the even-N Nyquist bin pinned to 0."""
    q = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    if N % 2 == 0:
        q[N // 2] = 0.0
    return q


def _symbol_fields(dims, nyquist, freq="Rotated"):
    """(Xi_real, Xi_imag) as numpy arrays of shape dims + (4,)."""
    g = GOps(dims=dims, nphases=1, dx=1.0, freq=freq, Lap_freq="Standard", nyquist=nyquist)
    Xr = ti.Vector.field(4, ti.f64, shape=dims)
    Xi = ti.Vector.field(4, ti.f64, shape=dims)
    g.fill_Xi_complex(Xr, Xi)
    return Xr.to_numpy(), Xi.to_numpy()


def _conjugate_partner(a):
    """``a[(-i) % N, (-j) % N, (-k) % N]`` for a field of shape (N, N, N, ...)."""
    out = a
    for axis in range(3):
        n = a.shape[axis]
        out = np.take(out, (-np.arange(n)) % n, axis=axis)
    return out


# --------------------------------------------------------------------------
# construction and the complex helpers
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"freq": "InvalidScheme"}, "Unknown frequency scheme 'InvalidScheme'"),
        ({"freq": "Standard", "freq2": "invalid"}, "Unknown frequency scheme 'invalid'"),
    ],
)
def test_unknown_scheme_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Frequencies((4, 4, 4), 1, 1.0, **kwargs)


def test_complex_helpers_match_numpy():
    freq = Frequencies((4, 4, 4), 1, 1.0, freq="Standard", default_fp=ti.f64)
    a = np.array([1.0, 2.0, 3.0]) + 1j * np.array([4.0, 5.0, 6.0])
    b = np.array([0.5, -1.0, 2.0]) + 1j * np.array([1.5, 0.25, -3.0])

    @ti.kernel
    def run(
        ar: ti.types.ndarray(),
        ai: ti.types.ndarray(),
        br: ti.types.ndarray(),
        bi: ti.types.ndarray(),
    ) -> ti.types.vector(7, ti.f64):
        Ar = ti.Vector([ar[0], ar[1], ar[2]])
        Ai = ti.Vector([ai[0], ai[1], ai[2]])
        Br = ti.Vector([br[0], br[1], br[2]])
        Bi = ti.Vector([bi[0], bi[1], bi[2]])
        n2 = freq.complex_normalize(Ar, Ai)
        dr, di = freq.complex_dot(Ar, Ai, Br, Bi)
        cr, ci = freq.complex_dot_conj(Ar, Ai, Br, Bi)
        mr, mi = freq.Complex_mult(2.0, 3.0, 4.0, 5.0)
        return ti.Vector([n2, dr, di, cr, ci, mr, mi])

    got = np.asarray(run(a.real.copy(), a.imag.copy(), b.real.copy(), b.imag.copy()))
    dot = np.sum(a * b)
    dot_conj = np.sum(a * np.conj(b))
    np.testing.assert_allclose(got[0], np.vdot(a, a).real, rtol=1e-12)
    np.testing.assert_allclose(got[1:3], [dot.real, dot.imag], rtol=1e-12)
    np.testing.assert_allclose(got[3:5], [dot_conj.real, dot_conj.imag], rtol=1e-12)
    np.testing.assert_allclose(got[5:7], [-7.0, 22.0], rtol=1e-12)


@pytest.mark.parametrize("scheme", ["Rotated", "FD", "Central"])
def test_complex_dot_conj_of_a_symbol_with_itself_is_real(scheme):
    dims = (8, 8, 8)
    freq = Frequencies(dims, 2, 1.0, freq=scheme, freq2=scheme, ndim=3, default_fp=ti.f64)
    max_imag = ti.field(dtype=ti.f64, shape=())

    @ti.kernel
    def compute_max_imag():
        for x, y, z in ti.ndrange(dims[0], dims[1], dims[2]):
            if x == 0 and y == 0 and z == 0:
                continue
            D_r, D_i = freq.xi2(x, y, z)
            _, lap_i = freq.complex_dot_conj(D_r, D_i, D_r, D_i)
            ti.atomic_max(max_imag[None], ti.abs(lap_i))

    compute_max_imag()
    assert max_imag[None] < 1e-10


# --------------------------------------------------------------------------
# wavenumbers on cubic and anisotropic grids
# --------------------------------------------------------------------------
@pytest.mark.parametrize("dims", [(8, 8, 16), (7, 5, 9)])
def test_get_q_matches_numpy_fftfreq_per_axis(dims):
    """get_q == 2*pi*w_i/(N_i*dx_i) axis by axis, on even and odd grids."""
    freq = Frequencies(dims, nphases=2, dx=ANISO, freq="Standard", ndim=3, default_fp=ti.f64)
    q_at = _q_kernel(freq)
    ref = [_axis_wavenumber(n, h) for n, h in zip(dims, ANISO)]
    for i in range(dims[0]):
        for j in (0, dims[1] // 2, dims[1] - 1):
            for k in (0, 1, dims[2] // 2, dims[2] - 1):
                expected = np.array([ref[0][i], ref[1][j], ref[2][k]])
                np.testing.assert_allclose(np.asarray(q_at(i, j, k)), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("dims", [(8, 8, 16), (7, 5, 9)])
def test_get_q_is_antisymmetric_on_anisotropic_grids(dims):
    freq = Frequencies(dims, nphases=2, dx=ANISO, freq="Standard", ndim=3, default_fp=ti.f64)
    q_at = _q_kernel(freq)
    for k in (1, 2):
        for axis in range(3):
            plus = [0, 0, 0]
            minus = [0, 0, 0]
            plus[axis] = k
            minus[axis] = dims[axis] - k
            np.testing.assert_allclose(q_at(*plus), -np.asarray(q_at(*minus)), atol=1e-12)


def test_scalar_dx_bit_identical_to_closed_form():
    """Scalar dx reproduces ``2*pi*w/(N*dx)`` bit-for-bit (same operand order)."""
    dims = (8, 8, 8)
    dx = 0.37
    freq = Frequencies(dims, nphases=2, dx=dx, freq="Standard", ndim=3, default_fp=ti.f64)
    assert (freq.dx, freq.dy, freq.dz, freq.anisotropic) == (dx, dx, dx, False)
    q_at = _q_kernel(freq)

    def component(w: int, N: int) -> float:
        half = N // 2
        q_int = float(w - N) if w > half else float(w)
        if N % 2 == 0 and w == half:
            q_int = 0.0
        return 2.0 * np.pi * q_int / (N * dx)

    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                expected = [component(i, dims[0]), component(j, dims[1]), component(k, dims[2])]
                assert np.array_equal(np.asarray(q_at(i, j, k)), expected)


@pytest.mark.parametrize("scheme", ["Standard", "Rotated"])
def test_scalar_and_uniform_tuple_dx_are_bit_identical(scheme):
    dims = (8, 8, 8)
    freq_scalar = Frequencies(dims, nphases=2, dx=0.37, freq=scheme, default_fp=ti.f64)
    freq_tuple = Frequencies(dims, nphases=2, dx=(0.37, 0.37, 0.37), freq=scheme, default_fp=ti.f64)
    assert freq_scalar.dx == freq_tuple.dx
    assert freq_tuple.anisotropic is False

    @ti.kernel
    def symbol_at(f: ti.template(), i: ti.i32, j: ti.i32, k: ti.i32) -> ti.types.vector(9, ti.f64):
        q = f.get_q(i, j, k)
        xr, xim = f.get_freq(i, j, k)
        return ti.Vector([q[0], q[1], q[2], xr[0], xr[1], xr[2], xim[0], xim[1], xim[2]])

    for idx in [(0, 0, 0), (1, 2, 3), (2, 3, 4), (4, 4, 4), (7, 6, 5)]:
        assert np.array_equal(symbol_at(freq_scalar, *idx), symbol_at(freq_tuple, *idx))


# --------------------------------------------------------------------------
# derivative symbols
# --------------------------------------------------------------------------
def test_standard_and_central_symbols_are_purely_imaginary():
    """``xi_F = i q`` (DC and Nyquist included); ``xi_Central`` has no real part."""
    freq = Frequencies((8, 8, 8), 2, 0.1, freq="Standard", ndim=3, default_fp=ti.f64)

    @ti.kernel
    def parts(i: ti.i32, j: ti.i32, k: ti.i32) -> ti.types.vector(9, ti.f64):
        fr, fi = freq.xi_F(i, j, k)
        cr, _ = freq.xi_Central(i, j, k)
        q = freq.get_q(i, j, k)
        return ti.Vector([fr.norm(), cr.norm(), fi[0], fi[1], fi[2], q[0], q[1], q[2], 0.0])

    for idx in [(0, 0, 0), (2, 3, 4), (4, 4, 4), (1, 5, 4)]:
        got = np.asarray(parts(*idx))
        assert got[0] < 1e-14 and got[1] < 1e-14
        np.testing.assert_array_equal(got[2:5], got[5:8])


def test_fd_central_per_axis_phase_matches_analytic():
    """xi_FD / xi_Central use each axis's own dx_i in the phase and the 1/dx_i scale."""
    dims = (8, 8, 16)
    freq_fd = Frequencies(dims, nphases=2, dx=ANISO, freq="FD", ndim=3, default_fp=ti.f64)
    freq_c = Frequencies(dims, nphases=2, dx=ANISO, freq="Central", ndim=3, default_fp=ti.f64)

    @ti.kernel
    def fd_at(i: ti.i32, j: ti.i32, k: ti.i32) -> ti.types.vector(6, ti.f64):
        xr, xim = freq_fd.xi_FD(i, j, k)
        return ti.Vector([xr[0], xr[1], xr[2], xim[0], xim[1], xim[2]])

    @ti.kernel
    def c_at(i: ti.i32, j: ti.i32, k: ti.i32) -> ti.types.vector(3, ti.f64):
        _, xim = freq_c.xi_Central(i, j, k)
        return xim

    i, j, k = 1, 2, 3
    dx_ref = np.array(ANISO)
    q_ref = 2.0 * np.pi * np.array([i, j, k]) / (np.array(dims) * dx_ref)
    p_ref = q_ref * dx_ref
    fd = np.asarray(fd_at(i, j, k))
    np.testing.assert_allclose(fd[:3], (np.cos(p_ref) - 1.0) / dx_ref, atol=1e-12)
    np.testing.assert_allclose(fd[3:], np.sin(p_ref) / dx_ref, atol=1e-12)
    np.testing.assert_allclose(np.asarray(c_at(i, j, k)), np.sin(p_ref) / dx_ref, atol=1e-12)


def _rotated_rectangular_reference(q, spacing):
    """Independent full complex rectangular-face Willot symbol."""
    theta = np.asarray(q) * np.asarray(spacing)
    phase = np.exp(0.5j * theta.sum())
    out = np.empty(3, dtype=np.complex128)
    for axis in range(3):
        transverse = np.prod([np.cos(theta[j] / 2.0) for j in range(3) if j != axis])
        out[axis] = 2.0j * np.sin(theta[axis] / 2.0) * transverse * phase / spacing[axis]
    return out


@pytest.mark.parametrize("dims", [(8, 10, 12), (7, 9, 11)])
def test_rotated_matches_rectangular_face_symbol(dims):
    freq = Frequencies(dims, nphases=2, dx=RECT, freq="Rotated", default_fp=ti.f64)
    rotated_at = _rotated_kernel(freq)
    q_at = _q_kernel(freq)
    for index in [(0, 0, 0), (1, 2, 3), tuple(n - 1 for n in dims)]:
        expected = _rotated_rectangular_reference(np.asarray(q_at(*index)), RECT)
        np.testing.assert_allclose(rotated_at(*index), expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dims", [(8, 10, 12), (7, 9, 11)])
def test_rotated_hermitian_symmetry_and_zero_constant(dims):
    freq = Frequencies(dims, nphases=2, dx=RECT, freq="Rotated", default_fp=ti.f64)
    rotated_at = _rotated_kernel(freq)
    assert np.array_equal(rotated_at(0, 0, 0), np.zeros(3))
    index = (1, 2, 3)
    mirror = tuple((n - k) % n for n, k in zip(dims, index))
    np.testing.assert_allclose(
        rotated_at(*mirror), np.conj(rotated_at(*index)), atol=1e-12, rtol=1e-12
    )


@pytest.mark.parametrize("N", [4, 16])
def test_rotated_symbol_is_finite_on_every_mode(N):
    freq = Frequencies((N, N, N), nphases=1, dx=1.0 / N, freq="Rotated", default_fp=ti.f64)
    out = ti.Vector.field(6, dtype=ti.f64, shape=(N, N, N))

    @ti.kernel
    def fill():
        for x, y, z in out:
            xr, xim = freq.xi_Rotated(x, y, z)
            out[x, y, z] = ti.Vector([xr[0], xr[1], xr[2], xim[0], xim[1], xim[2]])

    fill()
    assert np.all(np.isfinite(out.to_numpy()))


def test_rotated_equal_phase_inverse_spacing_weight():
    spacing = (0.25, 0.4, 0.875)
    freq = Frequencies((9, 9, 9), nphases=2, dx=spacing, freq="Rotated", default_fp=ti.f64)
    symbol = _rotated_kernel(freq)(1, 1, 1)
    assert abs(symbol[2] / symbol[0]) == pytest.approx(spacing[0] / spacing[2], rel=1e-12)


def test_rotated_cubic_projector_matches_compact_willot_direction():
    """On cubic voxels the full symbol keeps the compact ``tan(theta/2)/h`` projector."""
    h = 0.37
    freq = Frequencies((9, 9, 9), nphases=2, dx=h, freq="Rotated", default_fp=ti.f64)
    rotated_at = _rotated_kernel(freq)
    q_at = _q_kernel(freq)

    def projector(direction):
        return np.outer(direction, np.conj(direction)) / np.vdot(direction, direction).real

    for index in [(1, 0, 0), (1, 2, 3), (8, 7, 6)]:
        compact = np.tan(np.asarray(q_at(*index)) * h / 2.0) / h
        np.testing.assert_allclose(
            projector(rotated_at(*index)), projector(compact), atol=1e-12, rtol=1e-12
        )


# --------------------------------------------------------------------------
# even-grid Nyquist conventions: component / plane / native
# --------------------------------------------------------------------------
def test_invalid_nyquist_convention_rejected():
    with pytest.raises(ValueError, match="nyquist"):
        Frequencies((8, 8, 8), 1, 1.0, freq="Standard", nyquist="bogus")


@pytest.mark.parametrize("nyquist", ["component", "plane"])
def test_nyquist_convention_acts_on_mode_index_under_anisotropic_dx(nyquist):
    freq = Frequencies(
        (8, 8, 8), nphases=2, dx=ANISO, freq="Standard", ndim=3, default_fp=ti.f64, nyquist=nyquist
    )
    got = np.asarray(_q_kernel(freq)(4, 1, 1))
    if nyquist == "component":
        assert got[0] == 0.0 and got[1] != 0.0 and got[2] != 0.0
    else:
        assert np.array_equal(got, np.zeros(3))


@pytest.mark.parametrize(("other", "freq"), [("plane", "Standard"), ("native", "Rotated")])
def test_odd_grid_conventions_identical(other, freq):
    """Odd grids have no Nyquist bin, so every convention gives the same symbol."""
    comp = _symbol_fields((9, 9, 9), "component", freq=freq)
    alt = _symbol_fields((9, 9, 9), other, freq=freq)
    np.testing.assert_array_equal(comp[0], alt[0])
    np.testing.assert_array_equal(comp[1], alt[1])


def test_even_grid_plane_zeroes_nyquist_planes():
    n = 8
    h = n // 2
    comp = _symbol_fields((n, n, n), "component", freq="Standard")[0][..., 3]
    plane = _symbol_fields((n, n, n), "plane", freq="Standard")[0][..., 3]
    assert np.all(plane[h, :, :] == 0.0)
    assert np.all(plane[:, h, :] == 0.0)
    assert np.all(plane[:, :, h] == 0.0)
    assert np.any(comp[h, :, :] != 0.0)
    mask = np.ones((n, n, n), dtype=bool)
    mask[h, :, :] = mask[:, h, :] = mask[:, :, h] = False
    # Off the Nyquist planes both policies give the same 1/|xi|^2, but from separately compiled
    # kernels that may round |xi|^2 differently (an ulp or two on arm64 and CUDA): f64
    # tolerance. The DC entry is an exact zero in both, and atol=0 keeps it exact.
    np.testing.assert_allclose(plane[mask], comp[mask], rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("freq", ["Standard", "Central"])
def test_native_rejected_without_difference_symbol(freq):
    with pytest.raises(ValueError, match="native"):
        Frequencies((8, 8, 8), 1, 1.0, freq=freq, nyquist="native")


def test_native_config_requires_a_difference_scheme():
    with pytest.raises(ValueError, match="native"):
        FFTSolverConfig(mechanical_scheme="standard", nyquist="native")
    for scheme in ("rotated", "fd"):
        assert FFTSolverConfig(mechanical_scheme=scheme, nyquist="native").nyquist == "native"


def test_native_even_grid_keeps_axis_nyquist_modes():
    """``native`` keeps the pure-axis Nyquist bin of the Rotated symbol.

    The kept value is the real forward-difference ``(0, -2/h, 0)``; two-axis
    Nyquist lines stay in the scheme's own null space; off the Nyquist planes
    native equals component; the Hermitian pairing holds over the whole grid.
    """
    n = 8
    h = n // 2
    comp_r, comp_i = _symbol_fields((n, n, n), "component")
    nat_r, nat_i = _symbol_fields((n, n, n), "native")

    for axis_mode in ((0, h, 0), (h, 0, 0), (0, 0, h)):
        assert comp_r[axis_mode][3] == 0.0
        assert nat_r[axis_mode][3] > 0.0
    np.testing.assert_allclose(nat_r[0, h, 0, :3], [0.0, -2.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(nat_i[0, h, 0, :3], 0.0, atol=1e-12)
    assert nat_r[0, h, 0, 3] == pytest.approx(0.25, rel=1e-12)

    for null_mode in ((h, h, 0), (h, 0, h), (0, h, h), (h, h, h), (h, h, 3), (h, 2, h)):
        assert nat_r[null_mode][3] == 0.0
    for dead_mode in ((h, h, 0), (h, 0, h), (0, h, h), (h, h, h)):
        assert comp_r[dead_mode][3] == 0.0
    # component pins the wavenumber, re-mapping (N/2, N/2, 3) onto the live (0, 0, 3).
    assert comp_r[h, h, 3, 3] == pytest.approx(comp_r[0, 0, 3, 3], rel=1e-12)
    assert comp_r[h, h, 3, 3] > 0.0

    mask = np.ones((n, n, n), dtype=bool)
    mask[h, :, :] = mask[:, h, :] = mask[:, :, h] = False
    # Same formula, but ``component`` and ``native`` compile to different
    # kernels, and LLVM's FMA contraction of |q|^2 = sum q_k^2 differs between
    # them on x86-64 (1 ulp in the 1/|q|^2 slot on the CI runner; arm64 happened
    # to be bitwise). Three squares, one sum chain and one reciprocal: the two
    # are each within ~4u of the exact value, so 4 eps relative bounds the gap.
    # Exact zeros stay exact (rtol only, no atol).
    rtol = 4.0 * np.finfo(np.float64).eps
    np.testing.assert_allclose(comp_r[mask], nat_r[mask], rtol=rtol, atol=0.0)
    np.testing.assert_allclose(comp_i[mask], nat_i[mask], rtol=rtol, atol=0.0)

    np.testing.assert_allclose(_conjugate_partner(nat_r[..., :3]), nat_r[..., :3], atol=1e-12)
    np.testing.assert_allclose(_conjugate_partner(nat_i[..., :3]), -nat_i[..., :3], atol=1e-12)


def test_native_leaves_standard_get_q_pinned():
    """Under ``native`` only ``get_q_mechanical`` differs, and only at the Nyquist bin."""
    n = 8
    freq = Frequencies((n, n, n), 1, 1.0, freq="Rotated", nyquist="native")
    q_at = _q_kernel(freq)

    @ti.kernel
    def q_mech_at(i: ti.i32, j: ti.i32, k: ti.i32) -> ti.types.vector(3, ti.f64):
        return freq.get_q_mechanical(i, j, k)

    assert np.asarray(q_at(0, n // 2, 0))[1] == 0.0
    assert np.asarray(q_mech_at(0, n // 2, 0))[1] == pytest.approx(2.0 * np.pi * (n // 2) / n)
    np.testing.assert_array_equal(np.asarray(q_at(1, 2, 3)), np.asarray(q_mech_at(1, 2, 3)))


@pytest.mark.parametrize("phase_symbol", ["Rotated", "FD"])
def test_native_rejects_a_difference_based_phase_symbol(phase_symbol):
    """``native`` must not reach the phase-field Laplacian through ``freq2``."""
    with pytest.raises(ValueError, match="difference-based PHASE symbol"):
        Frequencies((8, 8, 8), 1, 1.0, "Rotated", freq2=phase_symbol, nyquist="native")


def test_phase_symbol_guard_is_scoped_to_native():
    for phase_symbol in ("Standard", "Central"):
        f = Frequencies((8, 8, 8), 1, 1.0, "Rotated", freq2=phase_symbol, nyquist="native")
        assert f.nyquist_native is True
    for phase_symbol in ("Rotated", "FD"):
        for convention in ("component", "plane"):
            f = Frequencies((8, 8, 8), 1, 1.0, "Rotated", freq2=phase_symbol, nyquist=convention)
            assert f.nyquist_native is False
