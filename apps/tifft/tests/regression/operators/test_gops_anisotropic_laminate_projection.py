"""GOps Standard-scheme Green projection on anisotropic voxel spacing matches the closed-form symbol.

DC is zeroed for any spacing, a pure-z (laminate) mode is an exact z-column projector, and the
full field matches an independent numpy ``delta_im q_j q_l / |q|^2``.
"""

import numpy as np
import pytest
import taichi as ti

from tifft.Operators.GOps import GOps


def _numpy_q_field(dims, spacing):
    """Independent (non-Frequencies) reference for the natural-FFT-order,
    Nyquist-pinned, per-axis-scaled wavenumber field -- mirrors get_q's
    documented formula, not its implementation.
    """
    axes = []
    for N, dx in zip(dims, spacing):
        freq_cycles = np.fft.fftfreq(N, d=dx)
        q = 2.0 * np.pi * freq_cycles
        if N % 2 == 0:
            q[N // 2] = 0.0
        axes.append(q)
    qx, qy, qz = np.meshgrid(*axes, indexing="ij")
    return np.stack([qx, qy, qz], axis=-1)  # shape dims + (3,)


def _apply_glocal_field(gops: GOps, dims, B_real_np, B_imag_np):
    """Run the real Taichi Apply_Glocal kernel over a full field and return
    (T_real, T_imag) as numpy arrays, shape dims + (3, 3)."""
    Xi_real = ti.Vector.field(4, dtype=ti.f64, shape=dims)
    Xi_imag = ti.Vector.field(4, dtype=ti.f64, shape=dims)
    gops.fill_Xi_complex(Xi_real, Xi_imag)

    B_real = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    B_imag = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    T_real = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    T_imag = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)

    @ti.kernel
    def load(Br: ti.types.ndarray(), Bi: ti.types.ndarray()):
        for x, y, z in ti.ndrange(dims[0], dims[1], dims[2]):
            for i, j in ti.static(ti.ndrange(3, 3)):
                B_real[x, y, z][i, j] = Br[x, y, z, i, j]
                B_imag[x, y, z][i, j] = Bi[x, y, z, i, j]

    load(B_real_np, B_imag_np)

    @ti.kernel
    def apply():
        for I in ti.grouped(B_real):
            T_real[I], T_imag[I] = gops.Apply_Glocal(Xi_real[I], Xi_imag[I], B_real[I], B_imag[I])

    apply()
    return T_real.to_numpy(), T_imag.to_numpy()


@pytest.mark.parametrize("spacing", [(0.25, 0.25, 0.89), (0.1, 0.37, 0.6)])
def test_homogeneous_field_projects_to_zero_regardless_of_anisotropy(spacing):
    dims = (8, 8, 8)
    gops = GOps(dims, nphases=2, dx=spacing, freq="Standard", ndim=3, default_fp=ti.f64)

    rng = np.random.default_rng(7)
    B_real_np = np.zeros((*dims, 3, 3))
    B_imag_np = np.zeros((*dims, 3, 3))
    B_real_np[0, 0, 0] = rng.standard_normal((3, 3))  # only DC mode populated

    T_real, T_imag = _apply_glocal_field(gops, dims, B_real_np, B_imag_np)
    assert np.allclose(T_real[0, 0, 0], 0.0, atol=1e-14)
    assert np.allclose(T_imag[0, 0, 0], 0.0, atol=1e-14)


@pytest.mark.parametrize("spacing", [(0.25, 0.25, 0.89), (1.0, 1.0, 1.0), (0.05, 0.05, 3.0)])
def test_z_laminate_mode_is_exact_z_projector_for_any_anisotropy(spacing):
    """q_z q_z / |q|^2 = 1 for a pure-z mode whatever dz is, so T_iz = B_iz and T_ij = 0 (j != z)."""
    dims = (4, 4, 8)
    gops = GOps(dims, nphases=2, dx=spacing, freq="Standard", ndim=3, default_fp=ti.f64)

    rng = np.random.default_rng(11)
    B_real_np = np.zeros((*dims, 3, 3))
    B_imag_np = np.zeros((*dims, 3, 3))
    mode = (0, 0, 2)  # pure-z, non-DC, non-Nyquist mode
    B_real_np[mode] = rng.standard_normal((3, 3))
    B_imag_np[mode] = rng.standard_normal((3, 3))

    T_real, T_imag = _apply_glocal_field(gops, dims, B_real_np, B_imag_np)

    for part_name, T, B in (("real", T_real, B_real_np), ("imag", T_imag, B_imag_np)):
        got = T[mode]
        expected = np.zeros((3, 3))
        expected[:, 2] = B[mode][:, 2]  # T_iz = B_iz
        assert np.allclose(got, expected, atol=1e-12), (
            f"{part_name} part mismatch for spacing={spacing}: got {got}, expected {expected}"
        )


def test_full_field_matches_independent_numpy_symbol_anisotropic():
    dims = (6, 6, 10)
    spacing = (0.25, 0.25, 0.89)
    gops = GOps(dims, nphases=2, dx=spacing, freq="Standard", ndim=3, default_fp=ti.f64)

    rng = np.random.default_rng(3)
    B_real_np = rng.standard_normal((*dims, 3, 3))
    B_imag_np = rng.standard_normal((*dims, 3, 3))

    T_real, T_imag = _apply_glocal_field(gops, dims, B_real_np, B_imag_np)

    q = _numpy_q_field(dims, spacing)  # dims + (3,)
    q2 = np.sum(q * q, axis=-1)  # dims
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_q2 = np.where(q2 > 1e-14, 1.0 / np.where(q2 > 0, q2, 1.0), 0.0)
    P = np.einsum("...j,...l,...->...jl", q, q, inv_q2)  # dims + (3,3), g_jl = q_j q_l/|q|^2

    # T_ij = sum_l P_jl * B_il  (delta_im contraction), DC mode excluded (P=0 there).
    dc_mask = np.ones(dims, dtype=bool)
    dc_mask[0, 0, 0] = False

    T_real_ref = np.einsum("...jl,...il->...ij", P, B_real_np)
    T_imag_ref = np.einsum("...jl,...il->...ij", P, B_imag_np)

    assert np.allclose(T_real[dc_mask], T_real_ref[dc_mask], atol=1e-10, rtol=1e-8)
    assert np.allclose(T_imag[dc_mask], T_imag_ref[dc_mask], atol=1e-10, rtol=1e-8)
    assert np.allclose(T_real[0, 0, 0], 0.0, atol=1e-14)
    assert np.allclose(T_imag[0, 0, 0], 0.0, atol=1e-14)
