"""``MechanicalDiscretization`` (derivative symbols, adjoint, Nyquist policy, nullspace)
and the ``MatchedGreenOperator`` projector G_H = D Q† D* built on it.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
import torch
from pydantic import ValidationError

from tifft.Math.fft_pytorch import FFT3D_PyTorch
from tifft.Operators.DisplacementElastic import DisplacementElasticJFFT, isotropic_pattern2
from tifft.Operators.matched_green import MatchedGreenOperator, live_apply_glocal
from tifft.Operators.mechanical_discretization import (
    MechanicalDiscretization,
    allowed_nyquist_policies,
)
from tifft.Sim_managers.config.schema import FFTSolverConfig

RTOL = 1.0e-11
F0_EVEN = (16, 18, 20)
F0_ODD = (15, 17, 19)
F0_H = (0.020, 0.025, 0.040)
SEED = 1729


def _disc(dims, scheme="standard", nyquist="component", phase="standard"):
    return MechanicalDiscretization(
        dims=dims,
        spacing=F0_H,
        scheme=scheme,
        nyquist_policy=nyquist,
        phase_scheme=phase,
    )


def test_constructor_and_device_apply_leave_host_diagnostics_lazy() -> None:
    """Keep production symbol setup and FFT action device-resident."""
    dims = (4, 4, 4)
    disc = _disc(dims)
    assert disc._host_diagnostic_cache == {}
    u = torch.zeros((*dims, 3), dtype=torch.float64)
    out = torch.empty((*dims, 3, 3), dtype=torch.float64)
    disc.gradient(out, u)
    assert disc._host_diagnostic_cache == {}
    _ = disc.q
    assert set(disc._host_diagnostic_cache) == {"q"}


def test_get_q_is_physical_not_dimensionless() -> None:
    """Lock get_q to physical 2π w/(N h), matching the class docstring."""
    disc = _disc(F0_EVEN)
    got = float(disc.q[1, 0, 0, 0])
    physical = 2.0 * np.pi / (F0_EVEN[0] * F0_H[0])
    assert abs(got - physical) / abs(physical) <= RTOL
    assert abs(got - 1.0) / abs(physical) > 0.5
    assert abs(got - 2.0 * np.pi / F0_EVEN[0]) / abs(physical) > 0.5
    live = disc.probe_live_q((1, 0, 0))
    assert abs(float(live[0]) - physical) / abs(physical) <= RTOL


@pytest.mark.parametrize("dims", [F0_EVEN, F0_ODD])
@pytest.mark.parametrize("scheme", ["standard", "rotated", "fd", "central"])
def test_adjoint_identity_on_admitted_modes(dims, scheme) -> None:
    """⟨D u, T⟩ = ⟨u, D* T⟩ on non-null modes."""
    disc = _disc(dims, scheme=scheme)
    rng = np.random.default_rng(SEED)
    report = disc.certify_adjoint(
        {
            "u": rng.normal(size=(*dims, 3)),
            "tensor": rng.normal(size=(*dims, 3, 3)),
        }
    )
    assert report["admitted_relative_defect"] <= RTOL
    ones = np.ones((*dims, 3), dtype=np.float64)
    d_ones = np.empty((*dims, 3, 3), dtype=np.float64)
    disc.gradient_numpy(d_ones, ones)
    # The forward FFT of a constant leaves rounding-sized amplitudes on the non-zero modes,
    # and the symbol scales them by at most pi / h_min. A discretization that does not
    # annihilate constants would return a norm of order |q| * |u|, 14 decades above this.
    rounding = np.finfo(np.float64).eps * (np.pi / min(F0_H)) * float(np.linalg.norm(ones))
    assert float(np.linalg.norm(d_ones)) <= 8.0 * rounding


@pytest.mark.parametrize("scheme", ["standard", "rotated", "fd", "central"])
def test_hermitian_symbol_after_policy(scheme) -> None:
    """D̂(-k) = conj(D̂(k)) on admitted modes."""
    disc = _disc(F0_EVEN, scheme=scheme)
    report = disc.hermitian_defect()
    assert report["admitted_relative_error"] <= RTOL


@pytest.mark.parametrize("dims", [F0_EVEN, F0_ODD])
def test_projector_is_idempotent_and_kills_translation(dims) -> None:
    """Q_U² = Q_U and Q_U 1 = 0."""
    disc = _disc(dims, scheme="fd", nyquist="component")
    rng = np.random.default_rng(SEED)
    report = disc.projector_defect(rng.normal(size=(*dims, 3)))
    assert report["idempotence_relative_error"] <= RTOL
    assert report["constant_projected_norm"] <= 1.0e-12
    assert (0, 0, 0) in disc.null_indices


def test_native_fd_matches_displacement_elastic_stencil() -> None:
    """FD + native is the DisplacementElastic local stencil."""
    disc = _disc(F0_EVEN, scheme="fd", nyquist="native")
    stiffness = np.broadcast_to(isotropic_pattern2(1.0, 0.5), (*F0_EVEN, 6, 6)).copy()
    op = DisplacementElasticJFFT(
        dims=F0_EVEN,
        spacing=F0_H,
        stiffness_p2=stiffness,
        fft_backend=FFT3D_PyTorch(F0_EVEN, device="cpu", dtype=torch.float64),
        dtype=ti.f64,
    )
    rng = np.random.default_rng(SEED)
    u = rng.normal(size=(*F0_EVEN, 3))
    tensor = rng.normal(size=(*F0_EVEN, 3, 3))
    live = np.empty((*F0_EVEN, 3, 3), dtype=np.float64)
    tmp = torch.empty(F0_EVEN, dtype=torch.float64)
    u_t = torch.as_tensor(u, dtype=torch.float64)
    for i in range(3):
        for j in range(3):
            op._forward_diff(tmp, u_t[..., i], j)
            live[..., i, j] = tmp.numpy()
    wrap = np.empty_like(live)
    local = np.empty_like(live)
    disc.gradient_numpy(wrap, u)
    disc.local_stencil().apply_gradient_numpy(local, u)
    scale = float(np.linalg.norm(live))
    assert float(np.linalg.norm(wrap - live) / scale) <= RTOL
    assert float(np.linalg.norm(local - live) / scale) <= RTOL
    live_adj = np.zeros((*F0_EVEN, 3), dtype=np.float64)
    t_t = torch.as_tensor(tensor, dtype=torch.float64)
    for i in range(3):
        for j in range(3):
            op._adjoint_diff(tmp, t_t[..., i, j], j)
            live_adj[..., i] += tmp.numpy()
    wrap_adj = np.empty_like(live_adj)
    disc.gradient_adjoint_numpy(wrap_adj, tensor)
    adj_scale = float(np.linalg.norm(live_adj))
    assert float(np.linalg.norm(wrap_adj - live_adj) / adj_scale) <= RTOL
    live_symbol = op.derivative_symbol().detach().cpu().numpy()
    sym_scale = float(np.linalg.norm(live_symbol))
    assert float(np.linalg.norm(disc.D_hat - live_symbol) / sym_scale) <= RTOL
    rotated = _disc(F0_EVEN, scheme="rotated", nyquist="native")
    with pytest.raises(ValueError, match="FD \\+ native"):
        rotated.local_stencil()


def test_phase_symbol_independent_of_mechanical_scheme() -> None:
    """Changing mechanics must not mutate the configured phase symbol."""
    ref = _disc(F0_EVEN, scheme="standard")
    scale = max(float(np.linalg.norm(ref.phase_hat)), 1.0e-30)
    for scheme in ("rotated", "fd", "central"):
        other = _disc(F0_EVEN, scheme=scheme)
        err = float(np.linalg.norm(other.phase_hat - ref.phase_hat) / scale)
        assert err <= RTOL
        assert other.freq.get_phase_frequency.__name__ == "xi_F"
    native = _disc(F0_EVEN, scheme="fd", nyquist="native")
    pinned = _disc(F0_EVEN, scheme="fd", nyquist="component")
    assert float(np.linalg.norm(native.phase_hat - pinned.phase_hat) / scale) <= RTOL
    assert (
        float(np.linalg.norm(native.q - pinned.q) / max(float(np.linalg.norm(pinned.q)), 1.0e-30))
        <= RTOL
    )
    assert float(np.linalg.norm(native.D_hat - pinned.D_hat)) > 1.0


def test_invalid_native_combinations_are_rejected() -> None:
    """Invalid native/phase combos stay rejected, never coerced."""
    for scheme in ("standard", "central"):
        with pytest.raises(ValueError, match="native"):
            _disc(F0_EVEN, scheme=scheme, nyquist="native")
    with pytest.raises(ValidationError):
        FFTSolverConfig(phase_field_scheme="fd")


def test_component_and_plane_agree_on_odd_grids_and_differ_on_even() -> None:
    """Mask semantics match live Frequencies."""
    odd_c = _disc(F0_ODD, nyquist="component")
    odd_p = _disc(F0_ODD, nyquist="plane")
    scale = max(float(np.linalg.norm(odd_c.D_hat)), 1.0e-30)
    assert float(np.linalg.norm(odd_c.D_hat - odd_p.D_hat) / scale) <= RTOL
    even_c = _disc(F0_EVEN, nyquist="component")
    even_p = _disc(F0_EVEN, nyquist="plane")
    assert len(even_p.null_indices) > len(even_c.null_indices)
    fd_native = _disc(F0_EVEN, scheme="fd", nyquist="native")
    fd_comp = _disc(F0_EVEN, scheme="fd", nyquist="component")
    nx = F0_EVEN[0] // 2
    assert not fd_native.null_mask[nx, 0, 0]
    assert fd_comp.null_mask[nx, 0, 0]


def test_gradient_is_nonsymmetric_carrier() -> None:
    """D u is a 9-entry carrier; skew is not dropped inside D."""
    disc = _disc(F0_ODD)
    rng = np.random.default_rng(SEED)
    u = rng.normal(size=(*F0_ODD, 3))
    h = np.empty((*F0_ODD, 3, 3), dtype=np.float64)
    disc.gradient_numpy(h, u)
    skew = 0.5 * (h - np.swapaxes(h, -1, -2))
    assert float(np.linalg.norm(skew)) / max(float(np.linalg.norm(h)), 1.0e-30) > 0.1
    e = np.empty((*F0_ODD, 6), dtype=np.float64)
    disc.strain_numpy(e, u)
    reconstructed = np.zeros_like(h)
    reconstructed[..., 0, 0] = e[..., 0]
    reconstructed[..., 1, 1] = e[..., 1]
    reconstructed[..., 2, 2] = e[..., 2]
    reconstructed[..., 0, 1] = reconstructed[..., 1, 0] = e[..., 3]
    reconstructed[..., 0, 2] = reconstructed[..., 2, 0] = e[..., 4]
    reconstructed[..., 1, 2] = reconstructed[..., 2, 1] = e[..., 5]
    sym = 0.5 * (h + np.swapaxes(h, -1, -2))
    scale = float(np.linalg.norm(sym))
    assert float(np.linalg.norm(reconstructed - sym) / scale) <= RTOL


def test_allowed_nyquist_policies_match_live_guards() -> None:
    """Descriptor policy set equals Frequencies / schema eligibility."""
    assert allowed_nyquist_policies("standard") == ("component", "plane")
    assert allowed_nyquist_policies("central") == ("component", "plane")
    assert "native" in allowed_nyquist_policies("fd")
    assert "native" in allowed_nyquist_policies("rotated")
    for scheme in ("standard", "rotated", "fd", "central"):
        for policy in allowed_nyquist_policies(scheme):
            disc = _disc((8, 8, 8), scheme=scheme, nyquist=policy)
            assert disc.scheme == scheme
            assert disc.nyquist_policy == policy


def test_production_gradient_stays_on_device_and_rejects_numpy() -> None:
    """Production apply is device-resident Torch, not a host FFT."""
    disc = _disc((8, 8, 8), scheme="fd", nyquist="native")
    u = torch.randn(8, 8, 8, 3, dtype=torch.float64)
    out = torch.empty(8, 8, 8, 3, 3, dtype=torch.float64)
    disc.gradient(out, u)
    assert out.device == disc.device
    assert u.device == disc.device
    with pytest.raises(TypeError, match="gradient_numpy"):
        disc.gradient(np.empty((8, 8, 8, 3, 3)), np.ones((8, 8, 8, 3)))
    local_u = torch.randn(8, 8, 8, 3, dtype=torch.float64)
    local_h = torch.empty(8, 8, 8, 3, 3, dtype=torch.float64)
    disc.local_stencil().apply_gradient(local_h, local_u)
    assert local_h.device == disc.device


# --------------------------------------------------------------------------
# MatchedGreenOperator
# --------------------------------------------------------------------------
RTOL_ACTION = 1.0e-10
RTOL_ALG = 1.0e-11
GREEN_DIMS = (8, 8, 8)
GREEN_SPACING = (0.1015625, 0.1015625, 0.1015625)


def _green_disc(scheme="rotated", nyquist="component"):
    return MechanicalDiscretization(
        dims=GREEN_DIMS, spacing=GREEN_SPACING, scheme=scheme, nyquist_policy=nyquist
    )


def test_G_H_matches_live_Apply_Glocal_rotated_component() -> None:
    """D Q† D* reproduces live Apply_Glocal for the strain-Galerkin symbol."""
    disc = _green_disc()
    green = MatchedGreenOperator(disc)
    tensor = np.random.default_rng(SEED).normal(size=(*GREEN_DIMS, 3, 3))
    got = np.empty_like(tensor)
    green.apply_G_H_numpy(got, tensor)
    live = live_apply_glocal(disc, tensor)
    scale = float(np.linalg.norm(live))
    assert scale > 0.0
    assert float(np.linalg.norm(got - live) / scale) <= RTOL_ACTION


def test_lift_reconstructs_compatible_admitted_modes() -> None:
    """D (Q† D* D u) = D u on admitted modes."""
    rng = np.random.default_rng(SEED)
    u = rng.normal(size=(*GREEN_DIMS, 3))
    for scheme, nyquist in (("rotated", "component"), ("fd", "native")):
        disc = _green_disc(scheme, nyquist)
        green = MatchedGreenOperator(disc)
        report = green.certify_lift(u)
        assert report["admitted_reconstruction_relative_error"] <= RTOL_ALG
        assert report["lifted_unknown_relative_error"] <= RTOL_ALG
        assert report["null_mode_reconstruction_residual"] >= 0.0


def test_G_H_is_a_projector() -> None:
    """G_H ∘ G_H = G_H."""
    disc = _green_disc()
    green = MatchedGreenOperator(disc)
    tensor = np.random.default_rng(SEED).normal(size=(*GREEN_DIMS, 3, 3))
    report = green.certify_projector(tensor)
    assert report["idempotence_relative_error"] <= RTOL_ACTION


def test_mapped_residual_identity_on_symmetric_stress() -> None:
    """G_H σ = D Q† D* σ for symmetric stress."""
    disc = _green_disc()
    green = MatchedGreenOperator(disc)
    raw = np.random.default_rng(SEED).normal(size=(*GREEN_DIMS, 3, 3))
    sigma = 0.5 * (raw + np.swapaxes(raw, -1, -2))
    gh = np.empty_like(sigma)
    mapped = np.empty_like(sigma)
    green.apply_G_H_numpy(gh, sigma)
    u = np.empty((*GREEN_DIMS, 3), dtype=np.float64)
    green.lift_numpy(u, sigma)
    disc.gradient_numpy(mapped, u)
    scale = float(np.linalg.norm(gh))
    assert scale > 0.0
    assert float(np.linalg.norm(mapped - gh) / scale) <= RTOL_ACTION


def _numpy_Ku(disc, stiffness, g, u):
    u_hat = np.fft.fftn(np.asarray(u, dtype=np.float64), axes=(0, 1, 2))
    u_hat[disc.null_mask] = 0.0
    h_hat = u_hat[..., :, None] * disc.D_hat[..., None, :]
    h = np.real(np.fft.ifftn(h_hat, axes=(0, 1, 2)))
    eps = np.empty((*disc.dims, 6), dtype=np.float64)
    eps[..., 0] = h[..., 0, 0]
    eps[..., 1] = h[..., 1, 1]
    eps[..., 2] = h[..., 2, 2]
    eps[..., 3] = 0.5 * (h[..., 0, 1] + h[..., 1, 0])
    eps[..., 4] = 0.5 * (h[..., 0, 2] + h[..., 2, 0])
    eps[..., 5] = 0.5 * (h[..., 1, 2] + h[..., 2, 1])
    n = disc.n_voxels
    stress = np.matmul(stiffness.reshape(n, 6, 6), eps.reshape(n, 6, 1)).reshape(*disc.dims, 6)
    stress *= g[..., None]
    sigma = np.zeros((*disc.dims, 3, 3), dtype=np.float64)
    sigma[..., 0, 0] = stress[..., 0]
    sigma[..., 1, 1] = stress[..., 1]
    sigma[..., 2, 2] = stress[..., 2]
    sigma[..., 0, 1] = sigma[..., 1, 0] = stress[..., 3]
    sigma[..., 0, 2] = sigma[..., 2, 0] = stress[..., 4]
    sigma[..., 1, 2] = sigma[..., 2, 1] = stress[..., 5]
    adj = np.einsum("...j,...ij->...i", np.conj(disc.D_hat), np.fft.fftn(sigma, axes=(0, 1, 2)))
    adj[disc.null_mask] = 0.0
    return np.real(np.fft.ifftn(adj, axes=(0, 1, 2)))


@pytest.mark.parametrize("scheme,nyquist", [("rotated", "component"), ("fd", "native")])
def test_dense_4x4x4_matrix_free_matches_numpy(scheme, nyquist) -> None:
    """4×4×4 dense K from device apply matches independent NumPy Fourier K."""
    from tifft.Operators.mechanical_kinematics import isotropic_pattern2

    dims = (4, 4, 4)
    spacing = (0.203125, 0.203125, 0.203125)
    disc = MechanicalDiscretization(
        dims=dims, spacing=spacing, scheme=scheme, nyquist_policy=nyquist
    )
    C = np.broadcast_to(isotropic_pattern2(1.0, 0.5), (*dims, 6, 6)).copy()
    g = np.ones(dims, dtype=np.float64)
    n = int(np.prod(dims) * 3)
    k_dev = np.zeros((n, n), dtype=np.float64)
    k_np = np.zeros((n, n), dtype=np.float64)
    u_t = torch.zeros((*dims, 3), dtype=disc.torch_dtype, device=disc.device)
    out_t = torch.zeros_like(u_t)
    eps_t = torch.empty((*dims, 6), dtype=disc.torch_dtype, device=disc.device)
    g_t = torch.as_tensor(g, dtype=disc.torch_dtype, device=disc.device)
    c_flat = torch.as_tensor(C, dtype=disc.torch_dtype, device=disc.device).reshape(
        disc.n_voxels, 6, 6
    )
    stress_col = torch.empty((disc.n_voxels, 6, 1), dtype=disc.torch_dtype, device=disc.device)
    u_np = np.zeros((*dims, 3), dtype=np.float64)
    for col in range(n):
        u_t.zero_()
        u_t.view(-1)[col] = 1.0
        disc.project_unknown(u_t, u_t)
        disc.strain(eps_t, u_t)
        torch.bmm(c_flat, eps_t.reshape(disc.n_voxels, 6, 1), out=stress_col)
        stress_col.reshape(*dims, 6).mul_(g_t.unsqueeze(-1))
        disc.strain_adjoint(out_t, stress_col.reshape(*dims, 6))
        disc.project_unknown(out_t, out_t)
        k_dev[:, col] = out_t.detach().cpu().numpy().ravel()
        u_np.fill(0.0)
        u_np.ravel()[col] = 1.0
        k_np[:, col] = _numpy_Ku(disc, C, g, u_np).ravel()
    scale = float(np.linalg.norm(k_np))
    assert scale > 0.0
    assert float(np.linalg.norm(k_dev - k_np) / scale) <= RTOL_ACTION
