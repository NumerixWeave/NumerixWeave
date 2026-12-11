"""Regression gate for the two production consumers of the standard Fourier gradient."""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
import torch

from tifft.Math.cufft_fields import MechanicalFieldProjector
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge


@pytest.fixture
def cuda(require_cufft):
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False)


def _block_staging(monkeypatch):
    from tifft.Math.fft_cufft import FFT3D_CuFFT

    def refuse(*_args, **_kwargs):
        raise AssertionError("staged Fourier transform used")

    monkeypatch.setattr(SimDataBridge, "_standard_phase_gradient", staticmethod(refuse))
    monkeypatch.setattr(FFT3D_CuFFT, "transform_complex", refuse)
    for name in ("fftn", "ifftn", "rfftn", "irfftn"):
        monkeypatch.setattr(torch.fft, name, refuse)


@pytest.mark.gpu
@pytest.mark.parametrize("plane", [False, True])
def test_standard_field_gradient_preserves_fp64_oracle_with_fp32_input(cuda, monkeypatch, plane):
    # The standard consumer still promises FP64 spectral math in FP32 programs.
    ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False)
    dims = (6, 5, 4)
    spacing = (0.21, 0.7, 1.2)
    damage = ti.field(ti.f32, shape=dims)
    values = np.random.default_rng(52).uniform(0.01, 0.4, size=dims).astype(np.float32)
    damage.from_numpy(values)
    oracle = np.stack(
        SimDataBridge._standard_phase_gradient(
            values.astype(np.float64), spacing, nyquist_plane=plane
        ),
        axis=-1,
    )
    _block_staging(monkeypatch)
    work = MechanicalFieldProjector(
        SimpleNamespace(dims=dims), scalar_phase=True, phase_flux=True, dtype=ti.f64
    )
    try:
        actual = work.standard_phase_gradient(damage, spacing, nyquist_plane=plane)
        np.testing.assert_allclose(actual.to_numpy(), oracle, atol=1.0e-13, rtol=1.0e-13)
    finally:
        work.close()


def _block_lattice_transfers(patch, bridge):
    sd = bridge.sim_data
    dims = tuple(sd.dims)
    compact_damage = sd.damage

    def guard(original):
        def checked(field, *args, **kwargs):
            if tuple(field.shape) == dims or field is compact_damage:
                raise AssertionError("unexpected Taichi lattice transfer")
            return original(field, *args, **kwargs)

        return checked

    for cls in (type(bridge._damage_full), type(sd.strain)):
        for name in ("to_numpy", "from_numpy"):
            patch.setattr(cls, name, guard(getattr(cls, name)))


@pytest.mark.gpu
def test_native_energy_matches_host_without_lattice_readbacks(
    cuda, make_single_pff_bridge, monkeypatch
):
    dims = (5, 4, 6)
    spacing = (0.21, 0.7, 1.2)
    bridge = make_single_pff_bridge(
        K=10.0, G=4.0, Gc=1.7, ell=0.4, dims=dims, spacing=spacing, damage_enabled=True
    )
    sd = bridge.sim_data
    rng = np.random.default_rng(553)
    sd.damage.from_numpy(rng.uniform(0.01, 0.4, size=sd.damage.shape))
    sd.strain.from_numpy(rng.normal(scale=0.03, size=(*dims, 3, 3)))
    host = bridge.pff_energy_diagnostics_provider(0)
    assert host["available"], host
    sd.enable_phase_field_fft()
    try:
        _block_staging(monkeypatch)
        with monkeypatch.context() as m:
            _block_lattice_transfers(m, bridge)
            actual = bridge.pff_energy_diagnostics_provider(0)
        assert actual["available"], actual
        assert sd.phase_cufft_calls == 2
        for name in ("elastic_energy", "fracture_energy", "total_energy", "volume", "macro_stress"):
            np.testing.assert_allclose(actual[name], host[name], rtol=2e-12, atol=2e-12)
    finally:
        sd.close_phase_field_fft()


@pytest.mark.gpu
def test_native_length_refresh_matches_host_without_lattice_readbacks(
    cuda, make_two_pff_material_bridge, monkeypatch
):
    dims = (5, 4, 6)
    bridge = make_two_pff_material_bridge(dims=dims, ell_a=0.4, ell_b=0.25, Gc_b=2.0)
    sd = bridge.sim_data
    sd.enable_anisotropic_pf_ell(ell_axes=(0.31, 0.55, 0.8), ell_ref=0.4)
    phi = bridge._damage_full
    phi.from_numpy(np.random.default_rng(553).uniform(0.01, 0.4, size=dims))
    host_stats = bridge.refresh_pf_ell_ratio(phi)
    host_ratio = sd.pf_ell_ratio.to_numpy()
    assert float(np.ptp(host_ratio)) > 0.01
    sd.enable_phase_field_fft(heterogeneous=True)
    try:
        _block_staging(monkeypatch)
        with monkeypatch.context() as m:
            _block_lattice_transfers(m, bridge)
            actual_stats = bridge.refresh_pf_ell_ratio(phi)
        assert sd.phase_cufft_calls == 2
        assert actual_stats == pytest.approx(host_stats, rel=2e-12, abs=2e-12)
        np.testing.assert_allclose(sd.pf_ell_ratio.to_numpy(), host_ratio, rtol=2e-12, atol=2e-12)
    finally:
        sd.close_phase_field_fft()
