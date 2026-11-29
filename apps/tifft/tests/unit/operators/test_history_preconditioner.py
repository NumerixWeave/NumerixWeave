"""Manufactured Fourier inverse and dtype coverage for the history reference."""

import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifft.Operators.GOps import GOps
from tifft.Sim_managers.wiring.history_preconditioner import HistorySpectralPreconditioner

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_reference_inverse_and_invalid_mass(dtype):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=dtype, **_TI_CACHE)
    shape = (4, 4, 4)
    prototype = ti.field(dtype, shape=shape)
    output = ti.field(dtype, shape=shape)
    sd = SimpleNamespace()
    sd.G_times_L = ti.field(dtype, shape=())
    sd.G_times_L[None] = 0.3
    sd.get_Coeff_avg = lambda: None
    sd.Xis = ti.Vector.field(4, dtype, shape=shape)
    sd.Xis_imag = ti.Vector.field(4, dtype, shape=shape)
    sd.GOps = GOps(shape, 1, 1.0, freq="Rotated", Lap_freq="Standard", default_fp=dtype)
    q = np.fft.fftfreq(4) * 2 * np.pi
    q[2] = 0
    q2 = sum(a * a for a in np.meshgrid(q, q, q, indexing="ij"))
    symbols = np.zeros((*shape, 4))
    symbols[..., 3] = q2
    sd.GOps.fill_Xi(sd.Xis, sd.Xis_imag)
    sd.res1 = ti.Matrix.ndarray(3, 3, dtype=dtype, shape=shape)
    sd.res2 = ti.Matrix.ndarray(3, 3, dtype=dtype, shape=shape)

    def copy_r(r, real, imag):
        values = np.zeros((*shape, 3, 3))
        values[..., 0, 0] = r.to_numpy()
        real.from_numpy(values)
        imag.from_numpy(np.zeros_like(values))

    def fft(real, imag, component, inverse=0):
        values = real.to_numpy() + 1j * imag.to_numpy()
        values = (np.fft.ifftn if inverse else np.fft.fftn)(values, axes=(0, 1, 2))
        real.from_numpy(values.real)
        imag.from_numpy(values.imag)

    sd.Copy_r = copy_r
    sd.Copy_to_z = lambda z, real: z.from_numpy(real.to_numpy()[..., 0, 0])
    sd.fft = SimpleNamespace(fft3d=fft)
    precond = HistorySpectralPreconditioner(sd, prototype)
    with pytest.raises(RuntimeError, match="prepare"):
        precond(prototype, output)
    precond.prepare(lambda y, x: y.from_numpy(2 * x.to_numpy()))
    residual = np.random.default_rng(31).normal(size=shape)
    prototype.from_numpy(residual)
    precond(prototype, output)
    expected = np.fft.ifftn(np.fft.fftn(residual) / (2 + 0.3 * q2)).real
    np.testing.assert_allclose(output.to_numpy(), expected, atol=2e-7 if dtype == ti.f32 else 1e-12)
    assert np.sum(residual * output.to_numpy()) > 0
    assert precond.builds == precond.applications == 1
    for invalid in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive finite"):
            precond.prepare(lambda y, x, v=invalid: y.fill(v))


@pytest.mark.unit
def test_at2_composite_normalization_matches_material_slots():
    from tifft.domains.composite_boxel_fields import pad_material_configs_for_composite
    from tifft.domains.composite_boxel_pf import (
        composite_pf_canonical_params,
        composite_pf_params_dict,
    )

    raw = {"model": "at2_miehe", "Gc": 0.2, "ell": 0.065, "kappa": 1e-4}
    params = composite_pf_canonical_params(composite_pf_params_dict(raw))
    slots = pad_material_configs_for_composite([], np.array([4]), composite_pf=raw)
    registered = slots[4].PF_model.params
    for key in ("Gc", "ell", "kappa", "xi", "a1", "a2", "a3", "c_alpha"):
        assert getattr(registered, key) == params[key]
    assert params["xi"] == 0
    assert params["c_alpha"] == 2
    with pytest.raises(ValueError, match="strength"):
        composite_pf_params_dict({**raw, "ft": 100})
