"""The degradation derivatives stay finite and correct in f32 up to ``d = 1``."""

import gc

import numpy as np
import pytest
import taichi as ti


@pytest.fixture(scope="module", autouse=True)
def f32_runtime():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    yield
    gc.collect()
    ti.reset()


@pytest.mark.parametrize(
    ("xi", "m", "a1", "a2", "a3"),
    [(0.0, 2.0, 1.0, 0.0, 0.0), (1.0, 2.0, 1.0, 0.0, 0.0), (2.0, 2.0, 1.2, -0.5, 0.0)],
    ids=["at2-form", "at1-form", "pfczm-linear"],
)
def test_second_derivative_is_finite_at_full_damage(xi, m, a1, a2, a3):
    from ticonstit.PFF.decomposition_adapter import SPALL
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac, ddomega_host

    params = {
        "Gc": 2700.0,
        "ell": 5.0e-4,
        "kappa": 1e-8,
        "xi": xi,
        "m": m,
        "a1": a1,
        "a2": a2,
        "a3": a3,
        "eta_d": 0.0,
    }
    split = StrainEnergyDecomposition(Use_Is=True, ti_type=ti.f32)
    law = UniPF_Frac(params, SPALL(split), ti_type=ti.f32)
    damage = np.array([0.0, 0.5, 0.99, 1.0 - 2.0**-24, 1.0, 1.001], dtype=np.float32)
    d = ti.field(ti.f32, shape=damage.size)
    out = ti.field(ti.f32, shape=damage.size)
    d.from_numpy(damage)

    @ti.kernel
    def evaluate():
        for i in d:
            out[i] = law.ddomega(d[i])

    evaluate()
    expected = ddomega_host(damage.astype(np.float64), m, a1, a2, a3)
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=2e-4, atol=1e-5)
