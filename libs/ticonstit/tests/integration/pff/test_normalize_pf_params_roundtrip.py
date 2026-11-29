"""Parameters normalised by ``normalize_pf_params`` build a ``UniPF_Frac`` whose degradation
is bounded and, for canonical input, identical to direct construction."""

import gc

import numpy as np
import pytest

from ticonstit.PFF.normalize_pf_params import normalize_pf_params


@pytest.fixture(scope="module")
def taichi_env_norm():
    """Initialize Taichi for round-trip tests."""
    import taichi as ti

    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit.PFF.decomposition_adapter import SPALL
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac

    yield {
        "UniPF_Frac": UniPF_Frac,
        "StrainEnergyDecomposition": StrainEnergyDecomposition,
        "SPALL": SPALL,
        "ti": ti,
    }
    gc.collect()
    ti.reset()


class TestRoundTrip:
    """Round-trip: normalize → UniPF_Frac → evaluate."""

    def test_zhang_spall_round_trip(self, taichi_env_norm):
        """Normalized Zhang params → UniPF_Frac → omega(d) is finite & bounded."""
        ti = taichi_env_norm["ti"]
        UniPF_Frac = taichi_env_norm["UniPF_Frac"]
        SPALL = taichi_env_norm["SPALL"]
        SE = taichi_env_norm["StrainEnergyDecomposition"]

        raw = {
            "model": "zhang_spall_pfczm",
            "Gf": 2.7e3,
            "ft": 1.0e9,
            "b": 5.0e-4,
        }
        K_elastic = 124.0e9 / (3.0 * (1.0 - 2.0 * 0.34))
        canonical = normalize_pf_params(raw, elastic_K=K_elastic)

        decomp = SPALL(SE(ti_type=ti.f64))
        pf = UniPF_Frac(canonical, decomp, drive_mode="vol+", ti_type=ti.f64)

        @ti.kernel
        def eval_omega(d: ti.f64) -> ti.f64:
            return pf.omega(d)

        for d in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
            omega = eval_omega(d)
            assert np.isfinite(omega), f"omega({d}) = {omega} is not finite"
            assert 0.0 <= omega <= 1.0 + 1e-10, f"omega({d}) = {omega} out of [0, 1]"

    def test_canonical_unchanged_through_pipeline(self, taichi_env_norm):
        """Canonical params → normalize → UniPF_Frac matches direct construction."""
        ti = taichi_env_norm["ti"]
        UniPF_Frac = taichi_env_norm["UniPF_Frac"]
        SPALL = taichi_env_norm["SPALL"]
        SE = taichi_env_norm["StrainEnergyDecomposition"]

        params = {
            "Gc": 2700.0,
            "ell": 0.01,
            "kappa": 1e-6,
            "xi": 1.0,
            "m": 2.0,
            "a1": 1.0,
            "a2": 0.0,
            "a3": 0.0,
            "eta_d": 0.0,
        }

        # Direct path (no normalization)
        decomp1 = SPALL(SE(ti_type=ti.f64))
        pf_direct = UniPF_Frac(params, decomp1, drive_mode="vol+", ti_type=ti.f64)

        # Normalized path
        canonical = normalize_pf_params(params)
        decomp2 = SPALL(SE(ti_type=ti.f64))
        pf_normed = UniPF_Frac(canonical, decomp2, drive_mode="vol+", ti_type=ti.f64)

        @ti.kernel
        def eval_both(d: ti.f64) -> ti.types.vector(2, ti.f64):
            return ti.Vector([pf_direct.omega(d), pf_normed.omega(d)])

        for d in [0.0, 0.25, 0.5, 0.75, 1.0]:
            result = eval_both(d)
            assert np.isclose(result[0], result[1], rtol=1e-12), (
                f"d={d}: direct={result[0]}, normed={result[1]}"
            )
