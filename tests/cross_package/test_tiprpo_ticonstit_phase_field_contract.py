"""Real ticonstit ↔ tiprpo phase-field contract integration tests."""

import gc
from dataclasses import asdict

import numpy as np
import pytest

from ticonstit.PFF import UniPF_Frac, normalize_pf_params
from ticonstit.PFF.decomposition_adapter import SPALL
from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
from tiprpo.pre.damage_seeding.contracts import PFCanonicalParams
from tiprpo.pre.damage_seeding.patterns import DamagePatterns3D
from tiprpo.pre.damage_seeding.pf_czm import PFCZMSeederFFT


@pytest.fixture(scope="module")
def taichi_cpu_f64():
    """Provide an isolated f64 CPU Taichi runtime for this integration module."""
    import taichi as ti

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    try:
        yield ti
    finally:
        gc.collect()
        ti.reset()


@pytest.mark.integration
def test_ticonstit_normalized_params_match_tiprpo_and_unipf_evaluators(taichi_cpu_f64) -> None:
    """A Zhang-normalized ticonstit argpack agrees with both evaluator implementations."""
    ti = taichi_cpu_f64
    normalized = normalize_pf_params(
        {
            "model": "zhang_spall_pfczm",
            "Gf": 2.7e3,
            "ft": 1.0e9,
            "b": 5.0e-4,
        },
        elastic_K=124.0e9 / (3.0 * (1.0 - 2.0 * 0.34)),
    )
    tiprpo_params = PFCanonicalParams(**normalized)
    unipf = UniPF_Frac(
        normalized,
        SPALL(StrainEnergyDecomposition(ti_type=ti.f64)),
        drive_mode="vol+",
        ti_type=ti.f64,
    )
    samples = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0], dtype=np.float64)
    unipf_values = np.empty((samples.size, 2), dtype=np.float64)

    @ti.kernel
    def evaluate(
        damage: ti.types.ndarray(dtype=ti.f64, ndim=1),
        values: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        for index in range(damage.shape[0]):
            values[index, 0] = unipf.dalpha(damage[index])
            values[index, 1] = unipf.domega(damage[index])

    evaluate(samples, unipf_values)

    np.testing.assert_allclose(tiprpo_params.dalpha(samples), unipf_values[:, 0], rtol=1e-10)
    np.testing.assert_allclose(
        tiprpo_params.domega(samples), unipf_values[:, 1], rtol=1e-10, atol=1e-30
    )


@pytest.mark.integration
def test_ticonstit_sourced_penny_crack_seed_matches_builtin_czm_field() -> None:
    """Canonical ticonstit params reproduce every built-in penny-crack seed field."""
    seeder_kwargs = {
        "ell0": 0.3,
        "Gf": 1.2,
        "ft": 1.0,
        "E0": 100.0,
        "default_spacing": 0.2,
    }
    builtin = PFCZMSeederFFT(**seeder_kwargs)
    normalized = normalize_pf_params({"model": "canonical", **asdict(builtin.law)})
    canonical = PFCZMSeederFFT(**seeder_kwargs, law=PFCanonicalParams(**normalized))
    xyz = np.zeros(3)
    penny_crack = DamagePatterns3D.penny_shaped_crack(
        center=xyz,
        normal=np.array([0.0, 0.0, 1.0]),
        radius=0.35,
        ell0=builtin.ell0,
        profile="exp",
    )
    run_kwargs = {
        "d0": float(penny_crack.eval(xyz.reshape(1, 3))[0]),
        "xyz": xyz,
        "d": None,
        "Npoints": np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.2]]),
        "grid_size": (8, 8, 8),
        "spacing": 0.2,
        "d_func": penny_crack.eval,
    }
    builtin_result = builtin.run(**run_kwargs)
    canonical_result = canonical.run(**run_kwargs)

    for field in (
        "d_points",
        "H_points",
        "H_seed_floor_points",
        "grad_d_points",
        "lap_d_points",
    ):
        np.testing.assert_array_equal(
            getattr(canonical_result, field), getattr(builtin_result, field)
        )
