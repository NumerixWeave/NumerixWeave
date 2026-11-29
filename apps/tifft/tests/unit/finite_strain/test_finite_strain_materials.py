"""Finite-strain material configs: schema, ``formulation`` dispatch and the laws the factory builds.

``MaterialFactory.create(formulation="finite_strain")`` returns StVK, log-J
Neo-Hookean or ``J2FiniteStrain`` laws whose ``eval_pk1(F)`` matches
independent analytic oracles; unknown types and formulations fail loudly.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from pydantic import ValidationError

from ticonstit.HyperElastic import StVenantKirchhoff
from ticonstit.HyperElasticNeoHookeanLogJ import HyperElasticNeoHookeanLogJ
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    FFTSolverConfig,
    GridConfig,
    J2PlasticParams,
    MaterialConfig,
    MechanicsPhysicsConfig,
    NeoHookeanLogJParams,
)
from tifft.Sim_managers.factories import GridFactory, MaterialFactory, OperatorFactory

RTOL = 1e-10

# GooseFFT soft phase.
_K = 0.833
_MU = 0.386

_LOGJ_TYPE = "HyperElasticNeoHookeanLogJ"
_E, _NU = 210.0e9, 0.3

_CASE2_PLASTIC_PARAMS = {"K": 0.833e6, "mu": 0.386e6, "H": 0.004e6, "tauy0": 0.003e6}


def _eval_pk1(law, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(P, A)`` from ``law.eval_pk1(F)`` with ``A[i,j,k,l] = ∂P_ij/∂F_kl``."""
    p_field = ti.field(ti.f64, shape=(3, 3))
    a_field = ti.field(ti.f64, shape=81)
    f_in = ti.Matrix.field(3, 3, ti.f64, shape=())

    @ti.kernel
    def _run():
        P, A = law.eval_pk1(f_in[None])
        for i, j in ti.ndrange(3, 3):
            p_field[i, j] = P[i, j]
        for n in range(81):
            a_field[n] = A[n]

    f_in[None] = np.ascontiguousarray(F, dtype=np.float64)
    _run()
    return p_field.to_numpy(), a_field.to_numpy().reshape(3, 3, 3, 3)


def _elastic_material(**kwargs) -> MaterialConfig:
    return MaterialConfig(id=0, type="Elastic", Elastic=BulkShearElasticParams(**kwargs))


# ---------------------------------------------------------------------------
# formulation dispatch
# ---------------------------------------------------------------------------


def test_formulation_defaults_to_small_strain_and_rejects_unknown_values():
    assert MechanicsPhysicsConfig().formulation == "small_strain"
    assert MechanicsPhysicsConfig(formulation="finite_strain").formulation == "finite_strain"
    with pytest.raises(ValidationError):
        MechanicsPhysicsConfig(formulation="large_strain")  # type: ignore[arg-type]


def test_finite_strain_selects_the_nonsymmetric_green_operator_and_stvk():
    grid = GridFactory.build(GridConfig(dims=(4, 4, 4), spacing=0.25))
    gops = OperatorFactory.build(
        FFTSolverConfig(), grid=grid, nphases=2, formulation="finite_strain"
    )
    assert isinstance(gops, GOps)
    assert gops.formulation == "finite_strain"
    assert gops.apply_green == gops.Apply_Glocal2

    mats = MaterialFactory.create(
        [_elastic_material(K=166.7e3, G=76.9e3)], formulation="finite_strain"
    )
    assert mats and all(isinstance(v, StVenantKirchhoff) for v in mats.values())


def test_unknown_formulation_rejected_at_factories():
    grid = GridFactory.build(GridConfig(dims=(4, 4, 4), spacing=0.25))
    with pytest.raises(ValueError, match="unknown formulation"):
        OperatorFactory.build(FFTSolverConfig(), grid=grid, nphases=2, formulation="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown formulation"):
        MaterialFactory.create([_elastic_material(K=1.0, G=1.0)], formulation="bogus")  # type: ignore[arg-type]


def test_unknown_finite_strain_material_type_raises():
    mats = [MaterialConfig(id=0, type="NeoHookeanFiniteStrain", Elastic={"K": _K, "G": _MU})]
    with pytest.raises(NotImplementedError, match="finite_strain supports"):
        MaterialFactory.create(mats, formulation="finite_strain")


# ---------------------------------------------------------------------------
# St.-Venant–Kirchhoff: C4 = K·II + 2μ(I4s − ⅓II); E = ½(FᵀF − I); S = C4:E; P = F·S
# ---------------------------------------------------------------------------


def _C4_analytic(K: float, mu: float) -> np.ndarray:
    i = np.eye(3)
    I4 = np.einsum("il,jk->ijkl", i, i)
    I4rt = np.einsum("ik,jl->ijkl", i, i)
    II = np.einsum("ij,kl->ijkl", i, i)
    return K * II + 2.0 * mu * (0.5 * (I4 + I4rt) - II / 3.0)


def _stvk_S(F: np.ndarray) -> np.ndarray:
    E = 0.5 * (F.T @ F - np.eye(3))
    return np.einsum("ijkl,kl->ij", _C4_analytic(_K, _MU), E)


def _stvk_P(F: np.ndarray) -> np.ndarray:
    return F @ _stvk_S(F)


def _stvk_dPdF(F: np.ndarray) -> np.ndarray:
    """∂P_ij/∂F_kl = δ_ik S_lj + F_im C4_mjln F_kn."""
    S = _stvk_S(F)
    C4 = _C4_analytic(_K, _MU)
    return np.einsum("ik,lj->ijkl", np.eye(3), S) + np.einsum("im,mjln,kn->ijkl", F, C4, F)


def _stvk_dPdF_fd(F: np.ndarray, h: float = 1e-6) -> np.ndarray:
    A_fd = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for el in range(3):
            dF = np.zeros((3, 3))
            dF[k, el] = h
            A_fd[:, :, k, el] = (_stvk_P(F + dF) - _stvk_P(F - dF)) / (2.0 * h)
    return A_fd


def _sample_F(seed: int, scale: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.eye(3) + rng.normal(size=(3, 3)) * scale


def _shear_F() -> np.ndarray:
    F = _sample_F(21, 0.03)
    F[0, 1] += 0.12
    return F


def _large_shear_F() -> np.ndarray:
    F = np.eye(3)
    F[0, 1] = 1.0
    return F


_SAMPLE_FS = [
    ("identity", np.eye(3)),
    ("generic", _sample_F(7, 0.04)),
    ("shear01", _shear_F()),
    ("large_shear", _large_shear_F()),
]


def _factory_stvk():
    return MaterialFactory.create([_elastic_material(K=_K, G=_MU)], formulation="finite_strain")[0]


@pytest.mark.parametrize("label, F", _SAMPLE_FS)
def test_stvk_pk1_matches_analytic_oracle(label, F):
    P, _ = _eval_pk1(_factory_stvk(), F)
    np.testing.assert_allclose(P, _stvk_P(F), atol=1e-10, rtol=1e-10)
    if label == "identity":
        np.testing.assert_allclose(P, 0.0, atol=1e-12)


@pytest.mark.parametrize("label, F", _SAMPLE_FS)
def test_stvk_tangent_matches_closed_form_and_finite_difference(label, F):
    _, A = _eval_pk1(_factory_stvk(), F)
    np.testing.assert_allclose(A, _stvk_dPdF(F), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(A, _stvk_dPdF_fd(F), atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# log-J Neo-Hookean: P = μF + (λ ln J − μ) F⁻ᵀ
# ---------------------------------------------------------------------------


def _lame_from_E_nu(E: float, nu: float) -> tuple[float, float]:
    return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


def _logj_material(**block) -> MaterialConfig:
    return MaterialConfig(
        id=0,
        type=_LOGJ_TYPE,
        NeoHookeanLogJ=NeoHookeanLogJParams(model="neo_hookean_logj", **block),
    )


def _build_logj(**block):
    return MaterialFactory.create([_logj_material(**block)], formulation="finite_strain")[0]


def _logj_P_A(F: np.ndarray, lam: float, mu: float):
    F_invT = np.linalg.inv(F).T
    coeff = lam * float(np.log(np.linalg.det(F))) - mu
    P = mu * F + coeff * F_invT
    eye = np.eye(3)
    A = (
        mu * np.einsum("ik,jl->ijkl", eye, eye)
        + lam * np.einsum("ij,kl->ijkl", F_invT, F_invT)
        - coeff * np.einsum("il,kj->ijkl", F_invT, F_invT)
    )
    return P, A


def test_logj_lame_block_builds_the_law_with_its_moduli():
    law = _build_logj(lam=4.0e9, mu=2.0e9)
    assert isinstance(law, HyperElasticNeoHookeanLogJ)
    assert (law.lam, law.mu) == (4.0e9, 2.0e9)
    assert law.requires_history is False
    assert law.stress_measure == "pk1"
    assert law.reference_stress_scale() == pytest.approx(8.0e9, rel=0.0)


def test_logj_e_nu_block_converts_to_lame():
    law = _build_logj(E=_E, nu=_NU)
    expected_lam, expected_mu = _lame_from_E_nu(_E, _NU)
    assert law.lam == pytest.approx(expected_lam, rel=RTOL)
    assert law.mu == pytest.approx(expected_mu, rel=RTOL)


def test_logj_requested_dtype_reaches_the_law():
    assert _build_logj(lam=1.0, mu=1.0).float_ti is ti.f64
    law_f32 = MaterialFactory.create(
        [_logj_material(lam=1.0, mu=1.0)], ti_type=ti.f32, formulation="finite_strain"
    )[0]
    assert law_f32.float_ti is ti.f32


def test_logj_factory_law_matches_analytic_oracle():
    law = _build_logj(E=_E, nu=_NU)
    lam, mu = _lame_from_E_nu(_E, _NU)
    F = np.array([[1.05, 0.2, -0.03], [-0.1, 0.98, 0.07], [0.02, -0.05, 1.02]])
    P_ti, A_ti = _eval_pk1(law, F)
    P_ref, A_ref = _logj_P_A(F, lam, mu)
    np.testing.assert_allclose(P_ti, P_ref, rtol=RTOL, atol=1e-4)
    np.testing.assert_allclose(A_ti, A_ref, rtol=RTOL, atol=1e-4)


@pytest.mark.parametrize(
    "block, match",
    [
        ({"E": _E, "mu": 1.0}, "never a mixture"),
        ({"lam": 1.0}, "BOTH 'lam' and 'mu'"),
        ({"nu": 0.3}, "BOTH 'E' and 'nu'"),
        ({}, "is required"),
        ({"lam": -3.0, "mu": 1.0}, "P-wave"),
    ],
)
def test_logj_parameter_block_is_fail_closed(block, match):
    with pytest.raises(ValidationError, match=match):
        NeoHookeanLogJParams(model="neo_hookean_logj", **block)


def test_logj_type_and_block_require_each_other():
    with pytest.raises(ValidationError, match="requires a 'NeoHookeanLogJ'"):
        MaterialConfig(id=0, type=_LOGJ_TYPE)
    with pytest.raises(ValidationError, match="only valid for"):
        MaterialConfig(
            id=0,
            type="Elastic",
            NeoHookeanLogJ=NeoHookeanLogJParams(model="neo_hookean_logj", lam=1.0, mu=1.0),
        )


def test_logj_rejects_a_small_strain_plastic_block():
    with pytest.raises(ValidationError, match="does not accept"):
        MaterialConfig(
            id=0,
            type=_LOGJ_TYPE,
            NeoHookeanLogJ=NeoHookeanLogJParams(model="neo_hookean_logj", lam=1.0, mu=1.0),
            Plastic={"type": "PowerLawModel"},
        )


def test_finite_strain_with_linear_composite_descriptors_raises():
    from tifft.Sim_managers.factories.material_factory import (
        generate_composite_boxel_runtime_configs,
    )

    with pytest.raises(ValueError, match="finite composite families"):
        MaterialFactory.create(
            [_logj_material(lam=1.0, mu=1.0)],
            formulation="finite_strain",
            composite_materials=generate_composite_boxel_runtime_configs(),
        )


# ---------------------------------------------------------------------------
# J2FiniteStrain schema (H, tauy0 plus K/mu inside the Plastic block)
# ---------------------------------------------------------------------------


def _j2(plastic: dict | None = None, **extra) -> MaterialConfig:
    data = {"id": 0, "type": "J2FiniteStrain", **extra}
    if plastic is not None:
        data["Plastic"] = plastic
    return MaterialConfig.model_validate(data)


def test_j2_finite_strain_params_accepted():
    mat = _j2(_CASE2_PLASTIC_PARAMS, phase="matrix")
    assert isinstance(mat.Plastic, J2PlasticParams)
    assert pytest.approx(0.833e6) == mat.Plastic.K
    assert mat.Plastic.mu == pytest.approx(0.386e6)
    assert pytest.approx(0.004e6) == mat.Plastic.H
    assert mat.Plastic.tauy0 == pytest.approx(0.003e6)
    assert mat.Elastic is None


def test_j2_finite_strain_rejects_a_separate_elastic_block():
    with pytest.raises(ValidationError) as exc_info:
        _j2(_CASE2_PLASTIC_PARAMS, Elastic={"K": 1.0e6, "G": 0.5e6})
    assert "J2FiniteStrain" in str(exc_info.value)
    assert "Elastic" in str(exc_info.value)


@pytest.mark.parametrize("missing", ["H", "tauy0"])
def test_j2_finite_strain_missing_parameter_rejected(missing):
    plastic = {k: v for k, v in _CASE2_PLASTIC_PARAMS.items() if k != missing}
    with pytest.raises(ValidationError, match=missing):
        _j2(plastic)


def test_j2_finite_strain_missing_plastic_block_rejected():
    with pytest.raises(ValidationError, match="Plastic"):
        _j2()


def test_j2_hardening_zero_accepted_negative_rejected():
    assert _j2({**_CASE2_PLASTIC_PARAMS, "H": 0.0}).Plastic.H == 0.0
    with pytest.raises(ValidationError):
        _j2({**_CASE2_PLASTIC_PARAMS, "H": -1.0})


def test_j2_non_positive_yield_stress_rejected():
    with pytest.raises(ValidationError):
        _j2({**_CASE2_PLASTIC_PARAMS, "tauy0": 0.0})


def test_plastic_block_on_elastic_type_rejected():
    with pytest.raises(ValidationError) as exc_info:
        MaterialConfig.model_validate(
            {
                "id": 0,
                "type": "Elastic",
                "Elastic": {"K": 1.0e6, "G": 0.5e6},
                "Plastic": _CASE2_PLASTIC_PARAMS,
            }
        )
    message = str(exc_info.value)
    assert "type='Elastic' does not accept" in message
    assert "small-strain 'Plastic' hardening block" in message
