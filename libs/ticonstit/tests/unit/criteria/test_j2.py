"""Analytical J2 criterion tests in raw tensorial Voigt coordinates."""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.bricks.behaviour_factory import build_evp_behaviour
from ticonstit.bricks.j2_behaviour import J2RadialReturnBehaviour
from ticonstit.criteria import (
    CRITERION_DEVICE_CONTRACT,
    CRITERION_TABLE,
    CriterionTraits,
    J2Criterion,
    validate_criterion_type,
)
from ticonstit.MechBase import MechBase

_G = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_P_DEV = np.eye(6)
_P_DEV[:3, :3] -= 1.0 / 3.0
_C_RAW = np.array(
    [
        [220.0, 65.0, 55.0, 0.0, 0.0, 0.0],
        [65.0, 195.0, 45.0, 0.0, 0.0, 0.0],
        [55.0, 45.0, 175.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 82.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 106.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 134.0],
    ],
    dtype=np.float64,
)
_STRESS_PANEL = (
    np.array([140.0, -30.0, -110.0, 12.0, -7.0, 5.0]),
    np.array([85.0, -20.0, 15.0, -3.0, 11.0, -6.0]),
    np.array([42.0, 42.0, 42.0, 9.0, -4.0, 2.0]),
)


class _ElasticCarrier:
    def raw_voigt_matrix(self):
        return _C_RAW.copy()


class _HardeningCarrier:
    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        return 1.0e9, 1.0, 1.0, 0.0, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return 1.0e9, 0.0

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return 0.0

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _StressModel:
    elastic = _ElasticCarrier()
    plastic = _HardeningCarrier()


class _FactoryContext:
    ti_type = ti.f64


_J2 = J2Criterion()
_MECH_F64 = MechBase(is_eng=2, ti_type=ti.f64)
_MECH_F32 = MechBase(is_eng=2, ti_type=ti.f32)
# The block owns parameter fields, so the module runtime builds it after ti.init.
_GENERIC_BLOCK = None


@ti.kernel
def _evaluate_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=1),
    vectors: ti.types.ndarray(dtype=ti.f64, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    q_value = _J2.value(sigma, 0.37, 0.0)
    q_grad, normal_grad, q_p_grad = _J2.value_grad(sigma, 0.37, 0.0)
    q, normal, H_ss, q_p, n_p = _J2.value_grad_hess(sigma, 0.37, 0.0)
    deviator = sigma
    hydro = (sigma[0] + sigma[1] + sigma[2]) / 3.0
    for i in ti.static(range(3)):
        deviator[i] -= hydro
    q_fast, normal_fast = _MECH_F64._vm_and_normal(deviator)

    scalars[0] = q
    scalars[1] = q_p
    scalars[2] = q_fast
    scalars[3] = q_value
    scalars[4] = q_grad
    scalars[5] = q_p_grad
    for i in ti.static(range(6)):
        vectors[0, i] = normal[i]
        vectors[1, i] = n_p[i]
        vectors[2, i] = normal_fast[i]
        vectors[3, i] = normal_grad[i]
        for j in ti.static(range(6)):
            hessian[i, j] = H_ss[i, j]


@ti.kernel
def _evaluate_f32(
    sigma_in: ti.types.ndarray(dtype=ti.f32, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=1),
    vectors: ti.types.ndarray(dtype=ti.f32, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    q_value = _J2.value(sigma, 0.37, 0.0)
    q_grad, normal_grad, q_p_grad = _J2.value_grad(sigma, 0.37, 0.0)
    q, normal, H_ss, q_p, n_p = _J2.value_grad_hess(sigma, 0.37, 0.0)
    deviator = sigma
    hydro = (sigma[0] + sigma[1] + sigma[2]) / 3.0
    for i in ti.static(range(3)):
        deviator[i] -= hydro
    q_fast, normal_fast = _MECH_F32._vm_and_normal(deviator)

    scalars[0] = q
    scalars[1] = q_p
    scalars[2] = q_fast
    scalars[3] = q_value
    scalars[4] = q_grad
    scalars[5] = q_p_grad
    for i in ti.static(range(6)):
        vectors[0, i] = normal[i]
        vectors[1, i] = n_p[i]
        vectors[2, i] = normal_fast[i]
        vectors[3, i] = normal_grad[i]
        for j in ti.static(range(6)):
            hessian[i, j] = H_ss[i, j]


@ti.kernel
def _drive_generic_elastic_f64(
    sigma_n_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    delta_eps_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    stress_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    tangent_out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma_n = ti.Vector([sigma_n_in[i] for i in ti.static(range(6))])
    delta_eps = ti.Vector([delta_eps_in[i] for i in ti.static(range(6))])
    (
        stress,
        peeq,
        edot,
        q,
        j2_fast,
        dlam,
        work,
        iterations,
        substeps,
        converged,
        tangent,
    ) = _GENERIC_BLOCK.update_with_tangent(sigma_n, delta_eps, 0.37, 0.25, 300.0, 0.7, 0.0)
    for i in ti.static(range(6)):
        stress_out[i] = stress[i]
        for j in ti.static(range(6)):
            tangent_out[i, j] = tangent[i, j]
    scalars_out[0] = peeq
    scalars_out[1] = edot
    scalars_out[2] = q
    scalars_out[3] = j2_fast
    scalars_out[4] = dlam
    scalars_out[5] = work
    scalars_out[6] = ti.cast(iterations, ti.f64)
    scalars_out[7] = ti.cast(substeps, ti.f64)
    scalars_out[8] = 1.0 if converged else 0.0


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    global _GENERIC_BLOCK
    _GENERIC_BLOCK = AssociativeAnisotropicPlasticityBlock(
        stress_model=_StressModel(), criterion=_J2, ti_type=ti.f64
    )
    yield
    gc.collect()
    ti.reset()


def _numpy_j2(stress):
    sigma = np.asarray(stress, dtype=np.float64)
    deviator = _P_DEV @ sigma
    q = np.sqrt(1.5 * deviator @ _G @ deviator)
    normal = 1.5 * deviator / q
    hessian = 1.5 * _P_DEV / q - 2.25 * np.outer(deviator, _G @ deviator) / q**3
    return q, normal, hessian


def _evaluate(stress, dtype=np.float64):
    sigma = np.asarray(stress, dtype=dtype)
    scalars = np.empty(6, dtype=dtype)
    vectors = np.empty((4, 6), dtype=dtype)
    hessian = np.empty((6, 6), dtype=dtype)
    kernel = _evaluate_f64 if dtype is np.float64 else _evaluate_f32
    kernel(sigma, scalars, vectors, hessian)
    return scalars, vectors, hessian


def test_host_contract_traits_parameter_validation_and_deferred_binding():
    assert _J2.name == "j2"
    assert _J2.device_contract is CRITERION_DEVICE_CONTRACT
    assert (
        CriterionTraits(
            pressure_insensitive=_J2.pressure_insensitive,
            homogeneous_degree=_J2.homogeneous_degree,
            associative=_J2.associative,
            evolving=_J2.evolving,
            asymmetric=_J2.asymmetric,
            sigma_ref=_J2.sigma_ref,
        )
        == CriterionTraits()
    )
    _J2.validate_params({})
    with pytest.raises(ValueError, match="unknown keys"):
        _J2.validate_params({"unused": 1.0})
    with pytest.raises(TypeError, match="must be a mapping"):
        _J2.validate_params(None)
    assert _J2.make_param_type(ti.f32) == ti.f32
    validate_criterion_type(J2Criterion, expected=CRITERION_TABLE["j2"])
    bound = CRITERION_TABLE["j2"].bind(J2Criterion)
    assert bound.implementation is J2Criterion
    assert CRITERION_TABLE["j2"].implementation is None


@pytest.mark.parametrize("stress", _STRESS_PANEL)
def test_value_and_tensor_normal_match_independent_and_optimized_j2(stress):
    expected_q, expected_normal, expected_hessian = _numpy_j2(stress)
    scalars, vectors, hessian = _evaluate(stress)

    np.testing.assert_allclose(scalars[0], expected_q, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(vectors[0], expected_normal, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(hessian, expected_hessian, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(scalars[0], scalars[2], rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(vectors[0], vectors[2], rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_array_equal(scalars[[3, 4]], np.full(2, scalars[0]))
    np.testing.assert_array_equal(vectors[3], vectors[0])
    assert scalars[1] == 0.0
    assert scalars[5] == 0.0
    np.testing.assert_array_equal(vectors[1], np.zeros(6))


def test_analytical_hessian_matches_raw_coordinate_finite_difference():
    stress = np.array([123.0, -44.0, 19.0, 8.0, -13.0, 5.0])
    _, _, analytical = _evaluate(stress)
    step = 2.0e-5 * np.max(np.abs(stress))
    finite_difference = np.empty((6, 6))
    for j in range(6):
        perturbation = np.zeros(6)
        perturbation[j] = step
        _, plus_vectors, _ = _evaluate(stress + perturbation)
        _, minus_vectors, _ = _evaluate(stress - perturbation)
        finite_difference[:, j] = (plus_vectors[0] - minus_vectors[0]) / (2.0 * step)

    np.testing.assert_allclose(analytical, finite_difference, rtol=3.0e-9, atol=3.0e-11)


def test_mixed_shear_order_metric_conversion_hydro_invariance_and_f32():
    stress = np.array([91.0, -38.0, 17.0, 3.0, -11.0, 7.0])
    shifted = stress + np.array([73.0, 73.0, 73.0, 0.0, 0.0, 0.0])
    scalars, vectors, hessian = _evaluate(stress)
    shifted_scalars, shifted_vectors, shifted_hessian = _evaluate(shifted)
    f32_scalars, f32_vectors, f32_hessian = _evaluate(stress, np.float32)
    expected_q, expected_normal, expected_hessian = _numpy_j2(stress)

    np.testing.assert_allclose(shifted_scalars[0], scalars[0], rtol=1.0e-14)
    np.testing.assert_allclose(shifted_vectors[0], vectors[0], rtol=1.0e-14)
    np.testing.assert_allclose(shifted_hessian, hessian, rtol=1.0e-14)
    np.testing.assert_allclose(f32_scalars[0], expected_q, rtol=2.0e-6)
    np.testing.assert_allclose(f32_vectors[0], expected_normal, rtol=2.0e-6)
    np.testing.assert_allclose(f32_hessian, expected_hessian, rtol=3.0e-6, atol=1.0e-8)

    coordinate_gradient = _G @ vectors[0]
    assert not np.allclose(coordinate_gradient[3:], vectors[0, 3:])
    assert not np.allclose(vectors[0, 3:], vectors[0, [4, 5, 3]])
    assert not np.allclose(hessian, hessian.T)


def test_hydrostatic_exact_zero_and_derivative_free():
    stress = np.array([42.0, 42.0, 42.0, 0.0, 0.0, 0.0])
    scalars, vectors, hessian = _evaluate(stress)

    # q is exact zero on every criterion path; scalars[2] is the MechBase fast
    # path (`_vm_and_normal`), which keeps its own sqrt(1.5e-20) floor.
    assert scalars[0] == 0.0
    assert scalars[3] == 0.0
    assert scalars[4] == 0.0
    np.testing.assert_allclose(scalars[2], np.sqrt(1.5e-20))
    # Gradients stay finite and vanish at the apex (q_safe protects the
    # denominators without leaking into the value).
    assert np.all(np.isfinite(vectors))
    assert np.all(np.isfinite(hessian))
    np.testing.assert_array_equal(vectors[[0, 1, 3]], np.zeros((3, 6)))
    # Row 2 is the MechBase fast path, 1.5 * s / sqrt(max(1.5 s:s, 1.5e-20)). On CUDA the
    # hydrostatic subtraction is a fused reciprocal multiply, so s keeps a residual of
    # |sigma| * 2**-54 per component (fast-math off included) that the 1.5e-20 floor
    # amplifies by 1.5 / sqrt(1.5e-20): 2.9e-5 for sigma = 42 (CUDA). Budget
    # three ulps of sigma through that amplification; a leak of the floor into the value
    # would be order one.
    normal_floor = 1.5 * 3.0 * np.finfo(np.float64).eps * 42.0 / np.sqrt(1.5e-20)
    np.testing.assert_allclose(vectors[2], np.zeros(6), rtol=0.0, atol=normal_floor)
    np.testing.assert_array_equal(hessian, np.zeros((6, 6)))
    assert scalars[1] == 0.0
    assert scalars[5] == 0.0


def test_real_j2_criterion_uses_generic_elastic_seam_without_replacing_fast_path():
    explicit_generic = build_evp_behaviour(
        {
            "Behaviour": {"model": "AssociativeAnisotropicPlasticity"},
            "Criterion": {"model": "j2"},
        },
        stress_model=_StressModel(),
        criterion=_J2,
        context=_FactoryContext(),
    )
    optimized = build_evp_behaviour(
        {"Criterion": {"model": "j2"}},
        stress_model=_StressModel(),
        criterion=_J2,
        context=_FactoryContext(),
    )
    assert isinstance(explicit_generic, AssociativeAnisotropicPlasticityBlock)
    assert isinstance(optimized, J2RadialReturnBehaviour)

    sigma_n = np.array([12.0, -7.0, 4.0, 1.5, -2.5, 3.5])
    delta_eps = np.array([0.03, -0.012, 0.007, 0.011, -0.017, 0.023])
    stress = np.empty(6)
    tangent = np.empty((6, 6))
    scalars = np.empty(9)
    _drive_generic_elastic_f64(sigma_n, delta_eps, stress, tangent, scalars)

    expected_stress = sigma_n + _C_RAW @ delta_eps
    expected_q, _, _ = _numpy_j2(expected_stress)
    np.testing.assert_allclose(stress, expected_stress, rtol=0.0, atol=1.0e-14)
    np.testing.assert_array_equal(tangent, _C_RAW)
    np.testing.assert_allclose(scalars[2], expected_q, rtol=1.0e-13)
    np.testing.assert_allclose(scalars[3], expected_q, rtol=1.0e-13)
    np.testing.assert_allclose(
        scalars,
        np.array([0.37, 0.0, expected_q, expected_q, 0.0, 0.0, 0.0, 1.0, 1.0]),
        rtol=1.0e-13,
        atol=1.0e-14,
    )
