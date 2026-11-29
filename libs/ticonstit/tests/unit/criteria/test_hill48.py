"""Hill48Criterion in raw tensorial Voigt coordinates and its HillPlasticity wrapper."""

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.criteria import (
    CRITERION_DEVICE_CONTRACT,
    CRITERION_TABLE,
    CriterionTraits,
    Hill48Criterion,
    J2Criterion,
    validate_criterion_type,
)
from ticonstit.Stress_models.HillPlasticity import HillPlasticity

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_COEFFS = (0.71, 0.43, 0.62, 1.37, 1.19, 1.83)
_J2_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
_Q2_FLOOR = 1.5e-20
_D = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_STRESS_PANEL = (
    np.array([137.0, -41.0, 22.0, 8.0, -13.0, 5.0]),
    np.array([44.0, 77.0, -26.0, -7.0, 3.0, 11.0]),
    np.array([35.0, 35.0, 35.0, 9.0, -4.0, 2.0]),
)
_ZERO_COEFFICIENT_SETS = (
    *tuple(
        tuple(0.0 if index == zero_index else value for index, value in enumerate(_COEFFS))
        for zero_index in range(6)
    ),
    (0.0,) * 6,
)


class _ElasticCarrier:
    mu = 1.0
    Lame = 1.0


_HILL_F64 = Hill48Criterion(_COEFFS, ti.f64)
_HILL_F32 = Hill48Criterion(_COEFFS, ti.f32)
_HILL_ISO_F64 = Hill48Criterion(_J2_COEFFS, ti.f64)
_J2 = J2Criterion()
# The wrappers own parameter fields, so the module runtime builds them after ti.init.
_LEGACY_F64 = None
_LEGACY_F32 = None


@ti.kernel
def _evaluate_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=1),
    vectors: ti.types.ndarray(dtype=ti.f64, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    q_value = _HILL_F64.value(sigma, 0.37, criterion_row(_HILL_F64))
    q_grad, normal_grad, q_p_grad = _HILL_F64.value_grad(sigma, 0.37, criterion_row(_HILL_F64))
    q, normal, H_ss, q_p, n_p = _HILL_F64.value_grad_hess(sigma, 0.37, criterion_row(_HILL_F64))
    q_legacy = _LEGACY_F64._sigma_eq(sigma)
    normal_legacy = _LEGACY_F64._flow_dir(sigma, q_legacy)

    scalars[0] = q
    scalars[1] = q_value
    scalars[2] = q_grad
    scalars[3] = q_p
    scalars[4] = q_p_grad
    scalars[5] = q_legacy
    for i in ti.static(range(6)):
        vectors[0, i] = normal[i]
        vectors[1, i] = normal_grad[i]
        vectors[2, i] = n_p[i]
        vectors[3, i] = normal_legacy[i]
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
    q_value = _HILL_F32.value(sigma, 0.37, criterion_row(_HILL_F32))
    q_grad, normal_grad, q_p_grad = _HILL_F32.value_grad(sigma, 0.37, criterion_row(_HILL_F32))
    q, normal, H_ss, q_p, n_p = _HILL_F32.value_grad_hess(sigma, 0.37, criterion_row(_HILL_F32))
    q_legacy = _LEGACY_F32._sigma_eq(sigma)
    normal_legacy = _LEGACY_F32._flow_dir(sigma, q_legacy)

    scalars[0] = q
    scalars[1] = q_value
    scalars[2] = q_grad
    scalars[3] = q_p
    scalars[4] = q_p_grad
    scalars[5] = q_legacy
    for i in ti.static(range(6)):
        vectors[0, i] = normal[i]
        vectors[1, i] = normal_grad[i]
        vectors[2, i] = n_p[i]
        vectors[3, i] = normal_legacy[i]
        for j in ti.static(range(6)):
            hessian[i, j] = H_ss[i, j]


@ti.kernel
def _evaluate_isotropic_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=1),
    vectors: ti.types.ndarray(dtype=ti.f64, ndim=2),
    hill_hessian: ti.types.ndarray(dtype=ti.f64, ndim=2),
    j2_hessian: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    # One name per unused return: see lesson L501
    q_hill, n_hill, H_hill, _q_p_hill, _n_p_hill = _HILL_ISO_F64.value_grad_hess(
        sigma, 0.0, criterion_row(_HILL_ISO_F64)
    )
    q_j2, n_j2, H_j2, _q_p_j2, _n_p_j2 = _J2.value_grad_hess(sigma, 0.0, criterion_row(_J2))
    scalars[0] = q_hill
    scalars[1] = q_j2
    for i in ti.static(range(6)):
        vectors[0, i] = n_hill[i]
        vectors[1, i] = n_j2[i]
        for j in ti.static(range(6)):
            hill_hessian[i, j] = H_hill[i, j]
            j2_hessian[i, j] = H_j2[i, j]


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    global _LEGACY_F64, _LEGACY_F32
    _LEGACY_F64 = HillPlasticity(_ElasticCarrier(), object(), _COEFFS, ti_type=ti.f64)
    _LEGACY_F32 = HillPlasticity(_ElasticCarrier(), object(), _COEFFS, ti_type=ti.f32)
    yield
    gc.collect()
    ti.reset()


def _metric(coeffs):
    F, G, H, L, M, N = coeffs
    return np.array(
        [
            [G + H, -H, -G, 0.0, 0.0, 0.0],
            [-H, F + H, -F, 0.0, 0.0, 0.0],
            [-G, -F, F + G, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, N, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, M, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, L],
        ]
    )


def _numpy_hill(stress, coeffs=_COEFFS):
    sigma = np.asarray(stress, dtype=np.float64)
    metric = _metric(coeffs)
    metric_sigma = metric @ sigma
    q_squared = sigma @ _D @ metric_sigma
    if q_squared <= _Q2_FLOOR:
        return np.sqrt(_Q2_FLOOR), np.zeros(6), np.zeros((6, 6))
    q = np.sqrt(q_squared)
    normal = metric_sigma / q
    hessian = metric / q - np.outer(metric_sigma, _D @ metric_sigma) / q**3
    return q, normal, hessian


def _evaluate(stress, dtype=np.float64):
    sigma = np.asarray(stress, dtype=dtype)
    scalars = np.empty(6, dtype=dtype)
    vectors = np.empty((4, 6), dtype=dtype)
    hessian = np.empty((6, 6), dtype=dtype)
    kernel = _evaluate_f64 if dtype is np.float64 else _evaluate_f32
    kernel(sigma, scalars, vectors, hessian)
    return scalars, vectors, hessian


def test_host_contract_traits_coefficients_and_deferred_binding():
    criterion = Hill48Criterion(_COEFFS, ti.f64)
    assert criterion.name == "hill48"
    assert criterion.device_contract is CRITERION_DEVICE_CONTRACT
    assert (
        CriterionTraits(
            pressure_insensitive=criterion.pressure_insensitive,
            homogeneous_degree=criterion.homogeneous_degree,
            associative=criterion.associative,
            evolving=criterion.evolving,
            asymmetric=criterion.asymmetric,
            sigma_ref=criterion.sigma_ref,
        )
        == CriterionTraits()
    )
    assert criterion.coeffs == _COEFFS
    criterion.validate_params({})
    with pytest.raises(ValueError, match="unknown keys"):
        criterion.validate_params({"F": 0.71})
    row_type = criterion.make_param_type(ti.f32)
    assert (row_type.n, row_type.dtype) == (6, ti.f32)
    assert criterion.param_row == _COEFFS
    assert criterion.encode_palette_row(dict(zip("FGHLMN", _COEFFS, strict=True))) == list(_COEFFS)
    validate_criterion_type(Hill48Criterion, expected=CRITERION_TABLE["hill48"])
    bound = CRITERION_TABLE["hill48"].bind(Hill48Criterion)
    assert bound.implementation is Hill48Criterion
    assert CRITERION_TABLE["hill48"].implementation is None


@pytest.mark.parametrize(
    "coeffs",
    [
        (0.5,) * 5,
        (0.5,) * 7,
        (0.5, 0.5, True, 1.5, 1.5, 1.5),
        (0.5, 0.5, np.nan, 1.5, 1.5, 1.5),
        (0.5, 0.5, np.inf, 1.5, 1.5, 1.5),
        (0.5, 0.5, -np.inf, 1.5, 1.5, 1.5),
        (0.5, -0.1, 0.5, 1.5, 1.5, 1.5),
        *_ZERO_COEFFICIENT_SETS,
        "not-coefficients",
    ],
)
def test_invalid_coefficients_fail_before_kernel_materialization(coeffs):
    with pytest.raises((TypeError, ValueError)):
        Hill48Criterion(coeffs, ti.f64)


@pytest.mark.parametrize("stress", _STRESS_PANEL)
def test_value_tensor_normal_hessian_match_independent_and_legacy_oracles(stress):
    expected_q, expected_normal, expected_hessian = _numpy_hill(stress)
    scalars, vectors, hessian = _evaluate(stress)

    np.testing.assert_allclose(scalars[:3], expected_q, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(
        vectors[:2], np.tile(expected_normal, (2, 1)), rtol=1.0e-13, atol=1.0e-13
    )
    np.testing.assert_allclose(hessian, expected_hessian, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(scalars[5], expected_q, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(vectors[3], expected_normal, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_array_equal(scalars[3:5], np.zeros(2))
    np.testing.assert_array_equal(vectors[2], np.zeros(6))


def test_analytical_hessian_matches_raw_coordinate_finite_difference():
    stress = np.array([119.0, -53.0, 17.0, 7.0, -12.0, 4.0])
    _, _, analytical = _evaluate(stress)
    step = 2.0e-5 * np.max(np.abs(stress))
    finite_difference = np.empty((6, 6))
    for j in range(6):
        perturbation = np.zeros(6)
        perturbation[j] = step
        _, plus_vectors, _ = _evaluate(stress + perturbation)
        _, minus_vectors, _ = _evaluate(stress - perturbation)
        finite_difference[:, j] = (plus_vectors[0] - minus_vectors[0]) / (2.0 * step)

    np.testing.assert_allclose(analytical, finite_difference, rtol=4.0e-9, atol=4.0e-11)
    assert not np.allclose(analytical, analytical.T)


def test_raw_shear_order_weights_and_engineering_mutations_are_detected():
    shear_coefficients = (_COEFFS[5], _COEFFS[4], _COEFFS[3])
    wrong_order = (_COEFFS[3], _COEFFS[4], _COEFFS[5])
    observed = []
    for index, coefficient in zip((3, 4, 5), shear_coefficients, strict=True):
        stress = np.zeros(6)
        stress[index] = 7.0
        scalars, _, _ = _evaluate(stress)
        expected = np.sqrt(2.0 * coefficient * stress[index] ** 2)
        np.testing.assert_allclose(scalars[0], expected, rtol=1.0e-13)
        observed.append(scalars[0])

    assert len(set(observed)) == 3
    wrong_order_values = [np.sqrt(2.0 * c * 7.0**2) for c in wrong_order]
    assert not np.allclose(observed, wrong_order_values)
    engineering_mutation = [np.sqrt(8.0 * c * 7.0**2) for c in shear_coefficients]
    assert not np.allclose(observed, engineering_mutation)


def test_isotropic_coefficients_reduce_to_j2_value_normal_and_hessian():
    stress = np.array([103.0, -47.0, 26.0, 9.0, -5.0, 13.0])
    scalars = np.empty(2)
    vectors = np.empty((2, 6))
    hill_hessian = np.empty((6, 6))
    j2_hessian = np.empty((6, 6))
    _evaluate_isotropic_f64(stress, scalars, vectors, hill_hessian, j2_hessian)

    np.testing.assert_allclose(scalars[0], scalars[1], rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(vectors[0], vectors[1], rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(hill_hessian, j2_hessian, rtol=1.0e-14, atol=1.0e-14)


def test_hydrostatic_exact_zero_invariance_and_f32_cpu():
    stress = np.array([91.0, -38.0, 17.0, 3.0, -11.0, 7.0])
    shifted = stress + np.array([73.0, 73.0, 73.0, 0.0, 0.0, 0.0])
    scalars, vectors, hessian = _evaluate(stress)
    shifted_scalars, shifted_vectors, shifted_hessian = _evaluate(shifted)
    f32_scalars, f32_vectors, f32_hessian = _evaluate(stress, np.float32)
    expected_q, expected_normal, expected_hessian = _numpy_hill(stress)

    np.testing.assert_allclose(shifted_scalars[0], scalars[0], rtol=1.0e-14)
    np.testing.assert_allclose(shifted_vectors[0], vectors[0], rtol=1.0e-14)
    np.testing.assert_allclose(shifted_hessian, hessian, rtol=1.0e-14)
    np.testing.assert_allclose(f32_scalars[0], expected_q, rtol=2.0e-6)
    np.testing.assert_allclose(f32_vectors[0], expected_normal, rtol=2.0e-6)
    np.testing.assert_allclose(f32_hessian, expected_hessian, rtol=3.0e-6, atol=1.0e-8)

    # q_physical is exact zero at the hydrostatic apex; the derivative-safety
    # floor no longer leaks into the returned equivalent stress on any path.
    # scalars: [0]=value_grad_hess, [1]=value, [2]=value_grad, [5]=legacy
    # HillPlasticity._sigma_eq (delegates to Hill48Criterion.value).
    hydrostatic = np.array([42.0, 42.0, 42.0, 0.0, 0.0, 0.0])
    hydro_scalars, hydro_vectors, hydro_hessian = _evaluate(hydrostatic)
    assert hydro_scalars[0] == 0.0
    assert hydro_scalars[1] == 0.0
    assert hydro_scalars[2] == 0.0
    assert hydro_scalars[5] == 0.0
    # Gradients stay finite and vanish at the apex (q_safe protects the
    # denominators). vectors: [0]=normal, [1]=normal_grad, [2]=n_p,
    # [3]=legacy flow direction (delegates to Hill48Criterion.value_grad).
    assert np.all(np.isfinite(hydro_vectors))
    assert np.all(np.isfinite(hydro_hessian))
    np.testing.assert_array_equal(hydro_vectors, np.zeros((4, 6)))
    np.testing.assert_array_equal(hydro_hessian, np.zeros((6, 6)))


class _WrapperElastic:
    mu = 80.0
    Lame = 120.0


@ti.data_oriented
class _LinearHardening:
    @ti.func
    def get_R(self, peeq, yield_scale=1.0):
        return yield_scale * (90.0 + 18.0 * peeq)

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * 18.0


_WRAPPER_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
_WRAPPER_STRAIN = np.array([0.5, -0.2, -0.1, 0.08, -0.03, 0.04])


def _wrapper_stiffness():
    C = np.zeros((6, 6))
    C[:3, :3] = _WrapperElastic.Lame
    C[range(3), range(3)] += 2.0 * _WrapperElastic.mu
    C[3:, 3:] = np.eye(3) * 2.0 * _WrapperElastic.mu
    return C


def test_wrapper_selects_generic_block_and_adapter_owns_orientation():
    angle = 0.37
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    model = HillPlasticity(_WrapperElastic(), _LinearHardening(), _WRAPPER_COEFFS, R=rotation)
    assert isinstance(model.criterion, Hill48Criterion)
    assert isinstance(model.behaviour, AssociativeAnisotropicPlasticityBlock)
    assert model.behaviour.criterion is model.criterion
    np.testing.assert_allclose(model.R, rotation)
    assert not hasattr(model.criterion, "orientation")
    assert not hasattr(model.behaviour, "orientation")

    reflected = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(ValueError):
        HillPlasticity(_WrapperElastic(), _LinearHardening(), _WRAPPER_COEFFS, R=reflected)


def test_wrapper_max_iter_zero_reverts_to_last_converged_state():
    """An unconverged plastic trial returns the last-converged stress, not the predictor."""

    model = HillPlasticity(_WrapperElastic(), _LinearHardening(), _J2_COEFFS)
    stress = ti.Vector.field(6, ti.f64, shape=())
    predictor = ti.Vector.field(6, ti.f64, shape=())
    scalars = ti.field(ti.f64, shape=4)

    @ti.kernel
    def drive():
        eps = ti.Vector([0.5, -0.2, -0.1, 0.08, -0.03, 0.04])
        sigma, peeq, dlam, plastic, converged = model.stress_update(eps, 0.13, 1.0, 0, 1.0e-12)
        stress[None] = sigma
        predictor[None] = model.elastic_trial(eps)
        scalars[0] = peeq
        scalars[1] = dlam
        scalars[2] = plastic
        scalars[3] = converged

    drive()
    trial = _wrapper_stiffness() @ _WRAPPER_STRAIN
    np.testing.assert_array_equal(stress[None].to_numpy(), np.zeros(6))
    assert not np.allclose(stress[None].to_numpy(), trial)
    np.testing.assert_allclose(predictor[None].to_numpy(), trial)
    np.testing.assert_array_equal(scalars.to_numpy(), np.array([0.13, 0.0, 1.0, 0.0]))


def test_isotropic_wrapper_matches_closed_form_j2_radial_return():
    model = HillPlasticity(_WrapperElastic(), _LinearHardening(), _J2_COEFFS)
    stress = ti.Vector.field(6, ti.f64, shape=())
    scalars = ti.field(ti.f64, shape=4)

    @ti.kernel
    def drive():
        eps = ti.Vector([0.5, -0.2, -0.1, 0.08, -0.03, 0.04])
        sigma, peeq, dlam, plastic, converged = model.stress_update(eps, 0.13)
        stress[None] = sigma
        scalars[0] = peeq
        scalars[1] = dlam
        scalars[2] = plastic
        scalars[3] = converged

    drive()
    trial = _wrapper_stiffness() @ _WRAPPER_STRAIN
    pressure = np.mean(trial[:3])
    deviator = trial.copy()
    deviator[:3] -= pressure
    q_trial = np.sqrt(
        1.5 * (np.dot(deviator[:3], deviator[:3]) + 2.0 * np.dot(deviator[3:], deviator[3:]))
    )
    dlam = (q_trial - (90.0 + 18.0 * 0.13)) / (3.0 * _WrapperElastic.mu + 18.0)
    expected = deviator * (1.0 - 3.0 * _WrapperElastic.mu * dlam / q_trial)
    expected[:3] += pressure
    np.testing.assert_allclose(stress[None].to_numpy(), expected, rtol=2.0e-12)
    np.testing.assert_allclose(
        scalars.to_numpy(), np.array([0.13 + dlam, dlam, 1.0, 1.0]), rtol=2.0e-12
    )
