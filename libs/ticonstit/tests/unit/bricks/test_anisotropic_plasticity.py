"""AssociativeAnisotropicPlasticityBlock: host contracts, coupled return, tangent and controls.

Every case compiles its own return-map specialization; the runtime is reset after each test.
"""

import gc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row
from _helpers.oracles import nixon_reference as nixon_ref
from scipy.optimize import root

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
    _algorithmic_tangent,
    _assemble_local_system,
    _bounded_newton_attempt,
    _coupled_return,
    _coupled_return_state,
    convergence_tolerance_floor,
    default_convergence_tolerances,
)
from ticonstit.bricks.behaviour_contracts import EVP_BEHAVIOUR_CONTRACT
from ticonstit.bricks.behaviour_factory import build_evp_behaviour
from ticonstit.bricks.substepping import SubstepPolicy
from ticonstit.criteria import (
    CRITERION_DEVICE_CONTRACT,
    Hill48Criterion,
    J2Criterion,
    NixonCriterion,
    NixonParams,
    Yld2004Criterion,
    Yld2004Params,
    Yld2011Criterion,
    Yld2011Params,
    validate_parameter_mapping,
)
from ticonstit.generated.plasticity import ZerilliArmstrong
from ticonstit.registry import get
from ticonstit.Stress_models import NixonRateHardening, PowerLawModel
from ticonstit.Stress_models.HillPlasticity import HillPlasticity
from ticonstit.utils.exact_zero import exact_zero_like


def _assert_within_ulps(observed, expected, ulps=3):
    """Two code paths for one quantity agree to ``ulps`` ulps of their largest entry.

    ``np.array_equal`` held under the default optimizer, but with
    TI_ADVANCED_OPTIMIZATION=0 / TI_CFG_OPTIMIZATION=0 the kernel keeps its own FMA
    contraction and summation order (measured on x64): the class-D budget of L499.
    """
    observed = np.asarray(observed, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    scale = max(float(np.max(np.abs(observed))), float(np.max(np.abs(expected))), 1.0e-300)
    np.testing.assert_allclose(
        observed, expected, rtol=0.0, atol=ulps * np.finfo(np.float64).eps * scale
    )


def _isotropic_raw_matrix(K, mu):
    lam = K - 2.0 * mu / 3.0
    C = np.zeros((6, 6), dtype=float)
    C[:3, :3] = lam
    C[range(3), range(3)] += 2.0 * mu
    C[3:, 3:] = np.eye(3) * 2.0 * mu
    return C


class _Elastic:
    def __init__(self, K=160.0, mu=80.0):
        self.C = _isotropic_raw_matrix(K, mu)

    def raw_voigt_matrix(self):
        return self.C.copy()


class _LinearHardening:
    def __init__(self, sigma0=120.0, modulus=0.0, rate_slope=0.0):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)
        self.rate_slope = float(rate_slope)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        R = yield_scale * (self.sigma0 + self.modulus * peeq)
        rate = 1.0 + self.rate_slope * edot
        return R, rate, 1.0, yield_scale * self.modulus, self.rate_slope, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            yield_scale * (self.sigma0 + self.modulus * peeq),
            yield_scale * self.modulus,
        )

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus

    @ti.func
    def get_dH(self, edot):
        return self.rate_slope

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _OscillatoryHardening:
    """Nonlinear carrier whose first full Newton step increases the merit."""

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        R = yield_scale * (40.0 + 20.0 * ti.sin(10.0 * peeq))
        dR = yield_scale * 200.0 * ti.cos(10.0 * peeq)
        return R, 1.0, 1.0, dR, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        R = yield_scale * (40.0 + 20.0 * ti.sin(10.0 * peeq))
        dR = yield_scale * 200.0 * ti.cos(10.0 * peeq)
        return R, dR

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * 200.0 * ti.cos(10.0 * peeq)

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _MissingStaticYield(_LinearHardening):
    """Derivative carrier with neither static_yield nor adapter components."""

    static_yield = None


class _StressModel:
    def __init__(self, hardening, *, K=160.0, mu=80.0):
        self.elastic = _Elastic(K, mu)
        self.plastic = hardening


class _SingularCriterion:
    name = "j2"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def validate_params(self, params):
        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        return ti_type

    @ti.func
    def value(self, sigma, peeq, params):
        return 1.0e6

    @ti.func
    def value_grad(self, sigma, peeq, params):
        return 1.0e6, sigma - sigma, 0.0

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        zero = sigma - sigma
        return 1.0e6, zero, zero.outer_product(zero), 0.0, zero


class _PlateauHardening(_LinearHardening):
    """Reach a flat flow plateau at the exact Newton seed."""

    def __init__(self):
        super().__init__(sigma0=100.0, modulus=20.0)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        R = yield_scale * (100.0 + 20.0 * peeq)
        dR = yield_scale * 20.0
        if peeq >= 0.999999999:
            R = yield_scale * 120.0
            dR = 0.0
        return R, 1.0, 1.0, dR, 0.0, 0.0


class _FlatCriterion(_SingularCriterion):
    """Converge at a state whose final seven-variable Jacobian is singular."""

    @ti.func
    def value(self, sigma, peeq, params):
        return 120.0

    @ti.func
    def value_grad(self, sigma, peeq, params):
        zero = sigma - sigma
        return 120.0, zero, 0.0

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        zero = sigma - sigma
        return 120.0, zero, zero.outer_product(zero), 0.0, zero


_FIELDS = {}
_KERNELS = {}
_PLAIN_KERNELS = {}
_FACTORED_KERNELS = {}
_CONTROL_FIELDS = {}
_CONTROL_KERNELS = {}
_ELASTIC_FIELDS: dict[str, object] = {}
_ELASTIC_BLOCKS: dict[int, object] = {}
_CACHES = (
    _FIELDS,
    _KERNELS,
    _PLAIN_KERNELS,
    _FACTORED_KERNELS,
    _CONTROL_FIELDS,
    _CONTROL_KERNELS,
    _ELASTIC_FIELDS,
    _ELASTIC_BLOCKS,
)


def _clear_runtime():
    for cache in _CACHES:
        cache.clear()
    gc.collect()
    ti.reset()


@pytest.fixture(autouse=True)
def _release_taichi_kernels_between_cases():
    """Bound memory while compiling several large local-solver specializations."""

    yield
    _clear_runtime()


def _fields(dtype):
    key = str(dtype)
    if key not in _FIELDS:
        _FIELDS[key] = {
            "sigma": ti.Vector.field(6, dtype, shape=()),
            "deps": ti.Vector.field(6, dtype, shape=()),
            "stress": ti.Vector.field(6, dtype, shape=()),
            "tangent": ti.Matrix.field(6, 6, dtype, shape=()),
            "out": ti.field(dtype, shape=9),
        }
    return _FIELDS[key]


def _kernel(block, dtype):
    key = id(block)
    if key not in _KERNELS:
        fields = _fields(dtype)

        @ti.kernel
        def drive(
            peeq_n: dtype,
            dt: dtype,
            temperature: dtype,
            yield_scale: dtype,
        ):
            (
                stress,
                peeq,
                edot,
                q,
                j2_vm,
                dlam,
                work,
                iterations,
                substeps,
                converged,
                tangent,
            ) = block.update_with_tangent(
                fields["sigma"][None],
                fields["deps"][None],
                peeq_n,
                dt,
                temperature,
                yield_scale,
                0.0,
            )
            fields["stress"][None] = stress
            fields["tangent"][None] = tangent
            fields["out"][0] = peeq
            fields["out"][1] = edot
            fields["out"][2] = q
            fields["out"][3] = j2_vm
            fields["out"][4] = dlam
            fields["out"][5] = work
            fields["out"][6] = ti.cast(iterations, dtype)
            fields["out"][7] = ti.cast(substeps, dtype)
            fields["out"][8] = 1.0 if converged else 0.0

        _KERNELS[key] = drive
    return _KERNELS[key]


def _run(block, sigma_n, deps, *, peeq=0.0, dt=1.0, yield_scale=1.0):
    fields = _fields(block.float_ti)
    fields["sigma"][None] = np.asarray(sigma_n)
    fields["deps"][None] = np.asarray(deps)
    _kernel(block, block.float_ti)(peeq, dt, 300.0, yield_scale)
    return (
        fields["stress"][None].to_numpy(),
        fields["out"].to_numpy(),
        fields["tangent"][None].to_numpy(),
    )


def _j2_closed_form(C, sigma_n, deps, sigma0, modulus, peeq_n):
    trial = sigma_n + C @ deps
    hydro = np.mean(trial[:3])
    dev = trial.copy()
    dev[:3] -= hydro
    q_trial = np.sqrt(1.5 * (dev[:3] @ dev[:3] + 2.0 * dev[3:] @ dev[3:]))
    mu = C[3, 3] / 2.0
    dlam = (q_trial - sigma0 - modulus * peeq_n) / (3.0 * mu + modulus)
    stress = trial.copy()
    stress[:3] = hydro + (1.0 - 3.0 * mu * dlam / q_trial) * dev[:3]
    stress[3:] = (1.0 - 3.0 * mu * dlam / q_trial) * dev[3:]
    return stress, dlam


def _hill48_coupled_oracle(C, sigma_n, deps, coeffs, sigma0, modulus, peeq_n):
    """Solve the independent seven-variable Hill48 residual with SciPy."""

    F, G, H, L, M, N = coeffs
    sigma_trial = sigma_n + C @ deps

    def metric_action(sigma):
        metric_sigma = np.empty(6)
        metric_sigma[0] = G * (sigma[0] - sigma[2]) + H * (sigma[0] - sigma[1])
        metric_sigma[1] = F * (sigma[1] - sigma[2]) + H * (sigma[1] - sigma[0])
        metric_sigma[2] = G * (sigma[2] - sigma[0]) + F * (sigma[2] - sigma[1])
        metric_sigma[3] = N * sigma[3]
        metric_sigma[4] = M * sigma[4]
        metric_sigma[5] = L * sigma[5]
        return metric_sigma

    def residual(unknown):
        sigma = unknown[:6]
        dlam = unknown[6]
        metric_sigma = metric_action(sigma)
        q_squared = sigma[:3] @ metric_sigma[:3]
        q_squared += 2.0 * (sigma[3:] @ metric_sigma[3:])
        q = np.sqrt(q_squared)
        normal = metric_sigma / q
        stress_residual = sigma - sigma_trial + dlam * (C @ normal)
        yield_residual = q - (sigma0 + modulus * (peeq_n + dlam))
        return np.append(stress_residual, yield_residual)

    solution = root(residual, np.append(sigma_trial, 0.0), tol=1.0e-12)
    assert solution.success, solution.message
    residual_norm = np.linalg.norm(residual(solution.x), ord=np.inf)
    assert residual_norm < 1.0e-10
    return solution.x[:6], solution.x[6], residual_norm


@pytest.mark.parametrize(("dtype", "tol"), [(ti.f64, 2.0e-10), (ti.f32, 2.0e-4)])
@pytest.mark.parametrize("modulus", [0.0, 35.0])
def test_j2_plastic_return_matches_closed_form(dtype, tol, modulus):
    hardening = _LinearHardening(sigma0=120.0, modulus=modulus)
    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(hardening), J2Criterion(), ti_type=dtype
    )
    sigma_n = np.array([10.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    deps = np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16])
    peeq_n = 0.08
    stress, out, _tangent = _run(block, sigma_n, deps, peeq=peeq_n)
    expected_stress, expected_dlam = _j2_closed_form(
        block.C.to_numpy(), sigma_n, deps, 120.0, modulus, peeq_n
    )
    np.testing.assert_allclose(stress, expected_stress, rtol=tol, atol=tol)
    np.testing.assert_allclose(out[4], expected_dlam, rtol=tol, atol=tol)
    np.testing.assert_allclose(out[0], peeq_n + expected_dlam, rtol=tol, atol=tol)
    assert out[1] == pytest.approx(expected_dlam, rel=tol, abs=tol)
    assert out[5] == out[4] * out[2]
    assert out[6] > 0.0
    assert out[7] == 1.0
    assert out[8] == 1.0


def test_hill48_mixed_shear_converges_in_canonical_order():
    coeffs = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
    criterion = Hill48Criterion(coeffs)
    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(90.0, 18.0)), criterion
    )
    sigma_n = np.zeros(6)
    deps = np.array([0.2, -0.1, -0.05, 0.31, -0.23, 0.17])
    peeq_n = 0.02
    stress, out, _tangent = _run(
        block,
        sigma_n,
        deps,
        peeq=peeq_n,
    )
    expected_stress, expected_dlam, oracle_residual = _hill48_coupled_oracle(
        block.C.to_numpy(),
        sigma_n,
        deps,
        coeffs,
        90.0,
        18.0,
        peeq_n,
    )
    assert out[8] == 1.0
    assert out[4] > 0.0
    assert np.all(np.isfinite(stress))
    np.testing.assert_allclose(stress, expected_stress, rtol=2.0e-10, atol=2.0e-10)
    np.testing.assert_allclose(out[4], expected_dlam, rtol=2.0e-10, atol=2.0e-10)
    assert oracle_residual < 1.0e-10
    assert out[5] == out[4] * out[2]
    q = np.sqrt(
        0.7 * (stress[1] - stress[2]) ** 2
        + 0.45 * (stress[2] - stress[0]) ** 2
        + 0.6 * (stress[0] - stress[1]) ** 2
        + 2.0 * 1.6 * stress[3] ** 2
        + 2.0 * 1.2 * stress[4] ** 2
        + 2.0 * 1.4 * stress[5] ** 2
    )
    np.testing.assert_allclose(q, 90.0 + 18.0 * out[0], rtol=2.0e-10)


def test_power_law_trial_below_static_yield_stays_elastic():
    """The elastic trial threshold is the rate-free static yield R*Q.

    A rate-sensitive PowerLawModel trial below R*Q but above the zero-rate
    R*H(0)*Q value is accepted as the exact elastic trial: no iterations, no
    plastic increment or work, and an unmodified tangent.
    """

    hardening = PowerLawModel(
        {
            "sigma0": 100.0,
            "eps0": 0.1,
            "n": 0.2,
            "edot0": 1.0,
            "m": 0.2,
            "k": 0.0,
            "T_melt": 1000.0,
        }
    )
    block = AssociativeAnisotropicPlasticityBlock(_StressModel(hardening), J2Criterion())
    sigma_n = np.zeros(6)
    deps = np.array([0.3, -0.15, -0.15, 0.0, 0.0, 0.0])
    trial = block.C.to_numpy() @ deps
    q_trial = np.sqrt(1.5 * (trial @ trial))
    assert q_trial == pytest.approx(72.0)
    assert q_trial < 100.0

    stress, out, tangent = _run(block, sigma_n, deps, dt=0.01)
    # The kernel's elastic predictor ``sigma_n + C @ deps`` vs the host NumPy ``C @ deps``:
    # one 6-term dot per entry in two operation orders (lambda*tr cancels to 0 here, and
    # 0.3 / 0.15 are inexact), so a contraction change moves the -24 entries by an ulp
    # (x64: 3.6e-15). Three ulps of the largest entry, not bitwise.
    _assert_within_ulps(stress, trial)
    np.testing.assert_array_equal(tangent, block.C.to_numpy())
    np.testing.assert_array_equal(out[[0, 1, 4, 5, 6]], np.zeros(5))
    assert out[2] == pytest.approx(q_trial)
    assert out[8] == 1.0


def test_missing_static_yield_contract_fails_on_host():
    with pytest.raises(TypeError, match="static_yield.*get_R/get_dR/get_Q"):  # noqa: RUF043 (deliberate regex)
        AssociativeAnisotropicPlasticityBlock(_StressModel(_MissingStaticYield()), J2Criterion())


def test_coupled_zerilli_armstrong_is_rejected_before_kernel_materialization():
    """Reject a real coupled carrier from the separable static-yield adapter."""

    hardening = ZerilliArmstrong(
        {
            "C0": 90.0,
            "C1": 40.0,
            "C2": 25.0,
            "C3": 0.002,
            "C4": 0.0002,
            "C5": 30.0,
            "n": 0.4,
            "variant": "BCC",
        }
    )
    with pytest.raises(TypeError, match="exact separable adapter signatures"):
        AssociativeAnisotropicPlasticityBlock(_StressModel(hardening), J2Criterion())


def test_zero_iteration_and_singular_jacobian_revert_all_visible_state():
    sigma_n = np.array([7.0, -4.0, 2.0, 1.0, -3.0, 5.0])
    deps = np.array([0.8, -0.3, -0.2, 0.1, -0.2, 0.3])
    hardening = _LinearHardening(100.0)
    zero_iter = AssociativeAnisotropicPlasticityBlock(
        _StressModel(hardening), J2Criterion(), max_iter=0
    )
    singular = AssociativeAnisotropicPlasticityBlock(
        _StressModel(hardening), _SingularCriterion(), max_iter=5
    )
    for block in (zero_iter, singular):
        stress, out, tangent = _run(block, sigma_n, deps, peeq=0.23, dt=0.5)
        np.testing.assert_array_equal(stress, sigma_n)
        np.testing.assert_array_equal(out[:2], np.array([0.23, 0.0]))
        np.testing.assert_array_equal(out[4:6], np.zeros(2))
        np.testing.assert_array_equal(tangent, np.zeros((6, 6)))
        assert out[8] == 0.0


def test_tolerance_strip_trial_is_physically_plastic():
    """A trial only 0.06 Pa above yield must not be classified as elastic."""

    sigma0 = 250.0e6
    modulus = 1.0e12
    mu = 80.0e9
    q_trial = sigma0 + 0.06
    trial = q_trial * np.array([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 0, 0, 0])
    deps = trial / (2.0 * mu)
    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(sigma0, modulus), K=175.0e9, mu=mu),
        Hill48Criterion((0.5, 0.5, 0.5, 1.5, 1.5, 1.5)),
        max_iter=60,
        rel_tol=1.0e-14,
        abs_tol=1.0e-14,
    )

    stress, out, _tangent = _run(block, np.zeros(6), deps)
    independent_q = np.sqrt(1.5 * (trial[:3] @ trial[:3] + 2.0 * trial[3:] @ trial[3:]))
    assert independent_q - sigma0 == pytest.approx(0.06, abs=3.0e-8)
    assert out[8] == 1.0
    assert out[4] > 0.0
    assert out[6] >= 1.0
    assert not np.array_equal(stress, trial)
    assert out[0] > 0.0


@pytest.mark.usefixtures("bit_identity_cpu")
def test_alternate_seed_cannot_reclassify_tolerance_strip_plastic_trial():
    """A seed inside the elastic strip changes initialization, never the gate."""

    sigma0 = 250.0e6
    modulus = 1.0e12
    q_target = sigma0 + 0.06
    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(sigma0, modulus), K=175.0e9, mu=80.0e9),
        Hill48Criterion((0.5, 0.5, 0.5, 1.5, 1.5, 1.5)),
        max_iter=60,
        rel_tol=1.0e-14,
        abs_tol=1.0e-14,
    )
    stress_result = ti.Vector.field(6, ti.f64, shape=3)
    A_result = ti.Matrix.field(6, 6, ti.f64, shape=3)
    b_result = ti.Vector.field(6, ti.f64, shape=3)
    c_result = ti.Vector.field(6, ti.f64, shape=3)
    scalar_result = ti.field(ti.f64, shape=(3, 7))

    @ti.kernel
    def drive(slot: ti.template(), seed_mode: ti.template()):
        q = ti.cast(q_target, ti.f64)
        sigma_trial = ti.Vector(
            [2.0 * q / 3.0, -q / 3.0, -q / 3.0, 0.0, 0.0, 0.0],
            ti.f64,
        )
        q_trial = block.criterion.value(sigma_trial, 0.0, criterion_row(block.criterion))
        tol_eff = ti.cast(block.rel_tol + block.abs_tol, ti.f64)
        stress = ti.Vector.zero(ti.f64, 6)
        dlam = ti.cast(0.0, ti.f64)
        iterations = ti.cast(0, ti.i32)
        converged = ti.cast(0, ti.i32)
        plastic = ti.cast(0, ti.i32)
        A = ti.Matrix.zero(ti.f64, 6, 6)
        b = ti.Vector.zero(ti.f64, 6)
        c = ti.Vector.zero(ti.f64, 6)
        d = ti.cast(0.0, ti.f64)
        if ti.static(seed_mode < 0):
            stress, dlam, iterations, converged, plastic, A, b, c, d = _coupled_return(
                block.C,
                block.G,
                ti.Vector.zero(ti.f64, 6),
                sigma_trial,
                q_trial,
                0.0,
                1.0,
                0.0,
                1.0,
                block.criterion,
                block.hardening,
                criterion_row(block.criterion),
                ti.cast(block.max_iter, ti.i32),
                tol_eff,
                block.line_search_steps,
                block.criterion.sigma_ref,
                0.0,
                block.frozen_segment_criterion,
            )
        else:
            stress, dlam, iterations, converged, plastic, A, b, c, d = _coupled_return(
                block.C,
                block.G,
                ti.Vector.zero(ti.f64, 6),
                sigma_trial,
                q_trial,
                0.0,
                1.0,
                0.0,
                1.0,
                block.criterion,
                block.hardening,
                criterion_row(block.criterion),
                ti.cast(block.max_iter, ti.i32),
                tol_eff,
                block.line_search_steps,
                block.criterion.sigma_ref,
                0.0,
                block.frozen_segment_criterion,
                ti.cast(sigma0, ti.f64),
                seed_mode > 0,
            )
        stress_result[slot] = stress
        A_result[slot] = A
        b_result[slot] = b
        c_result[slot] = c
        scalar_result[slot, 0] = q_trial
        scalar_result[slot, 1] = dlam
        scalar_result[slot, 2] = ti.cast(iterations, ti.f64)
        scalar_result[slot, 3] = ti.cast(converged, ti.f64)
        scalar_result[slot, 4] = ti.cast(plastic, ti.f64)
        scalar_result[slot, 5] = d
        # ``.max()`` of the 6-vector: single-argument ``ti.max`` returns its argument
        # unchanged, i.e. a Tensor(6) stored into this f64 slot (#909, L496).
        scalar_result[slot, 6] = ti.abs(stress - sigma_trial).max()

    drive(0, -1)
    drive(1, 0)
    drive(2, 1)
    stress = stress_result.to_numpy()
    A = A_result.to_numpy()
    b = b_result.to_numpy()
    c = c_result.to_numpy()
    scalar = scalar_result.to_numpy()
    np.testing.assert_array_equal(stress[1], stress[0])
    np.testing.assert_array_equal(A[1], A[0])
    np.testing.assert_array_equal(b[1], b[0])
    np.testing.assert_array_equal(c[1], c[0])
    np.testing.assert_array_equal(scalar[1], scalar[0])
    # scalar[:, 0] is q_trial, the Hill48 value of the in-kernel trial built from q_target,
    # evaluated BEFORE the return map (no Newton tolerance or iteration count enters). It is
    # one forward pass (2q/3 and -q/3, three pairwise differences, the metric products, a
    # three-term dot, sqrt) at |q| = 2.5e8, ulp 2.98e-8; q - sigma0 is exact (Sterbenz), so
    # the offset carries q's own rounding. fl(q_target) - sigma0 = 0.06 + 2.4e-9, and the
    # FMA / reciprocal-multiply variants of that pass land on fl(q_target) + {-1, 0, +1} ulp:
    # x64 and CUDA (fast flags) gave +1 ulp, 0.06 + 3.2e-8, so the old 3.0e-8
    # was under one ulp. Budget: three ulps of the operand q (L499), about 8.9e-8.
    assert scalar[2, 0] - sigma0 == pytest.approx(q_target - sigma0, abs=3.0 * np.spacing(q_target))
    assert scalar[2, 3:5].tolist() == [1.0, 1.0]
    assert scalar[2, 1] > 0.0
    assert scalar[2, 2] >= 1.0
    assert scalar[2, 6] > 0.0


def test_max_iter_one_has_no_hidden_retry():
    """One configured Newton iteration means one attempt followed by revert."""

    stress_model = _StressModel(_OscillatoryHardening())
    one_iteration = AssociativeAnisotropicPlasticityBlock(
        stress_model,
        J2Criterion(),
        max_iter=1,
        line_search_steps=8,
    )
    convergent = AssociativeAnisotropicPlasticityBlock(
        stress_model,
        J2Criterion(),
        max_iter=30,
        line_search_steps=8,
    )
    sigma_n = np.array([10.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    deps = np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16])

    failed_stress, failed_out, failed_tangent = _run(one_iteration, sigma_n, deps)
    np.testing.assert_array_equal(failed_stress, sigma_n)
    np.testing.assert_array_equal(failed_out[:2], np.zeros(2))
    np.testing.assert_array_equal(failed_out[4:6], np.zeros(2))
    np.testing.assert_array_equal(failed_tangent, np.zeros((6, 6)))
    assert failed_out[6] == 1.0, "max_iter=1 must execute exactly one Newton attempt"
    assert failed_out[8] == 0.0

    converged_stress, converged_out, _ = _run(convergent, sigma_n, deps)
    assert converged_out[8] == 1.0
    assert converged_out[6] > 1.0
    assert converged_out[4] > 0.0
    assert np.all(np.isfinite(converged_stress))


def test_nonpositive_and_nonfinite_dt_revert_before_rate_division():
    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(100.0, rate_slope=0.5)), J2Criterion()
    )
    sigma_n = np.array([7.0, -4.0, 2.0, 1.0, -3.0, 5.0])
    deps = np.array([0.8, -0.3, -0.2, 0.1, -0.2, 0.3])
    for dt in (0.0, -1.0, np.nan, np.inf):
        stress, out, tangent = _run(block, sigma_n, deps, peeq=0.23, dt=dt)
        np.testing.assert_array_equal(stress, sigma_n)
        np.testing.assert_array_equal(out[:2], np.array([0.23, 0.0]))
        np.testing.assert_array_equal(out[4:6], np.zeros(2))
        np.testing.assert_array_equal(tangent, np.zeros((6, 6)))
        assert out[8] == 0.0


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_trial_stress_reverts_real_j2_state_and_tangent(bad_value):
    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(100.0)), J2Criterion()
    )
    sigma_n = np.array([7.0, -4.0, 2.0, 1.0, -3.0, 5.0])
    deps = np.array([0.8, -0.3, -0.2, 0.1, -0.2, 0.3])
    deps[4] = bad_value
    stress, out, tangent = _run(block, sigma_n, deps, peeq=0.23, dt=0.5)
    np.testing.assert_array_equal(stress, sigma_n)
    np.testing.assert_array_equal(out[:2], np.array([0.23, 0.0]))
    np.testing.assert_array_equal(out[4:6], np.zeros(2))
    np.testing.assert_array_equal(tangent, np.zeros((6, 6)))
    assert out[8] == 0.0


def test_backtracking_retries_are_required_for_nonlinear_j2_case():
    stress_model = _StressModel(_OscillatoryHardening())
    no_retry = AssociativeAnisotropicPlasticityBlock(
        stress_model, J2Criterion(), line_search_steps=0
    )
    with_retry = AssociativeAnisotropicPlasticityBlock(
        stress_model, J2Criterion(), line_search_steps=8
    )
    sigma_n = np.array([10.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    deps = np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16])

    failed_stress, failed_out, failed_tangent = _run(no_retry, sigma_n, deps)
    converged_stress, converged_out, _converged_tangent = _run(with_retry, sigma_n, deps)

    np.testing.assert_array_equal(failed_stress, sigma_n)
    np.testing.assert_array_equal(failed_out[:2], np.zeros(2))
    np.testing.assert_array_equal(failed_out[4:6], np.zeros(2))
    np.testing.assert_array_equal(failed_tangent, np.zeros((6, 6)))
    assert failed_out[8] == 0.0

    assert converged_out[8] == 1.0
    assert converged_out[4] > 0.0
    assert np.all(np.isfinite(converged_stress))
    expected_flow = 40.0 + 20.0 * np.sin(10.0 * converged_out[0])
    np.testing.assert_allclose(converged_out[2], expected_flow, rtol=2.0e-10)


def test_rate_derivative_uses_dt_chain_rule_and_scaled_yield_once():
    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(80.0, 12.0, rate_slope=0.4)),
        J2Criterion(),
    )
    sigma_n = np.zeros(6)
    deps = np.array([0.7, -0.2, -0.15, 0.08, -0.03, 0.04])
    stress, out, _tangent = _run(block, sigma_n, deps, dt=0.25, yield_scale=0.65)
    assert out[8] == 1.0
    R = 0.65 * (80.0 + 12.0 * out[0])
    np.testing.assert_allclose(out[2], R * (1.0 + 0.4 * out[1]), rtol=2.0e-10)
    assert np.all(np.isfinite(stress))


# --------------------------------------------------------------------------- #
# One bounded all-path recovery policy.
#
# On a hydrostatically dominated finite-strain state the closed-form initializer
# reaches, in ONE iteration, a residual that is already at the f64 round-off
# floor of the yield residual -- and that floor can sit just above the configured
# tolerance.  There the Newton correction is pure round-off, NO backtracking
# depth (measured over 0..64 steps) produces a strictly decreasing candidate, the
# attempt is declared a local failure, and a state correct to ~13 significant
# digits is discarded in favour of the elastic predictor.  Restarting Newton once
# from the zero-multiplier seed walks the same physical equations down a
# different iterate path and lands well INSIDE the same tolerance.
# --------------------------------------------------------------------------- #

#: The exact deformation gradient of the second Gauss point of a two-hex
#: exact-isotropic-Hill manager case, captured from the shipping assembly at the
#: affine off-axis F = [[1.06, 0.03, 0], [0, 0.97, 0.02], [0.01, 0, 1.02]].  It
#: differs from that analytic F only in the last bits, and that is the whole
#: point: it sits on the f64 round-off floor of the yield residual.
_ROUND_OFF_FLOOR_F = np.array(
    [
        [1.0600000000000003, 0.03, -1.3877787807814457e-17],
        [0.0, 0.9699999999999998, 0.020000000000000004],
        [0.01, 1.734723475976807e-18, 1.02],
    ],
    dtype=np.float64,
)


def _budget_pair(block, sigma_n_np, deps_np, peeq_n):
    """Return the driver result at ``max_iter = 1`` and at ``max_iter = 60``.

    ``max_iter = 1`` cannot reach the recovery at all (it is gated on
    ``max_iter > 1``), so on a state whose ordinary attempt converges on its
    first iteration the two budgets must agree BIT FOR BIT.  Anything else means
    the recovery perturbed an ordinary answer.

    Both legs go through the shipping ``_coupled_return``; nothing here
    re-implements the initializer, because a re-implementation compiles to
    different last bits (measured) and would make the comparison meaningless.
    """

    stress = ti.Vector.field(6, ti.f64, shape=2)
    A_out = ti.Matrix.field(6, 6, ti.f64, shape=2)
    b_out = ti.Vector.field(6, ti.f64, shape=2)
    c_out = ti.Vector.field(6, ti.f64, shape=2)
    scalars = ti.field(ti.f64, shape=(2, 5))
    sigma_field = ti.Vector.field(6, ti.f64, shape=())
    deps_field = ti.Vector.field(6, ti.f64, shape=())
    sigma_field[None] = sigma_n_np
    deps_field[None] = deps_np

    @ti.kernel
    def drive(slot: ti.i32, budget: ti.i32, peeq: ti.f64):
        sigma_n = sigma_field[None]
        tol = ti.max(
            ti.cast(block.rel_tol + block.abs_tol, ti.f64),
            ti.cast(block._tol_floor, ti.f64),
        )
        sigma_trial = sigma_n + block.C @ deps_field[None]
        q_trial = block.criterion.value(sigma_trial, peeq, criterion_row(block.criterion))
        result_stress, dlam, iterations, converged, plastic, A, b, c, d = _coupled_return(
            block.C,
            block.G,
            sigma_n,
            sigma_trial,
            q_trial,
            peeq,
            1.0,
            300.0,
            1.0,
            block.criterion,
            block.hardening,
            criterion_row(block.criterion),
            budget,
            tol,
            block.line_search_steps,
            block.criterion.sigma_ref,
            peeq,
            block.frozen_segment_criterion,
        )
        stress[slot] = result_stress
        A_out[slot] = A
        b_out[slot] = b
        c_out[slot] = c
        scalars[slot, 0] = dlam
        scalars[slot, 1] = ti.cast(iterations, ti.f64)
        scalars[slot, 2] = 1.0 if converged else 0.0
        scalars[slot, 3] = 1.0 if plastic else 0.0
        scalars[slot, 4] = d

    drive(0, 1, float(peeq_n))
    drive(1, 60, float(peeq_n))
    return (
        stress.to_numpy(),
        A_out.to_numpy(),
        b_out.to_numpy(),
        c_out.to_numpy(),
        scalars.to_numpy(),
    )


@pytest.mark.usefixtures("bit_identity_cpu")
def test_converging_ordinary_attempt_is_returned_bit_for_bit():
    """Where the ordinary attempt converges, the driver adds exactly nothing."""

    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(120.0, 45.0)),
        Hill48Criterion((0.5, 0.5, 0.5, 1.5, 1.5, 1.5)),
        max_iter=60,
    )
    states = (
        (np.zeros(6), np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16]), 0.0),
        (
            np.array([10.0, -3.0, 1.0, 2.0, -1.0, 4.0]),
            np.array([0.4, -0.2, -0.1, 0.05, -0.02, 0.03]),
            0.13,
        ),
        (np.zeros(6), np.array([1.0e-6, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.0),
    )
    plastic_seen = 0
    for sigma_n, deps, peeq_n in states:
        stress, A, b, c, scalars = _budget_pair(block, sigma_n, deps, peeq_n)
        assert scalars[0, 2] == 1.0, (
            "the probe state must converge on the ordinary attempt's first "
            "iteration, otherwise the budget pair is not comparable"
        )
        if scalars[0, 3] == 1.0:
            plastic_seen += 1
        np.testing.assert_array_equal(stress[1], stress[0])
        np.testing.assert_array_equal(A[1], A[0])
        np.testing.assert_array_equal(b[1], b[0])
        np.testing.assert_array_equal(c[1], c[0])
        np.testing.assert_array_equal(scalars[1], scalars[0])
    assert plastic_seen >= 1, "at least one probe must exercise a plastic return"


def _run_tangent_free(block, sigma_n_np, deps_np, peeq_n):
    """Drive the TANGENT-FREE public entry and the raw attempt seam beside it.

    Deliberately NOT ``update_with_tangent``: that entry has its own downstream
    ``tangent_ok == 0`` revert, which can satisfy an exhaustion assertion on the
    driver's behalf and hide an unconditional adoption.  ``update`` assembles no
    algorithmic modulus at all, so what it returns is what the driver decided.
    """

    stress = ti.Vector.field(6, ti.f64, shape=())
    out = ti.field(ti.f64, shape=12)
    sigma_field = ti.Vector.field(6, ti.f64, shape=())
    deps_field = ti.Vector.field(6, ti.f64, shape=())
    sigma_field[None] = sigma_n_np
    deps_field[None] = deps_np

    @ti.kernel
    def drive(peeq: ti.f64):
        # see lesson L497
        for _ in range(1):
            sigma_n = sigma_field[None]
            (
                result_stress,
                new_peeq,
                edot,
                eqv,
                j2_vm,
                dlam,
                work,
                iterations,
                substeps,
                converged,
            ) = block.update(sigma_n, deps_field[None], peeq, 1.0, 300.0, 1.0, 0.0)
            stress[None] = result_stress
            out[0] = new_peeq
            out[1] = edot
            out[2] = eqv
            out[3] = j2_vm
            out[4] = dlam
            out[5] = work
            out[6] = ti.cast(iterations, ti.f64)
            out[7] = ti.cast(substeps, ti.f64)
            out[8] = 1.0 if converged else 0.0

            # Independently establish that the exhaustion is a LINE-SEARCH failure,
            # not a singular local system: run the recovery attempt's own seam from
            # the zero-multiplier seed and factor its final Jacobian.
            sigma_trial = sigma_n + block.C @ deps_field[None]
            tol = ti.max(
                ti.cast(block.rel_tol + block.abs_tol, ti.f64),
                ti.cast(block._tol_floor, ti.f64),
            )
            _s, _d, _it, recovered_converged, recovered_failed, A, b, c, d = (
                _bounded_newton_attempt(
                    block.C,
                    block.G,
                    sigma_trial,
                    0.0,
                    sigma_trial,
                    peeq,
                    1.0,
                    300.0,
                    1.0,
                    block.criterion,
                    block.hardening,
                    0.0,
                    ti.cast(block.max_iter, ti.i32),
                    tol,
                    block.line_search_steps,
                    block.criterion.sigma_ref,
                    peeq,
                    block.frozen_segment_criterion,
                )
            )
            _Cep, tangent_ok, _pivot = _algorithmic_tangent(block.C, A, b, c, d)
            out[9] = 1.0 if recovered_converged else 0.0
            out[10] = 1.0 if recovered_failed else 0.0
            out[11] = ti.cast(tangent_ok, ti.f64)

    drive(float(peeq_n))
    return stress[None].to_numpy(), out.to_numpy()


def test_bounded_exhaustion_is_reported_not_rescued():
    """Both attempts failing stays loud, with a REGULAR local Jacobian.

    The failure mode is non-singular (``line_search_steps = 0`` against a
    hardening carrier whose full Newton step increases the merit) and the
    assertions run on the tangent-free entry, so a downstream singular-tangent
    revert cannot produce the asserted state: only the driver can.
    """

    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_OscillatoryHardening()),
        J2Criterion(),
        max_iter=30,
        line_search_steps=0,
    )
    sigma_n = np.array([10.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    deps = np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16])
    stress, out = _run_tangent_free(block, sigma_n, deps, 0.0)

    # The failure mode is a line-search exhaustion, NOT a singular system: the
    # recovery attempt's final Jacobian factors are regular, so nothing
    # downstream of the driver can be producing the reverted state below.
    assert out[10] == 1.0, "the recovery attempt must genuinely exhaust"
    assert out[9] == 0.0, "the recovery attempt must not converge here"
    assert out[11] == 1.0, (
        "the local Jacobian must be REGULAR at the exhausted point, otherwise a "
        "downstream singular-tangent revert could mask the driver's decision"
    )

    # Only the driver can have produced this.
    assert out[8] == 0.0, "an exhausted return must not report convergence"
    np.testing.assert_array_equal(stress, sigma_n)
    assert out[4] == 0.0, "an exhausted return commits no plastic multiplier"
    assert out[0] == 0.0, "an exhausted return commits no plastic strain"
    assert out[5] == 0.0, "an exhausted return commits no plastic work"
    assert 1 <= out[6] <= 30, "iterations stays inside the configured budget"


def _hencky_hill48_block(max_iter):
    """A Hencky Hill48 block on an exact-isotropic (J2 limit) card."""

    from types import SimpleNamespace

    from ticonstit.bricks.behaviour_factory import build_finite_strain_behaviour
    from ticonstit.LogStrainJ2 import _LinearIsotropicHardening

    return build_finite_strain_behaviour(
        {
            "model": "HenckyAssociativePlasticity",
            "K": 175.0e9,
            "mu": 80.0e9,
            "stress_measure": "pk1",
            "max_iter": max_iter,
            "rel_tol": 1.0e-14,
            "abs_tol": 1.0e-14,
        },
        criterion=Hill48Criterion((0.5, 0.5, 0.5, 1.5, 1.5, 1.5), ti.f64),
        hardening=_LinearIsotropicHardening(250.0e6, 1.0e9, ti.f64),
        context=SimpleNamespace(ti_type=ti.f64),
    )


def _hencky_probe(block, F_np):
    """Drive one Hencky state through the shipping brick seam.

    Returns ``(dgamma, iterations, converged, plastic)``.  Everything here is
    production code: an independently re-implemented initializer compiles to
    different last bits (measured), which on a round-off-floor state is exactly
    the difference between converging and stalling, so the ``max_iter``
    BUDGET -- not a replica -- is what witnesses the ordinary attempt.
    """

    F_field = ti.Matrix.field(3, 3, ti.f64, shape=())
    out = ti.field(ti.f64, shape=4)
    F_field[None] = F_np

    @ti.kernel
    def drive():
        identity = ti.Matrix.identity(ti.f64, 3)
        _bs, _lb, tau_trial, _Fi = block.trial_kirchhoff(F_field[None], identity, identity)
        _tau, dgamma, iters, converged, plastic, _A, _b, _c, _d = block.update(
            tau_trial, 0.0, 1.0, 0.0, 1.0, 0.0
        )
        out[0] = dgamma
        out[1] = ti.cast(iters, ti.f64)
        out[2] = ti.cast(converged, ti.f64)
        out[3] = ti.cast(plastic, ti.f64)

    drive()
    return out.to_numpy()


def _rel_inf(measured, reference):
    measured = np.asarray(measured, dtype=float)
    reference = np.asarray(reference, dtype=float)
    scale = max(float(np.abs(reference).max()), 1.0e-300)
    return float(np.abs(measured - reference).max() / scale)


#: A small-strain state where the ORDINARY attempt exhausts its backtracking
#: ladder (so it returns ``local_failed = True``) and the recovery attempt then
#: converges.  That combination is what makes the adoption block's
#: ``local_failed = False`` load-bearing: without the reset the driver's revert
#: fires on an otherwise successful recovery.  Found by sweeping random
#: admissible small-strain states against the oscillatory carrier.
_LOCAL_FAILURE_DEPS = np.array(
    [
        0.2453101530902564,
        -0.12872761695900375,
        -0.4823089616862412,
        -0.21139678402203405,
        0.5380481813227588,
        -0.1990899140195072,
    ]
)
_LOCAL_FAILURE_PEEQ = 0.22172178636132403


def _small_strain_adoption_witness(max_iter):
    """Drive the deterministic recovering state and every reference beside it.

    One kernel (so no cross-kernel last-bit drift) returns, in slot order:

    0. the shipping factor-carrying driver ``_coupled_return`` (the entry the
       Hencky consumers use; it delegates to ``_coupled_return_state``);
    1. the local system RE-ASSEMBLED at the state the driver returned, so the
       returned ``A, b, c, d`` can be checked as the linearization OF THAT state;
    2. the recovery attempt replayed standalone from the zero-multiplier seed;
    3. the ordinary attempt replayed standalone from the closed-form seed, which
       must genuinely LOCAL-FAIL here or the adoption branch is not under test.

    The failure of attempt 0 is structural (the oscillatory carrier's full
    Newton step increases the merit and one backtracking step cannot repair it),
    not a round-off-floor coincidence, so it does not depend on the compiled
    last bits of the initializer.
    """

    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_OscillatoryHardening()),
        J2Criterion(),
        max_iter=max_iter,
        line_search_steps=1,
    )
    sigma_n_np = np.array([10.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    sigma_field = ti.Vector.field(6, ti.f64, shape=())
    deps_field = ti.Vector.field(6, ti.f64, shape=())
    stress = ti.Vector.field(6, ti.f64, shape=4)
    A_f = ti.Matrix.field(6, 6, ti.f64, shape=4)
    b_f = ti.Vector.field(6, ti.f64, shape=4)
    c_f = ti.Vector.field(6, ti.f64, shape=4)
    # columns: dlam, iterations, converged, d, plastic (slot 0) / local_failed
    sc = ti.field(ti.f64, shape=(4, 5))
    sigma_field[None] = sigma_n_np
    deps_field[None] = _LOCAL_FAILURE_DEPS

    @ti.kernel
    def drive(peeq: ti.f64):
        # see lesson L497
        for _ in range(1):
            sigma_n = sigma_field[None]
            tol = ti.max(
                ti.cast(block.rel_tol + block.abs_tol, ti.f64),
                ti.cast(block._tol_floor, ti.f64),
            )
            sigma_trial = sigma_n + block.C @ deps_field[None]
            q_trial = block.criterion.value(sigma_trial, peeq, criterion_row(block.criterion))
            result, dlam, iterations, converged, plastic, A, b, c, d = _coupled_return(
                block.C,
                block.G,
                sigma_n,
                sigma_trial,
                q_trial,
                peeq,
                1.0,
                300.0,
                1.0,
                block.criterion,
                block.hardening,
                criterion_row(block.criterion),
                ti.cast(block.max_iter, ti.i32),
                tol,
                block.line_search_steps,
                block.criterion.sigma_ref,
                peeq,
                block.frozen_segment_criterion,
            )
            stress[0] = result
            A_f[0] = A
            b_f[0] = b
            c_f[0] = c
            sc[0, 0] = dlam
            sc[0, 1] = ti.cast(iterations, ti.f64)
            sc[0, 2] = 1.0 if converged else 0.0
            sc[0, 3] = d
            sc[0, 4] = 1.0 if plastic else 0.0

            # Reference 1: the linearization OF THE RETURNED STATE.
            _R_s, _R_f, A_at, b_at, c_at, d_at, _q_at, _flow_at = _assemble_local_system(
                block.C,
                block.G,
                result,
                sigma_trial,
                dlam,
                peeq,
                300.0,
                1.0,
                1.0,
                block.criterion,
                block.hardening,
                criterion_row(block.criterion),
                peeq,
                block.frozen_segment_criterion,
            )
            A_f[1] = A_at
            b_f[1] = b_at
            c_f[1] = c_at
            sc[1, 3] = d_at

            # Reference 2: the recovery attempt, from the zero-multiplier seed.
            s_r, dlam_r, it_r, cv_r, lf_r, A_r, b_r, c_r, d_r = _bounded_newton_attempt(
                block.C,
                block.G,
                sigma_trial,
                0.0,
                sigma_trial,
                peeq,
                1.0,
                300.0,
                1.0,
                block.criterion,
                block.hardening,
                criterion_row(block.criterion),
                ti.cast(block.max_iter, ti.i32),
                tol,
                block.line_search_steps,
                block.criterion.sigma_ref,
                peeq,
                block.frozen_segment_criterion,
            )
            stress[2] = s_r
            A_f[2] = A_r
            b_f[2] = b_r
            c_f[2] = c_r
            sc[2, 0] = dlam_r
            sc[2, 1] = ti.cast(it_r, ti.f64)
            sc[2, 2] = 1.0 if cv_r else 0.0
            sc[2, 3] = d_r
            sc[2, 4] = 1.0 if lf_r else 0.0

            # Reference 3: the ordinary attempt, replayed from the closed-form seed.
            flow_trial, dflow_trial = block.hardening.static_yield(peeq, 300.0, 1.0)
            f_trial = q_trial - flow_trial
            trial_scale = ti.max(ti.abs(q_trial), ti.abs(flow_trial))
            trial_scale = ti.max(trial_scale, block.criterion.sigma_ref)
            _q, normal_trial, _H, q_p_trial, _n_p = block.criterion.value_grad_hess(
                sigma_trial, peeq, criterion_row(block.criterion)
            )
            Cn_trial = block.C @ normal_trial
            denominator = (block.G @ normal_trial).dot(Cn_trial) + dflow_trial - q_p_trial
            denominator += ti.max(ti.abs(denominator), trial_scale) * 1.0e-14
            seed_dlam = ti.max(0.0, f_trial / denominator)
            s_o, dlam_o, it_o, cv_o, lf_o, A_o, b_o, c_o, d_o = _bounded_newton_attempt(
                block.C,
                block.G,
                sigma_trial - seed_dlam * Cn_trial,
                seed_dlam,
                sigma_trial,
                peeq,
                1.0,
                300.0,
                1.0,
                block.criterion,
                block.hardening,
                criterion_row(block.criterion),
                ti.cast(block.max_iter, ti.i32),
                tol,
                block.line_search_steps,
                block.criterion.sigma_ref,
                peeq,
                block.frozen_segment_criterion,
            )
            stress[3] = s_o
            A_f[3] = A_o
            b_f[3] = b_o
            c_f[3] = c_o
            sc[3, 0] = dlam_o
            sc[3, 1] = ti.cast(it_o, ti.f64)
            sc[3, 2] = 1.0 if cv_o else 0.0
            sc[3, 3] = d_o
            sc[3, 4] = 1.0 if lf_o else 0.0

    drive(float(_LOCAL_FAILURE_PEEQ))
    return {
        "sigma_n": sigma_n_np,
        "stress": stress.to_numpy(),
        "A": A_f.to_numpy(),
        "b": b_f.to_numpy(),
        "c": c_f.to_numpy(),
        "scalars": sc.to_numpy(),
    }


def test_every_adopted_recovery_quantity_has_a_witness():
    """Each of the nine adopted quantities is pinned by a named assertion.

    The successful adoption branch is witnessed per quantity, so deleting or
    rewiring one adoption line fails here.  Whether a round-off-floor residual
    lands above or below ``tol`` depends on compiled last bits, so the witness is
    the deterministic small-strain state on which attempt 0 structurally
    LOCAL-FAILS and the recovery converges.

    The driver and the standalone recovery replay are separately compiled copies
    of one attempt, so state is compared within 1e-13 and factors within 1e-15;
    both bands sit far below the rejected attempt's distance, which is asserted.
    """

    w = _small_strain_adoption_witness(30)
    sigma, A, b, c, s = w["stress"], w["A"], w["b"], w["c"], w["scalars"]

    # The state must actually be the recovering one, or nothing below is a test
    # of the adoption branch at all.
    assert s[0, 4] == 1.0, "the pinned state must be plastic"
    assert s[3, 4] == 1.0 and s[3, 2] == 0.0, (
        "the ordinary attempt must LOCAL-FAIL at this state, otherwise the "
        "adoption branch (and the local_failed reset) is not under test"
    )
    assert s[2, 2] == 1.0, "the replayed recovery attempt must converge"
    assert s[2, 4] == 0.0, "the replayed recovery attempt must not local-fail"
    band = 1.0e-13
    rejected_distance = _rel_inf(sigma[3], sigma[2])
    assert rejected_distance > 1.0e3 * band, (
        "the rejected attempt must be distinguishable from the accepted one, "
        f"distance {rejected_distance:.6e}"
    )

    # (1) converged and (2) local_failed -- adopted from the accepted attempt.
    # Attempt 0 local-failed, so adopting its flags would make the driver's
    # revert fire on a successful recovery (sigma_n, dlam = 0).  In the deduped
    # driver ``local_failed = a_failed`` is behaviourally redundant on its own
    # (an attempt never returns ``converged and local_failed``), so deleting
    # just that line is an equivalent mutant that no behavioural test can see.
    assert s[0, 2] == 1.0, "adopted: converged / local_failed must be the accepted attempt's"
    assert not np.array_equal(sigma[0], w["sigma_n"]), (
        "adopted: a reverted recovery would return sigma_n unchanged"
    )

    # (3) sigma -- the ACCEPTED attempt's stress.
    error = _rel_inf(sigma[0], sigma[2])
    assert error <= band, f"adopted: sigma must be the accepted attempt's ({error:.6e})"

    # (4) dlam -- the accepted attempt's.
    assert s[0, 0] > 0.0, "adopted: a reverted recovery would commit dlam = 0"
    dlam_error = abs(s[0, 0] - s[2, 0]) / abs(s[2, 0])
    assert dlam_error <= band, f"adopted: dlam must be the accepted attempt's ({dlam_error:.6e})"

    # (5) iterations -- the ACCEPTED attempt's own count, not the sum.
    assert s[0, 1] == s[2, 1], (
        "adopted: iterations must be the accepted attempt's own count, not the "
        f"total across attempts (got {s[0, 1]}, accepted attempt did {s[2, 1]})"
    )
    assert 1 <= s[0, 1] <= 30, "adopted: iterations stays inside the budget"

    # (6-9) A, b, c, d -- the returned linearization must be the linearization OF
    # THE RETURNED STATE ("derive the tangent from the final accepted Jacobian
    # factors; do not replay another return map").
    for name, arr in (("A", A), ("b", b), ("c", c)):
        error = _rel_inf(arr[0], arr[1])
        assert error <= 1.0e-15, (
            f"adopted: {name} must be the linearization of the RETURNED state, "
            f"relative error {error:.6e}"
        )
    d_error = abs(s[0, 3] - s[1, 3]) / max(abs(s[1, 3]), 1.0e-300)
    assert d_error <= 1.0e-15, f"adopted: d, relative error {d_error:.6e}"


def test_structural_recovery_state_recovers_and_max_iter_one_still_does_not():
    """A failing ordinary attempt recovers; max_iter=1 keeps its no-retry contract.

    Recovery is discriminated on the deterministic small-strain state whose
    ordinary attempt structurally local-fails (a round-off-floor stall depends on
    compiled last bits).  The round-off-floor Hencky state ``_ROUND_OFF_FLOOR_F``
    is checked physically against the independent host reference.
    """

    from ticonstit.LogStrainHill import LogStrainHill

    # ``max_iter = 1`` cannot reach the recovery, so it reports what the ordinary
    # attempt alone achieves on this state: nothing.
    single = _small_strain_adoption_witness(1)
    s1 = single["scalars"]
    assert s1[0, 4] == 1.0, "the state is classified plastic"
    assert s1[3, 2] == 0.0, "the ordinary attempt alone must not converge here"
    assert s1[0, 1] == 1.0, "max_iter=1 performs exactly one attempt of one iteration"
    assert s1[0, 2] == 0.0, "max_iter=1 must not be rescued by a recovery"
    assert s1[0, 0] == 0.0, "the exhausted max_iter=1 return commits nothing"
    np.testing.assert_array_equal(single["stress"][0], single["sigma_n"])

    driven = _small_strain_adoption_witness(30)
    s30 = driven["scalars"]
    assert s30[3, 2] == 0.0, "the ordinary attempt must still fail at max_iter=30"
    assert s30[0, 2] == 1.0, "the bounded recovery must accept a converged state"
    assert s30[0, 1] > s1[0, 1], "the recovery costs further iterations"

    # The round-off-floor exact-isotropic state returns the independent host answer.
    reference = LogStrainHill(175.0e9, 80.0e9, 1.0e9, 250.0e6, (0.5, 0.5, 0.5, 1.5, 1.5, 1.5))
    _P_ref, _dPdF_ref, _be_ref, ep_ref = reference.constitutive_numpy(
        _ROUND_OFF_FLOOR_F, np.eye(3), np.eye(3), 0.0
    )
    assert ep_ref > 1.0e-3, "the probe state must be physically plastic"
    hencky = _hencky_probe(_hencky_hill48_block(60), _ROUND_OFF_FLOOR_F)
    assert hencky[3] == 1.0, "the state is classified plastic"
    assert hencky[2] == 1.0, "the stalled probe state must converge"
    np.testing.assert_allclose(hencky[0], ep_ref, rtol=1.0e-12)


def _yld_return_case(criterion, sigma_n, deps, sigma0, modulus):
    """Drive one Yld return and independently audit the accepted state on the host."""

    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(sigma0, modulus)),
        criterion,
        max_iter=60,
    )
    stress, out, tangent = _run(block, sigma_n, deps, peeq=0.0)
    C = block.C.to_numpy()
    sigma_trial = np.asarray(sigma_n) + C @ np.asarray(deps)

    audit = ti.field(ti.f64, shape=8)
    probe_stress = ti.Vector.field(6, ti.f64, shape=())
    probe_stress[None] = stress

    @ti.kernel
    def evaluate(peeq: ti.f64):
        q, normal, _q_p = block.criterion.value_grad(
            probe_stress[None], peeq, criterion_row(block.criterion)
        )
        flow, _dflow = block.hardening.static_yield(peeq, 300.0, 1.0)
        audit[0] = q
        audit[1] = flow
        for i in ti.static(range(6)):
            audit[2 + i] = normal[i]

    evaluate(float(out[0]))
    q, flow = float(audit[0]), float(audit[1])
    normal = audit.to_numpy()[2:8]
    dlam = float(out[4])
    R_sigma = stress - sigma_trial + dlam * (C @ normal)
    scale = max(abs(q), abs(flow), float(np.abs(sigma_trial).max()), 1.0)
    return out, float(max(np.abs(R_sigma).max(), abs(q - flow)) / scale), tangent


@pytest.mark.yld_audit  # memory-heavy: the compile-bound lane runs it as its own job
def test_yld2004_and_yld2011_smooth_returns_pass_an_independent_residual_audit():
    """Smooth non-quadratic criteria still converge through the common driver."""

    root = Path(__file__).resolve().parents[5]
    with np.load(root / "tests/oracles/data/yld2004_goldens.npz") as golden:
        yld2004 = Yld2004Criterion(
            Yld2004Params(
                float(golden["parameters"][0]),
                tuple(float(v) for v in golden["source_coefficients"].flat),
            ),
            ti.f64,
        )
    with np.load(root / "tests/oracles/data/yld2011_goldens.npz") as golden:
        yld2011 = Yld2011Criterion(
            Yld2011Params(
                float(golden["parameters"][0]),
                tuple(float(v) for v in golden["source_coefficients"].flat),
            ),
            ti.f64,
        )

    deps = np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16])
    for criterion in (yld2004, yld2011):
        out, residual, tangent = _yld_return_case(criterion, np.zeros(6), deps, 120.0, 45.0)
        assert out[8] == 1.0, "a smooth Yld return must converge"
        assert out[4] > 0.0, "the probe state must be plastic"
        assert np.all(np.isfinite(tangent))
        assert residual <= 2.0e-10, residual


def _state_only_parity_driver(block):
    """Compile ONE kernel that runs both return specializations on the same inputs.

    Slots: 0 is the state-only driver ``_coupled_return_state(...,
    require_final_factors=False)`` (the stress-only entries' path); 1 is the
    factor-carrying ``_coupled_return`` (``require_final_factors=True``, the
    attempt body with its final full-system entry); 2 is the zero-seed
    recovery attempt replayed standalone, used only to show that a recovery was
    actually adopted.  ``A, b, c, d`` slot 1 holds ``block._converged_factors``
    evaluated at the state-only result, beside the factor path's own factors in
    slot 0.  ``max_iter`` and ``line_search_steps`` are runtime arguments so one
    compiled kernel serves every case of a family.
    """

    sigma_field = ti.Vector.field(6, ti.f64, shape=())
    deps_field = ti.Vector.field(6, ti.f64, shape=())
    stress = ti.Vector.field(6, ti.f64, shape=3)
    A_f = ti.Matrix.field(6, 6, ti.f64, shape=2)
    b_f = ti.Vector.field(6, ti.f64, shape=2)
    c_f = ti.Vector.field(6, ti.f64, shape=2)
    d_f = ti.field(ti.f64, shape=2)
    # columns: dlam, iterations, converged, plastic (slots 0/1) / local_failed (slot 2)
    sc = ti.field(ti.f64, shape=(3, 4))

    @ti.kernel
    def drive(budget: ti.i32, line_search_steps: ti.i32, peeq: ti.f64):
        # see lesson L497
        for _ in range(1):
            sigma_n = sigma_field[None]
            deps = deps_field[None]
            tol = ti.max(
                ti.cast(block.rel_tol + block.abs_tol, ti.f64),
                ti.cast(block._tol_floor, ti.f64),
            )
            sigma_trial = sigma_n + block.C @ deps
            q_trial = block.criterion.value(sigma_trial, peeq, criterion_row(block.criterion))
            s_s, dlam_s, it_s, cv_s, pl_s, _A_s, _b_s, _c_s, _d_s = _coupled_return_state(
                block.C,
                block.G,
                sigma_n,
                sigma_trial,
                q_trial,
                peeq,
                1.0,
                300.0,
                1.0,
                block.criterion,
                block.hardening,
                criterion_row(block.criterion),
                budget,
                tol,
                line_search_steps,
                block.criterion.sigma_ref,
                peeq,
                block.frozen_segment_criterion,
                require_final_factors=False,
            )
            s_f, dlam_f, it_f, cv_f, pl_f, A, b, c, d = _coupled_return(
                block.C,
                block.G,
                sigma_n,
                sigma_trial,
                q_trial,
                peeq,
                1.0,
                300.0,
                1.0,
                block.criterion,
                block.hardening,
                criterion_row(block.criterion),
                budget,
                tol,
                line_search_steps,
                block.criterion.sigma_ref,
                peeq,
                block.frozen_segment_criterion,
            )
            A_c, b_c, c_c, d_c = block._converged_factors(
                sigma_n,
                deps,
                s_s,
                dlam_s,
                peeq,
                1.0,
                300.0,
                1.0,
                criterion_row(block.criterion),
                peeq,
            )
            s_r, dlam_r, it_r, cv_r, lf_r, _A_r, _b_r, _c_r, _d_r = _bounded_newton_attempt(
                block.C,
                block.G,
                sigma_trial,
                0.0,
                sigma_trial,
                peeq,
                1.0,
                300.0,
                1.0,
                block.criterion,
                block.hardening,
                criterion_row(block.criterion),
                budget,
                tol,
                line_search_steps,
                block.criterion.sigma_ref,
                peeq,
                block.frozen_segment_criterion,
            )
            stress[0] = s_s
            stress[1] = s_f
            stress[2] = s_r
            A_f[0] = A
            b_f[0] = b
            c_f[0] = c
            d_f[0] = d
            A_f[1] = A_c
            b_f[1] = b_c
            c_f[1] = c_c
            d_f[1] = d_c
            sc[0, 0] = dlam_s
            sc[0, 1] = ti.cast(it_s, ti.f64)
            sc[0, 2] = 1.0 if cv_s else 0.0
            sc[0, 3] = 1.0 if pl_s else 0.0
            sc[1, 0] = dlam_f
            sc[1, 1] = ti.cast(it_f, ti.f64)
            sc[1, 2] = 1.0 if cv_f else 0.0
            sc[1, 3] = 1.0 if pl_f else 0.0
            sc[2, 0] = dlam_r
            sc[2, 1] = ti.cast(it_r, ti.f64)
            sc[2, 2] = 1.0 if cv_r else 0.0
            sc[2, 3] = 1.0 if lf_r else 0.0

    def run(sigma_n_np, deps_np, peeq_n, budget, line_search_steps):
        sigma_field[None] = np.asarray(sigma_n_np, dtype=np.float64)
        deps_field[None] = np.asarray(deps_np, dtype=np.float64)
        drive(int(budget), int(line_search_steps), float(peeq_n))
        return {
            "stress": stress.to_numpy(),
            "A": A_f.to_numpy(),
            "b": b_f.to_numpy(),
            "c": c_f.to_numpy(),
            "d": d_f.to_numpy(),
            "scalars": sc.to_numpy(),
        }

    return run


def _assert_state_only_matches_factor_path(result, label):
    """State equal (bitwise on CPU, three ulps elsewhere); factors equal to 1e-15.

    Bitwise parity holds on CPU with ``fast_math=False``. Taichi 1.7.4 fuses FMAs on
    CUDA whatever ``fast_math`` says, and the two inlined bodies are fused
    differently (two CUDA runs: 0.22 ulp of max|sigma|, same iterations).
    Off CPU, the state carries the three-ulp budget of L503, and only the discrete
    outcome (iterations, converged, plastic) stays exact. See
    lesson L504.
    """

    stress, s = result["stress"], result["scalars"]
    if ti.lang.impl.current_cfg().arch in (ti.x64, ti.arm64):
        np.testing.assert_array_equal(
            stress[0].view(np.uint64), stress[1].view(np.uint64), err_msg=f"{label}: sigma"
        )
        np.testing.assert_array_equal(
            s[0].view(np.uint64),
            s[1].view(np.uint64),
            err_msg=f"{label}: dlam, iterations, converged, plastic",
        )
    else:
        _assert_within_ulps(stress[0], stress[1])
        _assert_within_ulps(s[0, :1], s[1, :1])
        np.testing.assert_array_equal(
            s[0, 1:], s[1, 1:], err_msg=f"{label}: iterations, converged, plastic"
        )
    if s[0, 2] == 1.0 and s[0, 3] == 1.0:
        for name in ("A", "b", "c"):
            error = _rel_inf(result[name][1], result[name][0])
            assert error <= 1.0e-15, f"{label}: _converged_factors {name} ({error:.3e})"
        d_ref = result["d"][0]
        d_error = abs(result["d"][1] - d_ref) / max(abs(d_ref), 1.0e-300)
        assert d_error <= 1.0e-15, f"{label}: _converged_factors d ({d_error:.3e})"


def test_state_only_return_matches_the_factor_carrying_path():
    """The state-only return equals the factor-carrying return bitwise.

    Cases: interior convergence, convergence on entry ``max_iter - 1``,
    ``max_iter == 1``, an adopted recovery attempt and exhaustion of both
    attempts.  Bitwise parity is a property of the CPU arithmetic, so it is
    checked with ``fast_math=False``; fast-math may contract the two inlined
    bodies differently, and CUDA does (see the assertion helper).
    """

    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu, fast_math=False, log_level=ti.WARN)
    sigma_n = np.array([10.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    oscillatory_deps = np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16])

    # Family 1: Hill48 with linear hardening, a smooth quadratically converging
    # Newton solve.
    hill = _state_only_parity_driver(
        AssociativeAnisotropicPlasticityBlock(
            _StressModel(_LinearHardening(90.0, 18.0)),
            Hill48Criterion((0.7, 0.45, 0.6, 1.4, 1.2, 1.6)),
        )
    )
    hill_deps = np.array([0.2, -0.1, -0.05, 0.31, -0.23, 0.17])
    interior = hill(np.zeros(6), hill_deps, 0.02, 60, 8)
    _assert_state_only_matches_factor_path(interior, "hill48 interior")
    interior_iterations = int(interior["scalars"][0, 1])
    assert interior["scalars"][0, 2] == 1.0 and interior["scalars"][0, 3] == 1.0
    assert 2 <= interior_iterations < 60, "convergence must land on an interior entry"
    edge_budget = interior_iterations - 1
    edge = hill(np.zeros(6), hill_deps, 0.02, edge_budget, 8)
    _assert_state_only_matches_factor_path(edge, "hill48 entry max_iter-1")
    assert edge["scalars"][0, 2] == 1.0, "the last step must still converge"
    assert edge["scalars"][0, 1] == edge_budget, "the post-loop entry is not counted"
    single = hill(np.zeros(6), hill_deps, 0.02, 1, 8)
    _assert_state_only_matches_factor_path(single, "hill48 max_iter=1")
    assert single["scalars"][0, 1] == 1.0

    # Family 2: J2 with the oscillatory carrier, whose full Newton step increases
    # the merit, so acceptance runs through the backtracking ladder.
    oscillatory = _state_only_parity_driver(
        AssociativeAnisotropicPlasticityBlock(
            _StressModel(_OscillatoryHardening()),
            J2Criterion(),
            max_iter=30,
        )
    )
    line_search = oscillatory(sigma_n, oscillatory_deps, 0.0, 30, 8)
    _assert_state_only_matches_factor_path(line_search, "oscillatory interior")
    ls_iterations = int(line_search["scalars"][0, 1])
    assert line_search["scalars"][0, 2] == 1.0 and 2 <= ls_iterations < 30
    ls_edge = oscillatory(sigma_n, oscillatory_deps, 0.0, ls_iterations - 1, 8)
    _assert_state_only_matches_factor_path(ls_edge, "oscillatory entry max_iter-1")
    assert ls_edge["scalars"][0, 2] == 1.0
    assert ls_edge["scalars"][0, 1] == ls_iterations - 1
    ls_single = oscillatory(sigma_n, oscillatory_deps, 0.0, 1, 8)
    _assert_state_only_matches_factor_path(ls_single, "oscillatory max_iter=1")
    assert ls_single["scalars"][0, 2] == 0.0, "max_iter=1 has no recovery"

    # Adopted recovery: attempt 0 structurally local-fails, attempt 1 converges
    # and is adopted (its iteration count is the replayed recovery's own).
    adopted = oscillatory(sigma_n, _LOCAL_FAILURE_DEPS, _LOCAL_FAILURE_PEEQ, 30, 1)
    _assert_state_only_matches_factor_path(adopted, "adopted recovery")
    assert adopted["scalars"][0, 2] == 1.0
    assert adopted["scalars"][2, 2] == 1.0 and adopted["scalars"][2, 3] == 0.0
    assert adopted["scalars"][0, 1] == adopted["scalars"][2, 1], "the recovery was adopted"
    assert _rel_inf(adopted["stress"][0], adopted["stress"][2]) <= 1.0e-13

    # Exhaustion: no backtracking against the oscillatory carrier; both attempts
    # fail and the state is reverted identically on both paths.
    exhausted = oscillatory(sigma_n, oscillatory_deps, 0.0, 30, 0)
    _assert_state_only_matches_factor_path(exhausted, "exhaustion")
    assert exhausted["scalars"][0, 2] == 0.0 and exhausted["scalars"][2, 3] == 1.0
    np.testing.assert_array_equal(exhausted["stress"][0], sigma_n)
    assert exhausted["scalars"][0, 0] == 0.0


# --------------------------------------------------------------------------- #
# Host contracts and the elastic branch (stub carriers, exact oracle).
# --------------------------------------------------------------------------- #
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
_G = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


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


class _CarrierStressModel:
    def __init__(self, *, elastic=None, plastic=None):
        self.elastic = _ElasticCarrier() if elastic is None else elastic
        self.plastic = _HardeningCarrier() if plastic is None else plastic


class _StubHillCriterion:
    name = "hill48"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def validate_params(self, params: dict) -> None:
        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        return ti_type

    @ti.func
    def value(self, sigma, peeq, params):
        return ti.sqrt(
            (sigma[0] - sigma[1]) ** 2
            + 1.7 * (sigma[1] - sigma[2]) ** 2
            + 0.45 * (sigma[2] - sigma[0]) ** 2
            + params * (2.2 * sigma[3] ** 2 + 3.4 * sigma[4] ** 2 + 4.6 * sigma[5] ** 2)
        )

    @ti.func
    def value_grad(self, sigma, peeq, params):
        q = self.value(sigma, peeq, params)
        zero = sigma - sigma
        return q, zero, q - q

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        # Elastic-only fixture seam; see lesson L093
        q = self.value(sigma, peeq, params)
        zero = sigma - sigma
        return q, zero, zero.outer_product(zero), q - q, zero


class _StubJ2Criterion(_StubHillCriterion):
    name = "j2"


_CARRIER_MODEL = _CarrierStressModel()
_STUB_HILL = _StubHillCriterion()
_STUB_J2 = _StubJ2Criterion()


class _FactoryContext:
    ti_type = ti.f64


def _elastic_block():
    """The stub-Hill elastic block of the current runtime (it owns parameter fields)."""

    if not _ELASTIC_BLOCKS:
        _ELASTIC_BLOCKS[0] = AssociativeAnisotropicPlasticityBlock(
            stress_model=_CARRIER_MODEL, criterion=_STUB_HILL, context=None
        )
    return _ELASTIC_BLOCKS[0]


def _elastic_fields():
    if not _ELASTIC_FIELDS:
        _ELASTIC_FIELDS.update(
            sigma_n=ti.Vector.field(6, ti.f64, shape=()),
            delta_eps=ti.Vector.field(6, ti.f64, shape=()),
            update_stress=ti.Vector.field(6, ti.f64, shape=()),
            tangent_stress=ti.Vector.field(6, ti.f64, shape=()),
            tangent=ti.Matrix.field(6, 6, ti.f64, shape=()),
            update_scalars=ti.field(ti.f64, shape=9),
            tangent_scalars=ti.field(ti.f64, shape=9),
        )
    return _ELASTIC_FIELDS


@ti.kernel
def _drive_elastic(
    block: ti.template(),
    sigma_n: ti.template(),
    delta_eps: ti.template(),
    update_stress: ti.template(),
    tangent_stress: ti.template(),
    tangent: ti.template(),
    update_scalars: ti.template(),
    tangent_scalars: ti.template(),
    peeq_n: ti.f64,
    criterion_param: ti.f64,
):
    (
        stress,
        peeq,
        edot,
        eqv_stress,
        j2_vm,
        dlam,
        work_increment,
        iterations,
        substeps,
        converged,
    ) = block.update(
        sigma_n[None],
        delta_eps[None],
        peeq_n,
        0.25,
        300.0,
        0.7,
        criterion_param,
    )
    (
        tangent_sig,
        tangent_peeq,
        tangent_edot,
        tangent_q,
        tangent_j2,
        tangent_dlam,
        tangent_work,
        tangent_iterations,
        tangent_substeps,
        tangent_ok,
        Cep,
    ) = block.update_with_tangent(
        sigma_n[None],
        delta_eps[None],
        peeq_n,
        0.25,
        300.0,
        0.7,
        criterion_param,
    )
    update_stress[None] = stress
    tangent_stress[None] = tangent_sig
    tangent[None] = Cep
    update_scalars[0] = peeq
    update_scalars[1] = edot
    update_scalars[2] = eqv_stress
    update_scalars[3] = j2_vm
    update_scalars[4] = dlam
    update_scalars[5] = work_increment
    update_scalars[6] = ti.cast(iterations, ti.f64)
    update_scalars[7] = ti.cast(substeps, ti.f64)
    update_scalars[8] = 1.0 if converged else 0.0
    tangent_scalars[0] = tangent_peeq
    tangent_scalars[1] = tangent_edot
    tangent_scalars[2] = tangent_q
    tangent_scalars[3] = tangent_j2
    tangent_scalars[4] = tangent_dlam
    tangent_scalars[5] = tangent_work
    tangent_scalars[6] = ti.cast(tangent_iterations, ti.f64)
    tangent_scalars[7] = ti.cast(tangent_substeps, ti.f64)
    tangent_scalars[8] = 1.0 if tangent_ok else 0.0


def _run_elastic(sigma_n, delta_eps, *, peeq_n=0.37, criterion_param=1.35):
    fields = _elastic_fields()
    fields["sigma_n"][None] = np.asarray(sigma_n, dtype=np.float64)
    fields["delta_eps"][None] = np.asarray(delta_eps, dtype=np.float64)
    _drive_elastic(
        _elastic_block(),
        fields["sigma_n"],
        fields["delta_eps"],
        fields["update_stress"],
        fields["tangent_stress"],
        fields["tangent"],
        fields["update_scalars"],
        fields["tangent_scalars"],
        peeq_n,
        criterion_param,
    )
    return {
        "stress": fields["update_stress"][None].to_numpy(),
        "tangent_stress": fields["tangent_stress"][None].to_numpy(),
        "tangent": fields["tangent"][None].to_numpy(),
        "scalars": fields["update_scalars"].to_numpy(),
        "tangent_scalars": fields["tangent_scalars"].to_numpy(),
    }


def _stub_criterion_oracle(sigma, parameter):
    return np.sqrt(
        (sigma[0] - sigma[1]) ** 2
        + 1.7 * (sigma[1] - sigma[2]) ** 2
        + 0.45 * (sigma[2] - sigma[0]) ** 2
        + parameter * (2.2 * sigma[3] ** 2 + 3.4 * sigma[4] ** 2 + 4.6 * sigma[5] ** 2)
    )


def _j2_oracle(sigma):
    deviator = sigma.copy()
    deviator[:3] -= np.mean(sigma[:3])
    return np.sqrt(1.5 * deviator @ _G @ deviator)


@pytest.mark.usefixtures("bit_identity_cpu")
def test_elastic_update_result_order_and_tangent_match_independent_oracle():
    sigma_n = np.array([12.0, -7.0, 4.0, 1.5, -2.5, 3.5])
    delta_eps = np.array([0.03, -0.012, 0.007, 0.011, -0.017, 0.023])
    peeq_n = 0.37
    parameter = 1.35
    result = _run_elastic(sigma_n, delta_eps, peeq_n=peeq_n, criterion_param=parameter)

    expected_stress = sigma_n + _C_RAW @ delta_eps
    expected_q = _stub_criterion_oracle(expected_stress, parameter)
    expected_j2 = _j2_oracle(expected_stress)
    np.testing.assert_allclose(result["stress"], expected_stress, rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(result["tangent_stress"], result["stress"])
    np.testing.assert_array_equal(result["tangent"], _C_RAW)
    np.testing.assert_array_equal(result["tangent_scalars"], result["scalars"])
    assert result["scalars"][2] != result["scalars"][3]
    # [peeq, edot, eqv_stress, j2_vm, dlam, work, iterations, substeps, converged]
    np.testing.assert_allclose(
        result["scalars"],
        np.array([peeq_n, 0.0, expected_q, expected_j2, 0.0, 0.0, 0.0, 1.0, 1.0]),
        rtol=1.0e-14,
        atol=1.0e-14,
    )


def test_public_metadata_and_host_built_C_G_are_exact():
    assert AssociativeAnisotropicPlasticityBlock.contract == EVP_BEHAVIOUR_CONTRACT
    assert AssociativeAnisotropicPlasticityBlock.internal_variables == (
        "sigma",
        "peeq",
        "edot",
        "temperature",
        "plastic_work",
    )
    assert AssociativeAnisotropicPlasticityBlock.result_fields == (
        "stress",
        "peeq",
        "edot",
        "eqv_stress",
        "j2_vm",
        "dlam",
        "plastic_work_increment",
        "iterations",
        "substeps",
        "converged",
    )
    assert AssociativeAnisotropicPlasticityBlock.tangent_result_fields == (
        *AssociativeAnisotropicPlasticityBlock.result_fields,
        "Cep",
    )
    np.testing.assert_array_equal(_elastic_block().C.to_numpy(), _C_RAW)
    np.testing.assert_array_equal(_elastic_block().G.to_numpy(), _G)


def test_registry_factory_contract_and_exact_compatibility():
    spec = get("brick", "AssociativeAnisotropicPlasticity")
    assert spec.cls is AssociativeAnisotropicPlasticityBlock
    assert spec.contract == EVP_BEHAVIOUR_CONTRACT
    assert spec.required == ("stress_model", "criterion", "context")
    assert AssociativeAnisotropicPlasticityBlock.compatibility.criteria == frozenset(
        {"j2", "hill48", "yld2004_18p", "yld2011_27p", "nixon_j2j3"}
    )

    built = build_evp_behaviour(
        {"Criterion": {"model": "hill48"}},
        stress_model=_CARRIER_MODEL,
        criterion=_STUB_HILL,
        context=_FactoryContext(),
    )
    assert isinstance(built, AssociativeAnisotropicPlasticityBlock)
    assert built.stress_model is _CARRIER_MODEL
    assert built.criterion is _STUB_HILL

    built_j2 = build_evp_behaviour(
        {
            "Behaviour": {"model": "AssociativeAnisotropicPlasticity"},
            "Criterion": {"model": "j2"},
        },
        stress_model=_CARRIER_MODEL,
        criterion=_STUB_J2,
        context=_FactoryContext(),
    )
    assert isinstance(built_j2, AssociativeAnisotropicPlasticityBlock)
    assert built_j2.criterion is _STUB_J2


def _missing_method_type(method_name):
    namespace = {
        name: value
        for name, value in vars(_StubHillCriterion).items()
        if name not in {method_name, "__dict__", "__weakref__"}
    }
    return type("IncompleteCriterion", (), namespace)


def test_criterion_validation_happens_at_construction_before_kernel_use():
    j2_block = AssociativeAnisotropicPlasticityBlock(_CARRIER_MODEL, _STUB_J2)
    assert j2_block.criterion is _STUB_J2

    class UnsupportedCriterion(_StubHillCriterion):
        name = "tresca"

    with pytest.raises(ValueError, match="does not support criterion 'tresca'"):
        AssociativeAnisotropicPlasticityBlock(_CARRIER_MODEL, UnsupportedCriterion())

    class NonAssociative(_StubHillCriterion):
        associative = False

    with pytest.raises(ValueError, match="requires an associative criterion"):
        AssociativeAnisotropicPlasticityBlock(_CARRIER_MODEL, NonAssociative())

    incomplete = _missing_method_type("value_grad_hess")()
    with pytest.raises(TypeError, match="value_grad_hess"):
        AssociativeAnisotropicPlasticityBlock(_CARRIER_MODEL, incomplete)

    oriented = _StubHillCriterion()
    oriented.orientation = np.eye(3)
    with pytest.raises(ValueError, match="orientation state"):
        AssociativeAnisotropicPlasticityBlock(_CARRIER_MODEL, oriented)


@pytest.mark.parametrize(
    ("option", "value"),
    [("rel_tol", True), ("rel_tol", np.nan), ("abs_tol", np.inf)],
)
def test_solver_tolerances_must_be_finite_positive_numbers(option, value):
    with pytest.raises(ValueError, match="finite positive"):
        AssociativeAnisotropicPlasticityBlock(_CARRIER_MODEL, _STUB_HILL, **{option: value})


@pytest.mark.parametrize("mode", ["analytic", None])
def test_unsupported_derivative_modes_fail_loudly(mode):
    with pytest.raises(ValueError, match="derivative_mode must be"):
        AssociativeAnisotropicPlasticityBlock(_CARRIER_MODEL, _STUB_HILL, derivative_mode=mode)


def test_stress_model_carrier_and_hardening_derivative_failures_are_host_side():
    class NoElasticSeam:
        pass

    with pytest.raises(TypeError, match="raw_voigt_matrix"):
        AssociativeAnisotropicPlasticityBlock(
            _CarrierStressModel(elastic=NoElasticSeam()), _StubHillCriterion()
        )

    class MissingDerivative(_HardeningCarrier):
        get_dR = None

    with pytest.raises(TypeError, match="get_dR"):
        AssociativeAnisotropicPlasticityBlock(
            _CarrierStressModel(plastic=MissingDerivative()), _StubHillCriterion()
        )

    class BadEnergySymmetry(_ElasticCarrier):
        def raw_voigt_matrix(self):
            bad = _C_RAW.copy()
            bad[0, 3] = 1.0
            return bad

    with pytest.raises(ValueError, match="symmetric in the Voigt metric"):
        AssociativeAnisotropicPlasticityBlock(
            _CarrierStressModel(elastic=BadEnergySymmetry()), _StubHillCriterion()
        )


class _ContextDriver:
    def __init__(self, result):
        self.result = result
        self.call = None

    def integrate(self, behaviour, state, delta_eps, dt, **kwargs):
        self.call = (behaviour, state, delta_eps, dt, kwargs)
        return self.result


def test_host_integrate_uses_only_explicit_validated_context_adapter():
    expected = (np.ones(6), {"peeq": 0.3}, np.eye(6))
    context = _ContextDriver(expected)
    block = AssociativeAnisotropicPlasticityBlock(_CARRIER_MODEL, _STUB_HILL, context=context)
    delta_eps = np.arange(6, dtype=float)
    assert block.integrate({"peeq": 0.2}, delta_eps, 0.5, tangent=True) is expected
    assert context.call[0] is block
    assert context.call[3:] == (0.5, {"tangent": True})

    with pytest.raises(RuntimeError, match=r"context.integrate"):
        _elastic_block().integrate({}, delta_eps, 1.0)
    bad = AssociativeAnisotropicPlasticityBlock(
        _CARRIER_MODEL, _STUB_HILL, context=_ContextDriver((np.ones(6),))
    )
    with pytest.raises(TypeError, match="must return"):
        bad.integrate({}, delta_eps, 1.0)


# --------------------------------------------------------------------------- #
# Consistent tangent and the decoupled stress / tangent failure signals.
# --------------------------------------------------------------------------- #
def _plain_kernel(block, dtype):
    key = id(block)
    if key not in _PLAIN_KERNELS:
        fields = _fields(dtype)

        @ti.kernel
        def drive(peeq_n: dtype):
            (
                stress,
                peeq,
                _edot,
                _q,
                _j2_vm,
                dlam,
                _work,
                _iterations,
                _substeps,
                converged,
            ) = block.update(
                fields["sigma"][None],
                fields["deps"][None],
                peeq_n,
                1.0,
                300.0,
                1.0,
                0.0,
            )
            fields["stress"][None] = stress
            fields["out"][0] = peeq
            fields["out"][1] = dlam
            fields["out"][2] = 1.0 if converged else 0.0

        _PLAIN_KERNELS[key] = drive
    return _PLAIN_KERNELS[key]


def _run_without_tangent(block, sigma_n, deps, *, peeq=0.0):
    """Tangent-free ``update``; returns ``(stress, [peeq, dlam, converged])``."""

    fields = _fields(block.float_ti)
    fields["sigma"][None] = np.asarray(sigma_n)
    fields["deps"][None] = np.asarray(deps)
    _plain_kernel(block, block.float_ti)(peeq)
    return fields["stress"][None].to_numpy(), fields["out"].to_numpy()[:3]


def _factored_kernel(block, dtype):
    """``update`` then ``factored_consistent_tangent`` on the converged state."""

    key = id(block)
    if key not in _FACTORED_KERNELS:
        fields = _fields(dtype)

        @ti.kernel
        def drive(peeq_n: dtype):
            (
                stress,
                _peeq,
                _edot,
                _q,
                _j2_vm,
                dlam,
                _work,
                _iterations,
                _substeps,
                converged,
            ) = block.update(
                fields["sigma"][None],
                fields["deps"][None],
                peeq_n,
                1.0,
                300.0,
                1.0,
                0.0,
            )
            tangent, tangent_ok = block.factored_consistent_tangent(
                stress, dlam, peeq_n, 1.0, 300.0, 1.0, 0.0
            )
            fields["stress"][None] = stress
            fields["tangent"][None] = tangent
            fields["out"][0] = 1.0 if converged else 0.0
            fields["out"][1] = dlam
            fields["out"][2] = float(tangent_ok)

        _FACTORED_KERNELS[key] = drive
    return _FACTORED_KERNELS[key]


def _run_factored(block, sigma_n, deps, *, peeq=0.0):
    """Returns ``(stress, [converged, dlam, tangent_ok], tangent)``."""

    fields = _fields(block.float_ti)
    fields["sigma"][None] = np.asarray(sigma_n)
    fields["deps"][None] = np.asarray(deps)
    _factored_kernel(block, block.float_ti)(peeq)
    return (
        fields["stress"][None].to_numpy(),
        fields["out"].to_numpy()[:3],
        fields["tangent"][None].to_numpy(),
    )


def _history_fixed_finite_difference(block, sigma_n, deps, peeq_n, step):
    derivative = np.empty((6, 6))
    for column in range(6):
        perturbation = np.zeros(6)
        perturbation[column] = step
        plus_stress, plus_out, _ = _run(block, sigma_n, deps + perturbation, peeq=peeq_n)
        minus_stress, minus_out, _ = _run(block, sigma_n, deps - perturbation, peeq=peeq_n)
        assert plus_out[8] == 1.0 and plus_out[4] > 0.0
        assert minus_out[8] == 1.0 and minus_out[4] > 0.0
        derivative[:, column] = (plus_stress - minus_stress) / (2.0 * step)
    return derivative


@pytest.mark.parametrize(
    ("criterion", "dtype", "step", "tolerance", "block_kwargs", "expected_iterations"),
    [
        pytest.param(
            J2Criterion(),
            ti.f64,
            2.0e-6,
            3.0e-5,
            {"max_iter": 1, "rel_tol": 2.0e-3, "abs_tol": 1.0e-10},
            1,
            id="j2-f64-max-iteration-boundary",
        ),
        # f32 central differences: at this step the truncation error alone is 3.6e-3 (the
        # f64 case shows it), and f32 rounding in the difference adds several 1e-3 that
        # move with the compiler's instruction order: measured 4.0e-3 to 7.4e-3 on stock
        # Taichi and 7.2e-3 to 9.0e-3 on NW Engine, whose f32 tangent differs from stock by
        # only 5e-5. The margins below (all > 1) still reject a wrong tangent.
        pytest.param(J2Criterion(), ti.f32, 2.0e-3, 1.2e-2, {}, None, id="j2-f32"),
        pytest.param(
            Hill48Criterion((0.7, 0.45, 0.6, 1.4, 1.2, 1.6)),
            ti.f64,
            2.0e-6,
            4.0e-5,
            {},
            None,
            id="hill48-f64",
        ),
        pytest.param(
            Hill48Criterion((0.7, 0.45, 0.6, 1.4, 1.2, 1.6)),
            ti.f32,
            2.0e-3,
            1.2e-2,
            {},
            None,
            id="hill48-f32",
        ),
    ],
)
def test_plastic_tangent_matches_history_fixed_finite_difference(
    criterion, dtype, step, tolerance, block_kwargs, expected_iterations
):
    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(90.0, 18.0)), criterion, ti_type=dtype, **block_kwargs
    )
    sigma_n = np.array([8.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    deps = np.array([0.42, -0.16, -0.08, 0.13, -0.09, 0.11])
    peeq_n = 0.03

    stress, out, tangent = _run(block, sigma_n, deps, peeq=peeq_n)
    finite_difference = _history_fixed_finite_difference(block, sigma_n, deps, peeq_n, step)

    assert out[8] == 1.0 and out[4] > 0.0
    assert np.all(np.isfinite(stress)) and np.all(np.isfinite(tangent))
    error = np.linalg.norm(tangent - finite_difference, ord=np.inf)
    elastic_margin = np.linalg.norm(tangent - block.C.to_numpy(), ord=np.inf)
    zero_margin = np.linalg.norm(tangent, ord=np.inf)
    wrong_shear = tangent.copy()
    wrong_shear[:, 3:] *= 0.5
    wrong_shear_margin = np.linalg.norm(wrong_shear - finite_difference, ord=np.inf)
    assert error < tolerance
    assert elastic_margin > 1.0
    assert zero_margin > 1.0
    assert wrong_shear_margin > 1.0
    if expected_iterations is not None:
        assert out[6] == expected_iterations


def test_final_tangent_solve_failure_preserves_converged_state_and_signals_explicitly():
    """A singular final Jacobian yields ``tangent_ok == 0`` without reverting the stress."""

    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_PlateauHardening()), _FlatCriterion()
    )
    sigma_n = np.array([7.0, -4.0, 2.0, 1.0, -3.0, 5.0])
    deps = np.array([0.2, -0.1, -0.1, 0.03, -0.02, 0.04])

    stress, out, tangent = _run_factored(block, sigma_n, deps, peeq=0.0)

    np.testing.assert_allclose(stress, sigma_n + block.C.to_numpy() @ deps, rtol=0.0, atol=3.0e-14)
    assert out[0] == 1.0
    assert out[1] == pytest.approx(1.0)
    np.testing.assert_array_equal(tangent, np.zeros((6, 6)))
    assert out[2] == 0.0


def test_non_tangent_update_preserves_converged_state_at_singular_final_jacobian():
    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_PlateauHardening()), _FlatCriterion()
    )
    sigma_n = np.array([7.0, -4.0, 2.0, 1.0, -3.0, 5.0])
    deps = np.array([0.2, -0.1, -0.1, 0.03, -0.02, 0.04])

    stress, out = _run_without_tangent(block, sigma_n, deps, peeq=0.0)

    np.testing.assert_allclose(stress, sigma_n + block.C.to_numpy() @ deps, rtol=0.0, atol=3.0e-14)
    np.testing.assert_allclose(out[:2], np.array([1.0, 1.0]), atol=3.0e-14)
    assert out[2] == 1.0


# --------------------------------------------------------------------------- #
# Convergence controls: per-call overrides, legacy rejection, unit invariance.
# --------------------------------------------------------------------------- #
_HILL_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
_HILL_DEPS = np.array([0.2, -0.1, -0.05, 0.31, -0.23, 0.17])
_HILL_PEEQ = 0.02


def _hill_block(scale=1.0):
    """Hill48 block with every stress-dimensioned input multiplied by ``scale``."""

    return AssociativeAnisotropicPlasticityBlock(
        _StressModel(
            _LinearHardening(sigma0=90.0 * scale, modulus=18.0 * scale),
            K=160.0 * scale,
            mu=80.0 * scale,
        ),
        Hill48Criterion(_HILL_COEFFS),
    )


def _brick_kernel(block):
    key = id(block)
    if key not in _CONTROL_KERNELS:
        dtype = block.float_ti
        fields = {
            "deps": ti.Vector.field(6, dtype, shape=()),
            "stress": ti.Vector.field(6, dtype, shape=()),
            "iters": ti.field(ti.i32, shape=()),
            "converged": ti.field(ti.i32, shape=()),
        }
        _CONTROL_FIELDS[key] = fields

        @ti.kernel
        def drive(peeq_n: dtype, max_iter: ti.i32, tol: dtype):
            zero = fields["deps"][None] - fields["deps"][None]
            (
                stress,
                _peeq,
                _edot,
                _q,
                _j2,
                _dlam,
                _work,
                iterations,
                _substeps,
                converged,
            ) = block.update(
                zero,
                fields["deps"][None],
                peeq_n,
                1.0,
                300.0,
                1.0,
                0.0,
                max_iter,
                tol,
            )
            fields["stress"][None] = stress
            fields["iters"][None] = iterations
            fields["converged"][None] = 1 if converged else 0

        _CONTROL_KERNELS[key] = drive
    return _CONTROL_KERNELS[key]


def _run_brick(block, deps, *, peeq=_HILL_PEEQ, max_iter=-1, tol=-1.0):
    kernel = _brick_kernel(block)
    fields = _CONTROL_FIELDS[id(block)]
    fields["deps"][None] = np.asarray(deps)
    kernel(peeq, max_iter, tol)
    return (
        fields["stress"][None].to_numpy(),
        int(fields["iters"][None]),
        int(fields["converged"][None]),
    )


class _LegacyElastic:
    mu = 80.0
    Lame = 120.0


@ti.data_oriented
class _LegacyHardening:
    @ti.func
    def get_R(self, peeq, yield_scale=1.0):
        return yield_scale * (90.0 + 18.0 * peeq)

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * 18.0


def _hill_kernel(model):
    key = id(model)
    if key not in _CONTROL_KERNELS:
        dtype = model.float_ti
        fields = {
            "eps": ti.Vector.field(6, dtype, shape=()),
            "converged": ti.field(ti.i32, shape=()),
            "plastic": ti.field(ti.i32, shape=()),
        }
        _CONTROL_FIELDS[key] = fields

        @ti.kernel
        def drive(peeq: dtype, max_iter: ti.i32, tol: dtype):
            _sigma, _peeq_new, _dlam, plastic, converged = model.stress_update(
                fields["eps"][None], peeq, 1.0, max_iter, tol
            )
            fields["converged"][None] = converged
            fields["plastic"][None] = plastic

        _CONTROL_KERNELS[key] = drive
    return _CONTROL_KERNELS[key]


def _run_hill(model, eps, *, peeq=_HILL_PEEQ, max_iter=50, tol=1e-12):
    kernel = _hill_kernel(model)
    fields = _CONTROL_FIELDS[id(model)]
    fields["eps"][None] = np.asarray(eps)
    kernel(peeq, max_iter, tol)
    return int(fields["converged"][None]), int(fields["plastic"][None])


def _sub_kernel(block):
    key = id(block)
    if key not in _CONTROL_KERNELS:
        dtype = block.float_ti
        fields = {
            "sigma": ti.Vector.field(6, dtype, shape=()),
            "deps": ti.Vector.field(6, dtype, shape=()),
            "iters": ti.field(ti.i32, shape=()),
            "substeps": ti.field(ti.i32, shape=()),
            "converged": ti.field(ti.i32, shape=()),
        }
        _CONTROL_FIELDS[key] = fields

        @ti.kernel
        def drive(peeq_n: dtype, dt: dtype, max_iter: ti.i32, tol: dtype):
            (
                _stress,
                _peeq,
                _edot,
                _q,
                _j2,
                _dlam,
                _work,
                iterations,
                substeps,
                converged,
            ) = block.update(
                fields["sigma"][None],
                fields["deps"][None],
                peeq_n,
                dt,
                300.0,
                1.0,
                0.0,
                max_iter,
                tol,
            )
            fields["iters"][None] = iterations
            fields["substeps"][None] = substeps
            fields["converged"][None] = 1 if converged else 0

        _CONTROL_KERNELS[key] = drive
    return _CONTROL_KERNELS[key]


def _run_sub(block, sigma_n, deps, *, peeq=0.0, dt=1.0, max_iter=-1, tol=-1.0):
    kernel = _sub_kernel(block)
    fields = _CONTROL_FIELDS[id(block)]
    fields["sigma"][None] = np.asarray(sigma_n)
    fields["deps"][None] = np.asarray(deps)
    kernel(peeq, dt, max_iter, tol)
    return (
        int(fields["iters"][None]),
        int(fields["substeps"][None]),
        int(fields["converged"][None]),
    )


def test_legacy_hill_plasticity_forwards_max_iter_to_the_delegated_return():
    model = HillPlasticity(_LegacyElastic(), _LegacyHardening(), _HILL_COEFFS)
    capped_converged, capped_plastic = _run_hill(model, _HILL_DEPS, max_iter=1)
    full_converged, full_plastic = _run_hill(model, _HILL_DEPS, max_iter=50)

    assert capped_plastic == 1 and full_plastic == 1
    assert full_converged == 1
    assert capped_converged == 0


def test_tightened_tol_increases_iterations_loosened_decreases():
    block = _hill_block()
    _s_loose, iters_loose, conv_loose = _run_brick(block, _HILL_DEPS, max_iter=64, tol=1.0e-3)
    _s_tight, iters_tight, conv_tight = _run_brick(block, _HILL_DEPS, max_iter=64, tol=1.0e-13)
    assert conv_loose == 1 and conv_tight == 1
    assert iters_loose >= 1
    assert iters_tight > iters_loose


def test_legacy_construction_time_convergence_controls_are_rejected():
    for control in ("max_iter", "tol", "rel_tol", "abs_tol"):
        with pytest.raises(TypeError) as excinfo:
            HillPlasticity(_LegacyElastic(), _LegacyHardening(), _HILL_COEFFS, **{control: 5})
        message = str(excinfo.value)
        assert control in message
        assert "stress_update" in message

    with pytest.raises(TypeError, match="unexpected keyword"):
        HillPlasticity(_LegacyElastic(), _LegacyHardening(), _HILL_COEFFS, bogus=1)


def test_residual_normalization_same_convergence_decisions_pa_mpa():
    """The same problem in MPa and in Pa converges identically; stress scales exactly."""

    scale = 1.0e6
    block_mpa = _hill_block(scale=1.0)
    stress_mpa, iters_mpa, conv_mpa = _run_brick(block_mpa, _HILL_DEPS, tol=1.0e-11)

    _clear_runtime()
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, default_ip=ti.i32)

    block_pa = _hill_block(scale=scale)
    stress_pa, iters_pa, conv_pa = _run_brick(block_pa, _HILL_DEPS, tol=1.0e-11)

    assert conv_mpa == 1 and conv_pa == 1
    assert iters_mpa == iters_pa
    np.testing.assert_allclose(stress_pa, stress_mpa * scale, rtol=1.0e-9)


def test_f32_default_tolerance_never_below_eps_scaled_floor():
    floor_f32 = convergence_tolerance_floor(ti.f32)
    floor_f64 = convergence_tolerance_floor(ti.f64)
    assert floor_f32 > floor_f64

    rel_f32, _abs_f32 = default_convergence_tolerances(ti.f32)
    rel_f64, _abs_f64 = default_convergence_tolerances(ti.f64)
    assert rel_f32 >= floor_f32
    assert rel_f64 == pytest.approx(1.0e-10)

    default_block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(90.0, 18.0)), J2Criterion(), ti_type=ti.f32
    )
    assert default_block.rel_tol >= floor_f32

    with pytest.warns(UserWarning, match="below the dtype-eps floor"):
        tight_block = AssociativeAnisotropicPlasticityBlock(
            _StressModel(_LinearHardening(90.0, 18.0)),
            J2Criterion(),
            ti_type=ti.f32,
            rel_tol=1.0e-12,
        )
    assert tight_block.rel_tol == pytest.approx(floor_f32)


def test_per_call_override_threads_through_substepping_retries():
    """A per-call ``max_iter=1`` reaches every inner substep solve and changes the outcome."""

    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_OscillatoryHardening()),
        J2Criterion(),
        max_iter=30,
        line_search_steps=8,
        substep_policy=SubstepPolicy(max_substeps=32, cut_factor=2),
    )
    sigma_n = np.array([10.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    deps = np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16])

    _iters_default, subs_default, conv_default = _run_sub(block, sigma_n, deps)
    _iters_capped, subs_capped, conv_capped = _run_sub(block, sigma_n, deps, max_iter=1)

    assert conv_default == 1
    assert (conv_capped == 0) or (subs_capped > subs_default)


# --------------------------------------------------------------------------- #
# Exact in-dtype zeros on the elastic branch.
#
# A CUDA f32 Nixon cell reported dlam = -9.4e-7 on an elastic step because the
# zero was formed as q_trial - q_trial and contracted into an FMA.  CPU does not
# contract that expression, so these tests pin what a CPU run can see: exact
# +0 multipliers and rates, and a refused non-finite trial.
# see lesson L442
# --------------------------------------------------------------------------- #
_NIXON_E, _NIXON_NU = 70_000.0, 0.31
_NIXON_PARAMS = NixonParams(
    tuple(nixon_ref.MATERIAL["peeq_knots"]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][0]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][1]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][2]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][3]),
    *(float(v) for v in nixon_ref.MATERIAL["a1_a5_a6"]),
)
_NIXON_CARD = dict(
    zip(("sigma0", "eps0", "n", "m", "edot0"), map(float, nixon_ref.MATERIAL["hardening"]))
)
_NIXON_DT = 0.01
_D1 = np.array([1.0, -0.35, -0.35, 0.12, -0.06, 0.09])
_D2 = np.array([0.10, 0.05, -0.15, 0.35, -0.25, 0.30])
# Seven plastic steps (load, non-proportional shear, partial reversal), then an elastic unload.
_NIXON_PATH = 0.004 * np.asarray([_D1] * 4 + [_D2] * 2 + [-0.3 * _D2] + [-1.5 * _D1])
_ELASTIC_STEP = 7


@pytest.fixture
def f32_runtime():
    """f32 CPU runtime with ``fast_math=True`` and the bounded compile lane."""

    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f32,
        fast_math=True,
        advanced_optimization=False,
        cfg_optimization=False,
        log_level=ti.WARN,
    )
    try:
        yield
    finally:
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)


def _nixon_elastic_matrix():
    lam = _NIXON_E * _NIXON_NU / ((1.0 + _NIXON_NU) * (1.0 - 2.0 * _NIXON_NU))
    two_mu = _NIXON_E / (1.0 + _NIXON_NU)
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[range(3), range(3)] += two_mu
    C[3:, 3:] = np.eye(3) * two_mu
    return C


def _nixon_f32_block():
    model = SimpleNamespace(
        elastic=SimpleNamespace(raw_voigt_matrix=_nixon_elastic_matrix),
        plastic=NixonRateHardening(_NIXON_CARD, ti.f32),
    )
    return build_evp_behaviour(
        {
            "Behaviour": {
                "model": "AssociativeAnisotropicPlasticity",
                "options": {"rel_tol": 5.0e-6, "abs_tol": 5.0e-7},
            },
            "Criterion": {"model": "nixon_j2j3"},
        },
        stress_model=model,
        criterion=NixonCriterion(_NIXON_PARAMS, ti.f32),
        context=SimpleNamespace(ti_type=ti.f32),
    )


def test_elastic_f32_nixon_step_returns_exact_zero_multiplier_and_rate(f32_runtime):
    block = _nixon_f32_block()
    ft = ti.f32
    sigma_n = ti.Vector.field(6, ft, shape=())
    delta_eps = ti.Vector.field(6, ft, shape=())
    peeq_n = ti.field(ft, shape=())
    stress = ti.Vector.field(6, ft, shape=())
    scalars = ti.Vector.field(3, ft, shape=())
    flag = ti.field(ti.i32, shape=())

    @ti.kernel
    def step():
        # see lesson L497
        for _ in range(1):
            (
                new_stress,
                peeq,
                edot,
                _eqv,
                _j2,
                dlam,
                _work,
                _iterations,
                _substeps,
                converged,
                _tangent,
            ) = block.update_with_tangent(
                sigma_n[None],
                delta_eps[None],
                peeq_n[None],
                ti.cast(_NIXON_DT, ft),
                ti.cast(293.15, ft),
                ti.cast(1.0, ft),
                ti.cast(0.0, ft),
            )
            stress[None] = new_stress
            scalars[None] = ti.Vector([peeq, edot, dlam], dt=ft)
            flag[None] = 1 if converged else 0

    state_sigma = np.zeros(6, np.float32)
    state_peeq = np.float32(0.0)
    for index, increment in enumerate(_NIXON_PATH):
        sigma_n[None] = state_sigma
        delta_eps[None] = increment.astype(np.float32)
        peeq_n[None] = state_peeq
        step()
        peeq, edot, dlam = scalars[None].to_numpy()
        assert flag[None] == 1, f"step {index} did not converge"
        if index < _ELASTIC_STEP:
            assert dlam > 0.0, f"step {index} must be plastic to build history"
        state_sigma = stress[None].to_numpy()
        previous_peeq, state_peeq = state_peeq, np.float32(peeq)

    assert previous_peeq > 0.0
    assert dlam == 0.0 and not np.signbit(dlam)
    assert edot == 0.0 and not np.signbit(edot)
    assert state_peeq == previous_peeq


def test_coupled_return_state_zero_is_exact_for_elastic_and_refused_trials(f32_runtime):
    """Elastic ``q_trial`` gives an exact +0; a non-finite one is refused with ``dlam = 0``."""

    block = _nixon_f32_block()
    ft = ti.f32
    out = ti.field(ft, shape=(4, 3))

    @ti.kernel
    def drive(q_values: ti.types.vector(4, ft)):
        sigma = ti.Vector([1.0, -0.5, 0.25, 0.1, -0.2, 0.05], dt=ft)
        active, _has_ceiling = block.criterion.peeq_segment_ceiling(ti.cast(0.0, ft))
        for k in ti.static(range(4)):
            _sigma, dlam, _iterations, converged, plastic, _A, _b, _c, d = _coupled_return_state(
                block.C,
                block.G,
                sigma,
                sigma,
                q_values[k],
                ti.cast(0.0, ft),
                ti.cast(_NIXON_DT, ft),
                ti.cast(293.15, ft),
                ti.cast(1.0, ft),
                block.criterion,
                block.hardening,
                ti.cast(0.0, ft),
                ti.cast(block.max_iter, ti.i32),
                ti.cast(block.rel_tol + block.abs_tol, ft),
                block.line_search_steps,
                block.criterion.sigma_ref,
                active,
                block.frozen_segment_criterion,
            )
            out[k, 0] = dlam
            out[k, 1] = d
            out[k, 2] = ti.cast(1 if (converged and not plastic) else 0, ft)

    # elastic (q far below yield), NaN, +inf, -inf
    drive(ti.Vector([0.555, np.nan, np.inf, -np.inf], dt=ft))
    result = out.to_numpy()
    elastic = result[0]
    assert elastic[0] == 0.0 and not np.signbit(elastic[0])
    assert elastic[1] == 0.0 and not np.signbit(elastic[1])
    assert elastic[2] == 1.0
    for row in result[1:]:
        assert row[0] == 0.0 and not np.signbit(row[0])
        assert row[1] == 0.0 and not np.signbit(row[1])
        assert row[2] == 0.0


def _typed_as(value, dtype, shape):
    """Trace-time check of a Taichi value's element dtype and shape."""

    ptr = value.ptr
    element = ptr.get_rvalue_type().element_type() if ptr.is_tensor() else ptr.get_rvalue_type()
    observed = tuple(ptr.get_shape()) if ptr.is_tensor() else ()
    return element == dtype and observed == shape


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_exact_zero_like_preserves_dtype_shape_and_sign(dtype):
    big = 3.0e38 if dtype == ti.f32 else 1.0e300
    out = ti.field(dtype, shape=5)

    @ti.kernel
    def probe(a: dtype, b: dtype):
        product = a * b
        s = exact_zero_like(product)
        v = exact_zero_like(ti.Vector([product, -product, a], dt=dtype))
        m = exact_zero_like(ti.Matrix([[a, b], [product, -a]], dt=dtype))
        ti.static_assert(_typed_as(s, dtype, ()))
        ti.static_assert(_typed_as(v, dtype, (3,)))
        ti.static_assert(_typed_as(m, dtype, (2, 2)))
        out[0] = s
        out[1] = v[0] + v[1] + v[2]
        out[2] = m[0, 0] + m[0, 1] + m[1, 0] + m[1, 1]
        out[3] = exact_zero_like(-product)
        out[4] = exact_zero_like(product * product)

    probe(-1.1, big / 2.0)
    values = out.to_numpy()
    np.testing.assert_array_equal(values, np.zeros(5))
    assert not np.any(np.signbit(values))
