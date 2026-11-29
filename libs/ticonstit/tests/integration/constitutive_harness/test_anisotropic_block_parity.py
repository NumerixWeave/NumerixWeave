"""Generic anisotropic block parity with the optimized J2 brick and the legacy Hill seam.

Covers stress/tangent parity, the unified failure result, one local solve per legacy
update, and explicit (never silent) tangent-failure status.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.anisotropic_behaviour_helpers import (
    _ANISO_HILL,
    _C_RAW,
    _J2_HILL,
    _drive_failure_contracts,
    _drive_legacy_and_generic,
    _Elastic,
    _independent_hill_return,
    _independent_hill_tangent,
    _LinearHardening,
    _make_j2_pair,
    _run_j2_pair,
    _StressModel,
)

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.criteria import (
    CRITERION_DEVICE_CONTRACT,
    Hill48Criterion,
    J2Criterion,
    validate_parameter_mapping,
)
from ticonstit.Stress_models.HillPlasticity import HillPlasticity

# A strain increment that puts the material firmly in the plastic regime.
_PLASTIC_DEPS = np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16])
_PEEQ_N = 0.13


def _assert_within_ulps(observed, expected, ulps=3):
    """Two code paths for one quantity agree to ``ulps`` ulps of their largest entry.

    ``np.array_equal`` held under the default optimizer, but with
    TI_ADVANCED_OPTIMIZATION=0 / TI_CFG_OPTIMIZATION=0 each path keeps its own FMA
    contraction and summation order (measured on CUDA): the class-D budget of L499.
    """
    observed = np.asarray(observed, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    scale = max(float(np.max(np.abs(observed))), float(np.max(np.abs(expected))), 1.0e-300)
    np.testing.assert_allclose(
        observed, expected, rtol=0.0, atol=ulps * np.finfo(np.float64).eps * scale
    )


# Plateau hardening + flat criterion: the return converges at a state whose final
# seven-variable Jacobian is singular (converged stress, no admissible tangent).
@ti.data_oriented
class _PlateauHardening:
    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        R = yield_scale * (100.0 + 20.0 * peeq)
        dR = yield_scale * 20.0
        if peeq >= 0.999999999:
            R = yield_scale * 120.0
            dR = 0.0
        return R, 1.0, 1.0, dR, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        R = yield_scale * (100.0 + 20.0 * peeq)
        dR = yield_scale * 20.0
        if peeq >= 0.999999999:
            R = yield_scale * 120.0
            dR = 0.0
        return R, dR

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * 20.0

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _FlatCriterion:
    """Converge at a state whose final seven-variable Jacobian is singular."""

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
        return 120.0

    @ti.func
    def value_grad(self, sigma, peeq, params):
        zero = sigma - sigma
        return 120.0, zero, 0.0

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        zero = sigma - sigma
        return 120.0, zero, zero.outer_product(zero), 0.0, zero


# Transparent behaviour proxy injected through HillPlasticity's ``behaviour`` seam:
# tallies every nonlinear return (``update``) and every tangent factorization.
@ti.data_oriented
class _CountingBehaviour:
    def __init__(self, inner, solve_counter, tangent_counter):
        self.inner = inner
        self.solve_counter = solve_counter
        self.tangent_counter = tangent_counter

    @ti.func
    def update(
        self,
        sigma_n,
        delta_eps,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
        max_iter,
        tol,
    ):
        self.solve_counter[None] += 1
        return self.inner.update(
            sigma_n,
            delta_eps,
            peeq_n,
            dt,
            temperature,
            yield_scale,
            criterion_params,
            max_iter,
            tol,
        )

    @ti.func
    def factored_consistent_tangent(
        self, sigma, dlam, peeq_n, dt, temperature, yield_scale, criterion_params
    ):
        self.tangent_counter[None] += 1
        return self.inner.factored_consistent_tangent(
            sigma, dlam, peeq_n, dt, temperature, yield_scale, criterion_params
        )


@pytest.mark.parametrize(
    ("modulus", "delta_eps", "plastic"),
    [
        (35.0, np.array([0.01, -0.004, -0.003, 0.002, -0.001, 0.003]), False),
        (0.0, np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16]), True),
        (35.0, np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16]), True),
    ],
    ids=("elastic", "perfect-plastic", "linear-hardening"),
)
def test_generic_j2_matches_optimized_path(modulus, delta_eps, plastic):
    optimized, generic = _make_j2_pair(modulus)
    sigma_n = np.array([10.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    stresses, tangents, scalars = _run_j2_pair(optimized, generic, sigma_n, delta_eps, peeq=0.08)
    np.testing.assert_allclose(stresses[1], stresses[0], rtol=2.0e-10, atol=2.0e-10)
    # Tangent tolerance 4e-8 (not 1e-10): the two paths solve independently and the
    # tangent passes through a near-singular 7x7 system; the cross-path floor is ~2.5e-8.
    np.testing.assert_allclose(tangents[1], tangents[0], rtol=4.0e-8, atol=4.0e-8)
    np.testing.assert_allclose(scalars[1, :2], scalars[0, :2], rtol=2.0e-10, atol=2.0e-10)
    np.testing.assert_array_equal(scalars[:, 2], np.ones(2))
    assert bool(scalars[0, 0] > 0.0) is plastic


def test_generic_anisotropic_hill_matches_legacy_stress_state_and_tangent():
    hardening = _LinearHardening(modulus=35.0)
    legacy = HillPlasticity(_Elastic(), hardening, _ANISO_HILL)
    generic = AssociativeAnisotropicPlasticityBlock(
        _StressModel(hardening),
        Hill48Criterion(_ANISO_HILL),
        rel_tol=1.0e-12,
        abs_tol=1.0e-12,
    )
    eps = np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16])
    stresses = np.empty((2, 6), dtype=np.float64)
    tangents = np.empty((2, 6, 6), dtype=np.float64)
    scalars = np.empty((2, 3), dtype=np.float64)
    _drive_legacy_and_generic(legacy, generic, eps, 0.13, stresses, tangents, scalars)
    oracle_stress, oracle_dl, _oracle_residual = _independent_hill_return(eps, _ANISO_HILL)
    oracle_tangent = _independent_hill_tangent(eps, _ANISO_HILL)
    wrong_coeff_stress, _wrong_dl, _wrong_residual = _independent_hill_return(
        eps,
        (
            _ANISO_HILL[0],
            _ANISO_HILL[1],
            _ANISO_HILL[2],
            _ANISO_HILL[5],
            _ANISO_HILL[4],
            _ANISO_HILL[3],
        ),
    )
    wrong_coeff_margin = np.linalg.norm(wrong_coeff_stress - oracle_stress, ord=np.inf)
    wrong_shear_tangent = tangents[0].copy()
    wrong_shear_tangent[:, 3:] *= 0.5
    wrong_shear_margin = np.linalg.norm(wrong_shear_tangent - oracle_tangent, ord=np.inf)
    np.testing.assert_allclose(stresses[0], stresses[1], rtol=2.0e-10, atol=2.0e-10)
    np.testing.assert_allclose(tangents[0], tangents[1], rtol=4.0e-8, atol=4.0e-8)
    np.testing.assert_allclose(scalars[0], scalars[1], rtol=2.0e-10, atol=2.0e-10)
    for path in range(2):
        np.testing.assert_allclose(stresses[path], oracle_stress, rtol=2.0e-10, atol=2.0e-10)
        np.testing.assert_allclose(tangents[path], oracle_tangent, rtol=4.0e-7, atol=4.0e-7)
    np.testing.assert_allclose(
        scalars,
        np.array([[oracle_dl, 0.13 + oracle_dl, 1.0]] * 2),
        rtol=2.0e-10,
        atol=2.0e-10,
    )
    assert wrong_coeff_margin > 0.5
    assert wrong_shear_margin > 1.0
    assert scalars[0, 0] > 0.0


def test_failed_generic_and_legacy_updates_return_identical_last_converged_state():
    """Forced non-convergence returns the last-converged state on both paths, not the predictor."""
    hardening = _LinearHardening(modulus=35.0)
    generic = AssociativeAnisotropicPlasticityBlock(
        _StressModel(hardening), J2Criterion(), max_iter=0
    )
    legacy = HillPlasticity(_Elastic(), hardening, _J2_HILL)
    deps = np.array([0.8, -0.3, -0.2, 0.1, -0.2, 0.3])
    stresses = np.zeros((4, 6), dtype=np.float64)
    tangents = np.zeros((2, 6, 6), dtype=np.float64)
    scalars = np.zeros((2, 4), dtype=np.float64)
    _drive_failure_contracts(generic, legacy, deps, stresses, tangents, scalars)

    last_converged = np.zeros(6)
    predictor = _C_RAW @ deps
    # Identical failure STRESS: both paths return the last-converged state.
    np.testing.assert_array_equal(stresses[0], last_converged)
    np.testing.assert_array_equal(stresses[1], last_converged)
    np.testing.assert_array_equal(stresses[0], stresses[1])
    # The failure stress is NOT the elastic predictor.
    assert np.linalg.norm(predictor, ord=np.inf) > 1.0
    assert not np.allclose(stresses[1], predictor)
    # Elastic predictor stays separately retrievable and correct on both paths.
    np.testing.assert_allclose(stresses[2], predictor, rtol=1.0e-10, atol=1.0e-10)
    np.testing.assert_allclose(stresses[3], predictor, rtol=1.0e-10, atol=1.0e-10)
    # Generic ``sigma_n + C @ deps`` vs legacy ``pushforward @ (Cmat6 @ (pullback @ deps))``:
    # the same predictor by two operation orders; lambda*tr cancels against 2*mu*eps_i
    # (36 - 48 = -12), so a contraction change shows as an ulp of the operands
    # (CUDA: 6.7e-15 at |sigma| 164). Three ulps of the largest entry.
    _assert_within_ulps(stresses[2], stresses[3])
    # Generic failure tangent is a zero matrix (no admissible consistent tangent).
    np.testing.assert_array_equal(tangents[0], np.zeros((6, 6)))
    # Identical failure STATUS: non-converged, zero multiplier, unchanged peeq.
    np.testing.assert_array_equal(scalars[0, :3], np.array([0.23, 0.0, 0.0]))
    assert scalars[1, 0] == 0.23  # peeq unchanged
    assert scalars[1, 1] == 0.0  # zero plastic multiplier
    assert scalars[1, 2] == 1.0  # legacy retains its plastic classification
    assert scalars[1, 3] == 0.0  # legacy reports non-convergence
    # The convergence flag agrees across paths (both signal failure).
    assert scalars[0, 2] == scalars[1, 3]


@pytest.fixture
def _fresh_taichi():
    """Drop the per-test kernels/fields after cases that build closures over a HillPlasticity."""
    yield
    gc.collect()
    ti.reset()


@pytest.mark.usefixtures("_fresh_taichi")
def test_solve_invocation_counter_exactly_one_per_legacy_update():
    """One legacy stress_update + consistent_tangent pair runs exactly one nonlinear solve."""

    hill = HillPlasticity(_Elastic(), _LinearHardening(sigma0=90.0, modulus=18.0), _ANISO_HILL)
    solve_counter = ti.field(ti.i32, shape=())
    tangent_counter = ti.field(ti.i32, shape=())
    hill.behaviour = _CountingBehaviour(hill.behaviour, solve_counter, tangent_counter)

    eps_field = ti.Vector.field(6, ti.f64, shape=())
    out_tangent = ti.Matrix.field(6, 6, ti.f64, shape=())
    out_scalars = ti.field(ti.f64, shape=4)
    eps_field[None] = _PLASTIC_DEPS

    @ti.kernel
    def drive(peeq: ti.f64):
        eps = eps_field[None]
        sigma, peeq_new, dlam, plastic, converged = hill.stress_update(eps, peeq)
        tangent, tangent_ok = hill.consistent_tangent(sigma, peeq_new, dlam, plastic, converged)
        out_tangent[None] = tangent
        out_scalars[0] = ti.cast(converged, ti.f64)
        out_scalars[1] = dlam
        out_scalars[2] = ti.cast(plastic, ti.f64)
        out_scalars[3] = ti.cast(tangent_ok, ti.f64)

    solve_counter[None] = 0
    tangent_counter[None] = 0
    drive(_PEEQ_N)

    scalars = out_scalars.to_numpy()
    assert scalars[0] == 1.0  # the step converged (real plastic update)
    assert scalars[2] == 1.0 and scalars[1] > 0.0  # genuinely plastic
    assert scalars[3] == 1.0  # tangent_ok
    # Exactly ONE nonlinear local solve covered BOTH halves of the split API.
    assert int(solve_counter[None]) == 1
    # The tangent half ran (so the count is not vacuous) but re-solved 0.
    assert int(tangent_counter[None]) == 1
    assert np.all(np.isfinite(out_tangent[None].to_numpy()))


@pytest.mark.usefixtures("_fresh_taichi")
def test_constructed_tangent_failure_state_caller_sees_explicit_failure():
    """A non-convergent legacy update reports converged == 0 and tangent_ok == 0 explicitly."""

    hill = HillPlasticity(_Elastic(), _LinearHardening(sigma0=90.0, modulus=18.0), _ANISO_HILL)

    eps_field = ti.Vector.field(6, ti.f64, shape=())
    out = ti.field(ti.f64, shape=3)
    eps_field[None] = _PLASTIC_DEPS

    @ti.kernel
    def drive(peeq: ti.f64):
        eps = eps_field[None]
        # max_iter=0 forces the transactional non-convergence branch.
        sigma, peeq_new, dlam, plastic, converged = hill.stress_update(eps, peeq, 1.0, 0, 1.0e-12)
        _tangent, tangent_ok = hill.consistent_tangent(sigma, peeq_new, dlam, plastic, converged)
        out[0] = ti.cast(converged, ti.f64)
        out[1] = ti.cast(plastic, ti.f64)
        out[2] = ti.cast(tangent_ok, ti.f64)

    drive(_PEEQ_N)
    values = out.to_numpy()
    assert values[1] == 1.0  # classified plastic
    assert values[0] == 0.0  # stress solve did NOT converge (explicit)
    assert values[2] == 0.0  # tangent_ok == 0 reaches the caller explicitly


@pytest.mark.usefixtures("_fresh_taichi")
def test_converged_stress_and_failed_tangent_impossible_to_observe_silently():
    """A zero tangent on a converged plastic state always comes with tangent_ok == 0."""

    singular = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_PlateauHardening()), _FlatCriterion()
    )
    healthy = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_LinearHardening(sigma0=90.0, modulus=18.0)),
        Hill48Criterion(_ANISO_HILL),
        rel_tol=1.0e-12,
        abs_tol=1.0e-12,
    )

    sigma_field = ti.Vector.field(6, ti.f64, shape=())
    deps_field = ti.Vector.field(6, ti.f64, shape=())
    results = ti.field(ti.f64, shape=3)  # [tangent_ok, ||tangent||_inf, converged]
    stress_out = ti.Vector.field(6, ti.f64, shape=())

    def _run(block, sigma_n, deps, peeq_n):
        sigma_field[None] = np.asarray(sigma_n)
        deps_field[None] = np.asarray(deps)

        @ti.kernel
        def drive(peeq: ti.f64):
            (
                stress,
                _peeq,
                _edot,
                _q,
                _j2,
                dlam,
                _work,
                _iters,
                _subs,
                converged,
            ) = block.update(sigma_field[None], deps_field[None], peeq, 1.0, 300.0, 1.0, 0.0)
            tangent, tangent_ok = block.factored_consistent_tangent(
                stress, dlam, peeq, 1.0, 300.0, 1.0, 0.0
            )
            stress_out[None] = stress
            norm = ti.abs(tangent[0, 0])
            for i, j in ti.static(ti.ndrange(6, 6)):
                norm = ti.max(norm, ti.abs(tangent[i, j]))
            results[0] = ti.cast(tangent_ok, ti.f64)
            results[1] = norm
            results[2] = ti.cast(converged, ti.f64)

        drive(peeq_n)
        return (
            stress_out[None].to_numpy(),
            float(results[0]),
            float(results[1]),
            float(results[2]),
        )

    sigma_n = np.array([7.0, -4.0, 2.0, 1.0, -3.0, 5.0])

    singular_stress, singular_ok, singular_norm, singular_conv = _run(
        singular, sigma_n, np.array([0.2, -0.1, -0.1, 0.03, -0.02, 0.04]), 0.0
    )
    _healthy_stress, healthy_ok, healthy_norm, healthy_conv = _run(
        healthy, sigma_n, _PLASTIC_DEPS, _PEEQ_N
    )

    # Singular case: the stress converged and is preserved (not reverted),
    # the tangent is zero, but that zero is NEVER silent (flag == 0).
    assert singular_conv == 1.0
    assert not np.allclose(singular_stress, sigma_n)
    assert singular_norm == 0.0
    assert singular_ok == 0.0

    # Healthy control: a converged plastic stress yields a nonzero tangent
    # with tangent_ok == 1 — proving zero+silent cannot co-occur.
    assert healthy_conv == 1.0
    assert healthy_norm > 1.0
    assert healthy_ok == 1.0
