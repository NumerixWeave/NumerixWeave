"""Yld degeneracy handling through anisotropic constitutive bricks."""

import gc
import os
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.criteria import (
    Yld2004Criterion,
    Yld2004Params,
    Yld2011Criterion,
    Yld2011Params,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_ROOT = Path(__file__).resolve().parents[5]


def _load(name, params_cls):
    with np.load(_ROOT / f"tests/oracles/data/{name}_goldens.npz", allow_pickle=False) as golden:
        exponent = float(golden["parameters"][0])
        coefficients = golden["source_coefficients"].copy()
    params = params_cls(exponent, tuple(float(v) for v in coefficients.flat))
    return params, coefficients


_YLD2004_PARAMS, _YLD2004_COEF = _load("yld2004", Yld2004Params)
_YLD2011_PARAMS, _YLD2011_COEF = _load("yld2011", Yld2011Params)


def _transformation(coefficients):
    c12, c13, c21, c23, c31, c32, c44, c55, c66 = coefficients
    source = np.array(
        [
            [0.0, -c12, -c13, 0.0, 0.0, 0.0],
            [-c21, 0.0, -c23, 0.0, 0.0, 0.0],
            [-c31, -c32, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c55, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c66],
        ]
    )
    deviator = np.eye(6)
    deviator[:3, :3] -= 1.0 / 3.0
    return source @ deviator


def _symmetric_matrix(raw):
    xx, yy, zz, xy, xz, yz = raw
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


_YLD2004_MAPS = tuple(_transformation(g) for g in _YLD2004_COEF)
_YLD2011_MAPS = tuple(_transformation(g) for g in _YLD2011_COEF)


def _normalized_gaps(stress, maps, dtype):
    stress = np.asarray(stress, dtype=dtype)
    gaps = []
    for mapping in maps:
        narrowed = np.asarray(mapping, dtype=dtype)
        eigenvalues = np.linalg.eigvalsh(_symmetric_matrix(narrowed @ stress))
        scale = float(np.max(np.abs(eigenvalues)))
        assert scale > 0.0
        gaps.append(float(np.min(np.diff(eigenvalues))) / scale)
    return np.asarray(gaps)


def _active_repeated_stress(coefficients):
    c12, c13, c21, c23 = coefficients[:4]
    x = c13 - c12 - c23
    y = -(c13 - c23 + c21)
    return 100.0 * np.array([x, y, -x - y, 0.0, 0.0, 0.0])


def _state_at_normalized_gap(repeated, maps, dtype, target_gap):
    """Bisect a fixed perturbation until the minimum map gap reaches target."""

    direction = np.array([19.0, -7.0, -12.0, 11.0, -13.0, 17.0])
    lower, upper = 0.0, 1.0e-8
    while np.min(_normalized_gaps(repeated + upper * direction, maps, dtype)) < target_gap:
        upper *= 2.0
    for _ in range(90):
        middle = 0.5 * (lower + upper)
        state = np.asarray(repeated + middle * direction, dtype=dtype)
        if np.min(_normalized_gaps(state, maps, dtype)) < target_gap:
            lower = middle
        else:
            upper = middle
    return np.asarray(repeated + upper * direction, dtype=dtype)


_YLD2004_REPEATED = _active_repeated_stress(_YLD2004_COEF[0])
_YLD2011_REPEATED = _active_repeated_stress(_YLD2011_COEF[0])

# Module-level criteria (built at import, used after the CPU init fixture; the
# host ti.Matrix constants survive the reset).
_YLD2004_F64 = Yld2004Criterion(
    _YLD2004_PARAMS, ti.f64, derivative_backend="analytic_grad_numeric_hess"
)
_YLD2004_F32 = Yld2004Criterion(
    _YLD2004_PARAMS, ti.f32, derivative_backend="analytic_grad_numeric_hess"
)
_YLD2011_F64 = Yld2011Criterion(
    _YLD2011_PARAMS, ti.f64, derivative_backend="analytic_grad_numeric_hess"
)
_YLD2011_F32 = Yld2011Criterion(
    _YLD2011_PARAMS, ti.f32, derivative_backend="analytic_grad_numeric_hess"
)


@ti.func
def _write_both_normals(
    criterion: ti.template(),
    sigma,
    state,
    source_normals: ti.template(),
    analytic_normals: ti.template(),
    flags: ti.template(),
):
    _q_source, source_normal = criterion._source_tensor_gradient(sigma, criterion_row(criterion))
    _q_hyb, analytic_normal, source_fallback = criterion._hybrid_tensor_gradient(
        sigma, criterion_row(criterion)
    )
    flags[state] = ti.cast(source_fallback, criterion.float_ti)
    for coordinate in ti.static(range(6)):
        source_normals[state, coordinate] = source_normal[coordinate]
        analytic_normals[state, coordinate] = analytic_normal[coordinate]


@ti.kernel
def _both_normals_yld2004_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    source_normals: ti.types.ndarray(dtype=ti.f64, ndim=2),
    analytic_normals: ti.types.ndarray(dtype=ti.f64, ndim=2),
    flags: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_both_normals(_YLD2004_F64, sigma, state, source_normals, analytic_normals, flags)


@ti.kernel
def _both_normals_yld2004_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    source_normals: ti.types.ndarray(dtype=ti.f32, ndim=2),
    analytic_normals: ti.types.ndarray(dtype=ti.f32, ndim=2),
    flags: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_both_normals(_YLD2004_F32, sigma, state, source_normals, analytic_normals, flags)


@ti.kernel
def _both_normals_yld2011_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    source_normals: ti.types.ndarray(dtype=ti.f64, ndim=2),
    analytic_normals: ti.types.ndarray(dtype=ti.f64, ndim=2),
    flags: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_both_normals(_YLD2011_F64, sigma, state, source_normals, analytic_normals, flags)


@ti.kernel
def _both_normals_yld2011_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    source_normals: ti.types.ndarray(dtype=ti.f32, ndim=2),
    analytic_normals: ti.types.ndarray(dtype=ti.f32, ndim=2),
    flags: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_both_normals(_YLD2011_F32, sigma, state, source_normals, analytic_normals, flags)


@ti.func
def _write_grad_hess(
    criterion: ti.template(),
    sigma,
    state,
    scalars: ti.template(),
    gradients: ti.template(),
    hessians: ti.template(),
):
    q, normal, hessian, _q_p, _n_p = criterion.value_grad_hess(sigma, 0.2, criterion_row(criterion))
    scalars[state] = q
    for row in ti.static(range(6)):
        gradients[state, row] = normal[row]
        for column in ti.static(range(6)):
            hessians[state, row, column] = hessian[row, column]


@ti.kernel
def _grad_hess_yld2004_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=1),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=2),
    hessians: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_grad_hess(_YLD2004_F64, sigma, state, scalars, gradients, hessians)


@ti.kernel
def _grad_hess_yld2004_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=1),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=2),
    hessians: ti.types.ndarray(dtype=ti.f32, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_grad_hess(_YLD2004_F32, sigma, state, scalars, gradients, hessians)


@ti.kernel
def _grad_hess_yld2011_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=1),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=2),
    hessians: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_grad_hess(_YLD2011_F64, sigma, state, scalars, gradients, hessians)


@ti.kernel
def _grad_hess_yld2011_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=1),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=2),
    hessians: ti.types.ndarray(dtype=ti.f32, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_grad_hess(_YLD2011_F32, sigma, state, scalars, gradients, hessians)


# ---- through-brick carriers ----


def _isotropic_raw_matrix(K, mu):
    lam = K - 2.0 * mu / 3.0
    C = np.zeros((6, 6), dtype=float)
    C[:3, :3] = lam
    C[range(3), range(3)] += 2.0 * mu
    C[3:, 3:] = np.eye(3) * 2.0 * mu
    return C


class _Elastic:
    def __init__(self, K, mu):
        self.C = _isotropic_raw_matrix(K, mu)

    def raw_voigt_matrix(self):
        return self.C.copy()


class _LinearHardening:
    def __init__(self, sigma0, modulus=0.0):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        R = yield_scale * (self.sigma0 + self.modulus * peeq)
        return R, 1.0, 1.0, yield_scale * self.modulus, 0.0, 0.0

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
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _StressModel:
    def __init__(self, hardening, K, mu):
        self.elastic = _Elastic(K, mu)
        self.plastic = hardening


def _drive_brick(block, sigma_n, deps, peeq_n, dt):
    """Compile a per-block ndarray drive kernel and run one plastic update."""

    dtype = ti.f64

    @ti.kernel
    def drive(
        sigma_n: ti.types.ndarray(dtype=dtype, ndim=1),
        deps: ti.types.ndarray(dtype=dtype, ndim=1),
        stress_out: ti.types.ndarray(dtype=dtype, ndim=1),
        scalar_out: ti.types.ndarray(dtype=dtype, ndim=1),
        peeq_n: dtype,
        dt: dtype,
    ):
        sigma = ti.Vector([sigma_n[i] for i in ti.static(range(6))])
        dstrain = ti.Vector([deps[i] for i in ti.static(range(6))])
        # Non-tangent update: the coupled plastic return exercises the per-column
        # Hessian through the local Newton solve; skipping the final tangent
        # factorization keeps the Yld2004 Newton kernel tractable to compile.
        (
            stress,
            peeq,
            _edot,
            q,
            _j2_vm,
            dlam,
            work,
            iterations,
            _substeps,
            converged,
        ) = block.update(sigma, dstrain, peeq_n, dt, 300.0, 1.0, 0.0)
        for i in ti.static(range(6)):
            stress_out[i] = stress[i]
        scalar_out[0] = peeq
        scalar_out[1] = dlam
        scalar_out[2] = q
        scalar_out[3] = 1.0 if converged else 0.0
        scalar_out[4] = ti.cast(iterations, dtype)
        scalar_out[5] = work

    stress_out = np.zeros(6, dtype=np.float64)
    scalar_out = np.zeros(6, dtype=np.float64)
    drive(
        np.asarray(sigma_n, dtype=np.float64),
        np.asarray(deps, dtype=np.float64),
        stress_out,
        scalar_out,
        float(peeq_n),
        float(dt),
    )
    return stress_out, scalar_out


@ti.kernel
def _yld2004_value_f64(
    stress: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
    out[0] = _YLD2004_F64.value(sigma, 0.0, criterion_row(_YLD2004_F64))


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    # advanced_optimization=False keeps the through-brick Yld2004 Newton kernel
    # (which inlines value_grad_hess several times) tractable to compile on CPU;
    # it changes only LLVM optimization effort, not numerics.
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        advanced_optimization=False,
    )
    yield
    gc.collect()
    ti.reset()


class TestYldDegeneracyThroughBrick:
    """dtype-aware Yld degeneracy switch, hybrid Hessians, and Yld2004 through the block."""

    @pytest.mark.parametrize(
        ("evaluator", "repeated", "maps", "dtype", "jump_rtol"),
        (
            (
                _both_normals_yld2004_f64,
                _YLD2004_REPEATED,
                _YLD2004_MAPS,
                np.float64,
                1.0e-5,
            ),
            (
                _both_normals_yld2004_f32,
                _YLD2004_REPEATED,
                _YLD2004_MAPS,
                np.float32,
                5.0e-3,
            ),
            (
                _both_normals_yld2011_f64,
                _YLD2011_REPEATED,
                _YLD2011_MAPS,
                np.float64,
                1.0e-5,
            ),
            (
                _both_normals_yld2011_f32,
                _YLD2011_REPEATED,
                _YLD2011_MAPS,
                np.float32,
                5.0e-3,
            ),
        ),
    )
    def test_gradient_continuity_across_degeneracy_fallback_switch_f32_f64(
        self, evaluator, repeated, maps, dtype, jump_rtol
    ):
        """The Yld gradient has no jump across the dtype-aware degeneracy fallback switch."""
        tolerance = float(np.sqrt(np.finfo(dtype).eps))
        # Sweep normalized gaps straddling the dtype-aware switch (sqrt(eps)).
        targets = tolerance * np.array([0.25, 0.5, 0.8, 1.0, 1.25, 2.0, 5.0, 20.0])
        states = np.vstack(
            [10.0 * _state_at_normalized_gap(repeated, maps, dtype, t) for t in targets]
        ).astype(dtype)

        source_normals = np.empty((len(states), 6), dtype=dtype)
        analytic_normals = np.empty((len(states), 6), dtype=dtype)
        flags = np.empty(len(states), dtype=dtype)
        evaluator(states, source_normals, analytic_normals, flags)

        # The returned (hybrid) gradient is source below the switch and analytic
        # above it; both are finite everywhere.
        assert np.isfinite(source_normals).all()
        assert np.isfinite(analytic_normals).all()
        # The switch actually fires within the swept band.
        assert flags.min() == 0.0 and flags.max() == 1.0

        # Continuity: where the analytic branch is trusted (source_fallback==0)
        # its gradient agrees with the independent source gradient to within the
        # dtype tolerance, so crossing the switch introduces no jump. This is the
        # property a shared absolute 1e-6 threshold violates in f32.
        magnitude = float(np.max(np.abs(analytic_normals)))
        for state in range(len(states)):
            if flags[state] == 0.0:
                jump = float(np.max(np.abs(analytic_normals[state] - source_normals[state])))
                assert jump <= jump_rtol * magnitude, (targets[state], jump, magnitude)

    @pytest.mark.parametrize(
        ("evaluator", "repeated", "maps", "dtype"),
        (
            (_grad_hess_yld2004_f64, _YLD2004_REPEATED, _YLD2004_MAPS, np.float64),
            (_grad_hess_yld2004_f32, _YLD2004_REPEATED, _YLD2004_MAPS, np.float32),
            (_grad_hess_yld2011_f64, _YLD2011_REPEATED, _YLD2011_MAPS, np.float64),
            (_grad_hess_yld2011_f32, _YLD2011_REPEATED, _YLD2011_MAPS, np.float32),
        ),
    )
    def test_degenerate_states_finite_gradients_hessians_integration(
        self, evaluator, repeated, maps, dtype
    ):
        """Repeated and near-repeated eigenvalue states give finite gradients and Hessians."""
        tolerance = float(np.sqrt(np.finfo(dtype).eps))
        # Exactly repeated + near-degenerate states straddling the switch, at two
        # magnitudes so unit scaling is exercised.
        near_below = 10.0 * _state_at_normalized_gap(repeated, maps, dtype, 0.5 * tolerance)
        near_above = 10.0 * _state_at_normalized_gap(repeated, maps, dtype, 2.0 * tolerance)
        states = np.vstack(
            (
                repeated,
                near_below,
                near_above,
                1.0e-3 * repeated,
                1.0e3 * repeated,
            )
        ).astype(dtype)

        scalars = np.empty(len(states), dtype=dtype)
        gradients = np.empty((len(states), 6), dtype=dtype)
        hessians = np.empty((len(states), 6, 6), dtype=dtype)
        evaluator(states, scalars, gradients, hessians)

        assert np.isfinite(scalars).all(), scalars
        assert np.isfinite(gradients).all(), gradients
        assert np.isfinite(hessians).all(), hessians
        # A degree-1 homogeneous criterion has a strictly positive equivalent
        # stress on these active states.
        assert (scalars > 0.0).all()

    def test_through_brick_yld_plastic_update_mpa_si_scales(self):
        """Yld2004 through the block returns to the yield surface and is unit invariant (MPa vs Pa)."""
        # MPa-scale elastic + linear-hardening carriers and a shear-rich strain
        # increment that puts the Yld2004 trial well above yield.
        deps = np.array([0.6, -0.25, -0.15, 0.18, -0.09, 0.12])
        criterion_mpa = Yld2004Criterion(
            _YLD2004_PARAMS, ti.f64, derivative_backend="analytic_grad_numeric_hess"
        )
        block_mpa = AssociativeAnisotropicPlasticityBlock(
            _StressModel(_LinearHardening(sigma0=80.0, modulus=300.0), K=160000.0, mu=80000.0),
            criterion_mpa,
            ti_type=ti.f64,
        )

        sigma_n = np.zeros(6)
        trial = block_mpa.C.to_numpy() @ deps
        q_trial = np.empty(1, dtype=np.float64)
        _yld2004_value_f64(np.asarray(trial, dtype=np.float64), q_trial)
        assert q_trial[0] > 80.0, q_trial[0]  # genuinely plastic

        stress_mpa, out_mpa = _drive_brick(block_mpa, sigma_n, deps, peeq_n=0.01, dt=1.0)
        assert out_mpa[3] == 1.0  # converged
        assert out_mpa[1] > 0.0  # dlam > 0 (plastic)
        assert np.all(np.isfinite(stress_mpa))
        # Stress returns to the yield surface: q(stress) == R(peeq).
        q_final = np.empty(1, dtype=np.float64)
        _yld2004_value_f64(np.asarray(stress_mpa, dtype=np.float64), q_final)
        flow_mpa = 80.0 + 300.0 * out_mpa[0]
        np.testing.assert_allclose(q_final[0], flow_mpa, rtol=1.0e-8)
        np.testing.assert_allclose(out_mpa[2], flow_mpa, rtol=1.0e-8)

        # SI scale: multiply every stress-dimensioned quantity by 1e6 (Pa); the
        # strain increment is dimensionless and unchanged.
        scale = 1.0e6
        criterion_si = Yld2004Criterion(
            _YLD2004_PARAMS, ti.f64, derivative_backend="analytic_grad_numeric_hess"
        )
        block_si = AssociativeAnisotropicPlasticityBlock(
            _StressModel(
                _LinearHardening(sigma0=80.0 * scale, modulus=300.0 * scale),
                K=160000.0 * scale,
                mu=80000.0 * scale,
            ),
            criterion_si,
            ti_type=ti.f64,
        )
        stress_si, out_si = _drive_brick(block_si, sigma_n, deps, peeq_n=0.01, dt=1.0)
        assert out_si[3] == 1.0
        assert out_si[1] > 0.0

        # Unit invariance: stress scales by 1e6, plastic multiplier (a strain)
        # and iteration count are invariant, and the eqv stress scales by 1e6.
        np.testing.assert_allclose(stress_si, scale * stress_mpa, rtol=1.0e-7)
        np.testing.assert_allclose(out_si[1], out_mpa[1], rtol=1.0e-7)  # dlam
        np.testing.assert_allclose(out_si[0], out_mpa[0], rtol=1.0e-7)  # peeq
        np.testing.assert_allclose(out_si[2], scale * out_mpa[2], rtol=1.0e-7)  # q
        assert out_si[4] == out_mpa[4]  # same iteration count
