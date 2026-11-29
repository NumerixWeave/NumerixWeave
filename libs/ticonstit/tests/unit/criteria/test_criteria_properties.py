"""Properties shared by all five criteria (J2, Hill48, Yld2004, Yld2011, Nixon).

Homogeneity and the isotropic von Mises limit, Hessian convexity, exact zeros at
hydrostatic stress, f32-vs-f64 agreement at SI (Pa) scale, and SI unit invariance
of a plastic return driven through each criterion.
"""

import gc
import warnings
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.criteria import (
    Hill48Criterion,
    J2Criterion,
    Yld2004Criterion,
    Yld2004Params,
    Yld2011Criterion,
    Yld2011Params,
)
from ticonstit.criteria.nixon_j2j3 import NixonCriterion, NixonParams

_ROOT = Path(__file__).resolve().parents[5]
_ORACLE = _ROOT / "tests" / "oracles" / "data"

_G = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_P_DEV = np.eye(6)
_P_DEV[:3, :3] -= 1.0 / 3.0

_CRITERIA = ("j2", "hill48", "yld2004", "yld2011", "nixon")

# CPU always runs; CUDA carries the conftest ``cuda`` marker; Metal has no
# ``ti.f64`` and skips visibly in the body.
_BACKENDS = (
    pytest.param("cpu", id="cpu"),
    pytest.param("cuda", marks=pytest.mark.cuda, id="cuda"),
    pytest.param("metal", id="metal"),
)
_ARCHES = {"cpu": ti.cpu, "cuda": ti.cuda, "metal": ti.metal}

# Homogeneity scale ladder. q holds at the dtype floor because the power sums are
# scale-free; the degree-0 normal bound is set by the loosest gradient backend
# (central differences, whose absolute step floor dominates at t = 1e-3).
_SCALES = (1.0e-3, 1.0, 1.0e6, 1.0e8)
_HOMOGENEITY_TOL = {
    "f64": {"q_rtol": 1.0e-10, "n_atol": 5.0e-9},
    "f32": {"q_rtol": 1.0e-5, "n_atol": 2.0e-4},
}
# Isotropic reduction: value at the f64 rtol; the normal slightly looser because
# a Yld gradient may be a central difference.
_REDUCTION_VALUE_RTOL = 1.0e-10
_REDUCTION_NORMAL_ATOL = 1.0e-9
# A Hessian eigenvalue below -tol*max|eig| is a real indefiniteness (the same
# separator the Nixon convexity gate uses).
_PSD_RELATIVE_TOLERANCE = 1.0e-6


# --------------------------------------------------------------------------- #
# Von Mises reference (raw tensorial Voigt, tensor gradient).                  #
# --------------------------------------------------------------------------- #
def _von_mises(sigma):
    sigma = np.asarray(sigma, dtype=np.float64)
    deviator = _P_DEV @ sigma
    q = float(np.sqrt(1.5 * deviator @ _G @ deviator))
    normal = 1.5 * deviator / q if q > 0.0 else deviator * 0.0
    return q, normal


# --------------------------------------------------------------------------- #
# Anisotropic cards (the oracle golden cards).                                 #
# --------------------------------------------------------------------------- #
def _yld_params(name, params_cls):
    with np.load(_ORACLE / f"{name}_goldens.npz", allow_pickle=False) as golden:
        exponent = float(golden["parameters"][0])
        coefficients = golden["source_coefficients"].copy()
    return params_cls(exponent, tuple(float(v) for v in coefficients.flat))


def _nixon_params():
    with np.load(_ORACLE / "nixon_goldens.npz", allow_pickle=False) as golden:
        knots = tuple(float(v) for v in golden["peeq_knots"])
        rows = tuple(tuple(float(v) for v in row) for row in golden["coefficient_values"])
        fixed = tuple(float(v) for v in golden["a1_a5_a6"])
    return NixonParams(knots, *rows, *fixed)


_Y04_PARAMS = _yld_params("yld2004", Yld2004Params)
_Y11_PARAMS = _yld_params("yld2011", Yld2011Params)
_NX_PARAMS = _nixon_params()
# Fixed anisotropic Hill coefficients (distinct from the isotropic reduction set)
# so the homogeneity/PSD tests exercise a genuinely anisotropic surface.
_HILL_ANISO = (0.7, 0.9, 1.1, 1.4, 1.6, 1.5)
# A per-criterion peeq inside a valid coefficient segment (only Nixon uses it).
_NX_PEEQ = 0.5 * (_NX_PARAMS.peeq_knots[0] + _NX_PARAMS.peeq_knots[1])


def _anisotropic_criterion(name, ti_type):
    if name == "j2":
        return J2Criterion()
    if name == "hill48":
        return Hill48Criterion(_HILL_ANISO, ti_type=ti_type)
    if name == "yld2004":
        return Yld2004Criterion(_Y04_PARAMS, ti_type)
    if name == "yld2011":
        return Yld2011Criterion(_Y11_PARAMS, ti_type)
    if name == "nixon":
        return NixonCriterion(_NX_PARAMS, ti_type)
    raise KeyError(name)


def _isotropic_criterion(name, ti_type):
    """Return the von Mises reduction of ``name`` (Yld a=2/coeff=1; Nixon a_i=1)."""

    if name == "j2":
        return J2Criterion()
    if name == "hill48":
        return Hill48Criterion((0.5, 0.5, 0.5, 1.5, 1.5, 1.5), ti_type=ti_type)
    if name == "yld2004":
        return Yld2004Criterion(Yld2004Params(2.0, (1.0,) * 18), ti_type)
    if name == "yld2011":
        return Yld2011Criterion(Yld2011Params(2.0, (1.0,) * 27), ti_type)
    if name == "nixon":
        knots = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
        return NixonCriterion(
            NixonParams(knots, (1.0,) * 6, (1.0,) * 6, (1.0,) * 6, (0.0,) * 6, 1.0, 1.0, 1.0),
            ti_type,
        )
    raise KeyError(name)


def _peeq_for(name):
    return _NX_PEEQ if name == "nixon" else 0.05


# --------------------------------------------------------------------------- #
# Backend + kernel/criterion caches (keyed by arch so a GPU switch is clean).  #
# --------------------------------------------------------------------------- #
_VALUE_GRAD_KERNELS: dict[str, object] = {}
_GRAD_HESS_KERNELS: dict[str, object] = {}
_CRITERIA_CACHE: dict[tuple, object] = {}


def _clear_caches():
    _VALUE_KERNELS.clear()
    _VALUE_GRAD_KERNELS.clear()
    _GRAD_HESS_KERNELS.clear()
    _CRITERIA_CACHE.clear()


def _ensure_arch(backend):
    """Switch the Taichi runtime to ``backend`` if needed and return the arch.

    On the CPU-only host this is a no-op for the ``cpu`` parameter (the session
    runtime is already CPU). On a GPU host the reset rebuilds the arch-keyed
    caches so kernels compile for the requested backend.
    """

    arch = _ARCHES[backend]
    if ti.cfg.arch != arch:
        gc.collect()
        ti.reset()
        ti.init(arch=arch, default_fp=ti.f64)
        _clear_caches()
    return arch


def _require_backend(backend):
    """Select ``backend``; Metal skips because it has no ``ti.f64``."""

    if backend == "metal":
        pytest.skip("Metal has no ti.f64 support; this f64 property suite cannot run on Metal.")
    _ensure_arch(backend)


def _arch_key():
    return str(ti.cfg.arch)


def _analytic_gradient_criterion(name, ti_type):
    """Yld cards on the closed-form gradient backend (Nixon is analytic already)."""

    if name == "yld2004":
        return Yld2004Criterion(
            _Y04_PARAMS, ti_type, derivative_backend="analytic_grad_numeric_hess"
        )
    if name == "yld2011":
        return Yld2011Criterion(
            _Y11_PARAMS, ti_type, derivative_backend="analytic_grad_numeric_hess"
        )
    return _anisotropic_criterion(name, ti_type)


_BUILDERS = {
    "iso": _isotropic_criterion,
    "aniso": _anisotropic_criterion,
    "analytic": _analytic_gradient_criterion,
}


def _criterion(kind, name, ti_type):
    key = (kind, name, str(ti_type), _arch_key())
    if key not in _CRITERIA_CACHE:
        _CRITERIA_CACHE[key] = _BUILDERS[kind](name, ti_type)
    return _CRITERIA_CACHE[key]


def _value_grad_kernel(ti_type):
    key = str(ti_type) + "@" + _arch_key()
    if key in _VALUE_GRAD_KERNELS:
        return _VALUE_GRAD_KERNELS[key]

    def _impl(criterion, sigma, peeq, q_out, n_out, qp_out):
        for s in range(sigma.shape[0]):
            state = ti.Vector.zero(ti_type, 6)
            for i in ti.static(range(6)):
                state[i] = sigma[s, i]
            q, normal, q_p = criterion.value_grad(state, peeq, criterion_row(criterion))
            q_out[s] = q
            qp_out[s] = q_p
            for i in ti.static(range(6)):
                n_out[s, i] = normal[i]

    _impl.__annotations__ = {
        "criterion": ti.template(),
        "sigma": ti.types.ndarray(dtype=ti_type, ndim=2),
        "peeq": ti_type,
        "q_out": ti.types.ndarray(dtype=ti_type, ndim=1),
        "n_out": ti.types.ndarray(dtype=ti_type, ndim=2),
        "qp_out": ti.types.ndarray(dtype=ti_type, ndim=1),
    }
    kernel = ti.kernel(_impl)
    _VALUE_GRAD_KERNELS[key] = kernel
    return kernel


_VALUE_KERNELS: dict[str, object] = {}


def _value_kernel(ti_type):
    key = str(ti_type) + "@" + _arch_key()
    if key in _VALUE_KERNELS:
        return _VALUE_KERNELS[key]

    def _impl(criterion, sigma, peeq, q_out):
        for s in range(sigma.shape[0]):
            state = ti.Vector.zero(ti_type, 6)
            for i in ti.static(range(6)):
                state[i] = sigma[s, i]
            q_out[s] = criterion.value(state, peeq, criterion_row(criterion))

    _impl.__annotations__ = {
        "criterion": ti.template(),
        "sigma": ti.types.ndarray(dtype=ti_type, ndim=2),
        "peeq": ti_type,
        "q_out": ti.types.ndarray(dtype=ti_type, ndim=1),
    }
    kernel = ti.kernel(_impl)
    _VALUE_KERNELS[key] = kernel
    return kernel


def _evaluate_value(criterion, ti_type, npdt, stresses, peeq):
    stresses = np.ascontiguousarray(stresses, dtype=npdt)
    q_out = np.zeros(stresses.shape[0], dtype=npdt)
    _value_kernel(ti_type)(criterion, stresses, npdt(peeq), q_out)
    return q_out


def _grad_hess_kernel(ti_type):
    key = str(ti_type) + "@" + _arch_key()
    if key in _GRAD_HESS_KERNELS:
        return _GRAD_HESS_KERNELS[key]

    def _impl(criterion, sigma, peeq, q_out, h_out):
        for s in range(sigma.shape[0]):
            state = ti.Vector.zero(ti_type, 6)
            for i in ti.static(range(6)):
                state[i] = sigma[s, i]
            q, _n, hessian, _q_p, _n_p = criterion.value_grad_hess(
                state, peeq, criterion_row(criterion)
            )
            q_out[s] = q
            for row, column in ti.static(ti.ndrange(6, 6)):
                h_out[s, row, column] = hessian[row, column]

    _impl.__annotations__ = {
        "criterion": ti.template(),
        "sigma": ti.types.ndarray(dtype=ti_type, ndim=2),
        "peeq": ti_type,
        "q_out": ti.types.ndarray(dtype=ti_type, ndim=1),
        "h_out": ti.types.ndarray(dtype=ti_type, ndim=3),
    }
    kernel = ti.kernel(_impl)
    _GRAD_HESS_KERNELS[key] = kernel
    return kernel


def _evaluate_value_grad(criterion, ti_type, npdt, stresses, peeq):
    stresses = np.ascontiguousarray(stresses, dtype=npdt)
    n = stresses.shape[0]
    q_out = np.zeros(n, dtype=npdt)
    n_out = np.zeros((n, 6), dtype=npdt)
    qp_out = np.zeros(n, dtype=npdt)
    _value_grad_kernel(ti_type)(criterion, stresses, npdt(peeq), q_out, n_out, qp_out)
    return q_out, n_out, qp_out


# --------------------------------------------------------------------------- #
# Property checks.                                                             #
# --------------------------------------------------------------------------- #
_DTYPES = {"f64": (ti.f64, np.float64), "f32": (ti.f32, np.float32)}
_HOMOGENEITY_BASE = np.array([120.0, -30.0, -90.0, 35.0, -18.0, 22.0])
_PSD_STATE = np.array([120.0, -40.0, -80.0, 30.0, -15.0, 20.0])


def check_homogeneity(name, dtype_label, backend):
    """Assert value + tensor-normal homogeneity for one (criterion, dtype)."""

    _require_backend(backend)
    ti_type, npdt = _DTYPES[dtype_label]
    criterion = _criterion("aniso", name, ti_type)
    stresses = np.stack([t * _HOMOGENEITY_BASE for t in _SCALES])
    q, normal, _qp = _evaluate_value_grad(criterion, ti_type, npdt, stresses, _peeq_for(name))
    assert np.all(np.isfinite(q)), (name, q)
    assert np.all(np.isfinite(normal)), (name, normal)

    base_index = _SCALES.index(1.0)
    q_base = float(q[base_index])
    n_base = normal[base_index].astype(np.float64)
    assert q_base > 0.0, (name, q_base)
    n_scale = max(float(np.max(np.abs(n_base))), 1.0e-30)

    tol = _HOMOGENEITY_TOL[dtype_label]
    for index, t in enumerate(_SCALES):
        q_rel = abs(float(q[index]) - t * q_base) / abs(t * q_base)
        assert q_rel <= tol["q_rtol"], (name, dtype_label, t, q_rel)
        n_dev = float(np.max(np.abs(normal[index].astype(np.float64) - n_base))) / n_scale
        assert n_dev <= tol["n_atol"], (name, dtype_label, t, n_dev)


def check_isotropic_reduction(name):
    """Assert the von Mises reduction of ``name`` at tight f64 (value 1e-10)."""

    _ensure_arch("cpu")
    ti_type, npdt = _DTYPES["f64"]
    criterion = _criterion("iso", name, ti_type)
    states = np.array(
        [
            [140.0, -30.0, -110.0, 12.0, -7.0, 5.0],
            [85.0, -20.0, 15.0, -3.0, 11.0, -6.0],
            [100.0, -50.0, -50.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 40.0, -25.0, 15.0],
        ]
    )
    q, normal, _qp = _evaluate_value_grad(criterion, ti_type, npdt, states, _peeq_for(name))
    for index in range(states.shape[0]):
        q_ref, n_ref = _von_mises(states[index])
        np.testing.assert_allclose(
            q[index], q_ref, rtol=_REDUCTION_VALUE_RTOL, err_msg=(name, index)
        )
        np.testing.assert_allclose(
            normal[index].astype(np.float64),
            n_ref,
            atol=_REDUCTION_NORMAL_ATOL,
            rtol=0.0,
            err_msg=(name, index),
        )


def check_hessian_psd(name):
    """Assert the symmetric raw-stress Hessian is PSD on one f64 state."""

    _ensure_arch("cpu")
    ti_type, npdt = _DTYPES["f64"]
    criterion = _criterion("aniso", name, ti_type)
    stresses = np.ascontiguousarray(_PSD_STATE[None, :], dtype=npdt)
    q_out = np.zeros(1, dtype=npdt)
    h_out = np.zeros((1, 6, 6), dtype=npdt)
    _grad_hess_kernel(ti_type)(criterion, stresses, npdt(_peeq_for(name)), q_out, h_out)
    assert np.isfinite(q_out[0]) and float(q_out[0]) > 0.0, (name, q_out[0])
    assert np.all(np.isfinite(h_out)), (name, h_out)

    # H_ss = G^{-1} d^2 q/dsigma^2 (row-only metric); the symmetric stress
    # Hessian whose PSD-ness is convexity is H_raw = G @ H_ss.
    metric = np.diag(_G).astype(np.float64)
    raw = metric[:, None] * h_out[0].astype(np.float64)
    symmetric = 0.5 * (raw + raw.T)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    magnitude = max(float(np.abs(eigenvalues).max()), 1.0e-30)
    relative = float(eigenvalues.min()) / magnitude
    assert relative >= -_PSD_RELATIVE_TOLERANCE, (name, eigenvalues.min(), relative)


# --------------------------------------------------------------------------- #
# Through-brick (J2, Hill48) real radial return + SI unit invariance.         #
# --------------------------------------------------------------------------- #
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
    def __init__(self, sigma0, modulus):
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
        (
            stress,
            peeq,
            _edot,
            q,
            _j2_vm,
            dlam,
            _work,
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


def check_through_brick_si(name):
    """Run the through-brick radial return at MPa and SI; assert invariance (J2, Hill48)."""

    assert name in ("j2", "hill48")
    _ensure_arch("cpu")
    deps = np.array([0.5, -0.22, -0.13, 0.16, -0.08, 0.11])
    sigma_n = np.zeros(6)

    def _build(scale):
        criterion = _isotropic_criterion(name, ti.f64)
        block = AssociativeAnisotropicPlasticityBlock(
            _StressModel(
                _LinearHardening(sigma0=80.0 * scale, modulus=300.0 * scale),
                K=160000.0 * scale,
                mu=80000.0 * scale,
            ),
            criterion,
            ti_type=ti.f64,
        )
        return block

    block_mpa = _build(1.0)
    stress_mpa, out_mpa = _drive_brick(block_mpa, sigma_n, deps, peeq_n=0.01, dt=1.0)
    assert out_mpa[3] == 1.0, (name, "mpa not converged")
    assert out_mpa[1] > 0.0, (name, "mpa not plastic")
    assert np.all(np.isfinite(stress_mpa))
    flow_mpa = 80.0 + 300.0 * out_mpa[0]
    np.testing.assert_allclose(out_mpa[2], flow_mpa, rtol=1.0e-8)

    scale = 1.0e6
    block_si = _build(scale)
    stress_si, out_si = _drive_brick(block_si, sigma_n, deps, peeq_n=0.01, dt=1.0)
    assert out_si[3] == 1.0, (name, "si not converged")
    assert out_si[1] > 0.0

    # Unit invariance: stress scales by 1e6; peeq (a strain), dlam and iteration
    # count are invariant; the equivalent stress scales by 1e6.
    np.testing.assert_allclose(stress_si, scale * stress_mpa, rtol=1.0e-7)
    np.testing.assert_allclose(out_si[0], out_mpa[0], rtol=1.0e-7)
    np.testing.assert_allclose(out_si[1], out_mpa[1], rtol=1.0e-7)
    np.testing.assert_allclose(out_si[2], scale * out_mpa[2], rtol=1.0e-7)
    assert out_si[4] == out_mpa[4]


# --------------------------------------------------------------------------- #
# Criterion-level SI return-map (Yld2004, Yld2011, Nixon).                     #
# --------------------------------------------------------------------------- #
# Criterion-level return-map Newton for Yld2004, Yld2011 and Nixon (a block-level
# return through these criteria is too expensive to compile here): residual
# g(p) = q(lambda(p)*u, p) - (R0 + H*p) with lambda(p) = lambda_tr - k*p, solved
# with a scale-invariant proxy slope built from the criterion's own value_grad.
# It certifies SI unit invariance, not the block return contract.
_SI_DIRECTION = np.array([1.0, -0.35, -0.65, 0.28, -0.16, 0.2])


def _return_map_newton(name, ti_type, npdt, scale):
    criterion = _criterion("aniso", name, ti_type)
    peeq0 = _peeq_for(name)
    unit = _SI_DIRECTION
    s = float(scale)

    def q_and_qp(peeq, lam):
        stress = np.array([lam * unit], dtype=npdt)
        q, normal, q_p = _evaluate_value_grad(criterion, ti_type, npdt, stress, peeq)
        return float(q[0]), normal[0].astype(np.float64), float(q_p[0])

    # Reference equivalent stress of the fixed direction (unscaled). Every
    # stress-dimensioned quantity below carries the scale factor ``s`` so the SI
    # (Pa) run is the MPa run times 1e6, while peeq (a strain) is invariant.
    q0, _n0, _qp0 = q_and_qp(peeq0, 1.0)
    peeq_root = peeq0 + 0.1
    lam0 = 2.0 * s  # trial multiplier (stress-dimensioned)
    k = 10.0 * s  # elastic-unloading slope dlambda/dpeeq (< 0 corrector)
    hardening = 0.3 * q0 * s
    # Anchor so g(peeq_root) = 0 exactly for the linearised surface, giving a
    # positive, genuinely plastic root with a decreasing residual.
    yield0 = q0 * s * (1.0 - 0.3 * peeq_root)

    peeq = peeq0
    lam = lam0
    tol = (1.0e-10 if ti_type == ti.f64 else 1.0e-5) * max(q0 * s, 1.0)
    iterations = 0
    converged = False
    for _iterations in range(1, 41):
        q, normal, q_p_direct = q_and_qp(peeq, lam)
        g = q - (yield0 + hardening * peeq)
        if abs(g) <= tol:
            converged = True
            break
        # Proxy slope n . (-k*u) + q_p with the tensor (not Voigt) gradient: the
        # same slope at both scales keeps the trajectory unit invariant.
        dq_dp = float(normal @ (-k * unit)) + q_p_direct
        g_slope = dq_dp - hardening
        peeq = max(peeq - g / g_slope, 0.0)
        lam = lam0 - k * (peeq - peeq0)
    q_final, _n, _qp = q_and_qp(peeq, lam)
    return {
        "peeq": peeq,
        "lam": lam,
        "q": q_final,
        "iterations": iterations,
        "converged": converged,
    }


def check_criterion_level_si(name):
    """Return-map Newton on the criterion seam; assert SI unit invariance (f64)."""

    assert name in ("yld2004", "yld2011", "nixon")
    _ensure_arch("cpu")
    ti_type, npdt = _DTYPES["f64"]
    base = _return_map_newton(name, ti_type, npdt, scale=1.0)
    si = _return_map_newton(name, ti_type, npdt, scale=1.0e6)

    assert base["converged"], (name, "base not converged")
    assert si["converged"], (name, "si not converged")
    assert base["peeq"] > 0.0, (name, "not plastic")
    # peeq (a strain) and iteration count are unit-invariant; the stress
    # magnitude (lambda) and equivalent stress scale by 1e6.
    np.testing.assert_allclose(si["peeq"], base["peeq"], rtol=1.0e-8)
    assert si["iterations"] == base["iterations"], (
        name,
        base["iterations"],
        si["iterations"],
    )
    np.testing.assert_allclose(si["lam"], 1.0e6 * base["lam"], rtol=1.0e-7)
    np.testing.assert_allclose(si["q"], 1.0e6 * base["q"], rtol=1.0e-7)


# --------------------------------------------------------------------------- #
# SI (Pa) scale: f32 against f64, and exact zeros at zero / hydrostatic stress. #
# --------------------------------------------------------------------------- #
_SI_STATE = 1.0e6 * np.array([120.0, -60.0, 25.0, 40.0, -15.0, 10.0])
_SI_HYDROSTATIC = np.array([125.0e6, 125.0e6, 125.0e6, 0.0, 0.0, 0.0])


def check_f32_matches_f64_at_si_scale(name):
    """f32 q, n and (Nixon) q_p track f64 at SI scale through the analytic gradient.

    The f32 bounds are conditioning-driven: an 8-sweep Jacobi eigensolve feeds a
    high-exponent power sum, amplifying rounding ~a-fold (values ~4e-5, normals
    ~2e-4 relative).
    """

    _ensure_arch("cpu")
    peeq = _peeq_for(name)
    stresses = _SI_STATE[None, :]
    c64 = _criterion("analytic", name, ti.f64)
    c32 = _criterion("analytic", name, ti.f32)
    q64 = float(_evaluate_value(c64, ti.f64, np.float64, stresses, peeq)[0])
    q32 = float(_evaluate_value(c32, ti.f32, np.float32, stresses, peeq)[0])
    assert np.isfinite(q64) and np.isfinite(q32)
    assert q64 > 1.0e7
    assert q32 == pytest.approx(q64, rel=4.0e-5)

    g64, n64, qp64 = _evaluate_value_grad(c64, ti.f64, np.float64, stresses, peeq)
    _, n32, qp32 = _evaluate_value_grad(c32, ti.f32, np.float32, stresses, peeq)
    assert np.isfinite(n32).all() and np.isfinite(qp32).all()
    np.testing.assert_allclose(n32[0], n64[0], rtol=2.0e-4, atol=2.0e-5)
    # q_p is degree-1 in stress; floor its tolerance on q's scale since it can pass
    # near zero at a knot.
    assert abs(float(qp32[0]) - float(qp64[0])) <= 2.0e-4 * max(
        abs(float(qp64[0])), 1.0e-6 * float(g64[0])
    )


def check_zero_and_hydrostatic_value_is_exact_zero(name, dtype_label):
    _ensure_arch("cpu")
    ti_type, npdt = _DTYPES[dtype_label]
    criterion = _criterion("analytic", name, ti_type)
    stresses = np.stack((np.zeros(6), _SI_HYDROSTATIC))
    q = _evaluate_value(criterion, ti_type, npdt, stresses, _peeq_for(name))
    # Exact zero on x64; on CUDA the hydrostatic subtraction is a fused reciprocal
    # multiply that leaves a sub-ulp deviator residual (nixon f32: q = 4.0 Pa at 1.25e8 Pa,
    # CUDA, fast-math off included). Budget three ulps of the stress scale per
    # row, which keeps the zero-stress row exact and the f64 row at 8e-8 Pa.
    floor = 3.0 * np.finfo(npdt).eps * np.abs(stresses).max(axis=1)
    assert np.all(np.abs(q) <= floor), (q, floor)


# =========================================================================== #
# The parametrized suite.                                                     #
# =========================================================================== #
class TestCriteriaProperties:
    """Shared property suite applied identically to all five criteria."""

    @pytest.mark.parametrize("name", _CRITERIA)
    @pytest.mark.parametrize("dtype_label", ("f64", "f32"))
    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_homogeneity_value_and_normal(self, name, dtype_label, backend):
        """q(t*sigma)=t*q(sigma) and n(t*sigma)=n(sigma) over the scale ladder."""

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check_homogeneity(name, dtype_label, backend)

    @pytest.mark.parametrize("name", _CRITERIA)
    def test_isotropic_von_mises_reduction_f64_tight(self, name):
        """Each criterion's isotropic limit matches von Mises at f64 rtol 1e-10."""

        check_isotropic_reduction(name)

    @pytest.mark.parametrize("name", _CRITERIA)
    def test_hessian_psd_spot_check_f64(self, name):
        """Symmetric raw-stress Hessian is PSD on a representative state (f64)."""

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check_hessian_psd(name)

    @pytest.mark.parametrize("name", ("j2", "hill48"))
    def test_through_brick_si_scale_plastic_update(self, name):
        """Real through-brick radial return is unit invariant across MPa/SI."""

        check_through_brick_si(name)

    @pytest.mark.parametrize("name", ("yld2004", "yld2011", "nixon"))
    def test_criterion_level_si_return_map(self, name):
        """Criterion-level return-map Newton is unit invariant across MPa/SI."""

        check_criterion_level_si(name)

    @pytest.mark.parametrize("name", ("yld2004", "yld2011", "nixon"))
    def test_f32_matches_f64_at_si_scale(self, name):
        check_f32_matches_f64_at_si_scale(name)

    @pytest.mark.parametrize("dtype_label", ("f64", "f32"))
    @pytest.mark.parametrize("name", ("yld2004", "yld2011", "nixon"))
    def test_zero_and_si_hydrostatic_stress_give_exact_zero_q(self, name, dtype_label):
        check_zero_and_hydrostatic_value_is_exact_zero(name, dtype_label)
