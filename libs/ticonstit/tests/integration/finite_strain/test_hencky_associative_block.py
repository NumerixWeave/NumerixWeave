"""HenckyAssociativePlasticityBlock: return map, local Jacobian, tangent, PK1/PK2 entries, input guards, diagnostics and certificate."""

import gc
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.taichi_runtime import init_cpu_f64_cfg_off

from ticonstit.bricks.hencky_anisotropic import (
    _MAX_LINE_SEARCH_STEPS,
    _MAX_NEWTON_ITERATIONS,
    _MIN_DET_F,
    CERT_ELASTIC_MISMATCH,
    CERT_FLOW_HISTORY,
    CERT_HISTORY,
    CERT_METRIC_NAMES,
    CERT_NONFINITE,
    CERT_OK,
    CERT_STRESS_RESIDUAL,
    CERT_STRUCTURE,
    CERT_YIELD_RESIDUAL,
    HenckyAssociativePlasticityBlock,
)
from ticonstit.criteria import Hill48Criterion, J2Criterion
from ticonstit.criteria.base import CRITERION_DEVICE_CONTRACT
from ticonstit.LogStrainHill import LogStrainHill


def _load_reference(name):
    """Load a ``libs/ticonstit/tests/_helpers`` oracle module by path.

    The private module name gives this file its own copy of the oracle, so a
    module-level patch here cannot leak into another test module.
    """

    path = Path(__file__).resolve().parents[2] / (
        {
            "_aniso_sym_ref": "_helpers/aniso_sym_ref.py",
            "_goose_fs_ref": "_helpers/goose_fs_ref.py",
        }.get(name, f"{name}.py")
    )
    spec = importlib.util.spec_from_file_location(f"_hencky_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_aniso_ref = _load_reference("_aniso_sym_ref")
_goose_ref = _load_reference("_goose_fs_ref")
HillReferenceHencky = _aniso_ref.HillReferenceHencky
R_from_axis_angle = _aniso_ref.R_from_axis_angle
hill_P_tensor = _aniso_ref.hill_P_tensor
rotate4 = _aniso_ref.rotate4
_dln2_d2 = _goose_ref._dln2_d2
exp2 = _goose_ref.exp2
ln2 = _goose_ref.ln2

# GooseFFT demo material.  Cbar = 0.5 * (K*II + 2*mu*(I4s - II/3)).
_K = 0.833
_MU = 0.386
_H = 0.008
_TAUY0 = 0.006

_J2_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
_ANISO_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
_R1 = R_from_axis_angle([0.3, 1.0, -0.6], 0.9)
_R2 = R_from_axis_angle([-0.4, 0.2, 1.0], -1.3)

# Repo tolerance regimes.  ``_TOL`` is the coupled 7x7 Newton + 6x6 elimination
# round-off floor; ``_A_TRAJ_TOL``
# is the macOS/arm64 coalescing-stretch eigenvector floor for the R4 tangent on
# accumulated-history steps.
_TOL = 1.0e-9
_EXACT_TOL = 1.0e-10


def _assert_within_ulps(observed, expected, ulps=3):
    """Two separately compiled kernels agree to ``ulps`` ulps of their largest entry.

    ``np.array_equal`` held on arm64 and on CUDA, but on Linux x64 the LLVM backend
    contracts two kernels differently once each entry runs inside one offloaded task
    (the #934 wrap): the L499 pattern. The budget is the class-D one.
    """
    observed = np.asarray(observed, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    scale = max(float(np.max(np.abs(observed))), float(np.max(np.abs(expected))), 1.0e-300)
    np.testing.assert_allclose(
        observed, expected, rtol=0.0, atol=ulps * np.finfo(np.float64).eps * scale
    )


def _be_route_ulps(F):
    """Budget, in ulps of ``max|be|``, between ``be`` from two compiled kernels (``be_t = I``).

    ``be = spd_exp(spd_log(F F^T) - 2 dgamma n)`` runs through two closed-form spectral
    stages. Per kernel, ``spd_exp`` rounds its recombination ``sum_k exp(l_k) v_k v_k^T``
    (three triple products summed) to ``4u`` of ``max|be|`` and its eigenvectors are
    orthonormal to about ``4u``: ``8u`` per kernel, so two kernels differ by up to ``8 eps``.
    ``spd_log`` of the trial and the return-map corrector carry the same ``8 eps`` each, on
    the scale ``max|ln be_tr|``, and ``exp`` passes that to ``be`` scaled by at most
    ``max|be|``. Total ``8 (1 + 2 max|ln be_tr|)`` ulps: about 8 elastic, 11.7 at
    ``_F_PLASTIC``, and still twelve orders below a ``be``
    taken from the wrong update (``dgamma ~ 1e-2``).
    """

    ln_eigenvalues = np.log(np.linalg.eigvalsh(F @ F.T))
    return 8.0 * (1.0 + 2.0 * float(np.max(np.abs(ln_eigenvalues))))


def _ep_route_ulps(F, coeffs):
    """Budget, in ulps of ``ep``, between ``ep`` from two compiled kernels (``be_t = I``, ``ep_t = 0``).

    ``ep = ep_t + dgamma`` adds exactly zero here, so the two kernels differ only in
    ``dgamma``, the root of the coupled return ``R_tau = tau - tau_tr + 2 dgamma C_bar n = 0``,
    ``R_f = q - sigma_y = 0``. A root is not a fixed count of rounded operations: it moves
    with every offset of its inputs and of the evaluated residual, by the sensitivity of
    the root. Two offsets separate the kernels:

    * the trial log ``ln be_tr``, which the ``spd_log`` stage gives to ``8 eps`` of
      ``max|ln be_tr|`` per entry between two kernels (the premise of ``_be_route_ulps``);
    * the residual at the accepted Newton iterate. Newton converges quadratically, so the
      last step lands on the round-off floor of ``R_tau``, whose sum of three terms (one a
      six-term ``C n`` product) rounds to about ``4 eps`` of ``max|tau_tr|`` per kernel,
      ``8 eps`` between two. An offset of ``R_tau`` moves the root exactly as the opposite
      offset of ``tau_tr`` does. The stopping test alone (scaled residual ``<= 2e-14``)
      would allow more; the bound relies on the quadratic final step.

    Each offset is weighted by the L1 norm of ``d dgamma / d(ln be_tr)`` or
    ``d dgamma / d tau_tr`` over the six independent entries, taken by central differences
    of the numpy oracle's return map. At ``_F_PLASTIC`` with the anisotropic Hill
    coefficients the two terms are about 19 and 35 ulps; an ``ep`` from a wrong update
    (``dgamma`` off by even 0.1 %) sits twelve orders above. Elastic steps return
    ``ep_t`` unchanged in both kernels, and the default three-ulp budget applies.
    """

    oracle = HillReferenceHencky(_K, _MU, _H, _TAUY0, coeffs)
    lnbe = oracle._ln2(F @ F.T)
    tau_trial = oracle._double(oracle.Cbar, lnbe)

    def dgamma(ln_strain):
        return oracle._return_map_hencky(ln_strain, 0.0, tol=1.0e-15, max_iter=80)[2]

    ep = dgamma(lnbe)
    if ep == 0.0:
        return 3.0
    # Inverse of C_bar on symmetric tensors: d(ln be) = C_bar^-1 : d tau.
    cbar_inverse = 2.0 * (_II / (9.0 * _K) + (_I4S - _II / 3.0) / (2.0 * _MU))
    step = 1.0e-6

    def slope(direction):
        return (dgamma(lnbe + step * direction) - dgamma(lnbe - step * direction)) / (2.0 * step)

    ln_l1 = 0.0
    tau_l1 = 0.0
    for i, j in _SYM:
        unit = np.zeros((3, 3))
        unit[i, j] = unit[j, i] = 1.0
        ln_l1 += abs(slope(unit))
        tau_l1 += abs(slope(_dd(cbar_inverse, unit)))
    offset = 8.0 * float(np.max(np.abs(lnbe))) * ln_l1
    offset += 8.0 * float(np.max(np.abs(tau_trial))) * tau_l1
    return offset / ep


def _stress_route_rtol(tau):
    """Relative budget for a stress and its tangent from two compiled kernels (``be_t = I``).

    ``be_tr`` has entries near one, so its logarithm carries an absolute error of about
    ``8 eps`` (the premise of ``_be_route_ulps``), and ``C_bar`` turns that into a stress error
    of ``8 eps max|C_bar|`` however small the stress is. The flow direction, which enters the
    tangent, follows from the deviator of ``tau``, so the error is taken relative to that: it is
    about a hundredth of the modulus or less here. A wrong measure or update is off by more
    than 1e-3.
    """
    deviator = tau - np.trace(tau) / 3.0 * _I
    ratio = np.max(np.abs(_cbar(_K, _MU))) / np.max(np.abs(deviator))
    return 8.0 * np.finfo(np.float64).eps * float(ratio)


_A_TRAJ_TOL = 1.0e-8
_FD_STEP = 2.0e-6
_FD_TOL = 3.0e-5

_I = np.eye(3)
_I4RT = np.einsum("ik,jl->ijkl", _I, _I)
_I4S = 0.5 * (np.einsum("il,jk->ijkl", _I, _I) + _I4RT)
_II = np.einsum("ij,kl->ijkl", _I, _I)
_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_W = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

# Below yield for BOTH the J2 and the anisotropic Hill metric (asserted).
_F_ELASTIC = _I + 2.0e-3 * np.array([[1.0, 0.4, -0.1], [0.2, -0.6, 0.3], [-0.05, 0.15, -0.3]])
# Above yield, with genuine shear and det F away from unity by >5% so the
# Cauchy-vs-Kirchhoff and PK2-vs-Kirchhoff wrong-measure margins are meaningful.
_F_PLASTIC = np.array([[1.12, 0.06, -0.02], [-0.03, 0.97, 0.04], [0.015, -0.01, 1.05]])
_F_TRAJ_DIR = np.array([[0.8, 0.35, -0.1], [0.05, -0.4, 0.2], [-0.15, 0.1, 0.3]])


# --------------------------------------------------------------------------
# numpy helpers (raw tensorial Voigt order xx, yy, zz, xy, xz, yz).
# --------------------------------------------------------------------------
def _c4e(K, mu):
    return K * _II + 2.0 * mu * (_I4S - _II / 3.0)


def _cbar(K, mu):
    return 0.5 * _c4e(K, mu)


def _dd(C4, T):
    return np.einsum("ijkl,kl->ij", C4, T)


def _t2v(T):
    return np.array([T[i, j] for (i, j) in _SYM], dtype=float)


def _v2t(v):
    T = np.zeros((3, 3), dtype=float)
    for a, (i, j) in enumerate(_SYM):
        T[i, j] = v[a]
        T[j, i] = v[a]
    return T


def _t4_to_m6(C4, *, double_offdiag_cols):
    M = np.zeros((6, 6), dtype=float)
    for a, (i, j) in enumerate(_SYM):
        for b, (k, l) in enumerate(_SYM):
            M[a, b] = C4[i, j, k, l] * (2.0 if (double_offdiag_cols and k != l) else 1.0)
    return M


def _hill_metric(coeffs, R=None):
    metric = hill_P_tensor(*coeffs)
    return metric if R is None else rotate4(metric, np.asarray(R, dtype=float))


def _seq(tau, metric):
    return float(np.sqrt(max(np.einsum("ij,ijkl,kl->", tau, metric, tau), 0.0)))


def _normal(tau, metric):
    value = _seq(tau, metric)
    return _dd(metric, tau) / max(value, 1.0e-300)


def _rel_inf(observed, expected):
    scale = np.max(np.abs(expected))
    return float(np.max(np.abs(observed - expected)) / max(scale, 1.0e-300))


def _push_forward(C4ep, be_s, tau, F):
    """GooseFFT ``dP/dF`` push-forward (elasto-plasticity.py:161-169), numpy."""

    dlnbe = _dln2_d2(be_s)
    dbe = 2.0 * np.einsum("ijkl,lm->ijkm", _I4S, be_s)
    K4 = np.einsum("ijkl,lkmn->ijmn", C4ep, np.einsum("ijkl,lkmn->ijmn", dlnbe, dbe))
    K4 = np.einsum("ijkl,lm->ijkm", -_I4RT, tau) + K4
    Finv = np.linalg.inv(F)
    K4 = np.einsum("ij,jkmn->ikmn", Finv, K4)
    K4 = np.einsum("ijkl,lm->ijkm", K4, Finv.T)
    return np.einsum("jikl->ijkl", K4)


def _trial_state(F, F_t, be_t, K=_K, mu=_MU):
    """``(be^tr, ln be^tr, tau^tr)`` from an independent ``np.linalg.eig`` log."""

    Fdelta = F @ np.linalg.inv(F_t)
    be_s = Fdelta @ be_t @ Fdelta.T
    lnbe_s = ln2(be_s)
    return be_s, lnbe_s, _dd(_cbar(K, mu), lnbe_s)


# --------------------------------------------------------------------------
# Device harness.
# --------------------------------------------------------------------------
_F_in = None
_Ft_in = None
_bet_in = None
_ept_in = None
_drv_in = None
_tau_in = None
_taut_in = None
_dg_in = None
_P_out = None
_A_out = None
_be_out = None
_sc_out = None
_res_out = None
_jac_out = None
_rec_out = None
_cnt_out = None
_a4_stress = None
_a4_be = None
_a4_tan = None
_a4_ep = None


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    """Initialize Taichi (CPU f64, CFG optimizer off) and allocate the read-back fields."""

    init_cpu_f64_cfg_off()
    global _F_in, _Ft_in, _bet_in, _ept_in, _drv_in, _tau_in, _taut_in, _dg_in
    global _P_out, _A_out, _be_out, _sc_out, _res_out, _jac_out, _rec_out, _cnt_out
    global _a4_stress, _a4_be, _a4_tan, _a4_ep
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _Ft_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _bet_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _ept_in = ti.field(ti.f64, shape=())
    _drv_in = ti.field(ti.f64, shape=3)  # dt, temperature, yield_scale
    _tau_in = ti.field(ti.f64, shape=6)
    _taut_in = ti.field(ti.f64, shape=6)
    _dg_in = ti.field(ti.f64, shape=())
    _P_out = ti.field(ti.f64, shape=(3, 3))
    _A_out = ti.field(ti.f64, shape=81)
    _be_out = ti.field(ti.f64, shape=(3, 3))
    _sc_out = ti.field(ti.f64, shape=16)
    _res_out = ti.field(ti.f64, shape=8)
    _jac_out = ti.field(ti.f64, shape=(8, 8))
    _rec_out = ti.field(ti.f64, shape=(4, 6))
    _cnt_out = ti.field(ti.i32, shape=8)
    # Read-back for the LITERAL four-argument compatibility shape.
    # Row order: 0 = eval_pk1, 1 = eval_pk2, 2 = eval, 3 = eval_pk1_stress.
    _a4_stress = ti.field(ti.f64, shape=(4, 3, 3))
    _a4_be = ti.field(ti.f64, shape=(4, 3, 3))
    _a4_tan = ti.field(ti.f64, shape=(3, 81))
    _a4_ep = ti.field(ti.f64, shape=4)
    yield
    gc.collect()
    ti.reset()


class _Context:
    def __init__(self, ti_type=ti.f64):
        self.ti_type = ti_type


@ti.data_oriented
class _LinearHardening:
    def __init__(self, sigma0, modulus):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        value = yield_scale * (self.sigma0 + self.modulus * peeq)
        slope = yield_scale * self.modulus
        zero = peeq - peeq
        one = zero + 1.0
        return value, one, one, slope, zero, zero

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
        return edot - edot

    @ti.func
    def get_dQ(self, temperature):
        return temperature - temperature


@ti.data_oriented
class _RateThermalHardening:
    def __init__(self, sigma0, modulus, rate_sensitivity, thermal_softening):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)
        self.rate_sensitivity = float(rate_sensitivity)
        self.thermal_softening = float(thermal_softening)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        value = yield_scale * (self.sigma0 + self.modulus * peeq)
        slope = yield_scale * self.modulus
        rate = 1.0 + self.rate_sensitivity * edot
        drate = edot - edot + self.rate_sensitivity
        thermal = 1.0 - self.thermal_softening * temperature
        dthermal = temperature - temperature - self.thermal_softening
        return value, rate, thermal, slope, drate, dthermal

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        thermal = 1.0 - self.thermal_softening * temperature
        return (
            yield_scale * (self.sigma0 + self.modulus * peeq) * thermal,
            yield_scale * self.modulus * thermal,
        )

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus

    @ti.func
    def get_dH(self, edot):
        return edot - edot + self.rate_sensitivity

    @ti.func
    def get_dQ(self, temperature):
        return temperature - temperature - self.thermal_softening


@ti.data_oriented
class _RecordingCriterion:
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name

    def validate_params(self, params):
        return self.inner.validate_params(params)

    def make_param_type(self, ti_type):
        return self.inner.make_param_type(ti_type)

    @property
    def param_row(self):
        return getattr(self.inner, "param_row", None)

    @ti.func
    def value(self, sigma, peeq, params):
        if _cnt_out[0] == 0:
            for i in ti.static(range(6)):
                _rec_out[0, i] = sigma[i]
        _cnt_out[0] += 1
        return self.inner.value(sigma, peeq, params)

    @ti.func
    def value_grad(self, sigma, peeq, params):
        for i in ti.static(range(6)):
            _rec_out[3, i] = sigma[i]
        _cnt_out[1] += 1
        return self.inner.value_grad(sigma, peeq, params)

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        if _cnt_out[2] == 0:
            for i in ti.static(range(6)):
                _rec_out[1, i] = sigma[i]
        for i in ti.static(range(6)):
            _rec_out[2, i] = sigma[i]
        _cnt_out[2] += 1
        return self.inner.value_grad_hess(sigma, peeq, params)


@ti.data_oriented
class _PiecewiseHill(Hill48Criterion):
    KNOT = 0.02

    piecewise_peeq = True
    peeq_segment_count = 2

    @ti.func
    def value_frozen_segment(self, sigma, peeq, active_peeq, params):
        return self.value(sigma, peeq, params)

    @ti.func
    def value_grad_frozen_segment(self, sigma, peeq, active_peeq, params):
        return self.value_grad(sigma, peeq, params)

    @ti.func
    def value_grad_hess_frozen_segment(self, sigma, peeq, active_peeq, params):
        return self.value_grad_hess(sigma, peeq, params)

    @ti.func
    def peeq_segment_ceiling(self, peeq):
        """``(ceiling, has_ceiling)``: one knot, strictly-greater rule."""

        ceiling = ti.cast(self.KNOT, self.float_ti)
        has_ceiling = 1
        if peeq >= ceiling:
            ceiling = ti.cast(self.KNOT * 2.0, self.float_ti)
            has_ceiling = 0
        return ceiling, has_ceiling

    def next_peeq_knot(self, peeq):
        """Host mirror of :meth:`peeq_segment_ceiling`."""

        if float(peeq) < self.KNOT:
            return self.KNOT, True
        return self.KNOT * 2.0, False


@ti.data_oriented
class _CountingHardening:
    def __init__(self, inner):
        self.inner = inner

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        _cnt_out[3] += 1
        return self.inner.eval_components(peeq, edot, temperature, yield_scale)

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        _cnt_out[4] += 1
        return self.inner.static_yield(peeq, temperature, yield_scale)

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return self.inner.get_dR(peeq, yield_scale)

    @ti.func
    def get_dH(self, edot):
        return self.inner.get_dH(edot)

    @ti.func
    def get_dQ(self, temperature):
        return self.inner.get_dQ(temperature)


def _make_block(
    criterion,
    hardening=None,
    *,
    K=_K,
    mu=_MU,
    tauy0=_TAUY0,
    modulus=_H,
    stress_measure="pk1",
    ti_type=ti.f64,
):
    if hardening is None:
        hardening = _LinearHardening(tauy0, modulus)
    return HenckyAssociativePlasticityBlock(
        model_config={
            "model": "HenckyAssociativePlasticity",
            "K": K,
            "mu": mu,
            "stress_measure": stress_measure,
            "max_iter": 60,
            # Tight enough that the converged residual sits at the f64 round-off
            # floor rather than at the default 1e-10 dimensionless target, which
            # is what the residual-substitution test measures.
            "rel_tol": 1.0e-14,
            "abs_tol": 1.0e-14,
        },
        criterion=criterion,
        hardening=hardening,
        context=_Context(ti_type),
    )


_BLOCK_CACHE = {}


def _shared_block(key):
    """Return a cached block for a reusable material/criterion combination.

    Taichi caches a kernel per closed-over ``@ti.data_oriented`` object, so every
    fresh block instance costs a full kernel compile.  Tests that only need "the
    J2 block" or "the anisotropic Hill block" share one instance; tests that need
    an instrumented double or a different hardening law build their own.
    """

    block = _BLOCK_CACHE.get(key)
    if block is None:
        criterion = J2Criterion() if key == "j2" else Hill48Criterion(_ANISO_COEFFS)
        block = _make_block(criterion)
        _BLOCK_CACHE[key] = block
    return block


_PK1_KERNELS = {}
_PK2_KERNELS = {}
_STRESS_KERNELS = {}
_COMPAT_KERNELS = {}
_RES_KERNELS = {}
_JAC_KERNELS = {}


def _set_inputs(F, F_t, be_t, ep_t, dt=1.0, temperature=0.0, yield_scale=1.0):
    _F_in[None] = F
    _Ft_in[None] = F_t
    _bet_in[None] = be_t
    _ept_in[None] = float(ep_t)
    _drv_in[0] = float(dt)
    _drv_in[1] = float(temperature)
    _drv_in[2] = float(yield_scale)


def _pk1_kernel(block):
    kernel = _PK1_KERNELS.get(id(block))
    if kernel is None:

        @ti.kernel
        def kernel():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                state = block.state_type(
                    F=_F_in[None],
                    F_t=_Ft_in[None],
                    be_t=_bet_in[None],
                    ep_t=_ept_in[None],
                    dt=_drv_in[0],
                    temperature=_drv_in[1],
                    yield_scale=_drv_in[2],
                )
                (
                    P,
                    dPdF,
                    be,
                    ep,
                    tau,
                    dgamma,
                    iterations,
                    converged,
                    plastic,
                ) = block.eval_pk1_state_diagnostics(state, 0.0)
                for i, j in ti.ndrange(3, 3):
                    _P_out[i, j] = P[i, j]
                    _be_out[i, j] = be[i, j]
                for n in range(81):
                    _A_out[n] = dPdF[n]
                _sc_out[0] = ep
                _sc_out[1] = dgamma
                _sc_out[2] = iterations
                _sc_out[3] = 1.0 if converged else 0.0
                _sc_out[4] = 1.0 if plastic else 0.0
                for i in ti.static(range(6)):
                    _sc_out[5 + i] = tau[_SYM[i][0], _SYM[i][1]]

        _PK1_KERNELS[id(block)] = kernel
    return kernel


def _pk2_kernel(block):
    kernel = _PK2_KERNELS.get(id(block))
    if kernel is None:

        @ti.kernel
        def kernel():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                state = block.state_type(
                    F=_F_in[None],
                    F_t=_Ft_in[None],
                    be_t=_bet_in[None],
                    ep_t=_ept_in[None],
                    dt=_drv_in[0],
                    temperature=_drv_in[1],
                    yield_scale=_drv_in[2],
                )
                S, dSdF, be, ep = block.eval_pk2_state(state, 0.0)
                for i, j in ti.ndrange(3, 3):
                    _P_out[i, j] = S[i, j]
                    _be_out[i, j] = be[i, j]
                for n in range(81):
                    _A_out[n] = dSdF[n]
                _sc_out[0] = ep

        _PK2_KERNELS[id(block)] = kernel
    return kernel


def _stress_kernel(block):
    kernel = _STRESS_KERNELS.get(id(block))
    if kernel is None:

        @ti.kernel
        def kernel():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                state = block.state_type(
                    F=_F_in[None],
                    F_t=_Ft_in[None],
                    be_t=_bet_in[None],
                    ep_t=_ept_in[None],
                    dt=_drv_in[0],
                    temperature=_drv_in[1],
                    yield_scale=_drv_in[2],
                )
                P, be, ep = block.eval_pk1_stress_state(state, 0.0)
                for i, j in ti.ndrange(3, 3):
                    _P_out[i, j] = P[i, j]
                    _be_out[i, j] = be[i, j]
                _sc_out[0] = ep

        _STRESS_KERNELS[id(block)] = kernel
    return kernel


def _compat_kernel(block, measure):
    key = (id(block), measure)
    kernel = _COMPAT_KERNELS.get(key)
    if kernel is None:
        if measure == "pk1":

            @ti.kernel
            def kernel():
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    stress, tangent, be, ep = block.eval_pk1(
                        _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None], 0.0
                    )
                    for i, j in ti.ndrange(3, 3):
                        _P_out[i, j] = stress[i, j]
                        _be_out[i, j] = be[i, j]
                    for n in range(81):
                        _A_out[n] = tangent[n]
                    _sc_out[0] = ep

        else:

            @ti.kernel
            def kernel():
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    stress, tangent, be, ep = block.eval_pk2(
                        _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None], 0.0
                    )
                    for i, j in ti.ndrange(3, 3):
                        _P_out[i, j] = stress[i, j]
                        _be_out[i, j] = be[i, j]
                    for n in range(81):
                        _A_out[n] = tangent[n]
                    _sc_out[0] = ep

        _COMPAT_KERNELS[key] = kernel
    return kernel


_FOUR_ARG_KERNELS = {}
_FOUR_ARG_ENTRIES = ("eval_pk1", "eval_pk2", "eval", "eval_pk1_stress")


def _four_arg_kernel(block, entry):
    """Drive ONE compatibility entry in the LITERAL four-argument shape.

    ``params`` is OMITTED at the call site, so a future change that made it
    required would fail here at trace time -- which the five-argument call sites
    used everywhere else in this file cannot detect.

    ONE kernel per entry, deliberately.  A first version called all four entries
    from a single kernel; inlining four complete constitutive evaluations into one
    kernel body did not finish compiling in 17 min, i.e. it hit exactly the
    ``WholeKernelCSE`` blow-up the finite-strain modules already carry warnings
    about.  Four separate kernels cost four ordinary compiles and cache
    independently.
    """

    key = (id(block), entry)
    kernel = _FOUR_ARG_KERNELS.get(key)
    if kernel is None:
        slot = _FOUR_ARG_ENTRIES.index(entry)

        if entry == "eval_pk1_stress":

            @ti.kernel
            def kernel():
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    # Exactly four positional arguments -- no ``params``.
                    stress, be, ep = block.eval_pk1_stress(
                        _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None]
                    )
                    for i, j in ti.ndrange(3, 3):
                        _a4_stress[slot, i, j] = stress[i, j]
                        _a4_be[slot, i, j] = be[i, j]
                    _a4_ep[slot] = ep

        elif entry == "eval_pk2":

            @ti.kernel
            def kernel():
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    stress, tangent, be, ep = block.eval_pk2(
                        _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None]
                    )
                    for i, j in ti.ndrange(3, 3):
                        _a4_stress[slot, i, j] = stress[i, j]
                        _a4_be[slot, i, j] = be[i, j]
                    for n in range(81):
                        _a4_tan[slot, n] = tangent[n]
                    _a4_ep[slot] = ep

        elif entry == "eval":

            @ti.kernel
            def kernel():
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    stress, tangent, be, ep = block.eval(
                        _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None]
                    )
                    for i, j in ti.ndrange(3, 3):
                        _a4_stress[slot, i, j] = stress[i, j]
                        _a4_be[slot, i, j] = be[i, j]
                    for n in range(81):
                        _a4_tan[slot, n] = tangent[n]
                    _a4_ep[slot] = ep

        else:

            @ti.kernel
            def kernel():
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    stress, tangent, be, ep = block.eval_pk1(
                        _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None]
                    )
                    for i, j in ti.ndrange(3, 3):
                        _a4_stress[slot, i, j] = stress[i, j]
                        _a4_be[slot, i, j] = be[i, j]
                    for n in range(81):
                        _a4_tan[slot, n] = tangent[n]
                    _a4_ep[slot] = ep

        _FOUR_ARG_KERNELS[key] = kernel
    return kernel


def _residual_kernel(block):
    kernel = _RES_KERNELS.get(id(block))
    if kernel is None:

        @ti.kernel
        def kernel():
            tau = ti.Vector([_tau_in[i] for i in ti.static(range(6))])
            tau_trial = ti.Vector([_taut_in[i] for i in ti.static(range(6))])
            R_tau, R_f = block.local_residual(
                tau,
                tau_trial,
                _dg_in[None],
                _ept_in[None],
                _drv_in[0],
                _drv_in[1],
                _drv_in[2],
                0.0,
            )
            for i in ti.static(range(6)):
                _res_out[i] = R_tau[i]
            _res_out[6] = R_f

        _RES_KERNELS[id(block)] = kernel
    return kernel


def _jacobian_kernel(block):
    kernel = _JAC_KERNELS.get(id(block))
    if kernel is None:

        @ti.kernel
        def kernel():
            tau = ti.Vector([_tau_in[i] for i in ti.static(range(6))])
            tau_trial = ti.Vector([_taut_in[i] for i in ti.static(range(6))])
            R_tau, R_f, A, b, c, d = block.local_jacobian(
                tau,
                tau_trial,
                _dg_in[None],
                _ept_in[None],
                _drv_in[0],
                _drv_in[1],
                _drv_in[2],
                0.0,
            )
            for i, j in ti.ndrange(6, 6):
                _jac_out[i, j] = A[i, j]
            for i in ti.static(range(6)):
                _jac_out[i, 6] = b[i]
                _jac_out[6, i] = c[i]
                _res_out[i] = R_tau[i]
            _jac_out[6, 6] = d
            _res_out[6] = R_f

        _JAC_KERNELS[id(block)] = kernel
    return kernel


def _run(block, F, F_t, be_t, ep_t, **drivers):
    """Run ``eval_pk1_state_diagnostics`` and return a result dict."""

    _set_inputs(F, F_t, be_t, ep_t, **drivers)
    _pk1_kernel(block)()
    scalars = _sc_out.to_numpy()
    return {
        "P": _P_out.to_numpy(),
        "A": _A_out.to_numpy().reshape(3, 3, 3, 3),
        "be": _be_out.to_numpy(),
        "ep": float(scalars[0]),
        "dgamma": float(scalars[1]),
        "iterations": round(scalars[2]),
        "converged": bool(scalars[3] == 1.0),
        "plastic": bool(scalars[4] == 1.0),
        "tau": _v2t(scalars[5:11]),
    }


def _run_pk2(block, F, F_t, be_t, ep_t, **drivers):
    _set_inputs(F, F_t, be_t, ep_t, **drivers)
    _pk2_kernel(block)()
    return {
        "S": _P_out.to_numpy(),
        "A": _A_out.to_numpy().reshape(3, 3, 3, 3),
        "be": _be_out.to_numpy(),
        "ep": float(_sc_out.to_numpy()[0]),
    }


def _run_stress(block, F, F_t, be_t, ep_t, **drivers):
    _set_inputs(F, F_t, be_t, ep_t, **drivers)
    _stress_kernel(block)()
    return {
        "P": _P_out.to_numpy(),
        "be": _be_out.to_numpy(),
        "ep": float(_sc_out.to_numpy()[0]),
    }


def _run_compat(block, measure, F, F_t, be_t, ep_t):
    _set_inputs(F, F_t, be_t, ep_t)
    _compat_kernel(block, measure)()
    return {
        "stress": _P_out.to_numpy(),
        "A": _A_out.to_numpy().reshape(3, 3, 3, 3),
        "be": _be_out.to_numpy(),
        "ep": float(_sc_out.to_numpy()[0]),
    }


def _run_four_arg(block, F, F_t, be_t, ep_t):
    """Run the four compatibility entries with EXACTLY four arguments."""

    _set_inputs(F, F_t, be_t, ep_t)
    for entry in _FOUR_ARG_ENTRIES:
        _four_arg_kernel(block, entry)()
    stress = _a4_stress.to_numpy()
    be = _a4_be.to_numpy()
    tangent = _a4_tan.to_numpy().reshape(3, 3, 3, 3, 3)
    ep = _a4_ep.to_numpy()
    result = {
        name: {"stress": stress[index], "be": be[index], "ep": float(ep[index])}
        for index, name in enumerate(_FOUR_ARG_ENTRIES)
    }
    for index, name in enumerate(_FOUR_ARG_ENTRIES[:3]):
        result[name]["A"] = tangent[index]
    return result


def _run_residual(block, tau, tau_trial, dgamma, ep_t, **drivers):
    _set_inputs(_I, _I, _I, ep_t, **drivers)
    for i in range(6):
        _tau_in[i] = float(tau[i])
        _taut_in[i] = float(tau_trial[i])
    _dg_in[None] = float(dgamma)
    _residual_kernel(block)()
    values = _res_out.to_numpy()
    return values[:6].copy(), float(values[6])


def _run_jacobian(block, tau, tau_trial, dgamma, ep_t, **drivers):
    _set_inputs(_I, _I, _I, ep_t, **drivers)
    for i in range(6):
        _tau_in[i] = float(tau[i])
        _taut_in[i] = float(tau_trial[i])
    _dg_in[None] = float(dgamma)
    _jacobian_kernel(block)()
    block7 = _jac_out.to_numpy()[:7, :7]
    return (
        block7[:6, :6].copy(),
        block7[:6, 6].copy(),
        block7[6, :6].copy(),
        block7[6, 6],
    )


class TestHenckyAssociativeBlock:
    def test_elastic_branch_returns_trial_kirchhoff_stress_exactly(self):
        for key, coeffs in (("j2", _J2_COEFFS), ("hill", _ANISO_COEFFS)):
            block = _shared_block(key)
            result = _run(block, _F_ELASTIC, _I, _I, 0.125)
            be_s, _lnbe_s, tau_trial = _trial_state(_F_ELASTIC, _I, _I)
            metric = _hill_metric(coeffs)
            # The step really is below yield for THIS metric (guards the fixture).
            assert _seq(tau_trial, metric) < _TAUY0 + _H * 0.125

            assert result["plastic"] is False
            assert result["dgamma"] == 0.0
            assert result["ep"] == 0.125
            assert result["converged"] is True
            assert _rel_inf(result["tau"], tau_trial) < _EXACT_TOL
            assert _rel_inf(result["be"], be_s) < _EXACT_TOL

            elastic_tangent = _push_forward(_cbar(_K, _MU), be_s, tau_trial, _F_ELASTIC)
            assert np.max(np.abs(elastic_tangent)) > 0.1  # non-trivial reference
            assert _rel_inf(result["A"], elastic_tangent) < _EXACT_TOL

    def test_converged_plastic_return_zeroes_both_residuals(self):
        for key, coeffs, orientation in (
            ("j2", _J2_COEFFS, None),
            ("hill", _ANISO_COEFFS, None),
            ("hill", _ANISO_COEFFS, _R1),
        ):
            block = _shared_block(key)
            F = _F_PLASTIC if orientation is None else _R1.T @ _F_PLASTIC @ _R1
            result = _run(block, F, _I, _I, 0.0)
            assert result["plastic"] is True
            assert result["converged"] is True
            assert 0 < result["iterations"] <= 60
            assert result["dgamma"] > 0.0

            _be_s, _lnbe_s, tau_trial = _trial_state(F, _I, _I)
            metric = _hill_metric(coeffs)
            tau = result["tau"]
            normal = _normal(tau, metric)
            R_tau = tau - tau_trial + 2.0 * result["dgamma"] * _dd(_cbar(_K, _MU), normal)
            flow = _TAUY0 + _H * result["ep"]
            R_f = _seq(tau, metric) - flow

            tau_scale = max(float(np.max(np.abs(tau_trial))), 1.0)
            assert np.max(np.abs(R_tau)) <= 1.0e-12 * tau_scale
            assert abs(R_f) <= 1.0e-12 * max(flow, 1.0)

            # Discriminating margin: a 1% wrong dgamma leaves a residual >1e6x
            # the accepted floor, so the bound above is not vacuous.
            wrong = tau - tau_trial + 2.0 * (0.99 * result["dgamma"]) * _dd(_cbar(_K, _MU), normal)
            assert np.max(np.abs(wrong)) > 1.0e-6 * tau_scale

    def test_local_jacobian_blocks_match_numerical_derivatives_of_residuals(self):
        for key in ("j2", "hill"):
            block = _shared_block(key)
            converged = _run(block, _F_PLASTIC, _I, _I, 0.0)
            assert converged["plastic"] and converged["converged"]
            _be_s, _lnbe_s, tau_trial_t = _trial_state(_F_PLASTIC, _I, _I)
            tau_v = _t2v(converged["tau"])
            trial_v = _t2v(tau_trial_t)
            dgamma = converged["dgamma"]

            A, b, c, d = _run_jacobian(block, tau_v, trial_v, dgamma, 0.0)

            # dR/dtau (columns 0..5) and dR/ddgamma by central differences of the
            # block's OWN residual entry point.
            A_fd = np.zeros((6, 6))
            c_fd = np.zeros(6)
            for column in range(6):
                shift = np.zeros(6)
                shift[column] = _FD_STEP
                Rp, fp = _run_residual(block, tau_v + shift, trial_v, dgamma, 0.0)
                Rm, fm = _run_residual(block, tau_v - shift, trial_v, dgamma, 0.0)
                A_fd[:, column] = (Rp - Rm) / (2.0 * _FD_STEP)
                c_fd[column] = (fp - fm) / (2.0 * _FD_STEP)
            Rp, fp = _run_residual(block, tau_v, trial_v, dgamma + _FD_STEP, 0.0)
            Rm, fm = _run_residual(block, tau_v, trial_v, dgamma - _FD_STEP, 0.0)
            b_fd = (Rp - Rm) / (2.0 * _FD_STEP)
            d_fd = (fp - fm) / (2.0 * _FD_STEP)

            errors = {
                "A": _rel_inf(A, A_fd),
                "b": _rel_inf(b, b_fd),
                "c": _rel_inf(c, c_fd),
                "d": abs(d - d_fd) / max(abs(d_fd), 1.0e-300),
            }
            for name, error in errors.items():
                assert error < _FD_TOL, (key, name, error)

            # Discriminating margins, each >1e3x the observed error.
            zero_margin = _rel_inf(np.zeros((6, 6)), A_fd)
            identity_margin = _rel_inf(np.eye(6), A_fd)  # A without 2*dgamma*Cbar*H
            undoubled = c.copy()
            undoubled[3:] *= 0.5  # c^T without the raw tensorial Voigt doubling
            voigt_margin = _rel_inf(undoubled, c_fd)
            assert zero_margin > 1.0e3 * errors["A"]
            assert identity_margin > 1.0e3 * errors["A"]
            assert voigt_margin > 1.0e3 * errors["c"]
            # ...and absolutely large, so "1e3x a tiny error" cannot pass by luck.
            assert min(zero_margin, identity_margin, voigt_margin) > 0.1

    def test_rate_and_temperature_dependent_yield_enters_R_f_and_d_block(self):
        rate_block = _make_block(
            J2Criterion(),
            _RateThermalHardening(_TAUY0, _H, rate_sensitivity=4.0, thermal_softening=0.02),
        )
        rate_free_block = _make_block(
            J2Criterion(),
            _RateThermalHardening(_TAUY0, _H, rate_sensitivity=0.0, thermal_softening=0.02),
        )
        plain_block = _shared_block("j2")

        base = _run(rate_block, _F_PLASTIC, _I, _I, 0.0, dt=1.0, temperature=0.0)
        halved = _run(rate_block, _F_PLASTIC, _I, _I, 0.0, dt=0.5, temperature=0.0)
        hotter = _run(rate_block, _F_PLASTIC, _I, _I, 0.0, dt=1.0, temperature=5.0)
        assert base["converged"] and halved["converged"] and hotter["converged"]

        # Rate hardening: halving dt raises dgamma/dt, raises sigma_y, LOWERS dgamma.
        assert base["dgamma"] - halved["dgamma"] > 1.0e-9
        # Thermal softening: raising T lowers sigma_y, RAISES dgamma.
        assert hotter["dgamma"] - base["dgamma"] > 1.0e-9

        # Rate-free control: with dsigma_y/drate == 0 the dt no longer matters and
        # the response equals the rate-free linear-hardening block at T = 0.
        rate_free = _run(rate_free_block, _F_PLASTIC, _I, _I, 0.0, dt=1.0, temperature=0.0)
        rate_free_half = _run(rate_free_block, _F_PLASTIC, _I, _I, 0.0, dt=0.5, temperature=0.0)
        plain = _run(plain_block, _F_PLASTIC, _I, _I, 0.0)
        assert abs(rate_free["dgamma"] - rate_free_half["dgamma"]) <= 1.0e-16
        assert _rel_inf(rate_free["tau"], plain["tau"]) < _EXACT_TOL
        assert abs(rate_free["ep"] - plain["ep"]) <= _EXACT_TOL * max(plain["ep"], 1.0)

        # The d block FD-matches dR_f/ddgamma INCLUDING the 1/dt chain factor.
        _be_s, _lnbe_s, tau_trial_t = _trial_state(_F_PLASTIC, _I, _I)
        trial_v = _t2v(tau_trial_t)
        d_by_dt = {}
        for dt, reference in ((1.0, base), (0.5, halved)):
            tau_v = _t2v(reference["tau"])
            dgamma = reference["dgamma"]
            _A, _b, _c, d = _run_jacobian(
                rate_block, tau_v, trial_v, dgamma, 0.0, dt=dt, temperature=0.0
            )
            _Rp, fp = _run_residual(
                rate_block,
                tau_v,
                trial_v,
                dgamma + _FD_STEP,
                0.0,
                dt=dt,
                temperature=0.0,
            )
            _Rm, fm = _run_residual(
                rate_block,
                tau_v,
                trial_v,
                dgamma - _FD_STEP,
                0.0,
                dt=dt,
                temperature=0.0,
            )
            d_fd = (fp - fm) / (2.0 * _FD_STEP)
            error = abs(d - d_fd) / max(abs(d_fd), 1.0e-300)
            assert error < _FD_TOL
            d_by_dt[dt] = d
        # The rate term contributes -R*m*thermal/dt, so |d| must GROW as dt
        # shrinks: a d block that dropped the 1/dt chain factor would be
        # dt-independent (this is the canonical-convention trap recorded for the
        # small-strain J2 return map).
        assert abs(d_by_dt[0.5]) > 1.5 * abs(d_by_dt[1.0])

    def test_state_evolution_is_objective_and_stateless(self):
        block = _shared_block("hill")
        F = _F_PLASTIC.copy()
        F_t = _I.copy()
        be_t = _I.copy()
        inputs = (F.copy(), F_t.copy(), be_t.copy())

        first = _run(block, F, F_t, be_t, 0.0)
        second = _run(block, F, F_t, be_t, 0.0)

        # Inputs are never mutated.
        for observed, original in zip((F, F_t, be_t), inputs):
            assert np.array_equal(observed, original)

        # Repeat calls are bit-identical (stateless).
        for key in ("P", "A", "be", "tau"):
            assert np.array_equal(first[key], second[key]), key
        assert first["ep"] == second["ep"]
        assert first["dgamma"] == second["dgamma"]

        assert first["dgamma"] >= 0.0
        assert first["ep"] == pytest.approx(0.0 + first["dgamma"], rel=0.0, abs=0.0)

        be = first["be"]
        assert np.max(np.abs(be - be.T)) <= 1.0e-12
        assert np.min(np.linalg.eigvalsh(0.5 * (be + be.T))) > 0.0

        be_s, lnbe_s, _tau_trial = _trial_state(F, F_t, be_t)
        normal = _normal(first["tau"], _hill_metric(_ANISO_COEFFS))
        expected_be = exp2(lnbe_s - 2.0 * first["dgamma"] * normal)
        assert _rel_inf(be, expected_be) < _EXACT_TOL
        # The update really moved be away from the trial state.
        assert _rel_inf(be, be_s) > 1.0e-3

    def test_criterion_receives_kirchhoff_stress_and_no_orientation(self):
        inner = Hill48Criterion(_ANISO_COEFFS)
        recorder = _RecordingCriterion(inner)
        block = _make_block(recorder)

        _cnt_out.fill(0)
        _rec_out.fill(0.0)
        result = _run(block, _F_PLASTIC, _I, _I, 0.0)
        assert result["plastic"] and result["converged"]
        recorded = _rec_out.to_numpy()

        _be_s, _lnbe_s, tau_trial = _trial_state(_F_PLASTIC, _I, _I)
        tau = result["tau"]
        # Call sequence:
        #   * ``value`` trial gate sees tau^tr
        #   * first ``value_grad_hess`` is the Newton start (closed-form radial-
        #     return seed ``tau^tr - dlam0 * C : n(tau^tr)``), NOT tau^tr itself
        #   * final Hessian assembly and the state-evolution ``value_grad`` both
        #     see the converged tau
        # recorded[1] is therefore not tau^tr: the initializer is a pure
        # ``value_grad`` (no Hessian) and Newton starts at the radial-return
        # predictor.
        assert _rel_inf(_v2t(recorded[0]), tau_trial) < _EXACT_TOL
        metric = _hill_metric(_ANISO_COEFFS)
        seq_tr = _seq(tau_trial, metric)
        normal_tr = _normal(tau_trial, metric)
        # C = 2 Cbar is the residual operator the seed uses.
        C6 = _t4_to_m6(_c4e(_K, _MU), double_offdiag_cols=True)
        n_v = _t2v(normal_tr)
        Cn = C6 @ n_v
        G_diag = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
        effective = float((G_diag * n_v).dot(Cn))
        dlam_seed = max(0.0, (seq_tr - _TAUY0) / (effective + _H))
        seed_tau = tau_trial - dlam_seed * _v2t(Cn)
        assert _rel_inf(_v2t(recorded[1]), seed_tau) < _EXACT_TOL
        assert _rel_inf(_v2t(recorded[1]), tau_trial) > 1.0e-3  # genuinely not trial
        assert _rel_inf(_v2t(recorded[2]), tau) < _EXACT_TOL
        assert _rel_inf(_v2t(recorded[3]), tau) < _EXACT_TOL

        # Wrong-measure margins at this F (det F away from unity by >5%): every
        # recorded stress (gate, seed, converged) is Kirchhoff, not Cauchy/PK2.
        detF = float(np.linalg.det(_F_PLASTIC))
        assert abs(detF - 1.0) > 0.05
        Finv = np.linalg.inv(_F_PLASTIC)
        for label, stress in (
            ("trial_gate", _v2t(recorded[0])),
            ("newton_seed", _v2t(recorded[1])),
            ("converged_hess", _v2t(recorded[2])),
            ("state_normal", _v2t(recorded[3])),
        ):
            cauchy_margin = float(np.max(np.abs(stress - stress / detF)))
            pk2_margin = float(np.max(np.abs(stress - Finv @ stress @ Finv.T)))
            assert cauchy_margin > 1.0e-3, label
            assert pk2_margin > 1.0e-3, label

        # No orientation state on the criterion.
        for forbidden in ("orientation", "orientation_matrix", "rotation_matrix", "R"):
            assert not hasattr(inner, forbidden), forbidden

        # ONE criterion instance, TWO material orientations: orientation lives
        # outside the criterion, so the same object reproduces the global-frame
        # oracle at both R via the A2 pull-back.
        shared_block = _shared_block("hill")
        for orientation in (_R1, _R2):
            material = _run(
                shared_block,
                orientation.T @ _F_PLASTIC @ orientation,
                _I,
                _I,
                0.0,
            )
            oracle = HillReferenceHencky(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=orientation)
            oracle_P, _oracle_A, oracle_be, oracle_ep = oracle.constitutive(_F_PLASTIC, _I, _I, 0.0)
            assert _rel_inf(orientation @ material["P"] @ orientation.T, oracle_P) < _TOL
            assert _rel_inf(orientation @ material["be"] @ orientation.T, oracle_be) < _TOL
            assert abs(material["ep"] - oracle_ep) < _TOL * max(oracle_ep, 1.0)

    def test_state_and_compatibility_entries_agree(self):
        block = _shared_block("hill")
        worst = 0.0  # of the history (be, ep), whose scale is one
        for F in (_F_ELASTIC, _F_PLASTIC):
            state = _run(block, F, _I, _I, 0.0)
            worst_stress = 0.0  # of the stress and the tangent
            compat = _run_compat(block, "pk1", F, _I, _I, 0.0)
            for observed, expected in ((compat["stress"], state["P"]), (compat["A"], state["A"])):
                worst_stress = max(worst_stress, _rel_inf(observed, expected))
            worst = max(worst, _rel_inf(compat["be"], state["be"]))
            worst = max(worst, abs(compat["ep"] - state["ep"]) / max(state["ep"], 1.0))

            state2 = _run_pk2(block, F, _I, _I, 0.0)
            compat2 = _run_compat(block, "pk2", F, _I, _I, 0.0)
            for observed, expected in (
                (compat2["stress"], state2["S"]),
                (compat2["A"], state2["A"]),
            ):
                worst_stress = max(worst_stress, _rel_inf(observed, expected))
            worst = max(worst, _rel_inf(compat2["be"], state2["be"]))
            worst = max(worst, abs(compat2["ep"] - state2["ep"]) / max(state2["ep"], 1.0))
            # The state entries agree with each other on the history: PK1 and PK2
            # destructure ONE converged update, but they are two compiled kernels
            # that x64 LLVM contracts differently (L499), so ``be`` gets the
            # spectral-route budget and ``ep`` the return-map root budget.
            _assert_within_ulps(state["be"], state2["be"], ulps=_be_route_ulps(F))
            _assert_within_ulps(state["ep"], state2["ep"], ulps=_ep_route_ulps(F, _ANISO_COEFFS))

            # The four-argument entries trace with ``params`` omitted.
            four = _run_four_arg(block, F, _I, _I, 0.0)
            stress_state = _run_stress(block, F, _I, _I, 0.0)
            for name, reference in (
                ("eval_pk1", compat),
                ("eval", compat),
            ):
                for key in ("stress", "A"):
                    worst_stress = max(worst_stress, _rel_inf(four[name][key], reference[key]))
                worst = max(worst, _rel_inf(four[name]["be"], reference["be"]))
                worst = max(
                    worst,
                    abs(four[name]["ep"] - reference["ep"]) / max(reference["ep"], 1.0),
                )
            for key in ("stress", "A"):
                worst_stress = max(worst_stress, _rel_inf(four["eval_pk2"][key], compat2[key]))
            worst = max(worst, _rel_inf(four["eval_pk2"]["be"], compat2["be"]))
            worst = max(
                worst,
                abs(four["eval_pk2"]["ep"] - compat2["ep"]) / max(compat2["ep"], 1.0),
            )
            worst_stress = max(
                worst_stress, _rel_inf(four["eval_pk1_stress"]["stress"], stress_state["P"])
            )
            worst = max(worst, _rel_inf(four["eval_pk1_stress"]["be"], stress_state["be"]))
            # ``eval`` is the pk1 arm for this block's stress_measure, and the
            # tangent-free entry commits the SAME history as the tangent one.
            # (Compared by tolerance rather than exactly: these are four
            # separately compiled kernels, so Taichi may fuse the identical
            # arithmetic differently -- the same caveat as the 5-arg comparison.)
            assert block.is_pk1 is True
            for key in ("stress", "A"):
                worst_stress = max(worst_stress, _rel_inf(four["eval"][key], four["eval_pk1"][key]))
            worst = max(worst, _rel_inf(four["eval_pk1_stress"]["be"], four["eval_pk1"]["be"]))
            # Not 1e-14: round-off of the stress is on the scale of the modulus.
            assert worst_stress < _stress_route_rtol(state["tau"]), (worst_stress, state["tau"])
        assert worst < 1.0e-14

    def test_pk1_and_pk2_outputs_are_conversion_consistent(self):
        block = _shared_block("hill")
        for F in (_F_ELASTIC, _F_PLASTIC):
            pk1 = _run(block, F, _I, _I, 0.0)
            pk2 = _run_pk2(block, F, _I, _I, 0.0)
            Finv = np.linalg.inv(F)

            assert _rel_inf(F @ pk2["S"], pk1["P"]) < _EXACT_TOL
            assert _rel_inf(Finv @ pk1["P"], pk2["S"]) < _EXACT_TOL
            S = pk2["S"]
            assert np.max(np.abs(S - S.T)) <= 1.0e-12 * max(float(np.max(np.abs(S))), 1.0e-300)
            # Two compiled kernels, not bitwise (x64, L499): ``be`` gets the
            # spectral-route budget, ``ep`` the return-map root budget.
            _assert_within_ulps(pk1["be"], pk2["be"], ulps=_be_route_ulps(F))
            _assert_within_ulps(pk1["ep"], pk2["ep"], ulps=_ep_route_ulps(F, _ANISO_COEFFS))

            # dS_ij/dF_kl = F^-1_im dP_mj/dF_kl - F^-1_ik S_lj, computed here
            # independently of the production helper.
            expected = np.einsum("im,mjkl->ijkl", Finv, pk1["A"]) - np.einsum(
                "ik,lj->ijkl", Finv, S
            )
            assert np.max(np.abs(expected)) > 0.1
            assert _rel_inf(pk2["A"], expected) < _TOL

    def test_tangent_is_derived_from_converged_state_without_rerunning_update(self):
        deltas = {}
        for label, criterion in (
            ("j2", J2Criterion()),
            ("hill48", Hill48Criterion(_ANISO_COEFFS)),
        ):
            block = _make_block(
                _RecordingCriterion(criterion),
                _CountingHardening(_LinearHardening(_TAUY0, _H)),
            )
            _cnt_out.fill(0)
            stress_only = _run_stress(block, _F_PLASTIC, _I, _I, 0.0)
            without_tangent = _cnt_out.to_numpy().copy()

            _cnt_out.fill(0)
            with_tangent = _run(block, _F_PLASTIC, _I, _I, 0.0)
            with_tangent_counts = _cnt_out.to_numpy().copy()

            assert with_tangent["converged"] and with_tangent["plastic"]
            # Exactly ONE Newton solve, and the tangent adds NO device evaluation.
            assert np.array_equal(without_tangent[:5], with_tangent_counts[:5]), (
                label,
                without_tangent,
                with_tangent_counts,
            )
            # Stress and state are IDEMPOTENT across the two entry points (two
            # separately compiled kernels, so rtol-tight rather than bit-equal).
            assert _rel_inf(stress_only["P"], with_tangent["P"]) < 1.0e-14
            assert _rel_inf(stress_only["be"], with_tangent["be"]) < 1.0e-14
            assert abs(stress_only["ep"] - with_tangent["ep"]) < 1.0e-14 * max(
                with_tangent["ep"], 1.0
            )

            hess_calls = int(with_tangent_counts[2])
            iterations = with_tangent["iterations"]
            # Hessian evaluations equal the
            # accepted-attempt iteration count on a first-attempt convergence:
            # the closed-form initializer is a pure ``value_grad`` (no Hessian),
            # and the final re-check is folded into the single attempt loop.  A
            # tangent that re-drove the return map would roughly DOUBLE this,
            # which is the detector: FD cannot see it because a re-running
            # tangent is numerically correct.
            assert hess_calls == iterations, (label, hess_calls, iterations)
            assert hess_calls >= 1
            assert hess_calls < 2 * max(iterations, 1)
            deltas[label] = int(with_tangent_counts[2]) - int(without_tangent[2])

        # The tangent-assembly delta is independent of the iteration count: the
        # two criteria converge in different numbers of Newton steps.
        assert deltas["j2"] == deltas["hill48"] == 0
        j2_block = _shared_block("j2")
        hill_block = _shared_block("hill")
        assert (
            _run(j2_block, _F_PLASTIC, _I, _I, 0.0)["iterations"]
            != _run(hill_block, _F_PLASTIC, _I, _I, 0.0)["iterations"]
        )

    def test_rotated_hill_trajectory_matches_independent_oracle(self):
        oracle = HillReferenceHencky(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=_R1)
        block = _shared_block("hill")
        history = (_I.copy(), 0.0)
        oracle_history = (_I.copy(), 0.0)
        F_prev = _I.copy()
        for step in range(1, 4):
            F = _I + 0.06 * step * _F_TRAJ_DIR
            tangent_tol = _EXACT_TOL if step == 1 else _A_TRAJ_TOL
            be_t, ep_t = history
            got = _run(block, _R1.T @ F @ _R1, _R1.T @ F_prev @ _R1, be_t, ep_t)
            assert got["converged"]
            be_o, ep_o = oracle_history
            want_P, want_A, want_be, want_ep = oracle.constitutive(F, F_prev, be_o, ep_o)
            got_P = _R1 @ got["P"] @ _R1.T
            got_be = _R1 @ got["be"] @ _R1.T
            got_A = np.einsum("im,jn,ko,lp,mnop->ijkl", _R1, _R1, _R1, _R1, got["A"])
            for key, observed, expected, tol in (
                ("P", got_P, want_P, _TOL),
                ("be", got_be, want_be, _TOL),
                ("A", got_A, want_A, tangent_tol),
            ):
                error = _rel_inf(observed, expected)
                assert error < tol, (key, step, error)
            assert abs(got["ep"] - want_ep) < _TOL * max(want_ep, 1.0)
            history = (got["be"], got["ep"])
            oracle_history = (want_be, want_ep)
            F_prev = F

    def test_degenerate_deformation_gradient_is_rejected_finitely(self):
        block = _shared_block("hill")
        nan_matrix = np.array([[np.nan, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        inf_matrix = np.array([[np.inf, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        # (F, F_t, be_t, ep_t).  The history slots matter independently of F: a
        # NaN reaches `be_t`/`ep_t` from the caller's history field, and unlike a
        # NaN in F it does NOT poison `det F`, so the determinant band is no
        # backstop there -- only the entry-wise finiteness test catches it.
        cases = {
            "F_singular_det0": (
                np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
                _I,
                _I,
                0.0,
            ),
            "F_near_singular_1e-14": (np.diag([1.0e-14, 1.0, 1.0]), _I, _I, 0.0),
            "F_nan_entry": (nan_matrix, _I, _I, 0.0),
            "F_inf_entry": (inf_matrix, _I, _I, 0.0),
            "F_inverted_detm1": (np.diag([-1.0, 1.0, 1.0]), _I, _I, 0.0),
            "F_below_det_band": (np.diag([_MIN_DET_F * 0.5, 1.0, 1.0]), _I, _I, 0.0),
            "Ft_singular_det0": (_F_PLASTIC, np.zeros((3, 3)), _I, 0.0),
            "Ft_nan_entry": (_F_PLASTIC, nan_matrix, _I, 0.0),
            "be_t_nan_entry": (_F_PLASTIC, _I, nan_matrix, 0.0),
            "be_t_inf_entry": (_F_PLASTIC, _I, inf_matrix, 0.0),
            "ep_t_nan": (_F_PLASTIC, _I, _I, np.nan),
            "ep_t_inf": (_F_PLASTIC, _I, _I, np.inf),
        }
        for label, (F, F_t, be_t, ep_t) in cases.items():
            result = _run(block, F, F_t, be_t, ep_t)
            # The flag is honest...
            assert result["converged"] is False, label
            # ...and the numbers a global Newton receives are FINITE, so a
            # back-tracking outer solve can recover instead of being poisoned.
            assert np.all(np.isfinite(result["P"])), label
            assert np.all(np.isfinite(result["A"])), label
            assert np.all(np.isfinite(result["be"])), label
            assert np.isfinite(result["ep"]) and np.isfinite(result["dgamma"]), label
            # The documented neutral placeholder (must not be committed).
            assert result["dgamma"] == 0.0, label
            assert np.allclose(result["P"], 0.0, rtol=0.0, atol=0.0), label
            # History: passed through when the incoming history is finite, and
            # only reset to I/0 when the history is ITSELF inadmissible.
            history_finite = np.all(np.isfinite(be_t)) and np.isfinite(ep_t)
            if history_finite:
                assert np.array_equal(result["be"], be_t), label
                assert result["ep"] == ep_t, label
            else:
                assert np.allclose(result["be"], _I, rtol=0.0, atol=0.0), label
                assert result["ep"] == 0.0, label

        # --- history is NOT destroyed by an inadmissible F -----------------
        # Load-bearing for tifem: FE_integrator_Disp_Elastic.py:323-335 calls the
        # FLAGLESS eval_pk2 four-tuple and commits be_t/ep_t UNCONDITIONALLY on
        # the force pass, so resetting the history here would silently and
        # permanently wipe a Gauss point's accumulated plastic state for one
        # inverted element -- worse than the loud NaN the pre-guard code gave,
        # because it is undetectable after the fact.
        accumulated_be = np.array([[1.31, 0.07, -0.02], [0.07, 0.86, 0.05], [-0.02, 0.05, 1.04]])
        accumulated_ep = 0.137
        assert np.min(np.linalg.eigvalsh(accumulated_be)) > 0.0  # a real SPD state
        for label, F in (
            ("inverted", np.diag([-1.0, 1.0, 1.0])),
            ("singular", np.zeros((3, 3))),
            ("nan", nan_matrix),
            ("out_of_band", np.diag([_MIN_DET_F * 0.5, 1.0, 1.0])),
        ):
            kept = _run(block, F, _I, accumulated_be, accumulated_ep)
            assert kept["converged"] is False, label
            # The caller's history comes back BIT-IDENTICAL...
            assert np.array_equal(kept["be"], accumulated_be), label
            assert kept["ep"] == accumulated_ep, label
            # ...and it is genuinely not the virgin state, so this is not
            # vacuously true.
            assert not np.allclose(accumulated_be, _I), label
            assert accumulated_ep != 0.0
            # ...while the response itself stays neutral and finite.
            assert np.allclose(kept["P"], 0.0, rtol=0.0, atol=0.0), label
            assert kept["dgamma"] == 0.0, label
            assert np.all(np.isfinite(kept["A"])), label

        # --- IN-BAND extreme states ----------------------------------------
        # These pass every admissibility test (finite entries, det F inside the
        # band -- diag(1e-3, 1e3, 1) has det F == 1 EXACTLY).  Historically they
        # exposed two independent tensor_spectral defects (issue #769):
        #   6*I               -- isotropy miss after 1/amax rescale (Defect A)
        #   diag(1e-3,1e3,1)  -- wide-spectrum eigenvalue sign flip (Defect B)
        # Both are fixed, so the brick returns a FINITE, CONVERGED answer on
        # exactly these probes (measured under CFG-off).  The load-bearing
        # contract is that success is NEVER reported beside a
        # non-finite result.  When the spectral path is healthy the step may
        # legitimately converge.
        for label, F in (
            ("in_band_isotropic_6I", _I * 6.0),
            ("in_band_wide_spectrum", np.diag([1.0e-3, 1.0e3, 1.0])),
        ):
            result = _run(block, F, _I, _I, 0.0)
            finite = bool(
                np.all(np.isfinite(result["P"]))
                and np.all(np.isfinite(result["be"]))
                and np.all(np.isfinite(result["A"]))
                and np.isfinite(result["ep"])
                and np.isfinite(result["dgamma"])
            )
            # Never advertise success next to a non-finite tensor.
            if not finite:
                assert result["converged"] is False, label
            else:
                # Post-#769: both probes are finite AND converge.  Pin that so a
                # spectral regression that re-introduces NaN fails loudly here
                # (via the branch above) and a silent "always False" guard also
                # fails (these are admissible kinematics with a real answer).
                assert result["converged"] is True, label
                assert np.max(np.abs(result["P"])) > 0.0, label

        # Positive controls: the guard must not reject legitimate deformations.
        # A large-but-real compression just inside the band still converges, and
        # the ordinary fixture steps are untouched (asserted throughout this file).
        inside_band = np.diag([_MIN_DET_F * 1.0e3, 1.0, 1.0])
        assert np.linalg.det(inside_band) > _MIN_DET_F
        admitted = _run(block, inside_band, _I, _I, 0.0)
        assert admitted["converged"] is True
        assert np.all(np.isfinite(admitted["P"])) and np.all(np.isfinite(admitted["A"]))
        # ...and it is a genuinely different answer from the rejected placeholder,
        # so "converged" is not simply always-False near the band.
        assert np.max(np.abs(admitted["P"])) > 1.0e-3

        ordinary = _run(block, _F_PLASTIC, _I, _I, 0.0)
        assert ordinary["converged"] is True and ordinary["plastic"] is True

        # --- the flag must NOT depend on the caller's stress-unit scale -----
        # The INPUT screen (_MAX_ABS_ENTRY = 1e15) bounds F/F_t/be_t, which are
        # DIMENSIONLESS.  P/tau/ep are DIMENSIONAL, so the finiteness
        # POSTCONDITION uses its own _MAX_ABS_OUTPUT = 1e300.  Reusing the
        # input bound on the outputs would reject a perfectly finite answer for
        # being expressed in a small unit -- here the SAME physics at a 1e18
        # unit rescale produces |P| ~ 4.9e15, above the input bound.
        scale = 1.0e18
        scaled = _make_block(
            Hill48Criterion(_ANISO_COEFFS),
            K=_K * scale,
            mu=_MU * scale,
            tauy0=_TAUY0 * scale,
            modulus=_H * scale,
        )
        small_step = _I + 0.02 * np.array([[1.0, 0.3, 0.0], [0.3, -0.6, 0.2], [0.0, 0.2, -0.3]])
        big = _run(scaled, small_step, _I, _I, 0.0)
        unit = _run(block, small_step, _I, _I, 0.0)
        assert unit["converged"] is True
        assert big["converged"] is True, "unit rescale must not change the flag"
        # Non-vacuity: the rescaled stress really does exceed the INPUT bound.
        assert np.max(np.abs(big["P"])) > 1.0e15
        assert np.all(np.isfinite(big["P"])) and np.all(np.isfinite(big["A"]))
        # ...and it is the same physics, rescaled: the whole system is
        # homogeneous of degree 1 in stress once tauy0 and H scale with the
        # moduli, so P/scale and ep must agree with the unit-scale run.  Agreement
        # is to the coupled-solve round-off floor, not bit-exact -- both runs are
        # PLASTIC here and their Newtons operate at magnitudes 1e18 apart.
        assert unit["plastic"] is True and big["plastic"] is True
        assert _rel_inf(big["P"] / scale, unit["P"]) < _TOL
        assert abs(big["ep"] - unit["ep"]) < _TOL * max(unit["ep"], 1.0)

    def test_piecewise_criterion_dtype_and_construction_guards(self):
        # --- piecewise-in-peeq criterion (the knot seam) --------------------------
        # HOST side: the shipping piecewise criterion (nixon_j2j3) composes and
        # activates the seam.  Its device kernel is NOT exercised here: inlining
        # Nixon's value_grad_hess into this brick's bounded Newton + line search +
        # full R4 tangent chain was measured at >35 min of Taichi compile time on
        # CPU f64, so the DEVICE behaviour is covered by the cheap _PiecewiseHill
        # double below instead.
        from ticonstit.LogStrainAssociative import criterion_component

        nixon = criterion_component(
            {
                "model": "nixon_j2j3",
                "peeq_knots": (0.0, 0.1, 0.25, 0.4, 0.65, 0.9),
                "a2_values": (1.0, 1.1, 1.2, 1.3, 1.4, 1.5),
                "a3_values": (0.0, 0.02, 0.04, 0.06, 0.08, 0.10),
                "a4_values": (0.0, 0.01, 0.02, 0.03, 0.04, 0.05),
                "c_values": (1.0, 1.02, 1.04, 1.06, 1.08, 1.10),
                "a1": 1.0,
                "a5": 0.0,
                "a6": 0.0,
            }
        )
        assert nixon.piecewise_peeq is True
        nixon_block = _make_block(nixon)
        # Host bool, so every knot-seam branch is compile-time gated.
        assert nixon_block.frozen_segment_criterion is True
        assert _shared_block("j2").frozen_segment_criterion is False
        assert nixon_block.criterion is nixon

        # DEVICE side, via the cheap double.  The coefficient segment is FROZEN at
        # the forward ceiling of peeq_n for the whole solve, and a step that
        # OVERRUNS the ceiling is rejected (elastic revert + converged == 0) rather
        # than committing a state extrapolated off the wrong segment (that variant
        # was measured at 8.7e-2 relative error).  Knot-crossing increments are not
        # sub-divided.
        piecewise_block = _make_block(_PiecewiseHill(_ANISO_COEFFS))
        assert piecewise_block.frozen_segment_criterion is True

        # A step whose plastic increment stays inside the first segment converges
        # on ONE frozen coefficient slope and returns a finite SPD state that
        # matches the seam-free block exactly (the double's coefficients do not
        # depend on peeq, so freezing must be a no-op numerically).
        small_plastic = _I + 0.011 * _F_TRAJ_DIR
        inside = _run(piecewise_block, small_plastic, _I, _I, 0.0)
        reference = _run(_shared_block("hill"), small_plastic, _I, _I, 0.0)
        assert inside["plastic"] is True
        assert inside["converged"] is True
        assert 0.0 < inside["ep"] < _PiecewiseHill.KNOT
        assert _rel_inf(inside["tau"], reference["tau"]) < _EXACT_TOL
        assert _rel_inf(inside["A"], reference["A"]) < _EXACT_TOL
        assert np.min(np.linalg.eigvalsh(0.5 * (inside["be"] + inside["be"].T))) > 0.0

        # A step that would carry peeq PAST the ceiling is rejected: the state
        # reverts to the elastic trial and convergence is reported False -- while
        # the seam-free block commits the (large) plastic step.
        crossing = _run(piecewise_block, _F_PLASTIC, _I, _I, 0.0)
        uncrossed = _run(_shared_block("hill"), _F_PLASTIC, _I, _I, 0.0)
        assert uncrossed["converged"] is True
        assert uncrossed["ep"] > _PiecewiseHill.KNOT  # this step does cross
        assert crossing["plastic"] is True
        assert crossing["converged"] is False
        assert crossing["dgamma"] == 0.0
        assert crossing["ep"] == 0.0
        be_s, _lnbe_s, tau_trial = _trial_state(_F_PLASTIC, _I, _I)
        assert _rel_inf(crossing["be"], be_s) < _EXACT_TOL
        assert _rel_inf(crossing["tau"], tau_trial) < _EXACT_TOL
        # The rejected step is NOT what the unsplit solve would have committed.
        assert _rel_inf(crossing["tau"], uncrossed["tau"]) > 1.0e-3

        # --- dtype pass-through -------------------------------------------
        # ti_type must reach every dtype-sensitive local structure and must NOT
        # be re-imposed on the already-constructed criterion.  Hardcoding ti.f64
        # anywhere below would be a silent downgrade (the Yld criteria derive their
        # FD steps from the dtype).
        for dtype, numpy_dtype in ((ti.f32, np.float32), (ti.f64, np.float64)):
            typed = _make_block(Hill48Criterion(_ANISO_COEFFS, dtype), ti_type=dtype)
            assert typed.float_ti is dtype, dtype
            # The two raw-Voigt elastic operators and the work metric.
            assert typed.C.entries.dtype == numpy_dtype, dtype
            assert typed.Cbar.entries.dtype == numpy_dtype, dtype
            assert typed.G.entries.dtype == numpy_dtype, dtype
            # Cbar is EXACTLY half of C in the declared precision.
            np.testing.assert_allclose(
                typed.Cbar.entries.astype(np.float64),
                0.5 * typed.C.entries.astype(np.float64),
                rtol=0.0,
                atol=0.0,
            )
            # The state bundle.
            members = typed.state_type.members
            for scalar in ("ep_t", "dt", "temperature", "yield_scale"):
                assert members[scalar] == dtype, (dtype, scalar)
            for tensor in ("F", "F_t", "be_t"):
                assert members[tensor].dtype == dtype, (dtype, tensor)
            # The dtype-aware convergence defaults, and no re-typing of the
            # composed components.
            assert typed.criterion.float_ti is dtype
            assert typed.rel_tol >= typed._tol_floor > 0.0
        f32_block = _make_block(Hill48Criterion(_ANISO_COEFFS, ti.f32), ti_type=ti.f32)
        f64_block = _make_block(Hill48Criterion(_ANISO_COEFFS, ti.f64), ti_type=ti.f64)
        # The f32 convergence floor is necessarily looser than the f64 one, so a
        # hardcoded dtype in the tolerance defaults is detectable too.
        assert f32_block._tol_floor > f64_block._tol_floor
        assert f32_block.rel_tol > f64_block.rel_tol
        assert f32_block.state_type is not f64_block.state_type

        # --- loud construction guards --------------------------------------
        base = {"K": _K, "mu": _MU}
        for overrides, exception, match in (
            ({"K": None}, ValueError, "'K'"),
            ({"mu": -1.0}, ValueError, "'mu' must be positive"),
            ({"K": 0.0}, ValueError, "'K' must be positive"),
            ({"stress_measure": "pk3"}, ValueError, "stress_measure"),
            ({"max_iter": -1}, ValueError, "max_iter"),
            # Both bounded-loop CEILINGS, and the whole line_search_steps
            # validation, which the parallel max_iter branch above left uncovered.
            ({"max_iter": _MAX_NEWTON_ITERATIONS + 1}, ValueError, "must not exceed"),
            ({"max_iter": True}, ValueError, "max_iter"),
            ({"line_search_steps": -1}, ValueError, "line_search_steps"),
            (
                {"line_search_steps": _MAX_LINE_SEARCH_STEPS + 1},
                ValueError,
                "must not exceed",
            ),
            ({"line_search_steps": True}, ValueError, "line_search_steps"),
            ({"rel_tol": 0.0}, ValueError, "rel_tol"),
            ({"abs_tol": -1.0}, ValueError, "abs_tol"),
        ):
            config = {**base, **overrides}
            if overrides.get("K", "keep") is None:
                config.pop("K")
            with pytest.raises(exception, match=match):
                HenckyAssociativePlasticityBlock(
                    model_config=config,
                    criterion=J2Criterion(),
                    hardening=_LinearHardening(_TAUY0, _H),
                    context=_Context(),
                )
        # An unsupported criterion name, and a hardening carrier missing the
        # derivative surface, are both rejected before any kernel materializes.
        with pytest.raises(ValueError, match="tresca"):
            HenckyAssociativePlasticityBlock(
                model_config=base,
                criterion="tresca",
                hardening=_LinearHardening(_TAUY0, _H),
                context=_Context(),
            )
        with pytest.raises(TypeError, match="derivative method"):
            HenckyAssociativePlasticityBlock(
                model_config=base,
                criterion=J2Criterion(),
                hardening=object(),
                context=_Context(),
            )


# Pa-scale card for the diagnostics and certificate entries: an exact-isotropic
# Hill (J2-limit) card, an anisotropic card, and an off-axis plastic state.
_HE_K = 175.0e9
_HE_MU = 80.0e9
_HE_H = 1.0e9
_HE_TAUY = 250.0e6
_ANISO_COEFFS_PA = (0.6, 0.45, 0.55, 1.7, 1.35, 1.6)
_F_OFF_AXIS = np.array(
    [[1.06, 0.03, 0.00], [0.00, 0.97, 0.02], [0.01, 0.00, 1.02]],
    dtype=np.float64,
)
# Stays inside the yield surface for this card.
_F_ELASTIC_PA = np.array(
    [[1.0005, 0.0, 0.0], [0.0, 0.9998, 0.0], [0.0, 0.0, 1.0002]],
    dtype=np.float64,
)


def _law(coeffs=_J2_COEFFS, R=None):
    return LogStrainHill(_HE_K, _HE_MU, _HE_H, _HE_TAUY, coeffs, R=R)


def _rot_z(theta_deg):
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _poison(label):
    """A collaborator that detonates while a kernel body is being traced."""

    def _boom(*_args, **_kwargs):
        raise AssertionError(f"route poison reached: {label}")

    return _boom


@pytest.fixture(scope="module")
def measured(init_taichi):
    """``(law, dict)`` for the converged plastic state at ``_F_OFF_AXIS``."""
    law = _law()
    F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    P_TF = ti.Matrix.field(3, 3, ti.f64, shape=())
    P_FULL = ti.Matrix.field(3, 3, ti.f64, shape=())
    BE_TF = ti.Matrix.field(3, 3, ti.f64, shape=())
    BE_FULL = ti.Matrix.field(3, 3, ti.f64, shape=())
    S_TF = ti.Matrix.field(3, 3, ti.f64, shape=())
    OUT = ti.field(ti.f64, shape=40)

    @ti.kernel
    def run():
        # One offloaded task: a top-level call of the block entry would split its inner loops
        # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
        for _ in range(1):
            F = F_in[None]
            ident = ti.Matrix.identity(ti.f64, 3)
            # Tangent-free diagnostics (the entry an explicit residual uses).
            P, be, ep, _tau, dgamma, iters, conv, plastic = law.eval_pk1_stress_diagnostics(
                F, ident, ident, 0.0
            )
            P_TF[None] = P
            BE_TF[None] = be
            OUT[0] = ep
            OUT[1] = conv
            OUT[2] = plastic
            OUT[3] = dgamma
            OUT[4] = ti.cast(iters, ti.f64)
            # Legacy FLAGLESS tangent-free entry — must agree exactly.
            Pf, bef, epf = law.eval_pk1_stress(F, ident, ident, 0.0)
            OUT[5] = (Pf - P).norm()
            OUT[6] = (bef - be).norm()
            OUT[7] = epf - ep
            # Full-tangent convergence-bearing PK2 entry (the stiffness route).
            S2, _C6, be2, ep2, conv2, plastic2 = law.eval_pk2_diagnostics(F, ident, ident, 0.0)
            BE_FULL[None] = be2
            OUT[8] = ep2
            OUT[9] = conv2
            OUT[10] = plastic2
            # Legacy FLAGLESS full-tangent PK2 entry — must agree exactly.
            S2l, _C6l, be2l, ep2l = law.eval_pk2(F, ident, ident, 0.0)
            OUT[11] = (S2l - S2).norm()
            OUT[12] = (be2l - be2).norm()
            OUT[13] = ep2l - ep2
            # Legacy FLAGLESS full-tangent PK1 entry.
            Pl, _A, bel, epl = law.eval_pk1(F, ident, ident, 0.0)
            P_FULL[None] = Pl
            OUT[14] = (bel - be).norm()
            OUT[15] = epl - ep
            # Tangent-free PK2 entry + its certificate.
            S, beS, epS, convS, _plS = law.eval_pk2_stress_diagnostics(F, ident, ident, 0.0)
            S_TF[None] = S
            OUT[16] = convS
            OUT[17] = (beS - be).norm()
            acc, plc, reason, m = law.certify_pk2_stress_diagnostics(
                F, ident, ident, 0.0, S, beS, epS
            )
            OUT[18] = acc
            OUT[19] = reason
            OUT[20] = plc
            for i in ti.static(range(8)):
                OUT[21 + i] = m[i]

    F_in[None] = _F_OFF_AXIS
    run()
    o = OUT.to_numpy()
    data = {
        "ep": o[0],
        "converged": int(o[1]),
        "plastic": int(o[2]),
        "dgamma": o[3],
        "iterations": int(o[4]),
        "flagless_P_delta": o[5],
        "flagless_be_delta": o[6],
        "flagless_ep_delta": o[7],
        "full_ep": o[8],
        "full_converged": int(o[9]),
        "full_plastic": int(o[10]),
        "pk2_flagless_S_delta": o[11],
        "pk2_flagless_be_delta": o[12],
        "pk2_flagless_ep_delta": o[13],
        "pk1_flagless_be_delta": o[14],
        "pk1_flagless_ep_delta": o[15],
        "pk2_stress_converged": int(o[16]),
        "pk2_stress_be_delta": o[17],
        "cert_accepted": int(o[18]),
        "cert_reason": int(o[19]),
        "cert_plastic": int(o[20]),
        "metrics": dict(zip(CERT_METRIC_NAMES, o[21:29], strict=True)),
        "P_tangent_free": P_TF[None].to_numpy(),
        "P_full": P_FULL[None].to_numpy(),
        "be_tangent_free": BE_TF[None].to_numpy(),
        "be_full": BE_FULL[None].to_numpy(),
        "S_tangent_free": S_TF[None].to_numpy(),
    }
    return law, data


class TestTangentFreeDiagnostics:
    def test_tangent_free_entry_reports_a_converged_plastic_return(self, measured):
        law, d = measured
        assert d["converged"] == 1
        assert d["plastic"] == 1
        assert d["dgamma"] > 0.0
        assert d["iterations"] > 0
        _P, _dPdF, _be, ep_ref = law.constitutive_numpy(_F_OFF_AXIS, np.eye(3), np.eye(3), 0.0)
        assert d["ep"] == pytest.approx(ep_ref, rel=1.0e-9)

    def test_tangent_free_and_full_tangent_entries_commit_the_same_state(self, measured):
        _law, d = measured
        assert d["full_converged"] == 1
        assert d["full_plastic"] == 1
        scale = np.abs(d["P_full"]).max()
        np.testing.assert_allclose(d["P_tangent_free"], d["P_full"], rtol=0.0, atol=1.0e-9 * scale)
        np.testing.assert_allclose(d["be_tangent_free"], d["be_full"], rtol=0.0, atol=1.0e-12)
        assert d["full_ep"] == pytest.approx(d["ep"], rel=1.0e-12)

    def test_flagless_entries_agree_with_diagnostics_entries_to_round_off(self, measured):
        _law, d = measured
        p_scale = float(np.abs(d["P_full"]).max())
        s_scale = float(np.abs(d["S_tangent_free"]).max())
        assert d["flagless_P_delta"] <= 1.0e-13 * p_scale, d["flagless_P_delta"]
        assert d["flagless_be_delta"] <= 1.0e-13, d["flagless_be_delta"]
        assert abs(d["flagless_ep_delta"]) <= 1.0e-15, d["flagless_ep_delta"]
        assert d["pk2_flagless_S_delta"] <= 1.0e-13 * s_scale, d["pk2_flagless_S_delta"]
        assert d["pk2_flagless_be_delta"] <= 1.0e-13, d["pk2_flagless_be_delta"]
        assert abs(d["pk2_flagless_ep_delta"]) <= 1.0e-15, d["pk2_flagless_ep_delta"]
        assert d["pk1_flagless_be_delta"] <= 1.0e-13, d["pk1_flagless_be_delta"]
        assert abs(d["pk1_flagless_ep_delta"]) <= 1.0e-15, d["pk1_flagless_ep_delta"]

    def test_pk2_tangent_free_entry_matches_the_pk1_route(self, measured):
        _law, d = measured
        assert d["pk2_stress_converged"] == 1
        assert d["pk2_stress_be_delta"] == pytest.approx(0.0, abs=1.0e-12)
        expected = np.linalg.inv(_F_OFF_AXIS) @ d["P_tangent_free"]
        np.testing.assert_allclose(d["S_tangent_free"], expected, rtol=1.0e-12, atol=1.0e-3)

    def test_tangent_free_entry_does_no_tangent_work(self):
        law = _law()
        blk = law._behaviour
        out = ti.field(ti.f64, shape=4)
        blk._tangent_from_converged = _poison("_tangent_from_converged")
        try:

            @ti.kernel
            def k_tangent_free():
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    ident = ti.Matrix.identity(ti.f64, 3)
                    F = ti.Matrix([[1.06, 0.03, 0.0], [0.0, 0.97, 0.02], [0.01, 0.0, 1.02]])
                    _P, _be, ep, _tau, _dg, _it, conv, _pl = law.eval_pk1_stress_diagnostics(
                        F, ident, ident, 0.0
                    )
                    out[0] = ep
                    out[1] = conv

            k_tangent_free()
        finally:
            del blk._tangent_from_converged
        assert int(out[1]) == 1
        assert float(out[0]) > 0.0

    def test_tangent_poison_is_live_on_the_full_entry(self):
        law = _law()
        blk = law._behaviour
        blk._tangent_from_converged = _poison("_tangent_from_converged")
        try:

            @ti.kernel
            def k_full():
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    ident = ti.Matrix.identity(ti.f64, 3)
                    F = ti.Matrix([[1.06, 0.03, 0.0], [0.0, 0.97, 0.02], [0.01, 0.0, 1.02]])
                    _P, _A, _be, _ep = law.eval_pk1(F, ident, ident, 0.0)

            with pytest.raises(Exception, match="route poison reached"):
                k_full()
        finally:
            del blk._tangent_from_converged


class TestCertificate:
    def test_certificate_accepts_the_converged_plastic_state(self, measured):
        _law, d = measured
        assert d["cert_accepted"] == 1
        assert d["cert_reason"] == CERT_OK
        assert d["cert_plastic"] == 1
        m = d["metrics"]
        tol = 2.0e-12  # LogStrainHill rel_tol + abs_tol
        assert m["stress_residual"] < 0.05 * tol
        assert m["yield_residual"] < 0.05 * tol
        assert m["history_error"] < 0.05 * tol
        assert m["dgamma"] == pytest.approx(d["dgamma"], rel=1.0e-12)
        assert m["gate_margin"] > 0.0
        assert m["be_determinant"] > 0.0

    def test_certificate_rejects_the_forced_zero_iteration_revert(self):
        law = _law()
        law._behaviour.max_iter = 0
        F_f = ti.Matrix.field(3, 3, ti.f64, shape=())
        out = ti.field(ti.f64, shape=16)

        @ti.kernel
        def k():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                F = F_f[None]
                ident = ti.Matrix.identity(ti.f64, 3)
                S, be, ep, conv, plastic = law.eval_pk2_stress_diagnostics(F, ident, ident, 0.0)
                out[0] = conv
                out[1] = plastic
                out[2] = ep
                acc, _plc, reason, m = law.certify_pk2_stress_diagnostics(
                    F, ident, ident, 0.0, S, be, ep
                )
                out[3] = acc
                out[4] = reason
                for i in ti.static(range(8)):
                    out[5 + i] = m[i]

        F_f[None] = _F_OFF_AXIS
        k()
        o = out.to_numpy()
        metrics = dict(zip(CERT_METRIC_NAMES, o[5:13], strict=True))
        # The local solver already refuses …
        assert int(o[0]) == 0, "the local return must report converged == 0"
        assert int(o[1]) == 1, "the trial state must classify as plastic"
        assert o[2] == 0.0, "a reverted return commits no plastic strain"
        # … and the INDEPENDENT certificate refuses for the right reason.
        assert int(o[3]) == 0
        assert int(o[4]) & CERT_YIELD_RESIDUAL, (
            f"expected CERT_YIELD_RESIDUAL in reason {int(o[4])}"
        )
        assert metrics["dgamma"] == 0.0
        assert metrics["gate_margin"] > 0.5, (
            "the reverted predictor is far outside the yield surface"
        )

    def test_certificate_never_iterates(self):
        law = _law()
        blk = law._behaviour
        F_f = ti.Matrix.field(3, 3, ti.f64, shape=())
        cand_S = ti.Matrix.field(3, 3, ti.f64, shape=())
        cand_be = ti.Matrix.field(3, 3, ti.f64, shape=())
        cand_ep = ti.field(ti.f64, shape=())
        out = ti.field(ti.f64, shape=4)

        # Produce a genuine candidate FIRST (unpoisoned), then certify it under
        # the poison, so the certificate is the only thing being measured.
        @ti.kernel
        def make_candidate():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                F = F_f[None]
                ident = ti.Matrix.identity(ti.f64, 3)
                S, be, ep, _c, _p = law.eval_pk2_stress_diagnostics(F, ident, ident, 0.0)
                cand_S[None] = S
                cand_be[None] = be
                cand_ep[None] = ep

        F_f[None] = _F_OFF_AXIS
        make_candidate()

        blk.update = _poison("HenckyAssociativePlasticityBlock.update")
        try:

            @ti.kernel
            def k_certify():
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    F = F_f[None]
                    ident = ti.Matrix.identity(ti.f64, 3)
                    acc, _plc, reason, _m = law.certify_pk2_stress_diagnostics(
                        F, ident, ident, 0.0, cand_S[None], cand_be[None], cand_ep[None]
                    )
                    out[0] = acc
                    out[1] = reason

            k_certify()
        finally:
            del blk.update
        assert int(out[0]) == 1
        assert int(out[1]) == CERT_OK

    def test_iteration_poison_is_live_on_the_solver_entry(self):
        law = _law()
        blk = law._behaviour
        blk.update = _poison("HenckyAssociativePlasticityBlock.update")
        try:

            @ti.kernel
            def k_solve():
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    ident = ti.Matrix.identity(ti.f64, 3)
                    F = ti.Matrix([[1.06, 0.03, 0.0], [0.0, 0.97, 0.02], [0.01, 0.0, 1.02]])
                    _S, _be, _ep, _c, _p = law.eval_pk2_stress_diagnostics(F, ident, ident, 0.0)

            with pytest.raises(Exception, match="route poison reached"):
                k_solve()
        finally:
            del blk.update

    def test_certificate_rejects_a_tampered_history_and_a_negative_increment(self):
        law = _law()
        F_f = ti.Matrix.field(3, 3, ti.f64, shape=())
        out = ti.field(ti.f64, shape=8)

        @ti.kernel
        def k():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                F = F_f[None]
                ident = ti.Matrix.identity(ti.f64, 3)
                S, be, ep, _c, _p = law.eval_pk2_stress_diagnostics(F, ident, ident, 0.0)
                acc0, _p0, r0, _m0 = law.certify_pk2_stress_diagnostics(
                    F, ident, ident, 0.0, S, be, ep
                )
                out[0] = acc0
                out[1] = r0
                # Tamper with the history only.
                be_bad = be
                be_bad[0, 0] = be_bad[0, 0] * 1.01
                acc1, _p1, r1, _m1 = law.certify_pk2_stress_diagnostics(
                    F, ident, ident, 0.0, S, be_bad, ep
                )
                out[2] = acc1
                out[3] = r1
                # A negative plastic increment.
                acc2, _p2, r2, _m2 = law.certify_pk2_stress_diagnostics(
                    F, ident, ident, 1.0, S, be, 0.5
                )
                out[4] = acc2
                out[5] = r2
                # A non-SPD candidate history.
                be_bad2 = be
                be_bad2[0, 0] = -1.0
                acc3, _p3, r3, _m3 = law.certify_pk2_stress_diagnostics(
                    F, ident, ident, 0.0, S, be_bad2, ep
                )
                out[6] = acc3
                out[7] = r3

        F_f[None] = _F_OFF_AXIS
        k()
        o = out.to_numpy()
        assert int(o[0]) == 1 and int(o[1]) == CERT_OK
        assert int(o[2]) == 0
        assert int(o[3]) & CERT_FLOW_HISTORY, f"reason {int(o[3])}"
        assert int(o[4]) == 0
        assert int(o[5]) & CERT_HISTORY, f"reason {int(o[5])}"
        assert int(o[6]) == 0
        assert int(o[7]) & CERT_STRUCTURE, f"reason {int(o[7])}"

    def test_certificate_accepts_a_genuine_elastic_step(self):
        law = _law()
        F_f = ti.Matrix.field(3, 3, ti.f64, shape=())
        out = ti.field(ti.f64, shape=12)

        @ti.kernel
        def k():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                F = F_f[None]
                ident = ti.Matrix.identity(ti.f64, 3)
                S, be, ep, conv, plastic = law.eval_pk2_stress_diagnostics(F, ident, ident, 0.0)
                out[0] = conv
                out[1] = plastic
                out[2] = ep
                acc, _plc, reason, m = law.certify_pk2_stress_diagnostics(
                    F, ident, ident, 0.0, S, be, ep
                )
                out[3] = acc
                out[4] = reason
                for i in ti.static(range(4)):
                    out[5 + i] = m[i]

        F_f[None] = _F_ELASTIC_PA
        k()
        o = out.to_numpy()
        assert int(o[0]) == 1
        assert int(o[1]) == 0, "this probe must stay below yield"
        assert o[2] == 0.0
        assert int(o[3]) == 1
        assert int(o[4]) == CERT_OK
        assert o[6] == 0.0, "dgamma must be exactly zero on an elastic step"

    def test_reason_bits_are_distinct_powers_of_two(self):
        bits = [
            CERT_NONFINITE,
            CERT_STRUCTURE,
            CERT_HISTORY,
            CERT_STRESS_RESIDUAL,
            CERT_YIELD_RESIDUAL,
            CERT_FLOW_HISTORY,
            CERT_ELASTIC_MISMATCH,
        ]
        assert CERT_OK == 0
        assert len(set(bits)) == len(bits)
        for b in bits:
            assert b > 0 and (b & (b - 1)) == 0
        assert len(CERT_METRIC_NAMES) == 8


class TestOrientationAppliedOnce:
    def test_tangent_free_entry_and_certificate_are_equivariant_under_rotation(self):
        R = _rot_z(37.0)
        law_i = _law(_ANISO_COEFFS_PA)
        law_r = _law(_ANISO_COEFFS_PA, R=R)

        F_i = ti.Matrix.field(3, 3, ti.f64, shape=())
        F_r = ti.Matrix.field(3, 3, ti.f64, shape=())
        P_i = ti.Matrix.field(3, 3, ti.f64, shape=())
        P_r = ti.Matrix.field(3, 3, ti.f64, shape=())
        be_i = ti.Matrix.field(3, 3, ti.f64, shape=())
        be_r = ti.Matrix.field(3, 3, ti.f64, shape=())
        out = ti.field(ti.f64, shape=8)

        @ti.kernel
        def k_i():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                ident = ti.Matrix.identity(ti.f64, 3)
                P, be, ep, _t, _d, _it, conv, _pl = law_i.eval_pk1_stress_diagnostics(
                    F_i[None], ident, ident, 0.0
                )
                P_i[None] = P
                be_i[None] = be
                out[0] = ep
                out[1] = conv
                S = F_i[None].inverse() @ P
                acc, _p, reason, _m = law_i.certify_pk2_stress_diagnostics(
                    F_i[None], ident, ident, 0.0, S, be, ep
                )
                out[2] = acc
                out[3] = reason

        @ti.kernel
        def k_r():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                ident = ti.Matrix.identity(ti.f64, 3)
                P, be, ep, _t, _d, _it, conv, _pl = law_r.eval_pk1_stress_diagnostics(
                    F_r[None], ident, ident, 0.0
                )
                P_r[None] = P
                be_r[None] = be
                out[4] = ep
                out[5] = conv
                S = F_r[None].inverse() @ P
                acc, _p, reason, _m = law_r.certify_pk2_stress_diagnostics(
                    F_r[None], ident, ident, 0.0, S, be, ep
                )
                out[6] = acc
                out[7] = reason

        F_i[None] = _F_OFF_AXIS
        F_r[None] = R @ _F_OFF_AXIS @ R.T
        k_i()
        k_r()
        o = out.to_numpy()
        assert int(o[1]) == 1 and int(o[5]) == 1
        assert int(o[2]) == 1 and int(o[3]) == CERT_OK
        assert int(o[6]) == 1 and int(o[7]) == CERT_OK
        assert o[4] == pytest.approx(o[0], rel=1.0e-11)
        assert o[0] > 0.0, "the probe must be above yield to discriminate"

        p_i = P_i[None].to_numpy()
        p_r = P_r[None].to_numpy()
        np.testing.assert_allclose(p_r, R @ p_i @ R.T, rtol=1.0e-9, atol=1.0e-9 * np.abs(p_i).max())
        np.testing.assert_allclose(
            be_r[None].to_numpy(), R @ be_i[None].to_numpy() @ R.T, atol=1.0e-11
        )

    def test_anisotropic_card_is_actually_orientation_sensitive(self):
        R = _rot_z(37.0)
        law_i = _law(_ANISO_COEFFS_PA)
        law_r = _law(_ANISO_COEFFS_PA, R=R)
        P_i, _dP_i, _be_i, ep_i = law_i.constitutive_numpy(_F_OFF_AXIS, np.eye(3), np.eye(3), 0.0)
        P_r, _dP_r, _be_r, ep_r = law_r.constitutive_numpy(_F_OFF_AXIS, np.eye(3), np.eye(3), 0.0)
        assert ep_i > 0.0 and ep_r > 0.0
        rel_P = np.abs(P_r - P_i).max() / np.abs(P_i).max()
        rel_ep = abs(ep_r - ep_i) / abs(ep_i)
        # The elastic response is ISOTROPIC (K, mu), so the Hill metric only
        # reaches the stress through the plastic correction and the stress is a
        # WEAK discriminator; PEEQ is purely plastic and is the sharp one. Both
        # are asserted so the control cannot be met by noise in either. Both
        # gates sit >= 1e10 above f64 round-off on these magnitudes.
        assert rel_P > 1.0e-4, (
            "the anisotropic card must respond to orientation at this state, "
            f"got a relative stress difference of {rel_P:.3e}"
        )
        assert rel_ep > 1.0e-4, f"PEEQ must respond to orientation, got {rel_ep:.3e}"
