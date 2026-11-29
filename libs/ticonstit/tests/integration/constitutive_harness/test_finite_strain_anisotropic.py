"""``HenckyAssociativePlasticityBlock`` with J2/Hill through ``eval_pk1_state``/``eval_pk2_state``.

References: ``_helpers/goose_fs_ref.py`` (ln2/exp2 on ``np.linalg.eig``, independent of
``sym_eig3``) and ``_helpers/aniso_sym_ref.py::HillReferenceHencky``.

Frame note: the Hill metric is a material-frame object (the criterion owns no
orientation), so a superposed spatial rotation rotates tau but not the anisotropy
axes. The objectivity test certifies the full identity set for the isotropic
criterion and, for the anisotropic one, co-rotated equivariance plus an explicit
non-invariance margin.
"""

import gc
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.bricks.hencky_anisotropic import (
    HenckyAssociativePlasticityBlock,
    isotropic_hencky_raw_voigt_matrix,
)
from ticonstit.criteria import Hill48Criterion, J2Criterion
from ticonstit.LogStrainJ2 import _LinearIsotropicHardening


def _load_reference(name):
    """Load a ``libs/ticonstit/tests/_helpers`` oracle module by path under a private name."""

    path = Path(__file__).resolve().parents[2] / (
        {
            "_aniso_sym_ref": "_helpers/aniso_sym_ref.py",
            "_goose_fs_ref": "_helpers/goose_fs_ref.py",
        }.get(name, f"{name}.py")
    )
    spec = importlib.util.spec_from_file_location(f"_cert_fs_{name}", path)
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
ln2 = _goose_ref.ln2

# GooseFFT demo material.
_K = 0.833
_MU = 0.386
_H = 0.008
_TAUY0 = 0.006
_ELASTIC_TAUY0 = 1.0e6

_ANISO_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
_J2_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
_R1 = R_from_axis_angle([0.3, 1.0, -0.6], 0.9)
_R2 = R_from_axis_angle([-0.4, 0.2, 1.0], -1.3)
_Q = R_from_axis_angle([0.2, -0.7, 0.5], 1.1)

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


_A_TRAJ_TOL = 1.0e-8
_FD_STEP = 2.0e-6
_FD_TOL = 3.0e-5

_I = np.eye(3)
_I4RT = np.einsum("ik,jl->ijkl", _I, _I)
_I4S = 0.5 * (np.einsum("il,jk->ijkl", _I, _I) + _I4RT)
_II = np.einsum("ij,kl->ijkl", _I, _I)
_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

_F_PLASTIC = np.array([[1.12, 0.06, -0.02], [-0.03, 0.97, 0.04], [0.015, -0.01, 1.05]])
_F_ELASTIC = _I + 2.0e-3 * np.array([[1.0, 0.4, -0.1], [0.2, -0.6, 0.3], [-0.05, 0.15, -0.3]])
_F_TRAJ_DIR = np.array([[0.8, 0.35, -0.1], [0.05, -0.4, 0.2], [-0.15, 0.1, 0.3]])
_SMALL_DIR = np.array([[1.0, 0.45, -0.2], [0.45, -0.7, 0.3], [-0.2, 0.3, -0.25]])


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


def _rel_inf(observed, expected):
    scale = np.max(np.abs(expected))
    return float(np.max(np.abs(observed - expected)) / max(scale, 1.0e-300))


def _hill_metric(coeffs, R=None):
    metric = hill_P_tensor(*coeffs)
    return metric if R is None else rotate4(metric, np.asarray(R, dtype=float))


def _seq(tau, metric):
    return float(np.sqrt(max(np.einsum("ij,ijkl,kl->", tau, metric, tau), 0.0)))


def _invariants(T):
    return np.array([np.trace(T), 0.5 * (np.trace(T) ** 2 - np.trace(T @ T)), np.linalg.det(T)])


def _trial_state(F, F_t, be_t, K=_K, mu=_MU):
    Fdelta = F @ np.linalg.inv(F_t)
    be_s = Fdelta @ be_t @ Fdelta.T
    lnbe_s = ln2(be_s)
    return be_s, lnbe_s, _dd(_cbar(K, mu), lnbe_s)


def _push_forward(C4ep, be_s, tau, F):
    dlnbe = _dln2_d2(be_s)
    dbe = 2.0 * np.einsum("ijkl,lm->ijkm", _I4S, be_s)
    K4 = np.einsum("ijkl,lkmn->ijmn", C4ep, np.einsum("ijkl,lkmn->ijmn", dlnbe, dbe))
    K4 = np.einsum("ijkl,lm->ijkm", -_I4RT, tau) + K4
    Finv = np.linalg.inv(F)
    K4 = np.einsum("ij,jkmn->ikmn", Finv, K4)
    K4 = np.einsum("ijkl,lm->ijkm", K4, Finv.T)
    return np.einsum("jikl->ijkl", K4)


def _symmetric_voigt_operator(A4):
    """Read an R4 as the raw-Voigt operator acting on SYMMETRIC perturbations.

    ``A4[i,j,k,l] = dP_ij/dF_kl`` is NOT minor-symmetric in ``(k, l)`` (``F`` is a
    general 3x3), so the twin entries must be SUMMED rather than doubled:
    ``M[a, b] = A4[ij, kl] + A4[ij, lk]`` for an off-diagonal column and
    ``A4[ij, kk]`` on the diagonal.  That is exactly the operator whose action on
    a raw tensorial (undoubled) Voigt strain reproduces ``dP : dF``.
    """

    M = np.zeros((6, 6))
    for a, (i, j) in enumerate(_SYM):
        for b, (k, l) in enumerate(_SYM):
            M[a, b] = A4[i, j, k, l] if k == l else A4[i, j, k, l] + A4[i, j, l, k]
    return M


# --------------------------------------------------------------------------
# Device harness.
# --------------------------------------------------------------------------
_F_in = None
_Ft_in = None
_bet_in = None
_ept_in = None
_drv_in = None
_P_out = None
_A_out = None
_be_out = None
_sc_out = None
_s6_in = None
_s6_out = None
_c6_out = None


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    """Initialize Taichi (CPU f64) and allocate the read-back fields."""

    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _F_in, _Ft_in, _bet_in, _ept_in, _drv_in
    global _P_out, _A_out, _be_out, _sc_out, _s6_in, _s6_out, _c6_out
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _Ft_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _bet_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _ept_in = ti.field(ti.f64, shape=())
    _drv_in = ti.field(ti.f64, shape=3)
    _P_out = ti.field(ti.f64, shape=(3, 3))
    _A_out = ti.field(ti.f64, shape=81)
    _be_out = ti.field(ti.f64, shape=(3, 3))
    _sc_out = ti.field(ti.f64, shape=16)
    _s6_in = ti.field(ti.f64, shape=(2, 6))
    _s6_out = ti.field(ti.f64, shape=8)
    _c6_out = ti.field(ti.f64, shape=(6, 6))
    yield
    _BLOCKS.clear()
    _PK1_KERNELS.clear()
    _PK2_KERNELS.clear()
    _SMALL_KERNELS.clear()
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


class _Elastic:
    """Raw-Voigt elastic carrier for the small-strain comparison block."""

    def __init__(self, K, mu):
        self.K = float(K)
        self.mu = float(mu)

    def raw_voigt_matrix(self):
        return isotropic_hencky_raw_voigt_matrix(self.K, self.mu)


class _StressModel:
    def __init__(self, elastic, hardening):
        self.elastic = elastic
        self.plastic = hardening


def _make_block(criterion, *, tauy0=_TAUY0, modulus=_H, K=_K, mu=_MU):
    # The brick keeps (tauy0, H) in fields, so one compiled kernel per criterion
    # serves every hardening card (``_Card``).
    return HenckyAssociativePlasticityBlock(
        model_config={
            "model": "HenckyAssociativePlasticity",
            "K": K,
            "mu": mu,
            "max_iter": 60,
            "rel_tol": 1.0e-14,
            "abs_tol": 1.0e-14,
        },
        criterion=criterion,
        hardening=_LinearIsotropicHardening(tauy0, modulus, ti.f64),
        context=_Context(),
    )


class _Card:
    """One hardening card ``(tauy0, H)`` of a shared block.

    ``_run``/``_run_pk2`` write the card into the block's fields before every
    launch, so the elastic-limit and small-strain-limit cards reuse the
    default card's kernels.
    """

    def __init__(self, block, tauy0, modulus):
        self.block = block
        self.tauy0 = float(tauy0)
        self.modulus = float(modulus)

    def apply(self):
        self.block.set_hardening_constants(tauy0=self.tauy0, H=self.modulus)
        return self.block


_CRITERIA = {
    "j2": J2Criterion,
    "hill48": lambda: Hill48Criterion(_ANISO_COEFFS),
}
_BLOCKS = {}


def _block(key, *, tauy0=_TAUY0, modulus=_H):
    """Shared block for criterion ``key`` ("j2" or "hill48") at a hardening card."""

    if key not in _BLOCKS:
        _BLOCKS[key] = _make_block(_CRITERIA[key]())
    return _Card(_BLOCKS[key], tauy0, modulus)


_PK1_KERNELS = {}
_PK2_KERNELS = {}
_SMALL_KERNELS = {}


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


def _small_kernel(block):
    kernel = _SMALL_KERNELS.get(id(block))
    if kernel is None:

        @ti.kernel
        def kernel():
            sigma_n = ti.Vector([_s6_in[0, i] for i in ti.static(range(6))])
            delta_eps = ti.Vector([_s6_in[1, i] for i in ti.static(range(6))])
            (
                stress,
                peeq,
                _edot,
                _q,
                _j2,
                _dlam,
                _work,
                _iterations,
                _substeps,
                converged,
                tangent,
            ) = block.update_with_tangent(sigma_n, delta_eps, 0.0, 1.0, 0.0, 1.0, 0.0)
            for i in ti.static(range(6)):
                _s6_out[i] = stress[i]
                for j in ti.static(range(6)):
                    _c6_out[i, j] = tangent[i, j]
            _s6_out[6] = peeq
            _s6_out[7] = 1.0 if converged else 0.0

        _SMALL_KERNELS[id(block)] = kernel
    return kernel


def _run(card, F, F_t, be_t, ep_t, **drivers):
    _set_inputs(F, F_t, be_t, ep_t, **drivers)
    _pk1_kernel(card.apply())()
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


def _run_pk2(card, F, F_t, be_t, ep_t, **drivers):
    _set_inputs(F, F_t, be_t, ep_t, **drivers)
    _pk2_kernel(card.apply())()
    return {
        "S": _P_out.to_numpy(),
        "A": _A_out.to_numpy().reshape(3, 3, 3, 3),
        "be": _be_out.to_numpy(),
        "ep": float(_sc_out.to_numpy()[0]),
    }


def _run_small(block, delta_eps):
    for i in range(6):
        _s6_in[0, i] = 0.0
        _s6_in[1, i] = float(delta_eps[i])
    _small_kernel(block)()
    values = _s6_out.to_numpy()
    return values[:6].copy(), float(values[6]), _c6_out.to_numpy(), values[7] == 1.0


def _history_fixed_fd(block, F, F_t, be_t, ep_t, quantity):
    """Central FD of ``P(F)`` or ``S(F)`` at FIXED history, step 2e-6*||F||_inf."""

    step = _FD_STEP * max(float(np.max(np.abs(F))), 1.0)
    derivative = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            plus = F.copy()
            minus = F.copy()
            plus[k, l] += step
            minus[k, l] -= step
            if quantity == "P":
                up = _run(block, plus, F_t, be_t, ep_t)["P"]
                down = _run(block, minus, F_t, be_t, ep_t)["P"]
            else:
                up = _run_pk2(block, plus, F_t, be_t, ep_t)["S"]
                down = _run_pk2(block, minus, F_t, be_t, ep_t)["S"]
            derivative[:, :, k, l] = (up - down) / (2.0 * step)
    return derivative


class TestFiniteStrainAnisotropicCertification:
    """Certification of the Hencky anisotropic block."""

    def test_objectivity_under_superposed_rigid_rotation(self):
        """Frame indifference of the isotropic arm; co-rotated equivariance of the
        anisotropic arm, with the non-invariance of a NON-co-rotated metric priced.
        """

        # ---- isotropic (J2) arm: the full identity set holds exactly. ----
        block = _block("j2")
        plain = _run(block, _F_PLASTIC, _I, _I, 0.0)
        rotated = _run(block, _Q @ _F_PLASTIC, _Q @ _I, _Q @ _I @ _Q.T, 0.0)
        assert plain["plastic"] and rotated["plastic"]
        assert plain["converged"] and rotated["converged"]

        margin = float(np.max(np.abs(_Q @ plain["tau"] @ _Q.T - plain["tau"])))
        print("CERT_OBJECTIVITY_MARGIN", f"{margin:.6e}")
        assert margin > 1.0e-3  # a no-op implementation cannot pass

        assert _rel_inf(rotated["tau"], _Q @ plain["tau"] @ _Q.T) < _EXACT_TOL
        assert _rel_inf(rotated["be"], _Q @ plain["be"] @ _Q.T) < _EXACT_TOL
        assert _rel_inf(rotated["P"], _Q @ plain["P"]) < _EXACT_TOL
        # PK2 is a material quantity: invariant.
        S_plain = np.linalg.inv(_F_PLASTIC) @ plain["P"]
        S_rot = np.linalg.inv(_Q @ _F_PLASTIC) @ rotated["P"]
        assert _rel_inf(S_rot, S_plain) < _EXACT_TOL
        assert abs(rotated["ep"] - plain["ep"]) < _EXACT_TOL * max(plain["ep"], 1.0)
        assert abs(rotated["dgamma"] - plain["dgamma"]) < _EXACT_TOL * max(plain["dgamma"], 1.0)
        j2_metric = _hill_metric(_J2_COEFFS)
        assert abs(
            _seq(rotated["tau"], j2_metric) - _seq(plain["tau"], j2_metric)
        ) < _EXACT_TOL * _seq(plain["tau"], j2_metric)
        for key in ("tau", "be"):
            reference = _invariants(plain[key])
            assert _rel_inf(_invariants(rotated[key]), reference) < _EXACT_TOL, key
        # The PK1 tangent is equivariant on its spatial legs:
        # A4' = Q_im Q_kn A4[m, j, n, l].
        expected_tangent = np.einsum("im,kn,mjnl->ijkl", _Q, _Q, plain["A"])
        assert _rel_inf(rotated["A"], expected_tangent) < _EXACT_TOL

        # ---- anisotropic arm: co-rotated (A2 pull-back == A3 metric rotation). ----
        aniso_block = _block("hill48")
        material = _run(aniso_block, _R1.T @ _F_PLASTIC @ _R1, _I, _I, 0.0)
        oracle = HillReferenceHencky(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=_R1)
        oracle_P, oracle_A, oracle_be, oracle_ep = oracle.constitutive(_F_PLASTIC, _I, _I, 0.0)
        global_P = _R1 @ material["P"] @ _R1.T
        global_be = _R1 @ material["be"] @ _R1.T
        global_tau = _R1 @ material["tau"] @ _R1.T
        global_A = np.einsum("im,jn,ko,lp,mnop->ijkl", _R1, _R1, _R1, _R1, material["A"])
        assert _rel_inf(global_P, oracle_P) < _TOL
        assert _rel_inf(global_be, oracle_be) < _TOL
        assert _rel_inf(global_A, oracle_A) < _TOL
        assert abs(material["ep"] - oracle_ep) < _TOL * max(oracle_ep, 1.0)
        # Material-frame scalars are invariant across the two orientation routes.
        assert abs(
            _seq(global_tau, _hill_metric(_ANISO_COEFFS, _R1))
            - _seq(material["tau"], _hill_metric(_ANISO_COEFFS))
        ) < _TOL * _seq(material["tau"], _hill_metric(_ANISO_COEFFS))
        rotation_margin = float(np.max(np.abs(global_tau - material["tau"])))
        assert rotation_margin > 1.0e-3

        # A superposed spatial rotation WITHOUT co-rotating the anisotropy axes is
        # NOT a symmetry (the criterion owns no orientation; the caller co-rotates).
        naive = _run(aniso_block, _Q @ _F_PLASTIC, _Q, _Q @ _Q.T, 0.0)
        naive_gap = abs(naive["ep"] - _run(aniso_block, _F_PLASTIC, _I, _I, 0.0)["ep"])
        print("CERT_ANISO_NONINVARIANCE", f"{naive_gap:.6e}")
        assert naive_gap > 1.0e-4

    def test_pk1_tangent_matches_history_fixed_central_finite_difference(self):
        """``dP_ij/dF_kl`` matches central FD of ``P(F)`` at fixed history."""

        for label, key, orientation in (
            ("j2", "j2", None),
            ("hill48-rotated", "hill48", _R1),
        ):
            block = _block(key)
            F = _F_PLASTIC if orientation is None else orientation.T @ _F_PLASTIC @ orientation
            result = _run(block, F, _I, _I, 0.0)
            assert result["plastic"] and result["converged"]
            finite_difference = _history_fixed_fd(block, F, _I, _I, 0.0, "P")

            error = _rel_inf(result["A"], finite_difference)
            be_s, _lnbe_s, _tau_trial = _trial_state(F, _I, _I)
            elastic = _push_forward(_cbar(_K, _MU), be_s, result["tau"], F)
            wrong_shear = result["A"].copy()
            for k in range(3):
                for l in range(3):
                    if k != l:
                        wrong_shear[:, :, k, l] *= 0.5
            margins = {
                "zero": _rel_inf(np.zeros((3, 3, 3, 3)), finite_difference),
                "elastic": _rel_inf(elastic, finite_difference),
                # The ticonstit-vs-GooseFFT index contract: dP_ij/dF_kl ==
                # K4_goose[j, i, k, l].  Getting the first-pair swap wrong is the
                # documented trap for this whole finite-strain family.
                "first_pair_swap": _rel_inf(
                    np.einsum("jikl->ijkl", result["A"]), finite_difference
                ),
                "halved_shear": _rel_inf(wrong_shear, finite_difference),
            }
            print("CERT_PK1_TANGENT_FD", label, f"relative={error:.6e}", margins)
            assert error < _FD_TOL, (label, error)
            for name in ("zero", "elastic", "first_pair_swap"):
                assert margins[name] > 1.0e-1, (label, name, margins[name])
            # The wrong-convention tangent must be orders of magnitude further from
            # the FD tangent than the accepted error.
            assert margins["halved_shear"] > 1.0e-2, (label, margins["halved_shear"])
            assert margins["halved_shear"] > 1.0e5 * error, (label, margins, error)

    def test_pk2_material_tangent_matches_history_fixed_central_finite_difference(self):
        """``dS_ij/dF_kl`` matches direct FD of ``S(F)`` and the PK1 transform."""

        for label, key, orientation in (
            ("j2", "j2", None),
            ("hill48-rotated", "hill48", _R1),
        ):
            block = _block(key)
            F = _F_PLASTIC if orientation is None else orientation.T @ _F_PLASTIC @ orientation
            pk1 = _run(block, F, _I, _I, 0.0)
            pk2 = _run_pk2(block, F, _I, _I, 0.0)
            assert pk1["plastic"] and pk1["converged"]

            finite_difference = _history_fixed_fd(block, F, _I, _I, 0.0, "S")
            direct_error = _rel_inf(pk2["A"], finite_difference)

            Finv = np.linalg.inv(F)
            transformed = np.einsum("im,mjkl->ijkl", Finv, pk1["A"]) - np.einsum(
                "ik,lj->ijkl", Finv, pk2["S"]
            )
            transform_error = _rel_inf(pk2["A"], transformed)
            print(
                "CERT_PK2_TANGENT_FD",
                label,
                f"fd={direct_error:.6e}",
                f"transform={transform_error:.6e}",
            )
            assert direct_error < _FD_TOL, (label, direct_error)
            assert transform_error < _TOL, (label, transform_error)
            assert _rel_inf(np.zeros((3, 3, 3, 3)), finite_difference) > 1.0e-1

    def test_elastic_limit_matches_hencky_hyperelastic_law(self):
        """``tauy0 = 1e6`` collapses the block to the Hencky hyperelastic law."""

        reference = None
        for key in ("j2", "hill48"):
            block = _block(key, tauy0=_ELASTIC_TAUY0)
            result = _run(block, _F_PLASTIC, _I, _I, 0.25)
            be_s, _lnbe_s, tau_trial = _trial_state(_F_PLASTIC, _I, _I)
            expected_P = tau_trial @ np.linalg.inv(_F_PLASTIC).T
            expected_A = _push_forward(_cbar(_K, _MU), be_s, tau_trial, _F_PLASTIC)

            assert result["plastic"] is False
            assert result["dgamma"] == 0.0
            assert result["ep"] == 0.25
            assert _rel_inf(result["tau"], tau_trial) < _EXACT_TOL
            assert _rel_inf(result["P"], expected_P) < _EXACT_TOL
            assert _rel_inf(result["be"], be_s) < _EXACT_TOL
            assert _rel_inf(result["A"], expected_A) < _EXACT_TOL
            assert np.max(np.abs(expected_A)) > 0.1

            if reference is None:
                reference = result
            else:
                # Criterion-independence in the elastic limit: the j2 and hill48 blocks
                # are two compiled kernels, so three ulps (x64, L499).
                _assert_within_ulps(result["P"], reference["P"])
                _assert_within_ulps(result["A"], reference["A"])
                _assert_within_ulps(result["be"], reference["be"])
                _assert_within_ulps(result["ep"], reference["ep"])

    def test_small_strain_limit_agrees_with_small_strain_associative_behaviour(self):
        """First-order collapse onto ``AssociativeAnisotropicPlasticityBlock``.

        Normalisation note (load-bearing).  The stress deviation is normalised by
        the STEP-PROPORTIONAL elastic scale ``2 mu ||eps||_inf``, not by
        ``||sigma||_inf``.  With a FIXED ``tauy0`` the two magnitudes are not
        geometrically similar problems: the deviatoric stress is pinned near the
        yield surface while the finite-vs-small-strain difference is O(||eps||^2)
        in absolute terms, so dividing by a yield-pinned constant reports a
        spurious SECOND-order rate (measured ratio 53.8 instead of ~10).  Dividing
        by the only scale that shrinks with the step recovers the genuine
        first-order statement the limit is about.
        """

        # A yield stress low enough that BOTH magnitudes are above yield, so the
        # limit statement is about the plastic branch and not about elasticity.
        tauy0 = 1.0e-5
        for label, criterion_factory in (
            ("j2", J2Criterion),
            ("hill48", lambda: Hill48Criterion(_ANISO_COEFFS)),
        ):
            finite = _block(label, tauy0=tauy0)
            small = AssociativeAnisotropicPlasticityBlock(
                _StressModel(_Elastic(_K, _MU), _LinearHardening(tauy0, _H)),
                criterion_factory(),
                rel_tol=1.0e-12,
                abs_tol=1.0e-12,
            )
            errors = {}
            for magnitude in (1.0e-4, 1.0e-5):
                eps = magnitude * _SMALL_DIR
                elastic_scale = 2.0 * _MU * magnitude * float(np.max(np.abs(_SMALL_DIR)))
                result = _run(finite, _I + eps, _I, _I, 0.0)
                stress, peeq, tangent, converged = _run_small(small, _t2v(eps))
                assert result["plastic"] and result["converged"]
                assert converged and peeq > 0.0

                stress_error = float(np.max(np.abs(_t2v(result["tau"]) - stress))) / elastic_scale
                tangent_error = _rel_inf(_symmetric_voigt_operator(result["A"]), tangent)
                errors[magnitude] = (stress_error, tangent_error)
                print(
                    "CERT_SMALL_STRAIN_LIMIT",
                    label,
                    f"eps={magnitude:g}",
                    f"stress={stress_error:.6e}",
                    f"stress_vs_sigma={_rel_inf(_t2v(result['tau']), stress):.6e}",
                    f"tangent={tangent_error:.6e}",
                    f"ep_gap={abs(result['ep'] - peeq):.6e}",
                )
                assert abs(result["ep"] - peeq) < 1.0e-8
            assert errors[1.0e-4][0] < 1.0e-3, (label, errors)
            assert errors[1.0e-5][0] < 1.0e-4, (label, errors)
            ratio = errors[1.0e-4][0] / errors[1.0e-5][0]
            print("CERT_SMALL_STRAIN_RATIO", label, f"{ratio:.4f}")
            assert 5.0 < ratio < 20.0, (label, ratio)
            # The tangent converges too (looser band: the geometric dP/dF terms
            # enter at the same order and the tangent IS normalised by its own,
            # step-independent, magnitude).
            assert errors[1.0e-4][1] < 1.0e-2
            assert errors[1.0e-5][1] < 1.0e-3
            tangent_ratio = errors[1.0e-4][1] / errors[1.0e-5][1]
            assert 3.0 < tangent_ratio < 30.0, (label, tangent_ratio)

    def test_anisotropic_stress_and_tangent_match_independent_numpy_oracle(self):
        """Two orientations, accumulated history, vs ``HillReferenceHencky``."""

        worst = {}
        for label, orientation in (("R1", _R1), ("R2", _R2)):
            block = _block("hill48")
            oracle = HillReferenceHencky(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=orientation)
            be_block = _I.copy()
            ep_block = 0.0
            be_oracle = _I.copy()
            ep_oracle = 0.0
            F_prev = _I.copy()
            for step in range(1, 4):
                F = _I + 0.06 * step * _F_TRAJ_DIR
                tangent_tol = _EXACT_TOL if step == 1 else _A_TRAJ_TOL
                result = _run(
                    block,
                    orientation.T @ F @ orientation,
                    orientation.T @ F_prev @ orientation,
                    be_block,
                    ep_block,
                )
                want_P, want_A, want_be, want_ep = oracle.constitutive(
                    F, F_prev, be_oracle, ep_oracle
                )
                assert result["converged"]
                got_P = orientation @ result["P"] @ orientation.T
                got_be = orientation @ result["be"] @ orientation.T
                got_A = np.einsum(
                    "im,jn,ko,lp,mnop->ijkl",
                    orientation,
                    orientation,
                    orientation,
                    orientation,
                    result["A"],
                )
                for key, observed, expected, tol in (
                    ("P", got_P, want_P, _TOL),
                    ("be", got_be, want_be, _TOL),
                    ("A", got_A, want_A, tangent_tol),
                ):
                    error = _rel_inf(observed, expected)
                    worst[f"{label}_{key}_{step}"] = error
                    assert error < tol, (label, key, step, error)
                ep_error = abs(result["ep"] - want_ep) / max(want_ep, 1.0e-300)
                worst[f"{label}_ep_{step}"] = ep_error
                assert ep_error < _TOL
                be_block = result["be"]
                ep_block = result["ep"]
                be_oracle = want_be
                ep_oracle = want_ep
                F_prev = F
        key = max(worst, key=worst.get)
        print("CERT_ANISO_ORACLE_WORST", key, f"{worst[key]:.6e}")

    def test_coalescing_stretch_band_stays_finite_and_bounded(self):
        """The arm64 coalescing-stretch hazard is contained (finiteness/boundedness)."""

        block = _block("hill48")
        cbar_norm = float(np.max(np.abs(isotropic_hencky_raw_voigt_matrix(_K, _MU) * 0.5)))
        # Fdelta = I so be^tr == be_t exactly and the eigenvalue gap is controlled.
        F = np.array([[1.05, 0.03, 0.0], [-0.01, 0.98, 0.02], [0.0, 0.01, 1.03]])
        basis = R_from_axis_angle([0.6, -0.3, 0.8], 0.7)
        observed = []
        for gap in (1.0e-1, 1.0e-2, 1.0e-4, 1.0e-6, 1.0e-8):
            spectrum = np.diag([1.0, 1.0 * (1.0 + gap), 1.4])
            be_t = basis @ spectrum @ basis.T
            result = _run(block, F, F, be_t, 0.0)
            eigenvalues = np.linalg.eigvalsh(0.5 * (result["be"] + result["be"].T))
            tangent_norm = float(np.max(np.abs(result["A"])))
            observed.append((gap, tangent_norm, float(np.min(eigenvalues))))
            assert np.all(np.isfinite(result["P"])), gap
            assert np.all(np.isfinite(result["A"])), gap
            assert np.all(np.isfinite(result["be"])), gap
            assert np.isfinite(result["ep"]) and np.isfinite(result["dgamma"]), gap
            assert np.min(eigenvalues) > 0.0, gap
            assert tangent_norm < 50.0 * cbar_norm, (gap, tangent_norm, cbar_norm)
            # The step is genuinely above yield, so the plastic branch (not the
            # elastic short-circuit) is what stays bounded.
            assert result["plastic"], gap
        print("CERT_COALESCING_BAND", observed, f"cbar_norm={cbar_norm:.6e}")
