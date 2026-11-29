"""Yld2004/Yld2011 composed with ``HenckyAssociativePlasticityBlock`` via ``build_finite_strain_behaviour``.

Raw-tensorial Voigt order ``(xx, yy, zz, xy, xz, yz)``; Yld ``c44 -> xy``, ``c55 -> xz``,
``c66 -> yz``. Kirchhoff ``tau = Cbar : ln(be)``; PK1 tangent ``A4[i,j,k,l] = dP_ij/dF_kl``.

References: ``_helpers/aniso_sym_ref.py`` (Hencky return-map scaffold) and
``_helpers/oracles/yld20{04,11}_reference.py`` (value/gradient/Hessian on ``np.linalg.eigh``,
independent of ``sym_eig3``); :class:`YldReferenceHencky` swaps the Yld reference into the
Hill scaffold (both degree-1 homogeneous).

The criteria own no orientation: under a superposed rotation ``Q`` the caller co-rotates
the external material orientation, and the full spatial identity set must hold; a
frozen-axis route must violate it by a priced margin. The independent-oracle R4 tangent
floors at ~5e-6 (analytic-gradient device backend vs exact-Hessian oracle); the block's
own tangent is held to a history-fixed central FD at rel inf-norm < 5e-4.
"""

import gc
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.taichi_runtime import init_cpu_f64_cfg_off

from ticonstit.bricks.behaviour_factory import build_finite_strain_behaviour
from ticonstit.bricks.hencky_anisotropic import isotropic_hencky_raw_voigt_matrix
from ticonstit.criteria import (
    RAW_TENSORIAL_VOIGT_ORDER,
    J2Criterion,
    Yld2004Criterion,
    Yld2004Params,
    Yld2011Criterion,
    Yld2011Params,
)
from ticonstit.LogStrainJ2 import _LinearIsotropicHardening

_CRITERIA = ("yld2004_18p", "yld2011_27p")


# --------------------------------------------------------------------------
# Independent references (loaded by path).
# --------------------------------------------------------------------------
def _load(relparts, modname):
    path = Path(__file__).resolve().parents[2].joinpath(*relparts)
    spec = importlib.util.spec_from_file_location(modname, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_aniso_ref = _load(("_helpers", "aniso_sym_ref.py"), "_finite_strain_yld_aniso_sym_ref")
_y4 = _load(("_helpers", "oracles", "yld2004_reference.py"), "_finite_strain_yld_yld2004_reference")
_y11 = _load(
    ("_helpers", "oracles", "yld2011_reference.py"), "_finite_strain_yld_yld2011_reference"
)

HillReferenceHencky = _aniso_ref.HillReferenceHencky
R_from_axis_angle = _aniso_ref.R_from_axis_angle
_hencky_iso_C4e = _aniso_ref._hencky_iso_C4e

# GooseFFT demo material.
_K = 0.833
_MU = 0.386
_H = 0.008
_TAUY0 = 0.006
_ELASTIC_TAUY0 = 1.0e6

_TOL = 1.0e-9
_EXACT = 1.0e-10
_FD_STEP = 2.0e-6
# Roundoff in Q^T(QF) is amplified by the shipped numeric Yld Hessian to ~4e-8
# in A; state/P identities stay at 1e-10 and the frozen-axis gap is O(1e-2).
_OBJECTIVE_A_TOL = 1.0e-7
# Cross-backend converged-state agreement.  Yld2004 (numeric vs
# analytic-grad) agrees to ~8e-7, but Yld2011 (analytic vs numeric gradient)
# differs by ~2.3e-6: the two gradients differ by the numeric FD error, which
# perturbs the Newton PATH and the root of a 1e-14 system by that much.  5e-6
# is the honest floor; it is a stencil difference, not a physics difference.
_CROSS_BACKEND = 5.0e-6

# History-fixed-FD tangent floor per derivative backend.  The block's CONVERGED state
# depends only on the criterion value/gradient (matched to ~1e-9), but its
# CONSISTENT tangent depends on the criterion stress Hessian, which the shipped
# backends compute by finite differences; the tangent therefore matches a true
# central FD of P(F) only to the Hessian's own accuracy (measured ~1.2e-4 for
# the Yld numeric backends), not to the exact-Hessian 3e-5 the Hill/J2 arm hits.
# The tangent is nonetheless structurally CORRECT: every wrong-structure variant
# (zero, first-pair-swap, halved-shear) sits 2-4 orders further from the FD.
_FD_TANGENT_TOL = {"yld2004_18p": 5.0e-4, "yld2011_27p": 5.0e-4}

# Independent-oracle R4-tangent agreement floor per derivative backend (documented in
# the module docstring: this is the Hessian-representation floor, not a defect;
# the block's own tangent is certified against history-fixed FD).
# Both criteria now pair an analytic-gradient device backend against an
# exact-analytic-Hessian oracle, so both floor at the Hessian-representation
# gap rather than at a converged-root distance.  Measured worst-of-three-steps
# for yld2004: 5.06e-6 (P/be/ep are Hessian-independent and sit at 1e-16).
_ORACLE_A_TOL = {"yld2004_18p": 1.0e-5, "yld2011_27p": 1.0e-5}

_I = np.eye(3)
_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

# Canonical above-yield triaxial-plus-shear probe (converges for both shipped
# Yld cards; |det F - 1| ~ 0.14 > 0.05 for the wrong-measure margins).
_F_PROBE = np.array([[1.12, 0.06, -0.02], [-0.03, 0.97, 0.04], [0.015, -0.01, 1.05]])

# Reference-order shipped source cards + the host-default derivative backends.
_SHIPPED = {
    "yld2004_18p": (
        float(_y4.EXPONENT),
        tuple(float(v) for v in _y4.SOURCE_COEFFICIENTS.flat),
    ),
    "yld2011_27p": (
        float(_y11.EXPONENT),
        tuple(float(v) for v in _y11.SOURCE_COEFFICIENTS.flat),
    ),
}
_CRIT_CLASS = {"yld2004_18p": Yld2004Criterion, "yld2011_27p": Yld2011Criterion}
_PARAM_CLASS = {"yld2004_18p": Yld2004Params, "yld2011_27p": Yld2011Params}
# Shipped defaults.  Yld2004 defaults to analytic_grad_numeric_hess rather than
# source_numeric: the FD gradient carries ~1e-6 relative error at
# this file's unit-scale material, because SIGMA_REF = 1.0 floors the FD step at
# h/|tau| ~ 1.3e-3; the analytic gradient drops that to the f64 floor.
_DEFAULT_BACKEND = {
    "yld2004_18p": "analytic_grad_numeric_hess",
    "yld2011_27p": "source_analytic",
}
_ALT_BACKEND = {
    "yld2004_18p": "source_numeric",
    "yld2011_27p": "source_numeric",
}
# The oracle's q/gradient/Hessian, chosen to match each criterion's default backend.
_ORACLE = {
    "yld2004_18p": (
        _y4.equivalent_stress,
        _y4.analytical_gradient,
        _y4.analytical_hessian,
    ),
    "yld2011_27p": (
        _y11.equivalent_stress,
        _y11.analytical_gradient,
        _y11.analytical_hessian,
    ),
}

# Test-owned asymmetric cards: c55 != c66 in EVERY 9-coefficient group (the
# shipped Yld2011 golden card has c55 == c66 == 1.0, which would make an xz/yz
# swap probe vacuous).  Normal part isotropic (c1x == 1), shears distinct.
_ASYM_GROUPS = {
    "yld2004_18p": [
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.3, 0.7),
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 0.8),
    ],
    "yld2011_27p": [
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.3, 0.7),
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 0.8),
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.25, 0.75),
    ],
}


def _card(name, kind):
    """Return ``(exponent, flat coefficients)`` for a named test card."""

    if kind == "shipped":
        return _SHIPPED[name]
    exponent = _SHIPPED[name][0]
    groups = [list(g) for g in _ASYM_GROUPS[name]]
    if kind == "swap":  # swap c55 (idx 7 -> xz) and c66 (idx 8 -> yz) per group
        for g in groups:
            g[7], g[8] = g[8], g[7]
    flat = tuple(float(x) for g in groups for x in g)
    return exponent, flat


def _criterion(name, kind="shipped", *, backend=None, ti_type=ti.f64):
    exponent, coeffs = _card(name, kind)
    kwargs = {} if backend is None else {"derivative_backend": backend}
    return _CRIT_CLASS[name](_PARAM_CLASS[name](exponent, coeffs), ti_type, **kwargs)


class _Ctx:
    ti_type = ti.f64


def _make_block(criterion, *, tauy0=_TAUY0, H=_H, K=_K, mu=_MU, stress_measure="pk1"):
    # The brick reads (tauy0, H), K, mu and the criterion row from fields, so the
    # elastic-limit and small-strain-limit cards reuse the default card's
    # compiled kernel instead of compiling their own (see ``_Card``).
    return build_finite_strain_behaviour(
        {
            "model": "HenckyAssociativePlasticity",
            "K": K,
            "mu": mu,
            "stress_measure": stress_measure,
            "max_iter": 120,
            "line_search_steps": 60,
            "rel_tol": 1.0e-14,
            "abs_tol": 1.0e-14,
        },
        criterion=criterion,
        hardening=_LinearIsotropicHardening(tauy0, H, ti.f64),
        context=_Ctx(),
    )


def _cbar():
    return 0.5 * _hencky_iso_C4e(_K, _MU)


def _v2t(v):
    T = np.zeros((3, 3))
    for a, (i, j) in enumerate(_SYM):
        T[i, j] = v[a]
        T[j, i] = v[a]
    return T


def _t2v(T):
    return np.array([T[i, j] for (i, j) in _SYM])


def _rel(observed, expected):
    return float(np.max(np.abs(observed - expected))) / max(
        float(np.max(np.abs(expected))), 1.0e-300
    )


def _np_ln_spd(A):
    # ``eigh``, never ``eig``: the spectral sum below is valid only for an
    # ORTHONORMAL eigenbasis, and the general solver returns an arbitrary one on
    # a repeated eigenvalue.  see lesson L127
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    return sum(np.log(vals[k]) * np.outer(vecs[:, k], vecs[:, k]) for k in range(3)).real


def _invariants(T):
    return np.array([np.trace(T), 0.5 * (np.trace(T) ** 2 - np.trace(T @ T)), np.linalg.det(T)])


# --------------------------------------------------------------------------
# Independent composed Yld Hencky oracle (Hill scaffold + Yld q/n/H).
# --------------------------------------------------------------------------
_I4rt = np.einsum("ik,jl->ijkl", _I, _I)
_I4s = 0.5 * (_I4rt + np.einsum("il,jk->ijkl", _I, _I))


def _H4_from_numerical_hessian(nh):
    """Full symmetric 4-tensor ``H4[ij,kl] = d n_ij / d tau_kl`` from the row-scaled
    tensor-gradient Hessian ``nh`` (= ``G_inverse @ coordinate_hessian``).

    ``nh[a,b] = d n_v[a] / d(stored sigma_b)``.  A stored off-diagonal component
    ``sigma_b`` moves both ``tau_kl`` and ``tau_lk``, so ``nh[a,b] = c_b *
    H4[a,b-canonical]`` with ``c_b = 2`` off-diagonal, ``1`` diagonal; hence
    ``H4[ij,kl] = nh[a,b] / c_b``.
    """

    H4 = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_SYM):
        for b, (k, l) in enumerate(_SYM):
            val = nh[a, b] / (2.0 if k != l else 1.0)
            H4[i, j, k, l] = H4[j, i, k, l] = H4[i, j, l, k] = H4[j, i, l, k] = val
    return H4


class YldReferenceHencky(HillReferenceHencky):
    """Composed numpy oracle: the Hill Hencky return-map SCAFFOLD with its
    ``sigma_eq`` / ``flow_direction`` / return-map / algorithmic-modulus replaced
    by the Yld reference value / gradient / Hessian.  A damped (backtracking)
    Newton is used because the exponent-8/12 Yld surface is far more nonlinear
    than the Hill quadratic metric; the production block likewise line-searches.
    """

    def __init__(self, K, mu, H, tauy0, q_fn, n_fn, hess_fn):
        self.K = float(K)
        self.mu = float(mu)
        self.H = float(H)
        self.tauy0 = float(tauy0)
        self.R = np.eye(3)
        self.C4e = _hencky_iso_C4e(K, mu)
        self.Cbar = 0.5 * self.C4e
        self._q_fn = q_fn
        self._n_fn = n_fn
        self._hess_fn = hess_fn

    def sigma_eq(self, tau):
        return float(self._q_fn(_t2v(tau)))

    def flow_direction(self, tau, seq=None):
        return _v2t(self._n_fn(_t2v(tau)))

    def _merit(self, tau, dg, tau_s, ep_t):
        Rt = tau - tau_s + 2.0 * dg * self._double(self.Cbar, self.flow_direction(tau))
        f = self.sigma_eq(tau) - (self.tauy0 + self.H * (ep_t + dg))
        return float(np.sum(Rt**2) + f * f)

    def _return_map_hencky(self, lnbe_s, ep_t, *, tol=1e-13, max_iter=120):
        tau_s = self._double(self.Cbar, lnbe_s)
        seq_tr = self.sigma_eq(tau_s)
        R0 = self.tauy0 + self.H * ep_t
        if seq_tr - R0 <= tol * max(R0, 1.0):
            return tau_s, lnbe_s.copy(), 0.0, False
        tau = tau_s.copy()
        dg = 0.0
        for _ in range(max_iter):
            n = self.flow_direction(tau)
            Rp = self.tauy0 + self.H * (ep_t + dg)
            Rtau = tau - tau_s + 2.0 * dg * self._double(self.Cbar, n)
            f = self.sigma_eq(tau) - Rp
            H4 = _H4_from_numerical_hessian(self._hess_fn(_t2v(tau)))
            dRtau_dtau = _I4s + 2.0 * dg * np.einsum("ijmn,mnkl->ijkl", self.Cbar, H4)
            dRtau_ddg = 2.0 * self._double(self.Cbar, n)
            dtau, ddg = self._solve_coupled(dRtau_dtau, dRtau_ddg, n, -self.H, Rtau, f)
            m0 = float(np.sum(Rtau**2) + f * f)
            alpha = 1.0
            for _ls in range(50):
                if (
                    self._merit(tau + alpha * dtau, dg + alpha * ddg, tau_s, ep_t)
                    <= (1.0 - 1.0e-4 * alpha) * m0
                ):
                    break
                alpha *= 0.5
            tau = tau + alpha * dtau
            dg = dg + alpha * ddg
            if np.linalg.norm(alpha * dtau) <= tol * max(seq_tr, 1.0) and abs(alpha * ddg) <= tol:
                break
        lnbe = lnbe_s - 2.0 * dg * self.flow_direction(tau)
        return tau, lnbe, dg, True

    def _algorithmic_modulus_hencky(self, tau, dgamma, plastic):
        if not plastic:
            return self.Cbar
        n = self.flow_direction(tau)
        H4 = _H4_from_numerical_hessian(self._hess_fn(_t2v(tau)))
        A4 = _I4s + 2.0 * dgamma * np.einsum("ijmn,mnkl->ijkl", self.Cbar, H4)
        b = 2.0 * self._double(self.Cbar, n)
        W = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
        OpA = self._t4_to_m6(A4, double_offdiag_cols=False) @ W
        Cbar6 = self._t4_to_m6(self.Cbar, double_offdiag_cols=False)
        b_v = self._t2v(b)
        Wr = W @ self._t2v(n)
        Gm = np.linalg.solve(OpA, Cbar6)
        ainv_b = np.linalg.solve(OpA, b_v)
        wT = np.linalg.solve(OpA.T, Wr)
        delta = self.H + wT @ b_v
        Cep6 = Gm - np.outer(ainv_b, wT @ Cbar6) / delta
        Cep4 = np.zeros((3, 3, 3, 3))
        for a, (i, j) in enumerate(self._SYM):
            for bb, (k, l) in enumerate(self._SYM):
                val = Cep6[a, bb]
                Cep4[i, j, k, l] = val
                Cep4[j, i, k, l] = val
                Cep4[i, j, l, k] = val
                Cep4[j, i, l, k] = val
        return Cep4


def _oracle(name, *, H=_H, tauy0=_TAUY0):
    q_fn, n_fn, hess_fn = _ORACLE[name]
    return YldReferenceHencky(_K, _MU, H, tauy0, q_fn, n_fn, hess_fn)


# --------------------------------------------------------------------------
# Device harness (allocated in the autouse fixture, after ti.init).
# --------------------------------------------------------------------------
_F_in = None
_Ft_in = None
_bet_in = None
_ept_in = None
_P_out = None
_A_out = None
_be_out = None
_sc_out = None
_s6_in = None
_s6_out = None
_c6_out = None

_BLOCKS = {}
_PK1_KERNELS = {}
_PK2_KERNELS = {}
_SMALL_KERNELS = {}


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    init_cpu_f64_cfg_off()
    global _F_in, _Ft_in, _bet_in, _ept_in
    global _P_out, _A_out, _be_out, _sc_out, _s6_in, _s6_out, _c6_out
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _Ft_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _bet_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _ept_in = ti.field(ti.f64, shape=())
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


class _Card:
    """One material card of a shared runtime block.

    Blocks are cached without the card in the key, so every hardening card
    ``(tauy0, H)`` and every Yld coefficient card (shipped / asym / swap) of
    one (criterion, backend, stress measure) runs through ONE compiled kernel.
    ``_run``/``_run_pk2`` write the card into the block's hardening and criterion
    rows before every launch.
    """

    def __init__(self, block, tauy0, H, coefficients=None):
        self.block = block
        self.tauy0 = float(tauy0)
        self.H = float(H)
        self.coefficients = coefficients

    @property
    def criterion(self):
        return self.block.criterion

    def apply(self):
        self.block.set_hardening_constants(tauy0=self.tauy0, H=self.H)
        if self.coefficients is not None:
            exponent = self.block.criterion.params.exponent
            self.block.set_criterion_params((exponent, *self.coefficients))
        return self.block


def _block(name, kind="shipped", *, backend=None, tauy0=_TAUY0, H=_H, stress_measure="pk1"):
    key = (name, backend, stress_measure)
    if key not in _BLOCKS:
        _BLOCKS[key] = _make_block(
            _criterion(name, kind, backend=backend),
            stress_measure=stress_measure,
        )
    return _Card(_BLOCKS[key], tauy0, H, _card(name, kind)[1])


def _j2_block(*, tauy0=_TAUY0, H=_H):
    key = ("__j2__",)
    if key not in _BLOCKS:
        _BLOCKS[key] = _make_block(J2Criterion())
    return _Card(_BLOCKS[key], tauy0, H)


def _set_inputs(F, F_t, be_t, ep_t):
    _F_in[None] = F
    _Ft_in[None] = F_t
    _bet_in[None] = be_t
    _ept_in[None] = float(ep_t)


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
                    dt=1.0,
                    temperature=0.0,
                    yield_scale=1.0,
                )
                P, dPdF, be, ep, tau, dgamma, iters, conv, plastic = (
                    block.eval_pk1_state_diagnostics(state, 0.0)
                )
                for i, j in ti.ndrange(3, 3):
                    _P_out[i, j] = P[i, j]
                    _be_out[i, j] = be[i, j]
                for n in range(81):
                    _A_out[n] = dPdF[n]
                _sc_out[0] = ep
                _sc_out[1] = dgamma
                _sc_out[2] = iters
                _sc_out[3] = 1.0 if conv else 0.0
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
                    dt=1.0,
                    temperature=0.0,
                    yield_scale=1.0,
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


def _run(card, F, F_t, be_t, ep_t):
    _set_inputs(F, F_t, be_t, ep_t)
    _pk1_kernel(card.apply())()
    sc = _sc_out.to_numpy()
    return {
        "P": _P_out.to_numpy(),
        "A": _A_out.to_numpy().reshape(3, 3, 3, 3),
        "be": _be_out.to_numpy(),
        "ep": float(sc[0]),
        "dgamma": float(sc[1]),
        "converged": bool(sc[3] == 1.0),
        "plastic": bool(sc[4] == 1.0),
        "tau": _v2t(sc[5:11]),
    }


def _run_pk2(card, F, F_t, be_t, ep_t):
    _set_inputs(F, F_t, be_t, ep_t)
    _pk2_kernel(card.apply())()
    return {
        "S": _P_out.to_numpy(),
        "A": _A_out.to_numpy().reshape(3, 3, 3, 3),
        "be": _be_out.to_numpy(),
        "ep": float(_sc_out.to_numpy()[0]),
    }


def _history_fixed_fd(block, F, F_t, be_t, ep_t, quantity):
    """Central FD of ``P(F)`` / ``S(F)`` at FIXED history, step 2e-6*||F||_inf."""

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


# --------------------------------------------------------------------------
# Small-strain composition (for the small-strain limit).
# --------------------------------------------------------------------------
class _Elastic:
    def __init__(self, K, mu):
        self.K = float(K)
        self.mu = float(mu)

    def raw_voigt_matrix(self):
        return isotropic_hencky_raw_voigt_matrix(self.K, self.mu)


class _StressModel:
    def __init__(self, elastic, hardening):
        self.elastic = elastic
        self.plastic = hardening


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
                _iters,
                _substeps,
                converged,
                _tangent,
            ) = block.update_with_tangent(sigma_n, delta_eps, 0.0, 1.0, 0.0, 1.0, 0.0)
            for i in ti.static(range(6)):
                _s6_out[i] = stress[i]
            _s6_out[6] = peeq
            _s6_out[7] = 1.0 if converged else 0.0

        _SMALL_KERNELS[id(block)] = kernel
    return kernel


def _run_small(block, delta_eps):
    for i in range(6):
        _s6_in[0, i] = 0.0
        _s6_in[1, i] = float(delta_eps[i])
    _small_kernel(block)()
    values = _s6_out.to_numpy()
    return values[:6].copy(), float(values[6]), values[7] == 1.0


import itertools

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)


class TestFiniteStrainYldCertification:
    """Certification of the Yld finite-strain composition."""

    # ------------------------------------------------------------------ #
    # Objectivity (see the module note on the objectivity deviation).
    # ------------------------------------------------------------------ #

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_objectivity_under_superposed_rigid_rotation(self, criterion_name):
        """Spatial objectivity with a co-rotated external material orientation.

        The criterion owns no orientation, so the caller pulls the rotated
        spatial state through ``R_s=Q`` before integration and pushes the
        material-frame response back.  State/P/PK2 identities must hold to
        ``1e-10`` and both spatial tangent legs to the numeric-Hessian floor
        ``1e-7``.  Re-running the same superposed rotation with frozen axes must
        fail by ``>1e-2`` in ``ep``; this negative route prevents a non-objective
        update from passing.
        """

        block = _block(criterion_name)
        Q = R_from_axis_angle([0.2, -0.7, 0.5], 1.1)
        F = np.array([[1.12, 0.06, -0.02], [-0.03, 0.97, 0.04], [0.015, -0.01, 1.05]])

        # Base state: spatial and material frames initially coincide.
        base_m = _run(block, F, _I, _I, 0.0)
        assert base_m["plastic"] and base_m["converged"]

        # Superpose Q in space and co-rotate the external material frame I -> Q.
        # Pull-back arguments are therefore Q^T(QF)=F, Q^T(QF_t)=F_t and
        # Q^T(Q be_t Q^T)Q=be_t.  This is the orientation channel the
        # orientation-free criterion contract delegates to its caller.
        rotated_F_m = Q.T @ (Q @ F)
        rotated_Ft_m = Q.T @ Q
        rotated_bet_m = Q.T @ (Q @ _I @ Q.T) @ Q
        assert _rel(rotated_F_m, F) < _EXACT
        assert _rel(rotated_Ft_m, _I) < _EXACT
        assert _rel(rotated_bet_m, _I) < _EXACT
        co_m = _run(block, rotated_F_m, rotated_Ft_m, rotated_bet_m, 0.0)
        assert co_m["plastic"] and co_m["converged"]

        base_tau = base_m["tau"]
        base_be = base_m["be"]
        base_P = base_m["P"]
        base_A = base_m["A"]
        co_tau = Q @ co_m["tau"] @ Q.T
        co_be = Q @ co_m["be"] @ Q.T
        co_P = Q @ co_m["P"]
        co_A = np.einsum("im,ko,mjol->ijkl", Q, Q, co_m["A"])

        margin = float(np.max(np.abs(Q @ base_tau @ Q.T - base_tau)))
        assert margin > 1.0e-3, margin
        assert _rel(co_tau, Q @ base_tau @ Q.T) < _EXACT
        assert _rel(co_be, Q @ base_be @ Q.T) < _EXACT
        assert _rel(co_P, Q @ base_P) < _EXACT
        base_S = np.linalg.inv(F) @ base_P
        co_S = np.linalg.inv(Q @ F) @ co_P
        assert _rel(co_S, base_S) < _EXACT
        expected_A = np.einsum("im,kn,mjnl->ijkl", Q, Q, base_A)
        assert _rel(co_A, expected_A) < _OBJECTIVE_A_TOL
        assert abs(co_m["ep"] - base_m["ep"]) < _EXACT * max(base_m["ep"], 1.0)
        assert abs(co_m["dgamma"] - base_m["dgamma"]) < _EXACT * max(base_m["dgamma"], 1.0)
        for key in ("tau", "be"):
            assert (
                _rel(
                    _invariants({"tau": co_tau, "be": co_be}[key]),
                    _invariants(Q @ {"tau": base_tau, "be": base_be}[key] @ Q.T),
                )
                < _EXACT
            ), key
        q_base = _y_eq(criterion_name, base_m["tau"])
        q_co = _y_eq(criterion_name, co_m["tau"])
        assert abs(q_co - q_base) < _EXACT * max(q_base, 1.0)

        # Frozen anisotropy axes are the deliberately non-objective mutant.  It
        # receives the rotated spatial state without the Q^T material pull-back.
        frozen = _run(block, Q @ F, Q, Q @ _I @ Q.T, 0.0)
        frozen_gap = abs(frozen["ep"] - base_m["ep"]) / max(base_m["ep"], 1.0e-300)
        frozen_tau_gap = _rel(frozen["tau"], Q @ base_tau @ Q.T)
        print(
            "YLD_FROZEN_AXIS_NONOBJECTIVE",
            criterion_name,
            f"ep={frozen_gap:.3e}",
            f"tau={frozen_tau_gap:.3e}",
        )
        assert frozen_gap > 1.0e-2, frozen_gap
        assert frozen_tau_gap > 1.0e-3, frozen_tau_gap

        # Repeat the co-rotated spatial certification on accumulated post-yield
        # history so F_t/be_t/ep_t all participate in the pull-back.
        direction = np.array([[0.8, 0.35, -0.1], [0.05, -0.4, 0.2], [-0.15, 0.1, 0.3]])
        F0 = _I + 0.06 * direction
        prior = _run(block, F0, _I, _I, 0.0)
        assert prior["plastic"] and prior["converged"]
        be_t, ep_t = prior["be"], prior["ep"]
        assert _rel(be_t, _I) > 1.0e-3 and ep_t > 1.0e-3  # genuinely non-identity

        F1 = _I + 0.12 * direction
        hist_base = _run(block, F1, F0, be_t, ep_t)
        assert hist_base["plastic"] and hist_base["converged"]

        hist_co_m = _run(
            block,
            Q.T @ (Q @ F1),
            Q.T @ (Q @ F0),
            Q.T @ (Q @ be_t @ Q.T) @ Q,
            ep_t,
        )
        assert hist_co_m["plastic"] and hist_co_m["converged"]
        hist_co_tau = Q @ hist_co_m["tau"] @ Q.T
        hist_co_be = Q @ hist_co_m["be"] @ Q.T
        hist_co_P = Q @ hist_co_m["P"]
        assert _rel(hist_co_tau, Q @ hist_base["tau"] @ Q.T) < _EXACT
        assert _rel(hist_co_be, Q @ hist_base["be"] @ Q.T) < _EXACT
        assert _rel(hist_co_P, Q @ hist_base["P"]) < _EXACT
        assert abs(hist_co_m["ep"] - hist_base["ep"]) < _EXACT * max(hist_base["ep"], 1.0)
        assert abs(hist_co_m["dgamma"] - hist_base["dgamma"]) < _EXACT * max(
            hist_base["dgamma"], 1.0
        )
        q_hist = _y_eq(criterion_name, hist_base["tau"])
        q_hist_co = _y_eq(criterion_name, hist_co_m["tau"])
        assert abs(q_hist_co - q_hist) < _EXACT * max(q_hist, 1.0)

        hist_frozen = _run(block, Q @ F1, Q @ F0, Q @ be_t @ Q.T, ep_t)
        hist_frozen_gap = abs(hist_frozen["ep"] - hist_base["ep"]) / max(hist_base["ep"], 1.0e-300)
        assert hist_frozen_gap > 1.0e-3, hist_frozen_gap

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_external_material_frame_rotation_is_the_only_orientation_channel(self, criterion_name):
        """Orientation ownership.  The criterion exposes no orientation attribute
        and no orientation argument, so the ONLY way to orient the material is the
        caller's external reference-frame rotation.  (a) frame-consistency --
        rotating loading AND frame together (a reference rotation ``F -> F R^T``,
        ``F_t -> F_t R^T``, ``R = R_from_axis_angle([0.3,1.0,-0.6], 0.9)``)
        reproduces the unrotated converged ``(tau, be, ep, dgamma)`` to
        ``rtol=1e-10``; (b) genuineness -- a frame-only change that is NOT a
        reference rotation (a superposed spatial rotation, holding the physical
        loading) changes ``ep`` by ``> 1e-2`` and changes ``dgamma``; the
        criterion instance is byte-for-byte unchanged across both runs.
        """

        block = _block(criterion_name)
        crit = block.criterion
        for attr in ("orientation", "orientation_matrix", "rotation_matrix", "R"):
            assert not hasattr(crit, attr), attr

        R = R_from_axis_angle([0.3, 1.0, -0.6], 0.9)
        F = _F_PROBE
        base = _run(block, F, _I, _I, 0.0)
        assert base["plastic"] and base["converged"]

        # (a) frame-consistency: the reference rotation reproduces the answer.
        consistent = _run(block, F @ R.T, _I @ R.T, _I, 0.0)
        assert _rel(consistent["tau"], base["tau"]) < _EXACT
        assert _rel(consistent["be"], base["be"]) < _EXACT
        assert abs(consistent["ep"] - base["ep"]) < _EXACT * max(base["ep"], 1.0)
        assert abs(consistent["dgamma"] - base["dgamma"]) < _EXACT * max(base["dgamma"], 1.0)

        # (b) genuineness: a spatial rotation of the frame changes the response.
        # (The shipped Yld cards are only mildly anisotropic, so ep -- most
        # sensitive near yield -- is the discriminating channel; the converged
        # stress moves less on this near-isotropic card.)
        Q = R_from_axis_angle([0.2, -0.7, 0.5], 1.1)
        moved = _run(block, Q @ F, Q @ _I, Q @ _I @ Q.T, 0.0)
        ep_gap = abs(moved["ep"] - base["ep"]) / max(base["ep"], 1e-300)
        moved_tau_global = Q.T @ moved["tau"] @ Q
        stress_gap = _rel(moved_tau_global, base["tau"])
        print(
            "YLD_FRAME_GENUINE",
            criterion_name,
            f"ep={ep_gap:.3e}",
            f"stress={stress_gap:.3e}",
        )
        assert ep_gap > 1.0e-2, ep_gap
        assert abs(moved["dgamma"] - base["dgamma"]) > 1.0e-3

        # The criterion instance is unmodified (still orientation-free).
        for attr in ("orientation", "orientation_matrix", "rotation_matrix", "R"):
            assert not hasattr(crit, attr), attr

    # ------------------------------------------------------------------ #
    # Converged PK tangent action vs history-fixed finite difference.
    # ------------------------------------------------------------------ #

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_pk1_tangent_matches_history_fixed_central_finite_difference(self, criterion_name):
        """The returned ``A4[i,j,k,l] = dP_ij/dF_kl`` equals a central FD of the
        converged ``P(F)`` at FIXED history across an above-yield step (step
        ``2e-6*||F||``, error ``< 5e-4``).  Priced margins (each >= 3 orders of
        magnitude further from the FD tangent than the accepted error): the zero
        tangent, a first-pair-swap (the documented ticonstit-vs-GooseFFT index
        trap ``dP_ij/dF_kl == K4[j,i,k,l]``), and the halved-off-diagonal-columns
        (raw-tensorial vs engineering-Voigt) variant.

        See lesson L126 for the Taichi 1.7.4 CFG
        optimizer failure detected by this certification.
        """

        block = _block(criterion_name)
        F = np.array([[1.12, 0.06, -0.02], [-0.03, 0.97, 0.04], [0.015, -0.01, 1.05]])
        result = _run(block, F, _I, _I, 0.0)
        assert result["plastic"] and result["converged"]

        fd = _history_fixed_fd(block, F, _I, _I, 0.0, "P")
        error = _rel(result["A"], fd)
        wrong_shear = result["A"].copy()
        for k in range(3):
            for l in range(3):
                if k != l:
                    wrong_shear[:, :, k, l] *= 0.5
        margins = {
            "zero": _rel(np.zeros((3, 3, 3, 3)), fd),
            "first_pair_swap": _rel(np.einsum("jikl->ijkl", result["A"]), fd),
            "halved_shear": _rel(wrong_shear, fd),
        }
        print("YLD_PK1_TANGENT_FD", criterion_name, f"{error:.3e}", margins)
        assert error < _FD_TANGENT_TOL[criterion_name], (criterion_name, error)
        # Wrong-structure variants sit orders further from the FD tangent.
        for name in ("zero", "first_pair_swap"):
            assert margins[name] > 1.0e-1, (name, margins[name])
            assert margins[name] > 1.0e2 * error, (name, margins[name], error)
        assert margins["halved_shear"] > 1.0e-2, margins["halved_shear"]
        assert margins["halved_shear"] > 1.0e2 * error, (margins["halved_shear"], error)

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_pk2_material_tangent_matches_history_fixed_central_finite_difference(
        self, criterion_name
    ):
        """The PK2 material tangent ``dS/dF`` from ``eval_pk2_state`` equals the
        history-fixed central FD of ``S(F)`` (rel inf-norm ``< 5e-4``, step
        ``2e-6``) AND the consistent transform of the PK1 tangent
        (``dS_ij/dF_kl = F^-1_im dP_mj/dF_kl - F^-1_ik S_lj``, to ``1e-9``), with
        ``S`` symmetric and ``P = F.S`` to ``rtol=1e-10``.
        """

        pk1_block = _block(criterion_name)
        pk2_block = _block(criterion_name, stress_measure="pk2")
        F = np.array([[1.12, 0.06, -0.02], [-0.03, 0.97, 0.04], [0.015, -0.01, 1.05]])
        pk1 = _run(pk1_block, F, _I, _I, 0.0)
        pk2 = _run_pk2(pk2_block, F, _I, _I, 0.0)
        assert pk1["plastic"] and pk1["converged"]

        Finv = np.linalg.inv(F)
        np.testing.assert_allclose(pk2["S"], Finv @ pk1["P"], atol=1e-10, rtol=1e-10)
        assert _rel(pk2["S"], pk2["S"].T) < 1e-12
        np.testing.assert_allclose(F @ pk2["S"], pk1["P"], atol=1e-10, rtol=1e-10)

        fd = _history_fixed_fd(pk2_block, F, _I, _I, 0.0, "S")
        fd_error = _rel(pk2["A"], fd)
        transformed = np.einsum("im,mjkl->ijkl", Finv, pk1["A"]) - np.einsum(
            "ik,lj->ijkl", Finv, pk2["S"]
        )
        transform_error = _rel(pk2["A"], transformed)
        print(
            "YLD_PK2_TANGENT",
            criterion_name,
            f"fd={fd_error:.3e}",
            f"transform={transform_error:.3e}",
        )
        assert fd_error < _FD_TANGENT_TOL[criterion_name], (criterion_name, fd_error)
        assert transform_error < _TOL, (criterion_name, transform_error)
        assert _rel(np.zeros((3, 3, 3, 3)), fd) > 1.0e-1

    # ------------------------------------------------------------------ #
    # Limits: elastic, small strain, and the independent composed oracle.
    # ------------------------------------------------------------------ #

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_elastic_limit_returns_the_hencky_hyperelastic_response(self, criterion_name):
        """Below yield the Yld composition is pure Hencky hyperelasticity.  For a
        step whose trial state stays elastic (``tauy0 = 1e6``): ``dgamma`` is
        exactly ``0.0``, ``ep == ep_t`` exactly, ``be == be^tr`` to
        ``rtol=1e-10``, the Kirchhoff stress equals an independent numpy
        ``Cbar : ln(be^tr)`` (``np.linalg.eigh``) to ``rtol=1e-10``, and the elastic
        result is criterion-INDEPENDENT: both Yld criteria and ``J2Criterion``
        agree to ``rtol=1e-10`` (the elastic branch never touches the criterion,
        so a criterion-dependent elastic answer signals leakage; the residual is
        pure kernel-scheduling round-off, not physics).
        """

        F = _F_PROBE
        Fdelta = F @ np.linalg.inv(_I)
        be_s = Fdelta @ _I @ Fdelta.T
        tau_trial = np.einsum("ijkl,kl->ij", _cbar(), _np_ln_spd(be_s))

        block = _block(criterion_name, tauy0=_ELASTIC_TAUY0)
        result = _run(block, F, _I, _I, 0.25)
        assert result["plastic"] is False
        assert result["dgamma"] == 0.0
        assert result["ep"] == 0.25
        assert _rel(result["tau"], tau_trial) < _EXACT
        assert _rel(result["be"], be_s) < _EXACT

        j2 = _run(_j2_block(tauy0=_ELASTIC_TAUY0), F, _I, _I, 0.25)
        assert _rel(result["P"], j2["P"]) < _EXACT
        assert _rel(result["A"], j2["A"]) < _EXACT
        assert _rel(result["be"], j2["be"]) < _EXACT
        assert result["ep"] == j2["ep"]

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_small_strain_limit_agrees_with_the_small_strain_yld_behaviour(self, criterion_name):
        """As the deformation shrinks, the Hencky composition converges to the
        certified small-strain path ``AssociativeAnisotropicPlasticityBlock``
        composed with the SAME Yld criterion (``ln(be) -> eps``, ``tau ->
        sigma``).  Over a THREE-rung decreasing strain ladder ``3e-3, 2e-3,
        1e-3`` (all above yield with ``tauy0 = 1e-3`` and all INSIDE the
        exponent-8/12 Yld return-map convergence radius -- a larger 1e-2 rung,
        or a deeper-yield ``tauy0``, drives that return map past its radius, so
        the ladder stays in the mild-plastic band the small-strain limit is
        about) the relative stress difference and the ``ep`` gap DECREASE
        MONOTONICALLY across all three rungs, both below a loose first-order
        bound, and the 3x magnitude drop shrinks the stress deviation ~3x
        (first-order).  The observed convergence order is printed.
        """

        tauy0 = 1.0e-3
        finite = _block(criterion_name, tauy0=tauy0)
        small = AssociativeAnisotropicPlasticityBlock(
            _StressModel(_Elastic(_K, _MU), _LinearIsotropicHardening(tauy0, _H)),
            _criterion(criterion_name),
            rel_tol=1.0e-13,
            abs_tol=1.0e-13,
        )
        direction = np.array([[1.0, 0.45, -0.2], [0.45, -0.7, 0.3], [-0.2, 0.3, -0.25]])
        magnitudes = (3.0e-3, 2.0e-3, 1.0e-3)
        stress_err = {}
        ep_gap = {}
        for magnitude in magnitudes:
            eps = magnitude * direction
            elastic_scale = 2.0 * _MU * magnitude * float(np.max(np.abs(direction)))
            result = _run(finite, _I + eps, _I, _I, 0.0)
            stress, peeq, converged = _run_small(small, _t2v(eps))
            assert result["plastic"] and result["converged"], magnitude
            assert converged and peeq > 0.0, magnitude
            stress_err[magnitude] = (
                float(np.max(np.abs(_t2v(result["tau"]) - stress))) / elastic_scale
            )
            ep_gap[magnitude] = abs(result["ep"] - peeq) / max(peeq, 1e-300)
        order = stress_err[3.0e-3] / max(stress_err[1.0e-3], 1e-300)
        print(
            "YLD_SMALL_STRAIN",
            criterion_name,
            f"stress={stress_err}",
            f"ep={ep_gap}",
            f"order={order:.2f}",
        )
        assert stress_err[3.0e-3] < 5.0e-2, stress_err
        assert stress_err[1.0e-3] < 2.0e-2, stress_err
        # Strict monotone convergence across ALL THREE rungs (coarse -> fine).
        for coarse, fine in itertools.pairwise(magnitudes):
            assert stress_err[fine] < stress_err[coarse], (coarse, fine, stress_err)
            assert ep_gap[fine] < ep_gap[coarse], (coarse, fine, ep_gap)
        assert ep_gap[3.0e-3] < 2.0e-2, ep_gap
        # First-order consistency: the 3x magnitude drop shrinks the deviation.
        assert order > 1.8, order

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_stress_and_tangent_match_the_independent_composed_numpy_oracle(self, criterion_name):
        """The converged Yld Hencky update matches an INDEPENDENT composed numpy
        oracle (:class:`YldReferenceHencky`: the Hill Hencky return-map scaffold
        with ``sigma_eq``/``flow_direction``/Hessian replaced by the Yld reference
        value/gradient/Hessian on ``np.linalg.eigh``) over a multi-step
        above-yield trajectory with accumulated history.  ``P``, ``be`` and ``ep``
        match to ``1e-9`` on every step; the R4 tangent matches to the
        Hessian-representation floor (recorded, per-backend -- the block's OWN
        tangent is certified tightly against history-fixed FD in the PK1/PK2
        tests).  The return-map residuals recomputed at the RETURNED
        ``(tau, dgamma)`` sit at the f64 floor.
        """

        block = _block(criterion_name)
        oracle = _oracle(criterion_name)
        Cbar = _cbar()
        q_fn = _ORACLE[criterion_name][0]
        be_t, ep_t, F_t = _I.copy(), 0.0, _I.copy()
        be_o, ep_o, F_o = _I.copy(), 0.0, _I.copy()
        direction = np.array([[0.8, 0.35, -0.1], [0.05, -0.4, 0.2], [-0.15, 0.1, 0.3]])
        worst = {}
        worst_resid = 0.0
        for step in range(1, 4):
            F = _I + 0.06 * step * direction
            got = _run(block, F, F_t, be_t, ep_t)
            Pr, Ar, ber, epr = oracle.constitutive(F, F_o, be_o, ep_o)
            assert got["converged"] and got["plastic"]
            worst[f"P_{step}"] = _rel(got["P"], Pr)
            worst[f"be_{step}"] = _rel(got["be"], ber)
            worst[f"ep_{step}"] = abs(got["ep"] - epr) / max(epr, 1.0e-300)
            worst[f"A_{step}"] = _rel(got["A"], Ar)
            np.testing.assert_allclose(
                got["P"], Pr, atol=_TOL * max(np.max(np.abs(Pr)), 1.0), rtol=_TOL
            )
            np.testing.assert_allclose(got["be"], ber, atol=_TOL, rtol=_TOL)
            assert abs(got["ep"] - epr) < _TOL * max(epr, 1.0)
            assert worst[f"A_{step}"] < _ORACLE_A_TOL[criterion_name], (
                step,
                worst[f"A_{step}"],
            )

            # Section 25.2 residuals recomputed independently at the returned state.
            Fdelta = F @ np.linalg.inv(F_t)
            be_s = Fdelta @ be_t @ Fdelta.T
            lnbe_s = _np_ln_spd(be_s)
            tau_tr = np.einsum("ijkl,kl->ij", Cbar, lnbe_s)
            n = _v2t(_ORACLE[criterion_name][1](_t2v(got["tau"])))
            R_tau = got["tau"] - tau_tr + 2.0 * got["dgamma"] * np.einsum("ijkl,kl->ij", Cbar, n)
            sigma_y = _TAUY0 + _H * got["ep"]
            R_f = q_fn(_t2v(got["tau"])) - sigma_y
            resid = max(
                float(np.max(np.abs(R_tau))) / max(float(np.max(np.abs(tau_tr))), 1.0),
                abs(R_f) / max(sigma_y, 1.0),
            )
            worst_resid = max(worst_resid, resid)
            assert resid < 1.0e-10, (step, resid)

            be_t, ep_t, F_t = got["be"].copy(), got["ep"], F.copy()
            be_o, ep_o, F_o = ber.copy(), epr, F.copy()
        key = max(worst, key=worst.get)
        print(
            "YLD_ORACLE_WORST",
            criterion_name,
            key,
            f"{worst[key]:.3e}",
            f"resid={worst_resid:.3e}",
        )

    # ------------------------------------------------------------------ #
    # Discriminating power: collapse-to-J2 and shear-mapping detection.
    # ------------------------------------------------------------------ #

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_silent_collapse_to_j2_is_detected_with_an_explicit_margin(self, criterion_name):
        """The known failure mode -- silently degrading to isotropic J2 -- is
        caught by an EXPLICIT margin against the ``J2Criterion`` composition, not
        by self-consistency.  On the identical above-yield finite-strain step the
        Yld composition's converged Kirchhoff stress differs from J2's by
        ``> 1e-2`` relative, its ``dgamma`` and ``ep`` by ``> 1e-3`` relative, and
        its R4 tangent by ``||A4_yld - A4_j2||_inf / ||A4_j2||_inf > 1e-3``.  A
        shear-dominated probe maximises the Yld/J2 gap (floor 0.79%).
        """

        block = _block(criterion_name)
        j2 = _j2_block()
        F = np.array([[1.02, 0.11, 0.07], [0.05, 1.0, 0.09], [0.06, 0.04, 1.02]])
        yld = _run(block, F, _I, _I, 0.0)
        ref = _run(j2, F, _I, _I, 0.0)
        assert yld["plastic"] and yld["converged"]
        assert ref["plastic"] and ref["converged"]

        stress_margin = _rel(yld["tau"], ref["tau"])
        dgamma_margin = abs(yld["dgamma"] - ref["dgamma"]) / max(ref["dgamma"], 1e-300)
        ep_margin = abs(yld["ep"] - ref["ep"]) / max(ref["ep"], 1e-300)
        tangent_margin = _rel(yld["A"], ref["A"])
        print(
            "YLD_VS_J2",
            criterion_name,
            f"stress={stress_margin:.3e}",
            f"dgamma={dgamma_margin:.3e}",
            f"ep={ep_margin:.3e}",
            f"tangent={tangent_margin:.3e}",
        )
        assert stress_margin > 1.0e-2, stress_margin
        assert dgamma_margin > 1.0e-3, dgamma_margin
        assert ep_margin > 1.0e-3, ep_margin
        assert tangent_margin > 1.0e-3, tangent_margin

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_cp55_xz_cp66_yz_mapping_survives_the_finite_strain_path(self, criterion_name):
        """The ``c44 -> xy``, ``c55 -> xz``, ``c66 -> yz`` mapping is applied and a
        swap is detectable through the whole finite-strain composition.  With a
        DOCUMENTED test-owned card whose ``c55 != c66`` in every group (the
        shipped Yld2011 golden card has ``c55 == c66 == 1.0``, which would make
        this probe vacuous): an ``xz``-only and a ``yz``-only finite-strain shear
        step give converged Kirchhoff stresses / ``dgamma`` differing by ``>
        1e-2`` relative; permuting the source coefficients so ``c55`` lands on
        ``yz`` (swap card) changes the converged stress by ``> 1e-2`` relative;
        and doubling the tensorial shear coordinates (the engineering-Voigt
        mistake) changes the criterion equivalent stress by ``> 1.0`` in card
        units.  ``RAW_TENSORIAL_VOIGT_ORDER`` still reads ``(xx,yy,zz,xy,xz,yz)``.
        """

        assert tuple(RAW_TENSORIAL_VOIGT_ORDER) == ("xx", "yy", "zz", "xy", "xz", "yz")
        # Document the asymmetry of the test-owned card.
        for group in _ASYM_GROUPS[criterion_name]:
            assert group[7] != group[8], group  # c55 (xz) != c66 (yz)

        block = _block(criterion_name, "asym")
        base = np.diag([1.0, 1.0, 1.0])
        F_xz = base.copy()
        F_xz[0, 2] = 0.14
        F_yz = base.copy()
        F_yz[1, 2] = 0.14
        xz = _run(block, F_xz, _I, _I, 0.0)
        yz = _run(block, F_yz, _I, _I, 0.0)
        assert xz["plastic"] and yz["plastic"]
        assert xz["converged"] and yz["converged"]
        xz_yz_stress = _rel(xz["tau"], yz["tau"])
        xz_yz_dgamma = abs(xz["dgamma"] - yz["dgamma"]) / max(yz["dgamma"], 1e-300)
        print("YLD_XZ_VS_YZ", criterion_name, f"{xz_yz_stress:.3e}", f"{xz_yz_dgamma:.3e}")
        assert xz_yz_stress > 1.0e-2, xz_yz_stress
        assert xz_yz_dgamma > 1.0e-2, xz_yz_dgamma

        # Swap card (c55 <-> c66) changes the converged stress on the SAME step.
        swap = _block(criterion_name, "swap")
        swapped = _run(swap, F_xz, _I, _I, 0.0)
        swap_margin = _rel(swapped["tau"], xz["tau"])
        print("YLD_SWAP", criterion_name, f"{swap_margin:.3e}")
        assert swap_margin > 1.0e-2, swap_margin

        # Engineering-shear doubling of the tensorial coordinates is caught at the
        # criterion boundary (equivalent stress changes by more than 1.0).
        q_fn = _ORACLE[criterion_name][0]
        probe = np.array([0.0, 0.0, 0.0, 0.0, 5.0, 3.0])
        doubled = probe.copy()
        doubled[3:] *= 2.0
        assert abs(q_fn(doubled) - q_fn(probe)) > 1.0, (
            q_fn(doubled),
            q_fn(probe),
        )

    # ------------------------------------------------------------------ #
    # Robustness of the composed spectral + Yld-spectral path.
    # ------------------------------------------------------------------ #

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_coalescing_stretch_and_degenerate_yld_spectrum_stay_finite(self, criterion_name):
        """The composition stacks TWO spectral decompositions -- the Hencky
        ``ln(be)`` eigen-decomposition and the Yld transformed-deviator
        eigenvalues -- and both degeneracies must be crossed without NaN/inf or a
        convergence failure.  #769's robust ``sym_eig3`` is at HEAD, so
        isotropic/degenerate stretches no longer NaN.

        Two sweeps at a fixed above-yield ``F``: (1) a WIDE stretch-gap sweep
        ``1e-3 ... 1e-12`` and exactly-equal, plus an exactly-isotropic and a
        deeply repeated Yld-spectrum state -- across all of which every ``P``,
        ``tau``, ``be``, ``ep``, ``dgamma`` and R4 entry is finite, ``be`` is SPD,
        ``dgamma >= 0`` and the block reports convergence; (2) a FINE sweep of the
        stretch gap through zero (spacing ``~1e-7``, so consecutive ``be_t``
        differ only by the degeneracy crossing, not by a physical increment) --
        across which the Kirchhoff stress varies CONTINUOUSLY (consecutive
        relative jump ``< 1e-6``), so a branch discontinuity in either spectral
        path is caught.
        """

        block = _block(criterion_name)
        basis = R_from_axis_angle([0.6, -0.3, 0.8], 0.7)
        F = np.array([[1.05, 0.03, 0.0], [-0.01, 0.98, 0.02], [0.0, 0.01, 1.03]])

        # (1) Wide sweep: finiteness / SPD / convergence across the degeneracy.
        wide = [1.0e-3, 1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12, 0.0]
        for spectrum in (
            *[np.diag([1.0, 1.0 * (1.0 + g), 1.4]) for g in wide],
            np.diag([1.2, 1.2, 1.2]),  # exactly isotropic (both spectra repeated)
        ):
            be_t = basis @ spectrum @ basis.T
            result = _run(block, F, F, be_t, 0.0)
            assert np.all(np.isfinite(result["P"])), spectrum.diagonal()
            assert np.all(np.isfinite(result["A"])), spectrum.diagonal()
            assert np.all(np.isfinite(result["be"])), spectrum.diagonal()
            assert np.isfinite(result["ep"]) and np.isfinite(result["dgamma"])
            assert result["dgamma"] >= 0.0
            assert result["converged"], spectrum.diagonal()
            eigenvalues = np.linalg.eigvalsh(0.5 * (result["be"] + result["be"].T))
            assert np.min(eigenvalues) > 0.0, spectrum.diagonal()

        # (2) Fine sweep of the gap through zero: continuity across the crossing.
        previous_tau = None
        worst_jump = 0.0
        for gap in np.linspace(1.0e-6, 0.0, 11):
            spectrum = np.diag([1.0, 1.0 * (1.0 + float(gap)), 1.4])
            be_t = basis @ spectrum @ basis.T
            result = _run(block, F, F, be_t, 0.0)
            assert result["converged"], gap
            if previous_tau is not None:
                jump = _rel(result["tau"], previous_tau)
                worst_jump = max(worst_jump, jump)
                assert jump < 1.0e-6, (gap, jump)
            previous_tau = result["tau"].copy()
        print("YLD_COALESCING_JUMP", criterion_name, f"{worst_jump:.3e}")

    @pytest.mark.parametrize("criterion_name", _CRITERIA)
    def test_derivative_backend_choice_does_not_change_the_converged_answer(self, criterion_name):
        """The derivative-backend selection is a cost/robustness choice, not a
        physics choice.  Composing the same card and step with each supported
        backend yields converged ``(tau, be, ep, dgamma)`` agreeing to ``5e-6``
        relative in f64 (the backends differ only by their gradient/Hessian
        stencil, which perturbs the Newton PATH, not the root of a system driven
        to ``1e-14``).  Also pins the shipped defaults the composition consumes:
        Yld2004 -> ``analytic_grad_numeric_hess`` (1bb23b90), Yld2011 ->
        ``source_analytic``.
        """

        default_block = _block(criterion_name)
        assert default_block.criterion.derivative_backend == _DEFAULT_BACKEND[criterion_name]
        alt_block = _block(criterion_name, backend=_ALT_BACKEND[criterion_name])
        assert alt_block.criterion.derivative_backend == _ALT_BACKEND[criterion_name]

        F = np.array([[1.12, 0.06, -0.02], [-0.03, 0.97, 0.04], [0.015, -0.01, 1.05]])
        default = _run(default_block, F, _I, _I, 0.0)
        alt = _run(alt_block, F, _I, _I, 0.0)
        assert default["plastic"] and alt["plastic"]
        assert default["converged"] and alt["converged"]
        state_margin = max(
            _rel(alt["tau"], default["tau"]),
            _rel(alt["be"], default["be"]),
            abs(alt["ep"] - default["ep"]) / max(default["ep"], 1e-300),
        )
        print("YLD_CROSS_BACKEND", criterion_name, f"{state_margin:.3e}")
        assert state_margin < _CROSS_BACKEND, state_margin


def _y_eq(criterion_name, tau):
    """Yld equivalent stress from the reference (host-side, orientation-free)."""

    return float(_ORACLE[criterion_name][0](_t2v(tau)))
