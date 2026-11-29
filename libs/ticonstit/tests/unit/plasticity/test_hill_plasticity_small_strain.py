"""Small-strain HillPlasticity against the numpy ``HillReference`` oracle and the J2 limit.

Isotropic Hill coefficients reduce exactly to J2 radial return; oriented anisotropic
coefficients match the oracle in stress, multiplier and consistent tangent, and the
global-frame model equals the rotated material-frame model.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.aniso_sym_ref import HillReference, R_from_axis_angle

from ticonstit.Stress_models.HillPlasticity import HillPlasticity

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_TOL = 1e-10  # CPU-f64 oracle parity.
_FD_TOL = 1e-6  # central-difference consistent-tangent check.

# --- Material (deterministic — no RNG) ---
_E, _NU = 200.0e3, 0.3
_MU = _E / (2.0 * (1.0 + _NU))
_LAM = _E * _NU / ((1.0 + _NU) * (1.0 - 2.0 * _NU))
_SIG0, _H = 250.0, 1000.0  # linear isotropic hardening R(p) = σ0 + H p

# Isotropic (J2) Hill coefficients and a genuinely anisotropic set.
_J2_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
_ANISO_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)

# Two orientations + identity for the J2 baseline.
_R1 = R_from_axis_angle([0.3, 1.0, -0.6], 0.9)
_R2 = R_from_axis_angle([1.0, -2.0, 0.5], 0.7)

# >=3 deviatoric strain states driving genuine plastic flow.
_EPS_STATES = [
    np.array([[0.008, 0.002, 0.0], [0.002, -0.002, 0.001], [0.0, 0.001, -0.001]]),
    np.diag([0.01, -0.004, -0.004]),
    np.array([[0.003, 0.004, -0.002], [0.004, 0.001, 0.003], [-0.002, 0.003, -0.004]]),
]
# A clearly sub-yield (elastic) state for the elastic-branch route.
_EPS_ELASTIC = np.diag([2.0e-4, -6.0e-5, -6.0e-5])

_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _t2v(T):
    """Symmetric 3×3 -> raw Voigt-6 ``(00,11,22,01,02,12)`` (no doubling)."""
    return np.array([T[i, j] for (i, j) in _SYM])


def _v2t(v):
    T = np.zeros((3, 3))
    for a, (i, j) in enumerate(_SYM):
        T[i, j] = v[a]
        T[j, i] = v[a]
    return T


def _hardening(p):
    """numpy hardening callable for the oracle: R(p) = σ0 + H p, dR/dp = H."""
    return _SIG0 + _H * p, _H


class _Elastic:
    """Minimal isotropic elastic stand-in exposing ``mu`` / ``Lame``."""

    def __init__(self, mu, lam):
        self.mu = mu
        self.Lame = lam


@ti.data_oriented
class _LinearHardening:
    """Linear isotropic hardening ``R(p) = σ0 + H p`` matching ``_hardening``.

    Mirrors the ``PlasticityModels`` ``get_R`` / ``get_dR`` contract (the Hill
    model reuses any such hardening law for the flow stress)."""

    def __init__(self, sig0, H):
        self.sig0 = sig0
        self.H = H

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * (self.sig0 + self.H * peeq)

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * self.H


# ---------------------------------------------------------------------------
# Taichi fields + per-model kernel cache (allocated in the autouse fixture).
# ---------------------------------------------------------------------------
_eps_in: ti.Field
_sig_out: ti.Field
_p_out: ti.Field
_dlam_out: ti.Field
_plastic_out: ti.Field
_conv_out: ti.Field
_cep_out: ti.Field
_tok_out: ti.Field


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _eps_in, _sig_out, _p_out, _dlam_out, _plastic_out, _conv_out, _cep_out
    global _tok_out
    _eps_in = ti.Vector.field(6, ti.f64, shape=())
    _sig_out = ti.Vector.field(6, ti.f64, shape=())
    _p_out = ti.field(ti.f64, shape=())
    _dlam_out = ti.field(ti.f64, shape=())
    _plastic_out = ti.field(ti.i32, shape=())
    _conv_out = ti.field(ti.i32, shape=())
    _cep_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    _tok_out = ti.field(ti.i32, shape=())
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


_UPDATE_KERNELS: dict = {}
_TANGENT_KERNELS: dict = {}


def _update_kernel(model):
    """Cache one stress-update kernel per model instance (Taichi caches per
    closed-over ``model``)."""
    k = _UPDATE_KERNELS.get(id(model))
    if k is None:

        @ti.kernel
        def k():
            sg, pn, dl, pl, cv = model.stress_update(_eps_in[None], 0.0)
            _sig_out[None] = sg
            _p_out[None] = pn
            _dlam_out[None] = dl
            _plastic_out[None] = pl
            _conv_out[None] = cv

        _UPDATE_KERNELS[id(model)] = k
    return k


def _tangent_kernel(model):
    k = _TANGENT_KERNELS.get(id(model))
    if k is None:

        @ti.kernel
        def k():
            sg, pn, dl, pl, cv = model.stress_update(_eps_in[None], 0.0)
            # yield_scale defaults to 1.0 and must match the stress_update call.
            tangent, tangent_ok = model.consistent_tangent(sg, pn, dl, pl, cv)
            _cep_out[None] = tangent
            _tok_out[None] = tangent_ok

        _TANGENT_KERNELS[id(model)] = k
    return k


def _run_update(model, eps):
    _eps_in[None] = ti.Vector(_t2v(eps).tolist())
    _update_kernel(model)()
    return {
        "sigma": _v2t(_sig_out[None].to_numpy()),
        "sigma_v": _sig_out[None].to_numpy(),
        "p": float(_p_out[None]),
        "dlam": float(_dlam_out[None]),
        "plastic": int(_plastic_out[None]),
        "converged": int(_conv_out[None]),
    }


def _run_tangent(model, eps):
    _eps_in[None] = ti.Vector(_t2v(eps).tolist())
    _tangent_kernel(model)()
    # Every call drives a converged state, so the tangent status must be valid.
    assert int(_tok_out[None]) == 1
    return _cep_out[None].to_numpy()


def _fd_tangent(model, eps, h=1e-7):
    """Central-difference ``∂σ_raw/∂ε_raw`` (6×6) of the production return map.

    Perturbs each raw Voigt strain slot — the model's own input convention — so
    the result is directly comparable to ``consistent_tangent``'s 6×6."""
    e0 = _t2v(eps)
    C = np.zeros((6, 6))
    for b in range(6):
        ep = e0.copy()
        ep[b] += h
        em = e0.copy()
        em[b] -= h
        sp = _run_update(model, _v2t(ep))["sigma_v"]
        sm = _run_update(model, _v2t(em))["sigma_v"]
        C[:, b] = (sp - sm) / (2.0 * h)
    return C


# ===========================================================================


class TestHillPlasticitySmallStrain:
    def test_hill_reduction_to_j2_isotropic_coeffs(self):
        """Isotropic coefficients: von Mises metric, analytic J2 return and its tangent."""
        model = HillPlasticity(_Elastic(_MU, _LAM), _LinearHardening(_SIG0, _H), _J2_COEFFS)
        ref = HillReference(_LAM, _MU, _J2_COEFFS, _hardening)

        # (a) Hill metric == von Mises over random symmetric stresses.
        rng = np.random.default_rng(0)
        for _ in range(40):
            A = rng.standard_normal((3, 3))
            s = (A + A.T) / 2 + rng.standard_normal() * np.eye(3)
            sd = s - np.trace(s) / 3.0 * np.eye(3)
            vm = np.sqrt(1.5 * np.einsum("ij,ij->", sd, sd))
            assert ref.sigma_eq(s) == pytest.approx(vm, rel=_TOL, abs=_TOL)

        # (b) plastic return map == analytic J2 radial return.
        eps = _EPS_STATES[1]
        out = _run_update(model, eps)
        assert out["plastic"] == 1 and out["converged"] == 1
        sig_tr = 2.0 * _MU * eps + _LAM * np.trace(eps) * np.eye(3)
        sd = sig_tr - np.trace(sig_tr) / 3.0 * np.eye(3)
        q_tr = np.sqrt(1.5 * np.einsum("ij,ij->", sd, sd))
        dlam_an = (q_tr - _SIG0) / (3.0 * _MU + _H)
        assert out["dlam"] == pytest.approx(dlam_an, rel=_TOL)
        # consistency: σ_eq(σ) == R(p) at the solution
        assert ref.sigma_eq(out["sigma"]) == pytest.approx(_SIG0 + _H * out["p"], rel=_TOL)
        # stress matches the J2 oracle return map
        oref = ref.return_map(eps, 0.0)
        assert np.max(np.abs(out["sigma"] - oref["sigma"])) < _TOL * q_tr

        # (c) consistent tangent == FD of the J2 return map.
        cep = _run_tangent(model, eps)
        cep_fd = _fd_tangent(model, eps)
        assert np.max(np.abs(cep - cep_fd)) <= _FD_TOL * np.max(np.abs(cep_fd))
        # ...and equals the oracle's raw 6x6 implicit-differentiation tangent.
        assert oref["Cep"].shape == (6, 6)
        assert np.max(np.abs(cep - oref["Cep"])) <= _TOL * np.max(np.abs(oref["Cep"]))

        # Elastic below-yield branch: no plastic flow, tangent == elastic C.
        out_el = _run_update(model, _EPS_ELASTIC)
        assert out_el["plastic"] == 0 and out_el["dlam"] == 0.0
        cep_el = _run_tangent(model, _EPS_ELASTIC)
        # Elastic stress = C : eps; tangent maps a raw strain increment to it.
        sig_el_expected = 2.0 * _MU * _EPS_ELASTIC + _LAM * np.trace(_EPS_ELASTIC) * np.eye(3)
        assert np.max(np.abs(out_el["sigma"] - sig_el_expected)) < _TOL * _SIG0
        cep_el_fd = _fd_tangent(model, _EPS_ELASTIC)
        assert np.max(np.abs(cep_el - cep_el_fd)) <= _FD_TOL * np.max(np.abs(cep_el_fd))
        # Elastic-branch production tangent == oracle raw 6×6 elastic stiffness.
        oref_el = ref.return_map(_EPS_ELASTIC, 0.0)
        assert oref_el["plastic"] is False
        assert np.max(np.abs(cep_el - oref_el["Cep"])) <= _TOL * np.max(np.abs(oref_el["Cep"]))

    def test_oriented_anisotropic_yield_vs_reference(self):
        """Oriented anisotropic return map and tangent match the oracle and the rotated model."""
        # Material-frame model, orientation-independent (each instance compiles its kernels).
        model_mat = HillPlasticity(_Elastic(_MU, _LAM), _LinearHardening(_SIG0, _H), _ANISO_COEFFS)

        n_checked = 0
        for R in (_R1, _R2):
            model = HillPlasticity(
                _Elastic(_MU, _LAM), _LinearHardening(_SIG0, _H), _ANISO_COEFFS, R=R
            )
            ref = HillReference(_LAM, _MU, _ANISO_COEFFS, _hardening, R=R)

            for eps in _EPS_STATES:
                out = _run_update(model, eps)
                oref = ref.return_map(eps, 0.0)
                assert out["converged"] == 1
                assert out["plastic"] == int(oref["plastic"])
                # Oriented stress + plastic multiplier vs oracle.
                assert out["dlam"] == pytest.approx(oref["dlam"], rel=_TOL, abs=_TOL)
                scale = max(ref.sigma_eq(out["sigma"]), 1.0)
                assert np.max(np.abs(out["sigma"] - oref["sigma"])) < _TOL * scale

                # Consistent algorithmic tangent vs FD (transcription guard).
                cep = _run_tangent(model, eps)
                cep_fd = _fd_tangent(model, eps)
                assert np.max(np.abs(cep - cep_fd)) <= _FD_TOL * np.max(np.abs(cep_fd))
                # Production 7x7 solve vs oracle implicit differentiation, raw Voigt 6x6.
                assert oref["Cep"].shape == (6, 6)
                assert np.max(np.abs(cep - oref["Cep"])) <= _TOL * np.max(np.abs(oref["Cep"]))

                # Global response equals the rotated material-frame response.
                eps_mat = R.T @ eps @ R
                out_mat = _run_update(model_mat, eps_mat)
                sig_push = R @ out_mat["sigma"] @ R.T
                assert np.max(np.abs(out["sigma"] - sig_push)) < _TOL * scale

                n_checked += 1

        # >=2 orientations × >=3 strain states actually exercised.
        assert n_checked >= 6
