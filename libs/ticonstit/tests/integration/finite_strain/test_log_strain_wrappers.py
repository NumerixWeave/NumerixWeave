"""LogStrainJ2 and LogStrainHill: oracle parity, PK2/eval branches, diagnostics entries and construction guards."""

import gc
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row
from _helpers.taichi_runtime import init_cpu_f64_cfg_off

from ticonstit.bricks.behaviour_factory import build_finite_strain_behaviour
from ticonstit.bricks.hencky_anisotropic import CERT_FLOW_HISTORY, CERT_OK
from ticonstit.criteria import Hill48Criterion, J2Criterion
from ticonstit.LogStrainHill import (
    _FINITE_STRAIN_BEHAVIOUR_NAME,
    LogStrainHill,
    hill_P_tensor_np,
)
from ticonstit.LogStrainJ2 import LogStrainJ2, _LinearIsotropicHardening
from ticonstit.Mat_Obj_builder import build_hyperelastic_objects
from ticonstit.OrientedModel import OrientedModel


def _load_reference(name):
    """Load a ``libs/ticonstit/tests/_helpers`` oracle module by path.

    The private module name gives this file its own copy of the oracle.
    """

    path = Path(__file__).resolve().parents[2] / (
        {
            "_aniso_sym_ref": "_helpers/aniso_sym_ref.py",
            "_goose_fs_ref": "_helpers/goose_fs_ref.py",
        }.get(name, f"{name}.py")
    )
    spec = importlib.util.spec_from_file_location(f"_log_strain_wrappers_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_aniso_ref = _load_reference("_aniso_sym_ref")
HillReferenceHencky = _aniso_ref.HillReferenceHencky
R_from_axis_angle = _aniso_ref.R_from_axis_angle
rotate4 = _aniso_ref.rotate4
goose_logstrain_j2 = _load_reference("_goose_fs_ref").goose_logstrain_j2

# GooseFFT demo material.
_K = 0.833
_MU = 0.386
_H = 0.008
_TAUY0 = 0.006

# Isotropic (J2-limit) Hill coefficients and a genuinely anisotropic set.
_J2_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
_ANISO_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
_NEAR_J2_A = tuple(j2 + 1.0e-8 * (aniso - j2) for j2, aniso in zip(_J2_COEFFS, _ANISO_COEFFS))
_NEAR_J2_B = tuple(j2 + 1.0e-6 * (aniso - j2) for j2, aniso in zip(_J2_COEFFS, _ANISO_COEFFS))
# Orientation for the anisotropic oracle cross-check (A3 ≡ A2).
_R1 = R_from_axis_angle([0.3, 1.0, -0.6], 0.9)

_TOL = 1.0e-9
_EXACT_TOL = 1.0e-10
_A_TRAJ_TOL = 1.0e-8

_I = np.eye(3)
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

# Pa-scale card and the off-axis plastic state used by the diagnostics entries.
_HE_K = 175.0e9
_HE_MU = 80.0e9
_HE_H = 1.0e9
_HE_TAUY = 250.0e6
_F_OFF_AXIS = np.array(
    [[1.06, 0.03, 0.00], [0.00, 0.97, 0.02], [0.01, 0.00, 1.02]],
    dtype=np.float64,
)


def _triaxial_F(lam, seed):
    """Fully triaxial F with shear in ALL three planes
    (keeps ``sym_eig`` in its accurate, wide-gap regime)."""

    rng = np.random.default_rng(seed)
    F = np.diag([1.0 + lam, 1.0 - 0.6 * lam, 1.0 + 0.3 * lam]).astype(float)
    sh = rng.uniform(0.03, 0.09, size=3)
    F[0, 1] += sh[0]
    F[1, 2] += sh[1]
    F[0, 2] += sh[2]
    return F


def _pk2_Cv_from_pk1(A, P, F):
    """numpy twin of ``LogStrainHill.eval_pk2``'s pull-back: the PK1 tangent
    ``𝔸 = ∂P/∂F`` and stress ``P`` → the 6×6 Pattern-2 Voigt ``ℂ = ∂S/∂E``.

    Mirrors the wrapper's kernel algebra (``S = F⁻¹P``, ``G_ijkl = 𝔸_ijkl −
    δ_ik S_lj``, ``ℂ_MjlQ = F⁻¹_Mi F⁻¹_Qk G_ijkl``, then the minor-symmetric
    Pattern-2 projection ``r4_to_voigt6_minor_sym``) so the delegated PK2
    tangent is validated directly against the FD-validated PK1 tangent.

    The projection is deliberate: for Hill the pulled-back ℂ is NOT minor-
    symmetric in ``(l, Q)`` (the fixed spatial Hill metric is not objective), and
    a 6×6 ``dS = ℂ : dE`` can only carry the symmetric part. A one-triangle read
    injects the skew part against a symmetric ``dE`` and changes with the frame
    (three CUDA runs: 1.6-1.8 % on the assembled tangent).
    see lesson L500
    """

    Finv = np.linalg.inv(F)
    S = Finv @ P
    G = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    G[i, j, k, l] = A[i, j, k, l] - (1.0 if i == k else 0.0) * S[l, j]
    T = np.einsum("Mi,ijkl->Mjkl", Finv, G)
    Cmat = np.einsum("Qk,Mjkl->MjlQ", Finv, T)  # ℂ_MjlQ (rows (M,j), cols (l,Q))
    Csym = 0.25 * (
        Cmat
        + np.transpose(Cmat, (1, 0, 2, 3))
        + np.transpose(Cmat, (0, 1, 3, 2))
        + np.transpose(Cmat, (1, 0, 3, 2))
    )
    Cv = np.zeros((6, 6))
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, l) in enumerate(_VOIGT):
            Cv[a, b] = Csym[i, j, k, l] * (2.0 if k != l else 1.0)
    return Cv


def _voigt6_to_r4_np(M):
    """numpy twin of ``tensor_spectral.voigt6_to_r4``."""

    C = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, l) in enumerate(_VOIGT):
            weight = 1.0 if k == l else 2.0
            val = M[a, b] / weight
            C[i, j, k, l] = val
            C[j, i, k, l] = val
            C[i, j, l, k] = val
            C[j, i, l, k] = val
    return C


def _dPdF_goose(F, F_t, be_t, ep_t, K=_K, mu=_MU, H=_H, tauy0=_TAUY0):
    """Oracle ``(P, dP/dF, be, ep)`` in ticonstit layout ([j,i,k,l] swap)."""

    P, K4, be, ep = goose_logstrain_j2(F, F_t, be_t, ep_t, K, mu, H, tauy0)
    return P, np.einsum("jikl->ijkl", K4), be, ep


def _rel_inf(observed, expected):
    scale = max(float(np.max(np.abs(expected))), 1.0e-300)
    return float(np.max(np.abs(observed - expected)) / scale)


def _poison(label):
    """A collaborator that detonates while a kernel body is being traced."""

    def _boom(*_args, **_kwargs):
        raise AssertionError(f"route poison reached: {label}")

    return _boom


# --------------------------------------------------------------------------
# Device harness (allocated in the autouse fixture, after ti.init()).
# --------------------------------------------------------------------------
_F_in = None
_Ft_in = None
_bet_in = None
_ept_in = None
_P_out = None
_A_out = None
_be_out = None
_ep_out = None
_S_out = None
_Cv_out = None
_P_stress_out = None
_be_stress_out = None
_ep_stress_out = None

# Shared model instances, built after ti.init; each fresh instance costs a full
# kernel compile, so tests share this set.
_MODELS = {}


@pytest.fixture(scope="module", autouse=True)
def init_taichi(taichi_initialized, bit_identity_init_kwargs):
    init_cpu_f64_cfg_off(**bit_identity_init_kwargs)
    global _F_in, _Ft_in, _bet_in, _ept_in
    global _P_out, _A_out, _be_out, _ep_out, _S_out, _Cv_out
    global _P_stress_out, _be_stress_out, _ep_stress_out
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _Ft_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _bet_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _ept_in = ti.field(ti.f64, shape=())
    _P_out = ti.field(ti.f64, shape=(3, 3))
    _A_out = ti.field(ti.f64, shape=81)
    _be_out = ti.field(ti.f64, shape=(3, 3))
    _ep_out = ti.field(ti.f64, shape=())
    _S_out = ti.field(ti.f64, shape=(3, 3))
    _Cv_out = ti.field(ti.f64, shape=(6, 6))
    _P_stress_out = ti.field(ti.f64, shape=(3, 3))
    _be_stress_out = ti.field(ti.f64, shape=(3, 3))
    _ep_stress_out = ti.field(ti.f64, shape=())
    _MODELS["aniso_r1"] = LogStrainHill(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=_R1)
    _MODELS["aniso"] = LogStrainHill(_K, _MU, _H, _TAUY0, _ANISO_COEFFS)
    _MODELS["j2c"] = LogStrainHill(_K, _MU, _H, _TAUY0, _J2_COEFFS)
    _MODELS["near_j2_a"] = LogStrainHill(_K, _MU, _H, _TAUY0, _NEAR_J2_A)
    _MODELS["near_j2_b"] = LogStrainHill(_K, _MU, _H, _TAUY0, _NEAR_J2_B)
    _MODELS["j2c_h0"] = LogStrainHill(_K, _MU, 0.0, _TAUY0, _J2_COEFFS)
    _MODELS["aniso_r1_h0"] = LogStrainHill(_K, _MU, 0.0, _TAUY0, _ANISO_COEFFS, R=_R1)
    _MODELS["aniso_r1_pk2"] = LogStrainHill(
        _K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=_R1, stress_measure="pk2"
    )
    _MODELS["j2"] = LogStrainJ2(K=_K, mu=_MU, H=_H, tauy0=_TAUY0)
    _MODELS["j2_h0"] = LogStrainJ2(K=_K, mu=_MU, H=0.0, tauy0=_TAUY0)
    _MODELS["j2_pk2"] = LogStrainJ2(K=_K, mu=_MU, H=_H, tauy0=_TAUY0, stress_measure="pk2")
    yield
    _MODELS.clear()
    gc.collect()
    ti.reset()


_PK1_KERNELS = {}
_PK2_KERNELS = {}
_STRESS_KERNELS = {}


def _set_inputs(F, F_t, be_t, ep_t):
    _F_in[None] = F
    _Ft_in[None] = F_t
    _bet_in[None] = be_t
    _ept_in[None] = float(ep_t)


def _pk1_kernel(model, method_name):
    key = (id(model), method_name)
    kernel = _PK1_KERNELS.get(key)
    if kernel is None:
        method = getattr(model, method_name)

        @ti.kernel
        def kernel():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                P, dPdF, be, ep = method(_F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None])
                for i, j in ti.ndrange(3, 3):
                    _P_out[i, j] = P[i, j]
                    _be_out[i, j] = be[i, j]
                for n in range(81):
                    _A_out[n] = dPdF[n]
                _ep_out[None] = ep

        _PK1_KERNELS[key] = kernel
    return kernel


def _pk2_kernel(model, method_name):
    key = (id(model), method_name)
    kernel = _PK2_KERNELS.get(key)
    if kernel is None:
        method = getattr(model, method_name)

        @ti.kernel
        def kernel():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                S, Cv, be, ep = method(_F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None])
                for i, j in ti.ndrange(3, 3):
                    _S_out[i, j] = S[i, j]
                    _be_out[i, j] = be[i, j]
                for a, b in ti.ndrange(6, 6):
                    _Cv_out[a, b] = Cv[a, b]
                _ep_out[None] = ep

        _PK2_KERNELS[key] = kernel
    return kernel


def _run_pk1(model, F, F_t, be_t, ep_t, method_name="eval_pk1"):
    _set_inputs(F, F_t, be_t, ep_t)
    _pk1_kernel(model, method_name)()
    return {
        "P": _P_out.to_numpy(),
        "A": _A_out.to_numpy().reshape(3, 3, 3, 3),
        "be": _be_out.to_numpy(),
        "ep": float(_ep_out[None]),
    }


def _run_pk2(model, F, F_t, be_t, ep_t, method_name="eval_pk2"):
    _set_inputs(F, F_t, be_t, ep_t)
    _pk2_kernel(model, method_name)()
    return {
        "S": _S_out.to_numpy(),
        "Cv": _Cv_out.to_numpy(),
        "be": _be_out.to_numpy(),
        "ep": float(_ep_out[None]),
    }


def _stress_kernel(model):
    key = id(model)
    kernel = _STRESS_KERNELS.get(key)
    if kernel is None:
        behaviour = model._behaviour

        @ti.kernel
        def kernel():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                P, be, ep = behaviour.eval_pk1_stress(
                    _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None]
                )
                for i, j in ti.ndrange(3, 3):
                    _P_stress_out[i, j] = P[i, j]
                    _be_stress_out[i, j] = be[i, j]
                _ep_stress_out[None] = ep

        _STRESS_KERNELS[key] = kernel
    return kernel


def _run_stress(model, F, F_t, be_t, ep_t):
    _set_inputs(F, F_t, be_t, ep_t)
    _stress_kernel(model)()
    return {
        "P": _P_stress_out.to_numpy(),
        "be": _be_stress_out.to_numpy(),
        "ep": float(_ep_stress_out[None]),
    }


@ti.data_oriented
class _CriterionProbe:
    def __init__(self, criterion):
        self.crit = criterion
        self.q = ti.field(ti.f64, shape=())
        self.n = ti.Vector.field(6, ti.f64, shape=())
        self.h = ti.Matrix.field(6, 6, ti.f64, shape=())

    @ti.kernel
    def value(
        self, s0: ti.f64, s1: ti.f64, s2: ti.f64, s3: ti.f64, s4: ti.f64, s5: ti.f64
    ) -> ti.f64:
        sigma = ti.Vector([s0, s1, s2, s3, s4, s5], ti.f64)
        return self.crit.value(sigma, 0.0, criterion_row(self.crit))

    @ti.kernel
    def _state(self, s0: ti.f64, s1: ti.f64, s2: ti.f64, s3: ti.f64, s4: ti.f64, s5: ti.f64):
        sigma = ti.Vector([s0, s1, s2, s3, s4, s5], ti.f64)
        q, n, h, _q_p, _n_p = self.crit.value_grad_hess(sigma, 0.0, criterion_row(self.crit))
        self.q[None] = q
        self.n[None] = n
        self.h[None] = h

    def state(self, voigt):
        self._state(*(float(value) for value in voigt))
        return float(self.q[None]), self.n.to_numpy(), self.h.to_numpy()


def _independent_j2_state(stress):
    """Analytical raw-Voigt J2 value, tensor normal, and stress Hessian."""

    stress = np.asarray(stress, dtype=np.float64)
    metric = np.zeros((6, 6), dtype=np.float64)
    metric[:3, :3] = -0.5
    metric[range(3), range(3)] = 1.0
    metric[3:, 3:] = 1.5 * np.eye(3)
    work = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    metric_stress = metric @ stress
    q = float(np.sqrt(stress @ work @ metric_stress))
    normal = metric_stress / q
    hessian = (metric - np.outer(normal, work @ normal)) / q
    return q, normal, hessian


def _sigma_eq_ref(voigt, P_hill):
    """``sqrt(τ : P_hill : τ)`` from a raw Voigt-6 stress and the full 4-tensor."""

    tau = np.zeros((3, 3))
    for a, (i, j) in enumerate(_VOIGT):
        tau[i, j] = voigt[a]
        tau[j, i] = voigt[a]
    return float(np.sqrt(max(np.einsum("ij,ijkl,kl->", tau, P_hill, tau), 0.0)))


@pytest.fixture(scope="module")
def j2_diagnostics(init_taichi):
    """One kernel measuring every LogStrainJ2 diagnostics entry at one plastic state."""

    law = LogStrainJ2(K=_HE_K, mu=_HE_MU, H=_HE_H, tauy0=_HE_TAUY)
    S_full = ti.Matrix.field(3, 3, ti.f64, shape=())
    C_full = ti.Matrix.field(6, 6, ti.f64, shape=())
    S_flagless = ti.Matrix.field(3, 3, ti.f64, shape=())
    C_flagless = ti.Matrix.field(6, 6, ti.f64, shape=())
    S_tf = ti.Matrix.field(3, 3, ti.f64, shape=())
    be_full = ti.Matrix.field(3, 3, ti.f64, shape=())
    be_flagless = ti.Matrix.field(3, 3, ti.f64, shape=())
    ep_full = ti.field(ti.f64, shape=())
    flags = ti.field(ti.i32, shape=7)

    @ti.kernel
    def _run(F: ti.types.matrix(3, 3, ti.f64)):
        # One offloaded task: a top-level call of the block entry would split its inner loops
        # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
        for _ in range(1):
            I = ti.Matrix.identity(ti.f64, 3)
            Sf, Cf, bef, _epf = law.eval_pk2(F, I, I, 0.0)
            S_flagless[None] = Sf
            C_flagless[None] = Cf
            be_flagless[None] = bef
            S, C, be, ep, cv, pl = law.eval_pk2_diagnostics(F, I, I, 0.0)
            S_full[None] = S
            C_full[None] = C
            be_full[None] = be
            ep_full[None] = ep
            flags[0] = cv
            flags[1] = pl
            S2, _be2, _ep2, cv2, _pl2 = law.eval_pk2_stress_diagnostics(F, I, I, 0.0)
            S_tf[None] = S2
            flags[2] = cv2
            acc, _plc, rea, _met = law.certify_pk2_stress_diagnostics(F, I, I, 0.0, S, be, ep)
            flags[3] = acc
            flags[4] = rea
            # Same accepted stress, but a flow history that did not come from it.
            acc_t, _plt, rea_t, _met_t = law.certify_pk2_stress_diagnostics(
                F, I, I, 0.0, S, be * 1.05, ep
            )
            flags[5] = acc_t
            flags[6] = rea_t

    _run(_F_OFF_AXIS)
    f = flags.to_numpy()
    return {
        "S_full": S_full[None].to_numpy(),
        "C_full": C_full[None].to_numpy(),
        "S_flagless": S_flagless[None].to_numpy(),
        "C_flagless": C_flagless[None].to_numpy(),
        "be_full": be_full[None].to_numpy(),
        "be_flagless": be_flagless[None].to_numpy(),
        "S_tf": S_tf[None].to_numpy(),
        "ep": float(ep_full[None]),
        "converged": int(f[0]),
        "plastic": int(f[1]),
        "converged_tf": int(f[2]),
        "accepted": int(f[3]),
        "reason": int(f[4]),
        "tampered_accepted": int(f[5]),
        "tampered_reason": int(f[6]),
    }


class TestLogStrainJ2:
    def test_pk1_trajectory_matches_goose_oracle(self):
        lams = [0.04, 0.07, 0.10, 0.13]
        Fs = [_triaxial_F(lam, seed=100 + i) for i, lam in enumerate(lams)]

        be_t, ep_t, F_t = _I.copy(), 0.0, _I.copy()
        be_g_t, ep_g_t, F_g_t = _I.copy(), 0.0, _I.copy()
        yielded_any = False
        for step, F in enumerate(Fs):
            got = _run_pk1(_MODELS["j2"], F, F_t, be_t, ep_t)
            P_g, dPdF_g, be_g, ep_g = _dPdF_goose(F, F_g_t, be_g_t, ep_g_t)

            np.testing.assert_allclose(
                got["P"],
                P_g,
                atol=_EXACT_TOL,
                rtol=_EXACT_TOL,
                err_msg=f"P mismatch at step {step}",
            )
            np.testing.assert_allclose(
                got["be"],
                be_g,
                atol=_EXACT_TOL,
                rtol=_EXACT_TOL,
                err_msg=f"be mismatch at step {step}",
            )
            assert got["ep"] == pytest.approx(ep_g, abs=_EXACT_TOL, rel=_EXACT_TOL)
            a_tol = _EXACT_TOL if step == 0 else _A_TRAJ_TOL
            np.testing.assert_allclose(
                got["A"],
                dPdF_g,
                atol=a_tol,
                rtol=a_tol,
                err_msg=f"A mismatch at step {step}",
            )
            if ep_g > ep_g_t + 1e-12:
                yielded_any = True
            F_t, be_t, ep_t = F.copy(), got["be"].copy(), float(got["ep"])
            F_g_t, be_g_t, ep_g_t = F.copy(), be_g.copy(), float(ep_g)

        assert yielded_any, "trajectory never yielded — pick larger strain steps"

    def test_pk2_measure_and_static_eval_branch(self):
        assert _MODELS["j2_pk2"].is_pk1 is False
        assert _MODELS["j2_pk2"].stress_measure == "pk2"

        F = _triaxial_F(0.13, seed=7)
        pk1 = _run_pk1(_MODELS["j2"], F, _I, _I, 0.0)
        assert pk1["ep"] > 1e-6, "step must be above yield for the PK2 check"
        pk2 = _run_pk2(_MODELS["j2_pk2"], F, _I, _I, 0.0)

        assert pk2["Cv"].shape == (6, 6)
        Finv = np.linalg.inv(F)
        np.testing.assert_allclose(pk2["S"], Finv @ pk1["P"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(pk2["S"], pk2["S"].T, atol=1e-12)
        assert pk2["ep"] == pytest.approx(pk1["ep"], abs=1e-12)

        # Round-trip: reconstruct 𝔸' from the 6x6 Voigt tangent and compare to the
        # golden PK1 ∂P/∂F — ties C=∂S/∂E back to the FD-validated PK1 tangent.
        C4 = _voigt6_to_r4_np(pk2["Cv"])
        A_rt = np.einsum("iM,kQ,MjlQ->ijkl", F, F, C4)
        for ii in range(3):
            for ll in range(3):
                for jj in range(3):
                    A_rt[ii, jj, ii, ll] += pk2["S"][ll, jj]
        np.testing.assert_allclose(A_rt, pk1["A"], atol=_EXACT_TOL, rtol=_EXACT_TOL)

        # ``eval`` static branch: the PK1 instance's eval == its eval_pk1 (R4
        # tangent); the PK2 instance's eval == its eval_pk2 (6x6 tangent).
        eval_pk1 = _run_pk1(_MODELS["j2"], F, _I, _I, 0.0, method_name="eval")
        np.testing.assert_array_equal(eval_pk1["A"], pk1["A"])
        np.testing.assert_array_equal(eval_pk1["P"], pk1["P"])
        eval_pk2 = _run_pk2(_MODELS["j2_pk2"], F, _I, _I, 0.0, method_name="eval")
        np.testing.assert_array_equal(eval_pk2["Cv"], pk2["Cv"])
        np.testing.assert_array_equal(eval_pk2["S"], pk2["S"])

    def test_constructor_rejects_invalid_parameters_and_oriented_wrapping(self):
        with pytest.raises(ValueError, match=r"^K must be positive.$"):
            LogStrainJ2(K=0.0, mu=_MU, H=_H, tauy0=_TAUY0)
        with pytest.raises(ValueError, match=r"^mu must be positive.$"):
            LogStrainJ2(K=_K, mu=-1.0, H=_H, tauy0=_TAUY0)
        with pytest.raises(ValueError, match=r"^H must be non-negative.$"):
            LogStrainJ2(K=_K, mu=_MU, H=-1e-9, tauy0=_TAUY0)
        with pytest.raises(ValueError, match=r"^tauy0 must be positive.$"):
            LogStrainJ2(K=_K, mu=_MU, H=_H, tauy0=0.0)
        with pytest.raises(ValueError, match=r"^stress_measure must be 'pk1' or 'pk2'.$"):
            LogStrainJ2(K=_K, mu=_MU, H=_H, tauy0=_TAUY0, stress_measure="cauchy")

        assert LogStrainJ2(K=_K, mu=_MU, H=0.0, tauy0=_TAUY0).H == 0.0
        with pytest.raises(NotImplementedError):
            OrientedModel(_MODELS["j2"])

    def test_builder_constructed_instance_matches_direct_instance(self):
        built = build_hyperelastic_objects(
            [
                {
                    "id": "m1",
                    "HyperElastic": {
                        "model": "log_strain_j2",
                        "K": _K,
                        "mu": _MU,
                        "H": _H,
                        "tauy0": _TAUY0,
                    },
                }
            ]
        )["m1"]
        assert isinstance(built, LogStrainJ2)

        F = _triaxial_F(0.13, seed=7)
        direct = _run_pk1(_MODELS["j2"], F, _I, _I, 0.0)
        from_builder = _run_pk1(built, F, _I, _I, 0.0)
        assert from_builder["ep"] > 1e-6, "step must be above yield"

        np.testing.assert_allclose(from_builder["P"], direct["P"], atol=_EXACT_TOL, rtol=_EXACT_TOL)
        np.testing.assert_allclose(from_builder["A"], direct["A"], atol=_EXACT_TOL, rtol=_EXACT_TOL)
        np.testing.assert_allclose(
            from_builder["be"], direct["be"], atol=_EXACT_TOL, rtol=_EXACT_TOL
        )
        assert from_builder["ep"] == pytest.approx(direct["ep"], abs=_EXACT_TOL, rel=_EXACT_TOL)

    def test_diagnostic_entries_agree_with_flagless_entries_on_a_plastic_state(
        self, j2_diagnostics
    ):
        out = j2_diagnostics
        assert out["converged"] == 1
        assert out["plastic"] == 1
        assert out["ep"] > 0.0
        # Separately inlined copies of one ti.func chain: f64 round-off relative
        # to the quantity's scale, not bit-identity.
        s_scale = float(np.abs(out["S_flagless"]).max())
        c_scale = float(np.abs(out["C_flagless"]).max())
        assert float(np.abs(out["S_full"] - out["S_flagless"]).max()) <= 1.0e-12 * s_scale
        assert float(np.abs(out["C_full"] - out["C_flagless"]).max()) <= 1.0e-12 * c_scale
        assert float(np.abs(out["be_full"] - out["be_flagless"]).max()) <= 1.0e-12
        assert float(np.abs(out["S_tf"] - out["S_full"]).max()) <= 1.0e-12 * s_scale
        assert out["converged_tf"] == 1

    def test_certificate_accepts_solver_state_and_rejects_tampered_history(self, j2_diagnostics):
        out = j2_diagnostics
        assert out["reason"] == CERT_OK
        assert out["accepted"] == 1
        assert out["tampered_accepted"] == 0
        assert out["tampered_reason"] & CERT_FLOW_HISTORY

    def test_tangent_free_entry_does_no_tangent_work(self):
        law = LogStrainJ2(K=_HE_K, mu=_HE_MU, H=_HE_H, tauy0=_HE_TAUY)
        block = law._behaviour
        original = block._tangent_from_converged
        block._tangent_from_converged = _poison("_tangent_from_converged")
        conv = ti.field(ti.i32, shape=())
        try:

            @ti.kernel
            def _tangent_free(F: ti.types.matrix(3, 3, ti.f64)):
                # One offloaded task: a top-level call of the block entry would split its inner loops
                # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
                for _ in range(1):
                    I = ti.Matrix.identity(ti.f64, 3)
                    _S, _be, _ep, cv, _pl = law.eval_pk2_stress_diagnostics(F, I, I, 0.0)
                    conv[None] = cv

            _tangent_free(_F_OFF_AXIS)
        finally:
            block._tangent_from_converged = original
        assert conv[None] == 1


class TestLogStrainHill:
    def test_hill_metric_handed_to_criterion_in_canonical_raw_voigt_order(self):
        # The delegated criterion is material-frame; compare against the UNROTATED
        # material metric (the model's coeffs), independent of the model's R.
        model = _MODELS["aniso_r1"]
        probe = _CriterionProbe(model._behaviour.criterion)
        P_mat = hill_P_tensor_np(*_ANISO_COEFFS)

        states = [tuple(float(x) for x in row) for row in np.eye(6)]
        states.append((0.0, 0.0, 0.0, 0.3, -0.2, 0.5))  # multi-shear Kirchhoff stress
        for voigt in states:
            got = probe.value(*voigt)
            ref = _sigma_eq_ref(voigt, P_mat)
            np.testing.assert_allclose(got, ref, rtol=_EXACT_TOL, atol=1e-14)

    def test_exact_hill_value_gradient_hessian_match_independent_j2_at_pa_scale(self):
        probes = {
            "hill": _CriterionProbe(Hill48Criterion(_J2_COEFFS, ti.f64)),
            "j2": _CriterionProbe(J2Criterion()),
        }
        states = (
            np.array([9.0e9, -4.0e9, 1.5e9, 2.0e9, -1.0e9, 0.5e9]),
            np.array([2.5e8, -1.0e8, -1.5e8, 7.5e7, 3.0e7, -4.0e7]),
        )
        for stress in states:
            expected = _independent_j2_state(stress)
            observed = {name: probe.state(stress) for name, probe in probes.items()}
            for state in observed.values():
                np.testing.assert_allclose(state[0], expected[0], rtol=2.0e-15)
                np.testing.assert_allclose(state[1], expected[1], rtol=2.0e-15, atol=2.0e-15)
                np.testing.assert_allclose(state[2], expected[2], rtol=2.0e-14, atol=2.0e-24)
            for hill_part, j2_part in zip(observed["hill"], observed["j2"]):
                np.testing.assert_allclose(hill_part, j2_part, rtol=2.0e-14, atol=2.0e-24)

    def test_direct_state_family_and_stress_only_full_tangent_parity(self):
        F = _triaxial_F(0.13, seed=431)
        family = (
            ("j2", _MODELS["j2"]),
            ("exact_hill", _MODELS["j2c"]),
            ("near_j2_1e-8", _MODELS["near_j2_a"]),
            ("near_j2_1e-6", _MODELS["near_j2_b"]),
            ("anisotropic", _MODELS["aniso"]),
        )
        results = {}
        for name, model in family:
            full = _run_pk1(model, F, _I, _I, 0.0)
            stress_only = _run_stress(model, F, _I, _I, 0.0)
            P_np, _A_np, be_np, ep_np = model.constitutive_numpy(F, _I, _I, 0.0)
            assert ep_np > 1.0e-6, f"{name} oracle did not enter plastic flow"
            np.testing.assert_allclose(full["P"], P_np, rtol=2.0e-9, atol=2.0e-9)
            np.testing.assert_allclose(full["be"], be_np, rtol=2.0e-9, atol=2.0e-12)
            assert full["ep"] == pytest.approx(ep_np, rel=2.0e-9, abs=2.0e-12)
            np.testing.assert_allclose(stress_only["P"], full["P"], rtol=2.0e-13, atol=2.0e-13)
            np.testing.assert_allclose(stress_only["be"], full["be"], rtol=2.0e-13, atol=2.0e-15)
            assert stress_only["ep"] == pytest.approx(full["ep"], rel=2.0e-13, abs=2.0e-15)
            results[name] = full

        for field in ("P", "be"):
            np.testing.assert_allclose(
                results["exact_hill"][field],
                results["j2"][field],
                rtol=2.0e-10,
                atol=2.0e-12,
            )
        assert results["exact_hill"]["ep"] == pytest.approx(
            results["j2"]["ep"], rel=2.0e-10, abs=2.0e-12
        )
        assert _rel_inf(results["near_j2_1e-8"]["P"], results["exact_hill"]["P"]) < 1.0e-7
        assert _rel_inf(results["near_j2_1e-6"]["P"], results["exact_hill"]["P"]) < 1.0e-5
        assert _rel_inf(results["anisotropic"]["P"], results["exact_hill"]["P"]) > 1.0e-4

    def test_finite_spd_elastic_predictor_is_not_a_converged_plastic_candidate(self):
        F = np.array(
            [[1.06, 0.03, 0.00], [0.00, 0.97, 0.02], [0.01, 0.00, 1.02]],
            dtype=np.float64,
        )
        be_trial = F @ F.T
        eigenvalues, eigenvectors = np.linalg.eigh(be_trial)
        lnbe_trial = (eigenvectors * np.log(eigenvalues)) @ eigenvectors.T
        C4e = _K * np.einsum("ij,kl->ijkl", _I, _I)
        I4s = 0.5 * (np.einsum("ik,jl->ijkl", _I, _I) + np.einsum("il,jk->ijkl", _I, _I))
        C4e += 2.0 * _MU * (I4s - np.einsum("ij,kl->ijkl", _I, _I) / 3.0)
        tau_trial = np.einsum("ijkl,kl->ij", 0.5 * C4e, lnbe_trial)
        P_wrong = tau_trial @ np.linalg.inv(F).T
        q_wrong = float(
            np.sqrt(
                np.einsum(
                    "ij,ijkl,kl->",
                    tau_trial,
                    hill_P_tensor_np(*_J2_COEFFS),
                    tau_trial,
                )
            )
        )
        yield_residual = q_wrong - _TAUY0

        assert np.all(np.isfinite(P_wrong))
        assert np.all(np.isfinite(be_trial))
        assert np.min(eigenvalues) > 0.0
        assert yield_residual > 5.0 * _TAUY0

        forced = LogStrainHill(_K, _MU, _H, _TAUY0, _J2_COEFFS)
        forced._behaviour.max_iter = 0
        candidate_P = ti.Matrix.field(3, 3, ti.f64, shape=())
        candidate_be = ti.Matrix.field(3, 3, ti.f64, shape=())
        candidate_tau = ti.Matrix.field(3, 3, ti.f64, shape=())
        candidate_ep = ti.field(ti.f64, shape=())
        candidate_diag = ti.field(ti.f64, shape=5)
        block = forced._behaviour

        @ti.kernel
        def force_nonconverged_candidate():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                state = block._default_state(
                    _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None]
                )
                P, _A, be, ep, tau, dgamma, iterations, converged, plastic = (
                    block.eval_pk1_state_diagnostics(state, 0.0)
                )
                candidate_P[None] = P
                candidate_be[None] = be
                candidate_tau[None] = tau
                candidate_ep[None] = ep
                candidate_diag[0] = dgamma
                candidate_diag[1] = ti.cast(iterations, ti.f64)
                candidate_diag[2] = ti.cast(converged, ti.f64)
                candidate_diag[3] = ti.cast(plastic, ti.f64)
                candidate_diag[4] = ti.cast((converged == 0) and (dgamma == 0.0), ti.f64)

        _set_inputs(F, _I, _I, 0.0)
        force_nonconverged_candidate()
        diag = candidate_diag.to_numpy()

        assert bool(diag[3]) is True, "the independent trial is physically plastic"
        assert bool(diag[2]) is False, "max_iter=0 must not be accepted as convergence"
        assert int(diag[1]) == 0
        assert float(diag[0]) == 0.0
        assert bool(diag[4]) is True
        np.testing.assert_allclose(candidate_P.to_numpy(), P_wrong, rtol=2.0e-13)
        np.testing.assert_allclose(candidate_be.to_numpy(), be_trial, rtol=2.0e-13)
        np.testing.assert_allclose(candidate_tau.to_numpy(), tau_trial, rtol=2.0e-13)
        assert float(candidate_ep[None]) == 0.0

        candidate_eigenvalues = np.linalg.eigvalsh(candidate_be.to_numpy())
        candidate_q = float(
            np.sqrt(
                np.einsum(
                    "ij,ijkl,kl->",
                    candidate_tau.to_numpy(),
                    hill_P_tensor_np(*_J2_COEFFS),
                    candidate_tau.to_numpy(),
                )
            )
        )
        assert np.all(np.isfinite(candidate_P.to_numpy()))
        assert np.all(np.isfinite(candidate_be.to_numpy()))
        assert float(candidate_eigenvalues.min()) > 0.0
        assert candidate_q - _TAUY0 > 5.0 * _TAUY0

        P_ref, _A_ref, be_ref, ep_ref = forced.constitutive_numpy(F, _I, _I, 0.0)
        assert ep_ref > 1.0e-3
        assert _rel_inf(candidate_P.to_numpy(), P_ref) > 1.0e-1
        assert _rel_inf(candidate_be.to_numpy(), be_ref) > 1.0e-3

    def test_material_frame_criterion_owns_no_orientation(self):
        mat = LogStrainHill(_K, _MU, _H, _TAUY0, _ANISO_COEFFS)
        rot = _MODELS["aniso_r1"]

        # Same coefficients regardless of R (the rotation is NOT on the criterion).
        assert tuple(mat._behaviour.criterion.coeffs) == _ANISO_COEFFS
        assert tuple(rot._behaviour.criterion.coeffs) == _ANISO_COEFFS
        # The criterion exposes no orientation state.
        for attr in ("orientation", "orientation_matrix", "rotation_matrix", "R"):
            assert not hasattr(rot._behaviour.criterion, attr)

        # A3 metric rotation matches the oracle's rotate4 composition to 1e-10.
        P_expected = rotate4(hill_P_tensor_np(*_ANISO_COEFFS), _R1)
        np.testing.assert_allclose(rot._P_np, P_expected, rtol=_EXACT_TOL, atol=1e-14)
        # R=None yields the unrotated material-frame metric bit-identically.
        np.testing.assert_array_equal(mat._P_np, hill_P_tensor_np(*_ANISO_COEFFS))

    def test_pk1_trajectory_matches_hill_hencky_oracle(self):
        model = _MODELS["aniso_r1"]
        ref = HillReferenceHencky(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=_R1)
        be_t, ep_t, F_t = _I.copy(), 0.0, _I.copy()
        be_r, ep_r, F_r = _I.copy(), 0.0, _I.copy()
        yielded_any = False
        for step, lam in enumerate([0.05, 0.09, 0.13]):
            F = _triaxial_F(lam, seed=200 + step)
            got = _run_pk1(model, F, F_t, be_t, ep_t)
            P_r, A_r, be_ref, ep_ref = ref.constitutive(F, F_r, be_r, ep_r)

            scale = max(np.max(np.abs(P_r)), 1.0)
            np.testing.assert_allclose(
                got["P"], P_r, atol=_TOL * scale, rtol=_TOL, err_msg=f"P step {step}"
            )
            np.testing.assert_allclose(
                got["be"], be_ref, atol=_TOL, rtol=_TOL, err_msg=f"be step {step}"
            )
            assert got["ep"] == pytest.approx(ep_ref, abs=_TOL, rel=_TOL)
            a_tol = _EXACT_TOL if step == 0 else _A_TRAJ_TOL
            a_scale = max(np.max(np.abs(A_r)), 1.0)
            np.testing.assert_allclose(
                got["A"],
                A_r,
                atol=a_tol * a_scale,
                rtol=a_tol,
                err_msg=f"A step {step}",
            )
            if ep_ref > ep_r + 1e-12:
                yielded_any = True
            F_t, be_t, ep_t = F.copy(), got["be"].copy(), float(got["ep"])
            F_r, be_r, ep_r = F.copy(), be_ref.copy(), float(ep_ref)

        assert yielded_any, "anisotropic trajectory never yielded"

    def test_j2_limit_reduces_to_logstrainj2(self):
        for hill_key, j2_key in (("j2c", "j2"), ("j2c_h0", "j2_h0")):
            hill = _MODELS[hill_key]
            j2 = _MODELS[j2_key]
            be_h, ep_h, F_h = _I.copy(), 0.0, _I.copy()
            be_j, ep_j, F_j = _I.copy(), 0.0, _I.copy()
            yielded_any = False
            for step, lam in enumerate([0.04, 0.07, 0.10, 0.13]):
                F = _triaxial_F(lam, seed=100 + step)
                got = _run_pk1(hill, F, F_h, be_h, ep_h)
                want = _run_pk1(j2, F, F_j, be_j, ep_j)

                scale = max(np.max(np.abs(want["P"])), 1.0)
                np.testing.assert_allclose(
                    got["P"],
                    want["P"],
                    atol=_TOL * scale,
                    rtol=_TOL,
                    err_msg=f"{hill_key} P step {step}",
                )
                np.testing.assert_allclose(
                    got["be"],
                    want["be"],
                    atol=_TOL,
                    rtol=_TOL,
                    err_msg=f"{hill_key} be step {step}",
                )
                assert got["ep"] == pytest.approx(want["ep"], abs=_TOL, rel=_TOL)
                a_tol = _EXACT_TOL if step == 0 else _A_TRAJ_TOL
                a_scale = max(np.max(np.abs(want["A"])), 1.0)
                np.testing.assert_allclose(
                    got["A"],
                    want["A"],
                    atol=a_tol * a_scale,
                    rtol=a_tol,
                    err_msg=f"{hill_key} A step {step}",
                )
                if want["ep"] > ep_j + 1e-12:
                    yielded_any = True
                F_h, be_h, ep_h = F.copy(), got["be"].copy(), float(got["ep"])
                F_j, be_j, ep_j = F.copy(), want["be"].copy(), float(want["ep"])
            assert yielded_any, f"{hill_key} trajectory never yielded"

    def test_perfect_plasticity_H0_tangent_stays_finite(self):
        F = _triaxial_F(0.13, seed=11)
        for key in ("j2c_h0", "aniso_r1_h0"):
            got = _run_pk1(_MODELS[key], F, _I, _I, 0.0)
            assert got["ep"] > 1e-6, f"{key} step must be above yield"
            assert np.all(np.isfinite(got["P"])), f"{key} P NaN/Inf at H=0"
            assert np.all(np.isfinite(got["A"])), f"{key} tangent NaN/Inf at H=0"
            assert np.all(np.isfinite(got["be"])), f"{key} be NaN/Inf at H=0"
            assert np.isfinite(got["ep"])
            assert np.max(np.abs(got["P"])) < 10.0
            assert np.max(np.abs(got["A"])) < 100.0

        # Oracle parity at H=0 for the anisotropic (oriented) case.
        got = _run_pk1(_MODELS["aniso_r1_h0"], F, _I, _I, 0.0)
        ref = HillReferenceHencky(_K, _MU, 0.0, _TAUY0, _ANISO_COEFFS, R=_R1)
        P_r, A_r, _be_r, _ep_r = ref.constitutive(F, _I, _I, 0.0)
        assert np.all(np.isfinite(A_r)), "oracle tangent NaN/Inf at H=0"
        scale = max(np.max(np.abs(P_r)), 1.0)
        np.testing.assert_allclose(got["P"], P_r, atol=_TOL * scale, rtol=_TOL)
        # H=0 first-step tangent parity at 1e-9 (the H=0
        # algorithmic-modulus edge carries a few more ulp than the H>0 1e-10).
        a_scale = max(np.max(np.abs(A_r)), 1.0)
        np.testing.assert_allclose(got["A"], A_r, atol=_TOL * a_scale, rtol=_TOL)

    def test_pk2_measure_and_static_eval_branch(self):
        pk1_model = _MODELS["aniso_r1"]
        pk2_model = _MODELS["aniso_r1_pk2"]
        assert pk2_model.is_pk1 is False
        assert pk2_model.stress_measure == "pk2"

        F = _triaxial_F(0.13, seed=7)
        pk1 = _run_pk1(pk1_model, F, _I, _I, 0.0)
        assert pk1["ep"] > 1e-6, "step must be above yield for the PK2 check"
        pk2 = _run_pk2(pk2_model, F, _I, _I, 0.0)

        assert pk2["Cv"].shape == (6, 6)
        Finv = np.linalg.inv(F)
        np.testing.assert_allclose(pk2["S"], Finv @ pk1["P"], atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(pk2["S"], pk2["S"].T, atol=1e-10)
        assert pk2["ep"] == pytest.approx(pk1["ep"], abs=_TOL)

        # The delegated PK2 tangent equals the pull-back of the FD-validated PK1
        # ∂P/∂F (numpy twin of the wrapper's own pull-back).  Ties ℂ = ∂S/∂E back
        # to the golden PK1 tangent without assuming the anisotropic ℂ is minor-
        # symmetric (a lossy 6×6 round-trip would).
        Cv_ref = _pk2_Cv_from_pk1(pk1["A"], pk1["P"], F)
        c_scale = max(np.max(np.abs(Cv_ref)), 1.0)
        np.testing.assert_allclose(pk2["Cv"], Cv_ref, atol=_TOL * c_scale, rtol=_TOL)

        # ``eval`` static branch: PK1 instance → eval == eval_pk1 (R4 tangent);
        # PK2 instance → eval == eval_pk2 (6x6 tangent).
        eval_pk1 = _run_pk1(pk1_model, F, _I, _I, 0.0, method_name="eval")
        np.testing.assert_array_equal(eval_pk1["A"], pk1["A"])
        np.testing.assert_array_equal(eval_pk1["P"], pk1["P"])
        eval_pk2 = _run_pk2(pk2_model, F, _I, _I, 0.0, method_name="eval")
        np.testing.assert_array_equal(eval_pk2["Cv"], pk2["Cv"])
        np.testing.assert_array_equal(eval_pk2["S"], pk2["S"])

    def test_constructor_rejects_invalid_parameters_and_oriented_wrapping(self):
        with pytest.raises(ValueError, match=r"^K must be positive.$"):
            LogStrainHill(0.0, _MU, _H, _TAUY0, _ANISO_COEFFS)
        with pytest.raises(ValueError, match=r"^mu must be positive.$"):
            LogStrainHill(_K, -1.0, _H, _TAUY0, _ANISO_COEFFS)
        with pytest.raises(ValueError, match=r"^H must be non-negative.$"):
            LogStrainHill(_K, _MU, -1e-9, _TAUY0, _ANISO_COEFFS)
        with pytest.raises(ValueError, match=r"^tauy0 must be positive.$"):
            LogStrainHill(_K, _MU, _H, 0.0, _ANISO_COEFFS)
        with pytest.raises(ValueError, match=r"^stress_measure must be 'pk1' or 'pk2'.$"):
            LogStrainHill(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, stress_measure="cauchy")
        with pytest.raises(ValueError):
            LogStrainHill(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=2.0 * np.eye(3))

        assert LogStrainHill(_K, _MU, 0.0, _TAUY0, _ANISO_COEFFS).H == 0.0
        with pytest.raises(NotImplementedError):
            OrientedModel(_MODELS["aniso"])

    def test_poisoned_hencky_behaviour_changes_wrapper_output(self):
        F = _triaxial_F(0.13, seed=7)
        ref = HillReferenceHencky(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=_R1)
        P_r, _A_r, _be_r, ep_r = ref.constitutive(F, _I, _I, 0.0)
        assert ep_r > 1e-6, "oracle step must be above yield to expose the poison"

        # Correctly-wired model tracks the oracle...
        correct = _run_pk1(_MODELS["aniso_r1"], F, _I, _I, 0.0)
        assert _rel_inf(correct["P"], P_r) < _TOL

        # ...a fresh wrapper whose delegated behaviour is swapped for a poisoned one
        # (yield raised far above the trial stress → the update returns the ELASTIC
        # predictor) MUST diverge.  Only the update seam changed.
        poisoned = LogStrainHill(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=_R1)
        poisoned._behaviour = build_finite_strain_behaviour(
            {
                "model": _FINITE_STRAIN_BEHAVIOUR_NAME,
                "K": _K,
                "mu": _MU,
                "stress_measure": "pk1",
                "max_iter": 60,
                "rel_tol": 1.0e-14,
                "abs_tol": 1.0e-14,
            },
            criterion=Hill48Criterion(_ANISO_COEFFS),
            hardening=_LinearIsotropicHardening(_TAUY0 * 50.0, _H),
            context=SimpleNamespace(ti_type=ti.f64),
        )
        poisoned_result = _run_pk1(poisoned, F, _I, _I, 0.0)

        assert _rel_inf(poisoned_result["P"], P_r) > _TOL
        assert abs(poisoned_result["ep"] - ep_r) > _TOL
        # The poison drove the step elastic — a strong, unambiguous divergence.
        assert poisoned_result["ep"] == pytest.approx(0.0, abs=1e-14)

    def test_builder_constructed_instance_matches_direct_instance(self):
        built = build_hyperelastic_objects(
            [
                {
                    "id": "m1",
                    "HyperElastic": {
                        "model": "log_strain_hill",
                        "K": _K,
                        "mu": _MU,
                        "H": _H,
                        "tauy0": _TAUY0,
                        "F": _ANISO_COEFFS[0],
                        "G": _ANISO_COEFFS[1],
                        "Hc": _ANISO_COEFFS[2],
                        "L": _ANISO_COEFFS[3],
                        "M": _ANISO_COEFFS[4],
                        "N": _ANISO_COEFFS[5],
                    },
                    # An orientation block the builder must DISCARD (material frame).
                    "orientation": {"axis": [0.3, 1.0, -0.6], "angle": 0.9},
                }
            ]
        )["m1"]

        # Builder metric stays material-frame (R discarded): unrotated hill_P_tensor.
        np.testing.assert_array_equal(built._P_np, hill_P_tensor_np(*_ANISO_COEFFS))

        F = _triaxial_F(0.13, seed=7)
        direct = _run_pk1(_MODELS["aniso"], F, _I, _I, 0.0)
        from_builder = _run_pk1(built, F, _I, _I, 0.0)
        assert from_builder["ep"] > 1e-6, "step must be above yield"

        scale = max(np.max(np.abs(direct["P"])), 1.0)
        np.testing.assert_allclose(from_builder["P"], direct["P"], atol=_TOL * scale, rtol=_TOL)
        np.testing.assert_allclose(from_builder["be"], direct["be"], atol=_TOL, rtol=_TOL)
        assert from_builder["ep"] == pytest.approx(direct["ep"], abs=_TOL, rel=_TOL)
        a_scale = max(np.max(np.abs(direct["A"])), 1.0)
        np.testing.assert_allclose(
            from_builder["A"], direct["A"], atol=_EXACT_TOL * a_scale, rtol=_EXACT_TOL
        )

        # A missing Hill coefficient is rejected with the model name.
        with pytest.raises(ValueError, match=r"log_strain_hill"):
            build_hyperelastic_objects(
                [
                    {
                        "id": "bad",
                        "HyperElastic": {
                            "model": "log_strain_hill",
                            "K": _K,
                            "mu": _MU,
                            "H": _H,
                            "tauy0": _TAUY0,
                        },
                    }
                ]
            )
