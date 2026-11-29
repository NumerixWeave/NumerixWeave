"""``HyperElasticHGO`` (N-fibre, tension-only): PK1 / PK2 stress and tangent against
the tension-only SymPy oracle and central FD, the oriented non-orthogonal weave,
structural-tensor invariances and construction guards (CPU f64)."""

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.aniso_sym_ref import R_from_axis_angle, SymOrientedMaterial

from ticonstit.HyperElastic import HyperElasticHGO
from ticonstit.OrientedModel import OrientedModel

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_TOL = 1e-10  # CPU-f64 oracle parity.
_FD_TOL = 1e-6  # central-difference consistent-tangent check.

# --- Shared probes (deterministic — no RNG) ---
_R = R_from_axis_angle([1.0, -2.0, 0.5], 0.7)
_NEO = {"mu": 0.4, "kappa": 1.2}  # Neo-Hookean matrix moduli
_K1, _K2 = 2.0, 1.5  # single-fibre stiffening params
# Material-frame fibre direction (canonical e1).
_A0 = np.array([1.0, 0.0, 0.0])

# F states crafted so the fibre invariant I4 = a·(FᵀF)·a is on the chosen side
# of 1 (a is the *global* fibre direction R·a0 for the oriented cases).  A
# tension/compression stretch ALONG the fibre is the clean control.
_S_TENS, _S_COMP = 0.15, 0.12  # along-fibre stretch / contraction amplitudes


def _F_along(a_glob, amp):
    """F = I ± amp·(a⊗a): a uniaxial stretch (amp>0) / contraction (amp<0) along
    the global fibre direction ``a_glob`` — drives I4 cleanly above/below 1."""
    a = np.asarray(a_glob, dtype=float)
    a = a / np.linalg.norm(a)
    return np.eye(3) + amp * np.outer(a, a)


# ---------------------------------------------------------------------------
# Taichi fields + per-model kernel cache (allocated in the autouse fixture).
# ---------------------------------------------------------------------------
_F_in: ti.Field
_P_out: ti.Field
_A_out: ti.Field  # R4 (81-vec) PK1 tangent
_S_out: ti.Field
_C6_out: ti.Field  # 6x6 Pattern-2 PK2 tangent


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _F_in, _P_out, _A_out, _S_out, _C6_out
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _P_out = ti.Matrix.field(3, 3, ti.f64, shape=())
    _A_out = ti.Vector.field(81, ti.f64, shape=())
    _S_out = ti.Matrix.field(3, 3, ti.f64, shape=())
    _C6_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


_PK1_KERNELS: dict = {}
_PK2_KERNELS: dict = {}


def _pk1_kernel(model):
    k = _PK1_KERNELS.get(id(model))
    if k is None:

        @ti.kernel
        def _k():
            P, A = model.eval_pk1(_F_in[None])
            _P_out[None] = P
            _A_out[None] = A

        k = _k
        _PK1_KERNELS[id(model)] = k
    return k


def _pk2_kernel(model):
    k = _PK2_KERNELS.get(id(model))
    if k is None:

        @ti.kernel
        def _k():
            S, C6 = model.eval_pk2(_F_in[None])
            _S_out[None] = S
            _C6_out[None] = C6

        k = _k
        _PK2_KERNELS[id(model)] = k
    return k


def _run_pk1(model, F):
    """Drive ``model.eval_pk1`` through a kernel; return (P 3x3, A 3x3x3x3)."""
    _F_in.from_numpy(np.asarray(F, dtype=float))
    _pk1_kernel(model)()
    P = _P_out[None].to_numpy()
    A = _A_out[None].to_numpy().reshape(3, 3, 3, 3)
    return P, A


def _run_pk2(model, F):
    """Drive ``model.eval_pk2`` through a kernel; return (S 3x3, C6 6x6 P-2)."""
    _F_in.from_numpy(np.asarray(F, dtype=float))
    _pk2_kernel(model)()
    return _S_out[None].to_numpy(), _C6_out[None].to_numpy()


def _fd_tangent_pk1(model, F, h=1e-6):
    """Central-difference ∂P_ij/∂F_kl via the PK1 path -> 3x3x3x3."""
    F = np.asarray(F, dtype=float)
    A = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            Fp, Fm = F.copy(), F.copy()
            Fp[k, l] += h
            Fm[k, l] -= h
            A[:, :, k, l] = (_run_pk1(model, Fp)[0] - _run_pk1(model, Fm)[0]) / (2 * h)
    return A


class TestHgoFibreReinforced:
    def test_hgo_stress_tangent_tension_only_oracle(self):
        """Tension (I4 > 1) and compression (I4 < 1) probes match the oracle."""
        R = _R
        a_glob = R @ _A0  # global fibre direction
        # A3 production model: supply the rotated structural tensor directly.
        model = HyperElasticHGO(
            mu=_NEO["mu"],
            kappa=_NEO["kappa"],
            fibers=[{"a0": a_glob, "k1": _K1, "k2": _K2}],
        )
        # Tension-only oracle, A2 form (material a0 + R) — equals A3.
        oracle = SymOrientedMaterial(
            "hgo",
            {**_NEO, "k1": _K1, "k2": _K2, "a0": _A0},
            R=R,
            tension_only=True,
        )

        for amp, side in ((_S_TENS, "tension"), (-_S_COMP, "compression")):
            F = _F_along(a_glob, amp)
            I4 = float(a_glob @ (F.T @ F) @ a_glob)
            # Sanity: the probe is genuinely on the intended side of I4=1
            # (and not pathologically close to the C¹/C² kink).
            if amp > 0:
                assert I4 > 1.05, f"{side} probe I4={I4:.4f} not in tension"
            else:
                assert I4 < 0.95, f"{side} probe I4={I4:.4f} not in compression"

            P, A = _run_pk1(model, F)
            P_o, A_o = oracle.eval_pk1(F)
            assert np.allclose(P, P_o, atol=_TOL), (
                f"{side} R={id(R)}: P max err {np.max(np.abs(P - P_o)):.3e}"
            )
            assert np.allclose(A, A_o, atol=_TOL), (
                f"{side} R={id(R)}: A max err {np.max(np.abs(A - A_o)):.3e}"
            )

            # Independent (non-oracle) tangent-transcription guard: the
            # analytic R4 ∂P/∂F must FD-validate.  In compression the fibre
            # is inert, so this also confirms the inactive-branch tangent.
            A_fd = _fd_tangent_pk1(model, F)
            err = np.max(np.abs(A - A_fd))
            assert err < _FD_TOL, f"{side}: FD tangent mismatch {err:.3e}"

    def test_hgo_nonorthogonal_weave_a2_equals_a3(self):
        """Two fibre families 40 deg apart: OrientedModel(R) over material-frame fibres
        equals rotated fibres with identity R, and both match the oracle."""
        # Two non-orthogonal fibre families at a 40° inter-fibre angle (a weave),
        # with DISTINCT (k1, k2) so the families are not interchangeable.
        th = np.deg2rad(40.0)
        a_mat = np.array([1.0, 0.0, 0.0])
        b_mat = np.array([np.cos(th), np.sin(th), 0.0])
        fam_mat = [
            {"a0": a_mat, "k1": 2.0, "k2": 1.5},
            {"a0": b_mat, "k1": 1.0, "k2": 0.8},
        ]

        R = _R
        # A2: material-frame fibres, oriented by the OrientedModel(R) wrapper.
        a2 = OrientedModel(
            HyperElasticHGO(mu=_NEO["mu"], kappa=_NEO["kappa"], fibers=fam_mat),
            R=R,
        )
        # A3: rotate each fibre direction into the global frame; identity R.
        fam_glob = [{"a0": R @ np.asarray(f["a0"]), "k1": f["k1"], "k2": f["k2"]} for f in fam_mat]
        a3 = HyperElasticHGO(mu=_NEO["mu"], kappa=_NEO["kappa"], fibers=fam_glob)

        # Drive BOTH fibres into tension: stretch in-plane (the 1-2 plane of
        # the material frame, rotated by R) so both I4 exceed 1.
        n_glob = R @ np.array([np.cos(th / 2), np.sin(th / 2), 0.0])
        F = _F_along(n_glob, 0.18)
        # Confirm both families are genuinely active (else A2≡A3 is vacuous —
        # it would hold trivially if both fibres were inert).
        C = F.T @ F
        for f in fam_glob:
            a = np.asarray(f["a0"]) / np.linalg.norm(f["a0"])
            assert float(a @ C @ a) > 1.0, "weave probe left a fibre inactive"

        P2, A2t = _run_pk1(a2, F)
        P3, A3t = _run_pk1(a3, F)
        assert np.allclose(P2, P3, atol=_TOL), f"weave A2!=A3 stress: {np.max(np.abs(P2 - P3)):.3e}"
        assert np.allclose(A2t, A3t, atol=_TOL), (
            f"weave A2!=A3 tangent: {np.max(np.abs(A2t - A3t)):.3e}"
        )

        # And both must match the tension-only oracle weave (ground truth).
        oracle = SymOrientedMaterial("hgo", {**_NEO, "fibers": fam_mat}, R=R, tension_only=True)
        P_o, A_o = oracle.eval_pk1(F)
        assert np.allclose(P3, P_o, atol=_TOL), (
            f"weave vs oracle stress: {np.max(np.abs(P3 - P_o)):.3e}"
        )
        assert np.allclose(A3t, A_o, atol=_TOL), (
            f"weave vs oracle tangent: {np.max(np.abs(A3t - A_o)):.3e}"
        )

    def test_hgo_fibre_sign_and_order_invariance(self):
        """Response is invariant to fibre polarity and to family order."""
        th = np.deg2rad(40.0)
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([np.cos(th), np.sin(th), 0.0])
        fams = [
            {"a0": _R @ a, "k1": 2.0, "k2": 1.5},
            {"a0": _R @ b, "k1": 1.0, "k2": 0.8},
        ]
        base = HyperElasticHGO(mu=_NEO["mu"], kappa=_NEO["kappa"], fibers=fams)
        flip = HyperElasticHGO(
            mu=_NEO["mu"],
            kappa=_NEO["kappa"],
            fibers=[{**f, "a0": -np.asarray(f["a0"])} for f in fams],
        )
        swap = HyperElasticHGO(mu=_NEO["mu"], kappa=_NEO["kappa"], fibers=fams[::-1])

        n_glob = _R @ np.array([np.cos(th / 2), np.sin(th / 2), 0.0])
        F = _F_along(n_glob, 0.18)
        P0, A0 = _run_pk1(base, F)
        Pf, Af = _run_pk1(flip, F)
        Ps, As = _run_pk1(swap, F)
        assert np.allclose(P0, Pf, atol=_TOL) and np.allclose(A0, Af, atol=_TOL), (
            "fibre polarity changed the response"
        )
        assert np.allclose(P0, Ps, atol=_TOL) and np.allclose(A0, As, atol=_TOL), (
            "family order changed the response"
        )

    def test_hgo_pk2_matches_oracle_pk1_and_fd(self):
        """PK2 stress equals F^-1 P(oracle); dS/dE FD-validates and its kernel
        Pattern-2 6x6 equals ``_tensor4_to_voigt`` of the 4-tensor."""
        from ticonstit.HyperElastic import _tensor4_to_voigt

        a_glob = _R @ _A0
        F = _F_along(a_glob, _S_TENS)  # tension: fibre active

        model_pk2 = HyperElasticHGO(
            mu=_NEO["mu"],
            kappa=_NEO["kappa"],
            fibers=[{"a0": a_glob, "k1": _K1, "k2": _K2}],
            stress_measure="pk2",
        )
        S, C6 = _run_pk2(model_pk2, F)

        # (1) Stress consistency: S = F⁻¹·P where P is the oracle PK1 stress.
        oracle = SymOrientedMaterial(
            "hgo", {**_NEO, "k1": _K1, "k2": _K2, "a0": _A0}, R=_R, tension_only=True
        )
        P_o, _ = oracle.eval_pk1(F)
        S_from_P = np.linalg.solve(F, P_o)  # F⁻¹ P
        assert np.allclose(S, S_from_P, atol=_TOL), (
            f"PK2 S != F⁻¹·(oracle P): {np.max(np.abs(S - S_from_P)):.3e}"
        )

        # (2a) Central-difference ∂S/∂E along a symmetric unit direction against
        # the numpy ∂S/∂E 4-tensor twin.  For a symmetric direction D
        # (‖D‖ arbitrary), δE = h·D ⇒ δC = 2h·D, and δS = (∂S/∂E : D)·h, so the
        # full double-contraction ``dS_dE : D`` is the analytic prediction — no
        # per-component factor bookkeeping.
        dS_dE = model_pk2.tangent(F)  # dense 3x3x3x3 ∂S/∂E
        h = 1e-7
        C = F.T @ F
        directions = [
            np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 0]]),  # E_xx
            np.array([[0, 0, 0], [0, 1.0, 0], [0, 0, 0]]),  # E_yy
            np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1.0]]),  # E_zz
            np.array([[0, 1.0, 0], [1.0, 0, 0], [0, 0, 0]]),  # E_xy (symmetric)
            np.array([[0, 0, 1.0], [0, 0, 0], [1.0, 0, 0]]),  # E_xz (symmetric)
            np.array([[0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]]),  # E_yz (symmetric)
        ]
        for D in directions:
            Fp = _sym_sqrt(C + 2.0 * h * D)
            Fm = _sym_sqrt(C - 2.0 * h * D)
            dS = (model_pk2.stress(Fp) - model_pk2.stress(Fm)) / (2 * h)
            pred = np.einsum("ijkl,kl->ij", dS_dE, D)  # ∂S/∂E : D
            assert np.allclose(dS, pred, atol=1e-5), (
                f"PK2 ∂S/∂E FD mismatch along {D[np.nonzero(D)]}: {np.max(np.abs(dS - pred)):.3e}"
            )

        # (2b) The kernel Pattern-2 6×6 equals _tensor4_to_voigt of that twin.
        assert np.allclose(C6, _tensor4_to_voigt(dS_dE), atol=_TOL), (
            f"PK2 6×6 != Pattern-2 projection of ∂S/∂E: "
            f"{np.max(np.abs(C6 - _tensor4_to_voigt(dS_dE))):.3e}"
        )

    def test_hgo_validation_guards(self):
        """Empty fibre list, zero-norm direction and non-positive moduli raise."""
        with pytest.raises(ValueError):
            HyperElasticHGO(mu=0.4, kappa=1.2, fibers=[])
        with pytest.raises(ValueError):
            HyperElasticHGO(mu=0.4, kappa=1.2, fibers=[{"a0": [0, 0, 0], "k1": 1.0, "k2": 1.0}])
        with pytest.raises(ValueError):
            HyperElasticHGO(mu=0.4, kappa=1.2, fibers=[{"a0": [1, 0, 0], "k1": -1.0, "k2": 1.0}])
        with pytest.raises(ValueError):
            HyperElasticHGO(mu=0.4, kappa=1.2, fibers=[{"a0": [1, 0, 0], "k1": 1.0, "k2": 0.0}])
        with pytest.raises(ValueError):
            HyperElasticHGO(mu=-0.4, kappa=1.2, fibers=[{"a0": [1, 0, 0], "k1": 1.0, "k2": 1.0}])


def _sym_sqrt(C):
    """Symmetric positive-definite square root of C (so F = sqrt(C) gives
    FᵀF = C with F symmetric) — a clean E-perturbation vehicle for the PK2 FD."""
    w, V = np.linalg.eigh(C)
    return (V * np.sqrt(w)) @ V.T
