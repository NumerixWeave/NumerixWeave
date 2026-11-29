"""``OrientedModel`` rotate-in / rotate-out wrapper over the finite-strain
interface: stress and tangent against the SymPy oracle and central FD, the
constant-tangent pre-rotation fast path, and construction guards (CPU f64)."""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.aniso_sym_ref import (
    R_from_axis_angle,
    SymOrientedMaterial,
    rotate4,
    tensor4_to_voigt6_direct,
    tensor4_to_voigt6_tensorial,
    voigt6_to_tensor4,
)

from ticonstit.HyperElastic import HyperElasticNeoHookean, StVenantKirchhoff
from ticonstit.OrientedModel import OrientedModel
from ticonstit.Stress_models.ElasticAnisotropic import rotate_voigt_stiffness
from ticonstit.utils.math_utils import R2, R4_rotate
from ticonstit.utils.tensor_spectral import r4_to_voigt6, voigt6_to_r4

_TOL = 1e-10  # CPU-f64 oracle parity (conftest baseline 1e-12; relaxed for the
# multi-stage rotate-in / R4-rotate / rotate-out arithmetic).
_FD_TOL = 1e-6  # central-difference consistent-tangent check.

# --- Shared probes (deterministic — no RNG) ---
_R = R_from_axis_angle([1.0, -2.0, 0.5], 0.7)
_R2 = R_from_axis_angle([0.3, 1.0, -0.6], 1.9)  # second orientation per measure
_F = np.array([[1.1, 0.18, -0.05], [0.03, 0.96, 0.12], [-0.04, 0.07, 1.05]])
_F2 = np.array([[0.97, -0.12, 0.08], [0.05, 1.07, -0.09], [0.11, 0.02, 1.02]])
_K, _MU = 0.8333333333333334, 0.3858520900321295
_NEO = {"mu": 0.4, "kappa": 1.2}

# Genuinely orthotropic stiffness (NOT isotropic) so the tangent rotation is
# orientation-SENSITIVE — this is what catches an R4_rotate leg-order / Voigt-
# pattern bug that an isotropic C4 (NH / StVK) would silently hide.
_C6_ORTHO = np.diag([10.0, 8.0, 6.0, 2.0, 2.5, 3.0]).astype(float)
_C6_ORTHO[0, 1] = _C6_ORTHO[1, 0] = 4.0
_C6_ORTHO[0, 2] = _C6_ORTHO[2, 0] = 3.5
_C6_ORTHO[1, 2] = _C6_ORTHO[2, 1] = 2.8

# ---------------------------------------------------------------------------
# Taichi fields + kernel wrappers (allocated in the autouse fixture).
# ---------------------------------------------------------------------------
_F_in: ti.Field
_P_out: ti.Field
_A_out: ti.Field  # R4 (81-vec) PK1 tangent
_S_out: ti.Field
_C6_out: ti.Field  # 6x6 Pattern-2 PK2 tangent
_C6_in: ti.Field  # 6x6 Pattern-2 input (anisotropic tangent recipe probe)


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _F_in, _P_out, _A_out, _S_out, _C6_out, _C6_in
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _P_out = ti.Matrix.field(3, 3, ti.f64, shape=())
    _A_out = ti.Vector.field(81, ti.f64, shape=())
    _S_out = ti.Matrix.field(3, 3, ti.f64, shape=())
    _C6_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    _C6_in = ti.Matrix.field(6, 6, ti.f64, shape=())
    yield
    gc.collect()
    ti.reset()


# Per-model compiled-kernel cache.  Each kernel closes over a specific (data-
# oriented) ``model`` at compile time, so it must be bound per object — but only
# compiled ONCE per object (re-creating the closure inside the FD loop would
# recompile on every finite-difference step).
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
    """Central-difference ∂P_ij/∂F_kl via the wrapped PK1 path -> 3x3x3x3."""
    F = np.asarray(F, dtype=float)
    A = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            Fp, Fm = F.copy(), F.copy()
            Fp[k, l] += h
            Fm[k, l] -= h
            A[:, :, k, l] = (_run_pk1(model, Fp)[0] - _run_pk1(model, Fm)[0]) / (2 * h)
    return A


class TestOrientedModelA2Wrapper:
    def test_a2_linear_elastic_equals_a1_equals_rotate_voigt(self):
        """For a constant-tangent base the per-call tangent rotation equals the
        host-side pre-rotation, ``rotate_voigt_stiffness`` and the oracle."""
        R = _R2
        # Material-frame constant stiffness from the oracle (== StVK C4).
        mat0 = SymOrientedMaterial("stvk", {"K": _K, "mu": _MU})
        _, C4_mat = mat0.eval_pk2(np.zeros((3, 3)))  # constant: any E works
        C6_mat_p1 = tensor4_to_voigt6_tensorial(C4_mat)  # Pattern-1 6x6

        # Oracle global-frame tangent (rotate-in/out built into the oracle).
        mat = SymOrientedMaterial("stvk", {"K": _K, "mu": _MU}, R=R)
        _, C4_glob = mat.eval_pk2(np.zeros((3, 3)))

        # (a) A2 4-tensor rotation == oracle global C4.
        assert np.allclose(rotate4(C4_mat, R), C4_glob, atol=_TOL)

        # (b) A1 host-side pre-rotation == rotate_voigt_stiffness == oracle
        #     (all Pattern-1 6x6).
        wrapped = OrientedModel(StVenantKirchhoff(K=_K, mu=_MU), R=R)
        assert wrapped.is_linear_elastic is True
        a1 = wrapped.rotated_stiffness_voigt(C6_mat_p1)
        rvs = rotate_voigt_stiffness(C6_mat_p1, R)
        oracle_p1 = tensor4_to_voigt6_tensorial(C4_glob)
        assert np.allclose(a1, rvs, atol=_TOL)
        assert np.allclose(a1, oracle_p1, atol=_TOL)

    def test_isotropy_no_op_under_arbitrary_rotation(self):
        """An isotropic base gives the unoriented stress and tangent for any R."""
        base_I = OrientedModel(HyperElasticNeoHookean(**_NEO, stress_measure="pk1"), R=np.eye(3))
        P_I, A_I = _run_pk1(base_I, _F)
        for axis in ([1, 1, 1], [1.0, -2.0, 0.5]):
            R = R_from_axis_angle(axis, 1.1)
            wrapped = OrientedModel(HyperElasticNeoHookean(**_NEO, stress_measure="pk1"), R=R)
            P_R, A_R = _run_pk1(wrapped, _F)
            assert np.allclose(P_R, P_I, atol=_TOL), f"stress not no-op for {axis}"
            assert np.allclose(A_R, A_I, atol=_TOL), f"tangent not no-op for {axis}"

    def test_oriented_stress_tangent_matches_oracle_neo_hookean(self):
        """Wrapped Neo-Hookean PK1 stress and R4 tangent match the oracle."""
        F, R = _F, _R
        wrapped = OrientedModel(HyperElasticNeoHookean(**_NEO, stress_measure="pk1"), R=R)
        P, A = _run_pk1(wrapped, F)
        P_o, A_o = SymOrientedMaterial("neo_hookean", _NEO, R=R).eval_pk1(F)
        assert np.allclose(P, P_o, atol=_TOL), f"P max err {np.max(np.abs(P - P_o)):.3e}"
        assert np.allclose(A, A_o, atol=_TOL), f"A max err {np.max(np.abs(A - A_o)):.3e}"

    def test_oriented_stress_tangent_matches_oracle_stvk(self):
        """Wrapped StVK matches the oracle for PK1 (R4 tangent) and PK2 (the
        Pattern-2 projection of the rotated R4, never a rotated 6x6)."""
        F, R = _F2, _R2
        E = 0.5 * (F.T @ F - np.eye(3))

        # PK1 measure.
        m_pk1 = OrientedModel(StVenantKirchhoff(K=_K, mu=_MU), R=R)
        P, A = _run_pk1(m_pk1, F)
        P_o, A_o = SymOrientedMaterial("stvk", {"K": _K, "mu": _MU}, R=R).eval_pk1(F)
        assert np.allclose(P, P_o, atol=_TOL), f"PK1 P max err {np.max(np.abs(P - P_o)):.3e}"
        assert np.allclose(A, A_o, atol=_TOL), f"PK1 A max err {np.max(np.abs(A - A_o)):.3e}"

        # PK2 measure (oracle ∂S/∂E -> Pattern-2 6x6).
        m_pk2 = OrientedModel(StVenantKirchhoff(K=_K, mu=_MU, stress_measure="pk2"), R=R)
        S, C6 = _run_pk2(m_pk2, F)
        S_o, C4_o = SymOrientedMaterial("stvk", {"K": _K, "mu": _MU}, R=R).eval_pk2(E)
        C6_o = tensor4_to_voigt6_direct(C4_o)
        assert np.allclose(S, S_o, atol=_TOL), f"PK2 S max err {np.max(np.abs(S - S_o)):.3e}"
        assert np.allclose(C6, C6_o, atol=_TOL), f"PK2 C6 max err {np.max(np.abs(C6 - C6_o)):.3e}"

    def test_fd_tangent_consistency(self):
        """The analytic R4 tangent FD-validates for Neo-Hookean and StVK bases."""
        cases = [
            (OrientedModel(HyperElasticNeoHookean(**_NEO), R=_R), _F),
            (OrientedModel(StVenantKirchhoff(K=_K, mu=_MU), R=_R2), _F2),
        ]
        for model, F in cases:
            _, A = _run_pk1(model, F)
            A_fd = _fd_tangent_pk1(model, F)
            err = np.max(np.abs(A - A_fd))
            assert err < _FD_TOL, f"FD tangent mismatch: max-abs {err:.3e}"

    def test_pk2_tangent_recipe_is_orientation_sensitive(self):
        """The PK2 tangent recipe (voigt6_to_r4 -> R4_rotate -> r4_to_voigt6) on an
        orthotropic stiffness matches the oracle; isotropic bases cannot detect a
        leg-order or Voigt-pattern error, this case can."""
        E = np.array([[0.02, 0.01, 0.0], [0.01, -0.01, 0.005], [0.0, 0.005, 0.03]])
        C4_mat = voigt6_to_tensor4(_C6_ORTHO)
        # Material-frame Pattern-2 6×6 the base would return.
        C6_p2_mat = tensor4_to_voigt6_direct(C4_mat)

        @ti.kernel
        def _recipe(R: ti.types.matrix(3, 3, ti.f64)):
            c_r4 = voigt6_to_r4(_C6_in[None])
            c_rot = R4_rotate(c_r4, R)
            _C6_out[None] = r4_to_voigt6(c_rot)

        R = _R
        _C6_in.from_numpy(C6_p2_mat)
        _recipe(R2(R.tolist()))
        C6_glob = _C6_out[None].to_numpy()

        _, C4_glob = SymOrientedMaterial("aniso_elastic", {"C_voigt": _C6_ORTHO}, R=R).eval_small(E)
        C6_glob_o = tensor4_to_voigt6_direct(C4_glob)
        assert np.allclose(C6_glob, C6_glob_o, atol=_TOL), (
            f"anisotropic PK2 tangent recipe err {np.max(np.abs(C6_glob - C6_glob_o)):.3e}"
        )
        # The rotation must be non-trivial for an anisotropic C (else the
        # test would pass vacuously even with a broken leg-order).
        assert not np.allclose(C6_glob, C6_p2_mat, atol=1e-3), (
            "orthotropic tangent unchanged by rotation — test is vacuous"
        )

    def test_history_dependent_base_is_rejected(self):
        """A history-dependent base has no rotate-in/out path and is rejected."""

        class _HistoryBase:
            requires_history = True
            stress_measure = "pk1"
            is_pk1 = True

        with pytest.raises(NotImplementedError):
            OrientedModel(_HistoryBase())

    def test_rejects_near_orthonormal_R(self):
        """An R ~6e-6 off orthonormal is rejected."""
        R_bad = np.diag([1.0 + 3e-6, 1.0, 1.0])
        with pytest.raises(ValueError):
            OrientedModel(HyperElasticNeoHookean(mu=0.4, kappa=1.2), R=R_bad)
