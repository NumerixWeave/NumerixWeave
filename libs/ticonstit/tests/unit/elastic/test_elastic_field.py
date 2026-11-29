"""``ElasticField``: per-(element, Gauss point) elastic stiffness, its Mandel and
Pattern-1 fills, validation, and delegation through the EVP wrapper."""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic
from ticonstit.Stress_models.ElasticField import (
    ElasticField,
    mandel_to_voigt_pattern1,
    voigt_pattern1_to_mandel,
)
from ticonstit.utils.elastic_tensor import tensor4_to_mandel, voigt_pattern1_to_tensor4

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

N_ELEM, N_GP = 5, 8
RTOL = 1e-12


@pytest.fixture(scope="module", autouse=True)
def _ti():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()


def _ortho_C_voigt(scale=1.0) -> np.ndarray:
    C = np.diag([200.0, 180.0, 160.0, 60.0, 55.0, 50.0])
    C[0, 1] = C[1, 0] = 40.0
    C[0, 2] = C[2, 0] = 35.0
    C[1, 2] = C[2, 1] = 38.0
    C[0, 3] = C[3, 0] = 4.0  # a shear-normal coupling, so ordering errors show
    return scale * C


def _random_spd_field(rng, shape):
    base = _ortho_C_voigt()
    out = np.empty((*shape, 6, 6))
    for idx in np.ndindex(*shape):
        A = rng.normal(size=(6, 6)) * 5.0
        M = tensor4_to_mandel(voigt_pattern1_to_tensor4(base)) + A @ A.T
        out[idx] = mandel_to_voigt_pattern1(M, "12-13-23")
    return out


def _F_samples(rng, n):
    return np.eye(3)[None] + 0.02 * rng.normal(size=(n, 3, 3))


def _eval_field(law, F_np, elem, gp):
    """Run ``law.eval_pk2_gp`` for a batch of (F, element, gp)."""
    n = len(F_np)
    F_in = ti.Matrix.field(3, 3, ti.f64, shape=n)
    e_in = ti.field(ti.i32, shape=n)
    g_in = ti.field(ti.i32, shape=n)
    S_out = ti.Matrix.field(3, 3, ti.f64, shape=n)
    C_out = ti.Matrix.field(6, 6, ti.f64, shape=n)
    F_in.from_numpy(F_np)
    e_in.from_numpy(np.asarray(elem, np.int32))
    g_in.from_numpy(np.asarray(gp, np.int32))

    @ti.kernel
    def run():
        for i in range(n):
            S, C = law.eval_pk2_gp(F_in[i], e_in[i], g_in[i])
            S_out[i] = S
            C_out[i] = C

    run()
    return S_out.to_numpy(), C_out.to_numpy()


def _eval_aniso(law, F_np):
    n = len(F_np)
    F_in = ti.Matrix.field(3, 3, ti.f64, shape=n)
    S_out = ti.Matrix.field(3, 3, ti.f64, shape=n)
    C_out = ti.Matrix.field(6, 6, ti.f64, shape=n)
    F_in.from_numpy(F_np)

    @ti.kernel
    def run():
        for i in range(n):
            S, C = law.eval_pk2(F_in[i])
            S_out[i] = S
            C_out[i] = C

    run()
    return S_out.to_numpy(), C_out.to_numpy()


def _svk_reference(C_p1, F):
    """S = C4 : E with E = ½(FᵀF − I), from the Pattern-1 matrix (numpy)."""
    E = 0.5 * (F.T @ F - np.eye(3))
    return np.einsum("ijkl,kl->ij", voigt_pattern1_to_tensor4(C_p1), E)


def _all_points():
    e, g = np.meshgrid(np.arange(N_ELEM), np.arange(N_GP), indexing="ij")
    return e.ravel(), g.ravel()


def test_uniform_field_reproduces_elastic_anisotropic():
    """Uniform fill = C_voigt gives ElasticAnisotropic's (S, C_P2) at every point."""
    rng = np.random.default_rng(0)
    C = _ortho_C_voigt()
    field_law = ElasticField({"C_voigt": C, "rho": 1.0, "n_elem": N_ELEM, "n_gp": N_GP})
    aniso = ElasticAnisotropic({"C_voigt": C, "rho": 1.0})
    e, g = _all_points()
    F = _F_samples(rng, len(e))
    S_f, C_f = _eval_field(field_law, F, e, g)
    S_a, C_a = _eval_aniso(aniso, F)
    np.testing.assert_allclose(S_f, S_a, rtol=RTOL, atol=1e-14 * np.abs(S_a).max())
    np.testing.assert_allclose(C_f, C_a, rtol=RTOL, atol=0.0)
    np.testing.assert_allclose(C_f[0], aniso.C_pattern2_np, rtol=0, atol=0)
    assert field_law.n_fills == 1
    assert field_law.requires_gp_index and not field_law.requires_history
    assert not field_law.is_linear_elastic


def test_heterogeneous_field_and_refill_leave_no_state():
    """Each point uses its own C; a refill replaces the whole field."""
    rng = np.random.default_rng(1)
    law = ElasticField({"C_voigt": _ortho_C_voigt(), "n_elem": N_ELEM, "n_gp": N_GP})
    e, g = _all_points()
    F = _F_samples(rng, len(e))

    C_a = _random_spd_field(rng, (N_ELEM, N_GP))
    law.set_C_voigt(C_a)
    S1, T1 = _eval_field(law, F, e, g)
    for k, (ei, gi) in enumerate(zip(e, g)):
        np.testing.assert_allclose(S1[k], _svk_reference(C_a[ei, gi], F[k]), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(law.get_C_voigt(), C_a, rtol=1e-15, atol=0)

    # per-element (n_elem, 6, 6) broadcast over the GPs
    C_b = _random_spd_field(rng, (N_ELEM,))
    law.set_C_voigt(C_b)
    S2, _ = _eval_field(law, F, e, g)
    for k, ei in enumerate(e):
        np.testing.assert_allclose(S2[k], _svk_reference(C_b[ei], F[k]), rtol=1e-11, atol=1e-12)

    # back to C_a: bit-identical to the first evaluation -> nothing left behind
    law.set_C_voigt(C_a)
    S3, T3 = _eval_field(law, F, e, g)
    np.testing.assert_array_equal(S3, S1)
    np.testing.assert_array_equal(T3, T1)
    assert law.n_fills == 4


@pytest.mark.parametrize("shear_order", ["23-13-12", "12-13-23"])
def test_mandel_input_matches_pattern1(shear_order):
    """set_C_mandel(M, order) == set_C_voigt(P1) for the same 4-tensor."""
    rng = np.random.default_rng(2)
    C_p1 = _random_spd_field(rng, (N_ELEM, N_GP))
    # Build the Mandel input independently from the 4-tensor.
    pairs = {
        "23-13-12": ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)),
        "12-13-23": ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)),
    }[shear_order]
    w = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    M = np.empty_like(C_p1)
    for idx in np.ndindex(N_ELEM, N_GP):
        C4 = voigt_pattern1_to_tensor4(C_p1[idx])
        for a, (i, j) in enumerate(pairs):
            for b, (k, l) in enumerate(pairs):
                M[idx][a, b] = w[a] * w[b] * C4[i, j, k, l]
    np.testing.assert_allclose(mandel_to_voigt_pattern1(M, shear_order), C_p1, rtol=1e-14)
    np.testing.assert_allclose(voigt_pattern1_to_mandel(C_p1, shear_order), M, rtol=1e-14)

    law_m = ElasticField({"C_voigt": _ortho_C_voigt(), "n_elem": N_ELEM, "n_gp": N_GP})
    law_v = ElasticField({"C_voigt": _ortho_C_voigt(), "n_elem": N_ELEM, "n_gp": N_GP})
    law_m.set_C_mandel(M, shear_order)
    law_v.set_C_voigt(C_p1)
    e, g = _all_points()
    F = _F_samples(rng, len(e))
    S_m, C_m = _eval_field(law_m, F, e, g)
    S_v, C_v = _eval_field(law_v, F, e, g)
    np.testing.assert_allclose(S_m, S_v, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(C_m, C_v, rtol=1e-13, atol=1e-12)


def test_isotropic_mandel_shear_diagonal_is_2mu():
    """Convention anchor: isotropic Mandel shear diagonal 2μ -> Pattern-1 μ."""
    lam, mu = 100.0, 30.0
    M = np.zeros((6, 6))
    M[:3, :3] = lam
    M += 2 * mu * np.eye(6)
    P1 = mandel_to_voigt_pattern1(M, "23-13-12")
    np.testing.assert_allclose(np.diag(P1)[3:], mu, rtol=1e-15)
    np.testing.assert_allclose(np.diag(P1)[:3], lam + 2 * mu, rtol=1e-15)


def test_validation_errors():
    C = _ortho_C_voigt()
    law = ElasticField({"C_voigt": C, "n_elem": N_ELEM, "n_gp": N_GP})
    with pytest.raises(ValueError, match="must have shape"):
        law.set_C_voigt(np.broadcast_to(C, (N_ELEM + 1, 6, 6)))
    with pytest.raises(ValueError, match="must have shape"):
        law.set_C_voigt(np.broadcast_to(C, (N_ELEM, N_GP - 1, 6, 6)))
    with pytest.raises(ValueError, match="must have shape"):
        law.set_C_voigt(np.eye(5))
    with pytest.raises(TypeError, match="real numeric"):
        law.set_C_voigt(C.astype(complex))
    with pytest.raises(TypeError, match="real numeric"):
        law.set_C_voigt(np.array([[object()] * 6] * 6))
    bad = C.copy()
    bad[0, 1] += 1.0
    with pytest.raises(ValueError, match="not symmetric"):
        law.set_C_voigt(bad)
    field = np.broadcast_to(C, (N_ELEM, N_GP, 6, 6)).copy()
    field[3, 5] = -C
    with pytest.raises(ValueError, match=r"not positive definite at \(element, gp\) = \(3, 5\)"):
        law.set_C_voigt(field)
    field[3, 5] = C
    field[2, 1, 4, 4] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        law.set_C_voigt(field)
    with pytest.raises(ValueError, match="shear_order"):
        law.set_C_mandel(C, "xy-xz-yz")
    # a failed fill leaves the previous field untouched
    np.testing.assert_allclose(law.get_C_voigt(), np.broadcast_to(C, (N_ELEM, N_GP, 6, 6)), rtol=0)
    assert law.n_fills == 1

    unalloc = ElasticField({"C_voigt": C})
    assert not unalloc.is_allocated
    with pytest.raises(RuntimeError, match="not allocated"):
        unalloc.set_C_voigt(C)
    unalloc.allocate(N_ELEM, N_GP)
    unalloc.allocate(N_ELEM, N_GP)  # idempotent
    with pytest.raises(ValueError, match="cannot re-allocate"):
        unalloc.allocate(N_ELEM + 1, N_GP)
    with pytest.raises(ValueError, match="C_voigt"):
        ElasticField({"rho": 1.0})
    with pytest.raises(ValueError, match="both"):
        ElasticField({"C_voigt": C, "n_elem": 3})


def test_builder_and_evp_wrapper_delegation():
    """``model: field`` resolves to ElasticField; the EVP wrapper delegates by index."""
    from ticonstit import Mat_Obj_builder as mob

    assert mob._resolve_elastic_cls({"model": "field"}) is ElasticField
    objs = mob.build_material_objects(
        [
            {
                "id": 0,
                "type": "Elastic",
                "Elastic": {"model": "field", "C_voigt": _ortho_C_voigt().tolist(), "rho": 1.0},
            }
        ]
    )
    wrapper = objs[0] if isinstance(objs, (list, tuple)) else next(iter(objs.values()))
    assert wrapper._has_gp_elastic_eval_pk2 is True
    assert wrapper._has_aniso_elastic_eval_pk2 is False
    assert wrapper.requires_history is False
    law = wrapper.StressModel.elastic
    assert isinstance(law, ElasticField)
    law.allocate(N_ELEM, N_GP)
    rng = np.random.default_rng(3)
    C_a = _random_spd_field(rng, (N_ELEM, N_GP))
    law.set_C_voigt(C_a)
    e, g = _all_points()
    F = _F_samples(rng, len(e))
    n = len(e)
    F_in = ti.Matrix.field(3, 3, ti.f64, shape=n)
    e_in = ti.field(ti.i32, shape=n)
    g_in = ti.field(ti.i32, shape=n)
    S_out = ti.Matrix.field(3, 3, ti.f64, shape=n)
    F_in.from_numpy(F)
    e_in.from_numpy(e.astype(np.int32))
    g_in.from_numpy(g.astype(np.int32))

    @ti.kernel
    def run():
        for i in range(n):
            S, _C = wrapper.eval_pk2_gp(F_in[i], e_in[i], g_in[i])
            S_out[i] = S

    run()
    S = S_out.to_numpy()
    for k, (ei, gi) in enumerate(zip(e, g)):
        np.testing.assert_allclose(S[k], _svk_reference(C_a[ei, gi], F[k]), rtol=1e-11, atol=1e-12)


def test_small_strain_get_Lmat_gp_is_pattern2_and_matches_tensor_contraction():
    """``get_Lmat_gp`` (direct and through the EVP wrapper) returns the stored
    Pattern-2 C, so ``σ_v = C @ ε_v`` (tensorial Voigt ε) equals ``C4 : ε``
    and isotropic input reproduces ``ElasticIsotropic.get_Lmat(is_eng=2)``."""
    from ticonstit import Mat_Obj_builder as mob
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    rng = np.random.default_rng(4)
    objs = mob.build_material_objects(
        [{"id": 0, "type": "Elastic",
          "Elastic": {"model": "field", "C_voigt": _ortho_C_voigt().tolist(), "rho": 1.0}}]
    )  # fmt: skip
    wrapper = objs[0] if isinstance(objs, (list, tuple)) else next(iter(objs.values()))
    law = wrapper.StressModel.elastic
    law.allocate(N_ELEM, N_GP)
    C_a = _random_spd_field(rng, (N_ELEM, N_GP))
    law.set_C_voigt(C_a)
    e, g = _all_points()
    n = len(e)
    e_in = ti.field(ti.i32, shape=n)
    g_in = ti.field(ti.i32, shape=n)
    C_law = ti.Matrix.field(6, 6, ti.f64, shape=n)
    C_wrap = ti.Matrix.field(6, 6, ti.f64, shape=n)
    e_in.from_numpy(e.astype(np.int32))
    g_in.from_numpy(g.astype(np.int32))

    @ti.kernel
    def run():
        for i in range(n):
            C_law[i] = law.get_Lmat_gp(e_in[i], g_in[i])
            C_wrap[i] = wrapper.get_Lmat_gp(e_in[i], g_in[i])

    run()
    C_l, C_w = C_law.to_numpy(), C_wrap.to_numpy()
    np.testing.assert_array_equal(C_l, C_w)
    for k, (ei, gi) in enumerate(zip(e, g)):
        eps = 0.5 * (lambda a: a + a.T)(1e-3 * rng.normal(size=(3, 3)))
        eps_v = np.array([eps[0, 0], eps[1, 1], eps[2, 2], eps[0, 1], eps[0, 2], eps[1, 2]])
        sig = np.einsum("ijkl,kl->ij", voigt_pattern1_to_tensor4(C_a[ei, gi]), eps)
        sig_v = np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[0, 1], sig[0, 2], sig[1, 2]])
        np.testing.assert_allclose(
            C_l[k] @ eps_v, sig_v, rtol=1e-12, atol=1e-12 * np.abs(sig_v).max()
        )

    # isotropic: the field's small-strain matrix IS ElasticIsotropic.get_Lmat(is_eng=2)
    E_mod, nu = 70.0, 0.3
    iso = ElasticIsotropic({"E": E_mod, "nu": nu, "rho": 1.0})
    lam, mu = iso.Lame, iso.mu
    C_iso = np.zeros((6, 6))
    C_iso[:3, :3] = lam
    C_iso[range(3), range(3)] = lam + 2 * mu
    C_iso[range(3, 6), range(3, 6)] = mu
    law.set_C_voigt(C_iso)
    L_out = ti.Matrix.field(6, 6, ti.f64, shape=())

    @ti.kernel
    def lmat():
        L_out[None] = iso.get_Lmat(2)
        C_law[0] = law.get_Lmat_gp(0, 0)

    lmat()
    np.testing.assert_allclose(C_law.to_numpy()[0], L_out.to_numpy(), rtol=1e-14, atol=0)
