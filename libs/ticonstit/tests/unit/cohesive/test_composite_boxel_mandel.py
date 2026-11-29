"""Mandel-form composite-boxel algebra against the tensor-form routes, and its Taichi twins in f64 and f32."""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels below.

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.CompositeBoxel import (
    linear_composite_boxel,
    pure_voxel_operators,
    recover_linear_pair_fields,
)
from ticonstit.CompositeBoxelMandel import (
    acoustic_mandel,
    acoustic_mandel_ti,
    bulk_modulus_mandel,
    bulk_modulus_mandel_ti,
    cohesive_condensed_stiffness_mandel,
    cohesive_condensed_stiffness_mandel_ti,
    laminate_condense_mandel,
    laminate_condense_mandel_ti,
    laminate_constituent_strains_mandel,
    laminate_constituent_strains_mandel_ti,
    mandel_basis,
    mandel_to_pattern2,
    mandel_to_pattern2_ti,
    mandel_to_sym_ti,
    sym_to_mandel,
    sym_to_mandel_ti,
)
from ticonstit.CompositeCohesive import (
    cohesive_boxel_jump,
    cohesive_boxel_jump_ti,
    cohesive_penalty_stiffness,
    condense_cohesive_boxel,
    interface_secant_stiffness,
)
from ticonstit.utils.elastic_tensor import (
    bulk_modulus_from_voigt_pattern2,
    mandel_to_tensor4,
    tensor4_to_mandel,
    tensor4_to_voigt_pattern2,
)
from ticonstit.utils.math_utils import from_voigt, to_voigt

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


def _rng(seed=0):
    return np.random.default_rng(seed)


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _aniso(rng, scale=1.0):
    raw = rng.normal(size=(6, 6))
    return mandel_to_tensor4(raw @ raw.T + np.diag([20.0, 12.0, 8.0, 4.5, 3.5, 2.5]) * scale)


def _sym(rng, scale=1.0):
    a = rng.normal(size=(3, 3)) * scale
    return 0.5 * (a + a.T)


class TestHostReferences:
    def test_basis_maps_sym_outer_products_and_pattern2_matches(self):
        rng = _rng(1)
        n, v = _unit(rng.normal(size=3)), rng.normal(size=3)
        N = mandel_basis(n)
        np.testing.assert_allclose(N @ v, sym_to_mandel(0.5 * (np.outer(v, n) + np.outer(n, v))))
        C = _aniso(rng)
        np.testing.assert_allclose(
            mandel_to_pattern2(tensor4_to_mandel(C)), tensor4_to_voigt_pattern2(C)
        )
        # contraction identity: (C : eps) in Mandel == C_M eps_M
        eps = _sym(rng)
        sig = np.einsum("ijkl,kl->ij", C, eps)
        np.testing.assert_allclose(tensor4_to_mandel(C) @ sym_to_mandel(eps), sym_to_mandel(sig))

    def test_acoustic_and_bulk_match_the_tensor_forms(self):
        rng = _rng(2)
        C = _aniso(rng)
        n = _unit(rng.normal(size=3))
        C6 = tensor4_to_mandel(C)
        np.testing.assert_allclose(
            acoustic_mandel(C6, n), pure_voxel_operators(C, n).acoustic_eff, rtol=1e-13
        )
        assert bulk_modulus_mandel(C6) == pytest.approx(
            bulk_modulus_from_voigt_pattern2(tensor4_to_voigt_pattern2(C)), rel=1e-13
        )

    @pytest.mark.parametrize("w,contact", [(1.0, False), (0.3, False), (0.3, True), (1e-6, False)])
    def test_cohesive_condensation_matches_condense_cohesive_boxel(self, w, contact):
        rng = _rng(3)
        C = _aniso(rng)
        n = _unit(rng.normal(size=3))
        ops = pure_voxel_operators(C, n)
        eta, beta = 7.0, 100.0
        K_n, K_s = cohesive_penalty_stiffness(ops.acoustic_eff, n, eta, beta)
        ref = condense_cohesive_boxel(
            ops, eta_Gamma=eta, K_Gamma=interface_secant_stiffness(n, K_n, K_s, w, contact)
        )
        got = cohesive_condensed_stiffness_mandel(
            tensor4_to_mandel(C), n, eta, K_n, K_s, w, contact
        )
        np.testing.assert_allclose(
            got, tensor4_to_mandel(ref.C_box_tensor), rtol=1e-11, atol=1e-11 * np.abs(got).max()
        )

    @pytest.mark.parametrize("c_plus", [0.0, 0.5, 1.0])
    def test_laminate_condensation_and_recovery_match_composite_boxel(self, c_plus):
        rng = _rng(4)
        C_p, C_m = _aniso(rng), _aniso(rng, 0.5)
        n = _unit(rng.normal(size=3))
        res = linear_composite_boxel(C_p, C_m, c_plus, n)
        got = laminate_condense_mandel(tensor4_to_mandel(C_p), tensor4_to_mandel(C_m), c_plus, n)
        np.testing.assert_allclose(
            got, tensor4_to_mandel(res.C_eff_tensor), rtol=1e-11, atol=1e-11 * np.abs(got).max()
        )
        eps = _sym(rng, 1e-3)
        fields = recover_linear_pair_fields(C_p, C_m, c_plus, n, eps)
        ep, em, _a = laminate_constituent_strains_mandel(
            tensor4_to_mandel(C_p), tensor4_to_mandel(C_m), c_plus, n, sym_to_mandel(eps)
        )
        np.testing.assert_allclose(ep, sym_to_mandel(fields.strain_plus), rtol=1e-11, atol=1e-14)
        np.testing.assert_allclose(em, sym_to_mandel(fields.strain_minus), rtol=1e-11, atol=1e-14)

    def test_degraded_constituent_before_the_laminate_collapses_the_fiber_direction(self):
        """Degrading the fiber plane before the laminate drops the stiffness along the fibers."""
        rng = _rng(5)
        C_y, C_mtx = _aniso(rng), _aniso(rng, 0.3)
        a = np.array([1.0, 0.0, 0.0])
        n = _unit([0.0, 1.0, 1.0])
        C6_y = tensor4_to_mandel(C_y)
        eta, beta = 5.0, 100.0
        K_n, K_s = cohesive_penalty_stiffness(acoustic_mandel(C6_y, a), a, eta, beta)
        intact = laminate_condense_mandel(C6_y, tensor4_to_mandel(C_mtx), 0.6, n)
        broken_y = cohesive_condensed_stiffness_mandel(C6_y, a, eta, K_n, K_s, 1e-6, False)
        broken = laminate_condense_mandel(broken_y, tensor4_to_mandel(C_mtx), 0.6, n)
        aa = sym_to_mandel(np.outer(a, a))
        assert aa @ broken @ aa < 0.6 * (aa @ intact @ aa)
        # and with the plane intact (w = 1) the laminate only feels the penalty compliance
        soft = laminate_condense_mandel(
            cohesive_condensed_stiffness_mandel(C6_y, a, eta, K_n, K_s, 1.0, False),
            tensor4_to_mandel(C_mtx),
            0.6,
            n,
        )
        assert abs(aa @ soft @ aa - aa @ intact @ aa) < 3.0 / beta * (aa @ intact @ aa)


@pytest.fixture
def _ti_init():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield


def test_device_twins_match_the_host(_ti_init):
    rng = _rng(9)
    C_p, C_m = _aniso(rng), _aniso(rng, 0.4)
    C_p6, C_m6 = tensor4_to_mandel(C_p), tensor4_to_mandel(C_m)
    n, a = _unit(rng.normal(size=3)), _unit(rng.normal(size=3))
    eps = _sym(rng, 1e-3)
    eta, K_n, K_s, w, c_plus = 4.0, 3.0e5, 1.2e5, 0.37, 0.35
    Cp = ti.Matrix(C_p6.tolist())
    Cm = ti.Matrix(C_m6.tolist())
    nv = ti.Vector([float(x) for x in n])
    av = ti.Vector([float(x) for x in a])
    ev = ti.Matrix(eps.tolist())
    out66 = ti.Matrix.field(6, 6, ti.f64, shape=(4,))
    out33 = ti.Matrix.field(3, 3, ti.f64, shape=(2,))
    out6 = ti.Vector.field(6, ti.f64, shape=(3,))
    outs = ti.field(ti.f64, shape=(1,))

    @ti.kernel
    def run(contact: ti.i32):
        out66[0] = cohesive_condensed_stiffness_mandel_ti(Cp, av, eta, K_n, K_s, w, contact)
        out66[1] = laminate_condense_mandel_ti(Cp, Cm, c_plus, nv)
        out66[2] = mandel_to_pattern2_ti(Cp)
        out33[0] = acoustic_mandel_ti(Cp, nv)
        e6 = sym_to_mandel_ti(ev)
        out6[0] = e6
        ep, em = laminate_constituent_strains_mandel_ti(Cp, Cm, c_plus, nv, e6)
        out6[1] = ep
        out6[2] = em
        out33[1] = mandel_to_sym_ti(e6)
        outs[0] = bulk_modulus_mandel_ti(Cp)

    for contact in (0, 1):
        run(contact)
        got = out66.to_numpy()
        np.testing.assert_allclose(
            got[0],
            cohesive_condensed_stiffness_mandel(C_p6, a, eta, K_n, K_s, w, bool(contact)),
            rtol=1e-11,
            atol=1e-11 * np.abs(C_p6).max(),
        )
    got = out66.to_numpy()
    np.testing.assert_allclose(
        got[1],
        laminate_condense_mandel(C_p6, C_m6, c_plus, n),
        rtol=1e-11,
        atol=1e-11 * np.abs(C_p6).max(),
    )
    np.testing.assert_allclose(got[2], mandel_to_pattern2(C_p6), rtol=1e-14)
    np.testing.assert_allclose(out33.to_numpy()[0], acoustic_mandel(C_p6, n), rtol=1e-13)
    np.testing.assert_allclose(out33.to_numpy()[1], eps, rtol=1e-14, atol=1e-18)
    e6 = sym_to_mandel(eps)
    np.testing.assert_allclose(out6.to_numpy()[0], e6, rtol=1e-14)
    ep, em, _ = laminate_constituent_strains_mandel(C_p6, C_m6, c_plus, n, e6)
    np.testing.assert_allclose(out6.to_numpy()[1], ep, rtol=1e-11, atol=1e-15)
    np.testing.assert_allclose(out6.to_numpy()[2], em, rtol=1e-11, atol=1e-15)
    assert outs.to_numpy()[0] == pytest.approx(bulk_modulus_mandel(C_p6), rel=1e-14)


def test_f32_condensation_jump_and_tensor_roundtrip():
    """``TI_BACKEND=metal`` exercises native f32; the default runs f32 on the CPU."""
    gc.collect()
    ti.reset()
    arch = ti.metal if os.environ.get("TI_BACKEND") == "metal" else ti.cpu
    gc.collect()
    ti.init(arch=arch, default_fp=ti.f32, **_TI_CACHE, enable_fallback=False)
    n = np.array([0.3, 0.4, np.sqrt(0.75)], dtype=np.float32)
    n_host = n.astype(np.float64)
    n_host /= np.linalg.norm(n_host)
    C = np.diag([200.0, 170.0, 150.0, 60.0, 50.0, 40.0]).astype(np.float32)
    A = np.diag([70.0, 80.0, 90.0]).astype(np.float32)
    e = np.array(
        [[0.01, 0.002, 0.003], [0.002, -0.004, 0.005], [0.003, 0.005, 0.007]], dtype=np.float32
    )
    cf = ti.Matrix.field(6, 6, ti.f32, shape=())
    af = ti.Matrix.field(3, 3, ti.f32, shape=())
    ef = ti.Matrix.field(3, 3, ti.f32, shape=())
    nf = ti.Vector.field(3, ti.f32, shape=())
    out = ti.Matrix.field(6, 6, ti.f32, shape=())
    jump = ti.Vector.field(3, ti.f32, shape=())
    restored = ti.Matrix.field(3, 3, ti.f32, shape=())
    cf.from_numpy(C)
    af.from_numpy(A)
    ef.from_numpy(e)
    nf.from_numpy(n)

    @ti.kernel
    def evaluate(w: ti.f32, contact: ti.i32):
        out[None] = cohesive_condensed_stiffness_mandel_ti(
            cf[None], nf[None], 2.0, 500.0, 300.0, w, contact
        )
        jump[None] = cohesive_boxel_jump_ti(
            nf[None], af[None], 2.0, 500.0, 300.0, w, contact, nf[None]
        )
        restored[None] = from_voigt(to_voigt(mandel_to_sym_ti(sym_to_mandel_ti(ef[None]))))

    for w in (1.0, 0.2, 0.001):
        for contact in (0, 1):
            evaluate(w, contact)
            expected = cohesive_condensed_stiffness_mandel(
                C, n_host, 2.0, 500.0, 300.0, w, bool(contact)
            )
            np.testing.assert_allclose(out.to_numpy(), expected, rtol=3e-5, atol=2e-5)
            expected_jump = cohesive_boxel_jump(n_host, A, 2.0, 500.0, 300.0, w, bool(contact), n)
            np.testing.assert_allclose(jump.to_numpy(), expected_jump, rtol=3e-5, atol=1e-8)
            np.testing.assert_allclose(restored.to_numpy(), e, rtol=3e-7, atol=1e-9)


def test_voigt_f64_input_survives_f32_default():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32, **_TI_CACHE)
    source = ti.Matrix.field(3, 3, ti.f64, shape=())
    restored = ti.Matrix.field(3, 3, ti.f64, shape=())
    a = np.array(
        [
            [1.000000000123, 2.000000000234, 3.000000000345],
            [2.000000000234, 4.000000000456, 5.000000000567],
            [3.000000000345, 5.000000000567, 6.000000000678],
        ]
    )
    source.from_numpy(a)

    @ti.kernel
    def evaluate():
        restored[None] = from_voigt(to_voigt(source[None]))

    evaluate()
    np.testing.assert_array_equal(restored.to_numpy(), a)
    assert np.max(np.abs(a - a.astype(np.float32))) > 1e-10
