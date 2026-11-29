"""Deviatoric spall closure of the EVP_Uni return, its tangents and the damage-coupling brick.

``mean_stress_unilateral`` scales the deviatoric stress (hence the physical flow stress) by ``wt`` while the
mean stress is tensile and leaves it intact in compression; the return itself is effective, so
the closure never changes the plastic flow. ``none`` keeps the pre-closure stresses bitwise.
"""

import gc
import hashlib

import numpy as np
import pytest
import taichi as ti

_V6 = ti.types.vector(6, ti.f64)
_OUT = ti.types.vector(8, ti.f64)
_M66 = ti.types.matrix(6, 6, ti.f64)

_MATERIAL = {
    "id": 0,
    "type": "PowerLawSimp",
    "Elastic": {"E": 200e9, "nu": 0.3, "rho": 7800.0},
    "Plastic": {"sigma0": 400e6, "K": 0.0, "n": 1.0},
    "Thermal": {"specific_heat": 477.0, "QT_factor": 0.0},
}
# Canonical PF-CZM card (xi = 2), so the pins do not depend on the Zhang normalization.
_PF_CZM = {
    "Gc": 2.7e3,
    "ell": 5.0e-4,
    "kappa": 1e-8,
    "xi": 2.0,
    "m": 2.5,
    "a1": 2.0,
    "a2": 0.1748,
    "a3": 0.0,
    "eta_d": 0.0,
    "c_alpha": np.pi,
    "dev_degradation_beta": 1.0,
}
_D_T = 0.2
_STRESS0 = [0.0] * 6
# Strain increments (dt = 1): mean tension with a small or a yielding shear, and compression.
_TENSION_ELASTIC = [3e-4, 1e-4, 1e-4, 2e-4, 0.0, 0.0]
_TENSION_PLASTIC = [3e-4, 1e-4, 1e-4, 1.2e-3, 0.0, 0.0]
_COMPRESSION_PLASTIC = [-3e-4, -1e-4, -1e-4, 2.5e-3, 0.0, 0.0]

# Pre-closure EVP_Uni output (base e44e51e37) for (stress[6], peeq, VM) at d_t = _D_T.
# compression_plastic re-recorded for the shared radial-return multiplier with the relative
# residual stop (D43): its multiplier, shear stress and VM moved by one ulp.
_PRE_CLOSURE = {
    "tension_elastic": [
        "0x1.06ba4174cb3bfp+26",
        "0x1.22b45b8720508p+25",
        "0x1.22b45b872050ap+25",
        "0x1.d5804ec4ec4ecp+24",
        "0x0.0p+0",
        "0x0.0p+0",
        "0x0.0p+0",
        "0x1.d5804ec4ec4ebp+25",
    ],
    "tension_plastic": [
        "0x1.06ba4174cb3bfp+26",
        "0x1.22b45b8720508p+25",
        "0x1.22b45b872050ap+25",
        "0x1.60203b13b13b0p+27",
        "0x0.0p+0",
        "0x0.0p+0",
        "0x0.0p+0",
        "0x1.325bc8846300dp+28",
    ],
    "compression_plastic": [
        "-0x1.6cd3878888016p+26",
        "-0x1.266c8c3bbbff4p+26",
        "-0x1.266c8c3bbbff5p+26",
        "0x1.b803a29ffb0d0p+27",
        "0x0.0p+0",
        "0x0.0p+0",
        "0x1.2f2b1aaa6618dp-10",
        "0x1.7d783ffffffffp+28",
    ],
}
# sha1 of the (get_Cep_cpp at that stress, get_Cep_cpp_alg from rest) pair. Compression:
# the algorithmic tangent now reads the effective state of the return (one ulp, 5.7e-17
# relative, off the pre-closure base e44e51e37 in four entries).
_PRE_CLOSURE_TANGENT_SHA1 = {
    "tension_elastic": "f9dd970dfbc4e201cea47ddb8cc6d31f20482c71",
    "tension_plastic": "f9dd970dfbc4e201cea47ddb8cc6d31f20482c71",
    "compression_plastic": "54d9114ecab6d4161eadfa5824346ef09b072a70",
}


@pytest.fixture(scope="module")
def env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import EVP_Uni
    from ticonstit.bricks import damage_coupling
    from ticonstit.PFF.decomposition_adapter import SPALL
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    def make(closure):
        spall = UniPF_Frac(
            dict(_PF_CZM),
            SPALL(StrainEnergyDecomposition(ti_type=ti.f64)),
            drive_mode="vol+",
            ti_type=ti.f64,
        )
        sm = SM_factory.StressModel(
            _MATERIAL,
            ElasticIsotropic,
            ThermalIsotropic,
            PowerLawSimp,
            PF_model=[spall],
            EOS=None,
            ti_type=ti.f64,
        )
        return EVP_Uni.constitutive_model(
            sm, is_eng=2, ti_type=ti.f64, deviatoric_spall_closure=closure
        )

    models = {name: make(name) for name in ("none", "mean_stress_unilateral")}
    yield {"models": models, "dc": damage_coupling}
    gc.collect()
    ti.reset()


_KERNELS: dict = {}


def _cpp(model, D, d_t=_D_T, stress=_STRESS0):
    """``Closest_Point_Projection`` (dt = 1) -> ``(stress[6], peeq, VM)``."""
    key = ("cpp", id(model))
    if key not in _KERNELS:

        @ti.kernel
        def run(D: _V6, stress: _V6, d_t: ti.f64) -> _OUT:
            s, p, _e, _t, vm, _ep = model.Closest_Point_Projection(
                D, stress, 0.0, 293.0, 1.0, d_s=0.0, d_t=d_t
            )
            r = ti.Vector.zero(ti.f64, 8)
            for i in ti.static(range(6)):
                r[i] = s[i]
            r[6] = p
            r[7] = vm
            return r

        _KERNELS[key] = run
    return _KERNELS[key](D, stress, d_t).to_numpy()


def _tangents(model, D, stress, d_t=_D_T):
    """``(get_Cep_cpp, get_Cep_cpp_alg)`` at ``stress`` (continuum) / from rest (algorithmic)."""
    key = ("cep", id(model))
    if key not in _KERNELS:

        @ti.kernel
        def run(D: _V6, stress: _V6, d_t: ti.f64, out: ti.types.ndarray(dtype=_M66, ndim=1)):
            out[0] = model.get_Cep_cpp(stress, 0.0, 293.0, 0.0, 1.0, d_s=0.0, d_t=d_t)
            zero = ti.Vector.zero(ti.f64, 6)
            out[1] = model.get_Cep_cpp_alg(D, zero, 0.0, 293.0, 1.0, d_s=0.0, d_t=d_t)

        _KERNELS[key] = run
    out = ti.ndarray(dtype=_M66, shape=2)
    _KERNELS[key](D, stress, d_t, out)
    arr = out.to_numpy()
    return arr[0], arr[1]


def _dev(stress):
    s = np.asarray(stress[:6], dtype=float)
    h = s[:3].sum() / 3.0
    return s - h * np.array([1, 1, 1, 0, 0, 0.0]), h


def _wt(env):
    model = env["models"]["none"]

    @ti.kernel
    def wt() -> ti.f64:
        return model.PF_Spall.degradation(_D_T)

    return wt()


# ---------------------------------------------------------------------------
# Registry and injection
# ---------------------------------------------------------------------------


def test_registry_resolves_names_and_injected_funcs(env):
    dc = env["dc"]
    assert dc.DEFAULT_DEVIATORIC_SPALL_CLOSURE == "none"
    assert dc.resolve_deviatoric_spall_closure("NONE") is dc.spall_closure_none
    assert dc.resolve_deviatoric_spall_closure(dc.spall_closure_mean_stress_unilateral) is (
        dc.spall_closure_mean_stress_unilateral
    )
    with pytest.raises(ValueError, match="registered"):
        dc.resolve_deviatoric_spall_closure("no_such_closure")

    @ti.func
    def halve(ws, wt, h):
        return 0.5 * ws

    dc.register_deviatoric_spall_closure("test_halve", halve)
    try:
        brick = dc.PFDamageCoupling(
            pf_spall=env["models"]["none"].PF_Spall,
            has_spall=True,
            deviatoric_spall_closure="test_halve",
        )

        @ti.kernel
        def weight() -> ti.f64:
            return brick.deviatoric_weight(0.8, 0.3, -1.0)

        assert weight() == 0.4
    finally:
        dc.DEVIATORIC_SPALL_CLOSURES.pop("test_halve")


def test_closure_is_off_when_coupled_mode_already_carries_spall(env):
    dc = env["dc"]
    assert dc.spall_closure_active(has_asb=False, has_spall=True, combined=False)
    assert dc.spall_closure_active(has_asb=False, has_spall=True, combined=True)
    assert dc.spall_closure_active(has_asb=True, has_spall=True, combined=False)
    assert not dc.spall_closure_active(has_asb=True, has_spall=True, combined=True)
    assert not dc.spall_closure_active(has_asb=True, has_spall=False, combined=False)


# ---------------------------------------------------------------------------
# Stress return
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "D"),
    [
        ("tension_elastic", _TENSION_ELASTIC),
        ("tension_plastic", _TENSION_PLASTIC),
        ("compression_plastic", _COMPRESSION_PLASTIC),
    ],
)
def test_none_reproduces_the_pre_closure_return_bitwise(env, case, D):
    got = _cpp(env["models"]["none"], D)
    golden = [float.fromhex(x) for x in _PRE_CLOSURE[case]]
    if ti.lang.impl.current_cfg().arch != ti.arm64:
        # The goldens and the digest were recorded on arm64 CPU. CUDA contracts multiply-adds
        # even with fast_math off and misses a stress entry by about two ulps of that entry,
        # so elsewhere the return gets 8 ulps of the largest golden entry and the tangent
        # digest, which only an identical arithmetic can reproduce, is not checked.
        tol = 8.0 * np.spacing(float(np.max(np.abs(golden))))
        np.testing.assert_allclose(got, golden, rtol=0.0, atol=tol)
        return
    assert got.tolist() == golden
    cep, alg = _tangents(env["models"]["none"], D, got[:6])
    digest = hashlib.sha1(np.stack([cep, alg]).tobytes()).hexdigest()
    assert digest == _PRE_CLOSURE_TANGENT_SHA1[case]


def test_tension_degrades_the_deviator_by_the_spall_factor(env):
    wt = _wt(env)
    assert 0.3 < wt < 0.9
    none = _cpp(env["models"]["none"], _TENSION_ELASTIC)
    amor = _cpp(env["models"]["mean_stress_unilateral"], _TENSION_ELASTIC)
    s_none, h_none = _dev(none)
    s_amor, h_amor = _dev(amor)
    assert h_none > 0.0
    assert h_amor == pytest.approx(h_none, rel=1e-14)  # volumetric split unchanged
    np.testing.assert_allclose(s_amor, wt * s_none, rtol=1e-13, atol=1e-6)
    assert amor[7] == pytest.approx(wt * none[7], rel=1e-13)


def test_tension_never_degrades_the_yield_test(env):
    """Effective-stress return: the closure scales the result, not the criterion (no ``wt^2``)."""
    wt = _wt(env)
    none = _cpp(env["models"]["none"], _TENSION_PLASTIC)
    amor = _cpp(env["models"]["mean_stress_unilateral"], _TENSION_PLASTIC)
    assert none[6] == 0.0, "the intact-yield probe must stay elastic"
    assert amor[6] == 0.0, "damage must not trigger plastic flow"
    assert amor[7] == pytest.approx(wt * none[7], rel=1e-13)


def test_compression_restores_the_deviator_and_yield_bitwise(env):
    none = _cpp(env["models"]["none"], _COMPRESSION_PLASTIC)
    amor = _cpp(env["models"]["mean_stress_unilateral"], _COMPRESSION_PLASTIC)
    assert _dev(none)[1] < 0.0 and none[6] > 0.0
    assert amor.tolist() == none.tolist()


def test_intact_spall_is_a_bitwise_no_op(env):
    none = _cpp(env["models"]["none"], _TENSION_PLASTIC, d_t=0.0)
    amor = _cpp(env["models"]["mean_stress_unilateral"], _TENSION_PLASTIC, d_t=0.0)
    assert amor.tolist() == none.tolist()


# ---------------------------------------------------------------------------
# Tangents and the brick
# ---------------------------------------------------------------------------


def _vol_block():
    v = np.array([1, 1, 1, 0, 0, 0.0])
    return np.outer(v, v)


def test_tangents_follow_the_stress_branch(env):
    wt = _wt(env)
    vv = _vol_block()
    tension = _cpp(env["models"]["none"], _TENSION_ELASTIC)[:6]
    c_none, a_none = _tangents(env["models"]["none"], _TENSION_ELASTIC, tension)
    c_amor, a_amor = _tangents(env["models"]["mean_stress_unilateral"], _TENSION_ELASTIC, tension)
    for none, amor in ((c_none, c_amor), (a_none, a_amor)):
        vol = (vv * none).sum() / 9.0 * vv  # K-like block, identical in both
        np.testing.assert_allclose(amor - vol, wt * (none - vol), rtol=1e-12, atol=1e-3)
    compression = _cpp(env["models"]["none"], _COMPRESSION_PLASTIC)[:6]
    c_none, a_none = _tangents(env["models"]["none"], _COMPRESSION_PLASTIC, compression)
    c_amor, a_amor = _tangents(
        env["models"]["mean_stress_unilateral"], _COMPRESSION_PLASTIC, compression
    )
    # ws_eff == 1 exactly, but a runtime weight can change FMA contraction: ulp-level only.
    np.testing.assert_allclose(c_amor, c_none, rtol=1e-14, atol=1e-4)
    np.testing.assert_allclose(a_amor, a_none, rtol=1e-14, atol=1e-4)


def test_algorithmic_tangent_matches_finite_differences_in_tension(env):
    model = env["models"]["mean_stress_unilateral"]
    _c, alg = _tangents(model, _TENSION_ELASTIC, _STRESS0)
    eps = 1e-9
    fd = np.zeros((6, 6))
    for j in range(6):
        dp = list(_TENSION_ELASTIC)
        dm = list(_TENSION_ELASTIC)
        dp[j] += eps
        dm[j] -= eps
        fd[:, j] = (_cpp(model, dp)[:6] - _cpp(model, dm)[:6]) / (2.0 * eps)
    np.testing.assert_allclose(alg, fd, rtol=1e-5, atol=1e-5 * np.abs(fd).max())


def test_brick_matches_the_internal_split(env):
    dc = env["dc"]
    for name, model in env["models"].items():
        brick = dc.PFDamageCoupling.from_constitutive(model)
        assert brick.deviatoric_spall_closure == name

        @ti.kernel
        def degrade(s: _V6) -> _V6:
            return brick.degrade_stress(s, 0.0, _D_T)

        intact = _cpp(model, _TENSION_ELASTIC, d_t=0.0)[:6]
        internal = _cpp(model, _TENSION_ELASTIC)[:6]
        np.testing.assert_allclose(degrade(intact).to_numpy(), internal, rtol=1e-13, atol=1e-3)


@pytest.mark.parametrize("closure", [None, "none", "mean_stress_unilateral"])
def test_builder_threads_the_selection(env, closure):
    from ticonstit.Mat_Obj_builder import build_material

    params = {k: v for k, v in _PF_CZM.items() if k not in ("c_alpha", "dev_degradation_beta")}
    pf = {"pf_type": "spall", "params": {"model": "canonical", **params}}
    if closure is not None:
        pf["deviatoric_spall_closure"] = closure
    model = build_material({**_MATERIAL, "PF_model": pf})
    assert model.deviatoric_spall_closure == (closure or "none")
