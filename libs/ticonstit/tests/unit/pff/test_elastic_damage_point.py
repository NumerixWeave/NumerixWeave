"""``ElasticDamagePoint``: every derivative against central differences of the returned values,
and the values against the responses the staggered route uses."""

import gc

import numpy as np
import pytest
import taichi as ti

E, NU = 1000.0, 0.25
WEIGHT = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
AT2 = {"model": "at2_miehe", "Gc": 0.1, "ell": 0.2, "kappa": 1e-4}
AT1 = {
    "model": "canonical", "Gc": 0.1, "ell": 0.2, "kappa": 1e-4,
    "xi": 1.0, "m": 2.0, "a1": 2.0, "a2": -0.5, "a3": 0.0,
}  # fmt: skip
# Tension, compression with shear, and a mixed state; no principal value or trace near zero.
STRAINS = 1e-3 * np.array(
    [
        [2.0, 0.6, -0.4, 0.5, 0.3, -0.2],
        [-2.0, -0.7, 0.4, 0.6, -0.3, 0.2],
        [1.5, -1.0, 0.3, 0.8, 0.1, 0.4],
    ]
)
CASES = [
    ("asb", "isotropic"),
    ("spall", "isotropic"),
    ("spectral", "isotropic"),
    ("spectral", "spectral"),
    ("modal_amor", "isotropic"),
    ("modal_amor", "modal_amor"),
]


@pytest.fixture(autouse=True)
def program():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


def _law(pf_type, degradation, params):
    from ticonstit.Mat_Obj_builder import build_material

    card = {
        "id": 1,
        "type": "Elastic",
        "Elastic": {"E": E, "nu": NU, "rho": 1.0},
        "PF_model": {
            "pf_type": pf_type,
            "mechanical_degradation": degradation,
            "params": dict(params),
        },
    }
    return build_material(card, family="evp", ti_type=ti.f64)


def _evaluator(law):
    """``f(strain, d) -> dict`` of NumPy values from one compiled kernel."""
    from ticonstit.PFF.elastic_damage_point import ElasticDamagePoint

    point = ElasticDamagePoint(law)
    strain, sigma, dsigma, slope = (ti.Vector.field(6, ti.f64, shape=()) for _ in range(4))
    tangent = ti.Matrix.field(6, 6, ti.f64, shape=())
    d, psi = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=())

    @ti.kernel
    def run():
        s, C, ds = point.stress(strain[None], d[None])
        p, dp = point.drive(strain[None])
        sigma[None] = s
        tangent[None] = C
        dsigma[None] = ds
        psi[None] = p
        slope[None] = dp

    def evaluate(eps, damage):
        strain[None], d[None] = np.asarray(eps, dtype=np.float64), float(damage)
        run()
        return {
            "sigma": sigma.to_numpy(),
            "C": tangent.to_numpy(),
            "dsigma_dd": dsigma.to_numpy(),
            "psi": float(psi[None]),
            "dpsi": slope.to_numpy(),
        }

    return point, evaluate


@pytest.mark.parametrize("params", [AT2, AT1], ids=["at2", "at1"])
@pytest.mark.parametrize("pf_type, degradation", CASES)
def test_derivatives_match_central_differences(pf_type, degradation, params):
    _point, evaluate = _evaluator(_law(pf_type, degradation, params))
    h, h_d = 1e-7, 1e-6
    for eps in STRAINS:
        for damage in (0.0, 0.35, 0.9):
            at = evaluate(eps, damage)
            stiffness = np.zeros((6, 6))
            slope = np.zeros(6)
            for b in range(6):
                step = np.zeros(6)
                step[b] = h
                up, down = evaluate(eps + step, damage), evaluate(eps - step, damage)
                stiffness[:, b] = (up["sigma"] - down["sigma"]) / (2 * h)
                slope[b] = (up["psi"] - down["psi"]) / (2 * h)
            np.testing.assert_allclose(at["C"], stiffness, rtol=0, atol=1e-5 * E)
            np.testing.assert_allclose(WEIGHT * at["dpsi"], slope, rtol=0, atol=1e-5 * E * 1e-3)
            # One-sided at the ends of the damage range would clip; the law is smooth across 0.
            up, down = evaluate(eps, damage + h_d), evaluate(eps, damage - h_d)
            np.testing.assert_allclose(
                at["dsigma_dd"], (up["sigma"] - down["sigma"]) / (2 * h_d), rtol=0, atol=1e-6
            )


def _tensor(v):
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


@pytest.mark.parametrize("pf_type, degradation", CASES)
def test_values_are_those_of_the_staggered_route(pf_type, degradation):
    law = _law(pf_type, degradation, AT2)
    point, evaluate = _evaluator(law)
    lame, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
    bulk = lame + 2 * mu / 3
    damage = 0.4
    g = 1e-4 + (1 - 1e-4) * (1 - damage) ** 2
    for eps in STRAINS:
        tensor = _tensor(eps)
        trace = np.trace(tensor)
        deviator = tensor - trace / 3 * np.eye(3)
        roots = np.linalg.eigvalsh(tensor)
        amor = 0.5 * bulk * max(trace, 0.0) ** 2 + mu * np.sum(deviator**2)
        psi = {
            "asb": mu * np.sum(deviator**2),
            "spall": 0.5 * bulk * max(trace, 0.0) ** 2,
            "spectral": 0.5 * lame * max(trace, 0.0) ** 2
            + mu * np.sum(np.maximum(roots, 0.0) ** 2),
            # The isotropic modes are the volumetric one and five deviatoric ones.
            "modal_amor": amor,
        }[pf_type]
        at = evaluate(eps, damage)
        assert at["psi"] == pytest.approx(psi, rel=1e-9, abs=1e-15)
        intact = lame * trace * np.eye(3) + 2 * mu * tensor
        if degradation == "isotropic":
            stress = g * intact
        else:
            # Only the part that drives the crack carries the degradation.
            stress = intact + (g - 1.0) * _tensor(at["dpsi"])
        np.testing.assert_allclose(_tensor(at["sigma"]), stress, rtol=0, atol=1e-10 * E)
    assert point.symmetric == (degradation != "isotropic")


@pytest.mark.parametrize(
    "eps",
    [
        STRAINS[0],
        1e-3 * np.array([1e-6, 0.0, 0.0, 0.5, 0.3, -0.2]),
        STRAINS[2],
    ],
    ids=["tension", "shear", "mixed"],
)
def test_the_modal_split_keeps_f64_digits_under_an_f32_default(eps):
    """Where the volume grows all of the stress carries the drive: its slope is the intact stress.

    The stress of the law is the degraded one, from the same shear factor. The stiffness
    entries are 4, 2 and 2 (Lame constants 2 and 1), so only the conversion between Voigt and
    Mandel form has factors that f32 cannot hold. The shear case has a small positive trace,
    which keeps the volumetric mode open.
    """
    from ticonstit.Mat_Obj_builder import build_material
    from ticonstit.PFF.elastic_damage_point import ElasticDamagePoint

    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    card = {
        "id": 1,
        "type": "Elastic",
        "Elastic": {"E": 8.0 / 3.0, "nu": 1.0 / 3.0, "rho": 1.0},
        "PF_model": {
            "pf_type": "modal_amor",
            "mechanical_degradation": "modal_amor",
            "params": dict(AT2),
        },
    }
    law = build_material(card, family="evp", ti_type=ti.f64)
    point = ElasticDamagePoint(law)
    strain, slope, coupled = (ti.Vector.field(6, ti.f64, shape=()) for _ in range(3))
    tensor_strain, stress = (ti.Matrix.field(3, 3, ti.f64, shape=()) for _ in range(2))
    damage, g = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=())

    @ti.kernel
    def run():
        _psi, value = point.drive(strain[None])
        slope[None] = value
        point_stress, _C, _ds = point.stress(strain[None], damage[None])
        coupled[None] = point_stress
        law_stress, _C4, _pp, _pm = law.modal_amor_pf.eval_small_strain(
            tensor_strain[None], damage[None]
        )
        stress[None] = law_stress
        g[None] = point.pf.degradation(damage[None])

    tensor = _tensor(eps)
    strain[None], tensor_strain[None], damage[None] = eps, tensor.tolist(), 0.5
    run()
    intact = 2.0 * np.trace(tensor) * np.eye(3) + 2.0 * tensor
    exact = {"rtol": 1e-12, "atol": 1e-12 * np.abs(intact).max()}
    np.testing.assert_allclose(_tensor(slope.to_numpy()), intact, **exact)
    np.testing.assert_allclose(stress.to_numpy(), g[None] * intact, **exact)
    np.testing.assert_allclose(_tensor(coupled.to_numpy()), g[None] * intact, **exact)


def test_the_degradation_curvature_keeps_f64_digits_under_an_f32_default():
    """AT2 has ``g = kappa + (1 - kappa)(1 - d)^2``, so ``g'' = 2 (1 - kappa)``.

    ``kappa`` is a power of two that f32 holds exactly, while ``1 - kappa`` needs f64.
    """
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    kappa = 2.0**-30
    pf = _law("spall", "isotropic", {**AT2, "kappa": kappa}).PF_Spall
    d, curvature = ti.field(ti.f64, shape=()), ti.field(ti.f64, shape=())

    @ti.kernel
    def run():
        curvature[None] = pf.degradation_curvature(d[None])

    d[None] = 0.25
    run()
    assert curvature[None] == pytest.approx(2.0 * (1.0 - kappa), rel=1e-12)


def test_refusals():
    from ticonstit.PFF.elastic_damage_point import ElasticDamagePoint

    coupled = _law("coupled", "isotropic", {"asb": AT2, "spall": AT2})
    with pytest.raises(NotImplementedError, match="one phase-field model"):
        ElasticDamagePoint(coupled)
    second = _law("modal_amor", "modal_amor", {**AT2, "dev_degradation_beta": 2.0})
    with pytest.raises(NotImplementedError, match="dev_degradation_beta"):
        ElasticDamagePoint(second)
