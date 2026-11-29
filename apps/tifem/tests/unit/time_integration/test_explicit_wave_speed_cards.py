"""Every constitutive card the schema builds either gives a P-wave speed or is refused.

The explicit stable time step needs the pristine P-wave speed of every bulk material card that
owns elements. Each card family below is validated by ``MaterialConfig`` and built by
``MaterialFactory`` (real ticonstit objects); the explicit strategy must return the analytic
speed or raise the configuration error that names the card. No card may be skipped.
Cohesive laws own interface elements, not bulk ones, and stay out of the estimate.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")

RHO = 7800.0  # [kg/m^3]
E_YOUNG = 200.0e9  # [Pa]
NU = 0.3
LAME = E_YOUNG * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
MU = E_YOUNG / (2.0 * (1.0 + NU))
C_ISO = math.sqrt((LAME + 2.0 * MU) / RHO)
K_HYPER, MU_HYPER = 160.0e9, 80.0e9  # [Pa]
C_HYPER = math.sqrt((K_HYPER + 4.0 * MU_HYPER / 3.0) / RHO)

# Orthotropic stiffness without normal coupling (Pattern-1 Voigt, Pa): the largest plane-wave
# speed is the longitudinal one along x, sqrt(C11 / rho), and the trace/Mandel bound the
# estimate uses equals it (Mandel eigenvalues 200, 50, 50, 20, 20, 20 GPa; tr bound 220 GPa).
C11 = 200.0e9
C_ORTHO = [
    [C11, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 50.0e9, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 50.0e9, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 10.0e9, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 10.0e9, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 10.0e9],
]
C_ANISO = math.sqrt(C11 / RHO)

# Mie-Grueneisen copper: the EOS reference bulk modulus rho0 C0^2 governs.
E_CU, NU_CU, RHO_CU, C0_CU = 124.0e9, 0.34, 8960.0, 3940.0
MU_CU = E_CU / (2.0 * (1.0 + NU_CU))
C_EOS = math.sqrt((RHO_CU * C0_CU**2 + 4.0 * MU_CU / 3.0) / RHO_CU)

ELASTIC = {"E": E_YOUNG, "nu": NU, "rho": RHO}
THERMAL = {"QT_factor": 0.9, "specific_heat": 460.0, "thermal_expansion": 0.0}
JC = {
    "A": 350.0e6,
    "B": 275.0e6,
    "C": 0.022,
    "T_melt": 1793.0,
    "T_ref": 293.0,
    "edot0": 1.0,
    "m": 1.0,
    "n": 0.36,
}
VOCE = {
    "Q_inf": 200.0e6,
    "T_ref": 293.0,
    "alpha": 0.0,
    "b": 10.0,
    "edot0": 1.0,
    "m": 0.0,
    "sigma0": 400.0e6,
}
GTN = {"f_N": 0.04, "fc": 0.15, "ff": 0.25, "q1": 1.5, "q2": 1.0}
HILL = {"model": "hill48", "params": {"F": 0.5, "G": 0.5, "H": 0.5, "L": 1.5, "M": 1.5, "N": 1.5}}
PHYSICAL = {"Physical": {"rho": RHO}}


def _hyper(model, **params):
    return {"type": "HyperElastic", "HyperElastic": {"model": model, **params}, **PHYSICAL}


# name -> (card fields, analytic P-wave speed, or the refusal text)
CARDS = {
    "elastic_isotropic": ({"type": "Elastic", "Elastic": ELASTIC}, C_ISO),
    "elastic_anisotropic": (
        {"type": "Elastic", "Elastic": {"model": "anisotropic", "C_voigt": C_ORTHO}, **PHYSICAL},
        C_ANISO,
    ),
    "elastic_field": (
        {"type": "Elastic", "Elastic": {"model": "field", "C_voigt": C_ORTHO}, **PHYSICAL},
        "Elastic model 'field' is not supported under explicit dynamics",
    ),
    "neo_hookean": (_hyper("neo_hookean", mu=MU_HYPER, kappa=K_HYPER), C_HYPER),
    "stvenant_kirchhoff": (_hyper("stvenant_kirchhoff", mu=MU_HYPER, K=K_HYPER), C_HYPER),
    "log_strain_j2": (
        _hyper("log_strain_j2", mu=MU_HYPER, K=K_HYPER, H=1.0e9, tauy0=300.0e6),
        C_HYPER,
    ),
    "log_strain_hill": (
        _hyper(
            "log_strain_hill",
            mu=MU_HYPER,
            K=K_HYPER,
            H=1.0e9,
            tauy0=300.0e6,
            F=0.5,
            G=0.5,
            Hc=0.5,
            L=1.5,
            M=1.5,
            N=1.5,
        ),
        C_HYPER,
    ),
    "log_strain_associative": (
        _hyper(
            "log_strain_associative",
            mu=MU_HYPER,
            K=K_HYPER,
            Plastic={"type": "JohnsonCook", **JC},
        ),
        C_HYPER,
    ),
    "hgo": (
        _hyper("hgo", mu=1.0e5, kappa=5.0e5, fibers=[{"a0": [1, 0, 0], "k1": 2.0e4, "k2": 5.0}]),
        "HyperElastic model 'hgo' is not supported under explicit dynamics",
    ),
    "johnson_cook": (
        {"type": "JohnsonCook", "Elastic": ELASTIC, "Plastic": JC, "Thermal": THERMAL},
        C_ISO,
    ),
    "power_law_rate": (
        {
            "type": "PowerLawModel",
            "Elastic": ELASTIC,
            "Plastic": {
                "T_melt": 1793.0,
                "T_ref": 293.0,
                "edot0": 1.0,
                "eps0": 0.001,
                "k": 1.0,
                "m": 0.02,
                "n": 0.3,
                "sigma0": 350.0e6,
            },
            "Thermal": THERMAL,
        },
        C_ISO,
    ),
    "power_law_simple": (
        {
            "type": "PowerLawSimp",
            "Elastic": ELASTIC,
            "Plastic": {"K": 500.0e6, "n": 0.25, "sigma0": 250.0e6},
            "Thermal": THERMAL,
        },
        C_ISO,
    ),
    "voce": (
        {"type": "VoceHardening", "Elastic": ELASTIC, "Plastic": VOCE, "Thermal": THERMAL},
        C_ISO,
    ),
    "generated_swift_voce": (
        {
            "type": "SwiftVoce",
            "Elastic": ELASTIC,
            "Plastic": {"sigma0": 400.0e6, "Q_inf": 200.0e6, "b": 10.0, "K": 300.0e6},
            "Physical": {"cp": 460.0, "taylor_quinney": 0.0},
        },
        C_ISO,
    ),
    "generated_zerilli_armstrong": (
        {
            "type": "ZerilliArmstrong",
            "Elastic": ELASTIC,
            "Plastic": {
                "C0": 50.0e6,
                "C1": 900.0e6,
                "C2": 0.0,
                "C3": 3.0e-3,
                "C4": 0.0,
                "C5": 1.0e9,
                "n": 0.5,
            },
            "Physical": {"cp": 460.0, "taylor_quinney": 0.0},
        },
        C_ISO,
    ),
    "plastic_hill48_criterion": (
        {
            "type": "VoceHardening",
            "Elastic": ELASTIC,
            "Plastic": VOCE,
            "Thermal": THERMAL,
            "Criterion": HILL,
        },
        C_ISO,
    ),
    "anisotropic_elastic_plastic": (
        {
            "type": "JohnsonCook",
            "Elastic": {"model": "anisotropic", "C_voigt": C_ORTHO},
            "Plastic": JC,
            "Thermal": THERMAL,
            **PHYSICAL,
        },
        C_ANISO,
    ),
    "johnson_cook_eos": (
        {
            "type": "JohnsonCook",
            "Elastic": {"E": E_CU, "nu": NU_CU, "rho": RHO_CU},
            "Plastic": JC,
            "Thermal": THERMAL,
            "EOS": {"C0": C0_CU, "S1": 1.489, "a": 0.47, "gamma0": 1.99, "rho0": RHO_CU},
        },
        C_EOS,
    ),
    "gtn": (
        {
            "type": "VoceHardening",
            "Elastic": ELASTIC,
            "Plastic": VOCE,
            "Thermal": THERMAL,
            "GTN": GTN,
        },
        C_ISO,
    ),
    "generalized_gtn": (
        {
            "type": "VoceHardening",
            "Elastic": ELASTIC,
            "Plastic": VOCE,
            "Thermal": THERMAL,
            "GTN": GTN,
            "Criterion": HILL,
            "Behaviour": {"model": "GeneralizedAnisotropicGTN", "options": {"mode": "explicit"}},
        },
        C_ISO,
    ),
}


def _strategy(cards, materials, sim=None):
    from tifem.Sim_managers.strategies.explicit_dynamic import ExplicitDynamicStrategy

    strategy = ExplicitDynamicStrategy.__new__(ExplicitDynamicStrategy)
    strategy._config = SimpleNamespace(materials=cards)
    strategy._components = SimpleNamespace(materials=materials)
    strategy._sim = SimpleNamespace() if sim is None else sim
    return strategy


def _build(card_id, fields):
    import taichi as ti

    from tifem.Sim_managers.config.schema import MaterialConfig
    from tifem.Sim_managers.factories.material_factory import MaterialFactory

    card = MaterialConfig.model_validate({"id": card_id, "regions": [card_id], **fields})
    return card, MaterialFactory.create([card], ti_type=ti.f64)[card_id]


@pytest.mark.parametrize("name", list(CARDS))
def test_card_gives_its_wave_speed_or_is_refused(name):
    fields, expected = CARDS[name]
    card, material = _build(0, fields)
    strategy = _strategy([card], {0: material})
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=r"material card id=0 .*" + expected):
            strategy._max_material_wave_speed()
    else:
        assert strategy._max_material_wave_speed() == pytest.approx(expected, rel=1e-12)


def test_cohesive_card_is_outside_the_bulk_estimate():
    cohesive_fields = {
        "type": "Cohesive",
        "Cohesive": {
            "G_IIc": 800.0,
            "G_Ic": 280.0,
            "K_n": 1.0e14,
            "K_s": 1.0e14,
            "law": "bilinear",
            "sigma_n": 30.0e6,
            "sigma_s": 60.0e6,
        },
    }
    bulk, bulk_mat = _build(0, CARDS["elastic_isotropic"][0])
    cohesive, cohesive_mat = _build(1, cohesive_fields)
    strategy = _strategy([bulk, cohesive], {0: bulk_mat, 1: cohesive_mat})
    assert strategy._max_material_wave_speed() == pytest.approx(C_ISO, rel=1e-12)
    with pytest.raises(ValueError, match="no material card owning elements"):
        _strategy([cohesive], {1: cohesive_mat})._max_material_wave_speed()


def test_material_without_density_names_what_is_missing():
    """The schema always supplies a density; a law object without one is still refused."""
    card = SimpleNamespace(id=3, type="Elastic", Physical=None)
    material = SimpleNamespace(E=E_YOUNG, nu=NU)
    with pytest.raises(ValueError, match=r"id=3 \(type 'Elastic'\).*positive density"):
        _strategy([card], {3: material})._max_material_wave_speed()


def test_only_cards_that_own_elements_are_checked():
    """A refused card that owns no element is skipped; one that owns elements is not."""
    from tifem.Mesh.DomainManager import DomainInfo

    elastic, elastic_mat = _build(0, CARDS["elastic_isotropic"][0])
    hgo, hgo_mat = _build(1, CARDS["hgo"][0])
    cards, materials = [elastic, hgo], {0: elastic_mat, 1: hgo_mat}
    only_first = SimpleNamespace(
        domains=[DomainInfo(0, 0, 0, 0, 0, 4), DomainInfo(1, 0, 1, 0, 4, 4)]
    )
    strategy = _strategy(cards, materials, SimpleNamespace(domain_manager=only_first))
    assert strategy._max_material_wave_speed() == pytest.approx(C_ISO, rel=1e-12)

    both = SimpleNamespace(domains=[DomainInfo(0, 0, 0, 0, 0, 4), DomainInfo(1, 0, 1, 0, 4, 6)])
    strategy = _strategy(cards, materials, SimpleNamespace(domain_manager=both))
    with pytest.raises(ValueError, match=r"material card id=1 \(type 'HyperElastic'\)"):
        strategy._max_material_wave_speed()

    # Without a domain manager every bulk card is checked.
    with pytest.raises(ValueError, match="material card id=1"):
        _strategy(cards, materials)._max_material_wave_speed()


def test_the_fastest_card_governs():
    iso, iso_mat = _build(0, CARDS["elastic_isotropic"][0])
    eos, eos_mat = _build(1, CARDS["johnson_cook_eos"][0])
    strategy = _strategy([iso, eos], {0: iso_mat, 1: eos_mat})
    assert strategy._max_material_wave_speed() == pytest.approx(max(C_ISO, C_EOS), rel=1e-12)
