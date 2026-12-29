"""A route that evaluates one law on every element takes no card with another law.

The validation of the domains refuses the known combinations before; here the route selection
stands alone. None of this needs a Taichi runtime.
"""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator
from tifem.parallel.decomposition import centroid_slab
from tifem.Sim_managers.config.predicates import bound_law
from tifem.Sim_managers.config.schema import MaterialConfig, SimConfig
from tifem.Sim_managers.factories.component_factory import _bound_bulk_law
from tifem.Sim_managers.factories.material_factory import build_constitutive_groups
from tifem.Sim_managers.factories.operator_factory import (
    MechanicalRoute,
    select_mechanical_route,
)

ELASTIC = {"type": "Elastic", "Elastic": {"E": 78.0, "nu": 0.3}, "Physical": {"rho": 7850.0}}
J2 = {
    "type": "HyperElastic",
    "HyperElastic": {"model": "log_strain_j2", "K": 100.0, "mu": 30.0, "H": 1.0, "tauy0": 0.5},
    "Physical": {"rho": 7850.0},
}
HILL = copy.deepcopy(J2)
HILL["HyperElastic"].update(
    model="log_strain_hill", **{"F": 0.3, "G": 0.9, "Hc": 0.6, "L": 3.0, "M": 1.0, "N": 2.0}
)
SPALL = {
    "type": "PowerLawSimp",
    "Elastic": {"E": 200.0e9, "nu": 0.29, "rho": 7850.0},
    "Plastic": {"sigma0": 2.5e8, "K": 5.0e8, "n": 0.25},
    "Thermal": {"thermal_expansion": 1.2e-5, "specific_heat": 460.0, "QT_factor": 0.9},
    "PF_model": {
        "pf_type": "spall",
        "params": {
            "model": "zhang_spall_pfczm",
            "Gf": 2.7e3,
            "ft": 1.0e9,
            "b": 5.0e-4,
            "volumetric_tangent": "elastic_bulk",
            "kappa": 1.0e-8,
            "eta_d": 1.0e-6,
        },
    },
}

PLASTIC = {name: block for name, block in SPALL.items() if name != "PF_model"}


def _changed(card, block, **values):
    """``card`` with other values in one of its blocks."""
    card = copy.deepcopy(card)
    card.setdefault(block, {}).update(values)
    return card


def _material(card, index=0):
    return MaterialConfig(id=index, regions=[index + 1], **copy.deepcopy(card))


def _route(
    cards, owners=(0, 1), formulation="total_lagrangian", analysis="quasi_static", bound=None
):
    """The route of ``cards``; element ``e`` belongs to card ``owners[e]``, ``bound`` runs."""
    config = SimConfig.model_validate(
        {
            "name": "single_law",
            "mesh": {"file": "mesh.inp", "element_type": "hex8"},
            "physics": {
                "mechanics": {
                    "formulation": formulation,
                    "analysis_type": analysis,
                    "geometric_stiffness": analysis != "explicit_dynamic",
                }
            },
            "materials": [
                {"id": i, "regions": [i + 1], **copy.deepcopy(card)} for i, card in enumerate(cards)
            ],
            "boundary_conditions": {
                "dirichlet": [
                    {"field": "displacement", "region": "z0", "components": ["x"], "value": 0}
                ]
            },
            "solver": {
                "time": {"total": 1.0, "dt": 1.0},
                "mechanical": {"linear_solver": "cg", "preconditioner": "diagonal"},
            },
        }
    )
    laws = {card.id: SimpleNamespace(name=f"law {card.id}") for card in config.materials}
    groups, _ = build_constitutive_groups(
        config.materials, np.array(owners), strain_formulation=formulation, prebuilt=laws
    )
    domains = SimpleNamespace(mat_id_orig=np.array(owners), _validated=True)
    sim = SimpleNamespace(
        Constit=laws[owners[0]] if bound is None else laws[bound],
        _materials=laws,
        _constitutive_groups=groups,
        domain_manager=domains,
    )
    return select_mechanical_route(config, sim)


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic", "explicit_dynamic"])
@pytest.mark.parametrize(
    ("cards", "names"),
    [
        ([HILL, ELASTIC], "id 0 \\(log_strain_hill\\), id 1 \\(Elastic\\)"),
        ([J2, HILL], "id 0 \\(log_strain_j2\\), id 1 \\(log_strain_hill\\)"),
        (
            [J2, _changed(J2, "HyperElastic", tauy0=0.6)],
            "id 0 \\(log_strain_j2\\), id 1 \\(log_strain_j2\\)",
        ),
    ],
    ids=["hill-elastic", "j2-hill", "two-j2-laws"],
)
def test_cards_with_different_laws_are_refused_by_name(cards, names, analysis):
    with pytest.raises(NotImplementedError, match=names + " have different laws"):
        _route(cards, analysis=analysis)


@pytest.mark.parametrize("card", [J2, HILL], ids=["j2", "hill"])
def test_cards_of_one_law_share_the_route_and_keep_their_density(card):
    route = _route([card, _changed(card, "Physical", rho=2700.0)])
    assert route.kind is MechanicalRoute.SINGLE


def test_the_bound_card_counts_even_without_elements():
    """The law that runs must be that of the elements."""
    cards = [ELASTIC, _changed(ELASTIC, "Elastic", E=39.0)]
    with pytest.raises(NotImplementedError, match="have different laws"):
        _route(cards, owners=(1, 1), formulation="small_strain", bound=0)
    route = _route(cards, owners=(0, 0), formulation="small_strain")
    assert route.kind is MechanicalRoute.SINGLE


@pytest.mark.parametrize(
    ("card", "other", "same"),
    [
        (ELASTIC, _changed(ELASTIC, "Physical", rho=2700.0), True),
        (ELASTIC, _changed(ELASTIC, "Thermal", conductivity=45.0), True),
        (ELASTIC, _changed(ELASTIC, "Elastic", nu=0.2), False),
        (SPALL, _changed(SPALL, "Thermal", QT_factor=0.5), False),
        (SPALL, _changed(SPALL, "Plastic", K=6.0e8), False),
        (SPALL, _changed(SPALL, "Elastic", rho=2700.0), False),
        (ELASTIC, _changed(ELASTIC, "Behaviour", model="J2RadialReturn"), True),
        (SPALL, _changed(SPALL, "Behaviour", model="J2RadialReturn", options={}), True),
        (SPALL, _changed(SPALL, "Criterion", model="j2"), True),
        (SPALL, _changed(SPALL, "Behaviour", model="AssociativeAnisotropicPlasticity"), False),
        (J2, _changed(J2, "Physical", rho=2700.0), True),
    ],
    ids=[
        "density",
        "elastic-conductivity",
        "stiffness",
        "plastic-heat",
        "hardening",
        "plastic-density",
        "elastic-default-behaviour",
        "plastic-default-behaviour",
        "plastic-default-criterion",
        "another-behaviour",
        "log-strain-density",
    ],
)
def test_what_two_cards_of_one_law_may_differ_in(card, other, same):
    assert (bound_law(_material(card)) == bound_law(_material(other, 1))) is same


def test_the_phase_field_block_counts_on_a_phase_field_route_only():
    params = {**SPALL["PF_model"]["params"], "Gf": 1.0e3}
    cards = [_material(SPALL), _material(_changed(SPALL, "PF_model", params=params), 1)]
    first, second = (bound_law(card, phase_field=True) for card in cards)
    assert first != second
    first, second = (bound_law(card) for card in cards)
    assert first == second


@pytest.mark.parametrize("unused", [ELASTIC, HILL, PLASTIC], ids=["elastic", "hill", "plastic"])
@pytest.mark.parametrize("owner", [0, 1])
def test_a_card_without_elements_does_not_change_the_route(unused, owner):
    cards = [J2, unused] if owner == 0 else [unused, J2]
    route = _route(cards, owners=(owner, owner))
    assert route.kind is MechanicalRoute.SINGLE
    assert route.integrator_cls is MechanicalIntegrator


def test_the_bound_law_is_that_of_the_first_card_with_elements():
    config = SimpleNamespace(materials=[SimpleNamespace(id=index) for index in (7, 3, 5)])
    laws = {5: "law 5", 7: "law 7", 3: "law 3"}
    dm = SimpleNamespace(mat_id_orig=np.array([1, 1, 2]), _validated=True)
    assert _bound_bulk_law(config, dm, laws) == "law 5"
    dm.mat_id_orig = np.array([1, 1, 1])
    assert _bound_bulk_law(config, dm, laws) == "law 3"
    assert _bound_bulk_law(config, None, laws) == "law 5"


@pytest.mark.parametrize("ranks", [1, 2, 3])
def test_a_card_without_elements_on_one_rank_is_refused_on_every_rank(ranks):
    """Each rank would take the law of the cards in its own piece. Two cards on the halves of a bar
    give the first and the last rank different laws, so a decomposed run takes one card only. The
    refusal looks at the config alone: every rank finds it, before any law is bound."""
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    points = np.array([[x, y, z] for x in range(7) for y, z in corners], dtype=float)
    connectivity = np.arange(8) + 4 * np.arange(6)[:, None]
    card_of = np.array([0, 0, 0, 1, 1, 1])
    cards = [ELASTIC, _changed(ELASTIC, "Elastic", E=39.0)]
    raw = {
        "name": "two_cards",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {"mechanics": {"formulation": "total_lagrangian"}},
        "materials": [{"id": i, "regions": [i + 1], **card} for i, card in enumerate(cards)],
        "boundary_conditions": {
            "dirichlet": [{"field": "displacement", "region": "held", "value": 0.0}]
        },
        "solver": {
            "time": {"total": 1.0, "dt": 1.0},
            "mechanical": {"linear_solver": "cg", "preconditioner": "diagonal"},
        },
        "optimization": {"ti_type": "f64"},
    }
    config = SimConfig.model_validate(copy.deepcopy(raw))
    laws = {0: "law 0", 1: "law 1"}
    bound = [
        _bound_bulk_law(
            config, SimpleNamespace(mat_id_orig=card_of[piece.element_ids], _validated=True), laws
        )
        for piece in centroid_slab(points, connectivity, ranks).pieces.values()
    ]
    assert bound[0] == "law 0" and bound[-1] == ("law 0" if ranks == 1 else "law 1")

    raw.update(parallel={"decomposition": "centroid_slab"}, allow_experimental=True)
    with pytest.raises(ValueError, match="one material card only, got 2"):
        SimConfig.model_validate(raw)
    del raw["materials"][1]
    SimConfig.model_validate(raw)
